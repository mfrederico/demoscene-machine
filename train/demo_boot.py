"""Boot the model and let it write + run a demo live — through the latent port only.

Every chip command comes from the write head at layer L, fired from inside the forward pass:
    write head -> 128-bit packet -> pinned host memory -> CPU executor -> /dev/shm ring -> chip.elf
Nothing parses the generated text. Even WAIT is done through the port: when the head fires
CHIP_READ(BEAT, n), the hook keeps re-issuing that read until the chip's beat counter gets
there, which holds the forward pass (and so generation) in time with the music.
--view port (default) prints every packet and the chip's reply; --view text shows the listing.

    .venv/bin/python train/demo_boot.py                     # boots the QEMU RISC-V chip window
    .venv/bin/python train/demo_boot.py --chip unicorn      # the older Python/Unicorn chip
    .venv/bin/python train/demo_boot.py --temp 0.9 --seed 3
    .venv/bin/python train/demo_boot.py --headless --png-dir chipset/out/boot   # no window
"""
import argparse
import os
import pathlib
import signal
import subprocess
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "port"))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "chipset"))
import chiplib as cl  # noqa: E402
import demo_dsl as dsl  # noqa: E402
import rvasm  # noqa: E402
from demo import DemoAdapter, Data, decode, pack_value, _bits, IN_W, OUT_W  # noqa: E402
from latent_port import LatentPort, TokenChars, InputIds, _decoder_layers  # noqa: E402

NAMES = {v: k for k, v in dsl.SIMPLE.items()} | {cl.FX: "FX", cl.PAL: "PAL", cl.PAT_CELL: "PAT",
                                                 cl.SCR_CLEAR: "SAY", cl.PLAY: "END", cl.CODE_BEGIN: "CODE", cl.CODE_RUN: "RUN"} \
    | {cl.DECAY0 + i: f"DECAY{i}" for i in range(4)} | {cl.NOTE0 + i: f"NOTE{i}" for i in range(4)}


class LiveHook:
    """Layer-L hook: decode the write head at the newest position and fire it through the port."""

    def __init__(self, adapter, port, chars, ids, trace):
        self.adapter, self.port, self.chars, self.ids = adapter, port, chars, ids
        self.trace, self.t0 = trace, time.time()
        self.base = None                 # chip beat at the first WAIT
        self.n = {"write": 0, "str": 0, "read": 0, "ok": 0}
        self.ended = False

    def fire(self, op, a, b):
        buf = torch.zeros(1, 1, IN_W + OUT_W, device="cuda")
        buf[..., 0] = 1
        buf[..., 1:5] = _bits(torch.tensor(op, device="cuda"), 4)
        buf[..., 5:37] = _bits(torch.tensor(a, device="cuda"))
        buf[..., 37:69] = _bits(torch.tensor(b, device="cuda"))
        self.port(buf)
        o = buf[0, 0, IN_W:]
        return bool(o[0] > 0), int(((o[1:] > 0).long() << torch.arange(32, device="cuda")).sum())

    def log(self, sent, ok, back):
        if self.trace:
            print(f"\033[36m[{time.time() - self.t0:7.2f}s L16->chip]\033[0m {sent:58} "
                  f"\033[33m<- {'ok' if ok else 'FAULT'} {back}\033[0m", flush=True)

    def __call__(self, _mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        with torch.no_grad():
            fire, op, reg, fld, word = decode(self.adapter.write(h[:, -1:].float()))
            if not bool(fire[0, 0]):
                return out
            op, reg = int(op[0, 0]), int(reg[0, 0])
            if op == dsl.OP_STR:
                a, b = (int(x[0, 0]) for x in self.chars.operands(self.ids.ids[:, -1:]))
                ok, r = self.fire(op, a, b)
                self.n["str"] += 1
                self.log(f"CHIP_STR   a={a:#010x} b={b:#010x}  {TokenChars.unpack(a, b)!r:12}", ok, f"{r} chars queued")
            elif op == dsl.OP_READ:                    # WAIT n: poll the beat through the port
                n = int(fld[0, 0, 0])
                ok, beat = self.fire(op, reg, 0)
                if self.base is None:
                    self.base = beat - n
                self.log(f"CHIP_READ  reg={reg:#04x} (BEAT)  WAIT {n}", ok, f"beat={beat - self.base}"
                         + ("  -> holding the forward pass" if beat - self.base < n else ""))
                polls = 0
                while ok and beat - self.base < n:
                    time.sleep(0.004)
                    ok, beat = self.fire(op, reg, 0)
                    polls += 1
                if polls:
                    self.log(f"CHIP_READ  reg={reg:#04x} (BEAT)  x{polls} polls", ok, f"beat={beat - self.base}  -> resume")
                self.n["read"] += 1
            else:
                val = int(pack_value(torch.tensor(reg, device="cuda"), fld[0, 0], word[0, 0]))
                ok, r = self.fire(op, reg, val)
                self.n["write"] += 1
                if reg == cl.CODE_WORD:
                    self.log(f"CHIP_WRITE reg={reg:#04x} CODE_WORD val={val:#010x}  {rvasm.disasm(val)}", ok, f"frame={r}")
                else:
                    self.log(f"CHIP_WRITE reg={reg:#04x} {NAMES.get(reg, '?'):9} val={val:#010x} f={fld[0, 0].tolist()}", ok, f"frame={r}")
                if reg == cl.PLAY:
                    self.ended = True
            self.n["ok"] += ok
        return out


QEMU_SHM, QEMU_OFF = "/dev/shm/bincode_qemu", 0x03000000


def qemu_frame():
    import numpy as np
    try:
        u = np.memmap(QEMU_SHM, dtype=np.uint32, mode="r", offset=QEMU_OFF, shape=(32,))
        return int(u[20]) if int(u[0]) == 0xB1C0DE02 else None
    except (FileNotFoundError, ValueError):
        return None


def wait_alive(timeout=20, proc=None, qemu=False):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if qemu:                                    # guest heartbeat: a counter that keeps moving
            a = qemu_frame()
            time.sleep(0.1)
            b = qemu_frame()
            if a is not None and b is not None and b != a:
                return True
        else:
            try:
                if cl.Ring().read_status()["alive_ms_ago"] < 500:
                    return True
            except (RuntimeError, FileNotFoundError, ValueError):
                pass
        if proc is not None and proc.poll() is not None:
            return False
        time.sleep(0.1)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--ckpt", default=str(ROOT / "train/ckpt_code/last"))
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=3200)
    ap.add_argument("--view", choices=["port", "text", "both", "none"], default="port",
                    help="port: every packet the write head fires and the chip's reply; text: the listing")
    ap.add_argument("--chip", choices=["qemu", "unicorn"], default="qemu",
                    help="qemu: RISC-V machine in QEMU, port writes into its RAM; unicorn: Python host")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--png-dir", default=None, help="headless: save a frame every 2 s here")
    ap.add_argument("--mon", default=None, help="qemu headless: monitor spec, e.g. unix:/dev/shm/m.sock,server,nowait")
    ap.add_argument("--hold", type=float, default=10, help="seconds to keep playing after END")
    args = ap.parse_args()

    # 1. the chip
    host = None
    q = args.chip == "qemu"
    if q:                                             # the executor maps the guest's RAM file
        os.environ["BINCODE_CHIP_SHM"], os.environ["BINCODE_CHIP_OFF"] = QEMU_SHM, hex(QEMU_OFF)
    if args.headless or not wait_alive(0.5, qemu=q):  # headless: always our own chip
        if q:
            cmd = [str(ROOT / "chipset/qemu/run.sh")] + (["--headless"] if args.headless else [])
        else:
            cmd = [sys.executable, str(ROOT / "chipset/host.py")]
            if args.headless:
                out = args.png_dir or str(ROOT / "chipset/out/boot")
                pathlib.Path(out).mkdir(parents=True, exist_ok=True)
                cmd += ["--headless", "--realtime", "--frames", "100000", "--png-every", "120", "--out", out]
        host = subprocess.Popen(cmd, env=dict(os.environ, MON=args.mon or "none"), start_new_session=True)
        if not wait_alive(30, host, qemu=q):
            sys.exit("chipset failed to start")
    print(f"chip up ({'QEMU RISC-V virt machine' if q else 'Unicorn host'})", flush=True)

    # 2. the model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                quantization_config=qc, device_map={"": 0})
    ck = pathlib.Path(args.ckpt).resolve()
    model = PeftModel.from_pretrained(base, ck / "lora").eval()
    D = base.config.get_text_config().hidden_size
    adapter = DemoAdapter(D).cuda()
    adapter.load_state_dict(torch.load(ck / "port_adapter.pt", map_location="cuda"))
    layers = _decoder_layers(base)
    L = len(layers) // 2
    port = LatentPort(mode="batched", capacity=4096, threads=1, in_off=0, out_off=IN_W,
                      enable_thresh=0.0, scale=1.0)
    hook = LiveHook(adapter, port, TokenChars(tok), InputIds(model), args.view in ("port", "both"))
    layers[L].register_forward_hook(hook)
    data = Data(tok)
    print(f"model + port ready in {time.time() - t0:.0f}s (write head after layer {L}, {ck.name}); booting demo...\n",
          flush=True)

    # 3. generate: the port does the rest
    from transformers import TextStreamer

    class Stream(TextStreamer):
        def on_finalized_text(self, text, stream_end=False):
            if args.view in ("text", "both"):
                print(text, end="", flush=True)

    if args.seed is not None:
        torch.manual_seed(args.seed)
    x = torch.tensor([data.prompt], device="cuda")
    t1 = time.time()
    with torch.no_grad():
        y = model.generate(input_ids=x, max_new_tokens=args.max_new, do_sample=args.temp > 0,
                           temperature=args.temp, top_p=args.top_p, eos_token_id=data.end,
                           pad_token_id=data.pad, streamer=Stream(tok, skip_prompt=True))
    n = y.shape[1] - x.shape[1]
    st = port.stats()
    print(f"\n\n{n} tokens in {time.time() - t1:.0f}s; port calls: {hook.n['write']} writes, "
          f"{hook.n['str']} text, {hook.n['read']} beat reads; delivered {hook.n['ok']} "
          f"(executor: fired {st['fired']} ok {st['ok']} fault {st['fault']}); END fired: {hook.ended}", flush=True)
    text = tok.decode(y[0, x.shape[1]:], skip_special_tokens=True)
    (ck.parent / "boot_last.txt").write_text(text)
    port.close()
    if host is not None:
        time.sleep(args.hold)
        kill = lambda: os.killpg(host.pid, signal.SIGTERM)      # run.sh + qemu + aplay
        if args.headless:
            kill()
        else:
            print("close the window (or Ctrl-C) to exit", flush=True)
            try:
                host.wait()
            except KeyboardInterrupt:
                kill()


if __name__ == "__main__":
    main()
