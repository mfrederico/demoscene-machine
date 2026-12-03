"""Live crash repair on the QEMU RISC-V machine.

A broken pixel routine is fed to the model. As the model reads it, the write head pokes its
machine code into the chip through the port; the routine crashes inside the firmware sandbox.
The model then, entirely through the port:
    CHECK   reads the chip's FAULT_INFO register (the hook waits for the chip to have run a frame);
            the answer is injected into the forward pass at layer 16
    PATCH   overwrites the faulting instruction with a new 32-bit word
    RUN / CHECK again, until the chip reports no fault.

    .venv/bin/python train/repair_live.py                       # QEMU window, 3 broken routines
    .venv/bin/python train/repair_live.py --kinds hang,wild --seed 7
    .venv/bin/python train/repair_live.py --headless --mon unix:/dev/shm/bq.sock,server,nowait
"""
import argparse
import os
import pathlib
import random
import signal
import socket
import subprocess
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("port", "train", "chipset"):
    sys.path.insert(0, str(ROOT / d))
import chiplib as cl  # noqa: E402
import demo_dsl as dsl  # noqa: E402
import rvasm  # noqa: E402
from demo import decode, pack_value, _bits, IN_W, OUT_W  # noqa: E402
from demo_boot import wait_alive, QEMU_SHM, QEMU_OFF  # noqa: E402
from repair import RepairAdapter, Episodes, feat, make_episode  # noqa: E402
from latent_port import LatentPort, InputIds, _decoder_layers  # noqa: E402

KIND = {0: "no fault", 1: "illegal instruction", 2: "bad memory access", 3: "hang (watchdog)"}
C, Y, G, R, Z = "\033[36m", "\033[33m", "\033[32m", "\033[31m", "\033[0m"


class LiveRepairHook:
    def __init__(self, adapter, port, ids, end):
        self.adapter, self.port, self.ids, self.end = adapter, port, ids, end
        self.t0, self.run_frame, self.checks, self.quiet = time.time(), 0, [], False

    def call(self, reqs):
        """Fire a list of (op, a, b) through the port in order. -> [(ok, result)]"""
        n = len(reqs)
        buf = torch.zeros(1, n, IN_W + OUT_W, device="cuda")
        op, a, b = (torch.tensor(x, device="cuda") for x in zip(*reqs))
        buf[0, :, 0] = 1
        buf[0, :, 1:5] = _bits(op, 4)
        buf[0, :, 5:37] = _bits(a)
        buf[0, :, 37:69] = _bits(b)
        self.port(buf)
        o = buf[0, :, IN_W:]
        res = ((o[:, 1:] > 0).long() << torch.arange(32, device="cuda")).sum(-1)
        return list(zip((o[:, 0] > 0).tolist(), res.tolist()))

    def log(self, msg):
        if not self.quiet:
            print(f"{C}[{time.time() - self.t0:6.2f}s L16->chip]{Z} {msg}", flush=True)

    def read_fault(self):
        """CHIP_READ(FAULT_INFO), after the chip has actually executed the routine."""
        for _ in range(400):
            (_, frame), (ok, v) = self.call([(dsl.OP_READ, cl.R_FRAME, 0), (dsl.OP_READ, cl.R_FAULT_INFO, 0)])
            if not ok:
                return None
            if frame >= self.run_frame + 2 and v >> 31:
                return v & 255, v >> 8 & 255
            time.sleep(0.005)
        return 0, 0

    def __call__(self, _mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        B, T, _ = h.shape
        with torch.no_grad():
            fire, op, reg, fld, word = decode(self.adapter.write(h.float()))
            val = pack_value(reg, fld, word)
            pos = torch.nonzero(fire[0]).squeeze(-1).tolist()
            if not pos or (T == 1 and int(self.ids.ids[0, -1]) == self.end):
                return out
            delta = None
            if T > 1:                                    # the given routine, read in one go: poke it all
                reqs = [(int(op[0, p]), int(reg[0, p]), int(val[0, p])) for p in pos if int(op[0, p]) == dsl.OP_WRITE]
                res = self.call(reqs)
                n_w = sum(r[1] == cl.CODE_WORD for r in reqs)
                self.log(f"poked the given routine: {n_w} instruction words + BEGIN/RUN, "
                         f"{'all ok' if all(k for k, _ in res) else 'FAULTS'}")
                self.run_frame = res[-1][1]
                return out
            o, r, v = int(op[0, 0]), int(reg[0, 0]), int(val[0, 0])
            if o == dsl.OP_READ and r == cl.R_FAULT_INFO:
                fi = self.read_fault()
                if fi is None:
                    self.log(f"CHIP_READ  reg=0x87 FAULT_INFO {R}<- no chip{Z}")
                    return out
                k, i = fi
                self.checks.append(fi)
                col = G if k == 0 else R
                self.log(f"CHIP_READ  reg=0x87 FAULT_INFO   {col}<- {KIND.get(k, k)}"
                         + (f" at instruction {i}" if k else "") + f"{Z}   (injected into the forward pass)")
                delta = torch.zeros_like(h)
                delta[0, 0] = self.adapter.read(feat(k, i, h.device)).to(h.dtype)
            elif o == dsl.OP_WRITE:
                (ok, fr), = self.call([(o, r, v)])
                if r == cl.CODE_RUN:
                    self.run_frame = fr
                name = {cl.CODE_PATCH: f"CODE_PATCH -> instruction {v}", cl.CODE_RUN: "CODE_RUN",
                        cl.CODE_BEGIN: "CODE_BEGIN", cl.CODE_WORD: f"CODE_WORD  {v:#010x}  {rvasm.disasm(v)}"}.get(r, f"reg {r:#x} = {v}")
                self.log(f"CHIP_WRITE reg={r:#04x} {name}  {Y}<- {'ok' if ok else 'FAULT'}{Z}")
        if delta is None:
            return out
        h2 = h + delta
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--ckpt", default=str(ROOT / "train/ckpt_repair/best"))
    ap.add_argument("--kinds", default="illegal,hang,wild", help="one broken routine per entry (also: 2bugs, clean)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--mon", default=None)
    ap.add_argument("--shots", default=None, help="headless + --mon: directory for before/after screenshots")
    ap.add_argument("--hold", type=float, default=5, help="seconds to show each repaired routine")
    args = ap.parse_args()

    os.environ["BINCODE_CHIP_SHM"], os.environ["BINCODE_CHIP_OFF"] = QEMU_SHM, hex(QEMU_OFF)
    host = None
    if args.headless or not wait_alive(0.5, qemu=True):
        host = subprocess.Popen([str(ROOT / "chipset/qemu/run.sh")] + (["--headless"] if args.headless else []),
                                env=dict(os.environ, MON=args.mon or "none"), start_new_session=True)
        if not wait_alive(30, host, qemu=True):
            sys.exit("QEMU chip failed to start")
    print("chip up (QEMU RISC-V virt machine)", flush=True)

    def shot(name):
        if not (args.shots and args.mon):
            return
        pathlib.Path(args.shots).mkdir(parents=True, exist_ok=True)
        s = socket.socket(socket.AF_UNIX)
        s.connect(args.mon.split(":")[1].split(",")[0])
        s.sendall(f"screendump {pathlib.Path(args.shots) / name}\n".encode())
        time.sleep(0.5)
        s.close()

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(args.model)
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                quantization_config=qc, device_map={"": 0})
    ck = pathlib.Path(args.ckpt).resolve()
    model = PeftModel.from_pretrained(base, ck / "lora").eval()
    adapter = RepairAdapter(base.config.get_text_config().hidden_size).cuda()
    adapter.load_state_dict(torch.load(ck / "port_adapter.pt", map_location="cuda"))
    eps = Episodes(tok)
    port = LatentPort(mode="batched", capacity=4096, threads=1, in_off=0, out_off=IN_W,
                      enable_thresh=0.0, scale=1.0)
    hook = LiveRepairHook(adapter, port, InputIds(model), eps.end)
    layers = _decoder_layers(base)
    layers[len(layers) // 2].register_forward_hook(hook)
    hook.call([(dsl.OP_WRITE, cl.PAL, 2), (dsl.OP_WRITE, cl.FLASH_AUTO, 0)])           # runner setup, not the model
    print(f"model + port ready ({ck.parent.name}/{ck.name})\n", flush=True)

    rng, results = random.Random(args.seed), []
    for n, kind in enumerate(args.kinds.split(",")):
        kw = dict(p_clean=1.0) if kind == "clean" else \
            dict(kinds=("illegal", "wild", "hang"), n_bugs=2, p_clean=0) if kind == "2bugs" else dict(kinds=(kind,), p_clean=0)
        while True:
            e = make_episode(rng, **kw)
            if kind in ("clean", "2bugs") or e["cat"] == kind:
                break
        print(f"=== routine {n + 1}: {e['cat']} ===", flush=True)
        broken = e["prefix"].split("\n")[1:-2]
        for i, (a, b) in enumerate(zip(broken, e["lines"])):
            if a != b:
                print(f"    instruction {i}:  {R}{a}{Z}    (was: {b})")
        hook.checks, hook.t0 = [], time.time()
        pre = eps.prompt + tok(e["prefix"], add_special_tokens=False)["input_ids"]
        x = torch.tensor([pre], device="cuda")
        f0 = hook.call([(dsl.OP_READ, cl.R_FAULTS, 0)])[0][1]
        with torch.no_grad():
            y = model.generate(input_ids=x, max_new_tokens=120, do_sample=False, eos_token_id=eps.end,
                               pad_token_id=eps.pad)
        text = tok.decode(y[0, len(pre):], skip_special_tokens=True).strip()
        time.sleep(0.2)
        (_, faults), (_, fx), (_, fi) = hook.call([(dsl.OP_READ, cl.R_FAULTS, 0), (dsl.OP_READ, cl.R_CUR_FX, 0),
                                                   (dsl.OP_READ, cl.R_FAULT_INFO, 0)])
        fixed = fx == 5 and fi & 255 == 0 and fi >> 31 == 1 and text.endswith("OK")
        results.append(fixed)
        print(f"    model wrote: {' / '.join(l for l in text.splitlines() if l)}")
        print(f"    chip: {faults - f0} crash(es) caught by the sandbox during this routine; now "
              f"{'running the routine (effect 5)' if fx == 5 else f'on fallback effect {fx}'}, "
              f"fault register = {KIND.get(fi & 255)}  ->  {G + 'REPAIRED' if fixed else R + 'NOT REPAIRED'}{Z}\n", flush=True)
        shot(f"repair_{n + 1}_{kind}.ppm")
        time.sleep(args.hold)
    print(f"{sum(results)}/{len(results)} routines repaired on the live RISC-V machine", flush=True)
    port.close()
    if host is not None:
        os.killpg(host.pid, signal.SIGTERM)


if __name__ == "__main__":
    main()
