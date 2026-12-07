"""The assembly shell: ask for a demo, watch the model write it as assembly into a live machine.

    .venv/bin/python asm/boot.py apps/asm                 # window + sound
    .venv/bin/python ui/trace_view.py apps/asm --asm      # the same, inside the three-window trace page

At the prompt:
    7             test demo 7: prints its description, then the model writes it into a fresh machine
    +7            the same without restarting the machine: the probe answers "running", so the
                  model keeps the runtime that is alive and only writes the tune, message and scenes
    ref 7         the reference assembly of demo 7, with no model (what the generator would write)
    play NAME     assemble DIR/NAME.s again and run it on a fresh machine, with no model
    show 7        only print the description
    @file         a description of your own, from a file (same shape as the ones `show` prints)
    <text>        a description typed on one line, with " // " between its lines
    /quit

Every run is written to DIR/.trace.json for the trace page, and the accepted lines to DIR/NAME.s,
which asm/play.py assembles and runs again without the model.
"""
import json
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("asm", "port", "ui", "chipset/bare"):
    sys.path.insert(0, str(ROOT / d))
import asmlib as A  # noqa: E402
import asm_gen as gen  # noqa: E402
import barelib as bl  # noqa: E402


class Trace:
    """What the model fired and what the assembler answered, for ui/trace_view.py."""

    def __init__(self, folder, name, request):
        self.f, self.t0, self.events, self.end, self.wrote = folder / ".trace.json", time.time(), [], None, 0
        self.head = dict(what="asm", name=name, request=request)
        try:
            self.old = [r for r in json.loads(self.f.read_text())][-7:] if self.f.exists() else []
        except ValueError:
            self.old = []
        self.write()

    def write(self):
        tmp = self.f.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.old + [dict(self.head, t0=self.t0, end=self.end, events=self.events)]))
        tmp.replace(self.f)
        self.wrote = time.time()

    def line(self, where, r, reply):
        name = A.OPS[r[0]] if r[0] < len(A.OPS) else "?"
        self.events.append(dict(n=len(self.events), rec=[name, A.REGS[r[1]], A.REGS[r[2]], A.REGS[r[3]], f"{A.imm_of(r):08x}", r[-1]],
                                text=A.text(r), reply=A.REPLY[reply], ok=bool(reply == A.OK or reply >= A.STATE0)))
        if time.time() - self.wrote > 0.3:
            self.write()


class LivePort(bl.BarePort):
    """The machine's check, plus a look at the screen: a scene that runs but shows a flat or still
    picture is reported as a hang, as the emulator does in training, so it gets written again."""

    def check(self):
        k, i = super().check()
        if k == 0 and self.last_run:
            import numpy as np
            a = self.mc.screen()
            time.sleep(0.5)
            b = self.mc.screen()
            if len(np.unique(b)) < 16 or float((a != b).mean()) < 0.12:
                return 3, 0
        return k, i


def final(asm):
    """The last pass: did it end, does a real assembler agree, what did the machine say. -> (ok, [lines])"""
    out, ok = [], asm.ended
    out.append("the model fired end" if asm.ended else "the model never fired end")
    ran = [s for s in asm.routines.values() if s.ran]
    same = 0
    for s in ran:
        got, err = asm.gas(s)
        same += got == s.words
        if got != s.words:
            out.append(f"clang's assembler does not agree on routine {s.n}: {err.strip()[:200] or 'different words'}")
    out.append(f"clang's assembler builds {same} of {len(ran)} routines to the same words ({sum(len(s.words) for s in ran)} words)")
    left = [k for k, s in asm.routines.items() if not s.ran]
    if left:
        out.append(f"routines written but never run: {left}")
    return ok and same == len(ran) and not left, out


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    folder = pathlib.Path(args[0] if args else "apps/asm")
    folder.mkdir(parents=True, exist_ok=True)
    opt = lambda k, d: next((sys.argv[i + 1] for i, x in enumerate(sys.argv) if x == k), d)
    ck, headless = pathlib.Path(opt("--ckpt", str(ROOT / "asm/ckpt_asm1"))), "--headless" in sys.argv
    model = None

    def load():
        nonlocal model
        if model is not None:
            return model
        import torch
        import train_asm as ta
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        from latent_port import _decoder_layers
        print(f"loading the model and {ck} ...", flush=True)
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
        base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16, device_map={"": 0})
        heads = ta.Heads(base.config.get_text_config().hidden_size).to("cuda")
        peft = PeftModel.from_pretrained(base, ck / "lora")
        heads.load_state_dict(torch.load(ck / "heads.pt", map_location="cuda"))
        hook = ta.Hook(heads)
        layers = _decoder_layers(base)
        layers[len(layers) // 2].register_forward_hook(hook)
        peft.eval()
        ta.Shallow(peft).__enter__()
        model = (ta, base.get_decoder(), peft.get_input_embeddings(), heads, hook, ta.Data(tok))
        return model

    mc = None

    def machine(fresh):
        nonlocal mc
        if mc is not None and (fresh or mc.proc.poll() is not None):
            mc.close()
            mc = None
        if mc is None:
            mc = bl.Machine(headless=headless)
        return mc

    def run(req, name, fresh=True, ref=None):
        tr = Trace(folder, name, req)
        asm, t0 = A.Asm(LivePort(machine(fresh))), time.time()
        seen = []

        def on_line(r, reply, where=None):
            tr.line(where, r, reply)
            n = A.OPS[min(r[0], len(A.OPS) - 1)]
            ok = reply == A.OK or reply >= A.STATE0
            if n in ("probe", "check", "run", "wait", "end") or not ok:
                print(f"  {time.time() - t0:5.1f}s  line {len(tr.events):3d}  {A.text(r).strip():<26} {'' if reply == A.OK else A.REPLY[reply]}", flush=True)

        if ref is not None:
            used = 0
            for r in ref:
                on_line(r, asm.add(r))
                used += 1
        else:
            ta, dec, emb, heads, hook, data = load()
            used = ta.generate(dec, emb, heads, hook, data, req, "cuda", asm, max_pos=1200, on_line=on_line)
        ok, said = final(asm)
        src = folder / f"{name}.s"
        src.write_text(f"# {req.replace(chr(10), chr(10) + '# ')}\n" + asm.listing())
        tr.end = dict(ended=asm.ended, positions=used, secs=round(time.time() - t0, 2), valid=ok, why="; ".join(said), said=said,
                      rejected=asm.rejected, listing=asm.listing(), file=src.name)
        tr.write()
        said += [f"routines written again after the machine refused them: {asm.retries}"] if asm.retries else []
        print(f"{len(asm.taken)} lines accepted, {asm.rejected} refused, {used} positions, {time.time() - t0:.1f}s", flush=True)
        for s in said:
            print("  " + s, flush=True)
        print(f"saved {src}  (run it again without the model: .venv/bin/python asm/play.py {src})", flush=True)

    import signal
    signal.signal(signal.SIGTERM, lambda *x: (_ for _ in ()).throw(KeyboardInterrupt()))   # stopped from outside: take the machine down too
    slug = lambda req: re.sub(r"[^a-z0-9]+", "-", (re.search(r'"([^"]+)"', req) or re.search(r"(.{1,24})", req)).group(1).lower()).strip("-") or "demo"
    print("assembly shell: a number is a test demo; +N keeps the machine; ref N runs the reference; show N; @file; /quit", flush=True)
    try:
        while True:
            try:
                line = input("asm> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in ("/quit", "/q", "quit", "exit"):
                break
            try:
                m = re.fullmatch(r"(show|ref)?\s*(\+)?(\d+)", line)
                if line.startswith("play "):
                    src = folder / (re.sub(r"[^\w-]", "", line[5:].removesuffix(".s")) + ".s")
                    text = src.read_text()
                    run("\n".join(l[2:] for l in text.split("\n") if l.startswith("# ")) or src.name, src.stem, ref=A.parse(text))
                elif m:
                    n, keep = int(m.group(3)), bool(m.group(2))
                    req = gen.example(n)[0]
                    print(req, flush=True)
                    if m.group(1) == "show":
                        continue
                    if m.group(1) == "ref":
                        run(req, slug(req), fresh=not keep, ref=gen.example(n, A.RUNNING if keep else A.EMPTY)[1])
                    else:
                        run(req, slug(req), fresh=not keep)
                else:
                    keep = line.startswith("+")
                    line = line.lstrip("+ ")
                    req = pathlib.Path(line[1:]).read_text().strip() if line.startswith("@") else line.replace(" // ", "\n")
                    req = "\n".join(l[2:] if l.startswith("# ") else l for l in req.split("\n") if not l.startswith("    ") and l.split(" ")[0] not in A.OP and not l.startswith(".L"))
                    run(req, slug(req), fresh=not keep)
            except Exception as e:  # noqa: BLE001
                print(f"error: {type(e).__name__}: {e}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if mc is not None:
            mc.close()


if __name__ == "__main__":
    main()
