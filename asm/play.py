"""Assemble a saved listing and run it on the bare RISC-V machine. No model is involved: this is
what the RUN button of the trace page does with the assembly the model wrote.

    .venv/bin/python asm/play.py apps/asm/neon-drift.s            # window + sound
    .venv/bin/python asm/play.py apps/asm/neon-drift.s --headless --seconds 3
"""
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("asm", "chipset/bare"):
    sys.path.insert(0, str(ROOT / d))
import asmlib as A  # noqa: E402
import barelib as bl  # noqa: E402


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    headless = "--headless" in sys.argv
    secs = float(next((sys.argv[i + 1] for i, x in enumerate(sys.argv) if x == "--seconds"), 0))
    recs = A.parse(pathlib.Path(args[0]).read_text())
    mc = bl.Machine(headless=headless)
    try:
        asm, bad = A.Asm(bl.BarePort(mc)), 0
        for r in recs:
            reply = asm.add(r)
            name = A.OPS[r[0]]
            if reply != A.OK or name in ("run",):
                print(f"{A.text(r).strip():<24} {A.REPLY[reply]}", flush=True)
            bad += reply != A.OK and reply not in (A.STATE0, A.STATE0 + 1, A.CHECK0)
        print(f"{len(recs)} lines, {bad} refused or faulted", flush=True)
        if secs:
            time.sleep(secs)
        elif not headless:
            mc.proc.wait()                                 # until the window is closed
        return 1 if bad else 0
    except KeyboardInterrupt:
        return 0
    finally:
        mc.close()


if __name__ == "__main__":
    sys.exit(main())
