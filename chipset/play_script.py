"""Play a demo script (train/demo_dsl.py language) into a running chipset window.

Same path the model uses: commands go through the /dev/shm ring; WAIT lines hold until the
music reaches that beat.

    (opens the chipset window itself if one isn't already running)
    .venv/bin/python chipset/play_script.py                  # a generated training demo (seed 0)
    .venv/bin/python chipset/play_script.py --seed 7 --show  # another one, print its listing
    .venv/bin/python chipset/play_script.py train/ckpt_demo/sample_step500.txt   # a model-written one
"""
import argparse
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "chipset"))
sys.path.insert(0, str(ROOT / "train"))
import chiplib as cl  # noqa: E402
import demo_dsl as dsl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("file", nargs="?", help="script file (default: generate one)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--show", action="store_true", help="print the listing as it runs")
ap.add_argument("--hold", type=float, default=8, help="seconds to keep watching after END")
args = ap.parse_args()

script = pathlib.Path(args.file).read_text() if args.file else dsl.Generator(args.seed).script()
cmds, errors = dsl.assemble(script)
for ln, e in errors[:10]:
    print(f"skip line {ln}: {e}")
print(f"{len(cmds)} commands, {len(errors)} unparseable lines")

def alive():
    try:
        return cl.Ring().read_status()["alive_ms_ago"] < 500
    except (RuntimeError, FileNotFoundError, ValueError):
        return False


win = None
if not alive():                                              # no window yet: open one
    print("opening the chipset window...")
    win = subprocess.Popen([sys.executable, str(ROOT / "chipset/host.py")])
    t0 = time.time()
    while not alive():
        if win.poll() is not None or time.time() - t0 > 20:
            sys.exit("chipset window failed to start (try  .venv/bin/python chipset/host.py  by hand)")
        time.sleep(0.1)
    time.sleep(0.5)
ring = cl.Ring()
base = ring.read_status()["beat"]          # WAIT n means "n beats after the script started"
print(f"taking over the chipset at beat {base}")

lines = script.split("\n")
shown = -1
for c in cmds:
    if args.show and c.line != shown:
        shown = c.line
        print(lines[c.line])
    if c.op == dsl.OP_READ:                                   # WAIT beat
        while ring.read_status()["beat"] - base < c.fields[0]:
            time.sleep(0.005)
    elif c.op == dsl.OP_STR:
        for ch in c.text:
            ring.push(cl.SCR_CHAR, ord(ch))
    else:
        ring.push(c.reg, c.value)
time.sleep(args.hold)
if win is not None:
    print("demo finished; close the window (or Ctrl-C) to exit")
    try:
        win.wait()
    except KeyboardInterrupt:
        win.terminate()
