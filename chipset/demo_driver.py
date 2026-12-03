"""Drive a running chipset host through the shared-memory ring — the same interface the
latent port will use. Beat-synced: cuts effects, swaps palettes, types the scroller,
and composes new lead lines into the pattern.

    .venv/bin/python chipset/host.py &          # window (or --headless --realtime)
    .venv/bin/python chipset/demo_driver.py --seconds 60
"""
import argparse
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import chiplib as cl  # noqa: E402

PENTA = [0, 3, 5, 7, 10]          # minor pentatonic over A
ROOTS = [57, 53, 60, 55]          # Am F C G (matches the default bass line)

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--text", default="   HELLO FROM ANOTHER PROCESS  *  THIS SCROLLER WAS TYPED ONE "
                                  "REGISTER WRITE AT A TIME  *  NEXT: THE MODEL DOES THIS  *  ")
args = ap.parse_args()
rng = random.Random(args.seed)

ring = cl.Ring()
st = ring.read_status()
if st["alive_ms_ago"] > 2000:
    sys.exit("host not running (no heartbeat)")


def phrase(bar_root):
    """A new 16-row lead phrase over the given chord root."""
    cells, r = [], 0
    while r < 16:
        note = bar_root + 12 + rng.choice(PENTA) + rng.choice([0, 0, 12])
        cells.append((r, note))
        r += rng.choice([2, 3, 3, 4])
    return cells


ring.push(cl.SCR_CLEAR, 0)
for ch in args.text:
    ring.push(cl.SCR_CHAR, ord(ch))
ring.push(cl.FLASH_AUTO, 1)

sent = 2 + len(args.text)
last_beat, fx, pal = -1, 0, 0
t_end = time.monotonic() + args.seconds
while time.monotonic() < t_end:
    st = ring.read_status()
    beat = st["beat"]
    if beat != last_beat:
        last_beat = beat
        if beat % 8 == 0:                                   # every 2 bars: new scene
            fx = (fx + 1 + rng.randrange(4)) % 5
            pal = rng.randrange(4)
            ring.push(cl.FX, fx)
            ring.push(cl.PAL, pal)
            ring.push(cl.PAL_CYCLE, rng.choice([0, 0, 1, 2]) if fx in (0, 3) else 0)
            ring.push(cl.FX_SPEED, rng.choice([3, 4, 6]))
            ring.push(cl.FLASH, 255)
            sent += 5
            print(f"beat {beat:4d}: scene -> {cl.FX_NAMES[fx]} / {cl.PAL_NAMES[pal]}", flush=True)
        if beat % 16 == 4:                                  # rewrite the lead channel
            ring.push(cl.PAT_CLEAR_CH, 1)
            n = 1
            for bar, root in enumerate(ROOTS):
                for r, note in phrase(root):
                    ring.push(cl.PAT_CELL, cl.pat_cell(bar * 16 + r, 1, note, 190))
                    n += 1
            sent += n
            print(f"beat {beat:4d}: composed a new lead line ({n - 1} notes)", flush=True)
    time.sleep(0.005)
print(f"done: {sent} register writes sent; host at frame {ring.read_status()['frame']}")
