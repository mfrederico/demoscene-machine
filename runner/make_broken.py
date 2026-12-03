"""Write broken pixel routines as plain listings for the C++ runner's repair mode.
Lines starting with # are notes for people (which line was broken); the runner strips them.

    .venv/bin/python runner/make_broken.py            # -> runner/broken/*.txt
"""
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("port", "train", "chipset"):
    sys.path.insert(0, str(ROOT / d))
from repair import make_episode  # noqa: E402

out = ROOT / "runner/broken"
out.mkdir(exist_ok=True)
rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 21)
for kind in ("illegal", "hang", "wild", "2bugs", "clean"):
    for n in (1, 2):
        kw = dict(p_clean=1.0) if kind == "clean" else \
            dict(kinds=("illegal", "wild", "hang"), n_bugs=2, p_clean=0) if kind == "2bugs" else dict(kinds=(kind,), p_clean=0)
        e = make_episode(rng, **kw)
        broken = e["prefix"].split("\n")[1:-2]
        notes = [f"# instruction {i}: {a}   (was: {b})" for i, (a, b) in enumerate(zip(broken, e["lines"])) if a != b]
        (out / f"{kind}_{n}.txt").write_text("\n".join(notes + [e["prefix"]]))
print("wrote", len(list(out.glob("*.txt"))), "routines to", out)
