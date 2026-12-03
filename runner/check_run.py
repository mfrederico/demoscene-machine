"""Check a bincode_run --out PREFIX run: do the packets the write head fired match an independent
assembly of the text the model wrote, and does the machine code run?

    .venv/bin/python runner/check_run.py PREFIX
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "chipset"))
import chiplib as cl  # noqa: E402
import demo_dsl as dsl  # noqa: E402
import rvasm  # noqa: E402

pre = sys.argv[1]
text = pathlib.Path(pre + ".txt").read_text()
lines = text.split("\n")
if text and not text.endswith("\n"):
    lines = lines[:-1]                                    # generation cut off mid-line: ignore the partial line
cmds, errors = dsl.assemble("\n".join(lines) + "\n")
want = [(c.op, c.reg, c.value if c.op == dsl.OP_WRITE else 0) for c in cmds if c.op != dsl.OP_STR]
want_text = "".join(ch for c in cmds if c.op == dsl.OP_STR for ch in c.text if 32 <= ord(ch) < 127 and ch != '"')
got, got_text = [], ""
for l in pathlib.Path(pre + ".fired").read_text().splitlines():
    k, _, rest = l.partition(" ")
    if k == "S":
        got_text += rest
    else:
        reg, val = map(int, rest.split())
        got.append((dsl.OP_WRITE if k == "W" else dsl.OP_READ, reg, val if k == "W" else 0))
n = min(len(want), len(got))
same = sum(a == b for a, b in zip(want, got))
words_w = [v for o, r, v in want if r == cl.CODE_WORD]
words_g = [v for o, r, v in got if r == cl.CODE_WORD]
wsame = sum(a == b for a, b in zip(words_w, words_g))
print(f"text: {len(lines)} lines, {len(errors)} unparseable")
print(f"commands: text implies {len(want)}, head fired {len(got)}, identical in order: {same}/{n}")
print(f"instruction words: {wsame}/{min(len(words_w), len(words_g))} bit-exact")
print(f"scroller text match: {got_text == want_text} ({len(got_text)} chars fired, {len(want_text)} in the text)")
for i, (a, b) in enumerate(zip(want, got)):
    if a != b:
        print(f"  first mismatch at command {i}: text {a} vs fired {b}")
        break
kern, cur = [], None
for o, r, v in got:
    if r == cl.CODE_BEGIN:
        cur = []
    elif r == cl.CODE_WORD and cur is not None:
        cur.append(v)
    elif r == cl.CODE_RUN and cur is not None:
        kern.append(rvasm.score(cur)); cur = None
print(f"routines completed: {len(kern)}; run without fault: {sum(k['ok'] for k in kern)}; "
      f"non-trivial and animated: {sum(k['good'] for k in kern)}")
