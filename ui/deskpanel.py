"""A control panel for deskdriver's daemon, written by hand as app records.

Not model output: this is the target the HTTP records were designed against, and a check that
the viewer's runtime can talk to a real local API (deskd, http://127.0.0.1:7777).

    python ui/deskpanel.py            # writes the records to /dev/shm/ui_records.txt
    gui/target/release/records-view   # shows it

deskd wants its key: put `127.0.0.1:7777 /home/you/.config/deskdriver/owner.key` in
~/.config/records-view/keys. The key stays in that file; no record contains it.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import app_gen as gen  # noqa: E402

D = "http://127.0.0.1:7777"
T, N, Y, C = gen.T, gen.N, gen.Y, gen.C


def panel():
    b = gen.Build()
    st = b.add("api", 0, 1, D + "/status")
    keys = {k: b.add("field", st, t, k) for k, t in [("state", T), ("frames", N), ("steps", N), ("input.mode", T), ("frame_age_ms", N), ("paused", Y)]}
    step = b.add("api", 0, 3, D + "/step")
    s_do, s_x, s_y = b.add("field", step, C, "do"), b.add("field", step, N, "x"), b.add("field", step, N, "y")
    typ = b.add("api", 0, 3, D + "/step")
    t_do, t_text = b.add("field", typ, C, "do"), b.add("field", typ, T, "text")
    b.add("nav", 0, 1, "deskdriver")
    g = b.add("grid", 0, 3)
    for key, label in [("state", "State"), ("frames", "Frames"), ("steps", "Steps run"), ("input.mode", "Input")]:
        b.add("stat", b.add("card", g, 0), 3, label, keys[key])
    b.add("picture", 0, 1, D + "/screenshot?scale=0.4")
    g2 = b.add("grid", 0, 1)
    c = b.add("card", g2, 0)
    b.add("heading", c, 1, "Pointer")
    f = b.add("form", c, 0, "", step)
    s = b.add("select", f, 0, "do", s_do)
    for o in ["move", "click", "dblclick"]:
        b.add("option", s, 0, o)
    b.add("input", f, 3, "x", s_x)
    b.add("input", f, 3, "y", s_y)
    b.add("save", b.add("row", f, 2), 0, "Send", f)
    c = b.add("card", g2, 0)
    b.add("heading", c, 1, "Keyboard")
    f = b.add("form", c, 0, "", typ)
    s = b.add("select", f, 0, "do", t_do)
    b.add("option", s, 0, "type")
    b.add("input", f, 0, "text", t_text)
    b.add("save", b.add("row", f, 2), 0, "Type it", f)
    c = b.add("card", 0, 0)
    b.add("heading", c, 2, "What /status returns")
    b.add("rows", c, 0, "", st)
    return b.recs


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/dev/shm/ui_records.txt"
    recs = panel()
    pathlib.Path(out).write_text(gen.check(recs).stream())
    print(f"{len(recs)} records -> {out}")
