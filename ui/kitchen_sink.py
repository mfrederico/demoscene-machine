"""Kitchen sink: one page with every component and every variant the records can describe.

Written by hand, not by the model: it is the catalogue of what a request can end up as.

A page holds at most 64 records, so the catalogue is three pages that link to each other.

    python ui/kitchen_sink.py apps/demo        # writes apps/demo/kitchen-sink*.records
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import app_gen as gen  # noqa: E402

T, N, D, Y, C = gen.T, gen.N, gen.D, gen.Y, gen.C


PAGES = ["kitchen-sink", "kitchen-sink-layout", "kitchen-sink-data"]


def start():
    b = gen.Build()
    n = b.add("nav", 0, 1, "Kitchen sink")
    for p in PAGES:
        b.add("link", n, 0, p)

    def section(title, note):
        c = b.add("card", 0, 0)
        b.add("heading", c, 1, title)
        b.add("text", c, 2, note)
        return c
    return b, section


def basics():
    b, section = start()
    b.add("nav", 0, 0, "nav, light (the dark one is above)")
    c = section("Headings and text", "heading: big, medium, small. text: normal, muted, small.")
    for v, s in enumerate(["Heading, big", "Heading, medium", "Heading, small"]):
        b.add("heading", c, v, s)
    for v, s in enumerate(["Text, normal", "Text, muted", "Text, small"]):
        b.add("text", c, v, s)
    c = section("Buttons, links, badges", "button: primary, secondary, danger, ghost, and each of them large. A button or link named after a page opens it. link: normal, muted. badge: grey, green, amber, red.")
    r = b.add("row", c, 0)
    for v, s in enumerate(["Primary", "Secondary", "Danger", "Ghost"]):
        b.add("button", r, v, s)
    r = b.add("row", c, 0)
    for v, s in enumerate(["Large primary", "Large secondary"]):
        b.add("button", r, v + 4, s)
    r = b.add("row", c, 0)
    b.add("link", r, 0, "Link")
    b.add("link", r, 1, "Muted link")
    for v, s in enumerate(["Grey", "Green", "Amber", "Red"]):
        b.add("badge", r, v, s)
    c = section("Alerts", "alert: info, success, warning, error.")
    for v, s in enumerate(["Info alert", "Success alert", "Warning alert", "Error alert"]):
        b.add("alert", c, v, s)
    return b.recs


def layout():
    b, section = start()
    c = section("Layout", "row: start, between, end. grid: 1 to 4 columns. stack: tight, normal, loose. card: plain, raised. divider.")
    for v, s in enumerate(["row, start", "row, between", "row, end"]):
        r = b.add("row", c, v)
        b.add("badge", r, 0, s)
        b.add("badge", r, 0, "second")
    g = b.add("grid", c, 2)
    for s in ["grid cell", "grid cell", "grid cell"]:
        b.add("text", b.add("card", g, 0), 2, s)
    b.add("divider", c)
    b.add("text", b.add("card", c, 1), 2, "card, raised")
    c = section("Lists, pictures, avatars", "list: plain, divided. image: wide, square, tall. avatar: small, large.")
    l = b.add("list", c, 1)
    for s in ["List item one", "List item two"]:
        b.add("item", l, 0, s)
    r = b.add("row", c, 0)
    b.add("avatar", r, 0, "SM")
    b.add("avatar", r, 1, "LG")
    b.add("image", r, 1, "image placeholder")
    return b.recs


def data():
    b, section = start()
    t = b.add("table", 0, 0, "Sink rows")
    f = {n: b.add("field", t, ty, n) for n, ty in [("Name", T), ("Amount", N), ("When", D), ("Done", Y), ("Kind", C), ("Notes", T)]}
    c = section("A form bound to a table", "input: text, email, password, number, search, date. textarea, select, checkbox. save stores a row.")
    form = b.add("form", c, 0, "", t)
    b.add("input", form, 0, "Name", f["Name"])
    b.add("input", form, 3, "Amount", f["Amount"])
    b.add("input", form, 5, "When", f["When"])
    b.add("checkbox", form, 0, "Done", f["Done"])
    s = b.add("select", form, 0, "Kind", f["Kind"])
    for o in ["First", "Second", "Third"]:
        b.add("option", s, 0, o)
    b.add("textarea", form, 0, "Notes", f["Notes"])
    r = b.add("row", form, 2)
    b.add("save", r, 1, "Save, secondary", form)
    b.add("save", r, 0, "Save, primary", form)
    c = section("Figures and rows", "stat: count, sum, average, newest value. rows: plain, or with delete buttons.")
    g = b.add("grid", c, 3)
    for v, ref, s in [(0, t, "Count"), (1, f["Amount"], "Sum of amount"), (2, f["Amount"], "Average amount"), (3, f["Name"], "Newest name")]:
        b.add("stat", b.add("card", g, 0), v, s, ref)
    b.add("rows", c, 1, "", t)
    return b.recs


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "apps/demo")
    out.mkdir(parents=True, exist_ok=True)
    for name, recs in zip(PAGES, [basics(), layout(), data()]):
        (out / f"{name}.records").write_text(gen.check(recs).stream())
        print(f"{len(recs)} records -> {out / (name + '.records')}")
