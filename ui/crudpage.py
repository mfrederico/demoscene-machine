"""A members page written by hand: one form that adds and edits, a list to pick from, a delete button.

    python ui/crudpage.py && gui/target/release/records-view apps/crud
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import app_gen as gen
b = gen.Build()
t = b.add("table", 0, 0, "Members")
f = {n: b.add("field", t, v, n) for n, v in [("First name", 0), ("Last name", 0), ("Phone", 0), ("Email", 0), ("Joined", 2), ("Active", 3), ("Level", 4), ("Notes", 0)]}
for o in ("Basic", "Gold"):
    b.add("option", f["Level"], 0, o)
b.add("heading", 0, 0, "Members")
g = b.add("grid", 0, 1)
left = b.add("card", g, 0)
b.add("heading", left, 1, "Member")
fm = b.add("form", left, 1, "", t)                      # variant 1: edits the picked row, adds when none is picked
for n in ("First name", "Last name", "Phone"):
    b.add("input", fm, 0, n, f[n])
b.add("input", fm, 1, "Email", f["Email"])
b.add("input", fm, 5, "Joined", f["Joined"])
b.add("checkbox", fm, 0, "Active", f["Active"])
s = b.add("select", fm, 0, "Level", f["Level"])
for o in ("Basic", "Gold"):
    b.add("option", s, 0, o)
b.add("textarea", fm, 0, "Notes", f["Notes"])
r = b.add("row", fm, 0)
b.add("save", r, 0, "Save", fm)
b.add("button", r, 3, "New")
right = b.add("card", g, 0)
b.add("input", right, 4, "Search", t)
b.add("rows", right, 3, "", t)
b.add("button", right, 2, "Delete", t)
out = pathlib.Path("apps/crud"); out.mkdir(parents=True, exist_ok=True)
(out / "main.records").write_text(gen.check(b.recs).stream())
if not (out / "members.csv").exists():
    (out / "members.csv").write_text("First name,Last name,Phone,Email,Joined,Active,Level,Notes\nAda,Brooks,555-0101,ada@example.com,2026-01-04,yes,Gold,Founder\nLuis,Ortega,555-0102,luis@example.com,2026-03-11,no,Basic,\n")
(out / "data.dsn").write_text("members.csv\n")
print(len(b.recs), "records")
