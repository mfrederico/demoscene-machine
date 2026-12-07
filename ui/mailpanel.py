"""A mail-style page, written by hand: a list you pick from, a detail pane, filters, row actions.

No model is involved. It shows that the records are enough for a list-and-detail screen:

    python ui/mailpanel.py apps/mail && gui/target/release/records-view apps/mail
    python ui/mailpanel.py apps/mail2 --unwired     # the same page with nothing wired, for /wire in ui/chat.py

The messages live in apps/mail/messages.csv (made here if missing).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import app_gen as gen  # noqa: E402

SEED = """From,Subject,Date,Unread,Folder,Body
Ada Brooks,Quote for the workshop shelving,2026-12-01,yes,Inbox,"Hello, could you send a quote for six bays of shelving, two metres high? We would like them fitted before the end of the month."
Luis Ortega,Delivery moved to Thursday,2026-12-02,yes,Inbox,"The bearings are held up at the depot. New delivery day is Thursday morning. Sorry for the short notice."
Hana Sato,Invoice 1042,2026-12-02,no,Inbox,"Invoice 1042 is attached for last month's maintenance visits. Payment terms are thirty days."
Me,Re: Quote for the workshop shelving,2026-12-03,no,Sent,"Six bays at two metres comes to 1,480 fitted. I can start on the 14th if that suits."
Noor Khan,Spare belts,2026-11-20,no,Archive,"We have four GT2 belts left over from the last job if you want them at cost."
Tom Reed,Site visit on Monday?,2026-12-04,yes,Inbox,"Are you free on Monday at ten to look at the conveyor? It has started slipping under load."
"""


def messages(b):
    t = b.add("table", 0, 0, "Messages")
    f = {n: b.add("field", t, v, n) for n, v in [("From", 0), ("Subject", 0), ("Date", 2), ("Unread", 3), ("Folder", 4), ("Body", 0)]}
    return t, f


def inbox(wired=True):
    b = gen.Build()
    t, f = messages(b)
    if not wired:                                                       # only what is drawn: the controller does the rest
        b.add("heading", 0, 0, "Mail")
        g = b.add("grid", 0, 1)
        left = b.add("card", g, 0)
        folder = b.add("select", left, 0, "Folder")
        for o in ("Inbox", "Sent", "Archive"):
            b.add("option", folder, 0, o)
        b.add("input", left, 4, "Search")
        b.add("checkbox", left, 0, "Unread only")
        b.add("rows", left, 0, "", t)
        right = b.add("card", g, 0)
        b.add("heading", right, 1, "Subject")
        b.add("text", right, 1, "From")
        b.add("text", right, 2, "Date")
        b.add("divider", right, 0)
        b.add("text", right, 0, "Body")
        r = b.add("row", right, 0)
        for v, label in ((1, "Read / unread"), (1, "Archive"), (2, "Delete")):
            b.add("button", r, v, label)
        b.add("button", 0, 0, "compose")
        return b.recs
    b.add("heading", 0, 0, "Mail")
    g = b.add("grid", 0, 1)
    left = b.add("card", g, 0)
    folder = b.add("select", left, 0, "Folder", f["Folder"])            # outside a form: narrows the list
    opts = {o: b.add("option", folder, 0, o) for o in ("Inbox", "Sent", "Archive")}
    b.add("input", left, 4, "Search", t)
    b.add("checkbox", left, 0, "Unread only", f["Unread"])
    b.add("rows", left, 3, "", t)                                       # pick a row; first three fields
    right = b.add("card", g, 0)
    b.add("heading", right, 1, "", f["Subject"])                        # fields of the picked row
    b.add("text", right, 1, "", f["From"])
    b.add("text", right, 2, "", f["Date"])
    b.add("divider", right, 0)
    b.add("text", right, 0, "", f["Body"])
    r = b.add("row", right, 0)
    b.add("button", r, 1, "Read / unread", f["Unread"])                 # flips a yes/no
    b.add("button", r, 1, "Archive", opts["Archive"])                   # sets a choice
    b.add("button", r, 2, "Delete", t)                                  # deletes the row
    b.add("button", 0, 0, "compose")                                    # named after a page: opens it
    return b.recs


def compose():
    b = gen.Build()
    t, f = messages(b)
    b.add("heading", 0, 0, "New message")
    c = b.add("card", 0, 0)
    form = b.add("form", c, 0, "", t)
    b.add("input", form, 0, "From", f["From"])
    b.add("input", form, 0, "Subject", f["Subject"])
    b.add("input", form, 5, "Date", f["Date"])
    s = b.add("select", form, 0, "Folder", f["Folder"])
    for o in ("Sent", "Inbox", "Archive"):
        b.add("option", s, 0, o)
    b.add("textarea", form, 0, "Body", f["Body"])
    b.add("save", b.add("row", form, 2), 0, "Send", form)
    b.add("button", 0, 3, "main")
    return b.recs


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    out = pathlib.Path(args[0] if args else "apps/mail")
    out.mkdir(parents=True, exist_ok=True)
    for name, recs in (("main", inbox("--unwired" not in sys.argv)), ("compose", compose())):
        (out / f"{name}.records").write_text(gen.check(recs).stream())
        print(f"{len(recs)} records -> {out}/{name}.records")
    if not (out / "messages.csv").exists():
        (out / "messages.csv").write_text(SEED)
    (out / "data.dsn").write_text("messages.csv\n")
