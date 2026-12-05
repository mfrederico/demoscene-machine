"""Training material for UI records: a request in plain words, and the records that answer it.

Every page is one to three blocks (a form, a grid of cards, a list, a dialog, a hero, a settings
panel, a profile) with randomly chosen contents. The request states everything that appears on the
page, so there is exactly one right answer and it can be scored.

    python ui/ui_gen.py --show 3        # print a request and its records
    python ui/ui_gen.py --gallery 12    # write ui/out/gallery.html with 12 expanded pages
"""
import argparse
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import uilib as ui  # noqa: E402

BRANDS = ["Acme", "Northwind", "Lumen", "Foxglove", "Tidewater", "Basalt", "Quill", "Harbor", "Juniper", "Monarch"]
FIELDS = [("Email", 1), ("Password", 2), ("Full name", 0), ("Username", 0), ("Phone", 0), ("Age", 3), ("Company", 0),
          ("Start date", 5), ("City", 0), ("Postcode", 0), ("Search", 4), ("Budget", 3), ("Job title", 0),
          ("Confirm password", 2), ("Website", 0), ("Birthday", 5), ("Quantity", 3), ("Work email", 1)]
AREAS = ["Message", "Notes", "Comments", "Bio", "Feedback", "Address", "Description"]
SELECTS = [("Country", ["France", "Japan", "Brazil", "Canada", "Kenya"]), ("Plan", ["Free", "Team", "Business"]),
           ("Language", ["English", "Spanish", "German", "Hindi"]), ("Role", ["Admin", "Editor", "Viewer"]),
           ("Priority", ["Low", "Medium", "High"]), ("Timezone", ["UTC", "Eastern", "Pacific", "Central Europe"]),
           ("Size", ["Small", "Medium", "Large"]), ("Topic", ["Billing", "Support", "Sales"])]
CHECKS = ["Remember me", "Subscribe to the newsletter", "I accept the terms", "Email me updates", "Keep me signed in",
          "Make this public", "Send a copy to me", "Enable two-factor login", "Show advanced options"]
FORMS = [("Sign in", "Sign in"), ("Create account", "Sign up"), ("Contact us", "Send message"), ("Reset password", "Send link"),
         ("Edit profile", "Save changes"), ("Book a demo", "Request demo"), ("Leave feedback", "Submit"),
         ("Shipping details", "Continue"), ("New project", "Create project"), ("Invite a teammate", "Send invite")]
CANCEL = ["Cancel", "Back", "Not now", "Discard"]
NOTES = ["All fields are required.", "We reply within one working day.", "Your session expired.", "Changes were saved.",
         "This cannot be undone.", "Check your inbox for a code.", "The trial ends in three days.", "Payment failed."]
CARDS = [("Starter", "For side projects", "Free"), ("Team", "For small teams", "Popular"), ("Scale", "For growing companies", "New"),
         ("Notebook", "Lined, 120 pages", "In stock"), ("Desk lamp", "Warm light, dimmable", "Sale"),
         ("Backpack", "Fits a 16 inch laptop", "Low stock"), ("Analytics", "See what people use", "Beta"),
         ("Backups", "Hourly snapshots", "Included"), ("Search", "Find anything fast", "New"),
         ("Priya Nair", "Design lead", "Remote"), ("Tom Okafor", "Backend engineer", "Lagos"), ("Mei Tanaka", "Product manager", "Osaka")]
ACTIONS = ["Choose", "Learn more", "Add to cart", "View", "Open", "Try it", "Details", "Message"]
LISTS = [("Notifications", ["Build finished", "New comment on your post", "Invoice paid", "Password changed", "Weekly report ready"]),
         ("To do", ["Write release notes", "Review pull request", "Book travel", "Renew domain", "Call the bank"]),
         ("Changelog", ["Faster search", "Dark mode", "Fixed export bug", "New keyboard shortcuts"]),
         ("Recent files", ["Budget.xlsx", "Roadmap.pdf", "Logo.svg", "Notes.txt", "Contract.docx"]),
         ("Team", ["Ana owns billing", "Raj owns support", "Lena owns design", "Omar owns infrastructure"])]
LIST_BTN = ["Mark all read", "Add item", "Show more", "Clear list", "Export"]
DIALOGS = [("Delete project?", "All files in this project will be removed.", "Delete", 2),
           ("Sign out?", "You will need your password to come back.", "Sign out", 0),
           ("Publish changes?", "Visitors will see the new version at once.", "Publish", 0),
           ("Remove member?", "They will lose access to every board.", "Remove", 2),
           ("Cancel subscription?", "Your plan stays active until the end of the month.", "Cancel plan", 2)]
HEROES = [("Ship faster with less code", "A toolkit for small teams that build big things."),
          ("Your notes, everywhere", "Write once and read on every device you own."),
          ("Maps that work offline", "Download a region and keep exploring without a signal."),
          ("Meet the quiet inbox", "Only the messages that matter reach you."),
          ("Bookkeeping for humans", "Send invoices and track spending in minutes.")]
NAVLINKS = ["Docs", "Pricing", "Blog", "About", "Support", "Changelog", "Careers"]
SECTIONS = ["Profile", "Notifications", "Privacy", "Billing", "Appearance", "Security"]
PEOPLE = [("Ada Brooks", "AB", "Staff engineer"), ("Luis Ortega", "LO", "Account manager"), ("Hana Sato", "HS", "Researcher"),
          ("Noor Khan", "NK", "Illustrator"), ("Sam Whitlock", "SW", "Support lead")]
TAGS = ["Admin", "Online", "Away", "Verified", "Trial", "Overdue", "Pro", "Guest"]
BTN_V = ["primary", "secondary", "danger", "ghost"]
BADGE_V = ["gray", "green", "amber", "red"]
ALERT_V = ["info", "success", "warning", "error"]
INPUT_V = ["text", "email", "password", "number", "search", "date"]


class Build:
    def __init__(self):
        self.recs = [("page", 0, 0, "")]

    def add(self, name, parent, variant=0, text=""):
        self.recs.append((name, parent, variant, text))
        return len(self.recs) - 1


def b_nav(b, rng):
    dark, brand = rng.random() < 0.5, rng.choice(BRANDS)
    links = rng.sample(NAVLINKS, rng.randint(0, 3))
    n = b.add("nav", 0, int(dark), brand)
    for l in links:
        b.add("link", n, 0, l)
    return f'A {"dark" if dark else "light"} nav bar for "{brand}"' + (f' with links {", ".join(links)}' if links else "") + "."


def b_form(b, rng):
    title, submit = rng.choice(FORMS)
    raised = rng.random() < 0.5
    c = b.add("card", 0, int(raised))
    b.add("heading", c, 1, title)
    d = f'A "{title}" form in a {"raised" if raised else "plain"} card.'
    if rng.random() < 0.35:
        v, note = rng.randrange(4), rng.choice(NOTES)
        b.add("alert", c, v, note)
        d += f' {ALERT_V[v].capitalize()} alert: "{note}"'
    f = b.add("form", c)
    parts = []
    for kind in rng.sample(["input"] * 4 + ["area", "select", "check", "check"], rng.randint(2, 5)):
        if kind == "input":
            name, v = rng.choice(FIELDS)
            b.add("input", f, v, name)
            parts.append(f"{name} ({INPUT_V[v]})")
        elif kind == "area":
            name = rng.choice(AREAS)
            b.add("textarea", f, 0, name)
            parts.append(f"{name} (text area)")
        elif kind == "select":
            name, opts = rng.choice(SELECTS)
            opts = rng.sample(opts, rng.randint(2, len(opts)))
            s = b.add("select", f, 0, name)
            for o in opts:
                b.add("option", s, 0, o)
            parts.append(f"{name} (choice of {', '.join(opts)})")
        else:
            name, on = rng.choice(CHECKS), rng.random() < 0.4
            b.add("checkbox", f, int(on), name)
            parts.append(f"{name} ({'ticked' if on else 'unticked'} checkbox)")
    d += " Fields: " + "; ".join(parts) + "."
    r = b.add("row", f, 2)
    cancel = rng.choice(CANCEL) if rng.random() < 0.5 else None
    if cancel:
        b.add("button", r, 3, cancel)
    v = rng.choice([0, 0, 0, 1])
    b.add("button", r, v, submit)
    return d + (f' Ghost button "{cancel}" and {BTN_V[v]} button "{submit}".' if cancel else f' {BTN_V[v].capitalize()} button "{submit}".')


def b_cards(b, rng):
    n = rng.randint(2, 4)
    items, action, v = rng.sample(CARDS, n), rng.choice(ACTIONS), rng.choice([0, 1, 3])
    badge = rng.choice([None, 0, 1, 2])
    g = b.add("grid", 0, n - 1)
    parts = []
    for name, sub, tag in items:
        c = b.add("card", g, 0)
        b.add("heading", c, 2, name)
        b.add("text", c, 1, sub)
        if badge is not None:
            b.add("badge", c, badge, tag)
        b.add("button", c, v, action)
        parts.append(f'"{name}" - "{sub}"' + (f' - badge "{tag}"' if badge is not None else ""))
    return (f"A {n}-column grid of cards, each with a {BTN_V[v]} button \"{action}\""
            + (f" and a {BADGE_V[badge]} badge" if badge is not None else "") + ": " + "; ".join(parts) + ".")


def b_list(b, rng):
    title, items = rng.choice(LISTS)
    items, divided = rng.sample(items, rng.randint(2, len(items))), rng.random() < 0.5
    s = b.add("stack", 0, 1)
    b.add("heading", s, 1, title)
    l = b.add("list", s, int(divided))
    for i in items:
        b.add("item", l, 0, i)
    d = f'A {"divided" if divided else "plain"} list titled "{title}" with items: {"; ".join(items)}.'
    if rng.random() < 0.5:
        v, label = rng.choice([0, 1, 3]), rng.choice(LIST_BTN)
        b.add("button", s, v, label)
        d += f' Under it a {BTN_V[v]} button "{label}".'
    return d


def b_dialog(b, rng):
    title, body, go, v = rng.choice(DIALOGS)
    cancel = rng.choice(CANCEL)
    c = b.add("card", 0, 1)
    b.add("heading", c, 1, title)
    b.add("text", c, 0, body)
    r = b.add("row", c, 2)
    b.add("button", r, 3, cancel)
    b.add("button", r, v, go)
    return f'A confirm dialog: "{title}" with the text "{body}", a ghost button "{cancel}" and a {BTN_V[v]} button "{go}".'


def b_hero(b, rng):
    head, sub = rng.choice(HEROES)
    s = b.add("stack", 0, 2)
    b.add("heading", s, 0, head)
    b.add("text", s, 1, sub)
    r = b.add("row", s, 0)
    first, second = rng.choice(["Get started", "Start free trial", "Download", "Join the waitlist"]), rng.choice(["See how it works", "Read the docs", "Watch the video"])
    b.add("button", r, 0, first)
    d = f'A hero: big heading "{head}", muted text "{sub}", primary button "{first}"'
    if rng.random() < 0.6:
        b.add("button", r, 1, second)
        d += f', secondary button "{second}"'
    if rng.random() < 0.5:
        alt = rng.choice(["Product screenshot", "Team photo", "App on a phone", "Dashboard preview"])
        b.add("image", s, 0, alt)
        d += f', and a wide image "{alt}"'
    return d + "."


def b_settings(b, rng):
    s = b.add("stack", 0, 2)
    b.add("heading", s, 0, "Settings")
    parts = []
    for name in rng.sample(SECTIONS, rng.randint(2, 3)):
        c = b.add("card", s, 0)
        b.add("heading", c, 2, name)
        if rng.random() < 0.5:
            checks = rng.sample(CHECKS, rng.randint(1, 3))
            state = [rng.random() < 0.5 for _ in checks]
            for t, on in zip(checks, state):
                b.add("checkbox", c, int(on), t)
            parts.append(f'"{name}" with checkboxes ' + ", ".join(f"{t} ({'ticked' if on else 'unticked'})" for t, on in zip(checks, state)))
        else:
            fields = rng.sample(FIELDS, rng.randint(1, 2))
            for t, v in fields:
                b.add("input", c, v, t)
            parts.append(f'"{name}" with inputs ' + ", ".join(f"{t} ({INPUT_V[v]})" for t, v in fields))
    b.add("divider", s)
    b.add("button", s, 0, "Save settings")
    return 'A settings page titled "Settings" with one plain card per section: ' + "; ".join(parts) + '. Then a divider and a primary button "Save settings".'


def b_profile(b, rng):
    name, ini, role = rng.choice(PEOPLE)
    tags, tv = rng.sample(TAGS, rng.randint(1, 3)), rng.randrange(4)
    c = b.add("card", 0, rng.choice([0, 1]))
    raised = b.recs[c][2]
    r = b.add("row", c, 0)
    b.add("avatar", r, 1, ini)
    s = b.add("stack", r, 0)
    b.add("heading", s, 1, name)
    b.add("text", s, 1, role)
    r2 = b.add("row", c, 0)
    for t in tags:
        b.add("badge", r2, tv, t)
    link = rng.choice(["View profile", "Send message", "Edit"])
    b.add("link", c, 0, link)
    return (f'A profile in a {"raised" if raised else "plain"} card: large avatar "{ini}" beside the name "{name}" and the muted role '
            f'"{role}", {BADGE_V[tv]} badges {", ".join(tags)}, and a link "{link}".')


BLOCKS = [b_form, b_form, b_cards, b_list, b_dialog, b_hero, b_settings, b_profile]
JOIN = [" Below that: ", " Then: ", " Under it: ", " Next: "]


def page(seed):
    """-> (request, records). records = [(kind name, parent, variant, text)], record 0 is the page."""
    rng = random.Random(seed)
    while True:
        b, parts = Build(), []
        if rng.random() < 0.4:
            parts.append(b_nav(b, rng))
        for f in rng.sample(BLOCKS, rng.choice([1, 1, 2, 2, 3])):
            parts.append(f(b, rng))
        if len(b.recs) <= 56:
            break
    req = parts[0]
    for p in parts[1:]:
        req += rng.choice(JOIN) + p[0].lower() + p[1:]
    return "Build this page. " + req, b.recs


def listing(recs):
    """The records as the text scaffold writes them: `number: kind parent variant words`."""
    return "".join(f"{i}: {n} {p} {v}{' ' + t if t else ''}\n" for i, (n, p, v, t) in enumerate(recs)) + "END\n"


def check(recs):
    pg = ui.Page()
    for n, p, v, t in recs:
        assert pg.add(ui.KIND[n], p, v) == ui.OK, (n, p, v, t, len(pg.records))
        pg.say(t)
    return pg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=None)
    ap.add_argument("--gallery", type=int, default=0)
    ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args()
    if a.show is not None:
        req, recs = page(a.show)
        print(req + "\n\n" + listing(recs))
    if a.check:
        n = [len(page(s)[1]) for s in range(a.check)]
        for s in range(a.check):
            check(page(s)[1])
        print(f"{a.check} pages valid; records per page min {min(n)} mean {sum(n) / len(n):.1f} max {max(n)}")
    if a.gallery:
        out = pathlib.Path(__file__).resolve().parent / "out"
        out.mkdir(exist_ok=True)
        body = ""
        for s in range(a.gallery):
            req, recs = page(s)
            body += f'<p class="mx-auto mt-10 max-w-3xl px-6 text-xs text-slate-400">{req}</p>\n' + check(recs).html(standalone=False)
        (out / "gallery.html").write_text(ui.render([], True).replace("</body>", body + "</body>"))
        print("wrote", out / "gallery.html")
