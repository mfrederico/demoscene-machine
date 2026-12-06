"""Training material for building an app over several turns (ui/chat.py).

Three things a single-request model cannot do:

  menus     "a page with three links to page1, page 2 and page 3": a page that is only navigation.
            A link's words are the name of the page it opens, exactly as the person wrote it.
  pieces    "two large buttons, 1 that is "accounts" and the other is "settings"": a page of a few
            named things (buttons, a title, a line of text, links), no data. A button's words are
            what the person wrote; a button named after a page opens it, like a link.
  turns     a request followed by "also the supplier" or "drop the notes": the lines are joined
            with newlines and the page is built again with the field added or removed.
  context   pages of one app share data. The shell tells the model what the app already keeps
            ("The app keeps: Parts (Part, text; Count, number)."), and a request such as "a page
            that lists the parts" is answered with that table's own fields, not invented ones.
            The same line is how a CSV file or an SQLite table is handed over.

    python ui/chat_gen.py 5        # print five examples
"""
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import app_gen as gen  # noqa: E402

NAMES = ["page1", "page 2", "page 3", "page2", "page3", "page 1", "home", "about", "settings", "help", "reports", "orders", "customers",
         "stock", "staff", "contact", "prices", "calendar", "inbox", "search", "dashboard", "invoices", "projects", "tasks", "notes",
         "kitchen sink", "admin", "profile", "history", "archive", "team", "news", "faq", "downloads", "gallery", "bookings", "map"]
COUNT = {2: ["2", "two", "a couple of"], 3: ["3", "three"], 4: ["4", "four"], 5: ["5", "five"], 6: ["6", "six"]}
TITLES = ["Welcome", "Home", "Start here", "Main menu", "Where to?", "Workshop", "Back office", "Front desk", "The shop", "Our club", "Control room"]
INTROS = ["Pick where you want to go.", "Everything in one place.", "Choose a section to begin.", "This is the starting point.", "All the tools we use day to day."]
MENU = ["build a page here that has {n} links to {l}", "a page with {n} links: {l}", "make a menu with links to {l}", "links to {l}",
        "I want a page that links to {l}", "this page should just link to {l}", "a home page with {n} links to {l}", "add links to {l}",
        "build a page that has links to {l}", "menu page - {l}", "Create a page with {n} links, to {l}.", "just {n} links here: {l}",
        "put links to {l} on this page", "navigation page linking to {l}", "can you make this a page with links to {l}?"]
STYLE = {"nav": [" in a nav bar", ", as a nav bar", " across the top in a bar"], "cards": [" as cards", ", one card each", " in a grid of cards"], "list": [""]}
TITLED = [' titled "{t}"', ' called "{t}"', ' with the heading "{t}"', ', title it "{t}"']
INTRO = [' and the text "{i}"', ' with a line saying "{i}"', '. Under the title put "{i}"']


def listed(rng, names):
    return (", ".join(names[:-1]) + rng.choice([" and ", ", ", ", and "]) + names[-1]) if len(names) > 1 else names[0]


def tables(rng, held=False):
    gen.NATURAL = gen.NATURAL or gen.load_natural()
    return gen.NATURAL[int(held)]


def menu(rng, held=False):
    names = rng.sample(NAMES + [d["table"].lower() for d in rng.sample(tables(rng, held), 6)], rng.randint(2, 6))
    if rng.random() < 0.3:
        names = [n.title() if rng.random() < 0.7 else n for n in names]
    style = rng.choice(["list", "list", "list", "nav", "cards"])
    title = rng.choice(TITLES) if rng.random() < 0.45 else None
    intro = rng.choice(INTROS) if title and style != "nav" and rng.random() < 0.4 else None
    n = rng.choice(COUNT[len(names)]) if rng.random() < 0.6 else ""
    req = rng.choice(MENU).format(n=n, l=listed(rng, names)).replace("  ", " ").replace(" :", ":")
    req = req.replace(" links", " links" + rng.choice(STYLE[style]), 1) if style != "list" and " links" in req else req + rng.choice(STYLE[style]).lstrip(",")
    if title:
        req += rng.choice(TITLED).format(t=title)
    if intro:
        req += rng.choice(INTRO).format(i=intro)
    b = gen.Build()
    if style == "nav":
        box = b.add("nav", 0, 0, title or "Menu")
    else:
        if title:
            b.add("heading", 0, 0, title)
        if intro:
            b.add("text", 0, 1, intro)
        box = b.add("stack", 0, 1) if style == "list" else b.add("grid", 0, min(len(names), 4) - 1)
    for name in names:
        b.add("link", b.add("card", box, 0) if style == "cards" else box, 0, name)
    return req, b.recs


SIZE = ["large ", "big ", "great big ", "huge ", "large "]
LOOK = {0: ["", "", "", "primary ", "main "], 1: ["secondary ", "outline ", "white "], 2: ["red ", "danger "], 3: ["plain ", "ghost ", "subtle "]}
BUTTONS = {1: ["a {s}button that says {l}", "one {s}button: {l}", "a {s}button for {l}", "just a {s}button labelled {l}", "a {s}{l} button"],
           2: ["{n} {s}buttons, 1 that is {a} and the other is {b}", "{n} {s}buttons, one that says {a} and one that says {b}",
               "one {s}button for {a} and another for {b}", "a {s}{a} button and a {s}{b} button"],
           0: ["{n} {s}buttons: {l}", "{s}buttons for {l}", "{n} {s}buttons labelled {l}", "{s}buttons called {l}", "{n} {s}buttons, {l}",
               "{s}buttons: {l}", "{n} {s}buttons that say {l}", "{n} {s}buttons - {l}"]}
LEAD = ["", "", "", "I want ", "build a page with ", "a page with ", "give me ", "put ", "make ", "this page has ", "can I have "]
WORDS = ["Sign in", "Sign up", "Get started", "Continue", "Cancel", "Delete", "Save", "Back", "Next", "Open", "Close", "Start", "Stop", "Go", "Buy now",
         "Learn more", "Contact us", "Log out", "New order", "Add customer", "Export", "Import", "Refresh", "Print", "Share", "Yes", "No", "OK", "Retry"]
TITLE2 = ["a title {t}", "a heading that says {t}", "the heading {t}", "{t} as the title", "a big heading {t}"]
TEXT2 = ["a line of text saying {i}", "the text {i}", "some text: {i}", "a sentence that says {i}"]
LINK2 = ["a link to {l}", "links to {l}", "a link that says {l}"]


def pieces(rng, held=False):
    """A page of a few named things in ordinary words: buttons above all, perhaps a title, a line of text, links."""
    q = rng.choice(['"{}"', '"{}"', "{}", "'{}'"]).format if rng.random() < 0.8 else "{}".format
    pool = NAMES + WORDS + [d["table"].lower() for d in rng.sample(tables(rng, held), 6)]
    k = rng.choice([1, 2, 2, 2, 3, 3, 4])
    names = [n if rng.random() < 0.6 else n.capitalize() for n in rng.sample(pool, k)]
    large, look = rng.random() < 0.45, rng.choice([0, 0, 0, 0, 1, 2, 3])
    s = (rng.choice(SIZE) if large else "") + rng.choice(LOOK[look])
    n = rng.choice(COUNT.get(k, ["1", "one"]))
    bank = BUTTONS[k] if k <= 2 and rng.random() < 0.7 else BUTTONS[0]
    said = [rng.choice(bank).format(n=n, s=s, l=listed(rng, [q(x) for x in names]), a=q(names[0]), b=q(names[-1]))]
    title = rng.choice(TITLES) if rng.random() < 0.35 else None
    intro = rng.choice(INTROS) if rng.random() < 0.25 else None
    links = rng.sample(NAMES, rng.choice([1, 2])) if rng.random() < 0.2 else []
    after = []
    if intro:
        (said if rng.random() < 0.5 else after).insert(0, rng.choice(TEXT2).format(i='"' + intro + '"'))
    if title:
        said.insert(0, rng.choice(TITLE2).format(t='"' + title + '"'))
    if links:
        after.append((LINK2[1] if len(links) > 1 else rng.choice(LINK2[::2])).format(l=listed(rng, links)))
    parts = said + after
    req = rng.choice(LEAD) + (", ".join(parts[:-1]) + rng.choice([" and ", ", then ", ", and "]) + parts[-1] if len(parts) > 1 else parts[0])
    b = gen.Build()                                          # always in this order: title, text, buttons, links
    if title:
        b.add("heading", 0, 0, title)
    if intro:
        b.add("text", 0, 1, intro)
    r = b.add("row", 0, 0)
    for name in names:
        b.add("button", r, look + 4 * large, name)
    if links:
        r = b.add("row", 0, 0)
        for l in links:
            b.add("link", r, 0, l)
    return req, b.recs


ALSO = ["also {x}", "add {x} too", "I also need the {x}", "can you add {x}?", "one more thing: {x}", "plus {x}", "and {x}", "add {x}", "oh and the {x} as well"]
DROP = ["drop the {x}", "no need for {x}", "remove {x}", "take {x} out", "actually I don't need the {x}", "lose the {x}", "without {x} please"]


def phrase(rng, f):
    x = f["name"].lower()
    return x + (" (" + rng.choice(["", "one of "]) + listed(rng, f["options"]) + ")" if f["type"] == "choice" else "")


def turns(rng, held=False):
    """A request that names fields, then one or two more lines that add or remove one."""
    while True:
        d = rng.choice(tables(rng, held))
        a = rng.choice(d["asks"])
        spec = {x["name"]: x for x in d["fields"]}
        fields, lines = list(a["fields"]), [a["text"]]
        for _ in range(rng.choice([1, 1, 2])):
            spare = [n for n in spec if n not in fields]
            if spare and (len(fields) < 3 or rng.random() < 0.7):
                n = rng.choice(spare)
                fields.append(n)
                lines.append(rng.choice(ALSO).format(x=phrase(rng, spec[n])))
            elif len(fields) >= 3:
                n = rng.choice(fields)
                fields.remove(n)
                lines.append(rng.choice(DROP).format(x=n.lower()))
        if len(lines) > 1:
            return "\n".join(lines), gen.natural(d, fields)


SHOW = ["a page that lists all the {t}", "show all the {t}", "list the {t} here", "just the list of {t}", "this page shows the {t}", "display the {t}",
        "I want to see all {t} on this page", "a read-only list of {t}", "table of {t}"]
ENTER = ["a page to add a {o}", "a form for adding {t}", "this is where you enter a new {o}", "entry form for {t}", "let people add a {o} here",
         "new {o} form", "a page for logging a {o}"]
TOTALS = ["totals for {t}", "a summary of the {t}", "just the figures for {t}", "numbers for {t} at a glance", "a dashboard for {t}"]
BOTH = ["everything for {t}: add them and see them", "manage the {t} here", "a full {t} page", "add and list {t}"]


def keeps(ds):
    """The line that tells the model what the app already keeps (also how a CSV or SQLite table is handed over)."""
    one = lambda x: x["name"] + ", " + (x["type"] if x["type"] != "choice" else "choice of " + "/".join(x["options"])) + (" long" if x.get("long") else "")
    return "The app keeps: " + " ".join(f"{d['table']} ({'; '.join(one(x) for x in d['fields'])})." for d in ds)


def view(d, what):
    """A page over a table the app already has: its own fields, in its own order."""
    b = gen.Build()
    fields = [(x["name"], gen.TYPES[x["type"]], x["options"]) if x["type"] == "choice" else
              (x["name"], gen.T, None, True) if x.get("long") and x["type"] == "text" else (x["name"], gen.TYPES[x["type"]]) for x in d["fields"]]
    t = b.add("table", 0, 0, d["table"])
    ids = [b.add("field", t, f[1], f[0]) for f in fields]
    b.add("heading", 0, 0, d["table"])
    if what in ("totals", "both"):
        stats = [(0, t, f"Total {d['table'].lower()}")]
        for x, i in zip(d["fields"], ids):
            if x["type"] == "number" and x.get("figure") in ("sum", "average") and len(stats) < 4:
                stats.append((1, i, f"Total {x['name'].lower()}") if x["figure"] == "sum" else (2, i, f"Average {x['name'].lower()}"))
        g = b.add("grid", 0, len(stats) - 1)
        for v, r, label in stats:
            b.add("stat", b.add("card", g, 0), v, label, r)
    if what in ("enter", "both"):
        c = b.add("card", 0, 0)
        b.add("heading", c, 1, f"Add {d['one']}")
        form = b.add("form", c, 0, "", t)
        for f, i in zip(fields, ids):
            gen.control(b, form, f, i)
        b.add("save", b.add("row", form, 2), 0, f"Add {d['one']}", form)
    if what in ("show", "both"):
        c = b.add("card", 0, 0)
        b.add("rows", c, int(what == "both"), "", t)
    return b.recs


def context(rng, held=False):
    while True:
        ds = rng.sample(tables(rng, held), rng.choice([1, 1, 2, 3]))
        ds = [dict(d, fields=rng.sample(d["fields"], rng.randint(2, min(6, len(d["fields"]))))) for d in ds]   # as a file would have them: any subset, any order
        d = rng.choice(ds)
        what = rng.choice(["show", "show", "enter", "enter", "totals", "both"])
        bank = dict(show=SHOW, enter=ENTER, totals=TOTALS, both=BOTH)[what]
        req = keeps(ds) + "\n" + rng.choice(bank).format(t=d["table"].lower(), o=d["one"])
        recs = view(d, what)
        if len(recs) <= 60:
            return req, recs


def example(rng, held=False):
    return rng.choice([menu, turns, turns, context, context, pieces, pieces])(rng, held)


if __name__ == "__main__":
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    n = [len(gen.check(example(random.Random(s))[1]).records) for s in range(3000)]
    print(f"3000 examples valid; records min {min(n)} mean {sum(n) / len(n):.1f} max {max(n)}")
    for f in (pieces, pieces, pieces, pieces, pieces, pieces):
        req, recs = f(rng)
        print("\n" + req + "\n" + gen.listing(recs), end="")
