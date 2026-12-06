"""Training material for the data-model specialist: a description in ordinary words -> tables and fields.

The specialist draws nothing. Its records are only

    table     words = the name
    field     under its table: text, number, date, yes/no, choice, or link (ref = the table it points into)
    option    under a choice field: one of the choices

so an app's data is decided once, in one place, and every page is then built over it
(ui/chat_gen.py: "The app keeps: ..."). Links are fired last, after every table exists.

    python ui/model_gen.py 4        # print four examples
"""
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import app_gen as gen  # noqa: E402
import applib as al  # noqa: E402
import dsn  # noqa: E402

NAMED = ["{T}: {a}", "{T} - {a}", "{T}. {a}", "For {t}: {a}", "Call it {T}. {a}", "{a} Call that one {T}.", "{a} (name it {T})"]
LISTED = ["{T}: {l}", "{t} with {l}", "{T} ({l})", "a table of {t}: {l}", "{t} - {l}", "{T} has {l}", "keep {t}: {l}", "for {t} I need {l}"]
LEAD = ["", "", "", "I need a few things. ", "Here's what the app keeps. ", "Data for the app: ", "The app should store this. ", "We need to keep track of the following. "]
JOIN = [" ", " ", "\n", " Also, ", " Then ", " And ", "\n\n"]
LINKS = ["Each {ob} belongs to a {oa}.", "Every {ob} has a {oa}.", "{B} are linked to {A}.", "A {oa} can have many {b}.", "each {ob} is for one {oa}",
         "{b} point to {a}", "link {b} to {a}", "a {ob} is always for a {oa}", "One {oa}, many {b}."]
HINT = {"number": ["number", "a number"], "date": ["date", "a date"], "yes/no": ["yes/no", "yes or no", "tick box"], "text": ["text"]}


def worded(rng, x):
    """A field as a person would list it: its name, the choices if it is a choice, sometimes its type."""
    s = x["shown"]
    if x["type"] == "choice":
        o = x["options"]
        return s + " (" + ", ".join(o[:-1]) + rng.choice([" or ", ", ", " / "]) + o[-1] + ")"
    return s + (f" ({rng.choice(HINT[x['type']])})" if rng.random() < 0.3 else "")


EXTRA = ["customers", "orders", "invoices", "products", "suppliers", "staff", "projects", "tasks", "tickets", "bookings", "rooms", "members", "payments", "items",
         "visits", "events", "courses", "students", "patients", "vehicles", "assets", "leads", "contacts", "shipments", "returns", "accounts", "notes", "jobs"]
POOL = {}


def pool(held):
    """Words for made-up table names and every field there is, so a name has to be copied from the request, not recalled."""
    if held not in POOL:
        ds = gen.NATURAL[int(held)]
        words = sorted({w.lower() for d in ds for w in d["table"].split() if w.isalpha() and len(w) > 2})
        POOL[held] = (words + EXTRA, [x for d in ds for x in d["fields"]])
    return POOL[held]


def example(rng, held=False, told=False):
    """-> (request, records), and with told=True also whether the request says what every table is called.

    The rule for names: a table or field is called what the request calls it, first letter capital."""
    gen.NATURAL = gen.NATURAL or gen.load_natural()
    words, every = pool(held)
    cap = lambda x: x[:1].upper() + x[1:]
    while True:
        ds = rng.sample(gen.NATURAL[int(held)], rng.choice([1, 1, 2, 2, 2, 3, 3, 4]))
        b, said, tabs, all_named = gen.Build(), [], [], True
        for d in ds:
            spec = {x["name"]: x for x in d["fields"]}
            # most tables get a made-up name; the writer's own name is kept for the rest
            shown = d["table"] if rng.random() < 0.35 else " ".join(rng.sample(words, rng.choice([1, 1, 2])))
            shown = shown.lower() if rng.random() < 0.6 else cap(shown)
            one = d["one"] if shown.lower() == d["table"].lower() else dsn.singular(shown)
            if rng.random() < 0.55:                              # the fields listed plainly
                if rng.random() < 0.5:                           # ...and any fields at all, not the ones that usually go together
                    got, spec = {}, {}
                    for x in rng.sample(every, 8):
                        got.setdefault(x["name"].lower(), x)
                    spec = {x["name"]: x for x in got.values()}
                names = rng.sample(list(spec), rng.randint(2, min(6, len(spec))))
                # a field is called what the request calls it, first letter capital
                spec = {n: dict(spec[n], shown=n.lower() if rng.random() < 0.8 else n) for n in names}
                l = [worded(rng, spec[n]) for n in names]
                spec = {cap(x["shown"]): x for x in spec.values()}
                names = list(spec)
                said.append(rng.choice(LISTED).format(T=shown, t=shown, l=", ".join(l[:-1]) + rng.choice([" and ", ", "]) + l[-1]))
                name = cap(shown)
            else:                                                # a person's own sentence about it
                a = rng.choice(d["asks"])
                names = a["fields"]
                if rng.random() < 0.75:
                    said.append(rng.choice(NAMED).format(T=shown, t=shown, a=a["text"]))
                    name = cap(shown)
                else:
                    said.append(a["text"])
                    name, one, all_named = d["table"], d["one"], False
            t = b.add("table", 0, 0, name)
            tabs.append((t, name, one))
            for n in names:
                x = spec[n]
                f = b.add("field", t, gen.TYPES[x["type"]], n)
                for o in x.get("options", []) if x["type"] == "choice" else []:
                    b.add("option", f, 0, o)
        links = []
        if len(tabs) > 1 and rng.random() < 0.6:
            for _ in range(rng.choice([1, 1, 2])):
                (ta, na, oa), (tb, nb, ob) = rng.sample(tabs, 2)
                if (ta, tb) in links or (tb, ta) in links:
                    continue
                links.append((ta, tb))
                said.append(rng.choice(LINKS).format(A=na, a=na.lower(), B=nb, b=nb.lower(), oa=oa, ob=ob))
                b.add("field", tb, al.LINK, cap(oa), ta)             # after every table: a link may point at a later one
        if len(b.recs) > 60 or len({n.lower() for _, n, _ in tabs}) < len(tabs):
            continue
        req = rng.choice(LEAD) + said[0]
        for x in said[1:]:
            req += rng.choice(JOIN) + x
        return (req, b.recs, all_named) if told else (req, b.recs)


if __name__ == "__main__":
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    n = [len(gen.check(example(random.Random(s))[1]).records) for s in range(3000)]
    print(f"3000 examples valid; records min {min(n)} mean {sum(n) / len(n):.1f} max {max(n)}")
    for _ in range(4):
        req, recs = example(rng)
        print("\n" + req + "\n" + gen.listing(recs), end="")
