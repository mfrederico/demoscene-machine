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

NAMED = ["{T}: {a}", "{T} - {a}", "{T}. {a}", "For {t}: {a}", "Call it {T}. {a}", "{a} Call that one {T}.", "{a} (name it {T})"]
LISTED = ["{T}: {l}", "{t} with {l}", "{T} ({l})", "a table of {t}: {l}", "{t} - {l}", "{T} has {l}", "keep {t}: {l}", "for {t} I need {l}"]
LEAD = ["", "", "", "I need a few things. ", "Here's what the app keeps. ", "Data for the app: ", "The app should store this. ", "We need to keep track of the following. "]
JOIN = [" ", " ", "\n", " Also, ", " Then ", " And ", "\n\n"]
LINKS = ["Each {ob} belongs to a {oa}.", "Every {ob} has a {oa}.", "{B} are linked to {A}.", "A {oa} can have many {b}.", "each {ob} is for one {oa}",
         "{b} point to {a}", "link {b} to {a}", "a {ob} is always for a {oa}", "One {oa}, many {b}."]
HINT = {"number": ["number", "a number"], "date": ["date", "a date"], "yes/no": ["yes/no", "yes or no", "tick box"], "text": ["text"]}


def worded(rng, x):
    """A field as a person would list it: its name, the choices if it is a choice, sometimes its type."""
    s = x["name"].lower() if rng.random() < 0.8 else x["name"]
    if x["type"] == "choice":
        o = x["options"]
        return s + " (" + ", ".join(o[:-1]) + rng.choice([" or ", ", ", " / "]) + o[-1] + ")"
    return s + (f" ({rng.choice(HINT[x['type']])})" if rng.random() < 0.3 else "")


def example(rng, held=False, told=False):
    """-> (request, records), and with told=True also whether the request says what every table is called."""
    gen.NATURAL = gen.NATURAL or gen.load_natural()
    pool = gen.NATURAL[int(held)]
    while True:
        ds = rng.sample(pool, rng.choice([1, 1, 2, 2, 2, 3, 3, 4]))
        b, said, tabs, all_named = gen.Build(), [], [], True
        for d in ds:
            spec = {x["name"]: x for x in d["fields"]}
            if rng.random() < 0.45:                              # the fields listed plainly
                names = rng.sample(list(spec), rng.randint(2, min(6, len(spec))))
                l = [worded(rng, spec[n]) for n in names]
                said.append(rng.choice(LISTED).format(T=d["table"], t=d["table"].lower(), l=", ".join(l[:-1]) + rng.choice([" and ", ", "]) + l[-1]))
            else:                                                # a person's own sentence about it
                a = rng.choice(d["asks"])
                names = a["fields"]
                if rng.random() < 0.7:
                    said.append(rng.choice(NAMED).format(T=d["table"], t=d["table"].lower(), a=a["text"]))
                else:
                    said.append(a["text"])
                    all_named = False
            t = b.add("table", 0, 0, d["table"])
            tabs.append((t, d))
            for n in names:
                x = spec[n]
                f = b.add("field", t, gen.TYPES[x["type"]], n)
                for o in x.get("options", []) if x["type"] == "choice" else []:
                    b.add("option", f, 0, o)
        links = []
        if len(tabs) > 1 and rng.random() < 0.6:
            for _ in range(rng.choice([1, 1, 2])):
                (ta, da), (tb, db) = rng.sample(tabs, 2)
                if (ta, tb) in links or (tb, ta) in links:
                    continue
                links.append((ta, tb))
                said.append(rng.choice(LINKS).format(A=da["table"], a=da["table"].lower(), B=db["table"], b=db["table"].lower(), oa=da["one"], ob=db["one"]))
                b.add("field", tb, al.LINK, da["one"].capitalize(), ta)      # after every table: a link may point at a later one
        if len(b.recs) > 60:
            continue
        req = rng.choice(LEAD) + said[0]
        for s in said[1:]:
            req += rng.choice(JOIN) + s
        return (req, b.recs, all_named) if told else (req, b.recs)


if __name__ == "__main__":
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    n = [len(gen.check(example(random.Random(s))[1]).records) for s in range(3000)]
    print(f"3000 examples valid; records min {min(n)} mean {sum(n) / len(n):.1f} max {max(n)}")
    for _ in range(4):
        req, recs = example(rng)
        print("\n" + req + "\n" + gen.listing(recs), end="")
