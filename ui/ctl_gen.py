"""Training material for the controller specialist: a page with nothing wired, and what it should do -> wires.

The page is a list-and-detail screen as the page model or a person would lay it out: a table, a
list of its rows, maybe a search box, dropdowns and tick boxes above the list, headings and lines
of text waiting to show a picked row, and a row of buttons. Nothing does anything yet. The request
says what should happen, in ordinary words and in any order, and the answer is one wire
(ui/ctllib.py) per component that does something, in the order the components come on the page.

The rules a request is read by:

    a component is named by its label ("the Archive button") or by what it is ("the search box")
    a heading or line of text labelled with a field's name shows that field of the picked row
    anything that acts on "the picked one" means the list lets a row be picked, said or not
    what is not asked for stays unwired; "make it all work" wires everything whose label says what it is for
    another page of the app is named by its name: "clicking an order opens the details page"

Some pages have no list at all: they are the page a list on another page opens, and only show and
act on the row that was picked there.

    python ui/ctl_gen.py 4        # print four examples
"""
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import app_gen as gen  # noqa: E402
import applib as al  # noqa: E402
import ctllib as cl  # noqa: E402
import model_gen  # noqa: E402

TITLE = ["{T}", "{T}", "All {t}", "{T} desk", "Your {t}", "{T} board"]
INTRO = ["Pick one from the list to see it.", "Everything in one place.", "Use the filters to narrow the list.", "Changes are saved as you make them."]
SEARCH = ["Search", "Search", "Find", "Search {t}", "Look up", "Filter"]
ONLY = ["{F} only", "Only {f}", "{F}", "Just {f}"]
GENERIC = ["Details", "Selected", "Nothing picked", "Info", "Summary"]
EMPTY = ["Pick a {o} to see it here.", "Nothing selected yet.", "Choose a {o} on the left."]
TOGGLE = ["Mark {f}", "Toggle {f}", "{F} / not {f}", "{F}", "Flip {f}"]
SET = ["{O}", "Mark as {o}", "Move to {o}", "Set {o}", "{O}"]
DELETE = ["Delete", "Remove", "Delete {o}", "Remove {o}"]
PAGES = ["main", "home", "list", "details", "detail", "edit", "view", "orders", "customers", "settings", "help", "reports", "compose", "new", "inbox",
         "overview", "page2", "search", "archive", "dashboard"]
OPEN = ["clicking a {o} opens the {P} page", "picking a row goes to {P}", "open {P} for the {o} I click", "when I pick a {o} take me to the {P} page",
        "selecting a {o} opens {P}", "a click on a row opens the {P} page about that {o}"]
THEN = ["after saving go to {P}", "once a {o} is added open the {P} page", "saving takes me to {P}", "when the form is saved show the {P} page",
        "go back to {P} after adding a {o}"]
EDIT = ["clicking a {o} loads it into the form for editing", "picking a {o} fills the form so I can edit it", "the form edits the picked {o}",
        "let me edit a {o} by clicking it in the list", "when a {o} is picked the form holds it and saving updates it", "click a row to edit it in the form",
        "if I click a record in the list it loads for edit", "I want to change a {o}: pick it, edit it in the form, save", "saving the form updates the picked {o}"]
EDIT_SOLO = ["the form edits the picked {o}", "this form changes the {o} that was picked", "saving updates the picked {o}", "load the picked {o} into the form for editing"]
SAVE = ["Add {o}", "Add {o}", "Save", "Save {o}", "Update", "Save changes", "Submit"]
ABOUT = ["this page shows the picked {o}", "this page is about the {o} that was picked", "show the {o} picked on the other page", "everything here is about the selected {o}"]
OTHER = ["Back", "main", "compose", "help", "Print", "Export", "Refresh", "settings", "Close"]

LEAD = ["", "", "", "", "Wire this page up. ", "Here is what it should do. ", "Make it work like this: ", "Now the behaviour. "]
JOIN = [". ", ". ", "; ", "\n", ". Also ", ". And "]
ALL = ["make it all work", "wire everything up", "make everything on this page work", "hook it all up", "everything should do what it says",
       "make the whole page work"]
PICK = ["clicking a {o} picks it", "let me click a row to select it", "selecting a {o} in the list shows it", "click a {o} to open it", "rows can be picked",
        "I want to pick a {o} from the list", "the list is clickable"]
SHORT = ["the list only needs the first three columns", "keep the list short: first three fields only", "show just three columns in the list",
         "only the first three fields in the list"]
EACH = ["put a delete button on every row", "each row gets its own delete button", "let me delete {t} straight from the list", "a delete button per row"]
PANE = ["the detail pane shows the picked {o}", "fill in the details when a {o} is picked", "show the picked {o} beside the list", "the headings and text show the selected {o}",
        "show whichever {o} I picked"]
SOME = ["show the picked {o}'s {l}", "the detail shows {l} of the selected {o}", "when a {o} is picked show its {l}", "display the {l} of the picked {o}"]
SHOW = ["show the {f} of the picked {o}", "the {F} {w} shows the picked {o}'s {f}", "the {w} labelled {F} shows the selected {o}'s {f}", "put the picked {o}'s {f} in the {F} {w}"]
SHOW_G = ['the "{L}" {w} shows the {f} of the picked {o}', "the {L} {w} shows the selected {o}'s {f}", 'put the picked {o}\'s {f} in the "{L}" {w}']
FIND = ["the search box searches {t}", "typing in {L} filters the list", "make {L} search the {t}", "search should work", "the {L} box searches the {t}",
        "let me search {t} by typing"]
FILTER = ["the {L} dropdown filters by {f}", "choosing a {f} narrows the list", "filter the list by {f}", "the {L} dropdown picks which {f} to show",
          "let me narrow the list to one {f}"]
FILTER_G = ['the "{L}" dropdown filters by {f}', "the {L} dropdown narrows the list by {f}", 'use the "{L}" dropdown to pick which {f} to show']
TICK = ["ticking {L} shows only the {f} ones", "the {L} box filters the list to {f} {t}", "the {L} tick box hides the rest", "when {L} is ticked only show {f} {t}"]
FLIP = ["the {L} button flips {f} on the picked {o}", "{L} toggles {f}", "pressing {L} marks the selected {o} {f} or not", "the {L} button switches {f} on and off for the picked {o}"]
PUT = ["{L} sets the {f} to {O}", "the {L} button moves the picked {o} to {O}", "{L} marks it {O}", "pressing {L} changes the {f} of the picked {o} to {O}"]
KILL = ["{L} deletes the picked {o}", "the {L} button removes the selected {o}", "{L} should delete it", "pressing {L} gets rid of the picked {o}"]
WORD = {"heading": ["heading", "title", "heading"], "text": ["text", "line", "text"]}


def table(rng, held):
    """A table to build the page over: a writer's own fields, or any fields at all."""
    gen.NATURAL = gen.NATURAL or gen.load_natural()
    ds = gen.NATURAL[int(held)]
    d = rng.choice(ds)
    if rng.random() < 0.45:
        got = {}
        for x in rng.sample([x for e in ds for x in e["fields"]], 12):
            got.setdefault(x["name"].lower(), x)
        fields = list(got.values())[:rng.randint(3, 6)]
    else:
        fields = rng.sample(d["fields"], rng.randint(min(3, len(d["fields"])), min(6, len(d["fields"]))))
    for ty in ("choice", "yes/no"):                          # most pages have something to filter by and to set
        if not any(x["type"] == ty for x in fields) and rng.random() < 0.5:
            x = rng.choice([x for e in ds for x in e["fields"] if x["type"] == ty])
            if x["name"].lower() not in [y["name"].lower() for y in fields]:
                fields[rng.randrange(len(fields))] = x
    return d["table"], d["one"], fields


def form(b, at, t, one, fields, fid, rng=None):
    """An entry form: its controls belong to it and are not the controller's to wire."""
    c = b.add("card", at, 0)
    label = rng.choice(SAVE).format(o=one) if rng else f"Add {one}"
    b.add("heading", c, 1, f"Add {one}" if label.startswith("Add") or rng.random() < 0.3 else rng.choice([one.capitalize(), f"Edit {one}", f"{one.capitalize()} details"]))
    f = b.add("form", c, 0, "", t)
    for x in fields:
        ty = gen.TYPES[x["type"]]
        gen.control(b, f, (x["name"], ty, x["options"]) if ty == gen.C else (x["name"], ty), fid[x["name"]])
    r = b.add("row", f, 2)
    b.add("save", r, 0, label, f)
    if rng and rng.random() < 0.25:                          # a plain button in the form: it only clears it
        b.add("button", r, 3, rng.choice(["New", "Clear", "Cancel", "Reset"]))
    return f


def example(rng, held=False):
    """-> (request, the page with nothing wired, wires [(kind name, component, variant, ref)], the app's other pages)"""
    while True:
        name, one, fields = table(rng, held)
        low, vague, solo = name.lower(), rng.random() < 0.12, rng.random() < 0.15       # solo: no list, a page about a row picked elsewhere
        # the app's other pages: usual names, this table's own, and any words at all (unseen ones when held out)
        words = model_gen.pool(held)[0]
        names = (PAGES if not held or rng.random() < 0.3 else []) + [one.replace(" ", "-"), low.replace(" ", "-")] + rng.sample(words, 6) + ["-".join(rng.sample(words, 2))]
        others = rng.sample(names, rng.randint(1, 5)) if rng.random() < 0.6 else []
        own = one.replace(" ", "-")                          # a page called what a row is called: "clicking an order opens the order page"
        if others and own not in others and rng.random() < 0.35:
            others[rng.randrange(len(others))] = own
        fm = None
        b = gen.Build()
        t = b.add("table", 0, 0, name)
        fid = {x["name"]: b.add("field", t, gen.TYPES[x["type"]], x["name"]) for x in fields}
        if rng.random() < 0.8:                               # most pages have a title, which is not the controller's to wire
            b.add("heading", 0, 0, rng.choice(TITLE).format(T=name, t=low))
        if rng.random() < 0.25:
            b.add("text", 0, 2, rng.choice(INTRO))
        with_form = rng.choice(["no", "no", "no", "before", "after"])
        if with_form == "before":
            fm = form(b, 0, t, one, fields, fid, rng)
        layout = rng.choice(["split", "split", "stack", "flat"])
        left = right = 0
        if layout == "split":
            g = b.add("grid", 0, 1)
            left, right = b.add("card", g, 0), b.add("card", g, 0)
        elif layout == "stack":
            left = b.add("card", 0, 0)
        can = []                                             # what could be wired: (what, component, ...)
        make = [("find",)] * (rng.random() < 0.6)            # the controls above the list, in any order
        make += [("filter", x) for x in [x for x in fields if x["type"] == "choice"][:2] if rng.random() < 0.7]
        make += [("tick", x) for x in [x for x in fields if x["type"] == "yes/no"][:2] if rng.random() < 0.6]
        rng.shuffle(make)
        rows, selects, first = None, {}, rng.random() < 0.2
        if solo:
            make = []
        elif first:                                          # the list above its controls
            rows = b.add("rows", left, rng.choice([0, 0, 0, 1]), "", t)
        box = left if solo or rng.random() < 0.6 else b.add("row", left, 0)
        for m in make:
            if m[0] == "find":
                label = rng.choice(SEARCH).format(t=low)
                can.append(("find", b.add("input", box, rng.choice([0, 4, 4]), label), label))
            elif m[0] == "filter":
                x = m[1]
                label = x["name"] if vague or rng.random() < 0.75 else rng.choice(["Show", "Filter", "Which"])
                s = b.add("select", box, 0, label)
                selects[x["name"]] = (s, {o: b.add("option", s, 0, o) for o in x["options"]})
                can.append(("filter", s, x, label))
            else:
                x = m[1]
                label = rng.choice(ONLY).format(F=x["name"], f=x["name"].lower())
                can.append(("tick", b.add("checkbox", box, 0, label), x, label))
        if not solo and not first:
            rows = b.add("rows", left, rng.choice([0, 0, 0, 1]), "", t)
        if solo or rng.random() < 0.75:                      # the detail pane
            if layout == "stack":
                right = b.add("card", 0, 0)
            for n, x in enumerate(rng.sample(fields, rng.randint(1, min(4, len(fields))))):
                kind = "heading" if n == 0 and rng.random() < 0.7 else "text"
                label = x["name"] if vague or rng.random() < 0.85 else rng.choice(GENERIC)
                can.append(("show", b.add(kind, right, rng.choice([0, 1, 1, 2]) if kind == "heading" else rng.choice([0, 0, 1, 2]), label), x, label, kind))
            if rng.random() < 0.3:
                b.add("text", right, 2, rng.choice(EMPTY).format(o=one))
            if rng.random() < 0.3:
                b.add("divider", right, 0)
        if rng.random() < 0.75:                              # the buttons
            r, todo = b.add("row", right, 0), []
            for x in [x for x in fields if x["type"] == "yes/no"][:2]:
                if rng.random() < 0.6:
                    todo.append(("flip", x, rng.choice(TOGGLE[:3] if vague else TOGGLE).format(F=x["name"], f=x["name"].lower())))
            if selects and rng.random() < 0.85:
                f = rng.choice(list(selects))
                x = next(x for x in fields if x["name"] == f)
                for o in rng.sample(x["options"], rng.choice([1, 1, 2, 2, min(3, len(x["options"]))])):
                    todo.append(("put", x, rng.choice(SET).format(O=o, o=o.lower()), o))
            if rng.random() < 0.5:
                todo.append(("kill", rng.choice(DELETE).format(o=one)))
            for _ in range(rng.choice([0, 0, 1, 1, 2])):
                todo.append(("other", rng.choice(OTHER)))
            rng.shuffle(todo)
            for a in todo:
                i = b.add("button", r, rng.randrange(4), a[2] if a[0] in ("flip", "put") else a[1])
                if a[0] != "other":
                    can.append((a[0], i) + a[1:])
        if with_form == "after":
            fm = form(b, 0, t, one, fields, fid, rng)
        if solo and not can and not fm:
            continue
        if len(b.recs) > cl.OTHERS or len({x[2] if x[0] in ("find", "kill") else x[3] for x in can}) < len(can):
            continue                                         # too long, or two components with the same label

        # what is asked for
        need = ("show", "flip", "put", "kill")               # these act on a picked row
        if vague:
            asked, mode = can, 2
        else:
            asked = [x for x in can if rng.random() < 0.75]
            for x in list(asked):                            # a button that sets a choice needs that dropdown wired too
                if x[0] == "put":
                    s = next(y for y in can if y[0] == "filter" and y[2] is x[2])
                    if s not in asked:
                        asked.append(s)
            opens = rng.choice(others) if others and rows and rng.random() < 0.35 else None
            if opens and own in others and rng.random() < 0.5:
                opens = own
            if opens:                                        # the row is shown on the page it opens, not on this one
                asked = [x for x in asked if x[0] not in need]
            then = rng.choice(others) if others and fm and rng.random() < 0.5 else None
            if len(others) > 1 and rows and fm and rng.random() < 0.5:   # both on one page, and not the same page: each has to be told apart
                opens, then = rng.sample(others, 2)
                if own in others and rng.random() < 0.5:
                    opens, then = own, rng.choice([x for x in others if x != own])
                asked = [x for x in asked if x[0] not in need]
            edits = bool(fm) and (solo or (rows and not opens)) and rng.random() < 0.45   # the form changes the picked row
            picks = edits or any(x[0] in need for x in asked)
            if solo:
                mode = 0
            elif not picks and not opens and b.recs[rows][2] == 0 and rng.random() < 0.15:
                mode = 1
            elif picks or opens or rng.random() < 0.7:
                mode = 3 if rng.random() < 0.3 else 2
            else:
                mode = 0
            if mode == 1:
                edits = False                                # nothing can be picked in that list
            if not asked and not mode and not then and not edits:
                continue
        if vague:
            opens = then = None
            edits = False
            mode = 0 if solo else 2
        said, f_ = [], lambda bank, **k: rng.choice(bank).format(o=one, t=low, **k)
        if vague:
            said.append(rng.choice(ALL))
        else:
            if then:
                said.append(f_(THEN, P=then))
            if edits:
                said.append(f_(EDIT_SOLO if solo else EDIT))
            if mode == 1:
                said.append(f_(EACH))
            elif opens:
                said.append(f_(OPEN, P=opens))
            elif mode and (rng.random() < (0.3 if edits else 0.6) or not (edits or any(x[0] in need for x in asked))):
                said.append(f_(PICK))
            if mode == 3:
                said.append(f_(SHORT))
            shows = [x for x in asked if x[0] == "show"]
            plain = all(x[3] == x[2]["name"] for x in shows)
            if len(shows) > 1 and plain and rng.random() < 0.5:
                if len(shows) == sum(x[0] == "show" and x[3] == x[2]["name"] for x in can) and rng.random() < 0.6:
                    said.append(f_(ABOUT if solo else PANE))
                else:
                    l = [x[2]["name"].lower() for x in shows]
                    said.append(f_(SOME, l=", ".join(l[:-1]) + " and " + l[-1]))
                shows = []
            for x in shows:
                w, fn = rng.choice(WORD[x[4]]), x[2]["name"]
                said.append(f_(SHOW, F=fn, f=fn.lower(), w=w) if x[3] == fn else f_(SHOW_G, L=x[3], f=fn.lower(), w=w))
            for x in asked:
                q = lambda s: s if rng.random() < 0.6 else f'"{s}"'
                if x[0] == "find":
                    said.append(f_(FIND, L=q(x[2])))
                elif x[0] == "filter":
                    fn = x[2]["name"]
                    said.append(f_(FILTER, L=q(x[3]), f=fn.lower()) if x[3] == fn else f_(FILTER_G, L=x[3], f=fn.lower()))
                elif x[0] == "tick":
                    said.append(f_(TICK, L=q(x[3]), f=x[2]["name"].lower()))
                elif x[0] == "flip":
                    said.append(f_(FLIP, L=q(x[3]), f=x[2]["name"].lower()))
                elif x[0] == "put":
                    said.append(f_(PUT, L=q(x[3]), f=x[2]["name"].lower(), O=x[4]))
                elif x[0] == "kill":
                    said.append(f_(KILL, L=q(x[2])))
            rng.shuffle(said)
        n = len(b.recs)
        wires = [("rows", rows, mode, cl.OTHERS + others.index(opens) if opens else t)] if mode else []
        if then or edits:
            wires.append(("form", fm, int(edits), cl.OTHERS + others.index(then) if then else t))
        for x in asked:
            if x[0] == "show":
                wires.append((x[4], x[1], 0, fid[x[2]["name"]]))
            elif x[0] == "find":
                wires.append(("input", x[1], 0, t))
            elif x[0] in ("filter", "tick"):
                wires.append(("select" if x[0] == "filter" else "checkbox", x[1], 0, fid[x[2]["name"]]))
            elif x[0] in ("flip", "put"):                    # which option a button sets is read from its label
                wires.append(("button", x[1], 0, fid[x[2]["name"]]))
            elif x[0] == "kill":
                wires.append(("button", x[1], 0, t))
        wires.sort(key=lambda w: w[1])
        req = rng.choice(LEAD) + said[0][:1].upper() + said[0][1:]
        for s in said[1:]:
            j = rng.choice(JOIN)
            req += j + (s[:1].upper() + s[1:] if j in (". ", "\n") else s)
        return req, b.recs, wires, others


def corrupt(rng, state, wire):
    """A wrong version of this wire that the CPU will refuse. -> (wire as numbers, reply)"""
    name, p, v, r = wire
    kind, n = al.KIND[name], len(state.page)
    for _ in range(30):
        how = rng.randrange(4)
        if how == 0:                                         # the wrong component
            bad = (kind, rng.randrange(1, al.N_PARENT), v, r)
        elif how == 1:                                       # a variant that means nothing here
            bad = (kind, p, rng.choice([0, 4, 5, 6, 7]) if name == "rows" else rng.randrange(1, al.N_VARIANT), r)
        elif how == 2:                                       # acts on the wrong thing
            bad = (kind, p, v, rng.randrange(1, n) if rng.random() < 0.7 else rng.randrange(n, al.N_REF))
        else:                                                # the wrong kind of component
            bad = (rng.choice([al.KIND[x] for x in cl.WIRED if x != name]), p, v, r)
        reply, _ = state.check(*bad)
        if reply != al.OK:
            return bad, reply
    return None, al.OK


def check(page, wires, others=()):
    """Every wire is accepted, and the page that comes out is a valid page."""
    state = cl.Wires(page, others)
    for n, p, v, r in wires:
        assert state.add(al.KIND[n], p, v, r) == al.OK, (n, p, v, r, gen.listing(page))
    gen.check(state.tree())
    return state


if __name__ == "__main__":
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    n, w = [], []
    for s in range(3000):
        req, page, wires, others = example(random.Random(s), held=s % 5 == 0)
        check(page, wires, others)
        n.append(len(page)); w.append(len(wires))
    print(f"3000 examples valid; page records min {min(n)} mean {sum(n) / len(n):.1f} max {max(n)}; wires min {min(w)} mean {sum(w) / len(w):.1f} max {max(w)}")
    for _ in range(4):
        req, page, wires, others = example(rng)
        print("\n" + req + "\n" + gen.listing(page) + (f"other pages, from 56: {', '.join(others)}\n" if others else "") + "wires: " + "  ".join(f"{a} {b} {c} {d}" for a, b, c, d in wires))
