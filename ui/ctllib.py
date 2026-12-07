"""Wires: what the controller specialist fires. A page that is already there gets its behaviour.

The page (ui/applib.py records) is drawn first, by the page model or by hand, with nothing wired:
a list, a search box, a dropdown, a few headings and buttons. The controller reads the page and a
description of what should happen, and fires one wire per component that does something:

    kind | parent | variant | ref
    kind      the kind of the component being wired (it must match)
    parent    the number of that component on the page
    variant   0, except for a list: 1 = a delete button on every row, 2 = rows can be picked,
              3 = rows can be picked and only the first three fields are shown
    ref       what it acts on:
                list                 its table
                heading, text        a field: shows that field of the picked row
                input                a table: searches it
                select, checkbox     a choice / yes-no field: narrows the lists of its table
                button               a yes/no field (flips it on the picked row), a choice field
                                     (sets it to the option named in the button's label), or a
                                     table (deletes the row)

Two wires reach another page of the app. The app's other pages are shown to the controller after
the page's own records, one entry each, numbered 56, 57, ... so that a page's number does not
depend on how long this page is. A wire may refer to one of them:

                list                 another page: picking a row opens that page, with the row
                                     still picked there, so the page can show it and act on it
                form                 another page: it opens once the form's row is stored

A form can also be made the place where a row is changed (variant 1, the U of create, read, update,
delete): it then holds the row picked in a list of its table, saving writes to that row, and with
nothing picked it adds a row as before. Its ref is its own table, or another page to open after.

When the controller says it is done (END), the CPU looks at the page as the viewer's linter would
(gui/src/lint.rs) and, if a component would still do nothing, says so: the reply to END is NOT_DONE
with the number of that component. The controller then wires it, or says END again to leave it as
it is (a Print button nobody asked about). Each such component is asked about once.

A wire adds no record. The CPU writes it into the component it names, so what comes out is an
ordinary page that the viewer and the exporters already run. Each wire is checked as it arrives,
with the same replies as a record: wiring a button to a text field is refused with the reason.
"""
import applib as al

WIRED = ("rows", "heading", "text", "input", "select", "checkbox", "button", "form")
SEARCH = 4                                                  # the input variant that searches
OTHERS = al.N_REF - 8                                       # the number of the first of the app's other pages
NOT_DONE = al.BAD_PARENT                                    # the reply to END while a component still does nothing (echoed as END, parent = that component)


class Wires:
    """A page and the wires accepted so far. Stands where al.App stands while the model runs."""

    def __init__(self, tree, others=()):
        self.page = [(al.KIND[n], int(p), int(v), int(r)) for n, p, v, r, _ in tree]
        self.text = [t for *_, t in tree]
        self.others = list(others)[:al.N_REF - OTHERS] if len(self.page) <= OTHERS else []   # the app's other pages, as far as a wire can reach
        self.wires, self.rejected, self.asked = [], 0, set()

    def shown(self):
        """What the controller is shown: [(number, record)], the page and then one entry for each other
        page of the app, those numbered from OTHERS."""
        return list(enumerate(self.tree())) + [(OTHERS + j, ("link", 0, 0, 0, name)) for j, name in enumerate(self.others)]

    def option(self, button, field):
        """The option a button sets: the one of a wired select of this choice field that its label names."""
        label, best = self.text[button].lower(), None
        for i, (k, p, _, _) in enumerate(self.page[:button]):
            if al.NAMES[k] == "option" and self.page[p][3] == field and al.NAMES[self.page[p][0]] == "select" and al.form_of(self.page, self.page[p][1]) is None:
                o = self.text[i].lower()
                if o and o in label and (best is None or len(o) > len(self.text[best])):
                    best = i
        return best

    def check(self, kind, parent, variant, ref):
        """-> (reply, the component as it would be after this wire)"""
        if kind >= len(al.KINDS):
            return al.BAD_NESTING, None
        if not 0 < parent < len(self.page) or parent in [w[1] for w in self.wires]:
            return al.BAD_PARENT, None                      # no such component, or one that is already wired
        k, p, v, _ = self.page[parent]
        name = al.NAMES[kind]
        if k != kind or name not in WIRED or (name in ("input", "select", "checkbox") and al.form_of(self.page, p) is not None):
            return al.BAD_NESTING, None                     # not that kind of component, or a control that belongs to a form
        if name == "rows":
            if not 1 <= variant <= 3:
                return al.BAD_VARIANT, None
            new = (kind, p, variant, ref)
        elif variant and not (name == "form" and variant == 1):
            return al.BAD_VARIANT, None
        else:
            new = (kind, p, SEARCH if name == "input" else v, ref)
        if not ref:
            return al.BAD_REF, None
        if ref >= len(self.page):                           # another page of the app
            ok = 0 <= ref - OTHERS < len(self.others) and name in ("rows", "form") and self.page[parent][3]
            return (al.OK, (kind, p, variant if name in ("rows", "form") else v, self.page[parent][3])) if ok else (al.BAD_REF, None)
        if name == "form":                                  # on its own page: only to edit, and only its own table
            ok = variant == 1 and ref == self.page[parent][3] and al.NAMES[self.page[ref][0]] == "table"
            return (al.OK, (kind, p, 1, ref)) if ok else (al.BAD_REF, None)
        if name == "button" and self.page[ref][0] == al.KIND["field"] and self.page[ref][2] == al.CHOICE:
            o = self.option(parent, ref)                    # which choice: the one the label names
            if o is None:
                return al.BAD_REF, None
            new = (kind, p, v, o)
        return al.validate(self.page[:parent], *new), new

    def idle(self):
        """The components that would do nothing as the page stands, in page order: what the viewer's
        linter warns about, plus a heading or text labelled with a field's name that shows nothing."""
        pg, N, out = self.page, al.NAMES, []
        fields = {self.text[i].strip().lower() for i, (k, p, _, _) in enumerate(pg) if N[k] == "field" and N[pg[p][0]] == "table"}
        named = {"".join(c for c in o.lower() if c.isalnum()) for o in self.others}
        uses = set()                                        # tables whose picked row something here shows, edits or acts on
        for k, p, v, r in pg:
            n = N[k]
            if not r or r >= len(pg):
                continue
            if n in ("heading", "text") and N[pg[r][0]] == "field":
                uses.add(pg[r][1])
            elif n == "button":
                t = r if N[pg[r][0]] == "table" else pg[r][1] if N[pg[r][0]] == "field" else pg[pg[pg[r][1]][3]][1] if N[pg[r][0]] == "option" else None
                uses.add(t)
            elif n == "form" and v == 1:
                uses.add(r)
        for i, (k, p, v, r) in enumerate(pg):
            n, f = N[k], al.form_of(pg, p) if i else None
            if n == "button":
                editing = f is not None and pg[f][2] == 1 and pg[f][3]
                if not r and not editing and "".join(c for c in self.text[i].lower() if c.isalnum()) not in named:
                    out.append(i)
            elif n in ("input", "select", "checkbox"):
                if not r and f is None:
                    out.append(i)
            elif n in ("heading", "text"):
                if not r and self.text[i].strip().lower() in fields:
                    out.append(i)
            elif n == "rows":
                if v < 2 and r in uses and not self.text[i]:
                    out.append(i)                           # something is about the picked row, and no row can be picked
        return out

    def ask(self):
        """END arrived. -> the next component that still does nothing and has not been asked about, or None: done."""
        k = next((i for i in self.idle() if i not in self.asked), None)
        if k is not None:
            self.asked.add(k)
        return k

    def add(self, kind, parent, variant, ref):
        reply, new = self.check(kind, parent, variant, ref)
        if reply == al.OK:
            self.page[parent] = new
            if al.NAMES[kind] in ("rows", "form"):          # the words of a list or a form are the page it opens
                self.text[parent] = self.others[ref - OTHERS] if ref >= len(self.page) else ""
            self.wires.append((kind, parent, variant, ref))
        else:
            self.rejected += 1
        return reply

    def at(self):
        return len(self.wires)

    def say(self, piece):                                   # a wire has no words
        pass

    def tree(self):
        return [(al.NAMES[k], p, v, r, t) for (k, p, v, r), t in zip(self.page, self.text)]

    def fired(self):
        return [(al.NAMES[k], p, v, r) for k, p, v, r in self.wires]

    def stream(self):
        return "".join(f"{n}\t{p}\t{v}\t{r}\t{t}\n" for n, p, v, r, t in self.tree())


def told(tree, wires):
    """Each wire in words, for the shell."""
    out = []
    for name, p, v, r in wires:
        if r >= len(tree):
            out.append(f"picking a row of the list opens the page {tree[p][4]}" + (", first three fields shown" if v == 3 else "") if name == "rows"
                       else ("the form holds the picked row for editing, and " if v else "the form ") + f"opens the page {tree[p][4]} once its row is stored")
            continue
        if name == "form":
            out.append("the form holds the picked row: saving changes it (with no row picked, it adds one)")
            continue
        what, to = tree[p][4] or name, tree[tree[p][3] if name == "button" else r]
        if name == "rows":
            out.append(f"the list of {to[4]}: " + ["", "a delete button on every row", "rows can be picked", "rows can be picked, first three fields shown"][v])
        elif name in ("heading", "text"):
            out.append(f'{name} "{what}" shows the picked row\'s {to[4]}')
        elif name == "input":
            out.append(f'"{what}" searches {to[4]}')
        elif name in ("select", "checkbox"):
            out.append(f'"{what}" narrows the list by {to[4]}')
        elif to[0] == "table":
            out.append(f'button "{what}" deletes the picked row')
        elif to[0] == "option":
            out.append(f'button "{what}" sets {tree[tree[to[1]][3]][4]} to {to[4]}')
        else:
            out.append(f'button "{what}" flips {to[4]}')
    return out
