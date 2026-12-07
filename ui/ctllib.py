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
                button               a yes/no field (flips it on the picked row), an option of a
                                     wired select (sets that choice), or a table (deletes the row)

A wire adds no record. The CPU writes it into the component it names, so what comes out is an
ordinary page that the viewer and the exporters already run. Each wire is checked as it arrives,
with the same replies as a record: wiring a button to a text field is refused with the reason.
"""
import applib as al

WIRED = ("rows", "heading", "text", "input", "select", "checkbox", "button")
SEARCH = 4                                                  # the input variant that searches


class Wires:
    """A page and the wires accepted so far. Stands where al.App stands while the model runs."""

    def __init__(self, tree):
        self.page = [(al.KIND[n], int(p), int(v), int(r)) for n, p, v, r, _ in tree]
        self.text = [t for *_, t in tree]
        self.wires, self.rejected = [], 0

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
        elif variant:
            return al.BAD_VARIANT, None
        else:
            new = (kind, p, SEARCH if name == "input" else v, ref)
        if not ref:
            return al.BAD_REF, None
        return al.validate(self.page[:parent], *new), new

    def add(self, kind, parent, variant, ref):
        reply, new = self.check(kind, parent, variant, ref)
        if reply == al.OK:
            self.page[parent] = new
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
        what, to = tree[p][4] or name, tree[r]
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
