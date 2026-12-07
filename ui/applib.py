"""App records: UI records that also say what data a window keeps and what its controls do.

A page record (ui/uilib.py) is kind | parent | variant. An app record has one more slot:

    ref       the record this one is about (0 = nothing)

and five more kinds. With them the model describes a small working tool, not a picture of one:

    table     a set of rows the tool keeps (words = its name); goes straight under the page
    field     one column of a table: text, number, date, yes/no, choice (words = its name)
    form      ref = the table it adds rows to; variant 1 also edits: it holds the row picked in a
              list of that table, saving writes to that row, and a plain button inside it lets
              the row go so the form is blank and adds again (create, read, update, delete)
    input, textarea, select, checkbox
              ref = the field the control fills in
    save      a button; ref = the form whose values it stores as a new row
    rows      every row of a table (ref = the table); variant 1 adds a delete button per row;
              variant 2 lets a row be picked by clicking it; variant 3 is that with only the first
              three fields shown (a list beside a detail pane)
    stat      a figure from the data: count of a table, sum or average of a number field, or
              (variant 3) the value of a field in the newest row
    api       an HTTP address the tool talks to (words = the URL); goes under the page and holds
              fields like a table. Variants 0-2 fetch JSON (once, every 2 s, every 10 s): the
              fields name the keys to read (`lease.owner` reaches inside), and lists and figures
              can show them. Variant 3 sends: a form that refers to it posts its controls as JSON
              when its save button is pressed.
    picture   an image loaded from a URL (words = the URL); variant 1 reloads it every 2 seconds

Three more wires make a list with a detail pane, with no new kinds:

    heading, text   ref = a field: shows that field of the row picked in a list of its table
    input (search), select, checkbox outside any form
                    ref = a table (search) or a field (select: choice, checkbox: yes/no): narrows
                    every list of that table on the page to the rows that match
    button          ref = a yes/no field: flips it on the picked row; ref = an option of a bound
                    select: sets that choice on the picked row; ref = a table: deletes the picked row

A data model on its own (ui/model_gen.py) is the same records with nothing drawn: tables and
fields, where a choice field holds its options and a link field (variant 5) refers to the table
its rows point into ("each order belongs to a customer").

Nothing here is code. The runtime that stores rows and redraws lists is fixed and lives in the
viewer (gui/); the records only wire it up. The CPU checks every wire as it arrives: a control
bound to a field that does not exist, or to one of the wrong type, is rejected with the reason,
the same way a record with a bad parent is.
"""
import uilib as ui

# name, is a container, number of variants, what it may hold, needs text
KINDS = ui.KINDS + [
    ("table", True, 1, ("field",), True),
    ("field", True, 6, ("option",), True), # text, number, date, yes/no, choice, link to a table (ref); may hold its options
    ("rows", False, 4, None, False),       # plain, with delete buttons, pick a row, pick a row (first three fields)
    ("stat", False, 4, None, True),        # count, sum, average, value of a field; text = label
    ("save", False, 2, None, True),        # primary, secondary; text = label
    ("api", True, 4, ("field",), True),    # GET once, GET every 2 s, GET every 10 s, POST; text = URL
    ("picture", False, 2, None, True),     # once, every 2 s; text = URL
]
POST = 3
NAMES = [k[0] for k in KINDS]
KIND = {n: i for i, n in enumerate(NAMES)}
END = len(KINDS)
N_KIND, N_PARENT, N_VARIANT, N_REF = 32, 64, 8, 64
assert END < N_KIND
ONLY_IN = {"option": ("select", "field"), "item": ("list",), "field": ("table", "api"), "table": ("page",), "api": ("page",)}
FIELD_T = ["text", "number", "date", "yes/no", "choice", "link"]
TEXT, NUMBER, DATE, YESNO, CHOICE, LINK = range(6)

OK, BAD_PARENT, BAD_NESTING, BAD_VARIANT, BAD_REF, BAD_TYPE = range(6)
REPLY = ["ok", "no such parent", "that parent cannot hold this", "no such variant",
         "that is not something this can refer to", "the field's type does not fit this control"]


def fits(name, variant, ftype):
    """Can this control edit a field of this type?"""
    if name == "input":
        return ftype == {3: NUMBER, 5: DATE}.get(variant, TEXT)
    return ftype == {"textarea": TEXT, "select": CHOICE, "checkbox": YESNO}[name]


def form_of(records, parent):
    """The nearest form above a record whose parent is `parent` (None if there is none)."""
    while parent:
        if NAMES[records[parent][0]] == "form":
            return parent
        parent = records[parent][1]
    return None


def validate(records, kind, parent, variant, ref):
    """Would this record be accepted as number len(records)? records = [(kind, parent, variant, ref)]"""
    k = len(records)
    if kind >= len(KINDS) or k >= N_PARENT:
        return BAD_NESTING
    name = NAMES[kind]
    if k == 0:
        return OK if (name, parent, ref) == ("page", 0, 0) else BAD_NESTING if name != "page" else BAD_PARENT
    if parent >= k:
        return BAD_PARENT
    pname, pcont, _, holds, _ = KINDS[records[parent][0]]
    if name == "page" or not pcont or (holds and name not in holds) or (name in ONLY_IN and pname not in ONLY_IN[name]) \
            or (holds is None and name in ("option", "item", "field")):
        return BAD_NESTING
    if variant >= KINDS[kind][2]:
        return BAD_VARIANT
    if ref >= k:
        return BAD_REF
    rname = NAMES[records[ref][0]] if ref else None
    if rname == "api":                                      # an address is either read from or sent to
        rname = "sink" if records[ref][2] == POST else "table"
    if name == "form":
        return OK if rname in (None, "table", "sink") and (rname != "table" or NAMES[records[ref][0]] == "table") else BAD_REF
    if name in ("input", "textarea", "select", "checkbox"):
        if not ref:
            return OK
        f = form_of(records, parent)
        if f is None:                                       # outside a form: it narrows the lists of a table
            if name == "input":
                return OK if variant == 4 and rname == "table" else BAD_REF
            if name == "textarea" or rname != "field":
                return BAD_REF
            return OK if fits(name, variant, records[ref][2]) else BAD_TYPE
        if rname != "field" or records[f][3] != records[ref][1]:
            return BAD_REF                                  # not a field, or not a field of the table this form adds to
        return OK if fits(name, variant, records[ref][2]) else BAD_TYPE
    if name == "field":                                     # a link says which table; nothing else refers to anything
        if variant == LINK:
            return OK if ref and NAMES[records[ref][0]] == "table" and pname == "table" else BAD_REF
        return OK if not ref else BAD_REF
    if name == "option" and pname == "field":
        return OK if records[parent][2] == CHOICE and not ref else BAD_NESTING if records[parent][2] != CHOICE else BAD_REF
    if name in ("heading", "text"):                         # a field of the picked row
        return OK if not ref or (rname == "field" and not (records[records[ref][1]][0] == KIND["api"] and records[records[ref][1]][2] == POST)) else BAD_REF
    if name == "button":                                    # something done to the picked row
        if not ref:
            return OK
        if NAMES[records[ref][0]] == "table":
            return OK
        if NAMES[records[ref][0]] == "option":
            return OK if records[records[ref][1]][3] else BAD_REF
        if rname == "field" and NAMES[records[records[ref][1]][0]] == "table":
            return OK if records[ref][2] == YESNO else BAD_TYPE
        return BAD_REF
    if name == "rows":
        return OK if rname == "table" else BAD_REF
    if name == "stat":
        if variant == 0:
            return OK if rname == "table" else BAD_REF
        if rname != "field" or (records[records[ref][1]][0] == KIND["api"] and records[records[ref][1]][2] == POST):
            return BAD_REF
        return OK if variant == 3 or records[ref][2] == NUMBER else BAD_TYPE
    if name == "save":
        return OK if rname == "form" and records[ref][3] else BAD_REF
    return OK if not ref else BAD_REF


class App:
    """The records accepted so far."""

    def __init__(self):
        self.records, self.text, self.rejected = [], [], 0

    def add(self, kind, parent, variant, ref):
        r = validate(self.records, kind, parent, variant, ref)
        if r == OK:
            self.records.append((kind, parent, variant, ref))
            self.text.append("")
        else:
            self.rejected += 1
        return r

    def at(self):
        """The number the next record will get."""
        return len(self.records)

    def say(self, piece):
        if self.text:
            self.text[-1] += piece

    def tree(self):
        return [(NAMES[k], p, v, r, t.strip()) for (k, p, v, r), t in zip(self.records, self.text)]

    def stream(self):
        """What the viewer reads: one accepted record per line."""
        return "".join(f"{n}\t{p}\t{v}\t{r}\t{t}\n" for n, p, v, r, t in self.tree())
