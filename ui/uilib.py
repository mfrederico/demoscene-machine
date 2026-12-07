"""UI records: the CPU side.

The model does not write HTML. Its write head emits one fixed record per component:

    kind      which component (button, input, card, ...)
    parent    the record number of the container it goes into
    variant   a small number whose meaning depends on the kind (button style, heading level, ...)

and the words on the component (a label, a heading) follow as ordinary tokens. This module is
everything that happens to a record after that, on the CPU, with no model involved:

    Page.add(record)  validate it against the records so far -> a reply (accepted / why not)
    Page.html()       expand the accepted records into HTML with Tailwind classes

The reply goes back into the model the same way a fault report does on the RISC-V machine.
"""
import html as _html

# name, is a container, number of variants, what it may hold (None = anything but option/item), needs text
KINDS = [
    ("page", True, 1, None, False),
    ("nav", True, 2, None, True),          # light, dark; text = brand
    ("stack", True, 3, None, False),       # tight, normal, loose
    ("row", True, 3, None, False),         # start, between, end
    ("grid", True, 4, None, False),        # 1-4 columns
    ("card", True, 2, None, False),        # plain, raised
    ("form", True, 2, None, False),
    ("heading", False, 3, None, True),     # h1, h2, h3
    ("text", False, 3, None, True),        # normal, muted, small
    ("button", False, 8, None, True),      # primary, secondary, danger, ghost; 4-7 = the same four, large
    ("input", False, 6, None, True),       # text, email, password, number, search, date; text = label
    ("textarea", False, 1, None, True),
    ("select", True, 1, ("option",), True),
    ("option", False, 1, None, True),
    ("checkbox", False, 2, None, True),    # unchecked, checked
    ("link", False, 2, None, True),        # normal, muted
    ("badge", False, 4, None, True),       # gray, green, amber, red
    ("list", True, 2, ("item",), False),   # plain, divided
    ("item", False, 1, None, True),
    ("image", False, 3, None, True),       # wide, square, tall; text = alt
    ("divider", False, 1, None, False),
    ("alert", False, 4, None, True),       # info, success, warning, error
    ("avatar", False, 2, None, True),      # small, large; text = initials
]
NAMES = [k[0] for k in KINDS]
KIND = {n: i for i, n in enumerate(NAMES)}
END = len(KINDS)                            # the record that says "finished"
N_KIND, N_PARENT, N_VARIANT = 32, 64, 8
ONLY_IN = {"option": "select", "item": "list"}

OK, BAD_PARENT, BAD_NESTING, BAD_VARIANT = 0, 1, 2, 3
REPLY = ["ok", "no such parent", "that parent cannot hold this", "no such variant"]


def validate(records, kind, parent, variant):
    """Would this record be accepted as number len(records)? -> one of the codes above."""
    k = len(records)
    if kind >= len(KINDS) or k >= N_PARENT:
        return BAD_NESTING
    name = NAMES[kind]
    if k == 0:
        return OK if name == "page" and parent == 0 else BAD_NESTING if name != "page" else BAD_PARENT
    if parent >= k:
        return BAD_PARENT
    pname, pcont, _, holds, _ = KINDS[records[parent][0]]
    if name == "page" or not pcont or (holds and name not in holds) or (name in ONLY_IN and pname != ONLY_IN[name]) \
            or (holds is None and name in ONLY_IN):
        return BAD_NESTING
    if variant >= KINDS[kind][2]:
        return BAD_VARIANT
    return OK


class Page:
    """The records accepted so far."""

    def __init__(self):
        self.records, self.text, self.rejected = [], [], 0

    def add(self, kind, parent, variant):
        """-> reply code. An accepted record gets the next number; a rejected one changes nothing."""
        r = validate(self.records, kind, parent, variant)
        if r == OK:
            self.records.append((kind, parent, variant))
            self.text.append("")
        else:
            self.rejected += 1
        return r

    def say(self, piece):
        """Words for the record that was just accepted (token text, as the model produced it)."""
        if self.text:
            self.text[-1] += piece

    def tree(self):
        return [(NAMES[k], p, v, t.strip()) for (k, p, v), t in zip(self.records, self.text)]

    def html(self, standalone=True):
        return render(self.tree(), standalone)


# ---------------------------------------------------------------------- expansion to HTML

BTN = ["bg-indigo-600 text-white hover:bg-indigo-500", "bg-white text-slate-800 ring-1 ring-slate-300 hover:bg-slate-50",
       "bg-red-600 text-white hover:bg-red-500", "text-slate-600 hover:bg-slate-100"]
BADGE = ["bg-slate-100 text-slate-700", "bg-green-100 text-green-800", "bg-amber-100 text-amber-800", "bg-red-100 text-red-800"]
ALERT = ["bg-sky-50 text-sky-900 border-sky-200", "bg-green-50 text-green-900 border-green-200",
         "bg-amber-50 text-amber-900 border-amber-200", "bg-red-50 text-red-900 border-red-200"]
FIELD = "mt-1 block w-full rounded-md border border-slate-300 px-3 py-2 text-sm shadow-sm focus:border-indigo-500 focus:outline-none"
LABEL = '<span class="text-sm font-medium text-slate-700">{}</span>'


def render(tree, standalone=True):
    kids = {i: [] for i in range(len(tree))}
    for i, (_, p, _, _) in enumerate(tree):
        if i:
            kids[p].append(i)

    def one(i, depth):
        name, _, v, text = tree[i]
        t, pad = _html.escape(text), "  " * depth
        inner = "".join(one(c, depth + 1) for c in kids[i])
        box = lambda tag, cls, pre="": f'{pad}<{tag} class="{cls}">\n{pre}{inner}{pad}</{tag}>\n'
        if name == "page":
            return box("main", "mx-auto max-w-3xl space-y-6 p-6")
        if name == "nav":
            c = ["bg-white text-slate-900 ring-1 ring-slate-200", "bg-slate-900 text-white"][v]
            return box("nav", f"flex items-center gap-6 rounded-lg px-4 py-3 {c}", f'{pad}  <span class="font-semibold">{t}</span>\n')
        if name == "stack":
            return box("div", ["space-y-2", "space-y-4", "space-y-8"][v])
        if name == "row":
            return box("div", "flex flex-wrap items-center gap-3 " + ["justify-start", "justify-between", "justify-end"][v])
        if name == "grid":
            return box("div", "grid gap-4 " + ["grid-cols-1", "grid-cols-2", "grid-cols-3", "grid-cols-4"][v])
        if name == "card":
            return box("section", "space-y-4 rounded-xl bg-white p-6 " + ["ring-1 ring-slate-200", "shadow-lg ring-1 ring-slate-100"][v])
        if name == "form":
            return box("form", "space-y-4")
        if name == "heading":
            tag, c = [("h1", "text-3xl font-bold tracking-tight"), ("h2", "text-xl font-semibold"), ("h3", "text-base font-semibold")][v]
            return f'{pad}<{tag} class="{c} text-slate-900">{t}</{tag}>\n'
        if name == "text":
            return f'{pad}<p class="{["text-slate-700", "text-slate-500", "text-sm text-slate-500"][v]}">{t}</p>\n'
        if name == "button":
            return f'{pad}<button type="button" class="rounded-md {"px-6 py-4 text-lg" if v >= 4 else "px-4 py-2 text-sm"} font-medium {BTN[v % 4]}">{t}</button>\n'
        if name == "input":
            ty = ["text", "email", "password", "number", "search", "date"][v]
            return f'{pad}<label class="block">{LABEL.format(t)}<input type="{ty}" class="{FIELD}"></label>\n'
        if name == "textarea":
            return f'{pad}<label class="block">{LABEL.format(t)}<textarea rows="3" class="{FIELD}"></textarea></label>\n'
        if name == "select":
            return f'{pad}<label class="block">{LABEL.format(t)}<select class="{FIELD}">\n{inner}{pad}</select></label>\n'
        if name == "option":
            return f"{pad}<option>{t}</option>\n"
        if name == "checkbox":
            return (f'{pad}<label class="flex items-center gap-2 text-sm text-slate-700"><input type="checkbox"'
                    f'{" checked" if v else ""} class="h-4 w-4 rounded border-slate-300 text-indigo-600">{t}</label>\n')
        if name == "link":
            return f'{pad}<a href="#" class="text-sm font-medium {["text-indigo-600 hover:underline", "text-slate-500 hover:text-slate-700"][v]}">{t}</a>\n'
        if name == "badge":
            return f'{pad}<span class="inline-flex rounded-full px-2.5 py-0.5 text-xs font-medium {BADGE[v]}">{t}</span>\n'
        if name == "list":
            return box("ul", ["space-y-2", "divide-y divide-slate-200"][v])
        if name == "item":
            return f'{pad}<li class="py-2 text-sm text-slate-700">{t}</li>\n'
        if name == "image":
            a = ["aspect-video", "aspect-square w-40", "aspect-[3/4] w-40"][v]
            return f'{pad}<div role="img" aria-label="{t}" class="{a} flex items-center justify-center rounded-lg bg-slate-200 text-sm text-slate-500">{t}</div>\n'
        if name == "divider":
            return f'{pad}<hr class="border-slate-200">\n'
        if name == "alert":
            return f'{pad}<div role="alert" class="rounded-md border px-4 py-3 text-sm {ALERT[v]}">{t}</div>\n'
        if name == "avatar":
            s = ["h-8 w-8 text-xs", "h-14 w-14 text-lg"][v]
            return f'{pad}<span class="inline-flex {s} items-center justify-center rounded-full bg-indigo-100 font-semibold text-indigo-700">{t}</span>\n'
        raise ValueError(name)

    body = one(0, 1) if tree else ""
    if not standalone:
        return body
    return ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<script src="https://cdn.tailwindcss.com"></script>\n</head>\n<body class="bg-slate-50">\n' + body + "</body>\n</html>\n")
