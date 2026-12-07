"""Turn an app folder into a web app you can keep working on: Go, SQLite, HTML. No model involved.

    python ui/export_web.py apps/mail out/mail                 # Bootstrap
    python ui/export_web.py apps/mail out/mail --theme tailwind
    cd out/mail && go mod tidy && go run .                      # http://localhost:8080

What comes out is laid out as model, view, controller:

    models/       one file per table: a struct, list / insert / set / toggle / delete; schema.sql
    views/        one HTML template per page
    controllers/  one file per page: what it loads, and what its forms and buttons do
    main.go       the routes
    data.db       the app's rows, copied from where the app keeps them (CSV, SQLite, the viewer's store)

Every record is translated by rule, the same records the viewer (gui/) draws. Filters are ordinary
query parameters and every action is a form post followed by a redirect, so the pages work with
no JavaScript beyond `onchange` submits.

Not translated yet (said in a comment where it would have been): `api` records and lists or figures
that read from them. A `picture` is a plain <img>; it does not reload on a timer.
"""
import argparse
import csv
import pathlib
import re
import shutil
import sqlite3
import subprocess
import sys
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import applib as al  # noqa: E402
import dsn  # noqa: E402

slug = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())

THEMES = {
    "bootstrap": dict(
        head='<link rel="stylesheet" href="{css}">',
        css_url="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css",
        body="bg-light", shell="container py-4", shell_style="max-width: 860px",
        topnav="navbar navbar-expand bg-white border-bottom px-3 gap-3", brand="navbar-brand fw-semibold", navlink="nav-link", navlink_on="nav-link active fw-semibold",
        page="d-flex flex-column gap-4",
        nav=["d-flex align-items-center gap-3 p-3 rounded bg-white border", "d-flex align-items-center gap-3 p-3 rounded bg-dark text-white"], nav_brand="fw-bold me-2",
        stack=["d-flex flex-column gap-2", "d-flex flex-column gap-3", "d-flex flex-column gap-5"],
        row=["d-flex flex-wrap align-items-center gap-2", "d-flex flex-wrap align-items-center justify-content-between gap-2", "d-flex flex-wrap align-items-center justify-content-end gap-2"],
        grid=["row row-cols-1 g-3", "row row-cols-1 row-cols-md-2 g-3", "row row-cols-1 row-cols-md-3 g-3", "row row-cols-2 row-cols-md-4 g-3"], cell="col",
        card=["card card-body d-flex flex-column gap-3 h-100", "card card-body shadow d-flex flex-column gap-3 h-100"], form="d-flex flex-column gap-3",
        h=["h1 fw-bold mb-0", "h4 fw-semibold mb-0", "h6 fw-semibold mb-0"], text=["mb-0", "mb-0 text-secondary", "mb-0 small text-secondary"],
        btn=["btn btn-primary", "btn btn-outline-secondary", "btn btn-danger", "btn btn-link text-secondary text-decoration-none"], btn_lg=" btn-lg",
        label="form-label mb-1", input="form-control", select="form-select", check="form-check", check_input="form-check-input", check_label="form-check-label",
        table="table table-sm table-hover align-middle mb-0", row_on="table-active", muted="text-secondary",
        link=["link-primary fw-medium text-decoration-none", "link-secondary text-decoration-none"],
        badge=["badge text-bg-secondary", "badge text-bg-success", "badge text-bg-warning", "badge text-bg-danger"],
        list=["list-unstyled mb-0", "list-group list-group-flush"], item=["", "list-group-item px-0"],
        image="d-flex align-items-center justify-content-center rounded bg-secondary-subtle text-secondary", divider="my-0",
        alert=["alert alert-info mb-0", "alert alert-success mb-0", "alert alert-warning mb-0", "alert alert-danger mb-0"],
        avatar="d-inline-flex align-items-center justify-content-center rounded-circle bg-secondary text-white fw-semibold",
        stat_label="small text-secondary", stat_value="fs-2 fw-bold", inline="d-inline", picture="img-fluid rounded",
    ),
    "tailwind": dict(
        head='<script src="https://cdn.tailwindcss.com"></script>', css_url=None,
        body="bg-slate-50 text-slate-800", shell="mx-auto max-w-4xl p-6", shell_style="",
        topnav="flex items-center gap-4 border-b bg-white px-4 py-2 text-sm", brand="font-semibold", navlink="text-slate-500 hover:text-slate-900", navlink_on="font-semibold text-slate-900",
        page="flex flex-col gap-6",
        nav=["flex items-center gap-4 rounded-lg border bg-white p-4", "flex items-center gap-4 rounded-lg bg-slate-900 p-4 text-white"], nav_brand="font-bold mr-2",
        stack=["flex flex-col gap-2", "flex flex-col gap-4", "flex flex-col gap-8"],
        row=["flex flex-wrap items-center gap-2", "flex flex-wrap items-center justify-between gap-2", "flex flex-wrap items-center justify-end gap-2"],
        grid=["grid grid-cols-1 gap-4", "grid grid-cols-1 md:grid-cols-2 gap-4", "grid grid-cols-1 md:grid-cols-3 gap-4", "grid grid-cols-2 md:grid-cols-4 gap-4"], cell="",
        card=["flex h-full flex-col gap-4 rounded-lg border bg-white p-5", "flex h-full flex-col gap-4 rounded-lg border bg-white p-5 shadow-lg"], form="flex flex-col gap-4",
        h=["text-3xl font-bold tracking-tight text-slate-900", "text-xl font-semibold text-slate-900", "text-base font-semibold text-slate-900"],
        text=["text-slate-700", "text-slate-500", "text-sm text-slate-500"],
        btn=["rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500", "rounded-md bg-white px-4 py-2 text-sm font-medium text-slate-800 ring-1 ring-slate-300 hover:bg-slate-50",
             "rounded-md bg-red-600 px-4 py-2 text-sm font-medium text-white hover:bg-red-500", "rounded-md px-4 py-2 text-sm font-medium text-slate-600 hover:bg-slate-100"], btn_lg=" !px-6 !py-4 !text-lg",
        label="mb-1 block text-sm font-medium", input="block w-full rounded-md border border-slate-300 px-3 py-2 text-sm", select="block w-full rounded-md border border-slate-300 px-3 py-2 text-sm",
        check="flex items-center gap-2 text-sm", check_input="h-4 w-4", check_label="",
        table="w-full text-left text-sm [&_td]:border-t [&_td]:py-2 [&_td]:pr-3 [&_th]:py-2 [&_th]:pr-3 [&_th]:text-slate-500", row_on="bg-indigo-50", muted="text-slate-500",
        link=["font-medium text-indigo-600 hover:underline", "text-slate-500 hover:underline"],
        badge=["rounded-full bg-slate-100 px-2 py-0.5 text-xs text-slate-700", "rounded-full bg-green-100 px-2 py-0.5 text-xs text-green-800",
               "rounded-full bg-amber-100 px-2 py-0.5 text-xs text-amber-800", "rounded-full bg-red-100 px-2 py-0.5 text-xs text-red-800"],
        list=["", "divide-y"], item=["text-sm", "py-2 text-sm"],
        image="flex items-center justify-center rounded-lg bg-slate-200 text-sm text-slate-500", divider="border-slate-200",
        alert=["rounded-md border border-sky-200 bg-sky-50 p-3 text-sm text-sky-900", "rounded-md border border-green-200 bg-green-50 p-3 text-sm text-green-900",
               "rounded-md border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900", "rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-900"],
        avatar="inline-flex items-center justify-center rounded-full bg-slate-500 font-semibold text-white",
        stat_label="text-sm text-slate-500", stat_value="text-3xl font-bold", inline="inline", picture="w-full rounded-lg",
    ),
}
GO_T = ["string", "float64", "string", "bool", "string"]            # text, number, date, yes/no, choice
SQL_T = ["TEXT", "REAL", "TEXT", "INTEGER", "TEXT"]


def ident(name, taken=()):
    """A Go name for a field or table: "hours used" -> HoursUsed."""
    s = "".join(w[:1].upper() + w[1:] for w in re.split(r"[^A-Za-z0-9]+", name) if w) or "X"
    s = "F" + s if s[0].isdigit() else s
    while s in taken or s in ("ID", "SearchText"):
        s += "_"
    return s


def column(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "x"


esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;").replace("{{", "{&#123;")
gostr = lambda s: '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


class Table:
    def __init__(self, name):
        self.name, self.key, self.fields = name, slug(name), []       # fields: [name, type, go name, column]
        self.one = ident(dsn.singular(name))
        self.many = ident(name) if ident(name) != self.one else self.one + "s"

    def field(self, name, ftype):
        for f in self.fields:
            if f[0].lower() == name.lower():
                return f
        self.fields.append([name, ftype, ident(name, [f[2] for f in self.fields]), column(name)])
        return self.fields[-1]


def load(app):
    """-> pages {name: [(kind, parent, variant, ref, words)]} and the tables they declare between them."""
    pages, tables = {}, {}
    for f in sorted(app.glob("*.records"), key=lambda p: (p.stem != "main", p.stem)):
        recs = []
        for line in f.read_text().splitlines():
            k, p, v, r, t = (line.split("\t") + [""] * 5)[:5]
            recs.append((k, int(p), int(v), int(r), t))
        pages[f.stem] = recs
        for i, (k, p, v, r, t) in enumerate(recs):
            if k == "table":
                tables.setdefault(slug(t), Table(t))
            elif k == "field" and recs[p][0] == "table":
                tables[slug(recs[p][4])].field(t, v)
    return pages, tables


# ---------------------------------------------------------------- models

def model(t, module):
    cols = ", ".join(f'"{f[3]}"' for f in t.fields)
    sel = ", ".join(f"""COALESCE("{f[3]}", {'0' if f[1] in (1, 3) else "''"})""" for f in t.fields)
    L = "row"
    texts = [f"{L}.{f[2]}" for f in t.fields if f[1] in (0, 2, 4)]
    return f"""package models

import (
	"database/sql"
	"fmt"
	"strings"
)

// {t.one} is one row of "{t.name}".
type {t.one} struct {{
	ID int64
{chr(10).join(f"	{f[2]} {GO_T[f[1]]} // {f[0]}" for f in t.fields)}
}}

const select{t.one} = `SELECT rowid, {sel} FROM "{t.key}"`

func scan{t.one}(s interface{{ Scan(...any) error }}) ({t.one}, error) {{
	var {L} {t.one}
	err := s.Scan(&{L}.ID, {", ".join(f"&{L}.{f[2]}" for f in t.fields)})
	return {L}, err
}}

// List{t.many} returns every row, oldest first.
func List{t.many}(db *sql.DB) ([]{t.one}, error) {{
	rows, err := db.Query(select{t.one} + ` ORDER BY rowid`)
	if err != nil {{
		return nil, err
	}}
	defer rows.Close()
	var out []{t.one}
	for rows.Next() {{
		{L}, err := scan{t.one}(rows)
		if err != nil {{
			return nil, err
		}}
		out = append(out, {L})
	}}
	return out, rows.Err()
}}

func Insert{t.one}(db *sql.DB, {L} {t.one}) error {{
	_, err := db.Exec(`INSERT INTO "{t.key}" ({cols}) VALUES ({", ".join("?" for _ in t.fields)})`, {", ".join(f"{L}.{f[2]}" for f in t.fields)})
	return err
}}

func check{t.one}Column(column string) error {{
	switch column {{
	case {", ".join(gostr(f[3]) for f in t.fields)}:
		return nil
	}}
	return fmt.Errorf("{t.key} has no column %q", column)
}}

// Set{t.one} changes one column of one row.
func Set{t.one}(db *sql.DB, id int64, column string, value any) error {{
	if err := check{t.one}Column(column); err != nil {{
		return err
	}}
	_, err := db.Exec(`UPDATE "{t.key}" SET "`+column+`" = ? WHERE rowid = ?`, value, id)
	return err
}}

// Toggle{t.one} flips a yes/no column of one row.
func Toggle{t.one}(db *sql.DB, id int64, column string) error {{
	if err := check{t.one}Column(column); err != nil {{
		return err
	}}
	_, err := db.Exec(`UPDATE "{t.key}" SET "`+column+`" = NOT COALESCE("`+column+`", 0) WHERE rowid = ?`, id)
	return err
}}

func Delete{t.one}(db *sql.DB, id int64) error {{
	_, err := db.Exec(`DELETE FROM "{t.key}" WHERE rowid = ?`, id)
	return err
}}

// SearchText is everything a search box looks through, in lower case.
func ({L} {t.one}) SearchText() string {{
	return strings.ToLower(strings.Join([]string{{{", ".join(texts)}}}, " "))
}}
"""


def schema(tables):
    # _id is the row's id (rowid is another name for it); AUTOINCREMENT: the id of a deleted row is never given out again
    return "".join(f'CREATE TABLE IF NOT EXISTS "{t.key}" (\n    "_id" INTEGER PRIMARY KEY AUTOINCREMENT,\n' + ",\n".join(f'    "{f[3]}" {SQL_T[f[1]]}' for f in t.fields) + "\n);\n\n" for t in tables.values())


DB_GO = """package models

import (
	"database/sql"
	_ "embed"

	_ "modernc.org/sqlite"
)

//go:embed schema.sql
var schema string

// Open opens the database file and makes any table it lacks.
func Open(path string) (*sql.DB, error) {
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, err
	}
	_, err = db.Exec(schema)
	return db, err
}
"""

# ---------------------------------------------------------------- one page: its view and its controller


class Page:
    def __init__(self, name, recs, tables, pages, th, module):
        self.name, self.recs, self.tables, self.pages, self.th, self.module = name, recs, tables, pages, th, module
        self.go = ident(name)
        self.load, self.handlers, self.routes, self.used = [], [], [], []

    def kids(self, i):
        return [c for c in range(1, len(self.recs)) if self.recs[c][1] == i]

    def in_form(self, i):
        p = self.recs[i][1]
        while p:
            if self.recs[p][0] == "form":
                return p
            p = self.recs[p][1]
        return None

    def table_of(self, i):
        """The table a table record or a field record belongs to (None for an address)."""
        k, p, _, _, t = self.recs[i]
        if k == "field":
            return self.table_of(p)
        return self.tables.get(slug(t)) if k == "table" else None

    def fld(self, i):
        return self.table_of(i).field(self.recs[i][4], self.recs[i][2])

    def editing(self, i):
        """The table whose picked row the control or button `i` edits: it is in a form of variant 1."""
        f = self.in_form(i)
        return self.table_of(self.recs[f][3]) if f is not None and self.recs[f][2] == 1 and self.recs[f][3] else None

    def target(self, words):
        return next((p for p in self.pages if slug(p) == slug(words)), None)

    def use(self, t):
        if t not in self.used:
            self.used.append(t)
        return t

    # -- view

    def html(self, i, d=2):
        k, p, v, r, words = self.recs[i]
        th, pad, t = self.th, "  " * d, esc(words)
        inner = lambda: "".join(self.html(c, d + 1) for c in self.kids(i))
        box = lambda cls, tag="div", extra="": f'{pad}<{tag} class="{cls}"{extra}>\n{inner()}{pad}</{tag}>\n'
        if k in ("table", "field", "option"):
            return ""
        if k == "api":
            return f"{pad}<!-- not exported: the address {t} -->\n"
        if k == "page":
            return box(th["page"])
        if k == "nav":
            return f'{pad}<div class="{th["nav"][v]}">\n{pad}  <span class="{th["nav_brand"]}">{t}</span>\n{inner()}{pad}</div>\n'
        if k in ("stack", "row"):
            return box(th[k][v])
        if k == "grid":
            cells = "".join(f'{pad}  <div class="{th["cell"]}">\n{self.html(c, d + 2)}{pad}  </div>\n' for c in self.kids(i))
            return f'{pad}<div class="{th["grid"][v]}">\n{cells}{pad}</div>\n'
        if k == "card":
            return box(th["card"][v])
        if k == "list":
            return box(th["list"][v], "ul")
        if k == "item":
            return f'{pad}<li class="{th["item"][self.recs[p][2]]}">{t}</li>\n'
        if k == "form":
            if r and self.table_of(r):
                self.save(i)
                if v == 1:                                                # it edits the picked row: say which one
                    tb = self.use(self.table_of(r))
                    out = box(th["form"], "form", f' id="form{i}" method="post" action="/{self.name}/save/{i}"')
                    hid = f'{pad}  <input type="hidden" name="id" value="{{{{with .{tb.one}Picked}}}}{{{{.ID}}}}{{{{end}}}}">\n'
                    return out.replace("\n", "\n" + hid, 1)
                return box(th["form"], "form", f' id="form{i}" method="post" action="/{self.name}/save/{i}"')
            return box(th["form"], "form", ' onsubmit="return false"') if not r else f"{pad}<!-- not exported: a form that sends to an address -->\n"
        if k in ("heading", "text"):
            if r:
                tb, f = self.table_of(r), None
                if tb is None:
                    return f"{pad}<!-- not exported: a value read from an address -->\n"
                t = f"{{{{with .{self.use(tb).one}Picked}}}}{{{{.{self.fld(r)[2]}}}}}{{{{else}}}}-{{{{end}}}}"
            tag, cls = (["h1", "h2", "h3"][v], th["h"][v]) if k == "heading" else ("p", th["text"][v])
            return f'{pad}<{tag} class="{cls}">{t}</{tag}>\n'
        if k == "button":
            cls = th["btn"][v % 4] + (th["btn_lg"] if v >= 4 else "")
            if r and self.act(i):
                tb = self.table_of(r) or self.table_of(self.recs[self.recs[r][1]][3])
                return (f'{pad}<form class="{th["inline"]}" method="post" action="/{self.name}/act/{i}">\n'
                        f'{pad}  <input type="hidden" name="id" value="{{{{with .{tb.one}Picked}}}}{{{{.ID}}}}{{{{end}}}}">\n'
                        f'{pad}  <button class="{cls}">{t}</button>\n{pad}</form>\n')
            page = self.target(words)
            if not page and self.editing(i):                              # a plain button in an editing form lets the row go
                return f'{pad}<a class="{cls}" href="/{self.name}">{t}</a>\n'
            return f'{pad}<a class="{cls}" href="/{page}">{t}</a>\n' if page else f'{pad}<button type="button" class="{cls}">{t}</button>\n'
        if k == "save":
            return f'{pad}<button type="submit" form="form{r}" class="{th["btn"][v]}">{t}</button>\n'
        loose = bool(r) and self.in_form(i) is None                      # outside a form: it narrows the lists
        name = f'form="filters" name="f{i}"' if loose else f'name="c{i}"'
        ed = self.editing(i) if r and not loose else None                # in an editing form: it holds the picked row's value
        if ed:
            self.use(ed)
            fn, pk = self.fld(r)[2], f"{{{{with .{ed.one}Picked}}}}"
        if k in ("input", "textarea"):
            kind = ["text", "email", "password", "number", "search", "date"][v] if k == "input" else None
            value = f' value="{{{{.Query.Get "f{i}"}}}}"' if loose else f' value="{pk}{{{{.{fn}}}}}{{{{end}}}}"' if ed else ""
            step = ' step="any"' if kind == "number" else ""
            ctl = f'<input class="{th["input"]}" type="{kind}"{step} {name}{value}>' if kind else f'<textarea class="{th["input"]}" rows="4" {name}>{f"{pk}{{{{.{fn}}}}}{{{{end}}}}" if ed else ""}</textarea>'
            return f'{pad}<label class="w-100 w-full">\n{pad}  <span class="{th["label"]}">{t}</span>\n{pad}  {ctl}\n{pad}</label>\n'
        if k == "select":
            opts = [esc(self.recs[c][4]) for c in self.kids(i)]
            if loose:
                body = "".join(f'{pad}    <option{{{{if eq (.Query.Get "f{i}") "{o}"}}}} selected{{{{end}}}}>{o}</option>\n' for o in ["All"] + opts)
                extra = ' onchange="this.form.requestSubmit()"'
            else:
                on = (lambda o: f'{pk}{{{{if eq .{fn} "{o}"}}}} selected{{{{end}}}}{{{{end}}}}') if ed else (lambda o: "")
                body, extra = "".join(f"{pad}    <option{on(o)}>{o}</option>\n" for o in opts), ""
            return (f'{pad}<label class="w-100 w-full">\n{pad}  <span class="{th["label"]}">{t}</span>\n'
                    f'{pad}  <select class="{th["select"]}" {name}{extra}>\n{body}{pad}  </select>\n{pad}</label>\n')
        if k == "checkbox":
            on = f'{{{{if .Query.Get "f{i}"}}}} checked{{{{end}}}} onchange="this.form.requestSubmit()"' if loose else f"{pk}{{{{if .{fn}}}}} checked{{{{end}}}}{{{{end}}}}" if ed else (" checked" if v == 1 else "")
            return (f'{pad}<label class="{th["check"]}">\n{pad}  <input class="{th["check_input"]}" type="checkbox" value="yes" {name}{on}>\n'
                    f'{pad}  <span class="{th["check_label"]}">{t}</span>\n{pad}</label>\n')
        if k == "link":
            page = self.target(words)
            return f'{pad}<a class="{th["link"][v]}" href="{"/" + page if page else "#"}">{t}</a>\n'
        if k == "badge":
            return f'{pad}<span class="{th["badge"][v]}">{t}</span>\n'
        if k == "image":
            return f'{pad}<div class="{th["image"]}" style="height: {[10, 14, 18][v]}rem">{t}</div>\n'
        if k == "picture":
            return f'{pad}<img class="{th["picture"]}" src="{t}" alt="">\n'
        if k == "divider":
            return f'{pad}<hr class="{th["divider"]}">\n'
        if k == "alert":
            return f'{pad}<div class="{th["alert"][v]}">{t}</div>\n'
        if k == "avatar":
            size = [2, 3][v]
            return f'{pad}<span class="{th["avatar"]}" style="width: {size}rem; height: {size}rem">{esc("".join(w[0] for w in words.split()[:2]).upper())}</span>\n'
        if k == "stat":
            return f'{pad}<div>\n{pad}  <div class="{th["stat_label"]}">{t}</div>\n{pad}  <div class="{th["stat_value"]}">{self.stat(i)}</div>\n{pad}</div>\n'
        if k == "rows":
            return self.rows(i, pad)
        return f"{pad}<!-- {k} -->\n"

    def rows(self, i, pad):
        _, _, v, r, words = self.recs[i]
        th, tb = self.th, self.table_of(r)
        if tb is None:
            return f"{pad}<!-- not exported: a list read from an address -->\n"
        self.use(tb)
        fields = [self.fld(c) for c in self.kids(r) if self.recs[c][0] == "field"][:3 if v == 3 else None]
        pick, out = v >= 2, f'{pad}<table class="{th["table"]}">\n{pad}  <thead><tr>' + "".join(f"<th>{esc(f[0])}</th>" for f in fields) + ("<th></th>" if v == 1 else "") + "</tr></thead>\n"
        out += f"{pad}  <tbody>\n{pad}  {{{{range .{tb.many}}}}}\n"
        # a list whose words name a page opens that page about the picked row; otherwise the row is picked here
        to = f'/{self.target(words)}?pick_{tb.key}={{{{.ID}}}}' if self.target(words) else f'?{{{{pick $.Query "{tb.key}" .ID}}}}'
        out += f'{pad}    <tr{f""" class="{{{{if picked $.{tb.one}Picked .ID}}}}{th["row_on"]}{{{{end}}}}" style="cursor: pointer" onclick="location.href=&#39;{to}&#39;" """ if pick else ""}>\n'
        for f in fields:
            if f[1] == 3:                                                # a yes/no is a live tick box
                cell = (f'<form method="post" action="/{tb.key}/{{{{.ID}}}}/toggle/{f[3]}" onclick="event.stopPropagation()">'
                        f'<input class="{th["check_input"]}" type="checkbox"{{{{if .{f[2]}}}}} checked{{{{end}}}} onchange="this.form.requestSubmit()"></form>')
            else:
                cell = f"{{{{num .{f[2]}}}}}" if f[1] == 1 else f"{{{{.{f[2]}}}}}"
            out += f"{pad}      <td>{cell}</td>\n"
        if v == 1:
            out += f'{pad}      <td class="text-end text-right"><form method="post" action="/{tb.key}/{{{{.ID}}}}/delete"><button class="{th["btn"][3]}">Delete</button></form></td>\n'
        n = len(fields) + (v == 1)
        return out + f'{pad}    </tr>\n{pad}  {{{{else}}}}\n{pad}    <tr><td colspan="{n}" class="{th["muted"]}">No rows yet.</td></tr>\n{pad}  {{{{end}}}}\n{pad}  </tbody>\n{pad}</table>\n'

    # -- controller

    def stat(self, i):
        _, _, v, r, _ = self.recs[i]
        tb = self.table_of(r)
        if tb is None:
            return "<!-- not exported: a figure read from an address -->"
        self.use(tb)
        rows = f"all{tb.many}"
        if v == 0:
            self.load.append(f'	data["Stat{i}"] = len({rows})')
        elif v == 3:
            f = self.fld(r)
            self.load.append(f'	data["Stat{i}"] = "-"\n	if n := len({rows}); n > 0 {{\n		data["Stat{i}"] = fmt.Sprint({rows}[n-1].{f[2]})\n	}}')
        else:
            f = self.fld(r)
            self.load.append(f"	total{i} := 0.0\n	for _, x := range {rows} {{\n		total{i} += x.{f[2]}\n	}}\n"
                             + (f'	data["Stat{i}"] = num(total{i})' if v == 1 else f'	if len({rows}) > 0 {{\n		total{i} /= float64(len({rows}))\n	}}\n	data["Stat{i}"] = num(total{i})'))
        return f"{{{{.Stat{i}}}}}"

    def save(self, form):
        tb, then = self.table_of(self.recs[form][3]), self.target(self.recs[form][4])
        sets, typed, cols = [], [], []
        for c in range(1, len(self.recs)):
            k, _, v, r, _ = self.recs[c]
            if not r or self.in_form(c) != form or k not in ("input", "textarea", "select", "checkbox"):
                continue
            f = self.fld(r)
            cols.append(f)
            if f[1] == 1:
                sets.append(f'	row.{f[2]}, _ = strconv.ParseFloat(strings.ReplaceAll(strings.TrimSpace(r.FormValue("c{c}")), ",", ""), 64)')
            elif f[1] == 3:
                sets.append(f'	row.{f[2]} = r.FormValue("c{c}") != ""')
            else:
                sets.append(f'	row.{f[2]} = strings.TrimSpace(r.FormValue("c{c}"))')
            if k in ("input", "textarea"):
                typed.append(f'r.FormValue("c{c}")')
        update = ""
        if self.recs[form][2] == 1:                                       # an editing form: a picked row is changed, not added
            update = ('	if id, err := strconv.ParseInt(r.FormValue("id"), 10, 64); err == nil { // a row is picked: change it\n'
                      + "".join(f'		if err := models.Set{tb.one}(a.DB, id, "{f[3]}", row.{f[2]}); err != nil {{\n			http.Error(w, err.Error(), http.StatusInternalServerError)\n			return\n		}}\n' for f in cols)
                      + f'		http.Redirect(w, r, "/{then or self.name}", http.StatusSeeOther)\n		return\n	}}\n')
        self.routes.append((f"POST /{self.name}/save/{form}", f"{self.go}Save{form}"))
        self.handlers.append(f"""
// {self.go}Save{form} stores what the form holds as a new row of "{tb.name}".
func (a *App) {self.go}Save{form}(w http.ResponseWriter, r *http.Request) {{
	if strings.TrimSpace({' + '.join(typed) or '"x"'}) == "" {{ // nothing typed: not a row
		a.back(w, r, "/{self.name}")
		return
	}}
	var row models.{tb.one}
{chr(10).join(sets)}
{update}	if err := models.Insert{tb.one}(a.DB, row); err != nil {{
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}}
	{f'http.Redirect(w, r, "/{then}", http.StatusSeeOther) // then opens that page' if then else f'a.back(w, r, "/{self.name}")'}
}}
""")

    def act(self, i):
        """A button that does something to the picked row. -> whether it could be exported"""
        r = self.recs[i][3]
        k = self.recs[r][0]
        if k == "table" and self.table_of(r):
            tb, what, call = self.table_of(r), "deletes the picked row", "models.Delete{one}(a.DB, id)"
        elif k == "field" and self.table_of(r):
            tb, what, call = self.table_of(r), f'flips "{self.recs[r][4]}" on the picked row', f'models.Toggle{{one}}(a.DB, id, "{self.fld(r)[3]}")'
        elif k == "option" and self.recs[self.recs[r][1]][3] and self.table_of(self.recs[self.recs[r][1]][3]):
            f = self.recs[self.recs[r][1]][3]
            tb, what = self.table_of(f), f'sets "{self.recs[f][4]}" to "{self.recs[r][4]}" on the picked row'
            call = f'models.Set{{one}}(a.DB, id, "{self.fld(f)[3]}", {gostr(self.recs[r][4])})'
        else:
            return False
        self.routes.append((f"POST /{self.name}/act/{i}", f"{self.go}Act{i}"))
        self.handlers.append(f"""
// {self.go}Act{i} {what}.
func (a *App) {self.go}Act{i}(w http.ResponseWriter, r *http.Request) {{
	id, err := strconv.ParseInt(r.FormValue("id"), 10, 64)
	if err != nil {{ // no row picked
		a.back(w, r, "/{self.name}")
		return
	}}
	if err := {call.format(one=tb.one)}; err != nil {{
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}}
	a.back(w, r, "/{self.name}")
}}
""")
        return True

    def filters(self, tb):
        """Go lines that drop the rows the page's search box and filters rule out."""
        out = []
        for c in range(1, len(self.recs)):
            k, _, v, r, words = self.recs[c]
            if not r or self.in_form(c) is not None or k not in ("input", "select", "checkbox"):
                continue
            if k == "input" and self.table_of(r) is tb and self.recs[r][0] == "table":
                out.append(f'		if v := strings.ToLower(strings.TrimSpace(q.Get("f{c}"))); v != "" && !strings.Contains(x.SearchText(), v) {{ // {words}\n			continue\n		}}')
            elif self.recs[r][0] == "field" and self.table_of(r) is tb:
                f = self.fld(r)
                if k == "checkbox":
                    out.append(f'		if q.Get("f{c}") != "" && !x.{f[2]} {{ // {words}\n			continue\n		}}')
                else:
                    out.append(f'		if v := q.Get("f{c}"); v != "" && v != "All" && !strings.EqualFold(x.{f[2]}, v) {{ // {words}\n			continue\n		}}')
        return out

    def build(self):
        body = self.html(0)
        nav = "".join(f'    <a class="{{{{if eq .Page "{p}"}}}}{self.th["navlink_on"]}{{{{else}}}}{self.th["navlink"]}{{{{end}}}}" href="/{p}">{esc(p)}</a>\n' for p in self.pages)
        view = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{{{.App}}}} - {esc(self.name)}</title>
  {self.th["head_html"]}
</head>
<body class="{self.th["body"]}">
  <nav class="{self.th["topnav"]}">
    <span class="{self.th["brand"]}">{{{{.App}}}}</span>
{nav}  </nav>
  <form id="filters" method="get"></form>
  <main class="{self.th["shell"]}" style="{self.th["shell_style"]}">
{body}  </main>
</body>
</html>
"""
        load = []
        for tb in self.used:
            fl = self.filters(tb)
            load.append(f"""	all{tb.many}, err := models.List{tb.many}(a.DB)
	if err != nil {{
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}}
	shown{tb.many} := []models.{tb.one}{{}}
	for _, x := range all{tb.many} {{
{chr(10).join(fl)}
		shown{tb.many} = append(shown{tb.many}, x)
	}}
	data["{tb.many}"] = shown{tb.many}
	if id, err := strconv.ParseInt(q.Get("pick_{tb.key}"), 10, 64); err == nil {{ // the row picked in a list
		for i := range all{tb.many} {{
			if all{tb.many}[i].ID == id {{
				data["{tb.one}Picked"] = &all{tb.many}[i]
			}}
		}}
	}}""".replace("\n\n", "\n"))
        ctl = f"""package controllers

import (
	"fmt"
	"net/http"
	"strconv"
	"strings"

	"{self.module}/models"
)

var _, _, _ = fmt.Sprint, strconv.Itoa, strings.ToLower

// {self.go}Page shows the page "{self.name}" (views/{self.name}.html).
func (a *App) {self.go}Page(w http.ResponseWriter, r *http.Request) {{
	q := r.URL.Query()
	data := map[string]any{{"App": a.Name, "Page": "{self.name}", "Query": q}}
{chr(10).join(load)}
{chr(10).join(self.load)}
	a.render(w, "{self.name}.html", data)
}}
{"".join(self.handlers)}"""
        if not self.used and not self.handlers:
            ctl = ctl.replace(f'\n	"{self.module}/models"\n', "\n")
        return view, ctl


APP_GO = """package controllers

import (
	"database/sql"
	"fmt"
	"html/template"
	"net/http"
	"net/url"
	"strconv"

	"%(module)s/models"
)

var _ = models.Open

// App is what every handler needs: the database and the views.
type App struct {
	Name  string
	DB    *sql.DB
	Views *template.Template
}

// Funcs are the helpers the views call.
var Funcs = template.FuncMap{
	"num": num,
	// pick: the current address with one row of a table picked
	"pick": func(q url.Values, table string, id int64) string {
		out := url.Values{}
		for k, v := range q {
			out[k] = v
		}
		out.Set("pick_"+table, strconv.FormatInt(id, 10))
		return out.Encode()
	},
	// picked: is this the picked row?
	"picked": func(row any, id int64) bool {
		r, ok := row.(interface{ RowID() int64 })
		return ok && r.RowID() == id
	},
}

func num(x float64) string {
	if x == float64(int64(x)) {
		return strconv.FormatInt(int64(x), 10)
	}
	return fmt.Sprintf("%%.2f", x)
}

func (a *App) render(w http.ResponseWriter, view string, data map[string]any) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if err := a.Views.ExecuteTemplate(w, view, data); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
	}
}

// back returns to the page the request came from, so filters and the picked row are kept.
func (a *App) back(w http.ResponseWriter, r *http.Request, fallback string) {
	to := r.Header.Get("Referer")
	if to == "" {
		to = fallback
	}
	http.Redirect(w, r, to, http.StatusSeeOther)
}

// Routes connects every address to its handler.
func (a *App) Routes() *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) { http.Redirect(w, r, "/%(first)s", http.StatusSeeOther) })
%(routes)s
	return mux
}
%(tables)s"""

TABLE_ROUTES = """
func (a *App) delete%(one)s(w http.ResponseWriter, r *http.Request) {
	if id, err := strconv.ParseInt(r.PathValue("id"), 10, 64); err == nil {
		models.Delete%(one)s(a.DB, id)
	}
	a.back(w, r, "/")
}

func (a *App) toggle%(one)s(w http.ResponseWriter, r *http.Request) {
	if id, err := strconv.ParseInt(r.PathValue("id"), 10, 64); err == nil {
		models.Toggle%(one)s(a.DB, id, r.PathValue("column"))
	}
	a.back(w, r, "/")
}
"""

MAIN_GO = """// %(name)s: exported from records by ui/export_web.py. This is ordinary Go; change anything.
package main

import (
	"embed"
	"flag"
	"html/template"
	"log"
	"net/http"

	"%(module)s/controllers"
	"%(module)s/models"
)

//go:embed views/*.html
var views embed.FS

//go:embed static
var static embed.FS

func main() {
	addr := flag.String("addr", "localhost:8080", "where to listen")
	file := flag.String("db", "data.db", "the SQLite file")
	flag.Parse()
	db, err := models.Open(*file)
	if err != nil {
		log.Fatal(err)
	}
	app := &controllers.App{
		Name:  "%(name)s",
		DB:    db,
		Views: template.Must(template.New("").Funcs(controllers.Funcs).ParseFS(views, "views/*.html")),
	}
	mux := app.Routes()
	mux.Handle("GET /static/", http.FileServerFS(static))
	log.Printf("%(name)s on http://%%s", *addr)
	log.Fatal(http.ListenAndServe(*addr, mux))
}
"""

# ---------------------------------------------------------------- data


def seed(app, out, tables):
    """Copy the rows the app already has into the exported database. -> {table: rows copied}"""
    (out / "data.db").unlink(missing_ok=True)
    db = sqlite3.connect(out / "data.db")
    db.executescript(schema(tables))
    found, src = {}, app / "data.dsn"
    path = (app / src.read_text().strip()) if src.exists() else None
    for t in tables.values():
        rows = []
        if path and path.suffix.lower() == ".csv" and slug(path.stem) == t.key:
            with open(path, newline="") as f:
                rows = [{k.lower(): v for k, v in r.items()} for r in csv.DictReader(f)]
        elif path and path.exists() and path.suffix.lower() != ".csv":
            s = sqlite3.connect(path)
            s.row_factory = sqlite3.Row
            name = next((n for (n,) in s.execute("SELECT name FROM sqlite_master WHERE type = 'table'") if slug(n) == t.key), None)
            rows = [{k.lower(): r[k] for k in r.keys()} for r in s.execute(f'SELECT * FROM "{name}"')] if name else []
        else:
            store = pathlib.Path.home() / ".local/share/records-view/data.db"
            if store.exists():
                s, got = sqlite3.connect(store), {}
                for rid, field, value in s.execute("SELECT r.id, c.field, c.value FROM rows r JOIN cells c ON c.row = r.id WHERE lower(r.tbl) = lower(?) ORDER BY r.id", (t.name,)):
                    got.setdefault(rid, {})[field.lower()] = value
                rows = list(got.values())
        for r in rows:
            vals = []
            for name, ftype, _, _ in t.fields:
                v = r.get(name.lower())
                if ftype == 3:
                    v = int(str(v).strip().lower() in ("yes", "y", "1", "true", "t"))
                elif ftype == 1:
                    try:
                        v = float(str(v).replace(",", ""))
                    except ValueError:
                        v = None
                vals.append(v)
            rid = str(r.get("_id") or "").strip()                         # the app's own row ids are kept
            db.execute(f'INSERT INTO "{t.key}" ("_id", {", ".join(chr(34) + f[3] + chr(34) for f in t.fields)}) VALUES (?, {", ".join("?" for _ in t.fields)})',
                       [int(rid) if rid.isdigit() else None] + vals)
        found[t.name] = len(rows)
    db.commit()
    return found


def export(app, out, theme):
    app, out = pathlib.Path(app), pathlib.Path(out)
    pages, tables = load(app)
    if not pages:
        sys.exit(f"no pages in {app}")
    name = app.resolve().name
    module = re.sub(r"[^a-z0-9]", "", name.lower()) or "app"
    th = dict(THEMES[theme])
    for d in ("models", "views", "controllers", "static"):
        shutil.rmtree(out / d, ignore_errors=True)
        (out / d).mkdir(parents=True)
    (out / "static/readme.txt").write_text("Files here are served at /static/.\n")
    th["head_html"] = th["head"]
    if th["css_url"]:                                       # the stylesheet goes into the app, so it runs with no network
        try:
            (out / "static/app.css").write_bytes(urllib.request.urlopen(th["css_url"], timeout=20).read())
            th["head_html"] = th["head"].format(css="/static/app.css")
        except OSError:
            th["head_html"] = th["head"].format(css=th["css_url"])
    routes = []
    for p, recs in pages.items():
        pg = Page(p, recs, tables, list(pages), th, module)
        view, ctl = pg.build()
        (out / f"views/{p}.html").write_text(view)
        (out / f"controllers/{p.replace('-', '_')}_page.go").write_text(ctl)
        routes += [(f"GET /{p}", f"{pg.go}Page")] + pg.routes
    for t in tables.values():
        (out / f"models/{t.key}.go").write_text(model(t, module) + f"\n// RowID lets a view ask which row this is.\nfunc (row *{t.one}) RowID() int64 {{ return row.ID }}\n")
        routes += [(f"POST /{t.key}/{{id}}/delete", f"delete{t.one}"), (f"POST /{t.key}/{{id}}/toggle/{{column}}", f"toggle{t.one}")]
    (out / "models/schema.sql").write_text(schema(tables) or "-- this app keeps no rows\n")
    (out / "models/db.go").write_text(DB_GO)
    (out / "controllers/app.go").write_text(APP_GO % dict(
        module=module, first=next(iter(pages)), routes="\n".join(f'	mux.HandleFunc("{r}", a.{h})' for r, h in routes),
        tables="".join(TABLE_ROUTES % dict(one=t.one) for t in tables.values())))
    (out / "main.go").write_text(MAIN_GO % dict(name=name, module=module))
    if not (out / "go.mod").exists():
        (out / "go.mod").write_text(f"module {module}\n\ngo 1.22\n")
    found = seed(app, out, tables)
    if shutil.which("gofmt"):
        subprocess.run(["gofmt", "-w", str(out)], check=False)
    print(f"{out}: {len(pages)} pages, {len(tables)} tables ({', '.join(f'{k}: {v} rows' for k, v in found.items()) or 'no data'}), theme {theme}")
    print(f"  cd {out} && go mod tidy && go run .")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("app")
    ap.add_argument("out")
    ap.add_argument("--theme", choices=list(THEMES), default="bootstrap")
    a = ap.parse_args()
    export(a.app, a.out, a.theme)
