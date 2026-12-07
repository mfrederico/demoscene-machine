"""Read what a data file holds, so it can be handed to the model as "The app keeps: ...".

A data source is a CSV file (one table, named after the file, columns from the header row) or an
SQLite database (its tables). Types are worked out from declared types and from the values:
numbers, dates, yes/no, and a choice when a column only ever holds a few short values.

    python ui/dsn.py some.csv        # print what would be told to the model
"""
import csv
import pathlib
import re
import sqlite3
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

YES = {"yes", "no", "y", "n", "true", "false", "0", "1", "t", "f"}
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?$|^\d{1,2}/\d{1,2}/\d{2,4}$")


def is_number(v):
    try:
        float(v.replace(",", ""))
        return True
    except ValueError:
        return False


def kind(values, declared=""):
    """-> (type, options) for one column, from up to a few hundred of its values."""
    vals = [str(v).strip() for v in values if v is not None and str(v).strip() != ""]
    d = declared.upper()
    if "BOOL" in d or (vals and all(v.lower() in YES for v in vals) and not all(v in "01" for v in vals)) \
            or (vals and all(v in "01" for v in vals) and len(vals) >= 3):
        return "yes/no", None
    if "DATE" in d or "TIME" in d or (vals and all(DATE.match(v) for v in vals)):
        return "date", None
    if any(x in d for x in ("INT", "REAL", "NUM", "DEC", "FLOA", "DOUB")) or (vals and all(is_number(v) for v in vals)):
        return "number", None
    opts = list(dict.fromkeys(vals))
    if 2 <= len(opts) <= 4 and len(vals) >= 3 * len(opts) and all(len(o) <= 24 for o in opts):
        return "choice", opts
    return "text", None


def singular(name):
    w = name.lower().replace("_", " ")
    return w[:-3] + "y" if w.endswith("ies") else w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def spec(table, cols):
    """cols = [(name, declared type, values)]"""
    fields = []
    for name, declared, values in cols:
        t, opts = kind(values, declared)
        f = dict(name=name, type=t)
        if opts:
            f["options"] = opts
        if t == "number":                                    # a total makes sense unless it looks like an identifier or a year
            f["figure"] = "none" if re.search(r"(^|_| )(id|year|no|number|code|zip)$", name.lower()) else "sum"
        fields.append(f)
    return dict(table=table, one=singular(table), fields=fields)


def introspect(path):
    """-> [table spec] in the shape ui/chat_gen.py uses."""
    path = pathlib.Path(path)
    if path.suffix.lower() == ".csv":
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        head, body = (rows[0], rows[1:301]) if rows else ([], [])
        return [spec(path.stem, [(h, "", [r[i] for r in body if i < len(r)]) for i, h in enumerate(head) if h.lower() != "_id"])]   # _id: the viewer's row ids
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    out = []
    for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
        q = '"' + t.replace('"', '""') + '"'
        cols = [(c[1], c[2] or "") for c in db.execute(f"PRAGMA table_info({q})") if not (c[5] and c[1].lower() in ("id", "rowid", "_id"))]
        body = db.execute(f"SELECT {', '.join(chr(34) + c.replace(chr(34), chr(34) * 2) + chr(34) for c, _ in cols)} FROM {q} LIMIT 300").fetchall() if cols else []
        out.append(spec(t, [(c, d, [r[i] for r in body]) for i, (c, d) in enumerate(cols)]))
    return out


if __name__ == "__main__":
    import chat_gen
    print(chat_gen.keeps(introspect(sys.argv[1])))
