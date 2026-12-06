"""Build an app by talking: one page at a time, into a window that stays open.

    .venv/bin/python ui/chat.py apps/myapp

Then, at the prompt:

    main: a page with three links, to stock, orders and help
    stock: I need to track parts: the part, how many we have, and the shelf
    stock: also whether it needs reordering          (builds the page again from both sentences)
    /model customers: name, city, vip. orders: date, total. each order belongs to a customer
                                                     decide the app's tables first (the data-model specialist)
    /data parts.csv                                  use a CSV file or an SQLite database for the app's rows
    orders: a page that lists the parts              (a page over a table the app already has)
    /sink                                            add the kitchen-sink pages (every component)
    /export out/myapp tailwind                       write the app as a Go web project (ui/export_web.py)
    /pages   /show stock   /drop stock   /quit

Each page is a file of records in the app folder (`stock.records`), next to what was asked for
(`stock.request`). The model fires the records from its middle layer; the viewer (gui/) draws them
and runs them. A link whose words are the name of a page opens that page, so pages can be linked
before they exist.

Pages share data. Before each request the shell works out what the app already keeps (the tables
of the data file, and tables that other pages declared) and, if the request names one of them,
tells the model its columns, so the new page uses those and does not invent its own.

A page that keeps its own rows is called what you called it: "I need to track visitors: ..." keeps
"Visitors" whatever the model wrote, and the name stays put when the page is rebuilt.

What a refinement is today: the page's requests are joined and the page is built again from
scratch. The model is not yet trained to edit records that are already there.
"""
import argparse
import pathlib
import re
import subprocess
import sys
import time

import warnings

import torch

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("port", "ui"):
    sys.path.insert(0, str(ROOT / d))
import applib as al  # noqa: E402
import app_gen as gen  # noqa: E402
import chat_gen  # noqa: E402
import dsn  # noqa: E402
import kitchen_sink  # noqa: E402
import train_app as ta  # noqa: E402
from latent_port import _decoder_layers  # noqa: E402

slug = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("app", help="the app's folder (made if missing)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--ckpt", default=str(ROOT / "ui/ckpt_chat2"))
    ap.add_argument("--model-ckpt", default=str(ROOT / "ui/ckpt_model2"), help="the data-model specialist, for /model")
    ap.add_argument("--pace", type=float, default=0.02)
    ap.add_argument("--no-view", action="store_true")
    ap.add_argument("--say", action="append", default=[], help="a line to run as if typed (repeatable); then exit")
    a = ap.parse_args()
    app_dir = pathlib.Path(a.app)
    app_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer, logging
    logging.set_verbosity_error()
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
    heads = ta.Heads(base.config.get_text_config().hidden_size).to("cuda")
    model = PeftModel.from_pretrained(base, pathlib.Path(a.ckpt) / "lora")
    heads.load_state_dict(torch.load(pathlib.Path(a.ckpt) / "heads.pt", map_location="cuda"))
    hook = ta.Hook(heads)
    layers = _decoder_layers(base)
    layers[len(layers) // 2].register_forward_hook(hook)
    emb, data = model.get_input_embeddings(), ta.Data(tok)
    model.eval()

    exe = ROOT / "gui/target/release/records-view"
    if not a.no_view and exe.exists():
        subprocess.Popen([str(exe), str(app_dir)], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pages = lambda: sorted(p.stem for p in app_dir.glob("*.records"))

    def build(name, request):
        out = app_dir / f"{name}.records"

        class Live(al.App):                                # the window fills in as the records arrive
            def flush(self):
                out.write_text(self.stream())
                time.sleep(a.pace)

            def add(self, *x):
                r = super().add(*x); self.flush(); return r

            def say(self, piece):
                super().say(piece); self.flush()
        out.write_text("")
        t0 = time.time()
        app, used, ended = ta.generate(model, emb, heads, hook, data, request, "cuda", app=Live())
        tree = app.tree()
        kinds = [x[0] for x in tree]
        print(f"  {name}: {len(tree)} records in {used} positions, {time.time() - t0:.1f}s"
              + (f", {app.rejected} rejected and resent" if app.rejected else "") + ("" if ended else "  (did not finish)"))
        tables = [x[4] for x in tree if x[0] == "table"]
        if tables:
            print("  keeps: " + "; ".join(f"{t} ({', '.join(x[4] for x in tree if x[0] == 'field' and tree[x[1]][4] == t)})" for t in tables))
        links = [x[4] for x in tree if x[0] == "link"]
        missing = [l for l in links if slug(l) not in map(slug, pages())]
        if links:
            print("  links: " + ", ".join(links) + (f"   (no page yet for: {', '.join(missing)})" if missing else ""))

    NAME = re.compile(r"\b(?:keep track of|track of|tracker for|log of|list of|track|tracking|log|record|keep)\s+(?:(?:of|my|our|the|all|some)\s+)*"
                      r"(?!(?:with|for|so|that|when|it|them|each|every|what|how|who|which|where)\b)([a-z][a-z ]{1,28}?)\s*(?::|,|\.|;|\?|!| with\b| -|$)", re.I)

    def settle(name, first, given=None):
        """Call the page's own table what the person called it, and keep that name across rebuilds."""
        out, pin = app_dir / f"{name}.records", app_dir / f"{name}.table"
        recs = [l.split("\t") for l in out.read_text().splitlines()]
        tabs = [r for r in recs if r[0] == "table"]
        if len(tabs) != 1:
            return
        old = tabs[0][4]
        m = NAME.search(first)
        want = given or (pin.read_text().strip() if pin.exists() else m.group(1).strip().capitalize() if m else old)
        if not given and slug(dsn.singular(want)) == slug(dsn.singular(old)):      # the same name, give or take an s: keep the model's
            want = old
        pin.write_text(want + "\n")
        if want == old:
            return
        one = dsn.singular(want)
        for r in recs:
            if r[0] == "table" or (r[0] == "heading" and r[4] == old):
                r[4] = want
            elif r[4].lower().endswith(old.lower()) and r[0] in ("heading", "stat"):
                r[4] = r[4][:len(r[4]) - len(old)] + want.lower()
            elif r[4].startswith("Add ") and r[0] in ("heading", "save"):
                r[4] = "Add " + one
        out.write_text("".join("\t".join(r) + "\n" for r in recs))
        print(f"  called {want} (the model wrote {old})")

    spec = {}

    def schema(text):
        """The data-model specialist: a description -> the app's tables (data.model)."""
        ck = pathlib.Path(a.model_ckpt)
        if not (ck / "lora").exists():
            return print(f"  no data-model specialist at {ck}")
        if not spec:
            model.load_adapter(str(ck / "lora"), adapter_name="schema")
            spec["heads"] = ta.Heads(base.config.get_text_config().hidden_size).to("cuda")
            spec["heads"].load_state_dict(torch.load(ck / "heads.pt", map_location="cuda"))
        model.set_adapter("schema")
        hook.heads = spec["heads"]
        try:
            app, used, ended = ta.generate(model, emb, spec["heads"], hook, data, text, "cuda")
        finally:
            model.set_adapter("default")
            hook.heads = heads
        tree = app.tree()
        (app_dir / "data.model").write_text(app.stream())
        (app_dir / "data.model.request").write_text(text + "\n")
        print(f"  {sum(x[0] == 'table' for x in tree)} tables in {used} positions" + ("" if ended else "  (did not finish)"))
        for i, x in enumerate(tree):
            if x[0] == "table":
                fs = [(k, y) for k, y in enumerate(tree) if y[0] == "field" and y[1] == i]
                print(f"  {x[4]}: " + ", ".join(
                    y[4] + " (" + (al.FIELD_T[y[2]] if y[2] < 4 else "/".join(o[4] for o in tree if o[0] == "option" and o[1] == k) if y[2] == 4 else "-> " + tree[y[3]][4]) + ")" for k, y in fs))

    def modelled():
        """The tables of data.model, in the shape the pages are told about them. A link is told as text for now."""
        f = app_dir / "data.model"
        recs = [l.split("\t") for l in f.read_text().splitlines()] if f.exists() else []
        out = []
        for i, r in enumerate(recs):
            if r[0] == "table":
                fields = []
                for k, x in enumerate(recs):
                    if x[0] == "field" and int(x[1]) == i:
                        t = al.FIELD_T[int(x[2])]
                        fd = dict(name=x[4], type="text" if t == "link" else t)
                        if t == "choice":
                            fd["options"] = [y[4] for y in recs if y[0] == "option" and int(y[1]) == k] or ["Yes", "No"]
                        if t == "number":
                            fd["figure"] = "sum"
                        fields.append(fd)
                out.append(dict(table=r[4], one=dsn.singular(r[4]), fields=fields))
        return out

    def keeps(but=None):
        """Every table the app already has: the data model's, the data file's, then those declared on its pages
        (not on the page `but`, which is about to be rebuilt)."""
        out = modelled()
        f = app_dir / "data.dsn"
        if f.exists():
            path = pathlib.Path(f.read_text().strip())
            try:
                out += [d for d in dsn.introspect(path if path.is_absolute() else app_dir / path) if slug(d["table"]) not in [slug(o["table"]) for o in out]]
            except Exception as e:  # noqa: BLE001
                print(f"  could not read {path}: {e}")
        for page in app_dir.glob("*.records"):
            if page.stem == but:
                continue
            recs = [l.split("\t") for l in page.read_text().splitlines()]
            for i, r in enumerate(recs):
                if r[0] == "table" and slug(r[4]) not in [slug(d["table"]) for d in out]:
                    fields = []
                    for k, x in enumerate(recs):
                        if x[0] == "field" and int(x[1]) == i:
                            fd = dict(name=x[4], type=al.FIELD_T[int(x[2])])
                            sel = [j for j, y in enumerate(recs) if y[0] == "select" and int(y[3]) == k]
                            if fd["type"] == "choice":
                                fd["options"] = [y[4] for y in recs if y[0] == "option" and sel and int(y[1]) == sel[0]] or ["Yes", "No"]
                            if fd["type"] == "number":
                                fd["figure"] = "sum"
                            fields.append(fd)
                    out.append(dict(table=r[4], one=dsn.singular(r[4]), fields=fields))
        return out

    current, script = "main", list(a.say)
    print(f"app in {app_dir}: {', '.join(pages()) or 'no pages yet'}.  Type  name: what the page should be")
    while True:
        try:
            line = script.pop(0) if script else None if a.say else input(f"{current}> ")
        except EOFError:
            break
        if line is None:
            break
        line = line.strip()
        if a.say:
            print(f"> {line}")
        if not line:
            continue
        if line in ("/quit", "/q"):
            break
        if line == "/pages":
            print("  " + ", ".join(pages()))
        elif line == "/sink":
            for name, recs in zip(kitchen_sink.PAGES, [kitchen_sink.basics(), kitchen_sink.layout(), kitchen_sink.data()]):
                (app_dir / f"{name}.records").write_text(gen.check(recs).stream())
            print("  added " + ", ".join(kitchen_sink.PAGES))
        elif line.startswith("/model"):
            text = line[len("/model"):].strip()
            if text:
                schema(text)
            else:
                print("  " + (chat_gen.keeps(modelled()) if modelled() else "/model what the app keeps, in your own words"))
        elif line.startswith("/data"):
            path = pathlib.Path(line.split(None, 1)[1]).expanduser().resolve() if len(line.split()) > 1 else None
            if path is None or not path.exists():
                print("  /data FILE.csv  or  /data FILE.db")
                continue
            (app_dir / "data.dsn").write_text(str(path) + "\n")
            print("  " + chat_gen.keeps(keeps()))
        elif line.startswith("/export"):
            import export_web
            parts = line.split()
            export_web.export(app_dir, parts[1] if len(parts) > 1 else f"out/{app_dir.resolve().name}", parts[2] if len(parts) > 2 else "bootstrap")
        elif line.startswith("/show"):
            f = app_dir / f"{(line.split() + [current])[1]}.records"
            print("".join(f"  {i}: {l}" for i, l in enumerate(f.read_text().replace(chr(9), " ").splitlines(True))) if f.exists() else "  no such page")
        elif line.startswith("/drop"):
            for ext in ("records", "request", "table"):
                (app_dir / f"{(line.split() + [''])[1]}.{ext}").unlink(missing_ok=True)
        elif line.startswith("/"):
            print("  /pages  /show NAME  /drop NAME  /model WORDS  /data FILE  /sink  /export [DIR [bootstrap|tailwind]]  /quit")
        else:
            m = re.match(r"^([A-Za-z0-9][A-Za-z0-9 _-]{0,30}):\s+(.*)$", line)
            name, text = (m.group(1).strip().lower().replace(" ", "-"), m.group(2)) if m else (current, line)
            req = app_dir / f"{name}.request"
            said = (req.read_text().splitlines() if req.exists() and not m else []) + [text]   # `name:` starts the page over; a bare line adds to it
            req.write_text("\n".join(said) + "\n")
            if m:
                (app_dir / f"{name}.table").unlink(missing_ok=True)   # a fresh start may be about something else
            current = name
            words = slug(" ".join(said))
            known = [d for d in keeps(but=name) if slug(d["table"]) in words or slug(d["one"]) in words]
            if re.search(r"\b(buttons?|links?|menu|nav)\b", " ".join(said), re.I):
                known = []                                     # a page of buttons or links names other pages, not data
            if known:
                print("  using " + ", ".join(d["table"] for d in known))
            build(name, (chat_gen.keeps(known) + "\n" if known else "") + "\n".join(said))
            if not known:
                settle(name, said[0])
            elif len(known) == 1:                              # a page over a table the app has must use that table's name, or it would keep rows of its own
                settle(name, said[0], known[0]["table"])


if __name__ == "__main__":
    main()
