"""Build an app by talking: one page at a time, into a window that stays open.

    .venv/bin/python ui/chat.py apps/myapp

Then, at the prompt:

    main: a page with three links, to stock, orders and help
    stock: I need to track parts: the part, how many we have, and the shelf
    stock: also whether it needs reordering          (builds the page again from both sentences)
    /sink                                            add the kitchen-sink pages (every component)
    /pages   /show stock   /drop stock   /quit

Each page is a file of records in the app folder (`stock.records`), next to what was asked for
(`stock.request`). The model fires the records from its middle layer; the viewer (gui/) draws them
and runs them. A link whose words are the name of a page opens that page, so pages can be linked
before they exist.

What a refinement is today: the page's requests are joined and the page is built again from
scratch. The model is not yet trained to edit records that are already there.
"""
import argparse
import pathlib
import re
import subprocess
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("port", "ui"):
    sys.path.insert(0, str(ROOT / d))
import applib as al  # noqa: E402
import app_gen as gen  # noqa: E402
import kitchen_sink  # noqa: E402
import train_app as ta  # noqa: E402
from latent_port import _decoder_layers  # noqa: E402

slug = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("app", help="the app's folder (made if missing)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--ckpt", default=str(ROOT / "ui/ckpt_words"))
    ap.add_argument("--pace", type=float, default=0.02)
    ap.add_argument("--no-view", action="store_true")
    ap.add_argument("--say", action="append", default=[], help="a line to run as if typed (repeatable); then exit")
    a = ap.parse_args()
    app_dir = pathlib.Path(a.app)
    app_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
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
        elif line.startswith("/show"):
            f = app_dir / f"{(line.split() + [current])[1]}.records"
            print("".join(f"  {i}: {l}" for i, l in enumerate(f.read_text().replace(chr(9), " ").splitlines(True))) if f.exists() else "  no such page")
        elif line.startswith("/drop"):
            for ext in ("records", "request"):
                (app_dir / f"{(line.split() + [''])[1]}.{ext}").unlink(missing_ok=True)
        elif line.startswith("/"):
            print("  /pages  /show NAME  /drop NAME  /sink  /quit")
        else:
            m = re.match(r"^([A-Za-z0-9][A-Za-z0-9 _-]{0,30}):\s+(.*)$", line)
            name, text = (m.group(1).strip().lower().replace(" ", "-"), m.group(2)) if m else (current, line)
            req = app_dir / f"{name}.request"
            said = (req.read_text().splitlines() if req.exists() and not m else []) + [text]   # `name:` starts the page over; a bare line adds to it
            req.write_text("\n".join(said) + "\n")
            current = name
            build(name, " ".join(said))


if __name__ == "__main__":
    main()
