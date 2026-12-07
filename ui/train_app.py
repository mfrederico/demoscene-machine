"""App records: train a small model to build working tools by firing records from its middle layer.

The dense scheme of ui/train_ui.py (one position per record, the CPU's reply fed back in as the
input of the next record position), with records that carry a fourth slot, `ref`, and the kinds
of ui/applib.py: tables, fields, controls bound to fields, save buttons, row lists, figures.

    .venv/bin/python ui/train_app.py --warm ui/ckpt_dense --steps 4000     # train (starts from the page model)
    .venv/bin/python ui/train_app.py --eval-only
    .venv/bin/python ui/train_app.py --ask 9000003 --view                  # build a test tool into a window
"""
import argparse
import json
import math
import pathlib
import random
import shutil
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("port", "ui"):
    sys.path.insert(0, str(ROOT / d))
import applib as al  # noqa: E402
import app_gen as gen  # noqa: E402
import ctllib as cl  # noqa: E402
from latent_port import _decoder_layers  # noqa: E402
from train_ui import Hook  # noqa: E402

SIZES = [al.N_KIND, al.N_PARENT, al.N_VARIANT, al.N_REF]            # the four slots of a record
WRITE_W = 1 + sum(SIZES)
N_REPLY = len(al.REPLY)
FEAT_W = 1 + N_REPLY + al.N_PARENT + sum(SIZES)


def feat(reply, nxt, rec=None):
    """What the CPU says back: accepted or why not, the number the next record will get, and the
    record it is answering."""
    f = torch.zeros(FEAT_W)
    f[0] = 1
    f[1 + reply] = 1
    f[1 + N_REPLY + min(nxt, al.N_PARENT - 1)] = 1
    if rec is not None:
        o = 1 + N_REPLY + al.N_PARENT
        for x, n in zip(rec, SIZES):
            f[o + min(x, n - 1)] = 1
            o += n
    return f


class Heads(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.write = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, WRITE_W))
        mlp = lambda: nn.Sequential(nn.Linear(FEAT_W, 512), nn.GELU(), nn.Linear(512, D))
        self.read_mid, self.read_in = mlp(), mlp()        # reply -> middle layer / -> input of the next record
        for m in (self.read_mid, self.read_in):
            nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
        with torch.no_grad():
            self.write[1].bias[0] = -4.0

    def warm(self, old):
        """Start from the heads of the page model (ui/train_ui.py): same slots, minus ref and two reply codes."""
        new = self.state_dict()
        for k, v in old.items():
            if v.shape == new[k].shape:
                new[k] = v
            elif k.startswith("write"):
                new[k][:v.shape[0]] = v                    # fire, kind, parent, variant; ref rows start fresh
            else:                                          # first layer of a read MLP: [1 | 4 replies | rest] -> [1 | 6 replies | rest | ref]
                new[k][:, :5] = v[:, :5]
                new[k][:, 1 + N_REPLY:1 + N_REPLY + v.shape[1] - 5] = v[:, 5:]
        self.load_state_dict(new)


def slots(lg):
    out, o = [], 1
    for n in SIZES:
        out.append(lg[..., o:o + n])
        o += n
    return out


def decode(lg):
    return tuple(int(s.argmax(-1)) for s in slots(lg))


def corrupt(rng, recs, k):
    """A wrong version of record k that the CPU will reject. -> (record, reply)"""
    name, p, v, r, _ = recs[k]
    kind = al.KIND[name]
    prior = [(al.KIND[n], pp, vv, rr) for n, pp, vv, rr, _ in recs[:k]]
    for _ in range(30):
        how = rng.randrange(5)
        if how == 0:
            bad = (kind, rng.randrange(k, al.N_PARENT), v, r)
        elif how == 1:
            leaves = [i for i, x in enumerate(prior) if not al.KINDS[x[0]][1]]
            if not leaves:
                continue
            bad = (kind, rng.choice(leaves), v, r)
        elif how == 2:
            if al.KINDS[kind][2] >= al.N_VARIANT:          # every variant number is real: nothing to get wrong
                continue
            bad = (kind, p, rng.randrange(al.KINDS[kind][2], al.N_VARIANT), r)
        elif how == 3:                                     # refers to the wrong thing
            bad = (kind, p, v, rng.randrange(1, al.N_REF))
        else:                                              # refers to a field of a type that does not fit
            if not r or prior[r][0] != al.KIND["field"]:
                continue
            others = [i for i, x in enumerate(prior) if x[0] == al.KIND["field"] and x[1] == prior[r][1] and x[2] != prior[r][2]]
            if not others:
                continue
            bad = (kind, p, v, rng.choice(others))
        reply = al.validate(prior, *bad)
        if reply != al.OK:
            return bad, reply
    return None, al.OK


class Data:
    def __init__(self, tok, p_natural=0.0, p_chat=0.0, p_schema=0.0, p_control=0.0, recheck=True):
        self.tok, self.p_natural, self.p_chat, self.p_schema, self.p_control = tok, p_natural, p_chat, p_schema, p_control
        self.recheck = recheck                                # the controller's END is answered (ui/ctllib.py)
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        (self.nl,) = tok("\n", add_special_tokens=False)["input_ids"]

    def enc(self, s):
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def prompt(self, req):
        return self.enc(self.tok.apply_chat_template([{"role": "user", "content": req}], add_generation_prompt=True,
                                                     tokenize=False, enable_thinking=False))

    def replay(self, ids, page, mid, inp):
        """Put a page that already exists into the sequence, as if its records had just been fired and
        accepted. page = [(number, record)]. Nothing is learned at these positions. -> the reply to its last record"""
        prev = feat(al.OK, page[0][0])
        for k, (_, (name, p, v, r, text)) in enumerate(page):
            ids.append(self.nl)
            inp.append((len(ids) - 1, prev))                 # says the number this record has
            prev = feat(al.OK, page[k + 1][0] if k + 1 < len(page) else 0, (al.KIND[name], int(p), int(v), int(r)))
            mid.append((len(ids) - 1, prev))
            ids.extend(self.enc(text) if text else [])
        return prev

    def wiring(self, rng, p_bug):
        """The controller's sequence: the request, the page replayed, then one position per wire."""
        import ctl_gen
        req, page, wires, others = ctl_gen.example(rng)
        bugs = set(rng.sample(range(len(wires)), min(len(wires), rng.choice([1, 1, 2])))) if rng.random() < p_bug else set()
        ids, tgt, mid, inp = self.prompt(req), {}, [], []
        state = cl.Wires(page, others)
        prev = self.replay(ids, state.shown(), mid, inp)
        start = len(ids)

        def emit(rec, reply, learn):
            nonlocal prev
            ids.append(self.nl)
            inp.append((len(ids) - 1, prev))
            tgt[len(ids) - 1] = rec if learn else None
            prev = feat(reply, state.at() + (reply == al.OK), rec)
            mid.append((len(ids) - 1, prev))

        def fire(k):
            name, p, v, r = wires[k]
            if k in bugs:
                bad, reply = ctl_gen.corrupt(rng, state, (name, p, v, r))
                if bad:
                    emit(bad, reply, False)
            emit((al.KIND[name], p, v, r), al.OK, True)
            state.add(al.KIND[name], p, v, r)

        # Some wires are held back, as if forgotten: the CPU's answer to END brings them out. Only wires
        # whose component the CPU would ask about can be held back, so every wire is still fired.
        late = {k for k in range(len(wires)) if rng.random() < 0.3} if self.recheck and rng.random() < 0.5 else set()
        for _ in range(6):
            sim = cl.Wires(page, others)
            for k, (name, p, v, r) in enumerate(wires):
                if k not in late:
                    sim.add(al.KIND[name], p, v, r)
            reached = set()
            while (c := sim.ask()) is not None:
                k = next((k for k in late if wires[k][1] == c), None)
                if k is not None:
                    reached.add(k)
                    sim.add(al.KIND[wires[k][0]], *wires[k][1:])
            if reached == late:
                break
            late = reached
        else:
            late = set()
        for k in range(len(wires)):
            if k not in late:
                fire(k)
        sure = not late                                      # an END that comes while wires are held back is not one to learn
        while True:
            c = state.ask() if self.recheck else None
            ids.append(self.nl)
            inp.append((len(ids) - 1, prev))
            tgt[len(ids) - 1] = (al.END, 0, 0, 0) if sure else None
            sure = True
            if c is None:
                break
            prev = feat(cl.NOT_DONE, state.at(), (al.END, c, 0, 0))     # "that one still does nothing"
            mid.append((len(ids) - 1, prev))
            k = next((k for k in late if wires[k][1] == c), None)
            if k is not None:                                # it was meant to do something: wire it
                late.discard(k)
                fire(k)
        ids.append(self.end)
        lab = [-100] * start + [self.nl] * (len(ids) - 1 - start) + [self.end]   # a wire has no words: after each comes the next
        lab[start] = -100                                    # the first wire position is given, not predicted
        return ids, lab, tgt, mid, inp

    def example(self, seed, p_bug=0.35):
        """Teacher-forced sequence for one request. -> ids, LM labels, head targets {pos: record or None},
        middle-layer replies [(pos, feat)], input replies [(pos, feat)]"""
        rng = random.Random(seed)
        if self.p_control and rng.random() < self.p_control:
            return self.wiring(rng, p_bug)
        req, recs = gen.example(seed, p_natural=self.p_natural, p_chat=self.p_chat, p_schema=self.p_schema)
        bugs = set(rng.sample(range(1, len(recs)), min(len(recs) - 1, rng.choice([1, 1, 2])))) if rng.random() < p_bug else set()
        ids = self.prompt(req)
        lab = [-100] * len(ids)
        tgt, mid, inp = {}, [], []
        prev = feat(al.OK, 0)

        def emit(k, rec, text, reply, learn):
            nonlocal prev
            ids.append(self.nl); lab.append(-100)          # the record position; its input is the previous reply
            inp.append((len(ids) - 1, prev))
            tgt[len(ids) - 1] = rec if learn else None
            prev = feat(reply, k + (reply == al.OK), rec)
            mid.append((len(ids) - 1, prev))
            words = self.enc(text) if reply == al.OK and text else []
            ids.extend(words); lab.extend(words)

        for k, (name, p, v, r, text) in enumerate(recs):
            if k in bugs:
                bad, reply = corrupt(rng, recs, k)
                if bad:
                    emit(k, bad, text, reply, False)
            emit(k, (al.KIND[name], p, v, r), text, al.OK, True)
        ids.append(self.nl); lab.append(-100)
        inp.append((len(ids) - 1, prev))
        tgt[len(ids) - 1] = (al.END, 0, 0, 0)
        ids.append(self.end); lab.append(self.end)
        for j in range(len(ids) - 1):                      # after a record: its first word, or the newline that opens the next
            if lab[j + 1] == -100 and ids[j + 1] == self.nl and ids[j] != self.end and j + 1 in tgt:
                lab[j + 1] = self.nl
        return ids, lab, tgt, mid, inp


def run(base, emb, heads, hook, ids, mid, inp, device):
    e = emb(torch.tensor([ids], device=device))
    d = torch.zeros_like(e)
    d[0, [p for p, _ in inp]] = heads.read_in(torch.stack([f for _, f in inp]).to(device)).to(e.dtype)
    hook.mode, hook.inject = "train", mid
    hs = base.get_decoder()(inputs_embeds=e + d, use_cache=False).last_hidden_state
    hook.inject = []
    return hs[0], hook.logits[0]


def losses(base, hs, wl, lab, tgt, device):
    lab = torch.tensor(lab, device=device)[1:]
    sel = lab != -100
    ce = F.cross_entropy(base.get_output_embeddings()(hs[:-1][sel]).float(), lab[sel])   # vocabulary layer only where a token is learned
    T = wl.shape[0]
    fire, known = torch.zeros(T, device=device), torch.ones(T, dtype=torch.bool, device=device)
    for j, r in tgt.items():
        fire[j], known[j] = 1, r is not None
    en = F.binary_cross_entropy_with_logits(wl[known, 0], fire[known], pos_weight=torch.tensor(4.0, device=device))
    pos = [j for j, r in tgt.items() if r is not None]
    want = torch.tensor([tgt[j] for j in pos], device=device)
    parts = slots(wl[pos])
    rec = sum(F.cross_entropy(s, want[:, i]) for i, s in enumerate(parts))
    exact = torch.stack([s.argmax(-1) == want[:, i] for i, s in enumerate(parts)]).all(0).float().mean().item()
    return ce, en + rec, exact


@torch.no_grad()
class Shallow:
    """Run only the layers up to the one the record head reads. A wire is four numbers taken there and
    has no words, so the layers above it would only say 'next wire', which is known anyway."""

    def __init__(self, model):
        full = _decoder_layers(model.get_base_model() if hasattr(model, "get_base_model") else model)
        self.at = next(m for m in model.modules() if getattr(m, "layers", None) is full)
        self.full, self.keep = full, len(full) // 2 + 1

    def __enter__(self):
        self.at.layers = nn.ModuleList(list(self.full)[:self.keep])

    def __exit__(self, *a):
        self.at.layers = self.full


def generate(model, emb, heads, hook, data, req, device, max_pos=600, fault=None, app=None, trace=None, page=None, others=(), shallow=None, recheck=False):
    """Free-running. The CPU (al.App) receives every record the head fires and answers it.
    fault=k: the first time record k arrives, damage it on the way.  -> app, positions used, ended properly
    page: records that are already there. They are replayed first (then the names of the app's other
    pages), and what the model then fires are wires into that page (ui/ctllib.py), not new records.
    shallow: stop at the layer the record head reads (the default when wiring; shallow=False runs every layer)."""
    if page and shallow is None:
        shallow = True
    if shallow is True:
        assert page, "only wires have no words"
        with Shallow(model):
            return generate(model, emb, heads, hook, data, req, device, min(max_pos, 2 * len(page) + 16), fault, app, trace, page, others, shallow="inner", recheck=recheck)
    app = app or (cl.Wires(page, others) if page else al.App())
    st = dict(prev=feat(al.OK, 0), ended=False, open=False, hit=False, bad=0, stop=False, rec=False)

    def step(lg):
        if not st["rec"]:
            return None
        rec = decode(lg)
        if rec[0] == al.END:
            c = app.ask() if recheck and hasattr(app, "ask") else None
            if c is None:
                st["ended"] = True
                return None
            if trace is not None:                            # the CPU does not take END yet: a component still does nothing
                trace.append((app.at(), (al.END, c, 0, 0), f"not done: {app.tree()[c][0]} {app.tree()[c][4]!r} (record {c}) still does nothing"))
            st["open"], st["bad"] = False, 0
            st["prev"] = feat(cl.NOT_DONE, app.at(), (al.END, c, 0, 0))
            return st["prev"]
        sent = rec
        if fault is not None and app.at() == fault and not st["hit"]:
            st["hit"], sent = True, (rec[0], al.N_PARENT - 1, rec[2], rec[3])
        reply = app.add(*sent)
        if trace is not None:
            trace.append((app.at() - (reply == al.OK), sent, al.REPLY[reply]))
        st["open"] = reply == al.OK
        st["bad"] = 0 if reply == al.OK else st["bad"] + 1
        st["stop"] = st["bad"] >= 4                        # the CPU gives up on a model that keeps sending the same wrong record
        st["prev"] = feat(reply, app.at(), sent)
        return st["prev"]

    ids, mid, inp = data.prompt(req), [], []
    if page:
        st["prev"] = data.replay(ids, app.shown(), mid, inp)
    e = emb(torch.tensor([ids], device=device))
    if inp:
        e = e.clone()
        e[0, [p for p, _ in inp]] += heads.read_in(torch.stack([f for _, f in inp]).to(device)).to(e.dtype)
    hook.mode, hook.inject, hook.step = "train", mid, None     # the request and the page in one pass, replies added where they belong
    out = model(inputs_embeds=e, use_cache=True)
    past, n, nxt = out.past_key_values, 0, data.nl
    hook.mode, hook.inject, hook.step = "gen", [], step
    while n < max_pos and not st["ended"]:
        e = emb(torch.tensor([[nxt]], device=device))
        st["rec"] = nxt == data.nl
        if st["rec"]:
            e = e + heads.read_in(st["prev"].to(device)).to(e.dtype)[None, None]
        out = model(inputs_embeds=e, past_key_values=past, use_cache=True)
        past, n = out.past_key_values, n + 1
        if st["ended"] or st["stop"]:
            break
        nxt = data.nl if shallow == "inner" else int(out.logits[0, -1].argmax())   # shallow: every position is a wire, until the head fires END
        if nxt == data.end:
            break
        if nxt != data.nl and st["open"]:
            app.say(data.tok.decode([nxt]))
    hook.step, hook.mode = None, "train"
    return app, n, st["ended"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--ckpt", default=str(ROOT / "ui/ckpt_app"))
    ap.add_argument("--warm", default=None, help="a page-model checkpoint (ui/ckpt_dense) to start from")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=40)
    ap.add_argument("--eval-natural", type=int, default=140)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ask", default=None, help="a request of your own, or the number of a test request")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--stream", default=None, help="with --ask: write accepted records here as they arrive (see gui/)")
    ap.add_argument("--view", action="store_true", help="with --ask: open the native viewer on the stream")
    ap.add_argument("--pace", type=float, default=0.05, help="pause after each record or word, so the window can be watched filling")
    ap.add_argument("--natural", type=float, default=0.0, help="share of non-page examples that are requests in ordinary words (ui/data)")
    ap.add_argument("--chat", type=float, default=0.0, help="share of non-page examples from ui/chat_gen.py (menus, turns, pages over existing data)")
    ap.add_argument("--schema", type=float, default=0.0, help="share of examples that are data models (ui/model_gen.py); 1 trains the data-model specialist")
    ap.add_argument("--control", type=float, default=0.0, help="share of examples that wire up an existing page (ui/ctl_gen.py); 1 trains the controller specialist")
    ap.add_argument("--no-recheck", action="store_true", help="controller: END is final, the CPU does not answer it (checkpoints before ui/ckpt_ctl8)")
    ap.add_argument("--accum", type=int, default=1, help="examples averaged into each update (steadier than one at a time, same memory)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.view and not args.stream:
        args.stream = "/dev/shm/ui_records.txt"
    device = "cuda"
    torch.manual_seed(args.seed)
    ck = pathlib.Path(args.ckpt)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model
    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0})
    heads = Heads(base.config.get_text_config().hidden_size).to(device)
    training = not (args.eval_only or args.ask)
    if (ck / "lora").exists() and not (training and args.warm):
        model = PeftModel.from_pretrained(base, ck / "lora", is_trainable=training)
        heads.load_state_dict(torch.load(ck / "heads.pt", map_location=device))
        print(f"loaded {ck}", flush=True)
    elif args.warm:
        model = PeftModel.from_pretrained(base, pathlib.Path(args.warm) / "lora", is_trainable=True)
        heads.warm(torch.load(pathlib.Path(args.warm) / "heads.pt", map_location=device))
        print(f"starting from {args.warm}", flush=True)
    else:
        model = get_peft_model(base, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                            "in_proj_qkv", "in_proj_z", "out_proj"], exclude_modules=r".*visual.*"))
    hook = Hook(heads)
    layers = _decoder_layers(base)
    layers[len(layers) // 2].register_forward_hook(hook)
    emb = model.get_input_embeddings()
    data = Data(tok, args.natural, args.chat, args.schema, args.control, recheck=not args.no_recheck)

    @torch.no_grad()
    def evaluate(tag, n=args.eval_n):
        model.eval()
        if args.control >= 1:
            # the controller specialist, on pages over kinds of table it never trained on. `exact` is every wire
            # right and nothing else wired; the per-behaviour counts say which wires go wrong.
            import ctl_gen
            rng, r, by = random.Random(13), dict(exact=0, fixed=0, idle=0, extra=0), {}
            what = lambda page, w: ("form:edit" + ("+open" if w[3] >= len(page) else "") if w[0] == "form" and w[2] else w[0] + ":open" if w[3] >= len(page) else w[0] if w[0] != "button" else
                                    "button:" + ("delete" if page[w[3]][0] == "table" else "set" if page[w[3]][2] == al.CHOICE else "flip"))
            for i in range(n):
                req, page, wires, others = ctl_gen.example(rng, held=True)
                app, _, ended = generate(model, emb, heads, hook, data, req, device, page=page, others=others, recheck=data.recheck)
                got = sorted(app.fired(), key=lambda w: w[1])   # held-back wires come after the rest: the order is not what is judged
                r["exact"] += ended and got == wires
                left = cl.Wires(app.tree(), others).idle()
                r["idle"] += sum(w[1] in left for w in wires)    # components that should do something and still do nothing
                r["extra"] += sum(g[1] not in [w[1] for w in wires] for g in got)
                for w in wires:
                    c = by.setdefault(what(page, w), [0, 0])
                    c[0] += w in got
                    c[1] += 1
                app2, _, e2 = generate(model, emb, heads, hook, data, req, device, page=page, others=others, fault=i % len(wires), recheck=data.recheck)
                r["fixed"] += e2 and sorted(app2.fired(), key=lambda w: w[1]) == wires
            m = dict(exact=r["exact"] / n, fault_fixed=r["fixed"] / n, **{"wire_" + k: v[0] / v[1] for k, v in by.items()})
            print(f"[eval {tag}] wiring pages over unseen kinds of table: every wire right {r['exact']}/{n}; one wire damaged in transit: still right {r['fixed']}/{n}\n"
                  "   wires right, by what they wire: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(by.items()))
                  + f"\n   left doing nothing though asked for: {r['idle']}; wired though not asked for: {r['extra']}" + ("" if data.recheck else "   (END not rechecked)"), flush=True)
            model.train()
            return m
        if args.schema >= 1:
            # the data-model specialist, on kinds of table it never trained on. `shape` is tables, fields,
            # types, options and links all right; `named` also has every table and field called what was asked.
            import model_gen
            rng, r = random.Random(11), dict(shape=0, named=0, n_named=0, fixed=0, links=[0, 0])
            for i in range(n):
                req, recs, told = model_gen.example(rng, held=True, told=True)
                app, _, ended = generate(model, emb, heads, hook, data, req, device)
                got = app.tree()
                shape = ended and [x[:4] for x in got] == [x[:4] for x in recs]
                r["shape"] += shape
                r["n_named"] += told
                r["named"] += told and ended and got == recs
                if any(x[2] == al.LINK for x in recs if x[0] == "field"):
                    r["links"][0] += shape
                    r["links"][1] += 1
                app2, _, e2 = generate(model, emb, heads, hook, data, req, device, fault=2 + i % (len(recs) - 2))
                r["fixed"] += e2 and [x[:4] for x in app2.tree()] == [x[:4] for x in recs]
            m = dict(exact=r["shape"] / n, schema_named=r["named"] / max(1, r["n_named"]), fault_fixed=r["fixed"] / n)
            print(f"[eval {tag}] data models for unseen kinds of table: shape right {r['shape']}/{n} (with links {r['links'][0]}/{r['links'][1]}); "
                  f"names right too {r['named']}/{r['n_named']} of those that say the names; one record damaged in transit: still right {r['fixed']}/{n}", flush=True)
            model.train()
            return m
        res = dict(tool=[0, 0], page=[0, 0], fixed=0, pos=0, recs=0, ended=0)
        for i in range(n):
            req, recs = gen.example(9_000_000 + i)
            app, used, ended = generate(model, emb, heads, hook, data, req, device)
            which = res["tool" if req.startswith("Build this tool") else "page"]
            which[0] += app.tree() == recs and ended
            which[1] += 1
            res["ended"] += ended
            res["pos"] += used
            res["recs"] += len(recs)
            app2, _, e2 = generate(model, emb, heads, hook, data, req, device, fault=2 + i % (len(recs) - 2))
            res["fixed"] += app2.tree() == recs and e2
        m = dict(exact=(res["tool"][0] + res["page"][0]) / n, tools=res["tool"][0] / max(1, res["tool"][1]), n_tools=res["tool"][1],
                 pages=res["page"][0] / max(1, res["page"][1]), n_pages=res["page"][1], ended=res["ended"] / n,
                 positions=res["pos"] / n, records=res["recs"] / n, fault_fixed=res["fixed"] / n)
        print(f"[eval {tag}] exactly right: tools {res['tool'][0]}/{res['tool'][1]}, pages {res['page'][0]}/{res['page'][1]}; "
              f"ended {m['ended']:.0%}; {m['positions']:.0f} positions for {m['records']:.1f} records; "
              f"one record damaged in transit: still right {m['fault_fixed']:.0%}", flush=True)
        if args.natural:
            # requests in ordinary words for kinds of tool that were never trained on. For the ones that name
            # fields there is a right answer: `wiring` ignores the words on the components, `exact` does not.
            # For the vague ones there is none: count the tools that came out complete and valid.
            held = gen.held_out()[:args.eval_natural]
            r = dict(ask=0, wiring=0, exact=0, vague=0, whole=0)
            for sort, req, recs in held:
                app, _, ended = generate(model, emb, heads, hook, data, req, device)
                got = app.tree()
                if sort == "ask":
                    r["ask"] += 1
                    r["wiring"] += ended and [x[:4] for x in got] == [x[:4] for x in recs]
                    r["exact"] += ended and got == recs
                else:
                    kinds = [x[0] for x in got]
                    r["vague"] += 1
                    r["whole"] += ended and all(k in kinds for k in ("table", "field", "form", "save", "rows"))
            m.update(natural_wiring=r["wiring"] / max(1, r["ask"]), natural_exact=r["exact"] / max(1, r["ask"]), vague_whole=r["whole"] / max(1, r["vague"]))
            m["exact"] = (m["exact"] + m["natural_wiring"]) / 2      # what "best checkpoint" goes by
            print(f"   ordinary words, unseen kinds of tool: of {r['ask']} that name fields, wiring right {r['wiring']}, "
                  f"labels too {r['exact']}; of {r['vague']} that name none, {r['whole']} gave a complete tool", flush=True)
        if args.chat:
            # the three chat skills, on kinds of tool that were never trained on
            import chat_gen
            fs = (chat_gen.menu, chat_gen.turns, chat_gen.context, chat_gen.pieces)
            r = {f.__name__: [0, 0] for f in fs}
            rng = random.Random(7)
            for i in range(120):
                f = fs[i % 4]
                req, recs = f(rng, held=True)
                app, _, ended = generate(model, emb, heads, hook, data, req, device)
                got = app.tree()
                ok = ended and (got == recs if f is not chat_gen.turns else [x[:4] for x in got] == [x[:4] for x in recs])
                r[f.__name__][0] += ok
                r[f.__name__][1] += 1
            m.update({"chat_" + k: v[0] / v[1] for k, v in r.items()})
            m["exact"] = (2 * m["exact"] + sum(v[0] / v[1] for v in r.values())) / 6
            print(f"   chat, unseen kinds of tool: menus {r['menu'][0]}/{r['menu'][1]} exact, follow-up turns {r['turns'][0]}/{r['turns'][1]} wiring right, "
                  f"pages over existing data {r['context'][0]}/{r['context'][1]} exact, buttons and text {r['pieces'][0]}/{r['pieces'][1]} exact", flush=True)
        model.train()
        return m

    if args.ask:
        model.eval()
        req = args.ask if not args.ask.isdigit() else gen.example(int(args.ask), 0.0)[0]
        live, tr = None, [] if args.trace else None
        if args.stream:                                    # for the native viewer (gui/): every accepted record, as it lands
            class Live(al.App):
                def flush(self):
                    pathlib.Path(args.stream).write_text(self.stream())
                    time.sleep(args.pace)

                def add(self, *a):
                    r = super().add(*a); self.flush(); return r

                def say(self, piece):
                    super().say(piece); self.flush()
            live = Live()
            pathlib.Path(args.stream).write_text("")
            if args.view:                                  # the window outlives this script
                import subprocess
                exe = ROOT / "gui/target/release/records-view"
                if exe.exists():
                    subprocess.Popen([str(exe), args.stream], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    time.sleep(1.5)
                else:
                    print(f"no viewer at {exe}: build it with  cd gui && cargo build --release")
        print(req)
        app, used, ended = generate(model, emb, heads, hook, data, req, device, app=live, trace=tr)
        for t in tr or []:
            print("  fired", t)
        print(gen.listing(app.tree()), end="")
        print(f"{used} positions, {app.rejected} rejected records, ended: {ended}")
        if args.ask.isdigit():
            ref = gen.example(int(args.ask), 0.0)[1]
            wrong = [i for i, (a, b) in enumerate(zip(app.tree(), ref)) if a != b]
            print("matches the reference" if app.tree() == ref else f"differs from the reference at record(s) {wrong[:5]} ({len(app.tree())} records, reference {len(ref)})")
        return
    if args.eval_only:
        evaluate("saved model")
        return

    lora = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": heads.parameters(), "lr": args.head_lr}], weight_decay=0.0)
    # warm up, then decay to a tenth: with a constant rate the page score swung between checkpoints
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * (0.1 + 0.45 * (1 + math.cos(math.pi * s / args.steps))))
    rng = random.Random(args.seed)
    t0, agg, best = time.time(), [0.0, 0.0, 0.0], -1.0
    model.train()
    for s in range(args.steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):                        # the gradients of several examples add up before one update
            ids, lab, tgt, mid, inp = data.example(rng.randrange(8_000_000))
            hs, wl = run(base, emb, heads, hook, ids, mid, inp, device)
            ce, hl, ex = losses(base, hs, wl, lab, tgt, device)
            ((ce + hl) / args.accum).backward()
            agg = [agg[0] + ce.item() / args.accum, agg[1] + hl.item() / args.accum, agg[2] + ex / args.accum]
        torch.nn.utils.clip_grad_norm_(lora + list(heads.parameters()), 1.0)
        opt.step(); sched.step()
        if (s + 1) % 50 == 0:
            print(f"step {s + 1:4d} lm={agg[0] / 50:.3f} head={agg[1] / 50:.4f} records right {agg[2] / 50:.1%} "
                  f"({(time.time() - t0) / (s + 1):.2f}s/step, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB)", flush=True)
            agg = [0.0, 0.0, 0.0]
        if (s + 1) % args.eval_every == 0 or s + 1 == args.steps:
            last = ck / "last"
            last.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(last / "lora")
            torch.save(heads.state_dict(), last / "heads.pt")
            m = evaluate(f"step {s + 1}")
            if m["exact"] + m["fault_fixed"] / 100 > best:   # keep the best checkpoint, not the last one
                best = m["exact"] + m["fault_fixed"] / 100
                shutil.rmtree(ck / "lora", ignore_errors=True)
                shutil.copytree(last / "lora", ck / "lora")
                shutil.copy(last / "heads.pt", ck / "heads.pt")
                if args.control >= 1 and data.recheck:
                    (ck / "recheck").write_text("END is answered: the CPU says which component still does nothing\n")
                (ck / "metrics.json").write_text(json.dumps(dict(step=s + 1, **m), indent=2))
                print(f"   kept as the best so far ({ck})", flush=True)


if __name__ == "__main__":
    main()
