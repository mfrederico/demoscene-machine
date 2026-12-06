"""UI records: train a small model to build pages by firing records from its middle layer.

Two ways for the model to keep its place while it does so:

  listing   the model writes a short line per record (`7: button 5 0 Save`) and the head fires at
            the end of the numbers. About 10 positions per record. The text is a scaffold only:
            the CPU receives the record from the head, and the words as plain tokens.
  dense     no listing. One position per record: the head fires, and the CPU's reply to that
            record (accepted as number k / rejected and why, plus the record itself) is fed back
            in as the input of the next record position. Only the words on a component are
            ordinary tokens.

In both, the CPU validates every record as it arrives (ui/uilib.py). A rejected record changes
nothing; the model is told why and has to send it again.

    .venv/bin/python ui/train_ui.py --mode dense   --ckpt ui/ckpt_dense   --steps 3000
    .venv/bin/python ui/train_ui.py --mode listing --ckpt ui/ckpt_listing --steps 3000
    .venv/bin/python ui/train_ui.py --mode dense --ckpt ui/ckpt_dense --eval-only
"""
import argparse
import json
import pathlib
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("port", "ui"):
    sys.path.insert(0, str(ROOT / d))
import uilib as ui  # noqa: E402
import ui_gen as gen  # noqa: E402
from latent_port import _decoder_layers  # noqa: E402

WRITE_W = 1 + ui.N_KIND + ui.N_PARENT + ui.N_VARIANT
FEAT_W = 1 + 4 + ui.N_PARENT + ui.N_KIND + ui.N_PARENT + ui.N_VARIANT


def feat(reply, nxt, rec=None):
    """What the CPU says back: accepted or why not, the number the next record will get, and the
    record it is answering."""
    f = torch.zeros(FEAT_W)
    f[0] = 1
    f[1 + reply] = 1
    f[5 + min(nxt, ui.N_PARENT - 1)] = 1
    if rec is not None:
        o = 5 + ui.N_PARENT
        f[o + rec[0]] = 1
        f[o + ui.N_KIND + min(rec[1], ui.N_PARENT - 1)] = 1
        f[o + ui.N_KIND + ui.N_PARENT + min(rec[2], ui.N_VARIANT - 1)] = 1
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


def decode(lg):
    k = lg[..., 1:1 + ui.N_KIND].argmax(-1)
    p = lg[..., 1 + ui.N_KIND:1 + ui.N_KIND + ui.N_PARENT].argmax(-1)
    v = lg[..., 1 + ui.N_KIND + ui.N_PARENT:].argmax(-1)
    return lg[..., 0] > 0, k, p, v


class Hook:
    """On the middle layer. Training: expose the head's output everywhere, add the given replies.
    Generation: call `step` with the newest position."""

    def __init__(self, heads):
        self.heads, self.mode, self.logits, self.inject, self.step = heads, "train", None, [], None

    def __call__(self, _m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        self.h = h                                         # for anything else that wants to read this layer (ui/datastore.py)
        if self.mode == "train":
            self.logits = self.heads.write(h.float())
            if not self.inject:
                return out
            d = torch.zeros_like(h)
            pos = [p for p, _ in self.inject]
            d[0, pos] = self.heads.read_mid(torch.stack([f for _, f in self.inject]).to(h.device)).to(h.dtype)
            h2 = h + d
        else:
            if self.step is None:
                return out
            f = self.step(self.heads.write(h[:, -1].float())[0])
            if f is None:
                return out
            h2 = h.clone()
            h2[0, -1] += self.heads.read_mid(f.to(h.device)).to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2


def corrupt(rng, recs, k):
    """A wrong version of record k that the CPU will reject. -> ((kind, parent, variant), reply)"""
    name, p, v, _ = recs[k]
    kind = ui.KIND[name]
    prior = [(ui.KIND[n], pp, vv) for n, pp, vv, _ in recs[:k]]
    for _ in range(20):
        how = rng.randrange(3)
        if how == 0:
            bad = (kind, rng.randrange(k, ui.N_PARENT), v)
        elif how == 1:
            leaves = [i for i, r in enumerate(prior) if not ui.KINDS[r[0]][1]]
            if not leaves:
                continue
            bad = (kind, rng.choice(leaves), v)
        else:
            if ui.KINDS[kind][2] >= ui.N_VARIANT:
                continue
            bad = (kind, p, rng.randrange(ui.KINDS[kind][2], ui.N_VARIANT))
        r = ui.validate(prior, *bad)
        if r != ui.OK:
            return bad, r
    return None, ui.OK


class Data:
    def __init__(self, tok, mode):
        self.tok, self.mode = tok, mode
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        self.nl = tok("\n", add_special_tokens=False)["input_ids"]
        assert len(self.nl) == 1
        self.nl = self.nl[0]

    def enc(self, s):
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def prompt(self, req):
        p = self.tok.apply_chat_template([{"role": "user", "content": req}], add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)
        return self.enc(p)

    def example(self, seed, p_bug=0.35):
        """Teacher-forced sequence for one page. -> ids, LM labels, head targets {pos: record or None},
        middle-layer replies [(pos, feat)], input replies [(pos, feat)], reference records."""
        rng = random.Random(seed)
        req, recs = gen.page(seed)
        bugs = set(rng.sample(range(1, len(recs)), min(len(recs) - 1, rng.choice([1, 1, 2])))) if rng.random() < p_bug else set()
        ids = self.prompt(req)
        lab = [-100] * len(ids)
        tgt, mid, inp = {}, [], []
        prev = feat(ui.OK, 0)                                  # nothing sent yet; the first record will be number 0
        dense = self.mode == "dense"

        def emit(k, rec, text, reply, learn):
            nonlocal prev
            name = ui.NAMES[rec[0]]
            f = feat(reply, k + (reply == ui.OK), rec)
            if dense:
                ids.append(self.nl); lab.append(-100)          # the record position; its input is the previous reply
                inp.append((len(ids) - 1, prev))
                fire = len(ids) - 1
                words = self.enc(text) if reply == ui.OK and text else []
                ids.extend(words); lab.extend(words)
            else:
                head = self.enc(f"{k}: {name} {rec[1]} {rec[2]}")
                words = self.enc(" " + text) if text else []
                line = head + words + [self.nl]
                fire = len(ids) + len(head) - 1
                ids.extend(line); lab.extend(line if learn else [-100] * len(line))
            tgt[fire] = rec if learn else None
            mid.append((fire, f))
            prev = f

        for k, (name, p, v, text) in enumerate(recs):
            if k in bugs:
                bad, r = corrupt(rng, recs, k)
                if bad:
                    emit(k, bad, text, r, False)
            emit(k, (ui.KIND[name], p, v), text, ui.OK, True)
        if dense:
            ids.append(self.nl); lab.append(-100)
            inp.append((len(ids) - 1, prev))
            tgt[len(ids) - 1] = (ui.END, 0, 0)
            ids.append(self.end); lab.append(self.end)
            # after a record position the next token is its first word, or the newline that opens the next record
            for j in range(len(ids) - 1):
                if lab[j + 1] == -100 and ids[j + 1] == self.nl and ids[j] != self.end:
                    lab[j + 1] = self.nl
        else:
            e = self.enc("END")
            tgt[len(ids) + len(e) - 1] = (ui.END, 0, 0)
            ids.extend(e + [self.nl, self.end]); lab.extend(e + [self.nl, self.end])
        return ids, lab, tgt, mid, inp, recs, req


def run(base, emb, heads, hook, ids, mid, inp, device):
    x = torch.tensor([ids], device=device)
    e = emb(x)
    if inp:
        d = torch.zeros_like(e)
        d[0, [p for p, _ in inp]] = heads.read_in(torch.stack([f for _, f in inp]).to(device)).to(e.dtype)
        e = e + d
    hook.mode, hook.inject = "train", mid
    hs = base.get_decoder()(inputs_embeds=e, use_cache=False).last_hidden_state
    hook.inject = []
    return hs[0], hook.logits[0]


def losses(base, hs, wl, lab, tgt, device, chunk=96):
    lab = torch.tensor(lab, device=device)[1:]
    sel = lab != -100
    h, y, W = hs[:-1][sel], lab[sel], base.get_output_embeddings()      # vocabulary layer only where a token is learned
    f = lambda x, z: F.cross_entropy(W(x).float(), z, reduction="sum")
    ce = sum(checkpoint(f, h[i:i + chunk], y[i:i + chunk], use_reentrant=False) for i in range(0, len(y), chunk)) / len(y)
    T = wl.shape[0]
    fire = torch.zeros(T, device=device)
    known = torch.ones(T, dtype=torch.bool, device=device)
    pos = [j for j, r in tgt.items() if r is not None]
    for j, r in tgt.items():
        fire[j] = 1
        known[j] = r is not None
    en = F.binary_cross_entropy_with_logits(wl[known, 0], fire[known], pos_weight=torch.tensor(4.0, device=device))
    r = torch.tensor([tgt[j] for j in pos], device=device)
    lg = wl[pos]
    a, b = 1 + ui.N_KIND, 1 + ui.N_KIND + ui.N_PARENT
    rec = F.cross_entropy(lg[:, 1:a], r[:, 0]) + F.cross_entropy(lg[:, a:b], r[:, 1]) + F.cross_entropy(lg[:, b:], r[:, 2])
    _, k, p, v = decode(lg)
    exact = ((k == r[:, 0]) & (p == r[:, 1]) & (v == r[:, 2])).float().mean().item()
    return ce, en + rec, exact


@torch.no_grad()
def generate(model, emb, heads, hook, data, req, device, max_pos=500, fault=None, read=True, trace=None, decoder=None, page=None):
    """Free-running. The CPU (ui.Page) receives every record the head fires and answers it.
    fault=k: the first time record k arrives, damage it on the way (a test of the reply path).
    read=False: the model is not told the replies.  -> page, positions used, ended properly"""
    pg, dense = page or ui.Page(), data.mode == "dense"
    st = dict(prev=feat(ui.OK, 0), ended=False, open=False, fired=False, hit=False, bad=0, stop=False)

    def step(lg):
        fire, k, p, v = decode(lg)
        if not dense and not bool(fire):
            return None
        if dense and not st["rec"]:
            return None
        rec = decoder(hook.h[0, -1].float()) if decoder else (int(k), int(p), int(v))
        st["fired"] = True
        if rec[0] == ui.END:
            st["ended"] = True
            return None
        sent = rec
        if fault is not None and len(pg.records) == fault and not st["hit"]:
            st["hit"], sent = True, (rec[0], ui.N_PARENT - 1, rec[2])
        reply = pg.add(*sent)
        if trace is not None:
            trace.append((len(pg.records) - (reply == ui.OK), sent, ui.REPLY[reply]))
        st["open"] = reply == ui.OK
        st["bad"] = 0 if reply == ui.OK else st["bad"] + 1
        if st["bad"] >= 4:                                 # the CPU gives up on a model that keeps sending the same wrong record
            st["stop"] = True
        st["prev"] = feat(reply, len(pg.records), sent)
        return st["prev"] if read else feat(ui.OK, len(pg.records) + (reply != ui.OK), rec)

    hook.mode, hook.step = "gen", None
    ids = data.prompt(req)
    out = model(inputs_embeds=emb(torch.tensor([ids], device=device)), use_cache=True)
    past, n = out.past_key_values, 0
    nxt = data.nl if dense else int(out.logits[0, -1].argmax())
    hook.step = step
    while n < max_pos and not st["ended"]:
        e = emb(torch.tensor([[nxt]], device=device))
        st["rec"] = dense and nxt == data.nl
        if st["rec"]:
            e = e + heads.read_in((st["prev"] if read else feat(ui.OK, len(pg.records))).to(device)).to(e.dtype)[None, None]
        st["fired"] = False
        out = model(inputs_embeds=e, past_key_values=past, use_cache=True)
        past, n = out.past_key_values, n + 1
        if st["ended"] or st["stop"]:
            break
        if not dense and not st["fired"] and st["open"] and nxt != data.nl:
            pg.say(data.tok.decode([nxt]))                 # listing: words after the numbers, up to the newline
        if not dense and nxt == data.nl:
            st["open"] = False
        nxt = int(out.logits[0, -1].argmax())
        if nxt == data.end:
            break
        if dense and nxt != data.nl and st["open"]:
            pg.say(data.tok.decode([nxt]))
    hook.step, hook.mode = None, "train"
    return pg, n, st["ended"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--mode", choices=["listing", "dense"], default="dense")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=40)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ask", default=None, help="a request of your own; the page is written to ui/out/ask.html")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--stream", default=None, help="with --ask: write accepted records here as they arrive (see gui/)")
    ap.add_argument("--view", action="store_true", help="with --ask: open the native viewer on the stream (implies --stream)")
    ap.add_argument("--pace", type=float, default=0.05, help="pause after each record or word, so the window can be watched filling")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.view and not args.stream:
        args.stream = "/dev/shm/ui_records.txt"
    device = "cuda"
    torch.manual_seed(args.seed)
    ck = pathlib.Path(args.ckpt or ROOT / f"ui/ckpt_{args.mode}")
    out_dir = ROOT / "ui/out"
    out_dir.mkdir(exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model
    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0})
    heads = Heads(base.config.get_text_config().hidden_size).to(device)
    if (ck / "lora").exists():
        model = PeftModel.from_pretrained(base, ck / "lora", is_trainable=not args.eval_only)
        heads.load_state_dict(torch.load(ck / "heads.pt", map_location=device))
        print(f"loaded {ck}", flush=True)
    else:
        model = get_peft_model(base, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                            "in_proj_qkv", "in_proj_z", "out_proj"], exclude_modules=r".*visual.*"))
    hook = Hook(heads)
    layers = _decoder_layers(base)
    layers[len(layers) // 2].register_forward_hook(hook)
    emb = model.get_input_embeddings()
    data = Data(tok, args.mode)

    @torch.no_grad()
    def evaluate(tag, n=args.eval_n, save=False):
        model.eval()
        res = dict(exact=0, ended=0, pos=0, html=0, fault_fixed=0, fault_blind=0, recs=0)
        pages = ""
        for i in range(n):
            req, recs = gen.page(9_000_000 + i)
            ref = [(a, b, c, d) for a, b, c, d in recs]
            pg, used, ended = generate(model, emb, heads, hook, data, req, device)
            res["exact"] += pg.tree() == ref and ended
            res["ended"] += ended
            res["pos"] += used
            res["recs"] += len(recs)
            res["html"] += len(data.enc(gen.check(recs).html(False)))
            k = 2 + i % (len(recs) - 2)                        # damage one record on the way to the CPU
            pg2, _, e2 = generate(model, emb, heads, hook, data, req, device, fault=k)
            res["fault_fixed"] += pg2.tree() == ref and e2
            pg3, _, e3 = generate(model, emb, heads, hook, data, req, device, fault=k, read=False)
            res["fault_blind"] += pg3.tree() == ref and e3
            if save and i < 8:
                pages += (f'<p class="mx-auto mt-10 max-w-3xl px-6 text-xs text-slate-400">{req}<br>[{args.mode}: {used} positions, '
                          f'{"matches the reference" if pg.tree() == ref else "differs from the reference"}]</p>\n' + pg.html(False))
        if save:
            (out_dir / f"model_{args.mode}.html").write_text(ui.render([], True).replace("</body>", pages + "</body>"))
        m = dict(exact=res["exact"] / n, ended=res["ended"] / n, positions=res["pos"] / n, html_tokens=res["html"] / n,
                 records=res["recs"] / n, fault_fixed=res["fault_fixed"] / n, fault_blind=res["fault_blind"] / n)
        print(f"[eval {tag}] pages exactly right {m['exact']:.0%}, ended {m['ended']:.0%}; {m['positions']:.0f} positions per page "
              f"({m['records']:.1f} records; the same pages as HTML: {m['html_tokens']:.0f} tokens); one record damaged in transit: "
              f"page still right {m['fault_fixed']:.0%} with the reply, {m['fault_blind']:.0%} without", flush=True)
        model.train()
        return m

    if args.ask:
        model.eval()
        tr = [] if args.trace else None
        req = args.ask if not args.ask.isdigit() else gen.page(int(args.ask))[0]
        live = None
        if args.stream:                                    # for the native viewer (gui/): every accepted record, as it lands
            class Live(ui.Page):
                def flush(self):
                    pathlib.Path(args.stream).write_text("".join(f"{n}\t{p}\t{v}\t0\t{t}\n" for n, p, v, t in self.tree()))
                    time.sleep(args.pace)

                def add(self, *a):
                    r = super().add(*a); self.flush(); return r

                def say(self, piece):
                    super().say(piece); self.flush()
            live = Live()
            pathlib.Path(args.stream).write_text("")
            if args.view:                                  # open the native window on the stream (it outlives this script)
                import subprocess
                exe = ROOT / "gui/target/release/records-view"
                if exe.exists():
                    subprocess.Popen([str(exe), args.stream], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    time.sleep(1.5)
                else:
                    print(f"no viewer at {exe}: build it with  cd gui && cargo build --release")
            print(req)
        pg, used, ended = generate(model, emb, heads, hook, data, req, device, trace=tr, page=live)
        for t in tr or []:
            print("  fired", t)
        (out_dir / "ask.html").write_text(pg.html())
        print("\n".join(f"{i}: {n} {p} {v} {t}" for i, (n, p, v, t) in enumerate(pg.tree())))
        print(f"{used} positions, {pg.rejected} rejected records, ended: {ended}; wrote {out_dir / 'ask.html'}")
        return
    if args.eval_only:
        evaluate("saved model", save=True)
        return

    lora = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": heads.parameters(), "lr": args.head_lr}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30))
    rng = random.Random(args.seed)
    t0, agg = time.time(), [0.0, 0.0, 0.0]
    model.train()
    for s in range(args.steps):
        ids, lab, tgt, mid, inp, _, _ = data.example(rng.randrange(8_000_000))
        hs, wl = run(base, emb, heads, hook, ids, mid, inp, device)
        ce, hl, ex = losses(base, hs, wl, lab, tgt, device)
        opt.zero_grad(set_to_none=True)
        (ce + hl).backward()
        torch.nn.utils.clip_grad_norm_(lora + list(heads.parameters()), 1.0)
        opt.step(); sched.step()
        agg = [agg[0] + float(ce), agg[1] + float(hl), agg[2] + ex]
        if (s + 1) % 50 == 0:
            print(f"step {s + 1:4d} lm={agg[0] / 50:.3f} head={agg[1] / 50:.4f} records right {agg[2] / 50:.1%} "
                  f"({(time.time() - t0) / (s + 1):.2f}s/step, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB)", flush=True)
            agg = [0.0, 0.0, 0.0]
        if (s + 1) % args.eval_every == 0 or s + 1 == args.steps:
            ck.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ck / "lora")
            torch.save(heads.state_dict(), ck / "heads.pt")
            m = evaluate(f"step {s + 1}", save=s + 1 == args.steps)
            (ck / "metrics.json").write_text(json.dumps(dict(step=s + 1, mode=args.mode, **m), indent=2))


if __name__ == "__main__":
    main()
