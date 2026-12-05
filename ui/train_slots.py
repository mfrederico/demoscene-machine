"""UI records, all slots at once.

Instead of sending one record after another, the model is given the request followed by 64 blank
slot positions and fills every slot in the same forward pass. The CPU then checks the whole draft,
marks the slots it rejects, and the draft goes back in for another pass. Training is denoising:
the model sees a partly blank, partly wrong version of the right page and must produce the right
page.

A slot's words are not generated. Every label on a page is quoted in the request, so each slot
points at where its words start and end in the request and the CPU copies them.

The model reads left to right, so a slot can see the draft of the slots before it, not after.

    .venv/bin/python ui/train_slots.py --steps 6000
    .venv/bin/python ui/train_slots.py --eval-only
"""
import argparse
import json
import pathlib
import random
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("port", "ui"):
    sys.path.insert(0, str(ROOT / d))
import uilib as ui  # noqa: E402
import ui_gen as gen  # noqa: E402
from train_ui import FEAT_W, WRITE_W, corrupt, decode, feat  # noqa: E402
from latent_port import _decoder_layers  # noqa: E402

S = ui.N_PARENT                    # slots
EMPTY = (ui.END, 0, 0)             # "no record in this slot"
STRIP = ' "\n,;:()'


class Heads(nn.Module):
    def __init__(self, D, K=256):
        super().__init__()
        self.write = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, WRITE_W))
        self.read_in = nn.Sequential(nn.Linear(FEAT_W, 512), nn.GELU(), nn.Linear(512, D))
        self.norm = nn.LayerNorm(D)
        self.q0, self.q1, self.key = nn.Linear(D, K), nn.Linear(D, K), nn.Linear(D, K)   # where a slot's words start / end
        self.K = K

    def point(self, hs, hp):
        """slot vectors [S, D], request vectors [P, D] -> start and end scores [S, P]"""
        hs, k = self.norm(hs), self.key(self.norm(hp))
        return self.q0(hs) @ k.T / self.K ** 0.5, self.q1(hs) @ k.T / self.K ** 0.5


class Grab:
    def __call__(self, _m, _i, out):
        self.h = out[0] if isinstance(out, tuple) else out


class Data:
    def __init__(self, tok):
        self.tok = tok
        self.nl = tok("\n", add_special_tokens=False)["input_ids"][0]

    def request(self, req, texts=()):
        """-> request token ids, and for each text the token span [first, last] that holds it (or None)."""
        p = self.tok.apply_chat_template([{"role": "user", "content": req}], add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)
        enc = self.tok(p, add_special_tokens=False, return_offsets_mapping=True)
        ids, off, base = enc["input_ids"], enc["offset_mapping"], p.index(req)
        spans = []
        for t in texts:
            m = re.search(r"(?<![A-Za-z])" + re.escape(t) + r"(?![A-Za-z])", req) if t else None
            if not m:
                spans.append(None); continue
            a, b = base + m.start(), base + m.end()
            tk = [j for j, (x, y) in enumerate(off) if x < b and y > a]
            ok = tk and self.words(ids, tk[0], tk[-1]) == t
            spans.append((tk[0], tk[-1]) if ok else None)
        return ids, spans

    def words(self, ids, a, b):
        return self.tok.decode(ids[a:b + 1]).strip(STRIP)


def verdicts(draft):
    """The CPU's check of a whole draft: -> (reply per slot, number of records before the first empty slot)."""
    n = next((i for i, r in enumerate(draft) if r[0] == ui.END), len(draft))
    return [ui.validate(draft[:i], *draft[i]) if i < n else ui.OK for i in range(len(draft))], n


def noisy(rng, recs, truth):
    """A damaged version of the right page, as the model's input. -> [(record or None, reply)] per slot"""
    r = 1.0 if rng.random() < 0.3 else rng.random()
    out = []
    for i, t in enumerate(truth):
        u = rng.random()
        if u < r:
            out.append((None, ui.OK))                               # blank
        elif u < r + (1 - r) * 0.12 and 0 < i < len(recs):
            bad, why = corrupt(rng, recs, i)                        # wrong, and the CPU said so
            out.append((bad, why) if bad else (t, ui.OK))
        elif u < r + (1 - r) * 0.2 and 0 < i < len(recs):           # wrong but acceptable: nobody flagged it
            k, p, v = t
            alt = (k, p, rng.randrange(ui.KINDS[k][2])) if rng.random() < 0.5 else (k, rng.randrange(i), v)
            out.append((alt, ui.OK) if alt != t and ui.validate([x for x in truth[:i]], *alt) == ui.OK else (t, ui.OK))
        else:
            out.append((t, ui.OK))
    return out


def forward(base, emb, heads, grab, ids, state, device):
    """request + 64 slot positions, one pass. state = [(record or None, reply)] per slot.
    -> record scores [S, WRITE_W], start scores [S, P], end scores [S, P]"""
    P = len(ids)
    e = emb(torch.tensor([ids], device=device))
    f = torch.stack([feat(why, i, rec) for i, (rec, why) in enumerate(state)]).to(device)
    e = torch.cat([e, heads.read_in(f).to(e.dtype)[None]], 1)        # a slot's input is its number and its current draft
    base.get_decoder()(inputs_embeds=e, use_cache=False)
    h = grab.h[0].float()
    s0, s1 = heads.point(h[P:], h[:P])
    return heads.write(h[P:]), s0, s1


@torch.no_grad()
def build(base, emb, heads, grab, data, req, device, passes=6, fault=None, tell=True):
    """Fill the slots, let the CPU check, go again until nothing changes.
    fault=i: after the first pass, damage slot i (a test). tell=False: the CPU's verdicts are withheld.
    -> tree after the first pass, final tree, passes used, whether the CPU accepted the final draft"""
    ids, _ = data.request(req)
    state, first, prev = [(None, ui.OK)] * S, None, None
    for n_pass in range(1, passes + 1):
        lg, s0, s1 = forward(base, emb, heads, grab, ids, state, device)
        _, k, p, v = decode(lg)
        draft = [(int(a), int(b), int(c)) for a, b, c in zip(k, p, v)]
        if fault is not None and n_pass == 1:
            draft[fault] = (draft[fault][0], S - 1, draft[fault][2])
        why, n = verdicts(draft)
        a = s0.argmax(-1)
        b = torch.stack([s1[i, a[i]:a[i] + 12].argmax() + a[i] for i in range(S)])
        tree = [(ui.NAMES[r[0]], r[1], r[2], data.words(ids, int(a[i]), int(b[i])) if ui.KINDS[r[0]][4] else "")
                for i, r in enumerate(draft[:n])]
        first = first or tree
        good = all(w == ui.OK for w in why[:n]) and n > 0
        if good and draft == prev:                         # accepted, and a further pass changed nothing
            break
        prev = draft
        state = [(r, w if tell else ui.OK) for r, w in zip(draft, why)]
    return first, tree, n_pass, good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--ckpt", default=str(ROOT / "ui/ckpt_slots"))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-n", type=int, default=40)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda"
    torch.manual_seed(args.seed)
    ck = pathlib.Path(args.ckpt)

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
    grab = Grab()
    layers = _decoder_layers(base)
    layers[len(layers) // 2].register_forward_hook(grab)
    emb, data = model.get_input_embeddings(), Data(tok)

    @torch.no_grad()
    def evaluate(tag):
        model.eval()
        r = dict(first=0, final=0, passes=0, fixed=0, blind=0, struct=0)
        for i in range(args.eval_n):
            req, recs = gen.page(9_000_000 + i)
            ref = list(recs)
            first, tree, n, good = build(base, emb, heads, grab, data, req, device)
            r["first"] += first == ref
            r["final"] += tree == ref and good
            r["struct"] += [t[:3] for t in tree] == [t[:3] for t in ref] and good
            r["passes"] += n
            k = 2 + i % (len(recs) - 2)
            _, t2, _, g2 = build(base, emb, heads, grab, data, req, device, fault=k)
            r["fixed"] += t2 == ref and g2
            _, t3, _, g3 = build(base, emb, heads, grab, data, req, device, fault=k, tell=False)
            r["blind"] += t3 == ref and g3
        n = args.eval_n
        m = {k: v / n for k, v in r.items()}
        print(f"[eval {tag}] pages exactly right {m['final']:.0%} ({m['first']:.0%} after the first pass; structure alone {m['struct']:.0%}); "
              f"{m['passes']:.1f} passes per page; one slot damaged after the first pass: page still right {m['fixed']:.0%} "
              f"with the CPU's verdicts, {m['blind']:.0%} without", flush=True)
        model.train()
        return m

    if args.eval_only:
        evaluate("saved model")
        return

    lora = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": heads.parameters(), "lr": args.head_lr}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30))
    rng = random.Random(args.seed)
    t0, agg, nospan = time.time(), [0.0, 0.0, 0.0], [0, 0]
    a, b = 1 + ui.N_KIND, 1 + ui.N_KIND + ui.N_PARENT
    model.train()
    for s in range(args.steps):
        req, recs = gen.page(rng.randrange(8_000_000))
        truth = [(ui.KIND[n], p, v) for n, p, v, _ in recs] + [EMPTY] * (S - len(recs))
        ids, spans = data.request(req, [t for *_, t in recs])
        lg, s0, s1 = forward(base, emb, heads, grab, ids, noisy(rng, recs, truth), device)
        t = torch.tensor(truth, device=device)
        rec = F.cross_entropy(lg[:, 1:a], t[:, 0]) + F.cross_entropy(lg[:, a:b], t[:, 1]) + F.cross_entropy(lg[:, b:], t[:, 2])
        idx = [i for i, sp in enumerate(spans) if sp]
        nospan[0] += sum(1 for (*_, tx), sp in zip(recs, spans) if tx and not sp); nospan[1] += sum(1 for *_, tx in recs if tx)
        sp = torch.tensor([spans[i] for i in idx], device=device)
        ptr = F.cross_entropy(s0[idx], sp[:, 0]) + F.cross_entropy(s1[idx], sp[:, 1])
        opt.zero_grad(set_to_none=True)
        (rec + ptr).backward()
        torch.nn.utils.clip_grad_norm_(lora + list(heads.parameters()), 1.0)
        opt.step(); sched.step()
        _, k, p, v = decode(lg)
        ex = ((k == t[:, 0]) & (p == t[:, 1]) & (v == t[:, 2]))[:len(recs)].float().mean().item()
        agg = [agg[0] + float(rec), agg[1] + float(ptr), agg[2] + ex]
        if (s + 1) % 50 == 0:
            print(f"step {s + 1:4d} records={agg[0] / 50:.4f} words={agg[1] / 50:.4f} slots right {agg[2] / 50:.1%} "
                  f"({(time.time() - t0) / (s + 1):.2f}s/step, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB; "
                  f"labels with no usable span {nospan[0]}/{nospan[1]})", flush=True)
            agg = [0.0, 0.0, 0.0]
        if (s + 1) % args.eval_every == 0 or s + 1 == args.steps:
            ck.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ck / "lora")
            torch.save(heads.state_dict(), ck / "heads.pt")
            m = evaluate(f"step {s + 1}")
            (ck / "metrics.json").write_text(json.dumps(dict(step=s + 1, **m), indent=2))


if __name__ == "__main__":
    main()
