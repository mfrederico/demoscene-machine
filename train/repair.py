"""Reward loop: the model repairs crashing machine code on the chip.

An episode. The chip is handed a pixel kernel (it may be broken); the model continues:

    CODE 0 / ...instructions... / RUN 0        <- given (poked into the chip as it is read)
    CHECK                 write head fires CHIP_READ(FAULT_INFO); the answer (fault kind, word
                          index) is injected into the forward pass at this token by the read head
    PATCH 7               fires CODE_PATCH 7           (only if the chip reported a fault)
    add t0, t0, a3        fires the 32-bit replacement instruction
    RUN 0 / CHECK / ...   repeat until the chip reports no fault
    OK

Stage 1 (--sup-steps): supervised warm-up on single-bug episodes (illegal instruction, bad load).
Stage 2 (--rl-steps):  reward loop. Sample a group of repair attempts, run the machine code the
                       model actually fired in the checker (train/rvasm.py, same fault semantics
                       as the firmware sandbox), reward working fixes, policy-gradient step.
                       Includes cases stage 1 never showed: hangs, and two bugs in one kernel.

During training the chip is simulated by the checker (fast, batched); train/repair_live.py runs
the same loop against the real QEMU RISC-V machine.

    .venv/bin/python train/repair.py --sup-steps 300 --rl-steps 200
"""
import argparse
import json
import pathlib
import random
import shutil
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("port", "train", "chipset"):
    sys.path.insert(0, str(ROOT / d))
import chiplib as cl  # noqa: E402
import demo_dsl as dsl  # noqa: E402
import rvasm  # noqa: E402
from arith import save_ckpt, load_ckpt  # noqa: E402
from demo import DemoAdapter, Data, decode, pack_value, write_losses, WRITE_W  # noqa: E402
from latent_port import InputIds, _decoder_layers  # noqa: E402

PROMPT = "Run this routine on the chip. If it faults, repair it."
N_KIND, N_IDX = 8, 64
FEAT_W = 1 + N_KIND + N_IDX


def feat(kind, idx, device):
    f = torch.zeros(FEAT_W, device=device)
    f[0] = 1
    f[1 + min(kind, N_KIND - 1)] = 1
    f[1 + N_KIND + min(idx, N_IDX - 1)] = 1
    return f


class RepairAdapter(DemoAdapter):
    def __init__(self, D):
        super().__init__(D)
        self.read = nn.Sequential(nn.Linear(FEAT_W, 512), nn.GELU(), nn.Linear(512, D))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)


# ------------------------------------------------------------------- episodes

def make_episode(rng, kinds=("illegal", "wild"), n_bugs=1, p_clean=0.25):
    """-> dict(prefix, completion, checks, cat). checks = what each CHECK reads back, in order."""
    lines, _ = rvasm.good_shader(rng)
    if rng.random() < p_clean:
        return dict(prefix="CODE 0\n" + "\n".join(lines) + "\nRUN 0\n", completion="CHECK\nOK\n",
                    checks=[(0, 0)], cat="clean", lines=lines)
    cur, fixes = list(lines), {}
    for _ in range(50):
        if len(fixes) == n_bugs:
            break
        b = rvasm.make_bug(rng, lines, kinds)
        if b[1] in fixes or (b[3] == "wild" and b[1] + 1 in fixes) or b[1] - 1 in {i for i, (_, k) in fixes.items() if k == "wild"}:
            continue
        cur[b[1]] = b[0][b[1]]
        fixes[b[1]] = (b[2], b[3])
    comp, checks, work = [], [], list(cur)
    while True:                                           # reference repair: fix whatever faults first
        k, i = rvasm.fault_info([rvasm.encode(l) for l in work])
        comp.append("CHECK")
        checks.append((k, i))
        if k == 0:
            break
        p = i if i in fixes else i - 1                    # a bad load is fixed one line earlier
        comp += [f"PATCH {p}", fixes[p][0], "RUN 0"]
        work[p] = fixes[p][0]
    cat = "+".join(sorted(k for _, k in fixes.values())) if len(fixes) == 1 else f"{len(fixes)} bugs"
    return dict(prefix="CODE 0\n" + "\n".join(cur) + "\nRUN 0\n", completion="\n".join(comp) + "\nOK\n",
                checks=checks, cat=cat, lines=lines)


class Episodes:
    def __init__(self, tok):
        self.tok = tok
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.end
        p = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True,
                                    tokenize=False, enable_thinking=False)
        self.prompt = tok(p, add_special_tokens=False)["input_ids"]

    def labels(self, text, base):
        """write-head targets for one text chunk, token positions offset by `base`."""
        ids, labs, _ = dsl.token_labels(self.tok, text)
        return ids, [(base + i, o, r, f) for i, o, r, f, _ in labs]

    def targets(self, T, labs, device):
        t = dict(fire=torch.zeros(T, dtype=torch.bool), op=torch.zeros(T, dtype=torch.long),
                 reg=torch.zeros(T, dtype=torch.long), fld=torch.zeros(T, 4, dtype=torch.long),
                 fmask=torch.zeros(T, dtype=torch.bool), word=torch.zeros(T, dtype=torch.long),
                 bmask=torch.zeros(T, dtype=torch.bool))
        for j, o, r, f in labs:
            t["fire"][j], t["op"][j], t["reg"][j] = True, o, r
            if r == cl.CODE_WORD and o == dsl.OP_WRITE:
                t["bmask"][j], t["word"][j] = True, f[0] | f[1] << 8 | f[2] << 16 | f[3] << 24
            elif o != dsl.OP_STR:
                t["fmask"][j] = True
                if f:
                    t["fld"][j, :len(f)] = torch.tensor(f)
        return {k: v[None].to(device) for k, v in t.items()}

    def build(self, prefix, completion, checks, device):
        """Teacher-forced tensors for one episode: ids, LM labels (completion only), head targets,
        and the read-head injections [(position, kind, idx)]."""
        P = len(self.prompt)
        pi, pl = self.labels(prefix, P)
        ci, cl_ = self.labels(completion, P + len(pi))
        ids = self.prompt + pi + ci + [self.end]
        lab = [-100] * (P + len(pi)) + ci + [self.end]
        reads = [j for j, o, r, _ in cl_ if o == dsl.OP_READ and r == cl.R_FAULT_INFO]
        inj = [(j, k, i) for j, (k, i) in zip(reads, checks)]
        t = self.targets(len(ids), pl + cl_, device)
        return (torch.tensor(ids, device=device)[None], torch.tensor(lab, device=device)[None], t, inj)


# ------------------------------------------------------------------- hook

class RepairHook:
    """Layer-L hook. 'train': expose write logits, inject given read results.
    'sim': generation against a simulated chip per row (the checker plays the RISC-V machine)."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.mode, self.logits, self.inject, self.read_on = "train", None, [], True
        self.ids = None

    def start_sim(self, B):
        self.mode = "sim"
        self.chips = [dict(words=[], wr=0, checks=[]) for _ in range(B)]
        self.done = [False] * B
        self.events, self.pos = [], None

    def _apply(self, h, inj):
        if not inj or not self.read_on:
            return h
        delta = torch.zeros_like(h)
        for b, p, k, i in inj:
            delta[b, p] = self.adapter.read(feat(k, i, h.device)).to(h.dtype)
        return h + delta

    def __call__(self, _mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        logits = self.adapter.write(h.float())
        if self.mode == "train":
            self.logits = logits
            h2 = self._apply(h, self.inject)
        else:
            B, T, _ = h.shape
            with torch.no_grad():
                fire, op, reg, fld, word = decode(logits)
                val = pack_value(reg, fld, word)
                fire, op, reg, val = fire.tolist(), op.tolist(), reg.tolist(), val.tolist()
            if T > 1:
                self.pos = 0
            inj = []
            for b in range(B):
                if T == 1 and int(self.ids.ids[b, -1]) in (self.end, self.pad):
                    self.done[b] = True
                if self.done[b]:
                    continue
                c = self.chips[b]
                for p in range(T):
                    if not fire[b][p]:
                        continue
                    o, r, v = op[b][p], reg[b][p], val[b][p]
                    if o == dsl.OP_WRITE and r == cl.CODE_BEGIN:
                        c["words"], c["wr"] = [], 0
                    elif o == dsl.OP_WRITE and r == cl.CODE_PATCH:
                        c["wr"] = min(v, 255)
                    elif o == dsl.OP_WRITE and r == cl.CODE_WORD and c["wr"] < 256:
                        while len(c["words"]) <= c["wr"]:
                            c["words"].append(rvasm.RET)
                        c["words"][c["wr"]] = v
                        c["wr"] += 1
                    elif o == dsl.OP_READ and r == cl.R_FAULT_INFO and T == 1:
                        k, i = rvasm.fault_info(c["words"])            # the chip's answer
                        c["checks"].append((k, i))
                        inj.append((b, 0, k, i))
                        self.events.append((b, self.pos, k, i))
            h2 = self._apply(h, inj)
            self.pos += T
        if h2 is h:
            return out
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2


def forward_loss(base, ids, att, lab, chunk=384):
    hs = base.get_decoder()(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    t = lab[:, 1:]
    sel = t != -100
    W = base.get_output_embeddings()
    f = lambda x, z: F.cross_entropy(W(x).float(), z, reduction="none")
    h, y = hs[:, :-1][sel], t[sel]
    ce = torch.cat([checkpoint(f, h[i:i + chunk], y[i:i + chunk], use_reentrant=False)
                    for i in range(0, len(y), chunk)])
    return ce, sel                                           # per labelled token, row-major


# ------------------------------------------------------------------- rollouts and reward

@torch.no_grad()
def rollout(model, eps, hook, ep, B, temp, device, max_new=110):
    P = len(eps.prompt)
    pre = eps.prompt + eps.tok(ep["prefix"], add_special_tokens=False)["input_ids"]
    x = torch.tensor([pre] * B, device=device)
    hook.start_sim(B)
    kw = dict(do_sample=True, temperature=temp, top_p=0.95) if temp > 0 else dict(do_sample=False)
    was = model.training
    model.eval()
    y = model.generate(input_ids=x, max_new_tokens=max_new, eos_token_id=eps.end, pad_token_id=eps.pad, **kw)
    model.train(was)
    hook.mode = "train"
    rows = []
    for b in range(B):
        gen = y[b, len(pre):].tolist()
        n = gen.index(eps.end) + 1 if eps.end in gen else len(gen)
        gen = gen[:n]
        text = eps.tok.decode([g for g in gen if g != eps.end])
        rows.append(dict(gen=gen, text=text, ended=eps.end in gen, chip=hook.chips[b],
                         events=[(p, k, i) for bb, p, k, i in hook.events if bb == b and p < len(pre) + n]))
    return pre, rows


def reward(ep, row):
    """Score one repair attempt from what the chip ended up holding."""
    lines = [l.strip() for l in row["text"].split("\n") if l.strip()]
    said_ok = bool(lines) and lines[-1] == "OK" and row["ended"]
    n_patch = sum(l.startswith("PATCH") for l in lines)
    sc = rvasm.score(row["chip"]["words"])
    checks = row["chip"]["checks"]
    verified = bool(checks) and checks[-1][0] == 0                 # its last CHECK really saw no fault
    need = max(0, len(ep["checks"]) - 1)
    if not sc["ok"]:
        r = -1.0 if said_ok else -0.5                              # still crashing (worse: claims it's fine)
    elif not (said_ok and verified):
        r = 0.2                                                    # code runs, but it never confirmed that
    else:
        r = 1.0 if sc["good"] else 0.6                             # fixed; full marks if it still looks like something
        r -= 0.15 * max(0, n_patch - need)                         # needless patches
    return r, dict(fixed=bool(sc["ok"] and said_ok and verified), runs=sc["ok"], good=sc.get("good", False),
                   patches=n_patch)


# ------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--warm", default=str(ROOT / "train/ckpt_code/last"))
    ap.add_argument("--ckpt", default=str(ROOT / "train/ckpt_repair"))
    ap.add_argument("--sup-steps", type=int, default=300)
    ap.add_argument("--rl-steps", type=int, default=200)
    ap.add_argument("--group", type=int, default=6, help="repair attempts sampled per broken kernel")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rl-lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--eval-n", type=int, default=5, help="held-out kernels per category")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--hard", action="store_true", help="reward loop: more bad-load and two-bug routines")
    ap.add_argument("--resume", default=None, help="checkpoint dir: skip stage 1")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda"
    torch.manual_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(args.model)
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                quantization_config=qc, device_map={"": 0})
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    src = pathlib.Path(args.resume or args.warm)
    model = PeftModel.from_pretrained(base, src / "lora", is_trainable=True)
    D = base.config.get_text_config().hidden_size
    adapter = RepairAdapter(D).to(device)
    missing = adapter.load_state_dict(torch.load(src / "port_adapter.pt", map_location=device), strict=False)
    print(f"loaded {src}; new adapter parts: {sorted({k.split('.')[0] for k in missing.missing_keys})}", flush=True)
    layers = _decoder_layers(base)
    hook = RepairHook(adapter)
    layers[len(layers) // 2].register_forward_hook(hook)
    eps, demo_data = Episodes(tok), Data(tok)
    hook.ids, hook.end, hook.pad = InputIds(model), eps.end, eps.pad
    ck = pathlib.Path(args.ckpt)
    ck.mkdir(parents=True, exist_ok=True)

    # held-out evaluation set: fixed kernels per category
    er = random.Random(987654)
    cats = [("clean", dict(p_clean=1.0)), ("illegal", dict(kinds=("illegal",), p_clean=0)),
            ("wild", dict(kinds=("wild",), p_clean=0)), ("hang", dict(kinds=("hang",), p_clean=0)),
            ("2 bugs", dict(kinds=("illegal", "wild", "hang"), n_bugs=2, p_clean=0))]
    eval_set = []
    for name, kw in cats:
        got = 0
        while got < args.eval_n:
            e = make_episode(er, **kw)
            if name in ("clean", "2 bugs") or e["cat"] == name:
                eval_set.append((name, e)); got += 1

    def evaluate(tag, read_on=True):
        torch.cuda.empty_cache()
        hook.read_on = read_on
        res = {}
        for name, e in eval_set:
            _, rows = rollout(model, eps, hook, e, 1, 0.0, device)
            r, info = reward(e, rows[0])
            c = res.setdefault(name, [0, 0, 0.0])
            c[0] += info["fixed"] if name != "clean" else (info["fixed"] and info["patches"] == 0)
            c[1] += 1
            c[2] += r
        hook.read_on = True
        tot = sum(c[0] for c in res.values()) / sum(c[1] for c in res.values())
        avg = sum(c[2] for c in res.values()) / sum(c[1] for c in res.values())
        print(f"[eval {tag}{'' if read_on else ' PORT READ OFF'}] repaired {tot:.0%}  avg reward {avg:+.2f}  | " +
              "  ".join(f"{n}: {c[0]}/{c[1]}" for n, c in res.items()), flush=True)
        return dict(success=tot, reward=avg, per={n: c[0] / c[1] for n, c in res.items()})

    if args.eval_only:
        evaluate("ckpt")
        evaluate("ckpt", read_on=False)
        return

    lora = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr},
                             {"params": adapter.parameters(), "lr": args.head_lr}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30))
    rng = random.Random(args.seed)

    def supervised(kinds=("illegal", "wild"), n_bugs=1):
        """One teacher-forced example: a repair episode (or, 20%, a plain code demo to keep that skill)."""
        if rng.random() < 0.2:
            ids, lab, t, _ = demo_data.example(rng.randrange(10_000_000), device, p_code=1.0)
            inj = []
        else:
            e = make_episode(rng, kinds, n_bugs)
            ids, lab, t, inj = eps.build(e["prefix"], e["completion"], e["checks"], device)
        hook.inject = [(0, j, k, i) for j, k, i in inj]
        ce, _ = forward_loss(base, ids, torch.ones_like(ids), lab)
        en, op, reg, dig, bit = write_losses(hook.logits, t)
        hook.inject = []
        return ce.mean(), en + op + reg + dig + 2.0 * bit

    def step_opt(loss):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora + list(adapter.parameters()), 1.0)
        opt.step()
        sched.step()

    def save(tag, metrics):
        save_ckpt(ck / tag, model, adapter, opt, sched, 0, rng, args, metrics)
        last = ck / "last"
        if last.is_symlink() or last.exists():
            last.unlink()
        last.symlink_to(tag)

    # ---------------- stage 1: supervised warm-up
    if not args.resume:
        evaluate("before training")
        t0, agg = time.time(), [0.0, 0.0]
        for s in range(args.sup_steps):
            lm, wl = supervised()
            step_opt(lm + wl)
            agg[0] += float(lm); agg[1] += float(wl)
            if (s + 1) % args.log_every == 0:
                print(f"sup {s + 1:4d} lm={agg[0] / args.log_every:.3f} write={agg[1] / args.log_every:.4f} "
                      f"({(time.time() - t0) / (s + 1):.2f}s/step, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB)",
                      flush=True)
                agg = [0.0, 0.0]
            if (s + 1) % args.eval_every == 0 or s + 1 == args.sup_steps:
                m = evaluate(f"sup {s + 1}")
                save("sup", m)

    # ---------------- stage 2: reward loop
    for g in opt.param_groups[:1]:
        g["lr"] = g["initial_lr"] = args.rl_lr
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    hist, t0, best = [], time.time(), -1.0
    if args.resume:
        best = evaluate("rl 0 (resumed)")["reward"]
    for s in range(args.rl_steps):
        ALL = ("illegal", "wild", "hang")
        mix = [dict(kinds=ALL), dict(kinds=ALL), dict(kinds=ALL, n_bugs=2), dict(p_clean=1.0)]
        if args.hard:                                   # lean on the weak spots: bad loads and two bugs
            mix = [dict(kinds=ALL), dict(kinds=("wild",)), dict(kinds=("wild",)), dict(kinds=ALL, n_bugs=2),
                   dict(kinds=ALL, n_bugs=2), dict(kinds=ALL, n_bugs=2), dict(p_clean=1.0)]
        kw = rng.choice(mix)
        e = make_episode(rng, **{"p_clean": 0.0, **kw})
        pre, rows = rollout(model, eps, hook, e, args.group, args.temp, device)
        rs, infos = zip(*(reward(e, r) for r in rows))
        r = torch.tensor(rs, device=device)
        hist.append((float(r.mean()), sum(i["fixed"] for i in infos) / len(infos), float(r.max())))
        loss = 0.0
        if float(r.std()) > 1e-6:
            adv = (r - r.mean()) / (r.std() + 1e-6)
            L = max(len(pre) + len(x["gen"]) for x in rows)
            ids = torch.full((len(rows), L), eps.pad, device=device)
            att = torch.zeros((len(rows), L), dtype=torch.long, device=device)
            lab = torch.full((len(rows), L), -100, device=device)
            inj = []
            for b, x in enumerate(rows):
                seq = pre + x["gen"]
                ids[b, :len(seq)] = torch.tensor(seq)
                att[b, :len(seq)] = 1
                lab[b, len(pre):len(seq)] = torch.tensor(x["gen"])
                inj += [(b, p, k, i) for p, k, i in x["events"]]
            hook.inject = inj
            ce, sel = forward_loss(base, ids, att, lab)
            hook.inject = []
            n_tok = sel.sum(1)
            logp = torch.stack([-c.mean() for c in torch.split(ce, n_tok.tolist())])
            loss = -(adv * logp).mean()
            # keep the write head consistent with the text of the best attempt (if it assembles)
            b = int(r.argmax())
            try:
                P = len(eps.prompt)
                pi, pl = eps.labels(e["prefix"], P)
                ci, cl_ = eps.labels(rows[b]["text"], P + len(pi))
                if len(ci) == len(rows[b]["gen"]) - rows[b]["ended"]:
                    T = len(pre) + len(rows[b]["gen"])
                    t = eps.targets(T, pl + cl_, device)
                    en, op, reg, dig, bit = write_losses(hook.logits[b:b + 1, :T], t)
                    loss = loss + 0.5 * (en + op + reg + dig + 2.0 * bit)
            except (ValueError, IndexError):
                pass
        opt.zero_grad(set_to_none=True)
        if torch.is_tensor(loss):
            loss.backward()                                                  # free the group graph first
        lm, wl = supervised(kinds=("illegal", "wild"))                       # anchor
        (0.5 * (lm + wl)).backward()
        torch.nn.utils.clip_grad_norm_(lora + list(adapter.parameters()), 1.0)
        opt.step()
        if (s + 1) % args.log_every == 0:
            h = hist[-args.log_every:]
            print(f"rl {s + 1:4d} sampled: avg reward {sum(x[0] for x in h) / len(h):+.3f}  repaired "
                  f"{sum(x[1] for x in h) / len(h):.0%}  best-of-group {sum(x[2] for x in h) / len(h):+.2f}  "
                  f"({(time.time() - t0) / (s + 1):.1f}s/step)", flush=True)
        if (s + 1) % args.eval_every == 0 or s + 1 == args.rl_steps:
            m = evaluate(f"rl {s + 1}")
            save(f"rl_{s + 1:04d}", m)
            if m["reward"] > best:
                best = m["reward"]
                save_ckpt(ck / "best", model, adapter, opt, sched, s + 1, rng, args, m)
    evaluate("final", read_on=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
