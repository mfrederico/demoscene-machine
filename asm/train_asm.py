"""Train the model to write a demo for the bare RISC-V machine as assembly records.

One position per line of assembly. The head on the middle layer fires the line as a record
(asm/asmlib.py); the assembler's answer to it, the place of the next line and the line itself come
back in as the input of the next position and at the middle layer. There are no words between
lines, so only the layers up to the head are run, in training too.

    .venv/bin/python asm/train_asm.py --steps 3000 --accum 4
    .venv/bin/python asm/train_asm.py --eval-only
    .venv/bin/python asm/train_asm.py --warm asm/ckpt_asm1 --ckpt asm/ckpt_asm2 --loop 4    # train on its own failed scenes

The loop (--loop): the model writes scenes of new demos on its own; each is run (in the emulator
that stands in for the machine) and compared with the reference. A scene the machine refuses (a
fault, or a picture in which nothing moves) becomes a training sequence: the model's own wrong
lines, the machine's answer, then the routine written again, correctly. Then it trains on those
mixed with fresh demos, and goes round again.
    .venv/bin/python asm/train_asm.py --boot 9000001          # write test demo 9000001 into a live machine (window + sound)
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
for d in ("port", "ui", "asm", "chipset/bare"):
    sys.path.insert(0, str(ROOT / d))
import asmlib as A  # noqa: E402
import asm_gen as gen  # noqa: E402
from latent_port import _decoder_layers  # noqa: E402
from train_ui import Hook  # noqa: E402
from train_app import Shallow  # noqa: E402

SIZES = A.SIZES
WRITE_W = sum(SIZES)
N_REPLY, N_SEC, N_IDX = len(A.REPLY), 16, 320
FEAT_W = 1 + N_REPLY + N_SEC + N_IDX + WRITE_W


def feat(reply, at, rec=None):
    """What the assembler says back: accepted or why not (or the machine's answer), where the next
    line goes (section, line in it), and the line it is answering."""
    f = torch.zeros(FEAT_W)
    f[0] = 1
    f[1 + reply] = 1
    f[1 + N_REPLY + min(at[0], N_SEC - 1)] = 1
    f[1 + N_REPLY + N_SEC + min(at[1], N_IDX - 1)] = 1
    if rec is not None:
        o = 1 + N_REPLY + N_SEC + N_IDX
        for x, n in zip(rec, SIZES):
            f[o + min(x, n - 1)] = 1
            o += n
    return f


class Heads(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.write = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, WRITE_W))
        mlp = lambda: nn.Sequential(nn.Linear(FEAT_W, 512), nn.GELU(), nn.Linear(512, D))
        self.read_mid, self.read_in = mlp(), mlp()
        for m in (self.read_mid, self.read_in):
            nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)


def slots(lg):
    out, o = [], 0
    for n in SIZES:
        out.append(lg[..., o:o + n])
        o += n
    return out


def decode(lg):
    return tuple(int(s.argmax(-1)) for s in slots(lg))


def corrupt(rng, asm, r):
    """A wrong version of line r that the assembler will refuse where it stands. -> (record, reply) or (None, OK)"""
    name = A.OPS[r[0]]
    for _ in range(8):
        bad = None
        if name in A.I_OPS or name in A.LOAD or name in A.STORE:
            bad = A.rec(name, r[1], r[2], r[3], imm=rng.choice([rng.randrange(2048, 65536), A.imm_of(r) & 0xFFF | 0x800, 0xFFFF0000 | rng.randrange(0x7FFF)]))
        elif name in A.SH_OPS:
            bad = A.rec(name, r[1], r[2], imm=rng.randrange(32, 256))
        elif name == "label" and asm.cur is not None and asm.cur.labels:
            bad = A.rec("label", label=rng.choice(list(asm.cur.labels)))
        elif name == ".byte":
            bad = A.rec(".byte", imm=A.imm_of(r) << 8 | rng.randrange(256))
        if bad is None:
            break
        reply = asm.check(bad)
        if reply != A.OK:
            return bad, reply
    return None, A.OK


class Data:
    def __init__(self, tok):
        self.tok = tok
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        (self.nl,) = tok("\n", add_special_tokens=False)["input_ids"]
        self.echoes = {}

    def echo(self, r, n=0):
        """The tokens an accepted line is read back as (asmlib.echo); n = its number in its section."""
        t = A.echo(r, n)
        if t not in self.echoes:
            self.echoes[t] = self.tok(t, add_special_tokens=False)["input_ids"] if t else []
        return self.echoes[t]

    def prompt(self, req):
        return self.tok(self.tok.apply_chat_template([{"role": "user", "content": req}], add_generation_prompt=True,
                                                     tokenize=False, enable_thinking=False), add_special_tokens=False)["input_ids"]

    def example(self, seed, p_bug=0.35, retry=None):
        """Teacher-forced sequence for one demo. -> ids, head targets {pos: record or None},
        middle-layer replies [(pos, feat)], input replies [(pos, feat)]
        retry = dict(k=scene, lines=[...]): the scene is first written with these wrong lines (the
        model's own, from the loop), the machine refuses it, and it is written again."""
        rng = random.Random(seed)
        req, recs, state = gen.example(seed)
        learn = [True] * len(recs)
        if retry:
            i = next(n for n, r in enumerate(recs) if r == A.rec("code", imm=retry["k"]))
            j = next(n for n in range(i, len(recs)) if A.OPS[recs[n][0]] == "run")
            recs = recs[:i + 1] + [tuple(l) for l in retry["lines"]] + recs[j:j + 2] + recs[i:]
            learn = [True] * (i + 1) + [False] * (len(retry["lines"]) + 2) + [True] * (len(recs) - i - 3 - len(retry["lines"]))
        can = [k for k, r in enumerate(recs) if learn[k] and (A.OPS[r[0]] in A.I_OPS or A.OPS[r[0]] in A.LOAD or A.OPS[r[0]] in A.STORE
               or A.OPS[r[0]] in A.SH_OPS or A.OPS[r[0]] in ("label", ".byte"))]
        bugs = set(rng.sample(can, rng.choice([1, 2, 3, 4]))) if rng.random() < p_bug else set()
        ids, tgt, mid, inp = self.prompt(req), {}, [], []
        asm = A.Asm(gen.EmuPort(state))
        prev = feat(A.OK, asm.at())

        def emit(r, reply, learn):
            nonlocal prev
            ids.append(self.nl)
            inp.append((len(ids) - 1, prev))
            tgt[len(ids) - 1] = r if learn else None
            prev = feat(reply, asm.at(), r)
            mid.append((len(ids) - 1, prev))
            if reply == A.OK or reply >= A.STATE0:
                ids.extend(self.echo(r, asm.at()[1]))

        for k, r in enumerate(recs):
            if k in bugs:
                bad, reply = corrupt(rng, asm, r)
                if bad:
                    emit(bad, reply, False)
            reply = asm.add(r)
            if reply != A.OK and reply < A.STATE0:           # a wrong routine that the emulator did not refuse after all: without it
                assert retry, (seed, A.text(r), A.REPLY[reply])
                return self.example(seed, p_bug)
            emit(r, reply, learn[k])
        return ids, tgt, mid, inp


def run(dec, emb, heads, hook, ids, mid, inp, device):
    e = emb(torch.tensor([ids], device=device))
    d = torch.zeros_like(e)
    d[0, [p for p, _ in inp]] = heads.read_in(torch.stack([f for _, f in inp]).to(device)).to(e.dtype)
    hook.mode, hook.inject = "train", mid
    dec(inputs_embeds=e + d, use_cache=False)
    hook.inject = []
    return hook.logits[0]


def losses(wl, tgt, device):
    pos = [j for j, r in tgt.items() if r is not None]
    want = torch.tensor([tgt[j] for j in pos], device=device)
    parts = slots(wl[pos])
    per = sum(F.cross_entropy(s, want[:, i], reduction="none") for i, s in enumerate(parts))
    loss = per.mean() + per.topk(max(1, len(pos) // 10)).values.mean()   # most lines are easy; the hardest tenth counts again
    exact = torch.stack([s.argmax(-1) == want[:, i] for i, s in enumerate(parts)]).all(0).float().mean().item()
    return loss, exact


@torch.no_grad()
def generate(dec, emb, heads, hook, data, req, device, asm, max_pos=900, fault=None, trace=None, on_line=None, prefix=(), until=None):
    """Free-running: every line the head fires goes to the assembler, and its answer comes back.
    fault=k: line k is damaged on the way (its immediate no longer fits), once.
    prefix: lines taken as already written (they go to the assembler first); until: stop once a
    line with this name has been accepted. -> positions used"""
    st = dict(prev=feat(A.OK, asm.at()), bad=0, n=0, hit=False, stop=False, echo=[])

    def step(lg):
        r = decode(lg)
        sent = r
        if fault is not None and st["n"] >= fault and not st["hit"] and A.OPS[min(r[0], len(A.OPS) - 1)] in A.I_OPS:
            st["hit"], sent = True, A.rec(A.OPS[r[0]], r[1], r[2], r[3], imm=0x800 | A.imm_of(r) & 0xFFF)
        where = asm.at()
        reply = asm.add(sent)
        ok = reply == A.OK or reply >= A.STATE0
        if trace is not None:
            trace.append((where, sent, A.REPLY[reply]))
        if on_line:
            on_line(sent, reply)
        st["n"] += ok
        st["echo"] = data.echo(sent, asm.at()[1]) if ok else []
        st["bad"] = 0 if ok else st["bad"] + 1
        st["stop"] = st["bad"] >= 4 or (ok and until is not None and A.OPS[sent[0]] == until)   # the assembler gives up on a model that keeps sending the same wrong line
        st["prev"] = feat(reply, asm.at(), sent)
        return st["prev"]

    ids, mid, inp = data.prompt(req), [], []
    for r in prefix:
        ids.append(data.nl)
        inp.append((len(ids) - 1, st["prev"]))
        st["prev"] = feat(asm.add(r), asm.at(), r)
        mid.append((len(ids) - 1, st["prev"]))
        ids.extend(data.echo(r, asm.at()[1]))
    e = emb(torch.tensor([ids], device=device))
    if inp:
        e = e.clone()
        e[0, [p for p, _ in inp]] += heads.read_in(torch.stack([f for _, f in inp]).to(device)).to(e.dtype)
    hook.mode, hook.inject, hook.step = "train", mid, None
    past = dec(inputs_embeds=e, use_cache=True).past_key_values
    hook.inject = []
    hook.mode, hook.step = "gen", step
    nl, n = emb(torch.tensor([[data.nl]], device=device)), 0
    while n < max_pos and not asm.ended and not st["stop"]:
        e = nl + heads.read_in(st["prev"].to(device)).to(nl.dtype)[None, None]
        past = dec(inputs_embeds=e, past_key_values=past, use_cache=True).past_key_values
        n += 1
        if st["echo"] and not asm.ended and not st["stop"]:   # the line just accepted, read back as text
            hook.step = None
            past = dec(inputs_embeds=emb(torch.tensor([st["echo"]], device=device)), past_key_values=past, use_cache=True).past_key_values
            hook.step = step
    hook.step, hook.mode = None, "train"
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--ckpt", default=str(ROOT / "asm/ckpt_asm"))
    ap.add_argument("--warm", default=None)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=12)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--loop", type=int, default=0, help="rounds of: write scenes alone, keep the ones the machine refuses, train on them")
    ap.add_argument("--harvest", type=int, default=150, help="scenes written per round")
    ap.add_argument("--round-steps", type=int, default=300, help="updates per round")
    ap.add_argument("--p-retry", type=float, default=0.4, help="share of a round's examples that hold one of the model's own failed scenes")
    ap.add_argument("--diag", type=int, default=0, help="N unseen demos: each section written alone from a correct start; where the first wrong line falls")
    ap.add_argument("--boot", default=None, help="a test demo number, or a request of your own: write it into a live machine")
    ap.add_argument("--headless", action="store_true", help="with --boot: no window")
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
    training = not (args.eval_only or args.boot or args.diag)
    src = ck / "last" if args.loop and (ck / "last/lora").exists() else ck if (ck / "lora").exists() and not (training and args.warm) else pathlib.Path(args.warm) if args.warm else None
    if src:
        model = PeftModel.from_pretrained(base, src / "lora", is_trainable=training)
        heads.load_state_dict(torch.load(src / "heads.pt", map_location=device))
        print(f"loaded {src}", flush=True)
    else:
        model = get_peft_model(base, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                            "in_proj_qkv", "in_proj_z", "out_proj"], exclude_modules=r".*visual.*"))
    hook = Hook(heads)
    layers = _decoder_layers(base)
    layers[len(layers) // 2].register_forward_hook(hook)
    emb, dec, data = model.get_input_embeddings(), base.get_decoder(), Data(tok)
    shallow = Shallow(model)
    shallow.__enter__()                                    # lines have no words: nothing above the head is ever run
    for m in list(shallow.full)[shallow.keep:]:            # so the layers above it, and the eyes, need not be on the card
        m.to("cpu")
    for name, m in base.named_modules():
        if name.endswith(("visual", "vision_tower")) and name.count(".") <= 2:
            print(f"off the card: {name}", flush=True)
            m.to("cpu")
    torch.cuda.empty_cache()

    @torch.no_grad()
    def evaluate(tag, n=args.eval_n):
        model.eval()
        r = dict(exact=0, ended=0, fixed=0, pos=0, lines=0, right=0, rejected=0, retries=0)
        by = {}
        t0 = time.time()
        for i in range(n):
            seed = 9_000_000 + i
            req, recs, state = gen.example(seed)
            asm = A.Asm(gen.EmuPort(state))
            used = generate(dec, emb, heads, hook, data, req, device, asm, max_pos=len(recs) + 40)
            r["exact"] += asm.ended and asm.taken == recs
            r["ended"] += asm.ended
            r["pos"] += used
            r["lines"] += len(recs)
            r["rejected"] += asm.rejected
            r["retries"] += asm.retries
            first = next((k for k, (a, b) in enumerate(zip(asm.taken, recs)) if a != b), min(len(asm.taken), len(recs)))
            r["right"] += first                                # lines right before the first wrong one
            # by part: is each section the same as the reference's section of that number
            got, want = sections(asm.taken), sections(recs)
            for key, body in want.items():
                c = by.setdefault(key[0], [0, 0])
                c[0] += got.get(key) == body
                c[1] += 1
            asm2 = A.Asm(gen.EmuPort(state))
            r["pos"] += generate(dec, emb, heads, hook, data, req, device, asm2, max_pos=len(recs) + 40, fault=20 + 37 * i % 120)
            r["fixed"] += asm2.ended and asm2.taken == recs
        m = dict(exact=r["exact"] / n, ended=r["ended"] / n, fault_fixed=r["fixed"] / n, run_right=r["right"] / r["lines"],
                 **{"part_" + k: v[0] / v[1] for k, v in by.items()})
        print(f"[eval {tag}] unseen demos: whole demo right {r['exact']}/{n}; ended {r['ended']}/{n}; "
              f"lines right before the first wrong one {r['right']}/{r['lines']} ({m['run_right']:.0%}); "
              f"one line damaged in transit: still right {r['fixed']}/{n}\n"
              "   sections right: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(by.items()))
              + f"; lines the assembler refused: {r['rejected']}; routines written again: {r['retries']}; {r['pos'] / (time.time() - t0):.0f} lines/s", flush=True)
        model.train()
        return m

    if args.boot:
        import barelib as bl
        model.eval()
        req, recs = (gen.example(int(args.boot))[0], gen.example(int(args.boot), A.EMPTY)[1]) if args.boot.isdigit() else (args.boot, None)
        print(req, "\n", flush=True)
        mc = bl.Machine(headless=args.headless)
        try:
            asm, t0 = A.Asm(bl.BarePort(mc)), time.time()

            def on_line(r, reply):
                name = A.OPS[min(r[0], len(A.OPS) - 1)]
                if reply != A.OK or name in ("probe", "check", "run", "code", "data", "wait", "end"):
                    print(f"{time.time() - t0:6.1f}s  {A.text(r).strip():<24} {A.REPLY[reply]}", flush=True)

            used = generate(dec, emb, heads, hook, data, req, device, asm, max_pos=1200, on_line=on_line)
            print(f"{used} positions, {len(asm.taken)} lines accepted, {asm.rejected} refused, ended: {asm.ended}, {time.time() - t0:.1f}s")
            if recs is not None and asm.taken[0] == A.rec("probe"):
                same = asm.taken == recs
                print("the same lines as the reference" if same else
                      f"differs from the reference from line {next((k for k, (a, b) in enumerate(zip(asm.taken, recs)) if a != b), min(len(asm.taken), len(recs)))}")
            if not args.headless:
                input("the demo is running; press Enter to stop the machine ")
        finally:
            mc.close()
        return
    if args.eval_only:
        evaluate("saved model")
        return
    if args.diag:
        model.eval()
        return diag(args.diag, dec, emb, heads, hook, data, device)

    lora = [p for p in model.parameters() if p.requires_grad]
    if args.loop:
        return loop(args, ck, model, heads, lora, dec, emb, hook, data, evaluate, device)
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": heads.parameters(), "lr": args.head_lr}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * (0.1 + 0.45 * (1 + math.cos(math.pi * s / args.steps))))
    rng = random.Random(args.seed)
    t0, agg, best = time.time(), [0.0, 0.0], -1.0
    model.train()
    for s in range(args.steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            ids, tgt, mid, inp = data.example(rng.randrange(8_000_000))
            wl = run(dec, emb, heads, hook, ids, mid, inp, device)
            loss, ex = losses(wl, tgt, device)
            (loss / args.accum).backward()
            agg = [agg[0] + loss.item() / args.accum, agg[1] + ex / args.accum]
        torch.nn.utils.clip_grad_norm_(lora + list(heads.parameters()), 1.0)
        opt.step(); sched.step()
        if (s + 1) % 50 == 0:
            print(f"step {s + 1:4d} head={agg[0] / 50:.4f} lines right {agg[1] / 50:.1%} "
                  f"({(time.time() - t0) / (s + 1):.2f}s/step, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB)", flush=True)
            agg = [0.0, 0.0]
        if (s + 1) % args.eval_every == 0 or s + 1 == args.steps:
            last = ck / "last"
            last.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(last / "lora")
            torch.save(heads.state_dict(), last / "heads.pt")
            m = evaluate(f"step {s + 1}")
            score = m["exact"] + m["run_right"] / 10
            if score > best:
                best = score
                shutil.rmtree(ck / "lora", ignore_errors=True)
                shutil.copytree(last / "lora", ck / "lora")
                shutil.copy(last / "heads.pt", ck / "heads.pt")
                (ck / "metrics.json").write_text(json.dumps(dict(step=s + 1, **m), indent=2))
                print(f"   kept as the best so far ({ck})", flush=True)


@torch.no_grad()
def harvest(n, seed0, dec, emb, heads, hook, data, device):
    """The model writes n scenes on its own, each from the reference lines up to its `code k`.
    -> (failures [dict(seed, k, lines, reply)], counts)"""
    out, c = [], dict(right=0, caught=0, silent=0, lost=0)
    for q in range(n):
        seed = seed0 + q
        req, recs, state = gen.example(seed)
        starts = [i for i, r in enumerate(recs) if A.OPS[r[0]] == "code" and A.imm_of(r)]
        i = starts[q % len(starts)]
        k = A.imm_of(recs[i])
        j = next(m for m in range(i, len(recs)) if A.OPS[recs[m][0]] == "run")
        asm = A.Asm(gen.EmuPort(state))
        generate(dec, emb, heads, hook, data, req, device, asm, max_pos=j - i + 12, prefix=recs[:i + 1], until="check")
        sec = asm.routines[k]
        if not sec.ran or A.OPS[asm.taken[-1][0]] != "check":
            c["lost"] += 1                                 # never got as far as running it
        elif sec.recs == recs[i + 1:j]:
            c["right"] += 1
        elif k in asm.failed:
            c["caught"] += 1
            out.append(dict(seed=seed, k=k, lines=[list(x) for x in sec.recs]))
        else:
            c["silent"] += 1                               # wrong, and the machine saw nothing wrong with it
    return out, c


def loop(args, ck, model, heads, lora, dec, emb, hook, data, evaluate, device):
    buf_file = ck / "failures.jsonl"
    ck.mkdir(parents=True, exist_ok=True)
    buf = [json.loads(l) for l in buf_file.read_text().splitlines()] if buf_file.exists() else []
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr / 2}, {"params": heads.parameters(), "lr": args.head_lr / 2}], weight_decay=0.0)
    rng, best, t0 = random.Random(args.seed + 77), -1.0, time.time()
    for rnd in range(args.loop):
        model.eval()
        got, c = harvest(args.harvest, 5_000_000 + 100_000 * rnd + rng.randrange(90_000), dec, emb, heads, hook, data, device)
        buf = (buf + got)[-3000:]
        with open(buf_file, "a") as f:
            f.writelines(json.dumps(x) + "\n" for x in got)
        print(f"[round {rnd + 1}] {args.harvest} scenes written alone: {c['right']} right, {c['caught']} wrong and refused by the machine, "
              f"{c['silent']} wrong but accepted, {c['lost']} never run; {len(buf)} failed scenes kept ({(time.time() - t0) / 60:.0f} min)", flush=True)
        model.train()
        agg = [0.0, 0.0]
        for s in range(args.round_steps):
            opt.zero_grad(set_to_none=True)
            for _ in range(args.accum):
                f = rng.choice(buf) if buf and rng.random() < args.p_retry else None
                ids, tgt, mid, inp = data.example(f["seed"] if f else rng.randrange(8_000_000), retry=f)
                wl = run(dec, emb, heads, hook, ids, mid, inp, device)
                loss, ex = losses(wl, tgt, device)
                (loss / args.accum).backward()
                agg = [agg[0] + loss.item() / args.accum, agg[1] + ex / args.accum]
            torch.nn.utils.clip_grad_norm_(lora + list(heads.parameters()), 1.0)
            opt.step()
            if (s + 1) % 50 == 0:
                print(f"  round {rnd + 1} step {s + 1:4d} head={agg[0] / 50:.4f} lines right {agg[1] / 50:.1%}", flush=True)
                agg = [0.0, 0.0]
        last = ck / "last"
        last.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(last / "lora")
        torch.save(heads.state_dict(), last / "heads.pt")
        m = evaluate(f"round {rnd + 1}")
        score = m["exact"] + m["run_right"] / 10
        if score > best:
            best = score
            shutil.rmtree(ck / "lora", ignore_errors=True)
            shutil.copytree(last / "lora", ck / "lora")
            shutil.copy(last / "heads.pt", ck / "heads.pt")
            (ck / "metrics.json").write_text(json.dumps(dict(round=rnd + 1, **m), indent=2))
            print(f"   kept as the best so far ({ck})", flush=True)


@torch.no_grad()
def diag(n, dec, emb, heads, hook, data, device, show=6):
    """Each section of n unseen demos written alone, from the reference lines up to its opening
    line. Per part: sections right, lines right, how far in the first wrong line is, examples."""
    by = {}
    for q in range(n):
        req, recs, state = gen.example(9_000_000 + q)
        part = gen.parts(recs)
        starts = [i for i, r in enumerate(recs) if A.OPS[r[0]] in ("data", "code")]
        for i in starts:
            j = next((m for m in range(i + 1, len(recs)) if A.OPS[recs[m][0]] in ("data", "code", "run", "wait", "end")), len(recs))
            want = recs[i + 1:j]
            if not want:
                continue
            asm = A.Asm(gen.EmuPort(state))
            generate(dec, emb, heads, hook, data, req, device, asm, max_pos=len(want) + 4, prefix=recs[:i + 1])
            got = asm.taken[i + 1:i + 1 + len(want)]
            d = by.setdefault(part[i], dict(n=0, ok=0, lines=0, same=0, first=[], ex=[], slot=[0] * 6))
            d["n"] += 1
            d["lines"] += len(want)
            d["same"] += sum(a == b for a, b in zip(got, want))
            k = next((k for k, (a, b) in enumerate(zip(got, want)) if a != b), len(got))
            if k == len(want):
                d["ok"] += 1
                continue
            d["first"].append(k / len(want))
            if k < len(got):
                a, b = got[k], want[k]
                for t, (lo, hi) in enumerate(((0, 1), (1, 2), (2, 3), (3, 4), (4, 12), (12, 13))):
                    d["slot"][t] += tuple(a[lo:hi]) != tuple(b[lo:hi])
                d["ex"].append(f"line {k + 1} of {len(want)}: wanted `{A.text(b).strip()}`, wrote `{A.text(a).strip()}`")
            else:
                d["ex"].append(f"stopped after {k} of {len(want)} lines")
    for name, d in sorted(by.items()):
        f = sorted(d["first"])
        print(f"{name}: {d['ok']}/{d['n']} sections right; lines the same as the reference {d['same']}/{d['lines']} ({d['same'] / d['lines']:.0%}); "
              + (f"first wrong line at {f[len(f) // 2]:.0%} of the section (median); " if f else "")
              + "slot wrong in the first wrong line: " + ", ".join(f"{t} {v}" for t, v in zip(("op", "rd", "rs1", "rs2", "imm", "label"), d["slot"])))
        for e in d["ex"][:show]:
            print("    " + e)
    for q in range(n):                                     # and whole demos: every line that differs
        req, recs, state = gen.example(9_000_000 + q)
        asm = A.Asm(gen.EmuPort(state))
        generate(dec, emb, heads, hook, data, req, device, asm, max_pos=len(recs) + 40)
        part = gen.parts(recs)
        bad = [k for k, (a, b) in enumerate(zip(asm.taken, recs)) if a != b]
        print(f"demo {q}: {len(asm.taken)} lines written, {len(recs)} wanted, {len(bad)} differ" + ("" if asm.ended else ", not ended"))
        for k in bad[:show]:
            print(f"    line {k + 1} ({part[k]}): wanted `{A.text(recs[k]).strip()}`, wrote `{A.text(asm.taken[k]).strip()}`")


def sections(recs):
    """-> {(part name, which one of that part): its lines}"""
    out, count, cur = {}, {}, None
    for r, part in zip(recs, gen.parts(recs)):
        if A.OPS[r[0]] in ("data", "code"):
            count[part] = count.get(part, 0) + 1
            cur = (part, count[part])
            out[cur] = []
        if cur is not None and A.OPS[r[0]] not in ("probe", "check", "wait", "run", "end"):
            out[cur].append(r)
    return out


if __name__ == "__main__":
    main()
