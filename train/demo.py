"""Demo ISA, Phase 1: teach the model to *assemble its own demo script* into chip calls.

The model writes a demo script (train/demo_dsl.py); at the last token of every line the
write head v2 at layer L must emit the port call for that line:

    enable | op class (16) | reg (256 classes) | f0..f3 (3 decimal digits each, units first)

Inside SAY "..." it fires CHIP_STR on every text token; the characters come from the token
itself (TokenChars), so the head only decides *when*. Losses: write-head (supervised) +
next-token LM loss on the whole script (chunked: 248k-vocab logits for 2.5k tokens won't fit).

Warm start: the arithmetic LoRA (train/ckpt_cmp_4b/best). No read path in v1.

    .venv/bin/python train/demo.py --steps 1500                  # train (4B QLoRA)
    .venv/bin/python train/demo.py --gen-only --ckpt train/ckpt_demo   # sample one demo, check it
"""
import argparse
import difflib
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
sys.path.insert(0, str(ROOT / "port"))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "chipset"))
import chiplib as cl  # noqa: E402
import demo_dsl as dsl  # noqa: E402
import rvasm  # noqa: E402
from arith import save_ckpt, load_ckpt  # noqa: E402
from latent_port import LatentPort, TokenChars, InputIds, _decoder_layers  # noqa: E402

N_OP, N_REG, NF, FD, NB = 16, 256, 4, 3, 32
DIG0 = 1 + N_OP + N_REG
BIT0 = DIG0 + NF * FD * 10          # 32 raw instruction bits (CODE_WORD)
WRITE_W = BIT0 + NB
IN_W, OUT_W = 69, 33
PROMPT = "Boot sequence. Write and run an original demoscene intro on the chip."
REG_NAME = {cl.FX: "FX", cl.FX_SPEED: "SPEED", cl.PAL: "PAL", cl.PAL_CYCLE: "CYCLE",
            cl.FLASH: "FLASH", cl.FLASH_AUTO: "AUTOFLASH", cl.SCR_CHAR: "STR", cl.SCR_CLEAR: "SAY",
            cl.TEMPO: "TEMPO", cl.PAT_CELL: "PAT", cl.PLAY: "END", cl.PAT_CLEAR_CH: "CLEAR",
            cl.R_BEAT: "WAIT", cl.CODE_BEGIN: "CODE", cl.CODE_WORD: "ASM", cl.CODE_RUN: "RUN", **{cl.DECAY0 + i: "DECAY" for i in range(4)},
            **{cl.NOTE0 + i: "NOTE" for i in range(4)}}


# ------------------------------------------------------------------- data

class Data:
    def __init__(self, tok):
        self.tok = tok
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.end
        p = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True,
                                    tokenize=False, enable_thinking=False)
        self.prompt = tok(p, add_special_tokens=False)["input_ids"]

    def example(self, seed, device, p_code=0.85):
        g = dsl.Generator(seed)
        script = g.code_script() if g.rng.random() < p_code else g.script()
        ids, labels, _ = dsl.token_labels(self.tok, script)
        P, T = len(self.prompt), len(self.prompt) + len(ids) + 1
        x = torch.tensor(self.prompt + ids + [self.end])
        lab = x.clone()
        lab[:P] = -100
        fire = torch.zeros(T, dtype=torch.bool)
        op = torch.zeros(T, dtype=torch.long)
        reg = torch.zeros(T, dtype=torch.long)
        fld = torch.zeros(T, NF, dtype=torch.long)
        fmask = torch.zeros(T, dtype=torch.bool)
        word = torch.zeros(T, dtype=torch.long)
        bmask = torch.zeros(T, dtype=torch.bool)
        for i, o, r, f, _ in labels:
            j = P + i
            fire[j], op[j], reg[j] = True, o, r
            if r == cl.CODE_WORD and o == dsl.OP_WRITE:          # raw instruction: supervise the 32 bits
                bmask[j], word[j] = True, f[0] | f[1] << 8 | f[2] << 16 | f[3] << 24
            elif o != dsl.OP_STR:
                fmask[j] = True
                fld[j, :len(f)] = torch.tensor(f)
        t = dict(fire=fire, op=op, reg=reg, fld=fld, fmask=fmask, word=word, bmask=bmask)
        return (x[None].to(device), lab[None].to(device),
                {k: v[None].to(device) for k, v in t.items()}, script)


# ------------------------------------------------------------------- head

def _digits(x, nd=FD):
    return (x.unsqueeze(-1) // 10 ** torch.arange(nd, device=x.device)) % 10


class DemoAdapter(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.write = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, WRITE_W))
        with torch.no_grad():
            self.write[1].bias[0] = -4.0


def decode(logits):
    """write-head logits [..., WRITE_W] -> fire, op, reg, fields[..., 4], word (32 instruction bits)"""
    fire = logits[..., 0] > 0
    op = logits[..., 1:1 + N_OP].argmax(-1)
    reg = logits[..., 1 + N_OP:1 + N_OP + N_REG].argmax(-1)
    dg = logits[..., DIG0:BIT0].unflatten(-1, (NF, FD, 10)).argmax(-1)
    fld = (dg * 10 ** torch.arange(FD, device=logits.device)).sum(-1)
    word = ((logits[..., BIT0:] > 0).long() << torch.arange(NB, device=logits.device)).sum(-1)
    return fire, op, reg, fld, word


def pack_value(reg, fld, word):
    """Same packing as demo_dsl.Cmd.value, on the GPU. CODE_WORD takes the raw 32 bits."""
    f = fld.clamp(0, 255)
    pat = f[..., 0] | f[..., 1] << 8 | f[..., 2] << 16 | f[..., 3] << 24
    note = f[..., 0] | f[..., 1] << 8
    is_note = (reg >= cl.NOTE0) & (reg < cl.NOTE0 + 4)
    v = torch.where(reg == cl.PAT_CELL, pat, torch.where(is_note, note, f[..., 0]))
    return torch.where(reg == cl.CODE_WORD, word, v)


def _bits(x, n=32):
    return (((x.unsqueeze(-1) >> torch.arange(n, device=x.device)) & 1) * 2 - 1).float()


class DemoHook:
    """Forward hook on layer L. mode 'train': only expose write logits. mode 'live': decode
    the head and fire real port calls (CHIP_WRITE / CHIP_READ / CHIP_STR) for every row
    whose enable is set; `self.log` records what was fired."""

    def __init__(self, adapter, port=None, chars=None, ids=None):
        self.adapter, self.port, self.chars, self.ids = adapter, port, chars, ids
        self.mode, self.logits, self.log = "train", None, []

    def __call__(self, _mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        self.logits = self.adapter.write(h.float())
        if self.mode != "live":
            return out
        with torch.no_grad():
            fire, op, reg, fld, word = decode(self.logits[:, -1:])  # decode step: last position
            sa, sb = self.chars.operands(self.ids.ids[:, -1:])
            is_str = op == dsl.OP_STR
            a = torch.where(is_str, sa, reg)
            b = torch.where(is_str, sb, torch.where(op == dsl.OP_READ, 0, pack_value(reg, fld, word)))
            B = h.shape[0]
            buf = torch.zeros(B, 1, IN_W + OUT_W, device=h.device)
            buf[..., 0] = fire.float() * 2 - 1
            buf[..., 1:5] = _bits(op, 4)
            buf[..., 5:37] = _bits(a & 0xFFFFFFFF)
            buf[..., 37:69] = _bits(b & 0xFFFFFFFF)
            self.port(buf)
            if bool(fire[0, 0]):
                self.log.append((int(op[0, 0]), int(reg[0, 0]), int(fld[0, 0, 0]),
                                 int(a[0, 0]), int(b[0, 0]), bool(buf[0, 0, IN_W] > 0)))
        return out


def write_losses(logits, t, att=None):
    lg = logits[0]
    fire_t, op_t, reg_t, fld_t, fm = (t[k][0] for k in ("fire", "op", "reg", "fld", "fmask"))
    en = F.binary_cross_entropy_with_logits(lg[:, 0], fire_t.float(),
                                            pos_weight=torch.tensor(4.0, device=lg.device))
    lf = lg[fire_t]
    op = F.cross_entropy(lf[:, 1:1 + N_OP], op_t[fire_t])
    reg = F.cross_entropy(lf[:, 1 + N_OP:1 + N_OP + N_REG], reg_t[fire_t])
    dl = lf[:, DIG0:BIT0].unflatten(-1, (NF, FD, 10))
    dt = _digits(fld_t[fire_t])
    m = fm[fire_t]
    dig = F.cross_entropy(dl[m].reshape(-1, 10), dt[m].reshape(-1)) if m.any() else lg.sum() * 0
    bm = t["bmask"][0]
    if bm.any():
        bt = ((t["word"][0][bm].unsqueeze(-1) >> torch.arange(NB, device=lg.device)) & 1).float()
        bit = F.binary_cross_entropy_with_logits(lg[bm][:, BIT0:], bt)
    else:
        bit = lg.sum() * 0
    return en, op, reg, dig, bit


@torch.no_grad()
def head_metrics(logits, t):
    """Per-command write-exact, plus fire precision / recall over the whole script."""
    fire, op, reg, fld, word = decode(logits[0])
    ft = t["fire"][0]
    tp = (fire & ft).sum().item()
    exact = (op == t["op"][0]) & (reg == t["reg"][0]) & \
            (~t["fmask"][0] | (fld == t["fld"][0]).all(-1)) & \
            (~t["bmask"][0] | (word == t["word"][0])) & fire
    per = {}
    for j in torch.nonzero(ft).squeeze(-1).tolist():
        name = REG_NAME.get(int(t["reg"][0, j]), "?")
        c = per.setdefault(name, [0, 0])
        c[0] += bool(exact[j])
        c[1] += 1
    return dict(prec=tp / max(1, fire.sum().item()), rec=tp / max(1, ft.sum().item()),
                exact=exact[ft].float().mean().item()), per


# ------------------------------------------------------------------- model

def build(args, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(args.model)
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                quantization_config=qc, device_map={"": 0})
    if not args.gen_only:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    layers = _decoder_layers(base)
    L = args.layer if args.layer is not None else len(layers) // 2
    src = pathlib.Path(args.ckpt) / "best" if args.gen_only else pathlib.Path(args.warm)
    model = PeftModel.from_pretrained(base, src / "lora", is_trainable=not args.gen_only)
    D = base.config.get_text_config().hidden_size
    adapter = DemoAdapter(D).to(device)
    sd = torch.load(src / "port_adapter.pt", map_location=device)
    if args.gen_only:
        adapter.load_state_dict(sd)
    elif "write.1.weight" in sd and sd["write.1.weight"].shape[1] == D:
        # warm start from an older, narrower head (same layout, new outputs appended at the end)
        with torch.no_grad():
            n = min(sd["write.1.weight"].shape[0], WRITE_W)
            adapter.write[0].load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("write.0.")})
            adapter.write[1].weight[:n] = sd["write.1.weight"][:n]
            adapter.write[1].bias[:n] = sd["write.1.bias"][:n]
        print(f"write head warm-started: {n} of {WRITE_W} outputs", flush=True)
    hook = DemoHook(adapter)
    layers[L].register_forward_hook(hook)
    return tok, model, base, adapter, hook, L


def lm_loss(base, ids, lab, chunk=384):
    hs = base.get_decoder()(input_ids=ids, use_cache=False).last_hidden_state
    t = lab[:, 1:]
    sel = t != -100
    h, y = hs[:, :-1][sel], t[sel]
    W = base.get_output_embeddings()
    f = lambda x, z: F.cross_entropy(W(x).float(), z, reduction="sum")
    tot = sum(checkpoint(f, h[i:i + chunk], y[i:i + chunk], use_reentrant=False)
              for i in range(0, len(y), chunk))
    return tot / len(y)


# ------------------------------------------------------------- generation check

@torch.no_grad()
def generate_and_check(model, tok, data, hook, device, max_new=2900, temp=0.0, seed=0, out=None):
    """Sample a whole demo with the port live (a headless chipset should be running to
    actually see it; without one the chip calls just fault). Then compare what the model
    *fired* against the reference assembler's reading of what it *wrote*."""
    torch.manual_seed(seed)
    port = LatentPort(mode="batched", capacity=4096, threads=1, in_off=0, out_off=IN_W,
                      enable_thresh=0.0, scale=1.0)
    chars, ids_cap = TokenChars(tok), InputIds(model)
    hook.port, hook.chars, hook.ids, hook.log, hook.mode = port, chars, ids_cap, [], "live"
    model.eval()
    x = torch.tensor([data.prompt], device=device)
    t0 = time.time()
    kw = dict(do_sample=temp > 0, temperature=temp, top_p=0.95) if temp > 0 else dict(do_sample=False)
    y = model.generate(input_ids=x, max_new_tokens=max_new, eos_token_id=data.end,
                       pad_token_id=data.pad, **kw)
    hook.mode = "train"
    ids_cap.remove()
    stats = port.stats()
    port.close()
    text = tok.decode(y[0, x.shape[1]:], skip_special_tokens=True)
    n_tok = y.shape[1] - x.shape[1]
    cmds, errors = dsl.assemble(text)
    want = []
    for c in cmds:
        if c.op == dsl.OP_STR:
            want.append(("S", c.text))
        else:
            want.append((c.op, c.reg, c.value if c.op == dsl.OP_WRITE else 0))
    got, s = [], ""
    for op, reg, f0, a, b, ok in hook.log:
        if op == dsl.OP_STR:
            s += TokenChars.unpack(a, b)
            continue
        if s:
            got.append(("S", s)); s = ""
        got.append((op, a, b if op == dsl.OP_WRITE else 0))
    if s:
        got.append(("S", s))
    # SAY text: the scroller gets the token chars, compare with quotes' contents stripped the same way
    norm = lambda w: [("S", "".join(ch for ch in v[1] if 32 <= ord(ch) < 127 and ch != '"'))
                      if v[0] == "S" else v for v in w]
    want, got = norm(want), norm(got)
    sm = difflib.SequenceMatcher(a=want, b=got, autojunk=False)
    # the machine code the model actually fired: run every kernel in the checker
    kern, cur = [], None
    for g in got:
        if g[0] == "S":
            continue
        if g[1] == cl.CODE_BEGIN:
            cur = []
        elif g[1] == cl.CODE_WORD and cur is not None:
            cur.append(g[2])
        elif g[1] == cl.CODE_RUN and cur is not None:
            kern.append(rvasm.score(cur)); cur = None
    kres = dict(kernels=len(kern), run_ok=sum(k["ok"] for k in kern), good=sum(k.get("good", False) for k in kern),
                reward=round(sum(k["reward"] for k in kern) / max(1, len(kern)), 3),
                faults=[k["fault"] for k in kern if not k["ok"]][:3])
    res = dict(tokens=n_tok, tok_per_s=n_tok / (time.time() - t0), lines=len(text.splitlines()),
               asm_errors=len(errors), calls_written=len(want), calls_fired=len(got),
               consistency=sm.ratio(), port=dict(fired=stats["fired"], ok=stats["ok"], fault=stats["fault"]),
               ended=text.rstrip().endswith("END"), code=kres)
    if out:
        pathlib.Path(out).write_text(text)
    model.train()
    return res, text, errors


# ------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--warm", default=str(ROOT / "train/ckpt_demo/last"))
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--gen-every", type=int, default=750, help="sample a full demo every N steps (0 = only at end)")
    ap.add_argument("--eval-n", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--ckpt", default=str(ROOT / "train/ckpt_code"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--max-train-tokens", type=int, default=2500,
                    help="longer demos are trained one window at a time (GPU memory); nothing is cut from the demos")
    ap.add_argument("--gen-only", action="store_true")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-new", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda"
    torch.manual_seed(args.seed)
    tok, model, base, adapter, hook, L = build(args, device)
    data = Data(tok)
    ck = pathlib.Path(args.ckpt)
    ck.mkdir(parents=True, exist_ok=True)

    def gen(tag):
        torch.cuda.empty_cache()
        res, text, errors = generate_and_check(model, tok, data, hook, device, max_new=args.max_new, temp=args.temp,
                                               seed=args.seed, out=ck / f"sample_{tag}.txt")
        print(f"[gen {tag}] {json.dumps(res)}", flush=True)
        for e in errors[:5]:
            print("   asm error:", e, flush=True)
        return res

    if args.gen_only:
        gen("gen_only")
        return

    print(f"write head v2 after layer {L}; warm start {args.warm}; "
          f"LoRA {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M trainable", flush=True)

    def evaluate(tag):
        torch.cuda.empty_cache()
        model.eval()
        agg, per, lms = {}, {}, []
        with torch.no_grad():
            for k in range(args.eval_n):
                ids, lab, t, _ = data.example(10_000_000 + k, device)        # held-out seeds
                lms.append(lm_loss(base, ids, lab).item())
                m, p = head_metrics(hook.logits, t)
                for a, v in m.items():
                    agg[a] = agg.get(a, 0) + v / args.eval_n
                for a, (c, n) in p.items():
                    q = per.setdefault(a, [0, 0]); q[0] += c; q[1] += n
        model.train()
        res = dict(agg, lm=sum(lms) / len(lms))
        print(f"[eval {tag}] write-exact {res['exact']:.1%}  fire P {res['prec']:.1%} R {res['rec']:.1%}  "
              f"lm {res['lm']:.3f}  per-cmd " +
              " ".join(f"{a}:{c / n:.0%}" for a, (c, n) in sorted(per.items())), flush=True)
        return res

    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr},
        {"params": adapter.parameters(), "lr": args.head_lr}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * max(0.05, 1 - s / args.steps))
    rng = random.Random(args.seed)
    start = 0
    if args.resume:
        start = load_ckpt(args.resume, model, adapter, opt, sched, rng, device)
        print(f"resumed at step {start}", flush=True)
    best = json.loads((ck / "best/metrics.json").read_text())["exact"] if (ck / "best/metrics.json").exists() else -1
    if start == 0:
        evaluate("step 0")
    model.train()
    t0, agg = time.time(), {}
    for step in range(start, args.steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            ids, lab, t, _ = data.example(rng.randrange(10_000_000), device)
            T, P, L = ids.shape[1], len(data.prompt), args.max_train_tokens
            if T > L:                 # too long for the GPU: train on the prompt + one window of the demo
                s0 = 0 if rng.random() < 0.35 else rng.randrange(T - L + 1)
                keep = torch.cat([torch.arange(P), torch.arange(P + s0, s0 + L)]).to(device)
                ids, lab = ids[:, keep], lab[:, keep]
                if s0:                # never teach "prompt -> middle of a demo"
                    lab[:, P:P + 8] = -100
                t = {k: v[:, keep] for k, v in t.items()}
            lm = lm_loss(base, ids, lab)
            en, op, reg, dig, bit = write_losses(hook.logits, t)
            loss = lm + en + op + reg + dig + 2.0 * bit
            (loss / args.accum).backward()
            for k, v in dict(lm=lm, en=en, op=op, reg=reg, dig=dig, bit=bit).items():
                agg[k] = agg.get(k, 0.0) + float(v) / args.accum
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(adapter.parameters()), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % args.log_every == 0:
            print(f"step {step + 1:5d} " + " ".join(f"{k}={v / args.log_every:.3f}" for k, v in agg.items()) +
                  f"  ({(time.time() - t0) / (step + 1 - start):.2f}s/step, "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB)", flush=True)
            agg = {}
        last_step = step + 1 == args.steps
        if (step + 1) % args.eval_every == 0 or last_step:
            res = evaluate(f"step {step + 1}")
            if (args.gen_every and (step + 1) % args.gen_every == 0) or last_step:
                res["gen"] = gen(f"step{step + 1}")
            res["step"] = step + 1
            save_ckpt(ck / f"step_{step + 1:06d}", model, adapter, opt, sched, step + 1, rng, args, res)
            for old in sorted(ck.glob("step_*"))[:-args.keep]:
                shutil.rmtree(old)
            last = ck / "last"
            if last.is_symlink() or last.exists():
                last.unlink()
            last.symlink_to(f"step_{step + 1:06d}")
            if res["exact"] > best:
                best = res["exact"]
                save_ckpt(ck / "best", model, adapter, opt, sched, step + 1, rng, args, res)
                print(f"  new best write-exact={best:.1%}", flush=True)
            model.train()
    print("done", flush=True)


if __name__ == "__main__":
    main()
