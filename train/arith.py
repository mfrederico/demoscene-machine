"""Arithmetic training for the latent port.

The model learns to *call the CPU* from inside its forward pass:

  layers 0..L  ->  write head: enable / opcode / operand digits   (supervised)
                   -> 128-bit packet -> real CUDA port -> CPU executor
                   -> result bits -> decimal features -> read head -> += h
  layers L+1.. ->  must print the answer digits                    (LM loss)

The port itself is not differentiable; the write side is trained against the
known request, the read side through the LM loss. Teacher forcing feeds the
true request to the port early on and is annealed to the model's own requests.

    .venv/bin/python train/arith.py --steps 3000
    .venv/bin/python train/arith.py --eval-only --ckpt train/ckpt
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

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "port"))
from latent_port import LatentPort, _decoder_layers  # noqa: E402

M32 = 2**32 - 1
OPS = [("add", "+", 1), ("sub", "-", 2), ("mul", "*", 3), ("divu", "//", 10), ("remu", "%", 11)]
IN_W, OUT_W, ND, N_OPCLS = 69, 33, 10, 16
WRITE_W = 1 + N_OPCLS + 2 * ND * 10
FEAT_W = 1 + 32 + ND * 11 + (ND + 1)   # digits MSB-first, 11 classes (10 = blank)
TEMPLATES = ["What is {a} {s} {b}?", "Compute {a} {s} {b}.", "Calculate {a} {s} {b}",
             "{a} {s} {b} = ?", "Please work out {a} {s} {b}."]


# ------------------------------------------------------------------- data

def _num(rng, lo, hi):
    d = rng.randint(lo, hi)
    return rng.randint(10 ** (d - 1) if d > 1 else 0, 10 ** d - 1)


def sample(rng, max_digits=9, hard=False):
    """Op chosen first (balanced), operands re-rolled until the result fits 32 bits.
    Train mix: 80% 4-9 digit operands, 20% 1-9. hard=True: both >= 5 digits (mul: b >= 4)."""
    name, sym, code = rng.choice(OPS)
    while True:
        if hard:
            a, b = _num(rng, 5, max_digits), _num(rng, 4 if name == "mul" else 5, max_digits)
        else:
            lo = 1 if rng.random() < 0.2 else 4
            a, b = _num(rng, lo, max_digits), _num(rng, lo, max_digits)
        if name == "sub" and b > a:
            a, b = b, a
        if name in ("divu", "remu") and b == 0:
            continue
        r = {"add": a + b, "sub": a - b, "mul": a * b,
             "divu": a // b if b else 0, "remu": a % b if b else a}[name]
        if r > M32:
            continue
        return dict(op=code, sym=sym, a=a, b=b, r=r, tmpl=rng.choice(TEMPLATES))


def counterfactual(ex, rng):
    """Port is secretly asked ADD(r', 0); the target answer becomes r'. Only a model
    that copies the port's result can get these right."""
    nd = len(str(ex["r"]))
    while True:
        r2 = _num(rng, nd, nd)
        if r2 != ex["r"] and r2 <= M32:
            break
    ex = dict(ex, shown=r2, port_req=(1, r2, 0))
    return ex


class Encoder:
    def __init__(self, tok):
        self.tok = tok
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.end

    def parts(self, ex):
        q = ex["tmpl"].format(a=ex["a"], s=ex["sym"], b=ex["b"])
        prompt = self.tok.apply_chat_template([{"role": "user", "content": q}],
                                              add_generation_prompt=True, tokenize=False,
                                              enable_thinking=False)
        enc = lambda s: self.tok(s, add_special_tokens=False)["input_ids"]
        return enc(prompt), enc(f"{ex['a']} {ex['sym']} {ex['b']} ="), enc(f" {ex.get('shown', ex['r'])}") + [self.end]

    def train_batch(self, exs, device):
        rows, labels, fire = [], [], []
        for ex in exs:
            p, q, a = self.parts(ex)
            rows.append(p + q + a)
            labels.append([-100] * len(p) + q + a)
            fire.append(len(p) + len(q) - 1)          # the " =" token
        T = max(map(len, rows))
        ids = torch.full((len(rows), T), self.pad, dtype=torch.long)
        lab = torch.full((len(rows), T), -100, dtype=torch.long)
        att = torch.zeros((len(rows), T), dtype=torch.long)
        for i, (r, l) in enumerate(zip(rows, labels)):
            ids[i, :len(r)] = torch.tensor(r)
            lab[i, :len(l)] = torch.tensor(l)
            att[i, :len(r)] = 1
        tgt = {k: torch.tensor([ex[k] for ex in exs], dtype=torch.long, device=device)
               for k in ("op", "a", "b")}
        # what the port is actually sent when teacher-forced (differs for counterfactuals)
        pr = [ex.get("port_req", (ex["op"], ex["a"], ex["b"])) for ex in exs]
        for j, k in enumerate(("pop", "pa", "pb")):
            tgt[k] = torch.tensor([x[j] for x in pr], dtype=torch.long, device=device)
        tgt["cf"] = torch.tensor(["port_req" in ex for ex in exs], device=device)
        return (ids.to(device), att.to(device), lab.to(device),
                torch.tensor(fire, device=device), tgt)

    def eval_batch(self, exs, device):
        """Left-padded prompt + echoed 'a op b =' ; the model must produce the result."""
        rows = [p + q for p, q, _ in map(self.parts, exs)]
        T = max(map(len, rows))
        ids = torch.full((len(rows), T), self.pad, dtype=torch.long)
        att = torch.zeros((len(rows), T), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, T - len(r):] = torch.tensor(r)
            att[i, T - len(r):] = 1
        return ids.to(device), att.to(device)


# ----------------------------------------------------------- port adapter

def _bits(x, n):
    return (((x.unsqueeze(-1) >> torch.arange(n, device=x.device)) & 1) * 2 - 1).float()


def _digits(x, nd=ND):
    p = 10 ** torch.arange(nd, device=x.device)
    return (x.unsqueeze(-1) // p) % 10                                  # units first


def _digits_msb(x, n_digits, nd=ND):
    """Left-aligned, most significant first: slot k holds the k-th printed digit,
    slots past the end hold 10 ('blank'). Printed position k reads slot k directly."""
    k = torch.arange(nd, device=x.device)
    units = _digits(x, nd)
    src = (n_digits.unsqueeze(-1) - 1 - k).clamp(min=0)
    return torch.where(k < n_digits.unsqueeze(-1), units.gather(-1, src), torch.full_like(units, 10))


class PortAdapter(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.write = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, WRITE_W))
        self.read = nn.Sequential(nn.Linear(FEAT_W, 512), nn.GELU(), nn.Linear(512, D))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)
        with torch.no_grad():
            self.write[1].bias[0] = -4.0                                # start "not firing"


class PortHook:
    """Forward hook on decoder layer L: write head -> real port -> read head."""

    def __init__(self, adapter, port):
        self.adapter, self.port = adapter, port
        self.mode = "model"            # "model" | "off"
        self.teacher = None            # (fire_pos[B], tf_mask[B], tgt dict) during training
        self.logits = None
        self.fired = 0

    def __call__(self, _mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        logits = self.adapter.write(h.float())
        self.logits = logits
        if self.mode == "off":
            return out
        B, T, _ = h.shape
        with torch.no_grad():
            fire = logits[..., 0] > 0
            op = logits[..., 1:1 + N_OPCLS].argmax(-1)
            dg = logits[..., 1 + N_OPCLS:].view(B, T, 2, ND, 10).argmax(-1)
            vals = (dg * 10 ** torch.arange(ND, device=h.device)).sum(-1) & M32
            a, b = vals[..., 0], vals[..., 1]
            if self.teacher is not None:
                fp, tf, tgt = self.teacher
                idx = torch.nonzero(tf).squeeze(-1)
                if idx.numel():
                    fire[idx] = False
                    fire[idx, fp[idx]] = True
                    op[idx, fp[idx]] = tgt["pop"][idx]
                    a[idx, fp[idx]] = tgt["pa"][idx]
                    b[idx, fp[idx]] = tgt["pb"][idx]
            buf = torch.zeros(B, T, IN_W + OUT_W, device=h.device, dtype=torch.float32)
            buf[..., 0] = fire.float() * 2 - 1
            buf[..., 1:5] = _bits(op, 4)
            buf[..., 5:37] = _bits(a, 32)
            buf[..., 37:69] = _bits(b, 32)
            self.port(buf)                                               # GPU -> CPU -> GPU
            o = buf[..., IN_W:]
            fired = (o[..., 0] != 0).float().unsqueeze(-1)
            self.fired += int(fired.sum())
            r = ((o[..., 1:] > 0).long() << torch.arange(32, device=h.device)).sum(-1)
            nd = 1 + (r.unsqueeze(-1) >= 10 ** torch.arange(1, ND, device=h.device)).sum(-1)
            feat = torch.cat([o, F.one_hot(_digits_msb(r, nd), 11).flatten(-2).float(),
                              F.one_hot(nd, ND + 1).float()], -1) * fired
        h2 = h + self.adapter.read(feat).to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2


def write_losses(logits, fire_pos, att, tgt):
    B = logits.shape[0]
    ar = torch.arange(B, device=logits.device)
    en_t = torch.zeros_like(logits[..., 0])
    en_t[ar, fire_pos] = 1
    m = att.float()
    en = (F.binary_cross_entropy_with_logits(logits[..., 0], en_t, reduction="none",
                                             pos_weight=torch.tensor(20.0, device=logits.device))
          * m).sum() / m.sum()
    lf = logits[ar, fire_pos]
    op = F.cross_entropy(lf[:, 1:1 + N_OPCLS], tgt["op"])
    dl = lf[:, 1 + N_OPCLS:].view(B, 2, ND, 10)
    dt = torch.stack([_digits(tgt["a"]), _digits(tgt["b"])], 1)
    dig = F.cross_entropy(dl.reshape(-1, 10), dt.reshape(-1))
    with torch.no_grad():
        exact = ((lf[:, 1:1 + N_OPCLS].argmax(-1) == tgt["op"]) &
                 (dl.argmax(-1) == dt).all(-1).all(-1)).float().mean()
        prec = (logits[..., 0] > 0).float().mul(m).sum()
    return en, op, dig, exact, prec


# ------------------------------------------------------------------- model

def build(args, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, PeftModel
    tok = AutoTokenizer.from_pretrained(args.model)
    if getattr(args, "quant", "none") == "4bit":
        from transformers import BitsAndBytesConfig
        qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                    quantization_config=qc, device_map={"": 0})
    else:
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    if getattr(args, "grad_ckpt", False):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    layers = _decoder_layers(base)
    L = args.layer if args.layer is not None else len(layers) // 2
    ck = pathlib.Path(args.ckpt)
    if args.eval_only and (ck / "best").exists():
        ck = ck / "best"
    if args.eval_only:
        model = PeftModel.from_pretrained(base, ck / "lora")
    else:
        model = get_peft_model(base, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                            "in_proj_qkv", "in_proj_z", "out_proj"],          # + Qwen3.5 linear attention
            exclude_modules=r".*visual.*"))
    D = getattr(base.config, "hidden_size", None) or base.config.get_text_config().hidden_size
    adapter = PortAdapter(D).to(device)
    if args.eval_only:
        adapter.load_state_dict(torch.load(ck / "port_adapter.pt", map_location=device))
    port = LatentPort(mode="batched", capacity=65536, threads=2,
                      in_off=0, out_off=IN_W, enable_thresh=0.0, scale=1.0)
    hook = PortHook(adapter, port)
    layers[L].register_forward_hook(hook)
    return tok, model, base, adapter, port, hook, L


def lm_loss(base, ids, att, lab):
    """Next-token loss computed only at labelled positions (full-vocab logits for
    every position would not fit in 6 GB)."""
    hs = base.get_decoder()(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    tgt = lab[:, 1:]
    sel = tgt != -100
    logits = base.get_output_embeddings()(hs[:, :-1][sel]).float()
    return F.cross_entropy(logits, tgt[sel])


@torch.no_grad()
def evaluate(model, tok, enc, hook, n, seed, device, bs=50, use_lora=True, max_digits=9, hard=True):
    rng = random.Random(seed)
    exs = [sample(rng, max_digits, hard=hard) for _ in range(n)]
    correct, write_ok = 0, 0
    per_op = {}
    model.eval()
    for i in range(0, n, bs):
        chunk = exs[i:i + bs]
        ids, att = enc.eval_batch(chunk, device)
        gen_kwargs = dict(input_ids=ids, attention_mask=att, max_new_tokens=13, do_sample=False,
                          pad_token_id=enc.pad, eos_token_id=enc.end)
        if use_lora:
            out = model.generate(**gen_kwargs)
        else:
            with model.disable_adapter():
                out = model.generate(**gen_kwargs)
        for ex, row in zip(chunk, out[:, ids.shape[1]:]):
            txt = tok.decode(row, skip_special_tokens=True).strip()
            ok = txt == str(ex["r"])
            correct += ok
            c = per_op.setdefault(ex["sym"], [0, 0])
            c[0] += ok
            c[1] += 1
        if hook.mode != "off" and use_lora:
            hook.mode = "off"                       # just read the write head on the prompt
            model(input_ids=ids, attention_mask=att)
            hook.mode = "model"
            lf = hook.logits[:, -1]
            dl = lf[:, 1 + N_OPCLS:].view(len(chunk), 2, ND, 10).argmax(-1)
            for j, ex in enumerate(chunk):
                d = torch.stack([_digits(torch.tensor(ex["a"], device=device)),
                                 _digits(torch.tensor(ex["b"], device=device))])
                write_ok += bool(lf[j, 0] > 0 and lf[j, 1:1 + N_OPCLS].argmax() == ex["op"]
                                 and (dl[j] == d).all())
    model.train()
    evaluate.per_op = {k: f"{v[0] / v[1]:.0%}" for k, v in sorted(per_op.items())}
    return correct / n, write_ok / n


# ------------------------------------------------------------- checkpoints

def save_ckpt(d, model, adapter, opt, sched, step, rng, args, metrics):
    d = pathlib.Path(d)
    tmp = d.with_name(d.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp / "lora")
    torch.save(adapter.state_dict(), tmp / "port_adapter.pt")
    torch.save({"step": step, "opt": opt.state_dict(), "sched": sched.state_dict(),
                "py_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state()}, tmp / "trainer_state.pt")
    (tmp / "args.json").write_text(json.dumps(vars(args), indent=2))
    (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2))
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)                                        # atomic-ish: never a half-written ckpt


def load_ckpt(d, model, adapter, opt, sched, rng, device):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    d = pathlib.Path(d)
    set_peft_model_state_dict(model, load_file(str(d / "lora/adapter_model.safetensors"), device=device))
    adapter.load_state_dict(torch.load(d / "port_adapter.pt", map_location=device))
    st = torch.load(d / "trainer_state.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    rng.setstate(st["py_rng"])
    torch.set_rng_state(st["torch_rng"])
    torch.cuda.set_rng_state(st["cuda_rng"])
    return st["step"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--quant", choices=["none", "4bit"], default="none")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--write-w", type=float, default=1.0)
    ap.add_argument("--tf-hold", type=float, default=0.3, help="fraction of steps fully teacher-forced")
    ap.add_argument("--tf-end", type=float, default=0.8, help="teacher forcing reaches 0 here")
    ap.add_argument("--cf", type=float, default=0.25, help="fraction of counterfactual port samples")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-bs", type=int, default=50, help="generation batch at eval (4B needs ~10)")
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--ckpt", default=str(ROOT / "train/ckpt"))
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None, help="checkpoint dir to resume from (e.g. train/ckpt/last)")
    ap.add_argument("--keep", type=int, default=3, help="periodic checkpoints to keep")
    args = ap.parse_args()

    device = "cuda"
    torch.manual_seed(args.seed)
    tok, model, base, adapter, port, hook, L = build(args, device)
    enc = Encoder(tok)
    print(f"port hook after layer {L}; trainable LoRA params "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M, "
          f"adapter {sum(p.numel() for p in adapter.parameters()) / 1e6:.2f}M", flush=True)

    def report(tag):
        res = {}
        torch.cuda.empty_cache()
        hook.mode = "model"
        res["port_on"], res["write_exact"] = evaluate(model, tok, enc, hook, args.eval_n, 1234, device, bs=args.eval_bs)
        on_ops = evaluate.per_op
        hook.mode = "off"
        res["port_off"], _ = evaluate(model, tok, enc, hook, args.eval_n, 1234, device, bs=args.eval_bs)
        off_ops = evaluate.per_op
        hook.mode = "model"
        print(f"[eval {tag}] HARD set answer exact: port ON {res['port_on']:.1%} {on_ops} | "
              f"port OFF {res['port_off']:.1%} {off_ops} | write-head exact {res['write_exact']:.1%}",
              flush=True)
        return res

    if args.eval_only:
        hook.mode = "off"
        base_acc, _ = evaluate(model, tok, enc, hook, args.eval_n, 1234, device, bs=args.eval_bs, use_lora=False)
        print(f"[eval] base model (no LoRA, no port): {base_acc:.1%} {evaluate.per_op}")
        report("ckpt")
        port.close()
        return

    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr},
        {"params": adapter.parameters(), "lr": args.head_lr},
    ], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * max(0.05, 1 - s / args.steps))
    rng = random.Random(args.seed)
    ck = pathlib.Path(args.ckpt)
    start = 0
    if args.resume:
        start = load_ckpt(args.resume, model, adapter, opt, sched, rng, device)
        print(f"resumed from {args.resume} at step {start}", flush=True)
    best = -1.0
    if (ck / "best/metrics.json").exists():
        best = json.loads((ck / "best/metrics.json").read_text()).get("port_on", -1.0)
    model.train()
    t0, agg = time.time(), {}
    for step in range(start, args.steps):
        frac = step / args.steps
        p_tf = 1.0 if frac < args.tf_hold else max(0.0, 1 - (frac - args.tf_hold) / (args.tf_end - args.tf_hold))
        exs = [sample(rng) for _ in range(args.bs)]
        exs = [counterfactual(ex, rng) if rng.random() < args.cf else ex for ex in exs]
        ids, att, lab, fire_pos, tgt = enc.train_batch(exs, device)
        tf_mask = (torch.rand(args.bs, device=device) < p_tf) | tgt["cf"]
        hook.mode, hook.teacher = "model", (fire_pos, tf_mask, tgt)
        lm = lm_loss(base, ids, att, lab)
        en, op, dig, exact, nfire = write_losses(hook.logits, fire_pos, att, tgt)
        hook.teacher = None
        loss = lm + args.write_w * (en + op + dig)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(adapter.parameters()), 1.0)
        opt.step()
        sched.step()
        for k, v in dict(lm=lm, en=en, op=op, dig=dig, wexact=exact, fires=nfire / args.bs).items():
            agg[k] = agg.get(k, 0.0) + float(v)
        if (step + 1) % args.log_every == 0:
            msg = " ".join(f"{k}={v / args.log_every:.3f}" for k, v in agg.items())
            print(f"step {step + 1:5d} p_tf={p_tf:.2f} {msg}  ({(time.time() - t0) / (step + 1 - start):.2f}s/step, "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB)", flush=True)
            agg = {}
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            res = report(f"step {step + 1}")
            res["step"] = step + 1
            save_ckpt(ck / f"step_{step + 1:06d}", model, adapter, opt, sched, step + 1, rng, args, res)
            for old in sorted(ck.glob("step_*"))[:-args.keep]:
                shutil.rmtree(old)
            last = ck / "last"
            if last.is_symlink() or last.exists():
                last.unlink()
            last.symlink_to(f"step_{step + 1:06d}")
            if res["port_on"] > best:
                best = res["port_on"]
                save_ckpt(ck / "best", model, adapter, opt, sched, step + 1, rng, args, res)
                print(f"  new best port_on={best:.1%} -> {ck / 'best'}", flush=True)
            model.train()

    print(f"done; checkpoints in {ck}; port stats {port.stats()}")
    port.close()


if __name__ == "__main__":
    main()
