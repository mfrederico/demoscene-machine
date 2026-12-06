"""Train the model to bring up and drive the bare RISC-V machine entirely with machine code.

Each example is a script from train/bare_gen.py. The write head (layer L) fires every instruction
and data word as a 32-bit port packet; the read head injects the machine's answers:
    PROBE  -> empty / running / crashed     (decides whether the model writes its own runtime)
    CHECK  -> fault kind + instruction index
Long scripts are trained one window at a time (GPU memory); nothing is cut from them.

    .venv/bin/python train/bare.py --steps 600
    .venv/bin/python train/bare.py --resume train/ckpt_bare/last --gen-only      # one demo on live QEMU
"""
import argparse
import pathlib
import random
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("port", "train", "chipset", "chipset/bare"):
    sys.path.insert(0, str(ROOT / d))
import barelib as bl  # noqa: E402
import bare_gen as bg  # noqa: E402
import chiplib as cl  # noqa: E402
import demo_dsl as dsl  # noqa: E402
from arith import save_ckpt  # noqa: E402
from demo import decode, pack_value, write_losses, head_metrics  # noqa: E402
from repair import RepairAdapter, RepairHook, Episodes, forward_loss, feat  # noqa: E402
from latent_port import InputIds, _decoder_layers  # noqa: E402

PROMPT = "Boot sequence. Bring up the bare RISC-V machine and run an original demoscene intro on it."
STATE_KIND = 4          # PROBE answers use read-feature kinds 4, 5, 6 (empty, running, crashed); 0-3 are fault kinds


def build_example(eps, seed, device, max_tokens=None, rng=None, state=None):
    text, state = bg.script(seed, state)
    P = len(eps.prompt)
    ids, labs = eps.labels(text, P)
    x = eps.prompt + ids + [eps.end]
    lab = [-100] * P + ids + [eps.end]
    t = eps.targets(len(x), labs, device)
    inj = [(j, STATE_KIND + state, 0) if r == cl.R_STATE else (j, 0, 0)
           for j, o, r, _ in labs if o == dsl.OP_READ and r in (cl.R_STATE, cl.R_FAULT_INFO)]
    x, lab = torch.tensor(x, device=device)[None], torch.tensor(lab, device=device)[None]
    T = x.shape[1]
    if max_tokens and T > max_tokens:
        s0 = 0 if rng.random() < 0.5 else rng.randrange(T - max_tokens + 1)
        keep = torch.cat([torch.arange(P), torch.arange(P + s0, s0 + max_tokens)]).to(device)
        x, lab = x[:, keep], lab[:, keep]
        if s0:                    # a mid-script window: never teach "prompt -> middle of a script"
            lab[:, P:P + 8] = -100
        t = {k: v[:, keep] for k, v in t.items()}
        inj = [(j if j < P else j - s0, k, i) for j, k, i in inj if j < P or P + s0 <= j < s0 + max_tokens]
    return x, lab, t, inj, text, state


class GenHook(RepairHook):
    """Free-running generation: record every packet the head fires; answer PROBE / CHECK from `answers`."""

    def start(self, state):
        self.mode, self.fired, self.state = "gen", [], state

    def __call__(self, _mod, _inp, out):
        if self.mode != "gen":
            return super().__call__(_mod, _inp, out)
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] != 1:
            return out
        with torch.no_grad():
            fire, op, reg, fld, word = decode(self.adapter.write(h.float()))
            if not bool(fire[0, 0]):
                return out
            o, r = int(op[0, 0]), int(reg[0, 0])
            v = int(pack_value(reg, fld, word)[0, 0])
            self.fired.append((o, r, v, int(fld[0, 0, 0])))
            if o == dsl.OP_READ and r in (cl.R_STATE, cl.R_FAULT_INFO):
                k = STATE_KIND + self.state if r == cl.R_STATE else 0
                h2 = h.clone()
                h2[0, 0] += self.adapter.read(feat(k, 0, h.device)).to(h.dtype)
                return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        return out


def replay(fired, machine):
    """Send recorded packets to a live machine through the port; measure every scene."""
    port, stats, probe = bl.BarePort(machine), [], None
    for o, r, v, f0 in fired:
        if o == dsl.OP_READ:
            if r == cl.R_STATE:
                probe = port.probe()
            continue
        if r == cl.CODE_BEGIN:
            port.code(f0)
        elif r == cl.DATA_BEGIN:
            port.data(f0)
        elif r == cl.CODE_WORD:
            port.word(v)
        elif r == cl.CODE_RUN:
            if port.run(f0):
                if f0:
                    stats.append(bg.scene_stats(machine, port))
                else:                                       # the model's own runtime: did it come up?
                    time.sleep(0.4)
                    k, i = port.check()
                    f = machine.mb(bl.FRAME)
                    time.sleep(0.3)
                    print(f"       boot: fault kind {k} at instruction {i}; frame counter "
                          f"{'running' if machine.mb(bl.FRAME) != f else 'not moving'}", flush=True)
    return probe, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--warm", default=str(ROOT / "train/ckpt_repair2/best"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--ckpt", default=str(ROOT / "train/ckpt_bare"))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--max-train-tokens", type=int, default=2500)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--gen-only", action="store_true")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="no warm start (another base model)")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--quant", choices=["4bit", "none"], default="4bit")
    ap.add_argument("--vary", action="store_true", help="every script gets a differently written runtime")
    ap.add_argument("--gen-n", type=int, default=2, help="free-running demos to run on live QEMU at the end")
    ap.add_argument("--max-new", type=int, default=6200)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    bg.VARY = args.vary
    device = "cuda"
    torch.manual_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    import repair
    repair.PROMPT = PROMPT
    tok = AutoTokenizer.from_pretrained(args.model)
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                                                **({} if args.quant == "none" else dict(quantization_config=qc)))
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    src = pathlib.Path(args.resume or args.warm)
    adapter = RepairAdapter(base.config.get_text_config().hidden_size).to(device)
    if args.fresh and not args.resume:          # a model with no earlier port training: new LoRA, new heads
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(base, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                            "in_proj_qkv", "in_proj_z", "out_proj"], exclude_modules=r".*visual.*"))
        src = "fresh LoRA + heads"
    else:
        model = PeftModel.from_pretrained(base, src / "lora", is_trainable=True)
        adapter.load_state_dict(torch.load(src / "port_adapter.pt", map_location=device), strict=False)
    hook = GenHook(adapter)
    layers = _decoder_layers(base)
    layers[len(layers) // 2].register_forward_hook(hook)
    eps = Episodes(tok)
    hook.ids, hook.end, hook.pad = InputIds(model), eps.end, eps.pad
    ck = pathlib.Path(args.ckpt)
    ck.mkdir(parents=True, exist_ok=True)
    print(f"loaded {src}", flush=True)

    @torch.no_grad()
    def evaluate(tag):
        torch.cuda.empty_cache()
        model.eval()
        ex, n, dec = 0.0, 0, 0
        for k in range(args.eval_n):
            x, lab, t, inj, _, _ = build_example(eps, 20_000_000 + k, device, args.max_train_tokens, random.Random(k))
            hook.inject = [(0, j, kk, i) for j, kk, i in inj]
            base.get_decoder()(input_ids=x, use_cache=False)
            m, _ = head_metrics(hook.logits, t)
            ex += m["exact"]; n += 1
        hook.inject = []
        # does the PROBE answer decide what gets written?  empty/crashed -> DATA (boot), running -> WAIT (scenes only)
        # the model writes PROBE itself: the answer is injected only at a token it generates
        head = eps.prompt + tok("; NEON DRIFT\n", add_special_tokens=False)["input_ids"]
        said = []
        for st, want in ((bl.EMPTY, "0"), (bl.RUNNING, "8"), (bl.CRASHED, "0")):   # boot data first, or straight to the tune
            hook.start(st)
            y = model.generate(input_ids=torch.tensor([head], device=device), max_new_tokens=16, do_sample=False,
                               pad_token_id=eps.pad)
            out = tok.decode(y[0, len(head):]).split()
            said.append(" ".join(out[:4]))
            # and it must carry on down that branch: boot data has no offsets, the tune does
            dec += out[:4] == ["PROBE", "DATA", want, ".word" if want == "0" else "0:"]
        print(f"      probe -> {said}", flush=True)
        hook.mode = "train"
        model.train()
        print(f"[eval {tag}] write-exact {ex / n:.1%}   probe decides boot-or-not: {dec}/3", flush=True)
        return dict(exact=ex / n, probe=dec)

    @torch.no_grad()
    def generate(n):
        """Free-running demos; everything the head fired is then sent to a live machine and measured."""
        torch.cuda.empty_cache()
        model.eval()
        mc = bl.Machine()
        try:
            for g, st in enumerate(([bl.EMPTY, bl.RUNNING] * n)[:n]):
                hook.start(st)
                x = torch.tensor([eps.prompt], device=device)
                t0 = time.time()
                y = model.generate(input_ids=x, max_new_tokens=args.max_new, do_sample=args.temp > 0,
                                   temperature=args.temp, top_p=0.95, eos_token_id=eps.end, pad_token_id=eps.pad)
                text = tok.decode(y[0, x.shape[1]:], skip_special_tokens=True)
                (ck / f"sample_{g}.txt").write_text(text)
                cmds, errors = dsl.assemble(text)
                want = [(c.op, c.reg, c.value) for c in cmds]
                got = [(o, r, v) for o, r, v, _ in hook.fired]
                same = sum(a == b for a, b in zip(want, got))
                mc.close()                       # every demo gets the machine it was told about
                mc = bl.Machine()
                if st == bl.RUNNING:             # "already running": bring the reference runtime up first
                    ref = bg.script(0, bl.EMPTY)[0]
                    bg.play(ref[:ref.index("WAIT 0")] + "END\n", mc, fast=True)
                    time.sleep(0.3)
                probe, stats = replay(hook.fired, mc)
                good = [s for s in stats if not s["fault"] and s["fps"] >= 50 and s["colours"] >= 16 and s["moved"] >= 0.05]
                print(f"[demo {g}, machine {'empty' if st == bl.EMPTY else 'already running'}] {y.shape[1] - x.shape[1]} tokens "
                      f"in {time.time() - t0:.0f}s; {len(errors)} unparseable lines; fired {len(got)} packets, "
                      f"{same}/{len(want)} match the text; on the live machine: {len(stats)} scenes, {len(good)} good "
                      f"(running, >=50 fps, colourful, animated); traps {mc.mb(bl.TRAPS)}", flush=True)
                for s in stats:
                    print("      ", s, flush=True)
        finally:
            mc.close()
            hook.mode = "train"
            model.train()

    if args.diag:                        # teacher-forced: which tokens of a from-empty script are still uncertain?
        model.eval()
        with torch.no_grad():
            for seed in (20_000_000, 20_000_001):
                x, lab, t, inj, _, _ = build_example(eps, seed, device, args.max_train_tokens, random.Random(0), state=bl.EMPTY)
                class Z:                 # force the window to start at 0
                    random = staticmethod(lambda: 0.0)
                x, lab, t, inj, _, _ = build_example(eps, seed, device, args.max_train_tokens, Z, state=bl.EMPTY)
                hook.inject = [(0, j, k, i) for j, k, i in inj]
                ce, _ = forward_loss(base, x, torch.ones_like(x), lab)
                pos = torch.nonzero(lab[0, 1:] != -100).squeeze(-1) + 1
                bad = [(int(pos[i]), float(c)) for i, c in enumerate(ce) if c > 0.3]
                print(f"seed {seed}: {len(pos)} tokens, {len(bad)} with loss > 0.3", flush=True)
                for j, c in bad[:25]:
                    print(f"   loss {c:5.2f} at {j}: ...{tok.decode(x[0, j - 12:j])!r} -> want {tok.decode(x[0, j:j + 1])!r}", flush=True)
        return
    if args.gen_only:
        generate(args.gen_n)
        return

    lora = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": adapter.parameters(), "lr": args.head_lr}],
                            weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30))
    rng = random.Random(args.seed)
    evaluate("before training")
    t0, agg = time.time(), [0.0, 0.0]
    for s in range(args.steps):
        x, lab, t, inj, _, _ = build_example(eps, rng.randrange(10_000_000), device, args.max_train_tokens, rng)
        hook.inject = [(0, j, k, i) for j, k, i in inj]
        ce, _ = forward_loss(base, x, torch.ones_like(x), lab)
        en, op, reg, dig, bit = write_losses(hook.logits, t)
        hook.inject = []
        lm, wl = ce.mean(), en + op + reg + dig + 2.0 * bit
        opt.zero_grad(set_to_none=True)
        (lm + wl).backward()
        torch.nn.utils.clip_grad_norm_(lora + list(adapter.parameters()), 1.0)
        opt.step(); sched.step()
        agg[0] += float(lm); agg[1] += float(wl)
        if (s + 1) % args.log_every == 0:
            print(f"step {s + 1:4d} lm={agg[0] / args.log_every:.3f} write={agg[1] / args.log_every:.4f} "
                  f"({(time.time() - t0) / (s + 1):.2f}s/step, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB)", flush=True)
            agg = [0.0, 0.0]
        if (s + 1) % args.eval_every == 0 or s + 1 == args.steps:
            m = evaluate(f"step {s + 1}")
            save_ckpt(ck / f"step_{s + 1:04d}", model, adapter, opt, sched, s + 1, rng, args, m)
            last = ck / "last"
            if last.is_symlink() or last.exists():
                last.unlink()
            last.symlink_to(f"step_{s + 1:04d}")
    generate(args.gen_n)


if __name__ == "__main__":
    main()
