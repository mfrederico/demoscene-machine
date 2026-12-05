"""A denoiser for machine code: a proofreading pass over what the write head fired.

A routine is a small picture: one row per instruction, 32 columns of bits. The network sees a
routine with a few bits wrong and is trained to give back the right one (the same recipe as an
image denoiser, with bit flips for noise and a hard 0/1 for the output). It is small, needs no
language model and runs on the CPU.

It is trained on generated scenes only. The real test is train/crashed_runs/: the saved output of
demos where the listing was right but the head fired a wrong bit, and the scene crashed.

    .venv/bin/python train/denoise.py --steps 6000          # train, then test
    .venv/bin/python train/denoise.py --test-only --live    # also run the repaired demos on QEMU
"""
import argparse
import multiprocessing as mp
import pathlib
import random
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("train", "chipset", "chipset/bare"):
    sys.path.insert(0, str(ROOT / d))

N = 96                                   # longest routine, in instructions
BRANCH, B_IMM = 0x63, 0xFE000F80         # opcode of the conditional branches; where their offset bits sit


def scene_words(seed):
    import bare_gen as bg
    import rvbare
    return [rvbare.encode(l.split(": ", 1)[1]) for l in bg.effect(random.Random(seed))]


def bits(words):
    w = torch.tensor(words, dtype=torch.long)
    return ((w[:, None] >> torch.arange(32)) & 1).float()


def unbits(b):
    return [int(sum(int(x) << i for i, x in enumerate(row))) for row in (b > 0.5).long().tolist()]


def damage(rng, words):
    """Flip a few bits, mostly the way the head gets it wrong: in a branch's offset."""
    w, where = list(words), set()
    k = rng.choice([0, 1, 1, 1, 2, 2, 3])
    br = [i for i, x in enumerate(w) if x & 0x7F == BRANCH]
    for _ in range(k):
        if br and rng.random() < 0.6:
            i = rng.choice(br)
            b = rng.choice([j for j in range(32) if B_IMM >> j & 1])
        else:
            i, b = rng.randrange(len(w)), rng.randrange(32)
        w[i] ^= 1 << b
        where.add(i)
    return w, where


class Denoiser(nn.Module):
    def __init__(self, d=192, layers=4, heads=4):
        super().__init__()
        self.inp, self.pos = nn.Linear(32, d), nn.Embedding(N, d)
        self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True), layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 32))

    def forward(self, x, pad):
        """x [B, N, 32] bits as 0/1, pad [B, N] True where there is no instruction -> bit scores [B, N, 32]"""
        h = self.inp(x * 2 - 1) + self.pos(torch.arange(x.shape[1], device=x.device))
        return self.out(self.body(h, src_key_padding_mask=pad))


def batch(rng, scenes, B):
    X, Y, P = torch.zeros(B, N, 32), torch.zeros(B, N, 32), torch.ones(B, N, dtype=torch.bool)
    for i in range(B):
        w = rng.choice(scenes)
        bad, _ = damage(rng, w)
        X[i, :len(w)], Y[i, :len(w)], P[i, :len(w)] = bits(bad), bits(w), False
    return X, Y, P


@torch.no_grad()
def repair(net, words, passes=3):
    """-> the routine after proofreading (run again until a pass changes nothing)."""
    w = list(words)
    if len(w) > N:                       # not a routine it knows the shape of: leave it alone
        return w
    for _ in range(passes):
        x = torch.zeros(1, N, 32)
        x[0, :len(w)] = bits(w)
        pad = torch.ones(1, N, dtype=torch.bool)
        pad[0, :len(w)] = False
        new = unbits(torch.sigmoid(net(x, pad))[0, :len(w)])
        if new == w:
            break
        w = new
    return w


def crashed_runs():
    """-> [(run name, scene number, words the listing says, words the head fired)] for every scene in the saved runs."""
    import demo_dsl as dsl
    import chiplib as cl
    out = []
    for f in sorted((ROOT / "train/crashed_runs").glob("run_*.txt")):
        txt = f.read_text()
        txt = txt[:txt.rindex("\nWAIT")] + "\n"                # the last scene was cut off by the token limit
        cmds, _ = dsl.assemble(txt)
        want = [(c.reg, c.value) for c in cmds if c.op != dsl.OP_READ]
        got = [tuple(map(int, l.split()[1:3])) for l in f.with_suffix(".fired").read_text().split("\n") if l.startswith("W")]
        scene, a, b = None, [], []
        for (r, v), (r2, v2) in zip(want, got):
            if r == cl.CODE_BEGIN:
                scene, a, b = v, [], []
            elif r == cl.CODE_WORD and scene:
                a.append(v); b.append(v2)
            elif r == cl.CODE_RUN and scene:
                out.append((f.stem, scene, a, b))
                scene = None
    return out


def test(net, scenes, live=False):
    net.eval()
    rng = random.Random(1)
    fixed = clean = n_bad = n_clean = 0
    for w in scenes:
        bad, where = damage(rng, w)
        if where:
            n_bad += 1; fixed += repair(net, bad) == w
        else:
            n_clean += 1; clean += repair(net, bad) == w
    print(f"generated scenes it has not seen: {fixed}/{n_bad} damaged routines restored exactly; "
          f"{clean}/{n_clean} undamaged routines left alone", flush=True)
    runs = crashed_runs()
    broken = [(n, k, a, b) for n, k, a, b in runs if a != b]
    ok = [(n, k, a, b) for n, k, a, b in runs if a == b]
    print(f"saved demos: {len(runs)} scenes; {len(broken)} of them fired wrong")
    for n, k, a, b in broken:
        r = repair(net, b)
        print(f"   {n} scene {k}: {sum(x != y for x, y in zip(a, b))} wrong word(s) of {len(a)} -> "
              f"{'restored to what the listing says' if r == a else f'still {sum(x != y for x, y in zip(a, r))} wrong'}")
    spoiled = sum(repair(net, b) != a for _, _, a, b in ok)
    print(f"   of the {len(ok)} scenes that fired correctly, the denoiser changed {spoiled}", flush=True)
    if live:
        import bare_gen as bg
        import barelib as bl
        import demo_dsl as dsl
        import chiplib as cl
        for name in sorted({n for n, *_ in broken}):
            txt = (ROOT / f"train/crashed_runs/{name}.txt").read_text()
            txt = txt[:txt.rindex("\nWAIT")] + "\nEND\n"
            cmds, _ = dsl.assemble(txt)
            fired = [tuple(map(int, l.split()[1:3])) for l in (ROOT / f"train/crashed_runs/{name}.fired").read_text().split("\n") if l.startswith("W")]
            for proof in (False, True):
                mc = bl.Machine(shm="/dev/shm/bincode_bare_dn")
                port, stats, buf, k = bl.BarePort(mc), [], [], None
                try:
                    for r, v in fired:
                        if r == cl.CODE_BEGIN:
                            port.code(v); k, buf = v, []
                        elif r == cl.DATA_BEGIN:
                            port.data(v)
                        elif r == cl.CODE_WORD:
                            if k:
                                buf.append(v)                  # a scene: hold it back until RUN, proofread, then write
                            else:
                                port.word(v)
                        elif r == cl.CODE_RUN:
                            for w in (repair(net, buf) if proof else buf) if k else []:
                                port.word(w)
                            if port.run(v):
                                if v:
                                    stats.append(bg.scene_stats(mc, port))
                                else:
                                    time.sleep(0.5)
                finally:
                    mc.close()
                print(f"   {name} on the machine, {'with' if proof else 'without'} proofreading: "
                      f"{[('ok %d fps' % s['fps']) if not s['fault'] else 'fault' for s in stats]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--scenes", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--ckpt", default=str(ROOT / "train/ckpt_denoise.pt"))
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(8)
    net = Denoiser()
    with mp.Pool(10) as pool:
        held = pool.map(scene_words, range(50_000_000, 50_000_300))
        if a.test_only:
            net.load_state_dict(torch.load(a.ckpt))
            return test(net, held, a.live)
        t0 = time.time()
        scenes = pool.map(scene_words, range(a.scenes), chunksize=64)
    print(f"{len(scenes)} scenes generated in {time.time() - t0:.0f}s; {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=a.steps, pct_start=0.05)
    rng, t0, agg = random.Random(0), time.time(), 0.0
    for s in range(a.steps):
        X, Y, P = batch(rng, scenes, a.batch)
        lg = net(X, P)
        m = ~P
        w = 1 + 20 * (X != Y).float()                          # the flipped bits are the ones that matter
        loss = (F.binary_cross_entropy_with_logits(lg[m], Y[m], reduction="none") * w[m]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        agg += float(loss)
        if (s + 1) % 250 == 0:
            print(f"step {s + 1} loss {agg / 250:.5f} ({(time.time() - t0) / (s + 1):.2f}s/step)", flush=True)
            agg = 0.0
    torch.save(net.state_dict(), a.ckpt)
    test(net, held, a.live)


if __name__ == "__main__":
    main()
