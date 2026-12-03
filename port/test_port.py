"""Tests for the latent port: synthetic correctness, parallel throughput, real model hook.

    .venv/bin/python port/test_port.py [--model Qwen/Qwen2.5-0.5B-Instruct] [--skip-model]
"""
import argparse
import random
import sys
import time

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from latent_port import LatentPort, OPS  # noqa: E402

M32 = 0xFFFFFFFF


def py_alu(op, a, b):
    return {
        1: (a + b) & M32, 2: (a - b) & M32, 3: (a * b) & M32, 4: a ^ b, 5: a & b,
        6: a | b, 7: (a << (b & 31)) & M32, 8: a >> (b & 31), 9: int(a < b),
        10: (a // b) if b else M32, 11: (a % b) if b else a,
    }.get(op)


def test_synthetic(dtype, mode):
    port = LatentPort(mode=mode, lanes=32, threads=4)
    try:
        B, T, D = 4, 256, 896
        h = torch.randn(B, T, D, device="cuda", dtype=dtype)
        rows = h.view(-1, D)
        rng = random.Random(0)
        picked = rng.sample(range(rows.shape[0]), 300)
        expect = {}
        for r in picked:
            op = rng.choice(list(range(1, 12)) + [12, 15])  # 12, 15 = invalid opcodes
            a, b = rng.getrandbits(32), rng.getrandbits(32) if rng.random() < .7 else rng.randrange(0, 40)
            port.write_request(rows[r], op, a, b)
            expect[r] = py_alu(op, a, b)
        before = rows.clone()
        port(h)
        torch.cuda.synchronize()
        bad = 0
        for r, want in expect.items():
            ok, got = port.read_result(rows[r])
            if want is None:
                bad += ok  # invalid op must report fault
            else:
                bad += (not ok) or got != want
        untouched = [i for i in range(rows.shape[0]) if i not in expect]
        changed = (rows[untouched] != before[untouched]).any().item()
        st = port.stats()
        print(f"[synthetic {mode:7s} {dtype}] {len(expect)} requests, mismatches={bad}, "
              f"non-firing rows changed={changed}, ok={st['ok']} fault={st['fault']} "
              f"batches={st['batches']} per-thread={st['served_per_thread']}")
        assert bad == 0 and not changed and st["fired"] == len(expect)
    finally:
        port.close()


def _requests(n, D=896, dtype=torch.bfloat16):
    h = torch.zeros(n, D, device="cuda", dtype=dtype)
    h[:, 0] = 64.0
    h[:, 1] = 8.0                                          # op bit0 -> ADD
    h[:, 2:5] = -8.0
    h[:, 5:69] = torch.where(torch.rand(n, 64, device="cuda") > .5, 8.0, -8.0)
    return h


def test_overflow():
    port = LatentPort(mode="batched", capacity=100, threads=2)
    try:
        h = _requests(300)
        port(h); torch.cuda.synchronize()
        st = port.stats()
        ok_bits = (h[:, 69] > 0).sum().item()
        print(f"[overflow] capacity 100, 300 requests -> ok={st['ok']} fault={st['fault']} "
              f"rows with ok bit={ok_bits}")
        assert st["ok"] == 100 and st["fault"] == 200 and ok_bits == 100
    finally:
        port.close()


def test_graph():
    port = LatentPort(mode="batched", threads=2)
    try:
        h = _requests(512)
        src = h.clone()
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            port(h)                                           # warm-up outside capture
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            port(h)
        bad = 0
        for it in range(20):
            src[:, 5:69] = torch.where(torch.rand(512, 64, device="cuda") > .5, 8.0, -8.0)
            h.copy_(src)
            g.replay()
            torch.cuda.synchronize()
            bits = (h[:, 5:69] > 0).long().cpu()
            w = torch.tensor([1 << i for i in range(32)])
            a, b = (bits[:, :32] * w).sum(1), (bits[:, 32:] * w).sum(1)
            want = (a + b) & M32
            got = ((h[:, 70:102] > 0).long().cpu() * w).sum(1)
            bad += int((got != want).sum()) + int((h[:, 69] <= 0).sum())
        print(f"[cuda graph] 20 replays x 512 requests, mismatches={bad}, batches={port.stats()['batches']}")
        assert bad == 0
    finally:
        port.close()


def test_throughput():
    print("\n[throughput] every row fires; mean per forward over 50 calls")
    print("   mode     thr |   rows |  us/forward |  M calls/s")
    configs = [("lanes", 64, 5), ("batched", 0, 1), ("batched", 0, 4)]
    for mode, lanes, threads in configs:
        port = LatentPort(mode=mode, lanes=max(lanes, 1), threads=threads)
        try:
            for n in (1, 64, 1024, 8192, 32768):
                h = _requests(n)
                port(h); torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(50):
                    port(h)
                e1.record(); torch.cuda.synchronize()
                us = e0.elapsed_time(e1) * 1000 / 50
                print(f"  {mode:8s} {threads:3d} | {n:6d} | {us:11.1f} | {n / us:10.2f}")
            st = port.stats()
            assert st["ok"] == st["fired"], st
        finally:
            port.close()
    # nothing fires: cost of having the port in the graph
    port = LatentPort(mode="batched")
    try:
        h = torch.randn(8192, 896, device="cuda", dtype=torch.bfloat16)
        port(h); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(50):
            port(h)
        e1.record(); torch.cuda.synchronize()
        print(f"  batched idle (8192 rows, none fire): {e0.elapsed_time(e1) * 1000 / 50:.1f} us/forward, "
              f"fired={port.stats()['fired']}")
    finally:
        port.close()


def test_model(name, layer):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
    L = layer if layer is not None else model.config.num_hidden_layers // 2
    D = model.config.hidden_size
    prompt = "Explain in two sentences why the sky is blue."
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  add_generation_prompt=True, return_tensors="pt").to("cuda")
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]

    # 1. pick a quiet slice of the residual stream at layer L for the port
    cap = {}
    from latent_port import _decoder_layers
    hk = _decoder_layers(model)[L].register_forward_hook(
        lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
    with torch.no_grad():
        model(ids)
    hk.remove()
    mx = cap["h"].float().abs().amax(dim=(0, 1))                 # [D]
    W = 69 + 33
    win = torch.stack([mx[i:i + W].max() for i in range(0, D - W)])
    off = int(win.argmin())
    print(f"\n[model] {name}  layers={model.config.num_hidden_layers} D={D}  port after layer {L}")
    print(f"  residual |h| max overall {mx.max():.1f}; quietest {W}-dim window @ {off} "
          f"(max {win.min():.2f})")

    port = LatentPort(mode="batched", threads=1, in_off=off)
    try:
        # 2. hook attached but model never writes the port -> output must be identical
        def gen():
            torch.manual_seed(0)
            t = time.perf_counter()
            out = model.generate(ids, max_new_tokens=64, do_sample=False)
            torch.cuda.synchronize()
            return out, time.perf_counter() - t

        gen()
        base, t0 = gen()
        h = port.attach(model, L)
        hooked, t1 = gen()
        h.remove()
        n = base.shape[1] - ids.shape[1]
        st = port.stats()
        print(f"  greedy 64 tokens: base {n / t0:.1f} tok/s, hooked {n / t1:.1f} tok/s; "
              f"identical={torch.equal(base, hooked)}; false fires={st['fired']}")
        print("  ->", tok.decode(hooked[0, ids.shape[1]:], skip_special_tokens=True)[:160])

        # 3. simulate a trained adapter: inject a request into the last token at layer L,
        #    let the port execute it, read the poked result back out of the residual stream
        a, b = 3_141_592, 1_234
        seen = {}

        def inject(m, i, o):
            hh = o[0] if isinstance(o, tuple) else o
            port.write_request(hh[0, -1], "mul", a, b)

        def grab(m, i, o):
            hh = o[0] if isinstance(o, tuple) else o
            seen["ok"], seen["r"] = port.read_result(hh[0, -1])

        layer_mod = _decoder_layers(model)[L]
        hs = [layer_mod.register_forward_hook(inject), port.attach(model, L),
              layer_mod.register_forward_hook(grab)]
        with torch.no_grad():
            model(ids)
        for x in hs:
            x.remove()
        want = (a * b) & M32
        print(f"  in-model call: mul {a} * {b} -> ok={seen['ok']} result={seen['r']} "
              f"(expect {want}) {'PASS' if seen['ok'] and seen['r'] == want else 'FAIL'}")
    finally:
        port.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--skip-model", action="store_true")
    args = ap.parse_args()
    for mode in ("lanes", "batched"):
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            test_synthetic(dt, mode)
    test_overflow()
    test_graph()
    test_throughput()
    if not args.skip_model:
        test_model(args.model, args.layer)
