"""Trace individual problems through write head -> port -> read head -> output."""
import argparse
import pathlib
import random
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import arith  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=str(arith.ROOT / "train/ckpt"))
ap.add_argument("--op", default="*")
ap.add_argument("-n", type=int, default=6)
a = ap.parse_args()

args = argparse.Namespace(model="Qwen/Qwen2.5-0.5B-Instruct", layer=None, rank=16,
                          ckpt=a.ckpt, eval_only=True)
tok, model, base, adapter, port, hook, L = arith.build(args, "cuda")
enc = arith.Encoder(tok)
model.eval()
rng = random.Random(7)
exs = []
while len(exs) < a.n:
    ex = arith.sample(rng, hard=True)
    if ex["sym"] == a.op:
        exs.append(ex)

captured = {}
orig = hook.port.__call__


def spy(buf):
    out = orig(buf)
    captured["buf"] = buf.detach().clone()
    return out


hook.port.__call__ = spy
hook.port = type("P", (), {"__call__": lambda self, b: spy(b)})()

with torch.no_grad():
    for ex in exs:
        ids, att = enc.eval_batch([ex], "cuda")
        hook.mode = "model"
        model(input_ids=ids, attention_mask=att)
        buf = captured["buf"][0, -1]
        bits = lambda lo, n: sum(1 << i for i in range(n) if buf[lo + i] > 0)
        fired = buf[0] > 0
        req = (bits(1, 4), bits(5, 32), bits(37, 32))
        res_ok = buf[69] > 0
        res = bits(70, 32)
        out = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=13, do_sample=False,
                             pad_token_id=enc.pad, eos_token_id=enc.end)
        txt = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        print(f"{ex['a']} {ex['sym']} {ex['b']} = {ex['r']}")
        print(f"   fired={bool(fired)} request op={req[0]} a={req[1]} b={req[2]}  "
              f"(want op={ex['op']} a={ex['a']} b={ex['b']})")
        print(f"   port result ok={bool(res_ok)} value={res}   model printed: {txt!r}  "
              f"{'OK' if txt == str(ex['r']) else 'WRONG'}")
