"""Can a lookup table stand in for the write head?

Take the trained one-position-per-record model. Run it over some pages and store the middle-layer
vector at every record position next to the record that was meant there. Then decode new pages by
looking up the nearest stored vectors instead of using the trained head.

    .venv/bin/python ui/datastore.py --pages 300
"""
import argparse
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ui"))
import train_ui as T  # noqa: E402
import ui_gen as gen  # noqa: E402
import uilib as ui  # noqa: E402
from latent_port import _decoder_layers  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--ckpt", default=str(ROOT / "ui/ckpt_dense"))
    ap.add_argument("--pages", type=int, default=300)
    ap.add_argument("--eval-n", type=int, default=40)
    a = ap.parse_args()
    device = "cuda"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
    heads = T.Heads(base.config.get_text_config().hidden_size).to(device)
    model = PeftModel.from_pretrained(base, pathlib.Path(a.ckpt) / "lora")
    heads.load_state_dict(torch.load(pathlib.Path(a.ckpt) / "heads.pt", map_location=device))
    model.eval()
    hook = T.Hook(heads)
    layers = _decoder_layers(base)
    layers[len(layers) // 2].register_forward_hook(hook)
    emb, data = model.get_input_embeddings(), T.Data(tok, "dense")

    @torch.no_grad()
    def collect(seeds):
        V, R = [], []
        for s in seeds:
            ids, lab, tgt, mid, inp, _, _ = data.example(s)
            T.run(base, emb, heads, hook, ids, mid, inp, device)
            pos = [j for j, r in tgt.items() if r is not None]
            V.append(hook.h[0, pos].float())
            R += [tgt[j] for j in pos]
        return torch.cat(V), torch.tensor(R, device=device)

    for n_pages in sorted({10, 30, 100, a.pages}):
        V, R = collect(range(7_000_000, 7_000_000 + n_pages))
        Vn = torch.nn.functional.normalize(V, dim=-1)
        # per field: the average vector of each value (a table with one row per value)
        protos = []
        for f, n in enumerate((ui.N_KIND, ui.N_PARENT, ui.N_VARIANT)):
            P = torch.zeros(n, V.shape[1], device=device)
            have = torch.zeros(n, dtype=torch.bool, device=device)
            for c in R[:, f].unique():
                P[c], have[c] = Vn[R[:, f] == c].mean(0), True
            protos.append((torch.nn.functional.normalize(P, dim=-1), have))

        def nearest(h):                                    # the whole record of the single closest stored vector
            return tuple(R[(Vn @ torch.nn.functional.normalize(h, dim=-1)).argmax()].tolist())

        def vote(h, k=5):                                  # each field by majority among the 5 closest
            idx = (Vn @ torch.nn.functional.normalize(h, dim=-1)).topk(min(k, len(Vn))).indices
            return tuple(int(R[idx, f].mode().values) for f in range(3))

        def proto(h):                                      # each field by its closest average vector
            q = torch.nn.functional.normalize(h, dim=-1)
            return tuple(int((P @ q).masked_fill(~have, -9).argmax()) for P, have in protos)

        def head(h):
            _, k, p, v = T.decode(heads.write(h[None])[0])
            return int(k), int(p), int(v)

        Vt, Rt = collect(range(9_000_000, 9_000_000 + a.eval_n))
        line = f"datastore of {n_pages} pages ({len(V)} vectors, {V.numel() * 4 / 2**20:.0f} MB):"
        for name, fn in (("trained head", head), ("nearest vector", nearest), ("vote of 5", vote), ("average per value", proto)):
            ok = sum(fn(h) == tuple(r.tolist()) for h, r in zip(Vt, Rt))
            right = 0
            for i in range(a.eval_n):
                req, recs = gen.page(9_000_000 + i)
                pg, _, ended = T.generate(model, emb, heads, hook, data, req, device, decoder=fn)
                right += pg.tree() == list(recs) and ended
            line += f"\n    {name:18s} records right {ok / len(Vt):.1%} (given the right history), pages exactly right {right}/{a.eval_n} (on its own)"
        print(line, flush=True)


if __name__ == "__main__":
    main()
