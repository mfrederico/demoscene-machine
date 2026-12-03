"""Merge a trained LoRA into the full-precision base model and save it as a plain HF model
(input for llama.cpp's convert_hf_to_gguf.py). Also exports the write head as raw float32:
    head.bin = LayerNorm weight[D], bias[D], Linear weight[W, D], bias[W]   (+ head.json with D, W)

    CUDA_VISIBLE_DEVICES= .venv/bin/python train/export_merged.py --ckpt train/ckpt_code/last --out models/bincode-code
"""
import argparse
import json
import pathlib
import shutil

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--nf4-base", action="store_true", help="merge into the 4-bit base the LoRA was trained on (dequantised), not the full-precision one")
ap.add_argument("--prompt", default=None, help="user prompt; written to prompt.txt through the chat template")
a = ap.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from huggingface_hub import snapshot_download

out = pathlib.Path(a.out)
out.mkdir(parents=True, exist_ok=True)
ck = pathlib.Path(a.ckpt).resolve()
base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
if a.nf4_base:      # the LoRA was trained against NF4-rounded weights; give the export those same weights
    import bitsandbytes as bnb
    from transformers import BitsAndBytesConfig
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_use_double_quant=True)
    q = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, quantization_config=qc, device_map={"": 0})
    tgt, n = dict(base.named_modules()), 0
    for name, m in q.named_modules():
        if isinstance(m, bnb.nn.Linear4bit):
            w = bnb.functional.dequantize_4bit(m.weight.data, m.weight.quant_state).to("cpu", torch.bfloat16)
            assert tgt[name].weight.shape == w.shape, name
            tgt[name].weight.data.copy_(w)
            n += 1
    print(f"replaced {n} linear layers with their NF4-dequantised weights")
    del q
    torch.cuda.empty_cache()
model = PeftModel.from_pretrained(base, ck / "lora").merge_and_unload()
model.save_pretrained(out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.model).save_pretrained(out)
snap = pathlib.Path(snapshot_download(a.model, allow_patterns=["*.json", "*.jinja", "*.txt"]))
for f in snap.iterdir():                                   # processor/chat-template files the converter may want
    if f.is_file() and "safetensors" not in f.name and not (out / f.name).exists():
        shutil.copy(f, out / f.name)
sd = torch.load(ck / "port_adapter.pt", map_location="cpu")
parts = [sd["write.0.weight"], sd["write.0.bias"], sd["write.1.weight"], sd["write.1.bias"]]
with open(out / "head.bin", "wb") as f:
    for p in parts:
        f.write(p.float().contiguous().numpy().tobytes())
W, D = sd["write.1.weight"].shape
(out / "head.json").write_text(json.dumps(dict(D=D, W=W, layer=len(base.model.layers) // 2,
                                               ckpt=str(ck))))
if "read.0.weight" in sd:                                  # repair checkpoints: the read-back MLP
    with open(out / "read.bin", "wb") as f:                # Linear[H, F] w, b; GELU; Linear[D, H] w, b
        for k in ("read.0.weight", "read.0.bias", "read.2.weight", "read.2.bias"):
            f.write(sd[k].float().contiguous().numpy().tobytes())
    Hh, F = sd["read.0.weight"].shape
    (out / "head.json").write_text(json.dumps(dict(D=D, W=W, layer=len(base.model.layers) // 2, F=F, H=Hh,
                                                   ckpt=str(ck))))
if a.prompt:
    tok = AutoTokenizer.from_pretrained(a.model)
    (out / "prompt.txt").write_text(tok.apply_chat_template([{"role": "user", "content": a.prompt}],
                                    add_generation_prompt=True, tokenize=False, enable_thinking=False))
print("saved", out, "D", D, "W", W)
