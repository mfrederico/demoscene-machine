---
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
license: apache-2.0
tags: [risc-v, machine-code, demoscene, lora, gguf]
---

# bincode-bare-small

A Qwen3.5-0.8B fine-tune that boots an empty RISC-V machine and draws on it by writing machine code
directly into the machine's memory from a middle layer of the network. Code, runner and training
scripts: https://github.com/mfrederico/demoscene-machine

**This model does nothing useful in stock llama.cpp or transformers.** Its output that matters is not
text: a write head on decoder layer 12 emits 32-bit instruction words, and the custom runner in the
code repository delivers them to a QEMU machine.

## Files

| File | Size | Use |
|---|---|---|
| `bincode-bare-small-Q8_0.gguf` | 775 MB | merged model, 8-bit, for the C++ runner |
| `head.bin`, `read.bin`, `head.json`, `prompt.txt` | ~10 MB | write head, read-back MLP, layer/shape info, the prompt |
| `lora/` | 79 MB | LoRA adapter (rank 32) for Qwen/Qwen3.5-0.8B |
| `port_adapter.pt` | 3.9 MB | write head + read head, PyTorch |

## Run

```
chipset/bare/run.sh
runner/bincode_run -m bincode-bare-small-Q8_0.gguf --head . --bare -ngl 99 --temp 0.4 --max-new 9000 --ctx 12000
```

## Training

- LoRA rank 32 on full-precision Qwen3.5-0.8B, 1,500 steps, from scratch, about one hour on a 6 GB GPU.
- Data: generated scripts (`train/bare_gen.py --vary`). Each has a runtime of about 115 RV32IM
  instructions written differently every time (register assignment, ordering, sine-table method,
  frame rate), then 3-5 full-screen effects.
- Held-out write accuracy (teacher-forced): 99.9%.

## Results

Three free-running demos on live QEMU at temperature 0.4:

| Start state | Own boot | Scenes good |
|---|---|---|
| empty | came up | 1 of 4 (a later scene faulted) |
| already running | n/a | 6 of 8 |
| empty | came up | 5 of 5 |

Through the C++ runner on an RTX 3060 laptop GPU: about 126 tokens/s, boot in about 15 seconds.

## Limitations

- No sound.
- Does not end its demos; generation stops at the token limit.
- A scene that faults stops everything after it (no repair on this machine yet).
- The write head drifts from the text past about five scenes.
- Only tested at 8-bit.
- Evaluated on a handful of runs; treat the numbers as anecdotes.

## Licence

Apache-2.0, the same licence as the base model Qwen/Qwen3.5-0.8B.
