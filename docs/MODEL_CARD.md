---
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
license: apache-2.0
tags: [risc-v, machine-code, demoscene, lora, gguf]
---

# bincode-bare-small

Qwen3.5-0.8B fine-tunes that boot an empty RISC-V machine and draw on it by writing machine code
directly into the machine's memory from a middle layer of the network. This is part two of
https://github.com/mfrederico/demoscene-machine ("bincode" was the project's working name).

The project now has three parts, each with its own model:

| Part | What the model fires | Model |
|---|---|---|
| App builder | records for pages, data and wiring | [mfrederico/demoscene-app-small](https://huggingface.co/mfrederico/demoscene-app-small) |
| Demoscene machine | 32-bit machine words | this repository |
| Assembly machine | assembly lines, checked by an assembler | [mfrederico/demoscene-asm-small](https://huggingface.co/mfrederico/demoscene-asm-small) |

**These models do nothing useful in stock llama.cpp or transformers.** The output that matters is
not text: a write head on decoder layer 12 emits 32-bit instruction words, and the custom runner in
the code repository delivers them to a QEMU machine.

## Two models

| | `bincode-bare-scroll` (newer) | `bincode-bare-small` (first) |
|---|---|---|
| Writes | runtime, synth and tune, font and scroller, effects | runtime, effects |
| Sound | yes | no |
| Files | `bincode-bare-scroll-Q8_0.gguf`, `scroll/` | `bincode-bare-small-Q8_0.gguf`, files at the top level |

## Files

| File | Size | Use |
|---|---|---|
| `bincode-bare-scroll-Q8_0.gguf` | 775 MB | newer model, merged, 8-bit, for the C++ runner |
| `scroll/head.bin`, `read.bin`, `head.json`, `prompt.txt` | 4 MB | its write head, read-back MLP, shape info and prompt |
| `bincode-bare-small-Q8_0.gguf` | 775 MB | first model, merged, 8-bit |
| `head.bin`, `read.bin`, `head.json`, `prompt.txt` | 4 MB | the first model's heads and prompt |
| `lora/`, `port_adapter.pt` | 83 MB | the first model's LoRA adapter (rank 32) and heads in PyTorch |

The newer model is published as a merged GGUF only, without its LoRA adapter.

## Run

```
chipset/bare/run.sh
# newer model, with sound:
runner/bincode_run -m bincode-bare-scroll-Q8_0.gguf --head scroll --bare -ngl 99 --temp 0.4 --max-new 9500 --ctx 12000
# first model:
runner/bincode_run -m bincode-bare-small-Q8_0.gguf --head . --bare -ngl 99 --temp 0.4 --max-new 9000 --ctx 12000
```

## Results

Newer model, 8 test boots on live QEMU: 8 booted, 8 played their tune, 8 were still running at the
token limit with no traps. About 125 tokens/s on an RTX 3060 laptop GPU; roughly 25 seconds to the
first sound and 45 to the first effect.

First model, three free-running demos at temperature 0.4:

| Start state | Own boot | Scenes good |
|---|---|---|
| empty | came up | 1 of 4 (a later scene faulted) |
| already running | n/a | 6 of 8 |
| empty | came up | 5 of 5 |

## Training

- First model: LoRA rank 32 on full-precision Qwen3.5-0.8B, 1,500 steps, from scratch, about one
  hour on a 6 GB GPU, on generated scripts (`train/bare_gen.py --vary`).
- Newer model: fine-tuned from it in increments at a low learning rate, adding the synth and tune,
  then the font and scroller.

## Limitations

- **Scroller text drifts** (newer model): the message starts as announced and then breaks into
  fragments; 1 of 8 matched exactly.
- Neither model ends its demos reliably; generation stops at the token limit.
- Past about five scenes the write head drifts and later scenes are not run.
- A scene that faults stops everything after it, music included.
- The first model has no sound.
- Only tested at 8-bit. Evaluated on a handful of runs; treat the numbers as anecdotes.

The assembly model linked above fixes the first two (the message and the ending) for demos in its own request format, with up to four scenes.

## Licence

Apache-2.0, the same licence as the base model Qwen/Qwen3.5-0.8B.
