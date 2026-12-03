# demoscene-machine

A language model that writes RISC-V machine code straight into a running machine from inside its
forward pass, and uses it to boot an empty computer and draw a demoscene-style intro on it.

Nothing parses the model's text. A small "write head" attached to a middle layer of the model
turns the hidden state at each instruction into a 32-bit word, and that word is written into the
memory of a QEMU RISC-V machine. A "read head" injects the machine's answers (is anything running?
did that crash?) back into the same layer.

This is an experiment, not a product. See [Status](#status) for what does and does not work.

## What happens when you run it

1. `chipset/bare/run.sh` starts an empty RISC-V machine: RAM, a timer, a screen device and a
   28-instruction boot stub (`chipset/bare/stub.S`) that waits for an address to jump to and records
   traps. The screen is black.
2. `runner/bincode_run --bare` loads the model (llama.cpp) and lets it generate.
3. The model probes the machine. If it is empty, the model writes its own runtime, about 115
   instructions: display driver, sine table, frame loop with timing, watchdog. It then runs it and
   checks that it came up.
4. The model writes full-screen effects, one routine per scene, each with its own pixel loops, and
   switches the runtime to each new one.

If the machine is already running a runtime from an earlier session, the probe says so and the model
skips straight to scenes.

## Quick start

Requirements: Linux, `qemu-system-riscv32`, clang with RISC-V support, a Python 3.12 venv in `.venv`
(PyTorch, transformers, peft, ziglang), and a llama.cpp build in `third_party/llama.cpp/build`.
An NVIDIA GPU is optional for running the small model.

```
chipset/bare/build.sh          # the boot stub
runner/build.sh                # the C++ runner

# terminal 1: the empty machine (opens a window)
chipset/bare/run.sh

# terminal 2: the model
runner/bincode_run -m models/bincode-bare-small-Q8_0.gguf --head models/bincode-bare-small \
    --bare -ngl 99 --temp 0.4 --max-new 9000 --ctx 12000
```

Useful runner options: `--seed N` repeats a demo, `--out PREFIX` saves the listing and the fired
packets, `-ngl 0` with `CUDA_VISIBLE_DEVICES=` runs on the CPU.

The model files are not in this repository. Download them from
https://huggingface.co/mfrederico/bincode-bare-small into `models/` (the GGUF) and
`models/bincode-bare-small/` (`head.bin`, `head.json`, `read.bin`, `prompt.txt`); see `docs/MODEL_CARD.md`.
("bincode" was the working name of the project, and is still the name of the runner and the model.)

## How it works

| Piece | Where | What it does |
|---|---|---|
| Write head | middle decoder layer | hidden state -> fire? / op / register / 32 raw bits |
| Read head | same layer | machine state or fault (kind + instruction index) -> added to the hidden state |
| Boot stub | `chipset/bare/stub.S` | 28 instructions: wait loop, jump to an address, record traps |
| Runner | `runner/bincode_run.cpp` | llama.cpp `cb_eval` hook on the layer output; writes guest RAM directly |
| Script generator | `train/bare_gen.py` | training programs; every runtime is written differently (registers, order, constants) |
| Trainer | `train/bare.py` | LoRA + heads; long scripts are trained one window at a time |
| Assembler | `train/rvbare.py`, `train/rvasm.py` | used to build training data and to check output; not used at run time |

The model still generates a text listing (`8c: bne s1, s10, -0x8c`) alongside the machine words. The
text is how it keeps its place; the machine only ever receives the 32-bit words from the write head.

## Training

```
# 0.8B model from scratch, randomised runtimes (about an hour on a 6 GB GPU)
.venv/bin/python train/bare.py --model Qwen/Qwen3.5-0.8B --fresh --quant none --rank 32 --vary \
    --ckpt train/ckpt_bare_small --steps 1500 --eval-every 250

# export for the C++ runner
.venv/bin/python train/export_merged.py --model Qwen/Qwen3.5-0.8B --ckpt train/ckpt_bare_small/last \
    --out models/bincode-bare-small --prompt "Boot sequence. Bring up the bare RISC-V machine and run an original demoscene intro on it."
python third_party/llama.cpp/convert_hf_to_gguf.py models/bincode-bare-small --outfile small-f16.gguf --outtype f16
third_party/llama.cpp/build/bin/llama-quantize small-f16.gguf models/bincode-bare-small-Q8_0.gguf Q8_0
```

If the LoRA was trained on a 4-bit base (the 4B model), export with `--nf4-base`, or long exact
sequences come out wrong.

`train/bare_gen.py --vary --check 40` runs 40 generated reference demos on live QEMU and verifies them.

## Status

Works:
- A 0.8B model (Qwen3.5-0.8B + LoRA) boots the empty machine with a runtime it writes itself, and
  runs its own effects at 60-70 fps. About 126 tokens/s on an RTX 3060 laptop GPU; the boot takes
  roughly 15 seconds.
- The probe decides whether to boot or go straight to scenes.

Does not work yet:
- **No sound** on the bare machine. The serial port is wired to the sound card, but the model has
  not been trained to write a synth.
- **No ending.** The model does not emit END; the runner stops at `--max-new`.
- **One faulting scene stops the demo.** The stub catches the trap, but the model has not been
  trained to repair on the bare machine.
- Past about five scenes the write head drifts from the text.
- The first pixels appear only after the whole runtime is written.

The numbers here come from a handful of demos per model, not from a benchmark.

## Older stage

`chipset/qemu` + `chipset/firmware` is the earlier, larger firmware with a built-in synth and
effects; the model drove it through registers, wrote pixel routines for it, and repaired crashing
routines from the fault register. `train/demo.py`, `train/repair.py` and the non-`--bare` runner
modes belong to that stage.

## Credits

Base models: Qwen3.5 (Alibaba). Inference: llama.cpp. Machine: QEMU.

## Licence

Apache-2.0. See `LICENSE`.
