# demoscene-machine

A language model that writes RISC-V machine code straight into a running machine from inside its
forward pass, and uses it to boot an empty computer and draw a demoscene-style intro on it.

Nothing parses the model's text. A small "write head" attached to a middle layer of the model
turns the hidden state at each instruction into a 32-bit word, and that word is written into the
memory of a QEMU RISC-V machine. A "read head" injects the machine's answers (is anything running?
did that crash?) back into the same layer.

![A demo written by the 0.8B model](docs/demo.gif)

*One run of the 0.8B model on an empty machine (`--seed 4`), sampled from the machine's screen memory
at 5 frames per second; the machine itself runs at 60-70. The first few seconds are the black screen
at the end of the boot. Recorded with `tools/record_gif.sh`.*

This is an experiment, not a product. See [Status](#status) for what does and does not work.

## What happens when you run it

1. `chipset/bare/run.sh` starts an empty RISC-V machine: RAM, a timer, a screen device and a
   28-instruction boot stub (`chipset/bare/stub.S`) that waits for an address to jump to and records
   traps. The screen is black.
2. `runner/bincode_run --bare` loads the model (llama.cpp) and lets it generate.
3. The model probes the machine. If it is empty, the model writes its own runtime, about 115
   instructions (150 with the synth): display driver, sine table, frame loop with timing, watchdog. It then runs it and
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

## What "from the middle layer" means

A language model normally works like this: tokens go in at the bottom, pass through a stack of
layers, and the top of the stack is turned into a probability for every word in the vocabulary. One
word is picked, appended, and the whole thing runs again. Everything the model does to the outside
world has to squeeze through that last step and come out as text, which some other program then
reads and acts on.

This project takes the output somewhere else. The numbers below are for the 0.8B model.

```
 token ids
     |
 [ embedding ]              each token becomes a vector of 1024 numbers
     |
 [ blocks 0..12 ]           13 of the 24 transformer blocks
     |
     +--> WRITE HEAD ------> 32-bit word ------> RAM of the RISC-V machine
     |    (one small linear layer)
     |
     +<-- READ HEAD <------- machine state / fault report
     |    (added to the vector)
     |
 [ blocks 13..23 ]          the remaining 11 blocks
     |
 [ vocabulary layer ]       picks the next token of the listing
     |
 next token                 goes back in at the top; never sent to the machine
```

**Where it happens.** The tap is on the output of block 12, half way up the stack (block 16 of 32
in the 4B model). At that point the model has not chosen a word yet. What exists is a vector of
1024 numbers for the current position: the model's working state.

**The write head.** One normalisation and one linear layer (1024 -> 425 numbers) reads that vector.
Its 425 outputs are not word probabilities. They are:

| Outputs | Meaning |
|---|---|
| 1 | fire or stay quiet at this position |
| 16 | which operation (write an instruction word, write data, run a page, probe, check, wait, end, ...) |
| 256 | which register or slot |
| 4 x 3 x 10 | four small decimal numbers, digit by digit |
| 32 | the bits of a machine word, one output per bit |

When the fire output is on, the runner thresholds the 32 bit outputs, and the result is a RISC-V
instruction such as `0xf7491ae3`. It is copied into the guest's memory at the next free address.
No tokenizer, no parser and no assembler is involved: the instruction never exists as characters.
The 0.8B model's head is about 440,000 numbers; the model itself is 800 million.

**The read head.** The other direction uses the same spot. When the model probes the machine or
checks a routine, the answer (empty / running / crashed, or which instruction faulted and how) is
turned into a 1024-number vector by a small two-layer network and added to the block 12 output.
Blocks 13 to 23 then continue with that information already in the state. The model is not shown the
answer as text and does not read it back as tokens.

**It all happens inside one forward pass.** In the C++ runner this is a callback that llama.cpp
calls while it is still computing the layers. A `WAIT` blocks inside that callback: the forward pass
is paused, half finished, while the machine draws frames.

**What the text is, then.** The upper half of the model still runs and still picks a next token, so
a listing appears on the terminal (`8c: bne s1, s10, -0x8c`). Nothing reads it. If you deleted the
screen output the machine would behave identically. The text is there because the model is an
autoregressive language model: it needs its own previous tokens fed back in to know where it is in
the program. It is the model's scratchpad, not its output. You can check this in a run with
`--out PREFIX`, which saves the listing and the fired words separately. They usually agree, and when
they do not, the machine executes the fired words, not the listing.

Removing the listing as well, so that the model's only product is machine words, is not done yet.

## Pieces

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
- **Sound** (newer checkpoint, `train/ckpt_bare_music2`, not yet in the published model): the model
  writes a two-oscillator synth into its frame loop (33 instructions that send samples to the serial
  port, which is wired to the sound card) and a 32-step tune as data. In 8 test boots, all 8 booted
  and played; the notes of the written tune were found in the recorded audio. 7 of 8 tunes had the
  right length, and one demo crashed in a later scene.

Does not work yet:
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
