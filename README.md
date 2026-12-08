# demoscene-machine

A small language model whose output is taken from a middle layer as numbers, not from the top as
text. A program on the CPU checks every number it fires and answers back into the same layer.

Three things are built on that:

1. **An app builder** (the first part of this page). You describe a small tool in a chat prompt;
   the model fires *records* that say what the tool keeps, what is on each page and what each part
   does; a native viewer and a web exporter run them.
2. **The demoscene machine** (the second part, where the project started). The model writes RISC-V
   machine code into a running machine, boots it and draws an intro.
3. **The assembly machine** (the last part). The same demo, written as assembly: one record per
   line, with an assembler answering each line and the machine answering each routine.

They are three ways of leaving the model at the middle layer, each with a different kind of
answer coming back:

| Part | What leaves the middle layer | What answers | Layers run |
|---|---|---|---|
| App builder | a record per component, field or wire; words only for names | a checker for pages and wiring, then a linter | 13 of 24 where there are no words, all 24 where there are |
| Demoscene machine | a 32-bit machine word per instruction | the machine: empty, running, crashed | all, through llama.cpp |
| Assembly machine | an assembly line per record, no words at all | an assembler per line, the machine per routine | 13 of 24, always |

This is an experiment, not a product. Each part says what works and what does not.

# Part one: the app builder

![A repair-jobs tool written by the app builder](docs/app.png)

*Two lines typed at the chat shell made this: `page1: track repair jobs: customer, device, price,
done, notes` (26 records in 51 positions, 9 seconds) and `/wire page1: if I click on a record in
the list it loads it for edit` (2 wires). The model chose the number field for the price, the
checkbox for done and the "Total price" tile. Shown is the exported web app (`/export`, Tailwind
theme) after three rows were added through its form and the second was clicked. The button still
says "Add repair job" while a row is being edited.*

## The model and its layers

The model is Qwen3.5-0.8B. Its weights are frozen; a small adapter (LoRA, rank 32) and three small
"heads" are what is trained.

```
 token ids
     |
 [ embedding ]            each token becomes a vector of 1,024 numbers
     |                    (the vocabulary table: 248,320 tokens x 1,024)
     |  <----------------- read_in: the CPU's last reply, added at the next record's position
 [ layer 1  ]
 [ layer 2  ]
    ...                   24 layers: three "linear attention" layers, then one full
 [ layer 13 ] ----------> write head: 1,024 numbers -> one record        ---> CPU checks it
     |  <----------------- read_mid: the CPU's reply, added here
 [ layer 14 ]
    ...
 [ layer 24 ]
     |
 [ vocabulary ]           only used for the words that go with a record (a label, a name)
```

A layer is one round of processing: it mixes information between positions and hands a refined
vector upward. By the middle of the stack the model has worked out what the request means and has
not yet started spelling anything out. That is where the record is read.

## A record

One position in the sequence (a newline token) is one record. At that position the write head
turns the 1,024 numbers into 169 scores, in five groups, and the highest score in each group wins:

| Group | Choices | What it says |
|---|---|---|
| fire | 1 | is there a record here at all |
| kind | 32 | page, card, form, input, table, field, rows, button, ... (`ui/applib.py`) |
| parent | 64 | the number of the record this one sits inside |
| variant | 8 | which flavour: a heading's size, a field's type, a list you can pick from |
| ref | 64 | the record this one is about: a form's table, a control's field |

So a list of the Orders table that rows can be picked from is `rows | parent 9 | variant 2 | ref 1`:
four small integers, not a line of HTML.

## The CPU's side

The numbers go to a rule checker in plain Python (`ui/applib.py`, and `ui/ctllib.py` for wires).
It knows what each kind may hold and refer to: is there such a parent, can a card hold this, is
that field the right type for a checkbox. It answers with one of six codes:

    ok | no such parent | that parent cannot hold this | no such variant |
    that is not something this can refer to | the field's type does not fit this control

The code, the record it answers and the number the next record will get are packed into a vector
and added back into the model in two places: at the input of the next record's position
(`read_in`) and at the middle layer (`read_mid`). A refused record can be corrected on the very
next position. With one record deliberately damaged on its way to the checker, the models here
still finish the page nearly as often as with none damaged.

An accepted record becomes one line of the page's file:

    kind <tab> parent <tab> variant <tab> ref <tab> words

The viewer (`gui/`, Rust) and the web exporter (`ui/export_web.py`, a Go project) read those files
and draw and run them with fixed code. The model never writes code and never touches the data.
Storing a row, updating it, deleting it and keeping row ids are all on the CPU side.

## Three specialists, one model

The same frozen model with a different adapter and heads for each job, swapped by the chat shell:

| Specialist | Asked with | Fires | Words |
|---|---|---|---|
| Data model | `/model customers: name, city. orders: date, total. each order belongs to a customer` | tables, fields, options, links between tables | names |
| Page | `orders: a page that lists the orders` | a page over those tables: layout, forms, lists, figures | labels |
| Controller | `/wire orders: clicking an order picks it. The search box searches orders` | wires into a page that is already drawn | none |

## Wiring

The controller does not add records. It is shown the page as it stands, replayed record by record
as if it had just been fired, then the names of the app's other pages (numbered from 56), and it
fires one *wire* per component that should do something:

    kind | parent | variant | ref
    kind      the kind of the component being wired (it must match)
    parent    the number of that component on the page
    variant   0, except a list (1 delete button per row, 2 rows can be picked, 3 picked and
              only three fields shown) and a form (1: it edits the picked row)
    ref       what it acts on

| Component | ref | What it then does |
|---|---|---|
| list | its table | rows can be picked (or deleted per row) |
| list | another page | picking a row opens that page, with the row still picked there |
| heading, text | a field | shows that field of the picked row |
| search box | a table | narrows the lists of that table as you type |
| dropdown, tick box | a choice / yes-no field | narrows the lists to matching rows |
| button | a yes/no field | flips it on the picked row |
| button | a choice field | sets it to the option named in the button's label |
| button | a table | deletes the picked row |
| form | another page | that page opens once the form's row is stored |
| form (variant 1) | its table | create, read, update, delete: see below |

The CPU checks each wire as it checks a record, then writes it into the component it names. What
comes out is an ordinary page file, so the viewer and the exporter need nothing new.

### Create, read, update, delete

A form of variant 1 does two jobs. With nothing picked it is blank and saving adds a row. When a
row is picked in a list of its table, the form's controls fill with that row and saving writes to
that row. A plain button inside the form lets the row go. A delete button and a pickable list
complete the set. `ui/crudpage.py` writes such a page by hand; `/wire page: if I click on a record
in the list it loads it for edit` makes the controller do it to a page that has a form and a list.

Every row has a hidden id (`_id`) that is never shown and never given to the model. A CSV file
gets the column the first time the app writes to it; ids of deleted rows are not given out again;
the web export keeps the same ids.

### Stopping at the middle

A wire has no words, so nothing above the layer the head reads is needed: the layers above would
only say "another wire follows", which is true until the head fires END. Wiring therefore runs 13
of the 24 layers. On 17 wiring requests this gave the same wires as the full depth, 1.7 times
faster (6.5 s against 3.8 s in total). The page and data-model specialists still run all 24,
because their labels and names are ordinary text from the top of the model.

### END is answered too

When the controller fires END, the CPU looks at the page the way the linter does. If a component
would still do nothing (an unwired button, search box, dropdown or tick box; a heading labelled
like a field that shows nothing; a list nothing can be picked from while something needs a picked
row), it answers "not done" with that component's number. The model wires it, or fires END again
to leave it alone. Each component is asked about once, so the exchange always ends. In training,
half the pages have some wires held back as if forgotten; the early END is not taught, the CPU's
answer and the missing wire are.

## Try it

Requirements: Linux, an NVIDIA GPU with about 2 GB free, a Python 3.12 venv in `.venv` (PyTorch,
transformers, peft), Rust for the viewer, Go for exported apps.

```
cd gui && cargo build --release && cd ..

# pages written by hand, no model needed
.venv/bin/python ui/crudpage.py  && gui/target/release/records-view apps/crud    # add, edit, delete
.venv/bin/python ui/mailpanel.py && gui/target/release/records-view apps/mail    # list, detail, filters

# the chat shell: a window that fills as the model fires records
.venv/bin/python ui/chat.py apps/myapp
```

At the prompt (arrow keys edit and recall lines, Tab completes, history is kept per app):

```
page1: I need to track members: first name, last name, phone, email, notes
/wire page1: if I click on a record in the list it loads it for edit
/export out/myapp tailwind
```

To watch it work, run one thing and open http://localhost:8765:

    .venv/bin/python ui/trace_view.py apps/myapp

It starts the chat itself and shows three windows. Window 1 is the chat, with everything said
before and up/down for earlier lines. Window 2 shows the raw records as they are fired from the
middle layer and, under them, what they amount to (the page as a tree, or the wires in words).
Window 3 is the CPU's reply to each record on the same line, a last pass that says whether a valid
page came out, and the linter's findings. A RUN button at the top lights up when the model
finished, the page is valid and the linter found no error; it opens that page in the viewer. Add
`--watch` to only watch a chat that is running in a terminal.

The viewer is also a linter: `gui/target/release/records-view --lint apps/myapp` reads the records
the way the viewer runs them and reports what would do nothing, one finding per line
(`page:record: error|warning: what`): a button wired to nothing, a detail heading on a page where no
row can be picked, a search box with no list to narrow, a form nothing saves. The chat runs it after
every page and every wiring, and the trace page shows it under the final pass.

The trained adapters are not in this repository. Download them from
https://huggingface.co/mfrederico/demoscene-app-small; the chat shell expects its `page/` folder as
`ui/ckpt_chat2`, `data-model/` as `ui/ckpt_model2` and `controller/` as `ui/ckpt_ctl8`.

## How it is trained

Supervised, on generated examples. A generator invents a request together with its right answer
(`ui/app_gen.py`, `ui/chat_gen.py`, `ui/model_gen.py`, `ui/ctl_gen.py`), and the head is corrected
toward that answer at every record position. About a third of the examples contain a wrong record
that the CPU refuses, followed by the right one, so the model learns to use the reply. Nothing is
labelled by hand and no reward is involved.

```
.venv/bin/python ui/train_app.py --control 1 --warm ui/ckpt_ctl7 --ckpt ui/ckpt_ctl8 \
    --steps 3000 --accum 4 --eval-every 500 --eval-n 80
```

`--control 1` trains the controller, `--schema 1` the data-model specialist; `--accum 4` averages
four examples into each update. A controller run needs about 2.4 GiB of GPU memory and about 0.4 s
per example on an RTX 3060 laptop GPU.

Most of the work has been outside the training loop: wire a real page, find the case that goes
wrong, see that the generated pages rarely showed it, add it to the generator, train again.

## Where it stands

Controller, on 80 generated pages over kinds of table it has not seen (checkpoint `ui/ckpt_ctl8`):
72 with every wire right, 72 when one wire is damaged on the way to the CPU. That is no better
than before END was answered (74). The gain is on real pages: of 14 requests on four hand-made
or model-drawn pages, the controller before it left 5 with no wires at all; this one leaves none,
and 13 of the 14 come out as asked.

Works:
- A hand-drawn mail page (11 components to wire) comes out fully wired from "make it all work".
- "If I click on a record in the list it loads it for edit" turns a model-drawn members page into
  one that adds, edits and lists, and the result runs in the viewer and as an exported web app.
- A detail page about a row picked on another page.

Does not work yet:
- **Wording still matters, less.** A long request with a sentence per component wired 9 of the
  mail page's 11 components; "make it all work" wired all 11.
- **Asked about a leftover, it occasionally wires what was not requested**: once or twice in 80
  generated pages.
- **The page model cannot draw list-and-detail layouts**, and mistypes some fields (an email
  field came out as a number). Such pages are written by hand and then wired.
- A button that sets a choice needs the option named in its label and a wired dropdown for that
  field. There is no "delete, then go back".

These numbers come from tens of pages, not from a benchmark.

# Part two: the demoscene machine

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

See [Status](#status) for what does and does not work in this half.

## What happens when you run it

1. `chipset/bare/run.sh` starts an empty RISC-V machine: RAM, a timer, a screen device and a
   28-instruction boot stub (`chipset/bare/stub.S`) that waits for an address to jump to and records
   traps. The screen is black.
2. `runner/bincode_run --bare` loads the model (llama.cpp) and lets it generate.
3. The model probes the machine. If it is empty, the model writes its own runtime, about 190
   instructions: display driver, sine table, frame loop with timing, watchdog, a two-oscillator
   synth and a text scroller. It then runs it and checks that it came up.
4. The model writes a 32-step tune, a 5x5 font and a 64-character message as data. Music starts and
   the message scrolls across the screen.
5. The model writes full-screen effects, one routine per scene, each with its own pixel loops, and
   switches the runtime to each new one.

If the machine is already running a runtime from an earlier session, the probe says so and the model
skips the runtime and font: a new tune, a new message, then scenes.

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
The newer model, with sound and the scroller, is `bincode-bare-scroll-Q8_0.gguf` in the same
place; give its `scroll/` folder as `--head` and use `--max-new 9500`.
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
# 0.8B model from scratch, randomised runtimes (a few hours on a 6 GB GPU)
.venv/bin/python train/bare.py --model Qwen/Qwen3.5-0.8B --fresh --quant none --rank 32 --vary \
    --max-train-tokens 5500 --ckpt train/ckpt_bare_small --steps 3000 --eval-every 500

# export for the C++ runner
.venv/bin/python train/export_merged.py --model Qwen/Qwen3.5-0.8B --ckpt train/ckpt_bare_small/last \
    --out models/bincode-bare-small --prompt "Boot sequence. Bring up the bare RISC-V machine and run an original demoscene intro on it."
python third_party/llama.cpp/convert_hf_to_gguf.py models/bincode-bare-small --outfile small-f16.gguf --outtype f16
third_party/llama.cpp/build/bin/llama-quantize small-f16.gguf models/bincode-bare-small-Q8_0.gguf Q8_0
```

If the LoRA was trained on a 4-bit base (the 4B model), export with `--nf4-base`, or long exact
sequences come out wrong.

`train/bare_gen.py --vary --check 40` runs 40 generated reference demos on live QEMU and verifies them.

## What training taught us

Things that were not obvious and cost a run each:

- **Number every line the model has to count.** Branch offsets came out wrong until instruction
  lines carried their byte offset (`8c: bne s1, s10, -0x8c`). The tune ran past 32 steps until its
  lines were numbered too.
- **Train on windows as long as the scripts.** With 2,500-token training windows and 8,000-token
  scripts, the text stayed right but the write head fired single wrong bits in backward branches,
  and 5 of 8 demos crashed. With 5,500-token windows: 0 of 8.
- **Fine-tune gently.** Continuing a working model at the full learning rate broke the
  boot-or-not decision (0 of 8 booted). A third of the rate kept it.
- **Check one line further than you think.** The probe check passed while the model picked the
  right first word and then followed the wrong branch.
- **A LoRA trained on a 4-bit base must be exported onto that same base** (`--nf4-base`).

## Side experiments

All in this repository, all small, none finished.

**A denoiser for machine code** (`train/denoise.py`). A 1.8M-parameter network that sees a routine
as rows of 32 bits and restores flipped bits, trained in 35 minutes on a CPU. On saved demos where
the head fired a wrong bit (`train/crashed_runs/`), it restored 6 of 6 scenes it could address, and
the four affected demos then ran every scene on the real machine. On unseen generated scenes it
restored 249 of 258 damaged routines and wrongly changed 1 of 42 undamaged ones. Not in the C++
runner.

**UI records** (`ui/`). The same idea with a different target: the head fires one record per UI
component (kind, parent, variant), a CPU-side validator answers each one, and an expander turns
accepted records into HTML with Tailwind classes (`ui/uilib.py`) or a native window (`gui/`,
GPUI Kit). On generated pages of about 20 components:

| How the page is produced | Positions per page | Pages exactly right (40 held-out) |
|---|---|---|
| HTML written as text (not trained; token count only) | about 700 | - |
| A text line per record, head alongside | about 210 | 48-100% across checkpoints |
| One position per record, the validator's reply fed back in | about 50 | 42-80% across checkpoints |
| All 64 slots at once, refined over passes | 5 passes | 0-8% |

With one record damaged on its way to the validator, the one-position model still got the page right
about as often as an undamaged one when it was told the reply, and never when it was not. The
page scores swing between checkpoints; the training setup needs a decaying learning rate before
these are final numbers. Requests are in one templated style.

**App records** (`ui/applib.py`, `ui/app_gen.py`, `ui/train_app.py`). UI records with a fourth
slot, `ref`, and five more kinds (table, field, save, rows, stat), so the model describes a small
working tool: what data it keeps, which control fills which field, which button stores a row,
which list and figures show the rows. The viewer's fixed runtime keeps the rows in SQLite. The
validator rejects a control bound to a missing field or one of the wrong type. On 40 held-out
templated requests after 6,000 steps: 25 of 26 tools and 14 of 14 pages exactly right, about 48
positions for 21 records; with one record damaged in transit, 98% still came out right.

    .venv/bin/python ui/train_app.py --ask 9000011 --view     # the model builds a tool into a window

**A lookup table in place of the head** (`ui/datastore.py`). Storing middle-layer vectors with
their records and decoding by nearest neighbour reached 88% of records right with 6,070 stored
vectors, against 97.9% for the trained linear head.

## Status

Works (0.8B model, checkpoint `train/ckpt_bare_scroll4`):
- Boots the empty machine with a runtime it writes itself and runs its own effects at 60-70 fps,
  with its own synth playing its own tune and a scroller on screen. In 8 test boots: 8 booted, 8
  played, 8 were still running at the token limit with no traps.
- The probe decides whether to boot or go straight to a new tune and scenes.
- About 126 tokens/s on an RTX 3060 laptop GPU. A full demo is about 9,000 tokens: roughly 25
  seconds to the first sound and 45 to the first effect.

Does not work yet:
- **Scroller text.** The message on screen starts as the phrase the model announces and then
  drifts into fragments (1 of 8 matched exactly).
- **No reliable ending.** The model rarely emits END; the runner stops at `--max-new`.
- **One faulting scene stops the demo**, music included. The denoiser above is not wired in, and
  the model has not been trained to repair on the bare machine.
- Both models are on Hugging Face: `bincode-bare-scroll` (this one) and the earlier silent
  `bincode-bare-small`, in the same repository.

The numbers here come from eight demos per model, not from a benchmark.

## Older stage

`chipset/qemu` + `chipset/firmware` is the earlier, larger firmware with a built-in synth and
effects; the model drove it through registers, wrote pixel routines for it, and repaired crashing
routines from the fault register. `train/demo.py`, `train/repair.py` and the non-`--bare` runner
modes belong to that stage.

# Part three: the assembly machine

Part two's model fires finished 32-bit words. Here it fires **assembly lines**, and an assembler
on the CPU turns them into words, resolves the labels and says so when a line is wrong. The
machine is the same bare QEMU RISC-V machine, with the same boot stub.

## A line

One record per line, read at the middle layer, thirteen small numbers:

| slot | size | holds |
|---|---|---|
| op | 64 | `add`, `li`, `bne` ..., or a mark: `probe`, `data n`, `code k`, `run k`, `check`, `wait n`, `end`, a label, `.word`, `.byte`, `.note` |
| rd, rs1, rs2 | 32 each | registers |
| number | 8 hex digits | the immediate |
| label | 64 | labels are local to a routine and numbered from 1 |

No text is produced, so only the lower 13 of the model's 24 layers ever run.

## What answers

- **The assembler** answers every line: ok, immediate out of range, label already defined,
  undefined label, no section is open, routine too long, and so on. A refused line is not taken;
  the model writes it again.
- **The machine** answers `probe` (empty, running, crashed) and `check` after each routine is run
  (running fine, illegal instruction, bad memory access, hang). A routine the machine refuses can
  be written again under the same number.
- The assembler also keeps the beat count (`wait n` holds n beats more) and the pitch table
  (`.note` takes notes by name).

## Reading its own lines

After each accepted line, a few plain words follow it in the model's context: the letter it
wrote, the note pair and its step number, or the instruction's name and number, spelled exactly as
the request spells them. Without this the model learned the fixed structure and copied nothing
from the request: 0 of 6 messages and 0 of 6 tunes right after 3,000 updates. With it, copying is
something the language model already knows how to do.

Two more things had to hold before whole demos came out right. Each was found by listing the
lines that were wrong:
- A note is written the way it is spelled, name and octave each in a slot of its own. As one
  number in hex it had to be computed, not copied.
- A `wait` gives the scene before it its beats. As a running total it had to be added up.

The rule we take from this: the model copies and translates well; anything that needs arithmetic
belongs to the assembler.

## The request

A demo is described in words: frame rate, sine table, watchdog, scroller, synth, a 64-letter
message spelled letter by letter, a 32-step pattern of lead and bass notes, and two to four
scenes, each with its beats, palette, time multiplier and a pixel formula.

```
Scene 2: 8 beats, ember, time x2: (sin(((r2 >> 6) - t*2)) - t)
```

`asm/asm_gen.py` makes such requests with a reference listing for each (about 430 lines), so
there is a right answer to compare with.

## Where it stands

Checkpoint `asm/ckpt_asm7` (Qwen3.5-0.8B, about 11,000 updates over six runs), writing alone on
demos it has not seen:

- 23 of 24 whole demos are the same as the reference, line for line; the 24th has two scenes
  wrong. The same 23 when one line is damaged on the way to the assembler.
- One demo written onto a live machine: 499 lines in 57 seconds, none refused, "running fine"
  after the runtime and each of four scenes, and clang's assembler builds its routines to the
  same words.

Does not work yet, or not shown:
- **Only requests in the generator's wording.** The message must be spelled out and the pattern
  numbered. Nobody has typed a free request at it.
- **A scene that draws the wrong picture is not caught.** The machine sees faults and a still
  screen, not whether the picture matches the formula. A loop that trains on the model's own
  refused scenes (`--loop`) found only 11 such scenes in 150, the rest of the wrong ones ran.
- Writing is slow, about 15 lines a second, since each line is followed by its words.

These numbers come from 24 demos, not from a benchmark.

## Try it

```
chipset/bare/build.sh
# the checkpoint: https://huggingface.co/mfrederico/demoscene-asm-small into asm/ckpt_asm7/
.venv/bin/python asm/train_asm.py --ckpt asm/ckpt_mine --steps 3000   # or train your own
.venv/bin/python asm/boot.py                # a shell: a number is a test demo, written onto a fresh machine
.venv/bin/python asm/play.py apps/asm/NAME.s    # run a saved listing again without the model
.venv/bin/python ui/trace_view.py apps/asm --asm   # the same shell with every line and answer shown in the browser
.venv/bin/python asm/train_asm.py --ckpt asm/ckpt_asm7 --diag 6       # where each section first goes wrong
```

# Credits and licence

## Credits

Base models: Qwen3.5 (Alibaba). Inference: llama.cpp. Machine: QEMU.

## Licence

Apache-2.0. See `LICENSE`.
