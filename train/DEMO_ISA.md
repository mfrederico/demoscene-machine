# Demo ISA training design

**Goal:** when the model is loaded, it writes and runs an original demo (effects, music,
scroller) by firing chip register writes from inside its forward pass, through the latent
port, into the RISC-V chipset.

## Approach: the model writes a program, and the port runs it line by line

```
model generates:   FX TUNNEL\n
                         ^ last token of the line: the write head fires CHIP_WRITE(FX, 3) from layer 12
                           -> CPU executor -> /dev/shm ring -> chip.elf latches it at the next frame
```

- **No parser in the execution path.** The text is the program listing, and the port is
  the execution. The reference assembler (`demo_dsl.assemble`) is used only to make
  training labels, and at eval to check that what the model *fired* matches what it *wrote*.
- This is the arithmetic setup scaled up: write `a op b =` and fire at `=` becomes write a
  command line and fire at its last token. The arithmetic checkpoint is the warm start.
- Later (phase 3) the listing can be hidden from the viewer, or the text distilled away.

## ISA (`train/demo_dsl.py`)

| line | port call | fields from the write head |
|---|---|---|
| `TEMPO n`, `SPEED n`, `CYCLE n`, `FLASH n`, `AUTOFLASH n`, `CLEAR ch` | CHIP_WRITE reg, n | f0 = n |
| `FX name` / `PAL name` | CHIP_WRITE FX/PAL, id | f0 = id (a classification) |
| `DECAY ch n` | CHIP_WRITE DECAY0+ch, n | reg chosen by ch, f0 = n |
| `PAT row ch note vol` | CHIP_WRITE PAT_CELL, packed | f0..f3 |
| `NOTE ch note vol` | CHIP_WRITE NOTE0+ch, packed | f0, f1 |
| `SAY "TEXT"` | CHIP_WRITE SCR_CLEAR at `SAY`, then **CHIP_STR per text token** | none (see below) |
| `WAIT beat` | CHIP_READ BEAT; the runner holds generation until that beat | f0 = beat |
| `END` | CHIP_WRITE PLAY, 1 | |

**New opcode 14, `CHIP_STR`:** the bytes come from the current input token's characters
(up to 8 per call), through a fixed lookup table from token id to characters. The write
head only decides *when* to fire. Scroller text is "whatever the model is saying inside
the quotes". This keeps spelling out of the write head. It's a fixed assembler step, like
the decimal-to-binary packing in the arithmetic task.

## Write head v2

`enable | op class (16) | reg: 3 decimal digits | f0..f3: 3 decimal digits each`. Digits are
units-first, which gave 100% write accuracy in arithmetic. A fixed packer turns (reg, fields)
into the 32-bit value (`Cmd.value`). Losses: enable BCE (fire only at labelled tokens),
op/reg/field cross-entropy at fire positions, plus next-token LM loss on the whole script.

## Labels (`demo_dsl.token_labels`)

Character spans come from the assembler and are mapped to tokens with the tokenizer's
offset mapping. Measured on 200 scripts: **0 fire-position collisions**, about 250 port calls
per script, 1-8 characters per CHIP_STR call (0.5% of tokens exceed 8 and are truncated).

## Data

`demo_dsl.Generator` makes procedural original demos:
- Songs: key, major/minor, one of 5 progressions, arpeggio/bass/lead/drum styles, an A A' B A lead motif.
- Scroller text: templates plus generated group names. Planned: add messages written by the base model, for variety.
- Scenes: 5-9 beat-timed scenes with effect, palette, speed, cycle and flash, and a second scroller message mid-demo.

Verified: generated scripts assemble with 0 errors and **play correctly on the chipset**
(PNG frames and WAV checked).

## Training plan

1. **Phase 1, the assembler skill (supervised):** LoRA warm-started from arithmetic `best/`,
   new write head v2, teacher-forced scripts. Metric: write-exact per command type, and
   firing precision/recall per token.
2. **Phase 2, generation:** the model samples whole scripts from a boot prompt. Metrics:
   - **self-consistency:** fired calls vs. the assembler's parse of the model's own text
   - assembler error rate
   - musical sanity (notes in key, density)
   - whether it plays: run headless and check frames and audio for non-trivial output
3. **Phase 3, boot runner:** `demo_boot.py` loads the model, starts the chipset host, and
   samples at temperature ~0.8. WAIT lines pace generation to the music. The listing goes to
   the terminal, or is hidden.

## Open questions / risks

- **Length:** scripts are about 2,100 tokens, two thirds of it PAT lines. On 6 GB that means
  gradient checkpointing with batch 1-2, or a denser song encoding (e.g. one `ROW` line that
  fires up to 4 cells). **Recommendation:** start with plain PAT lines and add `ROW` only if
  memory or speed forces it.
- **Read path:** WAIT is the only read in v1. Beat-reactive choices (e.g. "if beat > 32 switch
  to STARS") would need the model to condition on the CHIP_READ result, like it reads
  arithmetic results.
- **Creativity vs. the template look:** a LoRA on synthetic scripts will copy the generator's
  distribution. Mixing in base-model-written scroller text and a wider generator keeps it
  from looking like one template.
- **Executor work before phase 1:** implement opcode 14 in `ChipBridge` and the
  token-to-characters table in the hook. Both wait until no training run is using the extension.
