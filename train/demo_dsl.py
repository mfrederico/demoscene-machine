"""Demo script language (DSL) for the chipset: generator, reference assembler, player.

One command per line. The model writes these; its write head fires the port call at the
line's last token (SAY fires once per text token). The assembler here is only used for
training labels and for checking that what the model fired matches what it wrote.

    TEMPO 7                  frames per row
    FX TUNNEL                PLASMA STARS ROTO TUNNEL BARS
    PAL FIRE                 FIRE OCEAN RAINBOW COPPER
    SPEED 4 / CYCLE 1 / FLASH 200 / AUTOFLASH 1
    DECAY ch n               envelope decay
    CLEAR ch                 clear one pattern channel
    PAT row ch note vol      write a pattern cell (MIDI note)
    NOTE ch note vol         trigger a note now
    SAY "TEXT"               replace the scroller text
    WAIT beat                runner holds generation until the music reaches this beat
    END

    .venv/bin/python train/demo_dsl.py --show            # print a generated script
    .venv/bin/python train/demo_dsl.py --play --seconds 40 --wav chipset/out/dsl.wav
"""
import argparse
import pathlib
import random
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "chipset"))
import chiplib as cl  # noqa: E402
sys.path.insert(0, str(ROOT / "train"))
import rvasm  # noqa: E402

FX_IDS = {"PLASMA": 0, "STARS": 1, "ROTO": 2, "TUNNEL": 3, "BARS": 4}
PAL_IDS = {"FIRE": 0, "OCEAN": 1, "RAINBOW": 2, "COPPER": 3}
OP_WRITE, OP_READ, OP_STR = 12, 13, 14

SIMPLE = {"TEMPO": cl.TEMPO, "SPEED": cl.FX_SPEED, "CYCLE": cl.PAL_CYCLE,
          "FLASH": cl.FLASH, "AUTOFLASH": cl.FLASH_AUTO, "CLEAR": cl.PAT_CLEAR_CH}


# ------------------------------------------------------------------- assembler

class Cmd:
    """One port call. fields = up to 4 small ints the write head emits (packed by `value`)."""
    __slots__ = ("op", "reg", "fields", "line", "span", "text")

    def __init__(self, op, reg, fields=(), line=0, span=(0, 0), text=""):
        self.op, self.reg, self.fields = op, reg, tuple(fields)
        self.line, self.span, self.text = line, span, text

    @property
    def value(self):
        f = list(self.fields) + [0] * (4 - len(self.fields))
        if self.reg in (cl.PAT_CELL, cl.CODE_WORD):      # CODE_WORD: fields = the 4 instruction bytes
            return f[0] | f[1] << 8 | f[2] << 16 | f[3] << 24
        if cl.NOTE0 <= self.reg < cl.NOTE0 + 4:
            return f[0] | f[1] << 8
        return f[0]

    def __repr__(self):
        kind = {OP_WRITE: "W", OP_READ: "R", OP_STR: "S"}[self.op]
        return f"{kind}(reg={self.reg:#04x}, fields={self.fields}{', ' + repr(self.text) if self.text else ''})"


import rvbare  # noqa: E402
ASM_OPS = set(rvasm.R_OPS) | set(rvasm.I_OPS) | set(rvasm.SH_OPS) | {"lbu", "lui", "ret"} \
    | set(rvbare.LOAD) | set(rvbare.STORE) | set(rvbare.BR) | set(rvbare.CSR) | {"jal", "jalr", "auipc", "mret"}
LINE_RE = re.compile(r'^(\w+)(.*)$')


def assemble(script):
    """Parse a script. Returns (cmds, errors). Each command carries the character span
    [start, end) of the line's final token region (used to place the fire position)."""
    cmds, errors, pos = [], [], 0
    for ln, raw in enumerate(script.split("\n")):
        start, line = pos, raw.rstrip()
        pos += len(raw) + 1
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        s = re.sub(r"^[0-9a-f]+:\s*", "", s)       # bare-machine listings carry the instruction's byte offset
        s = re.sub(r"^(?:[A-Z_] ){4}(?=\.word)", "", s)   # message lines spell their four characters first
        if s.startswith(".word"):
            s = "word " + s[5:]                    # so the regex below sees a command word
        m = LINE_RE.match(s)
        if not m:
            errors.append((ln, raw)); continue
        word, rest = m.group(1).upper(), m.group(2).strip()
        end = start + len(line)
        span = (end - 1, end)                     # fire on the line's last character's token
        try:
            if word == "SAY":
                q0, q1 = raw.index('"'), raw.rindex('"')
                if q1 <= q0:
                    raise ValueError("unterminated string")
                k = raw.index("SAY") + 2                              # fire CLEAR on the 'Y'
                cmds.append(Cmd(OP_WRITE, cl.SCR_CLEAR, (0,), ln, (start + k, start + k + 1)))
                cmds.append(Cmd(OP_STR, cl.SCR_CHAR, (), ln, (start + q0 + 1, start + q1),
                                raw[q0 + 1:q1]))
            elif word == "FX":
                cmds.append(Cmd(OP_WRITE, cl.FX, (FX_IDS[rest.upper()],), ln, span))
            elif word == "PAL":
                cmds.append(Cmd(OP_WRITE, cl.PAL, (PAL_IDS[rest.upper()],), ln, span))
            elif word in SIMPLE:
                cmds.append(Cmd(OP_WRITE, SIMPLE[word], (int(rest),), ln, span))
            elif word == "DECAY":
                ch, n = map(int, rest.split())
                cmds.append(Cmd(OP_WRITE, cl.DECAY0 + ch, (n,), ln, span))
            elif word == "PAT":
                r, ch, note, vol = map(int, rest.split())
                cmds.append(Cmd(OP_WRITE, cl.PAT_CELL, (r, ch, note, vol), ln, span))
            elif word == "NOTE":
                ch, note, vol = map(int, rest.split())
                cmds.append(Cmd(OP_WRITE, cl.NOTE0 + ch, (note, vol), ln, span))
            elif word == "WAIT":
                cmds.append(Cmd(OP_READ, cl.R_BEAT, (int(rest),), ln, span))
            elif word == "WORD":
                w = int(rest, 16) & 0xFFFFFFFF
                cmds.append(Cmd(OP_WRITE, cl.CODE_WORD, tuple(w >> (8 * k) & 255 for k in range(4)), ln, span))
            elif word == "CHECK":                  # read the chip's fault register through the port
                cmds.append(Cmd(OP_READ, cl.R_FAULT_INFO, (), ln, span))
            elif word == "PATCH":
                cmds.append(Cmd(OP_WRITE, cl.CODE_PATCH, (int(rest),), ln, span))
            elif word == "OK":
                pass
            elif word == "PROBE":                  # bare machine: is anything running there?
                cmds.append(Cmd(OP_READ, cl.R_STATE, (), ln, span))
            elif word == "DATA":
                cmds.append(Cmd(OP_WRITE, cl.DATA_BEGIN, (int(rest),), ln, span))
            elif word == "CODE":
                cmds.append(Cmd(OP_WRITE, cl.CODE_BEGIN, (int(rest),), ln, span))
            elif word == "RUN":
                cmds.append(Cmd(OP_WRITE, cl.CODE_RUN, (int(rest),), ln, span))
            elif m.group(1).lower() in ASM_OPS:
                w = rvbare.encode(s)
                cmds.append(Cmd(OP_WRITE, cl.CODE_WORD, tuple(w >> (8 * k) & 255 for k in range(4)), ln, span))
            elif word == "END":
                cmds.append(Cmd(OP_WRITE, cl.PLAY, (1,), ln, span))
            else:
                raise ValueError(f"unknown command {word}")
        except (ValueError, KeyError, IndexError) as e:
            errors.append((ln, f"{raw}  <- {e}"))
    return cmds, errors


# ------------------------------------------------------------------- generator

KEYS = {"A": 57, "C": 48, "D": 50, "E": 52, "F": 53, "G": 55}
MINOR_PROGS = [[0, 8, 3, 10], [0, 5, 7, 0], [0, 10, 8, 7], [0, 3, 10, 5], [0, 8, 10, 7]]
MAJOR_PROGS = [[0, 7, 9, 5], [0, 5, 7, 5], [9, 5, 0, 7], [0, 9, 5, 7], [0, 4, 5, 7]]
PENTA_MIN, PENTA_MAJ = [0, 3, 5, 7, 10], [0, 2, 4, 7, 9]

SYL = ["NEO", "VOX", "KRY", "ZEN", "AX", "OR", "TEK", "NUL", "PHA", "SYN", "QUA", "RAD",
       "LUX", "MOR", "VEX", "ION", "DUR", "KAI", "SOL", "TRI"]
WORDS = ["PULSE", "VOID", "SIGNAL", "TENSOR", "VECTOR", "NEON", "PIXEL", "GHOST", "CIRCUIT",
         "ORBIT", "CHROME", "STATIC", "PHASE", "ECHO", "DRIFT", "LATTICE", "FLUX", "PRISM"]
LINES = [
    "GREETINGS TO {g1}, {g2} AND {g3}",
    "{title} - A {n}KB INTRO FROM {me}",
    "CODE AND MUSIC BY A LANGUAGE MODEL, NO HUMANS WERE HARMED",
    "THIS TEXT WAS WRITTEN ONE TOKEN AT A TIME STRAIGHT INTO THE CHIP",
    "RISC-V INSIDE, TENSORS OUTSIDE",
    "HELLO TO EVERYONE AT THE PARTY",
    "{me} IS BACK WITH ANOTHER PRODUCTION",
    "KEEP THE SCENE ALIVE",
    "NO SAMPLES, NO SHADERS, JUST REGISTERS",
    "SPECIAL THANKS TO {g1} FOR THE INSPIRATION",
    "THE LATENT PORT IS OPEN",
    "SEE YOU AT THE NEXT DEMOPARTY",
]


def _name(rng):
    return "".join(rng.choice(SYL) for _ in range(rng.randint(2, 3)))


class Generator:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def scroller(self, ctx):
        r = self.rng
        parts = r.sample(LINES, k=r.randint(2, 4))
        txt = "  *  ".join(p.format(g1=_name(r), g2=_name(r), g3=_name(r), n=r.choice([4, 8, 40, 64]),
                                    **ctx) for p in parts)
        return "   " + txt + "  *  "

    def song(self):
        r = self.rng
        root = KEYS[r.choice(list(KEYS))]
        minor = r.random() < 0.6
        prog = r.choice(MINOR_PROGS if minor else MAJOR_PROGS)
        third = 3 if minor else 4
        scale = PENTA_MIN if minor else PENTA_MAJ
        lines = []
        # arpeggio, ch 0
        style = r.choice(["up", "down", "updown", "stab"])
        step = r.choice([1, 2])
        for bar, deg in enumerate(prog):
            chord = [root + deg, root + deg + (third if deg in (0, 5, 7) else 3 + (deg % 2)), root + deg + 7]
            seq = {"up": chord, "down": chord[::-1], "updown": chord + chord[1:2],
                   "stab": [chord[0]]}[style]
            for i, row in enumerate(range(bar * 16, bar * 16 + 16, step if style != "stab" else 4)):
                lines.append(f"PAT {row} 0 {seq[i % len(seq)] + 12} {r.choice([120, 140, 160])}")
        # bass, ch 2
        bstyle = r.choice(["root", "octave", "eighths"])
        for bar, deg in enumerate(prog):
            b = root + deg - 12
            for row in range(bar * 16, bar * 16 + 16, 4 if bstyle == "root" else 2):
                note = b + (12 if bstyle == "octave" and (row // 2) % 2 else 0)
                lines.append(f"PAT {row} 2 {note} 255")
        # lead, ch 1: motif A A' B A
        motif = []
        row = 0
        while row < 16:
            motif.append((row, r.choice(scale) + r.choice([12, 24])))
            row += r.choice([2, 3, 4])
        for bar, deg in enumerate(prog):
            for row, iv in motif:
                if bar == 2 and r.random() < 0.5:
                    iv = r.choice(scale) + 12
                lines.append(f"PAT {bar * 16 + row} 1 {root + iv} {r.choice([170, 190, 210])}")
        # drums, ch 3
        kit = r.choice(["four", "break", "half"])
        for row in range(64):
            if (kit == "four" and row % 4 == 0) or (kit == "break" and row % 16 in (0, 6, 10)) \
                    or (kit == "half" and row % 16 == 0):
                lines.append(f"PAT {row} 3 {r.choice([26, 28, 30])} 255")
            elif (kit != "half" and row % 8 == 4) or (kit == "half" and row % 16 == 8):
                lines.append(f"PAT {row} 3 {r.choice([68, 70, 72])} 200")
            elif row % 2 == 1 and r.random() < 0.7:
                lines.append(f"PAT {row} 3 100 {r.choice([40, 55, 70])}")
        return lines

    def code_script(self):
        """A full demo whose effects are pixel kernels the model writes as RV32IM machine code.
        Order: silence the channels, scroller, first routine (so there is a picture early), then the
        song (it starts playing as its cells arrive), then the remaining scenes."""
        r = self.rng
        me, title = _name(r), f"{r.choice(WORDS)} {r.choice(WORDS)}"
        ctx = {"me": me, "title": title}
        out = [f"; {title} BY {me}", f"TEMPO {r.choice([6, 7, 7, 8])}"]
        for ch in range(4):
            out.append(f"CLEAR {ch}")
        out.append(f"DECAY 0 {r.choice([16, 24, 32])}")
        out.append(f"DECAY 1 {r.choice([4, 6, 8])}")
        out.append(f'SAY "{self.scroller(ctx)}"')
        out.append(f"AUTOFLASH {r.choice([0, 1, 1])}")
        beat = 0
        for k in range(r.randint(5, 9)):
            lines, _ = rvasm.good_shader(r)
            out.append(f"WAIT {beat}")
            out.append(f"PAL {r.choice(list(PAL_IDS))}")
            if r.random() < 0.5:
                out.append(f"SPEED {r.choice([3, 4, 6, 8])}")
            if r.random() < 0.4:
                out.append(f"CYCLE {r.choice([0, 1, 2])}")
            out.append(f"CODE {k % 4}")
            out += lines
            out.append(f"RUN {k % 4}")
            out.append(f"FLASH {r.choice([160, 200, 255])}")
            if k == 0:
                out += self.song()
            if k == 3 and r.random() < 0.6:
                out.append(f'SAY "{self.scroller(ctx)}"')
            beat += r.choice([8, 8, 16])
        out += [f"WAIT {beat}", "END"]
        return "\n".join(out) + "\n"

    def script(self):
        r = self.rng
        me, title = _name(r), f"{r.choice(WORDS)} {r.choice(WORDS)}"
        ctx = {"me": me, "title": title}
        out = [f"; {title} BY {me}", f"TEMPO {r.choice([6, 7, 7, 8])}"]
        for ch in range(4):
            out.append(f"CLEAR {ch}")
        out.append(f"DECAY 0 {r.choice([16, 24, 32])}")
        out.append(f"DECAY 1 {r.choice([4, 6, 8])}")
        out += self.song()
        out.append(f'SAY "{self.scroller(ctx)}"')
        out.append(f"AUTOFLASH {r.choice([0, 1, 1])}")
        beat, fxs = 0, list(FX_IDS)
        r.shuffle(fxs)
        for k in range(r.randint(5, 9)):
            out.append(f"WAIT {beat}")
            out.append(f"FX {fxs[k % len(fxs)]}")
            out.append(f"PAL {r.choice(list(PAL_IDS))}")
            if r.random() < 0.5:
                out.append(f"SPEED {r.choice([3, 4, 6, 8])}")
            if r.random() < 0.4:
                out.append(f"CYCLE {r.choice([0, 1, 2])}")
            out.append(f"FLASH {r.choice([160, 200, 255])}")
            if k == 3 and r.random() < 0.6:
                out.append(f'SAY "{self.scroller(ctx)}"')
            beat += r.choice([8, 8, 16])
        out.append(f"WAIT {beat}")
        out.append("END")
        return "\n".join(out) + "\n"


# ------------------------------------------------------------- token labels

STR_MAX = 8          # chars one CHIP_STR call carries (a = chars 4..7, b = chars 0..3)


def token_labels(tok, script):
    """Map every port call to the token where the model must fire it.
    Returns (input_ids, labels, stats); labels: list of (token_index, op, reg, fields, chars)."""
    enc = tok(script, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    cmds, errors = assemble(script)
    if errors:
        raise ValueError(f"script does not assemble: {errors[:3]}")

    def tok_at(c):
        for i, (a, b) in enumerate(offs):
            if a <= c < b:
                return i
        raise ValueError(f"no token covers char {c}")

    labels, used, truncated = [], {}, 0
    for c in cmds:
        if c.op == OP_STR:
            lo, hi = c.span
            for i, (a, b) in enumerate(offs):
                ov0, ov1 = max(a, lo), min(b, hi)
                if ov0 < ov1:
                    chars = script[ov0:ov1]
                    if len(chars) > STR_MAX:
                        truncated += 1
                        chars = chars[:STR_MAX]
                    labels.append((i, OP_STR, c.reg, (), chars))
        else:
            labels.append((tok_at(c.span[0]), c.op, c.reg, c.fields, ""))
    for i, *_ in labels:
        used[i] = used.get(i, 0) + 1
    collisions = sum(v - 1 for v in used.values() if v > 1)
    return ids, labels, dict(tokens=len(ids), calls=len(labels), collisions=collisions,
                             str_truncated=truncated)


# --------------------------------------------------------------------- player

def play(script, seconds=40, wav=None, png_dir=None, png_every=120):
    """Execute a script with the reference assembler on a headless chip (for checking data)."""
    import numpy as np
    import wave
    sys.path.insert(0, str(ROOT / "chipset"))
    from host import save_png
    chip = cl.Chip(ROOT / "chipset/firmware/chip.elf")
    cmds, errors = assemble(script)
    if errors:
        print("assembler errors:", errors[:5])
    pending, audio, f = list(cmds), [], 0
    while f < seconds * 60:
        batch = []
        while pending:
            c = pending[0]
            if c.op == OP_READ:                                  # WAIT beat
                if chip.read(cl.R_BEAT) < c.fields[0]:
                    break
                pending.pop(0)
                continue
            pending.pop(0)
            if c.op == OP_STR:
                batch += [(cl.SCR_CHAR, ord(ch)) for ch in c.text]
            else:
                batch.append((c.reg, c.value))
        chip.cmds(batch[:1024])
        rgb, a = chip.frame()
        audio.append(a.copy())
        f += 1
        if png_dir and f % png_every == 0:
            save_png(pathlib.Path(png_dir) / f"dsl_{f:05d}.png", rgb)
        if not pending and f > 60 * 4 and chip.read(cl.R_BEAT) > 0 and seconds is None:
            break
    if wav:
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(cl.SR)
            w.writeframes(np.concatenate(audio).astype("<i2").tobytes())
    return cmds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--code", action="store_true", help="a machine-code demo instead of a register demo")
    ap.add_argument("--play", action="store_true")
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--wav", default=None)
    ap.add_argument("--png-dir", default=None)
    a = ap.parse_args()
    s = Generator(a.seed).code_script() if a.code else Generator(a.seed).script()
    if a.show:
        print(s)
    cmds, errs = assemble(s)
    print(f"; {len(s.splitlines())} lines, {len(cmds)} port calls, {len(errs)} assembler errors",
          file=sys.stderr)
    if a.play:
        if a.png_dir:
            pathlib.Path(a.png_dir).mkdir(parents=True, exist_ok=True)
        play(s, a.seconds, a.wav, a.png_dir)
