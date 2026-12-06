"""Training programs for the bare machine: the model writes everything that runs on the CPU.

A script is the listing the model produces; every instruction / data line fires one 32-bit word
through the port into guest RAM (see chipset/bare/barelib.py for what each command does).

    PROBE                       what state is the machine in?   (answer injected at layer L)
    DATA 0 / .word ...          screen description for the display device
    CODE 0 / ... / RUN 0        the model's own runtime: stack, display driver, sine table,
                                frame loop with 60 Hz timing, watchdog, effect dispatch
    CHECK                       did it come up?
    CODE k / ... / RUN k        one scene: a full-screen effect with its own pixel loops
    WAIT n                      hold until the model's own frame counter gets there
    END

If PROBE says the machine is already running (the runtime from an earlier session is alive),
the script skips straight to the scenes.

    .venv/bin/python train/bare_gen.py --check 20      # run 20 generated demos on QEMU and verify
    .venv/bin/python train/bare_gen.py --show 3        # print one
"""
import argparse
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("chipset/bare", "chipset", "train"):
    sys.path.insert(0, str(ROOT / d))
import barelib as bl  # noqa: E402
import rvasm  # noqa: E402
import rvbare  # noqa: E402

bswap = lambda v: int.from_bytes(v.to_bytes(4, "little"), "big")
CFG = [0, bswap(bl.FB), 0x58523234, 0, bswap(bl.W), bswap(bl.H), bswap(bl.W * 4)]
DMA = [0, bswap(28), 0, bswap(bl.DATA)]

SONG, UART = bl.DATA + 0x200, 0x10000000        # DATA 8: 32 steps; +0x100: the two oscillator phases
STEPS = 32


def audio(spf=735, sh=3, lead=9, bass=19, A=("a0", "a1", "a2", "a3", "a4")):
    """The synth, part of the frame loop: every frame it computes one frame's worth of samples
    (two oscillators: a square lead that fades through each step, a saw bass) and writes them, low
    byte then high byte, to the serial port -- which is wired to the sound card. The tune is 32
    words in the data area: lead pitch in the low half, bass pitch in the high half, 0 = rest.
    s5 = frame number. Temporaries t0-t4 and five a registers."""
    a0, a1, a2, a3, a4 = A
    return [f"srli t0, s5, {sh}", f"andi t0, t0, {STEPS - 1}", "slli t0, t0, 2", f"li {a0}, {SONG}",
            f"add t0, t0, {a0}", "lw t0, 0(t0)", "slli t1, t0, 16", "srli t2, t0, 16", "slli t2, t2, 16",
            f"andi t3, s5, {(1 << sh) - 1}", f"li t4, {1 << sh}", "sub t3, t4, t3", f"slli t3, t3, {lead + 3 - sh}",
            "sltu t4, zero, t1", "sub t4, zero, t4", "and t3, t3, t4",
            f"lw {a1}, 0x100({a0})", f"lw {a2}, 0x104({a0})", f"li {a3}, {UART}", f"li {a4}, {spf}",
            f"smp: add {a1}, {a1}, t1", f"add {a2}, {a2}, t2", f"srai t0, {a1}, 31", "xor t0, t0, t3",
            f"srai t4, {a2}, {bass}", "add t0, t0, t4", f"sb t0, 0({a3})", "srli t0, t0, 8", f"sb t0, 0({a3})",
            f"addi {a4}, {a4}, -1", f"bne {a4}, zero, smp", f"sw {a1}, 0x100({a0})", f"sw {a2}, 0x104({a0})"]


def pitch(midi):
    """MIDI note -> 16-bit oscillator step at 44100 samples/s."""
    return round(440 * 2 ** ((midi - 69) / 12) * 65536 / 44100)


def song(rng):
    """An original 4-bar tune: -> 32 words, bass step << 16 | lead step."""
    key = rng.choice([45, 47, 48, 50, 52])                      # A B C D E
    minor = rng.random() < 0.7
    scale = [0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11]
    prog = rng.choice([[0, 5, 2, 6], [0, 3, 5, 4], [0, 6, 5, 6], [0, 2, 3, 4]] if minor else
                      [[0, 4, 5, 3], [0, 3, 4, 0], [0, 5, 3, 4], [0, 3, 0, 4]])
    deg = lambda d: key + 12 * (d // 7) + scale[d % 7]
    brhy = rng.choice([[1, 0, 1, 0, 1, 0, 2, 0], [1, 1, 0, 1, 1, 0, 2, 1], [1, 0, 0, 1, 0, 0, 2, 0], [1, 2, 1, 2, 1, 2, 1, 2]])
    lrhy = [rng.random() < 0.75 for _ in range(8)]
    lrhy[0] = True
    motif = [rng.choice([0, 2, 4, 7, 9]) for _ in range(8)]      # chord tones: root third fifth octave tenth
    out = []
    for bar, root in enumerate(prog):
        for i in range(8):
            b = {0: 0, 1: pitch(deg(root) - 12), 2: pitch(deg(root))}[brhy[i]]
            m = motif[i] if bar != 3 or i < 4 else rng.choice([0, 2, 4, 7, 9, 11])     # last bar: a new ending
            l = pitch(deg(root + m) + 12) if lrhy[i] else 0
            out.append(b << 16 | l)
    return out


FONT, MSG_LEN = bl.DATA + 0x500, 64                # DATA 20: one word per glyph; DATA 22 (+0x80): the message
GLYPHS = """
.###. ####. .#### ####. ##### ##### .#### #...# ##### ..### #...# #.... #...#
#...# #...# #.... #...# #.... #.... #.... #...# ..#.. ...#. #..#. #.... ##.##
##### ####. #.... #...# ####. ####. #..## ##### ..#.. ...#. ###.. #.... #.#.#
#...# #...# #.... #...# #.... #.... #...# #...# ..#.. #..#. #..#. #.... #...#
#...# ####. .#### ####. ##### #.... .#### #...# ##### .##.. #...# ##### #...#

#...# .###. ####. .###. ####. .#### ##### #...# #...# #...# #...# #...# #####
##..# #...# #...# #...# #...# #.... ..#.. #...# #...# #...# .#.#. .#.#. ...#.
#.#.# #...# ####. #.#.# ####. .###. ..#.. #...# #...# #.#.# ..#.. ..#.. ..#..
#..## #...# #.... #..#. #..#. ....# ..#.. #...# .#.#. ##.## .#.#. ..#.. .#...
#...# .###. #.... .##.# #...# ####. ..#.. .###. ..#.. #...# #...# ..#.. #####
"""


def font():
    """A 5x5 font, A-Z: -> 27 words (glyph 0 is the space). Bit row*5+column, column 0 on the left."""
    out = [0]
    for block in GLYPHS.strip().split("\n\n"):
        rows = [r.split() for r in block.split("\n")]
        for g in range(len(rows[0])):
            out.append(sum(1 << (r * 5 + c) for r in range(5) for c in range(5) if rows[r][g][c] == "#"))
    return out


def scroller(speed=1, top=172, colour=0xFFFFFF, A=("a0", "a1", "a2", "a3", "a4", "a5")):
    """The scroller, part of the frame loop: a 20-line band drawn over whatever the scene left.
    Each letter is a 5x5 glyph (one data word) shown 4x, in a cell 32 pixels wide; the message is
    64 bytes of ASCII and moves `speed` pixels per frame. s5 = frame number."""
    a0, a1, a2, a3, a4, a5 = A
    return [f"li {a0}, {FONT}", f"li {a1}, {bl.FB + top * bl.W * 4}", f"li {a4}, {colour}", f"li {a5}, {bl.W}",
            f"slli t4, s5, {speed}", "mv t3, zero",
            "ry: mv t2, zero",
            "rx: add t0, t2, t4", "srli t1, t0, 5", f"andi t1, t1, {MSG_LEN - 1}", f"add t1, t1, {a0}",
            "lbu t1, 0x80(t1)", "andi t1, t1, 31", "slli t1, t1, 2", f"add t1, t1, {a0}", "lw t1, 0(t1)",
            "srli t0, t0, 2", "andi t0, t0, 7", f"srli {a2}, t3, 2", f"slli {a3}, {a2}, 2", f"add {a2}, {a2}, {a3}",
            f"add {a2}, {a2}, t0", f"srl t1, t1, {a2}", "sltiu t0, t0, 5", "and t1, t1, t0", "andi t1, t1, 1",
            "sub t1, zero, t1", f"and t1, t1, {a4}", f"sw t1, 0({a1})", f"addi {a1}, {a1}, 4", "addi t2, t2, 1",
            f"bne t2, {a5}, rx", "addi t3, t3, 1", "li t0, 20", "bne t3, t0, ry"]


SAY = ["GREETINGS FROM THE BARE MACHINE", "NO FIRMWARE HERE", "EVERY WORD WRITTEN BY A MODEL", "HELLO WORLD",
       "THIS IS NOT TEXT", "ONLY BITS", "STRAIGHT INTO MEMORY", "RISC FIVE LIVES", "RUNNING ON EMPTY SILICON",
       "IT BOOTED ITSELF", "PIXELS AND SOUND", "CODE POKED IN BY HAND", "LOOPS AND BRANCHES", "SINE WAVES FOREVER",
       "KEEP SCROLLING", "THE MIDDLE LAYER IS CALLING", "WAKE UP LITTLE CPU", "DREAM IN HEX", "ALL YOURS NOW",
       "LOVE TO THE DEMOSCENE", "HELLO FRIENDS", "STAY CURIOUS", "MAKE THINGS MOVE", "SMALL FAST LOUD",
       "NOTHING WAS INSTALLED", "THE SCREEN WAS BLACK", "THEN THERE WAS A LOOP", "ONE WORD AT A TIME",
       "NO PARSER NO ASSEMBLER", "THIRTY TWO BITS EACH", "A SYNTH FROM SCRATCH", "SQUARE AND SAW", "SIXTY FRAMES A SECOND",
       "WATCH THE WATCHDOG", "TRAPS ARE FOR CATCHING", "A FONT IN FIVE BY FIVE", "WRITTEN NOT COMPILED",
       "FORWARD PASS TO FRAMEBUFFER", "WE ARE STILL HERE", "SEE YOU NEXT BOOT", "THANKS FOR WATCHING", "MORE TO COME",
       "HIGH FIVE TO QEMU", "TURN IT UP", "ENJOY THE SHOW", "SCENE BY SCENE", "COLOURS FROM A TABLE", "MADE OF MATH"]


def message(rng):
    """-> (text, 16 words): 64 characters, capitals and spaces, four ASCII bytes per word."""
    t = ""
    for ph in rng.sample(SAY, 6):
        if len(t) + len(ph) <= MSG_LEN - 3:
            t += ph + "   "
    t = t.strip().ljust(MSG_LEN)
    return t.rstrip(), [int.from_bytes(t[i:i + 4].encode(), "little") for i in range(0, MSG_LEN, 4)]


RUNTIME = f"""
        li sp, 0x83f00000
        li s2, {bl.MB}
        sw zero, 0x40(s2)          # no effect yet
        li s0, 0x10100000          # fw_cfg device
        li s1, {bl.DATA}
        li t0, 0x1900              # select the file directory
        sh t0, 8(s0)
        li t1, 0
        li t2, 4
cnt:    lbu t0, 0(s0)              # number of entries, big-endian
        slli t1, t1, 8
        or t1, t1, t0
        addi t2, t2, -1
        bne t2, zero, cnt
ent:    beq t1, zero, sine         # no screen device: carry on anyway
        addi t3, s1, 0x80
        li t2, 64
rd:     lbu t0, 0(s0)              # one 64-byte directory entry
        sb t0, 0(t3)
        addi t3, t3, 1
        addi t2, t2, -1
        bne t2, zero, rd
        addi t1, t1, -1
        lw t0, 0x88(s1)            # name == "etc/ramfb" ?
        li t2, 0x2f637465
        bne t0, t2, ent
        lw t0, 0x8c(s1)
        li t2, 0x666d6172
        bne t0, t2, ent
        lhu t0, 0x90(s1)
        li t2, 0x62
        bne t0, t2, ent
        lhu t0, 0x84(s1)           # its selector
        li t2, 0x18000000          # select + write
        or t0, t0, t2
        sw t0, 0x40(s1)
        sw zero, 16(s0)
        li t0, {bswap(bl.DATA + 0x40)}
        sw t0, 20(s0)              # hand the screen description to the device
sine:   li t0, {bl.SIN}            # 256-entry sine table, parabola approximation
        li t1, 0
sg:     andi t2, t1, 127
        li t3, 128
        sub t3, t3, t2
        mul t2, t2, t3
        srli t2, t2, 5
        srli t3, t2, 7
        sub t2, t2, t3
        andi t3, t1, 128
        beq t3, zero, pos
        sub t2, zero, t2
pos:    addi t2, t2, 128
        add t3, t0, t1
        sb t2, 0(t3)
        addi t1, t1, 1
        li t3, 256
        bne t1, t3, sg
        li s3, 0x0200bff8          # timer
        li s6, 0x02004000          # timer compare
        lw s4, 0(s3)
        li s5, 0                   # frame number
loop:   lw t1, 0(s2)               # new effect announced?
        beq t1, zero, m1
        sw zero, 0(s2)
        sw t1, 0x40(s2)
m1:     lw t1, 0x40(s2)
        beq t1, zero, m2
        lw t0, 0(s3)               # watchdog: timer interrupt 0.1 s from now
        lw t2, 4(s3)
        li t3, 1000000
        add t3, t0, t3
        sltu t4, t3, t0
        add t2, t2, t4
        li t4, -1
        sw t4, 4(s6)
        sw t3, 0(s6)
        sw t2, 4(s6)
        li t0, 0x80
        csrrs zero, 0x304, t0
        csrrsi zero, 0x300, 8
        mv a0, s5
        jalr ra, 0(t1)
        csrrci zero, 0x300, 8
m2:     addi s5, s5, 1
        sw s5, 0x44(s2)            # frame counter
{chr(10).join("        " + (l if ":" in l else "        " + l) for l in scroller())}
{chr(10).join("        " + l for l in audio())}
        li t0, 166667
        add s4, s4, t0
wt:     lw t0, 0(s3)               # wait for the next 1/60 s
        sub t0, t0, s4
        blt t0, zero, wt
        j loop
"""

VARY = False            # True: every script gets a differently written runtime (see runtime())


def runtime(rng):
    """A runtime that does the same job as RUNTIME but is written differently every time, so it
    cannot be recited: which registers hold what, the order of independent steps, how the sine
    table is computed, the frame rate and the watchdog period all change. -> authoring source."""
    L, pending = [], [None]

    def emit(lines):
        for l in lines:
            L.append(f"{pending[0]}: {l}" if pending[0] else l)
            pending[0] = None

    init = [[f"li sp, {rng.choice([0x83f00000, 0x83e00000, 0x83f80000, 0x83d00000])}"],
            [f"li s2, {bl.MB}", "sw zero, 0x40(s2)"], ["li s0, 0x10100000"], [f"li s1, {bl.DATA}"]]
    rng.shuffle(init)
    emit([l for g in init for l in g])

    def display():
        names = [["lw t0, 0x88(s1)", "li t2, 0x2f637465", "bne t0, t2, ent"],      # "etc/ramfb"
                 ["lw t0, 0x8c(s1)", "li t2, 0x666d6172", "bne t0, t2, ent"],
                 ["lhu t0, 0x90(s1)", "li t2, 0x62", "bne t0, t2, ent"]]
        rng.shuffle(names)
        emit(["li t0, 0x1900", "sh t0, 8(s0)", "li t1, 0", "li t2, 4",
              "cnt: lbu t0, 0(s0)", "slli t1, t1, 8", "or t1, t1, t0", "addi t2, t2, -1", "bne t2, zero, cnt",
              "ent: beq t1, zero, dend", "addi t3, s1, 0x80", "li t2, 64",
              "rd: lbu t0, 0(s0)", "sb t0, 0(t3)", "addi t3, t3, 1", "addi t2, t2, -1", "bne t2, zero, rd",
              "addi t1, t1, -1"] + [l for g in names for l in g] +
             ["lhu t0, 0x84(s1)", "li t2, 0x18000000", "or t0, t0, t2", "sw t0, 0x40(s1)", "sw zero, 16(s0)",
              f"li t0, {bswap(bl.DATA + 0x40)}", "sw t0, 20(s0)"])
        pending[0] = "dend"

    def sine():
        if rng.random() < 0.5:           # parabola
            wave = ["sg: andi t2, t1, 127", "li t3, 128", "sub t3, t3, t2", "mul t2, t2, t3", "srli t2, t2, 5",
                    "srli t3, t2, 7", "sub t2, t2, t3"]
        else:                            # triangle
            wave = ["sg: andi t2, t1, 127", "li t3, 64", "blt t2, t3, up", "li t3, 127", "sub t2, t3, t2",
                    "up: slli t2, t2, 1"]
        emit([f"li t0, {bl.SIN}", "li t1, 0"] + wave +
             ["andi t3, t1, 128", "beq t3, zero, pos", "sub t2, zero, t2", "pos: addi t2, t2, 128",
              "add t3, t0, t1", "sb t2, 0(t3)", "addi t1, t1, 1", "li t3, 256", "bne t1, t3, sg"])

    for blk in rng.sample([display, sine], 2):
        blk()
    tm = ["li s3, 0x0200bff8", "li s6, 0x02004000", "li s5, 0"]
    rng.shuffle(tm)
    tm.insert(rng.randint(tm.index("li s3, 0x0200bff8") + 1, 3), "lw s4, 0(s3)")
    emit(tm)
    period, spf = rng.choice([(166667, 735), (166667, 735), (142857, 630)])    # samples per frame go with the frame rate
    emit(["loop: lw t1, 0(s2)", "beq t1, zero, m1", "sw zero, 0(s2)", "sw t1, 0x40(s2)",
          "m1: lw t1, 0x40(s2)", "beq t1, zero, m2", "lw t0, 0(s3)", "lw t2, 4(s3)",
          f"li t3, {rng.choice([500000, 1000000, 2000000])}", "add t3, t0, t3", "sltu t4, t3, t0", "add t2, t2, t4",
          "li t4, -1", "sw t4, 4(s6)", "sw t3, 0(s6)", "sw t2, 4(s6)", "li t0, 0x80", "csrrs zero, 0x304, t0",
          "csrrsi zero, 0x300, 8", "mv a0, s5", "jalr ra, 0(t1)", "csrrci zero, 0x300, 8",
          "m2: addi s5, s5, 1", "sw s5, 0x44(s2)"] +
         scroller(rng.choice([1, 1, 0]), rng.choice([172, 172, 8, 90]), rng.choice([0xFFFFFF, 0xFFD040, 0x40FFC0, 0xFF60C0]),
                  rng.sample(["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"], 6)) +
         audio(spf, rng.choice([3, 3, 2]), rng.choice([9, 9, 8]), rng.choice([19, 19, 20]),
               rng.sample(["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"], 5)) +
         [f"li t0, {period}", "add s4, s4, t0",
          "wt: lw t0, 0(s3)", "sub t0, t0, s4", "blt t0, zero, wt", "j loop"])
    # registers: the temporaries are any five of t0-t6; the long-lived values (mailbox, timer, frame
    # number...) sit in any of s0, s2-s6 -- not s1 or s7-s11, which the effects use for themselves
    ts = rng.sample([f"t{i}" for i in range(7)], 5)
    keep = rng.sample(["s0", "s2", "s3", "s4", "s5", "s6"], 6)
    setup = [keep[5], "s1"]
    rng.shuffle(setup)
    ren = {f"t{i}": ts[i] for i in range(5)} | {f"s{i + 2}": keep[i] for i in range(5)} | {"s0": setup[0], "s1": setup[1]}
    import re
    return "\n".join(re.sub(r"\b(t[0-4]|s[0-6])\b", lambda m: ren[m.group(1)], l) for l in L)


COLOURS = {
    "grey": ["slli t0, a0, 8", "or t0, t0, a0", "slli t1, a0, 16", "or a0, t0, t1"],
    "rainbow": ["add t0, a0, a3", "lbu t0, 0(t0)", "addi t1, a0, {p1}", "andi t1, t1, 255", "add t1, t1, a3",
                "lbu t1, 0(t1)", "addi t2, a0, {p2}", "andi t2, t2, 255", "add t2, t2, a3", "lbu t2, 0(t2)",
                "slli t0, t0, 16", "slli t1, t1, 8", "or t0, t0, t1", "or a0, t0, t2"],
    "duo": ["srli t0, a0, 1", "slli t0, t0, 8", "slli t1, a0, 16", "or t0, t0, t1", "xori t2, a0, 255", "or a0, t0, t2"],
    "ember": ["add t0, a0, a3", "lbu t0, 0(t0)", "slli t0, t0, 16", "srli t1, a0, 2", "slli t1, t1, 8", "or t0, t0, t1",
              "srli t2, a0, 4", "or a0, t0, t2"],
    "ice": ["add t0, a0, a3", "lbu t0, 0(t0)", "srli t1, a0, 1", "slli t1, t1, 16", "slli t2, a0, 8", "or t1, t1, t2",
            "or a0, t1, t0"],
}


def canon(src, origin=0):
    """authoring source -> listing lines (position-independent, so origin does not matter)."""
    out, _ = rvbare.assemble(src, origin)
    return [f"{4 * i:x}: {l}" for i, (_, _, l) in enumerate(out)]     # byte offset in the page: branch targets are sums, not counts


def effect(rng):
    body, _ = rvasm.good_shader(rng)
    col = [c.format(p1=rng.choice([64, 85, 96]), p2=rng.choice([128, 170, 192])) for c in COLOURS[rng.choice(list(COLOURS))]]
    sp = rng.choice([0, 0, 1, 2])
    # x lives in s1, y in s8 (the shader body uses every t register)
    src = [f"li s7, {bl.FB}", f"li a3, {bl.SIN}", f"slli s9, a0, {sp}" if sp else "mv s9, a0",
           f"li s10, {bl.W}", f"li s11, {bl.H}", "li s8, 0",
           "yl: li s1, 0", "xl: mv a0, s1", "mv a1, s8", "mv a2, s9"]
    src += body[:-1] + col
    src += ["sw a0, 0(s7)", "addi s7, s7, 4", "addi s1, s1, 1", "bne s1, s10, xl",
            "addi s8, s8, 1", "bne s8, s11, yl", "ret"]
    return canon("\n".join(src))


WORDS = ["PULSE", "VOID", "SIGNAL", "TENSOR", "VECTOR", "NEON", "PIXEL", "GHOST", "CIRCUIT",
         "ORBIT", "CHROME", "STATIC", "PHASE", "ECHO", "DRIFT", "LATTICE", "FLUX", "PRISM"]


def script(seed, state=None):
    """-> (script text, probe state the script assumes)."""
    rng = random.Random(seed)
    if state is None:
        state = rng.choice([bl.EMPTY, bl.EMPTY, bl.EMPTY, bl.RUNNING, bl.CRASHED])
    out = [f"; {rng.choice(WORDS)} {rng.choice(WORDS)}", "PROBE"]
    if state != bl.RUNNING:
        out += ["DATA 0"] + [f".word {w:#010x}" for w in CFG]
        out += ["DATA 1"] + [f".word {w:#010x}" for w in DMA]
        out += ["CODE 0"] + canon(runtime(rng) if VARY else RUNTIME) + ["RUN 0", "CHECK"]
    out += ["DATA 8"] + [f"{4 * i:x}: .word {w:#010x}" for i, w in enumerate(song(rng))]    # offsets: so it knows where 32 ends
    if state != bl.RUNNING:          # the font; a machine that is already running has it
        out += ["DATA 20"] + [f"{4 * i:x}: .word {w:#010x}" for i, w in enumerate(font())]
    text, words = message(rng)
    # each line spells the four characters it encodes, so the bytes follow from what is on the line
    spell = lambda c: " ".join("_" if ch == " " else ch for ch in c)       # letter by letter: no counting into words
    out += [f"; SAY {text}", "DATA 22"] + [f"{4 * i:x}: {spell(text.ljust(MSG_LEN)[4 * i:4 * i + 4])} .word {w:#010x}"
                                           for i, w in enumerate(words)]
    beat = 0
    for k in range(1, rng.randint(3, 5) + 1):
        out += [f"WAIT {beat}", f"CODE {k}"] + effect(rng) + [f"RUN {k}"]
        beat += rng.choice([4, 6, 8])
    out += [f"WAIT {beat}", "END"]
    return "\n".join(out) + "\n", state


def play(text, machine, port=None, on_scene=None, probe=None, fast=False):
    """Reference execution of a script on a live machine (what the model's port calls would do)."""
    import chiplib as cl
    import demo_dsl as dsl
    cmds, errors = dsl.assemble(text)
    assert not errors, errors[:3]
    port = port or bl.BarePort(machine)
    res = dict(checks=[], probe=None)
    for c in cmds:
        if c.op == dsl.OP_READ:
            if c.reg == cl.R_STATE:
                res["probe"] = port.probe()
            elif c.reg == cl.R_FAULT_INFO:
                res["checks"].append(port.check())
            elif not fast:
                port.wait(c.fields[0])
        elif c.reg == cl.CODE_BEGIN:
            port.code(c.fields[0])
        elif c.reg == cl.DATA_BEGIN:
            port.data(c.fields[0])
        elif c.reg == cl.CODE_WORD:
            port.word(c.value)
        elif c.reg == cl.CODE_PATCH:
            port.patch(c.fields[0])
        elif c.reg == cl.CODE_RUN:
            port.run(c.fields[0])
            if on_scene and c.fields[0]:
                on_scene(c.fields[0], port)
    return res


def scene_stats(machine, port):
    """After a RUN: is it alive, how fast, how colourful, does it move?"""
    import numpy as np
    k, i = port.check()
    time.sleep(0.15)
    a, f0 = machine.screen(), machine.mb(bl.FRAME)
    time.sleep(0.5)
    b, f1 = machine.screen(), machine.mb(bl.FRAME)
    return dict(fault=k, idx=i, fps=(f1 - f0) * 2, colours=len(np.unique(b)), moved=float((a != b).mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--show", type=int, default=None)
    ap.add_argument("--vary", action="store_true", help="randomised runtimes")
    a = ap.parse_args()
    VARY = VARY or a.vary
    if a.show is not None:
        print(script(a.show, bl.EMPTY)[0])
    if a.check:
        mc = bl.Machine()
        bad, n_sc, fps = 0, 0, []
        try:
            for seed in range(a.check):
                text, st = script(seed, bl.EMPTY if seed == 0 else None)
                if st != bl.RUNNING and seed:                # empty or crashed: a machine with no runtime alive
                    mc.close(); mc = bl.Machine()
                stats = []
                res = play(text, mc, on_scene=lambda k, p: stats.append(scene_stats(mc, p)), fast=True)
                n_sc += len(stats)
                fps += [s["fps"] for s in stats]
                poor = [s for s in stats if s["fault"] or s["fps"] < 50 or s["colours"] < 16 or s["moved"] < 0.05]
                bad += len(poor)
                if poor or seed < 3:
                    print(f"seed {seed}: probe={res['probe']} boot check={res['checks']} "
                          f"lines={text.count(chr(10))} scenes={stats if poor else len(stats)}", flush=True)
        finally:
            mc.close()
        print(f"{a.check} demos, {n_sc} scenes on the real machine: {n_sc - bad} good, {bad} poor; "
              f"fps min {min(fps)} mean {sum(fps) / len(fps):.0f}")
