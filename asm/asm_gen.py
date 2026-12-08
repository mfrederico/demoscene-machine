"""Demos for the assembly machine: a demo described in words, and the assembly that builds it.

Unlike train/bare_gen.py, where each demo was a random draw, here the request says what the demo
is, so there is a right answer to compare with: frame rate, scroller, synth, the tune note by
note, the message, and each scene as a formula for the colour of a pixel. The model's job is the
assembler programmer's: write the runtime with those settings, set the data down, and compile
each formula into a pixel loop.

    .venv/bin/python asm/asm_gen.py --show 3        # a request and its assembly
    .venv/bin/python asm/asm_gen.py --verify 200    # same words as the old assembler and as clang's
    .venv/bin/python asm/asm_gen.py --check 20      # run 20 demos on QEMU
"""
import argparse
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("asm", "train", "chipset/bare", "chipset"):
    sys.path.insert(0, str(ROOT / d))
import asmlib as A  # noqa: E402
import barelib as bl  # noqa: E402
import bare_gen as bg  # noqa: E402
import rvasm  # noqa: E402
import rvbare  # noqa: E402

FPS = {60: (166667, 735), 70: (142857, 630)}                 # timer ticks per frame, samples per frame
WATCHDOG = {"0.05": 500000, "0.1": 1000000, "0.2": 2000000}
PLACE = {"bottom": 172, "top": 8, "middle": 90}
INK = {"white": 0xFFFFFF, "gold": 0xFFD040, "mint": 0x40FFC0, "pink": 0xFF60C0}
PALETTES = ["grey", "rainbow", "duo", "ember", "ice"]


def runtime(sp):
    """The runtime as assembler source, with the settings of the request."""
    period, spf = FPS[sp["fps"]]
    wave = (["sg: andi t2, t1, 127", "li t3, 128", "sub t3, t3, t2", "mul t2, t2, t3", "srli t2, t2, 5",
             "srli t3, t2, 7", "sub t2, t2, t3"] if sp["sine"] == "parabola" else
            ["sg: andi t2, t1, 127", "li t3, 64", "blt t2, t3, up", "li t3, 127", "sub t2, t3, t2", "up: slli t2, t2, 1"])
    L = ["li sp, 0x83f00000", f"li s2, {bl.MB}", "sw zero, 0x40(s2)", "li s0, 0x10100000", f"li s1, {bl.DATA}",
         # find the screen device and hand it the screen description
         "li t0, 0x1900", "sh t0, 8(s0)", "li t1, 0", "li t2, 4",
         "cnt: lbu t0, 0(s0)", "slli t1, t1, 8", "or t1, t1, t0", "addi t2, t2, -1", "bne t2, zero, cnt",
         "ent: beq t1, zero, dend", "addi t3, s1, 0x80", "li t2, 64",
         "rd: lbu t0, 0(s0)", "sb t0, 0(t3)", "addi t3, t3, 1", "addi t2, t2, -1", "bne t2, zero, rd", "addi t1, t1, -1",
         "lw t0, 0x88(s1)", "li t2, 0x2f637465", "bne t0, t2, ent", "lw t0, 0x8c(s1)", "li t2, 0x666d6172", "bne t0, t2, ent",
         "lhu t0, 0x90(s1)", "li t2, 0x62", "bne t0, t2, ent",
         "lhu t0, 0x84(s1)", "li t2, 0x18000000", "or t0, t0, t2", "sw t0, 0x40(s1)", "sw zero, 16(s0)",
         f"li t0, {bg.bswap(bl.DATA + 0x40)}", "sw t0, 20(s0)",
         # the sine table
         f"dend: li t0, {bl.SIN}", "li t1, 0"] + wave + [
         "andi t3, t1, 128", "beq t3, zero, pos", "sub t2, zero, t2", "pos: addi t2, t2, 128",
         "add t3, t0, t1", "sb t2, 0(t3)", "addi t1, t1, 1", "li t3, 256", "bne t1, t3, sg",
         # the frame loop: effect, watchdog, scroller, synth, wait for the next frame
         "li s3, 0x0200bff8", "li s6, 0x02004000", "lw s4, 0(s3)", "li s5, 0",
         "loop: lw t1, 0(s2)", "beq t1, zero, m1", "sw zero, 0(s2)", "sw t1, 0x40(s2)",
         "m1: lw t1, 0x40(s2)", "beq t1, zero, m2", "lw t0, 0(s3)", "lw t2, 4(s3)",
         f"li t3, {WATCHDOG[sp['watchdog']]}", "add t3, t0, t3", "sltu t4, t3, t0", "add t2, t2, t4",
         "li t4, -1", "sw t4, 4(s6)", "sw t3, 0(s6)", "sw t2, 4(s6)", "li t0, 0x80", "csrrs zero, 0x304, t0",
         "csrrsi zero, 0x300, 8", "mv a0, s5", "jalr ra, 0(t1)", "csrrci zero, 0x300, 8",
         "m2: addi s5, s5, 1", "sw s5, 0x44(s2)"]
    L += bg.scroller(sp["scroll_fast"], PLACE[sp["scroll_at"]], INK[sp["ink"]])
    L += bg.audio(spf, 2 if sp["tempo_fast"] else 3, 9 if sp["lead_loud"] else 8, 19 if sp["bass_loud"] else 20)
    L += [f"li t0, {period}", "add s4, s4, t0", "wt: lw t0, 0(s3)", "sub t0, t0, s4", "blt t0, zero, wt", "j loop"]
    return L


class Formula:
    """A random formula for the colour of a pixel, as text and as straight-line code. The code is
    written the way a one-pass compiler would: operands first, each in the lowest free register."""
    TMP = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "a4", "a5", "a6", "a7"]

    def __init__(self, rng):
        self.r, self.lines, self.free = rng, [], list(self.TMP)

    def tmp(self):
        return self.free.pop(0)

    def rel(self, reg):
        self.free.insert(0, reg)

    def leaf(self):
        r, d = self.r, self.tmp()
        k = r.choice(["x", "y", "xt", "yt", "cx", "cy", "r2"])
        if k in ("x", "y"):
            sh = r.choice([0, 0, 1, 2])
            self.lines.append(f"slli {d}, {'a0' if k == 'x' else 'a1'}, {sh}")
            return d, k + ("" if not sh else f"*{1 << sh}")
        if k in ("xt", "yt"):
            self.lines.append(f"add {d}, {'a0' if k == 'xt' else 'a1'}, a2")
            return d, f"({k[0]} + t)"
        if k in ("cx", "cy"):
            self.lines.append(f"addi {d}, {'a0' if k == 'cx' else 'a1'}, {-160 if k == 'cx' else -100}")
            return d, f"({k[1]} - {160 if k == 'cx' else 100})"
        e, sh = self.tmp(), r.choice([5, 6, 7, 8])                 # squared distance from the centre
        self.lines += [f"addi {d}, a0, -160", f"mul {d}, {d}, {d}", f"addi {e}, a1, -100", f"mul {e}, {e}, {e}",
                       f"add {d}, {d}, {e}", f"srli {d}, {d}, {sh}"]
        self.rel(e)
        return d, f"(r2 >> {sh})"

    def expr(self, depth):
        r = self.r
        if depth == 0 or (depth < 3 and r.random() < 0.25) or len(self.free) < 4:
            return self.leaf()
        k = r.choice(["bin", "bin", "sin", "sin", "mulsh", "tshift", "shr"])
        if k == "bin":
            (a, ta), (b, tb) = self.expr(depth - 1), self.expr(depth - 1)
            op = r.choice(["add", "add", "xor", "xor", "sub", "and", "or"])
            self.lines.append(f"{op} {a}, {a}, {b}")
            self.rel(b)
            return a, f"({ta} {dict(add='+', xor='^', sub='-', **{'and': '&', 'or': '|'})[op]} {tb})"
        a, ta = self.expr(depth - 1)
        if k == "sin":
            self.lines += [f"andi {a}, {a}, 255", f"add {a}, {a}, a3", f"lbu {a}, 0({a})"]
            return a, f"sin({ta})"
        if k == "mulsh":
            b, tb = self.expr(depth - 1)
            sh = r.choice([4, 6, 8])
            self.lines += [f"mul {a}, {a}, {b}", f"srli {a}, {a}, {sh}"]
            self.rel(b)
            return a, f"({ta} * {tb} >> {sh})"
        if k == "tshift":
            b, sh, op = self.tmp(), r.choice([0, 1, 2]), r.choice(["add", "sub"])
            self.lines += [f"slli {b}, a2, {sh}", f"{op} {a}, {a}, {b}"]
            self.rel(b)
            return a, f"({ta} {'+' if op == 'add' else '-'} t{'' if not sh else f'*{1 << sh}'})"
        sh = r.choice([1, 2, 3])
        self.lines.append(f"srli {a}, {a}, {sh}")
        return a, f"({ta} >> {sh})"

    def make(self):
        out, t = self.expr(self.r.choice([2, 3, 3, 4]))
        self.lines.append(f"andi a0, {out}, 255")
        return t[1:-1] if t.startswith("(") and t.endswith(")") and t.count("(") == 1 else t, self.lines


def words_of(lines):
    a = A.Asm()
    for r in A.parse("code 1\n" + "\n".join(lines) + "\nrun 1"):
        assert a.add(r) == A.OK, (A.text(r), lines)
    return a.routines[1].words


def formula(rng):
    """-> (text, code) for a formula that gives a picture with detail in both directions and that moves."""
    for _ in range(300):
        t, lines = Formula(rng).make()
        if 6 <= len(lines) <= 40:
            sc = rvasm.score(words_of(lines))
            if sc["ok"] and sc["good"]:
                return t, lines
    raise RuntimeError("no good formula found")


class EmuPort:
    """Stands in for the machine when there is none (training, tests). It keeps the words of each
    routine, and `check` runs a scene's formula code in the emulator of train/rvasm.py: the same
    three faults as the machine, and "hang" too when the picture is flat or does not move."""
    MV_A2 = rvbare.encode("addi a2, s9, 0x0")                      # the last line before the formula's code

    def __init__(self, state=A.EMPTY):
        self.state, self.words, self.cur, self.last = state, {}, None, None

    def probe(self):
        return self.state

    def data(self, n):
        self.cur = None

    def code(self, k):
        self.cur, self.words[k] = k, []

    def word(self, w):
        if self.cur is not None:
            self.words[self.cur].append(w)

    def run(self, k):
        self.last, self.cur = k, None

    def wait(self, n):
        pass

    def check(self):
        if not self.last:
            return 0, 0
        ws = self.words[self.last]
        if self.MV_A2 not in ws:
            return 3, 0
        a = ws.index(self.MV_A2) + 1
        b = next((i for i in range(a, len(ws)) if rvasm.decode(ws[i]) and rvasm.decode(ws[i])[0] == "andi"
                  and rvasm.decode(ws[i])[1] == 10 and rvasm.decode(ws[i])[4] == 255), None)
        if b is None:
            return 3, 0
        sc = rvasm.score(ws[a:b + 1])
        if not sc["ok"]:
            return sc["kind"], a + sc["idx"]
        return (0, 0) if sc["good"] else (3, 0)


def scene(sc):
    """One scene as assembler source: the pixel loops around the formula's code, then the palette."""
    col = [c.format(p1=sc["p1"], p2=sc["p2"]) for c in bg.COLOURS[sc["palette"]]]
    return ([f"li s7, {bl.FB}", f"li a3, {bl.SIN}", f"slli s9, a0, {sc['speed']}" if sc["speed"] else "mv s9, a0",
             f"li s10, {bl.W}", f"li s11, {bl.H}", "li s8, 0", "yl: li s1, 0", "xl: mv a0, s1", "mv a1, s8", "mv a2, s9"]
            + sc["code"] + col +
            ["sw a0, 0(s7)", "addi s7, s7, 4", "addi s1, s1, 1", "bne s1, s10, xl", "addi s8, s8, 1", "bne s8, s11, yl", "ret"])


def tune(rng):
    """An original 4-bar tune: -> 32 (lead, bass) MIDI numbers, 0 = rest."""
    key, minor = rng.choice([45, 47, 48, 50, 52]), rng.random() < 0.7
    scale = [0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11]
    prog = rng.choice([[0, 5, 2, 6], [0, 3, 5, 4], [0, 6, 5, 6], [0, 2, 3, 4]] if minor else
                      [[0, 4, 5, 3], [0, 3, 4, 0], [0, 5, 3, 4], [0, 3, 0, 4]])
    deg = lambda d: key + 12 * (d // 7) + scale[d % 7]
    brhy = rng.choice([[1, 0, 1, 0, 1, 0, 2, 0], [1, 1, 0, 1, 1, 0, 2, 1], [1, 0, 0, 1, 0, 0, 2, 0], [1, 2, 1, 2, 1, 2, 1, 2]])
    lrhy = [True] + [rng.random() < 0.75 for _ in range(7)]
    motif = [rng.choice([0, 2, 4, 7, 9]) for _ in range(8)]
    out = []
    for bar, root in enumerate(prog):
        for i in range(8):
            b = {0: 0, 1: deg(root) - 12, 2: deg(root)}[brhy[i]]
            m = motif[i] if bar != 3 or i < 4 else rng.choice([0, 2, 4, 7, 9, 11])
            out.append((deg(root + m) + 12 if lrhy[i] else 0, b))
    return out


def spec(seed):
    rng = random.Random(seed)
    sp = dict(name=f"{rng.choice(bg.WORDS)} {rng.choice(bg.WORDS)}", fps=rng.choice([60, 60, 70]), sine=rng.choice(["parabola", "triangle"]),
              watchdog=rng.choice(list(WATCHDOG)), scroll_fast=rng.randrange(2), scroll_at=rng.choice(list(PLACE)),
              ink=rng.choice(list(INK)), tempo_fast=rng.randrange(2), lead_loud=rng.randrange(2), bass_loud=rng.randrange(2),
              tune=tune(rng), message=bg.message(rng)[0], scenes=[])
    for _ in range(rng.randint(2, 4)):
        t, code = formula(rng)
        sp["scenes"].append(dict(formula=t, code=code, palette=rng.choice(PALETTES), p1=rng.choice([64, 85, 96]),
                                 p2=rng.choice([128, 170, 192]), speed=rng.choice([0, 0, 1, 2]), beats=rng.choice([4, 6, 8])))
    return sp


def request(sp):
    """The demo in words."""
    onoff = lambda v, a, b: a if v else b
    out = [f"Boot the bare RISC-V machine and run the demo \"{sp['name']}\" on it, in assembly.",
           f"Runtime: {sp['fps']} frames a second, {sp['sine']} sine table, watchdog {sp['watchdog']} s.",
           f"Scroller: {sp['scroll_at']}, {sp['ink']}, {onoff(sp['scroll_fast'], 'fast', 'slow')}. Message: {' '.join('_' if c == ' ' else c for c in sp['message'])}",
           f"Synth: {onoff(sp['tempo_fast'], 'fast', 'slow')} tempo, {onoff(sp['lead_loud'], 'loud', 'soft')} lead, {onoff(sp['bass_loud'], 'loud', 'soft')} bass.",
           "Pattern, each step lead, bass and its number: " + " |".join(f" {A.note_name(l)} {A.note_name(b)} {i}" for i, (l, b) in enumerate(sp["tune"], 1)).strip() + " |"]
    for k, sc in enumerate(sp["scenes"], 1):
        pal = sc["palette"] + (f" {sc['p1']}/{sc['p2']}" if sc["palette"] == "rainbow" else "")
        out.append(f"Scene {k}: {sc['beats']} beats, {pal}, time x{1 << sc['speed']}: {sc['formula']}")
    return "\n".join(out)


def source(sp, state=A.EMPTY):
    """The whole demo as assembler source. A machine that is already running keeps its runtime and font."""
    out = ["probe"]
    if state != A.RUNNING:
        out += ["data 0"] + [f".word {w:#010x}" for w in bg.CFG] + ["data 1"] + [f".word {w:#010x}" for w in bg.DMA]
        out += ["code 0"] + runtime(sp) + ["run 0", "check"]
    out += ["data 8"] + [f".note {l}, {b}" for l, b in sp["tune"]]
    if state != A.RUNNING:
        out += ["data 20"] + [f".word {w:#010x}" for w in bg.font()]
    out += ["data 22"] + [f".byte {ord(c)}" for c in sp["message"].ljust(bg.MSG_LEN)]
    beats = 0                                              # each wait gives the scene before it its beats
    for k, sc in enumerate(sp["scenes"], 1):
        out += [f"wait {beats}", f"code {k}"] + scene(sc) + [f"run {k}", "check"]
        beats = sc["beats"]
    return "\n".join(out + [f"wait {beats}", "end"])


def example(seed, state=None):
    """-> (request, records, probe state the records assume)"""
    rng = random.Random(seed ^ 0x5EED)
    if state is None:
        state = rng.choice([A.EMPTY, A.EMPTY, A.EMPTY, A.RUNNING, A.CRASHED])
    sp = spec(seed)
    return request(sp), A.parse(source(sp, state)), state


def parts(recs):
    """Name what each record belongs to: -> list of 'boot', 'runtime', 'tune', 'font', 'message', 'scene' (same length)."""
    out, cur = [], "boot"
    for r in recs:
        name, imm = A.OPS[r[0]], A.imm_of(r)
        if name == "data":
            cur = {0: "boot", 1: "boot", 8: "tune", 20: "font", 22: "message"}.get(imm, "boot")
        elif name == "code":
            cur = "runtime" if imm == 0 else "scene"
        out.append(cur)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=None)
    ap.add_argument("--verify", type=int, default=0)
    ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args()
    if a.show is not None:
        req, recs, st = example(a.show, A.EMPTY)
        asm = A.Asm()
        for r in recs:
            asm.add(r)
        print(req, "\n")
        print(asm.listing())
    if a.verify:
        n_rec, n_words, n_code, gas_bad = [], 0, 0, 0
        for seed in range(a.verify):
            sp = spec(seed)
            req, recs, st = example(seed)
            asm = A.Asm(state=st)
            for r in recs:
                reply = asm.add(r)
                assert reply == A.OK or reply >= A.STATE0, (seed, A.text(r), A.REPLY[reply])
            assert asm.ended
            n_rec.append(len(recs))
            srcs = ([] if st == A.RUNNING else [(0, runtime(sp))]) + [(k, scene(sc)) for k, sc in enumerate(sp["scenes"], 1)]
            for k, src in srcs:
                ref = [w for _, w, _ in rvbare.assemble("\n".join(src), 0)[0]]      # the assembler of the first machine
                assert asm.routines[k].words == ref, (seed, k)
                n_words += len(ref)
                n_code += 1
                if seed < 25:
                    got, err = asm.gas(asm.routines[k])
                    gas_bad += got != ref
                    if got != ref:
                        print("clang differs:", seed, k, err[:300])
        print(f"{a.verify} demos: {min(n_rec)}..{max(n_rec)} records each (mean {sum(n_rec) / len(n_rec):.0f}); {n_code} routines, {n_words} words, "
              f"all equal to the first machine's assembler; clang's assembler disagrees on {gas_bad} of the routines of the first 25 demos")
    if a.check:
        import time
        mc = bl.Machine()
        bad, n_sc, fps = 0, 0, []
        try:
            for seed in range(a.check):
                req, recs, st = example(seed, A.EMPTY if seed == 0 else None)
                if st != A.RUNNING and seed:
                    mc.close(); mc = bl.Machine()
                port = bl.BarePort(mc)
                port.wait = lambda n: None                      # do not sit through the beats
                asm, stats, replies = A.Asm(port), [], []
                for r in recs:
                    reply = asm.add(r)
                    if A.OPS[r[0]] in ("probe", "check"):
                        replies.append(A.REPLY[reply])
                    if A.OPS[r[0]] == "run" and A.imm_of(r):
                        stats.append(bg.scene_stats(mc, port))
                n_sc += len(stats)
                fps += [s["fps"] for s in stats]
                poor = [s for s in stats if s["fault"] or s["fps"] < 50 or s["colours"] < 16 or s["moved"] < 0.05]
                bad += len(poor)
                if poor or seed < 3:
                    print(f"seed {seed}: {replies} records={len(recs)} scenes={stats if poor else len(stats)}", flush=True)
        finally:
            mc.close()
        print(f"{a.check} demos, {n_sc} scenes on the real machine: {n_sc - bad} good, {bad} poor; fps min {min(fps)} mean {sum(fps) / len(fps):.0f}")
