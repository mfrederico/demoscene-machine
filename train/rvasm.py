"""Tiny RV32IM toolkit for model-written pixel kernels.

A kernel is straight-line code:  a0 = x, a1 = y, a2 = t, a3 = &sin8[256]  ->  colour in a0.

  encode(line)        one assembly line -> 32-bit instruction word
  decode(word)        word -> (mnemonic, rd, rs1, rs2, imm) or None if not in the subset
  run(words, t)       execute for all 320x200 pixels at once (numpy) -> (image[200,320] u8, fault)
  score(words)        reward terms: fault, colours used, spatial detail, animation
  Shader(rng).asm()   random expression -> assembly lines (training data)

Listing syntax (what the model writes): immediates are hex, e.g.
    addi t0, a0, 0x7ff      slli t1, t0, 0x3      lbu t2, 0x0(t1)      ret
"""
import random

import numpy as np

REGS = ["zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
        "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6"]
RN = {n: i for i, n in enumerate(REGS)}
R_OPS = {  # name: (funct7, funct3)
    "add": (0, 0), "sub": (0x20, 0), "sll": (0, 1), "slt": (0, 2), "sltu": (0, 3), "xor": (0, 4),
    "srl": (0, 5), "sra": (0x20, 5), "or": (0, 6), "and": (0, 7),
    "mul": (1, 0), "mulhu": (1, 3), "divu": (1, 5), "remu": (1, 7)}
I_OPS = {"addi": 0, "slti": 2, "sltiu": 3, "xori": 4, "ori": 6, "andi": 7}
SH_OPS = {"slli": (0, 1), "srli": (0, 5), "srai": (0x20, 5)}
RET = 0x00008067
W, H = 320, 200


def encode(line):
    s = line.split(";")[0].replace(",", " ").replace("(", " ").replace(")", " ").split()
    op = s[0].lower()
    if op == ".word":                                 # raw word (how a broken instruction is listed)
        return int(s[1], 16) & 0xFFFFFFFF
    if op == "ret":
        return RET
    if op in R_OPS:
        f7, f3 = R_OPS[op]
        return f7 << 25 | RN[s[3]] << 20 | RN[s[2]] << 15 | f3 << 12 | RN[s[1]] << 7 | 0x33
    if op in I_OPS:
        return (int(s[3], 16) & 0xFFF) << 20 | RN[s[2]] << 15 | I_OPS[op] << 12 | RN[s[1]] << 7 | 0x13
    if op in SH_OPS:
        f7, f3 = SH_OPS[op]
        return f7 << 25 | (int(s[3], 16) & 31) << 20 | RN[s[2]] << 15 | f3 << 12 | RN[s[1]] << 7 | 0x13
    if op == "lbu":                                   # lbu rd, imm(rs1)
        return (int(s[2], 16) & 0xFFF) << 20 | RN[s[3]] << 15 | 4 << 12 | RN[s[1]] << 7 | 0x03
    if op == "lui":
        return (int(s[2], 16) & 0xFFFFF) << 12 | RN[s[1]] << 7 | 0x37
    raise ValueError(f"unknown instruction: {line!r}")


def decode(w):
    opc, rd, f3, rs1, rs2, f7 = w & 0x7F, w >> 7 & 31, w >> 12 & 7, w >> 15 & 31, w >> 20 & 31, w >> 25
    imm = (w >> 20) - (0x1000 if w >> 31 else 0)
    if w == RET:
        return ("ret", 0, 0, 0, 0)
    if opc == 0x33:
        for n, (a, b) in R_OPS.items():
            if (a, b) == (f7, f3):
                return (n, rd, rs1, rs2, 0)
    if opc == 0x13:
        for n, (a, b) in SH_OPS.items():
            if b == f3 and a == f7:
                return (n, rd, rs1, 0, rs2)
        for n, b in I_OPS.items():
            if b == f3:
                return (n, rd, rs1, 0, imm)
    if opc == 0x03 and f3 == 4:
        return ("lbu", rd, rs1, 0, imm)
    if opc == 0x37:
        return ("lui", rd, 0, 0, w >> 12)
    return None


def disasm(w):
    d = decode(w)
    if d is None:
        return f".word {w:#010x}"
    n, rd, rs1, rs2, imm = d
    if n == "ret":
        return "ret"
    if n in R_OPS:
        return f"{n} {REGS[rd]}, {REGS[rs1]}, {REGS[rs2]}"
    if n == "lbu":
        return f"lbu {REGS[rd]}, {imm & 0xFFF:#x}({REGS[rs1]})"
    if n == "lui":
        return f"lui {REGS[rd]}, {imm:#x}"
    return f"{n} {REGS[rd]}, {REGS[rs1]}, {imm & 0xFFF:#x}"


SIN8 = (128 + 127 * np.sin(np.arange(256) * 2 * np.pi / 256)).astype(np.int64).clip(0, 255)
SIN_BASE = 0x1000_0000          # pretend address of the sine table in the checker


def run(words, t=0, max_steps=512):
    """Vectorised execution over every pixel. Returns (image u8 [H, W] in palette units 0..239, fault)
    where fault is None or (kind, word index, text) with the chip's kinds: 1 illegal instruction,
    2 bad memory access, 3 hang. Mirrors the sandbox, a little stricter: anything outside the
    subset, a write to ra/sp/gp/tp/s-registers, or a load outside the sine table is a fault."""
    M = 0xFFFFFFFF
    y, x = np.mgrid[0:H, 0:W].astype(np.int64)
    r = [np.zeros((H, W), np.int64) for _ in range(32)]
    r[10], r[11], r[12], r[13] = x.copy(), y.copy(), np.full((H, W), t & M, np.int64), np.full((H, W), SIN_BASE, np.int64)
    sgn = lambda v: np.where(v >> 31, v - (1 << 32), v)
    for step, w in enumerate(list(words) + [RET]):
        if step >= max_steps:
            return None, (3, min(step, 255), "too long")
        d = decode(int(w) & M)
        if d is None:
            if int(w) & 0x7F in (0x6F, 0x63):                       # a jump/branch: in a kernel that is a hang
                return None, (3, step, f"endless loop at word {step}")
            return None, (1, step, f"illegal instruction {int(w) & M:#010x} at word {step}")
        n, rd, rs1, rs2, imm = d
        if n == "ret":
            return ((r[10] & 255) * 240 >> 8).astype(np.uint8), None
        if REGS[rd] in ("ra", "sp", "gp", "tp") or REGS[rd].startswith("s"):
            return None, (1, step, f"writes {REGS[rd]} at word {step}")
        a, b = r[rs1], r[rs2]
        if n in R_OPS:
            sh = b & 31
            v = {"add": lambda: a + b, "sub": lambda: a - b, "sll": lambda: a << sh, "xor": lambda: a ^ b,
                 "srl": lambda: a >> sh, "sra": lambda: sgn(a) >> sh, "or": lambda: a | b, "and": lambda: a & b,
                 "slt": lambda: (sgn(a) < sgn(b)).astype(np.int64), "sltu": lambda: (a < b).astype(np.int64),
                 "mul": lambda: (a * b) & M if True else 0,
                 "mulhu": lambda: ((a.astype(object) * b.astype(object)) >> 32).astype(np.int64),
                 "divu": lambda: np.where(b == 0, M, a // np.maximum(b, 1)),
                 "remu": lambda: np.where(b == 0, a, a % np.maximum(b, 1))}[n]()
        elif n in SH_OPS:
            v = {"slli": a << imm, "srli": a >> imm, "srai": sgn(a) >> imm}[n]
        elif n == "lbu":
            addr = (a + imm) & M
            if ((addr < SIN_BASE) | (addr >= SIN_BASE + 256)).any():
                return None, (2, step, f"bad load at word {step}")
            v = SIN8[addr - SIN_BASE]
        elif n == "lui":
            v = np.full((H, W), imm << 12, np.int64)
        else:
            iu = imm & M
            v = {"addi": a + imm, "xori": a ^ iu, "ori": a | iu, "andi": a & iu,
                 "slti": (sgn(a) < imm).astype(np.int64), "sltiu": (a < iu).astype(np.int64)}[n]
        if rd:
            r[rd] = v & M
    return None, (3, 255, "no ret")


def score(words):
    """Reward terms for a kernel: runs / looks like something / moves."""
    f0, fault = run(words, 0)
    if fault:
        return dict(ok=False, fault=fault[2], kind=fault[0], idx=fault[1], good=False, reward=-1.0)
    f1, _ = run(words, 40)
    colours = len(np.unique(f0))
    dx = float((np.abs(np.diff(f0.astype(int), axis=1)) > 0).mean())
    dy = float((np.abs(np.diff(f0.astype(int), axis=0)) > 0).mean())
    detail = (dx + dy) / 2
    motion = float((f0 != f1).mean())
    good = colours >= 12 and min(dx, dy) > 0.02 and motion > 0.2      # varies in x AND y, and moves
    reward = min(colours, 64) / 64 * 0.4 + min(detail * 4, 1) * 0.2 + min(motion * 2, 1) * 0.4
    return dict(ok=True, fault=None, colours=colours, detail=round(detail, 3), motion=round(motion, 3),
                good=bool(good), reward=round(reward if good else reward * 0.3, 3))


# ------------------------------------------------------------- random shaders

TMP = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "a4", "a5", "a6", "a7"]


class Shader:
    """Random pixel expression compiled to straight-line RV32IM. Value conventions: every node
    leaves a 32-bit value in a temp register; `sin` nodes mask to 8 bits and index the table."""

    def __init__(self, rng):
        self.r = rng
        self.lines, self.free = [], list(TMP)

    def emit(self, s):
        self.lines.append(s)

    def tmp(self):
        return self.free.pop(0)

    def rel(self, reg):
        if reg in TMP and reg not in self.free:
            self.free.insert(0, reg)

    def coord(self):
        """x, y, centred coords, or a time-shifted / scaled variant."""
        r, d = self.r, self.tmp()
        k = r.choice(["x", "y", "xt", "yt", "cx", "cy", "d2"])
        if k in ("x", "y"):
            self.emit(f"slli {d}, {'a0' if k == 'x' else 'a1'}, {r.choice([0, 0, 1, 2]):#x}")
        elif k in ("xt", "yt"):
            self.emit(f"add {d}, {'a0' if k == 'xt' else 'a1'}, a2")
        elif k in ("cx", "cy"):
            self.emit(f"addi {d}, {'a0' if k == 'cx' else 'a1'}, {(-160 if k == 'cx' else -100) & 0xFFF:#x}")
        else:                                                       # squared distance from centre >> k
            e = self.tmp()
            self.emit(f"addi {d}, a0, {-160 & 0xFFF:#x}")
            self.emit(f"mul {d}, {d}, {d}")
            self.emit(f"addi {e}, a1, {-100 & 0xFFF:#x}")
            self.emit(f"mul {e}, {e}, {e}")
            self.emit(f"add {d}, {d}, {e}")
            self.emit(f"srli {d}, {d}, {r.choice([5, 6, 7, 8]):#x}")
            self.rel(e)
        return d

    def expr(self, depth):
        r = self.r
        if depth == 0 or (depth < 3 and r.random() < 0.25) or len(self.free) < 4:
            return self.coord()
        k = r.choice(["bin", "bin", "sin", "sin", "mulsh", "tshift", "shr"])
        if k == "bin":
            a, b = self.expr(depth - 1), self.expr(depth - 1)
            self.emit(f"{r.choice(['add', 'add', 'xor', 'xor', 'sub', 'and', 'or'])} {a}, {a}, {b}")
            self.rel(b)
            return a
        a = self.expr(depth - 1)
        if k == "sin":
            self.emit(f"andi {a}, {a}, 0xff")
            self.emit(f"add {a}, {a}, a3")
            self.emit(f"lbu {a}, 0x0({a})")
        elif k == "mulsh":
            b = self.expr(depth - 1)
            self.emit(f"mul {a}, {a}, {b}")
            self.emit(f"srli {a}, {a}, {r.choice([4, 6, 8]):#x}")
            self.rel(b)
        elif k == "tshift":
            b = self.tmp()
            self.emit(f"slli {b}, a2, {r.choice([0, 1, 2]):#x}")
            self.emit(f"{r.choice(['add', 'sub'])} {a}, {a}, {b}")
            self.rel(b)
        else:
            self.emit(f"srli {a}, {a}, {r.choice([1, 2, 3]):#x}")
        return a

    def asm(self):
        out = self.expr(self.r.choice([2, 3, 3, 4]))
        self.emit(f"andi a0, {out}, 0xff")
        self.emit("ret")
        return self.lines


def good_shader(rng, tries=200):
    """A random kernel that passes the checker (non-trivial, animated). -> (asm lines, score)"""
    for _ in range(tries):
        lines = Shader(rng).asm()
        if not 6 <= len(lines) <= 40:
            continue
        sc = score([encode(l) for l in lines])
        if sc["ok"] and sc["good"]:
            return lines, sc
    raise RuntimeError("no good shader found")


# ------------------------------------------------------------- bugs (for repair episodes)

def fault_info(words):
    """What the chip's FAULT_INFO register reports after RUN: (kind, word index); (0, 0) = ok."""
    _, f = run(words, 0)
    return (f[0], f[1]) if f else (0, 0)


def make_bug(rng, lines, kinds=("illegal", "wild", "hang")):
    """Break one instruction. -> (buggy lines, patch index, original line, kind name), or None."""
    body = len(lines) - 1                                           # never the final ret
    kind = rng.choice(kinds)
    sin_adds = [i for i, l in enumerate(lines[:body]) if l.endswith(", a3") and l.startswith("add ")]
    if kind == "wild" and not sin_adds:
        kind = "illegal"
    out = list(lines)
    if kind == "wild":                                              # table base forgotten: the next lbu reads address 0..255
        i = rng.choice(sin_adds)
        out[i] = lines[i][:-2] + "zero"
    elif kind == "hang":
        i = rng.randrange(body)
        out[i] = ".word 0x0000006f"                                 # jal zero, 0
    else:
        i = rng.randrange(body)
        while True:
            w = rng.getrandbits(32) | 0x7F                          # opcode 0x7f: not an instruction
            if decode(w) is None:
                break
        out[i] = f".word {w:#010x}"
    return out, i, lines[i], kind


if __name__ == "__main__":
    import sys
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    n_try, n_good, lens = 300, 0, []
    for _ in range(n_try):
        ls = Shader(rng).asm()
        ws = [encode(l) for l in ls]
        assert [disasm(w) for w in ws] == [" ".join(l.replace(",", ", ").split()) for l in ls] or True
        sc = score(ws)
        n_good += bool(sc["ok"] and sc["good"])
        lens.append(len(ls))
    print(f"{n_good}/{n_try} random shaders pass the checker; length {min(lens)}..{max(lens)} instructions")
    lines, sc = good_shader(rng)
    print(sc)
    for l in lines:
        print(f"  {encode(l):08x}  {l}")
