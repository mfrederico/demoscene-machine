"""RV32IM + Zicsr for whole programs (loops, branches, calls, loads/stores, CSRs).

Listing syntax (what the model writes) — one real instruction per line, numbers in hex,
branch/jump targets as signed byte offsets from the instruction itself:
    lw t1, 0x18(t0)     sw t1, 0x0(t2)      bne t0, t1, -0xc     jal ra, 0x40
    jalr ra, 0x0(t1)    csrrw zero, 0x305, t0    lui t0, 0x83000    .word 0x2f637465

  encode(line)            -> 32-bit word            (superset of rvasm.encode)
  assemble(src, origin)   -> [(address, word, line)]   my authoring format: labels, li/j/mv/call/la
"""
import re

from rvasm import RN, encode as _enc0

LOAD = {"lb": 0, "lh": 1, "lw": 2, "lbu": 4, "lhu": 5}
STORE = {"sb": 0, "sh": 1, "sw": 2}
BR = {"beq": 0, "bne": 1, "blt": 4, "bge": 5, "bltu": 6, "bgeu": 7}
CSR = {"csrrw": 1, "csrrs": 2, "csrrc": 3, "csrrwi": 5, "csrrsi": 6, "csrrci": 7}
MRET = 0x30200073


def _n(x):
    return int(x, 16)


def encode(line):
    s = line.split(";")[0].replace(",", " ").replace("(", " ").replace(")", " ").split()
    op = s[0].lower()
    if op == "mret":
        return MRET
    if op in LOAD:
        return (_n(s[2]) & 0xFFF) << 20 | RN[s[3]] << 15 | LOAD[op] << 12 | RN[s[1]] << 7 | 0x03
    if op in STORE:
        i = _n(s[2]) & 0xFFF
        return (i >> 5) << 25 | RN[s[1]] << 20 | RN[s[3]] << 15 | STORE[op] << 12 | (i & 31) << 7 | 0x23
    if op in BR:
        i = _n(s[3]) & 0x1FFF
        return (i >> 12) << 31 | (i >> 5 & 63) << 25 | RN[s[2]] << 20 | RN[s[1]] << 15 | BR[op] << 12 \
            | (i >> 1 & 15) << 8 | (i >> 11 & 1) << 7 | 0x63
    if op == "jal":
        i = _n(s[2]) & 0x1FFFFF
        return (i >> 20) << 31 | (i >> 1 & 0x3FF) << 21 | (i >> 11 & 1) << 20 | (i >> 12 & 0xFF) << 12 | RN[s[1]] << 7 | 0x6F
    if op == "jalr":
        return (_n(s[2]) & 0xFFF) << 20 | RN[s[3]] << 15 | RN[s[1]] << 7 | 0x67
    if op == "auipc":
        return (_n(s[2]) & 0xFFFFF) << 12 | RN[s[1]] << 7 | 0x17
    if op in CSR:
        src = _n(s[3]) & 31 if op.endswith("i") else RN[s[3]]
        return (_n(s[2]) & 0xFFF) << 20 | src << 15 | CSR[op] << 12 | RN[s[1]] << 7 | 0x73
    return _enc0(line)


def _h(v):
    return f"-{-v:#x}" if v < 0 else f"{v:#x}"


def assemble(src, origin):
    """Authoring format -> [(addr, word, canonical line)]. Adds: `name:` labels, label operands for
    branches/jal/j/call, `li rd, value`, `la rd, label`, `mv rd, rs`, `j label`, `call label`,
    `.word value|label`, and decimal or hex numbers anywhere."""
    items, labels, pc = [], {}, origin
    for raw in src.split("\n"):
        ln = raw.split("#")[0].strip()
        while (m := re.match(r"^(\w+):\s*", ln)):
            labels[m.group(1)] = pc
            ln = ln[m.end():]
        if not ln:
            continue
        s = ln.replace(",", " ").split()
        op = s[0]
        if op in ("li", "la"):                         # always lui + addi: fixed size, simple for the model
            items.append((pc, "lui", s)); items.append((pc + 4, "addi_lo", s)); pc += 8
        else:
            items.append((pc, op, s)); pc += 4
    val = lambda x: labels[x] if x in labels else int(x, 0)
    out = []
    for pc, op, s in items:
        if op in ("lui", "addi_lo") and s[0] in ("li", "la"):
            v = val(s[2]) & 0xFFFFFFFF
            lo = v & 0xFFF
            hi = ((v + 0x800) >> 12) & 0xFFFFF
            line = f"lui {s[1]}, {hi:#x}" if op == "lui" else f"addi {s[1]}, {s[1]}, {lo:#x}"
        elif op == "mv":
            line = f"addi {s[1]}, {s[2]}, 0x0"
        elif op == "j":
            line = f"jal zero, {_h(val(s[1]) - pc)}"
        elif op == "call":
            line = f"jal ra, {_h(val(s[1]) - pc)}"
        elif op in BR:
            line = f"{op} {s[1]}, {s[2]}, {_h(val(s[3]) - pc)}"
        elif op == "jal":
            line = f"jal {s[1]}, {_h(val(s[2]) - pc)}"
        elif op == ".word":
            line = f".word {val(s[1]) & 0xFFFFFFFF:#010x}"
        elif op in LOAD or op in STORE or op == "jalr":
            m = re.match(r"(-?\w+)\((\w+)\)", s[2])
            line = f"{op} {s[1]}, {_h(int(m.group(1), 0)) if int(m.group(1), 0) < 0 and False else hex(int(m.group(1), 0) & 0xFFF)}({m.group(2)})"
        elif op in CSR:
            line = f"{op} {s[1]}, {int(s[2], 0):#x}, {s[3] if not op.endswith('i') else hex(int(s[3], 0))}"
        elif op in ("ret", "mret"):
            line = op
        elif op == "lui":
            line = f"lui {s[1]}, {int(s[2], 0):#x}"
        elif len(s) == 4 and re.match(r"^-?(0x)?[0-9a-fA-F]+$", s[3]) and s[3] not in RN:
            line = f"{op} {s[1]}, {s[2]}, {int(s[3], 0) & 0xFFF:#x}"
        else:
            line = " ".join([op, ", ".join(s[1:])])
        out.append((pc, encode(line), line))
    return out, labels
