"""Assembly records: the demo written as assembly lines, one record per line, with an assembler
answering each line.

The first demoscene machine (train/bare.py) had the model write a text listing and fire each
instruction as 32 raw bits, with every branch offset worked out by the model. Here a line is a
record of six slots read from the middle layer, and there is no text:

    op | rd | rs1 | rs2 | imm (32 bits, as 8 hex digits) | label

    addi t0, t1, -4     op=addi rd=t0 rs1=t1 imm=0xfffffffc
    li   s2, 0x83000000 op=li   rd=s2 imm=0x83000000          (the assembler makes it lui + addi)
    bne  t2, zero, .L3  op=bne  rs1=t2 rs2=zero label=3       (the assembler works out the offset)
    .L3:                op=label label=3

The assembler (class Asm) is the CPU's side. It checks each line as it arrives and says why not:
an immediate that does not fit, a label defined twice, a line outside any section. `run k`
resolves the labels of routine k and refuses it while one is undefined. Then the words go into
the bare machine's memory through the same port as before (chipset/bare/barelib.py), and the
machine's own answers (probe, check) come back as replies too.

Sections and directives (they take the place of the CODE / DATA / RUN lines of the old listing):

    probe            what state is the machine in?  -> empty | running | crashed
    data n           following words go to the data area + n * 0x40
    code k           start routine k (labels are local to a routine)
    run k            assemble routine k, write it, start it
    check            did it come up?  -> running fine | illegal instruction | bad memory access | hang
                     (hang also covers a picture in which nothing moves). After any answer but
                     "running fine" the routine may be written again: `code k` is accepted a second
                     time and the new lines take the place of the old ones.
    wait n           hold n beats more (the assembler keeps the count: a scene is given its beats by the wait after it)
    .word v          a data word            .byte c    one character (packed four to a word)
    .note lead, bass one step of the tune: two notes, - = rest (the assembler holds the pitch
                     table). Each is spelled over two slots, name and octave (note_rec)
    end

listing() prints the records as GNU assembler source, and gas() has clang's assembler build that
source, so the words can be compared with a real assembler's.
"""
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("train", "chipset/bare"):
    sys.path.insert(0, str(ROOT / d))
import rvbare  # noqa: E402
from rvasm import REGS, RN, R_OPS, I_OPS, SH_OPS  # noqa: E402
from rvbare import LOAD, STORE, BR, CSR  # noqa: E402

STRUCT = ["end", "probe", "check", "data", "code", "run", "wait", "label", ".word", ".byte", ".note"]
OPS = STRUCT + list(R_OPS) + list(I_OPS) + list(SH_OPS) + list(LOAD) + list(STORE) + list(BR) + \
    ["jal", "jalr", "lui"] + list(CSR) + ["mret", "ret", "li", "mv", "j"]
OP = {n: i for i, n in enumerate(OPS)}
END = OP["end"]
N_OP, N_REG, N_LABEL, N_NIB = 64, 32, 64, 8
SIZES = [N_OP, N_REG, N_REG, N_REG] + [16] * N_NIB + [N_LABEL]     # the slots of a record
assert len(OPS) <= N_OP

REPLY = ["ok", "immediate out of range", "label already defined", "no section is open for this",
         "undefined label", "no such routine", "routine too long", "routine already written", "not an instruction",
         "machine: empty", "machine: running", "machine: crashed",
         "machine: running fine", "machine: illegal instruction", "machine: bad memory access", "machine: hang"]
OK, IMM, TWICE, NO_SECTION, UNDEF, NO_ROUTINE, TOO_LONG, DUP, BAD_OP = range(9)
STATE0, CHECK0 = 9, 12                                             # probe answers 9..11, check answers 12..15
EMPTY, RUNNING, CRASHED = 0, 1, 2
MAX_WORDS = 1024                                                   # a routine lives in one 4 KiB page


def rec(op, rd=0, rs1=0, rs2=0, imm=0, label=0):
    """-> the record as the head fires it: 13 small numbers."""
    r = lambda x: RN[x] if isinstance(x, str) else x
    imm &= 0xFFFFFFFF
    return (OP[op], r(rd), r(rs1), r(rs2), *[(imm >> 4 * i) & 15 for i in range(N_NIB)], label)


def imm_of(r):
    return sum(n << 4 * i for i, n in enumerate(r[4:4 + N_NIB]))


def signed(v):
    return v - (1 << 32) if v >> 31 else v


def pitch(midi):
    """MIDI note -> 16-bit oscillator step at 44100 samples/s (0 = rest)."""
    return round(440 * 2 ** ((midi - 69) / 12) * 65536 / 44100) if midi else 0


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(midi):
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}" if midi else "-"


def note_rec(lead, bass):
    """One step of the tune as a record. A note is written the way it is spelled, each part in a
    slot of its own: the lead's name in rd (0 = rest, 1 = C ... 12 = B) and its octave in rs1,
    the bass's name in rs2 and its octave in the number."""
    name = lambda m: m % 12 + 1 if m else 0
    octave = lambda m: m // 12 - 1 if m else 0
    return rec(".note", name(lead), octave(lead), name(bass), imm=octave(bass))


def notes_of(r):
    """-> (lead, bass) MIDI numbers of a .note record, or None when it does not spell two notes."""
    midi = lambda name, octave: (12 * (octave + 1) + name - 1 if name else 0) if name <= 12 and octave <= 9 and (name or not octave) else None
    a, b = midi(r[1], r[2]), midi(r[3], imm_of(r)) if imm_of(r) <= 9 else None
    return None if a is None or b is None else (a, b)


def _h(v):
    return f"-{-v:#x}" if v < 0 else f"{v:#x}"


def echo(r, n=0):
    """What an accepted line is read back as: a few words of plain text that follow the line in the
    model's context, so that it sees what it has written the way it sees the request. Letters and
    notes are spelled as the request spells them; an instruction is its name and its number.
    A note carries its step number n, as in the request: the same pair of notes comes many times
    in a tune, and the number says which one this was.
    Tables of words and section marks other than `code` are not read back."""
    name = OPS[r[0]] if r[0] < len(OPS) else "?"
    imm = imm_of(r)
    if name == ".byte":
        return " " + (chr(imm) if 32 < imm < 127 else "_")
    if name == ".note":
        l, b = notes_of(r) or (0, 0)
        return f" {note_name(l)} {note_name(b)} {n} |"
    if name == "code":
        return f" code {imm}"
    if name in STRUCT or name == "?":
        return ""
    s = signed(imm)
    has = name in I_OPS or name in SH_OPS or name in LOAD or name in STORE or name == "li"
    return f" {name}" + (f" {s}" if has and -4096 < s < 4096 else "")


def text(r, gas=False):
    """One record as a line of assembler source."""
    name = OPS[r[0]] if r[0] < len(OPS) else "?"
    rd, rs1, rs2, imm, lab = REGS[r[1]], REGS[r[2]], REGS[r[3]], imm_of(r), r[-1]
    s = signed(imm)
    if name == "label":
        return f".L{lab}:"
    if name in ("end", "probe", "check"):
        return name
    if name in ("data", "code", "run", "wait"):
        return f"{name} {imm}"
    if name == ".word":
        return f"    .word {imm:#010x}"
    if name == ".byte":
        return f"    .byte {imm:#04x}" + ("" if gas or not 32 <= imm < 127 else f"        # '{chr(imm)}'")
    if name == ".note":
        l, b = notes_of(r) or (0, 0)
        return f"    .note {note_name(l)}, {note_name(b)}" if notes_of(r) else "    .note ?"
    if name in R_OPS:
        return f"    {name} {rd}, {rs1}, {rs2}"
    if name in I_OPS:
        return f"    {name} {rd}, {rs1}, {s}"
    if name in SH_OPS:
        return f"    {name} {rd}, {rs1}, {imm}"
    if name in LOAD:
        return f"    {name} {rd}, {s}({rs1})"
    if name in STORE:
        return f"    {name} {rs2}, {s}({rs1})"
    if name in BR:
        return f"    {name} {rs1}, {rs2}, .L{lab}"
    if name == "jal":
        return f"    jal {rd}, .L{lab}"
    if name == "j":
        return f"    j .L{lab}"
    if name == "jalr":
        return f"    jalr {rd}, {s}({rs1})"
    if name == "lui":
        return f"    lui {rd}, {imm:#x}"
    if name in CSR:
        return f"    {name} {rd}, {imm:#x}, {r[2] if name.endswith('i') else rs1}"
    if name == "li":
        return f"    li {rd}, {imm:#x}" if imm > 0xFFFF else f"    li {rd}, {imm}"
    if name == "mv":
        return f"    mv {rd}, {rs1}"
    return f"    {name}"


class Section:
    def __init__(self, kind, n):
        self.kind, self.n, self.recs, self.labels, self.size, self.bytes = kind, n, [], {}, 0, []
        self.start = 0                                                 # where its first line is in Asm.taken
        self.words, self.ran = None, False


class Asm:
    """The assembler: takes one record at a time, answers each. port: a BarePort (or anything with
    the same methods) that receives the words; None assembles without a machine, and then `state`
    is what probe answers."""

    def __init__(self, port=None, state=EMPTY):
        self.port, self.state = port, state
        self.sections, self.cur, self.routines = [], None, {}
        self.rejected, self.ended, self.taken = 0, False, []      # taken: every line accepted, in order
        self.beat = 0                                              # where the waits have got to
        self.last_run, self.failed, self.retries = None, set(), 0  # failed: routines the machine said were not running fine

    def at(self):
        """(section number, lines in it so far): where the next line goes."""
        return (len(self.sections), len(self.cur.recs) if self.cur else 0)

    def _size(self, name):
        return 2 if name == "li" else 0 if name == "label" else 1

    def check(self, r):
        """Would this line be accepted? -> reply code (machine answers are given by add)."""
        if r[0] >= len(OPS):
            return BAD_OP
        name, imm, s, lab, cur = OPS[r[0]], imm_of(r), signed(imm_of(r)), r[-1], self.cur
        if name in ("end", "probe", "check", "wait"):
            return OK
        if name == "data":
            return OK if imm < 64 else IMM
        if name == "code":
            return IMM if imm >= 32 else DUP if imm in self.routines and imm not in self.failed else OK
        if name == "run":
            if imm not in self.routines:
                return NO_ROUTINE
            sec = self.routines[imm]
            used = {x[-1] for x in sec.recs if OPS[x[0]] in BR or OPS[x[0]] in ("jal", "j")}
            return OK if used <= set(sec.labels) else UNDEF
        if cur is None:
            return NO_SECTION
        if name in (".byte", ".note"):
            if cur.kind != "data":
                return NO_SECTION
            return OK if (imm < 256 if name == ".byte" else notes_of(r) is not None) else IMM
        if name == ".word":
            return OK
        if cur.kind != "code":
            return NO_SECTION
        if cur.size + self._size(name) > MAX_WORDS:
            return TOO_LONG
        if name == "label":
            return TWICE if lab in cur.labels else OK
        if name in I_OPS or name in LOAD or name in STORE or name == "jalr":
            return OK if -2048 <= s <= 2047 else IMM
        if name in SH_OPS:
            return OK if imm < 32 else IMM
        if name == "lui":
            return OK if imm < 1 << 20 else IMM
        if name in CSR:
            return OK if imm < 1 << 12 else IMM
        return OK

    def add(self, r):
        """Take one line. -> reply code."""
        r = tuple(int(x) for x in r)
        reply = self.check(r)
        if reply != OK:
            self.rejected += 1
            return reply
        self.taken.append(r)
        name, imm, lab = OPS[r[0]], imm_of(r), r[-1]
        if name == "end":
            self._flush()
            self.ended = True
        elif name == "probe":
            reply = STATE0 + (self.port.probe() if self.port else self.state)
        elif name == "check":
            reply = CHECK0 + (self.port.check()[0] if self.port else 0)
            if reply != CHECK0 and self.last_run is not None:
                self.failed.add(self.last_run)
        elif name == "wait":
            self.beat += imm
            if self.port:
                self.port.wait(self.beat)
        elif name in ("data", "code"):
            self._flush()
            self.cur = Section(name, imm)
            self.sections.append(self.cur)
            self.cur.start = len(self.taken) - 1
            if name == "code" and imm in self.routines:     # written again after a failed check: the old lines are dropped
                self.taken[self.routines[imm].start:] = [r]
                self.cur.start = len(self.taken) - 1
                self.failed.discard(imm)
                self.retries += 1
            if name == "code":
                self.routines[imm] = self.cur
            elif self.port:
                self.port.data(imm)
        elif name == "run":
            self._flush()
            sec = self.routines[imm]
            sec.words = self.assemble(sec)
            if self.port:
                self.port.code(imm)
                for w in sec.words:
                    self.port.word(w)
                self.port.run(imm)
            sec.ran, self.cur, self.last_run = True, None, imm
        else:
            cur = self.cur
            if name == "label":
                cur.labels[lab] = cur.size
            if name == ".byte":
                cur.bytes.append(imm)
                if len(cur.bytes) == 4:
                    self._flush()
            elif cur.kind == "data":
                self._flush()
                self._data(pitch(notes_of(r)[0]) | pitch(notes_of(r)[1]) << 16 if name == ".note" else imm)
            cur.recs.append(r)
            cur.size += self._size(name) if cur.kind == "code" else 0
            return OK
        return reply

    def _data(self, w):
        self.cur.words = (self.cur.words or []) + [w]
        if self.port:
            self.port.word(w)

    def _flush(self):
        """Characters are packed four to a word; a part-filled word is completed with zeros."""
        if self.cur is not None and self.cur.bytes:
            b = self.cur.bytes + [0] * (4 - len(self.cur.bytes))
            self.cur.bytes = []
            self._data(int.from_bytes(bytes(b), "little"))

    def lines(self, sec):
        """A routine as the one-instruction-per-line listing of train/rvbare.py (offsets worked out)."""
        out, pc = [], 0
        for r in sec.recs:
            name, imm, s, lab = OPS[r[0]], imm_of(r), signed(imm_of(r)), r[-1]
            rd, rs1, rs2 = REGS[r[1]], REGS[r[2]], REGS[r[3]]
            to = lambda: _h(sec.labels[lab] * 4 - pc)
            if name == "label":
                continue
            if name == "li":
                out += [f"lui {rd}, {((imm + 0x800) >> 12) & 0xFFFFF:#x}", f"addi {rd}, {rd}, {imm & 0xFFF:#x}"]
                pc += 8
                continue
            if name == ".word":
                l = f".word {imm:#010x}"
            elif name in R_OPS:
                l = f"{name} {rd}, {rs1}, {rs2}"
            elif name in I_OPS:
                l = f"{name} {rd}, {rs1}, {imm & 0xFFF:#x}"
            elif name in SH_OPS:
                l = f"{name} {rd}, {rs1}, {imm:#x}"
            elif name in LOAD or name == "jalr":
                l = f"{name} {rd}, {imm & 0xFFF:#x}({rs1})"
            elif name in STORE:
                l = f"{name} {rs2}, {imm & 0xFFF:#x}({rs1})"
            elif name in BR:
                l = f"{name} {rs1}, {rs2}, {to()}"
            elif name == "jal":
                l = f"jal {rd}, {to()}"
            elif name == "j":
                l = f"jal zero, {to()}"
            elif name == "lui":
                l = f"lui {rd}, {imm:#x}"
            elif name in CSR:
                l = f"{name} {rd}, {imm:#x}, {hex(r[2]) if name.endswith('i') else rs1}"
            elif name == "mv":
                l = f"addi {rd}, {rs1}, 0x0"
            else:
                l = name                                   # ret, mret
            out.append(l)
            pc += 4
        return out

    def assemble(self, sec):
        return [rvbare.encode(l) for l in self.lines(sec)]

    def listing(self):
        """Everything accepted so far, as assembler source."""
        return "\n".join(text(r) for r in self.taken) + "\n"

    def gas(self, sec):
        """Have clang's assembler build the routine. -> its words (li is written out as lui + addi, as here)."""
        src = [".text"]
        for r in sec.recs:
            name, imm = OPS[r[0]], imm_of(r)
            if name == "li":
                lo = signed((imm & 0xFFF) << 20) >> 20
                src += [f"    lui {REGS[r[1]]}, {((imm + 0x800) >> 12) & 0xFFFFF:#x}", f"    addi {REGS[r[1]]}, {REGS[r[1]]}, {lo}"]
            elif name == "lui":
                src.append(f"    lui {REGS[r[1]]}, {imm:#x}")
            else:
                src.append(text(r, gas=True))
        with tempfile.TemporaryDirectory() as d:
            s, o = pathlib.Path(d) / "r.s", pathlib.Path(d) / "r.o"
            s.write_text("\n".join(src) + "\n")
            p = subprocess.run(["clang", "--target=riscv32-unknown-elf", "-march=rv32im_zicsr", "-mabi=ilp32", "-mno-relax",
                                "-c", str(s), "-o", str(o)], capture_output=True, text=True)
            if p.returncode:
                return None, p.stderr
            return _text_words(o.read_bytes()), ""


def _text_words(elf):
    """The .text section of a 32-bit little-endian ELF object, as words."""
    u = lambda o, n: int.from_bytes(elf[o:o + n], "little")
    shoff, shentsize, shnum, shstrndx = u(0x20, 4), u(0x2E, 2), u(0x30, 2), u(0x32, 2)
    sh = lambda i: [u(shoff + i * shentsize + 4 * k, 4) for k in range(10)]
    stroff = sh(shstrndx)[4]
    for i in range(shnum):
        s = sh(i)
        name = elf[stroff + s[0]:elf.index(b"\0", stroff + s[0])]
        if name == b".text":
            return [u(s[4] + 4 * k, 4) for k in range(s[5] // 4)]
    return []


def parse(src):
    """Assembler source (names for labels, `name:` definitions, decimal or hex numbers) -> records.
    Labels are numbered from 1 in the order they are first mentioned."""
    import re
    out, labels = [], {}
    lab = lambda x: labels.setdefault(x, len(labels) + 1)
    num = lambda x: int(x, 0)
    names = {note_name(m): m for m in range(128)}
    note = lambda x: names[x] if x in names else num(x)
    for raw in src.split("\n"):
        ln = re.sub(r"(^|\s)#.*", "", raw).strip()        # a comment starts at a # that follows a space (F#4 is a note)
        while (m := re.match(r"^([.\w]+):\s*", ln)):
            out.append(rec("label", label=lab(m.group(1))))
            ln = ln[m.end():]
        if not ln:
            continue
        s = ln.replace(",", " ").split()
        op = s[0]
        if op in ("end", "probe", "check"):
            out.append(rec(op))
        elif op in ("data", "code", "run", "wait", ".word", ".byte"):
            if op == "code":
                labels.clear()
            out.append(rec(op, imm=num(s[1])))
        elif op == ".note":
            out.append(note_rec(note(s[1]), note(s[2])))
        elif op in R_OPS:
            out.append(rec(op, s[1], s[2], s[3]))
        elif op in I_OPS or op in SH_OPS:
            out.append(rec(op, s[1], s[2], imm=num(s[3])))
        elif op in LOAD or op in STORE or op == "jalr":
            m = re.match(r"(-?\w+)\((\w+)\)", s[2])
            a = dict(rd=s[1]) if op not in STORE else dict(rs2=s[1])
            out.append(rec(op, rs1=m.group(2), imm=num(m.group(1)), **a))
        elif op in BR:
            out.append(rec(op, rs1=s[1], rs2=s[2], label=lab(s[3])))
        elif op == "jal":
            out.append(rec(op, s[1], label=lab(s[2])))
        elif op == "j":
            out.append(rec(op, label=lab(s[1])))
        elif op == "lui" or op == "li":
            out.append(rec(op, s[1], imm=num(s[2])))
        elif op in CSR:
            out.append(rec(op, s[1], num(s[3]) if op.endswith("i") else s[3], imm=num(s[2])))
        elif op == "mv":
            out.append(rec(op, s[1], s[2]))
        elif op in ("ret", "mret"):
            out.append(rec(op))
        else:
            raise ValueError(f"cannot parse: {raw!r}")
    return out
