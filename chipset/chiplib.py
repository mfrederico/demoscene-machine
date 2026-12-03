"""chiplib — run chip.elf in a sandboxed RV32 emulator, plus the shared-memory command ring.

Chip:  loads the ELF's PT_LOAD segments into a 4 MB Unicorn RISC-V address space and calls
       exported firmware functions with a time limit (runaway firmware can't hang the host).
Ring:  /dev/shm/bincode_chip — multi-producer command ring of 16-byte {seq, reg, val, 0}
       entries plus a status block (frame, row, beat, fx). The host consumes once per frame
       (the "vblank latch"); producers are test drivers or the latent-port executor.
"""
import mmap
import os
import struct
import time

import numpy as np

# ------------------------------------------------------------------ registers (regs.h)
FX, FX_SPEED, PAL, PAL_CYCLE, FLASH, FLASH_AUTO = 0x00, 0x01, 0x02, 0x03, 0x04, 0x05
SCR_CHAR, SCR_SPEED, SCR_CLEAR = 0x10, 0x11, 0x12
NOTE0, DECAY0 = 0x20, 0x24
TEMPO, PAT_CELL, PLAY, PAT_CLEAR, PAT_CLEAR_CH = 0x30, 0x31, 0x32, 0x33, 0x34
R_FRAME, R_ROW, R_BEAT, R_CUR_FX, R_MSG_LEN = 0x80, 0x81, 0x82, 0x83, 0x84
FX_NAMES = ["plasma", "starfield", "rotozoom", "tunnel", "raster"]
PAL_NAMES = ["fire", "ocean", "rainbow", "copper"]

W, H, SPF, SR = 320, 200, 735, 44100


def pat_cell(row, ch, note, vol=255):
    return (row & 63) | (ch & 3) << 8 | (note & 127) << 16 | (vol & 255) << 24


def note_val(note, vol=255):
    return (note & 127) | (vol & 255) << 8


# ------------------------------------------------------------------------ emulator
class ChipFault(RuntimeError):
    pass


class Chip:
    MEM = 0x400000
    STACK_TOP = 0x3F0000
    RET_TRAP = 0x3FF000

    def __init__(self, elf_path, timeout_ms=50):
        from elftools.elf.elffile import ELFFile
        from unicorn import Uc, UC_ARCH_RISCV, UC_MODE_RISCV32, UC_PROT_ALL
        from unicorn import riscv_const as rc
        self.rc = rc
        self.timeout_us = int(timeout_ms * 1000)
        self.uc = Uc(UC_ARCH_RISCV, UC_MODE_RISCV32)
        self.uc.mem_map(0, self.MEM, UC_PROT_ALL)
        with open(elf_path, "rb") as fh:
            elf = ELFFile(fh)
            if elf["e_machine"] != "EM_RISCV" or elf.elfclass != 32:
                raise ValueError(f"{elf_path} is not an RV32 ELF")
            for seg in elf.iter_segments():
                if seg["p_type"] != "PT_LOAD":
                    continue
                if seg["p_vaddr"] + seg["p_memsz"] > self.STACK_TOP - 0x10000:
                    raise ValueError("segment overlaps stack")
                self.uc.mem_write(seg["p_vaddr"], seg.data()[:seg["p_filesz"]])
            self.sym = {s.name: (s["st_value"], s["st_size"])
                        for s in elf.get_section_by_name(".symtab").iter_symbols() if s.name}
        self.uc.mem_write(self.RET_TRAP, struct.pack("<I", 0x00100073))  # ebreak
        for name in ("chip_init", "chip_cmds", "chip_write", "chip_read", "chip_frame",
                     "fb", "pal", "audio", "cmdbuf"):
            if name not in self.sym:
                raise ValueError(f"firmware missing export {name}")
        self.call("chip_init")

    def call(self, fn, *args):
        rc, uc = self.rc, self.uc
        uc.reg_write(rc.UC_RISCV_REG_SP, self.STACK_TOP)
        uc.reg_write(rc.UC_RISCV_REG_RA, self.RET_TRAP)
        for i, a in enumerate(args):
            uc.reg_write(rc.UC_RISCV_REG_A0 + i, a & 0xFFFFFFFF)
        uc.emu_start(self.sym[fn][0], self.RET_TRAP, timeout=self.timeout_us)
        if uc.reg_read(rc.UC_RISCV_REG_PC) != self.RET_TRAP:
            raise ChipFault(f"{fn} did not return within {self.timeout_us} us")
        return uc.reg_read(rc.UC_RISCV_REG_A0)

    def read_sym(self, name):
        addr, size = self.sym[name]
        return bytes(self.uc.mem_read(addr, size))

    def write(self, reg, val):
        self.call("chip_write", reg, val)

    def read(self, reg):
        return self.call("chip_read", reg)

    def cmds(self, pairs):
        """Latch up to 1024 (reg, val) pairs in one emulator entry."""
        pairs = pairs[:1024]
        if pairs:
            self.uc.mem_write(self.sym["cmdbuf"][0], np.asarray(pairs, dtype="<u4").tobytes())
            self.call("chip_cmds", len(pairs))

    def frame(self):
        """Advance 1/60 s. Returns (rgb[200,320,3] uint8, audio int16[735])."""
        self.call("chip_frame")
        fb = np.frombuffer(self.read_sym("fb"), np.uint8)
        pal = np.frombuffer(self.read_sym("pal"), np.uint8).reshape(256, 3)
        audio = np.frombuffer(self.read_sym("audio"), "<i2")
        return pal[fb].reshape(H, W, 3), audio


# ---------------------------------------------------------------------------- ring
RING_PATH = "/dev/shm/bincode_chip"
RING_CAP = 65536
MAGIC = 0xB1C0DE01
# u32 layout: [0]=magic [1]=cap [2]=head(producer reserve) [3]=tail(consumer)
#             [16..31]=status: frame,row,beat,fx,heartbeat_ms,msg_len ; entries from u32 index 32
_HDR_U32 = 32


class Ring:
    def __init__(self, path=RING_PATH, create=False, cap=RING_CAP):
        size = 4 * (_HDR_U32 + 4 * cap)
        if create:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            os.ftruncate(fd, size)
        else:
            fd = os.open(path, os.O_RDWR)
        self.mm = mmap.mmap(fd, size)
        os.close(fd)
        self.u = np.frombuffer(self.mm, dtype=np.uint32)
        if create:
            self.u[:] = 0
            self.u[1] = cap
            self.u[0] = MAGIC
        elif self.u[0] != MAGIC:
            raise RuntimeError(f"{path} is not a chip ring (is the host running?)")
        self.cap = int(self.u[1])
        self.e = self.u[_HDR_U32:].reshape(self.cap, 4)
        self.status = self.u[16:32]

    # producer (single-threaded Python producer; the C++ executor uses atomic fetch_add)
    def push(self, reg, val):
        slot = int(self.u[2])
        self.u[2] = (slot + 1) & 0xFFFFFFFF
        e = self.e[slot % self.cap]
        e[1], e[2] = reg & 0xFFFFFFFF, val & 0xFFFFFFFF
        e[0] = (slot + 1) & 0xFFFFFFFF          # publish last

    # consumer (host)
    def drain(self, limit=1024):
        out, tail = [], int(self.u[3])
        while len(out) < limit:
            e = self.e[tail % self.cap]
            if int(e[0]) != ((tail + 1) & 0xFFFFFFFF):
                break
            out.append((int(e[1]), int(e[2])))
            tail = (tail + 1) & 0xFFFFFFFF
        self.u[3] = tail
        return out

    def publish_status(self, frame, row, beat, fx, msg_len=0):
        s = self.status
        s[1], s[2], s[3], s[5] = row, beat, fx, msg_len
        s[4] = int(time.monotonic() * 1000) & 0xFFFFFFFF
        s[0] = frame

    def read_status(self):
        s = self.status
        return dict(frame=int(s[0]), row=int(s[1]), beat=int(s[2]), fx=int(s[3]), msg_len=int(s[5]),
                    alive_ms_ago=(int(time.monotonic() * 1000) - int(s[4])) & 0xFFFFFFFF)

# model-written code (regs.h)
CODE_BEGIN, CODE_WORD, CODE_RUN = 0x40, 0x41, 0x42
R_FAULTS, R_CODE_LEN = 0x85, 0x86
CODE_PATCH, R_FAULT_INFO = 0x43, 0x87

# bare machine (chipset/bare): the port writes guest RAM directly; see chipset/bare/barelib.py
DATA_BEGIN, R_STATE = 0x44, 0x88
