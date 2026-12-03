"""The bare RISC-V machine from the host side.

Machine   start/stop QEMU (chipset/bare/run.sh) and map its RAM.
BarePort  what the port does with each packet the write head fires. There is no firmware to
          interpret anything: packets become plain writes into guest memory.

    CODE k      start a new routine called k. It always goes to a fresh page (the emulator keeps
                translations of code that has run, so pages are never reused).
    DATA n      set the write pointer to the data area + n * 0x40
    <word>      store one 32-bit word at the write pointer (an instruction, or data)
    RUN k       put routine k's address in the mailbox GO word. The stub jumps to it; once the
                model's own frame loop is running, that loop picks it up as the next effect.
    PATCH i     point at instruction i of the routine that was last run; the next word replaces it
                (and the stub is told to refresh it)
    PROBE       -> 0 empty (CPU waiting in the stub), 1 running (frame counter moving), 2 crashed
    CHECK       -> (kind, index): 0 running fine, 1 illegal instruction, 2 bad memory access,
                   3 hang (watchdog timer, or nothing moving at all); index = faulting instruction
    WAIT n      block until the model's frame counter reaches n * 32 frames after its first WAIT

Conventions that belong to the model's own code, not to any firmware (the port only reads them):
    mailbox + 0x40  current effect address      mailbox + 0x44  frame counter
"""
import os
import pathlib
import signal
import subprocess
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAM, MB, CODE, DATA, FB, SIN = 0x80000000, 0x83000000, 0x80100000, 0x82F00000, 0x82000000, 0x82F00400
PAGE, W, H = 0x1000, 320, 200
GO, TOUCH, TRAPS, MCAUSE, MEPC, MTVAL, IDLE = 0, 1, 2, 3, 4, 5, 6
EFFECT, FRAME, NEXT_PAGE = 16, 17, 18
EMPTY, RUNNING, CRASHED = 0, 1, 2


class Machine:
    def __init__(self, shm="/dev/shm/bincode_bare", headless=True, mon=None, start=True):
        self.shm, self.proc = shm, None
        if start:
            env = dict(os.environ, BINCODE_BARE_SHM=shm, MON=mon or "none")
            self.proc = subprocess.Popen([str(ROOT / "chipset/bare/run.sh")] + (["--headless"] if headless else []),
                                         env=env, start_new_session=True)
        for _ in range(100):
            try:
                self.m = np.memmap(shm, dtype=np.uint32, mode="r+")
                a = self.mb(IDLE) + self.mb(FRAME)
                time.sleep(0.05)
                if self.mb(IDLE) + self.mb(FRAME) != a:
                    return
            except (FileNotFoundError, ValueError):
                time.sleep(0.05)
        raise RuntimeError("bare machine did not come up")

    def mb(self, i):
        return int(self.m[(MB - RAM) // 4 + i])

    def set_mb(self, i, v):
        self.m[(MB - RAM) // 4 + i] = v & 0xFFFFFFFF

    def poke(self, addr, word):
        if RAM <= addr < RAM + 4 * len(self.m):                # a crashed guest can scribble on the page counter
            self.m[(addr - RAM) // 4] = word & 0xFFFFFFFF

    def peek(self, addr):
        return int(self.m[(addr - RAM) // 4])

    def screen(self):
        """The framebuffer as the model's code left it: [H, W] uint32 XRGB."""
        a = (FB - RAM) // 4
        return np.array(self.m[a:a + W * H]).reshape(H, W)

    def state(self):
        f, i = self.mb(FRAME), self.mb(IDLE)
        time.sleep(0.06)
        if self.mb(FRAME) != f:
            return RUNNING
        return CRASHED if self.mb(TRAPS) and self.mb(IDLE) != i and self.mb(EFFECT) else EMPTY

    def close(self):
        if self.proc is not None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait()


class BarePort:
    def __init__(self, machine):
        self.mc, self.ptr, self.pages = machine, DATA, {}
        self.last_run, self.touch, self.base, self.traps0, self.log = None, None, None, machine.mb(TRAPS), []
        if machine.mb(NEXT_PAGE) == 0:
            machine.set_mb(NEXT_PAGE, 0)

    def _wait(self, cond, timeout=1.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if cond():
                return True
            time.sleep(0.002)
        return False

    def code(self, k):
        n = self.mc.mb(NEXT_PAGE)
        self.mc.set_mb(NEXT_PAGE, n + 1)
        self.pages[k] = CODE + n * PAGE
        self.ptr, self.touch = self.pages[k], None

    def data(self, n):
        self.ptr, self.touch = DATA + n * 0x40, None

    def word(self, w):
        self.mc.poke(self.ptr, w)
        if self.touch is not None:                         # code that already ran: have the stub refresh it
            self._wait(lambda: self.mc.mb(TOUCH) == 0)
            self.mc.set_mb(TOUCH, self.ptr)
            self._wait(lambda: self.mc.mb(TOUCH) == 0, 0.3)
        self.ptr += 4

    def run(self, k):
        if k not in self.pages:
            return False
        self._wait(lambda: self.mc.mb(GO) == 0)
        self.traps0, self.last_run = self.mc.mb(TRAPS), k
        self.frame0 = self.mc.mb(FRAME)
        self.mc.set_mb(GO, self.pages[k])
        return True

    def patch(self, i):
        if self.last_fault_page is not None:
            self.ptr, self.touch = self.last_fault_page + 4 * i, True

    last_fault_page = None

    def probe(self):
        return self.mc.state()

    def check(self):
        """What happened after the last RUN."""
        mc = self.mc
        self._wait(lambda: mc.mb(GO) == 0, 0.5)
        moved = self._wait(lambda: mc.mb(TRAPS) != self.traps0 or (mc.mb(FRAME) - self.frame0) % (1 << 32) >= 4
                           and mc.mb(FRAME) != self.frame0, 1.0)
        if mc.mb(TRAPS) != self.traps0:
            cause, pc = mc.mb(MCAUSE), mc.mb(MEPC)
            page = next((p for p in self.pages.values() if p <= pc < p + PAGE), None)
            if page is None:                               # jumped somewhere wild: blame the running effect
                page = mc.mb(EFFECT) & ~(PAGE - 1) or self.pages.get(self.last_run)
                idx = 0
            else:
                idx = (pc - page) // 4
            self.last_fault_page = page
            return (3 if cause == 0x80000007 else 1 if cause == 2 else 2), min(idx, 255)
        if not moved or mc.state() != RUNNING:
            self.last_fault_page = self.pages.get(self.last_run)
            return 3, 0
        return 0, 0

    def wait(self, n):
        f = self.mc.mb(FRAME)
        if self.base is None:
            self.base = f - n * 32
        self._wait(lambda: (self.mc.mb(FRAME) - self.base) >= n * 32 or self.mc.state() != RUNNING, 30)
