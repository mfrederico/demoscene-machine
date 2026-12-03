"""Proof for the bare machine: no firmware beyond the 28-instruction stub. A complete program —
display driver, frame loop with timing, pixel effects with nested loops — is written into guest
RAM from outside (plain memory writes, the same thing the model's port does) and started through
the mailbox. Also checks hot-swapping an effect, crash recovery and patching code that already ran.

    .venv/bin/python chipset/bare/test_bare.py [--shots DIR]
"""
import os, pathlib, signal, socket, subprocess, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "train")]
import rvbare

SHM, MON = "/dev/shm/bincode_bare", "/dev/shm/bbare.sock"
RAM, MB, CODE, DATA, FB = 0x80000000, 0x83000000, 0x80100000, 0x82F00000, 0x82000000
bswap = lambda v: int.from_bytes(v.to_bytes(4, "little"), "big")

BOOT = f"""
boot:   li sp, 0x83f00000
        li s0, 0x10100000          # fw_cfg device
        li s1, {DATA}
        li t0, 0x1900              # select the file directory
        sh t0, 8(s0)
        li t1, 0
        li t2, 4
cnt:    lbu t0, 0(s0)              # number of entries, big-endian
        slli t1, t1, 8
        or t1, t1, t0
        addi t2, t2, -1
        bne t2, zero, cnt
ent:    beq t1, zero, main         # not found: carry on without a screen
        addi t3, s1, 0x80
        li t2, 64
rd:     lbu t0, 0(s0)              # read one 64-byte directory entry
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
        li t0, {bswap(DATA + 0x40)}
        sw t0, 20(s0)              # hand the screen description to the device
main:   li s2, {MB}
        li s3, 0x0200bff8          # timer
        lw s4, 0(s3)
        li s5, 0                   # frame number
loop:   lw t1, 0(s2)               # new effect announced?
        beq t1, zero, m1
        sw zero, 0(s2)
        sw t1, 0x40(s2)
m1:     lw t1, 0x40(s2)
        beq t1, zero, m2
        mv a0, s5
        jalr ra, 0(t1)
m2:     addi s5, s5, 1
        sw s5, 0x44(s2)            # heartbeat
        li t0, 166667
        add s4, s4, t0
wt:     lw t0, 0(s3)               # wait for the next 1/60 s
        sub t0, t0, s4
        blt t0, zero, wt
        j loop
"""
FX = """
fx:     li t0, {fb}
        li t1, 0
yl:     li t2, 0
xl:     {body}
        sw t4, 0(t0)
        addi t0, t0, 4
        addi t2, t2, 1
        li t6, 320
        bne t2, t6, xl
        addi t1, t1, 1
        li t6, 200
        bne t1, t6, yl
        ret
"""
BODY1 = "add t3, t2, a0\n xor t3, t3, t1\n andi t3, t3, 255\n slli t4, t3, 8\n or t4, t4, t3\n slli t5, t1, 16\n or t4, t4, t5"
BODY2 = "mul t3, t2, t1\n srli t3, t3, 6\n add t3, t3, a0\n andi t3, t3, 255\n slli t4, t3, 16\n sub t5, t2, a0\n andi t5, t5, 255\n or t4, t4, t5"
CFG = [0, bswap(FB), 0x58523234, 0, bswap(320), bswap(200), bswap(1280)]
DMA = [0, bswap(28), 0, bswap(DATA)]


def main():
    shots = sys.argv[sys.argv.index("--shots") + 1] if "--shots" in sys.argv else None
    if os.path.exists(MON):
        os.unlink(MON)
    q = subprocess.Popen([str(ROOT / "chipset/bare/run.sh"), "--headless"],
                         env=dict(os.environ, MON=f"unix:{MON},server,nowait"), start_new_session=True)
    try:
        time.sleep(1.5)
        m = np.memmap(SHM, dtype=np.uint32, mode="r+")
        w = lambda a: (a - RAM) // 4
        mb = lambda i: int(m[w(MB) + i])

        def poke(addr, words):
            m[w(addr):w(addr) + len(words)] = np.array(words, dtype=np.uint32)

        def prog(src, page):
            out, _ = rvbare.assemble(src, CODE + page * 0x1000)
            poke(CODE + page * 0x1000, [x for _, x, _ in out])
            return CODE + page * 0x1000, len(out)

        def screen(name):
            s = socket.socket(socket.AF_UNIX); s.connect(MON)
            f = f"/dev/shm/bbare_{name}.ppm"
            s.sendall(f"screendump {f}\n".encode()); time.sleep(0.6); s.close()
            raw = open(f, "rb").read()
            a = np.frombuffer(raw[-320 * 200 * 3:], np.uint8).reshape(-1, 3)
            if shots:
                pathlib.Path(shots).mkdir(parents=True, exist_ok=True)
                subprocess.run(["convert", f, f"{shots}/{name}.png"])
            os.unlink(f)
            return len(np.unique(a, axis=0))

        def rate():
            a = mb(17); time.sleep(1.0); return mb(17) - a

        ok = []
        i0 = mb(6); time.sleep(0.2)
        idle = mb(6) > i0
        ok.append(idle)
        print(f"1. empty machine: CPU waiting in the stub = {idle}, traps {mb(2)}")

        poke(DATA, CFG); poke(DATA + 0x40, DMA)
        boot, nb = prog(BOOT, 0)
        fx1, n1 = prog(FX.format(fb=FB, body=BODY1), 1)
        poke(MB, [boot]); time.sleep(0.3)
        poke(MB, [fx1])
        r, c = rate(), screen("fx1")
        ok.append(55 <= r <= 65 and c > 100)
        print(f"2. wrote display driver + frame loop ({nb} instructions) and effect 1 ({n1}): "
              f"{r} frames/s, {c} colours on screen, traps {mb(2)}")

        fx2, n2 = prog(FX.format(fb=FB, body=BODY2), 2)
        poke(MB, [fx2])
        r, c2 = rate(), screen("fx2")
        ok.append(55 <= r <= 65 and c2 > 100 and c2 != c)
        print(f"3. hot-swapped effect 2 while running: {r} frames/s, {c2} colours")

        bad_src = FX.format(fb=FB, body=BODY1.replace("xor t3, t3, t1", ".word 0xffffffff"))
        bad, _ = prog(bad_src, 3)
        poke(MB, [bad]); time.sleep(0.5)
        i0 = mb(6); time.sleep(0.2)
        idx = (mb(4) - bad) // 4
        ok.append(mb(2) == 1 and mb(6) > i0 and rate() == 0)
        print(f"4. effect with an illegal instruction: traps {mb(2)}, cause {mb(3)}, at instruction {idx}; "
              f"CPU back in the stub = {mb(6) > i0}")

        fixed = rvbare.encode("xor t3, t3, t1")
        poke(mb(4), [fixed])                              # patch, but do not tell the stub
        poke(MB, [boot]); time.sleep(0.5)
        stale = mb(2)
        poke(MB + 4, [bad + idx * 4]); time.sleep(0.2)    # TOUCH: stub rewrites the word itself
        poke(MB, [boot]); time.sleep(0.3)
        r = rate()
        ok.append(stale == 2 and 55 <= r <= 65 and mb(2) == stale)
        print(f"5. patched the instruction: without TOUCH traps -> {stale} "
              f"({'stale code still ran' if stale > 1 else 'ran fine anyway'}); with TOUCH {r} frames/s, traps {mb(2)}")
        print("PASS" if all(ok) else f"FAIL {ok}")
    finally:
        os.killpg(q.pid, signal.SIGTERM)


if __name__ == "__main__":
    main()
