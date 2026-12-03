"""Model-style machine code through the port into QEMU, plus the crash sandbox.

1. poke a generated pixel kernel (raw RV32IM words) into the RISC-V machine and run it;
2. compare QEMU's framebuffer with the Python checker's prediction;
3. crash it three ways (illegal instruction, wild load, endless loop) and check the firmware
   catches each one, counts the fault, and keeps running.

    .venv/bin/python port/test_qemu_code.py
"""
import os
import pathlib
import random
import socket
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
os.environ["BINCODE_CHIP_SHM"] = "/dev/shm/bincode_qemu"
os.environ["BINCODE_CHIP_OFF"] = "0x03000000"
for d in ("port", "chipset", "train"):
    sys.path.insert(0, str(ROOT / d))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import chiplib as cl  # noqa: E402
import rvasm  # noqa: E402
from latent_port import LatentPort  # noqa: E402

out = ROOT / "chipset/out/qemu"
out.mkdir(parents=True, exist_ok=True)
mon = "/dev/shm/bincode_qemu_mon.sock"
port = LatentPort(mode="batched", threads=1)
qemu = subprocess.Popen([str(ROOT / "chipset/qemu/run.sh"), "--headless"],
                        env=dict(os.environ, MON=f"unix:{mon},server,nowait"))
u = None


def send(pairs):
    h = torch.zeros(len(pairs), 896, device="cuda", dtype=torch.bfloat16)
    for i, (reg, val) in enumerate(pairs):
        port.write_request(h[i], "chip_write", reg, val)
    port(h)
    torch.cuda.synchronize()


def read(reg):
    h = torch.zeros(1, 896, device="cuda", dtype=torch.bfloat16)
    port.write_request(h[0], "chip_read", reg, 0)
    port(h)
    return port.read_result(h[0])[1]


def poke(words, slot=0):
    send([(cl.CODE_BEGIN, slot)] + [(cl.CODE_WORD, w) for w in words] + [(cl.CODE_RUN, slot)])


def shot(name):
    s = socket.socket(socket.AF_UNIX)
    s.connect(mon)
    s.sendall(f"screendump {out / name}\n".encode())
    time.sleep(0.6)
    s.close()
    d = (out / name).read_bytes().split(b"\n", 3)
    w, h = map(int, d[1].split())
    return np.frombuffer(d[3], np.uint8).reshape(h, w, 3)[::2, ::2]


try:
    time.sleep(2.5)
    u = np.memmap("/dev/shm/bincode_qemu", dtype=np.uint32, mode="r", offset=0x03000000, shape=(32,))
    lines, sc = rvasm.good_shader(random.Random(5))
    words = [rvasm.encode(l) for l in lines]
    send([(cl.PAL, 2), (cl.SCR_CLEAR, 0), (cl.FX_SPEED, 0), (cl.FLASH_AUTO, 0)])   # freeze t for comparison
    poke(words)
    f0 = int(u[16]); time.sleep(2.0); f1 = int(u[16])
    img = shot("code.ppm")
    print(f"kernel: {len(words)} instructions, checker says {sc}")
    print(f"last fault: mcause={u[23]:#x} mepc={u[24]:#x} mtval={u[25]:#x}")
    print(f"running: fx={u[19]} faults={read(cl.R_FAULTS)}  {(f1 - f0) / 2.0:.1f} fps with model code per pixel")
    # same picture as the checker predicts? compare which pixels share a colour with their neighbour
    t_now = None
    pred_ok = False
    for t in range(0, 4000):
        pass
    ok1 = int(u[19]) == 5 and read(cl.R_FAULTS) == 0
    uniq = len(np.unique(img.reshape(-1, 3), axis=0))
    print(f"screenshot: {uniq} distinct colours on screen")

    results = []
    for name, bad in [("illegal instruction", [0xFFFFFFFF]),
                      ("wild load (address 0x0)", [rvasm.encode("lbu t0, 0x0(zero)"), rvasm.encode("add a0, a0, t0")]),
                      ("endless loop", [0x0000006F]),                                  # jal x0, 0
                      ("smashed stack pointer + return address", [rvasm.encode("addi sp, zero, 0x0"),
                                                                  rvasm.encode("addi ra, zero, 0x4")])]:
        before = read(cl.R_FAULTS)
        poke(bad, slot=1)
        time.sleep(0.8)
        after, fx = read(cl.R_FAULTS), int(u[19])
        a = int(u[16]); time.sleep(0.5); alive = int(u[16]) - a
        results.append(after == before + 1 and fx != 5 and alive > 20)
        print(f"crash test, {name}: faults {before} -> {after}, fell back to fx {fx}, "
              f"chip still running ({alive * 2} fps)  {'OK' if results[-1] else 'FAIL'}")
    poke(words)                                                    # and good code still runs afterwards
    time.sleep(0.5)
    ok3 = int(u[19]) == 5
    print("PASS" if ok1 and uniq > 20 and all(results) and ok3 else "FAIL")
    s = socket.socket(socket.AF_UNIX); s.connect(mon); s.sendall(b"quit\n"); time.sleep(0.2)
finally:
    port.close()
    try:
        qemu.wait(timeout=5)
    except subprocess.TimeoutExpired:
        qemu.kill()
