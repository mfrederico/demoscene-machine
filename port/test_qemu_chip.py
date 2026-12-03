"""GPU port -> CPU executor -> QEMU RISC-V machine memory -> chip firmware, end to end.

Boots chipset/qemu/chipq.elf headless, fires chip opcodes through the real latent port
(tunnel effect, ocean palette, scroller text via CHIP_STR, a beat read), then takes a
screenshot through the QEMU monitor.

    BINCODE_QEMU=/path/to/qemu-system-riscv32 .venv/bin/python port/test_qemu_chip.py
"""
import os
import pathlib
import socket
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
os.environ["BINCODE_CHIP_SHM"] = "/dev/shm/bincode_qemu"
os.environ["BINCODE_CHIP_OFF"] = "0x03000000"
sys.path.insert(0, str(ROOT / "port"))
sys.path.insert(0, str(ROOT / "chipset"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import chiplib as cl  # noqa: E402
from latent_port import LatentPort, TokenChars  # noqa: E402

out = ROOT / "chipset/out/qemu"
out.mkdir(parents=True, exist_ok=True)
mon = pathlib.Path("/dev/shm/bincode_qemu_mon.sock")
port = LatentPort(mode="batched", threads=2)            # build/load the extension first
env = dict(os.environ, MON=f"unix:{mon},server,nowait", AUDIO_OUT=str(out / "audio.raw"))
qemu = subprocess.Popen([str(ROOT / "chipset/qemu/run.sh"), "--headless"], env=env)
try:
    time.sleep(2.5)
    TEXT = "   HELLO RISC-V, THIS CAME FROM A GPU KERNEL  *  "
    chars = [TEXT[i:i + 8] for i in range(0, len(TEXT), 8)]
    n = 4 + len(chars)
    h = torch.zeros(n, 896, device="cuda", dtype=torch.bfloat16)
    port.write_request(h[0], "chip_write", cl.FX, 3)
    port.write_request(h[1], "chip_write", cl.PAL, 1)
    port.write_request(h[2], "chip_write", cl.SCR_CLEAR, 0)
    for i, c in enumerate(chars):
        b = sum(ord(x) << (8 * k) for k, x in enumerate(c[:4]))
        a = sum(ord(x) << (8 * k) for k, x in enumerate(c[4:8]))
        port.write_request(h[3 + i], "chip_str", a, b)
    port.write_request(h[n - 1], "chip_read", cl.R_BEAT, 0)
    port(h)
    torch.cuda.synchronize()
    st = port.stats()
    ok, beat = port.read_result(h[n - 1])
    time.sleep(4)
    s = socket.socket(socket.AF_UNIX)
    s.connect(str(mon))
    s.sendall(f"screendump {out / 'shot.ppm'}\n".encode())
    time.sleep(0.5)
    u = np.memmap("/dev/shm/bincode_qemu", dtype=np.uint32, mode="r", offset=0x03000000, shape=(32,))
    print(f"port: fired={st['fired']} ok={st['ok']} fault={st['fault']}; beat read back = {beat} (ok={ok})")
    print(f"guest: frame={u[16]} fx={u[19]} msg_len={u[21]} (expect fx=3, msg_len={len(TEXT)}); "
          f"ring head={u[2]} tail={u[3]}")
    good = st["ok"] == n and int(u[19]) == 3 and int(u[21]) == len(TEXT)
    print("PASS" if good else "FAIL")
    s.sendall(b"quit\n")
finally:
    port.close()
    try:
        qemu.wait(timeout=5)
    except subprocess.TimeoutExpired:
        qemu.kill()
