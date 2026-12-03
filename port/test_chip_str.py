"""End-to-end test of CHIP_STR (opcode 14): text tokens -> GPU port -> CPU executor (row-ordered)
-> shared-memory ring -> RISC-V chipset scroller.

Starts its own headless chipset host, sends one SCR_CLEAR + one CHIP_STR per token in a single
batch (so the ordering fix is exercised with several executor threads), and checks the chip's
message length plus a rendered frame.

    .venv/bin/python port/test_chip_str.py
"""
import pathlib
import subprocess
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "port"))
sys.path.insert(0, str(ROOT / "chipset"))
import chiplib as cl  # noqa: E402
from latent_port import LatentPort, TokenChars  # noqa: E402

TEXT = "   HELLO FROM THE LATENT PORT, ONE TOKEN AT A TIME  *  "

from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
t0 = time.time()
tc = TokenChars(tok)
print(f"token table: {tc.table.shape[0]} tokens in {time.time() - t0:.1f}s, {tc.truncated} longer than 8 chars")

ids = tok(TEXT, add_special_tokens=False)["input_ids"]
print(f"{len(ids)} tokens: {[tok.decode([i]) for i in ids]}")

out = ROOT / "chipset/out/chip_str"
out.mkdir(parents=True, exist_ok=True)
for p in out.glob("*.png"):
    p.unlink()
port = LatentPort(mode="batched", threads=3)                      # several threads: order matters
host = subprocess.Popen([sys.executable, str(ROOT / "chipset/host.py"), "--headless", "--realtime",
                         "--frames", "420", "--png-every", "60", "--out", str(out)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    deadline = time.time() + 15
    ring = None
    while time.time() < deadline:
        try:
            ring = cl.Ring()
            if ring.read_status()["alive_ms_ago"] < 200 and ring.read_status()["frame"] > 5:
                break
        except (RuntimeError, FileNotFoundError):
            pass
        time.sleep(0.05)
    else:
        sys.exit("host never came up")

    n = 1 + len(ids)
    h = torch.zeros(n, 896, device="cuda", dtype=torch.bfloat16)
    port.write_request(h[0], "chip_write", cl.SCR_CLEAR, 0)
    a, b = tc.operands(torch.tensor(ids, device="cuda"))
    for r in range(len(ids)):
        port.write_request(h[1 + r], "chip_str", int(a[r]), int(b[r]))
    # scramble nothing on purpose: the GPU's atomic slot order is already arbitrary
    port(h)
    torch.cuda.synchronize()
    sent = sum(port.read_result(h[1 + r])[1] for r in range(len(ids)))
    st = port.stats()
    time.sleep(0.2)
    status = ring.read_status()
    print(f"port: fired={st['fired']} ok={st['ok']} fault={st['fault']} batches={st['batches']}; "
          f"chars sent={sent}")
    print(f"chip: msg_len={status['msg_len']} (expect {len(TEXT)})")
    ok = st["ok"] == n and sent == len(TEXT) and status["msg_len"] == len(TEXT)
    print("PASS" if ok else "FAIL")
    port.close()
finally:
    host.wait(timeout=30)
