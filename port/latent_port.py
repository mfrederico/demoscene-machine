"""latent_port — Python side of the GPU->CPU residual-stream port.

    port = LatentPort(mode="batched", capacity=65536, threads=1)   # one doorbell per call
    port = LatentPort(mode="lanes", lanes=32, threads=4)           # per-token mailboxes
    handle = port.attach(model, layer=12)   # forward hook on a decoder layer
    ...
    handle.remove(); port.close()
"""
import importlib.util
import os
import pathlib
import sys

import torch

_HERE = pathlib.Path(__file__).resolve().parent
_ext = None


def _cuda_home():
    """CUDA toolkit from the pip `nvidia` wheels of whichever Python is running (host venv or
    container), unless CUDA_HOME is already set."""
    spec = importlib.util.find_spec("nvidia")
    for loc in (spec.submodule_search_locations if spec else []):
        p = pathlib.Path(loc) / "cu13"
        if (p / "bin/nvcc").exists():
            return p
    raise RuntimeError("no CUDA toolkit: install the nvidia-cuda-nvcc==13.0.* wheels or set CUDA_HOME")

OPS = {"nop": 0, "add": 1, "sub": 2, "mul": 3, "xor": 4, "and": 5, "or": 6,
       "shl": 7, "shr": 8, "lt": 9, "divu": 10, "remu": 11,
       "chip_write": 12, "chip_read": 13, "chip_str": 14}   # 12-14 -> demo chipset (chipset/host.py)


def _load():
    global _ext
    if _ext is None:
        if "CUDA_HOME" not in os.environ:
            os.environ["CUDA_HOME"] = str(_cuda_home())
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
        bin_dir = str(pathlib.Path(sys.executable).parent)         # ninja lives next to python
        if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        from torch.utils.cpp_extension import load
        _ext = load(
            name="latent_port_ext",
            sources=[str(_HERE / "latent_port_ext.cu")],
            extra_include_paths=[str(_HERE)],
            extra_cuda_cflags=["-O3", "-std=c++20"],
            extra_cflags=["-O3", "-std=c++20"],
            # separate build dirs so a container build never overwrites the host's .so
            build_directory=str(_mk(pathlib.Path(os.environ.get("BINCODE_BUILD_DIR", _HERE / "build")))),
            verbose=False,
        )
    return _ext


def _mk(p):
    p.mkdir(parents=True, exist_ok=True)
    return p


# physical cores 1-5, then hyperthread siblings; core 0 left for Python/launches
DEFAULT_CPUS = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]


class LatentPort:
    def __init__(self, mode="batched", lanes=32, capacity=65536, threads=1, cpus=DEFAULT_CPUS,
                 work_ns=0, in_off=0, out_off=None, enable_thresh=16.0, scale=8.0,
                 timeout_us=20000):
        self.ext = _load()
        self.IN_W, self.OUT_W = self.ext.IN_W, self.ext.OUT_W
        self.in_off = in_off
        self.out_off = in_off + self.IN_W if out_off is None else out_off
        self.enable_thresh, self.scale, self.timeout_us = enable_thresh, scale, timeout_us
        self.mode = mode
        if mode == "batched":
            self.ext.start_batched(capacity, threads, list(cpus), work_ns)
        elif mode == "lanes":
            self.ext.start(lanes, threads, list(cpus), work_ns)
        else:
            raise ValueError(f"mode must be 'batched' or 'lanes', not {mode!r}")

    def close(self):
        self.ext.stop()

    # -- core op ---------------------------------------------------------
    def __call__(self, h):
        """Peek/execute/poke in place on h[..., D]."""
        self.ext.forward(h, self.in_off, self.out_off, self.enable_thresh,
                         self.scale, self.timeout_us)
        return h

    def stats(self):
        f, ok, fault, to = self.ext.stats().tolist()
        return {"fired": f, "ok": ok, "fault": fault, "timeout": to,
                "batches": self.ext.batches(),
                "served_per_thread": self.ext.served_per_thread()}

    # -- HF integration --------------------------------------------------
    def attach(self, model, layer):
        """Run the port on the output of decoder layer `layer` (before layer+1)."""
        block = _decoder_layers(model)[layer]

        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self(h)
            return out

        return block.register_forward_hook(hook)

    # -- encode / decode helpers (what a trained adapter would learn) -----
    def write_request(self, h_row, op, a, b, enable=None):
        s = self.scale
        o = self.in_off
        h_row[o] = (self.enable_thresh * 2) if enable is None else enable
        op = OPS[op] if isinstance(op, str) else op
        for i in range(4):
            h_row[o + 1 + i] = s if (op >> i) & 1 else -s
        for i in range(32):
            h_row[o + 5 + i] = s if (a >> i) & 1 else -s
            h_row[o + 37 + i] = s if (b >> i) & 1 else -s

    def read_result(self, h_row):
        v = h_row[self.out_off:self.out_off + self.OUT_W].float().cpu()
        ok = bool(v[0] > 0)
        r = sum(1 << i for i in range(32) if v[1 + i] > 0)
        return ok, r


class TokenChars:
    """Fixed table: token id -> CHIP_STR operands (a, b) holding up to 8 printable ASCII chars
    of the token's text (little-endian: b = chars 0..3, a = chars 4..7). The write head
    only decides *when* to fire CHIP_STR; *what* is sent is the token being written."""

    MAX = 8

    def __init__(self, tok, device="cuda", strip='"\n\r\t'):
        V = len(tok)
        texts = tok.batch_decode([[i] for i in range(V)])
        tab = torch.zeros(V, 2, dtype=torch.int64)
        truncated = 0
        for i, t in enumerate(texts):
            cs = [ord(c) for c in t if 32 <= ord(c) < 127 and c not in strip]
            if len(cs) > self.MAX:
                truncated += 1
                cs = cs[:self.MAX]
            b = sum(c << (8 * k) for k, c in enumerate(cs[:4]))
            a = sum(c << (8 * k) for k, c in enumerate(cs[4:8]))
            tab[i, 0], tab[i, 1] = a, b
        self.table = tab.to(device)
        self.truncated = truncated

    def operands(self, ids):
        """ids [...] -> (a, b) int64 tensors of the same shape."""
        t = self.table[ids]
        return t[..., 0], t[..., 1]

    @staticmethod
    def unpack(a, b):
        return "".join(chr((x >> (8 * k)) & 0xFF) for x in (b, a) for k in range(4)
                       if (x >> (8 * k)) & 0xFF)


class InputIds:
    """Captures the input token ids of every forward pass (prefill or one decode step),
    so a port hook deeper in the network knows which token each row is."""

    def __init__(self, model):
        self.ids = None
        emb = model.get_input_embeddings()
        self.handle = emb.register_forward_pre_hook(self._pre)

    def _pre(self, _mod, args):
        self.ids = args[0]

    def remove(self):
        self.handle.remove()


def _decoder_layers(model):
    for path in ("model.language_model.layers", "model.layers", "model.model.layers",
                 "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise ValueError("can't find decoder layers on this model")
