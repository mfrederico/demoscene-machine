#!/usr/bin/env bash
# Builds the standalone benchmarks with the pip CUDA 13.0 toolchain in ../.venv.
# -isystem: CUDA 13.0 headers clash with glibc 2.42's rsqrt unless treated as system headers.
# -cudart shared: the 13.0 runtime wheel has no static cudart/cudadevrt.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CUDA="$(cd "$HERE/../.venv/lib/python3.12/site-packages/nvidia/cu13" && pwd)"
FLAGS=(-O3 -std=c++20 -arch=sm_86 -isystem "$CUDA/include" -cudart shared
       -L"$CUDA/lib" -Xlinker -rpath,"$CUDA/lib" -Xcompiler -O3,-march=native -lineinfo)
for b in mailbox_bench multilane_bench batch_bench; do
  "$CUDA/bin/nvcc" "${FLAGS[@]}" "$HERE/$b.cu" -o "$HERE/$b" -lpthread
  echo "built $HERE/$b"
done
