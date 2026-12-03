#!/usr/bin/env bash
# Build the bincode runner against the llama.cpp build in third_party/llama.cpp/build.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
L="$ROOT/third_party/llama.cpp"
CU="$ROOT/.venv/lib/python3.12/site-packages/nvidia/cu13/lib"
g++ -O2 -std=c++17 -Wno-deprecated-declarations "$ROOT/runner/bincode_run.cpp" -o "$ROOT/runner/bincode_run" \
  -I"$L/include" -I"$L/ggml/include" -L"$L/build/bin" -lllama -lggml -lggml-base -lpthread \
  -Wl,-rpath,"$L/build/bin" -Wl,-rpath,"$CU"
ls -l "$ROOT/runner/bincode_run"
