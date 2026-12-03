#!/usr/bin/env bash
# Build stub.elf: the ~25-instruction boot stub (see stub.S).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
clang --target=riscv32-unknown-elf -march=rv32im_zicsr -mabi=ilp32 -mno-relax -c stub.S -o stub.o
"$HERE/../../.venv/bin/python" -m ziglang ld.lld -Ttext=0x80000000 --no-relax -e _start -o stub.elf stub.o
llvm-objdump -d stub.elf 2>/dev/null | grep -cE "^8" || true
ls -l stub.elf
