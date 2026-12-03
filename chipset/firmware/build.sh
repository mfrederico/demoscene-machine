#!/usr/bin/env bash
# Build chip.elf (RV32IM, freestanding) with system clang + lld from the ziglang pip package.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/../../.venv/bin/python"
cd "$HERE"
"$PY" gen_tables.py
clang --target=riscv32-unknown-elf -march=rv32im -mabi=ilp32 -O2 \
  -ffreestanding -fno-builtin -nostdlib -mno-relax -msmall-data-limit=0 \
  -fno-pic -Wall -Wextra -Wno-unused-parameter -c chip.c -o chip.o
clang --target=riscv32-unknown-elf -march=rv32im -mabi=ilp32 -O2 -ffreestanding -fno-builtin -nostdlib \
  -mno-relax -msmall-data-limit=0 -fno-pic -c user_plain.c -o user_plain.o
"$PY" -m ziglang ld.lld -T linker.ld --no-relax -o chip.elf chip.o user_plain.o
ls -l chip.elf
