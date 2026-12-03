#!/usr/bin/env bash
# Build chipq.elf: the same chip.c as the Unicorn build, plus a bare-metal main for QEMU virt.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/../../.venv/bin/python"
cd "$HERE"
CF="--target=riscv32-unknown-elf -march=rv32im_zicsr -mabi=ilp32 -O2 -ffreestanding -fno-builtin -nostdlib
    -mno-relax -msmall-data-limit=0 -fno-pic -mcmodel=medany -Wall -Wextra -Wno-unused-parameter"
# boots blank and silent until the first port write; BOOT_DEMO=1 builds the old power-on demo instead
[ -n "${BOOT_DEMO:-}" ] || CF="$CF -DCHIP_BOOT_IDLE"
clang $CF -Wno-unused-const-variable -c ../firmware/chip.c -o chip.o
clang $CF -c qemu_main.c -o qemu_main.o
"$PY" -m ziglang ld.lld -T linker.ld --no-relax -o chipq.elf qemu_main.o chip.o
ls -l chipq.elf
