#!/usr/bin/env bash
# Boot the chipset on a QEMU RISC-V machine. The port ring is inside the guest's RAM, which QEMU
# backs with /dev/shm/bincode_qemu, so the latent-port executor writes into this machine's memory.
#
#   chipset/qemu/run.sh              window + sound   (needs: sudo apt install qemu-system-riscv qemu-system-gui)
#   chipset/qemu/run.sh --headless   no window; PCM to $AUDIO_OUT (default /dev/null), monitor on $MON
#
# To make the port talk to this machine instead of the Python chipset:
#   export BINCODE_CHIP_SHM=/dev/shm/bincode_qemu BINCODE_CHIP_OFF=0x03000000
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
QEMU="${BINCODE_QEMU:-qemu-system-riscv32}"
command -v "$QEMU" >/dev/null || { echo "no $QEMU: sudo apt install qemu-system-riscv qemu-system-gui" >&2; exit 1; }
[ -f "$HERE/chipq.elf" ] || "$HERE/build.sh"
ARGS=(-machine virt,memory-backend=mem -m 64M
      -object memory-backend-file,id=mem,size=64M,mem-path=/dev/shm/bincode_qemu,share=on
      -bios none -kernel "$HERE/chipq.elf" -device ramfb)
if [ "${1:-}" = "--headless" ]; then
  exec "$QEMU" "${ARGS[@]}" -display none -serial "file:${AUDIO_OUT:-/dev/null}" -monitor "${MON:-none}"
else
  # the chip's sound comes out of the UART as raw PCM (no tty use, so this also works as a background job)
  "$QEMU" "${ARGS[@]}" -display "${DISPLAY_BACKEND:-gtk,zoom-to-fit=on}" -name "bincode chip (RISC-V)" \
      -serial file:/dev/stdout -monitor none </dev/null | aplay -q -t raw -f S16_LE -r 44100 -c 1
fi
