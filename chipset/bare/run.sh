#!/usr/bin/env bash
# An empty RISC-V machine: a screen device, a serial port wired to the sound card, a timer, RAM,
# and the boot stub. Nothing is drawn or played until something is written into its memory.
#
#   chipset/bare/run.sh              window + sound
#   chipset/bare/run.sh --headless   no window; serial to $AUDIO_OUT (default /dev/null), monitor on $MON
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
QEMU="${BINCODE_QEMU:-qemu-system-riscv32}"
[ -f "$HERE/stub.elf" ] || "$HERE/build.sh"
SHM="${BINCODE_BARE_SHM:-/dev/shm/bincode_bare}"
rm -f "$SHM"
ARGS=(-machine virt,memory-backend=mem -m 64M
      -object "memory-backend-file,id=mem,size=64M,mem-path=$SHM,share=on"
      -bios none -kernel "$HERE/stub.elf" -device ramfb)
if [ "${1:-}" = "--headless" ]; then
  exec "$QEMU" "${ARGS[@]}" -display none -serial "file:${AUDIO_OUT:-/dev/null}" -monitor "${MON:-none}"
else
  "$QEMU" "${ARGS[@]}" -display "${DISPLAY_BACKEND:-gtk,zoom-to-fit=on}" -name "bincode bare RISC-V" \
      -serial file:/dev/stdout -monitor none </dev/null | aplay -q -t raw -f S16_LE -r 44100 -c 1
fi
