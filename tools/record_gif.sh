#!/usr/bin/env bash
# Record a demo as an animated GIF: start a headless bare machine, sample its screen straight
# from guest RAM at FPS frames per second while the model runs, and encode with ffmpeg.
#
#   tools/record_gif.sh OUT.gif [FPS] [runner args...]
#   tools/record_gif.sh docs/demo.gif 5 --seed 3 --max-new 6000
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:?usage: record_gif.sh OUT.gif [FPS] [runner args]}"; FPS="${2:-5}"; shift; shift || true
GGUF="${BINCODE_GGUF:-models/bincode-bare-small-Q8_0.gguf}"; HEAD="${BINCODE_HEAD:-models/bincode-bare-small}"
export BINCODE_BARE_SHM=/dev/shm/bincode_bare_gif
RAW="$(mktemp --suffix=.raw)"; rm -f "$BINCODE_BARE_SHM"
chipset/bare/run.sh --headless & QPID=$!
trap 'kill $QPID $CPID 2>/dev/null || true; rm -f "$RAW"' EXIT
until [ "$(stat -c %s "$BINCODE_BARE_SHM" 2>/dev/null)" = 67108864 ]; do sleep 0.1; done
# screen: 320x200 words at guest 0x82000000 = offset 0x02000000 in the RAM file
python3 - "$BINCODE_BARE_SHM" "$RAW" "$FPS" <<'PY' & CPID=$!
import sys, time, signal
shm, raw, fps = sys.argv[1], sys.argv[2], float(sys.argv[3])
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
f, o, t = open(shm, "rb"), open(raw, "wb"), time.time()
while True:
    f.seek(0x02000000); o.write(f.read(320 * 200 * 4)); o.flush()
    t += 1 / fps; time.sleep(max(0, t - time.time()))
PY
runner/bincode_run -m "$GGUF" --head "$HEAD" --bare -ngl 99 --temp 0.4 --max-new 9000 --ctx 12000 "$@" | tail -3
kill $CPID 2>/dev/null || true; wait $CPID 2>/dev/null || true
ffmpeg -loglevel error -y -f rawvideo -pixel_format bgr0 -video_size 320x200 -framerate "$FPS" -i "$RAW" \
  -vf "split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" "$OUT"
ls -lh "$OUT"
