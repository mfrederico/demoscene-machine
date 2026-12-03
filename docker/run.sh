#!/usr/bin/env bash
# bincode container helper.
#   docker/run.sh build                 build the image (bincode-gpu)
#   docker/run.sh gpu-check             nvidia-smi + torch sees the GPU
#   docker/run.sh test                  port tests (no model download)
#   docker/run.sh chip-test             CHIP_STR end-to-end (starts its own headless chipset)
#   docker/run.sh shell                 interactive shell in /work
#   docker/run.sh <command...>          anything else, e.g. python train/arith.py --steps 100
#
# The repo is bind-mounted at /work (edits on the host show up live). Your Hugging Face
# cache is mounted at /hf, so models already downloaded on the host are reused. --ipc=host
# shares /dev/shm, so a chipset window running on the host desktop receives the container's
# port writes.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMG=bincode-gpu
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"

run() {
  local tty=()
  [ -t 0 ] && [ -t 1 ] && tty=(-it)
  docker run --rm "${tty[@]}" \
    --gpus all \
    --ipc=host \
    --user "$(id -u):$(id -g)" \
    -v "$ROOT":/work \
    -v /work/.venv \
    -v "$HF_CACHE":/hf \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$IMG" "$@"
}

case "${1:-shell}" in
  build)     docker build -t "$IMG" "$ROOT/docker" ;;
  gpu-check) run bash -c 'nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv &&
                          python -c "import torch; print(\"torch\", torch.__version__, \"cuda ok:\", torch.cuda.is_available(), torch.cuda.get_device_name(0))"' ;;
  test)      run python port/test_port.py --skip-model ;;
  chip-test) run python port/test_chip_str.py ;;
  shell)     run bash ;;
  *)         run "$@" ;;
esac
