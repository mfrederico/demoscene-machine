# bincode in Docker

The **GPU side** (PyTorch, the latent port, training) runs in the container. The
**chipset window** (Unicorn + SDL + audio) runs natively on your desktop, and the two talk
through `/dev/shm/bincode_chip`. That avoids passing X11 and audio into the container.

```
host desktop:  .venv/bin/python chipset/host.py            # window + sound
container:     docker/run.sh python ...                    # GPU, port, model  --ipc=host-->  same /dev/shm
```

## One-time host setup (needs sudo, Ubuntu 26.04)

```bash
# 1. start Docker (installed but disabled)
sudo systemctl enable --now docker

# 2. NVIDIA container toolkit (not in Ubuntu's archive; NVIDIA's apt repo)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# 3. run docker without sudo (log out and back in afterwards, or `newgrp docker`)
sudo usermod -aG docker $USER
```

Membership of the `docker` group is effectively root on this machine. If you'd rather not
grant that, skip step 3 and run the helper with `sudo`. The container still runs as your
uid via `--user`.

## Use

```bash
docker/run.sh build        # ~3-4 GB of wheels; one time
docker/run.sh gpu-check    # nvidia-smi + torch.cuda inside the container
docker/run.sh test         # port tests
docker/run.sh chip-test    # CHIP_STR end to end
docker/run.sh python train/arith.py --steps 100 --eval-every 100 --eval-n 50 --ckpt train/ckpt_docker
```

To watch the container drive the real window: start `.venv/bin/python chipset/host.py` on the
host first, then run something in the container that fires chip opcodes.

## Notes

- The container compiles the port extension into `port/build-container/`, so it never
  overwrites the host's `port/build/` (`BINCODE_BUILD_DIR`).
- `-v /work/.venv` hides the host venv inside the container. The container uses `/opt/venv`.
- Base image Ubuntu 24.04 (glibc 2.39) also sidesteps the CUDA 13.0 vs glibc 2.42 `rsqrt`
  header clash seen on the host.
- GPU latency through the container is native: it's the same driver and the same
  pinned-memory path, with no VM or IOMMU in between.
