# bincode GPU container: PyTorch (CUDA 13.0) + the latent-port toolchain.
# The NVIDIA driver comes from the host via the NVIDIA container toolkit (--gpus all).
# The chipset window normally runs on the host desktop; this container reaches it through
# /dev/shm/bincode_chip (docker run --ipc=host). See docker/README.md.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev g++ clang ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.24 /uv /usr/local/bin/uv
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1
RUN uv venv --python /usr/bin/python3.12 /opt/venv

COPY requirements.lock /tmp/requirements.lock
RUN uv pip install --python /opt/venv/bin/python "torch==2.14.1" \
        --index-url https://download.pytorch.org/whl/cu130 \
    && uv pip install --python /opt/venv/bin/python -r /tmp/requirements.lock \
    # the cu13 runtime wheel ships only libcudart.so.13; torch extensions link -lcudart
    && ln -sf libcudart.so.13 /opt/venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    BINCODE_BUILD_DIR=/work/port/build-container \
    HF_HOME=/hf \
    HOME=/tmp \
    TORCH_CUDA_ARCH_LIST=8.6

WORKDIR /work
CMD ["bash"]
