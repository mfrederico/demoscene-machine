# GPU → CPU mailbox benchmark

Measures the "latent port" round trip: a GPU thread writes an opcode and arguments
directly into pinned, mapped host RAM over PCIe, rings a doorbell, and spins until a
pinned CPU executor thread writes the result back. There is no memcpy and no host
synchronization. Every result is checked against the expected ALU value on the GPU.

## Build and run

```bash
./build.sh                                   # uses the CUDA 13.5 pip toolchain in ../.venv
./mailbox_bench [pingpong_iters=100000] [launch_iters=20000] [executor_cpu=2|-1]
```

## Results: RTX 3060 Laptop (sm_86, PCIe 3.0 x16), i7-10750H, driver 615.71

| Mode | Per call | Notes |
|---|---|---|
| pingpong (one kernel, N round trips) | **8.3 µs** mean; p50 8.2, p99 ~20, max ~35–85 µs | ~120k calls/s |
| per-launch (one kernel per "token") | 11.0 µs (9.7 µs over an empty launch) | |
| CUDA graph replay, device-side seq counter | 9.0 µs | graph-safe; served == expected |
| `cudaLaunchHostFunc` baseline | 32 µs | ~3.5× slower |

Changing the executor core (2, 5, 11, unpinned) makes no difference, so the cost
is in the PCIe/sysmem path rather than on the CPU side. `globaltimer` ticks in
1.024 µs steps on this GPU.

## Ideas for lowering latency

- Have the CPU write the response into **device** memory (GDRCopy / BAR1 mapping),
  so the GPU spins on its own VRAM instead of making a PCIe read on every poll.
- Batch many sequences' requests into one doorbell (ring buffer). That amortizes
  the cost across a batch.
