# bincode demo chipset

A demo "custom chip" written as RISC-V firmware (`firmware/chip.elf`, RV32IM, freestanding,
about 17 KB). It runs inside the Unicorn emulator, which sandboxes it (4 MB address space,
a time limit on every call), and it is driven by register writes, like 80s hardware.

```
model --latent port--> executor --CHIP_WRITE/READ--> /dev/shm/bincode_chip --vblank latch--> chip.elf
                                                                                    |
                                                    SDL2 window 320x200 + 44.1 kHz audio
```

## Run

```bash
chipset/firmware/build.sh                       # clang (riscv32) + ld.lld from the ziglang wheel
.venv/bin/python chipset/host.py                # window + sound; keys 1-5 effect, P palette, F fullscreen
.venv/bin/python chipset/demo_driver.py         # in another terminal: beat-synced driving via the ring
.venv/bin/python chipset/host.py --bench        # firmware cost per effect
.venv/bin/python chipset/host.py --headless --frames 600 --png-every 60 --wav chipset/out/demo.wav
```

## Port opcodes

| op | meaning | returns |
|---|---|---|
| 12 `CHIP_WRITE` | a = register, b = value. Queued, applied at the next frame | current frame number |
| 13 `CHIP_READ`  | a = register (0x80 frame, 0x81 row, 0x82 beat, 0x83 fx) | the value |

Both return a fault if no host is running (the heartbeat is more than 1 s old).

## Registers (`firmware/regs.h`)

| reg | name | value |
|---|---|---|
| 0x00 | FX | 0 plasma, 1 starfield, 2 rotozoom, 3 tunnel, 4 raster bars |
| 0x01 | FX_SPEED | time step per frame (default 4) |
| 0x02 | PAL | 0 fire, 1 ocean, 2 rainbow, 3 copper |
| 0x03 | PAL_CYCLE | palette rotation per frame |
| 0x04 / 0x05 | FLASH / FLASH_AUTO | flash now / flash on every beat |
| 0x10 / 0x11 / 0x12 | SCR_CHAR / SCR_SPEED / SCR_CLEAR | scroller text, one character per write |
| 0x20-0x23 | NOTE0-3 | trigger: note \| vol << 8 (ch 0 pulse25, 1 pulse50, 2 triangle, 3 noise/kick) |
| 0x24-0x27 | DECAY0-3 | envelope decay per frame |
| 0x30 | TEMPO | frames per row (default 7, about 128 BPM) |
| 0x31 | PAT_CELL | row \| ch << 8 \| note << 16 \| vol << 24 (64-row pattern) |
| 0x32 / 0x33 / 0x34 | PLAY / PAT_CLEAR / PAT_CLEAR_CH | |

Cost per frame, effect plus synth, in the emulator: plasma 4.0 ms, starfield 3.2, rotozoom 3.5,
tunnel 4.6, raster about 6. The budget at 60 fps is 16.7 ms.
