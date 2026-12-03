"""Chipset host: runs chip.elf and shows it in an SDL2 window with audio.

    .venv/bin/python chipset/host.py                       # window + sound, consumes the ring
    .venv/bin/python chipset/host.py --headless --frames 600 --png-every 60 --wav out/demo.wav
    .venv/bin/python chipset/host.py --bench               # firmware cost per effect

Keys: ESC/Q quit, F fullscreen, 1-5 effect, P palette.
"""
import argparse
import ctypes
import pathlib
import struct
import sys
import time
import wave
import zlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chiplib as cl  # noqa: E402

DEFAULT_ELF = HERE / "firmware/chip.elf"


def save_png(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    pathlib.Path(path).write_bytes(png)


class Host:
    def __init__(self, elf, use_ring=True):
        self.chip = cl.Chip(elf)
        self.ring = cl.Ring(create=True) if use_ring else None
        self.frames = 0
        self.cmds_total = 0

    def step(self, extra=()):
        pairs = list(extra)
        if self.ring:
            pairs += self.ring.drain()
        if pairs:
            self.chip.cmds(pairs)
            self.cmds_total += len(pairs)
        rgb, audio = self.chip.frame()
        self.frames += 1
        if self.ring:
            c = self.chip
            self.ring.publish_status(c.read(cl.R_FRAME), c.read(cl.R_ROW), c.read(cl.R_BEAT),
                                     c.read(cl.R_CUR_FX), c.read(cl.R_MSG_LEN))
        return rgb, audio


def run_headless(h, args):
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audio_chunks = []
    t0 = time.perf_counter()
    for f in range(args.frames):
        extra = []
        if args.cycle and f % args.cycle == 0:                    # self-demo without a driver
            k = f // args.cycle
            extra = [(cl.FX, k % 5), (cl.PAL, (k // 5 + k) % 4)]
        rgb, audio = h.step(extra)
        audio_chunks.append(audio.copy())
        if args.realtime:
            lag = t0 + (f + 1) / 60 - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
        if args.png_every and f % args.png_every == args.png_every - 1:
            save_png(out / f"frame_{f + 1:05d}.png", rgb)
    dt = time.perf_counter() - t0
    print(f"{args.frames} frames in {dt:.2f}s = {args.frames / dt:.0f} fps (headless), "
          f"{h.cmds_total} register writes latched")
    if args.wav:
        with wave.open(str(args.wav), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(cl.SR)
            w.writeframes(np.concatenate(audio_chunks).astype("<i2").tobytes())
        print(f"wrote {args.wav}")


def run_bench(h):
    for fx in range(5):
        h.chip.write(cl.FX, fx)
        h.chip.frame()
        t0 = time.perf_counter()
        n = 60
        for _ in range(n):
            h.chip.call("chip_frame")
        dt = (time.perf_counter() - t0) / n
        print(f"  {cl.FX_NAMES[fx]:10s} {dt * 1000:6.2f} ms/frame  ({1 / dt:5.0f} fps max)")


def run_window(h, args):
    import sdl2
    if sdl2.SDL_Init(sdl2.SDL_INIT_VIDEO | sdl2.SDL_INIT_AUDIO) != 0:
        raise RuntimeError(sdl2.SDL_GetError().decode())
    win = sdl2.SDL_CreateWindow(b"bincode chipset", sdl2.SDL_WINDOWPOS_CENTERED, sdl2.SDL_WINDOWPOS_CENTERED,
                                cl.W * args.scale, cl.H * args.scale,
                                sdl2.SDL_WINDOW_SHOWN | sdl2.SDL_WINDOW_RESIZABLE)
    ren = sdl2.SDL_CreateRenderer(win, -1, sdl2.SDL_RENDERER_ACCELERATED)
    sdl2.SDL_SetHint(sdl2.SDL_HINT_RENDER_SCALE_QUALITY, b"0")
    sdl2.SDL_RenderSetLogicalSize(ren, cl.W, cl.H)
    tex = sdl2.SDL_CreateTexture(ren, sdl2.SDL_PIXELFORMAT_RGB24, sdl2.SDL_TEXTUREACCESS_STREAMING, cl.W, cl.H)
    want = sdl2.SDL_AudioSpec(cl.SR, sdl2.AUDIO_S16SYS, 1, 512)
    have = sdl2.SDL_AudioSpec(0, 0, 0, 0)
    dev = sdl2.SDL_OpenAudioDevice(None, 0, want, have, 0)
    if not dev:
        print("no audio device:", sdl2.SDL_GetError().decode())
    else:
        sdl2.SDL_PauseAudioDevice(dev, 0)
    ev = sdl2.SDL_Event()
    fullscreen, running, pal = False, True, 0
    target = 3 * cl.SPF * 2                              # keep ~3 frames of audio queued
    t_last, n_last = time.perf_counter(), 0
    while running:
        extra = []
        while sdl2.SDL_PollEvent(ctypes.byref(ev)):
            if ev.type == sdl2.SDL_QUIT:
                running = False
            elif ev.type == sdl2.SDL_KEYDOWN:
                k = ev.key.keysym.sym
                if k in (sdl2.SDLK_ESCAPE, sdl2.SDLK_q):
                    running = False
                elif k == sdl2.SDLK_f:
                    fullscreen = not fullscreen
                    sdl2.SDL_SetWindowFullscreen(win, sdl2.SDL_WINDOW_FULLSCREEN_DESKTOP if fullscreen else 0)
                elif sdl2.SDLK_1 <= k <= sdl2.SDLK_5:
                    extra.append((cl.FX, k - sdl2.SDLK_1))
                elif k == sdl2.SDLK_p:
                    pal = (pal + 1) % 4
                    extra.append((cl.PAL, pal))
        queued = sdl2.SDL_GetQueuedAudioSize(dev) if dev else 0
        if dev and queued >= target:
            sdl2.SDL_Delay(1)
            continue
        rgb, audio = h.step(extra)
        if dev:
            buf = audio.tobytes()
            sdl2.SDL_QueueAudio(dev, buf, len(buf))
        else:
            time.sleep(1 / 60)
        data = np.ascontiguousarray(rgb)
        sdl2.SDL_UpdateTexture(tex, None, data.ctypes.data_as(ctypes.c_void_p), cl.W * 3)
        sdl2.SDL_RenderClear(ren)
        sdl2.SDL_RenderCopy(ren, tex, None, None)
        sdl2.SDL_RenderPresent(ren)
        now = time.perf_counter()
        if now - t_last >= 2:
            st = h.ring.read_status() if h.ring else {}
            sdl2.SDL_SetWindowTitle(win, f"bincode chipset  {(h.frames - n_last) / (now - t_last):.0f} fps  "
                                         f"fx={cl.FX_NAMES[st.get('fx', 0)]} beat={st.get('beat', 0)} "
                                         f"cmds={h.cmds_total}".encode())
            t_last, n_last = now, h.frames
    if dev:
        sdl2.SDL_CloseAudioDevice(dev)
    sdl2.SDL_DestroyTexture(tex); sdl2.SDL_DestroyRenderer(ren); sdl2.SDL_DestroyWindow(win)
    sdl2.SDL_Quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elf", default=str(DEFAULT_ELF))
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--png-every", type=int, default=0)
    ap.add_argument("--cycle", type=int, default=0, help="headless: switch effect every N frames")
    ap.add_argument("--wav", default=None)
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--no-ring", action="store_true")
    ap.add_argument("--realtime", action="store_true", help="headless: pace at 60 fps")
    args = ap.parse_args()
    h = Host(args.elf, use_ring=not args.no_ring and not args.bench)
    if args.bench:
        run_bench(h)
    elif args.headless:
        run_headless(h, args)
    else:
        run_window(h, args)


if __name__ == "__main__":
    main()
