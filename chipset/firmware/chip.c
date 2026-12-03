// chip.c — bincode demo chipset firmware. RV32IM, freestanding, no libc.
//
// The host (Unicorn emulator) calls these exported functions:
//   chip_init()            once
//   chip_cmds(n)           apply n (reg, val) pairs from cmdbuf[]  — "vblank latch"
//   chip_write(reg, val)   single register write
//   chip_read(reg)         status read
//   chip_frame()           advance one 1/60 s frame: sequencer, video into fb/pal, audio into audio[]
#include <stdint.h>
#include "tables.h"
#include "font.h"
#include "regs.h"

#define W 320
#define H 200
#define SPF 735          // 44100 / 60 samples per frame
#define NCOL 240         // effect colours 0..239; 240..255 reserved for text
#define NSTARS 400

typedef uint8_t u8; typedef int16_t i16; typedef uint16_t u16; typedef uint32_t u32; typedef int32_t i32;

// ------------------------------------------------------------ exported memory
u8  fb[W * H];
u8  pal[256 * 3];
i16 audio[SPF];
u32 cmdbuf[2 * 1024];
#define CODE_SLOTS 4
#define CODE_MAX 256
// model-written pixel kernels (RV32IM words). Whole pages of their own: an emulator re-translates
// code whenever anything on the same page is written.
__attribute__((aligned(4096))) u32 code[CODE_SLOTS][1024];
u8  sin8[256];                           // handed to kernels in a3

// Platform hook: run kernel `k` for every pixel into fb; nonzero = it faulted / hung.
// QEMU build: sandboxed (trap handler + watchdog). Unicorn build: plain calls.
u32 chip_run_user(const u32 *k, u32 tt, const u8 *sin, u8 *out);

// freestanding helpers (volatile stops clang turning these back into memset calls)
void *memset(void *d, int c, unsigned n) { volatile u8 *p = d; while (n--) *p++ = (u8)c; return d; }
void *memcpy(void *d, const void *s, unsigned n) {
    volatile u8 *a = d; const u8 *b = s; while (n--) *a++ = *b++; return d;
}

static inline i32 sn(i32 i) { return SIN[i & 1023]; }          // Q14
static inline i32 cs(i32 i) { return SIN[(i + 256) & 1023]; }
static inline u32 clamp255(i32 v) { return v < 0 ? 0 : v > 255 ? 255 : (u32)v; }

static u32 rng_state = 0x9E3779B9u;
static u32 rnd(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return rng_state;
}

static u32 isqrt(u32 x) {
    u32 r = 0, b = 1u << 30;
    while (b > x) b >>= 2;
    while (b) {
        if (x >= r + b) { x -= r + b; r = (r >> 1) + b; } else r >>= 1;
        b >>= 2;
    }
    return r;
}

// angle in 1/256 turns, octant-linear approximation (plenty for a tunnel)
static u32 iatan2(i32 y, i32 x) {
    if (!x && !y) return 0;
    i32 ax = x < 0 ? -x : x, ay = y < 0 ? -y : y;
    u32 a = ax >= ay ? (u32)(ay * 32 / ax) : 64 - (u32)(ax * 32 / ay);
    if (x < 0) a = 128 - a;
    if (y < 0) a = 256 - a;
    return a & 255;
}

// --------------------------------------------------------------------- state
static u32 frame, t;
// CHIP_BOOT_IDLE (the QEMU build): nothing is shown or played at power-on. The screen stays black
// and the sequencer is held until the first register write arrives through the port; after that
// the background stays black until the writer selects an effect or runs its own routine.
#ifdef CHIP_BOOT_IDLE
#define FX_BLANK 6
static u32 idle = 1;
#else
static u32 idle;
#endif
static u32 fx, fx_speed = 4, pal_id, pal_cycle, pal_shift, flash, flash_auto = 1;
static u8 base_pal[NCOL * 3];
static u8 radius[W * H], angle[W * H], depth[W * H];
static u8 tex[256 * 256];
static i32 star_x[NSTARS], star_y[NSTARS], star_z[NSTARS];
static u8 glyph_of[128];

static const char BOOT_MSG[] =
    "      BINCODE CHIPSET ONLINE  *  RISC-V FIRMWARE IN AN EMULATOR, DRIVEN FROM INSIDE A "
    "LANGUAGE MODEL  *  WAITING FOR THE LATENT PORT...  *  GREETINGS TO ALL THE TENSORS OUT "
    "THERE  *  ";
static char msg[1024];
static u32 msg_len, msg_user, scr_pos, scr_speed = 2;

static u32 pat[64][4];                    // note | vol << 8
static u32 tempo = 7, row, tick, playing = 1;
static u32 ph[4], inc[4], vol[4], kick[4];
static u32 decay[4] = {24, 5, 10, 40};
static u32 lfsr = 1;
static u32 code_len[CODE_SLOTS], code_wr, code_slot, run_slot, faults, fx_fallback, fault_info;
u32 chip_fault_kind, chip_fault_pc;      // set by the platform sandbox when chip_run_user fails

// ------------------------------------------------------------------ palette
static void make_pal(u32 id) {
    for (u32 i = 0; i < NCOL; i++) {
        // ramp up to the middle and back down, so cycling has no hard seam
        u32 m = i < NCOL / 2 ? i : NCOL - 1 - i;
        i32 x = (i32)(m * 2 * 256 / NCOL), r, g, b;
        switch (id & 3) {
            case 0:  r = x * 3;       g = x * 3 - 255;  b = x * 3 - 510; break;     // fire
            case 1:  r = x * 3 - 510; g = x * 2 - 128;  b = x * 2;       break;     // ocean
            case 2: {                                                                // rainbow
                i32 a = (i32)(i * 1024 / NCOL);
                r = 128 + (sn(a) * 127 >> 14);
                g = 128 + (sn(a + 341) * 127 >> 14);
                b = 128 + (sn(a + 683) * 127 >> 14);
                break;
            }
            default: {                                                               // copper
                i32 a = (i32)i * 12;
                r = 140 + (sn(a) * 115 >> 14);
                g = 70 + (sn(a + 200) * 70 >> 14);
                b = 120 + (sn(a / 2 + 500) * 120 >> 14);
                break;
            }
        }
        base_pal[i * 3] = clamp255(r); base_pal[i * 3 + 1] = clamp255(g); base_pal[i * 3 + 2] = clamp255(b);
    }
}

static void build_pal(void) {
    for (u32 i = 0; i < NCOL; i++) {
        u32 j = (i + pal_shift) % NCOL;
        for (u32 c = 0; c < 3; c++) {
            u32 v = base_pal[j * 3 + c];
            pal[i * 3 + c] = (u8)(v + ((255 - v) * flash >> 8));
        }
    }
    for (u32 c = 0; c < 3; c++) pal[c] = (u8)(255 * flash >> 8);   // 0 = background black
    // text: 240..247 gradient, 248 shadow, 255 white
    static const u8 tc[8][3] = {{255,255,180},{255,240,120},{255,210,80},{255,170,60},
                                {255,120,90},{240,90,150},{200,80,220},{150,90,255}};
    for (u32 i = 0; i < 8; i++)
        for (u32 c = 0; c < 3; c++) pal[(240 + i) * 3 + c] = tc[i][c];
    for (u32 c = 0; c < 3; c++) { pal[248 * 3 + c] = 0; pal[255 * 3 + c] = 255; }
}

// ------------------------------------------------------------------ effects
static void fx_plasma(u32 tt) {
    static u16 colA[W], rowB[H], diag[W + H];
    for (i32 x = 0; x < W; x++) colA[x] = (u16)((sn(x * 6 + (i32)tt * 7) >> 7) + 128);
    for (i32 y = 0; y < H; y++) rowB[y] = (u16)((sn(y * 8 - (i32)tt * 5) >> 7) + 128);
    for (i32 k = 0; k < W + H; k++) diag[k] = (u16)((sn(k * 4 + (i32)tt * 3) >> 7) + 128);
    i32 rt = (i32)tt * 9;
    u32 i = 0;
    for (i32 y = 0; y < H; y++) {
        u32 rb = rowB[y];
        for (i32 x = 0; x < W; x++, i++) {
            u32 v = colA[x] + rb + diag[x + y] + (u32)((sn(radius[i] * 24 - rt) >> 7) + 128);
            v = (v * 15) >> 6;
            fb[i] = (u8)(v > 239 ? 239 : v);
        }
    }
}

static void star_reset(u32 s) {
    star_x[s] = (i32)(rnd() % 4096) - 2048;
    star_y[s] = (i32)(rnd() % 4096) - 2048;
    star_z[s] = 1024;
}

static void fx_stars(void) {
    memset(fb, 0, sizeof fb);
    i32 speed = (i32)fx_speed * 3;
    for (u32 s = 0; s < NSTARS; s++) {
        star_z[s] -= speed;
        if (star_z[s] < 8) star_reset(s);
        i32 z = star_z[s];
        i32 px = 160 + star_x[s] * 64 / z, py = 100 + star_y[s] * 64 / z;
        if (px < 0 || px >= W - 1 || py < 0 || py >= H - 1) { star_reset(s); continue; }
        i32 c = 239 - z * 220 / 1024;
        u8 col = (u8)(c < 1 ? 1 : c);
        u32 i = (u32)(py * W + px);
        fb[i] = col;
        if (z < 350) { fb[i + 1] = col; fb[i + W] = col; fb[i + W + 1] = col; }
    }
}

static void fx_rotozoom(u32 tt) {
    i32 a = (i32)tt * 3;
    i32 sc = 320 + (sn((i32)tt * 5) >> 6);               // Q8 zoom
    i32 du = (cs(a) * sc) >> 6, dv = (sn(a) * sc) >> 6;  // Q16 texture step per pixel
    i32 u0 = ((i32)tt * 4 << 16) - 160 * du + 100 * dv;
    i32 v0 = ((i32)tt * 2 << 16) - 160 * dv - 100 * du;
    u32 i = 0;
    for (i32 y = 0; y < H; y++) {
        i32 u = u0, v = v0;
        for (i32 x = 0; x < W; x++, i++) {
            fb[i] = tex[(((u32)v >> 16) & 255) * 256 + (((u32)u >> 16) & 255)];
            u += du; v += dv;
        }
        u0 -= dv; v0 += du;
    }
}

static void fx_tunnel(u32 tt) {
    u32 tu = tt, tv = tt * 4;
    for (u32 i = 0; i < W * H; i++) {
        u32 c = tex[((depth[i] + tv) & 255) * 256 + ((angle[i] + tu) & 255)];
        u32 d = radius[i] > 110 ? 110 : radius[i];
        fb[i] = (u8)(c * d / 110);
    }
}

static void fx_raster(u32 tt) {
    memset(fb, 0, sizeof fb);
    for (i32 b = 0; b < 7; b++) {
        i32 cy = 100 + (sn((i32)tt * 6 + b * 146) * 80 >> 14);
        u32 hue = (u32)b * 16;                         // shifts colour on cyclic palettes
        for (i32 k = -9; k <= 9; k++) {
            i32 y = cy + k;
            if (y < 0 || y >= H) continue;
            u32 shade = (u32)(9 - (k < 0 ? -k : k)) * 12;   // dark edge -> bright core
            memset(&fb[y * W], (int)(1 + shade + hue % 12), W);
        }
    }
}

// ----------------------------------------------------------------- scroller
static void draw_char(i32 cx, i32 cy, u32 g, u32 tint) {
    for (u32 ry = 0; ry < 7; ry++) {
        u32 bits = FONT[g][ry];
        for (u32 rx = 0; rx < 5; rx++) {
            if (!(bits & (0x10u >> rx))) continue;
            for (u32 sy = 0; sy < 2; sy++)
                for (u32 sx = 0; sx < 2; sx++) {
                    i32 x = cx + (i32)(rx * 2 + sx), y = cy + (i32)(ry * 2 + sy);
                    if (x >= 0 && x < W - 1 && y >= 0 && y < H - 1) {
                        fb[(y + 1) * W + x + 1] = 248;                        // shadow
                        fb[y * W + x] = (u8)(240 + ((ry + tint) & 7));
                    }
                }
        }
    }
}

static void scroller(u32 tt) {
    if (!msg_len) return;
    const u32 cw = 12;
    u32 total = msg_len * cw + W;
    i32 start = W - (i32)(scr_pos % total);
    for (u32 k = 0; k < msg_len; k++) {
        i32 x = start + (i32)(k * cw);
        if (x < -(i32)cw || x >= W) continue;
        i32 y = 166 + (sn(x * 3 + (i32)tt * 8) * 12 >> 14);
        u8 ch = (u8)msg[k];
        draw_char(x, y, glyph_of[ch & 127], tt / 4 + k);
    }
}

// -------------------------------------------------------------------- audio
static void trigger(u32 ch, u32 note, u32 v) {
    if (ch > 3 || note == 0 || note > 127) return;
    kick[ch] = (ch == 3 && note < 40);
    inc[ch] = NOTE_INC[kick[ch] ? note + 24 : note];
    if (ch != 3) ph[ch] = 0;
    vol[ch] = v ? v : 255;
}

static void sequencer(void) {
    if (!playing || idle) return;
    if (tick == 0) {
        for (u32 ch = 0; ch < 4; ch++) {
            u32 cell = pat[row][ch];
            if (cell & 0x7F) trigger(ch, cell & 0x7F, (cell >> 8) & 0xFF);
        }
        if ((row & 3) == 0 && flash_auto) flash = 120;
    }
    if (++tick >= tempo) { tick = 0; row = (row + 1) & 63; }
}

static inline i32 tri(u32 p) {
    u32 tr = (p & 0x80000000u) ? ~p : p;
    return (i32)(tr >> 15) - 32768;
}

static void synth(void) {
    for (u32 ch = 0; ch < 4; ch++) {
        vol[ch] = vol[ch] > decay[ch] ? vol[ch] - decay[ch] : 0;
        if (kick[ch]) inc[ch] -= inc[ch] / 6;
    }
    for (u32 n = 0; n < SPF; n++) {
        i32 s = 0;
        s += (ph[0] < 0x40000000u ? 1 : -1) * (i32)vol[0] * 26;  ph[0] += inc[0];
        s += (ph[1] & 0x80000000u ? 1 : -1) * (i32)vol[1] * 26;  ph[1] += inc[1];
        s += (tri(ph[2]) * (i32)vol[2]) >> 10;                   ph[2] += inc[2];
        if (kick[3]) {
            s += (tri(ph[3]) * (i32)vol[3]) >> 9;                ph[3] += inc[3];
        } else {
            u32 before = ph[3];
            ph[3] += inc[3] * 16;
            if (ph[3] < before) { u32 bit = (lfsr ^ (lfsr >> 1)) & 1; lfsr = (lfsr >> 1) | (bit << 14); }
            s += ((lfsr & 1) ? 1 : -1) * (i32)vol[3] * 22;
        }
        audio[n] = (i16)(s > 32767 ? 32767 : s < -32767 ? -32767 : s);
    }
}

// ------------------------------------------------------------- default song
// Original 64-row loop: Am - F - C - G, 16 rows each.
static void default_song(void) {
    static const u8 bass[4] = {45, 41, 48, 43};
    static const u8 chord[4][3] = {{57, 60, 64}, {53, 57, 60}, {60, 64, 67}, {55, 59, 62}};
    static const u8 lead[64] = {
        76,0,0,74,0,0,72,0, 74,0,76,0,81,0,0,0,   84,0,0,81,0,0,79,0, 77,0,0,0,81,0,0,0,
        79,0,0,76,0,0,79,0, 84,0,0,0,83,0,0,0,    86,0,0,83,0,0,79,0, 81,0,0,0,83,0,0,0};
    for (u32 r = 0; r < 64; r++) {
        u32 bar = r / 16;
        pat[r][0] = (u32)(chord[bar][r % 3] + 12) | (140u << 8);
        pat[r][1] = lead[r] ? (lead[r] | (200u << 8)) : 0;
        pat[r][2] = (r % 4 == 0) ? ((u32)(bass[bar] + ((r & 4) ? 12 : 0)) | (255u << 8)) : 0;
        if (r % 8 == 0)      pat[r][3] = 28 | (255u << 8);     // kick
        else if (r % 8 == 4) pat[r][3] = 70 | (200u << 8);     // snare
        else if (r % 2 == 1) pat[r][3] = 100 | (50u << 8);     // hat
        else pat[r][3] = 0;
    }
}

// ---------------------------------------------------------------- interface
void chip_write(u32 reg, u32 val) {
    if (idle) { idle = 0; row = 0; tick = 0; }
    switch (reg) {
        case REG_FX:         fx = val % 5; break;
        case REG_FX_SPEED:   fx_speed = val & 63; break;
        case REG_PAL:        pal_id = val & 3; make_pal(pal_id); break;
        case REG_PAL_CYCLE:  pal_cycle = val & 15; break;
        case REG_FLASH:      flash = val & 255; break;
        case REG_FLASH_AUTO: flash_auto = val & 1; break;
        case REG_SCR_CHAR:
            if (!msg_user) { msg_len = 0; msg_user = 1; }
            if (msg_len < sizeof msg) msg[msg_len++] = (char)(val & 127);
            break;
        case REG_SCR_SPEED:  scr_speed = val & 15; break;
        case REG_SCR_CLEAR:  msg_len = 0; msg_user = 1; scr_pos = 0; break;
        case REG_TEMPO:      tempo = val < 1 ? 1 : val > 30 ? 30 : val; break;
        case REG_PAT_CELL: {
            u32 r = val & 63, ch = (val >> 8) & 3, note = (val >> 16) & 127, v = (val >> 24) & 255;
            pat[r][ch] = note ? (note | (v << 8)) : 0;
            break;
        }
        case REG_PLAY:       playing = val & 1; break;
        case REG_CODE_BEGIN:
            code_slot = val % CODE_SLOTS; code_len[code_slot] = 0; code_wr = 0;
            if (fx == 5 && run_slot == code_slot) fx = fx_fallback;   // never run a routine that is half rewritten
            break;
        case REG_CODE_PATCH: code_wr = val < CODE_MAX ? val : CODE_MAX - 1; break;
        case REG_CODE_WORD:
            if (code_wr < CODE_MAX) {
                code[code_slot][code_wr++] = val;
                if (code_wr > code_len[code_slot]) code_len[code_slot] = code_wr;
            }
            break;
        case REG_CODE_RUN: {
            u32 sl = val % CODE_SLOTS;
            if (!code_len[sl]) break;
            for (u32 i = code_len[sl]; i <= CODE_MAX; i++) code[sl][i] = 0x00008067;   // ret
            if (fx != 5) fx_fallback = fx;
            run_slot = sl; fx = 5; fault_info = 0;
            break;
        }
        case REG_PAT_CLEAR:  memset(pat, 0, sizeof pat); break;
        case REG_PAT_CLEAR_CH:
            for (u32 r = 0; r < 64; r++) pat[r][val & 3] = 0;
            break;
        default:
            if (reg >= REG_NOTE0 && reg < REG_NOTE0 + 4) trigger(reg - REG_NOTE0, val & 127, (val >> 8) & 255);
            else if (reg >= REG_DECAY0 && reg < REG_DECAY0 + 4) decay[reg - REG_DECAY0] = val & 255;
            break;
    }
}

u32 chip_read(u32 reg) {
    switch (reg) {
        case REG_FRAME:   return frame;
        case REG_ROW:     return row;
        case REG_BEAT:    return (frame / tempo) / 4;
        case REG_CUR_FX:  return fx;
        case REG_MSG_LEN: return msg_len;
        case REG_FAULTS:  return faults;
        case REG_FAULT_INFO: return fault_info;
        case REG_CODE_LEN: return code_len[code_slot];
        default:          return 0;
    }
}

void chip_cmds(u32 n) {
    if (n > 1024) n = 1024;
    for (u32 i = 0; i < n; i++) chip_write(cmdbuf[2 * i], cmdbuf[2 * i + 1]);
}

void chip_frame(void) {
    frame++;
    t += fx_speed;
    u32 tt = t >> 2;
    sequencer();
    switch (fx) {
        case 0: fx_plasma(tt); break;
        case 1: fx_stars(); break;
        case 2: fx_rotozoom(tt); break;
        case 3: fx_tunnel(tt); break;
        case 5:
            if (chip_run_user(code[run_slot], tt, sin8, fb)) {
                u32 idx = (chip_fault_pc - (u32)code[run_slot]) / 4;
                fault_info = 0x80000000u | (chip_fault_kind & 255) | ((idx < CODE_MAX ? idx : 255) << 8);
                faults++; fx = fx_fallback;
                if (fx == 0) fx_plasma(tt); else memset(fb, 0, sizeof fb);
            } else fault_info = 0x80000000u;
            break;
        case 4: fx_raster(tt); break;
        default: memset(fb, 0, sizeof fb); break;         // blank
    }
    scr_pos += scr_speed;
    scroller(tt);
    pal_shift = (pal_shift + pal_cycle) % NCOL;
    build_pal();
    flash = flash * 7 / 8;
    synth();
}

__attribute__((section(".text.chip_init")))
void chip_init(void) {
    for (u32 c = 0; c < 128; c++) glyph_of[c] = 0;
    for (u32 g = 0; FONT_CHARS[g]; g++) glyph_of[(u8)FONT_CHARS[g]] = (u8)g;
    for (u32 c = 'a'; c <= 'z'; c++) glyph_of[c] = glyph_of[c - 32];
    make_pal(0);
    for (i32 a = 0; a < 256; a++) sin8[a] = (u8)(128 + (sn(a * 4) * 127 >> 14));
    u32 i = 0;
    for (i32 y = 0; y < H; y++)
        for (i32 x = 0; x < W; x++, i++) {
            i32 dx = x - W / 2, dy = y - H / 2;
            u32 d = isqrt((u32)(dx * dx + dy * dy));
            radius[i] = (u8)(d > 255 ? 255 : d);
            angle[i] = (u8)iatan2(dy, dx);
            depth[i] = (u8)((6144 / (d + 1)) & 255);
        }
    for (u32 v = 0; v < 256; v++)
        for (u32 u = 0; u < 256; u++) {
            i32 du = (i32)u - 128, dv = (i32)v - 128;
            u32 ring = isqrt((u32)(du * du + dv * dv)) * 4;
            tex[v * 256 + u] = (u8)((((u ^ v) + ring) & 255) * 239 >> 8);
        }
    for (u32 s = 0; s < NSTARS; s++) { star_reset(s); star_z[s] = 8 + (i32)(rnd() % 1016); }
#ifdef CHIP_BOOT_IDLE
    fx = FX_BLANK; msg_user = 1; flash_auto = 0;
#else
    for (u32 k = 0; BOOT_MSG[k] && k < sizeof msg; k++) msg[msg_len++] = BOOT_MSG[k];
#endif
    default_song();
    build_pal();
}
