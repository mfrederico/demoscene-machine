// qemu_main.c — run the bincode chipset bare-metal on QEMU's RISC-V `virt` machine.
//
//   video : ramfb (640x400 XRGB8888, the chip's 320x200 doubled), configured through fw_cfg
//   audio : raw S16LE mono 44.1 kHz PCM written to the UART (pipe QEMU's serial into aplay)
//   port  : the command ring lives in guest RAM at RING_BASE. QEMU backs guest RAM with a shared
//           file, so the latent-port executor on the host writes packets straight into this
//           machine's physical memory; the firmware latches them once per frame ("vblank").
//   time  : CLINT mtime (10 MHz) paces 60 frames per second.
#include <stdint.h>
#include "../firmware/regs.h"
typedef uint8_t u8; typedef int16_t i16; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;

#define W 320
#define H 200
#define SPF 735
#define SCALE 2
#define FBW (W * SCALE)
#define FBH (H * SCALE)

extern u8 fb[W * H], pal[256 * 3];
extern i16 audio[SPF];
void chip_init(void); void chip_frame(void); void chip_write(u32 reg, u32 val); u32 chip_read(u32 reg);

#define UART      ((volatile u8 *)0x10000000)
#define FWCFG     0x10100000u
#define MTIME_LO  (*(volatile u32 *)0x0200BFF8)
#define MTIME_HI  (*(volatile u32 *)0x0200BFFC)
#define RING_BASE 0x83000000u            // guest physical = shared-file offset 0x03000000
#define RING      ((volatile u32 *)RING_BASE)
#define RING_CAP  65536u
#define MAGIC     0xB1C0DE02u            // 02: heartbeat word is a frame counter, not host time

static u32 xfb[FBW * FBH];

static inline u32 bswap32(u32 x) { return x >> 24 | (x >> 8 & 0xFF00) | (x << 8 & 0xFF0000) | x << 24; }
static inline u16 bswap16(u16 x) { return (u16)(x >> 8 | x << 8); }
static u64 mtime(void) {
    u32 hi, lo;
    do { hi = MTIME_HI; lo = MTIME_LO; } while (hi != MTIME_HI);
    return (u64)hi << 32 | lo;
}

// ---------------------------------------------------------------- fw_cfg / ramfb
static void fw_select(u16 key) { *(volatile u16 *)(FWCFG + 8) = bswap16(key); }
static u8 fw_byte(void) { return *(volatile u8 *)FWCFG; }
static u32 fw_be32(void) { u32 v = 0; for (int i = 0; i < 4; i++) v = v << 8 | fw_byte(); return v; }

static int fw_find(const char *name) {                      // -> selector of a fw_cfg file, or -1
    fw_select(0x19);
    u32 n = fw_be32();
    for (u32 i = 0; i < n; i++) {
        (void)fw_be32();
        u16 sel = (u16)(fw_byte() << 8); sel |= fw_byte();
        (void)fw_byte(); (void)fw_byte();
        char nm[56];
        for (int k = 0; k < 56; k++) nm[k] = (char)fw_byte();
        int same = 1;
        for (int k = 0; k < 56; k++) { if (nm[k] != name[k]) { same = 0; break; } if (!name[k]) break; }
        if (same) return sel;
    }
    return -1;
}

static int ramfb_init(void) {
    static struct { u32 addr_hi, addr_lo, fourcc, flags, width, height, stride; } __attribute__((packed)) cfg;
    static volatile struct { u32 control, length, addr_hi, addr_lo; } dma;
    int sel = fw_find("etc/ramfb");
    if (sel < 0) return -1;
    cfg.addr_hi = 0; cfg.addr_lo = bswap32((u32)xfb);
    cfg.fourcc = bswap32(0x34325258);                       // 'XR24' = XRGB8888
    cfg.flags = 0; cfg.width = bswap32(FBW); cfg.height = bswap32(FBH); cfg.stride = bswap32(FBW * 4);
    dma.control = bswap32((u32)sel << 16 | 0x08 | 0x10);    // SELECT | WRITE
    dma.length = bswap32(sizeof cfg);
    dma.addr_hi = 0; dma.addr_lo = bswap32((u32)&cfg);
    *(volatile u32 *)(FWCFG + 16) = 0;                      // DMA address, big-endian: high word
    *(volatile u32 *)(FWCFG + 20) = bswap32((u32)&dma);     // low word triggers the transfer
    return dma.control ? -2 : 0;
}

// ---------------------------------------------------------------- the port ring
static void ring_init(void) {
    RING[0] = 0;
    for (u32 i = 1; i < 32; i++) RING[i] = 0;
    for (u32 i = 0; i < RING_CAP; i++) RING[32 + 4 * i] = 0;       // clear publish words
    RING[1] = RING_CAP;
    RING[0] = MAGIC;
}

static void ring_latch(void) {
    u32 tail = RING[3];
    for (u32 n = 0; n < 2048; n++) {
        volatile u32 *e = RING + 32 + 4 * (tail % RING_CAP);
        if (e[0] != tail + 1) break;
        chip_write(e[1], e[2]);
        tail++;
    }
    RING[3] = tail;
}

extern volatile u32 last_cause[3];
static void publish(void) {
    RING[17] = chip_read(REG_ROW);
    RING[18] = chip_read(REG_BEAT);
    RING[19] = chip_read(REG_CUR_FX);
    RING[21] = chip_read(REG_MSG_LEN);
    RING[16] = chip_read(REG_FRAME);
    RING[22] = chip_read(REG_FAULTS);
    RING[26] = chip_read(REG_FAULT_INFO);
    RING[23] = last_cause[0]; RING[24] = last_cause[1]; RING[25] = last_cause[2];
    RING[20]++;                                                    // heartbeat
}

// ---------------------------------------------------------------- sandbox for model-written code
// The kernel is called through a trampoline that saves ra/sp/s0-s11 in a fixed area. Any trap
// while it runs (illegal instruction, bad load/store, wild jump) or the watchdog timer lands in
// trap_entry, which resumes at user_abort: registers are restored from the fixed area and the
// call "returns" with user_faulted set. Nothing here trusts the stack the kernel left behind.
u32 ucsave[14];
volatile u32 in_user, user_faulted;
volatile u32 last_cause[3];           // mcause, mepc, mtval of the last caught fault
u32 user_call(const u32 *k, u32 x, u32 y, u32 t, const u8 *sin);

__asm__(
    ".text\n.align 4\n.globl user_call\nuser_call:\n"
    "  la t0, ucsave\n sw ra,0(t0)\n sw sp,4(t0)\n sw s0,8(t0)\n sw s1,12(t0)\n sw s2,16(t0)\n sw s3,20(t0)\n"
    "  sw s4,24(t0)\n sw s5,28(t0)\n sw s6,32(t0)\n sw s7,36(t0)\n sw s8,40(t0)\n sw s9,44(t0)\n sw s10,48(t0)\n sw s11,52(t0)\n"
    "  mv t1,a0\n mv a0,a1\n mv a1,a2\n mv a2,a3\n mv a3,a4\n"
    "  jalr t1\n"
    "user_restore:\n"
    "  la t0, ucsave\n lw ra,0(t0)\n lw sp,4(t0)\n lw s0,8(t0)\n lw s1,12(t0)\n lw s2,16(t0)\n lw s3,20(t0)\n"
    "  lw s4,24(t0)\n lw s5,28(t0)\n lw s6,32(t0)\n lw s7,36(t0)\n lw s8,40(t0)\n lw s9,44(t0)\n lw s10,48(t0)\n lw s11,52(t0)\n"
    "  ret\n"
    "user_abort:\n"
    "  la t0, user_faulted\n li t1,1\n sw t1,0(t0)\n li a0,0\n j user_restore\n"
    ".align 4\n.globl trap_entry\ntrap_entry:\n"
    "  la t0, in_user\n lw t0,0(t0)\n"
    "1: beqz t0, 1b\n"                       /* a trap outside model code is a firmware bug: stop */
    "  la t0, last_cause\n csrr t1, mcause\n sw t1,0(t0)\n csrr t1, mepc\n sw t1,4(t0)\n csrr t1, mtval\n sw t1,8(t0)\n"
    "  csrw mie, zero\n"                     /* watchdog off until the next frame arms it */
    "  la t0, user_abort\n csrw mepc, t0\n"
    "  mret\n");
void trap_entry(void);

#define MTIMECMP_LO (*(volatile u32 *)0x02004000)
#define MTIMECMP_HI (*(volatile u32 *)0x02004004)

u32 chip_run_user(const u32 *k, u32 tt, const u8 *sin, u8 *out) {
    u64 dl = mtime() + 10000000 / 10;                      // watchdog: 100 ms for the whole frame
    MTIMECMP_HI = 0xFFFFFFFF; MTIMECMP_LO = (u32)dl; MTIMECMP_HI = (u32)(dl >> 32);
    user_faulted = 0; in_user = 1;
    __asm__ volatile("csrs mie, %0" :: "r"(1u << 7));       // MTIE
    for (u32 y = 0, i = 0; y < H && !user_faulted; y++)
        for (u32 x = 0; x < W; x++, i++) {
            u32 c = user_call(k, x, y, tt, sin);
            if (user_faulted) break;
            out[i] = (u8)((c & 255) * 240 >> 8);
        }
    __asm__ volatile("csrc mie, %0" :: "r"(1u << 7));
    in_user = 0;
    if (user_faulted) {
        extern u32 chip_fault_kind, chip_fault_pc;
        u32 c = last_cause[0];
        chip_fault_kind = c == 0x80000007u ? 3 : c == 2 ? 1 : 2;   // timer = hang, 2 = illegal, rest = memory
        chip_fault_pc = last_cause[1];
    }
    return user_faulted;
}

// ---------------------------------------------------------------- main loop
void main(void) {
    __asm__ volatile("csrw mtvec, %0" :: "r"((u32)trap_entry));
    __asm__ volatile("csrs mstatus, %0" :: "r"(1u << 3));   // MIE (only MTIE is ever enabled)
    chip_init();
    ring_init();
    ramfb_init();
    u64 next = mtime();
    for (;;) {
        ring_latch();
        chip_frame();
        static u32 lut[256];
        for (u32 c = 0; c < 256; c++) lut[c] = (u32)pal[3 * c] << 16 | (u32)pal[3 * c + 1] << 8 | pal[3 * c + 2];
        for (u32 y = 0; y < H; y++) {
            u32 *d0 = xfb + (y * SCALE) * FBW, *d1 = d0 + FBW;
            const u8 *s = fb + y * W;
            for (u32 x = 0; x < W; x++) { u32 p = lut[s[x]]; d0[2 * x] = d0[2 * x + 1] = d1[2 * x] = d1[2 * x + 1] = p; }
        }
        for (u32 i = 0; i < SPF; i++) { *UART = (u8)audio[i]; *UART = (u8)(audio[i] >> 8); }
        publish();
        next += 10000000 / 60;
        u64 now = mtime();
        if (now > next + 10000000 / 4) next = now;                 // fell badly behind: resync
        while (mtime() < next) ;
    }
}

extern u8 __bss_start[], __bss_end[], __stack_top[];
__attribute__((naked, section(".text.start"))) void _start(void) {
    __asm__("la sp, __stack_top\n"
            "la t0, __bss_start\n la t1, __bss_end\n"
            "1: bgeu t0, t1, 2f\n sb zero, 0(t0)\n addi t0, t0, 1\n j 1b\n"
            "2: call main\n 3: j 3b\n");
}
