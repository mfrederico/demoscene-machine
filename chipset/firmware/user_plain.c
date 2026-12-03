// Unsandboxed runner for model-written pixel kernels (Unicorn build; the emulator host is the sandbox).
#include <stdint.h>
typedef uint32_t (*kern_t)(uint32_t x, uint32_t y, uint32_t t, const uint8_t *sin);
uint32_t chip_run_user(const uint32_t *k, uint32_t tt, const uint8_t *sin, uint8_t *out) {
    kern_t f = (kern_t)k;
    for (uint32_t y = 0, i = 0; y < 200; y++)
        for (uint32_t x = 0; x < 320; x++, i++) out[i] = (uint8_t)((f(x, y, tt, sin) & 255) * 240 >> 8);
    return 0;
}
