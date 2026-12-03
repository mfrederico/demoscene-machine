// Chip register map — mirrored in chipset/chiplib.py. Writes: CHIP_WRITE(reg, val).
#pragma once

// video
#define REG_FX          0x00  // effect: 0 plasma, 1 starfield, 2 rotozoom, 3 tunnel, 4 raster bars
#define REG_FX_SPEED    0x01  // effect time step per frame (quarter units), default 4
#define REG_PAL         0x02  // palette preset 0 fire, 1 ocean, 2 rainbow, 3 copper
#define REG_PAL_CYCLE   0x03  // palette rotation per frame (0 = off)
#define REG_FLASH       0x04  // flash now, intensity 0..255
#define REG_FLASH_AUTO  0x05  // 1 = flash on every beat
// scroller
#define REG_SCR_CHAR    0x10  // append ASCII char (first one replaces the boot message)
#define REG_SCR_SPEED   0x11  // pixels per frame
#define REG_SCR_CLEAR   0x12
// audio: 4 channels — 0 pulse25, 1 pulse50, 2 triangle bass, 3 noise / kick (note < 40)
#define REG_NOTE0       0x20  // 0x20..0x23 trigger: val = note | vol << 8
#define REG_DECAY0      0x24  // 0x24..0x27 envelope decay per frame
#define REG_TEMPO       0x30  // frames per row, default 7
#define REG_PAT_CELL    0x31  // val = row | ch << 8 | note << 16 | vol << 24 (note 0 = empty)
#define REG_PLAY        0x32  // 1 play, 0 stop
#define REG_PAT_CLEAR   0x33  // clear whole pattern
#define REG_PAT_CLEAR_CH 0x34 // clear one channel (val = ch)
// model-written code: a pixel kernel  u32 f(a0 = x, a1 = y, a2 = t, a3 = sine table[256])
// returning the colour in a0. Words are raw RV32IM instructions poked into a code slot.
#define REG_CODE_BEGIN  0x40  // val = slot (0..3): start writing that slot from word 0
#define REG_CODE_WORD   0x41  // val = one 32-bit instruction, appended
#define REG_CODE_PATCH  0x43  // val = word index: the next CODE_WORD overwrites that word (repair)
#define REG_CODE_RUN    0x42  // val = slot: seal it with `ret` and show it (effect 5)
// reads (CHIP_READ)
#define REG_FRAME       0x80
#define REG_ROW         0x81
#define REG_BEAT        0x82
#define REG_CUR_FX      0x83
#define REG_MSG_LEN     0x84
#define REG_FAULTS      0x85  // times model-written code crashed or hung (sandbox caught it)
#define REG_CODE_LEN    0x86  // words in the slot being written
#define REG_FAULT_INFO  0x87  // result of the last CODE_RUN: bit31 = checked (ran a frame), bits 0-7 kind
                              // (0 ok, 1 illegal instruction, 2 bad memory access, 3 hang), bits 8-15 word index
