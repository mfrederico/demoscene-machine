# stub.S — the whole firmware. Everything else on this machine is written into RAM from outside
# (by the model's write head, straight into guest memory) and started through the mailbox.
#
#   mailbox at 0x83000000 (= offset 0x03000000 of the shared RAM file):
#     +0   GO      host writes an address; the stub clears it and jumps there
#     +4   TOUCH   host writes the address of a word it changed in code that has already run;
#                  the stub stores the word back so the emulator drops its translated copy
#     +8   FAULTS  number of traps caught
#     +12  MCAUSE  +16 MEPC  +20 MTVAL   of the last trap
#     +24  IDLE    counts up while the CPU is waiting here (nothing of the model's is running)
#
#   A trap of any kind (illegal instruction, bad access, timer interrupt) lands in `trap`,
#   which records it and goes back to waiting. That is the only safety net.
    .section .text.start
    .globl _start
_start:
    la    t0, trap
    csrw  mtvec, t0
wait:
    lui   t0, 0x83000
1:  lw    t1, 24(t0)
    addi  t1, t1, 1
    sw    t1, 24(t0)
    lw    t2, 4(t0)
    beqz  t2, 2f
    lw    t3, 0(t2)
    sw    t3, 0(t2)
    sw    zero, 4(t0)
2:  lw    t1, 0(t0)
    beqz  t1, 1b
    sw    zero, 0(t0)
    jr    t1
    .balign 4
trap:
    lui   t0, 0x83000
    csrr  t1, mcause
    sw    t1, 12(t0)
    csrr  t1, mepc
    sw    t1, 16(t0)
    csrr  t1, mtval
    sw    t1, 20(t0)
    lw    t1, 8(t0)
    addi  t1, t1, 1
    sw    t1, 8(t0)
    csrw  mie, zero
    j     wait
