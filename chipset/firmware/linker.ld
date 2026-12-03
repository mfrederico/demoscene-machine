/* chip.elf memory layout. The host maps 4 MB at 0x0; stack and return trap at the top. */
ENTRY(chip_init)
MEMORY { RAM (rwx) : ORIGIN = 0x00010000, LENGTH = 0x003D0000 }
SECTIONS {
  .text   : { *(.text.chip_init) *(.text*) } > RAM
  .rodata : { *(.rodata*) *(.srodata*) } > RAM
  .data   : { *(.data*) *(.sdata*) } > RAM
  .bss (NOLOAD) : { __bss_start = .; *(.bss*) *(.sbss*) *(COMMON) __bss_end = .; } > RAM
  /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) *(.eh_frame*) }
}
