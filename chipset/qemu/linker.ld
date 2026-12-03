/* chipq.elf: bare-metal on QEMU riscv32 `virt` (RAM at 0x80000000). The port ring sits at
   0x83000000, well above the image and stack. */
ENTRY(_start)
MEMORY { RAM (rwx) : ORIGIN = 0x80000000, LENGTH = 0x02000000 }
SECTIONS {
  .text   : { *(.text.start) *(.text*) } > RAM
  .rodata : { *(.rodata*) *(.srodata*) } > RAM
  .data   : { *(.data*) *(.sdata*) } > RAM
  .bss (NOLOAD) : { __bss_start = .; *(.bss*) *(.sbss*) *(COMMON) __bss_end = .; } > RAM
  . = ALIGN(16); . += 0x10000; __stack_top = .;
  /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) *(.eh_frame*) }
}
