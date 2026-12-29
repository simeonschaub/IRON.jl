# Facts of the NPU2 ("Strix", AIE2P) that designs are laid out by.

# The columns of the array, and the cores (compute tiles) of a column.
const CORE_COLUMNS = 8
const CORE_ROWS = 4

# The bytes of a core's program memory.
const PROGRAM_MEMORY = 16 * 1024

# The most host buffers a design has: `aiecc` builds no design with more (its
# `kMaxHostBOs`).
const HOST_BUFFERS = 16

# The memory of a compute tile, which its FIFO buffers, its own buffers and its
# stack share.
const CORE_MEMORY = 64 * 1024

# The buffer descriptors of a shim tile, which all of its channels share.
const SHIM_DESCRIPTORS = 16
