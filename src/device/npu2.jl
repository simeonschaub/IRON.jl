# Facts of the NPU2 ("Strix", AIE2P) that designs are laid out by.
#
# The data memory of a core (`CORE_MEMORY`), the buffer descriptors of a shim
# tile (`SHIM_DESCRIPTORS`) and the host buffers of a run (`HOST_BUFFERS`) are
# defined in `linalg/design.jl` and `linalg/plan.jl`.

# The columns of the array, and the cores (compute tiles) of a column.
const CORE_COLUMNS = 8
const CORE_ROWS = 4

# The bytes of a core's program memory.
const PROGRAM_MEMORY = 16 * 1024
