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

# How the vector unit of a core rounds is one of its control registers, which
# the intrinsic `rounding_setter` sets: `ROUNDING_REGISTER` is its number and
# `ROUND_TO_EVEN` the mode to nearest with halves to even, as `BFloat16` and the
# host round. `aiecc` sets mode 9, halves upwards, at the start of every core
# with an `aievec.srs`, and mode 12 in the others.
const ROUNDING_REGISTER = Int32(1)
const ROUND_TO_EVEN = Int32(12)

# The intrinsic that sets a control register of a core of `device`: the one of
# AIE2P for an NPU2, and `nothing` for other devices, whose cores keep what
# `aiecc` sets.
rounding_setter(device) = startswith(string(device), "npu2") ? "llvm.aie2p.set.ctrl.reg" : nothing
