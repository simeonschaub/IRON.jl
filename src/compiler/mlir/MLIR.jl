# IRON's own copy of MLIR.jl, bound to the MLIR library of mlir_aie_jll (`libMLIR-AIE-C`).
#
# The library has upstream MLIR's C API and that of the `aie`/`aiex`/`aievec` dialects,
# built from the LLVM that MLIR-AIE pins rather than Julia's. It links LLVM and MLIR
# statically and exports only the C API, so it can be loaded next to Julia's LLVM (and
# other MLIR libraries, like MLIR_jll's or Reactant's). The IR is therefore built,
# verified and printed by the same MLIR that `aiecc` parses it with.
#
# MLIRGenerator defines the modules of MLIR.jl (`API`, `IR`, `Dialects`) here, calling
# that library. Their types are IRON's own: `IRON.MLIR.IR.Context` is not
# `MLIR.IR.Context`, and MLIR.jl itself is not loaded.
module MLIR

module API
    using MLIRGenerator: @include_mlir_api
    # `libMLIR_aie.jl` are the bindings of the library's C API, generated from
    # mlir_aie_jll's headers by MLIR.jl's generator:
    #
    #     bindings/make-api.jl --include-dir <mlir_aie_jll>/include --extra-headers aie-c
    #
    # MLIR-AIE pins a development snapshot of LLVM, so `version` is not a version that
    # MLIRGenerator has bindings of its own for. It is checked against what the library
    # reports: the bindings have to be generated again when MLIR-AIE moves to another one.
    @include_mlir_api libmlir = mlir_aie_jll.libmlir_aie_c version = v"24" bindings = joinpath(@__DIR__, "libMLIR_aie.jl")
end

using MLIRGenerator: @include_mlir_ir
@include_mlir_ir

module Dialects
    using MLIRGenerator: @include_mlir_dialects
    # The wrappers of the upstream dialects are the newest that MLIRGenerator has
    # (`DIALECTS_VERSION`). There are none for the `aie` dialects, whose ops are built
    # generically (see `aie.jl`).
    @include_mlir_dialects
end

end # module MLIR
