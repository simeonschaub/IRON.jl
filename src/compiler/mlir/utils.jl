# MLIR context setup and the generic-operation layer used to build `aie`/`aiex` ops.
#
# IRON uses the MLIR library of mlir_aie_jll (`libMLIR-AIE-C`): upstream MLIR's C API and
# that of the `aie`/`aiex`/`aievec` dialects, built from the LLVM that MLIR-AIE pins rather
# than Julia's. It links LLVM and MLIR statically and exports only the C API, so MLIR.jl
# can load it next to Julia's LLVM (and other MLIR libraries, like Reactant's). The IR is
# therefore built, verified and printed by the same MLIR that `aiecc` parses it with.
#
# The `aie` ops are still built generically, as MLIR.jl has no generated wrappers for
# them, but they are registered, so they are verified and their attributes and types are
# parsed by the dialects themselves.

# MLIR-AIE 1.5 pins a commit of ROCm's llvm-project that calls itself 24.0.0-dev, and its
# library doesn't export `LLVMGetVersion` to ask.
const AIE_LLVM_VERSION = v"24.0.0"

# The bindings of the library's C API, generated from mlir_aie_jll's headers by MLIR.jl's
# generator (`bindings/make-api.jl --include-dir <include> --extra-headers aie-c`).
module AIEBindings
    using MLIR
    MLIR.@bindings joinpath(@__DIR__, "libMLIR_aie.jl")
end

register_library() = MLIR.register_library!(
    :aie, mlir_aie_jll.libmlir_aie_c_path; version = AIE_LLVM_VERSION, api = AIEBindings
)

"""
    library() -> MLIR.Library

MLIR-AIE's MLIR library, which IRON's contexts use.
"""
library() = MLIR.Library(:aie)

const AIE_DIALECTS = (:aie, :aiex, :aievec)

"""
    context() -> IR.Context

An MLIR context of MLIR-AIE's library (see [`library`](@ref)), with the upstream and
the AIE dialects registered. IR has to be built inside `IR.@with_context ctx`, so that
the calls without a context argument go to that library too.
"""
function context()
    lib = library()
    return MLIR.library!(lib) do
        registry = IR.DialectRegistry()
        API.mlirRegisterAllDialects(registry)
        for dialect in AIE_DIALECTS
            push!(registry, IR.DialectHandle(dialect; library = lib))
        end
        API.mlirRegisterAllPasses()
        ctx = IR.Context(registry; library = lib)
        for dialect in ("func", "scf", "arith", "memref", "vector", "aie", "aiex", "aievec")
            IR.get_or_load_dialect!(dialect; context = ctx)
        end
        ctx
    end
end

"""
    canonicalize!(mod, ctx) -> mod

Run `canonicalize` and `cse` over `mod`.

Structurizing Julia's IR leaves a loop carrying values it never changes -- the
enclosing loops' induction variables, threaded through as if they were
accumulators. Canonicalization drops them, which brings the core body down to the
one carried value the kernel actually has and folds the constant loop bounds. The
`aie` ops pass through untouched.
"""
function canonicalize!(mod::IR.Module, ctx::IR.Context)
    pm = IR.PassManager(; context = ctx)
    # The pipeline is added to the top-level manager unnested. Wrapping it in
    # `builtin.module(...)` would build a manager anchored at *contained* modules,
    # of which there are none, and every pass would silently not run.
    IR.add_pipeline!(IR.OpPassManager(pm), "canonicalize,cse")
    IR.run!(pm, mod)
    return mod
end

"""
    opaque_attr(str; context) -> IR.Attribute

Parse an attribute from its textual form, e.g. `#aie<bd_dim_layout_array[]>`.
"""
opaque_attr(str::AbstractString; context::IR.Context) =
    IR.Attribute(API.mlirAttributeParseGet(context, String(str)))

"""
    opaque_type(str; context) -> IR.Type

Parse a type from its textual form, e.g. `!aie.objectfifo<memref<1024xi32>>`.
"""
opaque_type(str::AbstractString; context::IR.Context) =
    IR.Type(API.mlirTypeParseGet(context, String(str)))

"""
    region(block) -> IR.Region

A fresh region owning the single `block`.
"""
function region(block::IR.Block)
    r = IR.Region()
    push!(r, block)
    return r
end

"""
    create_op(name, location; operands, results, regions, properties, attributes)

Build an operation generically. `properties` are set as *inherent* attributes and
print inside `<{...}>`; `attributes` are discardable and print inside `{...}`.
Getting this split right matters: an inherent attribute placed in the discardable
dictionary is not moved into the op's properties when `aie-opt` re-parses the
generic form, and the op then fails verification with the attribute reported missing.
"""
function create_op(
        name::AbstractString,
        location::IR.Location;
        operands::Vector{IR.Value} = IR.Value[],
        results::Vector{IR.Type} = IR.Type[],
        regions::Vector{IR.Region} = IR.Region[],
        properties = Pair{String, IR.Attribute}[],
        attributes::Vector{IR.NamedAttribute} = IR.NamedAttribute[],
    )
    op = IR.create_operation_common(
        String(name),
        location;
        operands,
        results,
        owned_regions = regions,
        attributes,
        result_inference = false,
    )
    for (key, value) in properties
        API.mlirOperationSetInherentAttributeByName(op, String(key), value)
    end
    return op
end
