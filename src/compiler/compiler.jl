# RegionIR recovers structured control flow from Julia IR. Lower each region
# into an MLIR block and bind its arguments and results to MLIR values.

# Julia's `Int` becomes `index` so it can drive loop bounds and memref subscripts;
# sized integers and floats map to their MLIR equivalents.
function mlir_type(ctx::IR.Context, T)
    T === Int && return IR.IndexType(; context = ctx)
    T <: Tile && return memref_type(ctx, T)
    T <: Vec && return vector_type(ctx, T)
    T <: Mat && return vector_type(ctx, T)
    T <: Cursor && return pointer_type(ctx)
    return mlir_eltype(ctx, T)
end

"""
    vector_type(ctx, ::Type{Vec{N,T}}) -> IR.Type
    vector_type(ctx, ::Type{Mat{R,C,T}}) -> IR.Type

The `vector<NxT>` a [`Vec`](@ref) lowers to, or the `vector<(R*C)xT>` a
[`Mat`](@ref) lowers to.

A `Mat` is carried as the rank-1 vector of its elements in storage order, and takes
its matrix shape only for the duration of a multiply (see [`matrix_type`](@ref)).
A rank-2 MLIR vector becomes an array of row vectors in LLVM, and a value of that
type that is stored or carried around a loop is taken apart and reassembled lane
by lane; a rank-1 vector is one register.
"""
function vector_type(ctx::IR.Context, ::Type{Vec{N, T}}) where {N, T}
    return IR.Type(
        API.mlirVectorTypeGet(1, Int64[N], mlir_eltype(ctx, T))
    )
end

vector_type(ctx::IR.Context, ::Type{Mat{R, C, T}}) where {R, C, T} =
    vector_type(ctx, Vec{R * C, T})

"""
    matrix_type(ctx, ::Type{Mat{R,C,T}}) -> IR.Type

The `vector<CxRxT>` a [`Mat`](@ref) is cast to as an operand of `vector.contract`.
A `Mat` is column-major and an MLIR vector row-major, so the extents are reversed,
as they are for a [`Tile`](@ref)'s memref, and the vector is the transpose of the
matrix.
"""
function matrix_type(ctx::IR.Context, ::Type{Mat{R, C, T}}) where {R, C, T}
    return IR.Type(
        API.mlirVectorTypeGet(2, Int64[C, R], mlir_eltype(ctx, T))
    )
end

# Julia intrinsic => (MLIR builder, cmpi predicate or nothing).
# arith.cmpi predicates: 0 eq, 1 ne, 2 slt, 3 sle, 4 sgt, 5 sge, 6 ult, 7 ule.
# Integers are signless in MLIR, so the unsigned intrinsics have operations of
# their own.
const ARITH_OPS = Dict{Any, Tuple{Any, Union{Nothing, Int}}}(
    Base.add_int => (arith.addi, nothing),
    Base.sub_int => (arith.subi, nothing),
    Base.mul_int => (arith.muli, nothing),
    Base.sdiv_int => (arith.divsi, nothing),
    Base.checked_sdiv_int => (arith.divsi, nothing),
    Base.srem_int => (arith.remsi, nothing),
    Base.checked_srem_int => (arith.remsi, nothing),
    Base.udiv_int => (arith.divui, nothing),
    Base.checked_udiv_int => (arith.divui, nothing),
    Base.urem_int => (arith.remui, nothing),
    Base.checked_urem_int => (arith.remui, nothing),
    Base.and_int => (arith.andi, nothing),
    Base.or_int => (arith.ori, nothing),
    Base.xor_int => (arith.xori, nothing),
    Base.add_float => (arith.addf, nothing),
    Base.sub_float => (arith.subf, nothing),
    Base.mul_float => (arith.mulf, nothing),
    Base.div_float => (arith.divf, nothing),
    Base.slt_int => (arith.cmpi, 2),
    Base.sle_int => (arith.cmpi, 3),
    Base.ult_int => (arith.cmpi, 6),
    Base.ule_int => (arith.cmpi, 7),
    Base.lt_float => (arith.cmpf, 4),
    Base.le_float => (arith.cmpf, 5),
    Base.eq_float => (arith.cmpf, 1),
    Base.ne_float => (arith.cmpf, 13),
    Base.eq_int => (arith.cmpi, 0),
    Base.ne_int => (arith.cmpi, 1),
    Base.:(===) => (arith.cmpi, 0),
)

# The unsigned division for each signed one.
const UNSIGNED_DIVISIONS = Dict{Any, Any}(
    Base.sdiv_int => Base.udiv_int, Base.checked_sdiv_int => Base.udiv_int,
    Base.srem_int => Base.urem_int, Base.checked_srem_int => Base.urem_int,
)

# Julia conversion intrinsic => MLIR builder. These take the target type as their
# first argument and the value as their second, so they are emitted separately from
# ARITH_OPS, reading the result type off the instruction rather than the operands.
#
# Mixed precision is the point: the accelerator multiplies bf16 (or i8/i16) and
# accumulates into a wider type, so a kernel that widens on load and narrows on
# store is the normal shape rather than an exception.
const CONVERT_OPS = Dict{Any, Any}(
    Base.fpext => arith.extf,
    Base.fptrunc => arith.truncf,
    Base.sext_int => arith.extsi,
    Base.zext_int => arith.extui,
    Base.trunc_int => arith.trunci,
    Base.sitofp => arith.sitofp,
    Base.uitofp => arith.uitofp,
    Base.fptosi => arith.fptosi,
    Base.fptoui => arith.fptoui,
)

"""
    KernelContext

State for lowering a kernel. `values` maps RegionIR arguments and results to MLIR
values. `constants` caches literals by type and value. `indices` caches zero-based
subscripts. `fifos` names the FIFOs of the worker's endpoints, which a
[`FifoHandle`](@ref) gives the position of. `core` is the core that the kernel is
compiled for, or `nothing` for a kernel compiled on its own (see [`in_core`](@ref)).
`tiles` is what the operations of a tile kernel are made from (see
[`emit_tile_op!`](@ref)), or `nothing` for other code.
"""
struct KernelContext
    ctx::IR.Context
    ir::RegionIR.IR
    values::Dict{RegionIR.Value, IR.Value}
    # Keyed by identity: the same type and bits. A `Dict` would compare the
    # values with `isequal`, whose methods for numbers other packages add to.
    constants::IdDict{Tuple{DataType, Any}, IR.Value}
    indices::Dict{Any, IR.Value}
    fifos::Vector{String}
    core::Union{Nothing, CoreContext}
    # A `TileEmission`, which is defined after this, or `nothing`.
    tiles::Any
end

KernelContext(ctx::IR.Context, ir::RegionIR.IR, fifos::Vector{String}, core::Union{Nothing, CoreContext}; tiles = nothing) = KernelContext(
    ctx, ir, Dict{RegionIR.Value, IR.Value}(), IdDict{Tuple{DataType, Any}, IR.Value}(), Dict{Any, IR.Value}(),
    fifos, core, tiles,
)
KernelContext(kc::KernelContext, ir::RegionIR.IR; tiles = nothing) = KernelContext(kc.ctx, ir, kc.fifos, kc.core; tiles)

# Nested regions inherit the enclosing block's definitions. Keep local
# definitions out of sibling regions.
Base.copy(kc::KernelContext) = KernelContext(
    kc.ctx, kc.ir, copy(kc.values), copy(kc.constants), copy(kc.indices), kc.fifos, kc.core, kc.tiles
)

"""
    in_core(kc::KernelContext) -> Bool

Whether the kernel is compiled for a core of a design, and not on its own.
"""
in_core(kc::KernelContext) = kc.core !== nothing

"""
    KernelError(msg, at = "")

What IRON throws for a kernel that it cannot compile, as for code that a core
cannot run. `msg` says what to change;
`at`, the source location in the kernel, is empty when there is none. The
`@fuse` layers and the design API report most of their errors with `error`
instead, as an `ErrorException` whose message starts with `IRON:`.
"""
struct KernelError <: Exception
    msg::String
    at::String
end
KernelError(msg::AbstractString) = KernelError(msg, "")
Base.showerror(io::IO, e::KernelError) = print(io, "IRON: ", e.msg, e.at)

# Throw a `KernelError`: the kernel being compiled is at fault, and the place in
# it is added where the error passes (see `emit_block!`).
kernel_error(msg::AbstractString) = throw(KernelError(msg))

# The code of the tile language itself, which is not the kernel's.
const LANGUAGE_FILES = map(file -> normpath(@__DIR__, "..", "tile", file), ("language.jl", "analysis.jl", "arguments.jl"))

# Which of the frames of an operation, the outermost first, is the kernel's: the
# outermost one that is not the code of the tile language itself.
kernel_frame(frames) = findfirst(frame -> frame.line > 0 && !(string(frame.file) in LANGUAGE_FILES), frames)

# The line of the kernel, also for inlined code. Code that was not read from a
# Julia function has no location.
function source_at(ir::RegionIR.IR, op::RegionIR.Op)
    ir.ext isa RegionIR.JuliaInfo || return ""
    frames = RegionIR.source_location(ir, op)
    at = kernel_frame(frames)
    return at === nothing ? "" : " at $(frames[at].file):$(frames[at].line)"
end

# Keep SSA values as handles and resolve literals and constant globals to Julia values.
function julia_operand(ir::RegionIR.IR, o)
    o isa RegionIR.Value && return o
    o isa RegionIR.Absent && throw(KernelError("a value that is undefined on some path"))
    c = RegionIR.known_constant(ir, o)
    c === nothing && o isa GlobalRef && throw(KernelError("a kernel can only read constant globals, got $o"))
    c === nothing && throw(KernelError("cannot lower the operand $o"))
    return something(c)
end

# A constant type is a `Type{T}`, which `isghost` recognizes and dispatch accepts.
value_type(kc::KernelContext, x) = x isa RegionIR.Value ? RegionIR.type(kc.ir, x) : Core.Typeof(x)

# Cache constants by type as well as value. Julia considers `Int32(1)` and
# `Int(1)` equal, but MLIR needs separate `i32` and `index` constants.
function lookup!(kc::KernelContext, block::IR.Block, v)
    v isa RegionIR.Value && return kc.values[v]
    v isa Union{Integer, AbstractFloat, Bool} ||
        throw(KernelError("cannot materialize $(latest_string(v))::$(latest_string(typeof(v))) as an MLIR value"))
    key = (typeof(v), v)
    known = get(kc.constants, key, nothing)
    known === nothing || return known
    op = arith.constant(; value = float_or_int_attr(kc.ctx, v), location = loc(kc.ctx))
    push!(block, op)
    result = IR.result(op, 1)
    kc.constants[key] = result
    return result
end

read_operand!(kc, block, o) = lookup!(kc, block, julia_operand(kc.ir, o))

# The values `os` that a region or a loop passes to `slots`, the results or
# arguments that take them. One is absent on a path after which nothing reads the
# slot, but MLIR has a value there, so it is zero: a variable that a path may read
# before it is assigned has a check of its own, which is not compiled.
function read_slots!(kc::KernelContext, block::IR.Block, os, slots)
    return IR.Value[
        o isa RegionIR.Absent ? emit_zero!(kc, block, mlir_type(kc.ctx, RegionIR.type(kc.ir, slot))) :
            read_operand!(kc, block, o) for (o, slot) in zip(os, slots)
    ]
end

# The zero of an MLIR type: of a number, or of each lane of a vector.
function emit_zero!(kc::KernelContext, block::IR.Block, type::IR.Type)
    value = zero_attr(kc.ctx, type)
    value === nothing && throw(KernelError("a value of type $type that is undefined on some path"))
    return push_result!(block, arith.constant(; value, location = loc(kc.ctx)))
end
function zero_attr(ctx::IR.Context, type::IR.Type)
    API.mlirTypeIsAFloat(type) && return IR.Attribute(API.mlirFloatAttrDoubleGet(ctx, type, 0.0))
    (API.mlirTypeIsAInteger(type) || API.mlirTypeIsAIndex(type)) &&
        return IR.Attribute(API.mlirIntegerAttrGet(type, 0))
    API.mlirTypeIsAVector(type) || return nothing
    lane = zero_attr(ctx, IR.Type(API.mlirShapedTypeGetElementType(type)))
    return IR.Attribute(API.mlirDenseElementsAttrSplatGet(type, lane))
end

# MLIR.jl's float attribute constructor derives the MLIR type from the Julia type
# itself, which does not reach the element types `mlir_eltype` adds (FP8 among
# them), so the attribute is built against an explicit type instead. MLIR rounds
# the double to the target format.
# Compiled once for numbers of every type. Compiled for one float type, it would
# depend on the methods that `mlir_eltype` has then, and an extension that adds one
# would invalidate it.
Base.@nospecializeinfer function float_or_int_attr(ctx::IR.Context, @nospecialize(v))
    type = mlir_type(ctx, typeof(v))
    if !(v isa AbstractFloat)
        # MLIR takes 64 bits, those of an unsigned integer as those of a signed one, and
        # extends them with zeros to a wider type.
        sizeof(v) <= 8 || 0 <= v <= typemax(Int64) || throw(
            KernelError(
                "the constant $(repr(v)) of $(typeof(v)) cannot be compiled: of a type \
                wider than 64 bits, only numbers from 0 to typemax(Int64) can"
            )
        )
        return IR.Attribute(API.mlirIntegerAttrGet(type, v % Int64))
    end
    return IR.Attribute(API.mlirFloatAttrDoubleGet(ctx, type, Float64(v)))
end

# Tiles are indexed from 1 like any Julia array, memrefs from 0, so every subscript
# loses one on the way down. A literal index folds here; a computed one costs one
# arith.subi, memoized so that `a[i]` and `b[i]` share it.
function memref_index!(kc::KernelContext, block::IR.Block, index)
    index isa Integer && return lookup!(kc, block, Int(index) - 1)
    haskey(kc.indices, index) && return kc.indices[index]
    value = lookup!(kc, block, index)
    one_ = lookup!(kc, block, 1)
    op = arith.subi(value, one_; result = IR.IndexType(; context = kc.ctx), location = loc(kc.ctx))
    push!(block, op)
    result = IR.result(op, 1)
    kc.indices[index] = result
    return result
end

# One subscript per memref dimension, each lowered from 1-based to 0-based. The
# arity check is here because MLIR's own diagnostic for it arrives much later, from
# the module verifier, and does not mention the kernel.
#
# The order is reversed: a `Tile` is column-major and its memref is the reversed,
# row-major shape (see `memref_type`), so a Julia subscript `[i, j]` addresses the
# same element as the memref subscript `[j, i]`.
function subscripts!(kc::KernelContext, block::IR.Block, tile::IR.Value, indices)
    rank = Int(API.mlirShapedTypeGetRank(IR.type(tile)))
    length(indices) == rank || throw(
        KernelError(
            "a $(rank)-dimensional tile takes $rank subscripts, got $(length(indices))"
        )
    )
    return IR.Value[memref_index!(kc, block, i) for i in Iterators.reverse(indices)]
end

# Whether `type`, of a tile, says that it is a view that does not start with its buffer.
starts_inside(type::IR.Type) = occursin("strided<", string(type))

const LOST_PLACE = "the place of a view of a tile is not known here: use the view where it is made"

# Where a branch or a loop passes values on, the types on all ways have to be the same, and that of
# a view says where it starts (see `view_type`). `ways` are the values, or their types, on each way.
function check_places(ways...)
    types = map(way -> IR.Type[x isa IR.Value ? IR.type(x) : x for x in way], ways)
    for slot in zip(types...)
        allequal(slot) || !any(starts_inside, slot) || kernel_error(
            "views of a tile from different places meet after a branch, or a loop carries a view \
            from inside a tile: $LOST_PLACE"
        )
    end
    return nothing
end

# The buffer that the tile `tile` is in and the offset of its first element there (see
# `CoreContext`). A tile that is no view is a buffer of its own. The type of a view that does not
# start with its buffer says so (see `view_type`), and one that is not known to be a view, as
# where a loop or a branch gave it, is an error: its offset would be lost.
function view_base(kc::KernelContext, tile::IR.Value)
    in_core(kc) && haskey(kc.core.views, tile) && return kc.core.views[tile]
    starts_inside(IR.type(tile)) && kernel_error(LOST_PLACE)
    return (tile, 0)
end

# --- scalar floating point on a core ---------------------------------------------
#
# Peano does not round every scalar float operation correctly. It lowers an f32 add
# or subtract to a lane of the vector unit's adder, which does not round to nearest
# (results up to a few ulp off) and flushes subnormals to zero; it narrows f32 to
# bf16 by truncation; and it converts f16 as if it were bf16, which gives wrong
# values outright. Those operations are compiled to calls of compiler-rt's
# routines instead, which round correctly and are linked into every core. Peano
# itself calls such routines for f32 multiply and divide, for the conversions
# between f32 and integers, and for f64.
#
# Arithmetic on bf16 and f16 is done in f32, from operands widened exactly, and
# the result rounded once to the narrow type. f32 has more than twice their
# precision plus two bits, so rounding twice gives the correctly rounded result of
# an add, subtract, multiply or divide.
#
# This applies to the cores of a design (see `in_core`). A kernel compiled on its
# own, for the host, keeps `arith`. The host computes that correctly but for the
# conversion of an integer of more than 24 bits to `BFloat16`, which LLVM makes one
# through `Float32`, rounded twice.

const NARROW_FLOATS = (Float16, BFloat16)
const FLOAT_ARITH = (Base.add_float, Base.sub_float, Base.mul_float, Base.div_float)
const FLOAT_CONVERSIONS = (Base.fpext, Base.fptrunc, Base.sitofp, Base.uitofp, Base.fptosi, Base.fptoui)

# Make the core that `block` is code of round halves to even from here on (see
# `rounding_setter`). Nothing for a device whose setter is not known.
function round_to_even!(ctx::IR.Context, core::CoreContext, block::IR.Block, device)
    setter = rounding_setter(device)
    setter === nothing && return nothing
    values = map((ROUNDING_REGISTER, ROUND_TO_EVEN)) do value
        constant = arith.constant(; value = i32(value, ctx), location = loc(ctx))
        push!(block, constant)
        IR.result(constant, 1)
    end
    return external_call!(ctx, core.design, block, setter, IR.Value[values...], nothing)
end

# What a call of such a function is emitted as. It is a `func.call`, but the
# verifier here cannot resolve the callee of one: the device that declares it is an
# operation this context does not know, so not a symbol table to it. The module's
# text names the operation `func.call`.
const EXTERNAL_CALL = "iron.external_call"

# Call the function `name` of the core's runtime with `args`, returning its result
# of type `result`, or `nothing` for a function without one.
external_call!(kc::KernelContext, block::IR.Block, name::String, args::Vector{IR.Value}, result) =
    external_call!(kc.ctx, kc.core.design, block, name, args, result)
function external_call!(
        ctx::IR.Context, design::DesignContext, block::IR.Block, name::String, args::Vector{IR.Value},
        result::Union{Nothing, IR.Type},
    )
    design.externals[name] = "($(join(string.(IR.type.(args)), ", "))) -> $(something(result, "()"))"
    op = create_op(
        EXTERNAL_CALL, loc(ctx);
        operands = args, results = result === nothing ? IR.Type[] : IR.Type[result],
        properties = ["callee" => IR.FlatSymbolRefAttribute(name; context = ctx)],
    )
    push!(block, op)
    return result === nothing ? nothing : IR.result(op, 1)
end

# Whether the scalar operation or conversion `fn` (one of `FLOAT_ARITH` and
# `FLOAT_CONVERSIONS`), on a value of type `S` and with a result of type `T`, is
# one that a core computes differently, through `emit_core_float!`.
function is_core_float(@nospecialize(fn), @nospecialize(S), @nospecialize(T))
    fn in FLOAT_ARITH && return T in NARROW_FLOATS || (T === Float32 && fn !== Base.mul_float)
    fn === Base.fpext && return S === Float16
    fn === Base.fptrunc && return T in NARROW_FLOATS
    return S in NARROW_FLOATS || T in NARROW_FLOATS
end

function emit_core_float!(kc::KernelContext, block::IR.Block, T, fn, ops)
    fn in FLOAT_ARITH &&
        return core_arithmetic!(kc, block, T, fn, lookup!(kc, block, ops[1]), lookup!(kc, block, ops[2]))
    # A conversion: `f(T, x)`.
    S = value_type(kc, ops[2])
    x = lookup!(kc, block, ops[2])
    (fn === Base.fpext || fn === Base.fptrunc) && return convert_core_float!(kc, block, x, S, T)
    if fn === Base.fptosi || fn === Base.fptoui
        x = convert_core_float!(kc, block, x, S, Float32)
        return convert_number!(kc, block, fn, x, T)
    end
    # An integer. One of more bits than a `Float32` has is first rounded to odd, so
    # that the conversion to `T` is the only one that rounds to the nearest.
    bitwidth(S) > 24 && (x = round_to_odd!(kc, block, x, S))
    return convert_core_float!(kc, block, convert_number!(kc, block, fn, x, Float32), Float32, T)
end

# The integer `x`, of the type `S`, or where it has more than 24 bits one of its
# neighbors of at most 24: with the low bits cleared, and the lowest that is left
# set if any of them was. It has at least 13 bits, two more than a `Float16`, so it
# is on the same side as `x` of every number that a narrow float rounds at.
function round_to_odd!(kc::KernelContext, block::IR.Block, x::IR.Value, S)
    IR.type(x) == IR.IndexType(; context = kc.ctx) &&
        (x = push_result!(block, arith.index_cast(x; out = IR.Type(Int64; context = kc.ctx), location = loc(kc.ctx))))
    type = IR.type(x)
    constant(v) =
        push_result!(block, arith.constant(; value = IR.Attribute(API.mlirIntegerAttrGet(type, v % Int64)), location = loc(kc.ctx)))
    op(f, a, b) = push_result!(block, f(a, b; result = type, location = loc(kc.ctx)))
    # Predicates of `arith.cmpi`: 1 is "not equal", 9 "at least", unsigned.
    compare(predicate, a, b) = compare!(kc, block, arith.cmpi, predicate, a, b)
    choose(c, a, b) = push_result!(block, arith.select(c, a, b; result = type, location = loc(kc.ctx)))
    odd = x
    # Integers of `limit` bits or more, as many as the next limit, lose `low` bits.
    for (limit, low) in ((24, 8), (32, 20), (44, 32), (56, 40))
        limit < bitwidth(S) || break
        rest = op(arith.andi, x, constant((one(S) << low) - one(S)))
        kept = op(arith.xori, x, rest)
        rounded = op(arith.ori, kept, choose(compare(1, rest, constant(0)), constant(one(S) << low), constant(0)))
        # Of a signed integer, both signs: from `-2^limit` to `2^limit - 1`.
        wide = S <: Signed ?
            compare(9, op(arith.addi, x, constant(one(S) << limit)), constant(one(S) << (limit + 1))) :
            compare(9, x, constant(one(S) << limit))
        odd = choose(wide, rounded, odd)
    end
    return odd
end

# `x` and `y`, of the float type `T`, combined by the operation `fn` of
# `FLOAT_ARITH` on a core: in `Float32`, rounded once to a narrower `T`.
function core_arithmetic!(kc::KernelContext, block::IR.Block, T, fn, x::IR.Value, y::IR.Value)
    f32 = mlir_type(kc.ctx, Float32)
    x, y = (convert_core_float!(kc, block, v, T, Float32) for v in (x, y))
    routine = fn === Base.add_float ? "__addsf3" : fn === Base.sub_float ? "__subsf3" :
        fn === Base.div_float ? "__divsf3" : nothing
    z = if routine === nothing
        push_result!(block, ARITH_OPS[fn][1](x, y; result = f32, location = loc(kc.ctx)))
    else
        external_call!(kc, block, routine, IR.Value[x, y], f32)
    end
    return convert_core_float!(kc, block, z, Float32, T)
end

# Convert the float `x` from type `S` to type `T` on a core, rounding correctly.
function convert_core_float!(kc::KernelContext, block::IR.Block, x::IR.Value, @nospecialize(S), @nospecialize(T))
    S === T && return x
    f32 = mlir_type(kc.ctx, Float32)
    if S === Float16
        x, S = external_call!(kc, block, "__extendhfsf2", IR.Value[x], f32), Float32
    elseif S === BFloat16
        # Exact: a bf16 is the upper half of the f32 of the same value.
        x, S = push_result!(block, arith.extf(x; out = f32, location = loc(kc.ctx))), Float32
    end
    S === T && return x
    out = mlir_type(kc.ctx, T)
    if T in NARROW_FLOATS
        routine = "__trunc" * (S === Float32 ? "sf" : "df") * (T === Float16 ? "hf" : "bf") * "2"
        return external_call!(kc, block, routine, IR.Value[x], out)
    end
    builder = bitwidth(T) > bitwidth(S) ? arith.extf : arith.truncf
    return push_result!(block, builder(x; out, location = loc(kc.ctx)))
end

# `x` converted to the type `T` by the operation of `CONVERT_OPS` for `fn`. Julia's
# `Int` is an `index`, which is not a fixed-width integer: another integer is
# cast to and from it, and a float converts to and from the 64-bit integer that
# it is.
function convert_number!(kc::KernelContext, block::IR.Block, fn, x::IR.Value, T)
    out, index = mlir_type(kc.ctx, T), IR.IndexType(; context = kc.ctx)
    wide = IR.Type(Int64; context = kc.ctx)
    cast(builder, v, type) = push_result!(block, builder(v; out = type, location = loc(kc.ctx)))
    builder = CONVERT_OPS[fn]
    if fn in (Base.sext_int, Base.zext_int, Base.trunc_int)
        (out == index || IR.type(x) == index) || return cast(builder, x, out)
        return cast(fn === Base.zext_int ? arith.index_castui : arith.index_cast, x, out)
    end
    IR.type(x) == index && (x = cast(arith.index_cast, x, wide))
    out == index && return cast(arith.index_cast, cast(builder, x, wide), out)
    return cast(builder, x, out)
end

function emit_call!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    ir = kc.ir
    c = RegionIR.callee(ir, op)
    c === nothing && throw(
        KernelError(
            "cannot compile a call of a $(value_type(kc, RegionIR.operand(ir, op, :callee))): \
            the function called must be known from its type (a closure that captures \
            variables and is not inlined is not), and this one is not known when compiling"
        )
    )
    fn = something(c)
    ops = Any[julia_operand(ir, o) for o in RegionIR.operands(ir, op, :args)]
    ssa = RegionIR.result(ir, op)
    T = RegionIR.type(ir, ssa)
    # A call that computes a type (`Core.apply_type` for `Mat{8, 8, T}`, say) is
    # compile-time information; its users read the inferred type instead. A call
    # typed `Union{}` throws and is not one of them.
    T <: Type && T !== Union{} && return nothing

    # RegionIR binds the results of a loop or a branch directly, so no other value
    # is taken apart.
    (fn === Core.getfield || fn === Base.getfield) && throw(
        KernelError("cannot compile reading a field of a $(value_type(kc, ops[1]))")
    )

    if fn === Base.getindex
        tile = lookup!(kc, block, ops[1])
        indices = subscripts!(kc, block, tile, @view ops[2:end])
        mop = memref.load(
            tile, indices;
            result = mlir_type(kc.ctx, T), location = loc(kc.ctx),
        )
        kc.values[ssa] = push_result!(block, mop)
        return nothing
    end

    if fn === Base.setindex!
        tile = lookup!(kc, block, ops[1])
        value = lookup!(kc, block, ops[2])
        indices = subscripts!(kc, block, tile, @view ops[3:end])
        push!(block, memref.store(value, tile, indices; location = loc(kc.ctx)))
        return nothing
    end

    # `reinterpret` between primitive types: the type comes first. Types that share
    # an MLIR type, such as a microfloat and the byte it is stored as, need no op.
    if fn === Core.Intrinsics.bitcast
        source = lookup!(kc, block, ops[2])
        out = mlir_type(kc.ctx, T)
        # `Int` is an `index`, which only an integer is cast to and from.
        index, wide = IR.IndexType(; context = kc.ctx), IR.Type(Int64; context = kc.ctx)
        if (IR.type(source) == index) != (out == index)
            cast(v, type) = push_result!(block, arith.index_cast(v; out = type, location = loc(kc.ctx)))
            IR.type(source) == index && (source = cast(source, wide))
            if out == index
                IR.type(source) == wide ||
                    (source = push_result!(block, arith.bitcast(source; out = wide, location = loc(kc.ctx))))
                source = cast(source, index)
            end
        end
        # A `Bool` is one bit in MLIR and a byte in Julia.
        builder = value_type(kc, ops[2]) === Bool ? arith.extui : T === Bool ? arith.trunci : arith.bitcast
        kc.values[ssa] = IR.type(source) == out ? source :
            push_result!(block, builder(source; out, location = loc(kc.ctx)))
        return nothing
    end

    if isintrinsic(fn)
        value = emit_intrinsic!(kc, block, T, fn, ops)
        value === nothing || (kc.values[ssa] = value)
        return nothing
    end

    # An integer that is part of the code is converted here.
    if fn in (Base.sitofp, Base.uitofp) && !(ops[2] isa RegionIR.Value)
        kc.values[ssa] = lookup!(kc, block, fn(T, ops[2]))
        return nothing
    end

    if in_core(kc) && (fn in FLOAT_ARITH || fn in FLOAT_CONVERSIONS)
        # The value operand: the first of an operation, the second of a conversion
        # `f(T, x)`.
        S = value_type(kc, ops[fn in FLOAT_ARITH ? 1 : 2])
        if is_core_float(fn, S, T)
            kc.values[ssa] = emit_core_float!(kc, block, T, fn, ops)
            return nothing
        end
    end

    if haskey(CONVERT_OPS, fn)
        # Julia's conversion intrinsics are `f(T, x)`: the type comes first, so the
        # value is the second operand and the target is the inferred result type.
        kc.values[ssa] = convert_number!(kc, block, fn, lookup!(kc, block, ops[2]), T)
        return nothing
    end

    if fn === Core.ifelse
        # A peeled loop selects its bounds with `ifelse`, as does a kernel.
        c, x, y = (lookup!(kc, block, o) for o in ops)
        mop = arith.select(c, x, y; result = mlir_type(kc.ctx, T), location = loc(kc.ctx))
        kc.values[ssa] = push_result!(block, mop)
        return nothing
    end

    if fn === Base.not_int
        # `!` of a `Bool` and `~` of an integer: MLIR has no `not`, so flip every bit
        # with an `xori` of all ones. Julia's `iterate` leaves one around a loop
        # whose range can be empty, and `!=` is `!` of `==`.
        x = lookup!(kc, block, ops[1])
        mop = arith.xori(x, lookup!(kc, block, ~zero(T)); result = mlir_type(kc.ctx, T), location = loc(kc.ctx))
        kc.values[ssa] = push_result!(block, mop)
        return nothing
    end

    short = T === Int && haskey(UNSIGNED_DIVISIONS, fn)
    extra = short ? emit_short_division!(kc, block, fn, ops) : emit_scalar!(kc, block, T, fn, ops)
    if extra !== nothing
        kc.values[ssa] = extra
        return nothing
    end

    entry = get(ARITH_OPS, fn, nothing)
    entry === nothing && return emit_nested_call!(kc, block, ssa, fn, ops)
    builder, predicate = entry

    args = IR.Value[lookup!(kc, block, o) for o in ops]
    # `===` of floats compares their bits, as integers of their width.
    if fn === Core.:(===) && all(x -> API.mlirTypeIsAFloat(IR.type(x)), args)
        bits = IR.Type(API.mlirIntegerTypeGet(kc.ctx, bitwidth(value_type(kc, ops[1]))))
        args = IR.Value[push_result!(block, arith.bitcast(x; out = bits, location = loc(kc.ctx))) for x in args]
    end
    result = mlir_type(kc.ctx, T)
    mop = if predicate === nothing
        builder(args...; result, location = loc(kc.ctx))
    else
        builder(
            args...; result,
            predicate = IR.Attribute(predicate, IR.Type(Int64; context = kc.ctx)),
            location = loc(kc.ctx),
        )
    end
    kc.values[ssa] = push_result!(block, mop)
    return nothing
end

# Whether `a` and `b` compare as `predicate` says, a number of `arith.cmpi` or
# `arith.cmpf`, whichever `builder` is (see `ARITH_OPS`).
compare!(kc::KernelContext, block::IR.Block, builder, predicate::Int, a::IR.Value, b::IR.Value) = push_result!(
    block, builder(
        a, b; result = mlir_type(kc.ctx, Bool),
        predicate = IR.Attribute(predicate, IR.Type(Int64; context = kc.ctx)), location = loc(kc.ctx),
    )
)

const FLOAT_COMPARISONS = (Base.lt_float, Base.le_float, Base.eq_float, Base.ne_float)

# Julia's shifts of an integer, the MLIR operation of each, and whether a shift by
# the width of the integer or more leaves the sign, as `>>` of a signed one does,
# and not zero.
const SHIFTS = Dict{Any, Tuple{Any, Bool}}(
    Base.shl_int => (arith.shli, false),
    Base.lshr_int => (arith.shrui, false),
    Base.ashr_int => (arith.shrsi, true),
)

# The least and the greatest value of the integer `x`, as far as the code tells, such as 0 to 2147483646 for
# `nt.bid(2) - 1`, where the literal makes an `Int` of an `Int32`.
function value_range(ir::RegionIR.IR, x)
    x isa RegionIR.Value || return (Int128(x), Int128(x))
    T, op = RegionIR.type(ir, x), RegionIR.defining_op(ir, x)
    whole = (Int128(typemin(T)), Int128(typemax(T)))
    op === nothing && return whole
    RegionIR.kind(ir, op) == k"nputile.bid" && return (Int128(1), last(whole))
    f = called(ir, op)
    f in (Base.sext_int, Base.add_int, Base.sub_int) || return whole
    a, b = (julia_operand(ir, o) for o in RegionIR.operands(ir, op, :args))
    f === Base.sext_int && return value_range(ir, b)
    a, b = value_range(ir, a), value_range(ir, b)
    low, high = f === Base.add_int ? a .+ b : a .- reverse(b)
    return first(whole) <= low && high <= last(whole) ? (low, high) : whole
end

# The division `f` of two `Int`s in 32 bits, where they always fit an `Int32` or a `UInt32`, or `nothing`. One of
# 64 bits is a call of a routine, and the core compiler narrows none: it runs at `O1`, which leaves that step out.
function emit_short_division!(kc::KernelContext, block::IR.Block, @nospecialize(f), ops)
    (low, high), (least, greatest) = (value_range(kc.ir, o) for o in ops)
    S = low >= 0 ? UInt32 : Int32
    fits = least > 0 && typemin(S) <= low && max(high, greatest) <= typemax(S)
    fits || return nothing
    x, d = (convert_number!(kc, block, Base.trunc_int, lookup!(kc, block, o), S) for o in ops)
    divide, widen = S === Int32 ? (f, Base.sext_int) : (UNSIGNED_DIVISIONS[f], Base.zext_int)
    builder = first(ARITH_OPS[divide])
    result = push_result!(block, builder(x, d; result = mlir_type(kc.ctx, S), location = loc(kc.ctx)))
    return convert_number!(kc, block, widen, result, Int)
end

# The MLIR value of a scalar operation that is none of `ARITH_OPS` but made of
# them: a negation, a magnitude, a change of sign, or a shift. `nothing` for any
# other function.
function emit_scalar!(kc::KernelContext, block::IR.Block, T, fn, ops)
    type = () -> mlir_type(kc.ctx, T)
    op(builder, x, y) = push_result!(block, builder(x, y; result = IR.type(x), location = loc(kc.ctx)))
    if fn === Base.neg_int
        return op(arith.subi, lookup!(kc, block, zero(T)), lookup!(kc, block, ops[1]))
    elseif fn === Base.flipsign_int
        # `x` negated where `y` is negative: with `s` all ones there, `(x ⊻ s) - s`.
        x, y = lookup!(kc, block, ops[1]), lookup!(kc, block, ops[2])
        S = value_type(kc, ops[2])
        bitwidth(S) == bitwidth(T) || throw(KernelError("cannot compile `flipsign` of a $(latest_string(T)) by the sign of a $(latest_string(S))"))
        sign = op(arith.shrsi, y, lookup!(kc, block, S(bitwidth(S) - 1)))
        return op(arith.subi, op(arith.xori, x, sign), sign)
    elseif haskey(SHIFTS, fn)
        return emit_shift!(kc, block, T, SHIFTS[fn]..., ops)
    elseif haskey(BIT_COUNTS, fn)
        # Of an `Int`, an `index`, the bits are those of the 64-bit integer it is.
        x = lookup!(kc, block, ops[1])
        index, wide = IR.IndexType(; context = kc.ctx), IR.Type(Int64; context = kc.ctx)
        IR.type(x) == index || return push_result!(block, BIT_COUNTS[fn](x; result = type(), location = loc(kc.ctx)))
        x = push_result!(block, arith.index_cast(x; out = wide, location = loc(kc.ctx)))
        n = push_result!(block, BIT_COUNTS[fn](x; result = wide, location = loc(kc.ctx)))
        return push_result!(block, arith.index_cast(n; out = index, location = loc(kc.ctx)))
    elseif fn in FLOAT_COMPARISONS && in_core(kc) && value_type(kc, ops[1]) === Float16
        # The core compiler reads a `Float16` as a `BFloat16`, so it is widened, which is exact.
        x, y = (convert_core_float!(kc, block, lookup!(kc, block, o), Float16, Float32) for o in ops)
        return compare!(kc, block, ARITH_OPS[fn]..., x, y)
    elseif fn === Base.max_float || fn === Base.min_float
        return emit_float_order!(kc, block, T, fn === Base.max_float ? arith.maximumf : arith.minimumf, ops)
    elseif fn === Base.muladd_float
        # A product and a sum, each rounded, as a kernel that says `x * y + z` has.
        x, y, z = (lookup!(kc, block, o) for o in ops)
        if in_core(kc) && (T === Float32 || T in NARROW_FLOATS)
            return core_arithmetic!(kc, block, T, Base.add_float, core_arithmetic!(kc, block, T, Base.mul_float, x, y), z)
        end
        return op(arith.addf, op(arith.mulf, x, y), z)
    elseif fn === Base.copysign_float
        # A selection between the two signs of `x`, by the sign bit of `y`: the core
        # compiler has no code for the two bits put together.
        I = signed_bits(T)
        integer(o) = push_result!(block, arith.bitcast(lookup!(kc, block, o); out = mlir_type(kc.ctx, I), location = loc(kc.ctx)))
        x, y = integer(ops[1]), integer(ops[2])
        negative = compare!(kc, block, arith.cmpi, 2, y, lookup!(kc, block, zero(I)))
        signed = push_result!(
            block,
            arith.select(
                negative, op(arith.ori, x, lookup!(kc, block, typemin(I))), op(arith.andi, x, lookup!(kc, block, typemax(I)));
                result = IR.type(x), location = loc(kc.ctx),
            ),
        )
        return push_result!(block, arith.bitcast(signed; out = type(), location = loc(kc.ctx)))
    elseif fn === Base.neg_float || fn === Base.abs_float
        builder = fn === Base.neg_float ? arith.negf : math.absf
        return push_result!(block, builder(lookup!(kc, block, ops[1]); result = type(), location = loc(kc.ctx)))
    end
    return nothing
end

const BIT_COUNTS = Dict{Any, Any}(
    Base.ctpop_int => math.ctpop, Base.ctlz_int => math.ctlz, Base.cttz_int => math.cttz,
)

# `max` or `min` of two floats as IEEE 754 defines them, which is what Julia's
# are: a NaN if either is one, and negative zero below zero. The core compiler
# reads a `Float16` as a `BFloat16`, so there it is widened, which is exact.
function emit_float_order!(kc::KernelContext, block::IR.Block, T, builder, ops)
    x, y = lookup!(kc, block, ops[1]), lookup!(kc, block, ops[2])
    in_core(kc) && T === Float64 && kernel_error("cannot compile `max` or `min` of a Float64 on a core")
    S = in_core(kc) && T === Float16 ? Float32 : T
    x, y = (convert_core_float!(kc, block, v, T, S) for v in (x, y))
    z = push_result!(block, builder(x, y; result = mlir_type(kc.ctx, S), location = loc(kc.ctx)))
    return convert_core_float!(kc, block, z, S, T)
end

# The signed integer with the bits of the float `T`.
signed_bits(@nospecialize(T)) = bitwidth(T) == 16 ? Int16 : bitwidth(T) == 32 ? Int32 :
    throw(KernelError("cannot compile a change of the sign of a $(latest_string(T))"))

# `x << n` and the like. MLIR leaves a shift by the width of `x` or more
# undefined, where Julia gives zero or, for `>>` of a signed integer, the sign.
function emit_shift!(kc::KernelContext, block::IR.Block, T, builder, keeps_sign::Bool, ops)
    x = lookup!(kc, block, ops[1])
    width = bitwidth(T)
    shift(n) = push_result!(block, builder(x, n; result = IR.type(x), location = loc(kc.ctx)))
    if ops[2] isa Integer
        ops[2] < width && return shift(lookup!(kc, block, T(ops[2])))
        return keeps_sign ? shift(lookup!(kc, block, T(width - 1))) : lookup!(kc, block, zero(T))
    end
    S = value_type(kc, ops[2])
    S <: Integer || throw(KernelError("cannot compile a shift of a $(latest_string(T)) by a $(latest_string(S))"))
    n = lookup!(kc, block, ops[2])
    inside = compare!(kc, block, arith.cmpi, 6, n, lookup!(kc, block, S(width)))
    # The count in the type of `x`, which holds every count below its width.
    if IR.type(n) != IR.type(x)
        index = IR.IndexType(; context = kc.ctx)
        cast = (IR.type(n) == index || IR.type(x) == index) ? arith.index_castui :
            bitwidth(S) > width ? arith.trunci : arith.extui
        n = push_result!(block, cast(n; out = IR.type(x), location = loc(kc.ctx)))
    end
    select(a, b) = push_result!(block, arith.select(inside, a, b; result = IR.type(x), location = loc(kc.ctx)))
    keeps_sign && return shift(select(n, lookup!(kc, block, T(width - 1))))
    return select(shift(n), lookup!(kc, block, zero(T)))
end

# Whether an argument of type `T` is known from its type alone, so that a kernel
# has no value for it: a singleton, or a type passed as an argument.
isghost(@nospecialize(T)) = Base.issingletontype(T) || Base.isType(T)

# A call the optimizer left out of line: a Julia function of the kernel's own,
# such as a micro-kernel called from a core program. It is compiled the way the
# kernel itself is and emitted in place, so the core stays one function. Only
# methods are accepted (a builtin or intrinsic reaching here has no lowering), and
# like a kernel the callee communicates through its tiles and returns `nothing`.
function emit_nested_call!(kc::KernelContext, block::IR.Block, ssa, fn, ops)
    (fn isa Core.Builtin || fn isa Core.IntrinsicFunction) &&
        throw(KernelError("no lowering registered for $(latest_string(fn))"))
    types = Any[value_type(kc, o) for o in ops]
    hasmethod(fn, Tuple{types...}) || throw(KernelError("no lowering registered for $(latest_string(fn))"))
    # Optimized IR can lose the precise type of an unused result.
    # Let `compile_kernel!` check that the callee returns nothing.
    RegionIR.nuses(kc.ir, ssa) == 0 || throw(
        KernelError("no lowering registered for $(latest_string(fn)) (the kernel uses its result)")
    )
    values = IR.Value[lookup!(kc, block, o) for (o, T) in zip(ops, types) if !isghost(T)]
    compile_kernel!(kc.ctx, block, fn, Tuple{types...}, values; kc.fifos, kc.core)
    return nothing
end

function emit_block!(kc::KernelContext, block::IR.Block, r::RegionIR.Region)
    ir = kc.ir
    for op in RegionIR.ops(ir, r)
        try
            emit_op!(kc, block, op)
        catch e
            # Keep the location of the innermost operation that has one.
            e isa KernelError && isempty(e.at) || rethrow()
            at = source_at(ir, op)
            isempty(at) && rethrow()
            throw(KernelError(e.msg, at))
        end
    end
    return nothing
end

function emit_op!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    k = RegionIR.kind(kc.ir, op)
    # The code of a tile kernel leaves out what the host computes for it.
    tile_skipped(kc, op) && return nothing
    if k == k"scf.for"
        emit_for!(kc, block, op)
    elseif k == k"scf.while"
        emit_while!(kc, block, op)
    elseif k == k"core.if"
        emit_if!(kc, block, op)
    elseif k == k"julia.call" || k == k"julia.invoke"
        emit_call!(kc, block, op)
    elseif k == k"julia.value"
        value = RegionIR.operand(kc.ir, op, :value)
        kc.values[RegionIR.result(kc.ir, op)] = read_operand!(kc, block, value)
    elseif k == k"julia.gc_preserve_begin" || k == k"julia.gc_preserve_end"
        # The caller owns tile memory for the duration of the kernel.
    elseif k == k"julia.code_coverage_effect"
        # Inserted when Julia runs with code coverage; a core does not count lines.
    elseif is_tile_kind(k)
        emit_tile_op!(kc, block, op)
    elseif k == k"julia.new"
        throw(
            KernelError(
                "cannot construct a $(RegionIR.type(kc.ir, RegionIR.result(kc.ir, op))) in a \
                kernel (a closure that captures variables is constructed unless it is inlined)"
            )
        )
    elseif k == k"julia.throw_undef_if_not"
        throw(KernelError("a variable may be read before it is assigned: assign it before the loop or the `if`"))
    elseif !RegionIR.isterminator(k)
        # Even an operation with no results can have effects, such as an undefined-variable check.
        throw(KernelError("no lowering for $k"))
    end
    emit_tile_releases!(kc, block, op)
    return nothing
end

# Build an MLIR block for a structured region's body, with one argument per
# region argument (for a `scf.for` body, the induction variable first).
function build_body!(kc::KernelContext, r::RegionIR.Region)
    ir = kc.ir
    body_args = RegionIR.arguments(ir, r)
    arg_types = IR.Type[mlir_type(kc.ctx, RegionIR.type(ir, a)) for a in body_args]
    block = IR.Block(arg_types, [loc(kc.ctx) for _ in arg_types])
    inner = copy(kc)
    for (i, a) in enumerate(body_args)
        inner.values[a] = IR.argument(block, i)
    end
    emit_block!(inner, block, r)
    return block, inner
end

block_arguments(block::IR.Block) = IR.Value[IR.argument(block, i) for i in 1:IR.nargs(block)]

# Emit the scf.yield closing a structured region, which passes its values to `slots`.
function emit_yield!(kc::KernelContext, block::IR.Block, r::RegionIR.Region, slots)
    ir = kc.ir
    term = RegionIR.terminator(ir, r)
    k = RegionIR.kind(ir, term)
    k == k"core.yield" || throw(
        KernelError(
            "no lowering for $k (a kernel that returns early or throws)", source_at(ir, term)
        )
    )
    values = read_slots!(kc, block, RegionIR.operands(ir, term, :values), slots)
    push!(block, scf.yield(values; location = loc(kc.ctx)))
    return values
end

function bind_results!(kc::KernelContext, op::RegionIR.Op, mop)
    for (i, v) in enumerate(RegionIR.results(kc.ir, op))
        kc.values[v] = IR.result(mop, i)
    end
    return nothing
end

# `exclusive_loops!` has already converted the bounds to MLIR's signed,
# exclusive convention.
function emit_for!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    ir = kc.ir
    bound(role) = read_operand!(kc, block, RegionIR.operand(ir, op, role))
    lower, upper, step = bound(:lower), bound(:upper), bound(:step)
    results = RegionIR.results(ir, op)
    inits = read_slots!(kc, block, RegionIR.operands(ir, op, :init), results)

    r = RegionIR.region(ir, op, :body)
    body, inner = build_body!(kc, r)
    yields = emit_yield!(inner, body, r, results)
    check_places(inits, Iterators.drop(block_arguments(body), 1), yields)

    mop = scf.for_(
        lower, upper, step, inits;
        region = region(body), results = [IR.type(v) for v in inits], location = loc(kc.ctx),
    )
    push!(block, mop)
    bind_results!(kc, op, mop)
    return nothing
end

# The condition forwards its payload to the body on success and to the
# loop results on exit. Only the body's yield must match the initializers.
function emit_while!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    ir = kc.ir
    before = RegionIR.region(ir, op, :before)
    after = RegionIR.region(ir, op, :after)
    carried = RegionIR.arguments(ir, before)
    inits = read_slots!(kc, block, RegionIR.operands(ir, op, :init), carried)
    test, test_kc = build_body!(kc, before)
    term = RegionIR.terminator(ir, before)
    cond = read_operand!(test_kc, test, RegionIR.operand(ir, term, :cond))
    payload = read_slots!(test_kc, test, RegionIR.operands(ir, term, :payload), RegionIR.arguments(ir, after))
    push!(test, scf.condition(cond, payload; location = loc(kc.ctx)))
    body, body_kc = build_body!(kc, after)
    yields = emit_yield!(body_kc, body, after, carried)
    check_places(inits, block_arguments(test), yields)
    check_places(payload, block_arguments(body))

    mop = scf.while_(
        inits; results = IR.Type[IR.type(v) for v in payload],
        before = region(test), after = region(body), location = loc(kc.ctx),
    )
    push!(block, mop)
    bind_results!(kc, op, mop)
    return nothing
end

function emit_if!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    ir = kc.ir
    cond_value = read_operand!(kc, block, RegionIR.operand(ir, op, :cond))
    then_r, else_r = RegionIR.region(ir, op, :then), RegionIR.region(ir, op, :else)

    then_block, then_kc = build_body!(kc, then_r)
    results = RegionIR.results(ir, op)
    then_yields = emit_yield!(then_kc, then_block, then_r, results)
    else_block, else_kc = build_body!(kc, else_r)
    check_places(then_yields, emit_yield!(else_kc, else_block, else_r, results))

    mop = scf.if_(
        cond_value;
        thenRegion = region(then_block), elseRegion = region(else_block),
        results = [IR.type(y) for y in then_yields], location = loc(kc.ctx),
    )
    push!(block, mop)
    bind_results!(kc, op, mop)
    return nothing
end

# Check loop forms before lowering any initializers. An undefined initial
# value can otherwise hide the unsupported loop that needs it. `at` tells the place
# of an operation.
function check_region_owners(ir::RegionIR.IR, at = source_at)
    RegionIR.walk(ir) do op
        k = RegionIR.kind(ir, op)
        RegionIR.ownsregions(k) || return
        k in (k"scf.for", k"scf.while", k"core.if") && return
        what = if k == k"core.loop"
            " (could not lower this loop to scf.for or scf.while. A loop over a range must count \
            up by a step that is a constant: `10:-1:1`, and a step known only at run time, cannot \
            be compiled. A loop cannot end at two places either, through a `break`, a `return`, \
            `&&` in the condition of a `while`, for which `&` may do, or an error, which a \
            conversion that checks its value has: write `i % Int32` for `Int32(i)`)" * throwing_call(ir, at)
        elseif k == k"core.try"
            " (cannot compile `try` in a kernel)"
        else
            ""
        end
        throw(KernelError("no lowering for $k$what", at(ir, op)))
    end
    return nothing
end

# The structured IR of `f` for `argtypes`, ready to lower: made once for the cores
# of the design of `core`, and anew for a kernel compiled on its own.
structured_kernel(::Nothing, @nospecialize(f), @nospecialize(argtypes)) = structure_kernel(f, argtypes)
structured_kernel(core::CoreContext, @nospecialize(f), @nospecialize(argtypes)) =
    get!(() -> structure_kernel(f, argtypes), core.design.structured, Base.signature_type(f, argtypes))

# The call in `ir` that never returns, with the types of its arguments and where
# it is: what a kernel that always throws has. There may be several, one on each
# way through the kernel. Those that are all that a branch does are checks, and
# the types that they check may be lost in a kernel that always throws, so a
# call that is not one is named before them. Of the others, a call of
# `kernel_problem`, which says what is wrong, or of a function that has no
# method, most often one without a method for a `Vec`, is named before any
# other, and otherwise the first one is. `at` tells the place of an operation.
function throwing_call(ir::RegionIR.IR, at = source_at)
    best, found = 4, ""
    RegionIR.walk(ir) do op
        k = RegionIR.kind(ir, op)
        (k == k"julia.call" || k == k"julia.invoke") || return
        RegionIR.type(ir, RegionIR.result(ir, op)) === Union{} || return
        callee = RegionIR.callee(ir, op)
        callee === nothing && return
        rank, message = thrown_by(ir, op, something(callee))
        rank += 2 * is_check(ir, op)
        rank < best || return
        best, found = rank, message * at(ir, op)
    end
    return found
end

# The error of the call `op` of `f`, which never returns: 0 if it says what is wrong with the
# kernel and 1 otherwise, and its message.
function thrown_by(ir::RegionIR.IR, op::RegionIR.Op, @nospecialize(f))
    if f === kernel_problem
        message = RegionIR.known_constant(ir, only(RegionIR.operands(ir, op, :args)))
        return 0, ": " * something(message, "a function is called with arguments it does not take")
    end
    types = Any[
        o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(something(RegionIR.known_constant(ir, o), o))
            for o in RegionIR.operands(ir, op, :args)
    ]
    f, types, missing_method = innermost_throw(f, types)
    arguments = join(types, ", ")
    missing_method && return 0, ": `$f` has no method for ($arguments)"
    return 1, f === throw ? ": it throws a $arguments" : ": `$f` throws for ($arguments)"
end

# Whether a branch does nothing but the call `op`, or making the error that it throws.
function is_check(ir::RegionIR.IR, op::RegionIR.Op)
    region = parent(ir, op)
    branch = RegionIR.owner(ir, region)
    (branch === nothing || RegionIR.kind(ir, branch) != k"core.if") && return false
    before = Iterators.takewhile(!=(op), RegionIR.ops(ir, region))
    return all(o -> all(r -> RegionIR.type(ir, r) <: Exception, RegionIR.results(ir, o)), before)
end

# The call that never returns inside the call of `f` with arguments of `types`,
# which does not either: its function, the types of its arguments, and whether
# the function has no method for them. Such a call is looked for in all of the
# code of `f` and of what it calls; if there is none, it is the first call that
# never returns, down to one that throws itself.
function innermost_throw(@nospecialize(f), types::Vector{Any}, depth::Int = 0)
    # The function that has no method: a singleton, or a type of which no constructor takes the arguments.
    f === Core.throw_methoderror && length(types) > 1 && Base.isType(types[1]) &&
        return types[1].parameters[1], types[2:end], true
    f === Core.throw_methoderror && length(types) > 1 && Base.issingletontype(types[1]) &&
        return types[1].instance, types[2:end], true
    here = (f, types, false)
    (depth < 32 && !(f isa Core.Builtin) && !(f isa Core.IntrinsicFunction)) || return here
    typed = try
        Base.code_typed_by_type(Tuple{Core.Typeof(f), types...}; interp = IRONInterpreter(), optimize = false)
    catch err
        err isa InterruptException && rethrow()
        return here
    end
    isempty(typed) && return (f, types, true)
    length(typed) == 1 || return here
    code = first(only(typed))
    code isa Core.CodeInfo || return here
    type_of(x) = x isa Core.SSAValue ? CC.widenconst(code.ssavaluetypes[x.id]) :
        x isa Core.SlotNumber ? CC.widenconst(code.slottypes[x.id]) :
        x isa GlobalRef ? (isconst(x.mod, x.name) ? Core.Typeof(getglobal(x.mod, x.name)) : Any) :
        x isa QuoteNode ? Core.Typeof(x.value) : Core.Typeof(x)
    found = nothing
    for (i, statement) in enumerate(code.code)
        (Meta.isexpr(statement, :call) && code.ssavaluetypes[i] === Union{}) || continue
        F = type_of(statement.args[1])
        (isconcretetype(F) && Base.issingletontype(F)) || continue
        inner = innermost_throw(F.instance, Any[type_of(x) for x in statement.args[2:end]], depth + 1)
        inner[3] && return inner
        found === nothing && (found = inner)
    end
    return something(found, here)
end

# Give each loop over a range with a bound that the core computes and a step that is a power
# of two above 2, as `for i in 1:16:n`, a counter of its iterations from 0 on, and compute
# `i` from that in the body. `exclusive_loops!` would make two nested loops of it, as the
# last increment of `i` could overflow. The compiler of the cores cannot tell from those
# that a subscript is a multiple of the step, and takes a vector access apart that it cannot
# tell to be aligned. Their number fits the type of `i`, and a shift gives it. The compiler
# of the cores has no code for the division of an `Int` by a constant that is no power of two.
function count_iterations!(ir::RegionIR.IR)
    loops = RegionIR.Op[]
    RegionIR.walk(ir) do op
        (RegionIR.kind(ir, op) == k"scf.for" && RegionIR.attributes(ir, op).inclusive) || return
        counter = first(RegionIR.arguments(ir, RegionIR.region(ir, op, :body)))
        RegionIR.type(ir, counter) in (Int, Int32) || return
        lower, upper, step = (RegionIR.known_constant(ir, RegionIR.operand(ir, op, role)) for role in (:lower, :upper, :step))
        (step !== nothing && something(step) > 2 && ispow2(something(step)) && (lower === nothing || upper === nothing)) && push!(loops, op)
    end
    for op in loops
        lower, upper, step = (RegionIR.operand(ir, op, role) for role in (:lower, :upper, :step))
        T = RegionIR.type(ir, first(RegionIR.arguments(ir, RegionIR.region(ir, op, :body))))
        literal(x) = x isa Int ? RegionIR.Literal(T(x)) : x
        call(b, f, args...; type = T) = RegionIR.value!(b, k"julia.call", RegionIR.Literal(f), map(literal, args)...; type)
        b = RegionIR.Builder(ir, RegionIR.before(op))
        # The bounds are compared once, before the loop. Their distance fits the type without its sign.
        distance = call(b, Base.sub_int, upper, lower)
        shift = trailing_zeros(something(RegionIR.known_constant(ir, step)))
        trips = call(b, Base.add_int, call(b, Base.lshr_int, distance, shift), 1)
        trips = call(b, Core.ifelse, call(b, Base.sle_int, lower, upper; type = Bool), trips, 0)

        body = RegionIR.region(ir, op, :body)
        counter = first(RegionIR.arguments(ir, body))
        RegionIR.redefined!(ir, counter)
        uses = collect(RegionIR.uses(ir, counter))
        b = RegionIR.Builder(ir, RegionIR.at_start(body))
        i = call(b, Base.add_int, lower, call(b, Base.mul_int, counter, step))
        foreach(u -> RegionIR.setoperand!(ir, u, i), uses)
        for (role, x) in ((:lower, 0), (:upper, trips), (:step, 1))
            RegionIR.setoperand!(ir, RegionIR.Use(ir, op, role), literal(x))
        end
        RegionIR.setattributes!(ir, op; inclusive = false)
        # What the loop returns is what it carries then, also where it ran no iteration.
        # This function is internal to RegionIR: checked with 0.1.0 at `666627a`.
        RegionIR.complete_with_carries!(ir, op)
    end
    return ir
end

# The structured code of `f` for `argtypes`, in the form that the code of a core is made from.
function structure_kernel(@nospecialize(f), @nospecialize(argtypes))
    results = RegionIR.code_structured(f, argtypes; profile = :single_exit, interp = IRONInterpreter())
    length(results) == 1 ||
        throw(KernelError("expected exactly one method of $f for $argtypes, found $(length(results))"))
    return structure_kernel!(only(results)...; name = "kernel $f", at = source_at)
end

# Bring the structured code `ir` of a kernel that returns a `rettype` into that form. In errors,
# `name` is what the kernel is called and `at` tells the place of an operation. `check` is called
# with the code before the loops and branches that a core cannot run are refused.
function structure_kernel!(ir::RegionIR.IR, @nospecialize(rettype); name, at, check = Returns(nothing))
    rettype === Union{} && throw(KernelError("$name always throws$(throwing_call(ir, at))"))
    rettype === Nothing ||
        throw(KernelError("$name must return nothing, got $rettype"))

    count_iterations!(ir)
    # MLIR's `scf.for` is exclusive and signed. Its last increment must fit.
    RegionIR.exclusive_loops!(ir)
    # An empty range can leave the counter undefined. Prune unused results
    # before lowering, since `scf.yield` needs a value for every result.
    RegionIR.dce!(ir)

    check(ir)
    check_region_owners(ir, at)
    return ir
end

"""
    compile_kernel!(ctx, block, f, argtypes, args; fifos = String[], core = nothing)

Compile `f` for `argtypes` and emit its body directly into `block`. Supply one
MLIR value in `args` for each runtime parameter. Singleton arguments such as
FIFO handles and `Val`s are known at compile time; `fifos` names the FIFO of
every position a [`FifoHandle`](@ref) among them has.

Kernels communicate through their tiles and must return `nothing`. IRON also
applies these rules to Julia functions it inlines during lowering.

`core` is the [`CoreContext`](@ref) of the core that the kernel is for. There, scalar
float operations that the core compiler does not round correctly become calls of
compiler-rt routines (see `emit_core_float!`); a kernel compiled on its own, without
a `core`, keeps `arith`.

[`IRONInterpreter`](@ref) applies device semantics during inference. For
example, a scalar microfloat conversion is reported as unsupported instead of
expanding into the software implementation its package provides.
"""
function compile_kernel!(
        ctx::IR.Context, block::IR.Block, @nospecialize(f), @nospecialize(argtypes),
        args::Vector{IR.Value}; fifos::Vector{String} = String[], core::Union{Nothing, CoreContext} = nothing,
    )
    ir = structured_kernel(core, f, argtypes)
    kc = KernelContext(ctx, ir, fifos, core)
    # RegionIR includes `#self#` before the explicit parameters.
    params = RegionIR.arguments(ir, RegionIR.ROOT)
    bound = [i for (i, T) in enumerate(argtypes.parameters) if !isghost(T)]
    length(bound) == length(args) || error(
        "IRON: $f takes $(length(bound)) run-time arguments for $argtypes, but \
        $(length(args)) MLIR values were supplied"
    )
    for (i, arg) in zip(bound, args)
        kc.values[params[i + 1]] = arg
    end
    emit_block!(kc, block, RegionIR.ROOT)
    return nothing
end
