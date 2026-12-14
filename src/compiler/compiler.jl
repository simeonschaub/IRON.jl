# Compiles a Julia function into MLIR ops emitted directly into a caller-provided
# block. IRStructurizer recovers scf-style structured control flow from Julia's
# IR; this file translates the result op-by-op.

# Julia's `Int` becomes `index` so it can drive loop bounds and memref subscripts;
# sized integers and floats map to their MLIR equivalents.
function mlir_type(ctx::IR.Context, T)
    T === Int && return IR.IndexType(; context = ctx)
    T <: Tile && return memref_type(ctx, T)
    T <: Vec && return vector_type(ctx, T)
    T <: Mat && return vector_type(ctx, T)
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
    Base.eq_int => (arith.cmpi, 0),
    Base.ne_int => (arith.cmpi, 1),
    Base.:(===) => (arith.cmpi, 0),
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

Threads the MLIR context and the Julia-value => MLIR-value map through emission.
`values` maps IRStructurizer SSA values, block arguments and `Core.Argument`s to
MLIR `Value`s -- except for `ForOp`/`IfOp`, which map to the `Operation` itself so
that a downstream `getfield` on their tuple result can select the right result.
`constants` memoizes materialized literals, keyed by type and value, and `indices`
memoizes 0-based subscripts. `used` is the set of SSA values the kernel actually
reads, used to skip emitting dead arithmetic.
"""
struct KernelContext
    ctx::IR.Context
    values::Dict{Any, Any}
    constants::Dict{Tuple{DataType, Any}, IR.Value}
    indices::Dict{Any, IR.Value}
    used::IRStructurizer.UseIndex
end

KernelContext(ctx::IR.Context, used::IRStructurizer.UseIndex) = KernelContext(
    ctx, Dict{Any, Any}(), Dict{Tuple{DataType, Any}, IR.Value}(), Dict{Any, IR.Value}(), used
)

# Copied when descending into a nested region: values defined in the enclosing block
# dominate the nested one and stay visible, while anything the nested region defines
# is confined to its copy.
Base.copy(kc::KernelContext) = KernelContext(
    kc.ctx, copy(kc.values), copy(kc.constants), copy(kc.indices), kc.used
)

# Resolve a Julia value to an MLIR Value, materializing an arith.constant for literals.
#
# Constants are cached per (type, value): keying on the value alone would conflate
# literals that Julia considers equal but MLIR does not, so that `Int32(1)` and the
# `index` 1 would share one constant and produce a type-mismatched op.
#
# A constant global the kernel reads arrives as a `GlobalRef` and is materialized
# from its value. A global that is not constant has no value the compiled core
# could rely on, and is rejected.
function lookup!(kc::KernelContext, block::IR.Block, v)
    haskey(kc.values, v) && return kc.values[v]
    v isa QuoteNode && return lookup!(kc, block, v.value)
    if v isa GlobalRef
        (isdefined(v.mod, v.name) && isconst(v.mod, v.name)) || error(
            "IRON: a kernel can only read constant globals, and $(v.mod).$(v.name) is not \
            declared `const`"
        )
        return lookup!(kc, block, getglobal(v.mod, v.name))
    end
    v isa Union{Integer, AbstractFloat, Bool} ||
        error("IRON: cannot materialize $(repr(v))::$(typeof(v)) as an MLIR value")
    key = (typeof(v), v)
    haskey(kc.constants, key) && return kc.constants[key]
    op = arith.constant(; value = float_or_int_attr(kc.ctx, v), location = loc(kc.ctx))
    push!(block, op)
    result = IR.result(op, 1)
    kc.constants[key] = result
    return result
end

# MLIR.jl's float attribute constructor derives the MLIR type from the Julia type
# itself, which does not reach the element types `mlir_eltype` adds (FP8 among
# them), so the attribute is built against an explicit type instead. MLIR rounds
# the double to the target format.
function float_or_int_attr(ctx::IR.Context, v)
    type = mlir_type(ctx, typeof(v))
    v isa AbstractFloat || return IR.Attribute(v, type)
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
    length(indices) == rank || error(
        "IRON: a $(rank)-dimensional tile takes $rank subscripts, got $(length(indices))"
    )
    return IR.Value[memref_index!(kc, block, i) for i in Iterators.reverse(indices)]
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
# This applies to the cores of a design, so only while `generate_mlir` compiles
# them (`EXTERNAL_FUNCTIONS` is set). A kernel compiled on its own, for the host,
# keeps `arith`, which the host computes correctly.

const NARROW_FLOATS = (Float16, Core.BFloat16)
const FLOAT_ARITH = (Base.add_float, Base.sub_float, Base.mul_float, Base.div_float)
const FLOAT_CONVERSIONS = (Base.fpext, Base.fptrunc, Base.sitofp, Base.uitofp, Base.fptosi, Base.fptoui)

"""
    EXTERNAL_FUNCTIONS

The functions that the cores of the design being generated call by name, mapped
to their MLIR function types; `generate_mlir` declares them in the device. It is
`nothing` while a kernel is compiled outside a design.
"""
const EXTERNAL_FUNCTIONS = Base.ScopedValues.ScopedValue{Union{Nothing, Dict{String, String}}}(nothing)

# What a call of such a function is emitted as: a `func.call`, whose callee the
# verifier resolves in the device, the symbol table that declares it.
const EXTERNAL_CALL = "func.call"

# Call the function `name` of the core's runtime with `args`, returning its result
# of type `result`, or `nothing` for a function without one.
external_call!(kc::KernelContext, block::IR.Block, name::String, args::Vector{IR.Value}, result) =
    external_call!(kc.ctx, block, name, args, result)
function external_call!(
        ctx::IR.Context, block::IR.Block, name::String, args::Vector{IR.Value},
        result::Union{Nothing, IR.Type},
    )
    EXTERNAL_FUNCTIONS[][name] = "($(join(string.(IR.type.(args)), ", "))) -> $(something(result, "()"))"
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
    fn in FLOAT_ARITH && return T in NARROW_FLOATS || (T === Float32 && fn in (Base.add_float, Base.sub_float))
    fn === Base.fpext && return S === Float16
    fn === Base.fptrunc && return T in NARROW_FLOATS
    return S in NARROW_FLOATS || T in NARROW_FLOATS
end

function emit_core_float!(kc::KernelContext, block::IR.Block, jblock, inst, fn, ops)
    T = CC.widenconst(inst[:type])
    f32 = mlir_type(kc.ctx, Float32)
    if fn in FLOAT_ARITH
        x, y = (convert_core_float!(kc, block, lookup!(kc, block, o), T, Float32) for o in ops)
        routine = fn === Base.add_float ? "__addsf3" : fn === Base.sub_float ? "__subsf3" : nothing
        z = if routine === nothing
            push_result!(block, ARITH_OPS[fn][1](x, y; result = f32, location = loc(kc.ctx)))
        else
            external_call!(kc, block, routine, IR.Value[x, y], f32)
        end
        return convert_core_float!(kc, block, z, Float32, T)
    end
    # A conversion: `f(T, x)`.
    S = argtype(jblock, ops[2])
    x = lookup!(kc, block, ops[2])
    (fn === Base.fpext || fn === Base.fptrunc) && return convert_core_float!(kc, block, x, S, T)
    if fn === Base.fptosi || fn === Base.fptoui
        x = convert_core_float!(kc, block, x, S, Float32)
        return push_result!(block, CONVERT_OPS[fn](x; out = mlir_type(kc.ctx, T), location = loc(kc.ctx)))
    end
    return error(
        "IRON: cannot convert $S to $T on a core: the core compiler's conversion does \
        not round correctly, and its runtime has no routine that does"
    )
end

# Convert the float `x` from type `S` to type `T` on a core, rounding correctly.
function convert_core_float!(kc::KernelContext, block::IR.Block, x::IR.Value, @nospecialize(S), @nospecialize(T))
    S === T && return x
    f32 = mlir_type(kc.ctx, Float32)
    if S === Float16
        x, S = external_call!(kc, block, "__extendhfsf2", IR.Value[x], f32), Float32
    elseif S === Core.BFloat16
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

function emit_call!(kc::KernelContext, block::IR.Block, jblock, inst)
    resolved = IRStructurizer.resolve_call(jblock, inst)
    if resolved === nothing
        stmt = inst[:stmt]
        callee = stmt.args[stmt.head === :invoke ? 2 : 1]
        error(
            "IRON: cannot compile a call of a $(CC.widenconst(IRStructurizer.value_type(jblock, callee))): \
            the function called must be known from its type, which a closure that \
            captures variables and is not inlined is not"
        )
    end
    fn, ops = resolved
    ssa = IRStructurizer.SSAValue(inst[:ssa_idx])

    # A statement that computes a type (`Core.apply_type` for `Mat{8, 8, T}`, say)
    # is compile-time information; its users read the inferred type instead.
    CC.widenconst(inst[:type]) <: Type && return nothing

    # A ForOp/IfOp result is a Julia tuple; `getfield(op, i)` selects one of the
    # MLIR op's results. `kc.values` holds the Operation for exactly this case.
    if fn === Core.getfield || fn === Base.getfield
        source = get(kc.values, ops[1], nothing)
        source isa IR.Operation || error(
            "IRON: cannot compile reading a field of a \
            $(CC.widenconst(IRStructurizer.value_type(jblock, ops[1]))); only the results \
            of a loop or a branch are taken apart"
        )
        kc.values[ssa] = IR.result(source, ops[2])
        return nothing
    end

    if fn === Base.getindex
        tile = lookup!(kc, block, ops[1])
        indices = subscripts!(kc, block, tile, @view ops[2:end])
        op = memref.load(
            tile, indices;
            result = mlir_type(kc.ctx, inst[:type]), location = loc(kc.ctx),
        )
        push!(block, op)
        kc.values[ssa] = IR.result(op, 1)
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
        haskey(kc.used, ssa) || return nothing
        source = lookup!(kc, block, ops[2])
        out = mlir_type(kc.ctx, inst[:type])
        if IR.type(source) == out
            kc.values[ssa] = source
        else
            op = arith.bitcast(source; out, location = loc(kc.ctx))
            push!(block, op)
            kc.values[ssa] = IR.result(op, 1)
        end
        return nothing
    end

    if fn === Core.ifelse
        haskey(kc.used, ssa) || return nothing
        condition, a, b = (lookup!(kc, block, o) for o in ops)
        op = arith.select(
            condition, a, b; result = mlir_type(kc.ctx, inst[:type]), location = loc(kc.ctx),
        )
        push!(block, op)
        kc.values[ssa] = IR.result(op, 1)
        return nothing
    end

    if isintrinsic(fn)
        value = emit_intrinsic!(kc, block, jblock, inst, fn, ops)
        value === nothing || (kc.values[ssa] = value)
        return nothing
    end

    if EXTERNAL_FUNCTIONS[] !== nothing && (fn in FLOAT_ARITH || fn in FLOAT_CONVERSIONS)
        # The value operand: the first of an operation, the second of a conversion
        # `f(T, x)`.
        S = CC.widenconst(IRStructurizer.value_type(jblock, ops[fn in FLOAT_ARITH ? 1 : 2]))
        if is_core_float(fn, S, CC.widenconst(inst[:type]))
            # Pure, like the arithmetic below.
            haskey(kc.used, ssa) || return nothing
            kc.values[ssa] = emit_core_float!(kc, block, jblock, inst, fn, ops)
            return nothing
        end
    end

    builder = get(CONVERT_OPS, fn, nothing)
    if builder !== nothing
        # Julia's conversion intrinsics are `f(T, x)`: the type comes first, so the
        # value is the second operand and the target is the inferred result type.
        source = lookup!(kc, block, ops[2])
        out = mlir_type(kc.ctx, inst[:type])
        # `index` is not a fixed-width integer, so a conversion to or from Julia's
        # `Int` is an index cast rather than an extension or truncation.
        index = IR.IndexType(; context = kc.ctx)
        if (out == index || IR.type(source) == index) &&
                fn in (Base.sext_int, Base.zext_int, Base.trunc_int)
            builder = fn === Base.zext_int ? arith.index_castui : arith.index_cast
        end
        op = builder(source; out, location = loc(kc.ctx))
        push!(block, op)
        kc.values[ssa] = IR.result(op, 1)
        return nothing
    end

    entry = get(ARITH_OPS, fn, nothing)
    entry === nothing && return emit_nested_call!(kc, block, jblock, inst, fn, ops)
    builder, predicate = entry

    # Arithmetic is pure, so an unused result means the whole op is dead. These do
    # show up: structurizing a loop turns its exit test into `scf.for` bounds and
    # leaves the original comparison behind with no remaining reader.
    haskey(kc.used, ssa) || return nothing

    args = IR.Value[lookup!(kc, block, o) for o in ops]
    result = mlir_type(kc.ctx, inst[:type])
    op = if predicate === nothing
        builder(args...; result, location = loc(kc.ctx))
    else
        builder(
            args...; result,
            predicate = IR.Attribute(predicate, IR.Type(Int64; context = kc.ctx)),
            location = loc(kc.ctx),
        )
    end
    push!(block, op)
    kc.values[ssa] = IR.result(op, 1)
    return nothing
end

# Whether an argument of type `T` is known from its type alone, so that a kernel
# has no value for it: a singleton, or a type passed as an argument.
isghost(@nospecialize(T)) = Base.issingletontype(T) || Base.isType(T)

# A call the optimizer left out of line: a Julia function of the kernel's own,
# such as a micro-kernel called from a core program. It is compiled the way the
# kernel itself is and emitted in place, so the core stays one function. Only
# methods are accepted (a builtin or intrinsic reaching here has no lowering), and
# like a kernel the callee communicates through its tiles and returns `nothing`.
function emit_nested_call!(kc::KernelContext, block::IR.Block, jblock, inst, fn, ops)
    (fn isa Core.Builtin || fn isa Core.IntrinsicFunction) &&
        error("IRON: no lowering registered for $fn")
    types = Any[CC.widenconst(IRStructurizer.value_type(jblock, o)) for o in ops]
    hasmethod(fn, Tuple{types...}) || error("IRON: no lowering registered for $fn")
    # The inferred type of an unused call result is not kept precise in optimized
    # IR, so the callee's return type is checked by `compile_kernel!` itself; here
    # it is enough that nothing reads the result.
    haskey(kc.used, IRStructurizer.SSAValue(inst[:ssa_idx])) && error(
        "IRON: no lowering registered for $fn, and it cannot be compiled as a nested \
        call because its result is used"
    )
    values = IR.Value[lookup!(kc, block, o) for (o, T) in zip(ops, types) if !isghost(T)]
    compile_kernel!(kc.ctx, block, fn, Tuple{types...}, values)
    return nothing
end

function emit_block!(kc::KernelContext, block::IR.Block, jblock)
    for inst in IRStructurizer.instructions(jblock)
        stmt = inst[:stmt]
        if stmt isa IRStructurizer.ForOp
            emit_for!(kc, block, stmt, inst)
        elseif stmt isa IRStructurizer.IfOp
            emit_if!(kc, block, stmt, inst)
        elseif stmt isa IRStructurizer.WhileOp
            error(
                "IRON: cannot compile a loop whose exit test is computed in the loop, \
                such as a `while` loop; only loops with a trip count known on entry, \
                such as `for` over a range, are supported"
            )
        elseif stmt isa IRStructurizer.LoopOp
            error(
                "IRON: cannot compile a loop that can exit early, through a `break` or \
                a `return` inside it; only loops that run their whole range are supported"
            )
        elseif stmt isa IRStructurizer.TryOp
            error("IRON: cannot compile `try` in a kernel")
        elseif IRStructurizer.iscall(inst)
            emit_call!(kc, block, jblock, inst)
        elseif Meta.isexpr(stmt, :new)
            error(
                "IRON: cannot construct a $(CC.widenconst(inst[:type])) in a kernel (a \
                closure that captures variables is constructed unless it is inlined)"
            )
        elseif Meta.isexpr(stmt, :code_coverage_effect)
            # Inserted when Julia runs with code coverage; a core does not count lines.
            continue
        elseif stmt === nothing ||
                stmt isa Union{GlobalRef, IRStructurizer.SSAValue, Core.Argument, IRStructurizer.BlockArgument}
            # A value on its own: a global read that inference could not fold (one
            # that is not constant, which `lookup!` rejects) or a copy of another value.
            ssa = IRStructurizer.SSAValue(inst[:ssa_idx])
            haskey(kc.used, ssa) && (kc.values[ssa] = lookup!(kc, block, stmt))
        else
            error("IRON: cannot compile the statement `$stmt` in a kernel")
        end
    end
    return nothing
end

# Build an MLIR block for a structured region's body. `extra_args` seats leading
# block arguments that IRStructurizer does not report in `arguments`, namely a
# ForOp's induction variable.
function build_body!(kc::KernelContext, jbody; extra_args = Pair[])
    body_args = IRStructurizer.arguments(jbody)
    arg_types = IR.Type[
        IR.Type[t for (_, t) in extra_args];
        [mlir_type(kc.ctx, a.type) for a in body_args]
    ]
    block = IR.Block(arg_types, [loc(kc.ctx) for _ in arg_types])

    inner = copy(kc)
    for (i, (jval, _)) in enumerate(extra_args)
        inner.values[jval] = IR.argument(block, i)
    end
    for (i, a) in enumerate(body_args)
        inner.values[a] = IR.argument(block, length(extra_args) + i)
    end

    emit_block!(inner, block, jbody)
    return block, inner
end

# Emit the scf.yield closing a structured region, returning the yielded values.
function emit_yield!(kc::KernelContext, block::IR.Block, jbody)
    term = IRStructurizer.terminator(jbody)
    values = IR.Value[lookup!(kc, block, v) for v in IRStructurizer.operands(term)]
    push!(block, scf.yield(values; location = loc(kc.ctx)))
    return values
end

function emit_for!(kc::KernelContext, block::IR.Block, forop, inst)
    lower = lookup!(kc, block, forop.lower)
    upper = lookup!(kc, block, forop.upper)
    step = lookup!(kc, block, forop.step)
    inits = IR.Value[lookup!(kc, block, v) for v in forop.init_values]

    body, inner = build_body!(
        kc, forop.body;
        extra_args = [forop.iv_arg => IR.IndexType(; context = kc.ctx)],
    )
    emit_yield!(inner, body, forop.body)

    op = scf.for_(
        lower, upper, step, inits;
        region = region(body), results = [IR.type(v) for v in inits], location = loc(kc.ctx),
    )
    push!(block, op)
    kc.values[IRStructurizer.SSAValue(inst[:ssa_idx])] = op
    return nothing
end

function emit_if!(kc::KernelContext, block::IR.Block, ifop, inst)
    (cond,) = IRStructurizer.operands(ifop)
    cond_value = lookup!(kc, block, cond)
    jblocks = IRStructurizer.blocks(ifop)

    then_block, then_kc = build_body!(kc, jblocks[1])
    then_yields = emit_yield!(then_kc, then_block, jblocks[1])
    then_region = region(then_block)

    else_region = IR.Region()
    if length(jblocks) > 1
        else_block, else_kc = build_body!(kc, jblocks[2])
        emit_yield!(else_kc, else_block, jblocks[2])
        push!(else_region, else_block)
    end

    op = scf.if_(
        cond_value;
        thenRegion = then_region, elseRegion = else_region,
        results = [IR.type(y) for y in then_yields], location = loc(kc.ctx),
    )
    push!(block, op)
    kc.values[IRStructurizer.SSAValue(inst[:ssa_idx])] = op
    return nothing
end

"""
    compile_kernel!(ctx, block, f, argtypes, args)

Compile Julia function `f`, called with `argtypes`, and emit its body into `block`.
`args` are the MLIR values bound to `f`'s parameters, so the kernel is inlined at
the point of use rather than emitted as a separate function. Parameters of
singleton type (FIFO handles, `Val`s) are compile-time only and take no value.

A call to another Julia function that the optimizer did not inline is compiled the
same way and emitted in place.

While `generate_mlir` compiles the cores of a design, scalar float operations that
the core compiler does not round correctly become calls of compiler-rt routines
instead (see `emit_core_float!`); a kernel compiled on its own keeps `arith`.

Only kernels returning `nothing` are supported: a kernel communicates through the
tiles it writes.

Inference runs under [`IRONInterpreter`](@ref), so the kernel is inferred against
device semantics -- notably, a scalar microfloat conversion is reported as
unsupported instead of expanding into the software implementation its package
provides.
"""
function compile_kernel!(
        ctx::IR.Context, block::IR.Block, @nospecialize(f), @nospecialize(argtypes),
        args::Vector{IR.Value},
    )
    # IRStructurizer cannot structurize a generated function directly, only its
    # body once it has been inlined into an ordinary caller.
    for m in methods(f, argtypes)
        isdefined(m, :generator) && error(
            "IRON: $f is a generated function and can only be compiled inlined into \
            its caller; add `Expr(:meta, :inline)` to the code it returns"
        )
    end
    return IR.@with_context ctx _compile_kernel!(ctx, block, f, argtypes, args)
end

function _compile_kernel!(
        ctx::IR.Context, block::IR.Block, @nospecialize(f), @nospecialize(argtypes),
        args::Vector{IR.Value},
    )
    results = IRStructurizer.code_structured(f, argtypes; interp = IRONInterpreter())
    length(results) == 1 ||
        error("IRON: expected exactly one method of $f for $argtypes, found $(length(results))")
    sci, rettype = only(results)
    rettype === Nothing ||
        error("IRON: kernel $f must return nothing, got $rettype")

    entry = first(eachblock(sci))
    kc = KernelContext(ctx, IRStructurizer.uses(entry))
    # Parameters are referenced as Core.Argument(i+1); Argument(1) is #self#. A
    # parameter of singleton type (a FIFO handle, a `Val`) is compile-time
    # information only: it has no MLIR value and takes none from `args`.
    bound = [i for (i, T) in enumerate(argtypes.parameters) if !isghost(T)]
    length(bound) == length(args) || error(
        "IRON: $f takes $(length(bound)) run-time arguments for $argtypes, but \
        $(length(args)) MLIR values were supplied"
    )
    for (i, arg) in zip(bound, args)
        kc.values[Core.Argument(i + 1)] = arg
    end
    emit_block!(kc, block, entry)
    return nothing
end
