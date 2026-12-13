# RegionIR recovers structured control flow from Julia IR. Lower each region
# into an MLIR block and bind its arguments and results to MLIR values.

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
# arith.cmpi predicates: 0 eq, 1 ne, 2 slt, 3 sle, 4 sgt, 5 sge.
const ARITH_OPS = Dict{Any, Tuple{Any, Union{Nothing, Int}}}(
    Base.add_int => (arith.addi, nothing),
    Base.sub_int => (arith.subi, nothing),
    Base.mul_int => (arith.muli, nothing),
    Base.sdiv_int => (arith.divsi, nothing),
    Base.srem_int => (arith.remsi, nothing),
    Base.checked_srem_int => (arith.remsi, nothing),
    Base.urem_int => (arith.remui, nothing),
    Base.and_int => (arith.andi, nothing),
    Base.or_int => (arith.ori, nothing),
    Base.xor_int => (arith.xori, nothing),
    Base.add_float => (arith.addf, nothing),
    Base.sub_float => (arith.subf, nothing),
    Base.mul_float => (arith.mulf, nothing),
    Base.div_float => (arith.divf, nothing),
    Base.slt_int => (arith.cmpi, 2),
    Base.sle_int => (arith.cmpi, 3),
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
    Base.fptosi => arith.fptosi,
)

"""
    KernelContext

State for lowering a kernel. `values` maps RegionIR arguments and results to MLIR
values. `constants` caches literals by type and value. `indices` caches zero-based
subscripts.
"""
struct KernelContext
    ctx::IR.Context
    ir::RegionIR.IR
    values::Dict{RegionIR.Value, IR.Value}
    constants::Dict{Tuple{DataType, Any}, IR.Value}
    indices::Dict{Any, IR.Value}
end

KernelContext(ctx::IR.Context, ir::RegionIR.IR) = KernelContext(
    ctx, ir, Dict{RegionIR.Value, IR.Value}(), Dict{Tuple{DataType, Any}, IR.Value}(), Dict{Any, IR.Value}()
)

# Nested regions inherit the enclosing block's definitions. Keep local
# definitions out of sibling regions.
Base.copy(kc::KernelContext) = KernelContext(
    kc.ctx, kc.ir, copy(kc.values), copy(kc.constants), copy(kc.indices)
)

"""
    KernelError(msg, at = "")

A lowering error in a kernel. The source location is empty when unavailable.
"""
struct KernelError <: Exception
    msg::String
    at::String
end
KernelError(msg::AbstractString) = KernelError(msg, "")
Base.showerror(io::IO, e::KernelError) = print(io, "IRON: ", e.msg, e.at)

# The first frame identifies the call in the kernel even for inlined code.
function source_at(ir::RegionIR.IR, op::RegionIR.Op)
    frames = RegionIR.source_location(ir, op)
    (isempty(frames) || first(frames).line <= 0) && return ""
    return " at $(first(frames).file):$(first(frames).line)"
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

value_type(kc::KernelContext, x) = x isa RegionIR.Value ? RegionIR.type(kc.ir, x) : typeof(x)

# Cache constants by type as well as value. Julia considers `Int32(1)` and
# `Int(1)` equal, but MLIR needs separate `i32` and `index` constants.
function lookup!(kc::KernelContext, block::IR.Block, v)
    v isa RegionIR.Value && return kc.values[v]
    v isa Union{Integer, AbstractFloat, Bool} ||
        throw(KernelError("cannot materialize $(repr(v))::$(typeof(v)) as an MLIR value"))
    key = (typeof(v), v)
    haskey(kc.constants, key) && return kc.constants[key]
    op = arith.constant(; value = float_or_int_attr(kc.ctx, v), location = loc(kc.ctx))
    push!(block, op)
    result = IR.result(op, 1)
    kc.constants[key] = result
    return result
end

read_operand!(kc, block, o) = lookup!(kc, block, julia_operand(kc.ir, o))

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
    length(indices) == rank || throw(
        KernelError(
            "a $(rank)-dimensional tile takes $rank subscripts, got $(length(indices))"
        )
    )
    return IR.Value[memref_index!(kc, block, i) for i in Iterators.reverse(indices)]
end

function emit_call!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    ir = kc.ir
    c = RegionIR.callee(ir, op)
    c === nothing && throw(KernelError("a call whose function is not known when compiling"))
    fn = something(c)
    ops = Any[julia_operand(ir, o) for o in RegionIR.operands(ir, op, :args)]
    ssa = RegionIR.result(ir, op)
    T = RegionIR.type(ir, ssa)
    # Type expressions used by Mat and Vec are resolved during inference.
    fn === Core.apply_type && T <: Type && T !== Union{} && return nothing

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

    if isintrinsic(fn)
        value = emit_intrinsic!(kc, block, T, fn, ops)
        value === nothing || (kc.values[ssa] = value)
        return nothing
    end

    builder = get(CONVERT_OPS, fn, nothing)
    if builder !== nothing
        # Julia's conversion intrinsics are `f(T, x)`: the type comes first, so the
        # value is the second operand and the target is the inferred result type.
        source = lookup!(kc, block, ops[2])
        out = mlir_type(kc.ctx, T)
        # `index` is not a fixed-width integer, so a conversion to or from Julia's
        # `Int` is an index cast rather than an extension or truncation.
        index = IR.IndexType(; context = kc.ctx)
        if (out == index || IR.type(source) == index) &&
                fn in (Base.sext_int, Base.zext_int, Base.trunc_int)
            builder = fn === Base.zext_int ? arith.index_castui : arith.index_cast
        end
        mop = builder(source; out, location = loc(kc.ctx))
        kc.values[ssa] = push_result!(block, mop)
        return nothing
    end

    if fn === Core.ifelse
        # A peeled loop selects its bounds with `ifelse`.
        c, x, y = (lookup!(kc, block, o) for o in ops)
        mop = arith.select(c, x, y; result = mlir_type(kc.ctx, T), location = loc(kc.ctx))
        kc.values[ssa] = push_result!(block, mop)
        return nothing
    end

    if fn === Base.not_int && T === Bool
        # The negated emptiness test Julia's `iterate` leaves around a loop.
        x = lookup!(kc, block, ops[1])
        mop = arith.xori(x, lookup!(kc, block, true); result = mlir_type(kc.ctx, Bool), location = loc(kc.ctx))
        kc.values[ssa] = push_result!(block, mop)
        return nothing
    end

    entry = get(ARITH_OPS, fn, nothing)
    entry === nothing && return emit_nested_call!(kc, block, ssa, fn, ops)
    builder, predicate = entry

    args = IR.Value[lookup!(kc, block, o) for o in ops]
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

# Inline calls left by the optimizer, such as a microkernel in a core program.
# The callee follows the same calling convention as the enclosing kernel.
function emit_nested_call!(kc::KernelContext, block::IR.Block, ssa, fn, ops)
    (fn isa Core.Builtin || fn isa Core.IntrinsicFunction) &&
        throw(KernelError("no lowering registered for $fn"))
    types = Any[value_type(kc, o) for o in ops]
    hasmethod(fn, Tuple{types...}) || throw(KernelError("no lowering registered for $fn"))
    # Optimized IR can lose the precise type of an unused result.
    # Let `compile_kernel!` check that the callee returns nothing.
    RegionIR.nuses(kc.ir, ssa) == 0 || throw(
        KernelError("no lowering registered for $fn (the kernel uses its result)")
    )
    values = IR.Value[
        lookup!(kc, block, o) for (o, T) in zip(ops, types) if !Base.issingletontype(T)
    ]
    compile_kernel!(kc.ctx, block, fn, Tuple{types...}, values)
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
    elseif !RegionIR.isterminator(k)
        # Even an operation with no results can have effects, such as an undefined-variable check.
        throw(KernelError("no lowering for $k"))
    end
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

# Emit the scf.yield closing a structured region, returning the yielded values.
function emit_yield!(kc::KernelContext, block::IR.Block, r::RegionIR.Region)
    ir = kc.ir
    term = RegionIR.terminator(ir, r)
    k = RegionIR.kind(ir, term)
    k == k"core.yield" || throw(
        KernelError(
            "no lowering for $k (a kernel that returns early or throws)", source_at(ir, term)
        )
    )
    values = IR.Value[
        read_operand!(kc, block, o) for o in RegionIR.operands(ir, term, :values)
    ]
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
    inits = IR.Value[read_operand!(kc, block, o) for o in RegionIR.operands(ir, op, :init)]

    r = RegionIR.region(ir, op, :body)
    body, inner = build_body!(kc, r)
    emit_yield!(inner, body, r)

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
    inits = IR.Value[read_operand!(kc, block, o) for o in RegionIR.operands(ir, op, :init)]
    before = RegionIR.region(ir, op, :before)
    after = RegionIR.region(ir, op, :after)
    test, test_kc = build_body!(kc, before)
    term = RegionIR.terminator(ir, before)
    cond = read_operand!(test_kc, test, RegionIR.operand(ir, term, :cond))
    payload = IR.Value[read_operand!(test_kc, test, o) for o in RegionIR.operands(ir, term, :payload)]
    push!(test, scf.condition(cond, payload; location = loc(kc.ctx)))
    body, body_kc = build_body!(kc, after)
    emit_yield!(body_kc, body, after)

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
    then_yields = emit_yield!(then_kc, then_block, then_r)
    else_block, else_kc = build_body!(kc, else_r)
    emit_yield!(else_kc, else_block, else_r)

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
# value can otherwise hide the unsupported loop that needs it.
function check_region_owners(ir::RegionIR.IR)
    RegionIR.walk(ir) do op
        k = RegionIR.kind(ir, op)
        RegionIR.ownsregions(k) || return
        k in (k"scf.for", k"scf.while", k"core.if") && return
        what = k == k"core.loop" ? " (could not lower this loop to scf.for or scf.while)" : ""
        throw(KernelError("no lowering for $k$what", source_at(ir, op)))
    end
    return nothing
end

"""
    compile_kernel!(ctx, block, f, argtypes, args)

Compile `f` for `argtypes` and emit its body directly into `block`. Supply one
MLIR value in `args` for each runtime parameter. Singleton arguments such as
FIFO handles and `Val`s are known at compile time.

Kernels communicate through their tiles and must return `nothing`. IRON also
applies these rules to Julia functions it inlines during lowering.

[`IRONInterpreter`](@ref) applies device semantics during inference. For
example, FP8 conversions remain single operations.
"""
function compile_kernel!(
        ctx::IR.Context, block::IR.Block, @nospecialize(f), @nospecialize(argtypes),
        args::Vector{IR.Value},
    )
    for m in methods(f, argtypes)
        isdefined(m, :generator) && error(
            "IRON: $f is a generated function and can only be compiled inlined into \
            its caller; add `Expr(:meta, :inline)` to the code it returns"
        )
    end
    results = RegionIR.code_structured(f, argtypes; profile = :single_exit, interp = IRONInterpreter())
    length(results) == 1 ||
        throw(KernelError("expected exactly one method of $f for $argtypes, found $(length(results))"))
    ir, rettype = only(results)
    rettype === Nothing ||
        throw(KernelError("kernel $f must return nothing, got $rettype"))

    # MLIR's `scf.for` is exclusive and signed. Its last increment must fit.
    RegionIR.exclusive_loops!(ir)
    # An empty range can leave the counter undefined. Prune unused results
    # before lowering, since `scf.yield` needs a value for every result.
    RegionIR.dce!(ir)

    check_region_owners(ir)

    kc = KernelContext(ctx, ir)
    # RegionIR includes `#self#` before the explicit parameters.
    params = RegionIR.arguments(ir, RegionIR.ROOT)
    bound = [i for (i, T) in enumerate(argtypes.parameters) if !Base.issingletontype(T)]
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
