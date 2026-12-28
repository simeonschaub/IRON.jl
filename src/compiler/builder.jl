# Building the code of a core as RegionIR: calls, loads and stores, loops, and
# Julia functions inlined from their own structured code.

literal(x) = RegionIR.Literal(x)

# The parameter of a `Val`.
unval(::Val{X}) where {X} = X

# The type of the operand `x` of code that is being built.
code_type(ir::RegionIR.IR, x) = x isa RegionIR.Value ? RegionIR.type(ir, x) : Core.Typeof(x.value)

# A call of `f`, which the kernel compiler has a lowering for, that gives a `T`.
call!(b::RegionIR.Builder, f, @nospecialize(T), args...) =
    RegionIR.value!(b, k"julia.call", literal(f), args...; type = T)

load!(b::RegionIR.Builder, ::Type{V}, tile, indices...) where {V} = call!(b, vload, V, literal(V), tile, indices...)
store!(b::RegionIR.Builder, value, tile, indices...) = call!(b, vstore!, Nothing, value, tile, indices...)

# `f(arguments...)` with `f` inlined, as a function of a fixed number of
# arguments: the structured code of this is the code of `f` itself, whatever
# method of it is called, with a parameter for every argument.
for n in 0:12
    arguments = [Symbol(:a, i) for i in 1:n]
    @eval @inline inlined_call(f::F, $(arguments...)) where {F} = @inline f($(arguments...))
end

"""
    apply!(builder, f, args...) -> operand

The code of `f(args...)` where `builder` is: the structured code of `f` for the
types of `args`, copied there. An intrinsic is called. `f` and what it calls and
Julia does not inline have to be what a kernel can be made of.
"""
function apply!(b::RegionIR.Builder, @nospecialize(f), args...)
    ir = b.ir
    types = Any[code_type(ir, x) for x in args]
    isintrinsic(f) && return call!(b, f, Base.promote_op(f, types...), args...)
    length(args) <= 12 || throw(KernelError("a call of `$f` in a fused function takes $(length(args)) arguments; at most 12 are inlined"))
    code, T = structured_call(Tuple{Core.Typeof(f), types...})
    (isconcretetype(T) && T !== Union{}) || throw(
        KernelError("`$(latest_string(f))` of ($(join(map(latest_string, types), ", "))) in a fused function returns a $(latest_string(T))")
    )
    return RegionIR.inline!(b, code, Any[literal(inlined_call), literal(f), args...])
end

# The structured code of `inlined_call` for each signature it was asked for,
# and the type it returns: the cores of a design, and the vectors of a
# tile, apply the same functions many times.
const STRUCTURED = session_cache(Any, Any; by_world = true)

# The structured code of `inlined_call` for `signature`, as a kernel is compiled,
# and the type it returns. The code is shared: it is copied from, never changed.
function structured_call(@nospecialize(signature))
    return get!(STRUCTURED, signature) do
        code, T = only(RegionIR.code_structured(inlined_call, signature; profile = :single_exit, interp = IRONInterpreter()))
        RegionIR.exclusive_loops!(code)
        RegionIR.dce!(code)
        check_region_owners(code)
        (code, T)
    end
end

"""
    loop!(body, builder, range, carried...) -> results

A loop over the `StepRange` or `UnitRange` of `Int` `range`: `body(inner, i,
carried...)` builds an iteration with the builder `inner`, the index `i` and what
the iteration before it left of `carried`, and returns what it leaves of them.
"""
function loop!(body, b::RegionIR.Builder, range::AbstractRange{Int}, carried...)
    ir = b.ir
    types = Any[code_type(ir, x) for x in carried]
    op = RegionIR.build!(
        b, k"scf.for", literal(first(range)), literal(last(range) + 1), literal(step(range)), carried...;
        types = Tuple(types), attributes = (; inclusive = false), regions = 1,
        region_args = ((Int, types...),),
    ) do op
        inner = only(RegionIR.region_builders(b, op))
        left = body(inner, RegionIR.arguments(ir, RegionIR.region(ir, op, :body))...)
        RegionIR.yield!(inner, (left === nothing ? () : left)...)
    end
    return RegionIR.results(ir, op)
end

# Emit into `block` the code that `build(builder, parameters...)` builds, with
# the operands `given` of the kernel being compiled as its parameters. If `build`
# returns a value of that code, this returns the MLIR value of it.
function emit_code!(build, kc::KernelContext, block::IR.Block, given)
    ir = RegionIR.IR(RegionIR.JuliaInfo, Any[Nothing; Any[value_type(kc, x) for x in given]])
    b = RegionIR.Builder(ir)
    parameters = RegionIR.arguments(ir, RegionIR.ROOT)[2:end]
    result = build(b, parameters...)
    RegionIR.return!(b, literal(nothing))
    inner = KernelContext(kc.ctx, ir, kc.fifos)
    for (parameter, x) in zip(parameters, given)
        inner.values[parameter] = lookup!(kc, block, x)
    end
    emit_block!(inner, block, RegionIR.ROOT)
    return result isa RegionIR.Value ? inner.values[result] : nothing
end
