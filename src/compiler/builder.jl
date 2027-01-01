# Building the code of a core as RegionIR: calls, and Julia functions inlined
# from their own structured code.

literal(x) = RegionIR.Literal(x)

# The parameter of a `Val`.
unval(::Val{X}) where {X} = X

# The type of the operand `x` of code that is being built.
code_type(ir::RegionIR.IR, x) = x isa RegionIR.Value ? RegionIR.type(ir, x) : Core.Typeof(x.value)

# A call of `f`, which the kernel compiler has a lowering for, that gives a `T`.
call!(b::RegionIR.Builder, f, @nospecialize(T), args...) =
    RegionIR.value!(b, k"julia.call", literal(f), args...; type = T)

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
    length(args) <= 12 || throw(KernelError("a call of `$f` in the code of a core takes $(length(args)) arguments; at most 12 are inlined"))
    code, T = structured_call(Tuple{Core.Typeof(f), types...})
    (isconcretetype(T) && T !== Union{}) || throw(
        KernelError("`$(latest_string(f))` of ($(join(map(latest_string, types), ", "))) in the code of a core returns a $(latest_string(T))")
    )
    return RegionIR.inline!(b, code, Any[literal(inlined_call), literal(f), args...])
end

# The structured code of `inlined_call` for each signature it was asked for,
# and the type it returns: the cores of a design apply the same functions
# many times.
const STRUCTURED = SessionCache{Any, Any}(; by_world = true)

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
