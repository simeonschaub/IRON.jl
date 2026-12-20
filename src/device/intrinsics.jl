# Device intrinsics: the operations a kernel can name that have no Julia
# implementation, only a lowering to MLIR.

"""
    @intrinsic f(args...)::R [where {...}]

Declare `f` as a device intrinsic with the given signature and return type.

The declaration is all inference needs: it defines a method that is never inlined,
whose result type is `R` and whose call cannot be proven free of effects, so the
call reaches the kernel compiler intact, in order, and exactly once. The lowering
is a separate method of `emit_intrinsic!` for `typeof(f)`.

An intrinsic is only meaningful inside a kernel: it has no implementation that
ordinary Julia code could run.
"""
macro intrinsic(ex)
    # Outside a `function` definition, `f(x)::R where {T}` parses as
    # `f(x)::(R where {T})`, so the type parameters are taken off the return type.
    (Meta.isexpr(ex, :(::), 2) && Meta.isexpr(ex.args[1], :call)) ||
        error("@intrinsic expects `f(args...)::ReturnType [where {...}]`, got `$ex`")
    call, R = ex.args
    wheres = Any[]
    while Meta.isexpr(R, :where)
        prepend!(wheres, R.args[2:end])
        R = R.args[1]
    end
    name = call.args[1]
    head = isempty(wheres) ? call : Expr(:where, call, wheres...)
    # `compilerbarrier` hides the value from inference, so the typeassert is what
    # gives the call its type, and since it may throw the call is never removed.
    body = Expr(:block, __source__, :(return Base.compilerbarrier(:type, nothing)::$R))
    def = Expr(:macrocall, Symbol("@noinline"), __source__, Expr(:function, head, body))
    return esc(
        quote
            Base.@__doc__ $def
            # An intrinsic may be declared with several methods.
            if !$(@__MODULE__).isintrinsic($name)
                $(@__MODULE__).isintrinsic(::typeof($name)) = true
            end
        end
    )
end

"""
    isintrinsic(f) -> Bool

Whether `f` was declared with [`@intrinsic`](@ref).
"""
isintrinsic(@nospecialize(f)) = false

"""
    kernel_problem(message)

What a function of the code of a core calls where it cannot be compiled for
the arguments it is given, in place of throwing: the error that the kernel
cannot be compiled then says `message`, a literal string.
"""
@intrinsic kernel_problem(message::String)::Union{}

"""
    convert_float(x, T) -> T

Convert `x` to floating-point type `T` in one hardware operation, lowering to
`arith.extf` or `arith.truncf`.

The microfloat conversion overlays route to it as well, in place of the software
conversions their packages provide; its lowering rejects those, since a microfloat
only converts as a vector (see [`vconvert`](@ref)).
"""
@intrinsic convert_float(x, ::Type{T})::T where {T}

"""
    STANDARD_FLOATS

The float types Julia and LLVM handle natively, and so the ones a microfloat's
scalar conversions are overlaid for.
"""
const STANDARD_FLOATS = (Float16, Core.BFloat16, Float32, Float64)

# An extension adding a microfloat type routes both directions of scalar conversion
# against STANDARD_FLOATS to `convert_float`, replacing the software conversions its
# package defines. The `@eval` loop has to sit in the extension's own module: a
# helper here would evaluate into IRON, which is closed during the extension's
# precompilation. See ext/ for the pattern.
#
# Microfloat arithmetic itself is left alone: the hardware computes in bf16 or f32
# and treats a microfloat as a storage format, so a kernel converts on load and
# accumulates in a wider type.
