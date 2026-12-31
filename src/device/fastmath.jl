# What `@fastmath` writes, on a core. Of vectors Julia's own methods make every fast name the
# ordinary function, but for the three functions here and `tanh` of `Float32` lanes, which
# only loses accuracy next to zero.

# The vector unit's approximations of a hyperbolic tangent and of a power of two.
@intrinsic unit_tanh(x::Vec{16, Float32})::Vec{16, BFloat16}
@intrinsic unit_exp2(x::Vec{16, Float32})::Vec{16, BFloat16}

"""
    @fastmath tanh(x::Vec{N,BFloat16})
    @fastmath exp(x::Vec{N,BFloat16})
    @fastmath exp2(x::Vec{N,BFloat16})

The approximations that the vector unit has instructions for, which are many times as fast as
the functions without `@fastmath` and right to about four bits, for 16 or 32 lanes:

- `tanh` is within 8.2% of its value, for a small `x` too, and within 1.8% beyond one.
- `exp2` is within 6.2% of its value.
- `exp` is within 8.6% of its value up to 10 in magnitude, and within 36% up to 87.

A softmax or a `sigmoid` made of them has no more bits than they do. Of vectors `@fastmath`
changes one more function,
[`tanh` of `Float32` lanes](@ref Base.FastMath.tanh_fast(::Vec{N, Float32}) where {N}), and of
numbers the `tanh`, `+`, `-`, `*`, `/`, `inv`, `x^2` and `x^3` of `Float32`, which are computed as lanes: faster
than the calls of library routines without it, but not always the nearest `Float32`. The
functions of NNlib are the same with and without `@fastmath`.
"""
Base.FastMath.tanh_fast(x::ShortLanes) = by_halves(v -> unit_tanh(widened(v)), x)
Base.FastMath.exp2_fast(x::ShortLanes) = by_halves(v -> unit_exp2(widened(v)), x)
Base.FastMath.exp_fast(x::ShortLanes) = by_halves(x) do v
    return unit_exp2(muladd(v, Vec{16, BFloat16}(LOG2_E[1]), zero(Vec{16, Float32})))
end

# Of single numbers the fast names are the ordinary functions: what a core computes in software or as
# lanes already has nothing to save by what `@fastmath` allows.
for (f, fast) in Base.FastMath.fast_op
    isdefined(Base, f) || continue
    @eval Base.Experimental.@overlay IRONMethodTable Base.FastMath.$fast(x::T, more::Number...) where {T <: Union{Float16, Float32, Float64}} =
        Base.$f(x, more...)
end
Base.Experimental.@overlay IRONMethodTable Base.FastMath.pow_fast(x::Union{Float16, Float32, Float64}, p::Val) =
    Base.literal_pow(^, x, p)
# But the arithmetic of `Float32` is that of lanes, which are not always the nearest `Float32`: its
# ordinary functions are calls of library routines. The operands that follow may be integers, as in
# `x / 3`, which the methods above would take otherwise.
for (fast, f) in ((:add_fast, :+), (:sub_fast, :-), (:mul_fast, :*), (:div_fast, :/))
    @eval Base.Experimental.@overlay IRONMethodTable Base.FastMath.$fast(x::Float32, y::Union{Float32, Integer}) = as_lane($f, x, Float32(y))
end
for fast in (:add_fast, :mul_fast)
    @eval Base.Experimental.@overlay IRONMethodTable Base.FastMath.$fast(x::Float32, y::Union{Float32, Integer}, z::Union{Float32, Integer}, more::Union{Float32, Integer}...) =
        Base.FastMath.$fast(Base.FastMath.$fast(x, y), z, more...)
end
Base.Experimental.@overlay IRONMethodTable Base.FastMath.inv_fast(x::Float32) = as_lane(inv, x)
Base.Experimental.@overlay IRONMethodTable Base.FastMath.pow_fast(x::Float32, p::Union{Val{2}, Val{3}}) = as_lane(v -> Base.literal_pow(^, v, p), x)
