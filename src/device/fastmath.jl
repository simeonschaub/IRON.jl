# The functions that `@fastmath` calls in a kernel. Julia's own methods make every fast name of a
# vector the ordinary function, except the three here and `tanh` of `Float32` lanes. That one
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
- `exp2` is within 6.2% of its value for `x` up to 126 in magnitude.
- `exp` is within 8.6% of its value up to 10 in magnitude, and within 36% up to 87. The error
  grows with the magnitude, as the instruction keeps eight bits of `x * log2(e)`.

Next to zero `exp` and `exp2` give one or the `BFloat16` below it, and `tanh` gives `x`. From 128 on
`exp2` is infinite, and from -126 down it is some number below `floatmin(Float32)`, or zero. `exp` is
infinite from 89 on, and below -87 it is such a number, or zero. `tanh` is never above one in
magnitude. Infinities give the limits, and a NaN gives a NaN.

A softmax or a `sigmoid` made of them has no more bits than they do. Of vectors `@fastmath`
changes one more function,
[`tanh` of `Float32` lanes](@ref Base.FastMath.tanh_fast(::Vec{N, Float32}) where {N}), and of
numbers the `tanh` of a `Float32`, which is computed as one of those lanes.
"""
Base.FastMath.tanh_fast(x::ShortLanes) = by_halves(v -> unit_tanh(widened(v)), x)
Base.FastMath.exp2_fast(x::ShortLanes) = by_halves(v -> unit_exp2(widened(v)), x)
Base.FastMath.exp_fast(x::ShortLanes) = by_halves(x) do v
    return unit_exp2(muladd(v, Vec{16, BFloat16}(LOG2_E[1]), zero(Vec{16, Float32})))
end

# The fast names of a single number are the ordinary functions, except the `tanh` of a `Float32`: a
# core computes these in software or as lanes, and saves nothing by what `@fastmath` allows.
for (f, fast) in Base.FastMath.fast_op
    @eval Base.Experimental.@overlay IRONMethodTable Base.FastMath.$fast(x::Union{Float16, Float32, Float64}, more::Number...) = Base.$f(x, more...)
end
Base.Experimental.@overlay IRONMethodTable Base.FastMath.pow_fast(x::Union{Float16, Float32, Float64}, p::Val) =
    Base.literal_pow(^, x, p)
