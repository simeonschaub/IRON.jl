# The functions that `@fastmath` calls in a kernel. Julia's own methods make every fast name of a
# vector the ordinary function, except the three here and `tanh` of `Float32` lanes. That one
# only loses accuracy next to zero.

# The vector unit's approximations of a hyperbolic tangent and of a power of two.
@intrinsic unit_tanh(x::Vec{16, Float32})::Vec{16, BFloat16}
@intrinsic unit_exp2(x::Vec{16, Float32})::Vec{16, BFloat16}

"""
    @fastmath tanh(x::Vec{N,BFloat16})

The approximation that the vector unit has an instruction for, which is many times as fast as
`tanh` without `@fastmath`, for 16 or 32 lanes. It is right to about four bits: within 8.2% of the
value, for a small `x` too, and within 1.8% beyond one.

Next to zero it gives `x`, and it is never above one in magnitude. Infinities give the limits, and a
NaN gives a NaN.

Of `Float32` lanes `@fastmath` changes only the `tanh` as well
([`tanh_fast`](@ref Base.FastMath.tanh_fast(::Vec{N, Float32}) where {N})), and of numbers that of a
`Float32`, which is computed as one of those lanes.
"""
Base.FastMath.tanh_fast(x::ShortLanes) = by_halves(v -> unit_tanh(widened(v)), x)

"""
    @fastmath exp2(x::Vec{N,BFloat16})

The approximation that the vector unit has an instruction for, which is many times as fast as
`exp2` without `@fastmath`, for 16 or 32 lanes. It is right to about four bits: within 6.2% of the
value for `x` up to 126 in magnitude.

Next to zero it gives one or the `BFloat16` below it. From 128 on it is infinite, and from -126 down
it is some number below `floatmin(Float32)`, or zero. Infinities give the limits, and a NaN gives a
NaN.
"""
Base.FastMath.exp2_fast(x::ShortLanes) = by_halves(v -> unit_exp2(widened(v)), x)

"""
    @fastmath exp(x::Vec{N,BFloat16})

The vector unit's approximation of `2^(x * log2(e))`, which is many times as fast as `exp` without
`@fastmath`, for 16 or 32 lanes. It is within 8.6% of the value for `x` up to 10 in magnitude, and
within 36% up to 87. The error grows with the magnitude, as the instruction keeps eight bits of
`x * log2(e)`. A softmax or a `sigmoid` made of it has no more bits than it does.

Next to zero it gives one or the `BFloat16` below it. From 89 on it is infinite, and below -87 it is
some number below `floatmin(Float32)`, or zero. Infinities give the limits, and a NaN gives a NaN.
"""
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
