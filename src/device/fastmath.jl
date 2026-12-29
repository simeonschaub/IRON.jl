# What `@fastmath` writes, on a core. Of vectors Julia's own methods make every fast name the
# ordinary function, but for the three functions here.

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

A softmax or a `sigmoid` made of them has no more bits than they do. `@fastmath` changes no
other function of a vector, and none of a number.
"""
Base.FastMath.tanh_fast(x::ShortLanes) = by_halves(v -> unit_tanh(widened(v)), x)
Base.FastMath.exp2_fast(x::ShortLanes) = by_halves(v -> unit_exp2(widened(v)), x)
Base.FastMath.exp_fast(x::ShortLanes) = by_halves(x) do v
    none = zero(Vec{16, Float32})
    return unit_exp2(bf16_muladd(v, bf16_constant(none, LOG2_E[1]), none))
end

# Of single numbers the fast names are the ordinary functions: a core computes these in software
# or as lanes, and saves nothing by what `@fastmath` allows.
for (f, fast) in Base.FastMath.fast_op
    isdefined(Base, f) || continue
    @eval Base.Experimental.@overlay IRONMethodTable Base.FastMath.$fast(x::T, more::Number...) where {T <: Union{Float16, Float32, Float64}} =
        Base.$f(x, more...)
end
Base.Experimental.@overlay IRONMethodTable Base.FastMath.pow_fast(x::Union{Float16, Float32, Float64}, p::Val) =
    Base.literal_pow(^, x, p)
