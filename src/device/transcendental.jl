# Logarithms and `expm1` of the lanes of a `Vec`, and of single numbers in a
# kernel.
#
# The vector unit has no instruction for any of them that is accurate: its `exp2`
# and `tanh` give two significant digits. They are made here the way `exp` is in
# `vec.jl`: the argument is reduced with the bits of the floats, and a polynomial
# is evaluated with products of `BFloat16` limbs. The coefficients are minimax
# fits made for this file with the Remez algorithm; the scripts are named at each
# set.
#
# Two things about the unit's arithmetic shape the code. Its adder rounds the
# operand with the smaller exponent to the last place of the other before it
# adds, so a difference of two close numbers is exact only where that drops no
# bits: the reductions subtract in an order that keeps it so. And a step of
# Horner's rule costs seven instructions with both factors in two limbs but two
# with one limb each and thirteen with three, so the leading coefficient of a
# polynomial, whose share of the result is small, is multiplied in one limb, and
# the last steps, which make most of the result, in three where that pays.

# The bits of the `BFloat16` nearest to `x`, halves to even.
function bf16_bits(x::Float32)
    u = reinterpret(UInt32, x)
    return ((u + 0x00007fff + ((u >> 16) & 0x00000001)) >> 16) % UInt16
end

# `n` `BFloat16` limbs, as bits, that add up to `x` within the last place of the
# smallest.
function constant_limbs(x::BigFloat, n::Int)
    limbs = UInt16[]
    for _ in 1:n
        limb = bf16_bits(Float32(x))
        push!(limbs, limb)
        x -= reinterpret(Float32, UInt32(limb) << 16)
    end
    return Tuple(limbs)
end

# The limbs of a constant as vectors, for `limbs_muladd` and its like.
@inline vector_limbs(x::Vec{N, Float32}, limbs::NTuple{K, UInt16}) where {N, K} =
    map(limb -> bf16_constant(x, limb), limbs)

# `x * c` for the three limbs of each, less accurate than `limbs_muladd` by the
# two smallest products.
@inline function short_product(x::NTuple{3}, c::NTuple{3}, acc::Vec{N, Float32}) where {N}
    acc = bf16_muladd(x[1], c[3], acc)
    acc = bf16_muladd(x[3], c[1], acc)
    acc = bf16_muladd(x[2], c[2], acc)
    acc = bf16_muladd(x[1], c[2], acc)
    acc = bf16_muladd(x[2], c[1], acc)
    return bf16_muladd(x[1], c[1], acc)
end

# `p * f + c` with both factors in three limbs: within a relative 2^-22 of the
# product, where two limbs (`exp_step`) leave up to 2^-15, at thirteen
# instructions for seven.
@inline long_step(p::Vec{N, Float32}, f::NTuple{3}, c::Vec{N, Float32}) where {N} =
    short_product(bf16_limbs3(p), f, c)

# The first step of Horner's rule, `top * f + c`: the highest coefficient is a
# `BFloat16`, with the bits `top`, and is multiplied with two limbs of `f`.
@inline function top_step(f::NTuple{3}, top::UInt16, c::Vec{N, Float32}) where {N}
    t = bf16_constant(c, top)
    return bf16_muladd(f[1], t, bf16_muladd(f[2], t, c))
end

# Horner's rule from `p` on, in the three limbs `f` of the variable, for the
# coefficients `c` from the highest down, which are added to zeros to make them
# vectors. The last `Long` steps, whose products are the largest part of the
# result, have both factors in three limbs, and the others in two.
@inline horner(p, f::NTuple{3}, none, c::Tuple{}, ::Val) = p
@inline function horner(p, f::NTuple{3}, none, c::Tuple, long::Val{Long}) where {Long}
    length(c) <= Long && return horner(long_step(p, f, none + c[1]), f, none, Base.tail(c), long)
    return horner(exp_step(p, f[1], f[2], none + c[1]), f, none, Base.tail(c), long)
end

# --- single numbers ----------------------------------------------------------------------

# Base computes these functions of a `Float32` in `Float64`, with tables and with
# branches that throw, none of which a core has. In a kernel a single number is
# computed as a lane is: it fills a vector, and the result is taken from that.
# A `BFloat16` is computed as a `Float32` and rounded.
@inline function lane_value(v::Vec{N, Float32}) where {N}
    # All lanes are equal, so the largest of their bits is the bits of each.
    return reinterpret(Float32, vreduce_max(vreinterpret(Vec{N, Int32}, v)))
end
@inline as_lane(f::F, x::Float32) where {F} = lane_value(f(Vec{16, Float32}(x)))
@inline as_lane(f::F, x::Core.BFloat16) where {F} = convert(Core.BFloat16, as_lane(f, convert(Float32, x)))

# --- logarithms ----------------------------------------------------------------------

# log(1 + r) = r + r^2 u(r) for r in [sqrt(1/2) - 1, sqrt(2) - 1], within a
# relative 1.4e-6: u from its highest coefficient, a `BFloat16`, down.
# (`coeffs/log.jl` in the logs of this work: Remez, degree 5, weight r^2 / log(1 + r).)
const LOG_TOP = 0x3df5
const LOG_POLY = (-0.18594834f0, 0.20448537f0, -0.24918447f0, 0.33319208f0, -0.5000086f0)

# What is added to the bits of a float so that its exponent field is that of
# `x / m` for a mantissa `m` in [sqrt(1/2), sqrt(2)).
const LOG_ROUND = (0x3f800000 - 0x3f3504f3) % Int32
const EXPONENT_FIELD = 0x7f800000 % Int32

const LN2 = constant_limbs(log(big(2)), 3)
const LOG2_E = constant_limbs(1 / log(big(2)), 3)
const LOG10_E = constant_limbs(1 / log(big(10)), 3)
const LOG10_2 = constant_limbs(log(big(2)) / log(big(10)), 3)

# `x` as `2^e * (1 + r)` with `1 + r` in [sqrt(1/2), sqrt(2)): `e` as a float,
# `r`, and the bits of `x`. Both are exact.
@inline function log_split(x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    bits = vreinterpret(I, x)
    field = (bits + LOG_ROUND) & EXPONENT_FIELD
    # The exponent field as a number: a shift to the left puts it into the
    # highest byte of its lane and the window, which moves all bytes down by
    # three, into the lowest, where it is the last places of a float from 2^23 on.
    # The unit shifts lanes to the right only through an accumulator, with a
    # rounding that it then applies to everything in the core.
    bytes = vreinterpret(Vec{4N, Int8}, field << 1)
    lowest = vreinterpret(I, vwindow(bytes, bytes, 3))
    e = vreinterpret(Vec{N, Float32}, lowest + reinterpret(Int32, INTEGRAL)) - (INTEGRAL + 127.0f0)
    m = vreinterpret(Vec{N, Float32}, bits - field + reinterpret(Int32, 1.0f0))
    # `m - 1` in two steps: the adder would round an `m` below one to the last
    # place of one.
    return e, (m - 0.5f0) - 0.5f0, bits
end

# log(1 + r) for the `r` of `log_split`.
@inline function log_reduced(r::Vec{N, Float32}) where {N}
    none = zero(r)
    limbs = bf16_limbs3(r)
    u = top_step(limbs, LOG_TOP, none + LOG_POLY[1])
    u = horner(u, limbs, none, Base.tail(LOG_POLY), Val(0))
    return long_step(long_step(u, limbs, none), limbs, r)
end

# `value`, or what a logarithm is of a float with the bits `bits` that is not a
# positive number.
@inline function log_special(bits::Vec{N, Int32}, value::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    result = vselect(vlt(I(reinterpret(Int32, floatmax(Float32))), bits), bits, vreinterpret(I, value))
    result = vselect(vlt(bits, zero(I)), I(reinterpret(Int32, NaN32)), result)
    result = vselect(veq(bits & EXPONENT_FIELD, zero(I)), I(reinterpret(Int32, -Inf32)), result)
    return vreinterpret(Vec{N, Float32}, result)
end

# `e * step + l * scale` in limbs; without a `scale` it is one, and so for `step`.
@inline function log_scaled(e::Vec{N, Float32}, l::Vec{N, Float32}, scale, step) where {N}
    scale === nothing || (l = limbs_muladd(bf16_limbs3(l), vector_limbs(l, scale), zero(l)))
    step === nothing && return l + e
    k, limbs = Vec{N, Core.BFloat16}(e), vector_limbs(l, step)
    return bf16_muladd(k, limbs[1], bf16_muladd(k, limbs[2], bf16_muladd(k, limbs[3], l)))
end

# Measured bound on the relative error of the logarithms of `Float32` lanes,
# `log1p` among them.
const LOG_ERROR = 3.0e-6

"""
    log(x::Vec{N,Float32}),  log2(x),  log10(x)

The natural logarithm of each lane and those to the bases 2 and 10, within a
relative $(LOG_ERROR) of their value, also next to one, where they are small.

A zero of either sign gives negative infinity, and so does a subnormal number,
which the vector unit takes as zero. A negative number gives a NaN, with no
error raised, and infinity and a NaN give themselves.

`x` is `2^e * (1 + r)` with `1 + r` between `sqrt(1/2)` and `sqrt(2)`, both taken
from its bits, and the logarithm `e * log(2)` and a polynomial in `r`, with every
product made of `BFloat16` limbs as in
[`exp`](@ref Base.exp(::Vec{N, Float32}) where {N}).
"""
@inline Base.log(x::Vec{N, Float32}) where {N} = lanes_log(x, nothing, LN2)
@inline Base.log2(x::Vec{N, Float32}) where {N} = lanes_log(x, LOG2_E, nothing)
@inline Base.log10(x::Vec{N, Float32}) where {N} = lanes_log(x, LOG10_E, LOG10_2)

@inline function lanes_log(x::Vec{N, Float32}, scale, step) where {N}
    e, r, bits = log_split(x)
    return log_special(bits, log_scaled(e, log_reduced(r), scale, step))
end

"""
    log1p(x::Vec{N,Float32})

`log(1 + x)` of each lane, within a relative $(LOG_ERROR) of its value for a small
`x` too, which `log(1 + x)` loses to the rounding of the sum. `x = -1` gives
negative infinity and a smaller `x` a NaN; infinity and a NaN give themselves.
An `x` below 1e-30 in magnitude may lose its last places, or all of them where
it is subnormal, as in every product of the vector unit.

It is the logarithm of the sum `u`, corrected by what the sum left of `x`,
`x - (u - 1)`, times `2 - u`, which is `1 / u` closely enough where the
correction counts.
"""
@inline function Base.log1p(x::Vec{N, Float32}) where {N}
    # In two steps each, so that the sum is exact below -1/2 and the difference
    # everywhere (see `log_split`).
    u = (x + 0.5f0) + 0.5f0
    left = x - ((u - 0.5f0) - 0.5f0)
    e, r, bits = log_split(u)
    l = log_scaled(e, log_reduced(r), nothing, LN2)
    inverse = max(Vec{N, Core.BFloat16}(2.0f0 - u), zero(Vec{N, Core.BFloat16}))
    high, middle, low = bf16_limbs3(left)
    l = bf16_muladd(high, inverse, bf16_muladd(middle, inverse, bf16_muladd(low, inverse, l)))
    return log_special(bits, l)
end

# --- expm1 ---------------------------------------------------------------------------

# 2^f - 1 = f q(f) for |f| <= 1/2, within a relative 2.5e-8 with the
# coefficients as they are rounded here: q from its highest coefficient, a
# `BFloat16`, down.
# (`coeffs/expm1.jl`: Remez, degree 5, weight f / (2^f - 1).)
const EXPM1_TOP = 0x3922
const EXPM1_POLY = (0.0013392236f0, 0.009618125f0, 0.055503547f0, 0.2402265f0, 0.6931472f0)

# Measured bound on the relative error of `expm1` of `Float32` lanes.
const EXPM1_ERROR = 6.0e-6

"""
    expm1(x::Vec{N,Float32})

`exp(x) - 1` of each lane, within a relative $(EXPM1_ERROR) of its value for a
small `x` too, where the difference would cancel. `x` above $(EXP_RANGE[2]) is taken as
that limit, so the result is finite, and negative infinity gives -1; a NaN gives
an unspecified number.

It is `2^k * (2^f - 1) + (2^k - 1)` with the `k` and `f` of
[`exp`](@ref Base.exp(::Vec{N, Float32}) where {N}) and a polynomial for
`2^f - 1`, which has no constant to cancel.
"""
@inline Base.expm1(x::Vec{N, Float32}) where {N} = limited_expm1(min(max(x, EXP_RANGE[1]), EXP_RANGE[2]))

# `expm1(x)` for `x` between the limits of `EXP_RANGE`, which the caller has
# seen to: any other `x`, a NaN among them, gives an unspecified number.
@inline function limited_expm1(x::Vec{N, Float32}) where {N}
    none = zero(x)
    # x * log2(e) with both in three limbs, as `exp` makes it. The limbs of the
    # constant are those of `LOG2_E`, whose last is one place above the one that
    # `exp` has.
    high, middle, low = bf16_limbs3(x)
    e1, e2, e3 = vector_limbs(x, LOG2_E)
    y = bf16_muladd(high, e3, none)
    y = bf16_muladd(low, e1, y)
    y = bf16_muladd(middle, e2, y)
    y = bf16_muladd(high, e2, y)
    y = bf16_muladd(middle, e1, y)
    y = bf16_muladd(high, e1, y)
    rounded = y + 12582912.0f0
    k = Vec{N, Core.BFloat16}(rounded - 12582912.0f0)
    # The last product, which is the result where `k` is zero, with both factors
    # in three limbs: two leave up to 2^-16 of a factor out.
    f = bf16_limbs3(y - Vec{N, Float32}(k))
    q = top_step(f, EXPM1_TOP, none + EXPM1_POLY[1])
    q = horner(q, f, none, Base.tail(EXPM1_POLY), Val(0))
    t = bf16_limbs3(limbs_muladd(bf16_limbs3(q), f, none))
    # 2^k, whose exponent is the last places of `rounded`.
    I = Vec{N, Int32}
    power = vreinterpret(Vec{N, Float32}, (vreinterpret(I, rounded) << 23) + reinterpret(Int32, 1.0f0))
    scale = Vec{N, Core.BFloat16}(power)
    return bf16_muladd(scale, t[1], bf16_muladd(scale, t[2], bf16_muladd(scale, t[3], power - 1.0f0)))
end

for f in (:log, :log2, :log10, :log1p, :expm1)
    @eval @inline Base.$f(x::Vec{N, Core.BFloat16}) where {N} = as_float32($f, x)
end

for f in (:exp, :exp2, :tanh, :sqrt, :log, :log2, :log10, :log1p, :expm1), T in (Float32, Core.BFloat16)
    @eval Base.Experimental.@overlay IRONMethodTable @inline Base.$f(x::$T) = as_lane($f, x)
end
