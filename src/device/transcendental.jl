# Logarithms, exponentials and trigonometric functions of the lanes of a `Vec`,
# and of single numbers in a kernel.
#
# The vector unit has no instruction for any of them that is accurate: its `exp2`
# and `tanh` give two significant digits. They are made here the way `exp` is in
# `vec.jl`: the argument is reduced with the bits of the floats, and a polynomial
# is evaluated with products of `BFloat16` limbs. The coefficients are minimax
# fits made for this file with the Remez algorithm; the script is named at each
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
# (`dev/transcendental_coefficients.jl`: Remez, degree 5, weight r^2 / log(1 + r).)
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
# (`dev/transcendental_coefficients.jl`: Remez, degree 5, weight f / (2^f - 1).)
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

# The largest magnitude that `tanh` takes an exponential of twice of: beyond it
# the result is one.
const TANH_LIMIT = 20.0f0

# Measured bound on the relative error of `tanh` of `Float32` lanes, and so on
# its absolute error, and on the absolute error of `fast_tanh`.
const TANH_ERROR = 1.0e-5
const FAST_TANH_ERROR = 5.0e-6

"""
    tanh(x::Vec{N,Float32})

The hyperbolic tangent of each lane, as `t / (t + 2)` with `t = expm1(2x)` of the
magnitude: within a relative $(TANH_ERROR) of its value, for a small `x` too, and
never above one in magnitude. A NaN gives 1 or -1, by its sign bit.

With NNlib loaded, `NNlib.tanh_fast` of a vector is `1 - 2 / (exp(2x) + 1)` of
the magnitude instead, and so are the activations that NNlib makes of it. That
is faster and within $(FAST_TANH_ERROR) of the value, with no relative accuracy for a
small `x`.
"""
@inline function Base.tanh(x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    a = limited_magnitude(x, TANH_LIMIT)
    t = limited_expm1(a + a)
    # The quotient is above one by its error for some `x`: positive floats are
    # ordered as their bits are.
    quotient = min(vreinterpret(I, t * inv(t + 2.0f0)), I(reinterpret(Int32, 1.0f0)))
    return with_sign(vreinterpret(Vec{N, Float32}, quotient), x)
end

# `1 - 2 / (exp(2a) + 1)` of the magnitude `a` of `x`, with its sign: the
# hyperbolic tangent within `FAST_TANH_ERROR` of its value, for one exponential
# and one reciprocal. Next to zero the difference is all error. The magnitude is
# within the range of `exp`, a NaN's too.
@inline function fast_tanh(x::Vec{N, Float32}) where {N}
    a = limited_magnitude(x, TANH_LIMIT)
    half = inv(limited_exp(a + a) + 1.0f0)
    return with_sign(1.0f0 - (half + half), x)
end
@inline fast_tanh(x::Vec{N, Core.BFloat16}) where {N} = tanh(x)

# Below this magnitude a `BFloat16` is its own hyperbolic tangent, to less than
# half of its last place.
const TANH_SAME = 0.0625f0

# `BFloat16` lanes need no more than `fast_tanh`, which is within 5e-6 of the
# value: that is far less than their last place for all `x` but the small ones,
# which are the result themselves.
@inline function Base.tanh(x::Vec{16, Core.BFloat16})
    none = zero(Vec{16, Float32})
    far = Vec{16, Core.BFloat16}(fast_tanh(Vec{16, Float32}(x)))
    below, above = x < bf16_constant(none, bf16_bits(TANH_SAME)), bf16_constant(none, bf16_bits(-TANH_SAME)) < x
    return vselect(below, vselect(above, x, far), far)
end

for f in (:log, :log2, :log10, :log1p, :expm1)
    @eval @inline Base.$f(x::Vec{N, Core.BFloat16}) where {N} = as_float32($f, x)
end

for f in (:exp, :exp2, :tanh, :sqrt, :log, :log2, :log10, :log1p, :expm1), T in (Float32, Core.BFloat16)
    @eval Base.Experimental.@overlay IRONMethodTable @inline Base.$f(x::$T) = as_lane($f, x)
end

# --- sines and cosines ---------------------------------------------------------------------

# sin(f) = f + f z s(z) with z = f^2, for |f| <= pi/2 and a little more, within
# a relative 1.9e-8 with the coefficients as they are rounded here: s from its
# highest coefficient, a `BFloat16`, down.
# (`dev/transcendental_coefficients.jl`: Remez, degree 3, weight f z / sin(f).)
const SIN_TOP = 0x362e
const SIN_POLY = (-0.00019803428f0, 0.008332975f0, -0.16666655f0)

# The limbs of pi, of pi / 2 and of their reciprocals. Those that are subtracted
# are negative, for the multiply-accumulate, which adds.
negated(limbs) = map(limb -> xor(limb, 0x8000), limbs)
const MINUS_PI = negated(constant_limbs(big(pi), 5))
const MINUS_HALF_PI = map(limb -> reinterpret(Float32, UInt32(limb) << 16), negated(constant_limbs(big(pi) / 2, 4)))
const PI_LIMBS = constant_limbs(big(pi), 3)
const INVERSE_PI = constant_limbs(1 / big(pi), 3)

# The largest magnitude that has a sine: a larger one has more than 2^16 half
# periods, which the reduction counts in two `BFloat16` limbs.
const TRIG_RANGE = 200000.0f0

# The bits that are kept of a `Float32` for its first `BFloat16` limb.
const LIMB_BITS = 0xffff0000 % Int32

# The three `BFloat16` limbs of `x` that add up to it with nothing left: each is
# cut off, not rounded, so that it has the exponent of what it is taken from,
# which the adder then subtracts it from exactly. They are `Float32` lanes.
@inline function exact_limbs3(x::Vec{N, Float32}) where {N}
    I, F = Vec{N, Int32}, Vec{N, Float32}
    high = vreinterpret(F, vreinterpret(I, x) & LIMB_BITS)
    rest = x - high
    middle = vreinterpret(F, vreinterpret(I, rest) & LIMB_BITS)
    return high, middle, rest - middle
end

# `x - (n + half / 2) * pi` for the integer `n` nearest to `x / pi - half / 2`,
# with `half` zero or one, and the float whose last place is the last of `n`.
# The largest terms, which cancel, are added first, each sum of them exact, and
# pi is taken in five limbs, which leave 1.1e-14 of it out. Next to a zero of
# the sine the difference is within `REDUCED_ERROR` of the exact one, measured
# at the seven floats nearest to every zero in the range; elsewhere it is within
# about its own last place.
@inline function trig_reduce(x::Vec{N, Float32}, ::Val{Half}) where {N, Half}
    B = Vec{N, Core.BFloat16}
    none = zero(x)
    xhigh, xmiddle, xlow = exact_limbs3(x)
    y = short_product((B(xhigh), B(xmiddle), B(xlow)), vector_limbs(x, INVERSE_PI), none)
    Half == 1 && (y = y - 0.5f0)
    rounded = y + 12582912.0f0
    n = rounded - 12582912.0f0
    nhigh = B(n)
    nlow = B(n - Vec{N, Float32}(nhigh))
    p = vector_limbs(x, MINUS_PI)
    h = MINUS_HALF_PI
    f = bf16_muladd(nhigh, p[1], xhigh)
    Half == 1 && (f = f + h[1])
    f = bf16_muladd(nlow, p[1], f + xmiddle)
    f = bf16_muladd(nhigh, p[2], f)
    Half == 1 && (f = f + h[2])
    f = bf16_muladd(nlow, p[2], f + xlow)
    f = bf16_muladd(nhigh, p[3], f)
    Half == 1 && (f = f + h[3])
    f = bf16_muladd(nlow, p[3], f)
    f = bf16_muladd(nhigh, p[4], f)
    Half == 1 && (f = f + h[4])
    f = bf16_muladd(nlow, p[4], f)
    f = bf16_muladd(nhigh, p[5], f)
    return f, rounded
end

# `first + z s(z)` with `z = f^2`, for the series `f (first + z s(z))` of an odd
# function: `s` has the highest coefficient `top`, a `BFloat16`, and then `poly`.
# Also the limbs of `f`. The product with `z` is a large part of the result, and
# so is the one with `f` that follows: both have their factors in three limbs.
# With two a sine is within 2e-5, with three within 2e-6.
@inline function odd_series(f::Vec{N, Float32}, top::UInt16, poly::Tuple, first::Vec{N, Float32}) where {N}
    none = zero(f)
    flimbs = bf16_limbs3(f)
    zlimbs = bf16_limbs3(limbs_muladd(flimbs, flimbs, none))
    s = top_step(zlimbs, top, none + poly[1])
    s = horner(s, zlimbs, none, Base.tail(poly), Val(0))
    return limbs_muladd(bf16_limbs3(s), zlimbs, first), flimbs
end

# `f + f z s(z)`: sin(f) for |f| <= pi/2 with the coefficients of the sine.
@inline function odd_polynomial(f::Vec{N, Float32}, top::UInt16, poly::Tuple) where {N}
    q, flimbs = odd_series(f, top, poly, zero(f))
    return limbs_muladd(bf16_limbs3(q), flimbs, f)
end
@inline sin_reduced(f::Vec{N, Float32}) where {N} = odd_polynomial(f, SIN_TOP, SIN_POLY)

# `value` with the sign changed where the last bit of `bits` is set, and a NaN
# where `x` is beyond `limit` in magnitude or a NaN.
@inline function trig_result(value::Vec{N, Float32}, bits::Vec{N, Int32}, x::Vec{N, Float32}, limit::Float32) where {N}
    I = Vec{N, Int32}
    result = vreinterpret(I, value) + (bits << 31)
    beyond = vlt(I(reinterpret(Int32, limit)), max(both_signs(x)...))
    return vreinterpret(Vec{N, Float32}, vselect(beyond, I(reinterpret(Int32, NaN32)), result))
end

# Measured bound on the absolute error of the sines and cosines of `Float32`
# lanes.
const SIN_ERROR = 2.5e-6

# Measured bound on the error of what `trig_reduce` leaves of `x` next to a
# zero: the first of these, and the second for each unit of `abs(x)`. A sine or
# cosine that is small has this error.
const REDUCED_ERROR = (5.0e-12, 6.0e-14)

# Measured bound on the relative error of a sine or cosine next to a zero, the
# float nearest to the zero included, for `x` up to `SIN_ZERO_RANGE` in
# magnitude. Beyond that there are floats too close to a zero for it.
const SIN_ZERO_ERROR = 2.0e-3
const SIN_ZERO_RANGE = 20000.0f0

"""
    sin(x::Vec{N,Float32}),  cos(x),  sincos(x),  tan(x)

The sine and the cosine of each lane, both as a tuple, and the tangent, for `x`
up to $(TRIG_RANGE) in magnitude. A sine or cosine is within $(SIN_ERROR) of its
value over all that range, so it may be above one in magnitude, by up to 5e-7.
The sine of a small `x` is as accurate as `x`. `cos(0)` is the float below one,
and a result that is zero may be a negative zero.

Next to a zero, where a sine or cosine is small, its error is that of `x` less
the multiple of pi, which is within
`$(REDUCED_ERROR[1]) + $(REDUCED_ERROR[2]) * abs(x)` of the exact difference. For `x` up to
$(SIN_ZERO_RANGE) in magnitude that leaves the result within a relative $(SIN_ZERO_ERROR) of
its value, even at the float nearest to the zero. For a larger `x` it does not
at every float: some are within 4e-8 of a zero, and the relative error next to
a zero is up to 6e-3 there. The tangent is the quotient of the two, so it has
their relative errors, and next to a pole that of the cosine next to its zero.

Beyond $(TRIG_RANGE), where more than 2^16 half periods would have to be taken
off, the result is a NaN, as it is for an infinity and for a NaN.

`x` is reduced by the nearest multiple of pi, which is taken in five `BFloat16`
limbs and subtracted from the limbs of `x`, the largest first, so that the terms
that cancel do so exactly. One polynomial then gives the sine of what is left,
between `-pi/2` and `pi/2`; for a cosine it is left of `x - pi/2`.
"""
@inline function Base.sin(x::Vec{N, Float32}) where {N}
    f, rounded = trig_reduce(x, Val(0))
    return trig_result(sin_reduced(f), vreinterpret(Vec{N, Int32}, rounded), x, TRIG_RANGE)
end
@inline function Base.cos(x::Vec{N, Float32}) where {N}
    f, rounded = trig_reduce(x, Val(1))
    return trig_result(sin_reduced(f), vreinterpret(Vec{N, Int32}, rounded) + Int32(1), x, TRIG_RANGE)
end
@inline Base.sincos(x::Vec{N, Float32}) where {N} = (sin(x), cos(x))
@inline Base.tan(x::Vec{N, Float32}) where {N} = sin(x) / cos(x)

# The largest magnitude that has a `sinpi`: from 2^22 on the trick that rounds
# to an integer does not hold its last place.
const TRIGPI_RANGE = 4.0f6

# Measured bound on the relative error of `sinpi` and `cospi` next to a zero.
const SINPI_ZERO_ERROR = 2.0e-6

"""
    sinpi(x::Vec{N,Float32}),  cospi(x)

`sin(pi * x)` and `cos(pi * x)` of each lane, for `x` up to $(TRIGPI_RANGE) in
magnitude, as accurate as [`sin`](@ref Base.sin(::Vec{N, Float32}) where {N}).
The nearest integer is subtracted from `x` exactly, so the result next to a zero
is within a relative $(SINPI_ZERO_ERROR) of its value for every `x` in the range. Beyond
the range the result is a NaN.
"""
@inline Base.sinpi(x::Vec{N, Float32}) where {N} = lanes_sinpi(x, Val(0))
@inline Base.cospi(x::Vec{N, Float32}) where {N} = lanes_sinpi(x, Val(1))


@inline function lanes_sinpi(x::Vec{N, Float32}, ::Val{Half}) where {N, Half}
    I = Vec{N, Int32}
    xhigh, xmiddle, xlow = exact_limbs3(x)
    rounded = (Half == 1 ? x - 0.5f0 : x) + 12582912.0f0
    n = rounded - 12582912.0f0
    f = xhigh - n
    Half == 1 && (f = f - 0.5f0)
    f = (f + xmiddle) + xlow
    turned = limbs_muladd(bf16_limbs3(f), vector_limbs(x, PI_LIMBS), zero(x))
    return trig_result(sin_reduced(turned), vreinterpret(I, rounded) + Int32(Half), x, TRIGPI_RANGE)
end

for f in (:sin, :cos, :tan, :sinpi, :cospi)
    @eval @inline Base.$f(x::Vec{N, Core.BFloat16}) where {N} = as_float32($f, x)
    for T in (Float32, Core.BFloat16)
        @eval Base.Experimental.@overlay IRONMethodTable @inline Base.$f(x::$T) = as_lane($f, x)
    end
end
@inline Base.sincos(x::Vec{N, Core.BFloat16}) where {N} = (sin(x), cos(x))
Base.Experimental.@overlay IRONMethodTable @inline Base.sincos(x::Union{Float32, Core.BFloat16}) = (sin(x), cos(x))

# --- the error function ---------------------------------------------------------------------

# erf(x) = x (c0 + z p(z)) with z = x^2 for |x| <= 1, within a relative 9.9e-8,
# and erf(2.3 + v) as a polynomial in v for 1 <= |x| <= 3.6, within 7.9e-7, both
# with the coefficients as they are rounded here: each from its highest
# coefficient, a `BFloat16`, down. The second is up to 2.5e-7 above one next to
# 3.6, so a result is limited to one. Beyond 3.6 the function is within 3.6e-7
# of one. The first piece ends at one because Horner's rule with two limbs loses
# accuracy fast where `z` is above it.
# (`dev/transcendental_coefficients.jl`: Remez, degrees 4 and 10, weights x z / erf(x) and one.)
const ERF_SLOPE = 1.1283792f0
const ERF_NEAR_TOP = 0xba15
const ERF_NEAR = (0.0049319323f0, -0.026725583f0, 0.11280794f0, -0.37612432f0)
const ERF_FAR_TOP = 0xb873
const ERF_FAR = (
    -0.00014153938f0, 0.0009663217f0, -0.0006700125f0, -0.003188223f0, 0.010021067f0,
    -0.016482508f0, 0.018089332f0, -0.013092347f0, 0.0056954264f0, 0.998857f0,
)
const ERF_LONG = 3
const ERF_SPLIT = 1.0f0
const ERF_LIMIT = 3.6f0
const ERF_MIDDLE = 2.3f0

# Measured bound on the absolute error of `erf` and `erfc` of `Float32` lanes.
const ERF_ERROR = 3.0e-6

"""
    IRON.erf(x)

The error function. For the `Float32` lanes of a [`Vec`](@ref) it is within
$(ERF_ERROR) of its value, and of a small `x` within a relative $(ERF_ERROR) of it. It is
never above one in magnitude. A NaN gives 1 or -1, by its sign bit.

Two polynomials, one in `x^2` up to a magnitude of $(ERF_SPLIT) and one for the rest up
to $(ERF_LIMIT), from where on `erf` is exactly one. Both are evaluated for every lane, and
one selected. For numbers on the host these are the same polynomials in the
host's arithmetic. With SpecialFunctions loaded, its `erf` of a vector is this
one, as it is of a single number in a kernel.
"""
function erf(x::Real)
    u = min(abs(Float64(x)), Float64(ERF_LIMIT))
    near = u * muladd(u^2, evalpoly(u^2, (reverse(ERF_NEAR)..., reinterpret(Float32, UInt32(ERF_NEAR_TOP) << 16))), ERF_SLOPE)
    far = min(evalpoly(u - ERF_MIDDLE, (reverse(ERF_FAR)..., reinterpret(Float32, UInt32(ERF_FAR_TOP) << 16))), 1.0)
    return oftype(float(x), copysign(u < ERF_SPLIT ? near : u < ERF_LIMIT ? far : 1.0, x))
end

"""
    IRON.erfc(x)

The complement of the error function, as the difference `1 - erf(x)` with
[`IRON.erf`](@ref): within $(ERF_ERROR) of its value, and so with no relative accuracy
where it is small. It is never negative, and zero from $(ERF_LIMIT) on. With
SpecialFunctions loaded, its `erfc` of a vector is this one, as it is of a
single number in a kernel.
"""
erfc(x::Real) = oftype(float(x), 1 - erf(Float64(x)))

@inline function erf(x::Vec{N, Float32}) where {N}
    I, F = Vec{N, Int32}, Vec{N, Float32}
    none = zero(x)
    # The magnitude, limited: positive floats are ordered as their bits are.
    bits = min(max(both_signs(x)...), I(reinterpret(Int32, ERF_LIMIT)))
    u = vreinterpret(F, bits)
    q, ulimbs = odd_series(u, ERF_NEAR_TOP, ERF_NEAR, none + ERF_SLOPE)
    near = limbs_muladd(bf16_limbs3(q), ulimbs, none)
    v = bf16_limbs3(u - ERF_MIDDLE)
    far = top_step(v, ERF_FAR_TOP, none + ERF_FAR[1])
    far = horner(far, v, none, Base.tail(ERF_FAR), Val(ERF_LONG))
    close = vlt(bits, I(reinterpret(Int32, ERF_SPLIT)))
    value = vselect(close, vreinterpret(I, near), vreinterpret(I, far))
    # Exactly one from the limit on, so that `1 - erf(x)` is zero there, and no
    # more than one below it, where the second polynomial is above one by its
    # error: positive floats are ordered as their bits are.
    unit = I(reinterpret(Int32, 1.0f0))
    value = min(vselect(vlt(bits, I(reinterpret(Int32, ERF_LIMIT))), value, unit), unit)
    return with_sign(vreinterpret(F, value), x)
end
@inline erfc(x::Vec{N, Float32}) where {N} = 1.0f0 - erf(x)

for f in (:erf, :erfc)
    @eval @inline $f(x::Vec{N, Core.BFloat16}) where {N} = as_float32($f, x)
    for T in (Float32, Core.BFloat16)
        @eval Base.Experimental.@overlay IRONMethodTable @inline $f(x::$T) = as_lane($f, x)
    end
end

# --- powers with a float ---------------------------------------------------------------------

# What stands for the exponent of a zero, negated, and of an infinity: a power
# of two, so that it is a `BFloat16`, whose product with any `y` that is not
# tiny is beyond the range of `exp2`.
const POWER_HUGE = 1.2676506f30

# Measured bounds on the relative error of a power with a float: for a `y` next
# to zero, and for one of up to 4 in magnitude, as each unit of the magnitude
# adds 1e-6.
const POWER_SMALL_ERROR = 8.0e-6
const POWER_ERROR = 1.2e-5

"""
    x^y

for `Float32` lanes and a float `y`, a number or lanes: `exp2(y * log2(x))`, with
the product in limbs. It is within a relative `$(POWER_SMALL_ERROR) + 1e-6 * abs(y)` of its
value while that is between 2^$(Int(EXP2_RANGE[1])) and 2^$(Int(EXP2_RANGE[2])), which are also the smallest and
the largest result: a zero to a positive power gives 2^$(Int(EXP2_RANGE[1])), not zero, as
[`exp`](@ref Base.exp(::Vec{N, Float32}) where {N}) does for a large negative
number. A zero to a negative power and an infinity to a positive one give
2^$(Int(EXP2_RANGE[2])), and `x^0` is one for every `x` that is not negative or a NaN. A negative `x` gives a NaN
whatever `y` is, an integer too; a power with an integer literal, `x^3`, is a
product and has no such limit. A NaN in either operand gives a NaN, also where
Base has a one, `NaN^0` and `1^NaN`. An infinite `y` gives an unspecified
number. For a number `x`, `x^y` of lanes `y` is the same.
"""
@inline function Base.:^(x::Vec{N, Float32}, y::Vec{N, Float32}) where {N}
    I, F = Vec{N, Int32}, Vec{N, Float32}
    none = zero(x)
    e, r, bits = log_split(x)
    field = bits & EXPONENT_FIELD
    exponent = vselect(veq(field, zero(I)), I(reinterpret(Int32, -POWER_HUGE)), vreinterpret(I, e))
    exponent = vselect(veq(field, I(EXPONENT_FIELD)), I(reinterpret(Int32, POWER_HUGE)), exponent)
    k = Vec{N, Core.BFloat16}(vreinterpret(F, exponent))
    l = limbs_muladd(bf16_limbs3(log_reduced(r)), vector_limbs(x, LOG2_E), none)
    ylimbs = bf16_limbs3(y)
    t = limbs_muladd(ylimbs, bf16_limbs3(l), none)
    t = bf16_muladd(ylimbs[1], k, bf16_muladd(ylimbs[2], k, bf16_muladd(ylimbs[3], k, t)))
    value = exp2_scaled(none, min(max(t, EXP2_RANGE[1]), EXP2_RANGE[2]))
    # A negation makes both zeros a positive zero, so only negative numbers pass,
    # a NaN with the sign bit among them.
    nan = I(reinterpret(Int32, NaN32))
    negative = vlt(zero(I), vreinterpret(I, -x))
    result = vselect(negative, nan, vreinterpret(I, value))
    # The other NaNs: their bits without the sign are above those of infinity.
    # The bits of `x` as they are do for it.
    magnitude = max(bits, vreinterpret(I, y) & typemax(Int32))
    return vreinterpret(F, vselect(vlt(I(reinterpret(Int32, Inf32)), magnitude), nan, result))
end
const FloatPower = Union{Float16, Core.BFloat16, Float32, Float64}
@inline Base.:^(x::Vec{N, Float32}, y::FloatPower) where {N} = x^Vec{N, Float32}(y)
@inline Base.:^(x::Real, y::Vec{N, Float32}) where {N} = Vec{N, Float32}(x)^y
@inline Base.:^(x::Vec{N, Core.BFloat16}, y::Vec{N, Core.BFloat16}) where {N} = as_float32(^, x, y)
@inline Base.:^(x::Vec{16, Core.BFloat16}, y::FloatPower) =
    Vec{16, Core.BFloat16}(Vec{16, Float32}(x)^Vec{16, Float32}(y))
@inline Base.:^(x::Real, y::Vec{16, Core.BFloat16}) = Vec{16, Core.BFloat16}(Vec{16, Float32}(x)^Vec{16, Float32}(y))
Base.Experimental.@overlay IRONMethodTable @inline Base.:^(x::Float32, y::Float32) =
    lane_value(Vec{16, Float32}(x)^Vec{16, Float32}(y))
Base.Experimental.@overlay IRONMethodTable @inline Base.:^(x::Core.BFloat16, y::Core.BFloat16) =
    convert(Core.BFloat16, convert(Float32, x)^convert(Float32, y))

# --- hyperbolic functions --------------------------------------------------------------------

# The largest magnitude that `sinh` and `cosh` take an exponential of.
const HYPERBOLIC_LIMIT = 87.0f0

# Measured bounds on the relative error of `sinh` and `cosh`, and of their
# inverses and `atanh`, of `Float32` lanes.
const HYPERBOLIC_ERROR = 1.2e-5
const INVERSE_HYPERBOLIC_ERROR = 3.0e-6

# The magnitude of `x`, at most `limit`: positive floats are ordered as their
# bits are.
@inline function limited_magnitude(x::Vec{N, Float32}, limit::Float32) where {N}
    I = Vec{N, Int32}
    return vreinterpret(Vec{N, Float32}, min(max(both_signs(x)...), I(reinterpret(Int32, limit))))
end

# Half of `x`, which is not zero, subnormal or infinite: one less in its exponent.
@inline halved(x::Vec{N, Float32}) where {N} =
    vreinterpret(Vec{N, Float32}, vreinterpret(Vec{N, Int32}, x) - reinterpret(Int32, floatmin(Float32)))

"""
    sinh(x::Vec{N,Float32}),  cosh(x)

The hyperbolic sine and cosine of each lane, within a relative $(HYPERBOLIC_ERROR) of their
value, the sine for a small `x` too. They are made of
[`expm1`](@ref Base.expm1(::Vec{N, Float32}) where {N}) and
[`exp`](@ref Base.exp(::Vec{N, Float32}) where {N}) of the magnitude and a
reciprocal: `t (1 + 1 / (t + 1)) / 2` with `t = expm1(|x|)`, and
`(e + 1 / e) / 2`. A magnitude above $(HYPERBOLIC_LIMIT) is taken as that, so the result
is finite; a NaN counts as such a magnitude.
"""
@inline function Base.sinh(x::Vec{N, Float32}) where {N}
    # The magnitude is within the range of `expm1` and of `exp`, a NaN's too.
    t = limited_expm1(limited_magnitude(x, HYPERBOLIC_LIMIT))
    return with_sign(t * (halved(inv(t + 1.0f0)) + 0.5f0), x)
end
@inline function Base.cosh(x::Vec{N, Float32}) where {N}
    e = limited_exp(limited_magnitude(x, HYPERBOLIC_LIMIT))
    return halved(e) + halved(inv(e))
end

"""
    asinh(x::Vec{N,Float32}),  acosh(x),  atanh(x)

The inverse hyperbolic functions of each lane, made of
[`log1p`](@ref Base.log1p(::Vec{N, Float32}) where {N}), `sqrt` and a
reciprocal, within a relative $(INVERSE_HYPERBOLIC_ERROR) of their value, for arguments near zero
(near one for `acosh`) too:

- `asinh(x)` is `log1p(a + a^2 / (1 + sqrt(1 + a^2)))` of the magnitude `a`, for
  `a` up to 1e15, whose square the product still holds;
- `acosh(x)` is `log1p(t + sqrt(t * (t + 2)))` with `t = x - 1`, for `x` up to
  1e15, and a NaN for `x` below one;
- `atanh(x)` is `(log1p(x) - log1p(-x)) / 2`: infinite at `1` and `-1`, and a NaN
  beyond them.

Beyond 1e15, infinities included, `asinh` and `acosh` give an infinity or a NaN.
A NaN gives a NaN.
"""
@inline function Base.asinh(x::Vec{N, Float32}) where {N}
    a = abs(x)
    square = a * a
    return with_sign(log1p(a + square * inv(sqrt(square + 1.0f0) + 1.0f0)), x)
end
@inline function Base.acosh(x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    t = x - 1.0f0
    value = log1p(t + sqrt(t * (t + 2.0f0)))
    # A float below one has smaller bits than one has, a negative one too: the
    # formula has a number for some of those, as the product is positive again
    # below -1.
    below = vlt(vreinterpret(I, x), I(reinterpret(Int32, 1.0f0)))
    return vreinterpret(Vec{N, Float32}, vselect(below, I(reinterpret(Int32, NaN32)), vreinterpret(I, value)))
end
@inline function Base.atanh(x::Vec{N, Float32}) where {N}
    difference = log1p(x) - log1p(-x)
    # Half of it, by a multiply-accumulate with its limbs, which a zero survives.
    high, middle, low = bf16_limbs3(difference)
    half = bf16_constant(x, bf16_bits(0.5f0))
    value = bf16_muladd(high, half, bf16_muladd(middle, half, bf16_muladd(low, half, zero(x))))
    I = Vec{N, Int32}
    bits, result = vreinterpret(I, x), vreinterpret(I, value)
    result = vselect(veq(bits, I(reinterpret(Int32, 1.0f0))), I(reinterpret(Int32, Inf32)), result)
    result = vselect(veq(bits, I(reinterpret(Int32, -1.0f0))), I(reinterpret(Int32, -Inf32)), result)
    return vreinterpret(Vec{N, Float32}, result)
end

# --- inverse trigonometric functions ------------------------------------------------------------

# atan(w) = w + w z p(z) with z = w^2, for 0 <= w <= 1, within a relative
# 1.2e-7: p from its highest coefficient, a `BFloat16`, down.
# (`dev/transcendental_coefficients.jl`: Remez, degree 6, weight w z / atan(w).)
const ATAN_TOP = 0xbb9d
const ATAN_RANGE = (1.0f-30, 1.0f30)
# Measured bound on the error of the inverse trigonometric functions of
# `Float32` lanes: relative for `atan(x)` and `asin`, absolute for `atan(y, x)`
# and `acos`.
const ATAN_ERROR = 3.0e-6
const ATAN_POLY = (0.024633804f0, -0.060078256f0, 0.099608794f0, -0.14039014f0, 0.19973893f0, -0.33332378f0)

"""
    atan(x::Vec{N,Float32}),  atan(y, x),  asin(x),  acos(x)

The arctangent of each lane, the angle of the point `(x, y)`, between `-pi` and
`pi`, and the arcsine and arccosine, each within $(ATAN_ERROR) of its value;
`atan(x)` and `asin(x)` are within a relative $(ATAN_ERROR) of it, for a small `x` too.

The smaller of the two magnitudes is divided by the larger, a polynomial gives
the arctangent of the quotient, which is at most one, and the result is that or
its complement to `pi/2` or to `pi`, by which is larger and by the signs.
`asin(x)` is `atan(x, s)` and `acos(x)` is `atan(s, x)` with
`s = sqrt((1 - x) * (1 + x))`; beyond `-1` and `1`, and for a NaN, both give a
NaN.

The larger magnitude is taken as at least $(ATAN_RANGE[1]), and both as at most
$(ATAN_RANGE[2]), so that the reciprocal holds. So `atan(0, 0)` is zero, whatever
the signs, and an infinity has the angle of a huge number. It also means that
the result is not the angle of the point where both magnitudes are below
$(ATAN_RANGE[1]), where the smaller one counts for less than it is
(`atan(1f-31, 1f-31)` is 0.1, not `pi/4`), or both above $(ATAN_RANGE[2]), where they
count as equal. A NaN gives an unspecified angle.
"""
@inline function Base.atan(y::Vec{N, Float32}, x::Vec{N, Float32}) where {N}
    I, F = Vec{N, Int32}, Vec{N, Float32}
    side, height = max(both_signs(x)...), max(both_signs(y)...)
    steep = vlt(side, height)
    # The reciprocal is of a magnitude between the limits of `ATAN_RANGE`, so
    # that it holds: two zeros give a zero, and an infinity the right angle.
    low, high = I(reinterpret(Int32, ATAN_RANGE[1])), I(reinterpret(Int32, ATAN_RANGE[2]))
    small = vreinterpret(F, min(min(side, height), high))
    large = vreinterpret(F, min(max(max(side, height), low), high))
    angle = odd_polynomial(small * inv(large), ATAN_TOP, ATAN_POLY)
    angle = vselect(steep, vreinterpret(I, Float32(pi / 2) - angle), vreinterpret(I, angle))
    behind = vlt(zero(I), vreinterpret(I, -x))
    angle = vselect(behind, vreinterpret(I, Float32(pi) - vreinterpret(F, angle)), angle)
    return with_sign(vreinterpret(F, angle), y)
end
@inline Base.atan(x::Vec{N, Float32}) where {N} = atan(x, one(x))
@inline Base.asin(x::Vec{N, Float32}) where {N} = within_one(atan(x, other_leg(x)), x)
@inline Base.acos(x::Vec{N, Float32}) where {N} = within_one(atan(other_leg(x), x), x)

# `value`, or a NaN where `x` is beyond one in magnitude or a NaN.
@inline function within_one(value::Vec{N, Float32}, x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    beyond = vlt(I(reinterpret(Int32, 1.0f0)), max(both_signs(x)...))
    return vreinterpret(Vec{N, Float32}, vselect(beyond, I(reinterpret(Int32, NaN32)), vreinterpret(I, value)))
end

# sqrt(1 - x^2). Each factor is summed in two steps, of which the first is exact
# where the factor is small: the adder would round an `x` next to one to the last
# place of one.
@inline other_leg(x::Vec{N, Float32}) where {N} = sqrt(((0.5f0 - x) + 0.5f0) * ((0.5f0 + x) + 0.5f0))

for f in (:sinh, :cosh, :asinh, :acosh, :atanh, :atan, :asin, :acos)
    @eval @inline Base.$f(x::Vec{N, Core.BFloat16}) where {N} = as_float32($f, x)
    for T in (Float32, Core.BFloat16)
        @eval Base.Experimental.@overlay IRONMethodTable @inline Base.$f(x::$T) = as_lane($f, x)
    end
end
@inline Base.atan(y::Vec{N, Core.BFloat16}, x::Vec{N, Core.BFloat16}) where {N} = as_float32(atan, y, x)
Base.Experimental.@overlay IRONMethodTable @inline Base.atan(y::Float32, x::Float32) =
    lane_value(atan(Vec{16, Float32}(y), Vec{16, Float32}(x)))
Base.Experimental.@overlay IRONMethodTable @inline Base.atan(y::Core.BFloat16, x::Core.BFloat16) =
    convert(Core.BFloat16, atan(convert(Float32, y), convert(Float32, x)))

# --- BFloat16 lanes in one limb ----------------------------------------------------------------

# A `BFloat16` has eight significant bits, so its exponential and its logarithm
# need no product of more than one limb each: the polynomial is that of the
# `Float32` lanes, or a shorter one, with what Horner's rule has so far rounded
# to a `BFloat16` at every step. The result is within 0.75 units in the last
# place of the value, where that of the `Float32` lanes, rounded, is within half
# of one.

# Measured bound on the error of `exp`, `exp2` and `log` of `BFloat16` lanes,
# over all of them, in units in the last place of the result.
const SHORT_ERROR = 0.75

# `2^y` rounded to a `BFloat16`, for `y` between the limits of `EXP2_RANGE`, with
# the polynomial of `exp2_scaled`.
@inline function short_exp2(y::Vec{16, Float32})
    B, I = Vec{16, Core.BFloat16}, Vec{16, Int32}
    none = zero(y)
    rounded = y + 12582912.0f0
    k = B(rounded - 12582912.0f0)
    f = B(bf16_muladd(k, bf16_constant(y, bf16_bits(-1.0f0)), y))
    p = bf16_muladd(f, bf16_constant(y, 0x3c1d), none + 0.0559063815f0)
    p = bf16_muladd(B(p), f, none + 0.240241051f0)
    p = bf16_muladd(B(p), f, none + 0.693124175f0)
    p = bf16_muladd(B(p), f, none + 1.0f0)
    bits = vreinterpret(I, p) + (vreinterpret(I, rounded) << 23)
    return B(vreinterpret(Vec{16, Float32}, bits))
end

# `x` between `limits`, which are `BFloat16`s: the unit compares those lanes,
# which it does not for `Float32`.
@inline function short_limited(x::Vec{16, Core.BFloat16}, none::Vec{16, Float32}, limits::NTuple{2, Float32})
    low, high = bf16_constant(none, bf16_bits(limits[1])), bf16_constant(none, bf16_bits(limits[2]))
    return min(max(x, low), high)
end
@inline function Base.exp2(x::Vec{16, Core.BFloat16})
    none = zero(Vec{16, Float32})
    one_limb = bf16_constant(none, bf16_bits(1.0f0))
    return short_exp2(bf16_muladd(short_limited(x, none, EXP2_RANGE), one_limb, none))
end
@inline function Base.exp(x::Vec{16, Core.BFloat16})
    none = zero(Vec{16, Float32})
    limited = short_limited(x, none, EXP_RANGE)
    e1, e2, e3 = vector_limbs(none, LOG2_E)
    return short_exp2(bf16_muladd(limited, e1, bf16_muladd(limited, e2, bf16_muladd(limited, e3, none))))
end

# log(1 + r) = r + r^2 u(r) for r in [sqrt(1/2) - 1, sqrt(2) - 1], within a
# relative 6.1e-5: u from its highest coefficient, a `BFloat16`, down.
# (`dev/transcendental_coefficients.jl`: Remez, degree 3, weight r^2 / log(1 + r).)
const SHORT_LOG_TOP = 0x3e37
const SHORT_LOG_POLY = (-0.27004477f0, 0.33569735f0, -0.4995304f0)

@inline function Base.log(x::Vec{16, Core.BFloat16})
    B = Vec{16, Core.BFloat16}
    wide = Vec{16, Float32}(x)
    none = zero(wide)
    e, r, bits = log_split(wide)
    # `r` has the bits of `x` that follow its first, so it is a `BFloat16`.
    f = B(r)
    u = bf16_muladd(f, bf16_constant(wide, SHORT_LOG_TOP), none + SHORT_LOG_POLY[1])
    u = bf16_muladd(B(u), f, none + SHORT_LOG_POLY[2])
    u = bf16_muladd(B(u), f, none + SHORT_LOG_POLY[3])
    u = bf16_muladd(B(u), f, none)
    l = bf16_muladd(B(u), f, r)
    k, step = B(e), vector_limbs(wide, LN2)
    return B(log_special(bits, bf16_muladd(k, step[1], bf16_muladd(k, step[2], l))))
end
