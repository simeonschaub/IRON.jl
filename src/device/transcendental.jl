# Logarithms, exponentials and trigonometric functions of the lanes of a `Vec`,
# and of single numbers in a kernel.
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

# --- sines and cosines ---------------------------------------------------------------------

# sin(f) = f + f z s(z) with z = f^2, for |f| <= pi/2 and a little more, within
# a relative 1.9e-8 with the coefficients as they are rounded here: s from its
# highest coefficient, a `BFloat16`, down.
# (`coeffs/sin.jl`: Remez, degree 3, weight f z / sin(f).)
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
# (`coeffs/erf3.jl`: Remez, degrees 4 and 10, weights x z / erf(x) and one.)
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
