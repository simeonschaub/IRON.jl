# Logarithms, exponentials and trigonometric functions of the `Float32` lanes of a
# `Vec`, and of single numbers in a kernel. `exp` is in `vec.jl`, and `exp2` and
# `logistic` are in `elementwise.jl`; the functions that `BFloat16` lanes have forms of
# their own for are in `transcendental_bf16.jl`.
#
# As in `exp`, the bits of a float reduce the argument and a polynomial is evaluated
# with products of `BFloat16` limbs. The polynomials are minimax fits by
# `dev/transcendental_coefficients.jl`; the comments give the degree and the weight of
# the error, and the error with the coefficients as they are rounded here. The highest
# coefficient of each, which is its last, is a `BFloat16`: its share of the result is
# small, so one limb is enough. The constants `..._ERROR` are bounds on
# the error of a function, measured on a core. The products lose the last places of a
# result below 1e-30 in magnitude, so bounds that are relative hold from there on.
#
# The unit's adder rounds the operand with the smaller exponent to the last place
# of the other before it adds, so the difference of two close numbers is exact only
# where that drops no bits: the reductions subtract in an order that keeps it so.

# `n` numbers that are `BFloat16`s and add up to `x` within the last place of the
# smallest.
function constant_limbs(x::BigFloat, n::Int)
    limbs = Float32[]
    for _ in 1:n
        push!(limbs, Float32(BFloat16(Float32(x))))
        x -= last(limbs)
    end
    return Tuple(limbs)
end

# The limbs of a constant as vectors, for `limbs_muladd` and its like.
vector_limbs(::Vec{N}, limbs::NTuple{K, Float32}) where {N, K} = map(limb -> Vec{N, BFloat16}(limb), limbs)

# `p * f + c` with both factors in three limbs: within a relative 2^-22 of the
# product, in thirteen instructions. Two limbs (`two_limb_step`) take seven and leave
# up to 2^-15.
three_limb_step(p::Vec{N, Float32}, f::NTuple{3}, c::Vec{N, Float32}) where {N} =
    six_product_muladd(bf16_limbs3(p), f, c)

# `evalpoly` of the variable with the three limbs `f`. The highest coefficient is one
# limb. The last `Long` steps, whose products are the largest part of the result, have both
# factors in three limbs, and the others in two.
function horner(f::NTuple{3, Vec{N, BFloat16}}, c::Tuple, long::Val = Val(0)) where {N}
    top = typeof(f[1])(last(c))
    c = Base.front(c)
    p = muladd(f[1], top, muladd(f[2], top, Vec{N, Float32}(last(c))))
    return horner_steps(p, f, Base.front(c), long)
end
horner_steps(p, f, c::Tuple{}, ::Val) = p
function horner_steps(p, f, c::Tuple, long::Val{Long}) where {Long}
    next = typeof(p)(last(c))
    p = length(c) <= Long ? three_limb_step(p, f, next) : two_limb_step(p, f[1], f[2], next)
    return horner_steps(p, f, Base.front(c), long)
end

# The bits of `x` as integer lanes, and those of the number `c` in as many lanes:
# positive floats are ordered as their bits are.
bits_of(x::Vec{N, Float32}) where {N} = vreinterpret(Vec{N, Int32}, x)
bits_of(like::Vec{N}, c::Float32) where {N} = Vec{N, Int32}(reinterpret(Int32, c))

# The magnitude of `x`, at most `limit`.
limited_magnitude(x::Vec{N, Float32}, limit::Float32) where {N} =
    vreinterpret(Vec{N, Float32}, min(max(both_signs(x)...), bits_of(x, limit)))

# Half of `x`, which is not zero, subnormal or infinite: one less in its exponent.
halved(x::Vec{N, Float32}) where {N} = vreinterpret(Vec{N, Float32}, bits_of(x) - reinterpret(Int32, floatmin(Float32)))

# --- single numbers ----------------------------------------------------------------------

# Base computes these functions of a number in `Float64`, with tables and branches
# that throw, none of which a core has. In a kernel a number fills a vector instead,
# and the result is one of the lanes. A `BFloat16` is computed as a `Float32`, which
# most of the methods of BFloat16s do.
function lane_value(v::Vec{N, Float32}) where {N}
    # All lanes are equal, so the largest of their bits is the bits of each.
    return reinterpret(Float32, vreduce_max(vreinterpret(Vec{N, Int32}, v)))
end
as_lane(f::F, xs::Float32...) where {F} = lane_value(f(map(Vec{16, Float32}, xs)...))

# --- logarithms ----------------------------------------------------------------------

# log(1 + r) = r + r^2 u(r) for r in [sqrt(1/2) - 1, sqrt(2) - 1], within a
# relative 1.4e-6 (degree 5, weight r^2 / log(1 + r)).
const LOG_POLY = (-0.5000086f0, 0.33319208f0, -0.24918447f0, 0.20448537f0, -0.18594834f0, 0.119628906f0)

# What is added to the bits of a float so that its exponent field is that of
# `x / m` for a mantissa `m` in [sqrt(1/2), sqrt(2)).
const LOG_ROUND = (0x3f800000 - 0x3f3504f3) % Int32
const EXPONENT_FIELD = 0x7f800000 % Int32

const LN2 = constant_limbs(log(big(2)), 3)
const LOG2_E = constant_limbs(1 / log(big(2)), 3)
const LOG10_E = constant_limbs(1 / log(big(10)), 3)
const LOG2_10 = constant_limbs(log2(big(10)), 3)
const LOG10_2 = constant_limbs(log(big(2)) / log(big(10)), 3)

# `x` as `2^e * (1 + r)` with `1 + r` in [sqrt(1/2), sqrt(2)): `e` as a float,
# `r`, and the bits of `x`. Both are exact.
function log_split(x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    bits = vreinterpret(I, x)
    field = (bits + LOG_ROUND) & EXPONENT_FIELD
    # The exponent field as a number, without a shift to the right, which the unit has
    # only through an accumulator, with a rounding that it then applies to everything
    # in the core:
    # 1. A shift to the left by one puts the field into the highest byte of its lane.
    #    The other three bytes are zero.
    # 2. The window moves all bytes down by three. That byte is now the lowest of its
    #    lane, and the zeros of the next lane are above it.
    # 3. With the bits of 2^23 added, it is the last places of a float.
    # 4. The difference takes 2^23 and the bias of the exponent off.
    bytes = vreinterpret(Vec{4N, Int8}, field << 1)
    lowest = vreinterpret(I, vwindow(bytes, bytes, 3))
    e = vreinterpret(Vec{N, Float32}, lowest + reinterpret(Int32, INTEGRAL)) - (INTEGRAL + 127.0f0)
    m = vreinterpret(Vec{N, Float32}, bits - field + reinterpret(Int32, 1.0f0))
    # `m - 1` in two steps: the adder would round an `m` below one to the last
    # place of one.
    return e, (m - 0.5f0) - 0.5f0, bits
end

# log(1 + r) for the `r` of `log_split`.
function log_reduced(r::Vec{N, Float32}) where {N}
    none = zero(r)
    limbs = bf16_limbs3(r)
    u = horner(limbs, LOG_POLY)
    return three_limb_step(three_limb_step(u, limbs, none), limbs, r)
end

# `value`, or what a logarithm is of a float with the bits `bits` that is not a
# positive number.
function log_special(bits::Vec{N, Int32}, value::Vec{N, Float32}) where {N}
    beyond = vlt(bits_of(value, floatmax(Float32)), bits)
    value = ifelse(beyond, vreinterpret(Vec{N, Float32}, bits), value)
    value = ifelse(vlt(bits, zero(bits)), NaN32, value)
    return ifelse(veq(bits & EXPONENT_FIELD, zero(bits)), -Inf32, value)
end

# `e * step + l * scale` in limbs; without a `scale` it is one, and so for `step`.
function log_scaled(e::Vec{N, Float32}, l::Vec{N, Float32}, scale, step) where {N}
    scale === nothing || (l = limbs_muladd(bf16_limbs3(l), vector_limbs(l, scale), zero(l)))
    step === nothing && return l + e
    k, limbs = Vec{N, BFloat16}(e), vector_limbs(l, step)
    return muladd(k, limbs[1], muladd(k, limbs[2], muladd(k, limbs[3], l)))
end

# The relative error of the logarithms, `log1p` among them.
const LOG_ERROR = 3.0e-6

"""
    log(x::Vec{N,Float32})

The natural logarithm of each lane, within a relative $(LOG_ERROR) of its value, also next
to one, where it is small. A zero of either sign and a subnormal number give negative
infinity, a negative number a NaN, and infinity and a NaN themselves.

`x` is `2^e * (1 + r)` with `1 + r` between `sqrt(1/2)` and `sqrt(2)`; the logarithm
is `e * log(2)` and a polynomial in `r`.
"""
Base.log(x::Vec{N, Float32}) where {N} = lanes_log(x, nothing, LN2)

"""
    log2(x::Vec{N,Float32})

The logarithm of each lane to the base 2, as accurate as
[`log`](@ref Base.log(::Vec{N, Float32}) where {N}) and with the same special values.
"""
Base.log2(x::Vec{N, Float32}) where {N} = lanes_log(x, LOG2_E, nothing)

"""
    log10(x::Vec{N,Float32})

The logarithm of each lane to the base 10, as accurate as
[`log`](@ref Base.log(::Vec{N, Float32}) where {N}) and with the same special values.
"""
Base.log10(x::Vec{N, Float32}) where {N} = lanes_log(x, LOG10_E, LOG10_2)

function lanes_log(x::Vec{N, Float32}, scale, step) where {N}
    e, r, bits = log_split(x)
    return log_special(bits, log_scaled(e, log_reduced(r), scale, step))
end

"""
    log1p(x::Vec{N,Float32})

`log(1 + x)` of each lane, within a relative $(LOG_ERROR) of its value for a small
`x` too. `x = -1` gives negative infinity and a smaller `x` a NaN; infinity and a NaN
give themselves.

It is the logarithm of the sum `u` and, for what the sum left of `x`,
`(x - (u - 1)) * (2 - u)`: next to one `2 - u` is `1 / u`.
"""
function Base.log1p(x::Vec{N, Float32}) where {N}
    # In two steps each, so that the sum is exact below -1/2 and the difference
    # everywhere (see `log_split`).
    u = (x + 0.5f0) + 0.5f0
    left = x - ((u - 0.5f0) - 0.5f0)
    e, r, bits = log_split(u)
    l = log_scaled(e, log_reduced(r), nothing, LN2)
    inverse = max(Vec{N, BFloat16}(2.0f0 - u), zero(Vec{N, BFloat16}))
    high, middle, low = bf16_limbs3(left)
    l = muladd(high, inverse, muladd(middle, inverse, muladd(low, inverse, l)))
    return log_special(bits, l)
end

# --- expm1 and tanh ---------------------------------------------------------------------------

# 2^f - 1 = f q(f) for |f| <= 1/2, within a relative 2.5e-8 (degree 5, weight
# f / (2^f - 1)).
const EXPM1_POLY = (0.6931472f0, 0.2402265f0, 0.055503547f0, 0.009618125f0, 0.0013392236f0, 0.00015449524f0)

# The relative error of `expm1`.
const EXPM1_ERROR = 8.0e-6

"""
    expm1(x::Vec{N,Float32})

`exp(x) - 1` of each lane, within a relative $(EXPM1_ERROR) of its value for a small
`x` too. An `x` above $(EXP_RANGE[2]) is taken as that, so the result is finite, and
negative infinity gives -1; a NaN gives an unspecified number.

It is `2^k * (2^f - 1) + (2^k - 1)` for `x * log2(e) = k + f`, with a polynomial for
`2^f - 1`.
"""
Base.expm1(x::Vec{N, Float32}) where {N} = limited_expm1(clamp(x, EXP_RANGE...))

# `expm1(x)` for `x` between the limits of `EXP_RANGE`: any other `x`, a NaN among
# them, gives an unspecified number.
function limited_expm1(x::Vec{N, Float32}) where {N}
    none = zero(x)
    # x * log2(e), with both in three limbs.
    y = six_product_muladd(bf16_limbs3(x), vector_limbs(x, LOG2_E), none)
    rounded = y + ROUNDER
    k = Vec{N, BFloat16}(rounded - ROUNDER)
    # The last product, which is the result where `k` is zero, with both factors
    # in three limbs: two leave up to 2^-16 of a factor out.
    f = bf16_limbs3(y - Vec{N, Float32}(k))
    t = bf16_limbs3(limbs_muladd(bf16_limbs3(horner(f, EXPM1_POLY)), f, none))
    # 2^k, whose exponent is the last places of `rounded`.
    power = vreinterpret(Vec{N, Float32}, (bits_of(rounded) << 23) + reinterpret(Int32, 1.0f0))
    scale = Vec{N, BFloat16}(power)
    return muladd(scale, t[1], muladd(scale, t[2], muladd(scale, t[3], power - 1.0f0)))
end

# The largest magnitude that `tanh` takes an exponential of twice of: beyond it
# the result is one.
const TANH_LIMIT = 20.0f0

# The relative error of `tanh`, and the absolute one of `@fastmath tanh`.
const TANH_ERROR = 3.0e-6
const FAST_TANH_ERROR = 5.0e-6

"""
    tanh(x::Vec{N,Float32})

The hyperbolic tangent of each lane, as `t / (t + 2)` with `t = expm1(2x)` of the
magnitude: within a relative $(TANH_ERROR) of its value, for a small `x` too, and
never above one in magnitude. A NaN gives 1 or -1, by its sign bit.
"""
function Base.tanh(x::Vec{N, Float32}) where {N}
    a = limited_magnitude(x, TANH_LIMIT)
    t = limited_expm1(a + a)
    # The quotient is above one by its error for some `x`.
    quotient = min(bits_of(t * inv(t + 2.0f0)), bits_of(x, 1.0f0))
    return with_sign(vreinterpret(Vec{N, Float32}, quotient), x)
end

"""
    @fastmath tanh(x::Vec{N,Float32})

The hyperbolic tangent of each lane as `1 - 2 / (exp(2x) + 1)` of the magnitude: faster
than `tanh(x)` and within $(FAST_TANH_ERROR) of its value, with no relative accuracy for a
small `x`. `NNlib.tanh_fast`, and the activations that NNlib makes of it, are the same.
"""
function Base.FastMath.tanh_fast(x::Vec{N, Float32}) where {N}
    a = limited_magnitude(x, TANH_LIMIT)
    half = inv(scaled_exp(a + a, LOG2_E) + 1.0f0)
    return with_sign(1.0f0 - (half + half), x)
end

# --- sines and cosines ---------------------------------------------------------------------

# sin(f) = f + f z s(z) with z = f^2, for |f| <= pi/2 and a little more, within
# a relative 1.0e-8 (degree 3, weight f z / sin(f)).
const SIN_POLY = (-0.16666657f0, 0.008332989f0, -0.00019803806f0, 2.592802f-6)

# The limbs of pi, of pi / 2 and of their reciprocals. Those that are subtracted
# are negative, for the multiply-accumulate, which adds.
const MINUS_PI = map(-, constant_limbs(big(pi), 5))
const MINUS_HALF_PI = map(-, constant_limbs(big(pi) / 2, 4))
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
function exact_limbs3(x::Vec{N, Float32}) where {N}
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
# the sine the error is within `REDUCED_ERROR`, measured at the seven floats nearest
# to every zero in the range; elsewhere it is about the last place of the result.
function trig_reduce(x::Vec{N, Float32}, ::Val{Half}) where {N, Half}
    B = Vec{N, BFloat16}
    none = zero(x)
    xhigh, xmiddle, xlow = exact_limbs3(x)
    y = six_product_muladd((B(xhigh), B(xmiddle), B(xlow)), vector_limbs(x, INVERSE_PI), none)
    Half == 1 && (y = y - 0.5f0)
    rounded = y + ROUNDER
    n = rounded - ROUNDER
    nhigh = B(n)
    nlow = B(n - Vec{N, Float32}(nhigh))
    p = vector_limbs(x, MINUS_PI)
    h = MINUS_HALF_PI
    f = muladd(nhigh, p[1], xhigh)
    Half == 1 && (f = f + h[1])
    f = muladd(nlow, p[1], f + xmiddle)
    f = muladd(nhigh, p[2], f)
    Half == 1 && (f = f + h[2])
    f = muladd(nlow, p[2], f + xlow)
    f = muladd(nhigh, p[3], f)
    Half == 1 && (f = f + h[3])
    f = muladd(nlow, p[3], f)
    f = muladd(nhigh, p[4], f)
    Half == 1 && (f = f + h[4])
    f = muladd(nlow, p[4], f)
    f = muladd(nhigh, p[5], f)
    return f, rounded
end

# `first + z s(z)` with `z = f^2`, for the series `f (first + z s(z))` of an odd
# function, where `s` has the coefficients `poly`, and the limbs of `f`. The products
# with `z` here and with `f` afterwards have three limbs: with two a sine is within
# 2e-5, with three within 2e-6.
function odd_series(f::Vec{N, Float32}, poly::Tuple, first::Vec{N, Float32}) where {N}
    none = zero(f)
    flimbs = bf16_limbs3(f)
    zlimbs = bf16_limbs3(limbs_muladd(flimbs, flimbs, none))
    return limbs_muladd(bf16_limbs3(horner(zlimbs, poly)), zlimbs, first), flimbs
end

# `f + f z s(z)`: sin(f) for |f| <= pi/2 with the coefficients of the sine.
function odd_polynomial(f::Vec{N, Float32}, poly::Tuple) where {N}
    q, flimbs = odd_series(f, poly, zero(f))
    return limbs_muladd(bf16_limbs3(q), flimbs, f)
end
sin_reduced(f::Vec{N, Float32}) where {N} = odd_polynomial(f, SIN_POLY)

# `value` with the sign changed where the last bit of `bits` is set, and a NaN
# where `x` is beyond `limit` in magnitude or a NaN.
function trig_result(value::Vec{N, Float32}, bits::Vec{N, Int32}, x::Vec{N, Float32}, limit::Float32) where {N}
    beyond = vlt(bits_of(x, limit), max(both_signs(x)...))
    return ifelse(beyond, NaN32, vreinterpret(Vec{N, Float32}, bits_of(value) + (bits << 31)))
end

# The absolute error of the sines and cosines.
const SIN_ERROR = 2.5e-6

# The error of what `trig_reduce` leaves of `x` next to a zero: the first of these,
# and the second for each unit of `abs(x)`.
const REDUCED_ERROR = (5.0e-12, 6.0e-14)

# The relative error of a sine or cosine next to a zero, for `x` up to `SIN_ZERO_RANGE`
# in magnitude. Beyond that there are floats too close to a zero for it.
const SIN_ZERO_ERROR = 2.0e-3
const SIN_ZERO_RANGE = 20000.0f0

"""
    sin(x::Vec{N,Float32})

The sine of each lane, for `x` up to $(TRIG_RANGE) in magnitude. A larger `x`, an infinity
and a NaN give a NaN.

It is within $(SIN_ERROR) of its value, so it may be above one in magnitude, by up to
5e-7. The sine of a small `x` is as accurate as `x`, and a zero may be negative. Next to
another zero of the sine the relative error is within $(SIN_ZERO_ERROR) for `x` up to
$(SIN_ZERO_RANGE) in magnitude, and up to 6e-3 beyond.

The nearest multiple of pi, in five `BFloat16` limbs, is subtracted from `x`, and one
polynomial gives the sine of what is left.
"""
function Base.sin(x::Vec{N, Float32}) where {N}
    f, rounded = trig_reduce(x, Val(0))
    return trig_result(sin_reduced(f), bits_of(rounded), x, TRIG_RANGE)
end

"""
    cos(x::Vec{N,Float32})

The cosine of each lane, in the range and with the errors of
[`sin`](@ref Base.sin(::Vec{N, Float32}) where {N}). `cos(0)` is the float below one.
"""
function Base.cos(x::Vec{N, Float32}) where {N}
    f, rounded = trig_reduce(x, Val(1))
    return trig_result(sin_reduced(f), bits_of(rounded) + Int32(1), x, TRIG_RANGE)
end

"""
    sincos(x::Vec)

`(sin(x), cos(x))`.
"""
Base.sincos(x::Vec) = (sin(x), cos(x))

"""
    tan(x::Vec{N,Float32})

The tangent of each lane, `sin(x) / cos(x)`, with the range and the relative errors of
[`sin`](@ref Base.sin(::Vec{N, Float32}) where {N}) and
[`cos`](@ref Base.cos(::Vec{N, Float32}) where {N}), next to a pole too.
"""
Base.tan(x::Vec{N, Float32}) where {N} = sin(x) / cos(x)

# The largest magnitude that has a `sinpi`: from 2^22 on `ROUNDER` does not round to
# an integer.
const TRIGPI_RANGE = 4.0f6

# The relative error of `sinpi` and `cospi` next to a zero.
const SINPI_ZERO_ERROR = 2.0e-6

"""
    sinpi(x::Vec{N,Float32})

`sin(pi * x)` of each lane, within $(SIN_ERROR) of its value for `x` up to
$(TRIGPI_RANGE) in magnitude, and next to a zero within a relative $(SINPI_ZERO_ERROR).
Beyond the range the result is a NaN.
"""
Base.sinpi(x::Vec{N, Float32}) where {N} = lanes_sinpi(x, Val(0))

"""
    cospi(x::Vec{N,Float32})

`cos(pi * x)` of each lane, in the range and with the errors of
[`sinpi`](@ref Base.sinpi(::Vec{N, Float32}) where {N}). `cospi(0)` is the float below one.
"""
Base.cospi(x::Vec{N, Float32}) where {N} = lanes_sinpi(x, Val(1))

function lanes_sinpi(x::Vec{N, Float32}, ::Val{Half}) where {N, Half}
    # `n` is taken from the largest limb: from a small `x` as a whole the adder would
    # take the last places that `n` does not have.
    xhigh, xmiddle, xlow = exact_limbs3(x)
    rounded = (Half == 1 ? x - 0.5f0 : x) + ROUNDER
    n = rounded - ROUNDER
    f = xhigh - n
    Half == 1 && (f = f - 0.5f0)
    f = (f + xmiddle) + xlow
    turned = limbs_muladd(bf16_limbs3(f), vector_limbs(x, PI_LIMBS), zero(x))
    return trig_result(sin_reduced(turned), bits_of(rounded) + Int32(Half), x, TRIGPI_RANGE)
end

# --- the error function ---------------------------------------------------------------------

# erf(x) = x (c0 + z p(z)) with z = x^2 for |x| <= 1, within a relative 9.9e-8
# (degree 4, weight x z / erf(x)), and erf(2.3 + v) as a polynomial in v for
# 1 <= |x| <= 3.6, within 7.9e-7 (degree 10, weight one). The second is up to 2.5e-7
# above one next to 3.6, so a result is limited to one. Beyond 3.6 the function is
# within 3.6e-7 of one. The first piece ends at one because Horner's rule with two
# limbs loses accuracy fast where `z` is above it.
const ERF_SLOPE = 1.1283792f0
const ERF_NEAR = (-0.37612432f0, 0.11280794f0, -0.026725583f0, 0.0049319323f0, -0.0005683899f0)
const ERF_FAR = (
    0.998857f0, 0.0056954264f0, -0.013092347f0, 0.018089332f0,
    -0.016482508f0, 0.010021067f0, -0.003188223f0, -0.0006700125f0,
    0.0009663217f0, -0.00014153938f0, -5.7935715f-5,
)
const ERF_LONG = 3
const ERF_SPLIT = 1.0f0
const ERF_LIMIT = 3.6f0
const ERF_MIDDLE = 2.3f0

# The absolute error of `erf` and `erfc`.
const ERF_ERROR = 3.0e-6

"""
    IRON.erf(x)

The error function. For the `Float32` lanes of a [`Vec`](@ref), and for a number in a
kernel, it is within $(ERF_ERROR) of its value, and of a small `x` within a relative
$(ERF_ERROR) of it. It is never above one in magnitude, and exactly one from $(ERF_LIMIT)
on. A NaN gives 1 or -1, by its sign bit. A number on the host has the same
polynomials.

With SpecialFunctions loaded, its `erf` and `erfc` of a vector, and of a number in a
kernel, are IRON's.
"""
function erf(x::Real)
    u = min(abs(Float64(x)), Float64(ERF_LIMIT))
    near = u * muladd(u^2, evalpoly(u^2, ERF_NEAR), ERF_SLOPE)
    far = min(evalpoly(u - ERF_MIDDLE, ERF_FAR), 1.0)
    return oftype(float(x), copysign(u < ERF_SPLIT ? near : u < ERF_LIMIT ? far : 1.0, x))
end

"""
    IRON.erfc(x)

`1 - erf(x)` with [`IRON.erf`](@ref): within $(ERF_ERROR) of its value, and so with no
relative accuracy where it is small. It is never negative, and zero from $(ERF_LIMIT) on.
"""
erfc(x::Real) = oftype(float(x), 1 - erf(Float64(x)))

function erf(x::Vec{N, Float32}) where {N}
    u = limited_magnitude(x, ERF_LIMIT)
    q, ulimbs = odd_series(u, ERF_NEAR, typeof(x)(ERF_SLOPE))
    near = limbs_muladd(bf16_limbs3(q), ulimbs, zero(x))
    far = horner(bf16_limbs3(u - ERF_MIDDLE), ERF_FAR, Val(ERF_LONG))
    value = ifelse(vlt(bits_of(u), bits_of(x, ERF_SPLIT)), near, far)
    # Exactly one from the limit on, and no more than one below it.
    value = ifelse(vlt(bits_of(u), bits_of(x, ERF_LIMIT)), value, 1.0f0)
    return with_sign(vreinterpret(Vec{N, Float32}, min(bits_of(value), bits_of(x, 1.0f0))), x)
end
erfc(x::Vec{N, Float32}) where {N} = 1.0f0 - erf(x)

# --- powers with a float ---------------------------------------------------------------------

# What stands for the exponent of a zero, negated, and of an infinity: a power
# of two, so that it is a `BFloat16`, whose product with any `y` that is not
# tiny is beyond the range of `exp2`.
const POWER_HUGE = 1.2676506f30

# The relative error of a power with a float is within `POWER_SMALL_ERROR` and 1e-6 for
# each unit of the magnitude of `y`, and within `POWER_ERROR` for a `y` of up to 4.
const POWER_SMALL_ERROR = 1.0e-5
const POWER_ERROR = 1.2e-5

"""
    x^y

for `Float32` lanes and a float `y`, or a number `x` and lanes `y`:
`exp2(y * log2(x))`, within a relative `$(POWER_SMALL_ERROR) + 1e-6 * abs(y)` of its value.

- A result beyond the range of `Float32` is a zero or an infinity, as are the powers of
  those two. So is one next to the largest `Float32`, as `2^127.99999f0`, and those from
  2^127.5 on are off by up to 3e-6 more. Where Julia's result is subnormal it is some number
  below `floatmin(Float32)`. For a `y` that is not zero but below 1e-27 in magnitude they give a number
  between that and one.
- `x^0` is one unless `x` is negative or a NaN.
- A negative `x` gives a NaN, for a `y` that is an integer too. A power with an integer
  literal, `x^3`, is a product and has no such limit.
- A NaN in either operand gives a NaN, also in `NaN^0` and `1^NaN`. An infinite `y`
  gives an unspecified number.
"""
function Base.:^(x::Vec{N, Float32}, y::Vec{N, Float32}) where {N}
    none = zero(x)
    e, r, bits = log_split(x)
    field = bits & EXPONENT_FIELD
    exponent = ifelse(veq(field, zero(field)), -POWER_HUGE, e)
    k = Vec{N, BFloat16}(ifelse(veq(field, typeof(field)(EXPONENT_FIELD)), POWER_HUGE, exponent))
    l = limbs_muladd(bf16_limbs3(log_reduced(r)), vector_limbs(x, LOG2_E), none)
    ylimbs = bf16_limbs3(y)
    t = limbs_muladd(ylimbs, bf16_limbs3(l), none)
    t = muladd(ylimbs[1], k, muladd(ylimbs[2], k, muladd(ylimbs[3], k, t)))
    value = exp2_scaled(none, clamp(t, EXP2_RANGE...))
    # A negation makes both zeros a positive zero, so only negative numbers pass,
    # a NaN with the sign bit among them.
    value = ifelse(vlt(zero(bits), bits_of(-x)), NaN32, value)
    # The other NaNs: their bits without the sign are above those of infinity.
    # The bits of `x` as they are do for it.
    magnitude = max(bits, bits_of(y) & typemax(Int32))
    return ifelse(vlt(bits_of(x, Inf32), magnitude), NaN32, value)
end
const FloatPower = Union{Float16, BFloat16, Float32, Float64}
Base.:^(x::Vec{N, Float32}, y::FloatPower) where {N} = x^Vec{N, Float32}(y)
Base.:^(x::Real, y::Vec{N, Float32}) where {N} = Vec{N, Float32}(x)^y
Base.:^(x::Vec{N, BFloat16}, y::FloatPower) where {N} = as_float32(Base.Fix2(^, y), x)
Base.:^(x::Real, y::Vec{N, BFloat16}) where {N} = as_float32(Base.Fix1(^, x), y)

# --- hyperbolic functions --------------------------------------------------------------------

# The largest magnitude that `sinh` and `cosh` take an exponential of.
const HYPERBOLIC_LIMIT = 87.0f0

# The relative errors of `sinh` and `cosh`, and of their inverses and `atanh`.
const HYPERBOLIC_ERROR = 1.2e-5
const INVERSE_HYPERBOLIC_ERROR = 3.0e-6

"""
    sinh(x::Vec{N,Float32})

The hyperbolic sine of each lane, within a relative $(HYPERBOLIC_ERROR) of its value, for a
small `x` too. A magnitude above $(HYPERBOLIC_LIMIT), and that of a NaN, is taken as that
limit, so the result is finite.

It is `t * (1 + 1 / (t + 1)) / 2` with `t = expm1(abs(x))`.
"""
function Base.sinh(x::Vec{N, Float32}) where {N}
    t = limited_expm1(limited_magnitude(x, HYPERBOLIC_LIMIT))
    return with_sign(t * (halved(inv(t + 1.0f0)) + 0.5f0), x)
end

"""
    cosh(x::Vec{N,Float32})

The hyperbolic cosine of each lane, within a relative $(HYPERBOLIC_ERROR) of its value. A
magnitude above $(HYPERBOLIC_LIMIT), and that of a NaN, is taken as that limit, so the result
is finite.

It is `(e + 1 / e) / 2` with `e = exp(abs(x))`.
"""
function Base.cosh(x::Vec{N, Float32}) where {N}
    e = scaled_exp(limited_magnitude(x, HYPERBOLIC_LIMIT), LOG2_E)
    return halved(e) + halved(inv(e))
end

"""
    asinh(x::Vec{N,Float32})

The inverse hyperbolic sine of each lane, within a relative $(INVERSE_HYPERBOLIC_ERROR) of
its value, for a small `x` too. A NaN gives a NaN, and a magnitude beyond 1e15, infinities
included, an infinity or a NaN.

It is `log1p(a + a^2 / (1 + sqrt(1 + a^2)))` of the magnitude `a`.
"""
function Base.asinh(x::Vec{N, Float32}) where {N}
    a = abs(x)
    square = a * a
    return with_sign(log1p(a + square * inv(sqrt(square + 1.0f0) + 1.0f0)), x)
end

"""
    acosh(x::Vec{N,Float32})

The inverse hyperbolic cosine of each lane, within a relative $(INVERSE_HYPERBOLIC_ERROR)
of its value, for an `x` near one too. An `x` below one and a NaN give a NaN, and an `x`
beyond 1e15, infinity included, an infinity or a NaN.

It is `log1p(t + sqrt(t * (t + 2)))` with `t = x - 1`.
"""
function Base.acosh(x::Vec{N, Float32}) where {N}
    t = x - 1.0f0
    value = log1p(t + sqrt(t * (t + 2.0f0)))
    # A float below one has smaller bits than one has, a negative one too: the
    # formula has a number for some of those, as the product is positive again
    # below -1.
    return ifelse(vlt(bits_of(x), bits_of(x, 1.0f0)), NaN32, value)
end

"""
    atanh(x::Vec{N,Float32})

The inverse hyperbolic tangent of each lane, within a relative
$(INVERSE_HYPERBOLIC_ERROR) of its value, for a small `x` too. It is infinite at `1` and
`-1`, and a NaN beyond them and for a NaN.

It is `(log1p(x) - log1p(-x)) / 2`.
"""
function Base.atanh(x::Vec{N, Float32}) where {N}
    difference = log1p(x) - log1p(-x)
    # Half of it, by a multiply-accumulate with its limbs, which a zero survives.
    high, middle, low = bf16_limbs3(difference)
    half = typeof(high)(0.5f0)
    value = muladd(high, half, muladd(middle, half, muladd(low, half, zero(x))))
    value = ifelse(veq(bits_of(x), bits_of(x, 1.0f0)), Inf32, value)
    return ifelse(veq(bits_of(x), bits_of(x, -1.0f0)), -Inf32, value)
end

# --- inverse trigonometric functions ------------------------------------------------------------

# atan(w) = w + w z p(z) with z = w^2, for 0 <= w <= 1, within a relative 1.3e-7
# (degree 6, weight w z / atan(w)).
const ATAN_POLY = (
    -0.33332378f0, 0.19973893f0, -0.14039016f0, 0.09960882f0,
    -0.060078274f0, 0.02463381f0, -0.0047912598f0,
)

# The limits of the magnitudes that `atan` takes a quotient of, so that the reciprocal
# holds: two zeros give a zero, and an infinity the right angle.
const ATAN_RANGE = (1.0f-30, 1.0f30)

# The relative error of `atan(x)` and `asin`, and the absolute one of `atan(y, x)` and
# `acos`.
const ATAN_ERROR = 3.0e-6

"""
    atan(y::Vec{N,Float32}, x::Vec{N,Float32})

The angle of the point `(x, y)` of each lane, between `-pi` and `pi`, within $(ATAN_ERROR)
of its value. That of a NaN is unspecified.

It divides the smaller magnitude by the larger, which it takes as at least
$(ATAN_RANGE[1]), and both as at most $(ATAN_RANGE[2]). So `atan(0, 0)` is zero whatever the
signs, and the angle is off where both magnitudes are below the first limit or above
the second: `atan(1f-31, 1f-31)` is 0.1, not `pi/4`.
"""
function Base.atan(y::Vec{N, Float32}, x::Vec{N, Float32}) where {N}
    F = Vec{N, Float32}
    side, height = max(both_signs(x)...), max(both_signs(y)...)
    low, high = bits_of(x, ATAN_RANGE[1]), bits_of(x, ATAN_RANGE[2])
    small = vreinterpret(F, min(min(side, height), high))
    large = vreinterpret(F, min(max(max(side, height), low), high))
    angle = odd_polynomial(small * inv(large), ATAN_POLY)
    angle = ifelse(vlt(side, height), Float32(pi / 2) - angle, angle)
    angle = ifelse(vlt(zero(side), bits_of(-x)), Float32(pi) - angle, angle)
    return with_sign(angle, y)
end

"""
    atan(x::Vec{N,Float32})

The arctangent of each lane, within a relative $(ATAN_ERROR) of its value, for a small `x`
too. That of a NaN is unspecified.
"""
Base.atan(x::Vec{N, Float32}) where {N} = atan(x, one(x))

"""
    asin(x::Vec{N,Float32})

The arcsine of each lane, within a relative $(ATAN_ERROR) of its value, for a small `x`
too. Beyond `-1` and `1`, and for a NaN, it is a NaN.
"""
Base.asin(x::Vec{N, Float32}) where {N} = within_one(atan(x, other_leg(x)), x)

"""
    acos(x::Vec{N,Float32})

The arccosine of each lane, within $(ATAN_ERROR) of its value. Beyond `-1` and `1`, and for
a NaN, it is a NaN.
"""
Base.acos(x::Vec{N, Float32}) where {N} = within_one(atan(other_leg(x), x), x)

# `value`, or a NaN where `x` is beyond one in magnitude or a NaN.
within_one(value::Vec{N, Float32}, x::Vec{N, Float32}) where {N} =
    ifelse(vlt(bits_of(x, 1.0f0), max(both_signs(x)...)), NaN32, value)

# sqrt(1 - x^2). Each factor is summed in two steps, of which the first is exact
# where the factor is small: the adder would round an `x` next to one to the last
# place of one.
other_leg(x::Vec{N, Float32}) where {N} = sqrt(((0.5f0 - x) + 0.5f0) * ((0.5f0 + x) + 0.5f0))

# --- BFloat16 lanes and single numbers ----------------------------------------------------

for f in (
        :log, :log2, :log10, :log1p, :expm1, :sin, :cos, :tan, :sinpi, :cospi,
        :sinh, :cosh, :asinh, :acosh, :atanh, :atan, :asin, :acos,
    )
    @eval Base.$f(x::Vec{N, BFloat16}) where {N} = as_float32($f, x)
    @eval Base.Experimental.@overlay IRONMethodTable Base.$f(x::Float32) = as_lane($f, x)
end
for f in (:exp, :exp2, :exp10, :tanh, :sqrt)
    @eval Base.Experimental.@overlay IRONMethodTable Base.$f(x::Float32) = as_lane($f, x)
end
Base.Experimental.@overlay IRONMethodTable Base.FastMath.tanh_fast(x::Float32) = as_lane(Base.FastMath.tanh_fast, x)
for f in (:atan, :^)
    @eval Base.$f(x::Vec{N, BFloat16}, y::Vec{N, BFloat16}) where {N} = as_float32($f, x, y)
    @eval Base.Experimental.@overlay IRONMethodTable Base.$f(x::Float32, y::Float32) = as_lane($f, x, y)
end
for f in (:erf, :erfc)
    @eval $f(x::Vec{N, BFloat16}) where {N} = as_float32($f, x)
    @eval Base.Experimental.@overlay IRONMethodTable $f(x::Float32) = as_lane($f, x)
end

# What BFloat16s has no method for, which computes these as a `Float32`.
for f in (:(Base.sinpi), :(Base.cospi), :erf, :erfc)
    @eval Base.Experimental.@overlay IRONMethodTable $f(x::BFloat16) = BFloat16($f(Float32(x)))
end
Base.Experimental.@overlay IRONMethodTable Base.atan(y::BFloat16, x::BFloat16) = BFloat16(atan(Float32(y), Float32(x)))
Base.Experimental.@overlay IRONMethodTable Base.sincos(x::Union{Float32, BFloat16}) = (sin(x), cos(x))
