# The functions that `BFloat16` lanes have forms of their own for: `exp`, `exp2`, `log`,
# `tanh`, `logistic`, and NNlib's `swish` and `gelu_tanh`. "Short" is this type here.
#
# A `BFloat16` has eight significant bits, so these need products of one limb each, but
# for the last steps of some polynomials. The results are within one unit in the last
# place. One instruction multiplies 32 lanes as well as 16, so both are taken. The
# polynomials are as in `transcendental.jl`.
const ShortLanes = Union{Vec{16, BFloat16}, Vec{32, BFloat16}}

widened(x::Vec{N, BFloat16}) where {N} = Vec{N, Float32}(x)

# `x` between `low` and `high`, which are `BFloat16`s: the unit compares those lanes,
# which it does not for `Float32`.
short_limited(x::ShortLanes, low::Float32, high::Float32) =
    min(max(x, bf16_constant(x, low)), bf16_constant(x, high))

# The two limbs of `x`, as `bf16_limbs` gives them, but with a multiply-accumulate in
# place of the difference, which takes the unit's adder two instructions for 32 lanes.
function short_limbs(x::Vec{N, Float32}) where {N}
    high = Vec{N, BFloat16}(x)
    return high, Vec{N, BFloat16}(bf16_muladd(high, bf16_constant(x, -1.0f0), x))
end

# `x * y`, with `y` in two limbs.
function short_scaled(x::ShortLanes, y::Vec{N, Float32}) where {N}
    high, low = short_limbs(y)
    return bf16_muladd(low, x, bf16_muladd(high, x, zero(y)))
end

# The polynomial with the coefficients `c`, from the highest down, by Horner's rule, of
# the variable `f`, which is one limb.
short_horner(f::Vec{N, BFloat16}, c::Tuple) where {N} =
    short_steps(bf16_muladd(f, bf16_constant(f, c[1]), zero(Vec{N, Float32}) + c[2]), f, Base.tail(Base.tail(c)))
short_steps(p, f, c::Tuple{}) = p
short_steps(p, f, c::Tuple) = short_steps(bf16_muladd(typeof(f)(p), f, zero(p) + c[1]), f, Base.tail(c))

# A step of it, `p * (f + low) + c`, with both factors in two limbs.
function short_step(p::Vec{N, Float32}, f::Vec{N, BFloat16}, low::Vec{N, BFloat16}, c::Float32) where {N}
    phigh, plow = short_limbs(p)
    return bf16_muladd(plow, f, bf16_muladd(phigh, low, bf16_muladd(phigh, f, zero(p) + c)))
end

# The polynomial of `x` with the coefficients `c`. The last two steps, which make most of
# the result, have two limbs.
function short_polynomial(x::Vec{N, Float32}, c::Tuple) where {N}
    f, low = short_limbs(x)
    p = short_horner(f, Base.front(Base.front(c)))
    return short_step(short_step(p, f, low, c[end - 1]), f, low, c[end])
end

# `k` and `2^f` with `y = k + f`, for the nearest integer `k` to `y`, a `BFloat16`:
# the polynomial is that of `exp2_scaled`.
function short_exp2(y::Vec{N, Float32}) where {N}
    B = Vec{N, BFloat16}
    k = B((y + ROUNDER) - ROUNDER)
    f = B(bf16_muladd(k, bf16_constant(y, -1.0f0), y))
    return k, short_horner(f, EXP2_POLY)
end

# `2^k * x`, rounded, for integers `k`: `k` is added to the exponent, which begins at
# bit 7 of a `BFloat16`, and `128k + ROUNDER` has `128k` in its low 16 bits. That is
# wrong for an `x` of zero with another `k` than zero, which no caller has.
function with_exponent(k::ShortLanes, x::Vec{N, Float32}) where {N}
    I = Vec{N, Int16}
    exponent = bf16_muladd(k, bf16_constant(x, 128.0f0), zero(x) + ROUNDER)
    bits = vreinterpret(I, Vec{N, BFloat16}(x)) + (vreinterpret(Vec{N, Int32}, exponent) % Int16)
    return vreinterpret(Vec{N, BFloat16}, bits)
end

# `x` where it is positive infinity or a NaN, and `value` elsewhere, for negative infinity too.
unless_infinite(value::V, x::V) where {V <: ShortLanes} = vselect(x < bf16_constant(x, Inf32), value, x)

# `x * log2(e)`, the exponent of two for `exp(x)`.
function base2_exponent(x::Vec{N, BFloat16}) where {N}
    none = zero(Vec{N, Float32})
    e1, e2, e3 = vector_limbs(none, LOG2_E)
    return bf16_muladd(x, e1, bf16_muladd(x, e2, bf16_muladd(x, e3, none)))
end

Base.exp(x::ShortLanes) = with_exponent(short_exp2(base2_exponent(short_limited(x, EXP_RANGE...)))...)
Base.exp2(x::ShortLanes) = with_exponent(short_exp2(widened(short_limited(x, EXP2_RANGE...)))...)

# tanh(x) = x p(x^2 - 5) up to the limit, from which on it rounds to one.
const SHORT_TANH_LIMIT = 3.484375f0
const SHORT_TANH_MIDDLE = 5.0f0
const SHORT_TANH_POLY = (
    -2.8684735f-7,
    4.3743044f-6, -1.905245f-5, 3.5396148f-5, -0.00048473635f0,
    0.005175456f0, -0.039892215f0, 0.43689278f0,
)
function Base.tanh(x::ShortLanes)
    x = short_limited(x, -SHORT_TANH_LIMIT, SHORT_TANH_LIMIT)
    return typeof(x)(short_scaled(x, short_polynomial(short_square(x, -SHORT_TANH_MIDDLE), SHORT_TANH_POLY)))
end

# x^2 + c
short_square(x::Vec{N, BFloat16}, c::Float32) where {N} = bf16_muladd(x, x, zero(Vec{N, Float32}) + c)

# 1 / (1 + exp(-x)) is exp(min(x, 0)) h(|x|) with h(a) = 1 / (1 + exp(-a)), so that it
# is as accurate where it is small. h is a polynomial of `a - middle`, up to the
# limit from which on it is one.
const SHORT_LOGISTIC_LIMIT = 7.0f0
const SHORT_LOGISTIC_MIDDLE = 3.0f0
const SHORT_LOGISTIC_POLY = (
    3.6478043f-5,
    -0.00020578002f0, -0.00046917464f0, 0.0061483947f0,
    -0.021426033f0, 0.04435438f0, 0.95300305f0,
)

# `k` and `l` with `2^k * l` the logistic function of `x`, for `y` with
# `2^y = exp(min(x, 0))` and `p` the polynomial for `h` of `a`, the magnitude of `x`.
function logistic_parts(y::Vec{N, Float32}, a::Vec{N, BFloat16}, middle::Float32, p::Tuple) where {N}
    k, power = short_exp2(y)
    phigh, plow = short_limbs(power)
    h = short_polynomial(Vec{N, Float32}(a) - middle, p)
    hhigh, hlow = short_limbs(h)
    return k, bf16_muladd(plow, hhigh, bf16_muladd(phigh, hlow, bf16_muladd(phigh, hhigh, zero(y))))
end
function logistic_parts(x::ShortLanes)
    y = base2_exponent(short_limited(x, -LOGISTIC_LIMIT, 0.0f0))
    a = min(max(x, -x), bf16_constant(x, SHORT_LOGISTIC_LIMIT))
    return logistic_parts(y, a, SHORT_LOGISTIC_MIDDLE, SHORT_LOGISTIC_POLY)
end
logistic(x::ShortLanes) = with_exponent(logistic_parts(x)...)

# `x * logistic(x)`, rounded once.
function swish(x::ShortLanes)
    k, l = logistic_parts(x)
    return unless_infinite(with_exponent(k, short_scaled(max(x, bf16_constant(x, -LOGISTIC_LIMIT)), l)), x)
end

# `x * (1 + tanh(sqrt(2/pi) * (x + 0.044715x^3))) / 2`, rounded once. It is `x` times the
# logistic function of `u` with `exp(u) = 2^v` and `v = x * (c + d * x^2)`. From an `x` of 3.5
# on that function is one, and `x` below -10, where the result is -1e-37, is taken as -10.
# The polynomial is for `1 / (1 + 2^-a)` with `a` the magnitude of `v`: there is no `u`
# to take one of.
const SHORT_GELU_RANGE = (-10.0f0, 3.5f0)
const SHORT_GELU_C = sqrt(8 / big(pi)) / log(big(2))
const SHORT_GELU_LIMBS = constant_limbs(SHORT_GELU_C, 2)
const SHORT_GELU_CUBE = constant_limbs(SHORT_GELU_C * big"0.044715", 2)
const SHORT_GELU_LIMIT = 10.0f0
const SHORT_GELU_MIDDLE = 4.0f0
const SHORT_GELU_POLY = (
    4.172325f-6,
    -4.12399f-5, -5.1689007f-5, 0.0021576649f0,
    -0.012334687f0, 0.0381561f0, 0.9416948f0,
)
function gelu_tanh(x::ShortLanes)
    limited = max(x, bf16_constant(x, SHORT_GELU_RANGE[1]))
    near = min(limited, bf16_constant(x, SHORT_GELU_RANGE[2]))
    none = zero(widened(x))
    high, low = short_limbs(bf16_muladd(near, near, none))
    c, d = vector_limbs(none, SHORT_GELU_LIMBS), vector_limbs(none, SHORT_GELU_CUBE)
    # c + d x^2, the larger part of `c` last.
    slope = bf16_muladd(high, d[1], bf16_muladd(low, d[1], bf16_muladd(high, d[2], widened(c[2])))) + widened(c[1])
    y = short_scaled(near, slope)
    v = typeof(x)(y)
    a = min(max(v, -v), bf16_constant(x, SHORT_GELU_LIMIT))
    k, l = logistic_parts(negative_part(y), a, SHORT_GELU_MIDDLE, SHORT_GELU_POLY)
    return unless_infinite(with_exponent(k, short_scaled(limited, l)), x)
end

# `min(y, 0)`: a negative float is a negative integer.
negative_part(y::Vec{N, Float32}) where {N} =
    vreinterpret(Vec{N, Float32}, min(vreinterpret(Vec{N, Int32}, y), zero(Vec{N, Int32})))

# log(1 + r) = r + r^2 u(r) for r in [sqrt(1/2) - 1, sqrt(2) - 1], within a
# relative 6.1e-5 (degree 3, weight r^2 / log(1 + r)).
const SHORT_LOG_POLY = (0.17871094f0, -0.27004477f0, 0.33569735f0, -0.4995304f0)

# The bits of the smallest `m`, 0.7109375, and the sign and exponent of a `BFloat16`.
const SHORT_LOG_LOW = 0x3f36 % Int16
const SHORT_EXPONENT = 0xff80 % Int16
const LN2_OVER_128 = constant_limbs(log(big(2)) / 128, 2)

# log(x) = k log(2) + log(1 + r) for `x = 2^k * (1 + r)`.
function Base.log(x::ShortLanes)
    B, I, none = typeof(x), Vec{lanes(typeof(x)), Int16}, zero(widened(x))
    bits = vreinterpret(I, x)
    # `r` is a `BFloat16`, and so is `128k`, which is what the exponent is in the bits.
    exponent = (bits - SHORT_LOG_LOW) & SHORT_EXPONENT
    k, r = B(exponent), widened(vreinterpret(B, bits - exponent)) - 1.0f0
    f = B(r)
    u = short_horner(f, (SHORT_LOG_POLY..., 0.0f0))
    l = bf16_muladd(B(u), f, r)
    step = vector_limbs(none, LN2_OVER_128)
    value = unless_infinite(B(bf16_muladd(k, step[1], bf16_muladd(k, step[2], l))), x)
    # Zero and subnormal numbers count as zero; what is below them has no logarithm.
    least = floatmin(Float32)
    value = vselect(x < bf16_constant(x, least), bf16_constant(x, -Inf32), value)
    return vselect(x <= bf16_constant(x, -least), bf16_constant(x, NaN32), value)
end
