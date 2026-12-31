# The functions that `BFloat16` lanes have forms of their own for: `exp`, `exp2`, `exp10`,
# `log`, `tanh`, `sinpi`, `cospi`, `logistic`, and NNlib's `swish` and `gelu_tanh`. "Short"
# is this type here.
#
# A `BFloat16` has eight significant bits, so these need products of one limb each, but
# for the last steps of some polynomials. The results are within one unit in the last
# place. One instruction multiplies 32 lanes as well as 16, so both are taken. The
# polynomials are as in `transcendental.jl`.
const ShortLanes = Union{Vec{16, BFloat16}, Vec{32, BFloat16}}

widened(x::Vec{N, BFloat16}) where {N} = Vec{N, Float32}(x)

# `x` between `low` and `high`, which are `BFloat16`s: the unit compares those lanes,
# which it does not for `Float32`.
short_limited(x::ShortLanes, low::Float32, high::Float32) = clamp(x, BFloat16(low), BFloat16(high))

# The two limbs of `x`, as `bf16_limbs` gives them, but with a multiply-accumulate in
# place of the difference, which takes the unit's adder two instructions for 32 lanes.
function short_limbs(x::Vec{N, Float32}) where {N}
    high = Vec{N, BFloat16}(x)
    return high, Vec{N, BFloat16}(muladd(high, typeof(high)(-1.0f0), x))
end

# `x * y`, with `y` in two limbs.
function short_scaled(x::ShortLanes, y::Vec{N, Float32}) where {N}
    high, low = short_limbs(y)
    return muladd(low, x, muladd(high, x, zero(y)))
end

"""
    evalpoly(x::Vec{N,BFloat16}, c::Tuple{Float32,Float32,Vararg{Float32}})

The polynomial of each lane with the coefficients `c`, from the lowest up, all of them
`Float32`, in `Float32` lanes. Each step is one multiply-accumulate: it adds in `Float32`, and rounds the last
coefficient and what the steps before gave to `BFloat16` for the product. For more
accuracy, convert `x` to `Float32` lanes.
"""
function Base.evalpoly(x::Vec{N, BFloat16}, c::Tuple{Float32, Float32, Vararg{Float32}}) where {N}
    c, top = Base.front(c), typeof(x)(last(c))
    return short_steps(muladd(x, top, Vec{N, Float32}(last(c))), x, Base.front(c))
end
short_steps(p, x, c::Tuple{}) = p
short_steps(p, x, c::Tuple) = short_steps(muladd(typeof(x)(p), x, typeof(p)(last(c))), x, Base.front(c))

# A step of Horner's rule, `p * (f + low) + c`, with both factors in two limbs.
function short_step(p::Vec{N, Float32}, f::Vec{N, BFloat16}, low::Vec{N, BFloat16}, c::Float32) where {N}
    phigh, plow = short_limbs(p)
    return muladd(plow, f, muladd(phigh, low, muladd(phigh, f, typeof(p)(c))))
end

# The polynomial of `x` with the coefficients `c`. The last two steps, which make most of
# the result, have two limbs.
function short_polynomial(x::Vec{N, Float32}, c::Tuple) where {N}
    f, low = short_limbs(x)
    p = evalpoly(f, Base.tail(Base.tail(c)))
    return short_step(short_step(p, f, low, c[2]), f, low, c[1])
end

# `k` and `2^f` with `y = k + f`, for the nearest integer `k` to `y`, a `BFloat16`:
# the polynomial is that of `exp2_scaled`.
function short_exp2(y::Vec{N, Float32}) where {N}
    B = Vec{N, BFloat16}
    k = B((y + ROUNDER) - ROUNDER)
    f = B(muladd(k, B(-1.0f0), y))
    return k, evalpoly(f, EXP2_POLY)
end

# `2^k * x`, rounded, for integers `k`: `k` is added to the exponent, which begins at
# bit 7 of a `BFloat16`, and `128k + ROUNDER` has `128k` in its low 16 bits. That is
# wrong for an `x` of zero with another `k` than zero, which no caller has.
function with_exponent(k::ShortLanes, x::Vec{N, Float32}) where {N}
    I = Vec{N, Int16}
    exponent = muladd(k, typeof(k)(128.0f0), Vec{N, Float32}(ROUNDER))
    bits = vreinterpret(I, Vec{N, BFloat16}(x)) + (vreinterpret(Vec{N, Int32}, exponent) % Int16)
    return vreinterpret(Vec{N, BFloat16}, bits)
end

# `x` where it is positive infinity or a NaN, and `value` elsewhere, for negative infinity too.
unless_infinite(value::V, x::V) where {V <: ShortLanes} = vselect(x < V(Inf), value, x)

# `x * log2(b)`, the exponent of two for `b^x`, with the limbs of the logarithm.
function base2_exponent(x::Vec{N, BFloat16}, limbs = LOG2_E) where {N}
    none = zero(Vec{N, Float32})
    e1, e2, e3 = vector_limbs(none, limbs)
    return muladd(x, e1, muladd(x, e2, muladd(x, e3, none)))
end

Base.exp(x::ShortLanes) = with_exponent(short_exp2(base2_exponent(short_limited(x, EXP_RANGE...)))...)
Base.exp2(x::ShortLanes) = with_exponent(short_exp2(widened(short_limited(x, EXP2_RANGE...)))...)
Base.exp10(x::ShortLanes) = with_exponent(short_exp2(base2_exponent(short_limited(x, EXP10_RANGE...), LOG2_10))...)

# tanh(x) = x p(x^2 - 5) up to the limit, from which on it rounds to one.
const SHORT_TANH_LIMIT = 3.484375f0
const SHORT_TANH_MIDDLE = 5.0f0
const SHORT_TANH_POLY = (
    0.43689278f0, -0.039892215f0, 0.005175456f0, -0.0004847363f0,
    3.5396148f-5, -1.9052452f-5, 4.374305f-6, -2.8684735f-7,
)
function Base.tanh(x::ShortLanes)
    x = short_limited(x, -SHORT_TANH_LIMIT, SHORT_TANH_LIMIT)
    return typeof(x)(short_scaled(x, short_polynomial(short_square(x, -SHORT_TANH_MIDDLE), SHORT_TANH_POLY)))
end

# x^2 + c
short_square(x::Vec{N, BFloat16}, c::Float32) where {N} = muladd(x, x, Vec{N, Float32}(c))

# sin(pi f) = f p(f^2) for |f| <= 1/2, within a relative 1.2e-4 (degree 2).
const SHORT_SINPI_POLY = (3.1412854f0, -5.1462893f0, 2.328125f0)
Base.sinpi(x::ShortLanes) = short_sinpi(x, Val(0))
Base.cospi(x::ShortLanes) = short_sinpi(x, Val(1))

# sin(pi (x + half / 2)) with `half` zero or one, as `lanes_sinpi` has it.
function short_sinpi(x::ShortLanes, ::Val{Half}) where {Half}
    B, I = typeof(x), Vec{lanes(typeof(x)), Int16}
    # From 256 on every `BFloat16` is an even integer.
    near = widened(short_limited(x, -256.0f0, 256.0f0))
    rounded = (Half == 1 ? near - 0.5f0 : near) + ROUNDER
    f = near - (rounded - ROUNDER)
    f = B(Half == 1 ? f - 0.5f0 : f)
    square, low = short_limbs(short_square(f, 0.0f0))
    p = short_step(evalpoly(square, Base.tail(SHORT_SINPI_POLY)), square, low, first(SHORT_SINPI_POLY))
    # The sign changes where the integer, the last places of `rounded`, is odd.
    odd = vreinterpret(Vec{lanes(B), Int32}, rounded) + Int32(Half)
    # `x * 0` is a NaN for an infinity and a NaN, and zero otherwise.
    value = B(muladd(x, zero(x), short_scaled(f, p)))
    return vreinterpret(B, vreinterpret(I, value) + last_bit_as_sign(odd))
end

# The last bit of each lane as the sign bit of an `Int16`. The unit shifts 16 lanes of 32
# bits and 32 lanes of 16 bits.
last_bit_as_sign(x::Vec{16, Int32}) = (x << 15) % Int16
last_bit_as_sign(x::Vec{32, Int32}) = (x % Int16) << 15

# 1 / (1 + exp(-x)) is exp(min(x, 0)) h(|x|) with h(a) = 1 / (1 + exp(-a)), so that it
# is as accurate where it is small. h is a polynomial of `a - middle`, up to the
# limit from which on it is one.
const SHORT_LOGISTIC_LIMIT = 7.0f0
const SHORT_LOGISTIC_MIDDLE = 3.0f0
const SHORT_LOGISTIC_POLY = (
    0.95300305f0, 0.04435438f0, -0.021426033f0, 0.0061483947f0,
    -0.00046917464f0, -0.00020578002f0, 3.6478043f-5,
)

# `k` and `l` with `2^k * l` the logistic function of `x`, for `y` with
# `2^y = exp(min(x, 0))` and `p` the polynomial for `h` of `a`, the magnitude of `x`.
function logistic_parts(y::Vec{N, Float32}, a::Vec{N, BFloat16}, middle::Float32, p::Tuple) where {N}
    k, power = short_exp2(y)
    phigh, plow = short_limbs(power)
    h = short_polynomial(Vec{N, Float32}(a) - middle, p)
    hhigh, hlow = short_limbs(h)
    return k, muladd(plow, hhigh, muladd(phigh, hlow, muladd(phigh, hhigh, zero(y))))
end
function logistic_parts(x::ShortLanes)
    y = base2_exponent(short_limited(x, -LOGISTIC_LIMIT, 0.0f0))
    a = min(max(x, -x), BFloat16(SHORT_LOGISTIC_LIMIT))
    return logistic_parts(y, a, SHORT_LOGISTIC_MIDDLE, SHORT_LOGISTIC_POLY)
end
logistic(x::ShortLanes) = with_exponent(logistic_parts(x)...)

# `x * logistic(x)`, rounded once.
function swish(x::ShortLanes)
    k, l = logistic_parts(x)
    return unless_infinite(with_exponent(k, short_scaled(max(x, BFloat16(-LOGISTIC_LIMIT)), l)), x)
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
    0.94169825f0, 0.038153812f0, -0.012337234f0, 0.0021583291f0,
    -5.1487365f-5, -4.128244f-5, 4.172325f-6,
)
function gelu_tanh(x::ShortLanes)
    limited = max(x, BFloat16(SHORT_GELU_RANGE[1]))
    near = min(limited, BFloat16(SHORT_GELU_RANGE[2]))
    none = zero(widened(x))
    high, low = short_limbs(muladd(near, near, none))
    c, d = vector_limbs(none, SHORT_GELU_LIMBS), vector_limbs(none, SHORT_GELU_CUBE)
    # c + d x^2, the larger part of `c` last.
    slope = muladd(high, d[1], muladd(low, d[1], muladd(high, d[2], widened(c[2])))) + widened(c[1])
    y = short_scaled(near, slope)
    v = typeof(x)(y)
    a = min(max(v, -v), BFloat16(SHORT_GELU_LIMIT))
    k, l = logistic_parts(negative_part(y), a, SHORT_GELU_MIDDLE, SHORT_GELU_POLY)
    return unless_infinite(with_exponent(k, short_scaled(limited, l)), x)
end

# `min(y, 0)`: a negative float is a negative integer.
negative_part(y::Vec{N, Float32}) where {N} =
    vreinterpret(Vec{N, Float32}, min(vreinterpret(Vec{N, Int32}, y), zero(Vec{N, Int32})))

# log(1 + r) = r + r^2 u(r) for r in [sqrt(1/2) - 1, sqrt(2) - 1], within a
# relative 6.1e-5 (degree 3, weight r^2 / log(1 + r)).
const SHORT_LOG_POLY = (-0.4995304f0, 0.33569735f0, -0.27004477f0, 0.17871094f0)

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
    u = evalpoly(f, (0.0f0, SHORT_LOG_POLY...))
    l = muladd(B(u), f, r)
    step = vector_limbs(none, LN2_OVER_128)
    value = unless_infinite(B(muladd(k, step[1], muladd(k, step[2], l))), x)
    # Zero and subnormal numbers count as zero; what is below them has no logarithm.
    least = floatmin(Float32)
    value = vselect(x < B(least), B(-Inf), value)
    return vselect(x <= B(-least), B(NaN), value)
end
