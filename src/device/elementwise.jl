# What generic Julia code calls on numbers, for the lanes of a `Vec`: signs,
# powers, comparisons and `ifelse`, rounding, roots, and the functions built on
# `exp`. A function fused into a product is such code, called with `Vec`s.
#
# Few of these are an instruction of the vector unit. The others are made of what
# the unit has, in the ways `vec.jl` makes its product and `exp` of `Float32`
# lanes: the bits of a float as integer lanes, and `BFloat16` multiply-accumulates.

# The floats whose lanes the vector unit computes with.
const UnitFloat = Union{Float32, Core.BFloat16}

# The element type of the lanes that an operand, a vector or a number, has or fills.
lane_type(::Vec{N, T}) where {N, T} = T
lane_type(x::Number) = typeof(x)

# The signed integer as wide as `T`, whose lanes hold the bits of lanes of `T`.
lane_bits(::Type{Float32}) = Int32
lane_bits(::Type{Core.BFloat16}) = Int16

# `vrejected(Vec{N,T}, Val(why))` stops the compilation of its kernel with the
# message `why`: what a method for `Vec`s is when the vector unit cannot do what
# it was asked for, so that the kernel's author is told what and why.
@intrinsic vrejected(::Type{V}, why::Val)::V where {V <: Vec}

# --- signs ---------------------------------------------------------------------------
#
# The sign of a float is one bit, but these are not operations on the bits of the
# lanes: the core compiler recognizes those as the float operations they are, and
# has no vector instruction for any of them (it cannot compile a negation, a
# magnitude or a `copysign` of a float vector). The negation is the vector unit's
# own, of an accumulator. The others order the bits of a lane and of its negation
# as integers, of which the larger is the magnitude and the smaller its negation.

@intrinsic vneg(a::Vec{N, T})::Vec{N, T} where {N, T <: AbstractFloat}

Base.:+(a::Vec) = a
Base.:-(a::Vec{N, T}) where {N, T <: AbstractFloat} = vneg(a)
Base.:-(a::Vec{N, T}) where {N, T <: Integer} = zero(a) - a

# The bits of `a` and of `-a`, as integer lanes.
@inline function both_signs(a::Vec{N, T}) where {N, T <: UnitFloat}
    I = Vec{N, lane_bits(T)}
    return vreinterpret(I, a), vreinterpret(I, -a)
end

# `magnitude`, which is not negative, with the sign of `x`.
@inline function with_sign(magnitude::Vec{N, T}, x::Vec{N, T}) where {N, T <: UnitFloat}
    I = Vec{N, lane_bits(T)}
    positive, negative = both_signs(magnitude)
    return vreinterpret(Vec{N, T}, vselect(vlt(vreinterpret(I, x), zero(I)), negative, positive))
end

"""
    -v
    abs(v::Vec)
    copysign(v, w)
    sign(v)

The negation and the magnitude of each lane, the magnitude of `v` with the sign
of `w`, and the sign of each lane as `-1`, `0` or `1`.

Of float lanes the negation is an instruction of the vector unit, for 16 lanes
of `Float32` and 16 or 32 of `BFloat16`. It is exact for all but two kinds of
numbers: a zero of either sign gives a positive zero, and a subnormal number a
zero, as in the unit's other arithmetic. The magnitude is the larger of the bits
of a lane and of its negation, taken as integers, and `copysign` selects between
the two by the sign bit of `w`; both keep a NaN one, and neither gives a negative
zero. `sign` keeps a zero as it is. Of `Float32` lanes it gives a NaN as `1` or
`-1`, by its sign bit.

For signed integer lanes `abs(v)` is `max(v, -v)` and `sign(v)` is `v` limited to
`-1:1`, for the vectors that have `max` and `min`; like on the host, the smallest
integer is its own magnitude.
"""
@inline Base.abs(a::Vec{N, T}) where {N, T <: UnitFloat} = vreinterpret(Vec{N, T}, max(both_signs(a)...))
@inline Base.abs(a::Vec{N, T}) where {N, T <: Signed} = (a = ordered_lanes(a, Val(:abs)); max(a, -a))
Base.abs(a::Vec{N, T}) where {N, T <: Unsigned} = a

@inline function Base.copysign(a::Vec{N, T}, b::Vec{N, T}) where {N, T <: UnitFloat}
    I = Vec{N, lane_bits(T)}
    one_sign, other_sign = both_signs(a)
    negative = vlt(vreinterpret(I, b), zero(I))
    return vreinterpret(Vec{N, T}, vselect(negative, min(one_sign, other_sign), max(one_sign, other_sign)))
end
Base.copysign(a::Vec{N, T}, b::Real) where {N, T <: UnitFloat} = copysign(a, Vec{N, T}(b))

@inline Base.sign(a::Vec{N, T}) where {N, T <: Signed} =
    min(max(ordered_lanes(a, Val(:sign)), Vec{N, T}(-1)), Vec{N, T}(1))
@inline Base.sign(a::Vec{N, T}) where {N, T <: Unsigned} = min(ordered_lanes(a, Val(:sign)), Vec{N, T}(1))

# The integer vectors, as (bits, lanes), whose largest and smallest lanes are
# instructions of the vector unit. For other vectors `max` and `min` are left to
# the core compiler, which recognizes a magnitude and a sign made of them and has
# no code for either.
const ORDERED_VECTORS = ((8, 64), (16, 32), (16, 64), (32, 16))

# `a`, if `f` of its integer lanes compiles; a kernel with another is rejected.
@generated function ordered_lanes(a::Vec{N, T}, ::Val{f}) where {N, T, f}
    inline = Expr(:meta, :inline)
    (bitwidth(T), N) in ORDERED_VECTORS && return Expr(:block, inline, :(return a))
    shapes = join(("$n lanes of $b bits" for (b, n) in ORDERED_VECTORS), ", ")
    why = "`$f` does not compile for Vec{$N, $T}: of integers, the vector unit has it for $shapes"
    return Expr(:block, inline, :(return vrejected(Vec{N, T}, Val(Symbol($why)))))
end
@inline function Base.sign(a::Vec{N, Core.BFloat16}) where {N}
    none, unit = zero(a), one(a)
    return ifelse(a < none, -unit, ifelse(none < a, unit, a))
end
# `Float32` lanes do not compare; the integers that are ordered like them do.
@inline function Base.sign(a::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    order = float_order(a)
    result = vselect(vlt(order, zero(I)), I(reinterpret(Int32, -1.0f0)), vreinterpret(I, a))
    result = vselect(vlt(zero(I), order), I(reinterpret(Int32, 1.0f0)), result)
    return vreinterpret(Vec{N, Float32}, result)
end

# --- comparisons and selection ----------------------------------------------------------

@intrinsic vle(a::Vec{N, T}, b::Vec{N, T})::Vec{N, Bool} where {N, T}
@intrinsic vne(a::Vec{N, T}, b::Vec{N, T})::Vec{N, Bool} where {N, T}

"""
    v < w,  v <= w,  v > w,  v >= w,  v == w,  v != w
    ifelse(mask, v, w)

The comparison of each lane of `v` with that of `w`, as the `Vec{N,Bool}` that
[`vlt`](@ref) and `veq` give, and the lanes of `v` where `mask` holds and those of
`w` elsewhere, as [`vselect`](@ref) gives. An operand may be a number, which is
compared with or selected into every lane. Generic code that says
`ifelse(x > 0, x, y)` so runs on the lanes of a vector; a `Vec{N,Bool}` is for
`ifelse` and `vselect` only, and has no `!`, `&` or `|`.

Integer lanes compare at 32 or 64 lanes of 16 bits and 16 of 32 (`==` and `!=`
also at 16 lanes of 16 bits and 32 of 32), and `BFloat16` lanes at 16 or 32, as
numbers: negative zero equals zero, and a NaN is neither less than nor equal to
anything. There is no `!=` of `BFloat16` lanes, which the unit would give as
false for a NaN; `ifelse(v == w, b, a)` selects by it.

The unit does not compare `Float32` lanes. Sixteen of them are compared as the
integers that are ordered like them (see [`reduce_lanes`](@ref)) and selected as
their bits. The two zeros are equal; a NaN is ordered by its bits, above
infinity or below negative infinity, and is equal to a NaN of the same bits.
"""
Base.:<(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vlt(a, b)
Base.:<=(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vle(a, b)
Base.:(==)(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = veq(a, b)
Base.:!=(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vne(a, b)
# A signed integer and an unsigned one have a common type that is unsigned, in which
# a negative number is a large one: the host compares them as numbers instead.
signs_differ(@nospecialize(T), @nospecialize(S)) =
    promote_type(T, S) <: Unsigned && (T <: Signed || S <: Signed)
const SIGNS_DIFFER = Val(
    Symbol(
        "a signed and an unsigned integer are compared as numbers on the host, and lanes \
        would compare them as unsigned: convert one to the type of the other, as in `x < y % Int32`"
    )
)
for op in (:<, :<=, :(==), :!=)
    @eval begin
        @inline Base.$op(a::Vec{N, Float32}, b::Vec{N, Float32}) where {N} = $op(float_order(a), float_order(b))
        @inline function Base.$op(a::Vec{N, T}, b::Vec{N, S}) where {N, T, S}
            signs_differ(T, S) && return vrejected(Vec{N, Bool}, SIGNS_DIFFER)
            V = Vec{N, lanes_type(T, S)}
            return $op(V(a), V(b))
        end
        @inline function Base.$op(a::Vec{N, T}, b::Number) where {N, T}
            signs_differ(T, typeof(b)) && return vrejected(Vec{N, Bool}, SIGNS_DIFFER)
            V = Vec{N, lanes_type(T, typeof(b))}
            return $op(V(a), V(b))
        end
        @inline function Base.$op(a::Number, b::Vec{N, T}) where {N, T}
            signs_differ(typeof(a), T) && return vrejected(Vec{N, Bool}, SIGNS_DIFFER)
            V = Vec{N, lanes_type(typeof(a), T)}
            return $op(V(a), V(b))
        end
    end
end

Base.ifelse(mask::Vec{N, Bool}, a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vselect(mask, a, b)
@inline function Base.ifelse(mask::Vec{N, Bool}, a::Vec{N, Float32}, b::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    return vreinterpret(Vec{N, Float32}, vselect(mask, vreinterpret(I, a), vreinterpret(I, b)))
end
@inline function Base.ifelse(mask::Vec{N, Bool}, a::Union{Vec{N}, Number}, b::Union{Vec{N}, Number}) where {N}
    V = Vec{N, lanes_type(lane_type(a), lane_type(b))}
    return ifelse(mask, V(a), V(b))
end

"""
    clamp(v::Vec, low, high)
    clamp(v::Vec, T)

The lanes of `v` limited to `low` and `high`, which are vectors or numbers:
`min(max(v, low), high)`. With a signed integer type `T` narrower than the signed
lanes of `v`, the lanes limited to the range of `T` and converted to it, which is
[`vsrs`](@ref) without a shift and makes the core round as one with a `vsrs`
does.
"""
Base.clamp(v::Vec, low, high) = min(max(v, low), high)
Base.clamp(v::Vec{N, S}, ::Type{T}) where {N, S <: Signed, T <: Signed} = vsrs(Vec{N, T}, v, Int32(0))

# --- what generic code asks of a number ---------------------------------------------

Base.convert(::Type{Vec{N, T}}, x::Number) where {N, T} = Vec{N, T}(x)
Base.float(v::Vec{N, T}) where {N, T <: AbstractFloat} = v

# Integer operations with a number, which is taken to the lanes' type the way
# `rem` takes it, as a mask is meant.
for op in (:&, :|, :xor)
    @eval begin
        Base.$op(a::Vec{N, T}, b::Integer) where {N, T <: Integer} = $op(a, Vec{N, T}(b % T))
        Base.$op(a::Integer, b::Vec{N, T}) where {N, T <: Integer} = $op(Vec{N, T}(a % T), b)
    end
end
Base.:~(a::Vec{N, T}) where {N, T <: Integer} = xor(a, Vec{N, T}(~zero(T)))

"""
    rem(v::Vec{N,S}, T)
    v % T

The integer lanes of `v` as lanes of the integer type `T`, with the bits that fit:
extended with the sign of `S` to a wider type, and cut off for a narrower one. In a
core that has a [`vsrs`](@ref), the narrowing saturates instead, as everything
does there.
"""
@inline function Base.rem(v::Vec{N, S}, ::Type{T}) where {N, S <: Integer, T <: Integer}
    sized = S <: Signed ? signed(T) : unsigned(T)
    return vreinterpret(Vec{N, T}, vconvert(Vec{N, sized}, v))
end

# --- powers ---------------------------------------------------------------------------

"""
    abs2(v::Vec)
    v^p

The square of each lane and its power with an integer `p`, as products: `v * v`
for `v^2`, and for other `p` the squares of squares that the bits of `p` call for.
`p` is known when the kernel is compiled, as a literal is. A negative power is
the reciprocal of the positive one, for float lanes. The products are those of
the lanes' type, so for `Float32` lanes each is eight multiply-accumulates within
a relative $(FLOAT_PRODUCT_ERROR) (see [`*`](@ref Base.:*(::Vec{N, Float32}, ::Vec{N, Float32}) where {N})).
"""
Base.abs2(a::Vec) = a * a
@inline Base.literal_pow(::typeof(^), a::Vec, ::Val{p}) where {p} = lane_power(a, Val(p))
Base.@constprop :aggressive @inline Base.:^(a::Vec, p::Integer) = lane_power(a, Val(p))

@generated function lane_power(a::Vec{N, T}, ::Val{p}) where {N, T, p}
    inline = Expr(:meta, :inline)
    reject(why) = Expr(:block, inline, :(return vrejected(Vec{N, T}, Val(Symbol($why)))))
    p isa Integer || return reject("a `Vec` has powers with integers that are known when the kernel is compiled, not `^` with $(repr(p))")
    p == 0 && return Expr(:block, inline, :(return one(a)))
    if p < 0
        T <: AbstractFloat || return reject("`^` with the negative integer $p does not compile for $T lanes, which have no reciprocal")
        return Expr(:block, inline, :(return inv(lane_power(a, Val($(-p))))))
    end
    # Square and multiply, from the lowest bit of `p`.
    steps, started = Expr[], false
    while true
        if isodd(p)
            push!(steps, started ? :(result = result * square) : :(result = square))
            started = true
        end
        p >>= 1
        p == 0 && break
        push!(steps, :(square = square * square))
    end
    return Expr(:block, inline, :(square = a), steps..., :(return result))
end

"""
    muladd(a, b, c)
    fma(a, b, c)

`a * b + c` on the lanes of vectors; an operand that is a number is in every
lane. Of `BFloat16` lanes, and of `Float32` lanes whose two factors were both
widened from `BFloat16`, it is one multiply-accumulate of the vector unit
([`vfma`](@ref)). Of other `Float32` lanes it is the eight of a product (see
[`*`](@ref Base.:*(::Vec{N, Float32}, ::Vec{N, Float32}) where {N})) that starts
from `c`, and neither function rounds only once. So `evalpoly` of a vector
works, and costs a product per coefficient.
"""
@inline Base.muladd(a::Vec{N}, b::Union{Vec{N}, Number}, c::Union{Vec{N}, Number}) where {N} = lanes_fma(Val(N), a, b, c)
@inline Base.fma(a::Vec{N}, b::Union{Vec{N}, Number}, c::Union{Vec{N}, Number}) where {N} = lanes_fma(Val(N), a, b, c)
for f in (:muladd, :fma)
    @eval begin
        @inline Base.$f(a::Number, b::Vec{N}, c::Union{Vec{N}, Number}) where {N} = lanes_fma(Val(N), a, b, c)
        @inline Base.$f(a::Number, b::Number, c::Vec{N}) where {N} = lanes_fma(Val(N), a, b, c)
    end
end

@inline function lanes_fma(::Val{N}, a, b, c) where {N}
    V = Vec{N, lanes_type(lane_type(a), lane_type(b), lane_type(c))}
    return vfma(V(a), V(b), V(c))
end

# --- reciprocals and roots ---------------------------------------------------------------

@intrinsic vrsqrt(a::Vec{N, Float32})::Vec{N, Float32} where {N}

# Measured bounds on the relative error of `inverse_sqrt` and `sqrt` of `Float32`
# lanes.
const INVERSE_SQRT_ERROR = 2.0e-7
const SQRT_ERROR = 5.0e-7

"""
    inverse_sqrt(x)

`1 / sqrt(x)`. For the `Float32` lanes of a [`Vec`](@ref) it is the core's
instruction for it, which takes one number: the lanes go through it one after
another, which costs about as much as four products of `Float32` vectors. The
result is within a relative $(INVERSE_SQRT_ERROR) for positive `x` that are not
subnormal; it is infinite for a zero and for a subnormal number, which the unit
takes as zero, and a NaN for a negative `x`. `BFloat16` lanes are computed as
`Float32` and rounded.
"""
inverse_sqrt(x::Real) = inv(sqrt(x))
inverse_sqrt(x::Vec{N, Float32}) where {N} = vrsqrt(x)

"""
    sqrt(x::Vec{N,Float32})

The square root of each lane, as `x * inverse_sqrt(x)` (see
[`inverse_sqrt`](@ref)) and so within a relative $(SQRT_ERROR) while `x` is between
1e-30 and 1e30. A zero gives itself, as does a number below `floatmin(Float32)`,
and a negative `x` a NaN, with no error raised.
"""
@inline function Base.sqrt(x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    bits = vreinterpret(I, x)
    same = root_is_operand(x)
    root = vselect(same[1], bits, vreinterpret(I, x * inverse_sqrt(x)))
    return vreinterpret(Vec{N, Float32}, vselect(same[2], bits, root))
end

# Where the root of a lane of `x` is the lane, as two masks: where its exponent is
# the lowest, which a zero of either sign has and the numbers below `floatmin`,
# whose reciprocal root is infinite, and at infinity, where that is zero. The
# product of the two is a NaN there. Both masks are of `x`: the core compiler
# fails on a `veq` of the reciprocal root.
@inline function root_is_operand(x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    bits = vreinterpret(I, x)
    infinity = reinterpret(Int32, Inf32)
    return veq(bits & I(infinity), zero(I)), veq(bits, I(infinity))
end

# A quotient by a number is a product with its reciprocal, which the host takes.
const LaneScalar = Union{Float32, Core.BFloat16, Float16, Integer}
Base.:/(a::Vec{N, Float32}, b::LaneScalar) where {N} = a * inv(Float32(b))

# --- rounding to integers ------------------------------------------------------------------

# From here on a `Float32` is an integer: its last bit is worth one.
const INTEGRAL = 8388608.0f0

"""
    round(x::Vec{N,Float32})
    floor(x),  ceil(x),  trunc(x)

Each lane rounded to an integer, as a float: to the nearest, with a half going to
the even one, down, up, and towards zero. All four are exact, for every value but
a subnormal one, which is taken as zero; a result that is zero is a positive zero,
where the host keeps the sign of `x`.

The vector unit has none of them as an instruction. Adding 2^23 to a magnitude
below it leaves an integer, which is the magnitude rounded by the unit's adder;
the others correct that by one where it went the wrong way, which they see by
comparing the two. They are for 16 lanes, of `Float32` or of `BFloat16`, which
are rounded as `Float32`.
"""
@inline function Base.round(x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    magnitude = abs(x)
    rounded = (magnitude + INTEGRAL) - INTEGRAL
    # Larger magnitudes, infinities and NaNs are kept: their bits are not below
    # those of 2^23.
    small = vlt(vreinterpret(I, magnitude), I(reinterpret(Int32, INTEGRAL)))
    kept = vselect(small, vreinterpret(I, rounded), vreinterpret(I, magnitude))
    return with_sign(vreinterpret(Vec{N, Float32}, kept), x)
end
Base.round(x::Vec{N, T}, ::RoundingMode{:Nearest}) where {N, T <: UnitFloat} = round(x)
Base.round(x::Vec{N, T}, ::RoundingMode{:Down}) where {N, T <: UnitFloat} = floor(x)
Base.round(x::Vec{N, T}, ::RoundingMode{:Up}) where {N, T <: UnitFloat} = ceil(x)
Base.round(x::Vec{N, T}, ::RoundingMode{:ToZero}) where {N, T <: UnitFloat} = trunc(x)

@inline function Base.floor(x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    rounded = round(x)
    # Compared, not subtracted: the unit's adder aligns the smaller operand
    # without guard bits, and so gives the difference of a power of two and the
    # float just below it as zero.
    above = vlt(float_order(x), float_order(rounded))
    return rounded - vreinterpret(Vec{N, Float32}, vselect(above, I(reinterpret(Int32, 1.0f0)), zero(I)))
end
@inline Base.ceil(x::Vec{N, Float32}) where {N} = -floor(-x)
@inline Base.trunc(x::Vec{N, Float32}) where {N} = with_sign(floor(abs(x)), x)

"""
    round(T, x::Vec),  floor(T, x),  ceil(T, x),  trunc(T, x),  unsafe_trunc(T, x)

The float lanes of `x` rounded and converted to the integer type `T`, as
`Vec{N,T}(round(x))` and so on are (see [`vconvert`](@ref)). Nothing is raised
for a lane that `T` cannot hold, whose result is unspecified.
"""
Base.round(::Type{T}, x::Vec{N, S}) where {T <: Integer, N, S <: UnitFloat} = Vec{N, T}(round(x))
Base.floor(::Type{T}, x::Vec{N, S}) where {T <: Integer, N, S <: UnitFloat} = Vec{N, T}(floor(x))
Base.ceil(::Type{T}, x::Vec{N, S}) where {T <: Integer, N, S <: UnitFloat} = Vec{N, T}(ceil(x))
Base.trunc(::Type{T}, x::Vec{N, S}) where {T <: Integer, N, S <: UnitFloat} = Vec{N, T}(x)
Base.unsafe_trunc(::Type{T}, x::Vec{N, S}) where {T <: Integer, N, S <: UnitFloat} = Vec{N, T}(x)

# --- functions built on exp ----------------------------------------------------------------

# The limits of `exp2` on `Float32` lanes, between which its result is finite and
# not subnormal.
const EXP2_RANGE = (-126.0f0, 127.0f0)

"""
    exp2(x::Vec{N,Float32}) -> Vec{N,Float32}

Two to the power of each lane, as [`exp`](@ref Base.exp(::Vec{N, Float32}) where {N})
computes it and as accurate: within a relative 1.2e-5 for `x` in
[$(EXP2_RANGE[1]), $(EXP2_RANGE[2])], `x` outside which is taken as the nearest
limit.
"""
@inline function Base.exp2(x::Vec{N, Float32}) where {N}
    none = zero(x)
    return exp2_scaled(none, min(max(x, EXP2_RANGE[1]), EXP2_RANGE[2]))
end

# The largest magnitude that `tanh` and `logistic` take an exponential of.
const SATURATED = 40.0f0

# Measured bounds on the absolute error of `tanh` and `logistic` of `Float32`
# lanes.
const TANH_ERROR = 1.0e-5
const LOGISTIC_ERROR = 5.0e-6

"""
    tanh(x::Vec{N,Float32})

The hyperbolic tangent of each lane, as `1 - 2 / (exp(2x) + 1)`: within
$(TANH_ERROR) of its value, which for a small `x` is less accurate in relative
terms. A NaN gives an unspecified number.
"""
@inline function Base.tanh(x::Vec{N, Float32}) where {N}
    x = min(max(x, -SATURATED / 2), SATURATED / 2)
    half = inv(exp(x + x) + 1.0f0)
    return 1.0f0 - (half + half)
end

"""
    logistic(x)

`1 / (1 + exp(-x))`, the logistic function, which NNlib calls `sigmoid`. For the
`Float32` lanes of a [`Vec`](@ref) it is within $(LOGISTIC_ERROR) of its value; a NaN
gives an unspecified number.
"""
logistic(x::Real) = inv(one(x) + exp(-x))
@inline function logistic(x::Vec{N, Float32}) where {N}
    x = min(max(x, -SATURATED), SATURATED)
    return inv(exp(-x) + 1.0f0)
end

# --- BFloat16 lanes, computed as Float32 ----------------------------------------------------

# The vector unit computes in `Float32` whatever it does to `BFloat16` lanes, and
# rounds the result. These are computed there the same way, for the 16 lanes that
# a vector of `Float32` has.
@generated function as_float32(f, x::Vec{N, Core.BFloat16}, more::Vec{N, Core.BFloat16}...) where {N}
    inline = Expr(:meta, :inline)
    why = "`$(f.instance)` of BFloat16 lanes is computed as Float32, 16 lanes at a time, and is not for Vec{$N, BFloat16}"
    N == 16 || return Expr(:block, inline, :(return vrejected(Vec{N, Core.BFloat16}, Val(Symbol($why)))))
    wide = :(Vec{16, Float32})
    return Expr(:block, inline, :(return Vec{16, Core.BFloat16}(f($wide(x), map($wide, more)...))))
end
for f in (:inv, :exp, :exp2, :tanh, :round, :floor, :ceil, :trunc)
    @eval @inline Base.$f(x::Vec{N, Core.BFloat16}) where {N} = as_float32($f, x)
end
for f in (:inverse_sqrt, :logistic)
    @eval @inline $f(x::Vec{N, Core.BFloat16}) where {N} = as_float32($f, x)
end
@inline Base.:/(a::Vec{N, Core.BFloat16}, b::Vec{N, Core.BFloat16}) where {N} = as_float32(/, a, b)
@inline Base.abs(a::Vec{16, Core.BFloat16}) = as_float32(abs, a)
@inline Base.copysign(a::Vec{16, Core.BFloat16}, b::Vec{16, Core.BFloat16}) = as_float32(copysign, a, b)

# The root of `BFloat16` lanes needs the reciprocal root in two limbs only.
@inline function Base.sqrt(x::Vec{16, Core.BFloat16})
    wide = Vec{16, Float32}(x)
    inverse = inverse_sqrt(wide)
    high, low = bf16_limbs(inverse)
    root = Vec{16, Core.BFloat16}(bf16_muladd(x, high, bf16_muladd(x, low, zero(inverse))))
    same = root_is_operand(wide)
    return vselect(same[2], x, vselect(same[1], x, root))
end
Base.sqrt(x::Vec{N, Core.BFloat16}) where {N} = as_float32(sqrt, x)
