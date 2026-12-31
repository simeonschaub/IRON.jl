# What generic Julia code calls on numbers, for the lanes of a `Vec`: signs,
# powers, comparisons and `ifelse`, rounding, roots, and the functions built on
# `exp`. A function fused into a product is such code, called with `Vec`s.
#
# Few of these are an instruction of the vector unit. The others are made of what
# the unit has, in the ways `vec.jl` makes its product and `exp` of `Float32`
# lanes: the bits of a float as integer lanes, and `BFloat16` multiply-accumulates.

# The floats whose lanes the vector unit computes with.
const UnitFloat = Union{Float32, BFloat16}

# The element type of the lanes that an operand, a vector or a number, has or fills.
lane_type(::Vec{N, T}) where {N, T} = T
lane_type(x::Number) = typeof(x)

# The signed integer as wide as `T`, whose lanes hold the bits of lanes of `T`.
lane_bits(::Type{Float32}) = Int32
lane_bits(::Type{BFloat16}) = Int16

# `vrejected(V, message, Val(x)...)` stops the compilation of its kernel with the
# error `message(V, x...)`: what a method for `Vec`s is when the vector unit cannot do
# what it was asked for, so that the kernel's author is told what and why.
@intrinsic vrejected(::Type{V}, message, args::Val...)::V where {V <: Vec}

# --- signs ---------------------------------------------------------------------------
#
# The sign of a float is one bit, but a negation and a magnitude are not operations
# on the bits of the lanes: the core compiler recognizes those as the float operations
# they are, cannot compile the negation of a float vector, and takes its magnitude
# lane after lane. The negation is the vector unit's own, of an accumulator. The
# magnitude is the larger of the bits of a lane and of its negation, as integers.

@intrinsic vneg(a::Vec{N, T})::Vec{N, T} where {N, T <: AbstractFloat}

Base.:+(a::Vec) = a

"""
    -v

The negation of each lane. Of float lanes it is an instruction of the vector unit, for
16 lanes of `Float32` and 16 or 32 of `BFloat16`. A zero of either sign, and a
subnormal number, give a positive zero.
"""
Base.:-(a::Vec{N, T}) where {N, T <: AbstractFloat} = vneg(a)
Base.:-(a::Vec{N, T}) where {N, T <: Integer} = zero(a) - a

# The bits of `a` and of `-a`, as integer lanes.
function both_signs(a::Vec{N, T}) where {N, T <: UnitFloat}
    I = Vec{N, lane_bits(T)}
    return vreinterpret(I, a), vreinterpret(I, -a)
end

"""
    abs(v::Vec)

The magnitude of each lane. A NaN stays one, and the smallest signed integer is its own
magnitude, as on the host. Signed integer lanes need the vectors that have `max`.
"""
Base.abs(a::Vec{N, T}) where {N, T <: UnitFloat} = vreinterpret(Vec{N, T}, max(both_signs(a)...))
Base.abs(a::Vec{N, T}) where {N, T <: Signed} = (a = ordered_lanes(a, Val(:abs)); max(a, -a))
Base.abs(a::Vec{N, T}) where {N, T <: Unsigned} = a

"""
    copysign(v::Vec, w)

The magnitude of each float lane of `v` with the sign of that of `w`, which may be a
number.
"""
function Base.copysign(a::Vec{N, T}, b::Vec{N, T}) where {N, T <: UnitFloat}
    # Of an `a` that the kernel computed, the core compiler takes the magnitude lane after lane.
    I = lane_bits(T)
    magnitude = vreinterpret(Vec{N, I}, a) & typemax(I)
    return vreinterpret(Vec{N, T}, magnitude | (vreinterpret(Vec{N, I}, b) & typemin(I)))
end
Base.copysign(a::Vec{N, T}, b::Real) where {N, T <: UnitFloat} = copysign(a, Vec{N, T}(b))

"""
    sign(v::Vec)

`-1`, `0` or `1` for each lane. A zero stays as it is, and a NaN of `Float32` lanes gives
`-1` or `1` by its sign bit. A number below `floatmin`, which the vector unit takes as zero,
stays as it is too. Integer lanes need the vectors that have `max` and `min`.
"""
Base.sign(a::Vec{N, T}) where {N, T <: Signed} =
    min(max(ordered_lanes(a, Val(:sign)), Vec{N, T}(-1)), Vec{N, T}(1))
Base.sign(a::Vec{N, T}) where {N, T <: Unsigned} = min(ordered_lanes(a, Val(:sign)), Vec{N, T}(1))

# The integer vectors, as (bits, lanes), whose largest and smallest lanes are
# instructions of the vector unit. For other vectors `max` and `min` are left to
# the core compiler, which recognizes a magnitude and a sign made of them and has
# no code for either.
const ORDERED_VECTORS = ((8, 64), (16, 32), (16, 64), (32, 16))

# `a`, if `f` of its integer lanes compiles; a kernel with another is rejected.
ordered_lanes(a::Vec{N, T}, f::Val) where {N, T} =
    (bitwidth(T), N) in ORDERED_VECTORS ? a : vrejected(Vec{N, T}, order_message, f)
function order_message(V, f)
    shapes = join(("$n lanes of $b bits" for (b, n) in ORDERED_VECTORS), ", ")
    return "`$f` does not compile for $V: of integers, the vector unit has it for $shapes"
end
function Base.sign(a::Vec{N, BFloat16}) where {N}
    none, unit = zero(a), one(a)
    return ifelse(a < none, -unit, ifelse(none < a, unit, a))
end
# `Float32` lanes do not compare; the integers that are ordered like them do.
function Base.sign(a::Vec{N, Float32}) where {N}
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
    v < w

Whether each lane of `v` is less than that of `w`, as a `Vec{N,Bool}` for `ifelse` and
[`vselect`](@ref); `<=`, `>`, `>=`, `==` and `!=` are alike. An operand may be a number,
which is compared with every lane. [`vlt`](@ref) lists the vectors that compare.

The unit does not compare `Float32` lanes. Sixteen of them are compared as the
integers that are ordered like them (see [`reduce_lanes`](@ref)): the two zeros are
equal, and a NaN is ordered by its bits and equal to one of the same bits. There is no
`!=` of `BFloat16` lanes; `ifelse(v == w, b, a)` selects by it.
"""
Base.:<(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vlt(a, b)
Base.:<=(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vle(a, b)
Base.:(==)(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = veq(a, b)
Base.:!=(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vne(a, b)
# A signed integer and an unsigned one have a common type that is unsigned, in which
# a negative number is a large one: the host compares them as numbers instead.
signs_differ(@nospecialize(T), @nospecialize(S)) =
    promote_type(T, S) <: Unsigned && (T <: Signed || S <: Signed)
signs_message(V) = "a signed and an unsigned integer are compared as numbers on the host, and lanes \
    would compare them as unsigned: convert one to the type of the other, as in `x < y % Int32`"
for op in (:<, :<=, :(==), :!=)
    @eval begin
        Base.$op(a::Vec{N, Float32}, b::Vec{N, Float32}) where {N} = $op(float_order(a), float_order(b))
        function Base.$op(a::Vec{N, T}, b::Vec{N, S}) where {N, T, S}
            signs_differ(T, S) && return vrejected(Vec{N, Bool}, signs_message)
            V = Vec{N, promote_type(T, S)}
            return $op(V(a), V(b))
        end
        function Base.$op(a::Vec{N, T}, b::Number) where {N, T}
            signs_differ(T, typeof(b)) && return vrejected(Vec{N, Bool}, signs_message)
            V = Vec{N, promote_type(T, typeof(b))}
            return $op(V(a), V(b))
        end
        function Base.$op(a::Number, b::Vec{N, T}) where {N, T}
            signs_differ(typeof(a), T) && return vrejected(Vec{N, Bool}, signs_message)
            V = Vec{N, promote_type(typeof(a), T)}
            return $op(V(a), V(b))
        end
    end
end

"""
    ifelse(mask::Vec{N,Bool}, v, w)

The lanes of `v` where `mask` holds and those of `w` elsewhere, as [`vselect`](@ref)
gives, also of `Float32` lanes. A number stands for a vector with it in every lane.
"""
Base.ifelse(mask::Vec{N, Bool}, a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vselect(mask, a, b)
function Base.ifelse(mask::Vec{N, Bool}, a::Vec{N, Float32}, b::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    return vreinterpret(Vec{N, Float32}, vselect(mask, vreinterpret(I, a), vreinterpret(I, b)))
end
# Lanes of 8 bits are selected as wider ones.
function Base.ifelse(mask::Vec{N, Bool}, a::Vec{N, Int8}, b::Vec{N, Int8}) where {N}
    V = Vec{N, mask_integer(Val(N))}
    return Vec{N, Int8}(vselect(mask, V(a), V(b)))
end
function Base.ifelse(mask::Vec{N, Bool}, a::Vec{N, UInt8}, b::Vec{N, UInt8}) where {N}
    V = Vec{N, Int8}
    return vreinterpret(Vec{N, UInt8}, ifelse(mask, vreinterpret(V, a), vreinterpret(V, b)))
end
function Base.ifelse(mask::Vec{N, Bool}, a::Union{Vec{N}, Number}, b::Union{Vec{N}, Number}) where {N}
    V = Vec{N, promote_type(lane_type(a), lane_type(b))}
    return ifelse(mask, V(a), V(b))
end

"""
    isnan(v::Vec)
    isinf(v::Vec)
    isfinite(v::Vec)

Whether each lane of `Float32` or `BFloat16` is a NaN, an infinity or neither, from its
bits, as a mask for `ifelse`: 16 lanes, or 32 or 64 of `BFloat16`.
"""
Base.isnan(x::Vec{N, T}) where {N, T <: UnitFloat} = vlt(infinite_bits(x), magnitude_bits(x))
Base.isinf(x::Vec{N, T}) where {N, T <: UnitFloat} = veq(magnitude_bits(x), infinite_bits(x))
Base.isfinite(x::Vec{N, T}) where {N, T <: UnitFloat} = vlt(magnitude_bits(x), infinite_bits(x))
# Sixteen integers of 16 bits do not compare.
for f in (:isnan, :isinf, :isfinite)
    @eval Base.$f(x::Vec{16, BFloat16}) = $f(Vec{16, Float32}(x))
end
magnitude_bits(x::Vec{N, T}) where {N, T} = vreinterpret(Vec{N, lane_bits(T)}, x) & typemax(lane_bits(T))
infinite_bits(::Vec{N, T}) where {N, T} = Vec{N, lane_bits(T)}(reinterpret(lane_bits(T), T(Inf)))

"""
    clamp(v::Vec, low, high)

The lanes of `v` limited to `low` and `high`, which are vectors or numbers:
`min(max(v, low), high)`.
"""
Base.clamp(v::Vec, low, high) = min(max(v, low), high)

"""
    clamp(v::Vec, T)

The signed lanes of `v` limited to the range of the narrower signed integer type `T` and
converted to it: [`vsrs`](@ref) without a shift.
"""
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

# Masks. A core can only select by the result of a comparison: `aiecc` fails on `arith.andi` of
# masks, on a selection of masks and on a `Bool` in all lanes. So these compute with integers, 1
# for `true`, and compare the result: with those that fill a register or two, as 16 lanes of 16 bits
# take up to 96 bytes more in a core of `examples/tile_fmha.jl`.
mask_integer(::Val{N}) where {N} = N == 16 ? Int32 : Int16
mask_integers(a::Vec{N, Bool}) where {N} = (V = Vec{N, mask_integer(Val(N))}; vselect(a, one(V), zero(V)))
nonzero(x) = x != zero(x)
Base.:&(a::Vec{N, Bool}, b::Vec{N, Bool}) where {N} = (y = mask_integers(b); nonzero(vselect(a, y, zero(y))))
Base.:|(a::Vec{N, Bool}, b::Vec{N, Bool}) where {N} = (y = mask_integers(b); nonzero(vselect(a, one(y), y)))
Base.:!=(a::Vec{N, Bool}, b::Vec{N, Bool}) where {N} = mask_integers(a) != mask_integers(b)
Base.:(==)(a::Vec{N, Bool}, b::Vec{N, Bool}) where {N} = mask_integers(a) == mask_integers(b)
Base.xor(a::Vec{N, Bool}, b::Vec{N, Bool}) where {N} = a != b
Base.:~(a::Vec{N, Bool}) where {N} = (x = mask_integers(a); x == zero(x))
Base.:!(a::Vec{N, Bool}) where {N} = ~a
Base.ifelse(mask::Vec{N, Bool}, a::Vec{N, Bool}, b::Vec{N, Bool}) where {N} =
    nonzero(vselect(mask, mask_integers(a), mask_integers(b)))
filled_mask(::Val{N}, b::Bool) where {N} = nonzero(Vec{N, mask_integer(Val(N))}(b % mask_integer(Val(N))))
# The bytes that a mask, or a `Bool`, is kept as, and what is loaded from them.
mask_bytes(b::Bool) = b % Int8
mask_bytes(mask::Vec{N, Bool}) where {N} = Vec{N, Int8}(mask_integers(mask))
loaded_mask(b::Int8) = nonzero(b)
loaded_mask(bytes::Vec{N, Int8}) where {N} = nonzero(Vec{N, mask_integer(Val(N))}(bytes))

"""
    rem(v::Vec{N,S}, T)
    v % T

The integer lanes of `v` as lanes of the integer type `T`, with the bits that fit:
extended with the sign of `S` to a wider type, and cut off for a narrower one.
"""
function Base.rem(v::Vec{N, S}, ::Type{T}) where {N, S <: Integer, T <: Integer}
    sized = S <: Signed ? signed(T) : unsigned(T)
    return vreinterpret(Vec{N, T}, vconvert(Vec{N, sized}, v))
end

# --- powers ---------------------------------------------------------------------------

"""
    abs2(v::Vec)

`v * v`.
"""
Base.abs2(a::Vec) = a * a

Base.literal_pow(::typeof(^), a::Vec, ::Val{p}) where {p} = lane_power(a, Val(p))
"""
    v^p

The power of each lane with an integer `p` that is known when the kernel is compiled, as
a literal is: `v * v` for `v^2`, and for other `p` the squares of squares that the bits of
`p` call for, each a product of the lanes' type (see
[`*`](@ref Base.:*(::Vec{N, Float32}, ::Vec{N, Float32}) where {N})). A negative power is
the reciprocal of the positive one, for float lanes.
"""
Base.@constprop :aggressive Base.:^(a::Vec, p::Integer) = lane_power(a, Val(p))

function lane_power(a::Vec{N, T}, ::Val{p}) where {N, T, p}
    p == 0 && return one(a)
    p > 0 && return positive_power(a, Val(p))
    T <: AbstractFloat || return vrejected(Vec{N, T}, power_message, Val(p))
    return inv(positive_power(a, Val(-p)))
end
power_message(V, p) = "`^` with the negative integer $p does not compile for $(eltype(V)) lanes, which have no reciprocal"

# Squares of squares, of which those that the bits of `p` call for are multiplied.
function positive_power(a::Vec, ::Val{p}) where {p}
    p == 1 && return a
    rest = positive_power(a * a, Val(p >> 1))
    return isodd(p) ? a * rest : rest
end

"""
    muladd(a, b, c)

`a * b + c` on the lanes of vectors, as [`vfma`](@ref) gives; an operand that is a number
is in every lane. The product and the sum are not rounded as one.
"""
Base.muladd(a::Vec{N}, b::Union{Vec{N}, Number}, c::Union{Vec{N}, Number}) where {N} = lanes_fma(Val(N), a, b, c)

"""
    fma(a, b, c)

The same as `muladd(a, b, c)` for lanes, and so not rounded only once.
"""
Base.fma(a::Vec{N}, b::Union{Vec{N}, Number}, c::Union{Vec{N}, Number}) where {N} = lanes_fma(Val(N), a, b, c)
for f in (:muladd, :fma)
    @eval begin
        Base.$f(a::Number, b::Vec{N}, c::Union{Vec{N}, Number}) where {N} = lanes_fma(Val(N), a, b, c)
        Base.$f(a::Number, b::Number, c::Vec{N}) where {N} = lanes_fma(Val(N), a, b, c)
    end
end

function lanes_fma(::Val{N}, a, b, c) where {N}
    V = Vec{N, promote_type(lane_type(a), lane_type(b), lane_type(c))}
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
takes as zero, with the sign of either, zero for an infinity, and a NaN for a
negative `x`. `BFloat16` lanes are computed as
`Float32` and rounded. A single number in a kernel is computed as a lane is.
"""
inverse_sqrt(x::Real) = inv(sqrt(x))
inverse_sqrt(x::Vec{N, Float32}) where {N} = vrsqrt(x)

"""
    sqrt(x::Vec{N,Float32})

The square root of each lane, as `x * inverse_sqrt(x)` (see
[`inverse_sqrt`](@ref)) and so within a relative $(SQRT_ERROR) while `x` is between
1e-30 and 1e30. A zero gives itself, as does a number below `floatmin(Float32)`,
and a negative `x` a NaN, with no error raised. So does an `x` above 3.39e38, next to
`floatmax(Float32)`: the first limb of such a number rounds to infinity.
"""
function Base.sqrt(x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    bits = vreinterpret(I, x)
    same = root_is_operand(x)
    root = vselect(same[1], bits, vreinterpret(I, x * inverse_sqrt(x)))
    return vreinterpret(Vec{N, Float32}, vselect(same[2], bits, root))
end

# Where the root of a lane of `x` is the lane, as two masks: where its exponent is
# the lowest, which a zero of either sign has and the numbers below `floatmin`,
# whose reciprocal root is infinite, and at infinity, where that is zero. The
# product of the two is a NaN there.
function root_is_operand(x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    bits = vreinterpret(I, x)
    infinity = reinterpret(Int32, Inf32)
    return veq(bits & I(infinity), zero(I)), veq(bits, I(infinity))
end

# A quotient by a number is a product with its reciprocal, which the host takes.
const LaneScalar = Union{Float32, BFloat16, Float16, Integer}
Base.:/(a::Vec{N, Float32}, b::LaneScalar) where {N} = a * inv(Float32(b))

# --- rounding to integers ------------------------------------------------------------------

# From here on a `Float32` is an integer: its last bit is worth at least one.
const INTEGRAL = 8388608.0f0

# The vector unit has no rounding as an instruction. Adding 2^23 to a magnitude below
# it leaves an integer, which is the magnitude rounded by the unit's adder; the others
# correct that by one where it went the wrong way, which they see by comparing the two.
"""
    round(x::Vec)
    round(T, x::Vec)

Each of 16 float lanes rounded to the nearest integer, a half to the even one, as a float,
or converted to the integer type `T`. The result is exact, but a subnormal number is
taken as zero. A lane that `T` cannot hold gives an
unspecified integer. `BFloat16` lanes are rounded as `Float32`.
"""
function Base.round(x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    magnitude = abs(x)
    rounded = (magnitude + INTEGRAL) - INTEGRAL
    # Larger magnitudes, infinities and NaNs are kept: their bits are not below
    # those of 2^23.
    small = vlt(vreinterpret(I, magnitude), I(reinterpret(Int32, INTEGRAL)))
    kept = vselect(small, vreinterpret(I, rounded), vreinterpret(I, magnitude))
    return copysign(vreinterpret(Vec{N, Float32}, kept), x)
end
Base.round(x::Vec{N, T}, ::RoundingMode{:Nearest}) where {N, T <: UnitFloat} = round(x)
Base.round(x::Vec{N, T}, ::RoundingMode{:Down}) where {N, T <: UnitFloat} = floor(x)
Base.round(x::Vec{N, T}, ::RoundingMode{:Up}) where {N, T <: UnitFloat} = ceil(x)
Base.round(x::Vec{N, T}, ::RoundingMode{:ToZero}) where {N, T <: UnitFloat} = trunc(x)

"""
    floor(x::Vec)
    floor(T, x::Vec)

As [`round`](@ref Base.round(::Vec{N, Float32}) where {N}), but down.
"""
function Base.floor(x::Vec{N, Float32}) where {N}
    I = Vec{N, Int32}
    rounded = round(x)
    # Compared, not subtracted: the unit's adder aligns the smaller operand
    # without guard bits, and so gives the difference of a power of two and the
    # float just below it as zero.
    above = vlt(float_order(x), float_order(rounded))
    return rounded - vreinterpret(Vec{N, Float32}, vselect(above, I(reinterpret(Int32, 1.0f0)), zero(I)))
end
"""
    ceil(x::Vec)
    ceil(T, x::Vec)

As [`round`](@ref Base.round(::Vec{N, Float32}) where {N}), but up.
"""
Base.ceil(x::Vec{N, Float32}) where {N} = -floor(-x)
"""
    trunc(x::Vec)
    trunc(T, x::Vec)

As [`round`](@ref Base.round(::Vec{N, Float32}) where {N}), but towards zero.
"""
Base.trunc(x::Vec{N, Float32}) where {N} = copysign(floor(abs(x)), x)

# As integers of the type `T`.
Base.round(::Type{T}, x::Vec{N, S}) where {T <: Integer, N, S <: UnitFloat} = Vec{N, T}(round(x))
Base.floor(::Type{T}, x::Vec{N, S}) where {T <: Integer, N, S <: UnitFloat} = Vec{N, T}(floor(x))
Base.ceil(::Type{T}, x::Vec{N, S}) where {T <: Integer, N, S <: UnitFloat} = Vec{N, T}(ceil(x))
Base.trunc(::Type{T}, x::Vec{N, S}) where {T <: Integer, N, S <: UnitFloat} = Vec{N, T}(x)
Base.unsafe_trunc(::Type{T}, x::Vec{N, S}) where {T <: Integer, N, S <: UnitFloat} = Vec{N, T}(x)

# --- functions built on exp ----------------------------------------------------------------

# The limits of `exp2`: the sum of exponents that `exp2_scaled` makes for them has the bits
# of zero and of infinity.
const EXP2_RANGE = (-127.0f0, 128.0f0)

"""
    exp2(x::Vec{N,Float32}) -> Vec{N,Float32}

Two to the power of each lane, as [`exp`](@ref Base.exp(::Vec{N, Float32}) where {N})
computes it and as accurate: within a relative 1.2e-5 for `x` from -126 to below 128.
It is infinite from $(Int(EXP2_RANGE[2])) on and zero up to $(Int(EXP2_RANGE[1])), and between that and -126,
where Julia's result is subnormal, a number below `floatmin(Float32)`.
"""
function Base.exp2(x::Vec{N, Float32}) where {N}
    none = zero(x)
    return exp2_scaled(none, clamp(x, EXP2_RANGE...))
end

# The limits of `exp10` on `Float32` lanes, which are `BFloat16`s.
const EXP10_RANGE = (-37.75f0, 38.0f0)

"""
    exp10(x::Vec{N,Float32})

Ten to the power of each lane, as [`exp`](@ref Base.exp(::Vec{N, Float32}) where {N})
computes it and as accurate, for `x` in [$(EXP10_RANGE[1]), $(EXP10_RANGE[2])]. `x` outside
that range is taken as the nearest limit.
"""
Base.exp10(x::Vec{N, Float32}) where {N} = scaled_exp(clamp(x, EXP10_RANGE...), LOG2_10)

# The largest magnitude that `logistic` takes an exponential of: `exp` has no
# result for a larger one. The reciprocal of an exponential beyond
# `LOGISTIC_ACCURATE` is less accurate in relative terms.
const LOGISTIC_LIMIT = 87.0f0
const LOGISTIC_ACCURATE = 70.0f0

# Measured bounds on the error of `logistic` of `Float32` lanes: the absolute one, and
# the relative ones down to `-LOGISTIC_ACCURATE` and to `-LOGISTIC_LIMIT`.
const LOGISTIC_ERROR = 5.0e-6
const LOGISTIC_SMALL_ERROR = 1.5e-5
const LOGISTIC_LEAST_ERROR = 0.01

"""
    logistic(x)

`1 / (1 + exp(-x))`, the logistic function, which NNlib calls `sigmoid`. For the
`Float32` lanes of a [`Vec`](@ref) it is within $(LOGISTIC_ERROR) of its value, and
within a relative $(LOGISTIC_SMALL_ERROR) of it where it is small, down to `x = -$(LOGISTIC_ACCURATE)`,
and within $(round(Int, 100 * LOGISTIC_LEAST_ERROR))% down to
`x = -$(LOGISTIC_LIMIT)`; a smaller `x` is taken as that. A NaN gives an unspecified
number. A single number in a kernel is computed as a `Float32` lane is, and that of a
`BFloat16` is rounded.
"""
logistic(x::Real) = inv(one(x) + exp(-x))
function logistic(x::Vec{N, Float32}) where {N}
    # Limited here, a NaN too, so `exp` need not limit it again.
    x = min(max(x, -LOGISTIC_LIMIT), LOGISTIC_LIMIT)
    return inv(scaled_exp(-x, LOG2_E) + 1.0f0)
end

# --- BFloat16 lanes, computed as Float32 ----------------------------------------------------

# `f`, a function of vectors of 16 lanes, of vectors of 16 or 32.
by_halves(f::F, x::Vec{16}, xs::Vec{16}...) where {F} = f(x, xs...)
by_halves(f::F, x::Vec{32}, xs::Vec{32}...) where {F} =
    vjoined(f(vhalf(x, Val(1)), map(y -> vhalf(y, Val(1)), xs)...), f(vhalf(x, Val(2)), map(y -> vhalf(y, Val(2)), xs)...))

# The vector unit computes in `Float32` whatever it does to `BFloat16` lanes, and
# rounds the result. These are computed there the same way, 16 lanes at a time, which
# is what a vector of `Float32` has.
function as_float32(f::F, xs::Vec{N, BFloat16}...) where {F, N}
    N in (16, 32) || return vrejected(Vec{N, BFloat16}, width_message, Val(f))
    return by_halves((lanes...) -> Vec{16, BFloat16}(f(map(Vec{16, Float32}, lanes)...)), xs...)
end
# Of `x^y` with a number for one of the operands, that is `^`.
width_message(V, f::Base.Fix) = width_message(V, f.f)
width_message(V, f) = "`$f` of BFloat16 lanes takes 16 or 32 of them, and is not for $V"
for f in (:inv, :exp, :exp2, :exp10, :tanh, :round, :floor, :ceil, :trunc)
    @eval Base.$f(x::Vec{N, BFloat16}) where {N} = as_float32($f, x)
end
for f in (:inverse_sqrt, :logistic)
    @eval $f(x::Vec{N, BFloat16}) where {N} = as_float32($f, x)
end
Base.:/(a::Vec{N, BFloat16}, b::Vec{N, BFloat16}) where {N} = as_float32(/, a, b)
Base.abs(a::Vec{16, BFloat16}) = as_float32(abs, a)
Base.copysign(a::Vec{16, BFloat16}, b::Vec{16, BFloat16}) = as_float32(copysign, a, b)

# The root of `BFloat16` lanes needs the reciprocal root in two limbs only.
function Base.sqrt(x::Vec{16, BFloat16})
    wide = Vec{16, Float32}(x)
    inverse = inverse_sqrt(wide)
    high, low = bf16_limbs(inverse)
    root = Vec{16, BFloat16}(muladd(x, high, muladd(x, low, zero(inverse))))
    # The masks of `root_is_operand`, of the 16 bits of `x`, which need no widened lanes.
    I = Vec{16, Int16}
    bits, infinity = vreinterpret(I, x), reinterpret(Int16, BFloat16(Inf))
    is_zero, is_infinite = veq(bits & I(infinity), zero(I)), veq(bits, I(infinity))
    return vselect(is_infinite, x, vselect(is_zero, x, root))
end
Base.sqrt(x::Vec{32, BFloat16}) = by_halves(sqrt, x)
Base.sqrt(x::Vec{N, BFloat16}) where {N} = as_float32(sqrt, x)

"""
    shift_round_saturate(T, x, shift) -> T

`x / 2^shift` rounded to the nearest integer, halves upwards, and limited to the
range of the integer type `T`: how the result of an integer matrix product
becomes an operand again.

Broadcast as the outermost function of a fused expression over a product of
`Int8` matrices, it is what the vector unit does to an accumulator in one
instruction ([`vsrs`](@ref)), with the same rounding, and the result is stored as
`T = Int8`:

    @fuse h = shift_round_saturate.(Int8, relu.(W * x .+ bias), 7)

Where a kernel of a program or design broadcasts it over tiles or lanes with a `shift` other than 0,
the `BFloat16` results of all kernels of that program or design round halves upwards, not to even: how the
vector unit rounds is a setting of a core, which all kernels on it share.
"""
function shift_round_saturate(::Type{T}, x::Integer, shift::Integer) where {T <: Integer}
    0 <= shift < 8 * sizeof(x) || throw(DomainError(shift, "the shift of a $(typeof(x)) is between 0 and $(8 * sizeof(x) - 1)"))
    wide = widen(x)
    half = shift == 0 ? zero(wide) : one(wide) << (shift - 1)
    return clamp((wide + half) >> shift, T)
end
shift_round_saturate(::Type{T}, v::Vec{N, Int32}, shift::Integer) where {T <: Union{Int8, Int16}, N} =
    vsrs(Vec{N, T}, v, Int32(shift))
shift_round_saturate(::Type{T}, v::Vec{N, Int16}, shift::Integer) where {T <: Union{Int8, Int16}, N} =
    shift_round_saturate(T, Vec{N, Int32}(v), shift)

# Convert the lanes of a vector, or a number, to element type `T`.
convert_elements(::Type{T}, v::Vec{N}) where {T, N} = Vec{N, T}(v)
convert_elements(::Type{T}, x::Number) where {T} = T(x)
