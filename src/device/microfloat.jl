# Microfloats: the 8-bit and narrower float formats (FP8, FP6, FP4 and the E8M0
# scale format). LLVM has no float type under 16 bits, so a tile of one is stored as
# bytes, one code in the low bits of each, and a vector of codes is decoded in the
# vector unit to `BFloat16`, the type its multiplier takes.
#
# The decoder is derived from a description of the format. With the sign bit
# cleared, a code is `E << m | M` for an `m`-bit significand. Shifted left until the
# exponent field sits where bf16 has its own (bit 7), a normal number only needs the
# difference of the two exponent biases added. The codes below the first normal one
# are zero and the subnormals, which bf16 holds as normal numbers; they fall into
# one class per leading bit, and each class is again a shift and an offset. The
# codes of the largest exponent are the infinities and NaNs where the format has
# them.

"""
    MicrofloatFormat{S,E,M,B,NF}()
    MicrofloatFormat(; sign = 1, exponent, significand, bias = 2^(exponent - 1) - 1, nonfinite)

A float format of at most 8 bits: `S` sign bits (0 or 1) above `E` exponent bits
above `M` significand bits, with exponent bias `B`. A code with exponent field `e`
and significand field `m` is `(1 + m / 2^M) * 2^(e - B)`, or the subnormal
`m / 2^M * 2^(1 - B)` when `e` is zero. A format without significand bits has no
zero and no subnormals: its code 0 is `2^-B`.

`NF` names the codes that are not finite:

| `nonfinite`          | infinities and NaNs                                          |
|:---------------------|:-------------------------------------------------------------|
| `:ieee`              | the largest exponent: infinity if `m` is zero, NaN otherwise |
| `:nan_all_ones`      | no infinity; all exponent and significand bits set is NaN    |
| `:nan_negative_zero` | no infinity and no negative zero, whose code is the NaN      |
| `:none`              | every code is finite                                         |

[`microfloat_format`](@ref) attaches a format to an element type.
"""
struct MicrofloatFormat{S, E, M, B, NF} end

function MicrofloatFormat(;
        sign::Integer = 1, exponent::Integer, significand::Integer,
        bias::Integer = 2^(exponent - 1) - 1, nonfinite::Symbol,
    )
    return MicrofloatFormat{Int(sign), Int(exponent), Int(significand), Int(bias), nonfinite}()
end

"""
    microfloat_format(T) -> Union{MicrofloatFormat, Nothing}

The format of element type `T`, or `nothing` if `T` is not a microfloat. The package
extensions define it for their types, along with an `Int8` [`mlir_eltype`](@ref).
With both in place, converting a `Vec{32,T}` to a `Vec{32,BFloat16}` decodes it.
"""
microfloat_format(::Type) = nothing

const BF16_BIAS = 127
const BF16_SIGNIFICAND_BITS = 7
# bf16's smallest subnormal is 2^-133, its smallest normal number 2^-126.
const BF16_MIN_EXPONENT = 1 - BF16_BIAS
const BF16_MIN_SUBNORMAL_EXPONENT = BF16_MIN_EXPONENT - BF16_SIGNIFICAND_BITS
const BF16_INF = 0x7f80
const BF16_NAN = 0x7fc0

# The exponent field of the largest finite code. The largest exponent is given over
# to the non-finite codes in an IEEE format, and in an all-ones-NaN format without
# significand bits, where the NaN is the only code that has it.
function max_finite_exponent(::MicrofloatFormat{S, E, M, B, NF}) where {S, E, M, B, NF}
    reserved = NF === :ieee || (NF === :nan_all_ones && M == 0)
    return (1 << E) - (reserved ? 2 : 1)
end

# Why `f` cannot be decoded to `BFloat16`, or `nothing` if it can: every value has
# to be a `BFloat16`. A code that fits a byte has at most seven significand bits,
# as many as bf16, so only the exponent range can be in the way.
function bf16_obstacle(f::MicrofloatFormat{S, E, M, B, NF}) where {S, E, M, B, NF}
    S in (0, 1) || return "it has $S sign bits"
    (E >= 1 && M >= 0) || return "it needs an exponent field"
    S + E + M <= 8 || return "a code of $(S + E + M) bits does not fit the byte it is stored in"
    NF in (:ieee, :nan_all_ones, :nan_negative_zero, :none) ||
        return "its non-finite encoding $(repr(NF)) is unknown"
    (NF === :nan_negative_zero && S == 0) && return "it has no sign bit to make a negative zero"
    max_finite_exponent(f) - B <= BF16_BIAS ||
        return "it reaches 2^$(max_finite_exponent(f) - B), and BFloat16 ends below 2^$(BF16_BIAS + 1)"
    1 - B >= BF16_MIN_EXPONENT ||
        return "its smallest normal number 2^$(1 - B) is below BFloat16's, 2^$BF16_MIN_EXPONENT"
    smallest = M == 0 ? -B : 1 - B - M
    smallest >= BF16_MIN_SUBNORMAL_EXPONENT ||
        return "its smallest value 2^$smallest is below BFloat16's, 2^$BF16_MIN_SUBNORMAL_EXPONENT"
    return nothing
end

"""
    check_bf16_subset(format::MicrofloatFormat)

Throw unless every value of `format` is a `BFloat16`, which is what makes
[`decode`](@ref) exact.
"""
function check_bf16_subset(f::MicrofloatFormat)
    why = bf16_obstacle(f)
    why === nothing || error("IRON: $f cannot be decoded to BFloat16: $why")
    return nothing
end

# Generated so that the answer is a constant to inference, which picks the method
# of `decode_lanes` with it.
@generated is_bf16_subset(f::MicrofloatFormat) = bf16_obstacle(f.instance) === nothing

# The codes with a zero exponent field and leading significand bit `k` are
# `mag * 2^(1 - B - M)` for `2^k <= mag < 2^(k + 1)`. As bf16 bits that is
# `mag << class_shift + class_offset`. Where the value is a normal bf16, its
# exponent is `k + 1 - B - M` and its significand is `mag` without the leading bit,
# moved up to bf16's seven bits. Where it is a subnormal bf16 too, the bits are the
# value in units of bf16's smallest subnormal.
class_exponent(::MicrofloatFormat{S, E, M, B}, k) where {S, E, M, B} = k + 1 - B - M
function class_shift(f::MicrofloatFormat{S, E, M, B}, k) where {S, E, M, B}
    class_exponent(f, k) >= BF16_MIN_EXPONENT && return BF16_SIGNIFICAND_BITS - k
    return 1 - B - M - BF16_MIN_SUBNORMAL_EXPONENT
end
function class_offset(f::MicrofloatFormat, k)
    class_exponent(f, k) >= BF16_MIN_EXPONENT || return 0
    return (class_exponent(f, k) + BF16_BIAS - 1) << BF16_SIGNIFICAND_BITS
end

# bf16 bits of `2^p`.
function bf16_pow2(p)
    p >= BF16_MIN_EXPONENT && return (p + BF16_BIAS) << BF16_SIGNIFICAND_BITS
    return 1 << (p - BF16_MIN_SUBNORMAL_EXPONENT)
end

# The decoder is written once for a `Vec{N,Int16}` of codes, which is what a kernel
# runs, and for a single `Int16`, which is what the host can run to check it.
@inline lit(::Vec{N, Int16}, c) where {N} = Vec{N, Int16}(c % Int16)
@inline lit(::Int16, c) = c % Int16
@inline less(a::Vec, b::Vec) = vlt(a, b)
@inline less(a::Int16, b::Int16) = a < b
@inline equal(a::Vec, b::Vec) = veq(a, b)
@inline equal(a::Int16, b::Int16) = a == b
@inline select(mask::Vec, a, b) = vselect(mask, a, b)
@inline select(mask::Bool, a, b) = ifelse(mask, a, b)

# The decoder takes the code at bit `o` of each lane, given as `Val(o)`, so that a
# code packed above other bits is decoded where it is: the only right
# shift of the vector unit goes through an accumulator and takes signed lanes.
# Every constant that is compared with the code moves up by `o`, and every shift
# that takes the code to bf16's fields is `o` shorter.
offset(::Val{o}) where {o} = o
@inline at(o::Val, c) = c << offset(o)

# The classes of subnormals, from the one next to the normal numbers down, given
# `r` for the normal numbers. No comparison picks the class of a code: of the
# values the formulas of all classes, and that of the normal numbers, give for a
# nonzero code, the right one is the smallest. A formula for a class below the
# code's shifts its leading bit past bit 7, which adds more than the smaller
# exponent takes away, and one for a class above leaves the exponent too large by
# more than the significand falls short. That takes formulas that stay within the
# 15 bits of a positive lane for every code (`classes_fit`).
@inline subnormal_classes(f, mag, r, ::Val{-1}, o::Val, fit::Val{true}) = r
@inline subnormal_classes(f, mag, r, ::Val{-1}, o::Val, fit::Val{false}) = r
@inline function subnormal_classes(f, mag, r, ::Val{k}, o::Val, fit::Val{true}) where {k}
    class = (mag << (class_shift(f, k) - offset(o))) + lit(mag, class_offset(f, k))
    return subnormal_classes(f, mag, min(r, class), Val(k - 1), o, fit)
end
# Otherwise: one select per class.
@inline function subnormal_classes(f, mag, r, ::Val{k}, o::Val, fit::Val{false}) where {k}
    class = (mag << (class_shift(f, k) - offset(o))) + lit(mag, class_offset(f, k))
    r = select(less(mag, lit(mag, at(o, 1 << (k + 1)))), class, r)
    return subnormal_classes(f, mag, r, Val(k - 1), o, fit)
end

# Whether the formula of every class of subnormals is below 2^15 for every code.
function classes_fit(f::MicrofloatFormat{S, E, M}) where {S, E, M}
    largest = (1 << (E + M)) - 1
    return all(k -> (largest << class_shift(f, k)) + class_offset(f, k) < 1 << 15, 0:(M - 1))
end
@generated classes_fit_val(f::MicrofloatFormat) = Val(classes_fit(f.instance))

# The codes with a zero exponent field, given `r` for the normal numbers.
@inline zero_exponent(::MicrofloatFormat{S, E, 0, B}, mag, r, o) where {S, E, B} =
    select(less(mag, lit(mag, at(o, 1))), lit(mag, bf16_pow2(-B)), r)
@inline function zero_exponent(f::MicrofloatFormat{S, E, M}, mag, r, o) where {S, E, M}
    r = subnormal_classes(f, mag, r, Val(M - 1), o, classes_fit_val(f))
    return select(less(mag, lit(mag, at(o, 1))), lit(mag, 0), r)
end

# The codes of the largest exponent. In an IEEE format they are infinity and the
# NaNs: the shift of a normal number with bf16's largest exponent.
@inline function nonfinite(
        f::MicrofloatFormat{S, E, M, B, :ieee}, mag, r, o::Val{O}
    ) where {S, E, M, B, O}
    top = (1 << E) - 1
    special = (mag << (BF16_SIGNIFICAND_BITS - M - O)) +
        lit(mag, BF16_INF - (top << BF16_SIGNIFICAND_BITS))
    return select(less(mag, lit(mag, at(o, top << M))), r, special)
end
# The NaN is the largest code.
@inline nonfinite(::MicrofloatFormat{S, E, M, B, :nan_all_ones}, mag, r, o) where {S, E, M, B} =
    select(less(mag, lit(mag, at(o, (1 << (E + M)) - 1))), r, lit(mag, BF16_NAN))
@inline nonfinite(::MicrofloatFormat, mag, r, o) = r

# The sign, which is bit `P` of `x`, put at bit 15. A shift by `n` costs the vector
# unit `n` additions, so a sign that is far from bit 15 is tested and selected on
# instead.
@inline with_sign(::MicrofloatFormat{0}, x, r, p) = r
@inline with_sign(::MicrofloatFormat{1}, x, r, ::Val{15}) = r | (x & lit(x, 0x8000))
@inline function with_sign(::MicrofloatFormat{1}, x, r, ::Val{P}) where {P}
    bit = lit(x, 1 << P)
    15 - P <= SIGN_SHIFT_LIMIT && return r | ((x & bit) << (15 - P))
    return select(less(x & bit, bit), r, r | lit(x, 0x8000))
end

# The longest shift that is cheaper than the and, compare, or and select it
# stands in for.
const SIGN_SHIFT_LIMIT = 2

# Negative zero is the only code that decodes to bf16's negative zero.
@inline negative_zero(::MicrofloatFormat{S, E, M, B, :nan_negative_zero}, r) where {S, E, M, B} =
    select(equal(r, lit(r, 0x8000)), lit(r, BF16_NAN), r)
@inline negative_zero(::MicrofloatFormat, r) = r

# Why the decoder cannot take a code of `f` from bit `o` of a lane, or `nothing`
# if it can: no shift to bf16's fields may turn into a right shift.
function offset_obstacle(f::MicrofloatFormat{S, E, M}, o::Int) where {S, E, M}
    shifts = [BF16_SIGNIFICAND_BITS - M; [class_shift(f, k) for k in 0:(M - 1)]]
    (0 <= o <= minimum(shifts) && o + S + E + M <= 15) ||
        return "its code cannot be decoded from bit $o of a 16-bit lane"
    return nothing
end

"""
    bf16_bits(format::MicrofloatFormat, x, offset = Val(0), sign = Val(o + E + M)) -> typeof(x)

The bits of the `BFloat16` equal to the code at bit `o` of `x`, for `offset`
`Val(o)`: `x` is an `Int16` or a `Vec{N,Int16}` of them. The other bits of `x` are
ignored. The format must pass [`check_bf16_subset`](@ref), and `o` must be one
`offset_obstacle` has nothing against.

`sign` is `Val(p)` for a bit `p` of `x` that holds the code's sign. It is the
code's own sign bit unless the caller knows of a copy nearer bit 15, such as those
a sign extension makes of a code that ends at the top of its byte.
"""
@inline function bf16_bits(
        f::MicrofloatFormat{S, E, M, B}, x, o::Val{O} = Val(0), sign::Val = Val(O + E + M)
    ) where {S, E, M, B, O}
    mag = x & lit(x, at(o, (1 << (E + M)) - 1))
    # Normal numbers: the exponent field moves from bit `M` of the code to bit 7.
    r = (mag << (BF16_SIGNIFICAND_BITS - M - O)) +
        lit(x, (BF16_BIAS - B) << BF16_SIGNIFICAND_BITS)
    r = zero_exponent(f, mag, r, o)
    r = nonfinite(f, mag, r, o)
    return negative_zero(f, with_sign(f, x, r, sign))
end

# The bit of a sign-extended byte to take the sign from, for a code whose top bit
# is bit `top` of the byte: the lane's top bit, if the code ends where the byte
# does.
extended_sign(top::Int) = Val(top == 7 ? 15 : top)

"""
    decode(format::MicrofloatFormat, v::Vec{N,T}) -> Vec{N,BFloat16}

Decode the `N` codes of microfloat type `T` in `v` to `BFloat16`, with shifts, adds
and selects on 16-bit lanes. The conversion is exact for every code.
"""
@inline function decode(f::MicrofloatFormat, v::Vec{N}) where {N}
    # Sign-extended; the masks of `bf16_bits` drop the copies of the top bit, and
    # the sign of a code that fills the byte is read from the last of them.
    x = vcast(Vec{N, Int16}, vreinterpret(Vec{N, Int8}, v))
    return vreinterpret(Vec{N, Core.BFloat16}, bf16_bits(f, x, Val(0), extended_sign(code_bits(f) - 1)))
end

# The 16-bit integer operations of the decoder compile for the vector unit at 32
# lanes, one 512-bit register, and at no other count.
const DECODE_LANES = 32

# Lane-wise conversion from an element type whose format is the first argument. A
# microfloat converts to `BFloat16`, 32 lanes at a time, by decoding. Every other
# conversion is the `vcast` intrinsic, whose lowering rejects the ones that
# involve a microfloat.
@inline convert_lanes(::Nothing, ::Type{V}, v::Vec) where {V <: Vec} = vcast(V, v)
@inline convert_lanes(f::MicrofloatFormat, ::Type{V}, v::Vec) where {V <: Vec} =
    decode_lanes(Val(is_bf16_subset(f)), f, V, v)
@inline decode_lanes(::Val, f, ::Type{V}, v) where {V <: Vec} = vcast(V, v)
@inline decode_lanes(::Val{true}, f, ::Type{Vec{DECODE_LANES, Core.BFloat16}}, v) = decode(f, v)
