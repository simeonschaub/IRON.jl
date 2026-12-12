# MX blocks (OCP Microscaling Formats, version 1.0): 32 elements and one shared
# scale, an 8-bit power of two. A value is the element times the scale. The
# elements are microfloats or, in MXINT8, bytes that count 64ths.
#
# A decoded element is a bf16, and a nonzero finite one is a normal number, so
# multiplying it by a power of two is an addition to its exponent field. The scale
# is one byte for 32 lanes: the core reads it as a scalar, works out what to add
# and where the result leaves bf16's range with scalar integer arithmetic, and
# broadcasts those.

"""
    MX{F}

One byte of MX blocks with elements of type `F`, the element type of a
[`Tile`](@ref) or [`NPUArray`](@ref) of them. `F` is a microfloat type (MXFP8,
MXFP6, MXFP4) or `Int8` (MXINT8), whose elements are two's-complement bytes that
stand for themselves over 64, from -2 to 127/64. A block is 32 elements and a
scale `X`, an unsigned byte: the values of the block are the elements times
`2^(X - 127)`, and all NaN if `X` is 255. An element that is infinite or NaN is
its own value.

Blocks are stored 32 to a *superblock*: the 32 scales, then the 1024 elements, one
per byte if `F` fills a byte and [`Packed`](@ref) if it is narrower. The elements
of block `b` (from 0) are bytes `32b` to `32b + 31` after the scales for a
byte-sized `F`; for a packed one they are a run of a group, in order. A superblock
is 1056 bytes with 8-bit elements, 800 with 6-bit and 544 with 4-bit. The
dimensions of a tile count bytes, and the first is a whole number of superblocks;
[`mx_size`](@ref) converts a size in values.

A kernel reads a block with [`vunpack`](@ref), as `BFloat16`. That holds every
value from `2^-126` up exactly. A value too large for it is infinite, which is
where the specification leaves the result to the implementation. A nonzero value
below `2^-126` is a subnormal `BFloat16` or none at all, and decodes to zero with
the sign of the element. The host builds blocks with [`MXArray`](@ref), which
refuses to upload ones that hold such values.
"""
primitive type MX{F} 8 end

Base.zero(::Type{MX{F}}) where {F} = reinterpret(MX{F}, 0x00)

mlir_eltype(ctx::IR.Context, ::Type{<:MX}) = mlir_eltype(ctx, Int8)

# Elements of a block, and blocks of a superblock.
const MX_BLOCK = UNIT_LANES
const MX_SUPERBLOCK = 32
const MX_SCALE_BIAS = 127
const MX_SCALE_NAN = 0xff

# A group of the elements of a superblock: one block of byte-sized elements in 32
# bytes, or a group of packed codes, whose runs are blocks.
mx_group_blocks(bits::Int) = bits == 8 ? 1 : codes_per_unit(bits)
mx_group_bytes(bits::Int) = UNIT_LANES * (bits == 8 ? 1 : bytes_per_unit(bits))
mx_superblock_bytes(bits::Int) =
    MX_SUPERBLOCK + MX_SUPERBLOCK ÷ mx_group_blocks(bits) * mx_group_bytes(bits)

"""
    ScaledInt8

The format of the elements of MXINT8: a two's-complement byte `c` is `c / 64`.
"""
struct ScaledInt8 end

const INT8_FRACTION_BITS = 6

code_bits(::ScaledInt8) = 8

# The format of MX elements of type `F`, or `nothing` if there is none.
mx_format(::Type{F}) where {F} = microfloat_format(F)
mx_format(::Type{Int8}) = ScaledInt8()

"""
    bf16_bits(::ScaledInt8, x) -> typeof(x)

The bf16 bits of the MXINT8 element in the 16-bit lanes `x`, sign-extended. Every
element is a bf16: its magnitude, up to 128, has at most 8 significant bits. The
magnitude is shifted until its leading one is in bit 7, where it is the implicit
bit of the significand, in three steps of 4, 2 and 1 bits, each a compare and
selects; the exponent field is 127 less the bits shifted, plus the 1 that the
leading one adds.
"""
@inline function bf16_bits(::ScaledInt8, x)
    mag = max(x, lit(x, 0) - x)
    one = 1 << BF16_SIGNIFICAND_BITS
    # 127 for a leading one in bit 7, which is worth 2^(7 - 6) with a field of 128.
    short = less(mag, lit(x, 1 << 4))
    m = select(short, mag << 4, mag)
    e = select(short, lit(x, (127 - 4) * one), lit(x, 127 * one))
    short = less(m, lit(x, 1 << 6))
    m = select(short, m << 2, m)
    e = e + select(short, lit(x, -2 * one), lit(x, 0))
    short = less(m, lit(x, 1 << 7))
    m = select(short, m << 1, m)
    e = e + select(short, lit(x, -one), lit(x, 0))
    r = select(less(mag, lit(x, 1)), lit(x, 0), m + e)
    return r | (x & lit(x, 0x8000))
end

# Why `F`, whose format is `f`, cannot be the element of an MX block, or `nothing`
# if it can.
mx_obstacle(::Type{Int8}, f::ScaledInt8 = ScaledInt8()) = nothing
function mx_obstacle(::Type{F}, f = mx_format(F)) where {F}
    f === nothing && return "$F is neither a microfloat nor Int8"
    why = bf16_obstacle(f)
    why === nothing || return "$f cannot be decoded to BFloat16: $why"
    S, E, M, B = typeof(f).parameters
    # Scaling adds to the exponent field of a decoded element, which a zero and a
    # normal number have and a subnormal does not.
    (M > 0 && class_exponent(f, 0) >= BF16_MIN_EXPONENT) ||
        return "its elements have to be zero or normal numbers in BFloat16"
    bits = code_bits(f)
    bits == 8 && return nothing
    why = packing_obstacle(F, f)
    why === nothing || return why
    MX_SUPERBLOCK % codes_per_unit(bits) == 0 ||
        return "groups of $(codes_per_unit(bits)) blocks do not fill a superblock"
    return nothing
end

function check_mx(::Type{F}) where {F}
    why = mx_obstacle(F)
    why === nothing || error("IRON: no MX blocks of $F: $why")
    return mx_format(F)
end

"""
    mx_size(F, dims) -> Dims

The size in bytes of the storage of MX blocks with elements `F` that hold values
of size `dims`. The first dimension has to be a multiple of 1024, the values of a
superblock.
"""
function mx_size(::Type{F}, dims::Dims) where {F}
    bits = code_bits(check_mx(F))
    values = MX_SUPERBLOCK * MX_BLOCK
    isempty(dims) && error("IRON: MX blocks need at least one dimension")
    dims[1] % values == 0 || error(
        "IRON: MX blocks are stored in superblocks of $values values along the first \
        dimension, which $(dims[1]) is not a multiple of"
    )
    return (dims[1] ÷ values * mx_superblock_bytes(bits), Base.tail(dims)...)
end
mx_size(::Type{F}, dims::Integer...) where {F} = mx_size(F, map(Int, dims))

# Why `vunpack(V, tile::T, k, g, ...)` cannot be compiled for a tile of MX blocks
# with elements of format `f`, or `nothing` if it can.
function mx_unpack_obstacle(f, @nospecialize(V), @nospecialize(T), k)
    F = eltype(T).parameters[1]
    why = mx_obstacle(F, f)
    why === nothing || return why
    bits = code_bits(f)
    V === Vec{UNIT_LANES, Core.BFloat16} ||
        return "an MX block unpacks to Vec{$UNIT_LANES, BFloat16}, not $V"
    size(T)[1] % mx_superblock_bytes(bits) == 0 || return "the first dimension of $T is \
        not a multiple of the $(mx_superblock_bytes(bits)) bytes of a superblock"
    (k isa Int && 1 <= k <= mx_group_blocks(bits)) || return "a group of MX elements \
        $F is $(mx_group_blocks(bits)) blocks, and the block to unpack is named by a \
        literal from 1 to $(mx_group_blocks(bits)), not $k"
    return nothing
end

# The scale code `x`, from 0 to 255 in an `Int16`, as what the lanes of a block
# need: the addend to a bf16's magnitude bits, the magnitudes below which the
# result is zero and from which it is not finite, and for those the magnitude
# below which an element is replaced and what by. With a NaN scale every lane
# takes the last route and is replaced by NaN, unless it is one already.
@inline mx_addend(x::Int16) = (x - Int16(MX_SCALE_BIAS)) * Int16(1 << BF16_SIGNIFICAND_BITS)
@inline function mx_underflow(x::Int16)
    d = x - Int16(MX_SCALE_BIAS)
    # The smallest exponent field that stays at least 1 when `d` is added.
    least = ifelse(d > Int16(0), Int16(1), Int16(1) - d)
    return ifelse(x == Int16(MX_SCALE_NAN), Int16(0), least * Int16(1 << BF16_SIGNIFICAND_BITS))
end
@inline function mx_overflow(x::Int16)
    d = x - Int16(MX_SCALE_BIAS)
    # The smallest exponent field that reaches 255 when `d` is added.
    first = ifelse(d < Int16(0), Int16(255), Int16(255) - d)
    return ifelse(x == Int16(MX_SCALE_NAN), Int16(0), first * Int16(1 << BF16_SIGNIFICAND_BITS))
end
@inline mx_replaced(x::Int16) = ifelse(x == Int16(MX_SCALE_NAN), Int16(0x7fff), Int16(BF16_INF + 1))
@inline mx_replacement(x::Int16) = ifelse(x == Int16(MX_SCALE_NAN), Int16(BF16_NAN), Int16(BF16_INF))

# What a lane becomes when it is not finite after scaling. A format with
# infinities or NaNs keeps an element that is a NaN.
@inline not_finite(::Union{ScaledInt8, MicrofloatFormat{S, E, M, B, :none}}, mag, x) where {S, E, M, B} =
    lit(mag, mx_replacement(x))
@inline not_finite(::MicrofloatFormat, mag, x) =
    select(less(mag, lit(mag, mx_replaced(x))), lit(mag, mx_replacement(x)), mag)

"""
    mx_scaled(format, r, x) -> typeof(r)

The bf16 bits of the value of an MX element, given the bf16 bits `r` of the
element and the scale code `x` of its block as an `Int16`: `r` is an `Int16` or a
`Vec{N,Int16}`.
"""
@inline function mx_scaled(f, r, x::Int16)
    mag = r & lit(r, 0x7fff)
    scaled = select(less(mag, lit(r, mx_overflow(x))), mag + lit(r, mx_addend(x)), not_finite(f, mag, x))
    scaled = select(less(mag, lit(r, mx_underflow(x))), lit(r, 0), scaled)
    return scaled | (r & lit(r, 0x8000))
end

# The decoded elements of block `k` of the group at byte `i`.
@inline mx_elements(f::ScaledInt8, ::Val{8}, tile, k, i::Int, I::Int...) = bf16_bits(f, unit_bytes(tile, 0, i, I...))
@inline mx_elements(f::MicrofloatFormat, ::Val{8}, tile, k, i::Int, I::Int...) =
    bf16_bits(f, unit_bytes(tile, 0, i, I...), Val(0), extended_sign(7))
@inline mx_elements(f, ::Val, tile, k, i::Int, I::Int...) = unpacked_bits(f, tile, k, i, I...)

# Block `k` of group `g` (from 1) of the superblock at byte `i`, decoded and scaled.
@inline function mx_block_bits(f, tile, ::Val{k}, g::Int, i::Int, I::Int...) where {k}
    bits = code_bits(f)
    scale = tile[i + mx_group_blocks(bits) * (g - 1) + (k - 1), I...]
    x = reinterpret(UInt8, scale) % Int16
    elements = i + MX_SUPERBLOCK + mx_group_bytes(bits) * (g - 1)
    return mx_scaled(f, mx_elements(f, Val(bits), tile, Val(k), elements, I...), x)
end
