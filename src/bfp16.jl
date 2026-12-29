# The host side of block floating point: an array of the rounded numbers whose
# memory is the blocks that a product on a core reads (see
# `compiler/bfp16.jl` and `tile/bfp16.jl`).

"""
    BFP16Array{Dim} <: AbstractMatrix{Float32}
    BFP16Array{Dim}(values::AbstractMatrix{<:Real})
    BFP16Array(values::AbstractMatrix{<:Real}; dims)

A matrix in the block floating-point format of the vector unit, `bfp16ebs8`: every
8 numbers that follow each other along dimension `Dim` share an exponent of 8 bits,
and each has a mantissa of 8 bits with its sign, so 8 numbers take 9 bytes. `Dim`
is 2 for the first factor of a product and 1 for the second.

It indexes as the rounded values, in `Float32`, which holds each of them exactly. A tile
of it in a kernel has the `eltype` `BFloat16`, the numbers that a core rounds to blocks.
`NPUArray(b)` uploads its memory, `parent(b)`, an `Array{BFP16{Dim}, 2}`, and
`BFP16Array(x)` of the result `x` is what a tile kernel takes: [`nt.load`](@ref) of it
gives an [`nt.BFP16Tile`](@ref), without a conversion on the core.

`values` are rounded as [`nt.bfp16`](@ref) rounds a tile of `BFloat16` on a core, bit
for bit. Numbers of other types are converted to `Float32` first, and are not
rounded to `BFloat16` in between. The exponent of a group is that of its largest
magnitude, one more if that rounds up past 127; the others are multiples of 1/64 of
that power of two, rounded to nearest with halves to even. Subnormal numbers become
zero. A group with an infinity or a NaN is NaN, and so is one with the largest
`BFloat16`, which rounds up past the largest exponent. The most negative `BFloat16`
does not: it becomes `-2^128`, which reads as `-Inf`, and the others of its group
stay finite.

The size is a multiple of 8 along `Dim` and of 16 along the other dimension. In
memory, 16 rows (columns for `Dim = 1`) lie together, as pairs of blocks of 8x8 one
after the other along `Dim`. A tile of any size is thus whole runs of memory that a
kernel can load, as long as it has a multiple of 8 numbers along `Dim` and of 16
along the other dimension.

It differs from the MX formats ([`MXArray`](@ref)) in what it is for. The MX formats are
a standard for storage: 32 numbers along the first dimension share a scale, and a
core decodes them to `BFloat16` to multiply. These blocks are the format of the
multiplier itself, with 8 numbers to an exponent, along the dimension that the
product sums over.
"""
struct BFP16Array{Dim, A <: AbstractMatrix{BFP16{Dim}}} <: AbstractMatrix{Float32}
    data::A

    function BFP16Array{Dim}(data::A) where {Dim, A <: Union{Matrix{BFP16{Dim}}, NPUArray{BFP16{Dim}, 2}}}
        check_bfp16(Dim)
        size(data, 1) % BFP16_PAIR == 0 || error(
            "IRON: the memory of a `BFP16Array` has pairs of blocks of $BFP16_PAIR bytes along the first dimension, \
            which $(size(data, 1)) is not a multiple of"
        )
        return new{Dim, A}(data)
    end
end

# The bytes of two blocks, which hold 8 numbers along `Dim` and 16 across.
const BFP16_PAIR = 2 * BFP16_BYTES

check_bfp16(Dim) = Dim in (1, 2) || error("IRON: the exponents of a `BFP16Array{Dim}` are shared along dimension 1 or 2, not $Dim")

BFP16Array(data::Union{Matrix{BFP16{Dim}}, NPUArray{BFP16{Dim}, 2}}) where {Dim} = BFP16Array{Dim}(data)
BFP16Array(values::AbstractMatrix{<:Real}; dims::Integer) = BFP16Array{Int(dims)}(values)

function BFP16Array{Dim}(values::AbstractMatrix{<:Real}) where {Dim}
    check_bfp16(Dim)
    along, across = size(values, Dim), size(values, 3 - Dim)
    (along % 8 == 0 && across % 16 == 0) || error(
        "IRON: a `BFP16Array{$Dim}` has a multiple of 8 numbers along dimension $Dim and a multiple of 16 along \
        dimension $(3 - Dim), not $(size(values, 1)) x $(size(values, 2)): fill the matrix up with zeros"
    )
    data = Array{BFP16{Dim}, 2}(undef, along ÷ 8 * BFP16_PAIR, across ÷ 16)
    line = Vector{Float32}(undef, 8)
    for j in 1:across, g in 0:(along ÷ 8 - 1)
        for i in 1:8
            line[i] = Float32(Dim == 1 ? values[8 * g + i, j] : values[j, 8 * g + i])
        end
        run, byte = bfp16_line(g, j)
        encode_line!(view(data, byte:(byte + 8), run), line)
    end
    return BFP16Array{Dim}(data)
end

Base.parent(b::BFP16Array) = b.data
function Base.size(b::BFP16Array{Dim}) where {Dim}
    along, across = size(b.data, 1) ÷ BFP16_PAIR * 8, size(b.data, 2) * 16
    return Dim == 1 ? (along, across) : (across, along)
end

# Where the 8 numbers of group `g` (from 0) along the shared dimension are, at `j`
# (from 1) of the other: the column of the memory, and the byte in it that has
# their exponent. Their mantissas follow it.
@inline function bfp16_line(g::Int, j::Int)
    run, r = divrem(j - 1, 16)
    return run + 1, BFP16_PAIR * g + 9 * r + 1
end

# The exponent of an infinity or a NaN, and what an exponent is offset by: a
# mantissa `m` with the exponent `e` is `m * 2^(e - 133)`.
const BFP16_NAN = 0xff
const BFP16_BIAS = 127 + 6

# Write the exponent and the mantissas of the 8 numbers `x` to `bytes`.
function encode_line!(bytes, x::Vector{Float32})
    field(v) = Int(reinterpret(UInt32, v) >> 23 & 0xff)
    # The unit treats an infinity and a NaN as numbers with the exponent 255.
    significand(v) = copysign(1 + (reinterpret(UInt32, v) & 0x007fffff) / 2.0^23, v)
    mantissa(v, e) = field(v) == 0 ? 0 : round(Int, ldexp(significand(v), 6 + field(v) - e), RoundNearest)
    largest = maximum(field, x)
    e = largest + any(v -> mantissa(v, largest) > 127, x)
    # The exponent stays at 255 where a NaN rounds up past it.
    bytes[1] = reinterpret(eltype(bytes), UInt8(min(e, 255)))
    for i in 1:8
        bytes[i + 1] = reinterpret(eltype(bytes), Int8(mantissa(x[i], e)))
    end
    return nothing
end

@inline function Base.getindex(b::BFP16Array{Dim}, i::Int, j::Int) where {Dim}
    @boundscheck checkbounds(b, i, j)
    k, across = Dim == 1 ? (i, j) : (j, i)
    g, lane = divrem(k - 1, 8)
    run, byte = bfp16_line(g, across)
    e = reinterpret(UInt8, @inbounds b.data[byte, run])
    e == BFP16_NAN && return NaN32
    return ldexp(Float32(reinterpret(Int8, @inbounds b.data[byte + 1 + lane, run])), Int(e) - BFP16_BIAS)
end

NPUArray(b::BFP16Array) = NPUArray(b.data)
