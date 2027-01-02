# Matrix operands in low precision: how a matrix of packed codes or of MX blocks is
# stored so that the cores of a matrix product can take it a tile at a time, and
# the array that holds one.
#
# A core's tile of an operand has 64 rows, and what `vunpack` reads is a group: 64
# 4-bit codes, 128 6-bit codes, or the 1024 values of an MX superblock. A group
# need not fit in a column of a tile, so the matrix is stored in *chunks*: the
# fewest whole columns of a band of 64 rows whose elements, one column after
# another, are whole groups. That is one column for 4-bit codes, two for 6-bit
# codes and 16 for MX blocks. The chunks of a band follow each other along the
# second dimension and the bands along the first, so the DMA patterns that cut a
# plain matrix into tiles cut this one the same way, and a tile arrives in a core
# as whole groups.

# The rows of a band: the height of a core's tile of the operand.
const BAND_ROWS = 64

# The codes of a group of operand elements `T`, and the extent of one along the
# first dimension of a tile of `T`. An element stored on its own is its own group.
group_codes(::Type) = 1
group_codes(::Type{Packed{F}}) where {F} = UNIT_LANES * codes_per_unit(code_bits(check_packing(F)))
group_codes(::Type{MX{F}}) where {F} = (check_mx(F); MX_SUPERBLOCK * MX_BLOCK)
group_extent(::Type) = 1
group_extent(::Type{Packed{F}}) where {F} = UNIT_LANES * bytes_per_unit(code_bits(check_packing(F)))
group_extent(::Type{MX{F}}) where {F} = mx_superblock_bytes(code_bits(check_mx(F)))

"""
    chunk_columns(T, rows) -> Int

The columns of a tile of `rows` rows that make up a chunk of operand elements `T`.
"""
chunk_columns(::Type{T}, rows::Integer) where {T} = lcm(rows, group_codes(T)) ÷ rows

"""
    chunk_rows(T, rows) -> Int

The extent of a chunk (see [`chunk_columns`](@ref)) along the first dimension of a
tile of `T`: `rows` for elements stored one by one, and the bytes of the chunk's
groups for packed codes and MX blocks.
"""
chunk_rows(::Type{T}, rows::Integer) where {T} =
    rows * chunk_columns(T, rows) ÷ group_codes(T) * group_extent(T)

"""
    chunked(X::AbstractMatrix, rows, columns) -> Matrix

The elements of `X` in the order chunks of `columns` columns of bands of `rows`
rows store them: column `q` of the result holds, band after band, the columns of
chunk `q` end to end. `unchunked` is the inverse.
"""
function chunked(X::AbstractMatrix, rows::Integer, columns::Integer)
    P, Q = size(X)
    (P % rows == 0 && Q % columns == 0) || error(
        "IRON: a $P x $Q matrix is not whole chunks of $rows rows and $columns columns"
    )
    x = reshape(X, rows, P ÷ rows, columns, Q ÷ columns)
    return reshape(permutedims(x, (1, 3, 2, 4)), P * columns, Q ÷ columns)
end

function unchunked(X::AbstractMatrix, rows::Integer, columns::Integer)
    P, Q = size(X, 1) ÷ columns, size(X, 2) * columns
    x = reshape(X, rows, columns, P ÷ rows, Q ÷ columns)
    return reshape(permutedims(x, (1, 3, 2, 4)), P, Q)
end

# `X` with zeros below and to the right, up to size `dims`.
function zero_padded(X::AbstractMatrix{E}, dims::Dims{2}) where {E}
    padded = zeros(E, dims)
    padded[axes(X)...] .= X
    return padded
end

# The size a matrix of size `dims` is stored at as bands of chunks of `T`: whole
# bands, and at least one tile of columns in whole chunks. The columns are a
# multiple of 4 as well, so that any run of them starts on a 32-bit word of
# whatever they are multiplied with.
function stored_size(::Type{T}, dims::Dims{2}) where {T}
    columns = lcm(chunk_columns(T, BAND_ROWS), 4)
    return (cld(dims[1], BAND_ROWS) * BAND_ROWS, max(cld(dims[2], columns) * columns, BAND_ROWS))
end

"""
    QuantizedMatrix{T}
    QuantizedMatrix{Packed{F}}(W::AbstractMatrix)
    QuantizedMatrix{MX{F}}(W::AbstractMatrix{<:Real}; clamp=true)
    QuantizedMatrix(p::PackedArray{F,2})
    QuantizedMatrix(mx::MXArray{F,2})

A matrix on the NPU in low precision, as an operand of `*`, [`mul!`](@ref) and
[`@fuse`](@ref): its elements are [`Packed`](@ref) codes of a 4-bit or 6-bit
microfloat `F`, or [`MX`](@ref) blocks with elements `F` (a microfloat, or `Int8`
for MXINT8). The cores decode it to `BFloat16` a tile at a time, so it multiplies
with `BFloat16` matrices and with other low-precision ones, and the product is
`Float32`.

From a matrix `W`, the elements are converted to `F`, or for MX to blocks of 32
along the first dimension as [`MXArray`](@ref) converts them (`clamp` is passed
on). From a `PackedArray` or an `MXArray` the codes are taken as they are.

A microfloat that fills a byte needs none of this: `NPUArray(F.(W))` is an operand
as it is.

The matrix is stored in the layout the cores read, which is not that of
`PackedArray` and `MXArray`: bands of 64 rows, each a row of chunks that are whole
groups of codes or whole superblocks (see `chunk_columns`). `W` is padded with
zeros for that, to whole bands and to at least 64 columns in whole chunks and
multiples of 4, so any size is accepted; `size` is that of `W`. `Array(q)` gives the elements back, as `F` for packed codes and as the
`Float32` values for MX blocks, which is what a host reference of the product
multiplies.
"""
struct QuantizedMatrix{T <: Union{Packed, MX}}
    data::NPUArray{T, 2}
    dims::Dims{2}

    function QuantizedMatrix{T}(data::NPUArray{T, 2}, dims::Dims{2}) where {T <: Union{Packed, MX}}
        rows, columns = stored_size(T, dims)
        stored = (rows ÷ BAND_ROWS * chunk_rows(T, BAND_ROWS), columns ÷ chunk_columns(T, BAND_ROWS))
        size(data) == stored || error(
            "IRON: a $(dims[1]) x $(dims[2]) matrix of $T is stored as \
            $(stored[1]) x $(stored[2]), not $(join(size(data), " x "))"
        )
        return new{T}(data, dims)
    end
end

# The matrix `W` as a `QuantizedMatrix` stores it: padded, in chunks, as a
# `PackedArray` or an `MXArray` of the chunks' columns.
function chunk_storage(::Type{Packed{F}}, W::AbstractMatrix) where {F}
    check_packing(F)
    codes = zero_padded(convert(AbstractMatrix{F}, W), stored_size(Packed{F}, size(W)))
    return pack(chunked(codes, BAND_ROWS, chunk_columns(Packed{F}, BAND_ROWS)))
end

function chunk_storage(::Type{MX{F}}, W::AbstractMatrix{<:Real}; clamp::Bool = true) where {F}
    check_mx(F)
    values = zero_padded(convert(AbstractMatrix{Float32}, W), stored_size(MX{F}, size(W)))
    return MXArray{F}(chunked(values, BAND_ROWS, chunk_columns(MX{F}, BAND_ROWS)); clamp)
end

# Blocks of 32 along the first dimension stay the blocks they are: a band is two
# rows of them.
function chunk_storage(::Type{MX{F}}, mx::MXArray{F, 2}) where {F}
    columns = chunk_columns(MX{F}, BAND_ROWS)
    blocks = BAND_ROWS ÷ MX_BLOCK
    rows, wide = stored_size(MX{F}, size(mx))
    return MXArray(
        chunked(zero_padded(scales(mx), (rows ÷ MX_BLOCK, wide)), blocks, columns),
        chunked(zero_padded(elements(mx), (rows, wide)), BAND_ROWS, columns),
    )
end

# The matrix of size `dims` that the bytes `data` store in chunks.
function chunk_values(data::Matrix{Packed{F}}, dims::Dims{2}) where {F}
    stored = unchunked(Array(PackedArray(data)), BAND_ROWS, chunk_columns(Packed{F}, BAND_ROWS))
    return stored[1:dims[1], 1:dims[2]]
end
function chunk_values(data::Matrix{MX{F}}, dims::Dims{2}) where {F}
    stored = unchunked(Array(MXArray(data)), BAND_ROWS, chunk_columns(MX{F}, BAND_ROWS))
    return stored[1:dims[1], 1:dims[2]]
end

QuantizedMatrix{Packed{F}}(W::AbstractMatrix) where {F} =
    QuantizedMatrix{Packed{F}}(NPUArray(chunk_storage(Packed{F}, W)), size(W))
QuantizedMatrix{MX{F}}(W::AbstractMatrix{<:Real}; clamp::Bool = true) where {F} =
    QuantizedMatrix{MX{F}}(NPUArray(chunk_storage(MX{F}, W; clamp)), size(W))
QuantizedMatrix(p::PackedArray{F, 2}) where {F} = QuantizedMatrix{Packed{F}}(p)
QuantizedMatrix(mx::MXArray{F, 2}) where {F} =
    QuantizedMatrix{MX{F}}(NPUArray(chunk_storage(MX{F}, mx)), size(mx))

Base.size(q::QuantizedMatrix) = q.dims
Base.size(q::QuantizedMatrix, d::Integer) = d <= 2 ? q.dims[d] : 1
Base.eltype(::QuantizedMatrix{T}) where {T} = T
Base.eltype(::Type{QuantizedMatrix{T}}) where {T} = T
Base.ndims(::QuantizedMatrix) = 2

"""
    Array(q::QuantizedMatrix) -> Matrix

The elements of `q` on the host: of the microfloat type for packed codes, and the
`Float32` values, elements times scales, for MX blocks.
"""
Base.Array(q::QuantizedMatrix) = chunk_values(Array(q.data), q.dims)

function Base.show(io::IO, q::QuantizedMatrix{T}) where {T}
    return print(io, q.dims[1], "×", q.dims[2], " QuantizedMatrix{", T, "}")
end

# What `*` takes as an operand, the `NPUArray` that holds one, and the element
# type it is stored in.
const MatrixOperand = Union{NPUArray{<:Any, 2}, QuantizedMatrix}
storage(x::NPUArray) = x
storage(q::QuantizedMatrix) = q.data

"""
    operand_family(T) -> Type

The element type operands stored as `T` are multiplied in: `Int8` for itself, and
`BFloat16` for itself and for everything a core decodes to it, which is a
microfloat stored one code per byte, [`Packed`](@ref) codes and [`MX`](@ref)
blocks.
"""
operand_family(::Type{Int8}) = Int8
operand_family(::Type{BFloat16}) = BFloat16
operand_family(::Type{<:Union{Packed, MX}}) = BFloat16
function operand_family(::Type{T}) where {T}
    why = microfloat_format(T) === nothing ? "$T is not one of them" : bf16_obstacle(microfloat_format(T))
    why === nothing || error(
        "IRON: the NPU multiplies matrices of Int8, of BFloat16 and of what decodes \
        to BFloat16 (microfloats, Packed codes and MX blocks): $why"
    )
    return BFloat16
end

# Whether operand elements `T` are stored in groups, and so in chunks.
is_grouped(::Type{T}) where {T} = T <: Union{Packed, MX}

# Whether a core decodes operand tiles of `T` before it multiplies them.
is_decoded(::Type{T}) where {T} = T !== Int8 && T !== BFloat16
