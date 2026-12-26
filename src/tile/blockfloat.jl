# Tiles in block floating point, `bfp16ebs8`: `nt.bfp16`, `nt.BFP16Tile`, and
# products of such tiles. The file is part of the module `NPUTile`.
#
# The vector unit multiplies blocks of 8x8 numbers that share exponents by 8 and
# adds the product to a block of `Float32` in one instruction. The tiles of a
# kernel are plain matrices, so a core gathers their blocks of 8x8 and converts
# them (`nt.bfp16`), or loads blocks that the host made (see `../bfp16.jl`). The
# sums are in blocks of 8x8 as those of products of `Int8` are (see `integers.jl`
# and `layouts.jl`).

using ..IRON: BFP16, BLOCK_BYTES, load_floats, store_floats!, to_shared_exponents, multiply_floats, vzip_wide

# What a product of tiles in blocks is marked with (`coded` of `nputile.mac`): `K`
# are the columns of its first factor.
struct BlockFloat{K} end

"""
    nt.BFP16Tile{Shape, Dim, S}

A matrix of `Shape` numbers in the memory of a core in block floating point
(`bfp16ebs8`): every 8 numbers that follow each other along dimension `Dim` share
an exponent. [`nt.bfp16`](@ref) makes one of a tile of `BFloat16`, and
[`nt.load`](@ref) one of a [`BFP16Array`](@ref IRON.BFP16Array) that is on the NPU.

It is a factor of a product that is many times as fast as one of `BFloat16`:

    acc = muladd(a, b, acc)

with `a` an `M x K` tile with `Dim = 2`, `b` a `K x N` tile with `Dim = 1`, and `acc`
an `M x N` tile of `Float32`. `a * b` is the product in `BFloat16`, and
`mul!(c, a, b)` the one that sets a tile of `Float32`. Any other product with such
a tile is an error when the kernel is compiled: nothing else than `nt.bfp16` rounds
a tile to blocks.

`size` counts numbers. The tile has no elements to read or write one at a time:
`BFloat16.(t)` converts all of it back, and rounds nothing (see [`nt.bfp16`](@ref)).
No other broadcast takes one: write `BFloat16.(t) .* 2` for `t .* 2`.
"""
struct BFP16Tile{Shape, Dim, S}
    # The blocks in the order that a product reads them (see `run_bytes`): a
    # column of bytes for every 16 numbers across `Dim`.
    blocks::S
end
@inline BFP16Tile{Shape, Dim}(blocks::S) where {Shape, Dim, S} = BFP16Tile{Shape, Dim, S}(blocks)

Base.size(::BFP16Tile{Shape}) where {Shape} = Shape
Base.size(::BFP16Tile{Shape}, d::Integer) where {Shape} = Shape[d]
Base.eltype(::Type{<:BFP16Tile}) = BFloat16

const BFP16_DIMS_PROBLEM = "`nt.bfp16(tile; dims)` takes `dims = 1` or `dims = 2`, the dimension along which 8 numbers share an \
    exponent: `dims = 2` for the first factor of a product, and `dims = 1` for the second. It has to be known when the kernel \
    is compiled: a literal, or a part of an `nt.Constant`"
const BFP16_TYPE_PROBLEM = "`nt.bfp16(tile; dims)` takes a tile that is a matrix of `BFloat16`. Convert others first, as \
    `nt.bfp16(BFloat16.(tile); dims = 1)` does"
const BFP16_SIZE_PROBLEM = "`nt.bfp16(tile; dims)` takes a tile with a multiple of 8 numbers along `dims` and a multiple of 16 \
    along the other dimension"

"""
    nt.bfp16(tile; dims) -> BFP16Tile

Round a tile that is a matrix of `BFloat16` to block floating point
(`bfp16ebs8`): every 8 numbers that follow each other along dimension `dims` get
one exponent, that of the largest of them, and keep 7 bits and a sign each. The
result is an [`nt.BFP16Tile`](@ref), a factor of fast products. The first factor
has its exponents along its rows, and the second along its columns, so that both
have them along the dimension that a product sums over:

    a = nt.bfp16(nt.load(A, (i, p), (M, K)); dims = 2)
    b = nt.bfp16(nt.load(B, (p, j), (K, N)); dims = 1)
    acc = muladd(a, b, acc)

It is for products that tolerate an error of about 1%, as the layers of many
neural networks do. `muladd` of tiles of `BFloat16` is exact in its products.

  - For factors of similar magnitude, such as normally distributed ones, the
    result of a product is off by about 1%, as the norm of the error over the norm
    of the result. The sums themselves are in `Float32`.
  - An outlier costs the 7 numbers that share its exponent their precision. Each
    is off by up to 1/128 of the outlier's magnitude, and those smaller than 1/256
    of it become zero.
  - Halves are rounded to even, and subnormal numbers become zero.
  - If one of the 8 is infinite or NaN, or the largest `BFloat16`, all 8 count as
    NaN, and so does every sum that one of them is a part of. The most negative
    `BFloat16` becomes `-2^128`, which reads as `-Inf`, and the other 7 stay finite.

`BFloat16.(t)` converts the result back. This is exact for all numbers from
`2^-126` up in magnitude, below which a core has none: they become zero.

`dims` is 1 or 2, a constant of the kernel. The tile has a multiple of 8 numbers
along `dims` and a multiple of 16 along the other dimension.

A core converts a tile once and keeps the result for as long as it is used, so a
tile that several products use is converted ahead of them, and before a loop if it
does not change in it. If only one product uses the result, and no loop or
condition is between the two, the conversion is a part of the product, which
converts the first factor 64 columns at a time and takes less memory.

A core that calls it rounds halves to even, so it cannot have a [`vsrs`](@ref IRON.vsrs) with
a shift as well, which is an error.
"""
@inline bfp16(t; dims = nothing) = kernel_problem(BFP16_TYPE_PROBLEM)
# With `dims` that are not known, the last call stays in the code of the kernel,
# which is an error then as well.
@inline function bfp16(t::MatrixTile{BFloat16}; dims = nothing)
    dims === 1 && return new_blocks(t, Val(1))
    dims === 2 && return new_blocks(t, Val(2))
    return kernel_problem(BFP16_DIMS_PROBLEM)
end
@inline function new_blocks(t::MatrixTile{BFloat16, R, C}, ::Val{Dim}) where {R, C, Dim}
    along, across = Dim == 1 ? (R, C) : (C, R)
    (along % 8 == 0 && across % 16 == 0) || kernel_problem(BFP16_SIZE_PROBLEM)
    blocks = new_tile(Tile{BFP16{Dim}, Tuple{run_bytes(along), across ÷ 16}})
    convert_blocks!(blocks, t)
    return BFP16Tile{(R, C), Dim}(blocks)
end

"""
    convert_blocks!(blocks, tile)

Round `tile` to block floating point into `blocks`, the storage of a
[`nt.BFP16Tile`](@ref). It is an operation of its own so that the compiler can make
it a part of the product that uses the blocks (see `join_conversions!`).
"""
@intrinsic convert_blocks!(blocks::Tile, tile::Tile{BFloat16})::Nothing
@inline converted_blocks!(blocks::Tile{BFP16{2}}, a::MatrixTile{BFloat16, M, K}) where {M, K} = convert_first!(blocks, a, 0, Val(K))
@inline converted_blocks!(blocks::Tile{BFP16{1}}, b::MatrixTile{BFloat16, K, N}) where {K, N} = convert_second!(blocks, b, Val(K))

# --- products -------------------------------------------------------------------------------

const FIRST_DIM_PROBLEM = "the first factor of a product in block floating point has an exponent for every 8 numbers of a row, \
    and this one has them for columns: make it with `nt.bfp16(a; dims = 2)`, or load it from a `BFP16Array{2}`"
const SECOND_DIM_PROBLEM = "the second factor of a product in block floating point has an exponent for every 8 numbers of a \
    column, and this one has them for rows: make it with `nt.bfp16(b; dims = 1)`, or load it from a `BFP16Array{1}`"
const PLAIN_FACTOR_PROBLEM = "a product of a tile in block floating point takes both factors in blocks, and rounds none by \
    itself: convert the other one with `nt.bfp16(a; dims = 2)` if it is the first or `nt.bfp16(b; dims = 1)` if it is the \
    second, or this one back with `BFloat16.(t)`"
const BLOCK_SIZES_PROBLEM = "a product of tiles in block floating point takes factors of `M x K` and `K x N` numbers and adds \
    their product to a tile of `Float32`, `M x N`"
const BLOCK_PART_PROBLEM = "a tile in block floating point has no parts and no elements: take the part of the tile of `BFloat16` \
    and convert that with `nt.bfp16`, or convert this tile back with `BFloat16.(t)`"
const BLOCK_STORE_PROBLEM = "a tile in block floating point is not stored: convert it back with `BFloat16.(t)`"

@inline function check_blocks(a::BFP16Tile{SA, DA}, b::BFP16Tile{SB, DB}) where {SA, DA, SB, DB}
    DA == 2 || kernel_problem(FIRST_DIM_PROBLEM)
    DB == 1 || kernel_problem(SECOND_DIM_PROBLEM)
    SA[2] == SB[1] || kernel_problem(BLOCK_SIZES_PROBLEM)
    return nothing
end
@inline function blocks_mac(a::BFP16Tile{SA}, b::BFP16Tile, c) where {SA}
    check_blocks(a, b)
    c isa MatrixTile{Float32} && size(c) == (size(a, 1), size(b, 2)) || kernel_problem(BLOCK_SIZES_PROBLEM)
    return tile_mac(a.blocks, b.blocks, c, Val(BlockFloat{SA[2]}))
end
const PlainTile = Union{Tile, QuantizedTile}
@inline Base.muladd(a::BFP16Tile, b::BFP16Tile, c::Tile) = blocks_mac(a, b, tile_copy(c))
@inline Base.muladd(a::BFP16Tile, b::PlainTile, c::Tile) = kernel_problem(PLAIN_FACTOR_PROBLEM)
@inline Base.muladd(a::PlainTile, b::BFP16Tile, c::Tile) = kernel_problem(PLAIN_FACTOR_PROBLEM)
@inline function Base.:*(a::BFP16Tile, b::BFP16Tile)
    check_blocks(a, b)
    return BFloat16.(blocks_mac(a, b, filled_tile(Tile{Float32, Tuple{size(a, 1), size(b, 2)}}, 0.0f0)))
end
@inline Base.:*(a::BFP16Tile, b::PlainTile) = kernel_problem(PLAIN_FACTOR_PROBLEM)
@inline Base.:*(a::PlainTile, b::BFP16Tile) = kernel_problem(PLAIN_FACTOR_PROBLEM)
@inline function LinearAlgebra.mul!(c::Tile, a::BFP16Tile, b::BFP16Tile, α::Bool, β::Bool)
    (α && β) || kernel_problem(MUL_PROBLEM)
    blocks_mac(a, b, c)
    return c
end
@inline LinearAlgebra.mul!(c::Tile, a::BFP16Tile, b::BFP16Tile) = mul!(fill!(c, zero(eltype(c))), a, b, true, true)
@inline LinearAlgebra.mul!(c::Tile, a::BFP16Tile, b::PlainTile, rest...) = kernel_problem(PLAIN_FACTOR_PROBLEM)
@inline LinearAlgebra.mul!(c::Tile, a::PlainTile, b::BFP16Tile, rest...) = kernel_problem(PLAIN_FACTOR_PROBLEM)

@inline Base.getindex(::BFP16Tile, I...) = kernel_problem(BLOCK_PART_PROBLEM)
@inline Base.setindex!(::BFP16Tile, x, I...) = kernel_problem(BLOCK_PART_PROBLEM)
@inline extract(::BFP16Tile, index, shape) = kernel_problem(BLOCK_PART_PROBLEM)
@inline store(::Union{TileArray, TiledView}, index, ::BFP16Tile; options...) = kernel_problem(BLOCK_STORE_PROBLEM)

# --- loading --------------------------------------------------------------------------------

"""
    nt.BFP16TileArray{Dim}

What a tile kernel has of a [`BFP16Array`](@ref IRON.BFP16Array) that is on the NPU.
[`nt.load`](@ref), which gives an [`nt.BFP16Tile`](@ref), [`nt.eachtile`](@ref),
`size` and [`nt.num_tiles`](@ref) apply to it as to a [`nt.TileArray`](@ref), in
numbers; there is no `nt.store`.

A tile has a multiple of 32 numbers along `Dim` and a multiple of 16 along the other
dimension, and `step` a multiple of 8 and of 16. Past the end of the array a
tile holds zeros.
"""
struct BFP16TileArray{Dim}
    blocks::TileArray{BFP16{Dim}, 2}
    dims::Dims{2}
end

# `nt.eachtile`'s result for a `BFP16TileArray`.
struct BFP16Tiles{Dim, Shape, V}
    blocks::V
end

@inline Base.size(a::BFP16TileArray) = a.dims
@inline Base.size(a::BFP16TileArray, d::Integer) = a.dims[d]
Base.ndims(::Type{<:BFP16TileArray}) = 2
Base.ndims(a::BFP16TileArray) = 2
Base.eltype(::Type{<:BFP16TileArray}) = BFloat16
@inline num_tiles(a::BFP16TileArray, axis::Integer, shape::Tuple) = cld(size(a, axis), shape[axis])

# A run of a loaded tile starts where the one before it ends, and each has to start
# at a multiple of 64 bytes: from other places `aiecc` of mlir-aie 1.5.0 makes loads
# of the wrong bytes (see `run_bytes`). 8 is enough with an `mlir_aie_jll` that has
# "[AIEVec] AIE2P: fill before every pop of a bfp16 load stream that may be
# unaligned".
const LOADED_ALONG = 32
block_load_problem(Dim, along, across) = "the exponents of this `BFP16Array{$Dim}` are shared along dimension $Dim, so a tile of it \
    has a multiple of $LOADED_ALONG $along and a multiple of 16 $across, and the tiles of `nt.eachtile` are a multiple of 8 $along and of \
    16 $across apart. The first factor of a product is from a `BFP16Array{2}`, and the second from a `BFP16Array{1}`"
const COLUMN_LOAD_PROBLEM = block_load_problem(1, "rows", "columns")
const ROW_LOAD_PROBLEM = block_load_problem(2, "columns", "rows")
const BLOCK_EDGE_PROBLEM = "the tiles of a `BFP16Array` are padded with zeros past its end: they take no `padding_mode`, no \
    `hold` and no `edge` but `:pad`"

# The size in memory of `dims` numbers, whole blocks of them.
@inline block_size(::Val{1}, dims::Dims{2}) = (dims[1] ÷ 8 * 2 * BLOCK_BYTES, dims[2] ÷ 16)
@inline block_size(::Val{2}, dims::Dims{2}) = block_size(Val(1), (dims[2], dims[1]))

@inline function eachtile(
        a::BFP16TileArray{Dim}, shape::NTuple{2, Integer};
        step::NTuple{2, Integer} = shape, padding_mode = PaddingMode.Zero, edge = :pad, hold::Integer = 0,
    ) where {Dim}
    dims, steps, ends = map(Int, shape), map(Int, step), edges(edge, Val(2))
    (hold == 0 && padding_mode === PaddingMode.Zero && ends === (:pad, :pad)) || kernel_problem(BLOCK_EDGE_PROBLEM)
    (all(>(0), dims) && all(>(0), steps) && dims[Dim] % LOADED_ALONG == 0 && dims[3 - Dim] % 16 == 0 && steps[Dim] % 8 == 0 && steps[3 - Dim] % 16 == 0) ||
        kernel_problem(Dim == 1 ? COLUMN_LOAD_PROBLEM : ROW_LOAD_PROBLEM)
    view = TiledView{TileArray{BFP16{Dim}, 2}, block_size(Val(Dim), dims), block_size(Val(Dim), steps), PaddingMode.Zero, ends, 0}(a.blocks)
    return BFP16Tiles{Dim, dims, typeof(view)}(view)
end
@inline load(a::BFP16TileArray, index, shape::NTuple{2, Integer}; options...) = load(eachtile(a, shape; options...), index)
@inline load(a::BFP16TileArray; index, shape, options...) = load(a, index, shape; options...)
@inline load(v::BFP16Tiles{1, Shape}, index::NTuple{2, Integer}) where {Shape} = BFP16Tile{Shape, 1}(load(v.blocks, index))
# The columns of the memory are rows of the matrix.
@inline load(v::BFP16Tiles{2, Shape}, index::NTuple{2, Integer}) where {Shape} = BFP16Tile{Shape, 2}(load(v.blocks, (index[2], index[1])))
@inline store(a::BFP16TileArray, args...; options...) = kernel_problem(BLOCK_STORE_PROBLEM)

# The columns of the first factor that are converted at a time.
const CONVERTED_COLUMNS = 64

# Blocks are kept in the order that the product reads them: two rows of blocks of
# the first factor in turn along `K`, and then the next two; for the second
# factor the same with two columns of blocks. Two such rows or columns, of
# `columns` numbers each, are a run of this many bytes. It starts at a multiple of
# 64 bytes: the code that `aiecc` (mlir-aie 1.5.0) makes of a loop over a run
# loads 9 vectors for 8 blocks, which are the blocks only from such a place on.
run_bytes(columns::Int) = cld(2 * BLOCK_BYTES * (columns ÷ 8), 64) * 64

# The code of `nputile.mac` for tiles in blocks: the sums `c` are in blocks, and so
# are the factors, or they are tiles of `BFloat16` that it converts: the second
# whole, into `bs`, and the first a part at a time, into `as`.
@inline function mac_code!(
        c::MatrixTile{Float32, M, N}, a::MatrixTile{BFloat16, M, K}, b::MatrixTile{BFloat16, L, N}, bs::Tile{Int8}, as::Tile{Int8},
        ::Val{BlockFloat{K}}, ::Val, ::Val,
    ) where {M, N, K, L}
    convert_second!(bs, b, Val(K))
    return mac_parts!(c, a, as, bs, Val(run_bytes(K)))
end
@inline mac_code!(
    c::MatrixTile{Float32, M, N}, a::MatrixTile{BFloat16, M, K}, b::Tile{BFP16{1}, Tuple{P, Q}}, as::Tile{Int8},
    ::Val{BlockFloat{K}}, ::Val, ::Val,
) where {M, N, K, P, Q} = mac_parts!(c, a, as, b, Val(P))
@inline function mac_code!(
        c::MatrixTile{Float32, M, N}, a::Tile{BFP16{2}, Tuple{P, Q}}, b::MatrixTile{BFloat16, L, N}, bs::Tile{Int8},
        ::Val{BlockFloat{K}}, ::Val, ::Val,
    ) where {M, N, K, L, P, Q}
    convert_second!(bs, b, Val(K))
    return mac_whole!(c, a, bs, Val(K), Val(run_bytes(K)))
end
@inline mac_code!(
    c::MatrixTile{Float32, M, N}, a::Tile{BFP16{2}, Tuple{P, Q}}, b::Tile{BFP16{1}, Tuple{R, S}}, ::Val{BlockFloat{K}}, ::Val, ::Val,
) where {M, N, K, P, Q, R, S} = mac_whole!(c, a, b, Val(K), Val(R))

mac_work(::Type{<:Tile{Float32, Tuple{M, N}}}, A::Type, B::Type, ::Val{BlockFloat{K}}, ::Val{U}) where {M, N, K, U} = (
    (eltype(B) === BFloat16 ? (Tile{Int8, Tuple{run_bytes(K) * (N ÷ 16)}},) : ())...,
    (eltype(A) === BFloat16 ? (Tile{Int8, Tuple{run_bytes(min(K, CONVERTED_COLUMNS)) * (M ÷ 16)}},) : ())...,
)

@inline function mac_whole!(
        c::MatrixTile{Float32, M, N}, a::Tile{BFP16{2}, Tuple{P, Q}}, b::Tile, ::Val{K}, ::Val{R},
    ) where {M, N, K, P, Q, R}
    mac_blocks!(tile_view(Tile{Float32, Tuple{M * N}}, c, 0), a, b, 0, Val((M ÷ 8, N ÷ 8, K ÷ 8, P, R)))
    return c
end

# The product with `a`, converted into `as` a part at a time, and `b`, whose runs
# take `R` bytes.
@generated function mac_parts!(
        c::MatrixTile{Float32, M, N}, a::MatrixTile{BFloat16, M, K}, as::Tile{Int8}, b::Tile, ::Val{R},
    ) where {M, N, K, R}
    width = min(K, CONVERTED_COLUMNS)
    count, rest = divrem(K, width)
    blocks(columns) = (M ÷ 8, N ÷ 8, columns ÷ 8, run_bytes(columns), R)
    last_part = quote
        convert_first!(as, a, $(K - rest), Val($rest))
        mac_blocks!(cs, as, b, $((K - rest) ÷ 8), Val($(blocks(rest))))
    end
    rest == 0 && (last_part = nothing)
    return quote
        Base.@_inline_meta
        cs = tile_view(Tile{Float32, Tuple{$(M * N)}}, c, 0)
        for p in 0:$(count - 1)
            convert_first!(as, a, $width * p, Val($width))
            mac_blocks!(cs, as, b, $(width ÷ 8) * p, Val($(blocks(width))))
        end
        $last_part
        return c
    end
end

# The four blocks of 8x8 of 8 columns of 32 rows, each as the vectors of its
# first and its last 4 columns: twice the transpose of a 4x4 matrix whose
# elements are 8 numbers.
@inline function gathered(v::NTuple{8, Vec{32, BFloat16}})
    return map(tuple, transposed_wide(v[1], v[2], v[3], v[4]), transposed_wide(v[5], v[6], v[7], v[8]))
end
@inline transposed_wide(a, b, c, d) = zipped_pairs(zipped_wide(a, b, c, d))
@inline zipped_wide(a, b, c, d) = (
    vzip_wide(a, c, Val(1), Val(16)), vzip_wide(b, d, Val(1), Val(16)),
    vzip_wide(a, c, Val(2), Val(16)), vzip_wide(b, d, Val(2), Val(16)),
)
@inline zipped_pairs(v::NTuple{4, Vec{32, BFloat16}}) = (
    vzip_wide(v[1], v[2], Val(1), Val(16)), vzip_wide(v[1], v[2], Val(2), Val(16)),
    vzip_wide(v[3], v[4], Val(1), Val(16)), vzip_wide(v[3], v[4], Val(2), Val(16)),
)

# The code that converts 8 columns of the `rows` rows of a matrix with columns of
# `stride` numbers: those of the tile `columns`, from its start on. `place(r)` is
# the byte of the tile `out` that the block of rows `8r + 1` to `8r + 8` goes to.
# The tiles are views that start where they are needed, which leaves constant
# offsets, and the unit adds those itself.
function converted_columns(columns, stride, rows, out, place, by_rows)
    # The last rows are the last 32, some of them twice. A tile of 16 rows is half
    # of the vectors, and the other half is not used.
    held = min(rows, 32)
    return map(unique([0:32:(rows - 32); rows - held])) do row
        vectors = map(0:7) do c
            q, r = divrem(c * stride + row, 32)
            v = :(vload(Vec{32, BFloat16}, $columns, $(32 * q + 1)))
            r == 0 && return v
            w = r + held > 32 ? :(vload(Vec{32, BFloat16}, $columns, $(32 * q + 33))) : v
            return :(vwindow($v, $w, $r))
        end
        quote
            blocks = gathered(($(vectors...),))
            $((:(store_floats!(to_shared_exponents(blocks[$(b + 1)]..., Val($by_rows)), $out, $(place(row ÷ 8 + b)))) for b in 0:(held ÷ 8 - 1))...)
        end
    end
end

# Columns `first + 1` to `first + C` of the first factor, and the first `U` rows of
# the second, converted.
@generated function convert_first!(out::Tile{B}, a::MatrixTile{BFloat16, M, K}, first::Int, ::Val{C}) where {B, M, K, C}
    run = run_bytes(C)
    place(r) = run * (r ÷ 2) + BLOCK_BYTES * (r % 2)
    return quote
        Base.@_inline_meta
        for g in 0:$(C ÷ 8 - 1)
            columns = tile_view(Tile{BFloat16, Tuple{$(8 * M)}}, a, $M * first + $(8 * M) * g)
            to = tile_view(Tile{B, Tuple{$(run * (M ÷ 16 - 1) + 2 * BLOCK_BYTES)}}, out, $(2 * BLOCK_BYTES) * g)
            $(converted_columns(:columns, M, M, :to, place, true)...)
        end
        return nothing
    end
end
@generated function convert_second!(out::Tile{B}, b::MatrixTile{BFloat16, K, N}, ::Val{U}) where {B, K, N, U}
    run = run_bytes(U)
    code(second) = quote
        columns = tile_view(Tile{BFloat16, Tuple{$(8 * K)}}, b, $(16 * K) * g + $(8 * K * second))
        $(converted_columns(:columns, K, U, :to, r -> BLOCK_BYTES * (2 * r + second), false)...)
    end
    return quote
        Base.@_inline_meta
        for g in 0:$(N ÷ 16 - 1)
            to = tile_view(Tile{B, Tuple{$run}}, out, $run * g)
            $(code(0))
            $(code(1))
        end
        return nothing
    end
end

# The product of `a`, `KB` columns of `MB` blocks, and as many blocks of each of the
# `NB` columns of `b`, from `first` on, a multiple of 4. The runs of the two take
# `P` and `R` bytes. It is added to the blocks `c`, 2x2 blocks of the sums at once,
# which gives the unit a product to start in every cycle.
@generated function mac_blocks!(c::Tile{Float32}, a::Tile, b::Tile, first::Int, ::Val{Blocks}) where {Blocks}
    MB, NB, KB, P, R = Blocks
    flat(T) = Tile{eltype(T), Tuple{length(T)}}
    accs = [Symbol(:acc, i, j) for i in 0:1, j in 0:1]
    places = [64 * (i + MB * j) + 1 for i in 0:1, j in 0:1]
    function step(k, u)
        at(start) = :($start + $(2 * BLOCK_BYTES) * $k + $(2 * BLOCK_BYTES * u))
        return quote
            a0, a1 = load_floats(a, $(at(:left))), load_floats(a, $(at(:(left + $BLOCK_BYTES))))
            b0, b1 = load_floats(b, $(at(:right))), load_floats(b, $(at(:(right + $BLOCK_BYTES))))
            $((:($(accs[i + 1, j + 1]) = multiply_floats($(Symbol(:a, i)), $(Symbol(:b, j)), $(accs[i + 1, j + 1]))) for i in 0:1, j in 0:1)...)
        end
    end
    # Four steps an iteration read 8 blocks of each factor, which are 9 vectors.
    whole = KB ÷ 4
    steps = quote
        for k in 0:$(whole - 1)
            $((step(:(4 * k), u) for u in 0:3)...)
        end
    end
    whole == 0 && (steps = nothing)
    return quote
        Base.@_inline_meta
        a, b = tile_view($(flat(a)), a, 0), tile_view($(flat(b)), b, 0)
        for n in 0:$(NB ÷ 2 - 1), m in 0:$(MB ÷ 2 - 1)
            left = $P * m
            right = $R * n + $(2 * BLOCK_BYTES) * first
            sums = tile_view(Tile{Float32, Tuple{$(64 * (MB + 2))}}, c, $(128 * MB) * n + 128 * m)
            $((:($acc = vload(Mat{8, 8, Float32}, sums, $place)) for (acc, place) in zip(accs, places))...)
            $steps
            $((step(0, u) for u in (4 * whole):(KB - 1))...)
            $((:(vstore!($acc, sums, $place)) for (acc, place) in zip(accs, places))...)
        end
        return nothing
    end
end

# Sums of `Float32` in blocks and back (see `in_blocks!`), 8 columns at a time:
# two columns of 16 rows are a quarter of two blocks each.
@inline in_blocks!(c::MatrixTile{Float32}, held::Tile{Float32}) = reordered!(c, held, Val(true))
@inline in_columns!(c::MatrixTile{Float32}, held::Tile{Float32}) = reordered!(c, held, Val(false))
layout_work(::Type{<:MatrixTile{Float32, M, N}}) where {M, N} = (Tile{Float32, Tuple{M * 8}},)
@generated function reordered!(c::MatrixTile{Float32, M, N}, held::Tile{Float32}, ::Val{Blocks}) where {M, N, Blocks}
    moves = map(0:3) do j
        # From 0: a pair of columns, and the same quarter of two blocks.
        columns, blocks = (2 * M * j, 2 * M * j + M), (16 * j, 16 * j + 64)
        from, to = Blocks ? (columns, blocks) : (blocks, columns)
        x, y = Symbol(:x, j), Symbol(:y, j)
        load = quote
            $x = vload(Vec{16, Float32}, from, $(from[1] + 1))
            $y = vload(Vec{16, Float32}, from, $(from[2] + 1))
        end
        store = quote
            vstore!(vzip_wide($x, $y, Val(1), Val(32)), to, $(to[1] + 1))
            vstore!(vzip_wide($x, $y, Val(2), Val(32)), to, $(to[2] + 1))
        end
        (load, store)
    end
    # What 16 rows of the columns take, and what two blocks do. A view that starts
    # where an iteration does leaves constant offsets, which the unit adds itself.
    reads, writes = Blocks ? (16, 128) : (128, 16)
    rows, pair = Tile{Float32, Tuple{7 * M + 16}}, Tile{Float32, Tuple{128}}
    From, To = Blocks ? (rows, pair) : (pair, rows)
    return quote
        Base.@_inline_meta
        for g in 0:$(N ÷ 8 - 1)
            for u in 0:$(M ÷ 16 - 1)
                from = tile_view($From, c, $(8 * M) * g + $reads * u)
                to = tile_view($To, held, $writes * u)
                $(first.(moves)...)
                $(last.(moves)...)
            end
            for v in 0:$(M ÷ 16 - 1)
                from, to = tile_view($pair, held, 128 * v), tile_view($pair, c, $(8 * M) * g + 128 * v)
                $((:(vstore!(vload(Vec{16, Float32}, from, $(16 * i + 1)), to, $(16 * i + 1))) for i in 0:7)...)
            end
        end
        return c
    end
end

# --- back to `BFloat16` ---------------------------------------------------------------------

const BLOCK_BROADCAST_PROBLEM = "a tile in block floating point is in no broadcast but `BFloat16.(t)`, which converts it back: write \
    `BFloat16.(t) .* 2` for `t .* 2`"
@inline Base.Broadcast.broadcasted(::Type{BFloat16}, t::BFP16Tile) = decoded(t)
@inline Base.Broadcast.broadcastable(::BFP16Tile) = kernel_problem(BLOCK_BROADCAST_PROBLEM)

"""
    decoded(t::BFP16Tile) -> Tile{BFloat16}

The numbers of `t`, which `BFloat16` holds exactly but for those below `2^-126`,
which become zero. The unit has no conversion of
blocks to numbers, but its product of a block and the unit matrix is that in
`Float32`.
"""
@inline function decoded(t::BFP16Tile{Shape, Dim, Tile{BFP16{Dim}, Tuple{P, Q}}}) where {Shape, Dim, P, Q}
    out = new_tile(Tile{BFloat16, Tuple{Shape...}})
    unit = new_tile(Tile{Int8, Tuple{128}})
    fill!(unit, Int8(0))
    for j in 0:7
        # Exponent 0, and 64/64.
        unit[9 * j + 1] = Int8(127)
        unit[10 * j + 2] = Int8(64)
    end
    decode_blocks!(out, tile_view(Tile{BFP16{Dim}, Tuple{P * Q}}, t.blocks, 0), unit, new_tile(Tile{Float32, Tuple{128}}), new_tile(Tile{BFloat16, Tuple{64}}), Val(P))
    return out
end

# Two blocks at a time that are one above the other. Those of 8 rows more than a
# multiple of 16 are written a number at a time: a column does not start where a
# vector can be stored.
@generated function decode_blocks!(
        out::MatrixTile{BFloat16, R, C}, blocks::Tile{BFP16{Dim}, Tuple{L}}, unit::Tile{Int8}, sums::Tile{Float32}, held::Tile{BFloat16}, ::Val{P},
    ) where {R, C, Dim, L, P}
    # The byte of the block of rows `8r + 1` on and columns `8c + 1` on.
    place(r, c) = Dim == 2 ? :($P * ($r ÷ 2) + $(2 * BLOCK_BYTES) * $c + $BLOCK_BYTES * ($r % 2)) :
        :($P * ($c ÷ 2) + $(2 * BLOCK_BYTES) * $r + $BLOCK_BYTES * ($c % 2))
    numbers(at) = Dim == 2 ?
        :(multiply_floats(load_floats(blocks, $at), load_floats(unit, 0), zero(Mat{8, 8, Float32}))) :
        :(multiply_floats(load_floats(unit, 0), load_floats(blocks, $at), zero(Mat{8, 8, Float32})))
    if R % 16 == 0
        moves = map(0:3) do j
            quote
                x, y = vload(Vec{16, Float32}, sums, $(16 * j + 1)), vload(Vec{16, Float32}, sums, $(16 * j + 65))
                vstore!(Vec{16, BFloat16}(vzip_wide(x, y, Val(1), Val(32))), out, 16 * r + 1, 8 * c + $(2 * j + 1))
                vstore!(Vec{16, BFloat16}(vzip_wide(x, y, Val(2), Val(32))), out, 16 * r + 1, 8 * c + $(2 * j + 2))
            end
        end
        return quote
            Base.@_inline_meta
            for c in 0:$(C ÷ 8 - 1), r in 0:$(R ÷ 16 - 1)
                vstore!($(numbers(place(:(2 * r), :c))), sums, 1)
                vstore!($(numbers(place(:(2 * r + 1), :c))), sums, 65)
                $(moves...)
            end
            return nothing
        end
    end
    return quote
        Base.@_inline_meta
        for c in 0:$(C ÷ 8 - 1), r in 0:$(R ÷ 8 - 1)
            vstore!($(numbers(place(:r, :c))), sums, 1)
            for v in 0:3
                vstore!(Vec{16, BFloat16}(vload(Vec{16, Float32}, sums, 16 * v + 1)), held, 16 * v + 1)
            end
            for j in 1:8, i in 1:8
                out[8 * r + i, 8 * c + j] = held[8 * (j - 1) + i]
            end
        end
        return nothing
    end
end
