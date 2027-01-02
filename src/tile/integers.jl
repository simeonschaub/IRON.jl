# Products of tiles of `Int8`, for kernels that are written with `nt.load` and
# `muladd`. The file is part of the module `NPUTile`.
#
# The vector unit multiplies blocks of 8x8 `Int8` and adds the product to a
# block of `Int32` in one instruction. A block is 64 numbers one column after
# another, and the tiles of a kernel are plain matrices, so a core puts them in
# blocks first: 8 vectors with 64 rows of 8 columns are 8 blocks after three
# rounds of shuffles. That takes less time than the tiles take to arrive.
# Where the code of a kernel allows it, a memory tile puts them in another order
# of blocks on their way instead (`strips.jl`).

# The words of 8 bytes of 8 vectors as the rows of a matrix of 8x8, transposed.
@inline function transposed_words(v::NTuple{8, Vec{64, Int8}})
    return zipped_words(zipped_words(zipped_words(v)))
end
@inline zipped_words(v::NTuple{8, Vec{64, Int8}}) = (
    vzip(v[1], v[5], Val(1)), vzip(v[1], v[5], Val(2)),
    vzip(v[2], v[6], Val(1)), vzip(v[2], v[6], Val(2)),
    vzip(v[3], v[7], Val(1)), vzip(v[3], v[7], Val(2)),
    vzip(v[4], v[8], Val(1)), vzip(v[4], v[8], Val(2)),
)

"""
    blocked!(out, tile, first, Val(C)) -> out

Columns `first + 1` to `first + C` of `tile`, a matrix of `Int8`, in blocks of
8x8: the blocks of a column of blocks one after another, and then the next. A
column of a matrix whose rows are not whole vectors starts within one, at a
place that repeats every 8 columns.
"""
@generated function blocked!(out::Tile{Int8, Tuple{L}}, tile::Tile{Int8, Tuple{M, N}}, first::Int, ::Val{C}) where {L, M, N, C}
    (M % 8 == 0 && C % 8 == 0 && L == M * C) || return problem_code(INT8_PROBLEM)
    # The vectors of the 64 rows from `row` (from 0) on, of which the matrix has `held`.
    function rows(row, held)
        columns = map(0:7) do c
            q, r = divrem(c * M + row, 64)
            a = :(vload(Vec{64, Int8}, flat, base + $(64 * q + 1)))
            r == 0 && return a
            b = r + held > 64 ? :(vload(Vec{64, Int8}, flat, base + $(64 * (q + 1) + 1))) : a
            return :(vwindow($a, $b, $r))
        end
        stores = [:(vstore!(blocks[$(b + 1)], out, to + $(8 * (row + 8 * b) + 1))) for b in 0:(held ÷ 8 - 1)]
        return quote
            blocks = transposed_words(($(columns...),))
            $(stores...)
        end
    end
    # The last rows are the last 64 of the matrix, some of them twice.
    starts = M < 64 ? [0] : unique([0:64:(M - 64); M - 64])
    return quote
        Base.@_inline_meta
        flat = tile_view(Tile{Int8, Tuple{$(M * N)}}, tile, 0)
        for g in 0:$(C ÷ 8 - 1)
            base, to = $M * (first + 8 * g), $(8 * M) * g
            $((rows(row, min(M, 64)) for row in starts)...)
        end
        return out
    end
end

const INT8_PROBLEM = "a product of tiles of `Int8` is one of `M x K` and `K x N` that is added to `M x N` of `Int32`, \
    with `M` a multiple of 16, and `K` and `N` multiples of 8"

# The columns of the first factor that are put in blocks at a time.
const BLOCKED_COLUMNS = 64

"""
    mac_held!(c, a, b, bs, as) -> c

`c += a * b` for tiles of `Int8`, plain matrices of `M x K` and `K x N`, and
one of `Int32` that is held in blocks (see [`in_blocks!`](@ref)). The second
factor is put in blocks whole, into `bs`, and the first $BLOCKED_COLUMNS
columns at a time, into `as` (see `mac_work`).
"""
@inline function mac_held!(
        c::Tile{Int32, Tuple{M, N}}, a::Tile{Int8, Tuple{M, K}}, b::Tile{Int8, Tuple{K, N}}, bs::Tile{Int8, Tuple{KN}}, as::Tile{Int8, Tuple{MC}},
    ) where {M, K, N, KN, MC}
    (M % 16 == 0 && K % 8 == 0 && N % 8 == 0) || kernel_problem(INT8_PROBLEM)
    C = MC ÷ M
    blocked!(bs, b, 0, Val(N))
    cs = tile_view(Tile{Int32, Tuple{M * N}}, c, 0)
    for p in 1:(K ÷ C)
        mac_blocked!(cs, blocked!(as, a, (p - 1) * C, Val(C)), bs, K ÷ 8, (p - 1) * (C ÷ 8), Val((M ÷ 8, N ÷ 8, C ÷ 8)))
    end
    rest = K % C
    if rest != 0
        part = blocked!(tile_view(Tile{Int8, Tuple{M * rest}}, as, 0), a, K - rest, Val(rest))
        mac_blocked!(cs, part, bs, K ÷ 8, (K - rest) ÷ 8, Val((M ÷ 8, N ÷ 8, rest ÷ 8)))
    end
    return c
end

# The product of `a`, `KB` columns of `MB` blocks, and the blocks of `b` after
# the first `first` of each of its `NB` columns of `strips`, added to the
# blocks `c`. The sums of four blocks are computed at once, as the unit has a
# sum some cycles after it was given the factors.
@generated function mac_blocked!(c::Tile{Int32}, a::Tile{Int8}, b::Tile{Int8}, strips::Int, first::Int, ::Val{Blocks}) where {Blocks}
    MB, NB, KB = Blocks
    blocks = map(Iterators.partition(0:(MB - 1), 4)) do us
        accs = [Symbol(:acc, u) for u in us]
        quote
            $((:($acc = vload(Mat{8, 8, Int32}, c, base + $(64 * u + 1))) for (acc, u) in zip(accs, us))...)
            for k in 0:$(KB - 1)
                bv = vload(Mat{8, 8, Int8}, b, 64 * (strips * g + first + k) + 1)
                $((:($acc = vmatmul(vload(Mat{8, 8, Int8}, a, $(64 * MB) * k + $(64 * u + 1)), bv, $acc)) for (acc, u) in zip(accs, us))...)
            end
            $((:(vstore!($acc, c, base + $(64 * u + 1))) for (acc, u) in zip(accs, us))...)
        end
    end
    return quote
        Base.@_inline_meta
        for g in 0:$(NB - 1)
            base = $(64 * MB) * g
            $(blocks...)
        end
        return nothing
    end
end

# The product of the transpose of the blocks `a`, `MB` columns of `KB` blocks, and the `NB` columns
# of `KB` blocks `b`, added to the blocks `c` as `mac_blocked!` does.
@generated function mac_transposed!(c::Tile{Int32}, a::Tile{Int8}, b::Tile{Int8}, ::Val{Blocks}) where {Blocks}
    MB, NB, KB = Blocks
    blocks = map(Iterators.partition(0:(MB - 1), 4)) do us
        accs = [Symbol(:acc, u) for u in us]
        quote
            $((:($acc = vload(Mat{8, 8, Int32}, c, base + $(64 * u + 1))) for (acc, u) in zip(accs, us))...)
            for k in 0:$(KB - 1)
                bv = vload(Mat{8, 8, Int8}, b, 64 * ($KB * g + k) + 1)
                $((:($acc = vmatmul(vtranspose(vload(Mat{8, 8, Int8}, a, 64 * k + $(64 * KB * u + 1))), bv, $acc)) for (acc, u) in zip(accs, us))...)
            end
            $((:(vstore!($acc, c, base + $(64 * u + 1))) for (acc, u) in zip(accs, us))...)
        end
    end
    return quote
        Base.@_inline_meta
        for g in 0:$(NB - 1)
            base = $(64 * MB) * g
            $(blocks...)
        end
        return nothing
    end
end

# What the sums of a product are that a core holds in blocks: of `Int8`, and in block floating point.
const BlockSums = Union{Int32, Float32}

"""
    in_blocks!(c, held) -> c
    in_columns!(c, held) -> c

Put a matrix of `Int32` or `Float32` in blocks, or back: with `in_blocks!`, every 8 columns
are blocks of 8x8 one below the other, as [`mac_held!`](@ref) adds products to
them, and with `in_columns!` they are plain columns again, through the tile
`held` of 8 columns (see `layout_work`). This takes about as long as the
products of many columns of weights, so a kernel that adds up several
products does it once. A matrix of zeros is the same either way.
"""
@inline in_blocks!(c::MatrixTile{T}, held::Tile{T}) where {T <: BlockSums} = reordered!(c, held, Val(true))
@inline in_columns!(c::MatrixTile{T}, held::Tile{T}) where {T <: BlockSums} = reordered!(c, held, Val(false))

"""
    layout_work(T) -> Tuple

The types of the tiles that `in_blocks!` and `in_columns!` work in for a tile
of type `T`: one of 8 columns of it, which the elements are moved through.
"""
layout_work(::Type{<:MatrixTile{T, M, N}}) where {T <: BlockSums, M, N} = (Tile{T, Tuple{M * 8}},)

# 8 columns at a time: two columns of 16 rows are a quarter of two blocks each.
@generated function reordered!(c::MatrixTile{T, M, N}, held::Tile{T}, ::Val{Blocks}) where {T <: BlockSums, M, N, Blocks}
    moves = map(0:3) do j
        # From 0: a pair of columns, and the same quarter of two blocks.
        columns, blocks = (2 * M * j, 2 * M * j + M), (16 * j, 16 * j + 64)
        from, to = Blocks ? (columns, blocks) : (blocks, columns)
        x, y = Symbol(:x, j), Symbol(:y, j)
        load = quote
            $x = vload(Vec{16, $T}, from, $(from[1] + 1))
            $y = vload(Vec{16, $T}, from, $(from[2] + 1))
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
    rows, pair = Tile{T, Tuple{7 * M + 16}}, Tile{T, Tuple{128}}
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
                $((:(vstore!(vload(Vec{16, $T}, from, $(16 * i + 1)), to, $(16 * i + 1))) for i in 0:7)...)
            end
        end
        return c
    end
end

# muladd(a, b, c) and a * b of matrices of `Int8`, in `Int32`, as `muladd` of
# tiles of `BFloat16` is in `Float32`. The sums wrap on overflow. They are
# `nputile.mac`, whose sums a core holds in blocks (see `tile_layouts`).
@inline function Base.muladd(a::MatrixTile{Int8, M, K}, b::MatrixTile{Int8, K, N}, c::MatrixTile{Int32, M, N}) where {M, K, N}
    (M % 16 == 0 && K % 8 == 0 && N % 8 == 0) || kernel_problem(INT8_PROBLEM)
    return tile_mac(a, b, tile_copy(c), Val(nothing))
end
@inline Base.:*(a::MatrixTile{Int8, M, K}, b::MatrixTile{Int8, K, N}) where {M, K, N} =
    muladd(a, b, filled_tile(Tile{Int32, Tuple{M, N}}, Int32(0)))

"""
    TransposedTile

The transpose of a tile of `Int8`, `a'` or `transpose(a)`, not computed: the first factor of a
product, which a core turns a block at a time while it multiplies.
"""
struct TransposedTile{T <: Tile{Int8}}
    tile::T
end
@inline Base.adjoint(t::MatrixTile{Int8}) = TransposedTile(t)
@inline Base.transpose(t::MatrixTile{Int8}) = TransposedTile(t)
@inline Base.adjoint(t::TransposedTile) = t.tile
@inline Base.transpose(t::TransposedTile) = t.tile
Base.size(t::TransposedTile) = reverse(size(t.tile))
Base.size(t::TransposedTile, d::Int) = size(t)[d]
Base.eltype(::TransposedTile) = Int8
@inline decoded(t::TransposedTile) = t

@inline function Base.muladd(a::TransposedTile{<:MatrixTile{Int8, K, M}}, b::MatrixTile{Int8, K, N}, c::MatrixTile{Int32, M, N}) where {M, K, N}
    (M % 16 == 0 && K % 8 == 0 && N % 8 == 0) || kernel_problem(INT8_PROBLEM)
    return tile_mac(a.tile, b, tile_copy(c), Val(TransposedTile))
end
@inline Base.muladd(::TransposedTile, ::Tile, ::Tile) = kernel_problem(INT8_PROBLEM)
@inline Base.:*(a::TransposedTile{<:MatrixTile{Int8, K, M}}, b::MatrixTile{Int8, K, N}) where {M, K, N} =
    muladd(a, b, filled_tile(Tile{Int32, Tuple{M, N}}, Int32(0)))

"""
    nt.TransposedArray

The transpose of a matrix of `Int8` in host memory, `A'` or `transpose(A)` of a
[`nt.TileArray`](@ref): [`nt.load`](@ref) and [`nt.eachtile`](@ref) load tiles of it, each the
transpose of a tile of `A`, as the first factor of a product.
"""
struct TransposedArray{A <: TileArray{Int8, 2}}
    parent::A
end
struct TransposedTiles{V <: TiledView}
    tiles::V
end
@inline Base.adjoint(a::TileArray{Int8, 2}) = TransposedArray(a)
@inline Base.transpose(a::TileArray{Int8, 2}) = TransposedArray(a)
@inline Base.adjoint(a::TransposedArray) = a.parent
@inline Base.transpose(a::TransposedArray) = a.parent
Base.eltype(::Type{<:TransposedArray}) = Int8
Base.ndims(::Type{<:TransposedArray}) = 2
Base.ndims(::TransposedArray) = 2
@inline Base.size(a::TransposedArray) = reverse(size(a.parent))
@inline Base.size(a::TransposedArray, d::Integer) = size(a)[d]

@inline turned_edge(edge) = edge
@inline turned_edge(edge::Tuple) = reverse(edge)
@inline turned_hold(hold::Integer) = hold == 0 ? 0 : kernel_problem("a memory tile does not hold several tiles of a transposed matrix: load it without `hold`")
@inline function eachtile(a::TransposedArray, shape::NTuple{2, Integer}; step::NTuple{2, Integer} = shape, padding_mode = PaddingMode.Zero, edge = :pad, hold::Integer = 0, unsupported...)
    tiles = eachtile(a.parent, reverse(shape); step = reverse(step), padding_mode, edge = turned_edge(edge), hold = turned_hold(hold), unsupported...)
    # Without the type, Julia leaves a call here that it does not inline.
    return TransposedTiles{typeof(tiles)}(tiles)
end
@inline load(a::TransposedArray, index::Tuple, shape::NTuple{2, Integer}; padding_mode = PaddingMode.Zero, edge = :pad, hold::Integer = 0, unsupported...) =
    TransposedTile(load(a.parent, reverse(index), reverse(shape); padding_mode, edge = turned_edge(edge), hold = turned_hold(hold), unsupported...))
@inline load(v::TransposedTiles, index::Tuple; unsupported...) = TransposedTile(load(v.tiles, reverse(index); unsupported...))
@inline load(a::TransposedArray; index, shape, unsupported...) = load(a, index, shape; unsupported...)
@inline store(a::Union{TransposedArray, TransposedTiles}, args...; options...) = kernel_problem("a kernel stores into a matrix, not into its transpose")

# With a first factor that is transposed, `K x M`, both factors are put in blocks whole, which are
# those of strips but for the order of the sums.
@inline function mac_code!(
        c::MatrixTile{Int32, M, N}, a::MatrixTile{Int8, K, M}, b::MatrixTile{Int8, K, N}, bs::Tile, as::Tile, ::Val{TransposedTile}, ::Val{K},
    ) where {M, K, N}
    blocked!(bs, b, 0, Val(N))
    blocked!(as, a, 0, Val(M))
    mac_transposed!(tile_view(Tile{Int32, Tuple{M * N}}, c, 0), as, bs, Val((M ÷ 8, N ÷ 8, K ÷ 8)))
    return c
end
mac_work(::Type{<:Tile{Int32, Tuple{M, N}}}, ::Type{<:Tile{Int8, Tuple{K, M}}}, ::Type{<:Tile{Int8}}, ::Val{TransposedTile}, ::Val{K}) where {M, N, K} =
    (Tile{Int8, Tuple{K * N}}, Tile{Int8, Tuple{K * M}})

# What a product of `nt.muladd_rounded` is: its `shift`, and what the first factor is as for others.
struct RoundedSums{Shift, Coded} end

# The largest `shift` for sums of `T`: with it they are less than `2^30` once they are scaled
# back up, which leaves as much of `Int32` for a product of up to 2^16 columns.
most_shift(::Type{T}) where {T} = 31 - 8 * sizeof(T)

const ROUNDED_PROBLEM = "`nt.muladd_rounded` adds a product of tiles of `Int8`, `M x K` and `K x N`, to an `M x N` tile of sums of \
    `Int8` or `Int16`, with `M` a multiple of 16, and `K` and `N` multiples of 8. Exact sums, of `Int32`, take `muladd(a, b, c)`"

"""
    nt.muladd_rounded(a, b, c; shift) -> tile

Sums that are kept in fewer bits: `c`, a tile of `Int8` or `Int16`, holds the sums divided by
`2^shift`, and the result is `c` with the product `a * b` of tiles of `Int8` added. A call computes
`c * 2^shift + a * b` exactly, in `Int32`, and then divides it by `2^shift`, rounds it to the nearest
integer, halves upwards, and limits it to the type of `c`, as [`shift_round_saturate`](@ref) does.
So the sums of a loop are rounded once in every step. The element type of `c` chooses the precision;
`muladd` with a `c` of `Int32` is the exact sum.

Tiles of such sums take less of the memory of a core, which has room for larger ones. With sums of
`Int8`, `shift` is that of the result:

    c = zeros(Int8, tm, tn)
    for p in 1:parts
        c = nt.muladd_rounded(nt.load(A, (i, p), (tm, tk)), nt.load(B, (p, j), (tk, tn)), c; shift = 7)
    end
    nt.store(C, (i, j), c)

With sums of `Int16`, the shift of the result is split into one in the loop and one after it. Half
of the 8 bits more are then for precision and half for range:

    c = zeros(Int16, tm, tn)
    for p in 1:parts
        c = nt.muladd_rounded(nt.load(A, (i, p), (tm, tk)), nt.load(B, (p, j), (tk, tn)), c; shift = 3)
    end
    nt.store(C, (i, j), shift_round_saturate.(Int8, c, 4))

!!! warning
    Sums of `Int8` that leave the range of the result on the way and come back are wrong altogether:
    where they went to 2 or 3 times the range, every element of the result was wrong, by more than
    100 on average. Sums of `Int16` with 4 bits for range, as above, take 16 times the range.

Compared with exact sums that are rounded once, for 1024 to 4096 columns in steps of 64 to 88:

| sums | elements that differ | mean error | largest |
|:--|:--|:--|:--|
| `Int8` | 66 to 93% | 0.9 to 3.0 | 11 |
| `Int16`, 4 bits more | 5 to 10% | 0.05 to 0.1 | 1 |

It pays for large products: with sums of `Int8` and tiles that divide the matrices, products of 2048
to 4608 rows and columns took 12 to 17% less time than with the best tiles for exact sums on NPU2
(Strix), those of 1024 about as long. `Int16` was rarely faster than exact sums. Measure both.

`shift` is a constant, from 0 to $(most_shift(Int8)) for `Int8` and to $(most_shift(Int16)) for
`Int16`. `a` may be the transpose of a tile, and no factor may be a part of one (`nt.extract`). To add a bias, start with it in place of zeros, divided by
the same `2^shift`: `c .+ shift_round_saturate.(Int8, bias, 7)` for `c = zeros(Int8, tm, tn)`.

With a `shift` other than 0, `BFloat16` results of the whole program or design round halves upwards,
not to even, also those of its other kernels: how the vector unit rounds is a setting of a core, which
all kernels on it share.
"""
@inline muladd_rounded(a, b, c; shift) = kernel_problem(ROUNDED_PROBLEM)
@inline muladd_rounded(a::MatrixTile{Int8, M, K}, b::MatrixTile{Int8, K, N}, c::MatrixTile{T, M, N}; shift) where {M, K, N, T <: Union{Int8, Int16}} =
    rounded_mac(a, b, c, Val(RoundedSums{shift, nothing}))
@inline muladd_rounded(a::TransposedTile{<:MatrixTile{Int8, K, M}}, b::MatrixTile{Int8, K, N}, c::MatrixTile{T, M, N}; shift) where {M, K, N, T <: Union{Int8, Int16}} =
    rounded_mac(a.tile, b, c, Val(RoundedSums{shift, TransposedTile}))
@inline function rounded_mac(a::Tile, b::Tile{Int8, Tuple{K, N}}, c::Tile{<:Any, Tuple{M, N}}, kind::Val) where {M, K, N}
    (M % 16 == 0 && K % 8 == 0 && N % 8 == 0) || kernel_problem(ROUNDED_PROBLEM)
    return tile_mac(a, b, tile_copy(c), kind)
end

# The code of `nputile.mac` of `Int8`: the sums `c` are in blocks.
@inline mac_code!(
    c::MatrixTile{Int32, M, N}, a::MatrixTile{Int8, M, K}, b::MatrixTile{Int8, K, N}, bs::Tile, as::Tile, ::Val{nothing}, ::Val{K},
) where {M, K, N} = mac_held!(c, a, b, bs, as)
mac_work(::Type{<:Tile{Int32, Tuple{M, N}}}, ::Type{<:Tile{Int8, Tuple{M, K}}}, ::Type{<:Tile{Int8}}, ::Val{nothing}, ::Val{K}) where {M, N, K} =
    (Tile{Int8, Tuple{K * N}}, Tile{Int8, Tuple{M * min(K, BLOCKED_COLUMNS)}})
