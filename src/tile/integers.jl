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
    (M % 8 == 0 && C % 8 == 0 && L == M * C) || return :(kernel_problem($INT8_PROBLEM))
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

"""
    in_blocks!(c, held) -> c
    in_columns!(c, held) -> c

Put a matrix of `Int32` in blocks, or back: with `in_blocks!`, every 8 columns
are blocks of 8x8 one below the other, as [`mac_held!`](@ref) adds products to
them, and with `in_columns!` they are plain columns again, through the tile
`held` of 8 columns (see `layout_work`). This takes about as long as the
products of many columns of weights, so a kernel that adds up several
products does it once. A matrix of zeros is the same either way.
"""
@inline in_blocks!(c::Tile{Int32, Tuple{M, N}}, held::Tile{Int32}) where {M, N} = reordered!(c, held, Val(true))
@inline in_columns!(c::Tile{Int32, Tuple{M, N}}, held::Tile{Int32}) where {M, N} = reordered!(c, held, Val(false))

"""
    layout_work(T) -> Tuple

The types of the tiles that `in_blocks!` and `in_columns!` work in for a tile
of type `T`: one of 8 columns of it, which the elements are moved through.
"""
layout_work(::Type{<:Tile{Int32, Tuple{M, N}}}) where {M, N} = (Tile{Int32, Tuple{M * 8}},)
@inline function reordered!(c::Tile{Int32, Tuple{M, N}}, held::Tile{Int32}, ::Val{Blocks}) where {M, N, Blocks}
    flat = tile_view(Tile{Int32, Tuple{M * N}}, c, 0)
    for g in 0:(N ÷ 8 - 1)
        base = 8 * M * g
        for v in 0:(M ÷ 2 - 1)
            vstore!(vload(Vec{16, Int32}, flat, base + 16 * v + 1), held, 16 * v + 1)
        end
        for u in 0:(M ÷ 8 - 1), j in 0:7
            block, column = 64 * u + 8 * j, 8 * u + M * j
            from, to = Blocks ? (column, block) : (block, column)
            vstore!(vload(Vec{8, Int32}, held, from + 1), flat, base + to + 1)
        end
    end
    return c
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
@inline num_tiles(a::TransposedArray, axis::Integer, shape::Tuple) = cld(size(a, axis), shape[axis])

@inline turned_edge(edge) = edge
@inline turned_edge(edge::Tuple) = reverse(edge)
@inline turned_hold(hold::Integer) = hold == 0 ? 0 : kernel_problem("a memory tile does not hold several tiles of a transposed matrix: load it without `hold`")
@inline eachtile(a::TransposedArray, shape::NTuple{2, Integer}; step::NTuple{2, Integer} = shape, padding_mode = PaddingMode.Zero, edge = :pad, hold::Integer = 0) =
    TransposedTiles(eachtile(a.parent, reverse(shape); step = reverse(step), padding_mode, edge = turned_edge(edge), hold = turned_hold(hold)))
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

# The code of `nputile.mac` of `Int8`: the sums `c` are in blocks.
@inline mac_code!(
    c::MatrixTile{Int32, M, N}, a::MatrixTile{Int8, M, K}, b::MatrixTile{Int8, K, N}, bs::Tile, as::Tile, ::Val{nothing}, ::Val{K},
) where {M, K, N} = mac_held!(c, a, b, bs, as)
mac_work(::Type{<:Tile{Int32, Tuple{M, N}}}, ::Type{<:Tile{Int8, Tuple{M, K}}}, ::Type{<:Tile{Int8}}, ::Val{nothing}, ::Val{K}) where {M, N, K} =
    (Tile{Int8, Tuple{K * N}}, Tile{Int8, Tuple{M * min(K, BLOCKED_COLUMNS)}})
