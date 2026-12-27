# Dense layers as tile kernels, to read and to copy from. `transformer_tiles.jl`
# includes this file and builds its network from these kernels.
#
# The weights `W`, `M x K`, and the bias `b` of a layer are packed into one
# array (`pack_dense`): column `i` holds a tile of `tm` rows of `W` and, after
# it, those `tm` elements of `b`. One load then brings a core all it needs for
# `tm` rows of the result.
#
# There are two ways to deal such a layer to the 32 cores, and a kernel for each:
#
#   - `dense!`: a grid point is a tile of rows of the weights. A core holds it
#     and is sent `x`. For few columns, such as a single token.
#   - `dense_columns!`: a grid point is a tile of columns of `x`. A core holds
#     it and is sent the weights. For many columns.
#
# `dense_parts!` and `dense_columns_parts!` are the same two for weights with
# more columns than fit a core at once, and add a residual.

using IRON
import IRON.NPUTile as nt
using BFloat16s: BFloat16

# The lanes of a vector of the cores.
const LANES = 16

# --- packing the weights, on the host -------------------------------------------------------

"""
    pack_dense(W, b; rows = 32, parts = 1) -> Matrix{BFloat16}

The weights `W`, `M x K`, and the bias `b` as the dense kernels load them:
column `i` holds rows `(i - 1) * rows + 1` to `i * rows` of `W`, a tile of
`rows x K`, and after it those elements of `b`. `M` is padded with zeros to a
multiple of `rows`. A tile of 64 rows is the fastest for a core; smaller ones
leave room for the other kernels of a design.

With `parts`, a tile of the weights is cut into as many tiles of `K / parts`
columns, each a column of the result: first the first part of every tile of
rows, then the second parts, and so on. The bias is with the first parts.
"""
function pack_dense(W::AbstractMatrix, b::AbstractVector; rows::Integer = 32, parts::Integer = 1)
    M, K = size(W)
    length(b) == M || throw(DimensionMismatch("the bias has $(length(b)) elements for $M rows of weights"))
    K % parts == 0 || throw(DimensionMismatch("weights of $K columns are not $parts parts of as many columns each"))
    Kp = K ÷ parts
    tiles = cld(M, rows)
    packed = zeros(BFloat16, rows * Kp + rows, parts * tiles)
    for i in 1:tiles, p in 1:parts
        range = ((i - 1) * rows + 1):min(i * rows, M)
        w = zeros(BFloat16, rows, Kp)
        w[1:length(range), :] = view(W, range, ((p - 1) * Kp + 1):(p * Kp))
        column = (p - 1) * tiles + i
        packed[1:(rows * Kp), column] = vec(w)
        p == 1 && (packed[(rows * Kp) .+ (1:length(range)), column] = view(b, range))
    end
    return packed
end

# --- what the kernels are made of -----------------------------------------------------------

# The tile of weights, `tm x K`, and the tile of the bias in a packed tile.
# `reshape` and `nt.extract` copy nothing: the parts are where the tile is.
@inline function unpack(packed::Tile, tm, K)
    flat = reshape(packed, tm * K + tm)
    return reshape(nt.extract(flat, (1,), (tm * K,)), tm, K), nt.extract(flat, (K + 1,), (tm,))
end

# The last step of a layer: a function of the tile of sums, in `Float32`, and
# the tile of the bias. Write your own for another activation, as
# `transformer_tiles.jl` does for `gelu`.
plus_bias(sums::Tile, bias::Tile) = BFloat16.(sums .+ Float32.(bias))
# With the result left in `Float32`, for logits.
plus_bias_sums(sums::Tile, bias::Tile) = sums .+ Float32.(bias)
# For the kernels with a residual: a function of the sums and the residual.
plus_residual(sums::Tile, residual::Tile) = BFloat16.(sums .+ Float32.(residual))

"""
    normalized(tile) -> Tile{BFloat16}

Layer normalization of each column of a tile of whole columns: its mean
subtracted, divided by `sqrt(variance + eps)`. What a dense kernel takes as
`pre` for a layer that normalizes its input first.
"""
@inline function normalized(x::Tile{BFloat16, Tuple{M, N}}; eps::Real = 1.0f-5) where {M, N}
    M % LANES == 0 || throw(IRON.KernelError("`normalized` takes $LANES rows at a time: the tile has $M"))
    V = Vec{LANES, Float32}
    out = Tile{BFloat16}(undef, M, N)
    share = 1.0f0 / M
    # A column at a time, in the registers of the vector unit: no tile of
    # `Float32` is kept.
    for j in 1:N
        total = zero(V)
        for b in 0:(M ÷ LANES - 1)
            total = total + V(vload(Vec{LANES, BFloat16}, x, b * LANES + 1, j))
        end
        mean = IRON.reduce_lanes(+, total) * share
        squares = zero(V)
        for b in 0:(M ÷ LANES - 1)
            centered = V(vload(Vec{LANES, BFloat16}, x, b * LANES + 1, j)) - mean
            squares = squares + centered * centered
        end
        scale = IRON.inverse_sqrt(IRON.reduce_lanes(+, squares) * share + Float32(eps))
        for b in 0:(M ÷ LANES - 1)
            centered = V(vload(Vec{LANES, BFloat16}, x, b * LANES + 1, j)) - mean
            vstore!(Vec{LANES, BFloat16}(centered * scale), out, b * LANES + 1, j)
        end
    end
    return out
end

# The `tm` rows of `t` after its first `before`, copied to a tile.
@inline function tile_rows(t::Tile{T, Tuple{M, N}}, before::Int, ::Val{tm}) where {T, M, N, tm}
    rows = Tile{T}(undef, tm, N)
    for j in 1:N, b in 0:(tm ÷ LANES - 1)
        vstore!(vload(Vec{LANES, T}, t, before + b * LANES + 1, j), rows, b * LANES + 1, j)
    end
    return rows
end

# --- the kernels ----------------------------------------------------------------------------

"""
    dense!(y, wb, x, pre, f, tiles)

A dense layer, `y = f(W * pre(x), b)`, over the rows of the weights: grid
point `i` is tile `i` of `wb` (`pack_dense`), which a core holds while
it is sent `x`, `tn` columns at a time. `pre` is a function of the tile of `x`
(`identity`, or `normalized`) and `f` one of the tile of sums and the
tile of the bias, such as `plus_bias`. `tiles` is `(tm, tn, K)`.

    wb = NPUArray(pack_dense(W, b))
    @npu dense!(y, wb, x, identity, plus_bias, nt.Constant((32, 16, K)))
"""
function dense!(y, wb, x, pre::P, f::F, tiles) where {P, F}
    tm, tn, K = tiles
    i = nt.bid(1)
    w, bias = unpack(nt.load(wb, (1, i), (tm * K + tm, 1)), tm, K)
    for j in 1:nt.num_tiles(x, 2, (K, tn))
        xs = pre(nt.load(x, (1, j), (K, tn)))
        nt.store(y, (i, j), f(muladd(w, xs, zeros(Float32, tm, tn)), bias))
    end
    return nothing
end
# Without `grid`, `@npu` and `@tile` ask for the grid of a kernel.
nt.default_grid(::typeof(dense!), y, wb, x, pre, f, tiles) = (size(wb, 2),)

"""
    dense_columns!(y, wb, x, pre, f, tiles)

The layer of `dense!` over the columns of `x`: grid point `j` is `tn`
columns, for which a core holds the tile of `x` and is sent the weights a tile
at a time.
"""
function dense_columns!(y, wb, x, pre::P, f::F, tiles) where {P, F}
    tm, tn, K = tiles
    j = nt.bid(1)
    xs = pre(nt.load(x, (1, j), (K, tn)))
    for i in 1:size(wb, 2)
        w, bias = unpack(nt.load(wb, (1, i), (tm * K + tm, 1)), tm, K)
        nt.store(y, (i, j), f(muladd(w, xs, zeros(Float32, tm, tn)), bias))
    end
    return nothing
end
nt.default_grid(::typeof(dense_columns!), y, wb, x, pre, f, tiles) = (cld(size(x, 2), tiles[][2]),)

# The tile sizes that `nt.candidates` tries for the two kernels: the rows of a
# tile are those the weights are packed with, and the columns 16 or fewer.
function nt.candidate_tiles(::Union{typeof(dense!), typeof(dense_columns!)}, y, wb, x, pre, f)
    K = size(x, 1)
    tm = size(wb, 1) ÷ (K + 1)
    return [(tm, tn, K) for tn in (16, 8, 4, 2, 1)]
end

"""
    dense_parts!(y, wb, x, r, f, parts, tiles)

A dense layer with a residual, `y = f(W * x + b, r)`, for weights of more
columns than a core holds a tile of: `dense!`, sent a tile of the
weights and the rows of `x` it multiplies in `parts` parts, whose products it
adds up. `wb` is `pack_dense` with `parts`, `r` an array of the size of
`y`, and `f` a function of the tile of sums and the tile of `r`, such as
`plus_residual`. `tiles` is `(tm, tn, K / parts, M)` with `M` the rows of `y`:
the cores are sent `tn` whole columns of `r`, of which each takes its rows.
`parts` is a number of the launch, so layers of one part and of several are
the same kernel.
"""
function dense_parts!(y, wb, x, r, f::F, parts::Int, tiles) where {F}
    tm, tn, Kp, M = tiles
    i = nt.bid(1)
    for j in 1:nt.num_tiles(x, 2, (Kp, tn))
        residual = tile_rows(nt.load(r, (1, j), (M, tn)), (i - 1) * tm, Val(tm))
        sums = zeros(Float32, tm, tn)
        for p in 1:parts
            w, bias = unpack(nt.load(wb, (1, (p - 1) * (M ÷ tm) + i), (tm * Kp + tm, 1)), tm, Kp)
            sums = muladd(w, nt.load(x, (p, j), (Kp, tn)), sums)
            sums = sums .+ Float32.(bias)
        end
        nt.store(y, (i, j), f(sums, residual))
    end
    return nothing
end
nt.default_grid(::typeof(dense_parts!), y, wb, x, r, f, parts, tiles) = (size(y, 1) ÷ tiles[][1],)

"""
    dense_columns_parts!(y, wb, x, r, f, parts, tiles)

The layer of `dense_parts!` over the columns of `x`: grid point `j` is
`tn` columns, for which a core is sent `x` in `parts` tiles of `K / parts` rows
and, for each, the weights of every tile of rows.
"""
function dense_columns_parts!(y, wb, x, r, f::F, parts::Int, tiles) where {F}
    tm, tn, Kp, M = tiles
    j = nt.bid(1)
    residual = nt.load(r, (1, j), (M, tn))
    # The sums of every tile of rows, side by side.
    sums = zeros(Float32, tm, tn * (M ÷ tm))
    for p in 1:parts
        xs = nt.load(x, (p, j), (Kp, tn))
        for i in 1:nt.num_tiles(y, 1, (tm, tn))
            w, bias = unpack(nt.load(wb, (1, (p - 1) * (M ÷ tm) + i), (tm * Kp + tm, 1)), tm, Kp)
            # The sums of this tile of rows are a part of `sums`, which a core
            # adds to where it is.
            part = muladd(w, xs, nt.extract(sums, (1, i), (tm, tn)))
            sums = nt.insert(sums, (1, i), part .+ Float32.(bias))
        end
    end
    for i in 1:nt.num_tiles(y, 1, (tm, tn))
        nt.store(y, (i, j), f(nt.extract(sums, (1, i), (tm, tn)), tile_rows(residual, (i - 1) * tm, Val(tm))))
    end
    return nothing
end
nt.default_grid(::typeof(dense_columns_parts!), y, wb, x, r, f, parts, tiles) = (cld(size(x, 2), tiles[][2]),)

"""
    layernorm!(y, x, tiles)

`y` is `x` with each column normalized (`normalized`): grid point `j`
is `tn` columns. `tiles` is `(M, tn)`, with `M` the rows of `x`.

    @npu layernorm!(y, x)
"""
function layernorm!(y, x, tiles)
    M, tn = tiles
    j = nt.bid(1)
    nt.store(y, (1, j), normalized(nt.load(x, (1, j), (M, tn))))
    return nothing
end
# The tile sizes of a call without them: whole columns, and as many of them as
# leave a grid point for each of the 32 cores, at most a vector of them.
nt.default_tiles(::typeof(layernorm!), y, x) = (size(x, 1), clamp(prevpow(2, max(1, size(x, 2) ÷ 32)), 1, LANES))
nt.default_grid(::typeof(layernorm!), y, x, tiles) = (cld(size(x, 2), tiles[][2]),)
# What `nt.candidates` tries: the default first, then every other number of columns.
function nt.candidate_tiles(::typeof(layernorm!), y, x)
    M, first = nt.default_tiles(layernorm!, y, x)
    return unique!([(M, tn) for tn in (first, 16, 8, 4, 2, 1)])
end
