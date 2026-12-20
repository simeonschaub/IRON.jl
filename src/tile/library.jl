# Tile kernels for the layers of a network, and what they are made of.
#
# Each is an ordinary tile kernel: a user's kernel is written the same way, and
# these are the examples to start from. Their last argument is the tile sizes,
# an `nt.Constant`; a call without it gets the sizes of `nt.default_tiles`. The
# file is part of the module `NPUTile`.

using ..IRON: IRON, ConvKernel, conv_geometry, conv_images!, kernel_output, kernel_images, pack_conv_weights!
using ..IRON: CORE_COLUMNS, CORE_ROWS, inverse_sqrt
import ..IRON: layernorm

public normalized, Biased, BiasedSums, plus_residual, pack_dense, dense_rows
public dense_columns!, dense!, dense_parts!, dense_columns_parts!, layernorm!, conv!
public attention!, attention_heads!, attention_cache, attention_block, remember!, cached, attend_block, attend_block!
public ATTENTION_HIDDEN

# --- functions of tiles ---------------------------------------------------------------------

# `layernorm` of a tile: each column with its mean subtracted and divided by
# `sqrt(variance + eps)`, in a new tile of `Float32`. The tile holds whole
# columns, and its rows are a multiple of 16.
@inline function layernorm(x::Tile{T, Tuple{M, N}}; eps::Real = 1.0f-5) where {T <: AbstractFloat, M, N}
    share = 1.0f0 / M
    wide = Float32.(x)
    # `wide` is this function's own, and is changed in place: a broadcast
    # makes a new tile, and a core has no memory for a second one of this size.
    wide .= wide .- sum(wide; dims = 1) .* share
    squares = sum_squares(wide)
    wide .= wide .* inverse_sqrt.(squares .* share .+ Float32(eps))
    return wide
end

# The sum of the squares of each column of `t`, as a tile of one row.
@inline function sum_squares(t::Tile{Float32, Tuple{M, N}}) where {M, N}
    out = Tile{Float32}(undef, 1, N)
    for j in 1:N
        v = zero(Vec{TILE_LANES, Float32})
        for i in 1:TILE_LANES:M
            w = vload(Vec{TILE_LANES, Float32}, t, i, j)
            v = v + w * w
        end
        out[1, j] = sum(v)
    end
    return out
end

"""
    nt.normalized(tile) -> Tile{BFloat16}

[`layernorm`](@ref) of a tile, rounded to `BFloat16`: what a dense kernel takes
as the function of its input for a layer that normalizes it first.
"""
@inline function normalized(x::Tile{BFloat16, Tuple{M, N}}; eps::Real = 1.0f-5) where {M, N}
    M % TILE_LANES == 0 || throw(KernelError("`normalized` takes $TILE_LANES rows at a time: the tile has $M"))
    V = Vec{TILE_LANES, Float32}
    out = Tile{BFloat16}(undef, M, N)
    share = 1.0f0 / M
    # A column at a time, in the registers of the vector unit: no tile of
    # `Float32` is kept.
    for j in 1:N
        total = zero(V)
        for b in 0:(M ÷ TILE_LANES - 1)
            total = total + V(vload(Vec{TILE_LANES, BFloat16}, x, b * TILE_LANES + 1, j))
        end
        mean = reduce_lanes(+, total) * share
        squares = zero(V)
        for b in 0:(M ÷ TILE_LANES - 1)
            centered = V(vload(Vec{TILE_LANES, BFloat16}, x, b * TILE_LANES + 1, j)) - mean
            squares = squares + centered * centered
        end
        scale = inverse_sqrt(reduce_lanes(+, squares) * share + Float32(eps))
        for b in 0:(M ÷ TILE_LANES - 1)
            centered = V(vload(Vec{TILE_LANES, BFloat16}, x, b * TILE_LANES + 1, j)) - mean
            vstore!(Vec{TILE_LANES, BFloat16}(centered * scale), out, b * TILE_LANES + 1, j)
        end
    end
    return out
end

"""
    nt.Biased(g)

What a dense kernel does with a tile of its sums `acc` and the tile `bias` of
its rows: `BFloat16.(g.(acc .+ bias))`. `g` is a function of a number, such as
`identity` or a `relu`.
"""
struct Biased{G} <: Function
    g::G
end
@inline (f::Biased)(acc::Tile, bias::Tile) = BFloat16.(f.g.(acc .+ Float32.(bias)))

"""
    nt.BiasedSums(g)

As [`nt.Biased`](@ref), with the result left in `Float32`:
`g.(acc .+ bias)`.
"""
struct BiasedSums{G} <: Function
    g::G
end
@inline (f::BiasedSums)(acc::Tile, bias::Tile) = f.g.(acc .+ Float32.(bias))

"""
    nt.plus_residual(acc, residual)

What [`nt.dense_parts!`](@ref) does with a tile of its sums and the tile of
the residual by default: `BFloat16.(acc .+ residual)`.
"""
@inline plus_residual(acc::Tile, residual::Tile) = BFloat16.(acc .+ Float32.(residual))

# --- dense layers ---------------------------------------------------------------------------

"""
    nt.pack_dense(W, b; parts = 1, rows = nt.dense_rows(W; parts)) -> Matrix{BFloat16}

The weights `W`, `M x K`, and the bias `b` of a dense layer as the dense
kernels load them: column `i` holds rows `(i - 1) * rows + 1` to `i * rows` of
`W`, a tile of `rows x K`, and after it those elements of `b`. One load then
brings a core all it needs for a tile of the result. `M` is padded with zeros
to a multiple of `rows`.

With `parts`, for [`nt.dense_parts!`](@ref), a tile of the weights is cut
into as many tiles of `K / parts` columns, each a column of the result: first
the first part of every tile of rows, then the second parts, and so on. The
bias is with the first parts, and zeros with the rest.
"""
function pack_dense(W::AbstractMatrix, b::AbstractVector; parts::Integer = 1, rows::Integer = dense_rows(W; parts))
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

# The most elements of a packed tile of weights: two of them are on a core's
# stream at a time.
const DENSE_TILE_ELEMENTS = 8256

"""
    nt.dense_rows(W; parts = 1) -> Int

The rows of a tile of the weights `W` that [`nt.pack_dense`](@ref) makes by
default: the most of 64, 32 and 16 that keep a tile with its bias within
$DENSE_TILE_ELEMENTS elements. A core accumulates 64 rows at a time, which is
the fastest for each; a design of several kernels may only have room for
smaller tiles.
"""
function dense_rows(W::AbstractMatrix; parts::Integer = 1)
    K = size(W, 2) ÷ parts
    for rows in (64, 32, 16)
        rows * (K + 1) <= DENSE_TILE_ELEMENTS && return rows
    end
    throw(KernelError("weights of $K columns do not fit a core 16 rows at a time: pack them in `parts`, for `nt.dense_parts!`"))
end

# The tile of weights and the tile of the bias that the packed tile `p` holds.
@inline function unpack_dense(p::Tile{T}, ::Val{tm}, ::Val{K}) where {T, tm, K}
    flat = reshape(p, tm * K + tm)
    return reshape(subtile(flat, (1,), (tm * K,)), tm, K), subtile(flat, (tm * K + 1,), (tm,))
end

"""
    nt.dense_columns!(y, wb, x, pre, f, tiles)

A dense layer, `y = f(W * pre(x), b)`, as a tile kernel over the columns of
`x`: a grid point is `tn` columns, for which a core holds the tile of `x` and
is sent the weights a tile at a time. `wb` is [`nt.pack_dense`](@ref) of the
weights and the bias, `pre` a function of the tile of `x` (`identity`, or
[`nt.normalized`](@ref)), and `f` a function of the tile of sums and the
tile of the bias, such as an [`nt.Biased`](@ref). `tiles` is `(tm, tn, K)`.
The layer for many columns; see [`nt.dense!`](@ref) for few.

    wb = NPUArray(nt.pack_dense(W, b))
    @npu nt.dense_columns!(y, wb, x, identity, nt.Biased(relu))
"""
function dense_columns!(y, wb, x, pre::P, f::F, tiles) where {P, F}
    tm, tn, K = tiles
    j = bid(1)
    xs = pre(load(x, (1, j), (K, tn)))
    for i in 1:size(wb, 2)
        w, bias = unpack_dense(load(wb, (1, i), (tm * K + tm, 1)), Val(tm), Val(K))
        store(y, (i, j), f(muladd(w, xs, zeros(Float32, tm, tn)), bias))
    end
    return nothing
end

"""
    nt.dense!(y, wb, x, pre, f, tiles)

The layer of [`nt.dense_columns!`](@ref) as a tile kernel over the rows of
the weights: a grid point is a tile of `tm` rows, which a core holds while it
is sent `x`, `tn` columns at a time. The layer for few columns, as a token at
a time is.
"""
function dense!(y, wb, x, pre::P, f::F, tiles) where {P, F}
    tm, tn, K = tiles
    i = bid(1)
    w, bias = unpack_dense(load(wb, (1, i), (tm * K + tm, 1)), Val(tm), Val(K))
    for j in 1:num_tiles(x, 2, (K, tn))
        xs = pre(load(x, (1, j), (K, tn)))
        store(y, (i, j), f(muladd(w, xs, zeros(Float32, tm, tn)), bias))
    end
    return nothing
end

# The `tm` rows of `t` after its first `before`, copied to a tile.
@inline function tile_rows(t::Tile{T, Tuple{M, N}}, before::Int, ::Val{tm}) where {T, M, N, tm}
    tm % TILE_LANES == 0 || throw(KernelError("rows of a tile are taken $TILE_LANES at a time, not $tm"))
    rows = Tile{T}(undef, tm, N)
    for j in 1:N, b in 0:(tm ÷ TILE_LANES - 1)
        vstore!(vload(Vec{TILE_LANES, T}, t, before + b * TILE_LANES + 1, j), rows, b * TILE_LANES + 1, j)
    end
    return rows
end

"""
    nt.dense_parts!(y, wb, x, r, f, parts, tiles)

A dense layer with a residual, `y = f(W * x + b, r)`, for weights of more
columns than a core holds a tile of: a tile kernel over the rows of the
weights, as [`nt.dense!`](@ref), that is sent a tile of the weights and the
rows of `x` it multiplies in `parts` parts, and adds the products up. `wb` is
[`nt.pack_dense`](@ref) of the weights with `parts`, `r` an array of the
size of `y`, and `f` a function of the tile of sums and the tile of `r`, such
as [`nt.plus_residual`](@ref). `tiles` is `(tm, tn, K / parts, M)` with `M`
the rows of `y`, a multiple of `tm`: the cores of a column of the array are
sent `tn` columns of `r` as one tile, of which each takes its rows. `parts` is
a number of the launch, so layers of `K / parts` and of `K` columns, in one
part, are the same kernel.
"""
function dense_parts!(y, wb, x, r, f::F, parts::Int, tiles) where {F}
    tm, tn, Kp, M = tiles
    i = bid(1)
    for j in 1:num_tiles(x, 2, (Kp, tn))
        residual = tile_rows(load(r, (1, j), (M, tn)), (i - 1) * tm, Val(tm))
        acc = zeros(Float32, tm, tn)
        for p in 1:parts
            w, bias = unpack_dense(load(wb, (1, (p - 1) * (M ÷ tm) + i), (tm * Kp + tm, 1)), Val(tm), Val(Kp))
            acc = muladd(w, load(x, (p, j), (Kp, tn)), acc)
            # In place: a broadcast makes a new tile, which a loop cannot carry.
            acc .= acc .+ Float32.(bias)
        end
        store(y, (i, j), f(acc, residual))
    end
    return nothing
end

"""
    nt.dense_columns_parts!(y, wb, x, r, f, parts, tiles)

The layer of [`nt.dense_parts!`](@ref) as a tile kernel over the columns of
`x`, for many columns: a grid point is `tn` columns, for which a core is sent
`x` in `parts` tiles of `K / parts` rows and, for each, the weights of every
tile of rows. `tiles` is `(tm, tn, K / parts, M)`.
"""
function dense_columns_parts!(y, wb, x, r, f::F, parts::Int, tiles) where {F}
    tm, tn, Kp, M = tiles
    j = bid(1)
    residual = load(r, (1, j), (M, tn))
    # The sums of every tile of rows, side by side.
    sums = zeros(Float32, tm, tn * (M ÷ tm))
    for p in 1:parts
        xs = load(x, (p, j), (Kp, tn))
        for i in 1:num_tiles(y, 1, (tm, tn))
            w, bias = unpack_dense(load(wb, (1, (p - 1) * (M ÷ tm) + i), (tm * Kp + tm, 1)), Val(tm), Val(Kp))
            # The sums of this tile of rows are a part of `sums`, which is this
            # kernel's own: they are added to in place, through a view.
            acc = subtile(sums, (1, (i - 1) * tn + 1), (tm, tn))
            mul!(acc, w, xs, true, true)
            acc .= acc .+ Float32.(bias)
        end
    end
    for i in 1:num_tiles(y, 1, (tm, tn))
        store(y, (i, j), f(subtile(sums, (1, (i - 1) * tn + 1), (tm, tn)), tile_rows(residual, (i - 1) * tm, Val(tm))))
    end
    return nothing
end

"""
    nt.layernorm!(y, x, tiles)

`y = layernorm(x)` as a tile kernel: a grid point is `tn` columns. `tiles` is
`(M, tn)`, with `M` the rows of `x`.
"""
function layernorm!(y, x, tiles)
    M, tn = tiles
    j = bid(1)
    store(y, (1, j), BFloat16.(layernorm(load(x, (1, j), (M, tn)))))
    return nothing
end

# --- attention ------------------------------------------------------------------------------

"""
    nt.attention_block(d, kb) -> Int

The elements of one block of `kb` keys of `d` rows with their values, as
[`nt.attention!`](@ref) loads it: see [`nt.remember!`](@ref).
"""
attention_block(d::Integer, kb::Integer) = 2 * d * kb + kb

"""
    nt.attention_cache(d, context; kb = 16, heads = 1, rows = nt.attention_block(d, kb)) -> Matrix{BFloat16}

An empty cache of keys and values for [`nt.attention!`](@ref): a column for
every block of `kb` keys, none of which is visible yet. With more `rows` than
a block has elements, a column ends with zeros: a kernel that loads a column
of the size of the other tiles on its stream needs no padding for it.
"""
function attention_cache(
        d::Integer, context::Integer; kb::Integer = 16, heads::Integer = 1, rows::Integer = attention_block(d, kb),
    )
    rows >= attention_block(d, kb) || throw(ArgumentError("a block of $kb keys of $d rows has $(attention_block(d, kb)) elements, more than $rows rows"))
    cache = zeros(BFloat16, rows, cld(context, kb))
    cache[(2 * d * kb + 1):(2 * d * kb + kb), :] .= BFloat16(ATTENTION_HIDDEN)
    return cache
end

"""
    nt.ATTENTION_HIDDEN

What is added to the score of a key that is not to be seen.
"""
const ATTENTION_HIDDEN = -1.0f30

"""
    nt.remember!(cache, position, key, value; kb = 16, heads = 1)

Store `key` and `value`, vectors of `d` rows, as key `position` of `cache` (see
[`nt.attention_cache`](@ref)), and make it visible. A block of the cache
holds, for each head `h` with its `d / heads` rows: the keys as rows; then
for each head the values as columns; then for each key what is added to its
scores, 0 once it is stored.
"""
function remember!(cache::AbstractMatrix, position::Integer, key::AbstractVector, value::AbstractVector; kb::Integer = 16, heads::Integer = 1)
    d = length(key)
    dh = d ÷ heads
    block, slot = fldmod1(position, kb)
    for h in 1:heads
        rows = ((h - 1) * dh + 1):(h * dh)
        cache[(h - 1) * kb * dh + slot .+ kb .* (0:(dh - 1)), block] = view(key, rows)
        cache[d * kb + (h - 1) * dh * kb + (slot - 1) * dh .+ (1:dh), block] = view(value, rows)
    end
    cache[2 * d * kb + slot, block] = zero(eltype(cache))
    return cache
end

"""
    nt.cached(block, h, tiles) -> (keys, values, hidden)

The parts of head `h` in `block`, a tile that is a column of a cache of keys
and values (see [`nt.remember!`](@ref)), in a tile kernel: the keys, a row
each, the values, a column each, and what is added to the scores of each key.
`tiles` is `(d, tn, kb, heads)`, as for [`nt.attention!`](@ref).
"""
@inline function cached(block::Tile, h::Int, tiles)
    d, _, kb, heads = tiles
    dh = d ÷ heads
    flat = reshape(block, length(block))
    keys = reshape(subtile(flat, ((h - 1) * kb * dh + 1,), (kb * dh,)), kb, dh)
    values = reshape(subtile(flat, (d * kb + (h - 1) * dh * kb + 1,), (dh * kb,)), dh, kb)
    return keys, values, subtile(flat, (2 * d * kb + 1,), (kb,))
end

"""
    nt.attend_block(weighted, largest, total, queries, keys, values, hidden) -> (weighted, largest, total)

One block of keys in the online softmax of one head, in a tile kernel.
`queries` holds a query in each column, `keys` a key in each row and `values`
a value in each column (see [`nt.cached`](@ref)); `hidden` is added to the
scores: an element for each key, or a matrix with a column for each query.
`largest` and `total`, tiles of one row, are the largest score and the sum of
the weights of each query so far, and `weighted` the weighted values so far,
divided by that sum: before the first block, [`nt.ATTENTION_HIDDEN`](@ref),
zeros and zeros. The three are returned as they are after the block, as new
tiles:

    for k in 1:blocks
        keys, values, hidden = nt.cached(nt.load(kv, (1, k), (rows, 1)), h, tiles)
        weighted, largest, total = nt.attend_block(weighted, largest, total, queries, keys, values, hidden)
    end

A core computes them in the memory of the three that are passed where the
kernel does not use those afterwards, as in this loop.
"""
@inline function attend_block(weighted::Tile, largest::Tile, total::Tile, queries::Tile, keys::Tile, values::Tile, hidden::Tile)
    state = (tile_copy(weighted), tile_copy(largest), tile_copy(total))
    attend_block!(state..., queries, keys, values, hidden)
    return state
end

"""
    nt.attend_block!(weighted, largest, total, queries, keys, values, hidden)

[`nt.attend_block`](@ref) in place: `weighted`, `largest` and `total` are
changed to what they are after the block. They may be parts of larger tiles
([`nt.subtile`](@ref)), as the state of each head in [`nt.attention!`](@ref) is.

Changing a tile in place is allowed for now and discouraged: a future version may restrict it.
Prefer [`nt.attend_block`](@ref), which costs the same where the three tiles
are not used afterwards.
"""
@inline function attend_block!(
        weighted::Tile{Float32, Tuple{DH, TN}}, largest::Tile{Float32, Tuple{1, TN}},
        total::Tile{Float32, Tuple{1, TN}}, queries::Tile{BFloat16, Tuple{DH, TN}},
        keys::Tile{BFloat16, Tuple{KB, DH}}, values::Tile{BFloat16, Tuple{DH, KB}}, hidden::Tile{BFloat16},
    ) where {DH, TN, KB}
    (KB == TILE_LANES && DH % TILE_LANES == 0) || throw(
        KernelError("attention takes keys in blocks of $TILE_LANES and heads of a multiple of $TILE_LANES rows, not $KB and $DH")
    )
    V = Vec{TILE_LANES, Float32}
    scores = muladd(keys, queries, zeros(Float32, KB, TN))
    sharpness = inv(sqrt(Float32(DH)))
    weights = Tile{BFloat16}(undef, KB, TN)
    # A query at a time: its scores are a vector, and what is kept of it is
    # in all lanes of one, of which `lanes` passes on the first.
    lanes = Tile{Float32}(undef, TILE_LANES)
    for j in 1:TN
        score = vload(V, scores, 1, j) * sharpness + V(lanes_at(hidden, Val(KB), 1, j))
        before = vbroadcast(V, largest[1, j])
        top = max(before, reduce_lanes(max, score))
        # What was summed for a smaller maximum shrinks.
        kept = vbroadcast(V, total[1, j]) * exp(before - top)
        weight = exp(score - top)
        sum = kept + reduce_lanes(+, weight)
        share = inv(sum)
        vstore!(Vec{TILE_LANES, BFloat16}(weight * share), weights, 1, j)
        for b in 0:(DH ÷ TILE_LANES - 1)
            vstore!(vload(V, weighted, b * TILE_LANES + 1, j) * (kept * share), weighted, b * TILE_LANES + 1, j)
        end
        vstore!(top, lanes, 1)
        largest[1, j] = lanes[1]
        vstore!(sum, lanes, 1)
        total[1, j] = lanes[1]
    end
    mul!(weighted, values, weights, true, true)
    return nothing
end

# Store `rows`, the rows after the first `before` of `dest`, there.
@inline function store_rows!(dest::Tile{T, Tuple{M, N}}, rows::Tile{T, Tuple{tm, N}}, before::Int) where {T, M, N, tm}
    tm % TILE_LANES == 0 || throw(KernelError("rows of a tile are stored $TILE_LANES at a time, not $tm"))
    for j in 1:N, b in 0:(tm ÷ TILE_LANES - 1)
        vstore!(vload(Vec{TILE_LANES, T}, rows, b * TILE_LANES + 1, j), dest, before + b * TILE_LANES + 1, j)
    end
    return dest
end

"""
    nt.attention!(y, q, kv, x, bo, last, tiles)

Attention with a cache of keys and values as a tile kernel, `y = x + V *
softmax(K' * q / sqrt(d / heads)) + bo` for each head: a grid point is `tn`
columns of the queries `q`, for which a core is sent the cache `kv` (see
[`nt.attention_cache`](@ref)) a block of `kb` keys at a time, up to key
`last`. The softmax is computed as the blocks arrive: a core keeps the largest
score and the sum so far for every query and head, so the weights never leave
it and a text can have any number of keys. `tiles` is `(d, tn, kb, heads)`.

With four heads and no grid given, `@npu` launches
[`nt.attention_heads!`](@ref) instead, which computes the same with a head
on each core of a column.
"""
function attention!(y, q, kv, x, bo, last::Int, tiles)
    d, tn, kb, heads = tiles
    dh = d ÷ heads
    j = bid(1)
    queries = load(q, (1, j), (d, tn))
    residual = load(x, (1, j), (d, tn))
    bias = load(bo, 1, (d,))
    weighted = zeros(Float32, dh, tn * heads)
    largest = fill(ATTENTION_HIDDEN, 1, tn * heads)
    total = zeros(Float32, 1, tn * heads)
    # The queries of each head, a tile of its rows.
    by_head = Tile{BFloat16}(undef, dh, tn * heads)
    for h in 1:heads
        copyto!(subtile(by_head, (1, (h - 1) * tn + 1), (dh, tn)), tile_rows(queries, (h - 1) * dh, Val(dh)))
    end
    for k in 1:cld(last, kb)
        block = load(kv, (1, k), (2 * d * kb + kb, 1))
        for h in 1:heads
            keys, values, hidden = cached(block, h, tiles)
            # The state of a head is a part of three tiles that are this
            # kernel's own, and is changed in place, through views.
            attend_block!(
                subtile(weighted, (1, (h - 1) * tn + 1), (dh, tn)), subtile(largest, (1, (h - 1) * tn + 1), (1, tn)),
                subtile(total, (1, (h - 1) * tn + 1), (1, tn)), subtile(by_head, (1, (h - 1) * tn + 1), (dh, tn)),
                keys, values, hidden,
            )
        end
    end
    result = Tile{BFloat16}(undef, d, tn)
    for h in 1:heads
        attended = subtile(weighted, (1, (h - 1) * tn + 1), (dh, tn))
        before = tile_rows(residual, (h - 1) * dh, Val(dh))
        added = subtile(bias, ((h - 1) * dh + 1,), (dh,))
        store_rows!(result, BFloat16.((attended .+ Float32.(before)) .+ Float32.(added)), (h - 1) * dh)
    end
    store(y, (1, j), result)
    return nothing
end

"""
    nt.attention_heads!(y, q, kv, x, bo, last, tiles)

[`nt.attention!`](@ref) with a grid point for every head and `tn` columns
of the queries: the grid is `(heads, columns / tn)`, and the four cores of a
column of the array compute the four heads. The kernel for few queries, as a
token at a time is, where `attention!` would have four cores compute the same.
`heads` is 4.
"""
function attention_heads!(y, q, kv, x, bo, last::Int, tiles)
    d, tn, kb, heads = tiles
    dh = d ÷ heads
    h, j = bid(1), bid(2)
    queries = load(q, (h, j), (dh, tn))
    bias = load(bo, h, (dh,))
    residual = load(x, (h, j), (dh, tn))
    weighted = zeros(Float32, dh, tn)
    largest = fill(ATTENTION_HIDDEN, 1, tn)
    total = zeros(Float32, 1, tn)
    for k in 1:cld(last, kb)
        keys, values, hidden = cached(load(kv, (1, k), (2 * d * kb + kb, 1)), h, tiles)
        weighted, largest, total = attend_block(weighted, largest, total, queries, keys, values, hidden)
    end
    store(y, (h, j), BFloat16.((weighted .+ Float32.(residual)) .+ Float32.(bias)))
    return nothing
end

# --- convolution ----------------------------------------------------------------------------

# The elements of an image, of its result, the columns of the weights and the
# images of a tile of the convolution `kernel`, as constants of a kernel.
@generated function conv_tile_sizes(kernel::ConvKernel{G, D, KS, C, F, O}) where {G, D, KS, C, F, O}
    g = conv_geometry(D, KS, C, F)
    return :(($(g.input), $(g.output), $(g.blocks * (g.K + g.Q)), $G))
end

"""
    nt.conv!(y, w, x, kernel)

The convolution `kernel`, a [`ConvKernel`](@ref) passed as an
[`nt.Constant`](@ref), as a tile kernel: a grid point is the `G` images of
the kernel, which a core convolves with the weights, applies the kernel's
function to and pools. `x` holds an image in each column and `y` a result in
each column, as `reshape` gives them from arrays of `W x H x C x N`; `w` is
the weights as [`pack_conv_weights!`](@ref) writes them.

    kernel = IRON.ConvKernel{1, (28, 28, 1), (5, 5), 6, Nothing, BFloat16}()
    @npu nt.conv!(reshape(y, :, n), w, reshape(x, :, n), nt.Constant(kernel))
"""
function conv!(y, w, x, kernel)
    input, output, columns, G = conv_tile_sizes(kernel)
    j = bid(1)
    images = load(x, (1, j), (input, G))
    weights = load(w, (1, 1), (16, columns))
    results = Tile{kernel_output(kernel)}(undef, output, G)
    conv_images!(
        reshape(images, input * G), weights, reshape(results, output * G),
        Tile{kernel_output(kernel)}(undef, 16), Tile{BFloat16}(undef, 16, input), kernel,
    )
    store(y, (1, j), results)
    return nothing
end

default_grid(::typeof(conv!), y, w, x, kernel::Constant) = (cld(size(x, 2), kernel_images(kernel[])),)

# --- the tiles and the grid a library kernel takes by default -----------------------------

const DenseKernel = Union{typeof(dense_columns!), typeof(dense!)}
const DensePartsKernel = Union{typeof(dense_columns_parts!), typeof(dense_parts!)}

# The columns of a tile of a kernel whose grid is over the tiles of `N`
# columns: as many as leave a grid point for each of the 32 cores, and at most
# a vector of them.
dealt_columns(N::Integer) = clamp(prevpow(2, max(1, N ÷ (CORE_COLUMNS * CORE_ROWS))), 1, TILE_LANES)

# The columns of a tile of the dense kernel `f` for `N` columns.
tile_columns(::Union{typeof(dense_columns!), typeof(dense_columns_parts!)}, N::Integer) = dealt_columns(N)
tile_columns(::Union{typeof(dense!), typeof(dense_parts!)}, N::Integer) = TILE_LANES

function default_tiles(f::DenseKernel, y, wb, x, pre, g)
    K = size(x, 1)
    tm, extra = divrem(size(wb, 1), K + 1)
    (extra == 0 && tm % TILE_LANES == 0) || throw(
        KernelError(
            "the packed weights have $(size(wb, 1)) rows, which is not `rows * (K + 1)` for the $K rows of the \
            input and tiles of a multiple of $TILE_LANES rows: see `nt.pack_dense`"
        )
    )
    return (tm, tile_columns(f, size(x, 2)), K)
end
default_grid(::typeof(dense_columns!), y, wb, x, pre, f, tiles) = (cld(size(x, 2), tiles[][2]),)
default_grid(::typeof(dense!), y, wb, x, pre, f, tiles) = (size(wb, 2),)

function default_tiles(f::DensePartsKernel, y, wb, x, r, g, parts)
    M, K = size(y, 1), size(x, 1)
    Kp = K ÷ parts
    tm = size(wb, 1) ÷ (Kp + 1)
    (K % parts == 0 && size(wb, 1) == tm * (Kp + 1) && tm % TILE_LANES == 0 && M % tm == 0 && size(wb, 2) == parts * (M ÷ tm)) || throw(
        KernelError(
            "packed weights of size $(size(wb)) are not those of a layer from $K to $M rows in $parts parts, \
            with tiles of whole rows: see `nt.pack_dense`"
        )
    )
    return (tm, tile_columns(f, size(x, 2)), Kp, M)
end
default_grid(::typeof(dense_parts!), y, wb, x, r, f, parts, tiles) = (size(y, 1) ÷ tiles[][1],)
default_grid(::typeof(dense_columns_parts!), y, wb, x, r, f, parts, tiles) = (cld(size(x, 2), tiles[][2]),)

# The columns of a tile of `M` rows that a core normalizes at a time.
norm_columns(M::Integer) = clamp(prevpow(2, max(1, 2048 ÷ M)), 1, TILE_LANES)
default_tiles(::typeof(layernorm!), y, x) = (size(x, 1), min(norm_columns(size(x, 1)), dealt_columns(size(x, 2))))
default_grid(::typeof(layernorm!), y, x, tiles) = (cld(size(x, 2), tiles[][2]),)

default_grid(::typeof(attention!), y, q, kv, x, bo, last, tiles) = (cld(size(q, 2), tiles[][2]),)
# With a head for each core of a column, the heads are computed side by side:
# faster for every number of queries that was measured (16 to 128).
preferred_kernel(::typeof(attention!), y, q, kv, x, bo, last, tiles::Constant) =
    tiles[][4] == CORE_ROWS ? attention_heads! : attention!

# A dense layer that is called without tile sizes is dealt to the cores by the
# tiles of its columns or by the tiles of rows of its weights: by whichever
# there are more of, so that more cores share it.
function preferred_kernel(f::DenseKernel, y, wb, x, pre, g)
    N = size(x, 2)
    return cld(N, dealt_columns(N)) >= size(wb, 2) ? dense_columns! : dense!
end
function preferred_kernel(f::DensePartsKernel, y, wb, x, r, g, parts)
    N = size(x, 2)
    return cld(N, dealt_columns(N)) >= size(wb, 2) ÷ parts ? dense_columns_parts! : dense_parts!
end
default_grid(::typeof(attention_heads!), y, q, kv, x, bo, last, tiles) = (tiles[][4], cld(size(q, 2), tiles[][2]))

# --- the tile sizes a library kernel can take -----------------------------------------------

function candidate_tiles(f::DenseKernel, y, wb, x, pre, g)
    tm, tn, K = default_tiles(f, y, wb, x, pre, g)
    return unique!([(tm, columns, K) for columns in (tn, 2tn, 4tn, tn ÷ 2, tn ÷ 4) if columns >= 1])
end

function candidate_tiles(::typeof(layernorm!), y, x)
    M = size(x, 1)
    widest = norm_columns(M)
    first = default_tiles(layernorm!, y, x)[2]
    return unique!([(M, columns) for columns in (first, widest, max(1, widest ÷ 2), max(1, widest ÷ 4), 2 * widest)])
end
