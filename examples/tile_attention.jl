# Attention with a cache of keys and values as tile kernels, to read and to
# copy from. `transformer_tiles.jl` includes this file.
#
# The cache is a matrix with a column for every block of `kb` keys. A kernel
# loads a block as one tile, and the softmax over all keys is computed as the
# blocks arrive (`attend_block`): a core keeps, for every query, the largest
# score and the sum of the weights so far. So the attention weights never
# leave the core, and a text can have any number of keys.
#
# The kernels have a grid point for every head and tile of queries, so the four
# cores of a column of the array compute the four heads of a network.

using IRON
import IRON.NPUTile as nt
using BFloat16s: BFloat16
using LinearAlgebra: mul!

# What is added to the score of a key that is not to be seen.
const HIDDEN = -1.0f30

# --- the cache, on the host -----------------------------------------------------------------

"""
    attention_cache(d, context; kb = 16, heads = 1, rows = 2 * d * kb + kb) -> Matrix{BFloat16}

An empty cache for keys and values of `d` rows: a column for every block of
`kb` keys, none of which is visible yet. A block holds, for each head with its
`d / heads` rows, the keys as rows; then for each head the values as columns;
then for each key what is added to its scores, `HIDDEN` until it is stored.
With more `rows` than that, a column ends with zeros: a kernel that loads a
block of the size of the other tiles on its stream needs no padding for it.
"""
function attention_cache(d::Integer, context::Integer; kb::Integer = 16, heads::Integer = 1, rows::Integer = 2 * d * kb + kb)
    rows >= 2 * d * kb + kb || throw(ArgumentError("a block of $kb keys of $d rows has more than $rows elements"))
    cache = zeros(BFloat16, rows, cld(context, kb))
    cache[(2 * d * kb + 1):(2 * d * kb + kb), :] .= BFloat16(HIDDEN)
    return cache
end

"""
    remember!(cache, position, key, value; kb = 16, heads = 1)

Store `key` and `value`, vectors of `d` rows, as key `position` of `cache`,
and make it visible.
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

# --- what the kernels are made of -----------------------------------------------------------

# The parts of head `h` in `block`, a tile that is a column of the cache: the
# keys, a row each, the values, a column each, and what is added to the scores
# of each key. `tiles` starts with `(d, tn, kb, heads)`. Nothing is copied.
@inline function cached(block::Tile, h::Int, tiles)
    d, _, kb, heads = tiles
    dh = d ÷ heads
    flat = reshape(block, length(block))
    # The keys of all heads, then the values of all heads, then a number a key.
    all_keys, all_values = nt.extract(flat, (1,), (d * kb,)), nt.extract(flat, (2,), (d * kb,))
    keys = reshape(nt.extract(all_keys, (h,), (kb * dh,)), kb, dh)
    values = reshape(nt.extract(all_values, (h,), (dh * kb,)), dh, kb)
    return keys, values, nt.extract(flat, (2 * d + 1,), (kb,))
end

# What is added to the scores of query `j`: `hidden` has an element for each
# key, or a column for each query.
@inline hidden_scores(hidden::Tile{BFloat16, Tuple{KB}}, j::Int) where {KB} = vload(Vec{KB, BFloat16}, hidden, 1)
@inline hidden_scores(hidden::Tile{BFloat16, Tuple{KB, TN}}, j::Int) where {KB, TN} = vload(Vec{KB, BFloat16}, hidden, 1, j)

"""
    attend_block(weighted, largest, total, queries, keys, values, hidden) -> (weighted, largest, total)

One block of 16 keys in the softmax of one head. `queries` holds a query in
each column, `keys` a key in each row and `values` a value in each column;
`hidden` is added to the scores. `largest` and `total`, tiles of one row, are
the largest score and the sum of the weights of each query so far, and
`weighted` the weighted values so far, divided by that sum: before the first
block, `HIDDEN`, zeros and zeros. The three are returned as they are after the
block.

    for k in 1:blocks
        keys, values, hidden = cached(nt.load(kv, (1, k), (rows, 1)), h, tiles)
        weighted, largest, total = attend_block(weighted, largest, total, queries, keys, values, hidden)
    end

The copies cost nothing in such a loop: a core computes in the memory of a
tile that the kernel does not use afterwards.
"""
@inline function attend_block(weighted::Tile, largest::Tile, total::Tile, queries::Tile, keys::Tile, values::Tile, hidden::Tile)
    state = (copy(weighted), copy(largest), copy(total))
    attend_block!(state..., queries, keys, values, hidden)
    return state
end

@inline function attend_block!(
        weighted::Tile{Float32, Tuple{DH, TN}}, largest::Tile{Float32, Tuple{1, TN}},
        total::Tile{Float32, Tuple{1, TN}}, queries::Tile{BFloat16, Tuple{DH, TN}},
        keys::Tile{BFloat16, Tuple{KB, DH}}, values::Tile{BFloat16, Tuple{DH, KB}}, hidden::Tile{BFloat16},
    ) where {DH, TN, KB}
    (KB == 16 && DH % 16 == 0) || throw(
        IRON.KernelError("attention takes keys in blocks of 16 and heads of a multiple of 16 rows, not $KB and $DH")
    )
    V = Vec{16, Float32}
    scores = muladd(keys, queries, zeros(Float32, KB, TN))
    sharpness = inv(sqrt(Float32(DH)))
    weights = Tile{BFloat16}(undef, KB, TN)
    # A query at a time: its scores are a vector, and what is kept of it is
    # in all lanes of one, of which `lanes` passes on the first.
    lanes = Tile{Float32}(undef, 16)
    for j in 1:TN
        score = vload(V, scores, 1, j) * sharpness + V(hidden_scores(hidden, j))
        before = vbroadcast(V, largest[1, j])
        top = max(before, IRON.reduce_lanes(max, score))
        # What was summed for a smaller maximum shrinks.
        kept = vbroadcast(V, total[1, j]) * exp(before - top)
        weight = exp(score - top)
        sum = kept + IRON.reduce_lanes(+, weight)
        share = inv(sum)
        vstore!(Vec{16, BFloat16}(weight * share), weights, 1, j)
        for b in 0:(DH ÷ 16 - 1)
            vstore!(vload(V, weighted, b * 16 + 1, j) * (kept * share), weighted, b * 16 + 1, j)
        end
        vstore!(top, lanes, 1)
        largest[1, j] = lanes[1]
        vstore!(sum, lanes, 1)
        total[1, j] = lanes[1]
    end
    # `weighted += values * weights`.
    mul!(weighted, values, weights, true, true)
    return nothing
end

# --- the kernels ----------------------------------------------------------------------------

"""
    attend_heads!(y, q, kv, blocks, tiles)

The attention of head `nt.bid(1)` for the `tn` queries `nt.bid(2)`: the values
of the `blocks` first blocks of the cache `kv`, weighted by the softmax of the
scores of their keys with the queries, the first `d` rows of `q`. A query sees
the keys that the cache has stored. `tiles` is `(d, tn, kb, heads, rows)`, with
`rows` those of the cache; the grid is `(heads, queries / tn)`.
"""
function attend_heads!(y, q, kv, blocks::Int, tiles)
    d, tn, kb, heads, rows = tiles
    dh = d ÷ heads
    h, j = nt.bid(1), nt.bid(2)
    queries = nt.load(q, (h, j), (dh, tn))
    weighted = zeros(Float32, dh, tn)
    largest = fill(HIDDEN, 1, tn)
    total = zeros(Float32, 1, tn)
    for k in 1:blocks
        keys, values, hidden = cached(nt.load(kv, (1, k), (rows, 1)), h, tiles)
        weighted, largest, total = attend_block(weighted, largest, total, queries, keys, values, hidden)
    end
    nt.store(y, (h, j), BFloat16.(weighted))
    return nothing
end

"""
    attend_text!(y, q, kv, masks, blocks, tiles)

`attend_heads!` for the tokens of a text, `tn` at a time, which are those of
block `nt.bid(2)` of the cache: they see all keys of the blocks before, some
of their own block, and none of the blocks after. `masks` holds what is added
to the scores, a row for every key and a column for every token, side by side
for a block before the tokens', their own, and one after. The result is stored
in tiles of `part` tokens. `tiles` is `(d, tn, kb, heads, rows, part)`.
"""
function attend_text!(y, q, kv, masks, blocks::Int, tiles)
    d, tn, kb, heads, rows, part = tiles
    dh = d ÷ heads
    h, j = nt.bid(1), nt.bid(2)
    queries = nt.load(q, (h, j), (dh, tn))
    seen = nt.load(masks, (1, 1), (kb, 3 * tn))
    weighted = zeros(Float32, dh, tn)
    largest = fill(HIDDEN, 1, tn)
    total = zeros(Float32, 1, tn)
    for k in 1:blocks
        keys, values, _ = cached(nt.load(kv, (1, k), (rows, 1)), h, tiles)
        which = 1 + ifelse(k < j, 0, 1) + ifelse(k > j, 1, 0)
        hidden = nt.extract(seen, (1, which), (kb, tn))
        weighted, largest, total = attend_block(weighted, largest, total, queries, keys, values, hidden)
    end
    result = BFloat16.(weighted)
    for p in 1:(tn ÷ part)
        nt.store(y, (h, (tn ÷ part) * (j - 1) + p), nt.extract(result, (1, p), (dh, part)))
    end
    return nothing
end
