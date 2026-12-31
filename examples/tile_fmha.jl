# Attention with several heads as a tile kernel: `examples/fmha.jl` of cuTile.jl
# (Apache-2.0), which computes the softmax as the keys arrive, line for line where the NPU
# allows it. What differs, and why:
#
# | cuTile.jl's kernel | this one | because |
# |:--|:--|:--|
# | the grid is (tiles of queries, heads * batches) | (4, tiles of queries / 4, heads * batches) | the first axis is the four cores of a column, which share the keys of a head; the other tiles of queries are an axis too, not a loop, so that all of them are split evenly over the columns |
# | a causal kernel stops at the last block of keys that its tile of queries sees | at the last that one of the 4 tiles of its column sees | the four cores are sent the same blocks |
# | offsets are `ct.arange(n)`, from 1 | `nt.arange(n; start = 0)` | the number of keys and the first block to mask are compared with positions that count from 0 |
# | scores are masked, then scaled | the queries are scaled | once for all keys, which takes 6% less time than to scale the scores, and no design for each scale |
# | exponentials in `Float32` | in `BFloat16`, with sums in `Float32` | a core computes them in a third of the time; the relative error of the results is 0.2% to 0.6% for 128 to 4096 keys, the most where few keys have most of the weight, and 0.2% in `Float32` |
# | `ct.@compiler_options`, `latency = ...` | none | there are no such hints |
# | `ct.@fpmode` | none | the vector unit always takes subnormal numbers as zero |
# | `Float16`, tiles of 128 x 128 or 64 x 64 | `BFloat16`, 32 x 32 | a core multiplies `BFloat16` and has 64 KiB |
#
#     julia --project=examples examples/tile_fmha.jl

using IRON
import IRON.NPUTile as nt
using BFloat16s: BFloat16

const INV_LOG_2 = Float32(1.0 / log(2.0))
const CORES = 4    # of a column, which share the keys of a head

function fmha_kernel(
        Q::nt.TileArray{T, 4}, K::nt.TileArray{T, 4}, V::nt.TileArray{T, 4}, Out::nt.TileArray{T, 4},
        qk_scale::Float32, input_pos::Int,
        TILE_D::Int, H::Int, TILE_M::Int, TILE_N::Int, QUERY_GROUP_SIZE::Int, CAUSAL::Bool, EVEN_K::Bool,
    ) where {T}
    bid_x = CORES * (nt.bid(2) - 1) + nt.bid(1)           # the tile of queries
    bid_y = nt.bid(3)
    batch_idx = cld(bid_y, H)
    head_idx = mod1(bid_y, H)
    off_kv_h = cld(head_idx, QUERY_GROUP_SIZE)

    qk_scale = qk_scale * INV_LOG_2                       # for `exp2`

    offs_m = (bid_x - 1) * TILE_M .+ nt.arange(TILE_M; start = 0)
    offs_m = offs_m .+ input_pos
    offs_m = reshape(offs_m, (1, TILE_M))
    offs_n_tile = nt.arange(TILE_N; start = 0)
    offs_n_tile = reshape(offs_n_tile, (TILE_N, 1))

    # The largest score, the sum of the weights, and the weighted values so far.
    m_i = fill(Float32(-Inf), (1, TILE_M))
    l_i = zeros(Float32, (1, TILE_M))
    acc = zeros(Float32, (TILE_D, TILE_M))

    q = reshape(nt.load(Q; index = (1, bid_x, head_idx, batch_idx), shape = (TILE_D, TILE_M, 1, 1)), (TILE_D, TILE_M))
    q = convert(nt.Tile{T}, q .* qk_scale)

    # Loop bounds: the first block of keys that some query does not see whole, and the number of blocks to look at,
    # which is that of the last of the four tiles of queries of a column.
    m_end = input_pos + CORES * nt.bid(2) * TILE_M
    k_seqlen = size(K, 2)
    if CAUSAL
        mask_start = fld(input_pos + (bid_x - 1) * TILE_M, TILE_N)
        mask_start = min(mask_start, fld(k_seqlen, TILE_N))
        Tc = cld(min(m_end, k_seqlen), TILE_N)
    else
        Tc = cld(k_seqlen, TILE_N)
        mask_start = fld(k_seqlen, TILE_N)
    end

    for j in 0:(Tc - 1)
        k = reshape(nt.load(K; index = (j + 1, 1, off_kv_h, batch_idx), shape = (TILE_N, TILE_D, 1, 1), order = (2, 1, 3, 4)), (TILE_N, TILE_D))
        qk = zeros(Float32, (TILE_N, TILE_M))
        qk = muladd(k, q, qk)

        if (CAUSAL | !EVEN_K) & (j >= mask_start)
            offs_n = j * TILE_N .+ offs_n_tile
            mask = fill(true, (TILE_N, TILE_M))
            if !EVEN_K
                mask = mask .& (offs_n .< k_seqlen)
            end
            if CAUSAL
                mask = mask .& (offs_m .>= offs_n)
            end
            qk = qk .+ ifelse.(mask, 0.0f0, Float32(-Inf))
        end

        m_ij = max.(m_i, maximum(qk; dims = 1))
        # In `Float32`, leave out `convert` here and in `alpha`, and convert `p` to a `nt.Tile{T}` for the product with `v`.
        p = exp2.(convert(nt.Tile{T}, qk .- m_ij))
        l_ij = sum(convert(nt.Tile{Float32}, p); dims = 1)
        alpha = exp2.(convert(nt.Tile{T}, m_i .- m_ij))
        l_i = l_i .* alpha .+ l_ij
        acc = acc .* alpha

        v = reshape(nt.load(V; index = (1, j + 1, off_kv_h, batch_idx), shape = (TILE_D, TILE_N, 1, 1)), (TILE_D, TILE_N))
        acc = muladd(v, p, acc)
        m_i = m_ij
    end

    acc = acc ./ l_i
    acc = reshape(convert(nt.Tile{T}, acc), (TILE_D, TILE_M, 1, 1))
    nt.store(Out; index = (1, bid_x, head_idx, batch_idx), tile = acc)
    return nothing
end

# `Out` and `Q` are `D x queries x heads x batches`, `K` and `V` the same with the keys and
# with one head for every `query_group_size` of the queries.
function fmha!(Out, Q, K, V, qk_scale, input_pos, query_group_size, causal, tile_m, tile_n)
    D_k, SeqLen_Q, Heads, Batch = size(Q)
    SeqLen_KV = size(K, 2)
    even_k = (SeqLen_KV % tile_n) == 0
    grid = (CORES, cld(SeqLen_Q, CORES * tile_m), Batch * Heads)
    @npu grid = grid fmha_kernel(
        Q, K, V, Out, qk_scale, input_pos, nt.Constant(D_k), nt.Constant(Heads),
        nt.Constant(tile_m), nt.Constant(tile_n), nt.Constant(query_group_size),
        nt.Constant(causal), nt.Constant(even_k),
    )
    return Out
end

function ref_fmha(Q, K, V, qk_scale, input_pos, causal)
    Q, K, V = Float32.(Q), Float32.(K), Float32.(V)
    Out = similar(Q)
    for b in axes(Q, 4), h in axes(Q, 3)
        kh = cld(h, size(Q, 3) ÷ size(K, 3))
        scores = K[:, :, kh, b]' * Q[:, :, h, b] .* qk_scale
        if causal
            scores[[n > m + input_pos for n in axes(scores, 1), m in axes(scores, 2)]] .= -Inf32
        end
        weights = exp.(scores .- maximum(scores; dims = 1))
        Out[:, :, h, b] = V[:, :, kh, b] * (weights ./ sum(weights; dims = 1))
    end
    return Out
end

# With `uneven`, a few keys have most of the weight.
function test_fmha(
        batch, heads, seq_q, seq_kv, d;
        qk_scale = 1 / sqrt(Float32(d)), input_pos = 0, query_group_size = 1, causal = false, uneven = false,
    )
    random(length, heads) = BFloat16.(uneven ? 3 .* randn(Float32, d, length, heads, batch) : rand(Float32, d, length, heads, batch) .- 0.5f0)
    Q, K, V = random(seq_q, heads), random(seq_kv, heads ÷ query_group_size), random(seq_kv, heads ÷ query_group_size)
    out = NPUArray(zeros(BFloat16, size(Q)))
    fmha!(out, map(NPUArray, (Q, K, V))..., qk_scale, input_pos, query_group_size, causal, 32, 32)
    @assert isapprox(Float32.(Array(out)), ref_fmha(Q, K, V, qk_scale, input_pos, causal); rtol = 1.0e-2, atol = 1.0e-3)
    return println("B=$batch H=$heads M=$seq_q N=$seq_kv D=$d $((; input_pos, query_group_size, causal, uneven)): passed")
end

if abspath(PROGRAM_FILE) == @__FILE__
    test_fmha(2, 8, 128, 128, 64)
    test_fmha(2, 8, 128, 128, 64; causal = true)
    test_fmha(2, 8, 128, 128, 64; uneven = true)
    test_fmha(4, 16, 256, 256, 64; causal = true)
end
