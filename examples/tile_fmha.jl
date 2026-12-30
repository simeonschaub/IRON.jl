# Attention with several heads as a tile kernel: `examples/fmha.jl` of cuTile.jl
# (Apache-2.0), which computes the softmax as the keys arrive, line for line where the NPU
# allows it. What differs, and why:
#
# | cuTile.jl's kernel | this one | because |
# |:--|:--|:--|
# | the grid is (tiles of queries, heads * batches) | (4, heads of `Q` for a head of `K`, heads of `K` * batches), and a loop over rounds of 4 tiles | the four cores of a column share the keys of a head |
# | arrays `D x length x heads x batches` | `D x length x (heads * batches)`, reshaped by `fmha!` | an index is a sum of multiples of `nt.bid`s, without `cld` and `mod1` |
# | `off_kv_h = cld(head_idx, QUERY_GROUP_SIZE)` | `off_kv_h = nt.bid(3)`, and `head_idx` is computed from it | the same |
# | a causal kernel stops at the last block of keys that its tile of queries sees | at the last that one of the 4 tiles sees, `k_blocks`, with a launch of the kernel for every round (`fmha_rounds!`) | the four cores are sent the same blocks |
# | scores are masked, then scaled | the queries are scaled | once for all keys, and a product of `Float32` with `-Inf` is a NaN on a core |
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
        Q, K, V, Out, qk_scale::Float32, input_pos::Int, first_round::Int, last_round::Int, k_blocks::Int,
        TILE_D::Int, TILE_M::Int, TILE_N::Int, QUERY_GROUP_SIZE::Int, CAUSAL::Bool, EVEN_K::Bool,
    )
    T = eltype(Q)
    off_kv_h = nt.bid(3)
    head_idx = (off_kv_h - 1) * QUERY_GROUP_SIZE + nt.bid(2)
    qk_scale = qk_scale * INV_LOG_2                       # for `exp2`
    offs_m_tile = reshape(nt.arange(TILE_M; start = 0), (1, TILE_M))
    offs_n_tile = reshape(nt.arange(TILE_N; start = 0), (TILE_N, 1))
    k_seqlen = size(K, 2)

    for round in first_round:last_round
        idx_x = CORES * (round - 1) + nt.bid(1)           # the tile of queries
        offs_m = (idx_x - 1) * TILE_M + input_pos .+ offs_m_tile

        # The largest score, the sum of the weights, and the weighted values so far.
        m_i = fill(Float32(-Inf), (1, TILE_M))
        l_i = zeros(Float32, (1, TILE_M))
        acc = zeros(Float32, (TILE_D, TILE_M))
        q = reshape(nt.load(Q; index = (1, idx_x, head_idx), shape = (TILE_D, TILE_M, 1)), (TILE_D, TILE_M))
        q = convert(nt.Tile{T}, q .* qk_scale)

        # The first block of keys that some query does not see whole.
        mask_start = fld(k_seqlen, TILE_N)
        CAUSAL && (mask_start = min(mask_start, fld(input_pos + (idx_x - 1) * TILE_M, TILE_N)))

        for j in 0:(k_blocks - 1)
            k = reshape(nt.load(K; index = (j + 1, 1, off_kv_h), shape = (TILE_N, TILE_D, 1), order = (2, 1, 3)), (TILE_N, TILE_D))
            qk = muladd(k, q, zeros(Float32, (TILE_N, TILE_M)))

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

            v = reshape(nt.load(V; index = (1, j + 1, off_kv_h), shape = (TILE_D, TILE_N, 1)), (TILE_D, TILE_N))
            acc = muladd(v, p, acc)
            m_i = m_ij
        end

        acc = acc ./ l_i
        nt.store(Out; index = (1, idx_x, head_idx), tile = reshape(convert(nt.Tile{T}, acc), (TILE_D, TILE_M, 1)))
    end
    return nothing
end

# All rounds at once, or, if causal, one at a time over the blocks of keys that its queries see.
function fmha_rounds!(Q, K, V, Out, qk_scale, input_pos, grid, tile_m, tile_n, causal, constants)
    rounds = cld(size(Q, 2), CORES * tile_m)
    at_once = causal ? 1 : rounds
    for first_round in 1:at_once:rounds
        last_round = first_round + at_once - 1
        seen = causal ? min(size(K, 2), input_pos + CORES * tile_m * last_round) : size(K, 2)
        @tile grid = grid fmha_kernel(Q, K, V, Out, qk_scale, input_pos, first_round, last_round, cld(seen, tile_n), constants...)
    end
    return nothing
end

# `Out` and `Q` are `D x queries x heads x batches`, `K` and `V` the same with the keys and
# with one head for every `query_group_size` of the queries.
function fmha!(Out, Q, K, V; qk_scale = 1 / sqrt(Float32(size(Q, 1))), input_pos = 0, causal = false, tile_m = 32, tile_n = 32)
    D_k, SeqLen_Q, Heads, Batch = size(Q)
    SeqLen_KV, KV_Heads = size(K, 2), size(K, 3)
    heads_in_a_row(A) = reshape(A, size(A, 1), size(A, 2), :)
    grid = (CORES, Heads ÷ KV_Heads, KV_Heads * Batch)
    constants = map(nt.Constant, (D_k, tile_m, tile_n, Heads ÷ KV_Heads, causal, SeqLen_KV % tile_n == 0))
    @npu fmha_rounds!(map(heads_in_a_row, (Q, K, V, Out))..., qk_scale, input_pos, grid, tile_m, tile_n, causal, constants)
    return Out
end

function ref_fmha(Q, K, V; qk_scale = 1 / sqrt(Float32(size(Q, 1))), input_pos = 0, causal = false)
    Q, K, V = Float32.(Q), Float32.(K), Float32.(V)
    Out = similar(Q)
    for b in axes(Q, 4), h in axes(Q, 3)
        kh = cld(h, size(Q, 3) ÷ size(K, 3))
        scores = K[:, :, kh, b]' * Q[:, :, h, b] .* qk_scale
        causal && (scores[[n > m + input_pos for n in axes(scores, 1), m in axes(scores, 2)]] .= -Inf32)
        weights = exp.(scores .- maximum(scores; dims = 1))
        Out[:, :, h, b] = V[:, :, kh, b] * (weights ./ sum(weights; dims = 1))
    end
    return Out
end

# With `uneven`, a few keys have most of the weight.
function test_fmha(batch, heads, seq_q, seq_kv, d; query_group_size = 1, uneven = false, options...)
    random(length, heads) = BFloat16.(uneven ? 3 .* randn(Float32, d, length, heads, batch) : rand(Float32, d, length, heads, batch) .- 0.5f0)
    Q, K, V = random(seq_q, heads), random(seq_kv, heads ÷ query_group_size), random(seq_kv, heads ÷ query_group_size)
    out = fmha!(NPUArray(zeros(BFloat16, size(Q))), map(NPUArray, (Q, K, V))...; options...)
    @assert isapprox(Float32.(Array(out)), ref_fmha(Q, K, V; options...); rtol = 1.0e-2, atol = 1.0e-3)
    return println("B=$batch H=$heads M=$seq_q N=$seq_kv D=$d $((; uneven, options...)): passed")
end

if abspath(PROGRAM_FILE) == @__FILE__
    test_fmha(2, 8, 128, 128, 64)
    test_fmha(2, 8, 128, 128, 64; causal = true)
    test_fmha(2, 8, 128, 128, 64; uneven = true)
    test_fmha(4, 16, 256, 256, 64; causal = true)
end
