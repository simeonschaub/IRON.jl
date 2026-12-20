# The character-level GPT of `transformer.jl` with tile kernels: a token is
# three launches, where the functions under `@fuse` take five.
#
# A block of the network is five stages, each a tile kernel on a grid:
#
#   - the queries, keys and values of the normalized activations, one dense
#     layer of `3 d` rows (`IRON.dense!`, a grid point for every tile of rows);
#   - the attention (`attend_heads!` below, a grid point for every head and
#     tile of tokens): a core is sent the cache a block of 16 keys at a time and
#     keeps the softmax as the blocks arrive, so the attention weights never
#     leave it;
#   - the output weights of the attention and the residual (`IRON.dense_parts!`);
#   - the hidden layer of the MLP, and its output layer with the residual.
#
# The host stores the keys and the values of a token in the block's cache,
# which ends a launch. So the stages of a token are three programs: the first
# stage of the first block; the rest of a block with the first stage of the
# next; and the rest of the last block with the logits. `IRON.tile_design`
# makes one design for the three, and `IRON.tile_report` shows what a stage
# compiles to (`IRON_REPORT=1`).
#
# A text is first run as a whole (`prefill!`), in the same three launches: its
# dense layers are dealt to the cores by tiles of 4 tokens, and its attention
# by the head and by blocks of 16 tokens, with a mask that keeps a token from
# the keys after it. Each further token is one column (`decode!`), a tile of
# its own whose layers are dealt to the cores by the rows of their weights,
# and sees the keys that the cache marks as stored. The kernels of a text and those of a token are
# two designs: the code of all of them is more than the 16 KiB of a core.
#
#     IRON_RUN=1 julia --project=examples -t 6 examples/transformer_tiles.jl

include("transformer.jl")

using IRON: Biased, BiasedSums, plus_residual, pack_dense
using IRON: bid, load, store, subtile, cached, attend_block!, ATTENTION_HIDDEN

# The tokens whose attention a core computes at a time in a text, the keys of a
# block of a cache, and the tokens of a tile of a dense layer of a text.
const TOKENS = 16
const KEYS = 16
const LAYER_TOKENS = 4

# --- the attention ----------------------------------------------------------------

# The attention of one head, `bid(1)`, for the `tn` tokens `bid(2)`: the values
# of the `blocks` first blocks of the cache `kv`, weighted by the softmax of the
# scores of their keys with the queries, the first `d` rows of `qkv`. A token
# sees the keys that the cache has stored. `tiles` is `(d, tn, kb, heads, rows)`,
# with `rows` those of the cache.
function attend_heads!(y, qkv, kv, blocks::Int, tiles)
    d, tn, kb, heads, rows = tiles
    dh = d ÷ heads
    h, j = bid(1), bid(2)
    queries = load(qkv, (h, j), (dh, tn))
    weighted = zeros(Tile{Float32}, dh, tn)
    largest = fill!(Tile{Float32}(undef, 1, tn), ATTENTION_HIDDEN)
    total = zeros(Tile{Float32}, 1, tn)
    for k in 1:blocks
        keys, values, hidden = cached(load(kv, (1, k), (rows, 1)), h, tiles)
        attend_block!(weighted, largest, total, queries, keys, values, hidden)
    end
    store(y, (h, j), BFloat16.(weighted))
    return nothing
end

# `attend_heads!` for the tokens of a text, `TOKENS` at a time, which are those
# of block `bid(2)` of the cache: they see all keys of the blocks before, some
# of their own block, and none of the blocks after. `masks` holds what is added
# to the scores, a row for every key and a column for every token, side by
# side for a block before the tokens', their own, and one after. The result is
# stored in the tiles of `part` tokens that the layers after it load.
# `tiles` is `(d, tn, kb, heads, rows, part)`.
function attend_text!(y, qkv, kv, masks, blocks::Int, tiles)
    d, tn, kb, heads, rows, part = tiles
    dh = d ÷ heads
    h, j = bid(1), bid(2)
    queries = load(qkv, (h, j), (dh, tn))
    seen = load(masks, (1, 1), (kb, 3 * tn))
    weighted = zeros(Tile{Float32}, dh, tn)
    largest = fill!(Tile{Float32}(undef, 1, tn), ATTENTION_HIDDEN)
    total = zeros(Tile{Float32}, 1, tn)
    for k in 1:blocks
        keys, values, _ = cached(load(kv, (1, k), (rows, 1)), h, tiles)
        which = ifelse(k < j, 0, tn) + ifelse(k > j, tn, 0)
        hidden = subtile(seen, (1, which + 1), (kb, tn))
        attend_block!(weighted, largest, total, queries, keys, values, hidden)
    end
    result = BFloat16.(weighted)
    for q in 1:(tn ÷ part)
        store(y, (h, (tn ÷ part) * (j - 1) + q), subtile(result, (1, (q - 1) * part + 1), (dh, part)))
    end
    return nothing
end

# --- the programs -----------------------------------------------------------------

# A token on its own is a tile of one column, and its layers are dealt to the
# cores by the rows of their weights. Of a text, `LAYER_TOKENS` tokens are a
# tile, and the layers are dealt by those tiles, for `blocks` blocks of
# `TOKENS` tokens: `whole` says which.
tokens(whole) = whole ? LAYER_TOKENS : 1

# A dense layer `y = f(W * normalized(x) + b)`.
function layer!(y, wb, x, f, rows, whole, blocks)
    tiles = (rows, tokens(whole), GPT.d)
    if whole
        @tile grid = (blocks * TOKENS ÷ LAYER_TOKENS,) tiles = tiles IRON.dense_columns!(y, wb, x, IRON.normalized, f)
    else
        @tile tiles = tiles IRON.dense!(y, wb, x, IRON.normalized, f)
    end
    return nothing
end

# A dense layer with a residual, `y = r + W * x + b`, with the weights in `parts`.
function residual_layer!(y, wb, x, r, parts, whole, blocks)
    tiles = (32, tokens(whole), GPT.d, GPT.d)
    if whole
        @tile grid = (blocks * TOKENS ÷ LAYER_TOKENS,) tiles = tiles IRON.dense_columns_parts!(y, wb, x, r, plus_residual, parts)
    else
        @tile tiles = tiles IRON.dense_parts!(y, wb, x, r, plus_residual, parts)
    end
    return nothing
end

# The queries, keys and values of a block from the activations `x`.
projection!(a, x, w, whole, blocks) = layer!(a.qkv, w.project, x, Biased(identity), 32, whole, blocks)

# A block from its attention on: `a.out` from the activations `x`, the queries
# in `a.qkv` and the `blocks` first blocks of `cache`. `mask` is that of the
# tokens of a text, or `nothing` for a token on its own.
function after_projection!(a, x, cache, mask, blocks, w)
    (; d, heads, hidden) = GPT
    whole = mask !== nothing
    grid = (heads, whole ? blocks : 1)
    tiles = (d, whole ? TOKENS : 1, KEYS, heads, size(cache, 1))
    if whole
        @tile grid = grid tiles = (tiles..., LAYER_TOKENS) attend_text!(a.attended, a.qkv, cache, mask, blocks)
    else
        @tile grid = grid tiles = tiles attend_heads!(a.attended, a.qkv, cache, blocks)
    end
    residual_layer!(a.x, w.output, a.attended, x, 1, whole, blocks)
    layer!(a.h, w.hidden, a.x, Biased(gelu), 32, whole, blocks)
    residual_layer!(a.out, w.out, a.h, a.x, hidden ÷ d, whole, blocks)
    return nothing
end

# The launches after the first: a block from its attention on, with the
# queries, keys and values of the next block or with the logits.
function block_and_next!(a, x, cache, mask, blocks, w, next, w_next)
    after_projection!(a, x, cache, mask, blocks, w)
    projection!(next, a.out, w_next, mask !== nothing, blocks)
    return nothing
end
function block_and_logits!(a, x, cache, mask, blocks, w, logits, head)
    after_projection!(a, x, cache, mask, blocks, w)
    layer!(logits, head, a.out, BiasedSums(identity), 16, mask !== nothing, blocks)
    return nothing
end

# --- the network ------------------------------------------------------------------

"""
    TileNetwork(parameters)

The network with the trained `parameters` as tile kernels run it: the weights
of every dense layer packed with their bias (`IRON.pack_dense`), the gain and
the bias of each layer normalization as part of the weights that read it, a
cache of keys and values for each block, and the activations of one token and
of a text. The launches of a token are on one design, and those of
the tokens of a text on another.
"""
mutable struct TileNetwork
    const designs::Any
    const weights::Vector{Any}
    const head::NPUArray
    const embeddings::@NamedTuple{tok::Matrix{Float32}, pos::Matrix{Float32}}
    const caches::Vector{Any}
    const buckets::Dict{Int, Any}
    # What the tokens of a block of a text see of the keys of each block.
    const mask::NPUArray
    const vocabulary::Int
    length::Int
end

function TileNetwork(parameters)
    (; d, heads, hidden, context) = GPT
    vocabulary = size(parameters.tok, 2)
    # Tiles of 32 rows of weights leave room for the other kernels of a design.
    packed(W, b; rows = 32, options...) = NPUArray(pack_dense(W, b; rows, options...))
    weights = Any[
        (;
            project = packed(
                vcat(b.Wq .* b.g1', b.Wk .* b.g1', b.Wv .* b.g1'),
                vcat(b.Wq * b.b1 .+ b.bq, zeros(Float32, d), b.Wv * b.b1 .+ b.bv),
            ),
            output = packed(b.Wo, b.bo),
            hidden = packed(b.W1 .* b.g2', b.W1 * b.b2 .+ b.c1),
            out = packed(b.W2, b.c2; parts = hidden ÷ d),
        ) for b in parameters.blocks
    ]
    head = packed(parameters.Wout .* parameters.gf', parameters.Wout * parameters.bf .+ parameters.bout; rows = 16)
    # A block of a cache is as large as a tile of weights, which it shares a
    # stream with.
    caches = Any[NPUArray(IRON.attention_cache(d, context; kb = KEYS, heads, rows = 32 * (d + 1))) for _ in parameters.blocks]
    new(dims...) = fill!(NPUArray{BFloat16}(undef, dims...), zero(BFloat16))
    buckets = Dict{Int, Any}()
    for N in (1, context)
        blocks = [
            (; qkv = new(3 * d, N), attended = new(d, N), x = new(d, N), h = new(hidden, N), out = new(d, N))
                for _ in parameters.blocks
        ]
        buckets[N] = (; x = new(d, N), blocks, logits = fill!(NPUArray{Float32}(undef, 16 * cld(vocabulary, 16), N), 0))
    end
    # For the tokens of a block of a text and the keys of a block before it
    # (`offset` -1), of its own (0) and of a block after it (1).
    seen(offset) = BFloat16[offset > 0 || (offset == 0 && key > token) ? ATTENTION_HIDDEN : 0.0f0 for key in 1:KEYS, token in 1:TOKENS]
    mask = NPUArray(reduce(hcat, [seen(offset) for offset in -1:1]))
    # A design for the three programs of a token, and one for those of a
    # text: the code of all their kernels is more than a core holds.
    function design(N, mask)
        bucket = buckets[N]
        a, w, cache = bucket.blocks[1], weights[1], caches[1]
        return IRON.tile_design(
            () -> projection!(a, bucket.x, w, mask !== nothing, 1),
            () -> block_and_next!(a, bucket.x, cache, mask, 1, w, a, w),
            () -> block_and_logits!(a, bucket.x, cache, mask, 1, w, bucket.logits, head),
        )
    end
    designs = (token = design(1, nothing), text = design(context, mask))
    embeddings = (; tok = parameters.tok, pos = parameters.pos)
    return TileNetwork(designs, weights, head, embeddings, caches, buckets, mask, vocabulary, 0)
end

# The keys and the values of the first `n` columns of `qkv` as the keys from
# `first` on of `cache`.
function remember!(cache::NPUArray, qkv::NPUArray, n, first)
    d = GPT.d
    on_host(qkv; write = false) do projected
        on_host(cache; read = false) do kv
            for j in 1:n
                IRON.remember!(
                    kv, first + j - 1, view(projected, (d + 1):(2 * d), j), view(projected, (2 * d + 1):(3 * d), j);
                    kb = KEYS, heads = GPT.heads,
                )
            end
        end
    end
    return nothing
end

# The activations of the columns of `bucket.x` through all blocks and to the
# logits, in three launches. The keys and values of the first `n` columns
# become the keys of the caches from `first` on.
function forward!(net::TileNetwork, bucket, mask, n, first)
    design = mask === nothing ? net.designs.token : net.designs.text
    blocks = cld(first + n - 1, KEYS)
    x = bucket.x
    @npu design = design projection!(bucket.blocks[1], x, net.weights[1], mask !== nothing, blocks)
    for (l, (a, cache, w)) in enumerate(zip(bucket.blocks, net.caches, net.weights))
        remember!(cache, a.qkv, n, first)
        if l < length(bucket.blocks)
            @npu design = design block_and_next!(a, x, cache, mask, blocks, w, bucket.blocks[l + 1], net.weights[l + 1])
        else
            @npu design = design block_and_logits!(a, x, cache, mask, blocks, w, bucket.logits, net.head)
        end
        x = a.out
    end
    return bucket.logits
end

function embed!(net::TileNetwork, x, tokens, first)
    return on_host(x; read = false) do data
        fill!(data, zero(eltype(data)))
        for (j, token) in enumerate(tokens), i in axes(data, 1)
            data[i, j] = net.embeddings.tok[i, token] + net.embeddings.pos[i, first + j - 1]
        end
    end
end

function prefill!(net::TileNetwork, tokens::AbstractVector{<:Integer})
    n = length(tokens)
    1 <= n <= GPT.context || error("$n tokens, expected 1 to $(GPT.context)")
    # No key of the text before is to be seen.
    for cache in net.caches
        on_host(kv -> (kv[2 * GPT.d * KEYS .+ (1:KEYS), :] .= ATTENTION_HIDDEN), cache; read = false)
    end
    bucket = net.buckets[GPT.context]
    embed!(net, bucket.x, tokens, 1)
    forward!(net, bucket, net.mask, n, 1)
    logits = on_host(l -> l[1:net.vocabulary, 1:n], bucket.logits; write = false)
    net.length = n
    return logits
end

function decode!(net::TileNetwork, token::Integer)
    position = net.length + 1
    position <= GPT.context || error("the text has $(net.length) tokens, the most the network takes")
    bucket = net.buckets[1]
    embed!(net, bucket.x, (token,), position)
    logits = forward!(net, bucket, nothing, 1, position)
    net.length = position
    return on_host(l -> l[1:net.vocabulary, 1], logits; write = false)
end

# What each stage of a token compiles to: the tiles it loads and stores, the
# streams they are on, and the memory of a core.
function report(net::TileNetwork)
    bucket = net.buckets[1]
    a, w, cache = bucket.blocks[1], net.weights[1], net.caches[1]
    calls, _ = IRON.program_stages(block_and_logits!, a, bucket.x, cache, nothing, 1, w, bucket.logits, net.head)
    foreach(call -> IRON.tile_report(stdout, call), calls)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(min(6, Threads.nthreads()))
    data = load_text()
    (; parameters, vocabulary) = trained_gpt(; data)
    get(ENV, "IRON_RUN", "0") == "1" || exit()
    host = Network(parameters, Array, Float32, rounded)
    tiles = TileNetwork(parameters)
    get(ENV, "IRON_REPORT", "0") == "1" && report(tiles)
    text = data.held_out[1:GPT.context]
    for n in (16, 128)
        println(n, " tokens of the held-out text:")
        reference = logits(parameters, text[1:n])
        compare("tile kernels, whole, against Float32:", prefill!(tiles, text[1:n]), reference)
        by_token = hcat(prefill!(tiles, text[1:1])[:, 1], (decode!(tiles, token) for token in text[2:n])...)
        compare("tile kernels, by token, against Float32:", by_token, reference)
    end
    println("16 texts of 128 tokens of the held-out text:")
    evaluate("CPU as the NPU rounds:", host, parameters, data.held_out)
    evaluate("tile kernels:", tiles, parameters, data.held_out)
    println("Texts continued by 96 characters, each the most likely one:")
    agreement("CPU as the NPU rounds:", host, parameters, vocabulary, data.held_out)
    agreement("tile kernels:", tiles, parameters, vocabulary, data.held_out)
    println("Time, tile kernels:")
    time_prefill(parameters, text, tiles)
    for (from, to) in ((2, 16), (17, 64), (65, 128))
        time_decode(parameters, text, tiles, from, to)
    end
    println("Time, `@fuse`:")
    fused = Network(parameters, NPUArray, BFloat16, BFloat16)
    time_decode(parameters, text, fused, 17, 64)
    println("Float32 on the CPU: ", repr(generate(parameters, vocabulary, PROMPT, 96)))
    println("tile kernels:       ", repr(continued(tiles, vocabulary, PROMPT, 96)))
end
