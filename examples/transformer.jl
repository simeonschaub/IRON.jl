# A small character-level GPT on the NPU: a decoder-only transformer trained on
# the CPU on the works of Shakespeare, which continues a text one character at a
# time with its matrix products, layer normalizations, attention and softmax
# computed by the cores.
#
# The tokens of a sequence are the columns of the activations, `d x N`. A block
# of the network is two functions under `@fuse`, with a little work on the host
# between them:
#
#   - `project!` normalizes the activations and multiplies them with the weights
#     of the queries, the keys and the values;
#   - the host appends the keys and the values to the block's cache, the keys as
#     rows and the values with the output weights of their head applied;
#   - `attend!` computes the attention of every head over the cache (the scores,
#     the mask and the softmax over the keys are one stage, the weighted sum of
#     the values and the residual are the next), then the MLP and its residual.
#
# The cache has a row for each of the `GPT.context` tokens a sequence can have,
# and a mask keeps a token from attending to the rows after it, so that the
# arrays are of the same size for every length of the text. A text is first run
# as a whole (`prefill!`), in arrays of 16, 32, 64 or 128 columns, whichever
# holds it; each further token is then one column (`decode!`), in arrays of 16.
#
# The same functions run on `Float32` arrays on the CPU, with every activation
# rounded as the NPU stores it, which is what the NPU's logits are checked
# against. Both are compared with the network as it was trained, in `Float32`
# (`logits` in `transformer_train.jl`), which is also what is timed on the CPU.
#
# The text is downloaded and the network trained (with Flux, about five minutes)
# the first time, and kept in `IRON_TRANSFORMER_CACHE` (by default under
# `~/.cache/IRON.jl`).
#
# Many texts at once are run by `transformer_batched.jl`, for this network and a
# wider one (`WIDE`, which takes about 20 minutes to train): there the tokens
# of all texts are the columns, the cores compute the products with the weights
# for all of them, and the host the attention.
#
# With the weights stored in lower precision (`WEIGHTS`: microfloats of a byte,
# packed codes, MX blocks), the cores decode them as they multiply; the example
# measures what each format costs in accuracy on the CPU and, for some, on the
# NPU.
#
#     julia --project=examples -t 6 examples/transformer.jl             # train, sample on the CPU
#     IRON_RUN=1 julia --project=examples -t 6 examples/transformer.jl  # and on the NPU, timed

using IRON
using IRON: on_host, QuantizedMatrix
using Microfloats: Float8_E4M3FN, Float8_E5M2, Float6_E2M3FN, Float4_E2M1FN
using NNlib: softmax
using BFloat16s: BFloat16
using LinearAlgebra: BLAS, I
using Printf: @printf

include("timing.jl")
include("transformer_data.jl")
include("transformer_train.jl")

# --- the weights ------------------------------------------------------------------

# The score of a key that a query does not attend to, before the softmax.
const MASKED = -1.0f4

# The numbers of columns of the arrays a text is run in.
const BUCKETS = (16, 32, 64, 128)

# The rows of head `h` in the queries, keys and values.
head_rows(h) = (h - 1) * (GPT.d ÷ GPT.heads) .+ (1:(GPT.d ÷ GPT.heads))

"""
    folded(p) -> (; blocks, Wout, bout)

The parameters `p` of the network as the weights of the products that the NPU
computes, in `Float32`. The cores normalize a column to mean 0 and variance 1;
the gain and the bias of each layer normalization are part of the weights and
the biases of the products that read it. For each block:

  - `Wq` (`heads * d x d`) and `bq`: the weights of the queries once for each
    head, with all rows but that head's zero, so that the columns of
    `reshape(Wq * z .+ bq, d, :)` are the queries of one token and one head.
    The scale `1 / sqrt(d / heads)` of the scores is part of them.
  - `Wk`: the weights of the keys. Their bias adds the same to every score of a
    query, which the softmax takes out again, and is left out.
  - `Wvo` (`heads * d x d`): for each head, the output weights of its rows times
    its weights of the values, so that what the cache holds of a token is what
    it adds to the result of each head when all the attention is on it. `bo` has
    the bias of the values, which the output weights are applied to as well.
  - `W1`, `c1`, `W2`, `c2`: the MLP.
"""
function folded(p)
    (; d, heads) = GPT
    scale = inv(sqrt(Float32(d ÷ heads)))
    only_head(h, x) = x .* [i in head_rows(h) for i in 1:d]
    blocks = map(p.blocks) do b
        Wq, bq = b.Wq .* b.g1' .* scale, (b.Wq * b.b1 .+ b.bq) .* scale
        Wv = b.Wv .* b.g1'
        (;
            Wq = reduce(vcat, [only_head(h, Wq) for h in 1:heads]),
            bq = reduce(vcat, [only_head(h, bq) for h in 1:heads]),
            Wk = b.Wk .* b.g1',
            Wvo = reduce(vcat, [b.Wo[:, head_rows(h)] * Wv[head_rows(h), :] for h in 1:heads]),
            bo = b.bo .+ b.Wo * (b.Wv * b.b1 .+ b.bv),
            W1 = b.W1 .* b.g2', c1 = b.W1 * b.b2 .+ b.c1, b.W2, b.c2,
        )
    end
    return (; blocks, Wout = p.Wout .* p.gf', bout = p.Wout * p.bf .+ p.bout)
end

# What `BFloat16` keeps of a `Float32`, for the network on the CPU with the NPU's
# number formats.
rounded(x) = Float32(BFloat16(x))

# --- the network ------------------------------------------------------------------

# The functions store into the arrays of `a` (see `Network`). `w` are the weights
# of the block, `T` the type the activations are stored as or a function that
# rounds them, and `unit` an identity matrix: `unit * x` is how a function of
# the columns of `x`, or a sum with a product, reads an array.

# The normalized activations of `x`, and their queries, keys and values.
@fuse function project!(a, x, w, unit, T)
    a.z .= T.(layernorm(unit * x))
    a.q .= T.(w.Wq * a.z .+ w.bq)
    a.k .= T.(w.Wk * a.z)
    a.v .= T.(w.Wvo * a.z)
    return nothing
end

# The block's result `a.out` from the queries `a.q` and the keys and values of
# `cache`. A column of `a.p` is the attention of one token and one head over
# the keys, and the next stage reads the columns of a token as one: the weights
# of all heads over all values.
#
# `reshape(a.p, ...)` is another array on the buffer of `a.p`, which the launch
# that stores `a.p` reads. The products of a launch run one after another, and
# the cores use arrays of whole tiles where they are, so the two stages share
# the launch. With sizes that need a padded copy of the attention weights,
# which the host fills before a launch, they would run as two.
@fuse function attend!(a, x, cache, mask, w, unit, T)
    queries = reshape(a.q, GPT.d, :)
    a.p .= T.(softmax(cache.keys * queries .+ unit * mask; dims = 1))
    a.x .= T.(unit * x .+ cache.values * reshape(a.p, :, size(x, 2)) .+ w.bo)
    a.z .= T.(layernorm(unit * a.x))
    a.h .= T.(gelu.(w.W1 * a.z .+ w.c1))
    a.out .= T.(unit * a.x .+ w.W2 * a.h .+ w.c2)
    return nothing
end

# `attend!` for weights in lower precision (see `WEIGHTS`). The weights of the
# MLP are stored times a power of two, which is in the biases as well: the
# hidden layer divides it out before the GELU (`w.u1`), and the output of the
# MLP, a product of its own, is added to the residual with it divided out, as a
# product with `w.unit2`, an identity matrix over that power of two.
@fuse function attend_stored!(a, x, cache, mask, w, unit, T)
    queries = reshape(a.q, GPT.d, :)
    a.p .= T.(softmax(cache.keys * queries .+ unit * mask; dims = 1))
    a.x .= T.(unit * x .+ cache.values * reshape(a.p, :, size(x, 2)) .+ w.bo)
    a.z .= T.(layernorm(unit * a.x))
    a.h .= T.(gelu.((w.W1 * a.z .+ w.c1) .* w.u1))
    a.t .= T.(w.W2 * a.h .+ w.c2)
    a.out .= T.(unit * a.x .+ w.unit2 * a.t)
    return nothing
end

# The logits of every column of `x`.
@fuse function head!(a, x, w, unit, T)
    a.z .= T.(layernorm(unit * x))
    a.logits .= w.Wout * a.z .+ w.bout
    return a.logits
end

# The keys and values of the columns `columns` of a block's activations `a` into
# the rows `rows` of its cache: the keys as rows, and the values of each head
# as the columns of that head. They are multiplied by `w.key_scale` and
# `w.value_scale`, which divide out the powers of two that weights in lower
# precision are stored with.
function remember!(cache, a, columns, rows, w)
    context = GPT.context
    on_host(a.k; write = false) do k
        on_host(cache.keys; read = false) do keys
            for (j, t) in zip(columns, rows), i in axes(k, 1)
                keys[t, i] = k[i, j] * w.key_scale
            end
        end
    end
    on_host(a.v; write = false) do v
        on_host(cache.values; read = false) do values
            for h in 1:GPT.heads, (j, t) in zip(columns, rows), i in 1:GPT.d
                values[((h - 1) * context + t - 1) * GPT.d + i] = v[((j - 1) * GPT.heads + h - 1) * GPT.d + i] * w.value_scale
            end
        end
    end
    return nothing
end

# --- weights in lower precision ---------------------------------------------------

# A microfloat has a fixed range, and the weights of a matrix are far below it.
# So a matrix is stored times a power of two: the one of those near the top of
# the range that loses the least.
function weight_scale(::Type{F}, W) where {F}
    top = Float32(floatmax(F))
    held(s) = Float32.(F.(clamp.(W .* s, -top, top))) ./ s
    e = floor(Int, log2(top / maximum(abs, W)))
    return argmin(s -> sum(abs2, held(s) .- W), 2.0f0 .^ ((e - 2):(e + 1)))
end

# For each way to store a matrix of weights `W`: the operand on the NPU (made
# when `npu()` is called), the values it holds, and the power of two they are
# stored times. The blocks of an MX format have scales of their own.
function scaled(::Type{F}, store) where {F}
    return function (W)
        scale = weight_scale(F, W)
        top = Float32(floatmax(F))
        codes = F.(clamp.(W .* scale, -top, top))
        return (; npu = () -> store(codes), values = Float32.(codes), scale)
    end
end
function blocks(::Type{F}) where {F}
    return function (W)
        # A block is 32 rows of a column, the last one filled up with zeros. An
        # `MXArray` holds 32 blocks to a superblock along its first dimension.
        padded = zeros(Float32, 32 * cld(size(W, 1), 32), size(W, 2))
        padded[axes(W)...] = W
        column = zeros(Float32, 1024 * cld(length(padded), 1024), 1)
        copyto!(column, padded)
        values = reshape(collect(MXArray{F}(column))[1:length(padded)], size(padded))[axes(W)...]
        return (; npu = () -> QuantizedMatrix{MX{F}}(W), values, scale = 1.0f0)
    end
end

const WEIGHTS = [
    "FP8 E4M3" => scaled(Float8_E4M3FN, NPUArray),
    "FP8 E5M2" => scaled(Float8_E5M2, NPUArray),
    "FP6 E2M3, packed" => scaled(Float6_E2M3FN, QuantizedMatrix{Packed{Float6_E2M3FN}}),
    "FP4 E2M1, packed" => scaled(Float4_E2M1FN, QuantizedMatrix{Packed{Float4_E2M1FN}}),
    "MXFP8 E4M3" => blocks(Float8_E4M3FN),
    "MXFP6 E2M3" => blocks(Float6_E2M3FN),
    "MXFP4 E2M1" => blocks(Float4_E2M1FN),
    "MXINT8" => blocks(Int8),
]

# The formats that are run on the NPU as well.
const NPU_WEIGHTS = ("FP8 E4M3", "MXFP8 E4M3", "MXFP4 E2M1", "MXINT8")

"""
    Network(parameters, array, T, round; shared = true, store = nothing)

The network with the trained `parameters` and everything it computes with, in
arrays of the kind `array` (`Array` or `NPUArray`) with elements of `T`: the
weights (see `folded`), a cache of keys and values for each block, and for each
number of columns in `BUCKETS` the activations of every block and the mask of a
text that is run as a whole. `round` is what the functions of the network apply
to an activation. `length` is the number of tokens the caches hold. On the NPU
all launches run on one `IRON.SharedDesign`, unless `shared` is `false`.

With `store`, one of `WEIGHTS`, the matrices of weights are stored in lower
precision. The biases, the caches and the activations stay as they are, and
the products with those weights run on designs of their own.
"""
mutable struct Network{A}
    # The design that all launches run on, or `nothing` for a design for each
    # kind of launch.
    design::Union{Nothing, IRON.SharedDesign}
    const weights::Any
    const embeddings::@NamedTuple{tok::Matrix{Float32}, pos::Matrix{Float32}}
    const unit::A
    const caches::Vector{Any}
    const buckets::Dict{Int, Any}
    # The mask of a token that is run on its own: zero in the rows of the tokens
    # in the caches.
    const mask::A
    const round::Any
    # What the logits are multiplied with on the host: weights in lower
    # precision are stored times a power of two.
    const unscale::Float32
    length::Int
end

function Network(parameters, array, T, round; shared::Bool = true, store = nothing)
    (; d, heads, hidden, context) = GPT
    hidden == heads * d || error("the caches are laid out for an MLP of $(heads * d) hidden units, not $hidden")
    vocabulary = size(parameters.tok, 2)
    w = folded(parameters)
    stored(x) = array(T.(x))
    new(dims...) = fill!(array{T}(undef, dims...), zero(T))
    unit = stored(Matrix{Float32}(I, d, d))
    # A matrix of weights as `store` holds it, and the power of two it is
    # stored times.
    function held(W)
        store === nothing && return stored(W), 1.0f0
        entry = store(W)
        return (array === Array ? entry.values : entry.npu()), entry.scale
    end
    blocks = map(w.blocks) do b
        (Wq, sq), (Wk, sk), (Wvo, sv), (W1, s1), (W2, s2) = held(b.Wq), held(b.Wk), held(b.Wvo), held(b.W1), held(b.W2)
        (;
            Wq, bq = stored(b.bq .* sq), Wk, Wvo, bo = stored(b.bo), W1, c1 = stored(b.c1 .* s1), W2, c2 = stored(b.c2 .* s2),
            u1 = inv(s1), unit2 = store === nothing ? unit : stored(Matrix{Float32}(I, d, d) ./ s2),
            key_scale = inv(sq * sk), value_scale = inv(sv), plain = store === nothing,
        )
    end
    Wout, sout = held(w.Wout)
    weights = (; blocks, Wout, bout = stored(w.bout .* sout))
    caches = Any[(; keys = new(context, d), values = new(d, heads * context)) for _ in w.blocks]
    buckets = Dict{Int, Any}()
    for N in BUCKETS
        blocks = [
            (;
                z = new(d, N), q = new(heads * d, N), k = new(d, N), v = new(heads * d, N),
                p = new(context, heads * N), x = new(d, N), h = new(hidden, N), t = new(d, N), out = new(d, N),
            ) for _ in w.blocks
        ]
        causal = [key > (column - 1) ÷ heads + 1 ? MASKED : 0.0f0 for key in 1:context, column in 1:(heads * N)]
        buckets[N] = (;
            x = new(d, N), blocks, z = new(d, N), logits = fill!(array{Float32}(undef, vocabulary, N), 0),
            mask = stored(causal),
        )
    end
    mask = stored(fill(MASKED, context, heads * first(BUCKETS)))
    embeddings = (; tok = parameters.tok, pos = parameters.pos)
    net = Network{typeof(unit)}(nothing, weights, embeddings, unit, caches, buckets, mask, round, inv(sout), 0)
    # The design is made from a dry run of the network, and compiled here,
    # for texts of every size.
    if shared && array === NPUArray
        net.design = IRON.SharedDesign(() -> blocks!(net, buckets[first(BUCKETS)], mask, 1, 1))
    end
    return net
end

# The embeddings of `tokens` at the positions from `first` on as the first
# columns of `x`, whose other columns are zero.
function embed!(net::Network, x, tokens, first)
    return on_host(x; read = false) do data
        fill!(data, zero(eltype(data)))
        for (j, token) in enumerate(tokens), i in axes(data, 1)
            data[i, j] = net.embeddings.tok[i, token] + net.embeddings.pos[i, first + j - 1]
        end
    end
end

# The activations of the columns of `bucket.x` through all blocks and to the
# logits. The keys and values of the first `n` columns become the rows of the
# caches from `first` on, and `mask` is what each column may attend to.
function forward!(net::Network, bucket, mask, n, first)
    net.design === nothing && return blocks!(net, bucket, mask, n, first)
    return IRON.shared(() -> blocks!(net, bucket, mask, n, first), net.design)
end

# Under `@fuse` the products of the functions it calls are collected as well:
# those after the attention of a block run in one launch with the first ones of
# the next block, up to where the host reads the keys and the values.
@fuse function blocks!(net::Network, bucket, mask, n, first)
    x = bucket.x
    for (a, cache, w) in zip(bucket.blocks, net.caches, net.weights.blocks)
        project!(a, x, w, net.unit, net.round)
        # The host reads the keys and the values, which ends a launch. A dry
        # run has nothing to read.
        IRON.dry_run() || remember!(cache, a, 1:n, first:(first + n - 1), w)
        (w.plain ? attend! : attend_stored!)(a, x, cache, mask, w, net.unit, net.round)
        x = a.out
    end
    return head!(bucket, x, net.weights, net.unit, net.round)
end

"""
    prefill!(net, tokens) -> logits

Run `tokens`, a whole text of at most `GPT.context` tokens, through the network
and leave its keys and values in the caches. The logits are those after each
token, a column each.
"""
function prefill!(net::Network, tokens::AbstractVector{<:Integer})
    n = length(tokens)
    1 <= n <= GPT.context || error("$n tokens, expected 1 to $(GPT.context)")
    bucket = net.buckets[BUCKETS[findfirst(>=(n), BUCKETS)]]
    embed!(net, bucket.x, tokens, 1)
    logits = forward!(net, bucket, bucket.mask, n, 1)
    on_host(net.mask; read = false) do mask
        mask[1:n, :] .= 0
        mask[(n + 1):end, :] .= MASKED
    end
    net.length = n
    return on_host(l -> l[:, 1:n] .* net.unscale, logits; write = false)
end

"""
    decode!(net, token) -> logits

Run one more token of the text that the caches of `net` hold, and return the
logits after it, a vector.
"""
function decode!(net::Network, token::Integer)
    position = net.length + 1
    position <= GPT.context || error("the text has $(net.length) tokens, the most the network takes")
    bucket = net.buckets[first(BUCKETS)]
    embed!(net, bucket.x, (token,), position)
    on_host(mask -> (mask[position, :] .= 0), net.mask; read = false)
    logits = forward!(net, bucket, net.mask, 1, position)
    net.length = position
    return on_host(l -> l[:, 1] .* net.unscale, logits; write = false)
end

"""
    continued(net, vocabulary, prompt, n) -> String

`prompt` continued by `n` characters, each the one with the highest logit after
the text so far: the prompt is run as a whole, and every further character on
its own. The text is at most `GPT.context` characters.
"""
function continued(net::Network, vocabulary::Vector{Char}, prompt::String, n::Integer)
    tokens = encode(vocabulary, prompt)
    length(tokens) + n <= GPT.context || error(
        "a prompt of $(length(tokens)) characters and $n more are over the $(GPT.context) of a text"
    )
    next = argmax(prefill!(net, tokens)[:, end])
    for _ in 1:n
        push!(tokens, next)
        length(tokens) == GPT.context && break
        next = argmax(decode!(net, next))
    end
    return decode(vocabulary, tokens)
end

# --- the network on the CPU, token by token -----------------------------------------

"""
    CPUDecoder(parameters)

The network in `Float32` on the CPU for a text that grows by a token at a time,
with the keys and values of the tokens so far kept for each block: what the
NPU's `decode!` is timed against. `decode!(cpu, token)` returns the logits
after the next token, which are those of `logits` for the whole text.
"""
mutable struct CPUDecoder
    const parameters::Any
    const keys::Vector{Matrix{Float32}}
    const values::Vector{Matrix{Float32}}
    length::Int
end

CPUDecoder(parameters) = CPUDecoder(
    parameters, [zeros(Float32, GPT.d, GPT.context) for _ in parameters.blocks],
    [zeros(Float32, GPT.d, GPT.context) for _ in parameters.blocks], 0,
)

function decode!(cpu::CPUDecoder, token::Integer)
    p, t = cpu.parameters, cpu.length + 1
    t <= GPT.context || error("the text has $(cpu.length) tokens, the most the network takes")
    scale = inv(sqrt(Float32(GPT.d ÷ GPT.heads)))
    x = p.tok[:, token] .+ p.pos[:, t]
    for (b, keys, values) in zip(p.blocks, cpu.keys, cpu.values)
        h = normalized(x, b.g1, b.b1)
        q = b.Wq * h .+ b.bq
        keys[:, t] = b.Wk * h .+ b.bk
        values[:, t] = b.Wv * h .+ b.bv
        attended = similar(x)
        for head in 1:GPT.heads
            rows = head_rows(head)
            weights = column_softmax((@view(keys[rows, 1:t])' * @view(q[rows])) .* scale)
            attended[rows] = @view(values[rows, 1:t]) * weights
        end
        x = x .+ b.Wo * attended .+ b.bo
        h = normalized(x, b.g2, b.b2)
        x = x .+ b.W2 * gelu.(b.W1 * h .+ b.c1) .+ b.c2
    end
    cpu.length = t
    return p.Wout * normalized(x, p.gf, p.bf) .+ p.bout
end

reset!(cpu::CPUDecoder) = (cpu.length = 0; cpu)

# --- measuring --------------------------------------------------------------------

const PROMPT = "\nKING HENRY.\nWhat"

function compare(name, got, want)
    agree = count(argmax(got[:, t]) == argmax(want[:, t]) for t in axes(want, 2))
    @printf(
        "%-34s largest difference of a logit %.3f, same most likely character for %d of %d tokens\n",
        name, maximum(abs, got .- want), agree, size(want, 2),
    )
    return nothing
end

# The logits of a text of `n` tokens, run as a whole and token by token, on the
# CPU with the NPU's number formats and on the NPU, against the network in
# `Float32`.
function check(parameters, tokens, host::Network, npu)
    reference = logits(parameters, tokens)
    whole = prefill!(host, tokens)
    compare("CPU as the NPU rounds, whole:", whole, reference)
    stepped = hcat(prefill!(host, tokens[1:1])[:, 1], (decode!(host, token) for token in tokens[2:end])...)
    compare("CPU as the NPU rounds, by token:", stepped, reference)
    npu === nothing && return nothing
    compare("NPU, whole, against Float32:", prefill!(npu, tokens), reference)
    compare("NPU, whole, against the CPU's:", prefill!(npu, tokens), whole)
    by_token = hcat(prefill!(npu, tokens[1:1])[:, 1], (decode!(npu, token) for token in tokens[2:end])...)
    compare("NPU, by token, against the CPU's:", by_token, stepped)
    return nothing
end

# Over `windows` texts of `GPT.context` tokens of the held-out text, each run as
# a whole by `net`: how far the logits are from those of the network in
# `Float32`, how often the most likely character is the same, and the loss.
function evaluate(name, net::Network, parameters, held_out; windows = 16)
    context = GPT.context
    stride = (length(held_out) - context - 1) ÷ windows
    worst, same, loss, reference_loss = 0.0f0, 0, 0.0, 0.0
    nll(l, target) = log(sum(exp, l .- maximum(l))) + maximum(l) - l[target]
    for w in 1:windows
        from = 1 + (w - 1) * stride
        tokens, targets = held_out[from:(from + context - 1)], held_out[(from + 1):(from + context)]
        reference = logits(parameters, tokens)
        got = prefill!(net, tokens)
        worst = max(worst, maximum(abs, got .- reference))
        same += count(argmax(got[:, t]) == argmax(reference[:, t]) for t in 1:context)
        loss += sum(nll(got[:, t], targets[t]) for t in 1:context)
        reference_loss += sum(nll(reference[:, t], targets[t]) for t in 1:context)
    end
    total = windows * context
    @printf(
        "%-26s largest difference of a logit %.3f, same most likely character for %d of %d tokens (%.1f %%), loss %.4f nats per character (%.4f in Float32)\n",
        name, worst, same, total, 100 * same / total, loss / total, reference_loss / total,
    )
    return nothing
end

# Texts continued by `n` characters from `prompts` prompts of 32 characters of
# the held-out text: for how many `net` writes the text of the network in
# `Float32`, and how many characters it writes before the first one that
# differs, with the gap between the two highest logits where they do.
function agreement(name, net::Network, parameters, vocabulary, held_out; prompts = 24, n = 96)
    stride = (length(held_out) - 32) ÷ prompts
    same, before, gap = 0, 0, 0.0f0
    for i in 1:prompts
        from = 1 + (i - 1) * stride
        prompt = decode(vocabulary, held_out[from:(from + 31)])
        got = encode(vocabulary, continued(net, vocabulary, prompt, n))
        want = encode(vocabulary, generate(parameters, vocabulary, prompt, n))
        differs = findfirst(k -> got[k] != want[k], eachindex(want))
        same += differs === nothing
        before += something(differs, length(want) + 1) - 33
        differs === nothing && continue
        l = sort(logits(parameters, want[1:(differs - 1)])[:, end]; rev = true)
        gap = max(gap, l[1] - l[2])
    end
    @printf(
        "%-26s the text of the network in Float32 for %d of %d prompts, %d of %d characters before the first that differs; the two highest logits are at most %.3f apart where one does\n",
        name, same, prompts, before, prompts * n, gap,
    )
    return nothing
end

# The time of a text of `n` tokens run as a whole: on the NPU with what its
# launches take of it, and in `Float32` on the CPU.
function time_prefill(parameters, tokens, npu)
    for n in BUCKETS
        text = tokens[1:n]
        cpu = time_ms(() -> logits(parameters, text))
        @printf("  %3d tokens as a whole: CPU %6.2f ms (median %6.2f), %7.0f tokens/s", n, cpu.min, cpu.median, 1.0e3 * n / cpu.min)
        if npu !== nothing
            prefill!(npu, text)
            t = time_ms(() -> prefill!(npu, text); clock = npu_clock)
            IRON.reset_run_counts!()
            calls = 20
            total = @elapsed for _ in 1:calls
                prefill!(npu, text)
            end
            counts = IRON.run_counts()
            @printf(
                "   NPU %6.2f ms (median %6.2f) at %4d MHz, %7.0f tokens/s: %d launches, %d on another design than the one before, %.2f ms in launches, %.2f ms on the host",
                t.min, t.median, t.clock, 1.0e3 * n / t.min, counts.runs ÷ calls, counts.switches ÷ calls,
                1.0e3 * counts.seconds / calls, 1.0e3 * (total - counts.seconds) / calls,
            )
        end
        println()
    end
    return nothing
end

# The time of a token run on its own, for the tokens from `from` to `to` of a
# text whose first `from - 1` are run as a whole.
function time_decode(parameters, tokens, npu, from, to)
    count = to - from + 1
    cpu = CPUDecoder(parameters)
    function cpu_run()
        reset!(cpu)
        foreach(token -> decode!(cpu, token), @view tokens[1:(from - 1)])
        return @elapsed foreach(token -> decode!(cpu, token), @view tokens[from:to])
    end
    cpu_run()
    cpu_time = minimum(cpu_run() for _ in 1:5)
    @printf("  tokens %3d to %3d, one at a time: CPU %6.3f ms a token, %6.0f tokens/s", from, to, 1.0e3 * cpu_time / count, count / cpu_time)
    if npu !== nothing
        function npu_run()
            prefill!(npu, tokens[1:(from - 1)])
            IRON.reset_run_counts!()
            return @elapsed foreach(token -> decode!(npu, token), @view tokens[from:to])
        end
        npu_run()
        times = [(npu_run(), IRON.run_counts(), npu_clock()) for _ in 1:5]
        total, counts, clock = times[argmin(first.(times))]
        @printf(
            "   NPU %6.3f ms a token at %4d MHz, %6.0f tokens/s: %d launches a token, %d on another design than the one before, %.3f ms in launches, %.3f ms on the host; %d designs open",
            1.0e3 * total / count, clock, count / total, counts.runs ÷ count, counts.switches ÷ count,
            1.0e3 * counts.seconds / count, 1.0e3 * (total - counts.seconds) / count, counts.designs,
        )
    end
    println()
    return nothing
end

include("transformer_batched.jl")

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(min(6, Threads.nthreads()))
    data = load_text()
    (; parameters, vocabulary) = trained_gpt(; data)
    @printf(
        "%d characters of text, %d distinct; held-out loss %.3f nats per character (%.3f for even guesses)\n",
        length(data.train) + length(data.held_out), length(vocabulary),
        loss(parameters, data.held_out; every = 16), log(length(vocabulary)),
    )
    on_npu = get(ENV, "IRON_RUN", "0") == "1"
    host = Network(parameters, Array, Float32, rounded)
    npu = on_npu ? Network(parameters, NPUArray, BFloat16, BFloat16) : nothing
    separate = on_npu ? Network(parameters, NPUArray, BFloat16, BFloat16; shared = false) : nothing
    text = data.held_out[1:GPT.context]
    by_token = let cpu = CPUDecoder(parameters)
        reduce(hcat, [decode!(cpu, token) for token in text])
    end
    compare("CPU, by token, against whole:", by_token, logits(parameters, text))
    for n in (16, 128)
        println(n, " tokens of the held-out text:")
        check(parameters, text[1:n], host, npu)
    end
    println("16 texts of 128 tokens of the held-out text:")
    evaluate("CPU as the NPU rounds:", host, parameters, data.held_out)
    on_npu && evaluate("NPU:", npu, parameters, data.held_out)
    println("Texts continued by 96 characters, each the most likely one:")
    agreement("CPU as the NPU rounds:", host, parameters, vocabulary, data.held_out)
    on_npu && agreement("NPU:", npu, parameters, vocabulary, data.held_out)
    println(on_npu ? "Time, with all launches on one design:" : "Time:")
    time_prefill(parameters, text, npu)
    for (from, to) in ((2, 16), (17, 64), (65, 128))
        time_decode(parameters, text, npu, from, to)
    end
    if on_npu
        println("Time, with a design for each kind of launch:")
        time_prefill(parameters, text, separate)
        time_decode(parameters, text, separate, 17, 64)
    end
    println("Float32 on the CPU:   ", repr(generate(parameters, vocabulary, PROMPT, 96)))
    println("CPU as the NPU rounds: ", repr(continued(host, vocabulary, PROMPT, 96)))
    on_npu && println("NPU:                   ", repr(continued(npu, vocabulary, PROMPT, 96)))
    networks = [("small", GPT, parameters), ("wide", WIDE, trained_gpt(; model = WIDE, data).parameters)]
    # One design for the launches of both networks.
    more(design, (_, model, p)) = batch_design(p, model, design)
    design = on_npu ? foldl(more, networks; init = nothing) : nothing
    for (name, model, p) in networks
        @printf(
            "Many texts at once, the attention on the host; the %s network (width %d, %d blocks, %d heads, texts of %d tokens), held-out loss %.3f nats per character:\n",
            name, model.d, model.layers, model.heads, model.context, loss(p, data.held_out; every = 64, model),
        )
        check_batch(p, model, data.held_out; design)
        foreach(texts -> time_batch(p, model, data.held_out, texts; design), (1, 8, 32, 64, 128))
        foreach(texts -> time_batch(p, model, data.held_out, texts; design, whole = 64), (1, 8, 32))
    end
    println("With weights in lower precision and activations in BFloat16, the same 16 texts:")
    for (name, store) in WEIGHTS
        evaluate("CPU, $name:", Network(parameters, Array, Float32, rounded; store), parameters, data.held_out)
        (on_npu && name in NPU_WEIGHTS) || continue
        stored = Network(parameters, NPUArray, BFloat16, BFloat16; store)
        evaluate("NPU, $name:", stored, parameters, data.held_out)
        time_decode(parameters, text, stored, 17, 64)
        # The designs of this format are not used again.
        IRON.empty_plans!()
    end
end
