# Training of a small character-level GPT on the CPU: a decoder-only
# transformer with layer normalization before each sublayer, learned position
# embeddings and an output layer of its own. `trained_gpt()` returns the
# parameters as plain `Float32` arrays, trained on first use and kept in the
# cache directory after that.
#
# The parameters are a `NamedTuple`:
#
#     (; tok, pos, blocks = (block, ...), gf, bf, Wout, bout)
#     block = (; g1, b1, Wq, bq, Wk, bk, Wv, bv, Wo, bo, g2, b2, W1, c1, W2, c2)
#
# `tok` (d x vocabulary) and `pos` (d x context) hold an embedding per column.
# `g` and `b` are the gain and the bias of a layer normalization, vectors of
# length d. `Wq`, `Wk`, `Wv` and `Wo` are d x d with biases of length d, `W1`
# is 4d x d with `c1` of length 4d, `W2` is d x 4d with `c2` of length d,
# `Wout` is vocabulary x d with `bout` of length vocabulary.
#
# The tokens of a sequence are the columns of a matrix: the activations of `T`
# tokens are d x T. `logits` is the forward pass for one sequence, written
# with matrices only. The training runs the same computation on batches,
# d x T x B arrays, in `batched_logits`, and takes its gradient with Flux.
#
# Training is deterministic for a given number of Julia and BLAS threads.
#
# Needs `transformer_data.jl` included first.

using Flux: Flux
using NNlib: NNlib
using Random: Random, Xoshiro
using Serialization: serialize, deserialize
using Statistics: mean
using Printf: @printf

# The size of the network: the width `d` of the embeddings, the number of
# attention heads and of blocks, the largest number of tokens in a sequence
# and the width of the hidden layer of each block's MLP. The size of the
# vocabulary comes from the data.
const GPT = (d = 128, heads = 4, layers = 2, context = 128, hidden = 512)

# A wider network, large enough for the NPU to compute a batch of its texts
# faster than the CPU does.
const WIDE = (d = 512, heads = 8, layers = 4, context = 256, hidden = 2048)

# The rows that are normalized together: a layer normalization is over each
# `NORM_ROWS` rows of a column, which are all rows of the small network and a
# quarter of those of the wide one. That many rows are a tile of a core, which
# is what a core can normalize.
const NORM_ROWS = 128

# The constant added to the variance in a layer normalization.
const LAYERNORM_EPS = 1.0f-5

# The activation of the MLPs: the approximation `x * sigmoid(1.702 x)` of the
# Gaussian error linear unit.
gelu(x) = x * inv(1 + exp(-1.702f0 * x))

# Each `NORM_ROWS` rows of a column of `x` shifted and scaled to mean 0 and
# variance 1, the variance being the mean of the squared deviations, then the
# column scaled by the gain `g` and shifted by the bias `b`. The same for each
# column along the first dimension of a d x T x B array.
function normalized(x, g, b)
    parts = reshape(x, NORM_ROWS, :)
    m = mean(parts; dims = 1)
    variance = mean(abs2.(parts .- m); dims = 1)
    return reshape((parts .- m) .* inv.(sqrt.(variance .+ LAYERNORM_EPS)), size(x)) .* g .+ b
end

# Each column of `x` as probabilities: its exponentials divided by their sum.
# An entry of `-Inf` gets the probability 0.
function column_softmax(x)
    e = exp.(x .- maximum(x; dims = 1))
    return e ./ sum(e; dims = 1)
end

# `scores` with `-Inf` wherever the row, the index of a key, is greater than
# the column, the index of a query: a token does not attend to later ones.
causal(scores) = [k > q ? -Inf32 : scores[k, q] for k in axes(scores, 1), q in axes(scores, 2)]

# Causal self-attention with `heads` heads on the queries `q`, keys `k` and
# values `v`, each d x T. Head `h` works on the rows `(h - 1) * dh + 1:h * dh`
# of the three, with `dh = d ÷ heads`. Its scores `k_h' * q_h` are T x T with a
# column per query and a row per key. They are scaled by `1 / sqrt(dh)` and
# masked, and their softmax over each column weights the values. The result
# stacks the outputs of the heads in their order and is d x T.
function attention(q, k, v, heads)
    dh = size(q, 1) ÷ heads
    scale = inv(sqrt(Float32(dh)))
    outputs = map(1:heads) do h
        rows = ((h - 1) * dh + 1):(h * dh)
        qh, kh, vh = q[rows, :], k[rows, :], v[rows, :]
        scores = (kh' * qh) .* scale
        vh * column_softmax(causal(scores))
    end
    return reduce(vcat, outputs)
end

# One block on the d x T activations `x` with the parameters `b`: attention
# and an MLP, each on the layer-normalized activations and added to them.
function block(x, b, heads)
    h = normalized(x, b.g1, b.b1)
    q, k, v = b.Wq * h .+ b.bq, b.Wk * h .+ b.bk, b.Wv * h .+ b.bv
    x = x .+ b.Wo * attention(q, k, v, heads) .+ b.bo
    h = normalized(x, b.g2, b.b2)
    return x .+ b.W2 * gelu.(b.W1 * h .+ b.c1) .+ b.c2
end

# The d x T activations that enter the first block: for each token its
# embedding plus the embedding of its position.
embed(p, tokens) = p.tok[:, tokens] .+ p.pos[:, 1:length(tokens)]

"""
    logits(p, tokens::AbstractVector{<:Integer}; model = GPT)

The logits of the network of the size `model` with the parameters `p` for one
sequence of at most `model.context` tokens: a vocabulary x T matrix of `Float32`
whose column `t` scores each token as the successor of `tokens[1:t]`.
"""
function logits(p, tokens::AbstractVector{<:Integer}; model = GPT)
    T = length(tokens)
    1 <= T <= model.context || error("$T tokens, expected 1 to $(model.context)")
    x = embed(p, tokens)
    for b in p.blocks
        x = block(x, b, model.heads)
    end
    return p.Wout * normalized(x, p.gf, p.bf) .+ p.bout
end

# The mean over the columns of `logits` of the cross-entropy, in nats, of the
# softmax of a column and the token of `targets` it belongs to.
function cross_entropy(logits::AbstractMatrix, targets::AbstractVector{<:Integer})
    size(logits, 2) == length(targets) || error(
        "$(size(logits, 2)) columns of logits for $(length(targets)) targets"
    )
    probabilities = column_softmax(logits)
    return -mean(log(probabilities[targets[t], t]) for t in eachindex(targets))
end

# `W * x .+ b` for each column along the first dimension of an array `x`.
function affine(W, b, x)
    y = W * reshape(x, size(x, 1), :)
    return reshape(y, size(W, 1), size(x)[2:end]...) .+ b
end

# A d x T x B array as dh x T x (heads * B), a matrix per head and sequence,
# and back.
function split_heads(x, heads)
    d, T, B = size(x)
    return reshape(permutedims(reshape(x, d ÷ heads, heads, T, B), (1, 3, 2, 4)), d ÷ heads, T, :)
end
function join_heads(x, heads)
    dh, T, n = size(x)
    return reshape(permutedims(reshape(x, dh, T, heads, n ÷ heads), (1, 3, 2, 4)), dh * heads, T, :)
end

# `attention` for d x T x B arrays; `mask` is T x T with `-Inf` below the
# diagonal and 0 elsewhere.
function batched_attention(q, k, v, heads, mask)
    q, k, v = split_heads(q, heads), split_heads(k, heads), split_heads(v, heads)
    scale = inv(sqrt(Float32(size(q, 1))))
    scores = NNlib.batched_mul(NNlib.batched_transpose(k), q) .* scale .+ mask
    return join_heads(NNlib.batched_mul(v, NNlib.softmax(scores; dims = 1)), heads)
end

# `block` for d x T x B arrays.
function batched_block(x, b, heads, mask)
    h = normalized(x, b.g1, b.b1)
    q, k, v = affine(b.Wq, b.bq, h), affine(b.Wk, b.bk, h), affine(b.Wv, b.bv, h)
    x = x .+ affine(b.Wo, b.bo, batched_attention(q, k, v, heads, mask))
    h = normalized(x, b.g2, b.b2)
    return x .+ affine(b.W2, b.c2, gelu.(affine(b.W1, b.c1, h)))
end

# `logits` for the sequences in the columns of the T x B matrix `tokens`: a
# vocabulary x T x B array.
function batched_logits(p, tokens::AbstractMatrix{<:Integer}, heads)
    T = size(tokens, 1)
    1 <= T <= size(p.pos, 2) || error("$T tokens, expected 1 to $(size(p.pos, 2))")
    mask = [k > q ? -Inf32 : 0.0f0 for k in 1:T, q in 1:T]
    x = p.tok[:, tokens] .+ p.pos[:, 1:T]
    for b in p.blocks
        x = batched_block(x, b, heads, mask)
    end
    return affine(p.Wout, p.bout, normalized(x, p.gf, p.bf))
end

# The mean cross-entropy, in nats per token, of `batched_logits` and the
# T x B tokens `targets`.
function batched_loss(p, tokens, targets, vocabulary, heads)
    return Flux.logitcrossentropy(batched_logits(p, tokens, heads), Flux.onehotbatch(targets, 1:vocabulary))
end

"""
    loss(p, tokens; batch = 64, every = 1, model = GPT)

The mean cross-entropy, in nats per character, of the network of the size
`model` with the parameters `p` on `tokens`: the tokens are cut into consecutive
windows of `model.context` tokens, and in each window every token is predicted from the
ones before it in the window, the first token of the window after it included
as the last target. Tokens that do not fill a window are left out. With
`every = n` only every `n`th window counts. The windows are evaluated `batch`
at a time.
"""
function loss(p, tokens::AbstractVector{<:Integer}; batch = 64, every = 1, model = GPT)
    T, vocabulary = model.context, size(p.tok, 2)
    length(tokens) > T || error("$(length(tokens)) tokens, expected at least $(T + 1)")
    offsets = 0:(every * T):(length(tokens) - T - 1)
    total = 0.0
    for i in 1:batch:length(offsets)
        part = offsets[i:min(i + batch - 1, end)]
        x = [tokens[s + t] for t in 1:T, s in part]
        y = [tokens[s + t + 1] for t in 1:T, s in part]
        total += length(part) * batched_loss(p, x, y, vocabulary, model.heads)
    end
    return total / length(offsets)
end

# Parameters to start the training from: weights and embeddings normally
# distributed with the standard deviation 0.02, gains 1, biases 0.
function initial_parameters(rng, vocabulary, model)
    (; d, layers, context, hidden) = model
    weight(dims...) = 0.02f0 .* randn(rng, Float32, dims...)
    gain() = ones(Float32, d)
    bias(n = d) = zeros(Float32, n)
    blocks = map(1:layers) do _
        (;
            g1 = gain(), b1 = bias(),
            Wq = weight(d, d), bq = bias(), Wk = weight(d, d), bk = bias(),
            Wv = weight(d, d), bv = bias(), Wo = weight(d, d), bo = bias(),
            g2 = gain(), b2 = bias(),
            W1 = weight(hidden, d), c1 = bias(hidden), W2 = weight(d, hidden), c2 = bias(),
        )
    end
    return (;
        tok = weight(d, vocabulary), pos = weight(d, context), blocks = Tuple(blocks),
        gf = gain(), bf = bias(), Wout = weight(vocabulary, d), bout = bias(vocabulary),
    )
end

# The learning rate of step `step` of `steps`: it rises linearly to `peak`
# over the first 100 steps and falls along a cosine to a tenth of it after
# that.
function learning_rate(step, steps; peak = 3.0f-3, warmup = 100)
    step <= warmup && return peak * step / warmup
    progress = (step - warmup) / max(steps - warmup, 1)
    return peak * (0.1f0 + 0.9f0 * (1 + cospi(Float32(progress))) / 2)
end

"""
    train(data; steps, model = GPT, batch = 32, peak = 3.0f-3, seed = 1, report = 250)

Train the network of the size `model` on `data`, as `load_text` returns it, and
return its parameters: `steps` steps of Adam with a learning rate of at most
`peak`, each on `batch` windows of `model.context` tokens drawn at random from the training text, with the cross-entropy of
every token's successor. `seed` determines the initial parameters and the
windows. The training loss, averaged over the steps since the last report, and
the loss on every 16th window of the held-out text are printed every `report`
steps.
"""
function train(data; steps, model = GPT, batch = 32, peak = 3.0f-3, seed = 1, report = 250)
    rng = Xoshiro(seed)
    T, vocabulary = model.context, length(data.vocabulary)
    params = initial_parameters(rng, vocabulary, model)
    state = Flux.setup(Flux.Adam(learning_rate(1, steps; peak)), params)
    starts = 0:(length(data.train) - T - 1)
    running, start = 0.0, time()
    for step in 1:steps
        offsets = rand(rng, starts, batch)
        x = [data.train[s + t] for t in 1:T, s in offsets]
        y = [data.train[s + t + 1] for t in 1:T, s in offsets]
        Flux.adjust!(state, learning_rate(step, steps; peak))
        value, gradient = Flux.withgradient(p -> batched_loss(p, x, y, vocabulary, model.heads), params)
        isfinite(value) || error("the training loss is $value at step $step")
        state, params = Flux.update!(state, params, gradient[1])
        running += value
        if step % report == 0 || step == steps
            count = step % report == 0 ? report : step % report
            @printf(
                "step %5d/%d   training loss %.3f   held-out loss %.3f   %5.1f s\n",
                step, steps, running / count, loss(params, data.held_out; every = 16, model), time() - start,
            )
            running = 0.0
        end
    end
    return params
end

# An error unless `p` has the layout of the parameters of the network for a
# vocabulary of `vocabulary` tokens: the names in their order and `Float32`
# arrays of the sizes that `model` gives.
function check_parameters(p, vocabulary, model)
    (; d, layers, context, hidden) = model
    function check(tuple, what, sizes)
        tuple isa NamedTuple && keys(tuple) == keys(sizes) || error(
            "$what: expected a NamedTuple with the names $(keys(sizes))"
        )
        for (name, size_) in pairs(sizes)
            array = tuple[name]
            size_ === nothing && continue
            array isa Array{Float32} && size(array) == size_ || error(
                "$what: `$name` is a $(summary(array)), expected a Float32 array of size $size_"
            )
        end
        return
    end
    check(
        p, "the parameters", (;
            tok = (d, vocabulary), pos = (d, context), blocks = nothing,
            gf = (d,), bf = (d,), Wout = (vocabulary, d), bout = (vocabulary,),
        ),
    )
    p.blocks isa Tuple && length(p.blocks) == layers || error(
        "the parameters: `blocks` is not a tuple of $layers blocks"
    )
    for (i, b) in enumerate(p.blocks)
        check(
            b, "block $i", (;
                g1 = (d,), b1 = (d,),
                Wq = (d, d), bq = (d,), Wk = (d, d), bk = (d,),
                Wv = (d, d), bv = (d,), Wo = (d, d), bo = (d,),
                g2 = (d,), b2 = (d,),
                W1 = (hidden, d), c1 = (hidden,), W2 = (d, hidden), c2 = (d,),
            ),
        )
    end
    return p
end

# How each size is trained: the small network to a held-out loss of about 1.6
# nats per character in five minutes, and the wide one, of which a step takes
# far longer, for about 20 minutes, which is enough for its speed and its
# agreement with the CPU to be measured on a network that has learned the text.
const TRAINING = Dict(
    GPT => (; steps = 1500, batch = 32, peak = 3.0f-3, file = "transformer_parameters.jls"),
    WIDE => (; steps = 400, batch = 12, peak = 1.0f-3, file = "transformer_wide_parameters.jls"),
)

"""
    trained_gpt(; model = GPT, dir = transformer_cache(), data = load_text(; dir))

The network of the size `model` (`GPT` or `WIDE`) trained on `data` as
`(; parameters, vocabulary)`: the parameters in the layout that the head of
this file describes and the characters of the tokens. The parameters are read
from a file in `dir` if it is there; otherwise the network is trained and the
file written.
"""
function trained_gpt(; model = GPT, dir = transformer_cache(), data = load_text(; dir))
    vocabulary = data.vocabulary
    (; steps, batch, peak, file) = TRAINING[model]
    path = joinpath(dir, file)
    if isfile(path)
        params = deserialize(path)
        try
            check_parameters(params, length(vocabulary), model)
        catch err
            err isa ErrorException || rethrow()
            error("$path does not hold the parameters: $(err.msg); delete the file to train again")
        end
        return (; parameters = params, vocabulary)
    end
    println("training the transformer of width ", model.d, " for ", steps, " steps")
    params = check_parameters(
        train(data; steps, model, batch, peak, report = max(steps ÷ 6, 1)), length(vocabulary), model,
    )
    partial = path * ".part"
    serialize(partial, params)
    mv(partial, path; force = true)
    return (; parameters = params, vocabulary)
end

"""
    generate(p, vocabulary, prompt::String, n; model = GPT)

`prompt` continued by `n` characters, each the one that the network with the
parameters `p` gives the highest logit after the last `model.context`
characters of the text so far.
"""
function generate(p, vocabulary::Vector{Char}, prompt::String, n::Integer; model = GPT)
    tokens = encode(vocabulary, prompt)
    isempty(tokens) && error("the prompt is empty")
    for _ in 1:n
        window = @view tokens[max(end - model.context + 1, 1):end]
        push!(tokens, argmax(@view logits(p, window; model)[:, end]))
    end
    return decode(vocabulary, tokens)
end
