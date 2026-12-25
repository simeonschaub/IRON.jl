# Many texts at once, for `transformer.jl`: the tokens of all texts are the
# columns of the activations, so that a launch has a product of real size for
# every matrix of weights, and the cores normalize and apply the MLPs for all
# of them.
#
# The attention is computed on the host. Every text has keys and values of its
# own, and a matrix product has one left operand for all columns of the right
# one: the scores of `B` texts would be `B` products of a few columns each, or
# one in which every query meets the keys of every text. The weights are over
# nine tenths of the arithmetic of a token (`12 d^2` multiplications a block
# against `2 d` for each key), and they are what the cores compute here.
#
# The same functions run on `Float32` arrays on the CPU with every activation
# rounded as the NPU stores it. `CPUBatch` is the network in `Float32` as the
# CPU would compute it, without the products that only move an array to the
# cores; it is what the NPU is timed against and its logits are checked with.

# --- the attention, on the host ---------------------------------------------------

"""
    host_attention!(att, qkv, keys, values, model, texts, n, first, round)

Causal attention for `n` new tokens of each of `texts` texts, at the positions
from `first` on. Column `(b - 1) * n + j` of `qkv` has the query, the key and
the value of token `j` of text `b`, one below the other. The keys and values go
to `keys[:, position, b]` and `values[:, position, b]`, and the column of `att`
gets, for each head, the values of the text up to the token weighted with the
softmax of their scores, stored through `round`.
"""
function host_attention!(att, qkv, keys, values, model, texts, n, first, round)
    d, heads = model.d, model.heads
    dh = d ÷ heads
    Threads.@threads for b in 1:texts
        scores, query, mixed = zeros(Float32, model.context), zeros(Float32, d), zeros(Float32, dh)
        @inbounds for j in 1:n
            column, position = (b - 1) * n + j, first + j - 1
            for i in 1:d
                keys[i, position, b] = qkv[d + i, column]
                values[i, position, b] = qkv[2d + i, column]
            end
        end
        @inbounds for j in 1:n
            column, position = (b - 1) * n + j, first + j - 1
            for i in 1:d
                query[i] = qkv[i, column]
            end
            for h in 1:heads
                rows = (h - 1) * dh
                top = -Inf32
                for t in 1:position
                    score = 0.0f0
                    @simd for i in 1:dh
                        score += keys[rows + i, t, b] * query[rows + i]
                    end
                    scores[t] = score
                    top = max(top, score)
                end
                total = 0.0f0
                for t in 1:position
                    scores[t] = exp(scores[t] - top)
                    total += scores[t]
                end
                fill!(mixed, 0.0f0)
                for t in 1:position
                    weight = scores[t] / total
                    @simd for i in 1:dh
                        mixed[i] += weight * values[rows + i, t, b]
                    end
                end
                for i in 1:dh
                    att[rows + i, column] = round(mixed[i])
                end
            end
        end
    end
    return nothing
end

# --- the network on the NPU -------------------------------------------------------

"""
    batch_weights(p, model) -> (; blocks, Wout, bout)

The parameters `p` as the weights of the products of a `Batch`, in `Float32`,
with the gains and biases of the layer normalizations in them as in `folded`.
`Wqkv` (`3d x d`) has the weights of the queries, with the scale of the
scores, of the keys and of the values one below the other: one product and
one array for the three. The bias of the keys is left out.
"""
function batch_weights(p, model)
    scale = inv(sqrt(Float32(model.d ÷ model.heads)))
    blocks = map(p.blocks) do b
        (;
            Wqkv = vcat(b.Wq .* b.g1' .* scale, b.Wk .* b.g1', b.Wv .* b.g1'),
            bqkv = vcat((b.Wq * b.b1 .+ b.bq) .* scale, zero(b.bk), b.Wv * b.b1 .+ b.bv),
            b.Wo, b.bo, W1 = b.W1 .* b.g2', c1 = b.W1 * b.b2 .+ b.c1, b.W2, b.c2,
        )
    end
    return (; blocks, Wout = p.Wout .* p.gf', bout = p.Wout * p.bf .+ p.bout)
end

# The functions of a block, for the activations `x` of all tokens. `units.d` and
# `units.norm` are identity matrices of `d` and of `NORM_ROWS` rows. A layer
# normalization is over each `NORM_ROWS` rows of a column: the activations as a
# matrix of that many rows have a column for each such part. As in `attend!` of
# `transformer.jl`, a launch reads arrays through a `reshape` that it has
# stored, which arrays of whole tiles allow: the cores use them where they are.

# The normalized activations, and their queries, keys and values.
@fuse function batch_project!(a, x, w, units, T)
    a.z .= T.(layernorm(units.norm * reshape(x, NORM_ROWS, :)))
    a.qkv .= T.(w.Wqkv * reshape(a.z, size(x, 1), :) .+ w.bqkv)
    return nothing
end

# The block's result `a.out` from what the tokens attend to, `a.att`.
@fuse function batch_mix!(a, x, w, units, T)
    a.x .= T.(units.d * x .+ w.Wo * a.att .+ w.bo)
    a.z .= T.(layernorm(units.norm * reshape(a.x, NORM_ROWS, :)))
    a.h .= T.(gelu.(w.W1 * reshape(a.z, size(x, 1), :) .+ w.c1))
    a.out .= T.(units.d * a.x .+ w.W2 * a.h .+ w.c2)
    return nothing
end

@fuse function batch_head!(a, x, w, units, T)
    a.z .= T.(layernorm(units.norm * reshape(x, NORM_ROWS, :)))
    a.logits .= w.Wout * reshape(a.z, size(x, 1), :) .+ w.bout
    return a.logits
end

"""
    Batch(parameters, model, array, T, round; texts, design = nothing)

The network of the size `model` for `texts` texts at once, in arrays of the
kind `array` (`Array` or `NPUArray`) with elements of `T`; `round` is what its
functions apply to an activation. On the NPU all launches run on `design`, an
`IRON.SharedDesign` that several networks can use (see `batch_design`), or
with `nothing` each kind of launch on a design of its own. The keys and values of the texts are on the
host, `d x context x texts` for each block. `length` is the number of tokens of each text, and
`attending` the seconds spent in `host_attention!`.
"""
mutable struct Batch{A}
    const model::Any
    const design::Union{Nothing, IRON.SharedDesign}
    const weights::Any
    const embeddings::@NamedTuple{tok::Matrix{Float32}, pos::Matrix{Float32}}
    const units::@NamedTuple{d::A, norm::A}
    const keys::Vector{Array{Float32, 3}}
    const values::Vector{Array{Float32, 3}}
    # The activations for each number of columns that was run.
    const activations::Dict{Int, Any}
    const array::Any
    const T::Any
    const round::Any
    const texts::Int
    length::Int
    attending::Float64
end

function Batch(parameters, model, array, T, round; texts::Integer, design = nothing)
    (; d, context, hidden) = model
    d % NORM_ROWS == 0 || error("the width $d has to be a multiple of the $NORM_ROWS rows that are normalized together")
    stored(x) = array(T.(x))
    w = batch_weights(parameters, model)
    weights = (; blocks = map(b -> map(stored, b), w.blocks), Wout = stored(w.Wout), bout = stored(w.bout))
    units = (; d = stored(Matrix{Float32}(I, d, d)), norm = stored(Matrix{Float32}(I, NORM_ROWS, NORM_ROWS)))
    caches() = [zeros(Float32, d, context, texts) for _ in w.blocks]
    net = Batch{typeof(units.d)}(
        model, design, weights, (; tok = parameters.tok, pos = parameters.pos), units,
        caches(), caches(), Dict{Int, Any}(),
        array, T, round, texts, 0, 0.0,
    )
    return net
end

"""
    batch_design(parameters, model, base = nothing) -> IRON.SharedDesign

A design for the launches of the networks of the size `model`, whatever the
number of their texts and tokens: made from a dry run of a network of one
text. With `base`, the design also has the kinds of that one.
"""
function batch_design(parameters, model, base = nothing)
    net = Batch(parameters, model, NPUArray, BFloat16, BFloat16; texts = 1)
    dry() = batch_blocks!(net, activations!(net, 1), 1, 1)
    return base === nothing ? IRON.SharedDesign(dry) : IRON.SharedDesign(dry, base)
end

# The arrays for `n` tokens of each text: a column for each, and at least the
# 16 columns that a product on a shape-generic design has.
function activations!(net::Batch, n)
    (; d, hidden) = net.model
    N = max(16, net.texts * n)
    return get!(net.activations, N) do
        new(dims...) = fill!(net.array{net.T}(undef, dims...), zero(net.T))
        parts = N * (d ÷ NORM_ROWS)
        blocks = [
            (;
                z = new(NORM_ROWS, parts), qkv = new(3d, N), att = new(d, N), x = new(d, N),
                h = new(hidden, N), out = new(d, N),
            ) for _ in net.weights.blocks
        ]
        vocabulary = size(net.embeddings.tok, 2)
        (; x = new(d, N), blocks, z = new(NORM_ROWS, parts), logits = fill!(net.array{Float32}(undef, vocabulary, N), 0))
    end
end

# The activations of the columns of `a.x`, `n` tokens of each text from the
# position `first` on, through all blocks and to the logits. The host needs
# the queries of a block for its attention, so a launch is what follows the
# attention of a block up to the queries of the next, or to the logits.
function batch_blocks!(net::Batch, a, n, first)
    blocks, weights = a.blocks, net.weights.blocks
    x = a.x
    batch_project!(blocks[1], x, weights[1], net.units, net.round)
    for (i, (s, w, keys, values)) in enumerate(zip(blocks, weights, net.keys, net.values))
        # A dry run has no queries to read.
        IRON.dry_run() || on_host(s.qkv; write = false) do qkv
            on_host(s.att; read = false) do att
                start = time()
                host_attention!(att, qkv, keys, values, net.model, net.texts, n, first, net.round)
                net.attending += time() - start
            end
        end
        if i < length(blocks)
            batch_mix_project!(s, x, w, blocks[i + 1], weights[i + 1], net.units, net.round)
        else
            return batch_mix_head!(s, x, w, a, net.weights, net.units, net.round)
        end
        x = s.out
    end
    return
end

@fuse function batch_mix_project!(s, x, w, next, w_next, units, T)
    batch_mix!(s, x, w, units, T)
    return batch_project!(next, s.out, w_next, units, T)
end

@fuse function batch_mix_head!(s, x, w, a, weights, units, T)
    batch_mix!(s, x, w, units, T)
    return batch_head!(a, s.out, weights, units, T)
end

function batch_forward!(net::Batch, tokens::AbstractMatrix{<:Integer}, first)
    n, texts = size(tokens)
    texts == net.texts || error("$texts texts, expected $(net.texts)")
    first + n - 1 <= net.model.context || error(
        "$(first + n - 1) tokens are more than the $(net.model.context) of a text"
    )
    a = activations!(net, n)
    on_host(a.x; read = false) do x
        fill!(x, zero(eltype(x)))
        for b in 1:texts, j in 1:n, i in axes(x, 1)
            x[i, (b - 1) * n + j] = net.embeddings.tok[i, tokens[j, b]] + net.embeddings.pos[i, first + j - 1]
        end
    end
    logits = if net.design === nothing
        batch_blocks!(net, a, n, first)
    else
        IRON.shared(() -> batch_blocks!(net, a, n, first), net.design)
    end
    net.length = first + n - 1
    vocabulary = size(logits, 1)
    return on_host(l -> reshape(l[:, 1:(n * texts)], vocabulary, n, texts), logits; write = false)
end

"""
    prefill!(net::Batch, tokens::AbstractMatrix) -> logits

Run the texts in the columns of `tokens`, `n` tokens each, as a whole. The
logits are `vocabulary x n x texts`.
"""
prefill!(net::Batch, tokens::AbstractMatrix{<:Integer}) = batch_forward!(net, tokens, 1)

"""
    decode!(net::Batch, tokens::AbstractVector) -> logits

Run one more token of each text, and return the logits after them, a column
for each text.
"""
function decode!(net::Batch, tokens::AbstractVector{<:Integer})
    logits = batch_forward!(net, reshape(tokens, 1, :), net.length + 1)
    return reshape(logits, size(logits, 1), :)
end

# --- the network on the CPU -------------------------------------------------------

"""
    CPUBatch(parameters, model; texts)

The network in `Float32` on the CPU for `texts` texts at once, with the same
`prefill!` and `decode!` as a `Batch` and the same attention: its matrix
products are BLAS's, of all tokens at once, and the GELU and the attention run
on all of Julia's threads.
"""
mutable struct CPUBatch
    const model::Any
    const parameters::Any
    # The weights and biases of the queries, keys and values of each block, one
    # below the other.
    const qkv::Vector{@NamedTuple{W::Matrix{Float32}, b::Vector{Float32}}}
    const keys::Vector{Array{Float32, 3}}
    const values::Vector{Array{Float32, 3}}
    const texts::Int
    length::Int
    attending::Float64
end

function CPUBatch(parameters, model; texts::Integer)
    scale = inv(sqrt(Float32(model.d ÷ model.heads)))
    qkv = [(; W = vcat(b.Wq .* scale, b.Wk, b.Wv), b = vcat(b.bq .* scale, b.bk, b.bv)) for b in parameters.blocks]
    caches() = [zeros(Float32, model.d, model.context, texts) for _ in parameters.blocks]
    return CPUBatch(model, parameters, qkv, caches(), caches(), texts, 0, 0.0)
end

# `gelu` of every element of `h`, in place, on all threads: a broadcast would be
# most of the time of a step on one.
function gelu!(h)
    parts = Iterators.partition(eachindex(h), cld(length(h), Threads.nthreads()))
    Threads.@threads for part in collect(parts)
        @inbounds for i in part
            h[i] = gelu(h[i])
        end
    end
    return h
end

function batch_forward!(cpu::CPUBatch, tokens::AbstractMatrix{<:Integer}, first)
    n, texts = size(tokens)
    texts == cpu.texts || error("$texts texts, expected $(cpu.texts)")
    p, d = cpu.parameters, cpu.model.d
    x = p.tok[:, vec(tokens)] .+ repeat(p.pos[:, first:(first + n - 1)], 1, texts)
    att = similar(x)
    for (b, w, keys, values) in zip(p.blocks, cpu.qkv, cpu.keys, cpu.values)
        qkv = w.W * normalized(x, b.g1, b.b1) .+ w.b
        start = time()
        host_attention!(att, qkv, keys, values, cpu.model, texts, n, first, identity)
        cpu.attending += time() - start
        x = x .+ b.Wo * att .+ b.bo
        x = x .+ b.W2 * gelu!(b.W1 * normalized(x, b.g2, b.b2) .+ b.c1) .+ b.c2
    end
    cpu.length = first + n - 1
    logits = p.Wout * normalized(x, p.gf, p.bf) .+ p.bout
    return reshape(logits, size(logits, 1), n, texts)
end

prefill!(cpu::CPUBatch, tokens::AbstractMatrix{<:Integer}) = batch_forward!(cpu, tokens, 1)
function decode!(cpu::CPUBatch, tokens::AbstractVector{<:Integer})
    logits = batch_forward!(cpu, reshape(tokens, 1, :), cpu.length + 1)
    return reshape(logits, size(logits, 1), :)
end

# --- measuring --------------------------------------------------------------------

# `texts` texts of `n` tokens from the held-out text, a column each.
function held_out_texts(held_out, texts, n)
    stride = (length(held_out) - n) ÷ texts
    return [held_out[(b - 1) * stride + t] for t in 1:n, b in 1:texts]
end

# The logits of `texts` texts, of which `whole` tokens are run as a whole and
# `steps` more one at a time, as `vocabulary x (whole + steps) x texts`.
function batch_logits(net, tokens, whole)
    first = prefill!(net, tokens[1:whole, :])
    rest = [reshape(decode!(net, tokens[t, :]), :, 1, size(tokens, 2)) for t in (whole + 1):size(tokens, 1)]
    return cat(first, rest...; dims = 2)
end

function compare_batch(name, got, want)
    best(l) = [argmax(@view l[:, t, b]) for t in axes(l, 2), b in axes(l, 3)]
    same = count(best(got) .== best(want))
    @printf(
        "%-34s largest difference of a logit %.3f, same most likely character for %d of %d tokens (%.1f %%)\n",
        name, maximum(abs, got .- want), same, length(best(want)), 100 * same / length(best(want)),
    )
    return nothing
end

# The logits of `texts` texts of 32 tokens, 16 run as a whole and 16 one at a
# time, on the CPU with the NPU's number formats and on the NPU, against the
# network in `Float32`.
function check_batch(parameters, model, held_out; design, texts = 8)
    tokens = held_out_texts(held_out, texts, 32)
    reference = batch_logits(CPUBatch(parameters, model; texts), tokens, 16)
    host = Batch(parameters, model, Array, Float32, rounded; texts)
    compare_batch("CPU as the NPU rounds:", batch_logits(host, tokens, 16), reference)
    design === nothing && return nothing
    npu = Batch(parameters, model, NPUArray, BFloat16, BFloat16; texts, design)
    compare_batch("NPU:", batch_logits(npu, tokens, 16), reference)
    return nothing
end

# The time of a step that runs one more token of each of `texts` texts, over
# `steps` steps after 16 tokens run as a whole; with `whole`, the time of
# `whole` tokens of each text run as a whole. With `design`, on the NPU as well.
function time_batch(parameters, model, held_out, texts; design, steps = 16, whole = nothing)
    n = whole === nothing ? 16 + steps : whole
    tokens = held_out_texts(held_out, texts, n)
    function run(net)
        if whole === nothing
            prefill!(net, tokens[1:16, :])
            IRON.reset_run_counts!()
            net.attending = 0.0
            return @elapsed IRON.@sync foreach(t -> decode!(net, tokens[t, :]), 17:n)
        end
        prefill!(net, tokens)
        IRON.reset_run_counts!()
        net.attending = 0.0
        return @elapsed IRON.@sync prefill!(net, tokens)
    end
    count = whole === nothing ? texts * steps : texts * n
    calls = whole === nothing ? steps : 1
    cpu = CPUBatch(parameters, model; texts)
    run(cpu)
    cpu_time = minimum(run(cpu) for _ in 1:3)
    @printf(
        "  %3d texts, %s: CPU %8.2f ms, %7.0f tokens/s (%.2f ms attention)", texts,
        whole === nothing ? "a token of each" : "$whole tokens of each as a whole", 1.0e3 * cpu_time / calls,
        count / cpu_time, 1.0e3 * cpu.attending / calls,
    )
    if design !== nothing
        net = Batch(parameters, model, NPUArray, BFloat16, BFloat16; texts, design)
        run(net)
        times = [(run(net), IRON.run_counts(), net.attending, npu_clock()) for _ in 1:3]
        total, counts, attending, clock = times[argmin(first.(times))]
        @printf(
            "   NPU %8.2f ms at %4d MHz, %7.0f tokens/s, %.2f times the CPU's: %d launches, %d on another design than the one before, %.2f ms in launches, %.2f ms attention, %.2f ms other work of the host",
            1.0e3 * total / calls, clock, count / total, cpu_time / total, counts.runs ÷ calls, counts.switches ÷ calls,
            1.0e3 * counts.seconds / calls, 1.0e3 * attending / calls, 1.0e3 * (total - counts.seconds - attending) / calls,
        )
    end
    println()
    return nothing
end
