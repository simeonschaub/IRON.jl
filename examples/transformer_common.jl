# What the transformer examples share: the text and the trained network
# (`transformer_data.jl`, `transformer_train.jl`), the network in `Float32` on
# the CPU token by token, and what compares and times a network that has
# `prefill!(net, tokens)` and `decode!(net, token)`, whichever way it runs on
# the NPU. `transformer.jl` and `transformer_tiles.jl` include this file.

using IRON
using IRON: on_host
using LinearAlgebra: BLAS
using Printf: @printf

include("timing.jl")
include("transformer_data.jl")
include("transformer_train.jl")

# The rows of head `h` in the queries, keys and values.
head_rows(h) = (h - 1) * (GPT.d ÷ GPT.heads) .+ (1:(GPT.d ÷ GPT.heads))

# The embeddings of `tokens` at the positions from `first` on as the first
# columns of `x`, whose other columns are zero. `net.embeddings` has those of
# the tokens and of the positions.
function embed!(net, x, tokens, first)
    return on_host(x; read = false) do data
        fill!(data, zero(eltype(data)))
        for (j, token) in enumerate(tokens), i in axes(data, 1)
            data[i, j] = net.embeddings.tok[i, token] + net.embeddings.pos[i, first + j - 1]
        end
    end
end

"""
    continued(net, vocabulary, prompt, n) -> String

`prompt` continued by `n` characters, each the one with the highest logit after
the text so far: the prompt is run as a whole, and every further character on
its own. The text is at most `GPT.context` characters.
"""
function continued(net, vocabulary::Vector{Char}, prompt::String, n::Integer)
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

# Over `windows` texts of `GPT.context` tokens of the held-out text, each run as
# a whole by `net`: how far the logits are from those of the network in
# `Float32`, how often the most likely character is the same, and the loss.
function evaluate(name, net, parameters, held_out; windows = 16)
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
function agreement(name, net, parameters, vocabulary, held_out; prompts = 24, n = 96)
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

# The time of a text of each of `lengths` tokens run as a whole: on the NPU with
# what its launches take of it, and in `Float32` on the CPU.
function time_prefill(parameters, tokens, npu; lengths = (16, 32, 64, 128))
    for n in lengths
        text = tokens[1:n]
        cpu = time_ms(() -> logits(parameters, text))
        @printf("  %3d tokens as a whole: CPU %6.2f ms (median %6.2f), %7.0f tokens/s", n, cpu.min, cpu.median, 1.0e3 * n / cpu.min)
        if npu !== nothing
            prefill!(npu, text)
            t = time_ms(() -> prefill!(npu, text); clock = npu_clock)
            IRON.reset_run_counts!()
            calls = 20
            total = @elapsed IRON.@sync for _ in 1:calls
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
            return @elapsed IRON.@sync foreach(token -> decode!(npu, token), @view tokens[from:to])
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
