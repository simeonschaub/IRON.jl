# A multilayer perceptron on the NPU, written as ordinary Julia on `NPUArray`s:
# two hidden layers with ReLU and a softmax over the outputs, for a batch of inputs
# held as the columns of a matrix.
#
# `@fuse` makes each layer one pass over the array: the cores that compute `W * x`
# add the bias, apply the ReLU and round to `BFloat16` before they send a tile of
# the result. It also makes the three layers one launch of one design, in which the
# cores run the layers as stages and the hidden activations go from one stage to
# the next through their buffers. The softmax is part of the last layer: the cores
# that hold a column of the logits take its largest element off, compute the
# exponentials and divide by their sum. With more classes than a core holds rows
# of (64), the logits go through the array a second time in the same launch,
# whole columns to a core.
#
# Weights, biases and activations are `BFloat16`; the cores accumulate in
# `Float32`, in which the probabilities are returned, as an `NPUArray`.
#
# `qmlp` is the same network quantized: weights and activations are `Int8`, the
# cores accumulate in `Int32`, add an `Int32` bias and shift, round and saturate
# the sum back to `Int8`. It computes exactly what the host does with integers.
#
# The weights can also be in lower precision: a microfloat of 8 bits, packed codes
# of 6 or 4 bits, or MX blocks, which the cores decode to `BFloat16` a tile at a
# time. The last part runs the same network with each of them.
#
#     julia --project=examples examples/mlp.jl            # show what `@fuse` makes of a layer
#     IRON_RUN=1 julia --project=examples examples/mlp.jl # run, check and time it

using IRON
using IRON: QuantizedMatrix
using NNlib: relu, softmax
using BFloat16s: BFloat16
using Microfloats: Float8_E4M3FN, Float8_E5M2, Float6_E2M3FN, Float6_E3M2FN, Float4_E2M1FN
using LinearAlgebra: BLAS
using Random, Printf

@fuse function mlp(x, W1, b1, W2, b2, W3, b3)
    h1 = BFloat16.(relu.(W1 * x .+ b1))
    h2 = BFloat16.(relu.(W2 * h1 .+ b2))
    return softmax(W3 * h2 .+ b3; dims = 1)
end

# `mlp` allocates its results, as the same code does on host arrays: two hidden
# arrays and the probabilities on every call. Allocating on the device takes
# time, about as much as launching for the megabyte it moves, so a network that
# is called again and again stores into arrays made once. `MatMul(W, x)` is the
# product not yet computed, and `similar` of it an array of its size.
struct Activations{H, P}
    h1::H
    h2::H
    p::P
end
function Activations(x, W1, W2, W3)
    h1 = similar(MatMul(W1, x), BFloat16)
    h2 = similar(MatMul(W2, h1), BFloat16)
    return Activations(h1, h2, similar(MatMul(W3, h2)))
end

@fuse function mlp!(a::Activations, x, W1, b1, W2, b2, W3, b3)
    a.h1 .= BFloat16.(relu.(W1 * x .+ b1))
    a.h2 .= BFloat16.(relu.(W2 * a.h1 .+ b2))
    a.p .= softmax(W3 * a.h2 .+ b3; dims = 1)
    return a.p
end

# The same with the softmax left to the host: the launch stores the logits, and
# `softmax` of an `Array` is computed where the array is.
@fuse function logits!(a::Activations, x, W1, b1, W2, b2, W3, b3)
    a.h1 .= BFloat16.(relu.(W1 * x .+ b1))
    a.h2 .= BFloat16.(relu.(W2 * a.h1 .+ b2))
    a.p .= W3 * a.h2 .+ b3
    return a.p
end
mlp_host_softmax!(a::Activations, args...) = softmax(Array(logits!(a, args...)); dims = 1)

# A layer's `Int32` sums are scaled back to `Int8` by `2^-shift`.
@fuse function qmlp(x, W1, b1, W2, b2, W3, b3, shift)
    h1 = shift_round_saturate.(Int8, relu.(W1 * x .+ b1), shift)
    h2 = shift_round_saturate.(Int8, relu.(W2 * h1 .+ b2), shift)
    return shift_round_saturate.(Int8, W3 * h2 .+ b3, shift)
end

# The same into arrays of the caller's, here three `Int8` matrices.
@fuse function qmlp!(y, h1, h2, x, W1, b1, W2, b2, W3, b3, shift)
    h1 .= shift_round_saturate.(Int8, relu.(W1 * x .+ b1), shift)
    h2 .= shift_round_saturate.(Int8, relu.(W2 * h1 .+ b2), shift)
    y .= shift_round_saturate.(Int8, W3 * h2 .+ b3, shift)
    return y
end

# The quantized network on the host, in `Float32`: the sums are integers below
# 2^24, so BLAS computes them exactly.
function qmlp_float32!(h1, h2, y, x, W1, b1, W2, b2, W3, b3, shift)
    scale(t) = clamp.(floor.(t .* (1.0f0 / (1 << shift)) .+ 0.5f0), -128.0f0, 127.0f0)
    mul!(h1, W1, x)
    h1 .= scale(relu.(h1 .+ b1))
    mul!(h2, W2, h1)
    h2 .= scale(relu.(h2 .+ b2))
    mul!(y, W3, h2)
    y .= scale(y .+ b3)
    return y
end

# The same network on the host, with the NPU's number formats: `Float32` products
# and sums of the `BFloat16` parameters, activations rounded to `BFloat16`. Any
# array type works here, as `@fuse` only changes what products of `NPUArray`s do.
function mlp_host(x, W1, b1, W2, b2, W3, b3; scale = 1.0f0)
    layer(W, h, b) = Float32.(W) * Float32.(h) .+ Float32.(b)
    h1 = BFloat16.(relu.(layer(W1, x, b1)))
    h2 = BFloat16.(relu.(layer(W2, h1, b2)))
    return probabilities(layer(W3, h2, b3) ./ scale)
end

function probabilities(logits)
    p = exp.(logits .- maximum(logits; dims = 1))
    return p ./ sum(p; dims = 1)
end

# The network in `Float32` throughout, as a CPU would run it.
function mlp_float32!(h1, h2, p, x, W1, b1, W2, b2, W3, b3)
    mul!(h1, W1, x)
    h1 .= relu.(h1 .+ b1)
    mul!(h2, W2, h1)
    h2 .= relu.(h2 .+ b2)
    mul!(p, W3, h2)
    p .+= b3
    p .= exp.(p .- maximum(p; dims = 1))
    p ./= sum(p; dims = 1)
    return p
end

function parameters(sizes)
    params = Matrix{BFloat16}[]
    for (inputs, outputs) in zip(sizes[1:(end - 1)], sizes[2:end])
        push!(params, BFloat16.(randn(Float32, outputs, inputs) .* sqrt(2.0f0 / inputs)))
        push!(params, BFloat16.(0.1f0 .* randn(Float32, outputs, 1)))
    end
    return params
end

# The minimum and median time of `launches` calls of `f` and the launches they
# submit, in ms, after `warmup` seconds of calling it: the driver raises the NPU's
# clock under load.
function time_ms(f; launches = 20, warmup = 2.0)
    start = time()
    while time() - start < warmup
        f()
    end
    times = sort!([1.0e3 * @elapsed(IRON.@sync f()) for _ in 1:launches])
    return first(times), times[(launches + 1) ÷ 2]
end

# The NPU computes what `mlp_host` does, except that it rounds a `Float32` sum
# differently in the last bit now and then; through three layers that moves a
# probability by up to a few thousandths.
const TOLERANCE = 1.0e-2

# The cores' softmax is within a relative 2e-5 of the exact one of the logits
# they have; the host computes its own in `Float32`.
const SOFTMAX_TOLERANCE = 5.0e-5

function run_case(sizes, batch)
    params = parameters(sizes)
    x = BFloat16.(randn(Float32, sizes[1], batch))
    expected = mlp_host(x, params...)

    # Biases are vectors on the NPU, one element per row of the product.
    on_npu = [size(p, 2) == 1 ? NPUArray(vec(p)) : NPUArray(p) for p in params]
    npu_x = NPUArray(x)
    compile_s = @elapsed p = Array(mlp(npu_x, on_npu...))
    difference = maximum(abs, p .- expected)
    agree = count(argmax(p; dims = 1) .== argmax(expected; dims = 1))
    difference <= TOLERANCE || error(
        "MLP $(join(sizes, '-')), batch $batch: the NPU's probabilities differ from \
        the host's by up to $difference, more than $TOLERANCE"
    )

    activations = Activations(npu_x, on_npu[1], on_npu[3], on_npu[5])
    Array(mlp!(activations, npu_x, on_npu...)) == p || error(
        "MLP $(join(sizes, '-')), batch $batch: `mlp!` and `mlp` give different results"
    )
    # The cores' softmax against the host's of the same logits.
    on_host = mlp_host_softmax!(activations, npu_x, on_npu...)
    softmax_difference = maximum(abs.(p .- on_host) ./ on_host)
    softmax_difference <= SOFTMAX_TOLERANCE || error(
        "MLP $(join(sizes, '-')), batch $batch: the softmax of the cores differs from \
        the host's by a relative $softmax_difference, more than $SOFTMAX_TOLERANCE"
    )
    npu = time_ms(() -> mlp(npu_x, on_npu...))
    preallocated = time_ms(() -> mlp!(activations, npu_x, on_npu...))
    host_softmax = time_ms(() -> mlp_host_softmax!(activations, npu_x, on_npu...))
    floats = [Float32.(p) for p in params]
    xf = Float32.(x)
    buffers = [zeros(Float32, n, batch) for n in sizes[2:end]]
    cpu = time_ms(() -> mlp_float32!(buffers..., xf, floats...))
    @printf(
        "MLP %-18s batch %5d   max |p - p_host| %.1e, classes agree %d/%d, softmax within %.1e of the host's   first call %5.1f s   NPU mlp %7.3f ms (median %7.3f), mlp! %7.3f ms (median %7.3f), with the softmax on the host %7.3f ms (median %7.3f)   CPU Float32, %d threads %7.3f ms (median %7.3f)\n",
        join(sizes, '-'), batch, difference, agree, batch, softmax_difference, compile_s, npu...,
        preallocated..., host_softmax..., BLAS.get_num_threads(), cpu...,
    )
    return nothing
end

function run_quantized(sizes, batch; shift = 11)
    weights = [rand(Int8, outputs, inputs) for (inputs, outputs) in zip(sizes[1:(end - 1)], sizes[2:end])]
    biases = [rand(Int32(-20000):Int32(20000), outputs) for outputs in sizes[2:end]]
    x = rand(Int8, sizes[1], batch)
    params = collect(Iterators.flatten(zip(weights, biases)))
    floats = [Float32.(p) for p in params]
    xf = Float32.(x)
    buffers = [zeros(Float32, n, batch) for n in sizes[2:end]]
    expected = Int8.(qmlp_float32!(buffers..., xf, floats..., shift))

    on_npu = map(NPUArray, params)
    npu_x = NPUArray(x)
    compile_s = @elapsed y = Array(qmlp(npu_x, on_npu..., shift))
    y == expected || error(
        "quantized MLP $(join(sizes, '-')), batch $batch: $(count(y .!= expected)) of \
        $(length(y)) outputs of the NPU differ from the host's"
    )
    outputs = [NPUArray{Int8}(undef, n, batch) for n in (sizes[2], sizes[3], sizes[4])]
    Array(qmlp!(outputs[3], outputs[1], outputs[2], npu_x, on_npu..., shift)) == expected || error(
        "quantized MLP $(join(sizes, '-')), batch $batch: `qmlp!` differs from the host"
    )
    npu = time_ms(() -> qmlp(npu_x, on_npu..., shift))
    preallocated = time_ms(() -> qmlp!(outputs[3], outputs[1], outputs[2], npu_x, on_npu..., shift))
    cpu = time_ms(() -> qmlp_float32!(buffers..., xf, floats..., shift))
    @printf(
        "MLP %-18s batch %5d   Int8, equal to the host's                         first call %5.1f s   NPU qmlp %6.3f ms (median %7.3f), qmlp! %6.3f ms (median %7.3f)   CPU Float32, %d threads %7.3f ms (median %7.3f)\n",
        join(sizes, '-'), batch, compile_s, npu..., preallocated..., BLAS.get_num_threads(), cpu...,
    )
    return nothing
end

# --- weights in lower precision ---------------------------------------------------

# `mlp!` with weights that are stored times a factor, which the logits are divided
# by before the softmax: `unscale` is its inverse. The weights are whatever `*`
# takes: `NPUArray`s of `BFloat16` or of a microfloat that fills a byte, or
# `QuantizedMatrix`es of packed codes or MX blocks. The cores of the last layer
# decode its weights, multiply, and compute the softmax.
@fuse function scaled_mlp!(a::Activations, x, W1, b1, W2, b2, W3, b3, unscale)
    a.h1 .= BFloat16.(relu.(W1 * x .+ b1))
    a.h2 .= BFloat16.(relu.(W2 * a.h1 .+ b2))
    a.p .= softmax((W3 * a.h2 .+ b3) .* unscale; dims = 1)
    return a.p
end

# A microfloat has a fixed range, 6 at most for the 4-bit one, and the weights of
# a layer are far below it. So a layer's weights are stored times a power of two
# `s`: the one of those near the top of the range that loses the least. The ReLU
# passes the factor on, so that it only has to be in the biases as well, and is
# divided out of the logits before the softmax. The blocks of an MX format have scales of
# their own and need none of this.
function weight_scale(::Type{F}, W) where {F}
    top = Float32(floatmax(F))
    rounded(s) = Float32.(F.(clamp.(W .* s, -top, top))) ./ s
    e = floor(Int, log2(top / maximum(abs, W)))
    return argmin(s -> sum(abs2, rounded(s) .- W), 2.0f0 .^ ((e - 2):(e + 1)))
end

# For each way to store weights: the operand on the NPU for the weights `W`, the
# values it holds, and the factor they are stored with.
function scaled(::Type{F}, store) where {F}
    return function (W)
        s = weight_scale(F, Float32.(W))
        codes = F.(clamp.(Float32.(W) .* s, -Float32(floatmax(F)), Float32(floatmax(F))))
        return store(codes), Float32.(codes), s
    end
end
function blocks(::Type{F}) where {F}
    return function (W)
        q = QuantizedMatrix{MX{F}}(Float32.(W))
        return q, Array(q), 1.0f0
    end
end
const WEIGHTS = [
    "BFloat16" => (W -> (NPUArray(W), Float32.(W), 1.0f0)),
    "FP8 E4M3" => scaled(Float8_E4M3FN, NPUArray),
    "FP8 E5M2" => scaled(Float8_E5M2, NPUArray),
    "FP6 E2M3, packed" => scaled(Float6_E2M3FN, QuantizedMatrix{Packed{Float6_E2M3FN}}),
    "FP6 E3M2, packed" => scaled(Float6_E3M2FN, QuantizedMatrix{Packed{Float6_E3M2FN}}),
    "FP4 E2M1, packed" => scaled(Float4_E2M1FN, QuantizedMatrix{Packed{Float4_E2M1FN}}),
    "MXFP8 E4M3" => blocks(Float8_E4M3FN),
    "MXFP8 E5M2" => blocks(Float8_E5M2),
    "MXFP6 E2M3" => blocks(Float6_E2M3FN),
    "MXFP6 E3M2" => blocks(Float6_E3M2FN),
    "MXFP4 E2M1" => blocks(Float4_E2M1FN),
    "MXINT8" => blocks(Int8),
]

# The network with its weights stored by `store`: the operands for the NPU, the
# same parameters for `mlp_host`, and the factor the logits come out with.
function quantized_network(store, params)
    npu, host = Any[], Any[]
    scale = 1.0f0
    for (W, b) in Iterators.partition(params, 2)
        operand, values, s = store(W)
        scale *= s
        bias = BFloat16.(Float32.(b) .* scale)
        push!(npu, operand, NPUArray(vec(bias)))
        push!(host, values, bias)
    end
    return npu, host, scale
end

# Run the network with every kind of weights: checked against the host with the
# same weights, and compared with the network whose weights are `BFloat16`.
function run_weights(sizes, batch; time = time_ms)
    params = parameters(sizes)
    x = BFloat16.(randn(Float32, sizes[1], batch))
    npu_x = NPUArray(x)
    reference = mlp_host(x, params...)
    println("MLP ", join(sizes, '-'), ", batch ", batch, ", by how the weights are stored:")
    for (name, store) in WEIGHTS
        npu, host, scale = quantized_network(store, params)
        expected = mlp_host(x, host...; scale)
        activations = Activations(npu_x, npu[1], npu[3], npu[5])
        run() = scaled_mlp!(activations, npu_x, npu..., inv(scale))
        compile_s = @elapsed p = Array(run())
        difference = maximum(abs, p .- expected)
        difference <= TOLERANCE || error(
            "MLP $(join(sizes, '-')), batch $batch, $name weights: the NPU's \
            probabilities differ from the host's by up to $difference, more than $TOLERANCE"
        )
        agree = count(argmax(p; dims = 1) .== argmax(reference; dims = 1))
        @printf(
            "  %-17s max |p - p_host| %.1e   against BFloat16 weights: max |p - p_ref| %.1e, mean %.1e, classes agree %d/%d   first call %5.1f s   NPU %7.3f ms (median %7.3f)\n",
            name, difference, maximum(abs, p .- reference), sum(abs, p .- reference) / length(p),
            agree, batch, compile_s, time(run)...,
        )
    end
    return nothing
end

if get(ENV, "IRON_RUN", "0") == "1"
    Random.seed!(1)
    BLAS.set_num_threads(min(8, Threads.nthreads(), BLAS.get_num_threads()))
    for batch in (1024, 4096)
        run_case((784, 512, 512, 10), batch)
    end
    # Sizes that are not whole tiles are used as they are, but for the 10 rows of
    # the last layer, which are fewer than a tile.
    run_case((784, 300, 100, 10), 1000)
    run_case((784, 4096, 4096, 10), 1024)
    # A thousand classes: the softmax is a pass of its own over the logits.
    for batch in (1024, 4096)
        run_case((784, 512, 512, 1000), batch)
    end
    for batch in (1024, 4096)
        run_quantized((784, 512, 512, 10), batch)
    end
    run_quantized((784, 300, 100, 10), 1000)
    for batch in (1024, 4096)
        run_weights((784, 512, 512, 10), batch)
    end
    run_weights((784, 300, 100, 10), 1000)
else
    println("@fuse h = BFloat16.(relu.(W * x .+ b)) evaluates:\n")
    println(Base.remove_linenums!(@macroexpand @fuse h = BFloat16.(relu.(W * x .+ b))))
end
