# Handwritten digits on the NPU: two classifiers trained on the CPU, a multilayer
# perceptron and LeNet-5, run on the 10000 test images of MNIST as ordinary Julia
# on `NPUArray`s.
#
# A network is a function under `@fuse`. The cores compute each layer with its
# bias, ReLU, pooling and rounding to `BFloat16`, and the softmax of the last one;
# the layers of one kind run as stages of one launch. LeNet's two convolutions are
# one launch, in which each core convolves its share of the images, pools and
# sends only the pooled activations; its three dense layers are a second launch.
#
# Every network is checked against the same network on the host with the NPU's
# number formats, and its accuracy compared with the network in `Float32` on the
# CPU, which is also timed:
#
#   - `BFloat16` weights and activations, `Float32` sums, as `mlp` and `lenet`;
#   - the MLP in `Int8`, with weights and activations quantized after training and
#     each layer's `Int32` sums shifted back to `Int8` (`qmlp!`); the host computes
#     the same integers;
#   - the dense layers' weights in FP8 (E4M3) or MXFP4 with `BFloat16`
#     activations, which the cores decode (`scaled_mlp!`, `scaled_lenet!`).
#
# The data are downloaded and the networks trained (with Flux, about two minutes)
# the first time, and kept in `IRON_MNIST_CACHE` (by default under
# `~/.cache/IRON.jl`).
#
#     julia --project=examples -t 8 examples/mnist.jl             # train, accuracy on the CPU
#     IRON_RUN=1 julia --project=examples -t 8 examples/mnist.jl  # and on the NPU, timed

using IRON
using IRON: conv, maxpool, softmax, QuantizedMatrix
using BFloat16s: BFloat16
using Microfloats: Float8_E4M3FN, Float4_E2M1FN
using LinearAlgebra: BLAS, mul!
using NNlib: NNlib
using Printf: @printf
using Statistics: median

include("mnist_data.jl")
include("mnist_train.jl")

relu(x) = max(x, zero(x))

# --- the networks on the NPU ------------------------------------------------------

# A batch of images is the columns of `x`, `784 x N`.
@fuse function mlp(x, W1, b1, W2, b2, W3, b3)
    h1 = BFloat16.(relu.(W1 * x .+ b1))
    h2 = BFloat16.(relu.(W2 * h1 .+ b2))
    return softmax(W3 * h2 .+ b3; dims = 1)
end

# A batch of images is `x`, `28 x 28 x 1 x N`, as Flux has it. A convolution's bias
# has an element per channel, as an array of `1 x 1 x channels`.
@fuse function lenet(x, w1, b1, w2, b2, W3, b3, W4, b4, W5, b5)
    h1 = BFloat16.(maxpool(relu.(conv(x, w1) .+ b1), 2))      # 12 x 12 x 6 x N
    h2 = BFloat16.(maxpool(relu.(conv(h1, w2) .+ b2), 2))     # 4 x 4 x 16 x N
    h3 = BFloat16.(relu.(W3 * reshape(h2, 256, :) .+ b3))
    h4 = BFloat16.(relu.(W4 * h3 .+ b4))
    return softmax(W5 * h4 .+ b5; dims = 1)
end

# The same into arrays made once, as a network that is called again and again is
# run (see `examples/mlp.jl`). `unscale` divides out a factor the weights are
# stored with (see `scaled_weights`); it is 1 for `BFloat16` weights.
@fuse function scaled_mlp!(a, x, W1, b1, W2, b2, W3, b3, unscale)
    a.h1 .= BFloat16.(relu.(W1 * x .+ b1))
    a.h2 .= BFloat16.(relu.(W2 * a.h1 .+ b2))
    a.p .= softmax((W3 * a.h2 .+ b3) .* unscale; dims = 1)
    return a.p
end

@fuse function scaled_lenet!(a, x, w1, b1, w2, b2, W3, b3, W4, b4, W5, b5, unscale)
    a.h1 .= BFloat16.(maxpool(relu.(conv(x, w1) .+ b1), 2))
    a.h2 .= BFloat16.(maxpool(relu.(conv(a.h1, w2) .+ b2), 2))
    a.h3 .= BFloat16.(relu.(W3 * reshape(a.h2, 256, :) .+ b3))
    a.h4 .= BFloat16.(relu.(W4 * a.h3 .+ b4))
    a.p .= softmax((W5 * a.h4 .+ b5) .* unscale; dims = 1)
    return a.p
end

# LeNet's two launches on their own, to see where the time goes.
@fuse function lenet_convolutions!(a, x, w1, b1, w2, b2)
    a.h1 .= BFloat16.(maxpool(relu.(conv(x, w1) .+ b1), 2))
    a.h2 .= BFloat16.(maxpool(relu.(conv(a.h1, w2) .+ b2), 2))
    return a.h2
end
@fuse function lenet_dense!(a, W3, b3, W4, b4, W5, b5, unscale)
    a.h3 .= BFloat16.(relu.(W3 * reshape(a.h2, 256, :) .+ b3))
    a.h4 .= BFloat16.(relu.(W4 * a.h3 .+ b4))
    a.p .= softmax((W5 * a.h4 .+ b5) .* unscale; dims = 1)
    return a.p
end

# The quantized MLP: `Int8` weights and activations, `Int32` biases, and the sums
# of a layer scaled back to `Int8` by `2^-shift`. The logits are `Int8` as well.
@fuse function qmlp!(a, x, W1, b1, W2, b2, W3, b3, shifts)
    a.h1 .= shift_round_saturate.(Int8, relu.(W1 * x .+ b1), shifts[1])
    a.h2 .= shift_round_saturate.(Int8, relu.(W2 * a.h1 .+ b2), shifts[2])
    a.p .= shift_round_saturate.(Int8, W3 * a.h2 .+ b3, shifts[3])
    return a.p
end

function mlp_activations(T, P, N)
    a = (h1 = NPUArray{T}(undef, 512, N), h2 = NPUArray{T}(undef, 512, N))
    return (; a..., p = NPUArray{P}(undef, 10, N))
end
lenet_activations(N) = (
    h1 = NPUArray{BFloat16}(undef, 12, 12, 6, N), h2 = NPUArray{BFloat16}(undef, 4, 4, 16, N),
    h3 = NPUArray{BFloat16}(undef, 120, N), h4 = NPUArray{BFloat16}(undef, 84, N),
    p = NPUArray{Float32}(undef, 10, N),
)

# --- the networks on the host -----------------------------------------------------

# In `Float32` throughout, as the CPU runs them: the reference for accuracy and
# for time. The arrays are as `trained` returns them.
function mlp_float32(x, p)
    h = relu.(p.W1 * x .+ p.b1)
    h = relu.(p.W2 * h .+ p.b2)
    return p.W3 * h .+ p.b3
end
channels(b) = reshape(b, 1, 1, :, 1)
function lenet_float32(x, p)
    h = NNlib.maxpool(relu.(NNlib.conv(x, p.w1) .+ channels(p.b1)), (2, 2))
    h = NNlib.maxpool(relu.(NNlib.conv(h, p.w2) .+ channels(p.b2)), (2, 2))
    h = relu.(p.W3 * reshape(h, 256, :) .+ p.b3)
    h = relu.(p.W4 * h .+ p.b4)
    return p.W5 * h .+ p.b5
end

# With the NPU's number formats: the parameters as they are on the NPU (`values`,
# in `Float32`), products and sums in `Float32`, activations rounded to `BFloat16`,
# and the logits divided by `scale`.
rounded(x) = Float32.(BFloat16.(x))
function mlp_host(x, p; scale = 1.0f0)
    h = rounded(relu.(p.W1 * x .+ p.b1))
    h = rounded(relu.(p.W2 * h .+ p.b2))
    return (p.W3 * h .+ p.b3) ./ scale
end
function lenet_host(x, p; scale = 1.0f0)
    h = rounded(NNlib.maxpool(relu.(NNlib.conv(x, p.w1) .+ channels(p.b1)), (2, 2)))
    h = rounded(NNlib.maxpool(relu.(NNlib.conv(h, p.w2) .+ channels(p.b2)), (2, 2)))
    h = rounded(relu.(p.W3 * reshape(h, 256, :) .+ p.b3))
    h = rounded(relu.(p.W4 * h .+ p.b4))
    return (p.W5 * h .+ p.b5) ./ scale
end

# The quantized MLP on the host. The sums are integers below 2^24, so `Float32`
# computes them exactly.
function qmlp_host(x, q)
    layer(W, h, b, shift, f) = shift_round_saturate.(Int8, f.(Int32.(Float32.(W) * Float32.(h)) .+ b), shift)
    h = layer(q.W1, x, q.b1, q.shifts[1], relu)
    h = layer(q.W2, h, q.b2, q.shifts[2], relu)
    return layer(q.W3, h, q.b3, q.shifts[3], identity)
end

# --- number formats ---------------------------------------------------------------

"""
    quantize_mlp(p, calibration) -> (; W1, b1, W2, b2, W3, b3, shifts)

The MLP with parameters `p` in `Int8`, quantized after training. The input is a
pixel halved, 0 to 127. A layer's weights are scaled by `127 / maximum(abs, W)`
and rounded, its bias by the scale of its sums and rounded to `Int32`. Its shift
is the least that keeps the largest value it has on the `calibration` images
(pixels, `784 x n`) within 127, as the ReLU leaves it, or for the logits in
magnitude; the scale of the next layer's input follows from it.
"""
function quantize_mlp(p, calibration)
    scale = 127.5f0                       # of the input: x is about q / scale
    h = Float32.(calibration) ./ 255.0f0
    layers = []
    for (W, b, last) in ((p.W1, p.b1, false), (p.W2, p.b2, false), (p.W3, p.b3, true))
        s = 127.0f0 / maximum(abs, W)
        y = W * h .+ b
        last || (y = relu.(y))
        top = maximum(abs, y) * s * scale
        shift = max(0, ceil(Int, log2(top / 127)))
        push!(layers, (Int8.(round.(W .* s)), Int32.(round.(b .* (s * scale))), shift))
        scale *= s / 2.0f0^shift
        h = y
    end
    (W1, b1, s1), (W2, b2, s2), (W3, b3, s3) = layers
    return (; W1, b1, W2, b2, W3, b3, shifts = (s1, s2, s3))
end
quantized_pixels(images) = Int8.(reshape(images, 784, :) .>> 1)

# A microfloat has a fixed range, 448 at most for E4M3, and the weights of a layer
# are far below it. So a layer's weights are stored times the power of two `s`
# near the top of the range that loses the least. The ReLU passes the factor on,
# so it only has to be in the bias as well; the logits are divided by the product
# of all of them before the softmax. MX blocks have scales of their own.
function weight_scale(::Type{F}, W) where {F}
    top = Float32(floatmax(F))
    error(s) = sum(abs2, Float32.(F.(clamp.(W .* s, -top, top))) ./ s .- W)
    e = floor(Int, log2(top / maximum(abs, W)))
    return argmin(error, 2.0f0 .^ ((e - 2):(e + 1)))
end

# For a way to store a dense layer's weights: the operand on the NPU, the values
# it holds in `Float32`, and the factor they are stored with.
const WEIGHTS = (
    var"BFloat16" = W -> (NPUArray(BFloat16.(W)), rounded(W), 1.0f0),
    var"FP8 E4M3 weights" = function (W)
        s = weight_scale(Float8_E4M3FN, W)
        codes = Float8_E4M3FN.(clamp.(W .* s, -448.0f0, 448.0f0))
        return NPUArray(codes), Float32.(codes), s
    end,
    var"MXFP4 weights" = function (W)
        q = QuantizedMatrix{MX{Float4_E2M1FN}}(W)
        return q, Array(q), 1.0f0
    end,
)

# The parameters of a network for the NPU and for `*_host`, its dense layers'
# weights stored by `store`, and the factor the logits come out with. The weights
# of convolutions and all biases are `BFloat16`.
function scaled_weights(store, p)
    npu, host = Pair{Symbol, Any}[], Pair{Symbol, Any}[]
    scale = 1.0f0
    for name in keys(p)
        a = p[name]
        if startswith(String(name), "W")
            operand, values, s = store(a)
            scale *= s
            push!(npu, name => operand)
            push!(host, name => values)
        elseif startswith(String(name), "w")
            push!(npu, name => NPUArray(BFloat16.(a)))
            push!(host, name => rounded(a))
        else
            b = BFloat16.(a .* scale)
            # A convolution's bias is broadcast along its channels.
            push!(npu, name => NPUArray(haskey(p, Symbol(:w, String(name)[2:end])) ? reshape(b, 1, 1, :) : b))
            push!(host, name => Float32.(b))
        end
    end
    return (; npu...), (; host...), scale
end

# --- measuring --------------------------------------------------------------------

classes(scores) = vec(map(i -> i[1] - 1, argmax(scores; dims = 1)))
accuracy(predicted, labels) = 100 * count(predicted .== labels) / length(labels)

# The NPU's clock in MHz, as the driver reports it: it scales between about 1000
# and 1800 under load.
function npu_clock()
    io = try
        open("/dev/accel/accel0", "r+")
    catch
        return 0
    end
    buffer = zeros(UInt8, 48)
    request = Ref((UInt32(3), UInt32(48), UInt64(UInt(pointer(buffer)))))
    # The amdxdna driver's query of its clocks (`DRM_IOCTL_AMDXDNA_GET_INFO` for
    # `AMDXDNA_QUERY_CLOCK_METADATA`); the frequency of the array's clock is at
    # byte 40 of the answer.
    GC.@preserve buffer ccall(
        :ioctl, Cint, (Cint, Culong, Ptr{Cvoid}), reinterpret(Cint, fd(io)), 0xC0106447, request,
    )
    close(io)
    return Int(reinterpret(UInt32, buffer[41:44])[1])
end

# The minimum and median time of `calls` calls of `f`, in ms, and the clock at
# the minimum, after `warmup` seconds of calling it: the driver raises the NPU's
# clock under load.
function time_ms(f; calls = 20, warmup = 2.0, clock = () -> 0)
    start = time()
    while time() - start < warmup
        f()
    end
    times, clocks = Float64[], Int[]
    for _ in 1:calls
        push!(times, 1.0e3 * @elapsed f())
        push!(clocks, clock())
    end
    return (min = minimum(times), median = median(times), clock = clocks[argmin(times)])
end

const BATCHES = (1024, 4096, 10000)

function report(name, precision, cpu, host, npu, labels, times, cpu_times)
    @printf(
        "%-6s %-17s accuracy: CPU Float32 %6.2f %%, host %6.2f %%, NPU %6.2f %%   classes as the host's %5d/%d, as the CPU's %5d/%d\n",
        name, precision, accuracy(cpu, labels), accuracy(host, labels), accuracy(npu, labels),
        count(npu .== host), length(labels), count(npu .== cpu), length(labels),
    )
    for (batch, t, c) in zip(BATCHES, times, cpu_times)
        @printf(
            "         batch %5d: NPU %7.2f ms (median %7.2f) at %4d MHz, %8.0f images/s   CPU %7.2f ms (median %7.2f), %7.0f images/s   %5.1fx\n",
            batch, t.min, t.median, t.clock, 1.0e3 * batch / t.min, c.min, c.median,
            1.0e3 * batch / c.min, c.min / t.min,
        )
    end
    return nothing
end

# Run `f(batch)`, which returns the probabilities or logits of the first `batch`
# test images, for every batch size: the classes of all test images from the
# largest, and the time per call for each.
function measure(f)
    times = []
    predicted = nothing
    for batch in BATCHES
        run = f(batch)
        scores = Array(run())
        batch == 10000 && (predicted = classes(scores))
        push!(times, time_ms(run; clock = npu_clock))
    end
    return predicted, times
end

function run_mlp(params, data)
    images = data.test_x
    labels = data.test_y
    x = reshape(Float32.(images) ./ 255.0f0, 784, :)
    xb = BFloat16.(x)
    cpu = classes(mlp_float32(x, params))
    cpu_times = map(BATCHES) do b
        xs = x[:, 1:b]
        return time_ms(() -> mlp_float32(xs, params))
    end
    if get(ENV, "IRON_RUN", "0") != "1"
        @printf("MLP    CPU Float32 accuracy %6.2f %%\n", accuracy(cpu, labels))
        return nothing
    end
    batches = Dict(b => NPUArray(xb[:, 1:b]) for b in BATCHES)
    for (precision, store) in pairs(WEIGHTS)
        npu, host, scale = scaled_weights(store, params)
        expected = classes(mlp_host(Float32.(xb), host; scale))
        # The allocating function computes what the one into arrays does.
        if precision === Symbol("BFloat16")
            probabilities = Array(mlp(batches[10000], npu...))
            classes(probabilities) == classes(Array(scaled_mlp!(mlp_activations(BFloat16, Float32, 10000), batches[10000], npu..., 1.0f0))) ||
                error("MLP: `mlp` and `scaled_mlp!` give different classes")
        end
        predicted, times = measure() do batch
            a = mlp_activations(BFloat16, Float32, batch)
            return () -> scaled_mlp!(a, batches[batch], npu..., inv(scale))
        end
        report("MLP", precision, cpu, expected, predicted, labels, times, cpu_times)
    end
    # Quantized, calibrated on the first 2000 training images.
    q = quantize_mlp(params, reshape(data.train_x[:, :, 1:2000], 784, :))
    xq = quantized_pixels(images)
    expected = qmlp_host(xq, q)
    npu = (NPUArray(q.W1), NPUArray(q.b1), NPUArray(q.W2), NPUArray(q.b2), NPUArray(q.W3), NPUArray(q.b3))
    qbatches = Dict(b => NPUArray(xq[:, 1:b]) for b in BATCHES)
    logits = nothing
    predicted, times = measure() do batch
        a = mlp_activations(Int8, Int8, batch)
        run() = qmlp!(a, qbatches[batch], npu..., q.shifts)
        batch == 10000 && (logits = Array(run()))
        return run
    end
    logits == expected || error(
        "MLP in Int8: $(count(logits .!= expected)) of $(length(logits)) logits of the NPU differ from the host's"
    )
    ties = count(c -> count(==(maximum(c)), c) > 1, eachcol(logits))
    report("MLP", "Int8", cpu, classes(expected), predicted, labels, times, cpu_times)
    @printf(
        "         Int8 logits equal to the host's; shifts %s; %d images with tied largest logits (the first counts)\n",
        q.shifts, ties,
    )
    return nothing
end

function run_lenet(params, data)
    labels = data.test_y
    x = reshape(Float32.(data.test_x) ./ 255.0f0, 28, 28, 1, :)
    xb = BFloat16.(x)
    cpu = classes(lenet_float32(x, params))
    cpu_times = map(BATCHES) do b
        xs = x[:, :, :, 1:b]
        return time_ms(() -> lenet_float32(xs, params))
    end
    if get(ENV, "IRON_RUN", "0") != "1"
        @printf("LeNet  CPU Float32 accuracy %6.2f %%\n", accuracy(cpu, labels))
        return nothing
    end
    batches = Dict(b => NPUArray(xb[:, :, :, 1:b]) for b in BATCHES)
    upload = time_ms(() -> copyto!(batches[10000], xb))
    for (precision, store) in pairs(WEIGHTS)
        npu, host, scale = scaled_weights(store, params)
        expected = classes(lenet_host(Float32.(xb), host; scale))
        if precision === Symbol("BFloat16")
            probabilities = Array(lenet(batches[10000], npu...))
            classes(probabilities) == classes(Array(scaled_lenet!(lenet_activations(10000), batches[10000], npu..., 1.0f0))) ||
                error("LeNet: `lenet` and `scaled_lenet!` give different classes")
        end
        predicted, times = measure() do batch
            a = lenet_activations(batch)
            return () -> scaled_lenet!(a, batches[batch], npu..., inv(scale))
        end
        report("LeNet", precision, cpu, expected, predicted, labels, times, cpu_times)
        if precision === Symbol("BFloat16")
            a = lenet_activations(10000)
            convolutions = time_ms(() -> lenet_convolutions!(a, batches[10000], npu.w1, npu.b1, npu.w2, npu.b2); clock = npu_clock)
            dense = time_ms(() -> lenet_dense!(a, npu.W3, npu.b3, npu.W4, npu.b4, npu.W5, npu.b5, 1.0f0); clock = npu_clock)
            @printf(
                "         batch 10000 by launch: convolutions %.2f ms (median %.2f) at %d MHz, dense layers %.2f ms (median %.2f) at %d MHz; copying the images to the NPU %.2f ms\n",
                convolutions.min, convolutions.median, convolutions.clock, dense.min, dense.median, dense.clock, upload.min,
            )
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(min(8, Sys.CPU_THREADS))
    data = load_mnist()
    @printf("CPU: %d BLAS threads, %d Julia threads\n", BLAS.get_num_threads(), Threads.nthreads())
    run_mlp(trained(:mlp; data), data)
    run_lenet(trained(:lenet; data), data)
end
