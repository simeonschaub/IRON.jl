# Training of two MNIST classifiers on the CPU: a multilayer perceptron and
# LeNet-5 with ReLU and max pooling. `trained(:mlp)` and `trained(:lenet)` return
# the parameters as plain `Float32` arrays, trained on first use and kept in the
# cache directory after that.
#
# The training uses Flux, the established Julia stack for it. Its layers map
# one to one onto the arrays the NPU code takes: a `Dense` layer is a matrix of
# size outputs x inputs and a bias vector, a `Conv` layer a `(5, 5, in, out)`
# array of kernels, which `NNlib.conv` applies flipped, and a bias vector.
#
# Training is deterministic for a given number of Julia and BLAS threads.
#
# Needs `mnist_data.jl` included first.

using Flux: Flux, Chain, Dense, Conv, MaxPool
using Random: Random, Xoshiro, randperm
using Serialization: serialize, deserialize
using Printf: @printf

mlp_model() = Chain(Dense(784 => 512, Flux.relu), Dense(512 => 512, Flux.relu), Dense(512 => 10))

# Convolutions without padding and with stride 1: 28 x 28 -> 24 x 24 -> 12 x 12
# -> 8 x 8 -> 4 x 4 with 16 channels, 256 inputs of the first dense layer.
function lenet_model()
    return Chain(
        Conv((5, 5), 1 => 6, Flux.relu), MaxPool((2, 2)),
        Conv((5, 5), 6 => 16, Flux.relu), MaxPool((2, 2)),
        Flux.flatten,
        Dense(256 => 120, Flux.relu), Dense(120 => 84, Flux.relu), Dense(84 => 10),
    )
end

# Images as the input of `model`, pixels scaled to [0, 1]: the columns of a
# `784 x N` matrix for a network of dense layers, a `28 x 28 x 1 x N` array for
# a convolutional one.
function model_input(model::Chain, images::Array{UInt8, 3})
    x = Float32.(images) ./ 255.0f0
    n = size(images, 3)
    first(model.layers) isa Dense && return reshape(x, :, n)
    first(model.layers) isa Conv && return reshape(x, size(x, 1), size(x, 2), 1, n)
    error("the first layer is a $(nameof(typeof(first(model.layers)))), expected Dense or Conv")
end

# The fraction of the inputs `x` that `model` gives the labels `y`.
function accuracy(model, x, y; batch = 1000)
    n = length(y)
    correct = 0
    for i in 1:batch:n
        range = i:min(i + batch - 1, n)
        logits = model(selectdim(x, ndims(x), range))
        correct += count(map(c -> c[1] - 1, vec(argmax(logits; dims = 1))) .== y[range])
    end
    return correct / n
end

"""
    train(model, data; epochs, batch = 128, seed = 1)

Train the network that the function `model` builds (`mlp_model` or
`lenet_model`) on `data`, as `load_mnist` returns it, and return the Flux
model: `epochs` passes over the training images in batches of `batch` with
Adam and the cross-entropy of the logits. `seed` determines the initial
parameters and the order of the images.
"""
function train(model, data; epochs, batch = 128, seed = 1)
    Random.seed!(seed)
    net = model()
    rng = Xoshiro(seed)
    x, y = model_input(net, data.train_x), Flux.onehotbatch(data.train_y, 0:9)
    test_x = model_input(net, data.test_x)
    n = length(data.train_y)
    state = Flux.setup(Flux.Adam(), net)
    for epoch in 1:epochs
        seconds = @elapsed begin
            order = randperm(rng, n)
            for i in 1:batch:n
                indices = order[i:min(i + batch - 1, n)]
                xb, yb = selectdim(x, ndims(x), indices), y[:, indices]
                gradient = Flux.gradient(m -> Flux.logitcrossentropy(m(xb), yb), net)[1]
                Flux.update!(state, net, gradient)
            end
        end
        @printf(
            "epoch %2d/%d   test accuracy %6.2f %%   %5.1f s\n",
            epoch, epochs, 100 * accuracy(net, test_x, data.test_y), seconds,
        )
    end
    return net
end

"""
    parameters(model)

The parameters of a Flux model as a `NamedTuple` of `Float32` arrays, numbered
by layer: `W1, b1, ...` for dense layers, with `W` of size outputs x inputs,
and `w1, b1, ...` for convolutional ones, with `w` of size
`(width, height, in, out)` as Flux stores it. The biases are vectors.
"""
function parameters(model::Chain)
    names, arrays = Symbol[], Array{Float32}[]
    for layer in model.layers
        layer isa Union{Dense, Conv} || continue
        i = length(names) ÷ 2 + 1
        push!(names, Symbol(layer isa Dense ? :W : :w, i), Symbol(:b, i))
        push!(arrays, Array{Float32}(layer.weight), Array{Float32}(layer.bias))
    end
    return NamedTuple{Tuple(names)}(Tuple(arrays))
end

# For each network: the function that builds it and the number of epochs it is
# trained for, which give a test accuracy of about 98 % and 99 %.
const NETWORKS = (mlp = (mlp_model, 10), lenet = (lenet_model, 12))

"""
    trained(name::Symbol; dir = mnist_cache(), data = load_mnist(; dir))

The parameters of the network `name`, `:mlp` or `:lenet`, trained on MNIST, as
`parameters` returns them: `(; W1, b1, W2, b2, W3, b3)` for the MLP and
`(; w1, b1, w2, b2, W3, b3, W4, b4, W5, b5)` for LeNet. They are read from a
file in `dir` if it is there; otherwise the network is trained and the file
written.
"""
function trained(name::Symbol; dir = mnist_cache(), data = load_mnist(; dir))
    haskey(NETWORKS, name) || error("no network $(repr(name)), expected :mlp or :lenet")
    model, epochs = NETWORKS[name]
    path = joinpath(dir, "mnist_$(name)_parameters.jls")
    if isfile(path)
        params = deserialize(path)
        params isa NamedTuple && all(p -> p isa Array{Float32}, params) || error(
            "$path does not hold parameters; delete the file to train again"
        )
        return params
    end
    println("training the ", name, " network for ", epochs, " epochs")
    params = parameters(train(model, data; epochs))
    partial = path * ".part"
    serialize(partial, params)
    mv(partial, path; force = true)
    return params
end
