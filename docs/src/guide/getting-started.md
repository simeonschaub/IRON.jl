```@meta
CurrentModule = IRON
```

# Getting started

This page installs IRON and runs a matrix product and a small network on the
NPU.

## Installing

IRON needs Julia 1.13 or later. It is not registered, and its `Project.toml`
names the commit of [RegionIR](https://github.com/JuliaCompilers/RegionIR.jl)
that it uses, so work from a checkout:

```text
git clone https://github.com/simeonschaub/IRON.jl
cd IRON.jl
julia --project -e 'using Pkg; Pkg.instantiate()'
```

To run anything you need a Ryzen AI machine with an NPU2 (Strix) and its Linux
driver. Everything else comes as Julia artifacts: the MLIR-AIE compiler
`aiecc`, the LLVM backend for the cores, and XRT, which talks to the device.
There is no Python to set up.

Without an NPU you can still generate the MLIR of a design
([Writing kernels](@ref)) and run the tests, with
`julia --project -e 'using Pkg; Pkg.test()'`.

## A matrix product

An [`NPUArray`](@ref) is an array in memory that the NPU can read and write.
Make one from a host array, and copy it back with `Array`:

```julia
using IRON, BFloat16s

A = NPUArray(BFloat16.(randn(Float32, 512, 784)))
B = NPUArray(BFloat16.(randn(Float32, 784, 1024)))
C = A * B                        # runs on the NPU; an NPUArray{Float32}, 512 x 1024
Array(C)                         # back on the host
```

The first product of given sizes takes many seconds, because IRON compiles a
design for it. The design is kept on disk, so later products of these sizes, in
this session and in later ones, start at once (see
[Performance and caching](@ref)).

## A layer and a network

Moving data costs more on the NPU than computing on it (see
[How the NPU works](@ref)). So apply the bias and the activation where the
product is computed. [`@fuse`](@ref) does that:

```julia
using NNlib: relu, softmax

npu(A) = NPUArray(BFloat16.(A))
b = npu(randn(Float32, 512))

@fuse H = BFloat16.(relu.(A * B .+ b))     # one launch; the result comes back as BFloat16
```

Around a function, `@fuse` runs all its products as one launch:

```julia
x = npu(randn(Float32, 784, 1024))                    # a batch is the columns of x
W1, b1 = npu(randn(Float32, 512, 784) ./ 28), npu(randn(Float32, 512))
W2, b2 = npu(randn(Float32, 512, 512) ./ 23), npu(randn(Float32, 512))
W3, b3 = npu(randn(Float32, 10, 512) ./ 23), npu(randn(Float32, 10))

@fuse function mlp(x, W1, b1, W2, b2, W3, b3)
    h1 = BFloat16.(relu.(W1 * x .+ b1))
    h2 = BFloat16.(relu.(W2 * h1 .+ b2))
    return softmax(W3 * h2 .+ b3; dims = 1)
end

p = mlp(x, W1, b1, W2, b2, W3, b3)                    # three layers, one launch
```

The same function runs on host arrays, where `@fuse` changes nothing. That
gives you a reference to compare with:

```julia
host = mlp(map(a -> Float32.(Array(a)), (x, W1, b1, W2, b2, W3, b3))...)
maximum(abs.(Array(p) .- host))                       # small: the NPU stores BFloat16
```

## Where to go from here

- [How the NPU works](@ref): the model behind all of this, and what makes a
  launch fast or slow.
- [Arrays and matrix products](@ref) and [`@fuse` and networks](@ref).
- [Operands in lower precision](@ref) and [Convolutions](@ref).
- [Performance and caching](@ref) and [Troubleshooting](@ref).
- [Writing kernels](@ref) and [Designs on the whole array](@ref): the low
  level, where you place every kernel and FIFO yourself.
