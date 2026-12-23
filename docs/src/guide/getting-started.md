```@meta
CurrentModule = IRON
```

# Getting started

This page installs IRON and runs a matrix product, a small network and a
first tile kernel on the NPU.

## Installing

IRON needs Julia 1.11 or later. It is not registered and tracks the `main`
branch of [RegionIR](https://github.com/JuliaCompilers/RegionIR.jl), so work
from a checkout:

```text
git clone https://github.com/simeonschaub/IRON.jl
cd IRON.jl
julia --project -e 'using Pkg; Pkg.instantiate()'
```

To run anything you need a Ryzen AI machine with an NPU2 (Strix) and its Linux
driver. Everything else comes as Julia artifacts: the MLIR-AIE compiler
`aiecc`, the LLVM backend for the cores, and XRT, which talks to the device.
There is no Python to set up.

Without an NPU you can still generate and inspect code
([From Julia to the NPU](@ref)) and run the tests, with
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

The first product takes several seconds, because IRON compiles a design for
it. The design is kept on disk, so later products, in this session and in
later ones, start at once (see [Performance and caching](@ref)).

`A * B` returns as soon as the launch is submitted, and `Array(C)` waits for
it. To time a launch, write `@elapsed IRON.@sync A * B` (see
[Launches do not wait](@ref)).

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

## A first tile kernel

With `@fuse`, IRON decides how the arrays are cut into pieces for the cores.
A tile kernel decides that itself. It is a Julia function that says what one
core computes for one grid point. This one computes a strip of 16 columns of
`relu.(W * x .+ b)`:

```julia
import IRON.NPUTile as nt

function dense!(y, W, x, b, tiles)
    tm, tn, K = tiles
    j = nt.bid(1)                                  # this grid point, from 1
    xs = nt.load(x, (1, j), (K, tn))               # tile j of x: K rows, tn columns
    for i in 1:nt.num_tiles(W, 1, (tm, K))         # down the rows, tm at a time
        w = nt.load(W, (i, 1), (tm, K))            # tile i of W: tm rows, all K columns
        acc = muladd(w, xs, zeros(Float32, tm, tn))
        bias = Float32.(nt.load(b, i, (tm,)))
        nt.store(y, (i, j), BFloat16.(relu.(acc .+ bias)))
    end
    return nothing
end

M, K, N = 512, 128, 1024
W = NPUArray(BFloat16.(randn(Float32, M, K) ./ sqrt(K)))
x = NPUArray(BFloat16.(randn(Float32, K, N)))
b = NPUArray(BFloat16.(randn(Float32, M)))
y = NPUArray{BFloat16}(undef, M, N)

@npu grid = (64,) dense!(y, W, x, b, nt.Constant((32, 16, K)))   # 64 strips of 16 columns
```

[`@npu`](@ref) runs the kernel for the 64 grid points on the 32 cores. `relu`
is NNlib's, loaded above.
[Tile kernels](@ref) explains this example line by line.

## Where to go from here

- [How the NPU works](@ref): the model behind all of this, and what makes a
  launch fast or slow.
- [Arrays and matrix products](@ref) and [`@fuse` and networks](@ref).
- [Tile kernels](@ref), and [From Julia to the NPU](@ref) for what one
  compiles to.
- [Operands in lower precision](@ref), [Convolutions](@ref) and
  [A character-level GPT](@ref).
- [Performance and caching](@ref) and [Troubleshooting](@ref).
- [Writing kernels](@ref) and [Designs on the whole array](@ref): the low
  level, where you place every kernel and FIFO yourself.
