# IRON

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://simeonschaub.github.io/IRON.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://simeonschaub.github.io/IRON.jl/dev/)
[![Build Status](https://github.com/simeonschaub/IRON.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/simeonschaub/IRON.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/simeonschaub/IRON.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/simeonschaub/IRON.jl)

Program the NPU of AMD's Ryzen AI processors from Julia, on top of
[MLIR-AIE](https://github.com/Xilinx/mlir-aie).

An NPU is a grid of small cores, 8 columns of 4 on an NPU2 (Strix). A core
cannot read the host's arrays: the host streams data to the cores and streams
their results back. With IRON you compute on `NPUArray`s, write
[tile kernels](#tile-kernels), or place every kernel and FIFO by hand.

## Tile kernels

A tile is a block of an array that is small enough for a core. A tile kernel
is a Julia function that loads tiles, computes with them and stores tiles. Here
is a dense layer, `y = relu.(W * x .+ b)`:

```julia
using IRON
import IRON.NPUTile as nt
using BFloat16s: BFloat16

relu(x) = max(x, zero(x))

# One grid point computes a strip of y: all its rows, for `tn` columns.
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

tm, tn = 32, 16
@npu grid = (cld(N, tn),) dense!(y, W, x, b, nt.Constant((tm, tn, K)))
Array(y)                                           # the result, on the host
```

The grid is the list of independent pieces of work: here 64 strips of 16
columns of `y`. `@npu` deals the grid points to the 32 cores, and `nt.bid(1)`
tells a run of the kernel which point it computes. IRON derives everything
else from the indices of the loads and stores. The tile of `x` depends on the
grid point, so each core is sent its own. The tiles of `W` and `b` do not, so
the four cores of a column share one stream of them. The model and its names
follow [cuTile.jl](https://github.com/JuliaGPU/cuTile.jl). The guide has more
on [tile kernels](https://simeonschaub.github.io/IRON.jl/dev/guide/tile-kernels/)
and on [what a kernel compiles to](https://simeonschaub.github.io/IRON.jl/dev/guide/lowering/).
`examples/tile_dense.jl` and `examples/tile_attention.jl` have dense layers,
layer normalization and attention as tile kernels to start from.

## Arrays and `@fuse`

`*` and `mul!` multiply `NPUArray` matrices of `BFloat16` or `Int8` on the
NPU. `@fuse` makes the functions around a product part of its launch, and runs
the products of a whole function as one launch:

```julia
using IRON, BFloat16s
using NNlib: relu, softmax

@fuse function mlp(x, W1, b1, W2, b2, W3, b3)   # a batch is the columns of x
    h1 = BFloat16.(relu.(W1 * x .+ b1))
    h2 = BFloat16.(relu.(W2 * h1 .+ b2))
    return softmax(W3 * h2 .+ b3; dims = 1)
end

p = mlp(x, W1, b1, W2, b2, W3, b3)              # NPUArrays: three layers, one launch
```

Weights can also be stored in 8, 6 or 4 bits, and `NNlib.conv` fuses in the
same way. See [`@fuse` and networks](https://simeonschaub.github.io/IRON.jl/dev/guide/fuse/).

## Low-level designs

You can also describe a design with object FIFOs and workers, as in MLIR-AIE's
Python IRON API, and write the program of each core as a Julia function. See
[Writing kernels](https://simeonschaub.github.io/IRON.jl/dev/guide/kernels/).

## Installing

IRON needs Julia 1.11 or later. It is not registered and tracks the `main`
branch of [RegionIR](https://github.com/JuliaCompilers/RegionIR.jl), so work
from a checkout:

```
git clone https://github.com/simeonschaub/IRON.jl
cd IRON.jl
julia --project -e 'using Pkg; Pkg.instantiate()'
```

Running needs a Ryzen AI machine with an NPU2 and its Linux driver. The
MLIR-AIE compiler and XRT come as Julia artifacts, with no Python to set up.
The tests (`julia --project -e 'using Pkg; Pkg.test()'`) need no NPU.

## Documentation

The [documentation](https://simeonschaub.github.io/IRON.jl/dev/) starts with
[Getting started](https://simeonschaub.github.io/IRON.jl/dev/guide/getting-started/)
and [How the NPU works](https://simeonschaub.github.io/IRON.jl/dev/guide/npu/).
It also has an [API reference](https://simeonschaub.github.io/IRON.jl/dev/api/)
and [developer documentation](https://simeonschaub.github.io/IRON.jl/dev/devdocs/pipeline/).
