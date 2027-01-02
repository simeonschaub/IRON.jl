```@meta
CurrentModule = IRON
```

# IRON

IRON programs the NPU of AMD's Ryzen AI processors from Julia, on top of
[MLIR-AIE](https://github.com/Xilinx/mlir-aie).

An NPU is a grid of small cores. Each has a vector unit and a little memory of
its own, and none can read the host's arrays: the host streams data to the
cores and streams their results back. [How the NPU works](@ref) explains this
model, and what it means for speed.

You can program the NPU at three levels:

| Level | You write | IRON does |
|:--|:--|:--|
| [Arrays](@ref "Arrays and matrix products") and [`@fuse`](@ref "`@fuse` and networks") | array expressions on [`NPUArray`](@ref)s: `relu.(W * x .+ b)` | chooses the tiles, the streams and the code of the cores |
| [Tile kernels](@ref) | what one core computes: the tiles it loads and stores, for each point of a grid | derives the streams and the transfers, and launches it with [`@npu`](@ref) |
| [Low-level designs](@ref "Writing kernels") | the program of each core, every FIFO and every transfer | compiles the Julia functions to MLIR |

Start at the top. A network is one function and one launch:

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

Write a low-level design when you want to decide yourself what each core
runs and how the data gets there.

## Contents

**User guide**

```@contents
Pages = ["guide/getting-started.md", "guide/npu.md", "guide/arrays.md", "guide/fuse.md", "guide/tile-kernels.md", "guide/low-precision.md", "guide/convolutions.md", "guide/performance.md", "guide/troubleshooting.md"]
Depth = 1
```

**Low-level designs**

```@contents
Pages = ["guide/kernels.md", "guide/designs.md"]
Depth = 1
```

**API reference**

```@contents
Pages = ["api/index.md", "api/arrays.md", "api/tile-kernels.md", "api/kernels.md", "api/designs.md"]
Depth = 1
```

**Developer documentation**

```@contents
Pages = ["devdocs/internals/index.md"]
Depth = 1
```
