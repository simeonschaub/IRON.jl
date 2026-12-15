```@meta
CurrentModule = IRON
```

# IRON

Program AMD NPUs from Julia, on top of
[MLIR-AIE](https://github.com/Xilinx/mlir-aie).

IRON has two levels. At the lower one you describe a design with object FIFOs
and workers, as in MLIR-AIE's Python IRON API, and write the program of each
core as an ordinary Julia function, which IRON compiles to MLIR. At the higher
one you compute with [`NPUArray`](@ref)s: matrix products, the elementwise
functions around them, and convolutions run on designs that IRON makes, and
[`@fuse`](@ref) runs a whole network as one launch.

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

## Contents

**User guide**

```@contents
Pages = ["guide/getting-started.md", "guide/kernels.md", "guide/designs.md", "guide/arrays.md", "guide/fuse.md", "guide/low-precision.md", "guide/convolutions.md", "guide/performance.md", "guide/troubleshooting.md"]
Depth = 1
```

**API reference**

```@contents
Pages = ["api/index.md", "api/kernels.md", "api/designs.md", "api/arrays.md"]
Depth = 1
```

**Developer documentation**

```@contents
Pages = ["devdocs/pipeline.md", "devdocs/dialect.md", "devdocs/extending.md", "devdocs/internals/index.md"]
Depth = 1
```
