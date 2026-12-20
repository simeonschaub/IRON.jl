# IRON

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://simeonschaub.github.io/IRON.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://simeonschaub.github.io/IRON.jl/dev/)
[![Build Status](https://github.com/simeonschaub/IRON.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/simeonschaub/IRON.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/simeonschaub/IRON.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/simeonschaub/IRON.jl)

Program AMD NPUs from Julia, on top of [MLIR-AIE](https://github.com/Xilinx/mlir-aie).

IRON has three levels:

- **Designs and kernels.** Describe a design with object FIFOs and workers, as
  in MLIR-AIE's Python IRON API, and write the program of each core as an
  ordinary Julia function. After type inference,
  [RegionIR](https://github.com/JuliaCompilers/RegionIR.jl) recovers the
  function's structured control flow, and IRON uses
  [MLIR.jl](https://github.com/JuliaLabs/MLIR.jl) to emit it into the body of
  the core.
- **Tile kernels.** Write what one core computes for one point of a grid, as
  loads and stores of tiles of `NPUArray`s, and `@npu` launches it on the 32
  cores: IRON derives the design and the transfers from the indices. The model
  follows [cuTile.jl](https://github.com/JuliaGPU/cuTile.jl).
- **Arrays.** Compute with `NPUArray`s: matrix products, the elementwise
  functions around them and convolutions run on designs that IRON makes, and
  `@fuse` runs a whole network as one launch.

Generating MLIR needs nothing but Julia. Compiling and running also need the
MLIR-AIE toolchain, an NPU and XRT, but no Python: the toolchain comes as JLL
artifacts, and `XRT.jl` drives the device.

## Installing

IRON needs Julia 1.11 or later and tracks RegionIR's `main` branch. From a
checkout of this repository:

```
julia --project -e 'using Pkg; Pkg.instantiate()'
```

## A kernel and a design

```julia
using IRON

const Buf = Tile{Int32, Tuple{1024}}

# Runs on a compute tile. An ordinary Julia function, compiled to MLIR.
function add_one(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

of_in = ObjectFifo{Buf}("in")
of_out = ObjectFifo{Buf}("out")

rt = Runtime()
start!(rt, Worker(add_one, [consumer(of_in), producer(of_out)]))
fill!(rt, producer(of_in), 1)    # host buffer 1 -> of_in
drain!(rt, consumer(of_out), 2)  # of_out -> host buffer 2

program = Program(npu2, rt, [Buf, Buf])
println(generate_mlir(program))
```

Compile it and run it on the NPU:

```julia
using IRON

compiled = IRON.compile(program)     # writes .mlir, runs aiecc -> xclbin + insts
a = NPUArray(Int32.(0:1023))         # NPU-resident XRT buffers
b = NPUArray{Int32}(undef, Buf)
IRON.run!(compiled, a, b)
Array(b) == Int32.(1:1024)           # copy the result back to the host
```

`examples/add_one.jl` is this design end to end.

## Matrix products and networks

`*` and `mul!` on `NPUArray` matrices of `BFloat16` or `Int8` run a design on
the whole array, with no design to write. `@fuse` makes the elementwise
functions around a product part of that design and runs the products of its
expression as one launch:

```julia
using IRON, BFloat16s
using NNlib: relu, softmax

A = NPUArray(BFloat16.(randn(Float32, 512, 784)))
B = NPUArray(BFloat16.(randn(Float32, 784, 1024)))
C = A * B                                       # NPUArray{Float32}, 512 x 1024

@fuse function mlp(x, W1, b1, W2, b2, W3, b3)   # a batch is the columns of x
    h1 = BFloat16.(relu.(W1 * x .+ b1))
    h2 = BFloat16.(relu.(W2 * h1 .+ b2))
    return softmax(W3 * h2 .+ b3; dims = 1)
end

p = mlp(x, W1, b1, W2, b2, W3, b3)              # three layers, one launch
```

On the NPU of a Ryzen AI 7 PRO 360, a 784-512-512-10 network like this takes
2.2 ms for a batch of 1024, and a 4096 x 4096 x 4096 product of `Int8` matrices
12 ms. Weights can also be stored as 8-, 6- or 4-bit microfloats or MX blocks,
and `NNlib.conv` with a bias, an activation and a pooling fuses the same way.
`examples/mlp.jl` and `examples/mnist.jl` run whole networks.

## Documentation

The [documentation](https://simeonschaub.github.io/IRON.jl/dev/) has three parts.

**User guide**

- [Getting started](https://simeonschaub.github.io/IRON.jl/dev/guide/getting-started/)
- [Writing kernels](https://simeonschaub.github.io/IRON.jl/dev/guide/kernels/): what a kernel can do, element types,
  the vector unit
- [Designs on the whole array](https://simeonschaub.github.io/IRON.jl/dev/guide/designs/): several cores, memory
  tiles, data layout
- [Arrays and matrix products](https://simeonschaub.github.io/IRON.jl/dev/guide/arrays/)
- [`@fuse` and networks](https://simeonschaub.github.io/IRON.jl/dev/guide/fuse/): fused functions, softmax, quantized
  `Int8` networks
- [Tile kernels](https://simeonschaub.github.io/IRON.jl/dev/guide/tile-kernels/): kernels over a grid of tiles, `@npu`,
  programs of several stages
- [Operands in lower precision](https://simeonschaub.github.io/IRON.jl/dev/guide/low-precision/): microfloats, packed
  codes, MX blocks
- [Convolutions](https://simeonschaub.github.io/IRON.jl/dev/guide/convolutions/)
- [A character-level GPT](https://simeonschaub.github.io/IRON.jl/dev/guide/transformer/)
- [Performance and caching](https://simeonschaub.github.io/IRON.jl/dev/guide/performance/): what is compiled when,
  compiling ahead of time, environment variables
- [Troubleshooting](https://simeonschaub.github.io/IRON.jl/dev/guide/troubleshooting/)

**[API reference](https://simeonschaub.github.io/IRON.jl/dev/api/)**: the public interface, by topic.

**Developer documentation**: [how `@fuse` code becomes launches](https://simeonschaub.github.io/IRON.jl/dev/devdocs/pipeline/),
[the `npu` dialect](https://simeonschaub.github.io/IRON.jl/dev/devdocs/dialect/),
[the `nputile` dialect and its lowering](https://simeonschaub.github.io/IRON.jl/dev/devdocs/tile-kernels/),
[extending and debugging](https://simeonschaub.github.io/IRON.jl/dev/devdocs/extending/), and the
[docstrings of the internals](https://simeonschaub.github.io/IRON.jl/dev/devdocs/internals/).

## Tests

```
julia --project -e 'using Pkg; Pkg.test()'
```

The tests run without an NPU. On a machine that has one they also run designs
on it (`test/npu.jl` and the second half of `test/tile.jl`), unless
`IRON_TEST_NPU=0` is set.
