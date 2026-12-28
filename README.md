# IRON

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://simeonschaub.github.io/IRON.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://simeonschaub.github.io/IRON.jl/dev/)
[![Build Status](https://github.com/simeonschaub/IRON.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/simeonschaub/IRON.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/simeonschaub/IRON.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/simeonschaub/IRON.jl)

Program the NPU of AMD's Ryzen AI processors from Julia, on top of
[MLIR-AIE](https://github.com/Xilinx/mlir-aie).

An NPU is a grid of small cores, 8 columns of 4 on an NPU2 (Strix). A core
cannot read the host's arrays: the host streams data to the cores and streams
their results back. With IRON you compute on `NPUArray`s and let it lay out the
streams, or you write the program of each core and connect the cores by hand.

## Arrays and `@fuse`

`*` and `mul!` multiply `NPUArray` matrices of `BFloat16` or `Int8` on the
NPU:

```julia
using IRON, BFloat16s

A = NPUArray(BFloat16.(randn(Float32, 512, 784)))
B = NPUArray(BFloat16.(randn(Float32, 784, 1024)))
C = A * B                        # runs on the NPU; an NPUArray{Float32}, 512 x 1024
Array(C)                         # back on the host
```

`@fuse` makes the functions around a product part of its launch, and runs the
products of a whole function as one launch:

```julia
using NNlib: relu, softmax

@fuse function mlp(x, W1, b1, W2, b2, W3, b3)   # a batch is the columns of x
    h1 = BFloat16.(relu.(W1 * x .+ b1))
    h2 = BFloat16.(relu.(W2 * h1 .+ b2))
    return softmax(W3 * h2 .+ b3; dims = 1)
end

p = mlp(x, W1, b1, W2, b2, W3, b3)              # NPUArrays: three layers, one launch
```

The same works for `Int8` matrices, which gives quantized networks. Weights
can also be stored in 8, 6 or 4 bits, and `NNlib.conv` fuses like a product.
See [`@fuse` and networks](https://simeonschaub.github.io/IRON.jl/dev/guide/fuse/),
[Operands in lower precision](https://simeonschaub.github.io/IRON.jl/dev/guide/low-precision/)
and [Convolutions](https://simeonschaub.github.io/IRON.jl/dev/guide/convolutions/).
`examples/mlp.jl` and `examples/mnist.jl` are whole networks.

## Low-level designs

You can also describe a design with object FIFOs and workers, as in MLIR-AIE's
Python IRON API, and write the program of each core as a Julia function:

```julia
using IRON

const Buf = Tile{Int32, Tuple{1024}}

# Runs on a core. An ordinary Julia function, compiled to MLIR.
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
println(generate_mlir(program))  # the whole design as MLIR; needs no NPU
```

Kernels can use the vector unit of a core, and a design can use all cores, the
memory tiles and the DMAs. See
[Writing kernels](https://simeonschaub.github.io/IRON.jl/dev/guide/kernels/) and
[Designs on the whole array](https://simeonschaub.github.io/IRON.jl/dev/guide/designs/).
`examples/add_one.jl`, `examples/matmul.jl` and
`examples/matmul_whole_array.jl` are designs to start from.

## Installing

IRON needs Julia 1.13 or later. It is not registered, and its `Project.toml` names the
commit of [RegionIR](https://github.com/JuliaCompilers/RegionIR.jl) that it
uses, so work from a checkout:

```
git clone https://github.com/simeonschaub/IRON.jl
cd IRON.jl
julia --project -e 'using Pkg; Pkg.instantiate()'
```

Running needs a Ryzen AI machine with an NPU2 and its Linux driver. The
MLIR-AIE compiler and XRT come as Julia artifacts, with no Python to set up.
Generating MLIR and the tests (`julia --project -e 'using Pkg; Pkg.test()'`) need no NPU.

## Documentation

The [documentation](https://simeonschaub.github.io/IRON.jl/dev/) starts with
[Getting started](https://simeonschaub.github.io/IRON.jl/dev/guide/getting-started/)
and [How the NPU works](https://simeonschaub.github.io/IRON.jl/dev/guide/npu/).
It also has an [API reference](https://simeonschaub.github.io/IRON.jl/dev/api/)
and the docstrings of the
[internals](https://simeonschaub.github.io/IRON.jl/dev/devdocs/internals/).
