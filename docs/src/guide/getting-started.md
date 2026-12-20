```@meta
CurrentModule = IRON
```

# Getting started

IRON programs the NPU of AMD's Ryzen AI processors from Julia, on top of
[MLIR-AIE](https://github.com/Xilinx/mlir-aie). This page installs it, compiles
a first kernel and runs it.

## Installing

IRON needs Julia 1.11 or later. It is not registered and tracks the `main`
branch of [RegionIR](https://github.com/JuliaCompilers/RegionIR.jl), so work
from a checkout:

```text
git clone https://github.com/simeonschaub/IRON.jl
cd IRON.jl
julia --project -e 'using Pkg; Pkg.instantiate()'
```

## What runs where

Generating MLIR needs nothing but Julia. Compiling and running additionally need
the MLIR-AIE toolchain, an NPU and XRT -- but no Python. The toolchain is shipped
as JLL artifacts and driven directly: `mlir_aie_jll` and `AIE_LLVM_Toolchain_jll` provide the
`aiecc` compile driver and the AIE LLVM backend, and `XRT.jl` drives the device
using `xrt_jll` and `xrt_cxxwrap_jll`.
There is nothing to set up beyond having those installed.


An NPU is the array of cores that this documentation calls *the array*: on an
NPU2 (`npu2`), 8 columns of 4 compute cores, a memory tile per column, and a
shim tile per column through which the host's data enters and leaves. Each core
runs a program of its own, and the cores, memory tiles and the host pass data
through *object FIFOs*.

## A first kernel

A design is described with object FIFOs and workers, as in MLIR-AIE's Python
IRON API, and the program of a core, its *kernel*, is an ordinary Julia
function:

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


The function is compiled to MLIR after Julia's type inference
(see [Writing kernels](@ref)), and `generate_mlir` returns the whole design as
text. `examples/add_one.jl` is the same design end to end. It is the Julia port
of the Python IRON vector-increment example.

## Running it

```julia
using IRON

compiled = IRON.compile(program)     # writes .mlir, runs aiecc -> xclbin + insts
a = NPUArray(Int32.(0:1023))         # NPU-resident XRT buffers
b = NPUArray{Int32}(undef, Buf)
IRON.run!(compiled, a, b)
Array(b) == Int32.(1:1024)           # copy the result back to the host
```

`compile` takes a `flags` keyword passed straight through to `aiecc`.


The first `compile` of a design takes `aiecc` several seconds. The result is
kept on disk, so the next one, in this session or a later one, takes none (see
[Performance and caching](@ref)).

## Where to go from here

- [Writing kernels](@ref): what a kernel can do, element types, the vector
  unit.
- [Designs on the whole array](@ref): several cores, memory tiles, and how the
  host's data is laid out on the way.
- [Arrays and matrix products](@ref): `A * B` on `NPUArray`s without writing a
  design.
- [`@fuse` and networks](@ref): elementwise functions and whole networks in one
  launch.
- [Tile kernels](@ref): kernels over a grid of tiles of `NPUArray`s, launched
  with `@npu`.
- [Operands in lower precision](@ref) and [Convolutions](@ref).
- [A character-level GPT](@ref): a transformer with `@fuse` and with tile
  kernels.

## Tests

The tests run with `julia --project -e 'using Pkg; Pkg.test()'` and need no
NPU. On a machine that has one they also run designs on it (`test/npu.jl`),
unless `IRON_TEST_NPU=0` is set.
