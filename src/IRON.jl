"""
    IRON

Program AMD NPUs from Julia, on top of MLIR-AIE.

A design is described with object FIFOs and workers, much like the Python IRON
API, but the compute kernel running on each core is an ordinary Julia function:
it is type-inferred, structurized and lowered to MLIR rather than written by hand.
The resulting `aie` module is compiled and run through MLIR-AIE's `aiecc` and XRT.

```julia
using IRON

const Buf = Tile{Int32,Tuple{1024}}

function add_one(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

of_in  = ObjectFifo{Buf}("in")
of_out = ObjectFifo{Buf}("out")

rt = Runtime()
start!(rt, Worker(add_one, [consumer(of_in), producer(of_out)]))
fill!(rt, producer(of_in), 1)
drain!(rt, consumer(of_out), 2)

program = Program(npu2, rt, [Buf, Buf])
println(generate_mlir(program))
```

A design can use the whole array. Several [`Worker`](@ref)s run on as many compute
tiles; a FIFO between two of them connects the cores directly, and one consumed by
several is broadcast. [`link!`](@ref) relays FIFOs through a memory tile, to
forward, split or join them. The DMAs can re-lay data as they move it: the host
side of a transfer ([`fill!`](@ref), [`drain!`](@ref)) and either side of a FIFO
(`to_stream`, `from_stream`) take a strided view of the buffer to stream instead
of the buffer in storage order. A long runtime sequence is paced with
[`await!`](@ref) and [`free!`](@ref). `examples/matmul_whole_array.jl` puts these
together.
"""
module IRON

using MLIR: IR, API
using MLIR.Dialects: arith, scf, memref, vector
import RegionIR
using RegionIR: @k_str
using Adapt: Adapt, adapt
using CompilerCaching: ObjCache
using GPUArraysCore: GPUArraysCore, AbstractGPUArray, @allowscalar

import AIE_LLVM_Toolchain_jll
using mlir_aie_jll: mlir_aie_jll, aiecc
import XRT
using xrt_jll: xrt_jll

const CC = Core.Compiler

include("device/intrinsics.jl")
include("device/tile.jl")
include("device/fifo.jl")
include("device/vec.jl")

include("compiler/mlir/utils.jl")
include("compiler/mlir/aie.jl")
include("compiler/mlir/access.jl")
include("compiler/mlir/dataflow.jl")
include("compiler/interpreter.jl")
include("compiler/compiler.jl")
include("compiler/intrinsics.jl")
include("compiler/aiecc.jl")

include("array.jl")
include("runtime.jl")

export Tile, Vec, Mat
export vload, vstore!, vbroadcast, vconvert, vmatmul, vtranspose, vwindow
export AIEDevice, npu1, npu2
export ObjectFifo, Endpoint, producer, consumer
export Worker, acquire!, release!
export Runtime, start!, link!, drain!, await!, free!, Program
export generate_mlir
export NPUArray, @allowscalar

end # module
