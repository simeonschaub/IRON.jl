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

Matrix products need none of this written out. `*` and [`mul!`](@ref) on
[`NPUArray`](@ref) matrices run a design on the whole array that is compiled for
their sizes the first time and kept. Under [`@fuse`](@ref), the elementwise
functions broadcast over a product run in the cores that compute it, and several
products run as one launch, which is how a network is written:

```julia
using NNlib: relu, softmax

@fuse function mlp(x, W1, b1, W2, b2)
    h = BFloat16.(relu.(W1 * x .+ b1))
    return softmax(W2 * h .+ b2; dims = 1)
end
```

NNlib's `softmax` and `relu` fuse into products with IRON's extension for NNlib,
which `using NNlib` loads.
"""
module IRON

using MLIR: IR, API
using MLIR.Dialects: arith, math, scf, memref, vector
import RegionIR
using RegionIR: @k_str
using Adapt: Adapt, adapt
using BFloat16s: BFloat16
using CompilerCaching: ObjCache, get_source, typeinf!
using GPUArraysCore: GPUArraysCore, AbstractGPUArray, @allowscalar
using LinearAlgebra: LinearAlgebra, mul!

import AIE_LLVM_Toolchain_jll
using mlir_aie_jll: mlir_aie_jll, aiecc
import XRT
using xrt_jll: xrt_jll

const CC = Core.Compiler

include("cache.jl")

include("device/intrinsics.jl")
include("device/tile.jl")
include("device/fifo.jl")
include("device/vec.jl")
include("device/elementwise.jl")
include("device/microfloat.jl")
include("device/packed.jl")
include("device/mx.jl")
include("device/unpack.jl")

include("compiler/mlir/utils.jl")
include("compiler/mlir/aie.jl")
include("compiler/mlir/access.jl")
include("compiler/mlir/dataflow.jl")
include("compiler/mlir/kept.jl")
include("compiler/interpreter.jl")
# After the interpreter, whose method table it adds to.
include("device/transcendental.jl")
include("device/transcendental_bf16.jl")
include("device/fastmath.jl")
include("compiler/compiler.jl")
include("compiler/intrinsics.jl")
include("compiler/builder.jl")
include("compiler/pointers.jl")
include("compiler/aiecc.jl")

include("stream.jl")
include("array.jl")
include("runtime.jl")
include("packed.jl")
include("mx.jl")

include("tile/NPUTile.jl")
using .NPUTile: nt, TileArray, Constant, block_id, block_count, array_size, load_tile, store_tile, new_tile, filled_tile, copy_elements!
include("tile/dialect.jl")
include("tile/arguments.jl")
include("tile/analysis.jl")
include("tile/overlaps.jl")
include("tile/lower.jl")
include("tile/design.jl")
include("tile/launch.jl")

include("linalg/quantized.jl")
include("linalg/kernels.jl")
include("linalg/fusion.jl")
include("linalg/design.jl")
include("linalg/plan.jl")

include("nn/conv.jl")
include("nn/kernels.jl")
include("nn/design.jl")
include("nn/plan.jl")

export Tile, Vec, Mat
export vload, vstore!, vbroadcast, vconvert, vmatmul, vtranspose, vwindow
export vlt, vle, veq, vne, vselect, vreinterpret, vsrs
export Packed, PackedArray, pack, unpack, packed_size, vunpack
export MX, MXArray, mx_size
export AIEDevice, npu1, npu2
export ObjectFifo, Endpoint, producer, consumer
export Worker, acquire!, release!
export Runtime, start!, link!, drain!, await!, free!, Program
export generate_mlir
export NPUArray, @allowscalar
export @npu, @tile
export @fuse, MatMul, mul!, Fused, matmul_program, matmul_transposed_program
export shift_round_saturate
export QuantizedMatrix

public compile, run!, instructions, close_design!, CompiledProgram, Sequence
public on_host, aligned_array, synchronize, @sync, run_counts, reset_run_counts!, part_in_large_pages
public inverse_sqrt, logistic, erf, erfc

function __init__()
    # XRT aborts a process that ends while a run is under way.
    atexit(finish_at_exit)
    register_nputile_dialect!()
    return nothing
end

end # module
