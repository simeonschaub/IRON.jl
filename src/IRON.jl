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

A tile kernel needs no design written out. It is a function that says what one
core computes for one point of a grid, as loads and stores of tiles of
[`NPUArray`](@ref)s, and [`@npu`](@ref) launches it on the 32 cores; the design
and the transfers of the host are derived from the indices of its loads and
stores (see [`IRON.NPUTile`](@ref)).

Matrix products need none of this written out either. `*` and [`mul!`](@ref) on
[`NPUArray`](@ref) matrices run a design on the whole array that is compiled the
first time and kept, for most products whatever their sizes. Under [`@fuse`](@ref), the elementwise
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

# The code that plans and emits a design works on values whose types are known
# only when it runs (tiles, FIFOs, stages). Where a call there has several
# methods to choose from, it is left to dispatch: inferring it for each of up to
# three methods is a seventh of the package's precompiled code, and ties that
# code to every method another package adds.
Base.Experimental.@max_methods 1

using MLIR: IR, API
using MLIR.Dialects: arith, math, scf, memref, vector
import RegionIR
using RegionIR: @k_str
using Adapt: Adapt, adapt
using BFloat16s: BFloat16
using CompilerCaching: ObjCache
using GPUArraysCore: GPUArraysCore, AbstractGPUArray, @allowscalar
using LinearAlgebra: LinearAlgebra, Adjoint, Transpose, mul!

import AIE_LLVM_Toolchain_jll
using mlir_aie_jll: mlir_aie_jll, aiecc
import XRT
# Loaded for its methods only: REPL defines an interpreter of its own, and the
# compiler's code that is precompiled here for IRON's interpreters is
# compiled again in every session where those methods are defined later,
# which is every session with a prompt (5 to 9 s for the first kernel or
# fused function). With them defined before, it stays.
# This is temporary, for Julia 1.13: it goes, with the entry in `Project.toml`,
# once IRON runs on Julia 1.14 and the time of a first compile there is
# confirmed.
@static if VERSION < v"1.14-"
    import REPL
end
using xrt_jll: xrt_jll

const CC = Core.Compiler

include("cache.jl")

include("device/npu2.jl")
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
include("compiler/bfp16.jl")
include("compiler/aiecc.jl")

include("stream.jl")
include("array.jl")
include("runtime.jl")
include("packed.jl")
include("mx.jl")
include("quantized.jl")
include("bfp16.jl")

include("tile/NPUTile.jl")
using .NPUTile: nt
# What the compiler of tile kernels reads and emits of the language.
using .NPUTile: TileArray, QuantizedTileArray, QuantizedTile, Constant, block_id, block_count, array_size, tile_overlap, load_tile, store_tile, new_tile, filled_tile, tile_copy, tile_moved, tile_view, tile_mac, tile_extract, tile_insert, constant_shift
using .NPUTile: BFP16TileArray, BFP16Factors, convert_bfp16!, converted_bfp16!, part_start, part_size, part_matrix, decoded, mac_decoded!, mac_code!, mac_work, layout_work, in_blocks!, in_columns!, mac_strips!, strip_load, strip_store!, strip_word, column_word, clear_rows!, round_elements!, round_lanes!, round_strips!, clear_column_rows!, clear_strip_rows!, copy_elements!, copy_part!, contiguous, default_tiles, default_grid, candidate_tiles
include("tile/dialect.jl")
include("tile/broadcasts.jl")
include("tile/analysis.jl")
include("tile/overlaps.jl")
include("tile/fills.jl")
include("tile/arguments.jl")
include("tile/lower.jl")
include("tile/conversions.jl")
include("tile/motion.jl")
include("tile/repeats.jl")
include("tile/unroll.jl")
include("tile/layouts.jl")
include("tile/sequence.jl")
include("tile/design.jl")
include("tile/launch.jl")
include("tile/reflection.jl")

include("fuse/macro.jl")
include("fuse/dialect.jl")
include("fuse/epilogue.jl")
include("fuse/lower.jl")
include("fuse/launch.jl")
include("fuse/operation.jl")
include("fuse/broadcast.jl")
include("fuse/operations/matmul.jl")
include("fuse/operations/columns.jl")
include("nn/kernels.jl")
include("fuse/operations/conv.jl")
include("fuse/record.jl")
include("fuse/templates.jl")
include("fuse/stage_choice.jl")
include("fuse/kernels.jl")
include("fuse/forms.jl")
include("fuse/planning.jl")
include("fuse/shared.jl")
include("fuse/memory.jl")
include("fuse/cost.jl")
include("fuse/choice.jl")
include("fuse/tile_launch.jl")
include("fuse/stages.jl")
include("fuse/planner.jl")
include("fuse/products.jl")
include("fuse/transform.jl")
include("fuse/overlays.jl")
include("fuse/sites.jl")
include("fuse/stores.jl")
include("fuse/pass.jl")
include("fuse/checks.jl")
include("fuse/compile.jl")
include("fuse/program.jl")
include("fuse/folds.jl")

# A product on the whole array as a design written by hand.
include("linalg/kernels.jl")
include("linalg/design.jl")

# The convolution kernel is part of `NPUTile`, and uses what the files above define.
Base.include(NPUTile, joinpath(@__DIR__, "tile", "library.jl"))

function __init__()
    # Kinds are registered in the running session: RegionIR does not keep what a
    # package registers while it is precompiled.
    register_npu_dialect!()
    register_fused_kind!()
    register_nputile_dialect!()
    forget_compiled!()
    atexit(finish_at_exit)
    return nothing
end

include("precompile.jl")

# Exported are the names that a program is written with and that say on their
# own what they are: the types of kernels and designs, the vector intrinsics,
# the arrays and the macros. Verbs that other packages have too (`compile`,
# `run!`, `instructions`), types that a user gets without naming them
# (`Endpoint`) and the device that the designs of this package are not made for
# (`npu1`) are `public`, and called with the module's name, as in
# `IRON.compile`.
export Tile, Vec, Mat
export vload, vstore!, vbroadcast, vconvert, vmatmul, vtranspose, vwindow
export vlt, vle, veq, vne, vselect, vreinterpret, vsrs
export Packed, PackedArray, pack, unpack, packed_size, vunpack
export MX, MXArray, mx_size, BFP16, BFP16Array
export AIEDevice, npu2
export ObjectFifo, producer, consumer
export Worker, acquire!, release!
export Runtime, start!, link!, drain!, await!, free!, Program
export generate_mlir
export NPUArray, @allowscalar
export @fuse, MatMul, mul!, matmul_transposed_program
export shift_round_saturate, layernorm
export QuantizedMatrix

# Names that users call or see without their being exported.
public compile, run!, instructions, close_design!, CompiledProgram, Sequence, Endpoint, npu1
public KernelError, FifoHandle, vreduce_add, vfma, reduce_lanes, on_host, aligned_array, run_counts, reset_run_counts!, SharedDesign, shared, dry_run, prepare, memory_size, padding, synchronize, @sync, stream, Stream
public inverse_sqrt, logistic, erf, erfc
public MicrofloatFormat, microfloat_format, mlir_eltype
public empty_plans!
export @npu, @tile
public NPUTile, @device_code_tiles, @device_code_structured, @device_code_design, @device_code_sequence, @device_code_npu, program_memory

end # module
