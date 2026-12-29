# What the test files share: the packages, and the kernels and helpers that more
# than one file uses. Every file includes this one if no other has, so that each
# of them runs alone,
#
#     julia --project=test test/linalg.jl
#
# and `runtests.jl` runs them all.

const IRON_TEST_SETUP = true

using IRON
using IRON: Tile, compile_kernel!, context, memref_type, objectfifo_type, region
using MLIR: IR
using MLIR.Dialects: func
using BFloat16s: BFloat16
using DLFP8Types: Float8_E4M3FN, Float8_E5M2
import DLFP8Types, Microfloats
import NNlib, SpecialFunctions
import IRON.NPUTile as nt
using IRON: RegionIR
using IRON.RegionIR: @k_str
using Random: Xoshiro
using Test

# Whether an NPU is there to run on: the accelerator device of the driver, unless
# `IRON_TEST_NPU=0` asks to leave it alone. `IRON_TEST_NPU=build` runs the
# tests without one, to build their designs (see `npu_build.jl`).
npu_present() = get(ENV, "IRON_TEST_NPU", "1") == "build" || (
    get(ENV, "IRON_TEST_NPU", "1") != "0" && isdir("/dev/accel") &&
        any(startswith("accel"), readdir("/dev/accel"))
)

# Whether the machine has large pages free is nothing to warn of here.
IRON.SMALL_PAGES_TOLD[] = true

# Run `f` without what it and the tools it starts print.
quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)
# What Peano makes of the code of the only core of `program`.
function assembly(program)
    return mktempdir() do dir
        quiet(() -> IRON.compile(program; workdir = dir, cache = false))
        code = only(filter(f -> startswith(f, "peano-opted_") && endswith(f, ".ll"), readdir(dir)))
        llc = joinpath(IRON.AIE_LLVM_Toolchain_jll.artifact_dir, "bin", "llc")
        command = `$llc -O2 --march=aie2p --filetype=asm -o $(joinpath(dir, "core.s")) $(joinpath(dir, code))`
        run(Cmd(command; env = IRON.aiecc().env))
        read(joinpath(dir, "core.s"), String)
    end
end

# An array of the host only, of zeros or of the elements of `A`: it has no
# buffer of a device, and nothing that is made with it is launched.
host_array(::Type{T}, dims...) where {T} = NPUArray{T, length(dims)}(nothing, zeros(T, dims...))
host_array(A::AbstractArray) = NPUArray{eltype(A), ndims(A)}(nothing, collect(A))

using IRON: statements_of
launch_ranges(statements) = [launch.statements for launch in IRON.launches_of(statements)]

# The text of a generated module with its calls of functions of the cores'
# runtime under the name they are generated with. The verifier of a context
# here cannot resolve the callee of a `func.call` in a device (see
# `IRON.EXTERNAL_CALL`), and every core has such a call.
verifiable(mlir::AbstractString) = replace(mlir, "\"func.call\"" => "\"$(IRON.EXTERNAL_CALL)\"")

# A broadcast expression over a product or a convolution as the array that a
# function such as `softmax` takes, not computed: `unevaluated.(W * x .+ b)`.
struct NotComputed{X}
    x::X
end
unevaluated(x) = x
Base.Broadcast.broadcasted(::typeof(unevaluated), x) = NotComputed(x)
Base.Broadcast.materialize(u::NotComputed) = IRON.unevaluated_value(u.x)

const Buf = Tile{Int32, Tuple{1024}}

# The design from examples/add_one.jl, which mirrors the Python IRON example that
# the reference generic.mlir was generated from.
function add_one(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

# A value that a kernel takes from a tile and calls.
struct Store end
@noinline (x::Int32)(::Store, b::Buf) = (b[1] = x; nothing)

# A struct of one field, which no constructor makes of two.
struct Halves
    x::Int16
end

# Lower `f` on its own into a `func.func` taking plain memrefs, so a test can cover
# the Julia -> MLIR translation without the surrounding design. The function has to
# be wrapped in a module before printing: MLIR's printer verifies as it goes, and
# verifying an operation that is not inside a region reads a null parent.
function lower(@nospecialize(f), @nospecialize(argtypes))
    ctx = context()
    loc = IR.Location(; context = ctx)
    types = IR.Type[memref_type(ctx, T) for T in argtypes.parameters]
    block = IR.Block(types, [loc for _ in types])
    args = IR.Value[IR.argument(block, i) for i in eachindex(types)]

    compile_kernel!(ctx, block, f, argtypes, args)
    push!(block, func.return_(IR.Value[]; location = loc))

    fn = func.func_(;
        sym_name = IR.Attribute("kernel"; context = ctx),
        function_type = IR.FunctionType(types, IR.Type[]; context = ctx),
        body = region(block),
        location = loc,
    )
    mod = IR.Module(loc)
    push!(IR.body(mod), fn)
    return string(IR.Operation(mod))
end

# A one-core design running `kernel` on two input tiles and one output tile.
function kernel_program(kernel, A, B, C; stack_size::Int = 1024)
    fa, fb, fc = ObjectFifo{A}("a"), ObjectFifo{B}("b"), ObjectFifo{C}("c")
    rt = Runtime()
    start!(rt, Worker(kernel, [consumer(fa), consumer(fb), producer(fc)]; stack_size))
    fill!(rt, producer(fa), 1)
    fill!(rt, producer(fb), 2)
    drain!(rt, consumer(fc), 3)
    return Program(npu2, rt, [A, B, C])
end

function subtracts_widened!(a::Tile{Float32, Tuple{16}}, b::Tile{BFloat16, Tuple{16}}, o::Tile{Float32, Tuple{16}})
    vstore!(vload(Vec{16, Float32}, a, 1) - Vec{16, Float32}(vload(Vec{16, BFloat16}, b, 1)), o, 1)
    return nothing
end

function shifts_right!(a::Tile{T, Tuple{N}}, b::Tile{T, Tuple{N}}, o::Tile{T, Tuple{N}}) where {T, N}
    vstore!(xor(vload(Vec{N, T}, a, 1) >> 3, vload(Vec{N, T}, b, 1) >> 1), o, 1)
    return nothing
end

# Whether `sequence` waits for the transfers of every channel in the order in which they were
# started, for all of them, and never has more buffer descriptors in use than a shim tile has.
function waits_in_order(sequence)
    outstanding = Dict{String, Vector{IRON.Transfer}}()
    in_order, most = true, 0
    for op in sequence
        if op isa IRON.Transfer
            push!(get!(() -> IRON.Transfer[], outstanding, op.endpoint.fifo.name), op)
            column = last(op.endpoint.fifo.name)
            most = max(most, sum(length(t.parts) for (name, ts) in outstanding if last(name) == column for t in ts))
        else
            queue = outstanding[op.transfer.endpoint.fifo.name]
            op isa IRON.Await && (in_order &= first(filter(t -> t.wait, queue)) === op.transfer)
            filter!(t -> t !== op.transfer, queue)
        end
    end
    return in_order && all(isempty, values(outstanding)) && most <= IRON.SHIM_DESCRIPTORS
end

# A design that adds one to every word of an object of 256 words, for host
# buffers of `n` words: the worker takes an object at a time, as many as the
# host sends.
const Words = Tile{Int32, Tuple{256}}

function add_one_words(a, b)
    for i in 1:256
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

function add_one_words_program(n; drain = true, names = ("in", "out"), kernel = add_one_words, depth = 2)
    of_in = ObjectFifo{Words}(names[1]; depth)
    of_out = ObjectFifo{Words}(names[2])
    rt = Runtime()
    start!(rt, Worker(kernel, [consumer(of_in), producer(of_out)]))
    fill!(rt, producer(of_in), 1)
    drain && drain!(rt, consumer(of_out), 2)
    return Program(npu2, rt, [Tile{Int32, Tuple{n}}, Tile{Int32, Tuple{n}}])
end

# `run_kernel`, which runs a kernel on the host.
include("jit.jl")

# The sum of two matrices, `times` times over, whose links are on one memory tile that keeps them.
function sum_of_two!(c, a, b)
    for j in 1:size(a, 2), i in 1:size(a, 1)
        c[i, j] = a[i, j] + b[i, j]
    end
    return nothing
end
const SUM_OBJECT = Tile{Int8, Tuple{16, 32}}
function two_kept_program(K, times)
    rt = Runtime()
    in, out, c = ObjectFifo{SUM_OBJECT}.(("a_in", "b_in")), ObjectFifo{SUM_OBJECT}.(("a", "b")), ObjectFifo{SUM_OBJECT}("c")
    start!(rt, Worker(sum_of_two!, [producer(c), consumer.(out)...]))
    for i in 1:2
        link!(rt, in[i] => out[i]; kept = 65536, col = 0)
        fill!(rt, producer(in[i]), i; repeat = times)
    end
    drain!(rt, consumer(c), 3)
    matrix(columns) = Tile{Int8, Tuple{16, columns}}
    return Program(npu2, rt, [matrix(K), matrix(K), matrix(K * times)])
end
