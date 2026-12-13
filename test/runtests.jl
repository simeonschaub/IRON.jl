using IRON
using IRON: Tile, compile_kernel!, context, memref_type, objectfifo_type, region
using MLIR: IR
using MLIR.Dialects: func
using BFloat16s: BFloat16
using DLFP8Types: Float8_E4M3FN, Float8_E5M2
using Test

const Buf = Tile{Int32, Tuple{1024}}

function max_window!(a::Tile{Int32, Tuple{64}}, o::Tile{Int32, Tuple{64}})
    V = Vec{16, Int32}
    w = vwindow(vload(V, a, 1), vload(V, a, 17), 3)
    vstore!(max(vload(V, a, 33), w), o, 1)
    return nothing
end

# The operations whose signed and unsigned forms differ, on unsigned lanes.
function unsigned_lanes!(a::Tile{T, Tuple{128}}, o::Tile{T, Tuple{128}}) where {T}
    V = Vec{64 ÷ sizeof(T), T}
    x, y = vload(V, a, 1), vload(V, a, 65)
    vstore!(max(x, y), o, 1)
    vstore!(vselect(vlt(x, y), min(x, y), x / y), o, 65)
    o[128] = maximum(x)
    return nothing
end

function unsigned_scalars!(a::Tile{UInt32, Tuple{4}}, o::Tile{Float32, Tuple{4}})
    x, y = a[1], a[2]
    a[3] = x < y ? div(x, y) : rem(x, y)
    o[1] = Float32(x)
    a[4] = unsafe_trunc(UInt32, o[2])
    return nothing
end

function narrows_unsigned!(a::Tile{UInt32, Tuple{64}}, o::Tile{UInt8, Tuple{64}})
    vstore!(vsrs(Vec{64, UInt8}, vload(Vec{64, UInt32}, a, 1), Int32(2)), o, 1)
    return nothing
end

function narrows!(a::Tile{Int32, Tuple{64}}, o::Tile{Int8, Tuple{64}})
    vstore!(vsrs(Vec{64, Int8}, vload(Vec{64, Int32}, a, 1), Int32(2)), o, 1)
    return nothing
end

function subtracts_widened!(a::Tile{Float32, Tuple{16}}, b::Tile{BFloat16, Tuple{16}}, o::Tile{Float32, Tuple{16}})
    vstore!(vload(Vec{16, Float32}, a, 1) - Vec{16, Float32}(vload(Vec{16, BFloat16}, b, 1)), o, 1)
    return nothing
end

function window_too_far!(a::Tile{Int32, Tuple{64}})
    V = Vec{16, Int32}
    vstore!(vwindow(vload(V, a, 1), vload(V, a, 17), 17), a, 33)
    return nothing
end

# One vector past the end of a 16-element tile, which would overwrite the buffer
# after it.
function stores_past_end!(a::Tile{Int32, Tuple{16}}, b::Tile{Int32, Tuple{16}})
    vstore!(vload(Vec{16, Int32}, a, 1), b, 17)
    return nothing
end

# Reads the last 16 of a 4 x 8 tile, from column 3 on.
function loads_last_columns!(a::Tile{Int32, Tuple{4, 8}}, b::Tile{Int32, Tuple{16}})
    vstore!(vload(Vec{16, Int32}, a, 1, 5), b, 1)
    return nothing
end

function loads_from_column_zero!(a::Tile{Int32, Tuple{4, 8}}, b::Tile{Int32, Tuple{16}})
    vstore!(vload(Vec{16, Int32}, a, 1, 0), b, 1)
    return nothing
end

const OFFSET = Int32(77)
mutable_offset::Int32 = Int32(77)

function adds_const_global(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = a[i] + OFFSET
    end
    return nothing
end

function adds_mutable_global(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = a[i] + mutable_offset
    end
    return nothing
end

# Kernels shared by the matmul testsets.
function matmul!(
        a::Tile{T, Tuple{M, K}}, b::Tile{T, Tuple{K, N}}, c::Tile{T, Tuple{M, N}}
    ) where {T, M, K, N}
    for i in 1:M, j in 1:N
        acc = zero(T)
        for k in 1:K
            acc += a[i, k] * b[k, j]
        end
        c[i, j] = acc
    end
    return nothing
end

# bf16 operands widened to an f32 accumulator. `_MM_COMBOS` in
# aie/iron/kernels/linalg.py lists every type combination the accelerator can
# multiply, and (bfloat16, float32) is one of them, while f32 x f32 is not.
function matmul_mixed!(
        a::Tile{BFloat16, Tuple{M, K}}, b::Tile{BFloat16, Tuple{K, N}},
        c::Tile{Float32, Tuple{M, N}},
    ) where {M, K, N}
    for i in 1:M, j in 1:N
        acc = zero(Float32)
        for k in 1:K
            acc += Float32(a[i, k]) * Float32(b[k, j])
        end
        c[i, j] = acc
    end
    return nothing
end

# FP8 operands widened to an f32 accumulator, the split the hardware wants.
function matmul_fp8!(
        a::Tile{F, Tuple{M, K}}, b::Tile{F, Tuple{K, N}}, c::Tile{Float32, Tuple{M, N}}
    ) where {F, M, K, N}
    for i in 1:M, j in 1:N
        acc = zero(Float32)
        for k in 1:K
            acc += Float32(a[i, k]) * Float32(b[k, j])
        end
        c[i, j] = acc
    end
    return nothing
end

# One output column per vector: read the matching column of `a`, broadcast an
# element of `b`, multiply-accumulate. This is the column-major mirror of the shape
# aie::mmul has -- a tile is column-major, so the contiguous `vector.load` runs down
# a column of `a`, and the accumulator carries a whole column of `c`.
#
# The operands are widened as vectors, never as scalars: both MAC patterns require
# "widening ops in the lhs and rhs operands", so a scalar widened before the
# broadcast leaves the multiply in the accumulator's type, which no hardware
# multiplier has. `Vec{N,T}(::Vec{N,T})` emits nothing, so one kernel covers the
# same-type case too.
mac_via(::Type{T}, ::Type{Tacc}) where {T, Tacc} = Tacc
mac_via(::Type{Float8_E4M3FN}, ::Type{Float32}) = BFloat16

function matmul_vec!(
        a::Tile{T, Tuple{M, K}}, b::Tile{T, Tuple{K, N}}, c::Tile{Tacc, Tuple{M, N}}
    ) where {T, Tacc, M, K, N}
    Mid = mac_via(T, Tacc)
    for j in 1:N
        acc = zero(Vec{M, Tacc})
        for k in 1:K
            av = vload(Vec{M, T}, a, 1, k)
            bv = Vec{M, T}(b[k, j])
            acc = muladd(Vec{M, Tacc}(Vec{M, Mid}(av)), Vec{M, Tacc}(Vec{M, Mid}(bv)), acc)
        end
        vstore!(acc, c, 1, j)
    end
    return nothing
end

# Too few subscripts for the tile's rank.
function bad_rank(a::Tile{Float32, Tuple{4, 4}}, b::Tile{Float32, Tuple{4, 4}})
    for i in 1:4
        b[i, i] = a[i]
    end
    return nothing
end

# The design from examples/add_one.jl, which mirrors the Python IRON example that
# the reference generic.mlir was generated from.
function add_one(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

returns_value(a::Buf) = 1

# A call with no entry in the lowering table, to check the error rather than a
# silently wrong kernel.
@noinline unknown_op(x::Int32) = Base.inferencebarrier(x)::Int32

function calls_unknown(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = unknown_op(a[i])
    end
    return nothing
end

# A closure that is not inlined, which has to be constructed in the kernel.
function copies_through_closure(a::Buf, b::Buf)
    f = @noinline i -> (b[i] = a[i])
    for i in 1:1024
        f(i)
    end
    return nothing
end

# Calls a tile, whose type does not identify one value and so not the function
# called either.
@noinline (t::Buf)(i::Int) = (t[i] = Int32(0); nothing)

function calls_tile(a::Buf, b::Buf)
    a(1)
    return nothing
end

function breaks_early(a::Buf, b::Buf)
    for i in 1:1024
        a[i] == Int32(0) && break
        b[i] = a[i]
    end
    return nothing
end

function copies_until_zero(a::Buf, b::Buf)
    i = 1
    while a[i] != Int32(0)
        b[i] = a[i]
        i += 1
    end
    return nothing
end

# A one-core design running `kernel` on two input tiles and one output tile.
function kernel_program(kernel, A, B, C)
    fa, fb, fc = ObjectFifo{A}("a"), ObjectFifo{B}("b"), ObjectFifo{C}("c")
    rt = Runtime()
    start!(rt, Worker(kernel, [consumer(fa), consumer(fb), producer(fc)]))
    fill!(rt, producer(fa), 1)
    fill!(rt, producer(fb), 2)
    drain!(rt, consumer(fc), 3)
    return Program(npu2, rt, [A, B, C])
end

function differences!(a::Tile{T, Tuple{16}}, b::Tile{T, Tuple{16}}, c::Tile{T, Tuple{16}}) where {T}
    for i in 1:16
        c[i] = a[i] - b[i]
    end
    return nothing
end

function to_bf16!(a::Tile{Int32, Tuple{16}}, b::Tile{Int32, Tuple{16}}, c::Tile{BFloat16, Tuple{16}})
    for i in 1:16
        c[i] = BFloat16(a[i])
    end
    return nothing
end

function to_bf16_unsigned!(a::Tile{UInt32, Tuple{16}}, b::Tile{UInt32, Tuple{16}}, c::Tile{BFloat16, Tuple{16}})
    for i in 1:16
        c[i] = BFloat16(a[i])
    end
    return nothing
end

function from_bf16_unsigned!(a::Tile{UInt32, Tuple{16}}, b::Tile{UInt32, Tuple{16}}, c::Tile{BFloat16, Tuple{16}})
    for i in 1:16
        b[i] = unsafe_trunc(UInt32, c[i])
    end
    return nothing
end

function add_one_program()
    of_in = ObjectFifo{Buf}("in")
    of_out = ObjectFifo{Buf}("out")
    rt = Runtime()
    start!(rt, Worker(add_one, [consumer(of_in), producer(of_out)]))
    fill!(rt, producer(of_in), 1)
    drain!(rt, consumer(of_out), 2)
    return Program(npu2, rt, [Buf, Buf])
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

@testset "IRON.jl" begin
    @testset "tile types" begin
        ctx = context()
        @test string(memref_type(ctx, Buf)) == "memref<1024xi32>"
        # Column-major tile -> row-major memref of the reversed shape.
        @test string(memref_type(ctx, Tile{Float32, Tuple{8, 16}})) == "memref<16x8xf32>"
        @test string(objectfifo_type(ctx, Buf)) == "!aie.objectfifo<memref<1024xi32>>"
        @test size(Buf) == (1024,)
        @test eltype(Buf) === Int32
    end

    @testset "intrinsic declarations" begin
        IRON.@intrinsic test_intrinsic(x::T, ::Type{S})::S where {T, S}
        IRON.@intrinsic test_intrinsic(x::Int)::Nothing
        @test IRON.isintrinsic(test_intrinsic)
        @test IRON.isintrinsic(vload)
        @test !IRON.isintrinsic(sin)
        @test length(methods(test_intrinsic)) == 2
        @test Base.infer_return_type(test_intrinsic, Tuple{Int8, Type{Float32}}) === Float32
        # A call whose result is unused has to survive optimization.
        unused(x) = (test_intrinsic(x); x)
        @test occursin("test_intrinsic", string(only(code_typed(unused, Tuple{Int}))))
        @test_throws "@intrinsic expects" @macroexpand IRON.@intrinsic f(x)
    end

    @testset "compiled design packing" begin
        xclbin, insts = rand(UInt8, 37), rand(UInt8, 16)
        packed = IRON.pack_design(xclbin, insts)
        @test IRON.unpack_design(packed) == (xclbin, reinterpret(UInt32, insts))
        @test IRON.unpack_design(IRON.pack_design(UInt8[], UInt8[])) == (UInt8[], UInt32[])
        @test_throws "truncated" IRON.unpack_design(packed[1:20])
        @test_throws "32-bit words" IRON.unpack_design(packed[1:(end - 1)])
        @test IRON.artifact_identity("/depot/artifacts/" * "0a"^20) == "0a"^20
        @test IRON.artifact_identity("/depot/artifacts/" * "0a"^20 * "/") == "0a"^20
        @test IRON.artifact_identity("/opt/llvm-aie") === nothing
    end

    @testset "aiecc leaves no earlier outputs" begin
        # Outputs of an earlier compile in the same directory must not pass for this
        # one's when aiecc writes none.
        mktempdir() do dir
            mlir = joinpath(dir, "bad.mlir")
            write(mlir, "this is not MLIR")
            xclbin, insts = joinpath(dir, "design.xclbin"), joinpath(dir, "insts.bin")
            write(xclbin, "stale")
            write(insts, "stale")
            # The exception holds the command, environment included; it is not shown.
            failed = try
                redirect_stdio(; stdout = devnull, stderr = devnull) do
                    IRON.aiecc_compile(mlir; workdir = dir, xclbin, insts)
                end
                false
            catch
                true
            end
            @test failed
            @test !isfile(xclbin)
            @test !isfile(insts)
        end
    end

    @testset "external tools" begin
        mktempdir() do dir
            log = joinpath(dir, "tool.log")
            # A failure reports the command line and the output, and nothing of
            # the environment the command carries.
            failing = addenv(`sh -c 'echo first; echo oops >&2; exit 3'`, "IRON_TEST_SECRET" => "hunter2")
            message = try
                IRON.run_tool(failing, log)
                ""
            catch err
                sprint(showerror, err)
            end
            @test occursin("sh -c", message) && occursin("exit status 3", message)
            @test occursin("first\noops", message) && occursin(log, message)
            @test !occursin("hunter2", message) && !occursin("IRON_TEST_SECRET", message)
            @test !occursin("setenv", message)
            @test read(log, String) == "first\noops\n"
            # Only the end of a long output is shown.
            noisy = `sh -c 'seq 1 100; exit 1'`
            message = try
                IRON.run_tool(noisy, log)
                ""
            catch err
                sprint(showerror, err)
            end
            @test occursin("last 40 lines", message)
            @test occursin("\n61\n", message) && !occursin("\n60\n", message)
            @test IRON.run_tool(`true`, log) === nothing
            # A program that cannot be started is named with its arguments, and
            # neither the error nor what is shown as its cause has the
            # environment. The command carries a dummy environment only.
            unstartable(program) = setenv(`$program --flag`, "IRON_TEST_SECRET" => "hunter2")
            noexec = joinpath(dir, "noexec")
            touch(noexec)
            for (program, why) in ((joinpath(dir, "missing"), "no such file"), (noexec, "permission denied"))
                stack = try
                    IRON.run_tool(unstartable(program), log)
                    []
                catch
                    current_exceptions()
                end
                @test length(stack) == 1
                message = sprint(showerror, only(stack).exception)
                @test occursin("could not start `$program --flag`", message) && occursin(why, message)
                @test !occursin("hunter2", message) && !occursin("IRON_TEST_SECRET", message)
            end
        end
    end

    @testset "closing designs to make room" begin
        # Designs that are not open: closing them finalizes nothing.
        unopened() = IRON.CompiledProgram(add_one_program(), UInt8[], UInt32[], nothing, nothing, nothing, nothing)
        designs = IRON.OPEN_DESIGNS
        saved = copy(designs)
        try
            empty!(designs)
            # Designs the GC has collected are skipped, also the last one.
            push!(designs, WeakRef(), WeakRef())
            @test !IRON.close_oldest_design!() && isempty(designs)
            a, b = unopened(), unopened()
            push!(designs, WeakRef(), WeakRef(a), WeakRef(b))
            @test IRON.close_oldest_design!() && [w.value for w in designs] == [b]
            # A full device closes the oldest design and tries again; any other
            # error, or one with no design left to close, is passed on.
            full = ErrorException("open: hwctx: $(IRON.DEVICE_FULL)")
            @test IRON.is_device_full(full) && !IRON.is_device_full(ErrorException("busy"))
            tries = Ref(0)
            @test IRON.open_evicting(() -> (tries[] += 1) < 2 ? throw(full) : :opened) === :opened
            @test tries[] == 2 && isempty(designs)
            @test_throws "No space left" IRON.open_evicting(() -> throw(full))
            push!(designs, WeakRef(a))
            @test_throws "busy" IRON.open_evicting(() -> error("busy"))
            @test length(designs) == 1
        finally
            empty!(designs)
            append!(designs, saved)
        end
    end

    @testset "NPUArray host array" begin
        # Built over a plain host array with no device buffer behind it: this exercises
        # the Julia-side array interface and the Adapt mapping without an NPU, and
        # without ever calling into XRT (a `nothing` buffer makes the syncs no-ops).
        a = IRON.NPUArray{Int32, 2}(nothing, zeros(Int32, 2, 3))
        @test a isa IRON.AbstractGPUArray{Int32, 2}
        @test eltype(a) === Int32
        @test size(a) == (2, 3)
        @test ndims(a) == 2
        @test length(a) == 6

        # `fill!` sets every element, with the value converted to the element type.
        @test fill!(a, 7.0) === a
        @test a.data == fill(Int32(7), 2, 3)
        @test_throws InexactError fill!(a, 0.5)
        fill!(a, 0)

        # A host buffer adapts to the kernel-side Tile view it will be compiled
        # against -- the IRON analogue of CuArray -> CuDeviceArray.
        @test IRON.kernelconvert(a) === Tile{Int32, Tuple{2, 3}}

        # Scalar access is guarded off by default (assertscalar fires before the
        # buffer is touched); under @allowscalar it reaches the host mapping, the
        # syncs around it being no-ops without a device buffer.
        @test_throws Exception a[1, 1]
        @test hasmethod(getindex, Tuple{typeof(a), Int, Int})
        @test hasmethod(setindex!, Tuple{typeof(a), Int32, Int, Int})
        @allowscalar begin
            @test a[1, 1] == 0
            a[2, 3] = 7
            @test a[2, 3] == 7
            a[2, 3] = 0
        end

        # Show renders through a single host copy (the GPUArrays convention), never
        # scalar-indexing the buffer: the compact form matches the host array's, and
        # the multi-line form prefixes it with a "2×3 NPUArray{...}" summary.
        @test sprint(show, a) == sprint(show, Array(a))
        @test occursin("NPUArray", sprint(show, MIME("text/plain"), a))
        @test occursin("2×3", sprint(show, MIME("text/plain"), a))
    end

    @testset "launch arguments are checked" begin
        host(A) = IRON.NPUArray{eltype(A), ndims(A)}(nothing, A)
        p = add_one_program()
        @test IRON.check_arguments(p, (host(zeros(Int32, 1024)), host(zeros(Int32, 1024)))) === nothing
        # The shape is free: the design sees the column-major storage.
        @test IRON.check_arguments(p, (host(zeros(Int32, 32, 32)), host(zeros(Int32, 1024)))) === nothing
        @test_throws "takes 2 buffers, got 1" IRON.check_arguments(p, (host(zeros(Int32, 1024)),))
        @test_throws "buffer 2 of the design is a Tile{Int32, Tuple{1024}} (1024 elements of Int32), but the array passed for it has 1000 elements of Int32" IRON.check_arguments(
            p, (host(zeros(Int32, 1024)), host(zeros(Int32, 1000)))
        )
        @test_throws "has 1024 elements of Float32" IRON.check_arguments(
            p, (host(zeros(Float32, 1024)), host(zeros(Int32, 1024)))
        )
    end

    @testset "kernel lowering" begin
        ir = lower(add_one, Tuple{Buf, Buf})
        # The loop and the arithmetic survive as ops rather than being folded away:
        # if the load were not opaque to inference, the whole body would vanish.
        @test occursin("scf.for", ir)
        @test occursin("memref.load", ir)
        @test occursin("memref.store", ir)
        @test occursin("arith.addi", ir)

        # The add is on i32, not on the index type of the loop counter. Sharing one
        # constant between the two would be a type error, since Julia considers
        # `Int32(1)` and `1` equal but MLIR does not.
        @test occursin("arith.constant 1 : i32", ir)

        # A dead comparison, left behind by turning the loop's exit test into scf.for
        # bounds, is not emitted.
        @test !occursin("arith.cmpi", ir)
    end

    @testset "globals" begin
        ir = lower(adds_const_global, Tuple{Buf, Buf})
        @test occursin("arith.constant 77 : i32", ir)
        @test_throws "can only read constant globals" lower(adds_mutable_global, Tuple{Buf, Buf})
    end

    @testset "unsupported kernels are rejected" begin
        @test_throws "must return nothing" lower(returns_value, Tuple{Buf})
        @test_throws "no lowering registered" lower(calls_unknown, Tuple{Buf, Buf})
        @test_throws "cannot construct a var\"#copies_through_closure" lower(
            copies_through_closure, Tuple{Buf, Buf}
        )
        @test_throws "cannot compile a call of a Tile{Int32, Tuple{1024}}" lower(
            calls_tile, Tuple{Buf, Buf}
        )
        @test_throws "a loop that can exit early" lower(breaks_early, Tuple{Buf, Buf})
        @test_throws "exit test is computed in the loop" lower(copies_until_zero, Tuple{Buf, Buf})
    end

    @testset "unsupported designs are rejected" begin
        # Two workers that both produce one FIFO: its objects would have no single
        # owner, so this must not silently emit a module.
        two_producers = let rt = Runtime(), f = ObjectFifo{Buf}("in"), g = ObjectFifo{Buf}("out")
            start!(rt, Worker(add_one, [consumer(f), producer(g)]))
            start!(rt, Worker(add_one, [consumer(f), producer(g)]))
            fill!(rt, producer(f), 1)
            drain!(rt, consumer(g), 2)
            Program(npu2, rt, [Buf, Buf])
        end
        @test_throws "has 2 producers" generate_mlir(two_producers)

        # A FIFO nothing reads would stall its producer after `depth` objects.
        unread = let rt = Runtime(), f = ObjectFifo{Buf}("in"), g = ObjectFifo{Buf}("mid")
            start!(rt, Worker(add_one, [consumer(f), producer(g)]))
            fill!(rt, producer(f), 1)
            Program(npu2, rt, [Buf])
        end
        @test_throws "has no consumer" generate_mlir(unread)
    end

    @testset "generated module" begin
        mlir = generate_mlir(add_one_program())

        # Device and tiles: one core, plus one shim per host transfer.
        @test occursin("device = 8 : i32", mlir)      # npu2
        @test occursin("tile_type = 0 : i32", mlir)   # CoreTile
        @test count("tile_type = 2 : i32", mlir) == 2 # two ShimNOCTiles

        # Both FIFOs exist, and the core sees `in` as a consumer (port 1) and `out`
        # as a producer (port 0).
        @test occursin("sym_name = \"in\"", mlir)
        @test occursin("sym_name = \"out\"", mlir)
        @test occursin("objFifo_name = @in, port = 1 : i32", mlir)
        @test occursin("objFifo_name = @out, port = 0 : i32", mlir)

        # The drained task issues a token and is awaited; the filled one is freed.
        @test occursin("alloc = @out, issue_token = true", mlir)
        @test occursin("aiex.dma_await_task", mlir)
        @test occursin("aiex.dma_free_task", mlir)

        # The kernel is inlined into the core rather than called.
        @test occursin("aie.core", mlir)
        @test occursin("memref.load", mlir)
    end

    @testset "matmul over element types" begin
        # One generic kernel, instantiated per element type: the arithmetic op and
        # its MLIR type follow the tile's element type with no per-type code.
        cases = (
            Int32 => ("arith.muli", "arith.addi", "i32"),
            Float16 => ("arith.mulf", "arith.addf", "f16"),
            BFloat16 => ("arith.mulf", "arith.addf", "bf16"),
            Float32 => ("arith.mulf", "arith.addf", "f32"),
            Float64 => ("arith.mulf", "arith.addf", "f64"),
        )
        for (T, (mul, add, mlir_ty)) in cases
            S = Tile{T, Tuple{4, 4}}
            ir = lower(matmul!, Tuple{S, S, S})
            @test occursin("memref<4x4x$mlir_ty>", ir)
            @test occursin("$mul %", ir)
            @test occursin("$add %", ir)
            # The accumulator is carried by the k loop rather than through memory.
            @test occursin(Regex("scf\\.for.*iter_args.*-> \\($mlir_ty"), ir)
        end
    end

    @testset "scalar floats on a core" begin
        # The core compiler's own f32 add and subtract are not correctly rounded,
        # and its f32 -> bf16 and f16 conversions are wrong; a core calls
        # compiler-rt for them instead.
        S(T) = Tile{T, Tuple{4, 4}}
        f32 = generate_mlir(kernel_program(matmul!, S(Float32), S(Float32), S(Float32)))
        @test occursin(r"\"func\.call\"\(%\w+, %\w+\) <\{callee = @__addsf3\}> : \(f32, f32\) -> f32", f32)
        @test occursin("func.func private @__addsf3(f32, f32) -> f32", f32)
        # Peano calls compiler-rt for the multiply itself.
        @test occursin(r"arith\.mulf .* : f32", f32)
        @test !occursin("arith.addf", f32)
        @test !occursin("iron.external_call", f32)

        # bf16 and f16 are computed in f32 and rounded once to the narrow type.
        bf16 = generate_mlir(kernel_program(matmul!, S(BFloat16), S(BFloat16), S(BFloat16)))
        @test occursin(r"arith\.extf .* : bf16 to f32", bf16)
        @test occursin(r"arith\.mulf .* : f32", bf16)
        @test occursin("callee = @__truncsfbf2}> : (f32) -> bf16", bf16)
        @test !occursin(r"arith\.(add|mul)f .* : bf16", bf16)
        f16 = generate_mlir(kernel_program(matmul!, S(Float16), S(Float16), S(Float16)))
        @test occursin("callee = @__extendhfsf2}> : (f16) -> f32", f16)
        @test occursin("callee = @__truncsfhf2}> : (f32) -> f16", f16)
        @test !occursin("arith.extf", f16)
        @test occursin("func.func private @__extendhfsf2(f16) -> f32", f16)

        V(T) = Tile{T, Tuple{16}}
        @test occursin("callee = @__subsf3", generate_mlir(kernel_program(differences!, V(Float32), V(Float32), V(Float32))))
        # f64 is all compiler-rt calls in the core compiler already.
        @test occursin(r"arith\.subf .* : f64", generate_mlir(kernel_program(differences!, V(Float64), V(Float64), V(Float64))))
        @test_throws "cannot convert Int32 to BFloat16 on a core" generate_mlir(
            kernel_program(to_bf16!, V(Int32), V(Int32), V(BFloat16))
        )
        @test_throws "cannot convert UInt32 to BFloat16 on a core" generate_mlir(
            kernel_program(to_bf16_unsigned!, V(UInt32), V(UInt32), V(BFloat16))
        )
        # From bf16 to an unsigned integer: widened exactly, then converted.
        unsigned = generate_mlir(kernel_program(from_bf16_unsigned!, V(UInt32), V(UInt32), V(BFloat16)))
        @test occursin(r"arith\.extf .* : bf16 to f32", unsigned)
        @test occursin(r"arith\.fptoui .* : f32 to i32", unsigned)
        @test !occursin(r"arith\.fptoui .* : bf16", unsigned)

        # A kernel compiled for the host keeps `arith`.
        @test occursin(r"arith\.addf .* : f32", lower(matmul!, Tuple{S(Float32), S(Float32), S(Float32)}))
    end

    @testset "multi-dimensional indexing" begin
        ir = lower(
            matmul!, Tuple{
                Tile{Float32, Tuple{4, 8}}, Tile{Float32, Tuple{8, 2}}, Tile{Float32, Tuple{4, 2}},
            }
        )
        # Two subscripts per access, and the non-square shapes stay distinct. The
        # memref shapes are the tile shapes reversed: a column-major tile lowers to
        # the row-major memref of the reversed extents.
        @test occursin(r"memref\.load %\w+\[%\w+, %\w+\] : memref<8x4xf32>", ir)
        @test occursin(r"memref\.load %\w+\[%\w+, %\w+\] : memref<2x8xf32>", ir)
        # The stored value is `%N#0`: the accumulator comes out of the k loop, which
        # carries more than one result.
        @test occursin(r"memref\.store %[\w#]+, %\w+\[%\w+, %\w+\] : memref<2x4xf32>", ir)

        @test_throws "takes 2 subscripts, got 1" lower(
            bad_rank, Tuple{Tile{Float32, Tuple{4, 4}}, Tile{Float32, Tuple{4, 4}}}
        )
    end

    @testset "FP8 formats" begin
        ctx = context()
        @test string(IRON.mlir_eltype(ctx, Float8_E4M3FN)) == "f8E4M3FN"
        @test string(IRON.mlir_eltype(ctx, Float8_E5M2)) == "f8E5M2"

        for F in (Float8_E4M3FN, Float8_E5M2)
            ir = lower(
                matmul_fp8!, Tuple{
                    Tile{F, Tuple{2, 2}}, Tile{F, Tuple{2, 2}}, Tile{Float32, Tuple{2, 2}},
                }
            )
            mlir_ty = string(IRON.mlir_eltype(ctx, F))
            @test occursin("memref<2x2x$mlir_ty>", ir)

            # Each operand widens in exactly one op. Without the overlay method
            # table, inference sees the package's software conversion instead and
            # buries this under a few hundred integer ops.
            @test count("arith.extf", ir) == 2
            @test occursin("arith.extf %", ir)
            @test occursin(" $mlir_ty to f32", ir)
            @test !occursin("arith.bitcast", ir)

            # FP8 is storage only: the arithmetic happens in f32.
            @test occursin("arith.mulf %", ir)
            @test occursin(": f32", ir)
        end
    end

    @testset "kernels compute the right answer" begin
        include("jit.jl")

        # add_one, run rather than read.
        a = Int32.(1:1024)
        b = zeros(Int32, 1024)
        run_kernel(add_one, Tuple{Buf, Buf}, a, b)
        @test b == a .+ Int32(1)

        # matmul: asymmetric operands, neither one the identity, so a transposed
        # tile or a swapped operand pair changes the answer. Exact in f32.
        S = Tile{Float32, Tuple{8, 8}}
        x = Float32[10i + j for i in 1:8, j in 1:8]
        y = Float32[i - 2j for i in 1:8, j in 1:8]
        z = zeros(Float32, 8, 8)
        run_kernel(matmul!, Tuple{S, S, S}, x, y, z)
        @test z == x * y

        # Non-square, so a swapped pair of subscripts cannot go unnoticed.
        A, B, C = Tile{Float32, Tuple{4, 8}}, Tile{Float32, Tuple{8, 2}}, Tile{Float32, Tuple{4, 2}}
        x = Float32[i + 2j for i in 1:4, j in 1:8]
        y = Float32[3i - j for i in 1:8, j in 1:2]
        z = zeros(Float32, 4, 2)
        run_kernel(matmul!, Tuple{A, B, C}, x, y, z)
        @test z == x * y

        # bf16 operands into an f32 accumulator: the mixed precision the hardware
        # multiplies. Every value is a small integer, exact in bf16 and in f32.
        Abf = Tile{BFloat16, Tuple{4, 4}}
        Cf = Tile{Float32, Tuple{4, 4}}
        p = BFloat16[i + j for i in 1:4, j in 1:4]
        q = BFloat16[i - 2j for i in 1:4, j in 1:4]
        r = zeros(Float32, 4, 4)
        run_kernel(matmul_mixed!, Tuple{Abf, Abf, Cf}, p, q, r)
        @test r == Float32.(p) * Float32.(q)
    end

    @testset "vector max and window" begin
        ir = lower(max_window!, Tuple{Tile{Int32, Tuple{64}}, Tile{Int32, Tuple{64}}})
        @test occursin(r"arith\.maxsi .*vector<16xi32>", ir)
        # Three lanes of i32 are twelve bytes.
        @test occursin("arith.constant 12 : i32", ir)
        @test occursin("aievec.shift", ir)
        @test_throws "outside 0:16" lower(window_too_far!, Tuple{Tile{Int32, Tuple{64}}})
    end

    @testset "vector accesses stay in the tile" begin
        T16 = Tile{Int32, Tuple{16}}
        T48 = Tile{Int32, Tuple{4, 8}}
        @test_throws "covers elements 17 to 32, outside the tile's 16" lower(
            stores_past_end!, Tuple{T16, T16}
        )
        @test occursin("vector.load", lower(loads_last_columns!, Tuple{T48, T16}))
        @test_throws "covers elements -3 to 12" lower(loads_from_column_zero!, Tuple{T48, T16})
    end

    @testset "unsigned lanes and scalars" begin
        # Integers are signless in MLIR: each operation says how it reads them.
        ir = lower(unsigned_lanes!, Tuple{Tile{UInt16, Tuple{128}}, Tile{UInt16, Tuple{128}}})
        @test occursin(r"arith\.maxui .*vector<32xi16>", ir)
        @test occursin(r"arith\.minui .*vector<32xi16>", ir)
        @test occursin(r"arith\.divui .*vector<32xi16>", ir)
        @test occursin(r"arith\.cmpi ult, .*vector<32xi16>", ir)
        # The vector unit's reduction is signed: unsigned lanes are reduced with
        # their top bits flipped.
        @test occursin(r"arith\.xori .*vector<32xi16>", ir)
        @test occursin(r"vector\.reduction <maxsi>, .*vector<32xi16>", ir)
        @test occursin(r"arith\.xori .*: i16", ir)
        @test !occursin(r"arith\.(maxsi|minsi|divsi)|<maxui>|cmpi slt", ir)
        signed = lower(unsigned_lanes!, Tuple{Tile{Int16, Tuple{128}}, Tile{Int16, Tuple{128}}})
        @test occursin(r"arith\.maxsi .*vector<32xi16>", signed)
        @test occursin(r"vector\.reduction <maxsi>, .*vector<32xi16>", signed)
        @test !occursin("arith.xori", signed)
        @test occursin(r"arith\.cmpi slt, .*vector<32xi16>", signed)
        @test_throws "8-bit lanes compare as signed only" lower(
            unsigned_lanes!, Tuple{Tile{UInt8, Tuple{128}}, Tile{UInt8, Tuple{128}}}
        )
        @test_throws "narrows signed integers" lower(
            narrows_unsigned!, Tuple{Tile{UInt32, Tuple{64}}, Tile{UInt8, Tuple{64}}}
        )
        # A kernel compiled on its own narrows without setting the core up.
        @test occursin("aievec.srs", lower(narrows!, Tuple{Tile{Int32, Tuple{64}}, Tile{Int8, Tuple{64}}}))
        scalar = lower(unsigned_scalars!, Tuple{Tile{UInt32, Tuple{4}}, Tile{Float32, Tuple{4}}})
        @test occursin("arith.cmpi ult", scalar)
        @test occursin("arith.divui", scalar) && occursin("arith.remui", scalar)
        @test occursin("arith.uitofp", scalar) && occursin("arith.fptoui", scalar)
        @test !occursin(r"arith\.(divsi|remsi|sitofp|fptosi)|cmpi slt", scalar)
    end

    @testset "subtracting a widened vector" begin
        # A zero is added to the widened subtrahend, so that mlir-aie 1.5.0 does
        # not swap the operands of the subtraction (Xilinx/mlir-aie#4187).
        ir = lower(subtracts_widened!, Tuple{Tile{Float32, Tuple{16}}, Tile{BFloat16, Tuple{16}}, Tile{Float32, Tuple{16}}})
        a = match(r"(%\w+) = vector\.load %arg0", ir)[1]
        wide = match(r"(%\w+) = arith\.extf %\w+ : vector<16xbf16> to vector<16xf32>", ir)[1]
        zero = match(r"(%\w+) = vector\.broadcast %\w+ : f32 to vector<16xf32>", ir)[1]
        sum = match(Regex("(%\\w+) = arith\\.addf $wide, $zero : vector<16xf32>"), ir)
        @test sum !== nothing
        @test occursin("arith.subf $a, $(sum[1]) : vector<16xf32>", ir)
        @test occursin("arith.constant 0.000000e+00 : f32", ir)
    end

    @testset "vector kernels" begin
        # 16 lanes: convert-vector-to-aievec lowers vector.fma only for f32 at 16
        # lanes and bf16 at 16 or 32, matching AIE2's 512-bit vector registers.
        S = Tile{Float32, Tuple{16, 16}}
        ir = lower(matmul_vec!, Tuple{S, S, S})

        # The vector dialect is what convert-vector-to-aievec ingests; these four
        # ops are the whole interface to the AIE vector unit.
        @test occursin("vector.broadcast %", ir)
        @test occursin(r"vector\.load .*vector<16xf32>", ir)
        @test occursin(r"vector\.fma .*: vector<16xf32>", ir)
        @test occursin(r"vector\.store .*vector<16xf32>", ir)

        # The accumulator stays in a vector register across the k loop.
        @test occursin(r"scf\.for.*iter_args.*-> \(vector<16xf32>", ir)

        # They must be registered ops, not unregistered ones that happen to print:
        # the generic form is the tell, and it reaches aiecc as something no
        # pattern matches.
        @test !occursin("\"vector.fma\"", ir)

        # bf16 in, f32 accumulator: both fma operands must come from an extf on
        # bf16 or aiecc refuses to legalize the vector.fma.
        A = Tile{BFloat16, Tuple{16, 16}}
        C = Tile{Float32, Tuple{16, 16}}
        bf = lower(matmul_vec!, Tuple{A, A, C})
        @test occursin(r"vector\.load .*memref<16x16xbf16>, vector<16xbf16>", bf)
        @test count("arith.extf", bf) == 2
        @test occursin("arith.extf %16 : vector<16xbf16> to vector<16xf32>", bf) ||
            occursin(r"arith\.extf .*: vector<16xbf16> to vector<16xf32>", bf)
        @test occursin(r"vector\.fma .*: vector<16xf32>", bf)
        @test occursin(r"vector\.store .*vector<16xf32>", bf)

        # vector.fma is floating-point only, so integers spell the MAC out.
        I = Tile{Int32, Tuple{16, 16}}
        int_ir = lower(matmul_vec!, Tuple{I, I, I})
        @test !occursin("vector.fma", int_ir)
        @test occursin(r"arith\.muli .*: vector<16xi32>", int_ir)
        @test occursin(r"arith\.addi .*: vector<16xi32>", int_ir)

        # i16 -> i32 widens as vectors. Widening the scalar before the broadcast
        # would leave an i32 multiply, which no pattern matches and peano rejects
        # with "unable to legalize <16 x s32> G_MUL".
        I16 = Tile{Int16, Tuple{16, 16}}
        I32 = Tile{Int32, Tuple{16, 16}}
        mixed = lower(matmul_vec!, Tuple{I16, I16, I32})
        @test occursin(r"vector\.broadcast .*: i16 to vector<16xi16>", mixed)
        @test count("arith.extsi", mixed) == 2
        @test occursin(r"arith\.extsi .*: vector<16xi16> to vector<16xi32>", mixed)
        @test !occursin(r"arith\.extsi %\w+ : i16 to i32", mixed)

        # Narrowing an integer vector wraps, as one truncation.
        narrowed = lower(Tuple{I32, I16}) do a, c
            vstore!(vconvert(Vec{16, Int16}, vload(Vec{16, Int32}, a, 1, 1)), c, 1, 1)
        end
        @test occursin(r"arith\.trunci .*: vector<16xi32> to vector<16xi16>", narrowed)

        # FP8 goes through bf16, since the f32 fma wants operands extended from it.
        F = Tile{Float8_E4M3FN, Tuple{16, 16}}
        fp8 = lower(matmul_vec!, Tuple{F, F, C})
        @test occursin(r"arith\.extf .*: vector<16xf8E4M3FN> to vector<16xbf16>", fp8)
        @test occursin(r"arith\.extf .*: vector<16xbf16> to vector<16xf32>", fp8)
        @test occursin(r"vector\.fma .*: vector<16xf32>", fp8)
    end

    @testset "vector kernels compute the right answer" begin
        # Run it, rather than trust that vector.fma means what it reads like.
        S = Tile{Float32, Tuple{16, 16}}
        x = Float32[10i + j for i in 1:16, j in 1:16]
        y = Float32[i - 2j for i in 1:16, j in 1:16]
        z = zeros(Float32, 16, 16)
        run_kernel(matmul_vec!, Tuple{S, S, S}, x, y, z)
        @test z == x * y

        I = Tile{Int32, Tuple{16, 16}}
        p = Int32[10i + j for i in 1:16, j in 1:16]
        q = Int32[i - 2j for i in 1:16, j in 1:16]
        r = zeros(Int32, 16, 16)
        run_kernel(matmul_vec!, Tuple{I, I, I}, p, q, r)
        @test r == p * q

        # The bf16 -> f32 kernel: values are small integers, exact in bf16.
        A = Tile{BFloat16, Tuple{16, 16}}
        C = Tile{Float32, Tuple{16, 16}}
        u = BFloat16[(i + j) % 7 for i in 1:16, j in 1:16]
        v = BFloat16[(i - 2j) % 5 for i in 1:16, j in 1:16]
        w = zeros(Float32, 16, 16)
        run_kernel(matmul_vec!, Tuple{A, A, C}, u, v, w)
        @test w == Float32.(u) * Float32.(v)

        # The FP8 vector kernel is checked as MLIR above but cannot be run here:
        # lowering `vector<16xf8E4M3FN>` to LLVM asks x86's DataLayout for the
        # alignment of an FP8 vector, which it has no answer for, and MLIR 18
        # crashes rather than reporting it. The scalar FP8 kernels below do run.
    end

    @testset "generated module round-trips" begin
        # Re-parsing the text is the closest check available without the toolchain to
        # what aie-opt does first: syntax, types and attributes must all be valid.
        # Note the aie attributes only survive because unregistered dialects are
        # allowed -- they parse as opaque and print back identically.
        mlir = generate_mlir(add_one_program())
        ctx = context()
        mod = parse(IR.Module, mlir; context = ctx)
        @test IR.verify(IR.Operation(mod))
        @test occursin("aie.objectfifo", string(IR.Operation(mod)))
    end

    include("dataflow.jl")
    include("linalg.jl")
end
