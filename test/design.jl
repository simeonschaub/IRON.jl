# Tests for designs as they are written and compiled: the types of tiles, the
# declarations of intrinsics, the module that is generated, what is rejected, and
# the designs that stay open. None of them needs an NPU.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

function add_one_program()
    of_in = ObjectFifo{Buf}("in")
    of_out = ObjectFifo{Buf}("out")
    rt = Runtime()
    start!(rt, Worker(add_one, [consumer(of_in), producer(of_out)]))
    fill!(rt, producer(of_in), 1)
    drain!(rt, consumer(of_out), 2)
    return Program(npu2, rt, [Buf, Buf])
end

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

@testset "closing designs to make room" begin
    # Designs that are not open: closing them finalizes nothing.
    unopened() = IRON.CompiledProgram(add_one_program(), UInt8[], UInt32[])
    designs = IRON.OPEN_DESIGNS
    saved = copy(designs)
    try
        empty!(designs)
        # Designs the GC has collected are skipped, also the last one.
        push!(designs, WeakRef(), WeakRef())
        @test IRON.close_oldest_design!() === nothing && isempty(designs)
        a, b = unopened(), unopened()
        push!(designs, WeakRef(), WeakRef(a), WeakRef(b))
        @test isempty(IRON.close_oldest_design!()) && [w.value for w in designs] == [b]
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

@testset "generated module round-trips" begin
    # Re-parsing the text is the closest check available without the toolchain to
    # what aie-opt does first: syntax, types and attributes must all be valid.
    # Note the aie attributes only survive because unregistered dialects are
    # allowed -- they parse as opaque and print back identically.
    mlir = generate_mlir(add_one_program())
    ctx = context()
    mod = parse(IR.Module, verifiable(mlir); context = ctx)
    @test IR.verify(IR.Operation(mod))
    @test occursin("aie.objectfifo", string(IR.Operation(mod)))
end
