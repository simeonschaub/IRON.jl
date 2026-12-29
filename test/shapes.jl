# Tests for designs that run runtime sequences other than their own: making the
# instructions of a sequence for a compiled design, what a build says of a design
# that is too large, what Peano makes of the code of a core, and the buffer
# descriptors of the transfers of a sequence.
# The host-side checks need neither the toolchain nor an NPU; the ones that
# build a design run aiecc.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")
@isdefined(OnElements) || include("core_functions.jl")

using IRON:
    splice_sequence, generate_sequence,
    Descriptors, issue!, ready!, retire!, shim_columns,
    AccessPattern, positions

# A design of one core whose code is about twice its program memory. The
# constant makes it another design every time the tests run.
const OverflowBuf = Tile{Int32, Tuple{1024}}
const OVERFLOW_SALT = rand(Int32)
function too_much_code!(a::OverflowBuf, b::OverflowBuf)
    Base.Cartesian.@nexprs 6 j -> begin
        for r in 1:a[j]
            Base.Cartesian.@nexprs 100 i ->
            (b[100 * (j - 1) + i] = a[i + r] * Int32(2 * i + j) + a[900 - i] * OVERFLOW_SALT)
        end
    end
    return nothing
end
function too_much_code_program()
    of_in = ObjectFifo{OverflowBuf}("in")
    of_out = ObjectFifo{OverflowBuf}("out")
    rt = Runtime()
    start!(rt, Worker(too_much_code!, [consumer(of_in), producer(of_out)]))
    fill!(rt, producer(of_in), 1)
    drain!(rt, consumer(of_out), 2)
    return Program(npu2, rt, [OverflowBuf, OverflowBuf])
end

# A program whose core keeps 32 vectors at a time, more than its registers hold, on a stack of 64 bytes.
function many_vectors!(a::OverflowBuf, b::OverflowBuf)
    v = ntuple(i -> IRON.vload(IRON.Vec{16, Int32}, a, 16 * (i - 1) + 1), Val(32))
    Base.Cartesian.@nexprs 32 i -> IRON.vstore!(v[33 - i] + v[i] * v[(5 * i) % 32 + 1], b, 16 * (i - 1) + 1)
    b[1000] = OVERFLOW_SALT
    return nothing
end
function short_of_stack_program()
    of_in = ObjectFifo{OverflowBuf}("in")
    of_out = ObjectFifo{OverflowBuf}("out")
    rt = Runtime()
    start!(rt, Worker(many_vectors!, [consumer(of_in), producer(of_out)]; stack_size = 64))
    fill!(rt, producer(of_in), 1)
    drain!(rt, consumer(of_out), 2)
    return Program(npu2, rt, [OverflowBuf, OverflowBuf])
end

# The steps of a runtime sequence as symbols, with the FIFO of each transfer.
function steps(rt::Runtime)
    return map(rt.sequence) do step
        step isa IRON.Transfer ? (:start, step.endpoint.fifo.name) :
            (step isa IRON.Await ? :await : :free, step.transfer.endpoint.fifo.name)
    end
end

@testset "the mode that a narrowing instruction finds" begin
    # A `vsrs.4x` reads lanes of 32 bits here and a `vsrs.2x` lanes of 64, each under a
    # mode that is set before it. Peano builds before 22.0.0+3 set the one for the next `>>`
    # too early, and the narrowing before it then gave other numbers.
    A = Tile{Int32, Tuple{256}}
    code = assembly(kernel_program(shifts_and_limits!, A, A, Tile{Int8, Tuple{256}}; stack_size = 4096))
    mode, found = nothing, Tuple{String, String}[]
    for line in eachsplit(code, '\n')
        narrowing = match(r"\bvsrs\.(\dx)", line)
        narrowing === nothing || push!(found, (narrowing[1], mode))
        set = match(r"\bcrsrsmode, #(\d)", line)
        set === nothing || (mode = set[1])
    end
    @test Set(found) == Set([("4x", "0"), ("2x", "1")])
end

# A product of tiles that a core puts in block floating point.
function block_product_of_tiles!(y, a, b)
    r, c, tiles = IRON.NPUTile.bid(1), IRON.NPUTile.bid(2), (16, 16)
    A = IRON.NPUTile.bfp16(IRON.NPUTile.load(a, (r, 1), tiles); dims = 2)
    B = IRON.NPUTile.bfp16(IRON.NPUTile.load(b, (1, c), tiles); dims = 1)
    IRON.NPUTile.store(y, (r, c), A * B)
    return nothing
end

@testset "how a core stores block floating point" begin
    # In two instructions, one that converts and one that stores: Peano may place the ones that
    # do both where they lose a store of 8 or 16 bits (see `store_bfp16!`).
    array(T) = IRON.NPUTile.TileArray{T, 2}
    kernel = IRON.tile_kernel(block_product_of_tiles!, Tuple{array(Float32), array(BFloat16), array(BFloat16)})
    code = assembly(IRON.canonical_program(IRON.kernels_design([kernel])))
    @test occursin("vst.push.576", code) && !occursin(r"vst\.(push\.576|flush\.512)\.conv", code)
end

@testset "builds and transfers of a design" begin
    @testset "designs too large for a core" begin
        # What `aiecc` and the linker say of such a core, of which the one that
        # is over by the most is reported.
        mktempdir() do dir
            log = joinpath(dir, "aiecc.log")
            @test IRON.program_overflow(log) === nothing
            write(log, "aiecc: (20/47) objects_{0}.o (96 inputs) took 1572 ms\n")
            @test IRON.program_overflow(log) === nothing
            write(
                log, """
                ld.lld: error: section '.text' will not fit in region 'program': overflowed by 320 bytes
                aiecc: core main_core_1_5: its code exceeds the tile's program memory. That region covers all of it.
                aiecc: '/peano/bin/ld.lld' failed:
                ld.lld: error: section '.text' will not fit in region 'program': overflowed by 1856 bytes
                aiecc: core main_core_0_2: its code exceeds the tile's program memory. That region covers all of it.
                aiecc: core main_core_0_3: its code exceeds the tile's program memory.
                """
            )
            found = IRON.program_overflow(log)
            @test found == IRON.ProgramOverflow("main_core_0_2", 1856)
            @test occursin("core main_core_0_2 is 1856 bytes larger than the program memory", sprint(showerror, found))
            @test IRON.unpack_overflow(IRON.pack_overflow(found)) == found
            unsized = IRON.ProgramOverflow("main_core_0_3", nothing)
            @test IRON.unpack_overflow(IRON.pack_overflow(unsized)) == unsized
            @test occursin("core main_core_0_3 is larger than the program memory", sprint(showerror, unsized))
        end

        # A build that fails for it throws a `ProgramOverflow`, and the on-disk
        # cache keeps that under the design's key: the next `compile` of the
        # design, in any session, throws it without running `aiecc`, which
        # would write its log. This needs aiecc and Peano, not an NPU. The
        # design differs from run to run, so that each run builds it.
        program = too_much_code_program()
        function overflow_of(; kwargs...)
            dir = mktempdir()
            err = try
                quiet(() -> IRON.compile(program; workdir = dir, kwargs...))
                nothing
            catch err
                err
            end
            return err, isfile(joinpath(dir, "aiecc.log"))
        end
        # Nothing is kept of a build that is not cached.
        err, built = overflow_of(; cache = false)
        @test err isa IRON.ProgramOverflow && err.core == "main_core_0_2" && err.bytes > 0 && built
        first_err, built = overflow_of()
        @test first_err == err && built
        @test overflow_of() == (err, false)
        @test overflow_of(; checkpoint = true) == (err, false)

        # The same for a core that needs more stack than it has.
        program = short_of_stack_program()
        err, built = overflow_of(; cache = false)
        @test err isa IRON.StackShortfall && err.needed > err.given == 64 && built
        @test occursin("needs $(err.needed) bytes of stack and has 64", sprint(showerror, err))
        @test overflow_of() == (err, true)
        @test overflow_of() == (err, false)
        @test overflow_of(; checkpoint = true) == (err, false)
    end

    @testset "buffer descriptors of a shim tile" begin
        words = ObjectFifo{Words}("in")
        other = ObjectFifo{Words}("other")
        out = ObjectFifo{Words}("out")
        part = [1 => nothing]
        # Without the placement nothing is counted, and transfers are retired
        # when the sequence says.
        rt = Runtime()
        d = Descriptors(nothing)
        ts = [issue!(d, rt, producer(words), repeat(part, 6)) for _ in 1:4]
        @test count(==((:start, "in")), steps(rt)) == 4 && length(rt.sequence) == 4
        retire!(d, rt, ts[1])
        retire!(d, rt, ts[1])
        @test steps(rt)[end] == (:await, "in") && length(rt.sequence) == 5

        # With it, a transfer that does not fit waits for the oldest ones on its
        # tile that are ready, those that complete early first.
        rt = Runtime()
        d = Descriptors(Dict("in" => 0, "out" => 0, "other" => 1))
        late = issue!(d, rt, consumer(out), repeat(part, 6))
        early = issue!(d, rt, producer(words), repeat(part, 6); early = true)
        elsewhere = issue!(d, rt, producer(other), repeat(part, 12))
        unwaited = issue!(d, rt, producer(words), repeat(part, 4); wait = false)
        @test d.used == Dict(0 => 16, 1 => 12)
        # Nothing on the tile is ready.
        @test_throws "cannot wait for yet" issue!(d, rt, producer(words), part)
        ready!(d, [late, early, unwaited])
        issue!(d, rt, producer(words), part)
        @test steps(rt)[(end - 1):end] == [(:await, "in"), (:start, "in")]
        @test d.used[0] == 11
        # A transfer that was awaited to make room is not awaited again.
        n = length(rt.sequence)
        retire!(d, rt, early)
        @test length(rt.sequence) == n
        # Then the oldest in order, and one without a token is freed.
        issue!(d, rt, producer(words), repeat(part, 9))
        @test steps(rt)[(end - 1):end] == [(:await, "out"), (:start, "in")]
        issue!(d, rt, producer(words), repeat(part, 5))
        @test steps(rt)[(end - 1):end] == [(:free, "in"), (:start, "in")]
        @test_throws "has no shim tile" issue!(d, rt, producer(ObjectFifo{Words}("unplaced")), part)

        design = """
            aie.shim_dma_allocation @a_in1__shim_alloc(%shim_noc_tile_5_0, MM2S, 0) loc(#loc1)
            aie.shim_dma_allocation @c_out1(%shim_noc_tile_0_0, S2MM, 1)
        """
        @test shim_columns(design) == Dict("a_in1" => 5, "c_out1" => 0)
        @test_throws "not understood" shim_columns("aie.shim_dma_allocation @x(%tile, MM2S, 0)")
    end

    @testset "patterns that write an element again" begin
        # Three tiles of 4 columns of 2 rows, written 3 columns apart into rows
        # 3:4 of a 4-row buffer: an element is visited once per tile over it.
        p = AccessPattern(2, [(3, 12), (4, 4), (2, 1)])
        @test IRON.access_pattern(p, (4, 10)) === p
        @test positions(p)[1:8] == [2, 3, 6, 7, 10, 11, 14, 15]
        @test positions(p)[9:10] == [14, 15]
        @test_throws "reaches element 39" IRON.access_pattern(p, (4, 9))
        @test_throws "walks every dimension forwards" IRON.access_pattern(AccessPattern(0, [(2, 0)]), (4, 4))
    end
end
