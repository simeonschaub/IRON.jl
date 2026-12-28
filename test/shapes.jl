# Tests for designs that run runtime sequences other than their own: making the
# instructions of a sequence for a compiled design, what a build says of a design
# that is too large, and the buffer descriptors of the transfers of a sequence.
# The host-side checks need neither the toolchain nor an NPU; the ones that
# build a design run aiecc.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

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

# Peano compiles these cases to a jump to an address from a table. The number of
# the type makes it another design every time the tests run.
struct EightCases{K} end
function (::EightCases{K})(a, o) where {K}
    for i in 1:16
        x = a[i]
        o[i] = x == 0 ? K : x == 1 ? x * a[16] : x == 2 ? a[3] - K : x == 3 ? a[4] * Int32(7) :
            x == 4 ? xor(a[5], K) : x == 5 ? a[6] << 3 : x == 6 ? a[7] + a[8] : x == 7 ? a[9] & K : x
    end
    return nothing
end

@testset "a design is built again for what its checks find" begin
    again, locks, modes = IRON.flags_to_add, IRON.LOCK_FLAGS, IRON.MODE_FLAGS
    both = [locks; modes]
    wrong, unknown = (; message = "wrong mode", wrong = true), (; message = "unknown mode", wrong = false)
    @test isempty(again(String[], nothing, nothing, nothing))
    @test again(String[], "close", nothing, nothing) == locks
    @test again(String[], nothing, wrong, nothing) == again(String[], nothing, unknown, nothing) == modes
    # Code that cannot be followed can have either fault.
    @test again(String[], "close", wrong, nothing) == again(String[], nothing, nothing, "jump") == both
    @test again(locks, "close", wrong, nothing) == again(locks, nothing, nothing, "jump") == modes
    # After that, only what is known to be wrong is an error.
    @test isempty(again(both, nothing, unknown, "jump"))
    @test_throws IRON.CloseLocks("close") again(locks, "close", nothing, nothing)
    @test_throws IRON.CloseLocks("close") again(both, "close", unknown, nothing)
    @test_throws IRON.CloseLocks("close; also, wrong mode") again(both, "close", wrong, nothing)
    @test_throws IRON.WrongModes("wrong mode") again(modes, nothing, wrong, nothing)

    # A core whose code cannot be followed is built twice, and that is kept.
    T = Tile{Int32, Tuple{16}}
    fa, fo = ObjectFifo{T}("a"), ObjectFifo{T}("o")
    rt = Runtime()
    start!(rt, Worker(EightCases{rand(Int32)}(), [consumer(fa), producer(fo)]))
    fill!(rt, producer(fa), 1)
    drain!(rt, consumer(fo), 2)
    program = Program(npu2, rt, [T, T])
    built(dir) = redirect_stdio(() -> IRON.compile(program; workdir = dir); stdout = devnull, stderr = devnull)
    mktempdir() do dir
        logger = Test.TestLogger(; min_level = Base.CoreLogging.Debug)
        first_build = Base.CoreLogging.with_logger(() -> built(dir), logger)
        found = filter(log -> log.message == "IRON: building the design again", logger.logs)
        @test [log.kwargs[:more] for log in found] == [both]
        @test occursin("goes to an address from a register", only(found).kwargs[:unfollowed])
        @test IRON.unfollowed_jumps_message(dir) !== nothing && IRON.close_locks_message(dir) === nothing
        mktempdir() do other
            @test built(other).xclbin == first_build.xclbin && !isfile(joinpath(other, "aiecc.log"))
        end
    end
end

@testset "the distance of lock instructions" begin
    close(assembly) = [(p.cycles, p.first, p.second) for p in IRON.close_locks(assembly)]
    nops(n) = "\tnop\t\n"^n
    # In a row, in one block, and with other parts in the bundles.
    @test close("\trel\t#50, r1\n$(nops(2))\tmova\tr0, #1;\t\tacq\t#51, r0\n") == [(3, "rel #50", "acq #51")]
    @test isempty(close("\trel\t#50, r1\n$(nops(3))\tacq\t#51, r0\n"))
    # From the delay slots of a branch back to the loop's header, which is one
    # bundle long here, and not past a branch that is always taken.
    loop(slots) = """
    core:
    // %bb.0:
    \tnop\t
    .LBB0_1:                                // =>This Loop Header: Depth=1
    \tnop\t
    .LBB0_2:
    \tacq\t#51, r9
    $(nops(8))\tj\t#.LBB0_1
    $(slots)\tacq\t#48, r9
    """
    @test close(loop("$(nops(2))\trel\t#50, r1\n$(nops(2))")) == [] # four cycles
    @test close(loop("$(nops(3))\trel\t#50, r1\n$(nops(1))")) == [(3, "rel #50", "acq #51")]
    @test close(replace(loop("$(nops(3))\trel\t#50, r1\n$(nops(1))"), "\tj\t#" => "\tjnz\tr2, #")) ==
        [(2, "rel #50", "acq #48"), (3, "rel #50", "acq #51")]
    # From the last bundle of a hardware loop, which has the label of its end, to
    # the first.
    hardware = """
    \tmovxm\tls, #.LBB0_1
    \tmovxm\tle, #.L_LEnd0
    .LBB0_1:
    \tnop\t
    \tacq\t#51, r9
    $(nops(6))\trel\t#50, r1
    .L_LEnd0:
    \tnop\t
    $(nops(5))"""
    @test close(hardware) == [(3, "rel #50", "acq #51")]
end

@testset "the mode that a narrowing instruction finds" begin
    call(name) = "  %r = tail call <16 x i32> @llvm.aie2p.$name(<16 x i64> %a, i32 1, i32 1)\n"
    # A shift of 64-bit lanes and a narrowing of 32-bit lanes: `vsrs.2x x, cm` needs 1, `vsrs.4x w, cm` needs 0.
    ir = call("I512.v16.acc64.srs") * call("I256.v32.acc32.srs")
    found(assembly, code = ir) = [(f.instruction, f.needed, f.found) for f in IRON.mode_faults(assembly, code)]
    wide, narrow = "\tvsrs.2x\tx3, cml1, s0, srssign1", "\tvsrs.4x\twh0, cml0, s1, srssign1"
    set(mode) = "mov\tcrsrsmode, #$mode"
    @test isempty(found("\t$(set(1))\n$wide;\t\t$(set(0))\n$narrow\n"))
    # A write counts from the next cycle on, and a write of a register is no known value.
    @test found("\t$(set(1))\n$wide\n$narrow;\t\t$(set(0))\n") == [("vsrs.4x wh0, cml0, s1, srssign1", 0, ["1"])]
    @test found("\tmov\tcrsrsmode, r3\n$narrow\n") == [("vsrs.4x wh0, cml0, s1, srssign1", 0, ["?"])]
    @test found("$wide\n") == [("vsrs.2x x3, cml1, s0, srssign1", 1, ["?"])]
    # Around a hardware loop: the last write of the body reaches its first instruction.
    loop(last) = """
    \t$(set(0))
    \tmovxm\tls, #.LBB0_1
    \tmovxm\tle, #.L_LEnd0
    .LBB0_1:
    $narrow;\t\t$(set(1))
    $wide
    \tnop\t
    .L_LEnd0:
    \tnop\t;\t\t$last
    """
    @test isempty(found(loop(set(0))))
    @test found(loop("nopv")) == [("vsrs.4x wh0, cml0, s1, srssign1", 0, ["0", "1"])]
    # After a call the mode is not known, and through the loop its first instruction finds that too.
    called = "\t$(set(0))\n\tmovxm\tls, #.LBB0_1\n\tmovxm\tle, #.L_LEnd0\n.LBB0_1:\n$narrow\n\tjl\t#f\n" *
        "\tnop\t\n"^IRON.BRANCH_DELAY * ".L_LEnd0:\n\tnop\t\n"
    @test found(called) == [("vsrs.4x wh0, cml0, s1, srssign1", 0, ["0", "?"])]
    # A store that narrows, and the way into an accumulator with its own register.
    @test found("\t$(set(1))\n\tvst.srs.4x\tcml0, s1, srssign1, [p0, dj0]\n") ==
        [("vst.srs.4x cml0, s1, srssign1, [p0, dj0]", 0, ["1"])]
    ups = "  %u = tail call <16 x i64> @llvm.aie2p.acc64.v16.I512.ups(<16 x i32> %m, i32 0, i32 1)\n"
    @test found("\tmov\tcrupsmode, #0\n\tvups.2x\tcml0, x2, s2, upssign1\n", ups) == [("vups.2x cml0, x2, s2, upssign1", 1, ["0"])]
    @test isempty(found("\tmov\tcrupsmode, #1\n\tvups.2x\tcml0, x2, s2, upssign1\n", ups))
    # A `vups` reads its mode a cycle later than a narrowing: the write in its own cycle counts.
    @test isempty(found("\tmov\tcrupsmode, #0\n\tvups.2x\tcml0, x2, s2, upssign1;\t\tmov\tcrupsmode, #1\n", ups))
    # A load that widens reads it 7 cycles later: the last write up to 6 cycles after the
    # load counts, as in a core where Peano put the loads of a loop in front of the loop.
    widened = "  %u = tail call <32 x i32> @llvm.aie2p.acc32.v32.I512.ups(<32 x i16> %m, i32 0, i32 1)\n"
    load, nop = "\tvlda.ups.2x\t cmh1, s0, upssign1, [p0, #64]\n", "\tnop\t\n"
    loaded(code) = found(code, widened)
    refused(values) = [("vlda.ups.2x cmh1, s0, upssign1, [p0, #64]", 0, values)]
    after(cycles, mode) = load * nop^(cycles - 1) * "\tmov\tcrupsmode, #$mode\n" * nop^8
    @test isempty(loaded(load * "\tvlda.ups.2x\t cml1, s0, upssign1, [p0, #0]\n" * nop^4 * "\tmov\tcrupsmode, #0\n" * nop^8))
    @test isempty(loaded(after(6, 0)))
    @test loaded(after(7, 0)) == refused(["?"])
    @test isempty(loaded("\tmov\tcrupsmode, #0\n" * after(7, 1)))
    # A wrong write within the 6 cycles counts too, after a right one and on one way of two.
    @test loaded("\tmov\tcrupsmode, #0\n" * after(6, 1)) == refused(["1"])
    @test loaded("\tmov\tcrupsmode, #0\n" * load * "\tmov\tcrupsmode, #0\n" * nop * "\tmov\tcrupsmode, #1\n" * nop^8) == refused(["1"])
    # Across the end of a block: the delay slots of a jump and its target, and the way past it.
    jump(first, second) = "\tmov\tcrupsmode, #0\n\tjnz\t r7, #.LBB0_2\n" * load * nop^(IRON.BRANCH_DELAY - 1) *
        "\tmov\tcrupsmode, #$first\n" * nop^8 * ".LBB0_2:\n\tmov\tcrupsmode, #$second\n" * nop^8
    @test isempty(loaded(jump(0, 0)))
    @test loaded(jump(1, 0)) == refused(["0", "1"])
    @test loaded(jump(0, 1)) == refused(["0", "1"])
    @test isempty(loaded("\tmov\tcrupsmode, #0\n" * load * nop^3))
    # A call within those cycles: its function starts after the delay slots, and the
    # mode is not known for the cycles that are left then. A load before the call has
    # read by then, one in a delay slot has not.
    @test isempty(loaded("\tmov\tcrupsmode, #0\n" * load * nop * "\tjl\t#f\n" * nop^8))
    @test isempty(loaded("\tmov\tcrupsmode, #0\n" * load * "\tjl\t#f\n" * nop^8))
    @test loaded("\tmov\tcrupsmode, #0\n\tjl\t#f\n" * load * nop^8) == refused(["?"])
    @test loaded("\tmov\tcrupsmode, #0\n\tjl\t#f\n" * nop * load * "\tmov\tcrupsmode, #1\n" * nop^8) == refused(["?"])
    @test loaded("\tmov\tcrupsmode, #0\n" * load * nop * "\tmov\tcrupsmode, #1\n\tjl\t#f\n" * nop^8) == refused(["1"])
    # A jump to an address from a register, as through the table of a `switch`, is
    # not followed: such a core is built with the flags of both checks.
    table = "core:\n\tlda\t p5, [p4, dj0]\n\tj\t p5\n" * nop^IRON.BRANCH_DELAY * ".LBB0_5:\n\tjnz\t r7, #.LBB0_5\n" * nop^8
    @test IRON.unfollowed_jumps(table) == [(line = 3, instruction = "j p5")]
    @test isempty(IRON.unfollowed_jumps("core:\n\tj\t#.LBB0_5\n\tjl\t#f\n\tjnzd\t r1, r2, #.LBB0_5 // j p5\n\tret\t lr\n"))
    mktempdir() do dir
        write(joinpath(dir, "peano-opted_core.ll"), "target triple = \"aie2p\"\n")
        write(joinpath(dir, "peano-opted_core.s"), "core:\n\tnop\t\n")
        @test IRON.unfollowed_jumps_message(dir) === nothing
        write(joinpath(dir, "peano-opted_core.s"), table)
        @test occursin("`j p5` goes to an address from a register, line 3 of", IRON.unfollowed_jumps_message(dir))
    end
    # The flags of `aiecc` that reach `llc`, in each way of writing them.
    @test IRON.llc_flags(String[])[1] == "-O2"
    for flags in (["-O0"], ["--O0"], ["-O=0"], ["--O=0"], ["-O", "0"], ["-O3", "--O", "0"])
        @test IRON.llc_flags(flags) == ["-O0"; IRON.LLC_FLAGS]
    end
    @test IRON.llc_flags(["--Xllc", "-O3"]) == ["-O2"; IRON.LLC_FLAGS; "-O3"]
    for flags in (["--Xllc=--a=0", "-Xllc=--b"], ["--Xllc", "--a=0", "-Xllc", "--b"])
        @test IRON.llc_flags(flags) == ["-O2"; IRON.LLC_FLAGS; "--a=0"; "--b"]
    end
    # Two intrinsics that are one instruction: which of them an instruction is cannot be told.
    both = call("I512.v16.acc64.srs") * call("I512.v32.acc32.srs")
    @test found("\t$(set(1))\n$wide\n", both) == [("vsrs.2x x3, cml1, s0, srssign1", nothing, ["1"])]
    # The cores of a build, by the assembly that is next to their code.
    mktempdir() do dir
        triple = "target triple = \"aie2p\"\n"
        write(joinpath(dir, "peano-opted_core.ll"), triple * ir)
        write(joinpath(dir, "peano-opted_core.s"), "\t$(set(1))\n$wide;\t\t$(set(0))\n$narrow\n")
        @test IRON.mode_faults_message(dir) === nothing
        write(joinpath(dir, "peano-opted_core.s"), "\t$(set(1))\n$wide\n$narrow\n")
        fault = IRON.mode_faults_message(dir)
        @test fault.wrong && occursin("`vsrs.4x wh0, cml0, s1, srssign1` needs `crsrsmode` to be 0 and finds 1, line 3 of", fault.message)
        write(joinpath(dir, "peano-opted_core.ll"), triple * both)
        fault = IRON.mode_faults_message(dir)
        @test !fault.wrong && occursin("may need either value of `crsrsmode`", fault.message)
        # The code of another architecture is not read.
        write(joinpath(dir, "peano-opted_core.ll"), replace(triple, "aie2p" => "aie2") * both)
        @test IRON.mode_faults_message(dir) === nothing
        @test_throws "computes wrong values: here" throw(IRON.WrongModes("here"))
        # What is kept on disk of a message has no file of the build.
        @test IRON.kept_message("`vsrs.4x` needs 0, line 12 of /tmp/jl_1/core.s; also, `acq` after `rel`, line 3 of /tmp/jl_1/core.s") ==
            "`vsrs.4x` needs 0; also, `acq` after `rel`"
    end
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
