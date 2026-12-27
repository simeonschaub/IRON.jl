# Tests for designs that run runtime sequences other than their own: making the
# instructions of a sequence for a compiled design, what a build says of a design
# that is too large, and the buffer descriptors of the transfers of a sequence.
# The host-side checks need neither the toolchain nor an NPU; the ones that
# build a design run aiecc.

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

const Words = Tile{Int32, Tuple{256}}

function add_one_words(a, b)
    for i in 1:256
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

# The same design for host buffers of `n` words: the worker takes an object at a
# time, as many as the host sends.
function add_one_words_program(n; drain = true)
    of_in = ObjectFifo{Words}("in")
    of_out = ObjectFifo{Words}("out")
    rt = Runtime()
    start!(rt, Worker(add_one_words, [consumer(of_in), producer(of_out)]))
    fill!(rt, producer(of_in), 1)
    drain && drain!(rt, consumer(of_out), 2)
    return Program(npu2, rt, [Tile{Int32, Tuple{n}}, Tile{Int32, Tuple{n}}])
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
    # A store that narrows, and the way into an accumulator with its own register.
    @test found("\t$(set(1))\n\tvst.srs.4x\tcml0, s1, srssign1, [p0, dj0]\n") ==
        [("vst.srs.4x cml0, s1, srssign1, [p0, dj0]", 0, ["1"])]
    ups = "  %u = tail call <16 x i64> @llvm.aie2p.acc64.v16.I512.ups(<16 x i32> %m, i32 0, i32 1)\n"
    @test found("\tmov\tcrupsmode, #0\n\tvups.2x\tcml0, x2, s2, upssign1\n", ups) == [("vups.2x cml0, x2, s2, upssign1", 1, ["0"])]
    @test isempty(found("\tmov\tcrupsmode, #1\n\tvups.2x\tcml0, x2, s2, upssign1\n", ups))
    # Two intrinsics that are one instruction: which of them an instruction is cannot be told.
    both = call("I512.v16.acc64.srs") * call("I512.v32.acc32.srs")
    @test found("\t$(set(1))\n$wide\n", both) == [("vsrs.2x x3, cml1, s0, srssign1", nothing, ["1"])]
    # The cores of a build, by the assembly that the lock check leaves next to their code.
    mktempdir() do dir
        @test IRON.mode_faults_message(dir) === nothing
        write(joinpath(dir, "peano-opted_core.ll"), ir)
        write(joinpath(dir, "peano-opted_core.s"), "\t$(set(1))\n$wide;\t\t$(set(0))\n$narrow\n")
        @test IRON.mode_faults_message(dir) === nothing
        write(joinpath(dir, "peano-opted_core.s"), "\t$(set(1))\n$wide\n$narrow\n")
        fault = IRON.mode_faults_message(dir)
        @test fault.wrong && occursin("`vsrs.4x wh0, cml0, s1, srssign1` needs `crsrsmode` to be 0 and finds 1, line 3 of", fault.message)
        write(joinpath(dir, "peano-opted_core.ll"), both)
        fault = IRON.mode_faults_message(dir)
        @test !fault.wrong && occursin("may need either value of `crsrsmode`", fault.message)
        @test_throws "computes wrong values: here" throw(IRON.WrongModes("here"))
    end
    # Only designs that can have two modes are kept under another key.
    srs(from, to) = "%1 = \"aievec.srs\"(%0, %s) {saturate} : (vector<$from>, i32) -> vector<$to>\n"
    shift = "%2 = arith.shrsi %0, %1 : vector<16xi32>\n"
    @test !IRON.mixed_modes(srs("16xi32", "16xi8")^2) && !IRON.mixed_modes(shift^2)
    product = "%3 = \"aievec.mul_elem\"(%0, %1) : (vector<16xi32>, vector<16xi32>) -> vector<16xi64>\n"
    narrowed = "%4 = arith.trunci %0 : vector<32xi16> to vector<32xi8>\n"
    @test IRON.mixed_modes(shift * narrowed) && !IRON.mixed_modes(narrowed^2)
    @test IRON.mixed_modes(srs("16xi32", "16xi8") * product) && !IRON.mixed_modes(product^2) &&
        !IRON.mixed_modes(replace(srs("16xi32", "16xi8") * product, "xi" => "xf"))
    @test IRON.mixed_modes(srs("16xi32", "16xi8") * shift) && IRON.mixed_modes(srs("16xi32", "16xi8") * srs("16xi64", "16xi32"))
end

@testset "runtime sequences for another program's design" begin
    @testset "splicing a sequence into a placed design" begin
        design = """
        module {
          aie.device(npu2) {
            %t = aie.tile(0, 0)
            aie.shim_dma_allocation @in__shim_alloc(%t, MM2S, 0)
            aie.shim_dma_allocation @out(%t, S2MM, 0)
            aie.runtime_sequence(%arg0: memref<16xi32>) attributes {note = "{ not a region"} {
              %0 = aiex.dma_configure_task_for @in__shim_alloc {
                aie.end
              }
            } loc(#loc3)
            aie.end
          } loc(#loc1)
        }"""
        sequence = "\"aie.runtime_sequence\"() <{sym_name = \"sequence\"}> ({ @in @out })"
        spliced = splice_sequence(design, sequence)
        # The old sequence is gone, the new one names the allocations as the
        # design does, and what follows the sequence is kept.
        @test !occursin("memref<16xi32>", spliced)
        @test occursin("({ @in__shim_alloc @out })", spliced)
        @test occursin("    aie.end\n  } loc(#loc1)\n}", spliced)
        @test occursin("aie.shim_dma_allocation @in__shim_alloc", spliced)
        @test_throws "does not allocate" splice_sequence(design, "\"aie.runtime_sequence\"() ({ @c_out1 })")
        @test_throws "has no runtime sequence" splice_sequence("module {}", sequence)
        @test_throws "does not end" splice_sequence(design[1:(findfirst("} loc(#loc3)", design).start - 1)], sequence)
    end

    @testset "sequences that only a design checks" begin
        # A sequence on its own may leave a FIFO of the design unused, which a
        # whole program may not.
        p = add_one_words_program(1024; drain = false)
        @test_throws "has no consumer" generate_mlir(p)
        sequence = generate_sequence(p)
        @test startswith(sequence, "\"aie.runtime_sequence\"()")
        @test count("aiex.dma_configure_task_for", sequence) == 1
        # Its own steps are still checked.
        q = add_one_words_program(1024)
        push!(q.runtime.sequence, IRON.Await(IRON.transfers(add_one_words_program(1024).runtime)[1]))
        @test_throws "before it is started" generate_sequence(q)
    end

    @testset "transfers of pieces of objects" begin
        # Two buffers that make up each object between them, 128 words each.
        of_in = ObjectFifo{Words}("in")
        of_out = ObjectFifo{Words}("out")
        rt = Runtime()
        start!(rt, Worker(add_one_words, [consumer(of_in), producer(of_out)]))
        fill!(rt, producer(of_in), [1 => nothing, 2 => nothing])
        drain!(rt, consumer(of_out), 3)
        halves = Program(npu2, rt, [Tile{Int32, Tuple{128}}, Tile{Int32, Tuple{128}}, Words])
        @test count("aie.dma_bd", generate_mlir(halves)) >= 2
        # The parts of an object may also be transfers of their own.
        rt = Runtime()
        start!(rt, Worker(add_one_words, [consumer(of_in), producer(of_out)]))
        foreach(arg -> fill!(rt, producer(of_in), [arg => nothing]), 1:2)
        drain!(rt, consumer(of_out), 3)
        halves = Program(npu2, rt, [Tile{Int32, Tuple{128}}, Tile{Int32, Tuple{128}}, Words])
        @test count("aiex.dma_configure_task_for", generate_mlir(halves)) == 3
        # Together they must still be whole objects.
        rt = Runtime()
        start!(rt, Worker(add_one_words, [consumer(of_in), producer(of_out)]))
        fill!(rt, producer(of_in), [1 => nothing])
        drain!(rt, consumer(of_out), 2)
        @test_throws "not a whole number of the FIFO's 1024-byte objects" generate_mlir(
            Program(npu2, rt, [Tile{Int32, Tuple{128}}, Words])
        )
    end

    @testset "instructions of another sequence" begin
        # A design compiled with a checkpoint makes the instructions of sequences
        # for other buffer sizes, which are what a full build of those programs
        # makes; this needs aiecc and Peano, not an NPU.
        p = add_one_words_program(1024)
        compiled = redirect_stdio(; stdout = devnull, stderr = devnull) do
            IRON.compile(p; cache = false, checkpoint = true)
        end
        # The checkpoint is aiecc's own: the placed design and the manifest it
        # resumes from, which names the placed design and nothing else.
        kept = compiled.checkpoint
        @test occursin("aie.shim_dma_allocation", kept.design)
        @test occursin("\"input_with_addresses.mlir\"", kept.manifest)
        @test kept.insts == "insts.bin"
        @test !occursin(r"--tmpdir=/|--checkpoint|--cut", kept.manifest)
        quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)
        # The manifest names the toolchain where it was when the design was
        # built. A checkpoint from a depot that has moved is resumed with the
        # toolchain where it is now; paths that are no artifact's stay.
        tools = (IRON.mlir_aie_jll.artifact_dir, IRON.AIE_LLVM_Toolchain_jll.artifact_dir)
        if all(dir -> IRON.artifact_identity(dir) !== nothing, tools)
            @test all(dir -> occursin(dir, kept.manifest), tools)
            moved = replace(kept.manifest, (dirname(dir) => "/depot/of/another/machine/artifacts" for dir in tools)...)
            @test moved != kept.manifest
            @test IRON.relocate_manifest(moved) == kept.manifest
            elsewhere = IRON.Checkpoint(moved, kept.design, kept.insts)
            @test quiet(() -> IRON.aiecc_instructions(elsewhere, IRON.generate_sequence(p))) == compiled.insts
        end
        @test IRON.relocate_manifest(kept.manifest) == kept.manifest
        other = "\"--peano=/opt/llvm-aie\", \"/opt/$("0"^40)/bin/aiecc\""
        @test IRON.relocate_manifest(other) == other
        @test IRON.relocate_manifest("\"/old/$("1"^40)/bin/aiecc\", \"--peano=/old/$("2"^40)\""; artifacts = ("/new/a/$("1"^40)", "/new/b/$("2"^40)/")) ==
            "\"/new/a/$("1"^40)/bin/aiecc\", \"--peano=/new/b/$("2"^40)\""
        # The artifact is the first directory of a path with the hash of one for
        # its name, whatever is named like a hash inside of it or before it, and
        # every path of a list is one.
        one, two, no = "1"^40, "2"^40, "f"^40
        relocated(text) = IRON.relocate_manifest(text; artifacts = ("/new/a/$one", "/new/b/$two"))
        @test relocated("\"/old/$one/share/$no/x\"") == "\"/new/a/$one/share/$no/x\""
        @test relocated("\"/old/$no/artifacts/$one/bin/aiecc\"") == "\"/new/a/$one/bin/aiecc\""
        @test relocated("\"--path=/old/$one/bin:/usr/bin:/old/$two/bin\"") ==
            "\"--path=/new/a/$one/bin:/usr/bin:/new/b/$two/bin\""
        @test relocated("\"/old/$no/bin\"") == "\"/old/$no/bin\""
        # A build without a directory of its own leaves none behind.
        mktempdir() do dir
            withenv("TMPDIR" => dir) do
                quiet(() -> IRON.instructions(compiled, p; cache = false))
                quiet(() -> IRON.compile(p; cache = false))
            end
            @test isempty(readdir(dir))
        end
        same = quiet(() -> IRON.instructions(compiled, p; cache = false))
        @test same.insts == compiled.insts
        larger = add_one_words_program(4096)
        full = quiet(() -> IRON.compile(larger; cache = false))
        @test quiet(() -> IRON.instructions(compiled, larger; cache = false)).insts == full.insts
        @test quiet(() -> IRON.instructions(compiled, larger; cache = false)).insts != compiled.insts

        # A checkpoint that is not laid out as expected is refused as such.
        mktempdir() do dir
            @test_throws "not laid out as that of mlir-aie 1.5" IRON.read_checkpoint(dir, "insts.bin")
            mkpath(joinpath(dir, "input_with_addresses.mlir"))
            write(joinpath(dir, "input_with_addresses.mlir", "input_with_addresses.mlir"), kept.design)
            write(joinpath(dir, "manifest.json"), replace(kept.manifest, "input_with_addresses.mlir" => "input_physical.mlir"))
            @test_throws "does not resume at input_with_addresses.mlir alone" IRON.read_checkpoint(dir, "insts.bin")
            write(joinpath(dir, "manifest.json"), kept.manifest)
            @test IRON.read_checkpoint(dir, "insts.bin").design == kept.design
        end

        # What does not run on the design is refused before aiecc is.
        @test_throws "compiled with `checkpoint = true`" IRON.instructions(full, p)
        other = add_one_words_program(1024)
        push!(other.argtypes, Words)
        @test_throws "takes 2 host buffers" IRON.instructions(compiled, other)
        rt = Runtime()
        fill!(rt, producer(ObjectFifo{Words}("elsewhere")), 1)
        @test_throws "which the design does not have" IRON.instructions(
            compiled, Program(npu2, rt, [Words, Words])
        )
        rt = Runtime()
        drain!(rt, consumer(ObjectFifo{Words}("in")), 1)
        @test_throws "which the host does not drain" IRON.instructions(
            compiled, Program(npu2, rt, [Words, Words])
        )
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
        quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)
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
