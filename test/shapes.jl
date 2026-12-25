# Tests for designs that run runtime sequences other than their own: making the
# instructions of a sequence for a compiled design, and the shape-generic matrix
# product built on that. The host-side checks need neither the toolchain nor an
# NPU; the one that compares instructions with a full build runs aiecc.

using IRON: MatMulStage, GenericLayout, generic_headers, write_header!, generic_columns,
    splice_sequence, generate_sequence, generic_cols, generic_width,
    matmul_program, Statement, MatMul, launch_stages, Descriptors, issue!, ready!, retire!, shim_columns,
    AccessPattern, positions

# A product as it is queued, and the layout of a launch of such statements on a
# shape-generic design, which reads them as the stages of their IR.
statement(fused, c, a, b, arguments) = Statement(fused, c, MatMul(a, b), collect(Any, arguments))
generic_layout(statements) = IRON.generic_layout(launch_stages(statements))

# A plain product on a shape-generic design with tiles of `m` rows and `n` columns
# on `rows x cols` cores: its stage, and its program, in which the headers are
# the buffer after A, B and the result.
struct GenericClass
    m::Int
    n::Int
    rows::Int
    cols::Int
end
function generic_stage(M, K, N, class::GenericClass)
    blocks = cld(M, class.m)
    bands = cld(blocks, class.cols)
    return MatMulStage(;
        M, bands, cols = cld(blocks, bands), tilerows = class.m, K, N, out = Float32,
        a = 1, b = 2, c = 3,
    )
end
generic_program(stage, class::GenericClass; shims = nothing, canonical = false) = matmul_program(
    BFloat16, [stage]; class.m, k = 64, class.n, class.rows,
    generic = GenericLayout(; class.cols, header = 4, shims, canonical),
)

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

# Arrays without a device buffer, and the launch of one plain product of them.
host_array(T, dims...) = NPUArray{T, length(dims)}(nothing, zeros(T, dims...))
plain(M, K, N; out = host_array(Float32, M, N)) =
    [statement(nothing, out, host_array(BFloat16, M, K), host_array(BFloat16, K, N), [])]
is_generic(ops) = generic_layout(ops) !== nothing
function generic_class(ops)
    layout, _ = generic_layout(ops)
    return GenericClass(layout.m, layout.n, layout.rows, generic_cols(layout.stages))
end
generic_class(M::Integer, N::Integer) = generic_class(plain(M, 64, N))

# The values of a header column as the cores read them (see `IRON.header_value`).
read_header(column, i) = Int(reinterpret(UInt16, column[i]))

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

@testset "shape-generic matrix products" begin
    @testset "headers" begin
        column = zeros(BFloat16, 64)
        write_header!(column, [3, 65535, 1, 0])
        @test [read_header(column, i) for i in 1:4] == [3, 65535, 1, 0]
        @test_throws "from 0 to 65535" write_header!(column, [-1])
        @test_throws "from 0 to 65535" write_header!(column, [65536])
        @test_throws "16-bit elements" write_header!(zeros(Float32, 8), [1])
        @test_throws "does not fit" write_header!(zeros(BFloat16, 2), [1, 2, 3])
        @test IRON.HEADER_FIELDS == (:bands, :groups, :columns, :last, :full, :k0, :active)

        # 130 x 100 x 300 with blocks of 64 rows: three blocks, one pass, so three
        # columns of the array are active; one tile of K whole and one that counts
        # from column 29; two sets of tiles of the columns, of which the cores
        # compute 11 columns of the first and all 64 of the last.
        s = generic_stage(130, 100, 300, GenericClass(64, 64, 4, 8))
        @test (s.bands, s.cols, s.M, s.K, s.N) == (1, 3, 130, 100, 300)
        h = generic_headers([s]; k = 64, n = 64, rows = 4, cols = 8)
        @test h[:, 1] == h[:, 3] == [1, 2, 11, 64, 1, 29, 1]
        @test h[:, 4] == h[:, 8] == [1, 2, 11, 64, 1, 29, 0]
        # Whole tiles of K count from the start; more rows of A make more passes.
        s = generic_stage(2048, 128, 512, GenericClass(64, 64, 4, 8))
        h = generic_headers([s]; k = 64, n = 64, rows = 4, cols = 8)
        @test all(==([4, 2, 64, 64, 2, 1, 1]), eachcol(h))
    end

    @testset "columns that are not whole tiles" begin
        @test generic_columns(256, 64, 4) == (groups = 1, columns = 64)
        @test generic_columns(512, 64, 4) == (groups = 2, columns = 64)
        @test generic_columns(300, 64, 4) == (groups = 2, columns = 11)
        @test generic_columns(257, 64, 4) == (groups = 2, columns = 1)
        @test generic_columns(1000, 64, 4) == (groups = 4, columns = 62)
        @test_throws "at least 256 columns" generic_columns(255, 64, 4)
        # For every number of columns: the tiles stay within B, each core computes
        # at most a column more than its share for every set of tiles, and the
        # results cover the columns: every tile but the last set writes its `n`
        # columns in order, so that a column has the result of the last tile
        # that wrote it, which must be one that computed it.
        for n in (4, 8, 16, 32, 64), N in [(4n):(8n + 5); 1000; 4097; 65_536]
            (; groups, columns) = generic_columns(N, n, 4)
            @test groups == cld(N, 4n) && 1 <= columns <= n
            @test (groups - 1) * columns + n <= N ÷ 4 + groups + n * (N % 4 != 0)
            before = (groups - 1) * 4
            written = zeros(Int, N)       # the tile that wrote a column last
            for t in 0:(before - 1)
                written[(t * columns + 1):(t * columns + n)] .= t + 1
            end
            starts = [N - (4 - r + 1) * n for r in 1:4]
            for (r, start) in enumerate(starts)
                written[(start + 1):(start + n)] .= before + r
            end
            computed(j) = written[j] > before || j <= (written[j] - 1) * columns + columns
            @test all(computed, 1:N)
        end
    end

    @testset "which products and designs" begin
        op = plain
        @test is_generic(op(64, 64, 64)) && is_generic(op(1000, 130, 70)) && is_generic(op(16, 64, 17))
        # At least 16 columns.
        @test !is_generic(op(64, 64, 15))
        # A band of A is resent at most 256 times.
        @test is_generic(op(64, 64, 65_536)) && !is_generic(op(64, 64, 65_537))
        try
            IRON.SHAPE_GENERIC[] = false
            @test !is_generic(op(64, 64, 64))
        finally
            IRON.SHAPE_GENERIC[] = true
        end
        # Matrices that the cores cannot use where they are have stand-ins, as in
        # a design made for the sizes: odd rows or K, and fewer than a tile.
        direct(ops) = all(p -> p.a === p.b === p.c === nothing, generic_layout(ops)[2])
        @test direct(op(64, 64, 64)) && direct(op(130, 700, 300)) && direct(op(16, 64, 17))
        for sizes in ((65, 64, 64), (64, 63, 64), (14, 64, 64), (64, 62, 64))
            @test is_generic(op(sizes...)) && !direct(op(sizes...))
        end
        @test generic_layout(op(65, 64, 64))[2][1].b === nothing
        @test generic_layout(op(64, 63, 33))[2][1] == (
            a = (64, 64), b = (64, 33), c = nothing, intermediate = nothing, blockrows = 64, mc = 16,
        )
        # The widest tiles of which the columns have four; blocks of rows as a
        # design made for the size has them, on the columns of the array that
        # one pass takes, in powers of two.
        @test generic_width.((16, 31, 32, 255, 256, 10_000)) == (4, 4, 8, 32, 64, 64)
        @test_throws "at least 16 columns" generic_width(15)
        @test generic_class(16, 16) == GenericClass(16, 4, 4, 1)
        @test generic_class(130, 64) == GenericClass(32, 16, 4, 8)
        @test generic_class(256, 100) == GenericClass(32, 16, 4, 8)
        @test generic_class(4096, 255) == GenericClass(64, 32, 4, 8)
        @test generic_class(64, 10_000) == GenericClass(16, 64, 4, 4)
        @test generic_class(1100, 256) == GenericClass(48, 64, 4, 8)
        @test generic_class(8, 64) == GenericClass(16, 16, 4, 1)
        for M in 16:2:1200
            class = generic_class(M, 256)
            specific = IRON.row_layout(M, 16:16:64)
            s = only(generic_layout(op(M, 64, 256))[1].stages)
            # The layout is that of the helper above, with no more rows for the
            # busiest core than in a design for the size.
            @test s == generic_stage(M, 64, 256, class)
            @test s.bands * class.m <= specific.bands * specific.tilerows
            @test class.m <= M && s.cols <= class.cols
        end
    end

    @testset "the design does not depend on the sizes" begin
        # The program a design is compiled from has the cores of the products and
        # one transfer on every FIFO of the host's, whatever the sizes are.
        class = GenericClass(32, 16, 4, 4)
        canonical(M, K, N) = generic_program(generic_stage(M, K, N, class), class; canonical = true)
        p = canonical(128, 64, 64)
        @test length(p.argtypes) == 4
        @test length(IRON.transfers(p.runtime)) == 4 + 4 + 4
        @test Set(t.endpoint.fifo.name for t in IRON.transfers(p.runtime)) ==
            Set(["a_in$c" for c in 1:4]) ∪ Set(["b_in$r" for r in 1:4]) ∪ Set(["c_out$c" for c in 1:4])
        mlir = generate_mlir(p)
        @test mlir == generate_mlir(canonical(1000, 700, 333))
        @test mlir == generate_mlir(canonical(34, 66, 4096))
        # A product's own program has the same cores: its sequence is all that
        # differs, which is what `instructions` needs.
        cores(text) = text[1:(findfirst("aie.runtime_sequence", text).start - 1)]
        own = generate_mlir(generic_program(generic_stage(128, 64, 64, class), class))
        @test cores(own) == cores(mlir) && own != mlir
    end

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

        # So a shape-generic design that does not fit is built once: a session
        # that starts without designs takes it from the cache that it does not.
        saved = copy(IRON.GENERIC_DESIGNS)
        try
            layout, _ = generic_layout(plain(2000, 700, 100))
            builds = Ref(0)
            function compiling(build)
                dir = mktempdir()
                result = quiet(() -> IRON.compile(program; workdir = dir, checkpoint = true))
                builds[] += isfile(joinpath(dir, "aiecc.log"))
                return result
            end
            for _ in 1:2
                empty!(IRON.GENERIC_DESIGNS)
                @test_logs (:debug, r"does not fit a core") min_level = Base.CoreLogging.Debug begin
                    @test IRON.generic_design(layout; cols = 8, header = 7, compiling) === nothing
                end
            end
            @test builds[] == 0
        finally
            empty!(IRON.GENERIC_DESIGNS)
            merge!(IRON.GENERIC_DESIGNS, saved)
        end
    end

    @testset "designs compiled ahead of time" begin
        # The designs of plain products by their sizes: both of these take tiles
        # of 32 rows and 16 columns on 8 columns of the array.
        saved = copy(IRON.GENERIC_DESIGNS)
        try
            empty!(IRON.GENERIC_DESIGNS)
            quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)
            @test quiet(() -> IRON.precompile_classes([(130, 64), (256, 700, 100)])) == 1
            @test length(IRON.GENERIC_DESIGNS) == 1
            design = only(values(IRON.GENERIC_DESIGNS))
            @test design.compiled.checkpoint !== nothing && length(design.shims) == 8 + 4 + 8
            # It is the design that a product of these sizes then asks for.
            layout, _ = generic_layout(plain(256, 700, 100))
            @test (layout.m, layout.n, generic_cols(layout.stages)) == (32, 16, 8)
            @test IRON.generic_design(layout; cols = 8, header = 4) === design
            # A design whose cores the code does not fit is `nothing`, which
            # the session remembers and says at the debug level; any other
            # failure of the build is an error.
            other, _ = generic_layout(plain(2000, 700, 100))
            builds = Ref(0)
            overflow(build) = (builds[] += 1; throw(IRON.ProgramOverflow("main_core_0_2", 1856)))
            @test_logs (:debug, r"does not fit a core") min_level = Base.CoreLogging.Debug begin
                @test IRON.generic_design(other; cols = 8, header = 5, compiling = overflow) === nothing
            end
            @test_logs min_level = Base.CoreLogging.Debug begin
                @test IRON.generic_design(other; cols = 8, header = 5, compiling = overflow) === nothing
            end
            @test builds[] == 1
            @test_throws "no toolchain" IRON.generic_design(other; cols = 8, header = 6, compiling = _ -> error("no toolchain"))
            @test_throws "does not run on a shape-generic design" IRON.precompile_classes([(64, 8)])
            @test_throws "(M, N) or (M, K, N)" IRON.precompile_classes([(64,)])
        finally
            empty!(IRON.GENERIC_DESIGNS)
            merge!(IRON.GENERIC_DESIGNS, saved)
        end
    end

    @testset "fused launches" begin
        relu(x) = max(x, zero(x))
        function fused_op(M, K, N; out = Float32)
            a, b = host_array(BFloat16, M, K), host_array(BFloat16, K, N)
            bias = host_array(BFloat16, M)
            bc = Base.broadcasted(relu, Base.broadcasted(+, IRON.MatMul(a, b), bias))
            out === BFloat16 && (bc = Base.broadcasted(BFloat16, bc))
            fused, product, arguments = IRON.fuse(Base.Broadcast.instantiate(bc))
            return statement(fused, host_array(out, M, N), product.a, product.b, arguments)
        end
        kind(ops) = begin
            layout, _ = generic_layout(ops)
            cols = generic_cols(layout.stages)
            IRON.generic_kind(layout; cols, header = 5)
        end
        # A function, its vector arguments and what the result is stored as are
        # the kind of a launch; its sizes are not, as far as the tiles are the
        # same.
        @test is_generic([fused_op(512, 784, 1024)]) && is_generic([fused_op(512, 784, 1024; out = BFloat16)])
        @test kind([fused_op(512, 784, 1024)]) == kind([fused_op(1024, 100, 777)])
        @test kind([fused_op(512, 784, 1024)]) != kind([fused_op(512, 784, 1024; out = BFloat16)])
        @test kind([fused_op(512, 784, 1024)]) != kind([fused_op(512, 784, 100)])
        # The program of a fused launch: the arguments go ahead of every block
        # of rows, each time it is sent, after the header the first time.
        ops = [fused_op(130, 700, 300)]
        layout, padded = generic_layout(ops)
        @test (layout.m, layout.n, only(layout.stages).cols) == (32, 64, 5)
        stage = only(layout.stages)
        stage = MatMulStage(;
            stage.M, stage.bands, stage.cols, stage.tilerows, stage.K, stage.N, stage.fused, stage.out,
            a = 1, b = 2, c = 3, arguments = 4,
        )
        launch = IRON.MatMulLayout(layout.m, layout.k, layout.n, layout.rows, [stage], BFloat16, BFloat16)
        p = IRON.generic_program(launch; cols = 8, header = 5)
        @test length(p.argtypes) == 5
        first_a = [t for t in IRON.transfers(p.runtime) if t.endpoint.fifo.name == "a_in1"]
        @test [first.(t.parts) for t in first_a] == [[5, 4, 1, 1], [4, 1, 1]]
        @test [t.repeat for t in first_a] == [1, 1]
        idle = only(t for t in IRON.transfers(p.runtime) if t.endpoint.fifo.name == "a_in8")
        @test first.(idle.parts) == [5]
        canonical = IRON.generic_program(launch; cols = 8, header = 5, canonical = true)
        @test length(canonical.argtypes) == 5
        # The launch leaves three columns of the array without a result, which
        # only a sequence on its own may; the design is made from the other.
        @test_throws "has no consumer" generate_mlir(p)
        @test count("aie.core", generate_mlir(canonical)) >= 32

        # A function of columns that do not fit a tile has a pass of its own,
        # which the shape-generic designs do not have. Their tallest tile has
        # 128 rows, for such a function.
        function softmax_op(M, K, N)
            a, b = host_array(BFloat16, M, K), host_array(BFloat16, K, N)
            x = IRON.column_softmax(IRON.unevaluated.(IRON.MatMul(a, b) .+ host_array(BFloat16, M)))
            fused, product, arguments = IRON.fuse(x.broadcast)
            return statement(fused, host_array(Float32, M, N), product.a, product.b, collect(Any, arguments))
        end
        @test is_generic([softmax_op(10, 128, 256)]) && is_generic([softmax_op(64, 128, 100)])
        @test is_generic([softmax_op(100, 128, 256)]) && is_generic([softmax_op(128, 128, 256)])
        @test generic_class([softmax_op(100, 128, 256)]) == GenericClass(112, 16, 4, 1)
        @test !is_generic([softmax_op(130, 128, 256)])
        @test IRON.launch_layout(launch_stages([softmax_op(130, 128, 256)])) !== nothing
        # The softmax of 10 rows is one tile on one column of the array, whatever
        # the batch, in a design of its own kind: the rows are in the function.
        @test kind([softmax_op(10, 128, 256)]) == kind([softmax_op(10, 300, 1000)])
        @test kind([softmax_op(10, 128, 256)]) != kind([softmax_op(12, 128, 256)])
        @test generic_class([softmax_op(10, 128, 256)]) == GenericClass(16, 64, 4, 1)

        # A network is one launch on one design: each layer reads what the one
        # before it stored, and the headers hold the sizes of each.
        function network(d0, d1, d2, N)
            x, h1, h2 = host_array(BFloat16, d0, N), host_array(BFloat16, d1, N), host_array(BFloat16, d2, N)
            function layer(out, W, x)
                bc = Base.broadcasted(BFloat16, Base.broadcasted(relu, Base.broadcasted(+, IRON.MatMul(W, x), host_array(BFloat16, size(W, 1)))))
                fused, product, arguments = IRON.fuse(Base.Broadcast.instantiate(bc))
                return statement(fused, out, product.a, product.b, collect(Any, arguments))
            end
            return [layer(h1, host_array(BFloat16, d1, d0), x), layer(h2, host_array(BFloat16, d2, d1), h1)]
        end
        ops = network(784, 512, 256, 1000)
        layout, padded = generic_layout(ops)
        @test all(p -> p.a === p.b === p.c === nothing, padded)
        @test (layout.m, layout.k, layout.n, layout.rows) == (64, 64, 64, 4)
        @test [(s.bands, s.cols, s.tilerows, s.M, s.K, s.N) for s in layout.stages] ==
            [(1, 8, 64, 512, 784, 1000), (1, 4, 64, 256, 512, 1000)]
        @test [(s.a, s.b, s.c) for s in layout.stages] == [(1, 2, 3), (4, 3, 5)]
        headers = generic_headers(layout.stages; layout.k, layout.n, layout.rows, cols = 8)
        @test size(headers) == (7, 16)
        @test headers[:, 1] == [1, 4, 62, 64, 12, 49, 1] && headers[:, 8] == headers[:, 1]
        @test headers[:, 9] == [1, 4, 62, 64, 8, 1, 1] && headers[:, 13] == [1, 4, 62, 64, 8, 1, 0]
        # A layer on fewer columns of the array sends the others their header
        # alone. The sequence waits for that transfer if another layer follows,
        # whose transfers take the same buffer descriptors, and frees it after
        # the last.
        function with_arguments(layout)
            stages = map(enumerate(layout.stages)) do (i, s)
                MatMulStage(;
                    s.M, s.bands, s.cols, s.tilerows, s.K, s.N, s.fused, s.out, s.a, s.b, s.c,
                    arguments = 5 + i,
                )
            end
            return IRON.MatMulLayout(layout.m, layout.k, layout.n, layout.rows, stages, BFloat16, BFloat16)
        end
        for (sizes, waits) in (((784, 256, 512, 1000), [true]), ((784, 512, 256, 1000), [false]))
            launch = with_arguments(generic_layout(network(sizes...))[1])
            p = IRON.generic_program(launch; cols = 8, header = 8)
            alone = [t for t in IRON.transfers(p.runtime) if t.endpoint.fifo.name == "a_in8" && first.(t.parts) == [8]]
            @test [t.wait for t in alone] == waits
            ended = only(step for step in p.runtime.sequence if !(step isa IRON.Transfer) && step.transfer === only(alone))
            @test ended isa (only(waits) ? IRON.Await : IRON.Free)
        end
        # Which columns of the array a layer uses is not in the design either.
        @test kind(ops) == kind(network(100, 512, 256, 300)) == kind(network(784, 512, 512, 1000))
        @test kind(ops) != kind(network(784, 512, 256, 100))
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

    @testset "the transfers of a product" begin
        class = GenericClass(64, 64, 4, 8)
        shims = Dict(
            ["a_in$c" => (0, 5, 6, 7, 5, 6, 7, 0)[c] for c in 1:8]...,
            ["c_out$c" => c - 1 for c in 1:8]..., ["b_in$r" => r for r in 1:4]...,
        )
        program(M, K, N; shims = shims) = generic_program(generic_stage(M, K, N, class), class; shims)
        transfers(p, name) = [t for t in IRON.transfers(p.runtime) if t.endpoint.fifo.name == name]
        # One pass, whole tiles: the header goes with the block of A, and one
        # buffer more than A, B and C holds the headers.
        p = program(512, 128, 256)
        @test length(p.argtypes) == 4 && p.argtypes[4] === Tile{BFloat16, Tuple{64, 64 * 8}}
        @test length(IRON.transfers(p.runtime)) == 8 + 8 + 4
        t = only(transfers(p, "a_in3"))
        @test first.(t.parts) == [4, 1] && t.repeat == 1
        @test t.parts[1].second(LinearIndices((64, 512))) == view(LinearIndices((64, 512)), :, 129:192)
        @test length(only(transfers(p, "c_out3")).parts) == 1
        # 300 columns: two sets of tiles. The header goes with the block's first
        # set, the tiles of B of the first set start 11 columns apart, and the
        # result of a block is written in two parts, the first of which writes
        # tiles 11 columns apart.
        p = program(512, 128, 300)
        a = transfers(p, "a_in3")
        @test length(a) == 2 && first.(a[1].parts) == [4, 1] && first.(a[2].parts) == [1]
        @test a[1].repeat == a[2].repeat == 1
        B = LinearIndices((128, 300))
        starts = [first(only(t.parts).second(B)) for t in transfers(p, "b_in2")]
        @test starts == [B[1, 12], B[1, 109]]
        c = only(transfers(p, "c_out3")).parts
        @test c[1].second == AccessPattern(128, [(4, 11 * 512), (64, 512), (64, 1)])
        @test c[2].second(LinearIndices((512, 300))) == view(LinearIndices((512, 300)), 129:192, 45:300)
        # A product that leaves columns of the array idle sends them their header
        # alone, and frees it without waiting.
        p = program(130, 128, 256)
        @test length(transfers(p, "a_in3")) == 1 && isempty(transfers(p, "c_out4"))
        idle = only(transfers(p, "a_in4"))
        @test first.(idle.parts) == [4] && !idle.wait

        # Several passes: with the placement known, the sequence awaits what the
        # 16 descriptors of a shim tile take, and no pass waits for the one before
        # it to finish. Every transfer of the sequence that `aiecc` is given fits.
        for (M, K, N) in ((3072, 768, 64 * 4), (2000, 1000, 1000), (4096, 130, 300))
            p = program(M, K, N)
            used = Dict{Int, Int}()
            held = Dict{IRON.Transfer, Int}()
            for step in p.runtime.sequence
                if step isa IRON.Transfer
                    tile = shims[step.endpoint.fifo.name]
                    used[tile] = get(used, tile, 0) + length(step.parts)
                    held[step] = tile
                    @test used[tile] <= 16
                else
                    used[held[step.transfer]] -= length(step.transfer.parts)
                end
            end
            # The results of a pass are awaited after the blocks of the next
            # have been started.
            order = steps(p.runtime)
            second = findall(==((:start, "c_out1")), order)[2]
            @test findfirst(==((:await, "c_out1")), order) > second
        end
    end

    @testset "operands in bytes" begin
        # A header of bytes: two bytes a value, down the first 8 rows and then
        # along the columns, where the first strip of an `Int8` tile has them.
        object = zeros(Int8, 64, 64)
        write_header!(object, [1, 2, 300, 64, 65535, 1, 1])
        bytes = reinterpret(UInt8, vec(object[1:8, 1:2]))
        @test [bytes[2i - 1] + 256 * bytes[2i] for i in 1:7] == [1, 2, 300, 64, 65535, 1, 1]
        @test count(!iszero, object) == 9
        @test_throws "does not fit" write_header!(zeros(Int8, 8, 1), 1:7)
        @test_throws "matrix of bytes" write_header!(zeros(Int8, 64), [1])

        ints(M, K, N; O = Int32) =
            [statement(nothing, host_array(O, M, N), host_array(Int8, M, K), host_array(Int8, K, N), [])]
        direct(ops) = all(p -> p.a === p.b === p.c === nothing, generic_layout(ops)[2])
        # `Int8` products are used where they are if their rows and `K` are whole
        # 32-bit words and they have a tile of each: blocks of rows overlap, and
        # the host fills up the last tile along `K`.
        @test direct(ints(100, 64, 64)) && direct(ints(132, 700, 300)) && direct(ints(100, 36, 33))
        # One plain product of whole tiles of its own design, which is faster, has that.
        @test !is_generic(ints(128, 64, 64)) && !is_generic(ints(512, 784, 1024))
        @test is_generic(ints(128, 64, 64; O = Int8)) && is_generic(ints(132, 64, 64))
        @test !direct(ints(130, 64, 64)) && !direct(ints(64, 70, 64)) && !direct(ints(8, 64, 64))
        @test generic_layout(ints(64, 70, 64))[2][1] ==
            (a = (64, 72), b = (72, 64), c = nothing, intermediate = nothing, blockrows = 64, mc = 16)
        # Tiles of 32 or 64 columns, on fewer rows of the array for fewer than
        # four of them; fewer than 32 columns have a design for their size.
        tiles(N) = (l = generic_layout(ints(100, 64, N))[1]; (l.n, l.rows))
        @test tiles.((32, 63, 64, 100, 128, 255, 256, 5000)) ==
            ((32, 1), (32, 1), (32, 2), (32, 3), (32, 4), (32, 4), (64, 4), (64, 4))
        @test !is_generic(ints(100, 64, 31))
        # The widest tiles along `K` that the product has one of.
        @test [generic_layout(ints(100, K, 64))[1].k for K in (8, 20, 40, 64, 1000)] == [8, 16, 40, 64, 64]
        layout = generic_layout(ints(132, 100, 300))[1]
        s = only(layout.stages)
        @test (layout.m, layout.k, s.M, s.K, s.bands, s.cols) == (32, 64, 132, 100, 1, 5)
        # The cores are told of two whole tiles along `K` and nothing to skip.
        h = generic_headers([s]; layout.k, layout.n, layout.rows, cols = 8, strips = true)
        @test h[:, 1] == [1, 2, 11, 64, 2, 1, 1] && h[:, 6] == [1, 2, 11, 64, 2, 1, 0]
        @test generic_headers([s]; layout.k, layout.n, layout.rows, cols = 8)[5:6, 1] == [1, 29]

        program(layout; kwargs...) = IRON.generic_program(layout; cols = 8, header = 4, kwargs...)
        p = program(layout)
        transfers(name) = [t for t in IRON.transfers(p.runtime) if t.endpoint.fifo.name == name]
        # The buffer of headers ends in a tile of zeros, of which the last tile
        # of A takes its first 28 columns ahead of the 36 that A has left.
        @test p.argtypes[4] === Tile{Int8, Tuple{32, 64 * 9}}
        a = transfers("a_in2")
        @test first.(a[1].parts) == [4, 1, 4, 1]
        H, A = LinearIndices((32, 576)), LinearIndices((132, 100))
        @test a[1].parts[3].second(H) == view(H, :, 513:540)
        @test a[1].parts[2].second(A) == view(A, 33:64, 1:64) && a[1].parts[4].second(A) == view(A, 33:64, 65:100)
        # The last block of rows starts a tile before the end.
        @test transfers("a_in5")[end].parts[1].second(A) == view(A, 101:132, 1:64)
        # The design is the same for every size, and its cores have no branch on
        # a column to count from.
        canonical(M, K, N) = generate_mlir(program(generic_layout(ints(M, K, N))[1]; canonical = true))
        mlir = canonical(132, 100, 300)
        @test mlir == canonical(164, 4000, 1000) && mlir != canonical(132, 100, 100)
        @test occursin("vector<64xi8>", mlir)

        # Operands that the cores decode: a microfloat per byte like `BFloat16`,
        # with `K` in whole 32-bit words.
        bytes_op(M, K, N) = [
            statement(nothing, host_array(Float32, M, N), host_array(Float8_E4M3FN, M, K), host_array(BFloat16, K, N), []),
        ]
        @test direct(bytes_op(132, 700, 300)) && !direct(bytes_op(132, 702, 300))
        layout = generic_layout(bytes_op(132, 700, 300))[1]
        @test program(layout).argtypes[4] === Tile{Float8_E4M3FN, Tuple{layout.m, 64 * 8}}
    end

    @testset "a design for every size" begin
        # The cores of a shape-generic design are the same whatever the sizes:
        # only the runtime sequence differs.
        class = GenericClass(64, 64, 4, 8)
        seq(M, K, N) = generate_sequence(generic_program(generic_stage(M, K, N, class), class))
        cores(M, K, N) = begin
            mlir = generate_mlir(generic_program(generic_stage(M, K, N, class), class))
            mlir[1:(findfirst("\"aie.runtime_sequence\"", mlir).start - 1)]
        end
        @test cores(512, 64, 256) == cores(1000, 1000, 1000)
        @test seq(512, 64, 256) != seq(1000, 1000, 1000)
        # The buffers: A, B and C as they are, and the headers.
        @test occursin("memref<1000x1000xbf16>", seq(1000, 1000, 1000))
        @test occursin("%arg3: memref<512x64xbf16>)", seq(1000, 64, 1000))
    end
end
