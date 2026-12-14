# Tests for designs that run runtime sequences other than their own: making the
# instructions of a sequence for a compiled design, and the shape-generic matrix
# product built on that. The host-side checks need neither the toolchain nor an
# NPU; the one that compares instructions with a full build runs aiecc.

using IRON: MatMulStage, GenericLayout, generic_headers, write_header!, result_parts,
    splice_sequence, generate_sequence, generic_stage, generic_program, generic_class,
    GenericClass, is_generic, MatMulOp

# The values of a header column as the cores read them (see `IRON.header_value`).
read_header(column, i) = Int(reinterpret(UInt16, column[2i - 1])) + 65536 * Int(reinterpret(UInt16, column[2i]))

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
        @test !isempty(compiled.checkpoint)
        quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)
        same = quiet(() -> IRON.instructions(compiled, p; cache = false))
        @test same.insts == compiled.insts
        larger = add_one_words_program(4096)
        full = quiet(() -> IRON.compile(larger; cache = false))
        @test quiet(() -> IRON.instructions(compiled, larger; cache = false)).insts == full.insts
        @test quiet(() -> IRON.instructions(compiled, larger; cache = false)).insts != compiled.insts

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
        write_header!(column, [3, 70000, 1, 0])
        @test [read_header(column, i) for i in 1:4] == [3, 70000, 1, 0]
        @test_throws "not negative" write_header!(column, [-1])
        @test_throws "16-bit elements" write_header!(zeros(Float32, 8), [1])

        # 130 x 100 x 70 on two rows of cores: three blocks of rows, one pass, so
        # three columns of the array with a tile each, one tile of K whole and one
        # that counts from column 29; the other columns take B's two tiles off
        # their FIFO.
        s = generic_stage(130, 100, 70, GenericClass(64, 64, 2, 8))
        @test (s.bands, s.cols, s.M, s.K, s.N) == (1, 3, 130, 100, 70)
        h = generic_headers([s]; k = 64, n = 64, rows = 2, cols = 8)
        @test h[:, 1] == h[:, 3] == [1, 1, 29, 0]
        @test h[:, 4] == h[:, 8] == [0, 0, 1, 2]
        # Whole tiles of K count from the start; more rows of A make more passes.
        s = generic_stage(2048, 128, 512, GenericClass(64, 64, 4, 8))
        h = generic_headers([s]; k = 64, n = 64, rows = 4, cols = 8)
        @test all(==([4 * 2, 2, 1, 0]), eachcol(h))
    end

    @testset "which products and designs" begin
        a(M, N) = NPUArray{BFloat16, 2}(nothing, zeros(BFloat16, M, N))
        c(M, N) = NPUArray{Float32, 2}(nothing, zeros(Float32, M, N))
        op(M, K, N; out = c(M, N)) = [MatMulOp(nothing, out, a(M, K), a(K, N), [])]
        @test is_generic(op(64, 64, 64)) && is_generic(op(1000, 130, 70)) && is_generic(op(16, 64, 17))
        # Columns of A and B start on 32-bit words, and each operand is a tile.
        @test !is_generic(op(65, 64, 64)) && !is_generic(op(64, 63, 64))
        @test !is_generic(op(14, 64, 64)) && !is_generic(op(64, 62, 64)) && !is_generic(op(64, 64, 15))
        @test !is_generic(op(64, 64, 64; out = NPUArray{BFloat16, 2}(nothing, zeros(BFloat16, 64, 64))))
        try
            IRON.SHAPE_GENERIC[] = false
            @test !is_generic(op(64, 64, 64))
        finally
            IRON.SHAPE_GENERIC[] = true
        end
        # Tiles as narrow as four rows of the array allow, a row of cores for each
        # tile of the columns; blocks of rows as narrow as take one pass over the
        # array, a column of cores for each block, in powers of two.
        @test generic_class(16, 16) == GenericClass(16, 16, 1, 1)
        @test generic_class(130, 64) == GenericClass(32, 16, 4, 8)
        @test generic_class(256, 100) == GenericClass(32, 32, 4, 8)
        @test generic_class(4096, 150) == GenericClass(64, 64, 3, 8)
        @test generic_class(64, 10_000) == GenericClass(16, 64, 4, 4)
    end

    @testset "results of columns that are not whole tiles" begin
        g = GenericLayout(; cols = 8, header = 4, discard = 5)
        parts(N, rows) = result_parts(generic_stage(64, 64, N, GenericClass(64, 64, rows, 8)), 1:64, 64, cld(N, rows * 64), g; n = 64, rows)
        # Whole tiles: one part.
        @test length(parts(512, 4)) == 1
        # 1000 columns: 15 tiles, then one that ends them.
        p = parts(1000, 4)
        @test length(p) == 2 && first.(p) == [3, 3]
        C = LinearIndices((64, 1000))
        @test p[2].second(C) == view(C, 1:64, 937:1000)
        # 70 columns on two rows: a tile, the one that ends them.
        @test length(parts(70, 2)) == 2
        # 320 columns on four rows: 5 tiles, and 3 that compute the last again.
        p = parts(320, 4)
        @test first.(p) == [3, 5] && length(p[2].second(zeros(64 * 64 * 4))) == 3 * 64 * 64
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
        # The buffers: A, B and C as they are, the headers and the discard buffer.
        @test occursin("memref<1000x1000xbf16>", seq(1000, 1000, 1000))
        @test occursin("memref<512x64xbf16>", seq(1000, 64, 1000))
        @test occursin("memref<16384xf32>", seq(1000, 64, 1000))
    end
end
