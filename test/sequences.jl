# Runtime sequences that run on a design compiled for another program: the text of
# one, putting it into a placed design, and its instructions, which are compared
# with those of a full build of its program. That runs aiecc and Peano, and nothing
# here needs an NPU; `npu.jl` runs a sequence on one.

const Words = Tile{Int32, Tuple{256}}

function add_one_words(a, b)
    for i in 1:256
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

function add_two_words(a, b)
    for i in 1:256
        b[i] = a[i] + Int32(2)
    end
    return nothing
end

# The same design for host buffers of `n` words: the worker takes an object at a
# time, as many as the host sends.
function add_one_words_program(n; drain = true, names = ("in", "out"), kernel = add_one_words, depth = 2)
    of_in = ObjectFifo{Words}(names[1]; depth)
    of_out = ObjectFifo{Words}(names[2])
    rt = Runtime()
    start!(rt, Worker(kernel, [consumer(of_in), producer(of_out)]))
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
        spliced = IRON.splice_sequence(design, sequence)
        # The old sequence is gone, the new one names the allocations as the
        # design does, and what follows the sequence is kept.
        @test !occursin("memref<16xi32>", spliced)
        @test occursin("({ @in__shim_alloc @out })", spliced)
        @test occursin("    aie.end\n  } loc(#loc1)\n}", spliced)
        @test occursin("aie.shim_dma_allocation @in__shim_alloc", spliced)
        @test_throws "does not allocate" IRON.splice_sequence(design, "\"aie.runtime_sequence\"() ({ @c_out1 })")
        # The allocation of a FIFO `in` is that of one named `in__shim_alloc` too.
        @test_throws "ends in `__shim_alloc`" IRON.splice_sequence(design, "\"aie.runtime_sequence\"() ({ @in__shim_alloc @out })")
        @test_throws "has no runtime sequence" IRON.splice_sequence("module {}", sequence)
        @test_throws "does not end" IRON.splice_sequence(design[1:(findfirst("} loc(#loc3)", design).start - 1)], sequence)
        # MLIR quotes a name that is not an identifier.
        quoted = replace(design, "@in__shim_alloc" => "@\"in-1__shim_alloc\"", "@out(" => "@\"1out\"(")
        spliced = IRON.splice_sequence(quoted, "\"aie.runtime_sequence\"() ({ @\"in-1\" @\"1out\" })")
        @test occursin("({ @\"in-1__shim_alloc\" @\"1out\" })", spliced)
    end

    @testset "sequences that only a design checks" begin
        # A sequence on its own may leave a FIFO of the design unused, which a
        # whole program may not.
        p = add_one_words_program(1024; drain = false)
        @test_throws "has no consumer" generate_mlir(p)
        sequence = IRON.generate_sequence(p)
        @test startswith(sequence, "\"aie.runtime_sequence\"()")
        @test count("aiex.dma_configure_task_for", sequence) == 1
        # Its own steps are still checked.
        q = add_one_words_program(1024)
        push!(q.runtime.sequence, IRON.Await(IRON.transfers(add_one_words_program(1024).runtime)[1]))
        @test_throws "before it is started" IRON.generate_sequence(q)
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
        # A depot path may have `=` and `:` in it.
        @test relocated("\"/home/a=b/.julia/artifacts/$one/bin/aiecc\", \"--peano=/home/a=b/.julia/artifacts/$two\"") ==
            "\"/new/a/$one/bin/aiecc\", \"--peano=/new/b/$two\""
        @test relocated("\"--path=/x:y/$one/bin:/usr/bin\"") == "\"--path=/new/a/$one/bin:/usr/bin\""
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
        # So is a program of other workers or FIFOs, which the design would run as
        # it is.
        @test_throws "worker 1 has other kernel" IRON.instructions(compiled, add_one_words_program(1024; kernel = add_two_words))
        @test_throws "FIFO \"in\" is another" IRON.instructions(compiled, add_one_words_program(1024; depth = 3))
        rt = Runtime()
        fill!(rt, producer(ObjectFifo{Words}("in")), 1)
        drain!(rt, consumer(ObjectFifo{Words}("out")), 2)
        @test_throws "the design and the program have 1 and 0 workers" IRON.instructions(compiled, Program(npu2, rt, [Words, Words]))

        # FIFOs whose names MLIR quotes.
        names = ("in-1", "1out")
        compiled = quiet(() -> IRON.compile(add_one_words_program(1024; names); cache = false, checkpoint = true))
        full = quiet(() -> IRON.compile(add_one_words_program(2048; names); cache = false))
        @test quiet(() -> IRON.instructions(compiled, add_one_words_program(2048; names); cache = false)).insts == full.insts

        # A relative work directory is one of the directory the build is started
        # in, though `aiecc` runs in it.
        mktempdir() do dir
            cd(dir) do
                quiet(() -> IRON.compile(add_one_words_program(1024); workdir = "build", cache = false))
                @test isfile(joinpath("build", "aiecc.log")) && !ispath(joinpath("build", "build"))
            end
        end
    end
end
