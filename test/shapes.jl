# Tests for what a build says of a design, such as that a core is too large, and of
# what Peano makes of the code of a core. They run `aiecc` and need no NPU.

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

# A program whose core keeps 32 vectors at a time, more than its registers hold, on a stack of `stack_size` bytes.
function many_vectors!(a::OverflowBuf, b::OverflowBuf)
    v = ntuple(i -> IRON.vload(IRON.Vec{16, Int32}, a, 16 * (i - 1) + 1), Val(32))
    Base.Cartesian.@nexprs 32 i -> IRON.vstore!(v[33 - i] + v[i] * v[(5 * i) % 32 + 1], b, 16 * (i - 1) + 1)
    b[1000] = OVERFLOW_SALT
    return nothing
end
function short_of_stack_program(stack_size = 64)
    of_in = ObjectFifo{OverflowBuf}("in")
    of_out = ObjectFifo{OverflowBuf}("out")
    rt = Runtime()
    start!(rt, Worker(many_vectors!, [consumer(of_in), producer(of_out)]; stack_size))
    fill!(rt, producer(of_in), 1)
    drain!(rt, consumer(of_out), 2)
    return Program(npu2, rt, [OverflowBuf, OverflowBuf])
end

@testset "the mode that a narrowing instruction finds" begin
    # A `vsrs.4x` reads lanes of 32 bits here and a `vsrs.2x` lanes of 64, each under a
    # mode that is set before it. Peano builds before 22.0.0+3 set the one for the next `>>`
    # too early, and the narrowing before it then gave other numbers.
    A = Tile{Int32, Tuple{256}}
    mktempdir() do dir
        program = kernel_program(shifts_and_limits!, A, A, Tile{Int8, Tuple{256}}; stack_size = 4096)
        redirect_stdio(() -> IRON.compile(program; workdir = dir, cache = false); stdout = devnull, stderr = devnull)
        code = only(filter(f -> startswith(f, "peano-opted_") && endswith(f, ".ll"), readdir(dir)))
        llc = joinpath(IRON.AIE_LLVM_Toolchain_jll.artifact_dir, "bin", "llc")
        command = `$llc -O2 --march=aie2p --filetype=asm -o $(joinpath(dir, "core.s")) $(joinpath(dir, code))`
        run(Cmd(command; env = IRON.aiecc().env))
        mode, found = nothing, Tuple{String, String}[]
        for line in eachline(joinpath(dir, "core.s"))
            narrowing = match(r"\bvsrs\.(\dx)", line)
            narrowing === nothing || push!(found, (narrowing[1], mode))
            set = match(r"\bcrsrsmode, #(\d)", line)
            set === nothing || (mode = set[1])
        end
        @test Set(found) == Set([("4x", "0"), ("2x", "1")])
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
        # A launch says it in its own words, of the build and of what is kept of it.
        program = short_of_stack_program(128)
        said(err) = "the launch needs $(err.needed) bytes and has $(err.given)"
        for _ in 1:2
            @test_throws "IRON: the launch needs $(err.needed) bytes and has 128" quiet(() -> IRON.compile_launch(said, program))
        end
    end

    # Of a loop with nothing but a division in it, on which the core compiler has failed.
    @testset "a division alone in a loop" begin
        for T in (Float32, BFloat16)
            A = Tile{T, Tuple{64}}
            kernel = OnLanes{Tuple{typeof(/)}, 16}()
            compiled = redirect_stdio(() -> IRON.compile(kernel_program(kernel, A, A, A); cache = false); stdout = devnull, stderr = devnull)
            @test !isempty(compiled.xclbin)
        end
    end
end
