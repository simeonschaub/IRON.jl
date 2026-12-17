# Tests for the introspection tools (`@device_code_mlir` and the others, and the
# `IRON.code_...` functions): what they collect of an expression and what they
# print of each step. None of them needs an NPU; the last ones run `aiecc`.

using IRON: DeviceCode, DesignCode, disassemble, Instruction
using NNlib: relu, softmax, conv, maxpool

reflected(T, dims...) = NPUArray{T, length(dims)}(nothing, zeros(T, dims...))

@fuse function reflected_network!(p, h, x, W1, b1, W2, b2)
    h .= BFloat16.(relu.(W1 * x .+ b1))
    p .= softmax(W2 * h .+ b2; dims = 1)
    return p
end

@fuse reflected_conv!(y, x, w, c) = (y .= BFloat16.(maxpool(relu.(conv(x, w) .+ c), (2, 2))); y)

function reflected_add!(a::Tile{Int32, Tuple{64}}, b::Tile{Int32, Tuple{64}})
    for i in 1:64
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

function reflected_program()
    T = Tile{Int32, Tuple{64}}
    fa, fb = ObjectFifo{T}("in"), ObjectFifo{T}("out")
    rt = Runtime()
    start!(rt, Worker(reflected_add!, [consumer(fa), producer(fb)]))
    fill!(rt, producer(fa), 1)
    drain!(rt, consumer(fb), 2)
    return Program(npu2, rt, [T, T])
end

# What `tool` prints of `x`.
printed(tool, x; kwargs...) = sprint(io -> tool(io, x; kwargs...))

@testset "introspection" begin
    @testset "instruction streams" begin
        # A stream of one operation of each kind, as `aiecc` writes them.
        words = UInt32[
            0x06040100, 0x00000108, 5, 0,
            0x00, 0, 0x0001d214, 0, 0x80000001, 24,
            0x03, 0, 0x0001d200, 0, 0x00000f00, 0x00001f00, 28,
            0x01, 0, 0x0201d000, 24, 0x0a, 0x0b,
            0x81, 48, 0, 0, 0, 0, 0x0201d004, 0, 2, 0, 1024, 0,
            0x80, 16, 0x00020001, 0x01010100,
        ]
        words[4] = sizeof(words)
        header, instructions = disassemble(words)
        @test header == (version = (0, 1), generation = 4, rows = 6, columns = 8, memory_rows = 1, operations = 5, bytes = sizeof(words))
        @test [i.name for i in instructions] == [:write32, :maskwrite32, :blockwrite, :address_patch, :sync]
        @test instructions[1].fields == (address = 0x0001d214, value = 0x80000001)
        @test instructions[2].fields == (address = 0x0001d200, value = 0x00000f00, mask = 0x00001f00)
        @test instructions[3].fields == (address = 0x0201d000, data = UInt32[0x0a, 0x0b])
        @test instructions[4].fields == (address = 0x0201d004, argument = 2, offset = 1024)
        @test instructions[5].fields == (column = 2, row = 0, direction = 1, channel = 1, columns = 1, rows = 1)
        @test reduce(vcat, [i.words for i in instructions]) == words[5:end]
        @test IRON.register(0x0201d004) == (col = 1, row = 0, offset = 0x0001d004)
        @test string(instructions[1]) == "write32       tile(0, 0) + 0x1d214 = 0x80000001"
        @test string(instructions[4]) == "address_patch tile(1, 0) + 0x1d004 += address of host buffer 3 + 1024 bytes"
        @test string(instructions[5]) == "sync          tile(2, 0) channel 1 from the host"
        # What is not such a stream says so.
        @test_throws "header of 4 words" disassemble(UInt32[1, 2])
        @test_throws "says 4 bytes" disassemble(UInt32[0x06040100, 0x0108, 0, 4, 0])
        unknown = copy(words[1:10])
        unknown[5], unknown[3], unknown[4] = 0x07, 1, 40
        @test_throws "operation 0x07 at word 5" disassemble(unknown)
        short = words[1:9]
        short[4] = sizeof(short)
        @test_throws "ends within an operation" disassemble(short)
        miscounted = copy(words)
        miscounted[3] = 4
        @test_throws "says 4 operations" disassemble(miscounted)
    end

    N = 1024
    W1, b1 = reflected(BFloat16, 512, 784), reflected(BFloat16, 512)
    W2, b2 = reflected(BFloat16, 10, 512), reflected(BFloat16, 10)
    x, h, p = reflected(BFloat16, 784, N), reflected(BFloat16, 512, N), reflected(Float32, 10, N)

    @testset "an expression that is only compiled" begin
        IRON.empty_plans!()
        seen = Ref("")
        code = @device_code launch = false begin
            reflected_network!(p, h, x, W1, b1, W2, b2)
            # Nothing ran, so nothing on the host reads a result.
            seen[] = try
                Array(p)
                "read"
            catch err
                sprint(showerror, err)
            end
        end
        @test code isa DeviceCode && !code.launch
        @test occursin("was not run: the expression it is in is only compiled (`launch = false`)", seen[])
        # Afterwards the arrays are as they were.
        @test h.undefined === nothing && p.undefined === nothing
        @test Array(p) == zeros(Float32, 10, N)
        @test length(code) == 1 && length(code.runs) == 1 && isempty(code.designs)
        @test code[1] isa DesignCode && collect(code) == [code[1]] && code[end] === code[1]
        @test only(code.runs).scheduled === :new
        @test only(only(code.runs).launches).planned === :none
        # Nothing was planned or compiled for it.
        @test isempty(IRON.PLANS) && isempty(IRON.GENERIC_DESIGNS)
        @test code[1].compiled === nothing

        plan = printed(IRON.code_plan, code)
        @test plan == sprint(show, MIME"text/plain"(), code)
        @test occursin("IRON.DeviceCode: 1 run of statements in 1 launch (compiled only: nothing was launched)", plan)
        @test occursin("run 1: 2 statements in 1 launch; shape-generic designs on; schedule: made now", plan)
        @test occursin("statements 1:2; plan: none: nothing was launched", plan)
        @test occursin("design: shape-generic, on 8 columns of cores; not compiled", plan)
        @test occursin("tiles: A 64 × 64 BFloat16, B 64 × 64 BFloat16, result 64 × 64; 4 rows of cores", plan)
        @test occursin("buffers: 8, the last one the headers", plan)
        @test occursin("product 1: 512 × 784 BFloat16 by 784 × 1024 BFloat16, stored as BFloat16, Epilogue(BFloat16(relu(+(x, a1))))", plan)
        @test occursin("1 band on 8 columns of cores, 64 rows of a tile\n      its arrays are used where they are", plan)
        @test occursin("1 band on 1 column of cores, 16 rows of a tile\n      padded stand-ins: A 64 × 512, result 32 × 1024", plan)
        @test string(code) == "IRON.DeviceCode(1 run of statements, 1 design)"
        @test occursin("run 1, launch 1: 2 matrix products", printed(IRON.code_plan, code[1]))

        # The schedule is the session's the second time.
        again = @device_code launch = false reflected_network!(p, h, x, W1, b1, W2, b2)
        @test only(again.runs).scheduled === :session

        @testset "the npu IR" begin
            recorded = printed(IRON.code_npu, code; pass = :record)
            @test startswith(recorded, "# run 1: 2 statements in 1 launch, after `record`\nIR ")
            @test count("npu.matmul", recorded) == 2 && !occursin("npu.stage", recorded)
            fused = printed(IRON.code_npu, code; pass = :fuse)
            @test count("npu.stage", fused) == 2 && !occursin("npu.launch", fused)
            launches = printed(IRON.code_npu, code)
            @test count("npu.stage", launches) == 2 && count("npu.launch", launches) == 1
            @test launches == printed(IRON.code_npu, code; pass = :partition)
            # The IR of the run that a launch is of.
            @test occursin("npu.launch", printed(IRON.code_npu, code[1]))
            @test_throws "`pass` is one of :record, :fuse and :partition" IRON.code_npu(devnull, code; pass = :plan)
            # The launches are those the run was given, not what it would be
            # scheduled as now.
            IRON.SHAPE_GENERIC[] = false
            try
                @test count("npu.launch", printed(IRON.code_npu, code)) == 1
            finally
                IRON.SHAPE_GENERIC[] = true
            end
        end

        @testset "the code of the kernels" begin
            lowered = printed(IRON.code_lowered, code)
            @test startswith(lowered, "# run 1, launch 1: 2 matrix products\n# kernel staged_core(")
            @test occursin("of workers 1:32\nCodeInfo(", lowered)
            typed = printed(IRON.code_typed, code)
            @test occursin("of workers 1:32\nCodeInfo(", typed) && occursin("=> Nothing", typed)
            # The functions of the launch are placeholders in the template.
            @test occursin("store_column!", typed)
            @test length(printed(IRON.code_typed, code; optimize = false)) != length(typed)
            warned = printed(IRON.code_warntype, code)
            @test occursin("MethodInstance for IRON.staged_core(", warned) && occursin("Body::Nothing", warned)
            structured = printed(IRON.code_structured, code)
            @test occursin("of workers 1:32\nIR ", structured)
            @test occursin(r"# spliced for store_column!\(::IRON\.Hole\{0x[0-9a-f]+\}, .*: Epilogue\(BFloat16\(relu\(\+\(x, a1\)\)\)\)", structured)
            # One for each of the two functions, whatever the number of cores.
            @test count("# spliced for store_column!", structured) == 2
            @test occursin("julia.invoke IRON.vmax", structured)
        end

        @testset "the MLIR" begin
            mlir = printed(IRON.code_mlir, code)
            program = code[1].program
            @test mlir == "// run 1, launch 1: 2 matrix products\n" * chomp(generate_mlir(program)) * "\n"
            core = printed(IRON.code_mlir, code; core = 32)
            @test startswith(split(core, '\n')[2], "    %") && occursin("\"aie.core\"(", split(core, '\n')[2])
            @test count("\"aie.core\"(", core) == 1 && endswith(core, "}) : (index) -> index\n")
            @test_throws "the design has 32 cores; got `core = 33`" IRON.code_mlir(devnull, code; core = 33)
            @test printed(IRON.code_mlir, code; canonicalize = false) != mlir
            # A design is taken as a `DeviceCode` is.
            @test printed(IRON.code_mlir, code[1]) == chomp(generate_mlir(program)) * "\n"
            @test printed(IRON.code_mlir, program; core = 1) == printed(IRON.code_mlir, code[1]; core = 1)
        end
    end

    @testset "designs made for the sizes, and convolutions" begin
        IRON.SHAPE_GENERIC[] = false
        code = try
            @device_code launch = false reflected_network!(p, h, x, W1, b1, W2, b2)
        finally
            IRON.SHAPE_GENERIC[] = true
        end
        plan = printed(IRON.code_plan, code)
        @test occursin("shape-generic designs off", plan)
        @test occursin(r"design: made for the sizes, on \d columns? of cores; not compiled", plan)
        @test !code[1].generic && !occursin("headers", plan)
        # The switch is the run's, not what it is when the tools are asked.
        @test occursin("\"aie.core\"(", printed(IRON.code_mlir, code; core = 1))

        images, w, c = reflected(BFloat16, 28, 28, 1, N), reflected(BFloat16, 5, 5, 1, 6), reflected(BFloat16, 1, 1, 6)
        y = reflected(BFloat16, 12, 12, 6, N)
        code = @device_code launch = false reflected_conv!(y, images, w, c)
        plan = printed(IRON.code_plan, code)
        @test occursin("run 1, launch 1: 1 convolution", printed(IRON.code_plan, code[1]))
        @test occursin("design: for batches of any size, on 8 columns of cores; not compiled", plan)
        @test occursin("layout: 2 images to a core at a time, objects of 224 image and 864 result elements, 26 columns of weights", plan)
        @test occursin("convolution 1: 1024 images of 28 × 28 × 1, 6 kernels of 5 × 5, stored as BFloat16, Epilogue(BFloat16(maxpool(relu(+(x, a1)), 2)))", plan)
        @test occursin("npu.conv", printed(IRON.code_npu, code))
        @test occursin("# spliced for fused_value(", printed(IRON.code_structured, code))
        IRON.empty_plans!()
    end

    @testset "what is collected" begin
        # A product outside of `@fuse` is a run of its own, and what an
        # expression that is only compiled allocates has no device buffer.
        a, b = reflected(BFloat16, 64, 64), reflected(BFloat16, 64, 64)
        result = Ref{Any}()
        code = @device_code launch = false begin
            result[] = a * b
            reflected_network!(p, h, x, W1, b1, W2, b2)
        end
        @test length(code.runs) == 2 && length(code) == 2
        @test result[] isa NPUArray{Float32, 2} && result[].bo === nothing && size(result[]) == (64, 64)
        @test [length(r.statements) for r in code.runs] == [1, 2]
        @test occursin("run 2: 2 statements in 1 launch", printed(IRON.code_plan, code))
        @test startswith(printed(IRON.code_mlir, code; core = 1), "// run 1, launch 1: 1 matrix product\n")
        @test occursin("\n// run 2, launch 1: 2 matrix products\n", printed(IRON.code_mlir, code; core = 1))
        # The function form.
        code = IRON.device_code(() -> reflected_network!(p, h, x, W1, b1, W2, b2); launch = false)
        @test length(code) == 1
        # The statements that an enclosing `@fuse` has queued are the expression's.
        code = @device_code launch = false @fuse begin
            h .= BFloat16.(relu.(W1 * x .+ b1))
            p .= softmax(W2 * h .+ b2; dims = 1)
        end
        @test only(code.runs).statements |> length == 2
        # A task that the expression spawns is collected with it; another is not.
        asked = Channel{Nothing}(1)
        other = @async (take!(asked); IRON.CAPTURE[])
        code = @device_code launch = false begin
            fetch(Threads.@spawn reflected_network!(p, h, x, W1, b1, W2, b2))
            put!(asked, nothing)
            @test fetch(other) === nothing
        end
        @test length(code.runs) == 1 && h.undefined === nothing
        @test IRON.CAPTURE[] === nothing

        # Nothing to show is an error of the macros that show, as in the GPU packages.
        @test_throws "nothing was launched or compiled while evaluating the given expression" @device_code_mlir 1 + 1
        @test_throws "nothing was launched or compiled" @device_code_plan devnull launch = false 1 + 1
        empty = @device_code 1 + 1
        @test isempty(empty) && length(empty) == 0
        @test_throws "no statement of an `@fuse` expression was queued" IRON.code_npu(devnull, empty)
        @test_throws "there is no design to show" IRON.code_mlir(devnull, empty)

        # The macros print to the `io` they are given, with the keywords of the
        # function, and return nothing.
        io = IOBuffer()
        @test (@device_code_npu io launch = false pass = :fuse reflected_network!(p, h, x, W1, b1, W2, b2)) === nothing
        text = String(take!(io))
        @test occursin("after `fuse`", text) && !occursin("npu.launch", text)
        @device_code_plan io launch = false reflected_network!(p, h, x, W1, b1, W2, b2)
        @test occursin("IRON.DeviceCode: 1 run of statements", String(take!(io)))
        @test_throws "takes one `io`" macroexpand(@__MODULE__, :(@device_code_mlir io io2 f()))
        @test_throws "takes an expression" macroexpand(@__MODULE__, :(@device_code_mlir))
        @test_throws "takes `launch = ...` and `dir = ...`" macroexpand(@__MODULE__, :(@device_code io f()))

        # An expression that throws has what it did until then shown, and the
        # arrays are as they were.
        thrown = try
            @device_code_npu io launch = false begin
                reflected_network!(p, h, x, W1, b1, W2, b2)
                error("after the network")
            end
        catch err
            err
        end
        @test thrown isa ErrorException && thrown.msg == "after the network"
        @test occursin("npu.launch", String(take!(io)))
        @test h.undefined === nothing && p.undefined === nothing
        IRON.empty_plans!()
    end

    @testset "one kernel" begin
        T = Tile{Int32, Tuple{64}}
        typed = IRON.code_typed(reflected_add!, (T, T))
        @test only(typed) isa Pair{Core.CodeInfo, DataType} && last(only(typed)) === Nothing
        @test IRON.code_typed(reflected_add!, Tuple{T, T}; optimize = false) isa Vector
        @test only(IRON.code_lowered(reflected_add!, (T, T))) isa Core.CodeInfo
        @test occursin("Body::Nothing", sprint(io -> IRON.code_warntype(io, reflected_add!, (T, T))))
        ir = IRON.code_structured(reflected_add!, (T, T))
        @test ir isa IRON.RegionIR.IR && occursin("scf.for", sprint(show, MIME"text/plain"(), ir))
        mlir = sprint(io -> IRON.code_mlir(io, reflected_add!, (T, T)))
        @test occursin(r"func\.func @\"reflected_add!\"\(%arg0: memref<64xi32>, %arg1: memref<64xi32>\)", mlir)
        @test occursin("scf.for", mlir) && occursin("arith.addi", mlir)
        @test sprint(io -> IRON.code_mlir(io, reflected_add!, (T, T); canonicalize = false)) != mlir
        # What a core cannot run is the kernel compiler's error here too.
        @test_throws "must return nothing" IRON.code_structured((a, b) -> 1, (T, T))
    end

    @testset "a design written by hand" begin
        program = reflected_program()
        @test printed(IRON.code_mlir, program) == chomp(generate_mlir(program)) * "\n"
        @test occursin("\"aie.runtime_sequence\"", printed(IRON.code_sequence, program))
        @test startswith(printed(IRON.code_typed, program), "# kernel reflected_add!(::Tile{Int32, Tuple{64}}, ::Tile{Int32, Tuple{64}}), of worker 1\nCodeInfo(")
        @test startswith(printed(IRON.code_structured, program), "# kernel reflected_add!(")
        @test_throws "is not of an `@fuse` expression" IRON.code_npu(devnull, DesignCode(program))
        plan = printed(IRON.code_plan, program)
        @test plan == "design \"main\"\n  1 worker (1 kernel), 2 FIFOs, 2 host buffers\n  design: not compiled\n"

        # Compiling is collected, launched or not.
        code = @device_code launch = false IRON.compile(program)
        compiled = code[1].compiled
        @test length(code) == 1 && isempty(code.runs) && compiled isa IRON.CompiledProgram
        @test occursin(r"design: (built by `aiecc` now|from the on-disk cache)\n  instructions: \d+ words", printed(IRON.code_plan, code))
        @test occursin("from the on-disk cache", printed(IRON.code_plan, @device_code launch = false IRON.compile(program)))

        insts = printed(IRON.code_insts, compiled)
        header, instructions = disassemble(compiled.insts)
        @test startswith(insts, "# $(length(compiled.insts)) words: $(length(instructions)) operations for a device of 8 columns and 6 rows (format 0.1)\n")
        @test count("address_patch", insts) == 2 && occursin("+= address of host buffer 2", insts)
        @test occursin(r"sync          tile\(\d, 0\) channel 0 to the host", insts)
        raw = split(printed(IRON.code_insts, compiled; raw = true))
        @test parse.(UInt32, raw; base = 16) == compiled.insts

        # The design of a program is compiled when a tool needs it to be.
        d = DesignCode(program)
        @test printed(IRON.code_insts, d) == insts && d.compiled isa IRON.CompiledProgram

        # A run that is not launched: the design is collected, and nothing runs.
        a, b = reflected(Int32, 64), reflected(Int32, 64)
        code = @device_code launch = false IRON.run!(compiled, a, b)
        @test code[1].compiled === compiled && compiled.kernel === nothing

        # What `aiecc` makes on the way takes a build, once for a design.
        llvm = printed(IRON.code_llvm, code)
        @test occursin(r"^; design \"main\"\n; core program canonical_[0-9A-F]+, of 1 core: main_core_\d_\d\n", llvm)
        @test occursin("target triple = \"aie2p\"", llvm) && occursin("define void @", llvm)
        @test !occursin("ModuleID", llvm) && occursin("ModuleID", printed(IRON.code_llvm, code; raw = true))
        build = code[1].build
        @test isfile(joinpath(build, "aiecc.log")) && isfile(joinpath(build, "placed.mlir"))
        @test printed(IRON.code_llvm, code; optimize = false) != llvm
        native = printed(IRON.code_native, code)
        @test occursin(r"^; design \"main\"\n; core program canonical_", native)
        @test occursin(".globl", native) && occursin("// -- Begin function", native)
        @test code[1].build == build

        # Everything, in a directory.
        mktempdir() do dir
            written = @device_code launch = false dir = dir IRON.compile(program)
            @test written isa DeviceCode
            @test read(joinpath(dir, "plan.txt"), String) == printed(IRON.code_plan, written)
            sub = joinpath(dir, "design1")
            for file in (
                    "lowered.jl", "typed.jl", "warntype.txt", "structured.rir", "design.mlir", "sequence.mlir",
                    "insts.txt", "unopt.ll", "opt.ll", "native.asm", "insts.bin", "design.xclbin",
                )
                @test filesize(joinpath(sub, file)) > 0
            end
            @test read(joinpath(sub, "design.mlir"), String) == chomp(generate_mlir(program)) * "\n"
            @test reinterpret(UInt32, read(joinpath(sub, "insts.bin"))) == compiled.insts
            @test isfile(joinpath(sub, "aiecc", "aiecc.log"))
            @test any(endswith(".elf"), [file for (_, _, files) in walkdir(joinpath(sub, "aiecc")) for file in files])
            @test_throws "nothing to write" IRON.write_code(joinpath(dir, "none"), DeviceCode(false))
        end
    end

    @testset "a launch that is compiled for a tool" begin
        # The instructions and the runtime sequence of a launch that has not run
        # take its design, which is compiled as the launch would compile it.
        a, b, c = reflected(BFloat16, 64, 64), reflected(BFloat16, 64, 64), reflected(Float32, 64, 64)
        IRON.empty_plans!()
        code = @device_code launch = false mul!(c, a, b)
        @test occursin("design: shape-generic, on 4 columns of cores; not compiled", printed(IRON.code_plan, code))
        sequence = printed(IRON.code_sequence, code)
        @test occursin("\"aie.runtime_sequence\"", sequence) && occursin("memref<64x64xbf16>", sequence)
        @test length(IRON.GENERIC_DESIGNS) == 1 && isempty(IRON.PLANS)
        plan = printed(IRON.code_plan, code)
        @test occursin(r"design: shape-generic, on 4 columns of cores; (built by `aiecc` now|from the on-disk cache)", plan)
        @test occursin(r"instructions: \d+ words; (built by `aiecc` now|from the on-disk cache)", plan)
        @test occursin("sync", printed(IRON.code_insts, code))
        @test code[1].ran isa IRON.Sequence
        IRON.empty_plans!()
    end
end
