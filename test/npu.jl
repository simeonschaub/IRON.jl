# Tests that run designs on an NPU: the shape-generic designs and the runtime
# sequences they are built on, each result against the host. `runtests.jl`
# includes this file when the machine has an NPU (see `npu_present`), and it also
# runs on its own:
#
#     julia --project=test test/npu.jl
#
# The first run compiles the designs, which the on-disk cache then keeps.

using IRON
using IRON: PLANS, MatMulPlan, ConvPlan, shift_round_saturate
import Microfloats
using BFloat16s: BFloat16
using NNlib: relu, softmax, conv, maxpool
using Random: Xoshiro
using Test

# Whether an NPU is there to run on: the accelerator device of the driver, unless
# `IRON_TEST_NPU=0` asks to leave it alone.
npu_present() = get(ENV, "IRON_TEST_NPU", "1") != "0" && isdir("/dev/accel") &&
    any(startswith("accel"), readdir("/dev/accel"))

# What one core running `kernel` on the tiles `a` and `b` leaves in its output
# tile, of type `C`.
function run_on_core(kernel, a::Array, b::Array, ::Type{C}) where {C <: Tile}
    A, B = Tile{eltype(a), Tuple{size(a)...}}, Tile{eltype(b), Tuple{size(b)...}}
    fa, fb, fc = ObjectFifo{A}("a"), ObjectFifo{B}("b"), ObjectFifo{C}("c")
    rt = Runtime()
    start!(rt, Worker(kernel, [consumer(fa), consumer(fb), producer(fc)]))
    fill!(rt, producer(fa), 1)
    fill!(rt, producer(fb), 2)
    drain!(rt, consumer(fc), 3)
    compiled = redirect_stdio(; stdout = devnull, stderr = devnull) do
        IRON.compile(Program(npu2, rt, [A, B, C]))
    end
    c = NPUArray{eltype(C)}(undef, C)
    IRON.run!(compiled, NPUArray(a), NPUArray(b), c)
    IRON.close_design!(compiled)
    return Array(c)
end

function widened_difference!(a::Tile{Float32, Tuple{16}}, b::Tile{BFloat16, Tuple{16}}, o::Tile{Float32, Tuple{16}})
    wide = Vec{16, Float32}(vload(Vec{16, BFloat16}, b, 1))
    vstore!(vload(Vec{16, Float32}, a, 1) - wide, o, 1)
    return nothing
end

function narrows_one!(a::Tile{Int32, Tuple{64}}, b::Tile{Int32, Tuple{64}}, o::Tile{Int8, Tuple{64}})
    vstore!(vsrs(Vec{64, Int8}, vload(Vec{64, Int32}, a, 1), Int32(2)), o, 1)
    return nothing
end

# A fused function that shifts its `Int32` lanes right.
halved(v) = v >> 1

function shifted_right!(a::Tile{T, Tuple{N}}, b::Tile{T, Tuple{N}}, o::Tile{T, Tuple{N}}) where {T, N}
    vstore!(xor(vload(Vec{N, T}, a, 1) >> 3, vload(Vec{N, T}, b, 1) >> 1), o, 1)
    return nothing
end

# 2 where `a < b`, 1 where `a == b` and 0 elsewhere.
function orders!(a::Tile{BFloat16, Tuple{N}}, b::Tile{BFloat16, Tuple{N}}, o::Tile{BFloat16, Tuple{N}}) where {N}
    V = Vec{N, BFloat16}
    x, y = vload(V, a, 1), vload(V, b, 1)
    vstore!(vselect(vlt(x, y), V(2), vselect(veq(x, y), V(1), V(0))), o, 1)
    return nothing
end

if npu_present()
    @testset "one core on the NPU" begin
        @testset "subtracting a widened vector" begin
            # Small integers, so that every difference is exact.
            a = Float32[3i - 20 for i in 1:16]
            b = BFloat16[7 - i for i in 1:16]
            c = run_on_core(widened_difference!, a, b, Tile{Float32, Tuple{16}})
            @test c == a .- Float32.(b)
        end

        @testset "narrowing saturates and rounds halves upwards" begin
            a = Int32[-1000, -514, -513, -512, -6, -2, -1, 0, 1, 2, 5, 6, 506, 509, 510, 1000]
            a = repeat(a, 4)
            c = run_on_core(narrows_one!, a, a, Tile{Int8, Tuple{64}})
            @test c == [IRON.shift_round_saturate(Int8, x, 2) for x in a]
            @test extrema(c) == (-128, 127)
        end

        @testset "BFloat16 lanes compare as numbers" begin
            # Signed zeros and NaNs among ordinary values.
            x = BFloat16[0.0, -0.0, -0.0, 0.0, -0.0, NaN, 1.0, NaN, -1.5, 2.0, 3.0, -3.0, 0.5, -0.0, 0.0, 7.0]
            y = BFloat16[-0.0, 0.0, -0.0, 0.0, 1.0, 1.0, NaN, NaN, -1.5, 3.0, 2.0, -2.0, 0.5, -1.0, -1.0, 7.0]
            for N in (16, 32)
                a, b = repeat(x, N ÷ 16), repeat(y, N ÷ 16)
                c = run_on_core(orders!, a, b, Tile{BFloat16, Tuple{N}})
                @test c == BFloat16.(2 .* (a .< b) .+ (a .== b))
            end
        end

        @testset "right shifts of signed lanes" begin
            rng = Xoshiro(3)
            for (T, N) in ((Int8, 64), (Int16, 32), (Int32, 16))
                a, b = rand(rng, T, N), rand(rng, T, N)
                a[1:4] .= (typemin(T), typemax(T), T(-1), T(7))
                c = run_on_core(shifted_right!, a, b, Tile{T, Tuple{N}})
                @test c == @. xor(a >> 3, b >> 1)
            end
        end
    end
end

if npu_present()
    @testset "on the NPU" begin
        rng = Xoshiro(7)
        # Small integers, so that every product and sum is exact in `Float32` and
        # in `BFloat16` and the results are compared for equality.
        ints(dims...) = BFloat16.(rand(rng, -4:4, dims...))
        exact(x) = Float32.(Float64.(x))
        quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)
        matmul_plans() = [p for p in values(PLANS) if p isa MatMulPlan]
        generic_plans() = count(p -> p.header !== nothing, matmul_plans())
        designs() = length(unique(IRON.design, matmul_plans()))
        stand_ins() = sum(p -> length(p.inputs) + length(p.outputs), matmul_plans())
        # The statements that `f()` queues, without running them.
        function queued(f)
            storage = task_local_storage()
            storage[IRON.PENDING_KEY] = IRON.Statement[]
            try
                f()
                return copy(storage[IRON.PENDING_KEY])
            finally
                delete!(storage, IRON.PENDING_KEY)
            end
        end

        @testset "another sequence on a compiled design" begin
            words(n) = Tile{Int32, Tuple{n}}
            function add_one_tile(a, b)
                for i in 1:256
                    b[i] = a[i] + Int32(1)
                end
                return nothing
            end
            function program(n)
                of_in, of_out = ObjectFifo{words(256)}("in"), ObjectFifo{words(256)}("out")
                rt = Runtime()
                start!(rt, Worker(add_one_tile, [consumer(of_in), producer(of_out)]))
                fill!(rt, producer(of_in), 1)
                drain!(rt, consumer(of_out), 2)
                return Program(npu2, rt, [words(n), words(n)])
            end
            compiled = quiet(() -> IRON.compile(program(256); checkpoint = true))
            for n in (256, 1024, 4096)
                sequence = quiet(() -> IRON.instructions(compiled, program(n)))
                x = NPUArray(rand(rng, Int32(-100):Int32(100), n))
                y = NPUArray(zeros(Int32, n))
                IRON.run!(sequence, x, y)
                @test Array(y) == Array(x) .+ Int32(1)
            end
            # Closing the design releases the instruction buffers of its
            # sequences with its own, and a sequence opens it again.
            sequence = quiet(() -> IRON.instructions(compiled, program(1024)))
            x, y = NPUArray(rand(rng, Int32(-100):Int32(100), 1024)), NPUArray(zeros(Int32, 1024))
            IRON.run!(sequence, x, y)
            @test sequence.instr_bo !== nothing
            @test any(w -> w.value === sequence, compiled.sequences)
            IRON.close_design!(compiled)
            @test sequence.instr_bo === nothing && sequence.kernel === nothing
            @test isempty(compiled.sequences) && compiled.kernel === nothing
            fill!(y, 0)
            IRON.run!(sequence, x, y)
            @test Array(y) == Array(x) .+ Int32(1)
            @test sequence.instr_bo !== nothing && length(compiled.sequences) == 1
            IRON.close_design!(compiled)
        end

        @testset "introspection of what runs" begin
            IRON.empty_plans!()
            printed(tool, x; kwargs...) = sprint(io -> tool(io, x; kwargs...))
            W, X, v = ints(48, 64), ints(64, 96), ints(48)
            w, x, bias = NPUArray(W), NPUArray(X), NPUArray(v)
            h = NPUArray{BFloat16}(undef, 48, 96)
            expected = BFloat16.(max.(exact(W) * exact(X) .+ exact(v), 0))
            layer!() = @fuse h .= BFloat16.(relu.(w * x .+ bias))

            # The first launch of the session makes its plan, and the next has it.
            first = quiet(() -> @device_code layer!())
            @test Array(h) == expected
            @test first.launch && length(first) == 1 && only(first.runs).scheduled === :new
            @test only(only(first.runs).launches).planned === :new
            plan = printed(IRON.code_plan, first)
            @test occursin("IRON.DeviceCode: 1 run of statements in 1 launch\n", plan)
            @test occursin("statements 1:1; plan: made now", plan)
            @test occursin(r"design: shape-generic, on \d columns? of cores; (built by `aiecc` now|from the on-disk cache)", plan)
            @test occursin(r"instructions: \d+ words; (built by `aiecc` now|from the on-disk cache)", plan)
            fill!(h, 0)
            second = @device_code layer!()
            @test Array(h) == expected
            @test only(second.runs).scheduled === :session
            plan = printed(IRON.code_plan, second)
            @test occursin("statements 1:1; plan: the launch had it", plan)
            @test occursin(r"design: shape-generic, on \d columns? of cores; of this session", plan)
            # What ran is the design of the plan: the same whether it was made
            # for this launch or was there.
            design = IRON.design(only(matmul_plans()))
            @test first[1].compiled === design && second[1].compiled === design
            @test first[1].ran === only(matmul_plans()).compiled
            @test printed(IRON.code_mlir, second) == printed(IRON.code_mlir, first)
            @test printed(IRON.code_mlir, first[1]) == chomp(generate_mlir(design.program)) * "\n"
            @test occursin("memref<96x48xbf16>", printed(IRON.code_sequence, second))
            insts = printed(IRON.code_insts, second)
            @test startswith(split(insts, '\n')[2], "# $(length(first[1].ran.insts)) words: ")
            @test occursin("address_patch", insts) && occursin("sync", insts)
            @test occursin("npu.launch", printed(IRON.code_npu, second))

            # A session that has forgotten its plans takes the design from the
            # on-disk cache, which the tools show like any other.
            IRON.empty_plans!()
            fill!(h, 0)
            third = quiet(() -> @device_code layer!())
            @test Array(h) == expected
            plan = printed(IRON.code_plan, third)
            @test occursin("plan: made now", plan)
            @test occursin("of cores; from the on-disk cache", plan) && occursin("words; from the on-disk cache", plan)
            @test printed(IRON.code_mlir, third) == printed(IRON.code_mlir, first)

            # Another run of the same launches has the plan from the session.
            other = NPUArray{BFloat16}(undef, 48, 96)
            fourth = @device_code begin
                @fuse other .= BFloat16.(relu.(w * x .+ bias))
            end
            @test Array(other) == expected
            @test occursin("plan: the launch had it", printed(IRON.code_plan, fourth))

            # An expression that is only compiled leaves the arrays as they are,
            # and what it allocates is not on the device.
            fill!(h, 1)
            made = Ref{Any}()
            code = @device_code launch = false begin
                layer!()
                made[] = NPUArray{BFloat16}(undef, 4)
            end
            @test !code.launch && all(==(1), Array(h)) && h.undefined === nothing
            @test made[].bo === nothing
            @test occursin("plan: none: nothing was launched", printed(IRON.code_plan, code))
            # Its design is the one of the plan that the session has.
            @test code[1].compiled === IRON.design(only(matmul_plans()))

            # A design written by hand, as it is compiled and as it is run.
            words = Tile{Int32, Tuple{64}}
            function increments!(a, b)
                for i in 1:64
                    b[i] = a[i] + Int32(1)
                end
                return nothing
            end
            fa, fb = ObjectFifo{words}("in"), ObjectFifo{words}("out")
            rt = Runtime()
            start!(rt, Worker(increments!, [consumer(fa), producer(fb)]))
            fill!(rt, producer(fa), 1)
            drain!(rt, consumer(fb), 2)
            compiled = Ref{Any}()
            code = quiet(() -> @device_code compiled[] = IRON.compile(Program(npu2, rt, [words, words])))
            @test length(code) == 1 && code[1].compiled === compiled[]
            a, b = NPUArray(Int32.(1:64)), NPUArray(zeros(Int32, 64))
            io = IOBuffer()
            @device_code_insts io IRON.run!(compiled[], a, b)
            @test Array(b) == 2:65
            @test occursin("# design \"main\"\n# $(length(compiled[].insts)) words: ", String(take!(io)))
            fill!(b, 0)
            @device_code_plan io launch = false IRON.run!(compiled[], a, b)
            @test all(==(0), Array(b))
            @test occursin("design \"main\"\n  1 worker (1 kernel), 2 FIFOs, 2 host buffers", String(take!(io)))
            # Nothing is collected once the expression has ended.
            IRON.run!(compiled[], a, b)
            @test Array(b) == 2:65 && IRON.CAPTURE[] === nothing
            IRON.close_design!(compiled[])
            IRON.empty_plans!()
        end

        @testset "plain products of any size" begin
            IRON.empty_plans!()
            # Whole tiles, columns and rows that are not, the smallest sizes, odd
            # sizes that take stand-ins, very tall and very wide ones, and more
            # rows than one pass over the array takes.
            shapes = [
                (64, 64, 64), (130, 700, 300), (16, 64, 16), (18, 66, 19), (63, 65, 33), (10, 64, 100),
                (2050, 64, 20), (16, 64, 4100), (1100, 130, 257), (62, 64, 63),
            ]
            for (M, K, N) in shapes
                A, B = ints(M, K), ints(K, N)
                C = quiet(() -> NPUArray(A) * NPUArray(B))
                @test Array(C) == exact(A) * exact(B)
            end
            @test generic_plans() == length(shapes)
            # Sizes with the same tiles share a design.
            @test designs() < length(shapes)
            # Each size has a design of its own with the shape-generic ones off,
            # and the same result.
            try
                IRON.SHAPE_GENERIC[] = false
                A, B = ints(130, 700), ints(700, 300)
                C = quiet(() -> NPUArray(A) * NPUArray(B))
                @test Array(C) == exact(A) * exact(B)
                @test generic_plans() == length(shapes)
            finally
                IRON.SHAPE_GENERIC[] = true
            end
        end

        @testset "fused products of any size" begin
            IRON.empty_plans!()
            for (M, K, N) in [(512, 784, 1024), (130, 700, 300), (100, 130, 77), (16, 64, 16), (33, 65, 127)]
                A, B, v = ints(M, K), ints(K, N), ints(M)
                a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
                expected = max.(exact(A) * exact(B) .+ exact(v), 0)
                c = quiet(() -> @fuse relu.(a * b .+ bias))
                @test Array(c) == expected
                h = quiet(() -> @fuse BFloat16.(relu.(a * b .+ bias)))
                @test Array(h) == BFloat16.(expected)
                # A number that the cores take at run time: another value is the
                # same launch.
                for x in (0.5f0, -1.7f0)
                    s = quiet(() -> @fuse x .* (a * b))
                    @test Array(s) ≈ x .* (exact(A) * exact(B))
                end
            end
            @test generic_plans() == length(matmul_plans()) == 15
            # The softmax of columns that a tile holds.
            for (M, K, N) in [(10, 512, 1000), (64, 100, 77), (3, 70, 16)]
                A, B, v = ints(M, K) ./ BFloat16(8), ints(K, N) ./ BFloat16(8), ints(M)
                a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
                p = quiet(() -> @fuse softmax(a * b .+ bias; dims = 1))
                @test isapprox(Array(p), softmax(exact(A) * exact(B) .+ exact(v); dims = 1); rtol = 1.0e-4, atol = 1.0e-7)
            end
            @test generic_plans() == length(matmul_plans()) == 18
        end

        @testset "networks of any size" begin
            IRON.empty_plans!()
            @fuse function network(x, W1, b1, W2, b2, W3, b3)
                h1 = BFloat16.(relu.(W1 * x .+ b1))
                h2 = BFloat16.(relu.(W2 * h1 .+ b2))
                return softmax(W3 * h2 .+ b3; dims = 1)
            end
            for (d0, d1, d2, d3, N) in [(784, 512, 512, 10, 1024), (100, 512, 256, 10, 300), (784, 300, 100, 10, 1000), (66, 130, 258, 7, 50)]
                X = ints(d0, N)
                W = [BFloat16.(rand(rng, -2:2, o, i)) ./ BFloat16(16) for (o, i) in ((d1, d0), (d2, d1), (d3, d2))]
                b = [ints(o) ./ BFloat16(4) for o in (d1, d2, d3)]
                arrays = map(NPUArray, (X, W[1], b[1], W[2], b[2], W[3], b[3]))
                p = quiet(() -> network(arrays...))
                expected = network(map(exact, (X, W[1], b[1], W[2], b[2], W[3], b[3]))...)
                @test isapprox(Array(p), expected; rtol = 5.0e-2, atol = 1.0e-3)
                @test all(x -> isapprox(x, 1; atol = 1.0e-5), sum(Array(p); dims = 1))
            end
            # Every network was one launch on a shape-generic design, and the
            # first two, whose layers have the same tiles, shared theirs.
            @test generic_plans() == length(matmul_plans()) == 4
            @test designs() <= 3
            IRON.empty_plans!()
        end

        @testset "Int8 products of any size" begin
            IRON.empty_plans!()
            small(T, dims...) = rand(rng, T(-9):T(9), dims...)
            layer(A, B, v, shift; f = relu) = shift_round_saturate.(Int8, f.(Int32.(A) * Int32.(B) .+ v), shift)
            # Rows, `K` and columns that are not whole tiles; a last tile along
            # `K` that the host fills up; fewer than four tiles of columns; and
            # sizes that are not whole 32-bit words, which take stand-ins.
            shapes = [(132, 700, 300), (100, 132, 77), (20, 40, 100), (96, 70, 33)]
            for (M, K, N) in shapes
                A, B, v = small(Int8, M, K), small(Int8, K, N), small(Int32, M)
                a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
                h = quiet(() -> @fuse shift_round_saturate.(Int8, relu.(a * b .+ bias), 3))
                @test Array(h) == layer(A, B, v, 3)
            end
            A, B = small(Int8, 132, 700), small(Int8, 700, 300)
            @test Array(quiet(() -> NPUArray(A) * NPUArray(B))) == Int32.(A) * Int32.(B)
            @test generic_plans() == length(matmul_plans()) == length(shapes) + 1
            @test stand_ins() == 2
            # A network whose layers are not whole tiles is one launch.
            IRON.empty_plans!()
            @fuse function quantized(x, W1, b1, W2, b2, W3, b3, shift)
                h1 = shift_round_saturate.(Int8, relu.(W1 * x .+ b1), shift)
                h2 = shift_round_saturate.(Int8, relu.(W2 * h1 .+ b2), shift)
                return shift_round_saturate.(Int8, W3 * h2 .+ b3, shift)
            end
            X = small(Int8, 784, 1000)
            W = [small(Int8, o, i) for (o, i) in ((300, 784), (100, 300), (10, 100))]
            b = [small(Int32, o) for o in (300, 100, 10)]
            y = quiet(() -> quantized(map(NPUArray, (X, W[1], b[1], W[2], b[2], W[3], b[3]))..., 7))
            expected = layer(W[3], layer(W[2], layer(W[1], X, b[1], 7), b[2], 7), b[3], 7; f = identity)
            @test Array(y) == expected
            @test generic_plans() == length(matmul_plans()) == 1
            # If the design of the three layers did not fit its cores, which is
            # what `generic_design` then holds for its kind, the launch has no
            # plan, as no design made for the sizes takes the layers together.
            # The run that was scheduled as that launch is scheduled again: the
            # first two layers on the shape-generic design of two, then the last.
            arrays = map(NPUArray, (X, W[1], b[1], W[2], b[2], W[3], b[3]))
            launch = only(last(IRON.schedule(queued(() -> quantized(arrays..., 7)))))
            layout = first(IRON.generic_layout(launch.stages))
            kind = IRON.generic_kind(layout; cols = IRON.generic_cols(layout.stages), header = IRON.buffers(layout) + 1)
            IRON.empty_plans!()
            scheduled = last(IRON.schedule(queued(() -> quantized(arrays..., 7))))
            @test only(scheduled).statements == 1:3
            IRON.GENERIC_DESIGNS[kind] = nothing
            y = quiet(() -> quantized(arrays..., 7))
            @test Array(y) == expected
            @test generic_plans() == length(matmul_plans()) == 2
            @test [l.statements for l in last(IRON.schedule(queued(() -> quantized(arrays..., 7))))] == [1:2, 3:3]
            IRON.empty_plans!()
        end

        @testset "right shifts in fused functions" begin
            IRON.empty_plans!()
            small(T, dims...) = rand(Xoshiro(11), T(-9):T(9), dims...)
            A, B, v = small(Int8, 132, 700), small(Int8, 700, 300), small(Int32, 132)
            a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
            shifted = halved.(Int32.(A) * Int32.(B) .+ v)
            # With and without the narrowing that sets the rounding of the cores.
            h = quiet(() -> @fuse shift_round_saturate.(Int8, halved.(a * b .+ bias), 3))
            @test Array(h) == shift_round_saturate.(Int8, shifted, 3)
            h = quiet(() -> @fuse halved.(a * b .+ bias))
            @test Array(h) == shifted
            IRON.empty_plans!()
        end

        @testset "destinations of another element type" begin
            # A destination of `BFloat16` stores what the expression computes
            # converted, in the cores: with a function, without one, by `mul!`,
            # and of a convolution.
            IRON.empty_plans!()
            A, B, v = ints(130, 700), ints(700, 300), ints(130)
            a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
            product = exact(A) * exact(B)
            h = NPUArray{BFloat16}(undef, 130, 300)
            quiet(() -> @fuse h .= relu.(a * b .+ bias))
            @test Array(h) == BFloat16.(max.(product .+ exact(v), 0))
            quiet(() -> @fuse h .= a * b)
            @test Array(h) == BFloat16.(product)
            fill!(h, zero(BFloat16))
            quiet(() -> mul!(h, a, b))
            @test Array(h) == BFloat16.(product)
            # Three launches of two kinds: the conversion alone is one function.
            @test generic_plans() == length(matmul_plans()) == 2
            x, w = ints(16, 16, 1, 8), ints(5, 5, 1, 6)
            y = NPUArray{BFloat16}(undef, 12, 12, 6, 8)
            quiet(() -> @fuse y .= conv(NPUArray(x), NPUArray(w)))
            @test Array(y) == BFloat16.(conv(exact(x), exact(w)))
            IRON.empty_plans!()
        end

        @testset "operands in lower precision of any size" begin
            IRON.empty_plans!()
            F6 = Microfloats.Float6_E2M3FN
            kinds = [
                W -> NPUArray(Microfloats.Float8_E4M3FN.(W)),
                W -> IRON.QuantizedMatrix{Packed{F6}}(F6.(W)),
                W -> IRON.QuantizedMatrix{MX{F6}}(W),
            ]
            for make in kinds
                # Rows that are not whole bands, which the last band stores as
                # the last 64 rows, and `K` and columns that are not whole tiles.
                W, X, v = Float32.(rand(rng, -2:2, 160, 144)), ints(144, 300), ints(160)
                a, x, bias = make(W), NPUArray(X), NPUArray(v)
                # For these values the matrix holds what it was given.
                @test Float32.(Array(a)) == W
                h = quiet(() -> @fuse BFloat16.(relu.(a * x .+ bias)))
                @test Array(h) == BFloat16.(max.(W * exact(X) .+ exact(v), 0))
                W, X = Float32.(rand(rng, -2:2, 96, 64)), ints(64, 16)
                @test Array(quiet(() -> make(W) * NPUArray(X))) == W * exact(X)
            end
            @test generic_plans() == length(matmul_plans()) == 2 * length(kinds)
            # No matrix was copied to a padded buffer.
            @test stand_ins() == 0
            IRON.empty_plans!()
        end

        @testset "launches of a run on one design" begin
            # Three layers on MX weights are a launch each. The first two
            # differ only in the columns of cores they need and run on the
            # design of the first; the second alone has a design of its own.
            IRON.empty_plans!()
            F6 = Microfloats.Float6_E2M3FN
            mx(W) = IRON.QuantizedMatrix{MX{F6}}(W)
            Ws = [Float32.(rand(rng, -2:2, o, i)) for (o, i) in ((300, 784), (100, 300), (10, 100))]
            X, vs = ints(784, 1000), [ints(o) for o in (300, 100, 10)]
            w, b, x = map(mx, Ws), map(NPUArray, vs), NPUArray(X)
            h1, h2, y = (NPUArray{BFloat16}(undef, o, 1000) for o in (300, 100, 10))
            quiet() do
                @fuse begin
                    h1 .= BFloat16.(relu.(w[1] * x .+ b[1]))
                    h2 .= BFloat16.(relu.(w[2] * h1 .+ b[2]))
                    y .= BFloat16.(w[3] * h2 .+ b[3])
                end
            end
            # Each layer against the host's on what the layer before it
            # stored, to a step of `BFloat16`: the cores round a sum halfway
            # between two of them to either.
            held = [Float32.(Array(a)) for a in w]
            near(got, want) = all(abs.(Float32.(Array(got)) .- want) .<= abs.(want) ./ 128 .+ 1.0f-5 * maximum(abs, want))
            layer(i, input; f = identity) = f.(held[i] * Float32.(Array(input)) .+ exact(vs[i]))
            @test near(h1, layer(1, x; f = v -> max(v, 0)))
            @test near(h2, layer(2, h1; f = v -> max(v, 0)))
            @test near(y, layer(3, h2))
            @test length(matmul_plans()) == 3
            @test length(unique(IRON.design, matmul_plans())) == 2
            alone = quiet(() -> @fuse BFloat16.(relu.(w[2] * h1 .+ b[2])))
            @test Array(alone) == Array(h2)
            @test length(unique(IRON.design, matmul_plans())) == 3
            IRON.empty_plans!()
        end

        @testset "stages that read what their run stores" begin
            IRON.empty_plans!()
            # A product that reads a `reshape` of what the one before it
            # stores, from a padded stand-in (50 rows along `K`) and where it
            # is (64).
            for M in (50, 64)
                W1, X, W2 = ints(M, 64), ints(64, 256), ints(32, M)
                w1, x, w2 = map(NPUArray, (W1, X, W2))
                h, y = NPUArray{BFloat16}(undef, M, 256), NPUArray{Float32}(undef, 32, 256)
                quiet() do
                    @fuse begin
                        h .= w1 * x
                        y .= w2 * reshape(h, :, size(h, 2))
                    end
                end
                H = BFloat16.(exact(W1) * exact(X))
                @test Array(h) == H
                @test Array(y) == exact(W2) * exact(H)
                @test length(matmul_plans()) == (M == 50 ? 2 : 1)
                IRON.empty_plans!()
            end
            # A batch of one image, run as one of four on stand-ins: the first
            # convolution reads the array that the second stores.
            A0, V1, V2 = ints(12, 12, 1, 1), ints(1, 1, 1, 4), ints(1, 1, 4, 1)
            a, v1, v2 = map(NPUArray, (A0, V1, V2))
            b = NPUArray{BFloat16}(undef, 12, 12, 4, 1)
            quiet() do
                @fuse begin
                    b .= BFloat16.(conv(a, v1))
                    a .= BFloat16.(conv(b, v2))
                end
            end
            B = BFloat16.(conv(exact(A0), exact(V1)))
            @test Array(b) == B
            @test Array(a) == BFloat16.(conv(exact(B), exact(V2)))
            @test only(p for p in values(PLANS) if p isa IRON.ConvPlan).padded !== nothing
            # Kernels that the convolution before computes.
            X0, U, I0 = ints(3, 3, 1, 4), ints(1, 1, 1, 2), ints(8, 8, 2, 4)
            x0, u, images = map(NPUArray, (X0, U, I0))
            k, y = NPUArray{BFloat16}(undef, 3, 3, 2, 4), NPUArray{BFloat16}(undef, 6, 6, 4, 4)
            quiet() do
                @fuse begin
                    k .= BFloat16.(conv(x0, u))
                    y .= BFloat16.(conv(images, k))
                end
            end
            K = BFloat16.(conv(exact(X0), exact(U)))
            @test Array(k) == K
            @test Array(y) == BFloat16.(conv(exact(I0), exact(K)))
            IRON.empty_plans!()
        end

        @testset "tasks that need the same new design" begin
            # Each of them plans the launch and runs it: there is one plan in
            # the end, and the launches run one after another. That a build is
            # made once while tasks wait for it is tested on the host, where
            # it can be held back ("plans and designs made by several tasks").
            IRON.empty_plans!()
            A, B = ints(96, 128), ints(128, 48)
            a, b = NPUArray(A), NPUArray(B)
            products = quiet() do
                map(fetch, [Threads.@spawn Array(a * b) for _ in 1:4])
            end
            @test all(==(exact(A) * exact(B)), products)
            @test length(matmul_plans()) == 1
            IRON.empty_plans!()
        end

        @testset "convolutions of batches of any size" begin
            lenet(x, w1, b1, w2, b2) = @fuse begin
                h = BFloat16.(maxpool(relu.(conv(x, w1) .+ b1), (2, 2)))
                BFloat16.(maxpool(relu.(conv(h, w2) .+ b2), (2, 2)))
            end
            weights = (ints(5, 5, 1, 6), ints(1, 1, 6), ints(5, 5, 6, 4) ./ BFloat16(8), ints(1, 1, 4))
            on_npu = map(NPUArray, weights)
            # Small integers: the first convolution is exact, the second takes
            # its rounded results and is compared within their precision.
            batches = (1, 2, 3, 4, 5, 7, 8, 30, 33, 100, 257, 1000)
            for N in batches
                x = ints(16, 16, 1, N)
                y = quiet(() -> lenet(NPUArray(x), on_npu...))
                @test isapprox(Array(y), lenet(exact(x), map(exact, weights)...); rtol = 2.0e-2, atol = 1.0e-2)
                plain = quiet(() -> conv(NPUArray(x), on_npu[1]))
                @test Array(plain) == conv(exact(x), exact(weights[1]))
            end
            # A plan for every batch. The plain convolutions share a design, and
            # so do the batches of each number of images that the cores take of
            # the two fused ones at a time: 1, 2, 4 and, from 32 images on, 8.
            @test count(p -> p isa ConvPlan, values(PLANS)) == 2 * length(batches)
            @test length(IRON.CONV_DESIGNS) == 5
            # The batches of 1, 2 and 3 images of the two fused convolutions ran
            # as batches of 4, on stand-ins of the images and the two results.
            stood_in = [p for p in values(PLANS) if p isa ConvPlan && p.padded !== nothing]
            @test length(stood_in) == 3
            @test all(p -> length.(p.padded) == [4 * 16 * 16, 4 * 6 * 6 * 6, 4 * 4], stood_in)
            # A core takes two images at a time where one is not whole 32-bit
            # words.
            odd, kernels = ints(5, 5, 1, 10), ints(2, 2, 1, 3)
            @test Array(quiet(() -> conv(NPUArray(odd), NPUArray(kernels)))) == conv(exact(odd), exact(kernels))
            @test_throws "an even number at a time" conv(NPUArray(odd[:, :, :, 1:3]), NPUArray(kernels))
            IRON.empty_plans!()
            @test isempty(PLANS) && isempty(IRON.CONV_DESIGNS)
        end
    end
else
    @info "No NPU here: the tests that run on one are skipped"
end
