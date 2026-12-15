# Tests that run designs on an NPU: the shape-generic designs and the runtime
# sequences they are built on, each result against the host. `runtests.jl`
# includes this file when the machine has an NPU (see `npu_present`), and it also
# runs on its own:
#
#     julia --project=test test/npu.jl
#
# The first run compiles the designs, which the on-disk cache then keeps.

using IRON
using IRON: MATMUL_PLANS, matmul_plan
using BFloat16s: BFloat16
using NNlib: relu, softmax
using Random: Xoshiro
using Test

# Whether an NPU is there to run on: the accelerator device of the driver, unless
# `IRON_TEST_NPU=0` asks to leave it alone.
npu_present() = get(ENV, "IRON_TEST_NPU", "1") != "0" && isdir("/dev/accel") &&
    any(startswith("accel"), readdir("/dev/accel"))

if npu_present()
    @testset "on the NPU" begin
        rng = Xoshiro(7)
        # Small integers, so that every product and sum is exact in `Float32` and
        # in `BFloat16` and the results are compared for equality.
        ints(dims...) = BFloat16.(rand(rng, -4:4, dims...))
        exact(x) = Float32.(Float64.(x))
        quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)
        generic_plans() = count(p -> p.header !== nothing, values(MATMUL_PLANS))
        designs() = length(unique(IRON.design, values(MATMUL_PLANS)))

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
            IRON.close_design!(compiled)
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
                # A number that the cores take at run time.
                s = quiet(() -> @fuse 0.5f0 .* (a * b))
                @test Array(s) ≈ 0.5f0 .* (exact(A) * exact(B))
            end
            @test generic_plans() == length(MATMUL_PLANS) == 15
            # The softmax of columns that a tile holds.
            for (M, K, N) in [(10, 512, 1000), (64, 100, 77), (3, 70, 16)]
                A, B, v = ints(M, K) ./ BFloat16(8), ints(K, N) ./ BFloat16(8), ints(M)
                a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
                p = quiet(() -> @fuse softmax(a * b .+ bias; dims = 1))
                @test isapprox(Array(p), softmax(exact(A) * exact(B) .+ exact(v); dims = 1); rtol = 1.0e-4, atol = 1.0e-7)
            end
            @test generic_plans() == length(MATMUL_PLANS) == 18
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
            @test generic_plans() == length(MATMUL_PLANS) == 4
            @test designs() <= 3
            IRON.empty_plans!()
        end
    end
else
    @info "No NPU here: the tests that run on one are skipped"
end
