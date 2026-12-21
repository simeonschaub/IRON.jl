# `NPUArray`s of the memory of an `Array`: what `unsafe_wrap` takes and refuses
# and, on a machine with an NPU, launches on wrapped arrays.
#
#     julia --project=test test/wrap.jl

using IRON
import IRON.NPUTile as nt
using BFloat16s: BFloat16
using Random: Xoshiro
using Test

include("npu_present.jl")

module WrapKernels
    import IRON.NPUTile as nt

    function plus_one!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles) .+ 1.0f0)
        return nothing
    end

    function add_one_tile(a, b)
        for i in 1:256
            b[i] = a[i] + Int32(1)
        end
        return nothing
    end
end

@testset "arrays of the host's memory" begin
    @testset "aligned arrays" begin
        A = IRON.aligned_array(Float32, 3, 5)
        @test A isa Matrix{Float32} && size(A) == (3, 5)
        @test UInt(pointer(A)) % 4096 == 0
        @test sum(fill!(A, 2)) == 30
        @test IRON.aligned_array(Int16, (2, 3, 4)) isa Array{Int16, 3}
        @test size(IRON.aligned_array(Int8, 0, 4)) == (0, 4)
        @test_throws ArgumentError IRON.aligned_array(Any, 4)
        @test_throws ArgumentError IRON.aligned_array(Int, -1)
        # The collector frees them, as it does any array.
        for _ in 1:200
            fill!(IRON.aligned_array(UInt8, 2^20), 0x01)
        end
        GC.gc()
        @test sum(A) == 30
    end

    @testset "what cannot be wrapped" begin
        A = IRON.aligned_array(Float32, 2048)
        GC.@preserve A begin
            for offset in (4, 64, 2048)
                unaligned = unsafe_wrap(Array, pointer(A) + offset, 1024; own = false)
                @test_throws ArgumentError unsafe_wrap(NPUArray, unaligned)
                @test_throws "starts $offset bytes after a multiple of 4096" unsafe_wrap(NPUArray, unaligned)
                @test_throws "IRON.aligned_array" unsafe_wrap(NPUArray, unaligned)
            end
        end
        @test_throws "no bytes" unsafe_wrap(NPUArray, Float32[])
        @test_throws "no bytes" unsafe_wrap(NPUArray, IRON.aligned_array(Float32, 0, 4))
        @test_throws ArgumentError unsafe_wrap(NPUArray, Any[1, 2])
        @test !hasmethod(unsafe_wrap, Tuple{Type{NPUArray}, SubArray})
    end

    @testset "the host's array of an `NPUArray`" begin
        a = NPUArray{Int32, 2}(nothing, zeros(Int32, 2, 3))
        @test unsafe_wrap(Array, a) === a.data
        @test !a.wrapped && !reshape(a, 6).wrapped
    end

    npu_present() && @testset "wrapped arrays on the NPU" begin
        quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)
        rng = Xoshiro(11)
        ints(dims...) = Float32.(rand(rng, -4:4, dims...))
        plus_one!(y, x, columns) =
            quiet(() -> @npu grid = (columns ÷ 16,) WrapKernels.plus_one!(y, x, nt.Constant((64, 16))))

        @testset "a launch stores into the array" begin
            A, B = IRON.aligned_array(Float32, 64, 512), IRON.aligned_array(Float32, 64, 512)
            A .= ints(64, 512)
            fill!(B, 0)
            a, b = unsafe_wrap(NPUArray, A), unsafe_wrap(NPUArray, B)
            @test a isa NPUArray{Float32, 2} && size(a) == (64, 512) && a.wrapped
            @test a.data === A && unsafe_wrap(Array, a) === A
            @test unsafe_wrap(NPUArray{Float32}, A).data === A
            @test unsafe_wrap(NPUArray{Float32, 2}, A).data === A
            plus_one!(b, a, 512)
            @test B == A .+ 1
            @test Array(b) == B
            # What the host writes is what the next launch loads, and nothing
            # is synced by hand.
            for k in 1:5
                A .= ints(64, 512)
                fill!(B, -1)
                plus_one!(b, a, 512)
                @test B == A .+ 1
            end
            # A wrapped array and one of a buffer of IRON's in one launch.
            c = NPUArray{Float32}(undef, 64, 512)
            plus_one!(c, a, 512)
            @test Array(c) == A .+ 1
            plus_one!(b, c, 512)
            @test B == A .+ 2
            # The other methods of an `NPUArray`.
            fill!(a, 3)
            @test all(==(3), A)
            copyto!(a, B)
            @test A == B
            IRON.on_host(data -> (data[1, 1] = 7), a)
            @test A[1, 1] == 7 && (@allowscalar a[1, 1]) == 7
        end

        @testset "sizes that are not whole pages or whole tiles" begin
            # 64 x 40 `Float32` are 2.5 pages, and 40 columns are not whole
            # tiles of 16, so the launch copies to arrays that are.
            A, B = IRON.aligned_array(Float32, 64, 40), IRON.aligned_array(Float32, 64, 40)
            a, b = unsafe_wrap(NPUArray, A), unsafe_wrap(NPUArray, B)
            for k in 1:3
                A .= ints(64, 40)
                fill!(B, -1)
                plus_one!(b, a, 48)
                @test B == A .+ 1
            end
        end

        @testset "`reshape`" begin
            A, B = IRON.aligned_array(Float32, 64 * 64), IRON.aligned_array(Float32, 64 * 64)
            a, b = unsafe_wrap(NPUArray, A), unsafe_wrap(NPUArray, B)
            a2, b2 = reshape(a, 64, 64), reshape(b, 64, 64)
            @test a2.wrapped && pointer(a2.data) == pointer(A)
            for k in 1:3
                A .= vec(ints(64, 64))
                fill!(B, -1)
                plus_one!(b2, a2, 64)
                @test B == A .+ 1
            end
            # The `reshape` alone keeps the memory.
            a = b = nothing
            GC.gc()
            A .= vec(ints(64, 64))
            plus_one!(b2, a2, 64)
            @test B == A .+ 1
        end

        @testset "products and `@fuse`" begin
            relu(x) = max(x, zero(x))
            for (M, K, N) in [(64, 128, 64), (100, 130, 77)]
                W, X = IRON.aligned_array(BFloat16, M, K), IRON.aligned_array(BFloat16, K, N)
                V, Y = IRON.aligned_array(BFloat16, M), IRON.aligned_array(Float32, M, N)
                w, x, v, y = unsafe_wrap(NPUArray, W), unsafe_wrap(NPUArray, X), unsafe_wrap(NPUArray, V), unsafe_wrap(NPUArray, Y)
                for k in 1:3
                    W .= ints(M, K)
                    X .= ints(K, N)
                    V .= ints(M)
                    fill!(Y, -1)
                    expected = Float32.(W) * Float32.(X)
                    quiet(() -> IRON.mul!(y, w, x))
                    @test Y == expected
                    fill!(Y, -1)
                    quiet(() -> @fuse y .= relu.(w * x .+ v))
                    @test Y == max.(expected .+ Float32.(V), 0)
                    # A result that IRON allocates, of wrapped operands.
                    c = quiet(() -> @fuse relu.(w * x .+ v))
                    @test !c.wrapped && Array(c) == Y
                end
                # Two statements of one expression: the second loads what the
                # first stores into a wrapped array.
                H, Z = IRON.aligned_array(BFloat16, M, N), IRON.aligned_array(Float32, M, N)
                h, z = unsafe_wrap(NPUArray, H), unsafe_wrap(NPUArray, Z)
                S = IRON.aligned_array(BFloat16, M, M)
                s = unsafe_wrap(NPUArray, S)
                S .= ints(M, M)
                quiet() do
                    @fuse begin
                        h .= BFloat16.(relu.(w * x .+ v))
                        z .= s * h
                    end
                end
                hidden = BFloat16.(max.(Float32.(W) * Float32.(X) .+ Float32.(V), 0))
                @test H == hidden
                @test Z == Float32.(S) * Float32.(hidden)
            end
        end

        @testset "`run!` of a design" begin
            words(n) = Tile{Int32, Tuple{n}}
            function program(n)
                of_in, of_out = ObjectFifo{words(256)}("in"), ObjectFifo{words(256)}("out")
                rt = Runtime()
                start!(rt, Worker(WrapKernels.add_one_tile, [consumer(of_in), producer(of_out)]))
                fill!(rt, producer(of_in), 1)
                drain!(rt, consumer(of_out), 2)
                return Program(npu2, rt, [words(n), words(n)])
            end
            compiled = quiet(() -> IRON.compile(program(256); checkpoint = true))
            # 256 words are a quarter of a page, and 1280 a page and a quarter.
            for n in (256, 1024, 1280)
                sequence = n == 256 ? compiled : quiet(() -> IRON.instructions(compiled, program(n)))
                A, B = IRON.aligned_array(Int32, n), IRON.aligned_array(Int32, n)
                a, b = unsafe_wrap(NPUArray, A), unsafe_wrap(NPUArray, B)
                for sync in (true, false), k in 1:3
                    A .= rand(rng, Int32(-100):Int32(100), n)
                    fill!(B, 0)
                    IRON.run!(sequence, a, b; sync)
                    @test B == A .+ Int32(1)
                end
            end
            IRON.close_design!(compiled)
        end

        @testset "the collector and the two arrays" begin
            # The `NPUArray` goes and the array stays.
            A, B = IRON.aligned_array(Float32, 64, 64), IRON.aligned_array(Float32, 64, 64)
            A .= ints(64, 64)
            expected = A .+ 1
            (() -> plus_one!(unsafe_wrap(NPUArray, B), unsafe_wrap(NPUArray, A), 64))()
            GC.gc()
            GC.gc()
            @test B == expected
            B .= 5
            @test all(==(5), B)
            # The array can be wrapped again.
            plus_one!(unsafe_wrap(NPUArray, B), unsafe_wrap(NPUArray, A), 64)
            @test B == expected
            # The user's array goes and the `NPUArray` stays.
            wrapped(values) = unsafe_wrap(NPUArray, copyto!(IRON.aligned_array(Float32, size(values)), values))
            values = ints(64, 64)
            a, b = wrapped(values), wrapped(zeros(Float32, 64, 64))
            GC.gc()
            # Allocations that would take the memory if it had been freed.
            scratch = [fill!(IRON.aligned_array(Float32, 64, 64), NaN32) for _ in 1:64]
            GC.gc()
            plus_one!(b, a, 64)
            @test Array(b) == values .+ 1
            @test Array(a) == values
            @test all(x -> all(isnan, x), scratch)
            # The buffer and the array go together.
            for _ in 1:50
                wrapped(values)
            end
            GC.gc()
            GC.gc()
            plus_one!(b, a, 64)
            @test Array(b) == values .+ 1
        end
    end
end
