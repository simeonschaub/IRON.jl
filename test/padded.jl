# Arrays with memory for more than their elements: what the constructors take and
# refuse and, on a machine with an NPU, what the host's functions do with them.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

# Tiles with a padding mode, plus one: what `y` holds past its end tells what was loaded there.
function one_more!(y, x, mode, tiles)
    j = nt.bid(1)
    for i in 1:nt.num_tiles(x, 1, tiles)
        nt.store(y, (i, j), nt.load(x, (i, j), tiles; padding_mode = mode) .+ 1.0f0)
    end
    return nothing
end

@fuse function two_products!(y, h, V, W, x, b)
    h .= max.(W * x .+ b, 0)
    y .= Float32.(V * h)
    return y
end

@testset "arrays with memory for whole tiles" begin
    @testset "what the constructors refuse" begin
        @test_throws "one for each of the array's 2" NPUArray{Float32}(undef, 3, 5; memory = (4, 8, 1))
        @test_throws "one for each of the array's 2" NPUArray{Float32}(undef, 3, 5; memory = 8)
        @test_throws "at least its size" NPUArray{Float32}(undef, 3, 5; memory = (4, 4))
        @test_throws "whole number of 32-bit words" NPUArray{Int8}(undef, 3, 5; memory = (6, 8))
        @test_throws "whole number of 32-bit words" NPUArray(zeros(BFloat16, 3, 5); memory = (5, 8))
        @test_throws "member of `nt.PaddingMode`" NPUArray{Float32}(undef, 3, 5; memory = (4, 8), padding = :Ones)
        @test_throws "member of `nt.PaddingMode`" NPUArray{Float32}(undef, 3, 5; memory = (4, 8), padding = 0)
        @test_throws "which is for floats" NPUArray{Int32}(undef, 3, 5; memory = (4, 8), padding = nt.PaddingMode.NegInf)
    end

    npu_present() && get(ENV, "IRON_TEST_NPU", "1") != "build" && @testset "on the host" begin
        A = Float32.(reshape(1:15, 3, 5))
        a = NPUArray(A; memory = (4, 8))
        @test a isa NPUArray{Float32, 2} && size(a) == (3, 5) && length(a) == 15
        @test IRON.memory_size(a) == (4, 8) && IRON.padding(a) == nt.PaddingMode.Zero
        @test Array(a) == A && collect(a) == A
        whole = unsafe_wrap(Array, a)
        @test size(whole) == (4, 8) && whole[1:3, 1:5] == A
        padding(a) = (m = copy(unsafe_wrap(Array, a)); [m[i] for i in CartesianIndices(m) if !(i in CartesianIndices(size(a)))])
        @test all(iszero, padding(a)) && length(padding(a)) == 17
        @test occursin("3×5 NPUArray{Float32, 2} in memory of 4×8 (Zero)", summary(a))
        @test occursin("15.0", sprint(show, MIME"text/plain"(), a))

        # The host's functions write the elements and leave the padding.
        b = NPUArray{Float32}(undef, 3, 5; memory = (4, 8), padding = nt.PaddingMode.NegInf)
        @test all(==(-Inf32), padding(b))
        fill!(b, 2)
        @test all(==(2), Array(b)) && all(==(-Inf32), padding(b))
        copyto!(b, A)
        @test Array(b) == A && all(==(-Inf32), padding(b))
        @test copyto!(zeros(Float32, 3, 5), b) == A
        IRON.on_host(b) do data
            @test size(data) == (3, 5) && data == A
            data[3, :] .= 0
        end
        @test Array(b)[3, :] == zeros(Float32, 5) && Array(b)[1:2, :] == A[1:2, :] && all(==(-Inf32), padding(b))
        @test (@allowscalar b[2, 2]) == A[2, 2]
        @allowscalar b[3, 5] = 9
        @test Array(b)[3, 5] == 9 && all(==(-Inf32), padding(b))

        # `Undetermined` fills nothing, and an array of its own size is as before.
        u = NPUArray(A; memory = (4, 8), padding = nt.PaddingMode.Undetermined)
        @test Array(u) == A && IRON.padding(u) == nt.PaddingMode.Undetermined
        plain = NPUArray(A; memory = (3, 5))
        @test IRON.memory_size(plain) == (3, 5) && !occursin("memory", summary(plain))
        @test IRON.memory_size(NPUArray(A)) == (3, 5)

        # `similar` keeps the memory and the padding for the same elements.
        s = similar(b)
        @test size(s) == (3, 5) && IRON.memory_size(s) == (4, 8) && all(==(-Inf32), padding(s))
        @test IRON.memory_size(similar(b, Float32)) == (4, 8)
        @test IRON.memory_size(similar(b, Int32)) == (3, 5) && IRON.memory_size(similar(b, Float32, (2, 2))) == (2, 2)

        # A `reshape` keeps the dimensions up to the last one with more memory.
        r = reshape(a, 3, 5, 1)
        @test size(r) == (3, 5, 1) && IRON.memory_size(r) == (4, 8, 1) && IRON.same_buffer(r, a)
        @test Array(reshape(r, 3, 5)) == A
        fill!(r, 4)
        @test all(==(4), Array(a)) && all(iszero, padding(a))
        @test_throws "cannot be reshaped to (5, 3)" reshape(a, 5, 3)
        @test_throws "cannot be reshaped to (15,)" reshape(a, 15)
        @test_throws DimensionMismatch reshape(a, 4, 4)
        # With more memory in the first dimension only, the others are free.
        I = Float32.(reshape(1:120, 3, 4, 5, 2))
        images = NPUArray(I; memory = (4, 4, 5, 2), padding = nt.PaddingMode.Undetermined)
        flat = reshape(images, 3, 20, 2)
        @test IRON.memory_size(flat) == (4, 20, 2) && Array(flat) == reshape(I, 3, 20, 2)
        @test Array(reshape(flat, 3, 4, 10)) == reshape(I, 3, 4, 10) && Array(reshape(flat, 3, 40)) == reshape(I, 3, 40)
        @test_throws "cannot be reshaped" reshape(images, 12, 5, 2)
        v = NPUArray(Float32.(1:6); memory = (8,))
        @test Array(reshape(v, 6, 1)) == reshape(Float32.(1:6), 6, 1) && IRON.memory_size(reshape(v, 6, 1)) == (8, 1)
        @test_throws "cannot be reshaped" reshape(v, 3, 2)
    end

    npu_present() && @testset "launches" begin
        zero_, inf, any_ = nt.PaddingMode.Zero, nt.PaddingMode.NegInf, nt.PaddingMode.Undetermined
        tiles = nt.Constant((64, 16))
        run!(y, x, mode) = @npu grid = (4,) one_more!(y, x, nt.Constant(mode), tiles)
        # Sums that are exact: the cores round others in their own way.
        X = rand(Float32.(-8:0.25:8), 100, 60)
        past(a) = (m = copy(unsafe_wrap(Array, a)); [m[i] for i in CartesianIndices(m) if !(i in CartesianIndices(size(a)))])
        whole(mode; memory = (128, 64)) = NPUArray(X; memory, padding = mode)
        report(y, x, mode) = sprint(io -> nt.report(io, one_more!, y, x, nt.Constant(mode), tiles; grid = (4,)))

        @testset "an array whose memory holds the tiles is used as it is" begin
            # Also one with more memory than the tiles need.
            for (mode, memory) in ((zero_, (128, 64)), (inf, (128, 64)), (inf, (192, 80)))
                x, y = whole(mode; memory), NPUArray{Float32}(undef, 100, 60; memory = (128, 64))
                run!(y, x, mode)
                @test Array(y) == X .+ 1
                @test all(==(mode === zero_ ? 1 : -Inf32), past(y))
                @test !occursin("is copied for every launch", report(y, x, mode))
            end
        end

        @testset "an array that is copied" begin
            plain, y = NPUArray(X), NPUArray{Float32}(undef, 100, 60; memory = (128, 64))
            @test occursin("x is copied for every launch: its tiles need memory of 128x64, and it has 100x60", report(y, plain, zero_))
            @test occursin("the padding mode `NegInf`, and the padding of its memory is `Zero`", report(y, whole(zero_), inf))
            for x in (plain, whole(zero_), whole(any_), whole(zero_; memory = (128, 60)))
                run!(y, x, inf)
                @test Array(y) == X .+ 1 && all(==(-Inf32), past(y))
            end
            # Into an array without room for whole tiles.
            z = NPUArray{Float32}(undef, 100, 60)
            run!(z, whole(zero_), zero_)
            @test Array(z) == X .+ 1
        end

        @testset "what a launch stores past the end is not loaded" begin
            for mode in (zero_, inf)
                y = NPUArray{Float32}(undef, 100, 60; memory = (128, 64), padding = mode)
                z = similar(y)
                r = reshape(y, 100, 60, 1)
                for k in 1:3
                    run!(y, whole(inf), inf)
                    @test y.shared.stale_padding && r.shared.stale_padding
                    run!(z, y, mode)
                    @test !y.shared.stale_padding
                    @test Array(z) == X .+ 2 && all(==(mode === zero_ ? 1 : -Inf32), past(z))
                end
                # The host's functions leave it for the next launch.
                run!(y, whole(inf), inf)
                copyto!(y, X)
                run!(z, y, mode)
                @test Array(z) == X .+ 1 && all(==(mode === zero_ ? 1 : -Inf32), past(z))
            end
            # A load that takes any padding does not wait for it to be filled.
            y, z = NPUArray{Float32}(undef, 100, 60; memory = (128, 64)), NPUArray{Float32}(undef, 100, 60)
            run!(y, whole(zero_), zero_)
            run!(z, y, any_)
            @test y.shared.stale_padding && Array(z) == X .+ 2
        end

        @testset "`IRON.prepare`" begin
            x, y = NPUArray(X), NPUArray{Float32}(undef, 100, 60)
            given = (y, x, nt.Constant(inf), tiles)
            y2, x2, mode, _ = IRON.prepare(one_more!, given...; grid = (4,))
            @test mode === given[3] && IRON.memory_size(x2) == IRON.memory_size(y2) == (128, 64)
            @test IRON.padding(x2) == inf && IRON.padding(y2) == zero_
            @test Array(x2) == X
            run!(y2, x2, inf)
            @test Array(y2) == X .+ 1 && !occursin("is copied", report(y2, x2, inf))
            @test IRON.prepare(one_more!, y2, x2, mode, tiles; grid = (4,))[1:2] === (y2, x2)
            # Results cannot be read in the dry run, and arrays hold afterwards what they held.
            reads!(y, x) = (run!(y, x, inf); Array(y))
            @test_throws "does not run it" IRON.prepare(reads!, y, x)
            held = NPUArray(X)
            IRON.prepare(one_more!, held, given[2:end]...; grid = (4,))
            @test Array(held) == X
            # An array of the same buffer as another stays: writing either writes both.
            both!(y, x, r) = (run!(y, x, zero_); run!(y, reshape(r, 100, 60), zero_))
            @test IRON.prepare(both!, y, x, reshape(x, 60, 100))[2] === x
            # Also one of the same size, which a launch takes as the same array.
            @test IRON.prepare(both!, y, x, reshape(x, 100, 60))[2] === x

            # Products of `Int8`, whose weights and factors the memory tiles hold, from memory with more
            # in every dimension than the tiles need.
            for (M, K, N) in ((1024, 1024, 256), (100, 130, 77), (512, 784, 64))
                A, B = rand(Int8, M, K), rand(Int8, K, N)
                larger(M, N) = (cld(M, 64) * 64 + 64, N + 16)
                more(X) = NPUArray(X; memory = larger(size(X)...))
                C = NPUArray{Int32}(undef, M, N; memory = larger(M, N))
                mul!(C, more(A), more(B))
                @test Array(C) == Int32.(A) * Int32.(B)
                c, a, b = IRON.prepare(mul!, NPUArray{Int32}(undef, M, N), NPUArray(A), NPUArray(B))
                mul!(c, a, b)
                @test Array(c) == Array(C)
            end
            # Every size: tiles are padded or not as the plan has them.
            rng = Xoshiro(1)
            noise(m, n) = BFloat16.(randn(rng, Float32, m, n) ./ 8)
            for (M, K, N) in ((100, 70, 37), (10, 100, 65))
                W, V, x, b = NPUArray(noise(100, K)), NPUArray(noise(M, 100)), NPUArray(noise(K, N)), NPUArray(noise(100, 1))
                h, y = NPUArray{BFloat16}(undef, 100, N), NPUArray{Float32}(undef, M, N)
                # The product of a plain `mul!` has another plan for other memory of its arrays.
                p, q = NPUArray{Float32}(undef, 100, N), NPUArray{Float32}(undef, 100, N)
                mul!(p, W, x)
                q, W2, x2 = IRON.prepare(mul!, q, W, x)
                mul!(q, W2, x2)
                @test Array(q) == Array(p)
                copied(c, a, b) = occursin("every time", sprint(io -> IRON.@device_code_npu io = io mul!(c, a, b)))
                @test copied(NPUArray{Float32}(undef, 100, N), W, x) && !copied(similar(q), W2, x2)
                before = IRON.run_counts().runs
                ready = IRON.prepare(two_products!, y, h, V, W, x, b)
                @test IRON.run_counts().runs == before
                two_products!(y, h, V, W, x, b)
                for _ in 1:2
                    two_products!(ready...)
                    @test Array(ready[1]) == Array(y) && Array(ready[2]) == Array(h)
                end
            end
        end
    end
end
