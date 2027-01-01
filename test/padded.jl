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

# One tile for every point of the grid, that at the index `at(j)`.
function chosen_tiles!(y, x, at, tiles)
    index = at(nt.bid(1))
    nt.store(y, index, nt.load(x, index, tiles) .+ 1.0f0)
    return nothing
end

# Kernels that store only some of the tiles, by the step of a loop, a condition or the count of a loop.
function odd_rows!(y, x, tiles)
    for i in 1:2:3
        nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles) .+ 1.0f0)
    end
    return nothing
end
function some_cores!(y, x, tiles)
    if nt.bid(1) > 1
        nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles) .+ 1.0f0)
    end
    return nothing
end
function rows_by_core!(y, x, tiles)
    for i in 1:(nt.bid(1) - 1)
        nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles) .+ Float32(i))
    end
    return nothing
end
function first_rows!(y, x, n, tiles)
    for i in 1:n
        nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles) .+ 1.0f0)
    end
    return nothing
end
function if_positive!(y, x, n, tiles)
    if n > 0
        nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles) .+ 1.0f0)
    end
    return nothing
end

# The same as `one_more!` with the last row of each tile added, so that the elements depend on the padding.
function last_row!(y, x, mode, tiles)
    j = nt.bid(1)
    for i in 1:nt.num_tiles(x, 1, tiles)
        t = nt.load(x, (i, j), tiles; padding_mode = mode)
        out = Tile{Float32}(undef, 64, 16)
        for c in 1:16, k in 1:64
            out[k, c] = t[k, c] + t[64, c] + 1.0f0
        end
        nt.store(y, (i, j), out)
    end
    return nothing
end
# What it stores for 100 x 60 elements, with `past` past their end.
function last_row(X, past = 0.0f0)
    whole = fill(past, 128, 64)
    whole[1:100, 1:60] = X
    return (whole .+ 1 .+ repeat(whole[[64, 128], :]; inner = (64, 1)))[1:100, 1:60]
end
# The sum of each row and the one 32 rows after it, from windows of 64 rows that are 32 apart.
function row_pairs!(y, x, mode)
    j = nt.bid(1)
    windows = nt.eachtile(x, (64, 16); step = (32, 16), padding_mode = mode)
    for i in 1:nt.num_tiles(y, 1, (32, 16))
        t = nt.load(windows, (i, j))
        out = Tile{Float32}(undef, 32, 16)
        for c in 1:16, k in 1:32
            out[k, c] = t[k, c] + t[k + 32, c]
        end
        nt.store(y, (i, j), out)
    end
    return nothing
end
function row_pairs_program!(z, y, x, mode)
    @tile grid = (4,) row_pairs!(y, x, nt.Constant(mode))
    @tile grid = (4,) row_pairs!(z, y, nt.Constant(mode))
    return nothing
end
function last_row_program!(z, y, x, mode)
    @tile grid = (4,) last_row!(y, x, nt.Constant(mode), nt.Constant((64, 16)))
    @tile grid = (4,) last_row!(z, y, nt.Constant(mode), nt.Constant((64, 16)))
    return nothing
end
# The weights of the second product are the result of the first.
@fuse function made_weights!(y, W, A, B, x)
    W .= BFloat16.(A * B .+ 1)
    y .= W * x
    return y
end

# An array with memory for more than its elements, of the host only.
host_padded(A, memory, padding = nt.PaddingMode.Zero) =
    (a = IRON.first_elements(host_array(eltype(A), memory...), size(A), padding); copyto!(a, Array(A)); a)
past_end(a) = [a.data[i] for i in CartesianIndices(a.data) if !(i in CartesianIndices(size(a)))]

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

    @testset "on the host" begin
        A = Float32.(reshape(1:15, 3, 5))
        a = host_padded(A, (4, 8))
        @test a isa NPUArray{Float32, 2} && size(a) == (3, 5) && length(a) == 15
        @test IRON.memory_size(a) == (4, 8) && IRON.padding(a) == nt.PaddingMode.Zero
        @test Array(a) == A && collect(a) == A
        @test_throws "not next to each other in its memory" unsafe_wrap(Array, a)
        @test all(iszero, past_end(a)) && length(past_end(a)) == 17
        @test occursin("3×5 NPUArray{Float32, 2} in memory of 4×8 (Zero)", summary(a))
        @test occursin("15.0", sprint(show, MIME"text/plain"(), a))

        # The host's functions write the elements and leave the padding.
        b = host_padded(zero(A), (4, 8), nt.PaddingMode.NegInf)
        @test all(==(-Inf32), past_end(b))
        fill!(b, 2)
        @test all(==(2), Array(b)) && all(==(-Inf32), past_end(b))
        copyto!(b, A)
        @test Array(b) == A && all(==(-Inf32), past_end(b))
        @test copyto!(zeros(Float32, 3, 5), b) == A
        IRON.on_host(b) do data
            @test size(data) == (3, 5) && data == A
            data[3, :] .= 0
        end
        @test Array(b)[3, :] == zeros(Float32, 5) && Array(b)[1:2, :] == A[1:2, :] && all(==(-Inf32), past_end(b))
        @test (@allowscalar b[2, 2]) == A[2, 2]
        @allowscalar b[3, 5] = 9
        @test Array(b)[3, 5] == 9 && all(==(-Inf32), past_end(b))

        # What a launch has stored past the elements is filled again when it is needed.
        b.data[4, :] .= 7
        IRON.fill_padding!(b)
        @test any(==(7), past_end(b))
        b.shared.stale_padding = true
        IRON.fill_padding!(b)
        @test all(==(-Inf32), past_end(b)) && !b.shared.stale_padding && b.shared.newer == IRON.HOST_NEWER
        # `Undetermined` fills nothing, and an array of its own size is as before.
        u = host_padded(A, (4, 8), nt.PaddingMode.Undetermined)
        @test Array(u) == A && IRON.padding(u) == nt.PaddingMode.Undetermined
        plain = host_padded(A, (3, 5))
        @test IRON.memory_size(plain) == (3, 5) && !occursin("memory", summary(plain)) && unsafe_wrap(Array, plain) == A

        # A `reshape` keeps the dimensions up to the last one with more memory.
        r = reshape(a, 3, 5, 1)
        @test size(r) == (3, 5, 1) && IRON.memory_size(r) == (4, 8, 1) && IRON.same_buffer(r, a)
        @test Array(reshape(r, 3, 5)) == A
        fill!(r, 4)
        @test all(==(4), Array(a)) && all(iszero, past_end(a))
        @test_throws "cannot be reshaped to (5, 3)" reshape(a, 5, 3)
        @test_throws "cannot be reshaped to (15,)" reshape(a, 15)
        @test_throws DimensionMismatch reshape(a, 4, 4)
        # With more memory in the first dimension only, the others are free.
        I = Float32.(reshape(1:120, 3, 4, 5, 2))
        images = host_padded(I, (4, 4, 5, 2), nt.PaddingMode.Undetermined)
        flat = reshape(images, 3, 20, 2)
        @test IRON.memory_size(flat) == (4, 20, 2) && Array(flat) == reshape(I, 3, 20, 2)
        @test Array(reshape(flat, 3, 4, 10)) == reshape(I, 3, 4, 10) && Array(reshape(flat, 3, 40)) == reshape(I, 3, 40)
        @test_throws "cannot be reshaped" reshape(images, 12, 5, 2)
        v = host_padded(Float32.(1:6), (8,))
        @test Array(reshape(v, 6, 1)) == reshape(Float32.(1:6), 6, 1) && IRON.memory_size(reshape(v, 6, 1)) == (8, 1)
        @test_throws "cannot be reshaped" reshape(v, 3, 2)
    end

    npu_present() && get(ENV, "IRON_TEST_NPU", "1") != "build" && @testset "the constructors" begin
        A = Float32.(reshape(1:15, 3, 5))
        a = NPUArray(A; memory = (4, 8))
        @test Array(a) == A && IRON.memory_size(a) == (4, 8) && all(iszero, past_end(a))
        b = NPUArray{Float32}(undef, 3, 5; memory = (4, 8), padding = nt.PaddingMode.NegInf)
        @test IRON.memory_size(b) == (4, 8) && all(==(-Inf32), past_end(b))
        @test IRON.memory_size(NPUArray(A; memory = (3, 5))) == IRON.memory_size(NPUArray(A)) == (3, 5)
        # `similar` keeps the memory and the padding for the same elements.
        s = similar(b)
        @test size(s) == (3, 5) && IRON.memory_size(s) == (4, 8) && all(==(-Inf32), past_end(s))
        @test IRON.memory_size(similar(b, Float32)) == (4, 8)
        @test IRON.memory_size(similar(b, Int32)) == (3, 5) && IRON.memory_size(similar(b, Float32, (2, 2))) == (2, 2)
    end

    @testset "stages that load padding which others store into" begin
        ranges(f, args...) = ((stages, arrays) = IRON.launched_stages(f, args); IRON.launch_ranges(stages, arrays, IRON.NO_BORDERS))
        zero_, any_ = nt.PaddingMode.Zero, nt.PaddingMode.Undetermined
        three(size) = ntuple(_ -> host_array(Float32, size...), 3)
        @test ranges(last_row_program!, three((100, 60))..., zero_) == [1:1, 2:2]
        @test ranges(last_row_program!, ntuple(_ -> host_padded(zeros(Float32, 100, 60), (128, 64)), 3)..., zero_) == [1:1, 2:2]
        # Windows load what the stage before stored past the end, too.
        @test ranges(row_pairs_program!, three((100, 64))..., zero_) == [1:1, 2:2]
        # Tiles that divide the size, or a load that takes any padding, need no other launch.
        @test ranges(last_row_program!, three((128, 64))..., zero_) == [1:2]
        @test ranges(last_row_program!, three((100, 60))..., any_) == [1:2]
        # Each launch starts with the padding filled.
        four!(a, b, c, mode) = (last_row_program!(b, a, c, mode); last_row_program!(a, c, b, mode))
        @test ranges(four!, three((100, 60))..., zero_) == [1:1, 2:2, 3:3, 4:4]
        # A `reshape` has the padding of its array.
        y = host_padded(zeros(Float32, 100, 60), (128, 64))
        function through_reshape!(z, y, r, x)
            @tile grid = (4,) last_row!(y, x, nt.Constant(zero_), nt.Constant((64, 16)))
            @tile grid = (4,) last_row!(z, r, nt.Constant(zero_), nt.Constant((64, 16)))
        end
        r = NPUArray{Float32, 2}(y.shared, y.data, nothing, (99, 60), zero_)
        @test ranges(through_reshape!, host_array(Float32, 99, 60), y, r, host_array(Float32, 100, 60)) == [1:1, 2:2]

        report(args...) = sprint(io -> nt.report(io, last_row_program!, args..., zero_))
        @test occursin(r"stage 2 starts another launch on the same design: the load at .*padded.jl:\d+ in stage 2, `last_row!`, is of an array of 100x60", report(three((100, 60))...))
        @test !occursin("another launch", report(three((128, 64))...))

        # The host moves whole columns of cores, whose points past the grid compute no element.
        two_columns!(z, y, x) = begin
            tiles = nt.Constant((64, 16))
            @tile grid = (2,) last_row!(y, x, nt.Constant(nt.PaddingMode.Zero), tiles)
            @tile grid = (2,) last_row!(z, y, nt.Constant(nt.PaddingMode.Zero), tiles)
        end
        @test ranges(two_columns!, (host_array(Float32, 64, 32) for _ in 1:3)...) == [1:2]
        # Under `@fuse` only the padding of weights matters.
        launches(f, args...) = map(l -> l.statements, IRON.launches_of(statements_of(f, args...)))
        T = BFloat16
        for K in (5, 64)
            args = (host_array(Float32, 64, 16), host_array(T, 64, K), host_array(T, 64, 32), host_array(T, 32, K), host_array(T, K, 16))
            @test launches(made_weights!, args...) == (K == 5 ? [1:1, 2:2] : [1:2])
        end
        # Of a factor, rows past its end that the first product may leave infinite there.
        for (K, N) in ((51, 64), (52, 64), (64, 1))
            args = (host_array(Float32, 10, N), host_array(T, K, N), host_array(T, 10, K), host_array(T, K, 32), host_array(T, 32, N), host_array(T, K))
            @test launches(two_products!, args...) == (K == 51 ? [1:1, 2:2] : [1:2])
        end
    end

    @testset "stores that cover their array" begin
        function covers(f, dims, arguments...; grid = (4,))
            stages, arrays = IRON.launched_stages(f, (host_array(Float32, dims...), host_array(Float32, dims...), arguments...); grid)
            plan = only(IRON.plain_plans(stages, arrays))
            return any(m -> IRON.covers_array(plan, m), plan.mappings)
        end
        tiles, mode = nt.Constant((64, 16)), nt.Constant(nt.PaddingMode.Zero)
        @test covers(one_more!, (100, 60), mode, tiles) && covers(one_more!, (128, 64), mode, tiles)
        @test !covers(one_more!, (100, 60), mode, tiles; grid = (3,))
        @test covers(chosen_tiles!, (60, 60), j -> (1, j), tiles) && covers(chosen_tiles!, (64, 64), j -> (1, 5 - j), tiles)
        @test !covers(chosen_tiles!, (100, 60), j -> (1, j), tiles)
        @test !covers(chosen_tiles!, (256, 64), j -> (j, j), tiles)
        @test !covers(chosen_tiles!, (64, 112), j -> (1, 2 * j - 1), tiles)
        @test !covers(chosen_tiles!, (64, 80), j -> (1, j + 1), tiles)
        # The tiles that a loop with a step leaves out, also where the last tile is stored.
        @test !covers(odd_rows!, (190, 60), tiles)
        # Neither a condition nor the count of a loop around a store may differ from core to core.
        @test_throws "is not known when the launch starts" covers(some_cores!, (60, 60), tiles)
        @test_throws "its bounds depend on `nt.bid(1)`" covers(rows_by_core!, (60, 60), tiles)
        # Those that are the same for all count as the launch has them.
        @test covers(first_rows!, (250, 60), 4, tiles) && !covers(first_rows!, (250, 60), 3, tiles) && !covers(first_rows!, (250, 60), 0, tiles)
        @test covers(if_positive!, (60, 60), 1, tiles) && !covers(if_positive!, (60, 60), 0, tiles)
    end

    @testset "what `IRON.prepare` cannot give" begin
        a = host_array(Float32, 100, 60)
        need(a, mode, size = (128, 64)) = IRON.MemoryNeed(a, size, mode)
        @test_throws "padding modes `NegInf` and `Zero`" IRON.with_needs(a, [need(a, :NegInf), need(a, :Zero)])
        for mode in (nt.PaddingMode.Zero, nt.PaddingMode.Undetermined)
            b = host_padded(zeros(Float32, 100, 60), (104, 60), mode)
            @test_throws "make it with `padding = nt.PaddingMode.NegInf`" IRON.with_needs(b, [need(b, :NegInf)])
        end
        found = IRON.GivenArrays(NPUArray[])
        IRON.Adapt.adapt(found, (a, [a], (; x = Any[1, a]), [1.0], Dict(1 => a)))
        @test length(found.arrays) == 3
    end

    npu_present() && @testset "launches" begin
        zero_, inf, any_ = nt.PaddingMode.Zero, nt.PaddingMode.NegInf, nt.PaddingMode.Undetermined
        tiles = nt.Constant((64, 16))
        run!(y, x, mode) = @npu grid = (4,) one_more!(y, x, nt.Constant(mode), tiles)
        # Sums that are exact: the cores round others in their own way.
        X = rand(Float32.(-8:0.25:8), 100, 60)
        past(a) = past_end(a)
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

        @testset "a launch that stores a part of an array keeps the rest" begin
            y = NPUArray{Float32}(undef, 100, 60)
            for value in (5, 6)
                fill!(y, value)
                @npu grid = (4,) chosen_tiles!(y, NPUArray(X), j -> (1, j), tiles)
                @test Array(y)[1:64, :] == X[1:64, :] .+ 1 && all(==(value), Array(y)[65:end, :])
            end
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

        @testset "padding that a launch or a stage stored" begin
            for mode in (zero_, inf), memory in (nothing, (128, 64))
                past = mode === zero_ ? 0.0f0 : -Inf32
                next(X) = last_row(X, past)
                same(a, X) = isequal(Array(a), X)
                make() = NPUArray{Float32}(undef, 100, 60; memory, padding = mode)
                x, y, z = NPUArray(X; memory, padding = mode), make(), make()
                before = IRON.run_counts().runs
                @npu last_row_program!(z, y, x, mode)
                @test IRON.run_counts().runs == before + 2
                @test same(y, next(X)) && same(z, next(next(X)))
                # The stages are not made one launch.
                stages, arrays = IRON.launched_stages(last_row_program!, (z, y, x, mode))
                @test_throws "The host pads arrays between launches only" IRON.new_launch(stages, arrays, nothing; options = IRON.TileOptions())
                # In place, on the array itself or on the copy that the launch keeps.
                want = X
                for _ in 1:4
                    @npu grid = (4,) last_row!(x, x, nt.Constant(mode), tiles)
                    want = next(want)
                    @test same(x, want)
                end
            end
        end

        # The first product is `-Inf` past the end of `h`, an odd number of rows.
        @testset "a function that is infinite past the end" begin
            logs!(y, h, V, W, x) = @fuse (h .= BFloat16.(log.(W * x)); y .= V * h; y)
            for K in (51, 101)
                V, W, x = NPUArray(ones(BFloat16, 10, K)), NPUArray(ones(BFloat16, K, 32)), NPUArray(fill(BFloat16(0.0625), 32, 64))
                y, h = NPUArray{Float32}(undef, 10, 64), NPUArray{BFloat16}(undef, K, 64)
                logs!(y, h, V, W, x)
                @test all(≈(K * Float32(BFloat16(log(2.0f0))); rtol = 1.0f-2), Array(y))
            end
        end

        # MX blocks are 8 columns: the second and the third product load what the ones before stored past
        # the end of their results, which is zeros although the logarithm is infinite there. Only so are
        # the three one launch. The last vector of 32 rows is filled in part where there are 300 rows, and
        # with 70 the last tile has 6 rows: a vector filled in part, then one of zeros.
        @testset "zeros that a product stores past the end, with $M rows and $N columns" for (M, K, N) in ((300, 100, 64), (70, 20, 64), (300, 100, 3))
            layers!(y, h, g, U, V, W, x, a, b) = @fuse begin
                h .= BFloat16.(log.(W * x .+ a))
                g .= BFloat16.(log.(V * h .+ b))
                y .= U * g
            end
            weights = (fill(0.5f0, M, 32), fill(0.0625f0, K, M), fill(0.25f0, 10, K))
            W, V, U = map(w -> IRON.QuantizedMatrix{IRON.MX{Int8}}(w), weights)
            A, B, x = fill(1.0f0, M), fill(2.0f0, K), repeat(Float32.(1:N)'; inner = (32, 1)) ./ 8
            y, h, g = NPUArray{Float32}(undef, 10, N), NPUArray{BFloat16}(undef, M, N), NPUArray{BFloat16}(undef, K, N)
            given = (y, h, g, U, V, W, NPUArray(BFloat16.(x)), NPUArray(BFloat16.(A)), NPUArray(BFloat16.(B)))
            @test [l.statements for l in IRON.launches_of(IRON.statements_of(layers!, given...))] == [1:3]
            layers!(given...)
            first_ = log.(weights[1] * x .+ A)
            second = log.(weights[2] * first_ .+ B)
            @test Array(h) ≈ first_ rtol = 1.0f-2
            @test Array(g) ≈ second rtol = 2.0f-2
            @test Array(y) ≈ weights[3] * second rtol = 2.0f-2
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
            stays = r"still copy a 100×60 NPUArray\{Float32, 2\}, which shares its memory with another array"
            @test (@test_logs (:warn, stays) IRON.prepare(both!, y, x, reshape(x, 60, 100)))[2] === x
            # Also one of the same size, which a launch takes as the same array.
            @test (@test_logs (:warn, stays) IRON.prepare(both!, y, x, reshape(x, 100, 60)))[2] === x
            # Arrays in a `Vector` and in tuples are found, and what a closure captures is not.
            layer!(ys, (; x)) = run!(ys[1], x, zero_)
            ys, (; x) = @test_logs IRON.prepare(layer!, [y], (; x))
            @test IRON.memory_size(ys[1]) == IRON.memory_size(x) == (128, 64)
            captured = NPUArray(X)
            @test IRON.memory_size(only(@test_logs (:warn, r"is not found in the arguments") IRON.prepare(y -> run!(y, captured, zero_), y))) == (128, 64)
            x = NPUArray(X)
            # One array has one padding.
            modes!(y, x) = (run!(y, x, inf); run!(y, x, zero_))
            @test_throws "padding modes `NegInf` and `Zero`" IRON.prepare(modes!, y, x)
            @test_throws "make it with `padding = nt.PaddingMode.NegInf`" IRON.prepare(run!, y, whole(zero_), inf)
            # A program is launched in the function that is prepared.
            @test_throws "a function that launches the program" IRON.prepare(last_row_program!, y, y, x, zero_)
            z = NPUArray{Float32}(undef, 100, 60)
            ready = IRON.prepare((args...) -> @npu(last_row_program!(args...)), z, y, x, zero_)
            @test all(a -> IRON.memory_size(a) == (128, 64), ready[1:3])
            @npu last_row_program!(ready...)
            @test Array(ready[1]) == last_row(last_row(X))
            # What the dry run made keeps no copies of the arrays.
            IRON.empty_plans!()
            IRON.prepare(run!, y, x, inf)
            made = [l for d in values(IRON.TILE_DESIGNS) for l in values(d.sequences)]
            @test length(made) == 1 && count(!isnothing, only(made).copied) == 2 && all(isnothing, only(made).copies)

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
