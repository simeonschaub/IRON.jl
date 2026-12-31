# The tile kernels of the examples (`examples/tile_dense.jl`,
# `examples/tile_attention.jl`, `examples/tile_fmha.jl`): what they pack and plan, and, on a machine with
# an NPU, their results against the host.
#
#     julia --project=test test/tile_examples.jl

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

using IRON
import IRON.NPUTile as nt
using BFloat16s: BFloat16
using Random: Xoshiro
using Test

include("tile_example_kernels.jl")

module TileExampleKernels
    using BFloat16s: BFloat16
    relu(x) = max(x, zero(x))
    relu_bias(sums, bias) = BFloat16.(relu.(sums .+ Float32.(bias)))
end

@testset "the tile kernels of the examples" begin
    (; pack_dense, dense!, dense_columns!, dense_parts!, dense_columns_parts!, layernorm!, normalized) = TileExamples
    (; plus_bias, plus_residual, attention_cache, remember!, attend_heads!, attend_text!) = TileExamples
    (; relu, relu_bias) = TileExampleKernels

    @testset "packed weights" begin
        W, b = BFloat16.(reshape(1:(48 * 16), 48, 16) .% 7), BFloat16.(1:48)
        packed = pack_dense(W, b)
        @test size(packed) == (32 * 17, 2)
        @test reshape(packed[1:(32 * 16), 1], 32, 16) == W[1:32, :] && packed[(32 * 16 + 1):end, 1] == b[1:32]
        @test reshape(packed[1:(32 * 16), 2], 32, 16)[1:16, :] == W[33:48, :] && all(iszero, packed[(32 * 16 + 17):end, 2])
        # In parts: the first parts of all tiles of rows, then the second.
        W, b = BFloat16.(reshape(1:(32 * 64), 32, 64) .% 7), BFloat16.(1:32)
        parts = pack_dense(W, b; parts = 4, rows = 16)
        @test size(parts) == (16 * 17, 8)
        @test reshape(parts[1:(16 * 16), 4], 16, 16) == W[17:32, 17:32] && all(iszero, parts[(16 * 16 + 1):end, 4])
        @test parts[(16 * 16 + 1):end, 2] == b[17:32]
        @test_throws DimensionMismatch pack_dense(W, b; parts = 5)
    end

    @testset "a cache of keys and values" begin
        d, heads, kb = 32, 2, 16
        cache = attention_cache(d, 40; kb, heads)
        @test size(cache) == (2 * d * kb + kb, 3) && all(==(BFloat16(TileExamples.HIDDEN)), cache[(2 * d * kb + 1):end, :])
        key, value = BFloat16.(1:d), BFloat16.(-(1:d))
        remember!(cache, 18, key, value; kb, heads)
        dh = d ÷ heads
        # Key 18 is the second of block 2: a row of the keys of each head, and
        # a column of its values.
        for h in 1:heads
            keys = reshape(cache[(h - 1) * kb * dh .+ (1:(kb * dh)), 2], kb, dh)
            values = reshape(cache[d * kb + (h - 1) * dh * kb .+ (1:(dh * kb)), 2], dh, kb)
            @test keys[2, :] == key[(h - 1) * dh .+ (1:dh)] && values[:, 2] == value[(h - 1) * dh .+ (1:dh)]
        end
        @test cache[2 * d * kb + 2, 2] == 0 && count(iszero, cache[(2 * d * kb + 1):end, :]) == 1
        @test size(attention_cache(d, 40; kb, heads, rows = 2048), 1) == 2048
        @test_throws ArgumentError attention_cache(d, 40; kb, heads, rows = 16)
    end

    @testset "tile sizes and grids by default" begin
        y, x = zeros(BFloat16, 128, 64), zeros(BFloat16, 128, 64)
        # As many columns as leave every core a grid point, at most 16.
        @test nt.default_tiles(layernorm!, y, x) == (128, 2)
        @test nt.default_tiles(layernorm!, zeros(BFloat16, 128, 1024), zeros(BFloat16, 128, 1024)) == (128, 16)
        @test nt.default_tiles(layernorm!, zeros(BFloat16, 512, 4), zeros(BFloat16, 512, 4)) == (512, 1)
        @test IRON.tile_call(layernorm!, (y, x)).grid == (32,)
        # A dense layer is dealt by the rows of its weights or by its columns.
        wb = zeros(BFloat16, 64 * 129, 8)
        args = (zeros(BFloat16, 512, 1024), wb, zeros(BFloat16, 128, 1024), identity, relu_bias, nt.Constant((64, 16, 128)))
        @test IRON.tile_call(dense!, args).grid == (8,) && IRON.tile_call(dense_columns!, args).grid == (64,)
        parts = zeros(BFloat16, 32 * 65, 8)
        args = (zeros(BFloat16, 64, 40), parts, zeros(BFloat16, 256, 40), zeros(BFloat16, 64, 40), plus_residual, 4, nt.Constant((32, 4, 64, 64)))
        @test IRON.tile_call(dense_parts!, args).grid == (2,) && IRON.tile_call(dense_columns_parts!, args).grid == (10,)
    end

    @testset "the tile sizes to choose from" begin
        y, x = host_array(zeros(BFloat16, 128, 64)), host_array(zeros(BFloat16, 128, 64))
        # The default first, each on the kernel's grid for it.
        @test nt.candidate_tiles(layernorm!, y, x) == [(128, 2), (128, 16), (128, 8), (128, 4), (128, 1)]
        found = nt.candidates(layernorm!, y, x)
        @test [c.tiles for c in found] == nt.candidate_tiles(layernorm!, y, x)
        @test first(found).grid == (32,) && all(c -> c.fits, found)
        wb = host_array(pack_dense(zeros(BFloat16, 64, 128), zeros(BFloat16, 64)))
        out = host_array(zeros(BFloat16, 64, 64))
        for kernel in (dense!, dense_columns!)
            found = nt.candidates(kernel, out, wb, x, identity, relu_bias)
            @test [c.tiles for c in found] == [(32, tn, 128) for tn in (16, 8, 4, 2, 1)] && first(found).fits
        end
        @test [c.grid for c in nt.candidates(dense_columns!, out, wb, x, identity, relu_bias)] == [(4,), (8,), (16,), (32,), (64,)]
        # A list that is given takes the place of the kernel's.
        @test only(nt.candidates(layernorm!, y, x; candidates = [(128, 4)])).tiles == (128, 4)
        # A kernel without a method needs the list.
        message = try
            nt.candidates(dense_parts!, out, wb, x, out, plus_residual, 1)
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("has no tile sizes of its own", message) && occursin("nt.candidate_tiles", message)
    end

    @testset "attention as cuTile.jl's example has it" begin
        # What `fmha!` launches for these shapes: whole tiles of keys, a causal one, and shared keys.
        for (queries, keys, group, causal) in ((128, 128, 1, false), (256, 128, 1, true), (128, 100, 2, false))
            q, k = host_array(zeros(BFloat16, 64, queries, 4, 2)), host_array(zeros(BFloat16, 64, keys, 4 ÷ group, 2))
            args = (q, k, k, q, 0.125f0, 0, map(nt.Constant, (64, 4, 32, 32, group, causal, keys % 32 == 0))...)
            report = sprint(io -> nt.report(io, TileExamples.fmha_kernel, args...; grid = (4, queries ÷ 128, 8)))
            # The keys arrive as they are stored, and the core turns them.
            @test occursin("64x32x1x1", report)
            @test occursin("as $(group == 1 ? (4, queries ÷ 128, 4, 2) : (4, queries ÷ 128, 2, 2, 2)) for its indices", report)
        end
        # A causal launch sends the blocks of keys that the kernel counts for each four tiles of queries.
        A, constants = nt.TileArray{BFloat16, 4}, map(nt.Constant, (64, 8, 32, 32, 1, true, false))
        kernel = IRON.tile_kernel(TileExamples.fmha_kernel, Tuple{A, A, A, A, Float32, Int, map(typeof, constants)...})
        for (queries, keys, input_pos) in ((256, 256, 0), (200, 150, 30), (640, 100, 0), (100, 300, 1), (512, 1000, 77))
            q, k = (64, queries, 8, 1), (64, keys, 8, 1)
            plan = IRON.plan_launch(kernel; sizes = [q, k, k, q], grid = (4, cld(queries, 128), 8), integers = (input_pos,))
            blocks, (along,) = only((l.number, l.along) for l in kernel.loops if !isempty(l.along))
            counts = [IRON.loop_trips(plan.values, blocks, Dict{IRON.IndexVariable, Int}(along => n)) for n in 1:cld(queries, 128)]
            @test counts == [cld(min(keys, input_pos + 128n), 32) for n in 1:cld(queries, 128)] && plan.trips[blocks] == maximum(counts)
        end
    end

    @testset "what the kernels compile to" begin
        A(n) = nt.TileArray{BFloat16, n}
        plan(f, T) = (kernel = IRON.tile_kernel(f, T); IRON.core_plan(kernel, IRON.design_streams([kernel])))
        # A packed tile of weights is used where it arrives, and so is a block
        # of a cache: their parts are not copied.
        for kernel in (dense!, dense_columns!)
            core = plan(kernel, Tuple{A(2), A(2), A(2), typeof(normalized), typeof(plus_bias), typeof(nt.Constant((32, 16, 128)))})
            @test isempty(core.kept)
        end
        # The sums of the softmax are computed where they were.
        heads = plan(attend_heads!, Tuple{A(2), A(2), A(2), Int, typeof(nt.Constant((128, 16, 16, 4, 4128)))})
        @test isempty(heads.kept)
        text = plan(attend_text!, Tuple{A(2), A(2), A(2), A(2), Int, typeof(nt.Constant((128, 16, 16, 4, 4128, 4)))})
        @test isempty(text.kept)
    end
end

if npu_present()
    @testset "the tile kernels of the examples on the NPU" begin
        (; pack_dense, dense!, dense_columns!, dense_parts!, dense_columns_parts!, layernorm!, plus_residual) = TileExamples
        (; attention_cache, remember!, attend_heads!) = TileExamples
        (; relu, relu_bias) = TileExampleKernels
        rng = Xoshiro(7)
        # Small integers: sums of their products are exact in `Float32`, so
        # the results are compared with the host's by `==`.
        ints(dims...) = BFloat16.(rand(rng, -4:4, dims...))

        @testset "attention as cuTile.jl's example has it" begin
            (; test_fmha) = TileExamples
            # Each compares with the host and throws where it differs.
            @test quiet(() -> test_fmha(2, 8, 128, 128, 64; qk_scale = 0.25f0)) === nothing
            @test quiet(() -> test_fmha(1, 8, 256, 128, 64; causal = true)) === nothing
            # Few keys with most of the weight, for which the exponentials in `BFloat16` are least exact.
            @test quiet(() -> test_fmha(1, 8, 256, 256, 64; uneven = true)) === nothing
            @test quiet(() -> test_fmha(1, 8, 256, 256, 64; uneven = true, causal = true)) === nothing
            # Queries after 48 others, whose keys they see too.
            @test quiet(() -> test_fmha(1, 8, 128, 192, 64; causal = true, input_pos = 48)) === nothing
            # Queries that share keys, and keys that are no whole number of tiles.
            @test quiet(() -> test_fmha(1, 8, 128, 100, 64; query_group_size = 2)) === nothing
            # The same with a mask, and queries that are no whole number of tiles, or of rounds of four.
            @test quiet(() -> test_fmha(1, 8, 128, 100, 64; causal = true)) === nothing
            @test quiet(() -> test_fmha(1, 8, 200, 200, 64; causal = true, query_group_size = 4)) === nothing
            @test quiet(() -> test_fmha(1, 8, 160, 150, 64; causal = true, input_pos = 30)) === nothing
            # Fewer heads than columns of the array, more, and many: columns that end at different times.
            for (batch, heads) in ((1, 4), (1, 12), (8, 16)), causal in (false, true)
                @test quiet(() -> test_fmha(batch, heads, 330, 330, 64; causal)) === nothing
            end
        end

        @testset "dense layers" begin
            for (M, K, N) in [(512, 128, 1024), (512, 128, 16), (100, 128, 200), (64, 64, 3)]
                W, X, B = ints(M, K), ints(K, N), ints(M)
                y, wb, x = NPUArray{BFloat16}(undef, M, N), NPUArray(pack_dense(W, B; rows = 64)), NPUArray(X)
                expected = BFloat16.(relu.(Float32.(W) * Float32.(X) .+ Float32.(B)))
                # Each kernel on its grid by default.
                for kernel in (dense!, dense_columns!)
                    fill!(y, 0)
                    quiet(() -> @npu kernel(y, wb, x, identity, relu_bias, nt.Constant((64, 16, K))))
                    @test Array(y) == expected
                end
            end
        end

        @testset "layernorm" begin
            for (M, N) in [(128, 1024), (128, 5), (512, 100)]
                X = BFloat16.(randn(rng, Float32, M, N) .* 3 .+ 1)
                y, x = NPUArray{BFloat16}(undef, M, N), NPUArray(X)
                quiet(() -> @npu layernorm!(y, x))
                @test isapprox(Float32.(Array(y)), layernorm(Float32.(X)); rtol = 1.0e-2, atol = 2.0e-2)
            end
        end

        @testset "attention" begin
            d, heads, kb, context = 128, 4, 16, 128
            dh = d ÷ heads
            for (N, last) in [(16, 5), (64, 128), (1, 100)]
                Q = BFloat16.(randn(rng, Float32, d, N))
                Ks, Vs = BFloat16.(randn(rng, Float32, d, last)), BFloat16.(randn(rng, Float32, d, last))
                cache = attention_cache(d, context; kb, heads)
                foreach(p -> remember!(cache, p, Ks[:, p], Vs[:, p]; kb, heads), 1:last)
                y, q, kv = NPUArray{BFloat16}(undef, d, N), NPUArray(Q), NPUArray(cache)
                expected = zeros(Float32, d, N)
                for h in 1:heads
                    rows = ((h - 1) * dh + 1):(h * dh)
                    scores = Float32.(Ks[rows, :])' * Float32.(Q[rows, :]) ./ sqrt(Float32(dh))
                    weights = exp.(scores .- maximum(scores; dims = 1))
                    expected[rows, :] .= Float32.(Vs[rows, :]) * (weights ./ sum(weights; dims = 1))
                end
                # A grid point a head: the cores of a column have a head each.
                for tn in (16, 1)
                    fill!(y, 0)
                    tiles = nt.Constant((d, tn, kb, heads, size(cache, 1)))
                    quiet(() -> @npu grid = (heads, cld(N, tn)) attend_heads!(y, q, kv, cld(last, kb), tiles))
                    @test isapprox(Float32.(Array(y)), expected; rtol = 1.0e-2, atol = 3.0e-2)
                end
            end
        end

        @testset "a layer in parts, with a residual" begin
            M, K = 64, 256
            W, B = ints(M, K), ints(M)
            wb = NPUArray(pack_dense(W, B; parts = 4, rows = 32))
            # Two tiles of columns need more transfers than a shim tile has
            # descriptors for: they are started in the order of the kernel.
            for (N, tn) in [(32, 16), (1, 1)]
                X, R = ints(K, N), ints(M, N)
                y, x, r = NPUArray{BFloat16}(undef, M, N), NPUArray(X), NPUArray(R)
                quiet(() -> @npu dense_parts!(y, wb, x, r, plus_residual, 4, nt.Constant((32, tn, 64, M))))
                @test Array(y) == BFloat16.(Float32.(W) * Float32.(X) .+ Float32.(B) .+ Float32.(R))
            end
            # The same layer over the columns: a core computes every row of
            # four columns.
            N = 40
            X, R = ints(K, N), ints(M, N)
            y, x, r = NPUArray{BFloat16}(undef, M, N), NPUArray(X), NPUArray(R)
            quiet(() -> @npu dense_columns_parts!(y, wb, x, r, plus_residual, 4, nt.Constant((32, 4, 64, M))))
            @test Array(y) == BFloat16.(Float32.(W) * Float32.(X) .+ Float32.(B) .+ Float32.(R))
        end
    end
end
