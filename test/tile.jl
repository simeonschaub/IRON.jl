# Tile kernels: what the analysis derives from a kernel, what it rejects, and,
# on a machine with an NPU, the library kernels against the host.
#
#     julia --project=test test/tile.jl

using IRON
import IRON.NPUTile as nt
using BFloat16s: BFloat16
import NNlib
using Random: Xoshiro
using Test

module TileKernels
    using IRON
    import IRON.NPUTile as nt
    using BFloat16s: BFloat16
    using LinearAlgebra: mul!

    relu(x) = max(x, zero(x))
    relu_bias(acc, b) = BFloat16.(relu.(acc .+ Float32.(b)))

    # A dense layer with the weights and the bias as arrays of their own.
    function dense_columns!(y, W, x, b, f::F, tiles) where {F}
        tm, tn, K = tiles
        j = nt.bid(1)
        xs = nt.load(x, (1, j), (K, tn))
        for i in 1:nt.num_tiles(W, 1, (tm, K))
            acc = muladd(nt.load(W, (i, 1), (tm, K)), xs, zeros(Float32, tm, tn))
            nt.store(y, (i, j), f(acc, nt.load(b, i, (tm,))))
        end
        return nothing
    end

    # Each tile of 16 columns doubled, read from `shift` columns further on.
    function doubled!(y, x, shift::Int, tiles)
        M, tn = tiles
        j = nt.bid(1)
        columns = nt.eachtile(x, (M, tn); step = (M, 1))
        nt.store(y, (1, j), BFloat16.(Float32.(nt.load(columns, (1, tn * (j - 1) + 1 + shift))) .* 2.0f0))
        return nothing
    end

    function squared_index!(y, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j * j), (M, tn)))
        return nothing
    end

    function data_index!(y, x, tiles)
        M, tn = tiles
        t = nt.load(x, (1, nt.bid(1)), (M, tn))
        nt.store(y, (1, Int(t[1, 1])), t)
        return nothing
    end

    function mixed_types!(y, x, z, tiles)
        M, tn = tiles
        j = nt.bid(1)
        nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), (M, tn))) .+ nt.load(z, (1, j), (M, tn))))
        return nothing
    end

    # A number that is given when the launch runs.
    function scaled!(y, x, s::Float32, tiles)
        M, tn = tiles
        j = nt.bid(1)
        nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), (M, tn))) .* s))
        return nothing
    end

    # A number that is part of the kernel.
    function salted_scale!(y, x, salt, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles) .* Float32(salt % 1000))
        return nothing
    end

    function shared_store!(y, x, tiles)
        M, tn = tiles
        nt.store(y, (1, 1), nt.load(x, (1, nt.bid(1)), (M, tn)))
        return nothing
    end

    # Each column less its largest element.
    function below_largest!(y, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        t = Float32.(nt.load(x, (1, j), (M, tn)))
        nt.store(y, (1, j), BFloat16.(t .- maximum(t; dims = 1)))
        return nothing
    end

    # Tiles made as Base makes arrays: each element plus one, and a tile of twos.
    function plus_one!(y, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        t = Float32.(nt.load(x, (1, j), (M, tn)))
        nt.store(y, (1, j), BFloat16.((t .+ ones(Float32, M, tn)) .* fill(2.0f0, M, tn)))
        return nothing
    end

    # The sum, the largest and the smallest of each row and of each column,
    # with loads and stores written with keywords.
    function reduced!(rows, columns, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        t = convert(Tile{Float32}, nt.load(x; index = (1, j), shape = (M, tn)))
        by_row = reshape(sum(t; dims = 2) .+ maximum(t; dims = 2) .* 2.0f0 .+ minimum(t; dims = 2) .* 4.0f0, (M, 1))
        nt.store(rows; index = (1, j), tile = BFloat16.(by_row))
        # A value per column, in every row of a tile.
        by_column = zeros(Float32, M, tn) .+ sum(t; dims = 1) .+ maximum(t; dims = 1) .* 2.0f0 .+ minimum(t; dims = 1) .* 4.0f0
        nt.store(columns; index = (1, j), tile = BFloat16.(by_column))
        return nothing
    end

    function scaled!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles) .* 2.0f0)
        return nothing
    end

    function shifted_scale!(y, x, k, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles) .* Float32(k))
        return nothing
    end

    function padded_load!(y, x, tiles)
        nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles; padding_mode = :zero))
        return nothing
    end

    function hinted_load!(y, x, tiles)
        nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles; latency = 1))
        return nothing
    end

    # Tiles that reach past the end of an array, and what they hold there.
    function padded!(y, z, x, mode, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles; padding_mode = mode))
        nt.store(z, (1, j), nt.load(nt.eachtile(x, tiles; padding_mode = mode), (1, j)))
        return nothing
    end

    function padded_two_ways!(y, x, tiles)
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles; padding_mode = nt.PaddingMode.Nan)
        nt.store(y, (1, j), t .+ nt.load(x, (1, j), tiles; padding_mode = nt.PaddingMode.PosInf))
        return nothing
    end

    # Numbers take the element type of a tile: the result is of `BFloat16`
    # here, and is stored as it is.
    function ruled_numbers!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), (nt.load(x, (1, j), tiles) .* 2.0f0 .+ 1.0) .* (0.5 .* 4))
        return nothing
    end

    function ruled_integers!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles) .* 2 .+ 1)
        return nothing
    end

    # What cuTile.jl writes without a dot, and a store that converts.
    function undotted!(y, z, x, tiles)
        j = nt.bid(1)
        f = Float32.(nt.load(x, (1, j), tiles))
        nt.store(y, (1, j), map(+, -(f + f) * 2 / 4.0, 3 * (f - f * 0.5)))
        nt.store(z, (1, j), nt.rsqrt.(f .* f .+ 1))
        return nothing
    end

    # Products of matrices and of a matrix and a vector.
    function products!(y, v, u, W, x, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        w = nt.load(W, (1, 1), (tm, K))
        nt.store(y, (1, j), w * nt.load(x, (1, j), (K, tn)))
        column = reshape(nt.load(x, (1, 16 * (j - 1) + 1), (K, 1)), K)
        product = w * column
        nt.store(v, (1, j), reshape(product, tm, 1))
        sums = muladd(w, column, Float32.(product))
        nt.store(u, (1, j), reshape(mul!(sums, w, column, true, true), tm, 1))
        return nothing
    end

    # A sum that a loop carries, as a broadcast that makes a tile.
    function summed!(y, x, tiles)
        j = nt.bid(1)
        acc = zeros(Float32, tiles)
        for i in 1:nt.num_tiles(x, 1, tiles)
            acc = acc .+ Float32.(nt.load(x, (i, j), tiles))
        end
        nt.store(y, (1, j), acc)
        return nothing
    end

    # One that reads another part of the sum too: its first column, for every column.
    function summed_with_column!(y, x, tiles)
        j = nt.bid(1)
        acc = zeros(Float32, tiles)
        for i in 1:nt.num_tiles(x, 1, tiles)
            acc = acc .+ Float32.(nt.load(x, (i, j), tiles)) .+ nt.subtile(acc, (1, 1), (tiles[1], 1))
        end
        nt.store(y, (1, j), acc)
        return nothing
    end

    # One whose sum of before is used after the new one is made.
    function summed_and_used!(y, x, tiles)
        j = nt.bid(1)
        acc = zeros(Float32, tiles)
        for i in 1:nt.num_tiles(x, 1, tiles)
            next = acc .+ Float32.(nt.load(x, (i, j), tiles))
            nt.store(y, (i, j), acc)
            acc = next
        end
        return nothing
    end

    # Two tiles that a loop exchanges.
    function exchanged!(y, z, x, tiles)
        j = nt.bid(1)
        a, b = Float32.(nt.load(x, (1, j), tiles)), zeros(Float32, tiles)
        for i in 1:nt.num_tiles(x, 1, tiles)
            a, b = b, a
        end
        nt.store(y, (1, j), a)
        nt.store(z, (1, j), b)
        return nothing
    end

    # Two that are computed from each other.
    function exchanged_sum!(y, W, x, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        a, b = zeros(Float32, tm, tn), zeros(Float32, tm, tn)
        for p in 1:nt.num_tiles(W, 2, (tm, K))
            a, b = b, muladd(nt.load(W, (1, p), (tm, K)), nt.load(x, (p, j), (K, tn)), a)
        end
        nt.store(y, (1, j), a .+ b)
        return nothing
    end

    function log_of_tile!(y, x, tiles)
        nt.store(y, (1, nt.bid(1)), BFloat16.(log.(Float32.(nt.load(x, (1, nt.bid(1)), tiles)))))
        return nothing
    end

    function sum_of_all!(y, x, tiles)
        t = Float32.(nt.load(x, (1, nt.bid(1)), tiles))
        nt.store(y, (1, nt.bid(1)), BFloat16.(t .+ sum(t)))
        return nothing
    end

    function muladd_of_floats!(y, x, tiles)
        t = Float32.(nt.load(x, (1, nt.bid(1)), tiles))
        nt.store(y, (1, nt.bid(1)), BFloat16.(muladd(t, t, t)))
        return nothing
    end

    # `muladd` where its last argument is used afterwards, in four ways: read;
    # written and not read; written through a view that was made before, and
    # an element of it; and added to again by each iteration of a loop.
    function kept_copies!(y1, y2, y3, y4, W, x, r, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        xs = nt.load(x, (1, j), (K, tn))
        w = nt.load(W, (1, 1), (tm, K))
        base = Float32.(nt.load(r, (1, j), (tm, tn)))
        s = muladd(w, xs, base)
        nt.store(y1, (1, j), BFloat16.(s .- base))
        c = zeros(Float32, tm, tn)
        s = muladd(w, xs, c)
        fill!(c, 7.0f0)
        nt.store(y2, (1, j), BFloat16.(s))
        c = zeros(Float32, tm, tn)
        part = nt.subtile(c, (1, 2), (tm, 1))
        s = muladd(w, xs, c)
        fill!(part, 5.0f0)
        c[1, 1] = 3.0f0
        nt.store(y3, (1, j), BFloat16.(s))
        for i in 1:2
            s = muladd(w, xs, base)
            nt.store(y4, (i, j), BFloat16.(s))
        end
        return nothing
    end

    # A sum that a loop carries, started with `mul!`, and a tile that is stored twice.
    function carried!(y, z, W, x, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        acc = Tile{Float32}(undef, tm, tn)
        mul!(acc, nt.load(W, (1, 1), (tm, K)), nt.load(x, (1, j), (K, tn)))
        for p in 2:nt.num_tiles(W, 2, (tm, K))
            acc = muladd(nt.load(W, (1, p), (tm, K)), nt.load(x, (p, j), (K, tn)), acc)
        end
        t = nt.store(y, (1, j), BFloat16.(acc))
        nt.store(z, (1, j), t)
        return nothing
    end

    # The tile that a loop starts with is used after the loop.
    function carried_and_kept!(y, W, x, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        start = zeros(Float32, tm, tn)
        acc = start
        for p in 1:nt.num_tiles(W, 2, (tm, K))
            acc = muladd(nt.load(W, (1, p), (tm, K)), nt.load(x, (p, j), (K, tn)), acc)
        end
        nt.store(y, (1, j), BFloat16.(acc .+ start))
        return nothing
    end

    # Kernels that the tests define again: each tile times a number.
    function redefined!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), tiles)) .* 2.0f0))
        return nothing
    end
    function rescaled!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), tiles)) .* 2.0f0))
        return nothing
    end

    function below_largest_program!(y, x)
        @tile below_largest!(y, x, nt.Constant((size(x, 1), 16)))
        return nothing
    end

    # Kernels whose grid is inferred. Two results from each tile of columns.
    function two_results!(y, z, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        t = nt.load(x, (1, j), (M, tn))
        nt.store(y, (1, j), t)
        nt.store(z, (1, j), t)
        return nothing
    end

    # Four tiles of columns to a grid point.
    function four_tiles!(y, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        for t in 1:4
            nt.store(y, (1, 4 * (j - 1) + t), nt.load(x, (1, 4 * (j - 1) + t), (M, tn)))
        end
        return nothing
    end

    # The tiles of columns in reverse order: the store does not say how many
    # grid points there are, and the load does.
    function reversed!(y, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        nt.store(y, (1, nt.num_blocks(1) + 1 - j), nt.load(x, (1, j), (M, tn)))
        return nothing
    end
    function reversed_both!(y, x, tiles)
        M, tn = tiles
        j = nt.num_blocks(1) + 1 - nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), (M, tn)))
        return nothing
    end

    # The tiles of `x` stored into `y`, or into `z` if `second` is 1.
    function either!(y, z, x, second::Int, tiles)
        M, tn = tiles
        j = nt.bid(1)
        t = nt.load(x, (1, j), (M, tn))
        if second == 1
            nt.store(z, (1, j), t)
        else
            nt.store(y, (1, j), t)
        end
        return nothing
    end

    # A tile to every point of a grid of two axes.
    function two_axes!(y, x, tiles)
        i, j = nt.bid(1), nt.bid(2)
        nt.store(y, (i, j), nt.load(x, (i, j), tiles))
        return nothing
    end

    # A kernel that names no grid point.
    function one_tile!(y, x, tiles)
        nt.store(y, (1, 1), nt.load(x, (1, 1), tiles))
        return nothing
    end

    # A layer with its logits in `Float32`, after a normalization.
    function logits!(h, y, x, wb)
        @tile nt.layernorm!(h, x)
        @tile nt.dense!(y, wb, h, nt.normalized, nt.BiasedSums(identity))
        return nothing
    end

    function many_arrays!(ys, xs)
        for (y, x) in zip(ys, xs)
            @tile nt.layernorm!(y, x)
        end
        return nothing
    end

    # Two stages of a program: a layer after a normalization.
    function two_layers!(h, y, x, wb)
        @tile nt.layernorm!(h, x)
        @tile nt.dense!(y, wb, h, identity, nt.Biased(relu))
        return nothing
    end
end

A(n) = nt.TileArray{BFloat16, n}
kernel_error(f) = try
    f()
    ""
catch e
    e isa IRON.KernelError || rethrow()
    sprint(showerror, e)
end

@testset "tile kernels" begin
    @testset "derived mappings" begin
        T = Tuple{A(2), A(2), A(2), A(1), typeof(TileKernels.relu_bias), typeof(nt.Constant((32, 16, 128)))}
        kernel = IRON.tile_kernel(TileKernels.dense_columns!, T)
        @test [(a.kind, a.arg, a.shape) for a in kernel.accesses] ==
            [(:load, 3, [128, 16]), (:load, 2, [32, 128]), (:load, 4, [32]), (:store, 1, [32, 16])]
        @test all(a -> occursin("tile.jl", a.line), kernel.accesses)
        plan = IRON.plan_launch(kernel; sizes = [(512, 1024), (512, 128), (128, 1024), (512,)], grid = (64,))
        @test plan.trips == Dict(1 => 16)
        x, w, b, y = plan.mappings
        @test x.axes == [1] && isempty(x.counters) && isempty(x.shared)
        @test isempty(w.axes) && w.shared == [1] && w.counters == [1]
        @test isempty(b.axes) && b.counters == [1]
        @test y.axes == [1] && y.counters == [1]
        @test IRON.tile_stride(x, IRON.GridAxis(1)) == 128 * 16
        @test IRON.tile_stride(w, IRON.LoopCounter(1)) == 32
        @test IRON.tile_stride(y, IRON.GridAxis(1)) == 512 * 16 && IRON.tile_stride(y, IRON.LoopCounter(1)) == 32
        @test IRON.access_slot.(kernel.accesses) == [IRON.OWN_STREAM, IRON.SHARED_STREAM, IRON.SHARED_STREAM, IRON.OUT_STREAM]

        # Arrays that do not hold whole tiles are padded.
        padded = IRON.plan_launch(kernel; sizes = [(100, 200), (100, 128), (128, 200), (100,)], grid = (13,))
        @test [m.padded for m in padded.mappings] == [(128, 208), (128, 128), (128,), (128, 208)]

        # An integer argument is an offset that a launch knows.
        kernel = IRON.tile_kernel(TileKernels.doubled!, Tuple{A(2), A(2), Int, typeof(nt.Constant((64, 16)))})
        plan = IRON.plan_launch(kernel; sizes = [(64, 64), (64, 128)], grid = (4,), integers = (40,))
        @test IRON.tile_origin(plan.mappings[1], Dict(IRON.GridAxis(1) => 2)) == 64 * (16 + 40)
    end

    @testset "the code of a core" begin
        T = Tuple{A(2), A(2), A(2), A(1), typeof(TileKernels.relu_bias), typeof(nt.Constant((32, 16, 128)))}
        kernel = IRON.tile_kernel(TileKernels.dense_columns!, T)
        streams = IRON.design_streams([kernel])
        # The tiles of the weights and of the bias, 8192 and 64 bytes, take
        # turns on the shared stream: its objects are a part of the larger, so
        # that the smaller is not sent with 127 times its size of padding.
        @test streams.eltypes == (BFloat16, BFloat16, BFloat16) && streams.chunks == (128 * 16, 32 * 128 ÷ 16, 32 * 16)
        @test IRON.shared_object_bytes([8192, 64], [1, 1]) == 512
        # A small tile that is loaded once does not make the objects smaller.
        @test IRON.shared_object_bytes([8192, 1024], [1, 0]) == 8192
        @test IRON.shared_object_bytes([8256], [1]) == 8256
        core = IRON.core_plan(kernel, streams)
        # The tile of the input and that of the bias are used where they
        # arrive, the tile of the weights is copied from its 16 objects, and
        # the result is computed in the object that is sent.
        @test sort([(l.chunks, l.hold) for l in values(core.loads)]) == [(1, 0), (1, 0), (16, 1)]
        @test count(s -> s.bound, values(core.stores)) == 1
        @test core.scratch == Type[Tile{BFloat16, Tuple{32, 128}}, Tile{Float32, Tuple{32, 16}}]
        design = IRON.TileDesign([core])
        mlir = generate_mlir(IRON.canonical_program(design))
        @test count("aie.core", mlir) == 32 && occursin("memref.reinterpret_cast", mlir)
        # The stores of the copy of the weights and of the fill of the sums
        # are marked, so that the compiler of a core keeps their loops.
        @test occursin(r"\"vector.store\"\(.*<\{nontemporal = true\}>", mlir) && !occursin("iron.moved_store", mlir)

        packed = IRON.tile_kernel(nt.dense_columns!, Tuple{A(2), A(2), A(2), typeof(identity), nt.Biased{typeof(TileKernels.relu)}, typeof(nt.Constant((32, 16, 128)))})
        @test only(IRON.design_streams([packed]).chunks[2:2]) == 32 * 128 + 32
    end

    @testset "the transfers of a launch" begin
        @test [(s.base, s.rounds) for s in IRON.tile_shares(64)] == [(4 * (c - 1) * 2, 2) for c in 1:8]
        @test [(s.base, s.rounds) for s in IRON.tile_shares(3)] == [(0, 1)]
        # The last column's range ends with the grid.
        shares = IRON.tile_shares(13)
        @test length(shares) == 4 && last(shares).base == 9 && all(s -> s.rounds == 1, shares)
        @test IRON.grid_reach((3,)) == (4,) && IRON.grid_reach((9,)) == (9,)
        # With two axes, the cores of a column have the points of the first.
        shares = IRON.launch_shares((4, 11))
        @test [(s.base, s.rounds) for s in shares] == [(0, 2), (2, 2), (4, 2), (6, 1), (7, 1), (8, 1), (9, 1), (10, 1)]
        @test IRON.share_point((4, 11), shares[2], 3, 1) == Dict(IRON.GridAxis(1) => 3, IRON.GridAxis(2) => 4)
        @test occursin("has 4 points", kernel_error(() -> IRON.launch_shares((3, 5))))
        @test IRON.merged_dims([(4, 64), (2, 16), (16, 1)]) == [(4, 64), (32, 1)]
        @test IRON.merged_dims([(4, 32), (2, 16), (16, 1)]) == [(128, 1)]
    end

    @testset "the grid that follows from a kernel" begin
        C(tiles...) = typeof(nt.Constant(tiles))
        grid_of(f, T, sizes; integers = ()) = IRON.infer_grid(IRON.tile_kernel(f, T); sizes, integers)
        # The tiles of the array that is stored, along the dimension that `nt.bid` indexes.
        T = Tuple{A(2), A(2), A(2), A(1), typeof(TileKernels.relu_bias), C(32, 16, 128)}
        @test grid_of(TileKernels.dense_columns!, T, [(512, 1024), (512, 128), (128, 1024), (512,)]) == (64,)
        @test grid_of(TileKernels.dense_columns!, T, [(100, 200), (100, 128), (128, 200), (100,)]) == (13,)
        @test grid_of(TileKernels.dense_columns!, T, [(100, 16), (100, 128), (128, 16), (100,)]) == (1,)
        # The stores decide: a load may read a part of a larger array.
        T = Tuple{A(2), A(2), Int, C(64, 16)}
        @test all(shift -> grid_of(TileKernels.doubled!, T, [(64, 64), (64, 128)]; integers = (shift,)) == (4,), (0, 40, 64))
        # `nt.report` says which loads are ignored.
        ignored = IRON.ignored_loads(IRON.tile_kernel(TileKernels.doubled!, T); sizes = [(64, 64), (64, 128)], integers = (40,))
        @test length(ignored) == 1
        @test occursin(r"^the load at \S*tile.jl:\d+ gives 6, for the 128 elements along dimension 2", only(ignored))
        @test endswith(only(ignored), "is ignored for the grid: the stores give axis 1 4 points, and the load reads a part of its array")
        @test isempty(IRON.ignored_loads(IRON.tile_kernel(TileKernels.doubled!, T); sizes = [(64, 64), (64, 64)], integers = (0,)))
        # An index with the counter of a loop: a grid point is four tiles.
        T = Tuple{A(2), A(2), C(64, 16)}
        @test grid_of(TileKernels.four_tiles!, T, [(64, 256), (64, 256)]) == (4,)
        @test grid_of(TileKernels.four_tiles!, T, [(64, 272), (64, 272)]) == (5,)
        # A kernel that names no grid point has one.
        @test grid_of(TileKernels.one_tile!, T, [(64, 16), (64, 16)]) == (1,)
        # Only the stores that a launch makes count.
        T3 = Tuple{A(2), A(2), A(2), Int, C(64, 16)}
        @test grid_of(TileKernels.either!, T3, [(64, 64), (64, 128), (64, 128)]; integers = (0,)) == (4,)
        @test grid_of(TileKernels.either!, T3, [(64, 64), (64, 128), (64, 128)]; integers = (1,)) == (8,)
        # Where no store says how many points an axis has, the loads do.
        @test grid_of(TileKernels.reversed!, T, [(64, 64), (64, 64)]) == (4,)
        message = kernel_error(() -> grid_of(TileKernels.reversed_both!, T, [(64, 64), (64, 64)]))
        @test occursin("does not follow from its loads and stores: none has an index that says how many points axis 1 has", message)
        @test occursin(r"the store at \S*tile.jl:\d+ has an index along dimension 2 that falls as `nt.bid\(1\)` grows", message)
        @test occursin("Launch it with `grid = (...)`", message)
        # Two stores that disagree are named, each with its line.
        T3 = Tuple{A(2), A(2), A(2), C(64, 16)}
        @test grid_of(TileKernels.two_results!, T3, [(64, 64), (64, 64), (64, 64)]) == (4,)
        message = kernel_error(() -> grid_of(TileKernels.two_results!, T3, [(64, 64), (64, 128), (64, 128)]))
        first_store = findfirst(contains("nt.store(y, (1, j), t)"), readlines(@__FILE__))
        @test occursin("they give axis 1 different numbers of points", message)
        @test occursin("The store at $(@__FILE__):$first_store gives 4, for the 64 elements along dimension 2 of its array in tiles of 16", message)
        @test occursin("the store at $(@__FILE__):$(first_store + 1) gives 8, for the 128 elements", message)
        # A grid of two axes has a point for each core of a column along the first.
        heads(d, n, count) = (
            zeros(BFloat16, d, n), zeros(BFloat16, d, n), zeros(BFloat16, nt.attention_block(d, 16), 4), zeros(BFloat16, d, n),
            zeros(BFloat16, d), 40, nt.Constant((d, 16, 16, count)),
        )
        @test IRON.tile_call(nt.attention_heads!, heads(64, 40, 4)).grid == (4, 3)
        T = Tuple{A(2), A(2), C(32, 16)}
        @test grid_of(TileKernels.two_axes!, T, [(128, 64), (128, 64)]) == (4, 4)
        # With fewer tiles than a column has cores, the other cores compute in the padding.
        @test grid_of(TileKernels.two_axes!, T, [(64, 40), (64, 40)]) == (4, 3)
        message = kernel_error(() -> grid_of(TileKernels.two_axes!, T, [(160, 64), (160, 64)]))
        @test occursin("give the grid (5, 4), and the first axis of a grid of two axes has 4 points", message)
        # A grid that is given is taken as it is.
        @test IRON.tile_call(nt.attention!, heads(64, 40, 2); grid = (2,)).grid == (2,)
        # The kernels of the library in parts, and a convolution.
        y, x = zeros(BFloat16, 32, 8), zeros(BFloat16, 64, 8)
        parts = (y, zeros(BFloat16, 16 * 17, 8), x, y, nt.plus_residual, 4)
        @test IRON.tile_call(nt.dense_parts!, (parts..., nt.Constant((16, 16, 16, 32)))).grid == (2,)
        @test IRON.tile_call(nt.dense_columns_parts!, (parts..., nt.Constant((16, 2, 16, 32)))).grid == (4,)
        kernel = IRON.ConvKernel{2, (28, 28, 1), (5, 5), 6, Nothing, BFloat16}()
        g = IRON.conv_geometry(kernel)
        conv = (zeros(BFloat16, g.output, 30), zeros(BFloat16, 16, g.blocks * (g.K + g.Q)), zeros(BFloat16, g.input, 30), nt.Constant(kernel))
        @test IRON.tile_call(nt.conv!, conv).grid == (15,)
    end

    @testset "kernels that are rejected" begin
        T2 = Tuple{A(2), A(2), typeof(nt.Constant((64, 16)))}
        message = kernel_error(() -> IRON.tile_kernel(TileKernels.squared_index!, T2))
        @test occursin("not a sum of constant multiples", message) && occursin("tile.jl:", message)
        message = kernel_error(() -> IRON.tile_kernel(TileKernels.data_index!, T2))
        @test occursin("tile.jl:", message)
        shared = IRON.tile_kernel(TileKernels.shared_store!, T2)
        @test occursin("does not depend on `nt.bid(1)`", kernel_error(() -> IRON.plan_launch(shared; sizes = [(64, 16), (64, 64)], grid = (4,))))

        # Tiles that a core has no memory for.
        big = IRON.tile_kernel(nt.layernorm!, Tuple{A(2), A(2), typeof(nt.Constant((512, 16)))})
        message = kernel_error(() -> IRON.TileDesign([IRON.core_plan(big, IRON.design_streams([big]))]))
        @test occursin("a core of this tile design needs", message) && occursin("Use smaller tiles", message)

        @test occursin("`@tile` calls a stage", kernel_error(() -> @tile nt.layernorm!(1, 2)))
        @test occursin(
            "captures values", kernel_error(
                () -> IRON.kernel_argtype(
                    let a = 2.0f0
                        x -> a * x
                    end
                )
            )
        )
        @test occursin("is an `NPUArray`", kernel_error(() -> IRON.kernel_argtype(1.5)))
    end

    @testset "what cuTile.jl has and the NPU does not" begin
        T = Tuple{A(2), A(2), typeof(nt.Constant((64, 16)))}
        message(f) = kernel_error(() -> IRON.tile_kernel(f, T))
        @test occursin("`nt.load` and `nt.store` take `index`, `shape`, `tile` and `padding_mode`", message(TileKernels.hinted_load!))
        @test occursin("`padding_mode` is a member of `nt.PaddingMode`", message(TileKernels.padded_load!))
        @test occursin("`log` has no method for a tile of Float32", message(TileKernels.log_of_tile!))
        I2 = nt.TileArray{Int32, 2}
        nan = typeof(nt.Constant(nt.PaddingMode.Nan))
        problem = kernel_error(() -> IRON.tile_kernel(TileKernels.padded!, Tuple{I2, I2, I2, nan, typeof(nt.Constant((64, 16)))}))
        @test occursin("has the padding mode `Nan`, which is for arrays of floats", problem)
        @test occursin("there is no reduction of a tile of another type, or to a number", message(TileKernels.sum_of_all!))
        @test occursin("`muladd` of tiles takes matrices of `BFloat16`", message(TileKernels.muladd_of_floats!))
    end

    @testset "functions without `!` leave their arguments" begin
        plan(f, T) = (kernel = IRON.tile_kernel(f, T); IRON.core_plan(kernel, IRON.design_streams([kernel])))
        C = typeof(nt.Constant((32, 16, 64)))
        # A sum whose last argument is not used afterwards is computed in its
        # memory: in a loop that carries it too.
        carried = plan(TileKernels.carried!, Tuple{A(2), A(2), A(2), A(2), C})
        @test isempty(carried.kept) && count(T -> eltype(T) === Float32, carried.scratch) == 1
        heads = plan(nt.attention_heads!, Tuple{A(2), A(2), A(2), A(2), A(1), Int, typeof(nt.Constant((128, 16, 16, 4)))})
        @test isempty(heads.kept)
        # One that is used afterwards is copied, whatever the use is.
        kept = plan(TileKernels.kept_copies!, Tuple{A(2), A(2), A(2), A(2), A(2), A(2), A(2), C})
        @test length(kept.kept) == 4
        @test count(==(Tile{Float32, Tuple{32, 16}}), kept.scratch) == 7
        # A loop leaves the tile it starts with as it is: one that is used
        # after the loop is copied for it.
        started = plan(TileKernels.carried_and_kept!, Tuple{A(2), A(2), A(2), C})
        @test length(started.kept) == 1 && count(T -> eltype(T) === Float32, started.scratch) == 2

        # A broadcast that a loop carries is computed in the tile that is
        # carried, or copied there if it reads another part of that tile.
        S = Tuple{A(2), A(2), typeof(nt.Constant((32, 16)))}
        summed = plan(TileKernels.summed!, S)
        @test length(summed.aliases) == 1 && !last(only(values(summed.moved)))
        @test count(T -> eltype(T) === Float32, summed.scratch) == 1
        copied = plan(TileKernels.summed_with_column!, S)
        @test isempty(copied.aliases) && last(only(values(copied.moved)))
        @test count(T -> eltype(T) === Float32, copied.scratch) == 2
        # One whose sum of before is used after the new one is made is a
        # tile of its own, copied at the end of an iteration.
        used = plan(TileKernels.summed_and_used!, S)
        @test isempty(used.aliases) && last(only(values(used.moved)))
        # A loop that exchanges tiles carries the tiles and copies nothing.
        @test isempty(plan(TileKernels.exchanged!, Tuple{A(2), A(2), A(2), typeof(nt.Constant((32, 16)))}).moved)
        both = plan(TileKernels.exchanged_sum!, Tuple{A(2), A(2), A(2), C})
        @test isempty(both.moved) && isempty(both.kept)
        # The sum of `nt.dense_parts!` is such a broadcast.
        parts = plan(nt.dense_parts!, Tuple{A(2), A(2), A(2), A(2), typeof(nt.plus_residual), Int, typeof(nt.Constant((32, 16, 64, 64)))})
        @test isempty(parts.kept) && length(parts.aliases) == 1 && !any(last, values(parts.moved))
    end

    @testset "numbers of a broadcast, and what has no dot" begin
        plan(f, T) = (kernel = IRON.tile_kernel(f, T); IRON.core_plan(kernel, IRON.design_streams([kernel])))
        C = typeof(nt.Constant((64, 16)))
        # A number takes the element type of the tile it is with, so no
        # tile of a wider type is made.
        made(p) = Type[IRON.RegionIR.type(p.kernel.ir, IRON.RegionIR.result(p.kernel.ir, op)) for op in keys(p.tiles)]
        @test made(plan(TileKernels.ruled_numbers!, Tuple{A(2), A(2), C})) == [Tile{BFloat16, Tuple{64, 16}}]
        I2 = nt.TileArray{Int32, 2}
        @test made(plan(TileKernels.ruled_integers!, Tuple{I2, I2, C})) == [Tile{Int32, Tuple{64, 16}}]
        modes = [a.padding for a in IRON.tile_kernel(TileKernels.padded!, Tuple{A(2), A(2), A(2), typeof(nt.Constant(nt.PaddingMode.NegInf)), C}).accesses]
        @test modes == [:NegInf, :Undetermined, :NegInf, :Undetermined]
        @test IRON.tile_kernel(nt.layernorm!, Tuple{A(2), A(2), C}).accesses[1].padding === :Zero
    end

    @testset "tiles that move as their bits, and numbers" begin
        D(Y, f) = Tuple{Y, A(2), A(2), typeof(nt.normalized), f, typeof(nt.Constant((16, 16, 128)))}
        rounded = IRON.tile_kernel(nt.dense!, D(A(2), nt.Biased{typeof(identity)}))
        sums = IRON.tile_kernel(nt.dense!, D(nt.TileArray{Float32, 2}, nt.BiasedSums{typeof(identity)}))
        @test last(sums.accesses).eltype === Float32
        @test IRON.design_streams([sums]).eltypes[IRON.OUT_STREAM] === Float32
        # The stream of results has the narrowest type that is stored, in
        # objects that hold the largest tile.
        streams = IRON.design_streams([rounded, sums])
        @test streams.eltypes[IRON.OUT_STREAM] === BFloat16 && streams.chunks[IRON.OUT_STREAM] == 16 * 16 * 2
        core = IRON.core_plan(sums, streams)
        @test all(s -> !s.bound && s.chunks == 1, values(core.stores))
        # Tiles of two element types are loaded on one stream, which has the
        # narrower: the others arrive as their bits, in whole vectors.
        mixed = IRON.tile_kernel(TileKernels.mixed_types!, Tuple{A(2), A(2), nt.TileArray{Float32, 2}, typeof(nt.Constant((64, 16)))})
        streams = IRON.design_streams([mixed])
        @test streams.eltypes[IRON.OWN_STREAM] === BFloat16 && streams.chunks[IRON.OWN_STREAM] == 64 * 16 * 2
        @test all(load -> load.hold > 0 && load.chunks == 1, values(IRON.core_plan(mixed, streams).loads))
        # A number of a launch is a field of the header of its stage.
        scaled = IRON.tile_kernel(TileKernels.scaled!, Tuple{A(2), A(2), Float32, typeof(nt.Constant((64, 16)))})
        @test scaled.floats == [3] && length(IRON.core_plan(scaled, IRON.design_streams([scaled])).fields) == 1
    end

    @testset "tile sizes" begin
        y, x = zeros(BFloat16, 128, 64), zeros(BFloat16, 128, 64)
        @test nt.dense_rows(zeros(BFloat16, 512, 128)) == 64 && nt.dense_rows(zeros(BFloat16, 64, 16)) == 64 &&
            nt.dense_rows(zeros(BFloat16, 128, 512)) == 16
        # A dense layer is dealt by its columns or by the rows of its weights,
        # whichever of the two kernels is asked for.
        wb, relu_biased = zeros(BFloat16, 64 * 129, 8), nt.Biased(TileKernels.relu)
        dense_args(N) = (zeros(BFloat16, 512, N), wb, zeros(BFloat16, 128, N), identity, relu_biased)
        for N in (1024, 16, 1)
            calls = [IRON.tile_call(asked, dense_args(N)) for asked in (nt.dense!, nt.dense_columns!)]
            @test calls[1].f === calls[2].f && calls[1].args[end] === calls[2].args[end] && calls[1].grid == calls[2].grid
            N == 1024 && @test calls[1].f === nt.dense_columns!
        end
        # With its tile sizes or a grid given, it is the kernel that is asked for.
        given = IRON.tile_call(nt.dense!, (dense_args(1024)..., nt.Constant((64, 16, 128))); grid = (8, 64))
        @test given.f === nt.dense! && given.grid == (8, 64)
        @test IRON.tile_call(nt.dense!, (dense_args(1024)..., nt.Constant((64, 16, 128)))).f === nt.dense!
        @test IRON.is_kernel_call(nt.layernorm!, (y, x)) && !IRON.is_kernel_call(TileKernels.scaled!, (y, x))
        W, b = BFloat16.(reshape(1:(48 * 16), 48, 16) .% 7), BFloat16.(1:48)
        packed = nt.pack_dense(W, b; rows = 32)
        @test size(packed) == (32 * 17, 2)
        @test reshape(packed[1:(32 * 16), 1], 32, 16) == W[1:32, :] && packed[(32 * 16 + 1):end, 1] == b[1:32]
        @test reshape(packed[1:(32 * 16), 2], 32, 16)[1:16, :] == W[33:48, :] && all(iszero, packed[(32 * 16 + 17):end, 2])
        # In parts: the first parts of all tiles of rows, then the second.
        W, b = BFloat16.(reshape(1:(32 * 64), 32, 64) .% 7), BFloat16.(1:32)
        parts = nt.pack_dense(W, b; parts = 4, rows = 16)
        @test size(parts) == (16 * 17, 8)
        @test reshape(parts[1:(16 * 16), 4], 16, 16) == W[17:32, 17:32] && all(iszero, parts[(16 * 16 + 1):end, 4])
        @test parts[(16 * 16 + 1):end, 2] == b[17:32]
        y, x = zeros(BFloat16, 32, 8), zeros(BFloat16, 64, 8)
        @test nt.search(nt.dense_parts!, y, parts, x, y, nt.plus_residual, 4).fields == (tm = 16, tn = :, Kp = 16, M = 32)
        @test occursin("in 2 parts", kernel_error(() -> nt.search(nt.dense_parts!, y, parts, x, y, nt.plus_residual, 2)))
    end

    @testset "the choice of tile sizes" begin
        y, x = zeros(BFloat16, 64, 1000), zeros(BFloat16, 64, 1000)
        @test IRON.search_candidates(nt.Search(; tm = (64, 32), tn = :, K = 5))[[1, 2, 10]] == [(32, 1, 5), (32, 2, 5), (64, 1, 5)]
        space = nt.Search(; M = 64, tn = :)
        call = IRON.tile_call(TileKernels.scaled!, (y, x, space))
        M, tn = call.args[end][]
        @test call.f === TileKernels.scaled! && M == 64 && call.grid == (cld(1000, tn),)
        @test IRON.is_kernel_call(TileKernels.scaled!, (y, x, space))
        candidates = nt.candidates(TileKernels.scaled!, y, x, space)
        @test length(candidates) == 9 && issorted(c.time for c in candidates)
        chosen = only(c for c in candidates if c.chosen)
        @test chosen.tiles == (M, tn) && chosen.grid == call.grid && chosen.problem === nothing
        # The estimates are of the fastest within the model's error; tiles that
        # do not fit a core rule out the larger ones, unseen.
        @test chosen.time <= first(candidates).time * (1 + IRON.SEARCH_TIE)
        @test occursin("needs", only(c for c in candidates if c.tiles == (64, 128)).problem)
        @test occursin("larger than", only(c for c in candidates if c.tiles == (64, 256)).problem)
        message = kernel_error(() -> IRON.tile_call(TileKernels.scaled!, (y, x, nt.Search(; M = 64, tn = (128, 256)))))
        @test occursin("none of the tile sizes", message) && occursin("needs", message)
        @test occursin("`nt.Search`", kernel_error(() -> nt.candidates(TileKernels.scaled!, y, x)))
        # Of launches as fast as each other, the smallest: in memory, then in grid points.
        estimate(tasks, memory, points) = IRON.LaunchEstimate(tasks, 0, 0, 0.0, ntuple(_ -> 0.0, 6), memory, points)
        @test IRON.fastest([estimate(0, 300, 1), estimate(1, 200, 9), estimate(1, 200, 8), estimate(100000, 1, 1)]) == 3

        # The integers that the trips of a loop depend on are part of the
        # choice, as powers of two; the others are not.
        d = 64
        cache = zeros(BFloat16, nt.attention_block(d, 16), 16)
        attention(last) = (zeros(BFloat16, d, 8), zeros(BFloat16, d, 8), cache, zeros(BFloat16, d, 8), zeros(BFloat16, d), last)
        tiles = nt.Search(; d = d, tn = :, kb = 16, heads = 4)
        kernel = IRON.probed_kernel(nt.attention!, (attention(20)..., tiles), 7)
        @test IRON.trip_arguments(kernel) == [6]
        made = length(IRON.SEARCH_CHOICES)
        for last in (17, 20, 32)
            IRON.tile_call(nt.attention!, (attention(last)..., tiles))
        end
        @test length(IRON.SEARCH_CHOICES) == made + 1
        IRON.tile_call(nt.attention!, (attention(33)..., tiles))
        @test length(IRON.SEARCH_CHOICES) == made + 2
        shifted = (y, x, 3, nt.Search(; M = 64, tn = (8, 16)))
        @test isempty(IRON.trip_arguments(IRON.probed_kernel(TileKernels.shifted_scale!, shifted, 4)))

        # What is kept on disk of a choice.
        kernels = (nt.dense_columns!, nt.dense!)
        choice = IRON.SearchChoice(nt.dense!, (64, 16, 128), (8, 1), 1.5e-4)
        kept = IRON.unpack_choice(IRON.pack_choice(choice, kernels), kernels)
        @test all(name -> getfield(kept, name) === getfield(choice, name), fieldnames(IRON.SearchChoice))
    end

    @testset "chosen tile sizes that do not fit a core" begin
        # Arrays of the host in the place of the NPU's: nothing is launched.
        array(dims...) = NPUArray{BFloat16, length(dims)}(nothing, zeros(BFloat16, dims))
        y, x = array(64, 1000), array(64, 1000)
        # A constant that is new in every run, so that the disk has no choice.
        salt = nt.Constant(rand(Int64))
        space = nt.Search(; M = 64, tn = (2, 4, 8, 16))
        call() = IRON.tile_call(TileKernels.salted_scale!, (y, x, salt, space))
        tiles(call) = call.args[end][]
        of(kernel) = last(kernel.argtypes.parameters).parameters[2]
        first_choice = tiles(call())
        built = Any[]
        # A build where the kernels with the tiles `large` do not fit.
        building(large, error) = kernels -> begin
            push!(built, map(of, kernels))
            any(k -> of(k) in large, kernels) && throw(error)
            return :design
        end
        overflow = IRON.ProgramOverflow("main_core_0_2", 1856)
        kept() = length(IRON.UNKEPT_CHOICES)
        waiting = kept()
        try
            design, calls = IRON.fitting_design([call()]; building = building([first_choice], overflow))
            second_choice = tiles(only(calls))
            @test design === :design && second_choice != first_choice
            @test built == [[first_choice], [second_choice]]
            @test only(calls).grid == (cld(1000, second_choice[2]),)
            # It is the choice from now on, on disk too, and what failed is not tried again.
            @test tiles(call()) == second_choice && kept() == waiting - 1
            IRON.fitting_design([call()]; building = building([first_choice], overflow))
            @test built[3:end] == [[second_choice]]
            candidates = nt.candidates(TileKernels.salted_scale!, y, x, salt, space)
            @test occursin("program memory", only(c for c in candidates if c.tiles == first_choice).problem)
            @test only(c for c in candidates if c.chosen).tiles == second_choice
            key = call().search.key
            delete!(IRON.SEARCH_CHOICES, key)
            @test tiles(call()) == second_choice

            # Stages that fit a core alone and not together: another choice for
            # this program, and none for the launches of its kernels.
            other = nt.Search(; M = 64, tn = (1, 2, 4))
            stages() = [call(), IRON.tile_call(TileKernels.scaled!, (x, y, other))]
            alone = map(tiles, stages())
            together(kernels) = length(kernels) == 2 && Set(map(of, kernels)) == Set(alone) ? throw(overflow) : :design
            _, calls = IRON.fitting_design(stages(); building = together)
            @test map(tiles, calls) != alone && map(tiles, stages()) == alone
            @test map(tiles, IRON.stored_program(stages())) == map(tiles, calls)

            # None fits: the error names the kernel and all that was tried.
            short = IRON.StackShortfall(4000, 100)
            message = kernel_error(() -> IRON.fitting_design([call()]; building = building([(64, n) for n in (2, 4, 8, 16)], short)))
            @test occursin("salted_scale!", message) && occursin("4000 bytes of stack", message)
            @test all(n -> occursin("(64, $n)", message), setdiff((2, 4, 8, 16), first_choice[2]))
            # Tiles that are given have no search to go on with.
            @test IRON.tile_call(TileKernels.scaled!, (y, x, nt.Constant((64, 4)))).search === nothing
            @test IRON.tile_call(nt.layernorm!, (y, x)).search !== nothing
        finally
            # What the stub said is true of no kernel that another test builds.
            @lock IRON.TILE_KERNELS_LOCK foreach(empty!, (IRON.PROGRAM_OVERFLOWS, IRON.STACK_SHORTFALLS, IRON.KERNELS_FIT, IRON.BUILD_REFUSALS))
            @lock IRON.SEARCH_LOCK foreach(empty!, (IRON.SEARCH_CHOICES, IRON.PROGRAM_CHOICES))
        end
    end

    @testset "a kernel that is redefined" begin
        T = Tuple{A(2), A(2), typeof(nt.Constant((64, 16)))}
        streams = IRON.CoreStreams((BFloat16, Int32, BFloat16), (1024, 16, 1024))
        first_kernel = IRON.cached_tile_kernel(TileKernels.redefined!, T)
        @test IRON.cached_tile_kernel(TileKernels.redefined!, T) === first_kernel
        # A method of another function leaves the kernel what it is, and with
        # it its designs and launches.
        @eval TileKernels unrelated() = 1
        @test IRON.cached_tile_kernel(TileKernels.redefined!, T) === first_kernel
        # Its own code changed: a new kernel, which has designs of its own.
        @eval TileKernels function redefined!(y, x, tiles)
            j = nt.bid(1)
            nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), tiles)) .* 3.0f0))
            return nothing
        end
        second_kernel = IRON.cached_tile_kernel(TileKernels.redefined!, T)
        @test second_kernel.id != first_kernel.id
        @test IRON.kernel_identity(second_kernel) != IRON.kernel_identity(first_kernel)
        @test IRON.core_plan_key(second_kernel, streams) != IRON.core_plan_key(first_kernel, streams)
    end

    @testset "the arguments of a launch" begin
        # The language is `IRON.NPUTile`'s, and none of it is exported from IRON.
        @test nt.Tile === Tile
        @test isempty(intersect(names(IRON), (:Constant, :TileArray, :bid, :num_blocks, :num_tiles, :load, :store, :eachtile, :subtile)))
        y, x = zeros(BFloat16, 128, 64), zeros(BFloat16, 128, 64)
        # A library kernel gets its tile sizes if the call has none.
        chosen = IRON.tile_call(nt.layernorm!, (y, x)).args
        @test chosen[1] === y && chosen[2] === x && chosen[3] isa nt.Constant && chosen[3][][1] == 128
        given = IRON.tile_call(nt.layernorm!, (y, x, nt.Constant((128, 4))))
        @test given.args == (y, x, nt.Constant((128, 4))) && given.grid == (16,)
        # A kernel of the user's is called with all of its arguments, on the
        # grid that is given or on the one that follows from its stores.
        call = IRON.tile_call(TileKernels.below_largest!, (y, x, nt.Constant((128, 16))); grid = (2,))
        @test call.args == (y, x, nt.Constant((128, 16))) && call.grid == (2,)
        @test IRON.tile_call(TileKernels.below_largest!, (y, x, nt.Constant((128, 16)))).grid == (4,)
        @test IRON.is_kernel_call(TileKernels.below_largest!, (y, x, nt.Constant((128, 16))))
        @test !IRON.is_kernel_call(TileKernels.below_largest_program!, (y, x))
        # `zeros`, `ones` and `fill` make tiles in a kernel, and arrays on the host.
        made = IRON.tile_kernel(TileKernels.plus_one!, Tuple{A(2), A(2), typeof(nt.Constant((64, 16)))})
        @test [(a.kind, a.shape) for a in made.accesses] == [(:load, [64, 16]), (:store, [64, 16])]
        @test zeros(Float32, 2, 2) isa Matrix{Float32} && fill(2.0f0, 2) isa Vector{Float32}
        # Tile sizes are an argument of the kernel, not an option of the launch.
        @test_throws "takes the options `grid = ...`, `design = ...`" @macroexpand @npu tiles = (128, 16) TileKernels.below_largest!(y, x)
    end
end

include("npu_present.jl")

if npu_present()
    @testset "the copies in the report of a kernel" begin
        y = NPUArray{BFloat16}(undef, 32, 64)
        y4, w, x = NPUArray{BFloat16}(undef, 64, 64), NPUArray{BFloat16}(undef, 32, 64), NPUArray{BFloat16}(undef, 64, 64)
        report = sprint(io -> nt.report(io, TileKernels.kept_copies!, y, y, y, y4, w, x, y, nt.Constant((32, 16, 64)); grid = (4,)))
        @test count("is a copy, of 2048 bytes", report) == 4 && occursin("is used afterwards at", report)
        x = NPUArray{BFloat16}(undef, 64, 64)
        report = sprint(io -> nt.report(io, TileKernels.summed_with_column!, y, x, nt.Constant((32, 16)); grid = (4,)))
        @test occursin("is copied, 2048 bytes, to the tile that is kept of it", report)
        y3 = NPUArray{BFloat16}(undef, 96, 64)
        report = sprint(io -> nt.report(io, TileKernels.summed_and_used!, y3, NPUArray{BFloat16}(undef, 96, 64), nt.Constant((32, 16)); grid = (4,)))
        @test occursin("carries, at the end of every iteration: what it is computed from is used after it is made", report)
        # The report names the line of the broadcast and the line that reads its operand after it.
        made = findfirst(contains("next = acc .+ Float32.(nt.load"), readlines(@__FILE__))
        @test occursin("made at $(@__FILE__):$made is copied", report) && !occursin("unknown line", report)
        @test occursin("is used after it is made, at $(@__FILE__):$(made + 1)", report)
    end

    @testset "tile kernels on the NPU" begin
        quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)
        rng = Xoshiro(7)
        # Small integers. The `Float32` adder of a core aligns the operand with
        # the smaller exponent to the last place of the other without guard
        # bits, so a sum is exact only where that drops no bits. Sums of
        # products of these are integers below 2^24, of which it drops none:
        # the results of such kernels are compared with the host's by `==`.
        ints(dims...) = BFloat16.(rand(rng, -4:4, dims...))
        # Whether `got`, results that a core rounded to `BFloat16` from sums of
        # numbers that are not small integers, are the host's `want`: the adder
        # and the host round such sums in different places, so each is the
        # host's or a `BFloat16` next to it, or within `atol` of it where a sum
        # cancels.
        close_to(got, want; atol) = all(isapprox.(Float32.(got), Float32.(want); rtol = 2.0f0^-7, atol))
        relu = TileKernels.relu

        @testset "a kernel of the user's" begin
            for (M, K, N) in [(64, 128, 256), (100, 128, 40), (32, 128, 16)]
                W, X, B = ints(M, K), ints(K, N), ints(M)
                y, w, x, b = NPUArray{BFloat16}(undef, M, N), NPUArray(W), NPUArray(X), NPUArray(B)
                # The grid follows from the store: the tiles of the columns of `y`.
                quiet(() -> @npu TileKernels.dense_columns!(y, w, x, b, TileKernels.relu_bias, nt.Constant((32, 16, K))))
                @test Array(y) == BFloat16.(relu.(Float32.(W) * Float32.(X) .+ Float32.(B)))
            end
            # An integer argument moves the tiles that are loaded.
            X = ints(64, 128)
            y, x = NPUArray{BFloat16}(undef, 64, 64), NPUArray(X)
            for shift in (0, 40, 64)
                quiet(() -> @npu TileKernels.doubled!(y, x, shift, nt.Constant((64, 16))))
                @test Array(y) == BFloat16.(2 .* Float32.(X[:, (1:64) .+ shift]))
            end
            report = sprint(io -> nt.report(io, TileKernels.doubled!, y, x, 40, nt.Constant((64, 16))))
            @test occursin("on the grid (4,)", report)
            @test occursin(r"\n  the load at \S+ gives 6, .* is ignored for the grid: the stores give axis 1 4 points, and the load reads a part of its array\n", report)
            # Tiles of ones and of a number.
            quiet(() -> @npu grid = (4,) TileKernels.plus_one!(y, x, nt.Constant((64, 16))))
            @test Array(y) == BFloat16.(2 .* (Float32.(X[:, 1:64]) .+ 1))
            # A grid that is given may be a part of the one that follows from the stores.
            half = NPUArray(zeros(BFloat16, 64, 128))
            @test IRON.tile_call(TileKernels.four_tiles!, (half, x, nt.Constant((64, 4)))).grid == (8,)
            quiet(() -> @npu grid = (4,) TileKernels.four_tiles!(half, x, nt.Constant((64, 4))))
            @test Array(half)[:, 1:64] == X[:, 1:64] && all(iszero, Array(half)[:, 65:end])
            # Four tiles to a grid point, and columns that are not whole grid points.
            X = ints(64, 72)
            y, x = NPUArray{BFloat16}(undef, 64, 72), NPUArray(X)
            @test IRON.tile_call(TileKernels.four_tiles!, (y, x, nt.Constant((64, 4)))).grid == (5,)
            quiet(() -> @npu TileKernels.four_tiles!(y, x, nt.Constant((64, 4))))
            @test Array(y) == X
            # Two axes, with tiles for two of the four cores of a column.
            X = ints(64, 40)
            y, x = NPUArray{BFloat16}(undef, 64, 40), NPUArray(X)
            quiet(() -> @npu TileKernels.two_axes!(y, x, nt.Constant((32, 16))))
            @test Array(y) == X
            X = ints(64, 72)
            y, x = NPUArray{BFloat16}(undef, 64, 72), NPUArray(X)
            # A grid that follows from the loads: the tiles of columns in reverse order.
            quiet(() -> @npu TileKernels.reversed!(y, x, nt.Constant((64, 8))))
            @test Array(y) == reduce(hcat, [X[:, (8 * (10 - b) - 7):(8 * (10 - b))] for b in 1:9])
            report = sprint(io -> IRON.@device_code_tiles io = io TileKernels.reversed!(y, x, nt.Constant((64, 8))))
            @test occursin("tile kernel `reversed!` on the grid (9,)", report)
        end

        @testset "functions without `!` leave their arguments" begin
            W, X, R = ints(32, 64), ints(64, 64), ints(32, 64)
            ys = [NPUArray{BFloat16}(undef, 32, 64) for _ in 1:3]
            y4, w, x, r = NPUArray{BFloat16}(undef, 64, 64), NPUArray(W), NPUArray(X), NPUArray(R)
            quiet(() -> @npu grid = (4,) TileKernels.kept_copies!(ys..., y4, w, x, r, nt.Constant((32, 16, 64))))
            product = Float32.(W) * Float32.(X)
            @test all(y -> Array(y) == BFloat16.(product), ys)
            @test Array(y4) == BFloat16.(repeat(product .+ Float32.(R), 2, 1))
            # A sum of three products that a loop carries, stored twice.
            W, X = ints(32, 192), ints(192, 64)
            y, z, w, x = ys[1], ys[2], NPUArray(W), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.carried!(y, z, w, x, nt.Constant((32, 16, 64))))
            @test Array(y) == Array(z) == BFloat16.(Float32.(W) * Float32.(X))
            # Sums of the tiles of rows that a loop carries as broadcasts.
            X = ints(96, 64)
            x, F = NPUArray(X), Float32.(X)
            quiet(() -> @npu grid = (4,) TileKernels.summed!(y, x, nt.Constant((32, 16))))
            @test Array(y) == BFloat16.(F[1:32, :] .+ F[33:64, :] .+ F[65:96, :])
            quiet(() -> @npu grid = (4,) TileKernels.summed_with_column!(y, x, nt.Constant((32, 16))))
            want = zeros(Float32, 32, 64)
            for i in 1:3, j in 1:4
                columns = (16j - 15):(16j)
                want[:, columns] .= want[:, columns] .+ F[(32i - 31):(32i), columns] .+ want[:, first(columns)]
            end
            @test Array(y) == BFloat16.(want)
            # The sum of before, stored after the new one is made.
            y3 = NPUArray{BFloat16}(undef, 96, 64)
            quiet(() -> @npu grid = (4,) TileKernels.summed_and_used!(y3, x, nt.Constant((32, 16))))
            @test Array(y3) == BFloat16.(vcat(zeros(Float32, 32, 64), F[1:32, :], F[1:32, :] .+ F[33:64, :]))
            z = NPUArray{BFloat16}(undef, 32, 64)
            # Two tiles that the three iterations of a loop exchange.
            quiet(() -> @npu grid = (4,) TileKernels.exchanged!(y, z, x, nt.Constant((32, 16))))
            @test all(iszero, Array(y)) && Array(z) == X[1:32, :]
            # A tile that a loop starts with, used after the loop.
            W, X = ints(32, 192), ints(192, 64)
            w, x = NPUArray(W), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.exchanged_sum!(y, w, x, nt.Constant((32, 16, 64))))
            a, b = zeros(Float32, 32, 64), zeros(Float32, 32, 64)
            for p in 1:3
                a, b = b, a .+ Float32.(W[:, (64p - 63):(64p)]) * Float32.(X[(64p - 63):(64p), :])
            end
            @test Array(y) == BFloat16.(a .+ b)
            quiet(() -> @npu grid = (4,) TileKernels.carried_and_kept!(y, w, x, nt.Constant((32, 16, 64))))
            @test Array(y) == BFloat16.(Float32.(W) * Float32.(X))
        end

        @testset "tiles of two element types, and numbers" begin
            X, Z = ints(64, 64), Float32.(rand(rng, -4:4, 64, 64))
            y, x, z = NPUArray{BFloat16}(undef, 64, 64), NPUArray(X), NPUArray(Z)
            quiet(() -> @npu grid = (4,) TileKernels.mixed_types!(y, x, z, nt.Constant((64, 16))))
            @test Array(y) == BFloat16.(Float32.(X) .+ Z)
            # A `Float32` argument is sent with every launch.
            for s in (0.5f0, -3.0f0)
                quiet(() -> @npu grid = (4,) TileKernels.scaled!(y, x, s, nt.Constant((64, 16))))
                @test Array(y) == BFloat16.(Float32.(X) .* s)
            end
        end

        @testset "dense layers" begin
            for (M, K, N) in [(512, 128, 1024), (512, 128, 16), (100, 128, 200), (64, 64, 3)]
                W, X, B = ints(M, K), ints(K, N), ints(M)
                y, wb, x = NPUArray{BFloat16}(undef, M, N), NPUArray(nt.pack_dense(W, B)), NPUArray(X)
                expected = BFloat16.(relu.(Float32.(W) * Float32.(X) .+ Float32.(B)))
                # By default, the kernel with more grid points for these sizes.
                quiet(() -> @npu nt.dense!(y, wb, x, identity, nt.Biased(relu)))
                @test Array(y) == expected
                tiles = (nt.dense_rows(W), 16, K)
                for (kernel, grid) in (nt.dense_columns! => (cld(N, 16),), nt.dense! => (size(wb, 2),))
                    fill!(y, 0)
                    quiet(() -> @npu grid = grid kernel(y, wb, x, identity, nt.Biased(relu), nt.Constant(tiles)))
                    @test Array(y) == expected
                end
            end
        end

        @testset "layernorm" begin
            for (M, N) in [(128, 1024), (128, 5), (512, 100)]
                X = BFloat16.(randn(rng, Float32, M, N) .* 3 .+ 1)
                y, x = NPUArray{BFloat16}(undef, M, N), NPUArray(X)
                quiet(() -> @npu nt.layernorm!(y, x))
                @test isapprox(Float32.(Array(y)), layernorm(Float32.(X)); rtol = 1.0e-2, atol = 2.0e-2)
            end
        end

        @testset "attention" begin
            d, heads, kb, context = 128, 4, 16, 128
            dh = d ÷ heads
            for (N, last) in [(16, 5), (64, 128), (1, 100)]
                Q, X, BO = BFloat16.(randn(rng, Float32, d, N)), BFloat16.(randn(rng, Float32, d, N)), BFloat16.(randn(rng, Float32, d))
                Ks, Vs = BFloat16.(randn(rng, Float32, d, last)), BFloat16.(randn(rng, Float32, d, last))
                cache = nt.attention_cache(d, context; kb, heads)
                foreach(p -> nt.remember!(cache, p, Ks[:, p], Vs[:, p]; kb, heads), 1:last)
                y, q, kv, x, bo = NPUArray{BFloat16}(undef, d, N), NPUArray(Q), NPUArray(cache), NPUArray(X), NPUArray(BO)
                # With the grid given, the kernel is the one that is named.
                @test IRON.tile_call(nt.attention!, (y, q, kv, x, bo, last, nt.Constant((d, 16, kb, heads)))).f === nt.attention_heads!
                quiet(() -> @npu grid = (cld(N, 16),) nt.attention!(y, q, kv, x, bo, last, nt.Constant((d, 16, kb, heads))))
                expected = Float32.(X) .+ Float32.(BO)
                for h in 1:heads
                    rows = ((h - 1) * dh + 1):(h * dh)
                    scores = Float32.(Ks[rows, :])' * Float32.(Q[rows, :]) ./ sqrt(Float32(dh))
                    weights = exp.(scores .- maximum(scores; dims = 1))
                    expected[rows, :] .+= Float32.(Vs[rows, :]) * (weights ./ sum(weights; dims = 1))
                end
                @test isapprox(Float32.(Array(y)), expected; rtol = 1.0e-2, atol = 3.0e-2)
                # A grid point a head: the cores of a column have a head each.
                for tn in (16, 1)
                    fill!(y, 0)
                    quiet(() -> @npu nt.attention_heads!(y, q, kv, x, bo, last, nt.Constant((d, tn, kb, heads))))
                    @test isapprox(Float32.(Array(y)), expected; rtol = 1.0e-2, atol = 3.0e-2)
                end
            end
        end

        @testset "convolution" begin
            kernel = IRON.ConvKernel{1, (28, 28, 1), (5, 5), 6, Nothing, BFloat16}()
            g = IRON.conv_geometry(kernel)
            for N in (20, 3)
                X = BFloat16.(rand(rng, -2:2, 28, 28, 1, N))
                Wk = BFloat16.(rand(rng, -2:2, 5, 5, 1, 6))
                columns = IRON.pack_conv_weights!(zeros(BFloat16, 16, IRON.weight_columns(kernel)), Wk, (), kernel)
                y, w, x = NPUArray{BFloat16}(undef, g.output, N), NPUArray(columns), NPUArray(reshape(X, :, N))
                quiet(() -> @npu nt.conv!(y, w, x, nt.Constant(kernel)))
                @test reshape(Array(y), 24, 24, 6, N) == BFloat16.(NNlib.conv(Float32.(X), Float32.(Wk)))
            end
        end

        @testset "a program of two stages" begin
            M, K, N = 64, 128, 48
            W, X, B = ints(M, K), BFloat16.(randn(rng, Float32, K, N)), ints(M)
            h, y = NPUArray{BFloat16}(undef, K, N), NPUArray{BFloat16}(undef, M, N)
            x, wb = NPUArray(X), NPUArray(nt.pack_dense(W, B))
            IRON.reset_run_counts!()
            quiet(() -> @npu TileKernels.two_layers!(h, y, x, wb))
            @test IRON.run_counts().runs == 1
            H = Array(h)
            @test isapprox(Float32.(H), layernorm(Float32.(X)); rtol = 1.0e-2, atol = 2.0e-2)
            # A sum of 128 products below 256, each addition within 1.5 units
            # in its last place of 1.5e-5.
            @test close_to(Array(y), BFloat16.(relu.(Float32.(W) * Float32.(H) .+ Float32.(B))); atol = 3.0f-3)
        end

        @testset "a layer in parts, with a residual" begin
            M, K = 64, 256
            W, B = ints(M, K), ints(M)
            wb = NPUArray(nt.pack_dense(W, B; parts = 4, rows = 32))
            # Two tiles of columns need more transfers than a shim tile has
            # descriptors for: they are started in the order of the kernel.
            for (N, tn) in [(32, 16), (1, 1)]
                X, R = ints(K, N), ints(M, N)
                y, x, r = NPUArray{BFloat16}(undef, M, N), NPUArray(X), NPUArray(R)
                quiet(() -> @npu nt.dense_parts!(y, wb, x, r, nt.plus_residual, 4, nt.Constant((32, tn, 64, M))))
                @test Array(y) == BFloat16.(Float32.(W) * Float32.(X) .+ Float32.(B) .+ Float32.(R))
            end
            # The same layer over the columns: a core computes every row of
            # four columns.
            N = 40
            X, R = ints(K, N), ints(M, N)
            y, x, r = NPUArray{BFloat16}(undef, M, N), NPUArray(X), NPUArray(R)
            quiet(() -> @npu nt.dense_columns_parts!(y, wb, x, r, nt.plus_residual, 4, nt.Constant((32, 4, 64, M))))
            @test Array(y) == BFloat16.(Float32.(W) * Float32.(X) .+ Float32.(B) .+ Float32.(R))
        end

        @testset "results in Float32, programs on one design" begin
            M, K, N = 40, 128, 16
            # Multiples of 1/64 below 8: aligning one to another drops no bits,
            # so the differences of `below_largest!` are exact.
            W, X, B = ints(M, K), BFloat16.(round.(randn(rng, Float32, K, N) .* 64) ./ 64), ints(M)
            h, y = NPUArray{BFloat16}(undef, K, N), NPUArray{Float32}(undef, 48, N)
            x, wb = NPUArray(X), NPUArray(nt.pack_dense(W, B; rows = 16))
            z = NPUArray{BFloat16}(undef, K, N)
            design = quiet(() -> nt.design(() -> TileKernels.logits!(h, y, x, wb), () -> TileKernels.below_largest_program!(z, x)))
            IRON.reset_run_counts!()
            @npu design = design TileKernels.logits!(h, y, x, wb)
            @npu design = design TileKernels.below_largest_program!(z, x)
            @test IRON.run_counts().runs == 2 && IRON.run_counts().switches <= 1
            normalized(a) = Float32.(BFloat16.(layernorm(a)))
            expected = Float32.(W) * normalized(normalized(Float32.(X))) .+ Float32.(B)
            @test isapprox(Array(y)[1:M, :], expected; rtol = 1.0e-2, atol = 5.0e-2)
            @test Array(z) == BFloat16.(Float32.(X) .- maximum(Float32.(X); dims = 1))
            # A design has the kernels it was made for.
            small = NPUArray(zeros(BFloat16, 64, N))
            message = kernel_error(() -> @npu design = design nt.layernorm!(small, small))
            @test occursin("was not made for the tile kernel `layernorm!`", message)
        end

        @testset "numbers of a broadcast, and what has no dot" begin
            X = ints(64, 64)
            y, z, x = NPUArray{BFloat16}(undef, 64, 64), NPUArray{BFloat16}(undef, 64, 64), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.ruled_numbers!(y, x, nt.Constant((64, 16))))
            F = Float32.(X)
            @test Array(y) == BFloat16.((F .* 2 .+ 1) .* 2)
            quiet(() -> @npu grid = (4,) TileKernels.undotted!(y, z, x, nt.Constant((64, 16))))
            @test Array(y) == BFloat16.(F .* 0.5f0)
            @test close_to(Array(z), 1 ./ sqrt.(F .* F .+ 1); atol = 0)
        end

        @testset "products of tiles" begin
            W, X = ints(32, 64), ints(64, 64)
            y, v, u = NPUArray{BFloat16}(undef, 32, 64), NPUArray{BFloat16}(undef, 32, 4), NPUArray{BFloat16}(undef, 32, 4)
            w, x = NPUArray(W), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.products!(y, v, u, w, x, nt.Constant((32, 16, 64))))
            product = Float32.(W) * Float32.(X)
            @test Array(y) == BFloat16.(product)
            columns = product[:, 1:16:64]
            @test Array(v) == BFloat16.(columns)
            @test Array(u) == BFloat16.(2 .* columns .+ Float32.(BFloat16.(columns)))
        end

        @testset "what a tile holds past the end of its array" begin
            X = ints(60, 40)
            y, z, x = NPUArray{BFloat16}(undef, 64, 48), NPUArray{BFloat16}(undef, 64, 48), NPUArray(X)
            inside = CartesianIndices((60, 40))
            for (mode, held) in [
                    nt.PaddingMode.PosInf => ==(Inf), nt.PaddingMode.NegInf => ==(-Inf), nt.PaddingMode.Nan => isnan,
                    nt.PaddingMode.NegZero => (v -> iszero(v) && signbit(v)), nt.PaddingMode.Zero => (v -> iszero(v) && !signbit(v)),
                    nt.PaddingMode.Undetermined => iszero,
                ]
                quiet(() -> @npu grid = (3,) TileKernels.padded!(y, z, x, nt.Constant(mode), nt.Constant((64, 16))))
                for got in (Array(y), Array(z))
                    @test got[inside] == X
                    @test all(held, got[i] for i in CartesianIndices(got) if !(i in inside))
                end
            end
            message = kernel_error(() -> quiet(() -> @npu grid = (3,) TileKernels.padded_two_ways!(y, x, nt.Constant((64, 16)))))
            @test occursin("have the padding modes `Nan` and `PosInf`", message)
        end

        @testset "reductions, and loads and stores with keywords" begin
            X = ints(64, 64)
            rows, columns, x = NPUArray{BFloat16}(undef, 64, 4), NPUArray{BFloat16}(undef, 64, 64), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.reduced!(rows, columns, x, nt.Constant((64, 16))))
            F = Float32.(X)
            combined(dims, part) = sum(part; dims) .+ 2 .* maximum(part; dims) .+ 4 .* minimum(part; dims)
            @test Array(rows) == BFloat16.(reduce(hcat, [combined(2, F[:, (16j - 15):(16j)]) for j in 1:4]))
            @test Array(columns) == BFloat16.(repeat(combined(1, F), 64, 1))
        end

        @testset "a kernel that is redefined" begin
            X = ints(64, 64)
            y, x = NPUArray{BFloat16}(undef, 64, 64), NPUArray(X)
            launch() = quiet(() -> @npu grid = (4,) TileKernels.rescaled!(y, x, nt.Constant((64, 16))))
            launch()
            @test Array(y) == BFloat16.(2 .* Float32.(X))
            @eval TileKernels function rescaled!(y, x, tiles)
                j = nt.bid(1)
                nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), tiles)) .* 3.0f0))
                return nothing
            end
            launch()
            @test Array(y) == BFloat16.(3 .* Float32.(X))
        end

        @testset "designs while another is built" begin
            # A build of a design, which takes long, is waited for by the tasks
            # that ask for that design only.
            y, x = NPUArray{BFloat16}(undef, 128, 64), NPUArray(zeros(BFloat16, 128, 64))
            kernels = IRON.TileKernel[IRON.analyzed(IRON.tile_call(nt.layernorm!, (y, x)))]
            design = IRON.compiled_tile_design(kernels)
            started, finish = Channel{Nothing}(1), Channel{Nothing}(1)
            building = Threads.@spawn IRON.once!(IRON.TILE_DESIGNS, :a_design_being_built; keep = Returns(false)) do
                put!(started, nothing)
                take!(finish)
            end
            take!(started)
            found = Threads.@spawn IRON.compiled_tile_design(kernels)
            @test timedwait(() -> istaskdone(found), 30) === :ok
            put!(finish, nothing)
            wait(building)
            @test fetch(found) === design
            @test !haskey(IRON.TILE_DESIGNS, :a_design_being_built)
            # `empty_plans!` lets go of the designs and of the launches made on them.
            @npu nt.layernorm!(y, x)
            IRON.empty_plans!()
            @test isempty(IRON.TILE_DESIGNS) && isempty(IRON.MADE_LAUNCHES)
            @npu nt.layernorm!(y, x)
            @test IRON.compiled_tile_design(kernels) !== design
        end

        @testset "a launch of too many arrays" begin
            ys = [NPUArray{BFloat16}(undef, 128, 16) for _ in 1:8]
            xs = [NPUArray(zeros(BFloat16, 128, 16)) for _ in 1:8]
            message = kernel_error(() -> @npu TileKernels.many_arrays!(ys, xs))
            @test occursin("this launch has 16 arrays", message) && occursin("15 host buffers", message)
        end

        @testset "what a kernel compiles to" begin
            y, x = NPUArray{BFloat16}(undef, 128, 64), NPUArray(zeros(BFloat16, 128, 64))
            report = sprint(io -> nt.report(io, nt.layernorm!, y, x; program = true))
            # The arrays have the names of the kernel's arguments.
            @test occursin("load  x ", report) && occursin("store y ", report) && occursin("depends on nt.bid(1)", report)
            @test occursin(r"program memory: \d+ of 16384 bytes", report)
            # The macros take the call as `@npu` does, with or without it, and print.
            @test sprint(io -> IRON.@device_code_tiles io = io program = true @npu nt.layernorm!(y, x)) == report
            plain = sprint(io -> IRON.@device_code_tiles io = io nt.layernorm!(y, x))
            @test plain == sprint(io -> nt.report(io, nt.layernorm!, y, x)) && !occursin("program memory", plain)
            given = sprint(io -> IRON.@device_code_tiles io = io @npu grid = (16,) nt.layernorm!(y, x, nt.Constant((128, 4))))
            @test occursin("on the grid (16,)", given) && occursin("tile 128x4", given)
            # A program: every stage of it.
            h, wb = NPUArray{BFloat16}(undef, 128, 64), NPUArray(nt.pack_dense(zeros(BFloat16, 64, 128), zeros(BFloat16, 64)))
            y2 = NPUArray{BFloat16}(undef, 64, 64)
            stages = sprint(io -> IRON.@device_code_tiles io = io @npu TileKernels.two_layers!(h, y2, x, wb))
            @test occursin("tile kernel `layernorm!`", stages) && occursin(r"tile kernel `dense(_columns)?!`", stages)
            @test stages == sprint(io -> nt.report(io, TileKernels.two_layers!, h, y2, x, wb))
            structured = sprint(io -> IRON.@device_code_structured io = io @npu nt.layernorm!(y, x))
            @test occursin("tile kernel `layernorm!`:", structured) && occursin("nputile.load", structured) && occursin("nputile.store", structured)
            @test structured == sprint(io -> IRON.@device_code_structured io = io nt.layernorm!(y, x))
            both = sprint(io -> IRON.@device_code_structured io = io TileKernels.two_layers!(h, y2, x, wb))
            @test occursin("tile kernel `layernorm!`:", both) && occursin(r"tile kernel `dense(_columns)?!`:", both)
            design = sprint(io -> IRON.@device_code_design io = io @npu nt.layernorm!(y, x))
            @test occursin("aie.device", design) && design == sprint(io -> IRON.@device_code_design io = io nt.layernorm!(y, x))
            @test occursin("aie.device", sprint(io -> IRON.@device_code_design io = io TileKernels.two_layers!(h, y2, x, wb)))
            sequence = sprint(io -> IRON.@device_code_sequence io = io @npu nt.layernorm!(y, x))
            @test occursin("aie.runtime_sequence", sequence) && !occursin("aie.device", sequence)
            @test occursin("aie.runtime_sequence", sprint(io -> IRON.@device_code_sequence io = io TileKernels.two_layers!(h, y2, x, wb)))
            # A launch takes the candidate that is marked as chosen, and computes with it.
            chosen = only(c for c in nt.candidates(nt.layernorm!, y, x) if c.chosen)
            @test occursin("tile $(join(chosen.tiles, 'x')) at", sprint(io -> nt.report(io, nt.layernorm!, y, x)))
            @npu nt.layernorm!(y, x)
            z = NPUArray{BFloat16}(undef, size(x)...)
            @npu nt.layernorm!(z, x, nt.Constant(chosen.tiles))
            @test Array(y) == Array(z)
        end
    end
end
