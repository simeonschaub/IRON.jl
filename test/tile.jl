# Tests of the language of tile kernels and of the analysis of their indices
# (`src/tile`), without the toolchain or an NPU.

import IRON.NPUTile as nt

# Kernels that run in plain Julia too, with the module below as `nt`: what they load and store is
# recorded there, and compared with the plan of a launch.
const RUN_BOTH_WAYS = quote
    # Two loops around a load, a branch in a loop, and tiles in three dimensions.
    function nested!(y, x, n::Int, tiles)
        for i in 1:n
            for k in 0:(nt.num_tiles(x, 3, tiles) - 1)
                t = nt.load(x, (i, 3 * nt.bid(1) - 2, k + 1), tiles)
                if n > 2
                    nt.store(y, (n + 1 - i, nt.bid(1), k + 1), t)
                end
            end
        end
        nt.store(y, (n + 1, nt.bid(1), 1), nt.load(x, (1, nt.bid(1), 1), tiles))
        return nothing
    end
    # A step below the shape in a load and above it in a store, and a loop by 8 from a number that
    # a launch knows.
    function windows!(y, x, n::Int, tiles)
        rows, columns = tiles
        for i in n:8:size(x, 1)
            n > 2 && nt.load(nt.eachtile(x, tiles; step = (1, columns)), (i, nt.bid(2)))
        end
        t = nt.load(x, (1, nt.bid(1)), tiles)
        nt.store(nt.eachtile(y, tiles; step = (rows, 2 * columns)), (nt.bid(1), nt.num_blocks(2) + 1 - nt.bid(2)), t)
        return nothing
    end
    # A loop by 4 whose counter is an `Int32`, as the number of tiles that ends it.
    function stepped!(y, x, tiles)
        for i in Int32(1):Int32(4):nt.num_tiles(x, 1, tiles)
            nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles))
        end
        return nothing
    end
    # Conversions in an index, and numbers of types of their own.
    function converted!(y, x, n::Int8, on::Bool, tiles)
        for i in Int8(1):Int8(4), k in UInt8(1):UInt8(2)
            j = Int(nt.bid(1) % Int32) + 4 * (k - 1)
            on && nt.load(x, (i, j), tiles)
            nt.store(y, (i + 4 * (n - 1), Int((j * 2) % Int8)), nt.load(x, (1, 1), tiles))
        end
        return nothing
    end
end

module Recorded
    module nt
        const POINT, GRID, MADE = Ref{Any}(), Ref{Any}(), Any[]
        struct Array
            arg::Int
            dims::Dims
        end
        Base.size(a::Array, d) = a.dims[d]
        bid(axis) = POINT[][axis]
        num_blocks(axis) = GRID[][axis]
        num_tiles(a, axis, shape) = cld(size(a, axis), shape[axis])
        eachtile(a, shape; step) = (a, shape, step)
        made(kind, (a, shape, step), index) = push!(MADE, (kind, a.arg, (Int.(index) .- 1) .* step, shape))
        load(view, index) = (made(:load, view, index); view[2])
        load(a, index, shape) = load((a, shape, shape), index)
        store(view, index, t) = made(:store, view, index)
        store(a::Array, index, t) = made(:store, (a, t, t), index)
    end
    eval(Main.RUN_BOTH_WAYS)
end

module TileKernels
    using IRON
    import IRON.NPUTile as nt

    eval(Main.RUN_BOTH_WAYS)

    function copy_columns!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles))
        return nothing
    end

    # The columns of `y` for a dense layer: the weights are the same for all of
    # them, a tile of rows after the other. Only the first column of `x` is used.
    const DENSE_LINE = @__LINE__() + 5
    function dense_columns!(y, W, x, b, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        xs = nt.load(x, (1, j), (K, tn))
        for i in 1:nt.num_tiles(W, 1, (tm, K))      # `DENSE_LINE`
            weights, bias = nt.load(W, (i, 1), (tm, K)), nt.load(b, i, (tm,))
            out = nt.Tile{eltype(y)}(undef, tm, tn)
            for column in 1:tn
                vstore!(vload(Vec{tm, eltype(y)}, weights, 1, 1) * vload(Vec{tm, eltype(y)}, xs, 1, column) + vload(Vec{tm, eltype(y)}, bias, 1), out, 1, column)
            end
            nt.store(y, (i, j), out)
        end
        return nothing
    end

    # Tiles that start at any column, `shift` further on.
    function shifted!(y, x, shift::Int, tiles)
        M, tn = tiles
        columns = nt.eachtile(x, tiles; step = (M, 1))
        nt.store(nt.eachtile(y, tiles), (1, nt.bid(1)), nt.load(columns, (1, tn * (nt.bid(1) - 1) + 1 + shift)))
        return nothing
    end

    # What a launch computes on the host: a loop over every fourth tile from one
    # that depends on an `Int32`, branches on integers, and the size of the grid.
    function launch_values!(y, x, n::Int32, tiles)
        first = n > 2 ? Int(n) : 1
        for i in first:4:nt.num_tiles(x, 1, tiles)
            nt.store(y, (i, nt.num_blocks(1) + 1 - nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles))
        end
        if n == 7
            nt.store(y, (1, nt.bid(1)), nt.load(x, (-(-1), nt.bid(1)), tiles))
        elseif last(size(x)) > 64
            for i in 1:0
                nt.store(y, (i, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles))
            end
        end
        return nothing
    end

    # Two axes of the grid, and keywords as in cuTile.jl.
    function blocks!(y, x, tiles)
        index = (nt.bid(1), nt.bid(2))
        t = nt.load(x; index, shape = tiles)
        nt.store(y; index, tile = t)
        views = nt.eachtile(y, tiles)
        nt.store(views; index, tile = nt.load(views; index))
        return nothing
    end

    # --- what is rejected ---

    squared_index!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1) * nt.bid(1)), tiles)); nothing)
    function data_index!(y, x, tiles)
        t = nt.load(x, (1, nt.bid(1)), tiles)
        nt.store(y, (1, Int(t[1, 1])), t)
        return nothing
    end
    function data_range!(y, x, tiles)
        for i in 1:Int(nt.load(x, (1, nt.bid(1)), tiles)[1, 1])
            nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles))
        end
        return nothing
    end
    const OTHER_LINE = @__LINE__() + 2
    function every_other!(y, x, tiles)
        for i in 1:2:nt.num_tiles(x, 1, tiles)
            nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles))
        end
        return nothing
    end
    function data_branch!(y, x, tiles)
        t = nt.load(x, (1, nt.bid(1)), tiles)
        t[1, 1] > 0 && nt.store(y, (1, nt.bid(1)), t)
        return nothing
    end
    function data_while!(y, x, tiles)
        i = Int32(1)
        while i < 100
            t = nt.load(x, (1, nt.bid(1)), tiles)
            nt.store(y, (1, nt.bid(1)), t)
            i += t[1, 1]
        end
        return nothing
    end
    function two_problems!(y, x, tiles)
        squared_index!(y, x, tiles)
        data_index!(y, x, tiles)
        return nothing
    end
    const DOWN_LINE = @__LINE__() + 3
    function counts_down!(y, x, tiles)
        for i in 4:-1:1
            nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles))
        end
        return nothing
    end
    # Stores of two grid points that share elements.
    const SUM_LINE = @__LINE__() + 1
    sum_store!(y, x, tiles) = (nt.store(y, (1, nt.bid(1) + nt.bid(2)), nt.load(x, (1, 1), tiles)); nothing)
    window_stores!(y, x, tiles) = (nt.store(nt.eachtile(y, tiles; step = (64, 1)), (1, nt.bid(1)), nt.load(x, (1, 1), tiles); overlap = true); nothing)
    # Of these two stores, one may store what the other does, and the other may not.
    function one_overlaps!(y, x, tiles)
        nt.store(y, (1, nt.bid(1)), nt.load(x, (1, 1), tiles); overlap = true)
        nt.store(y; index = (1, nt.bid(1) + 1), tile = nt.load(x, (1, 1), tiles))
        return nothing
    end
    first_column!(y, x, tiles) = (nt.store(y, (1, 1), nt.load(x, (1, nt.bid(1)), tiles)); nothing)
    window_store!(y, x, tiles) = (nt.store(nt.eachtile(y, tiles; step = (64, 1)), (1, nt.bid(1)), nt.load(x, (1, 1), tiles)); nothing)
    function loop_store!(y, x, tiles)
        for i in 1:4
            nt.store(y, (1, i + nt.bid(1)), nt.load(x, (1, 1), tiles))
        end
        return nothing
    end
    function two_stores!(y, x, n::Int, tiles)
        t = nt.load(x, (1, 1), tiles)
        for i in 1:n
            nt.store(y, (1, i + 4 * (nt.bid(1) - 1)), t)
        end
        nt.store(y, (1, 4 * nt.bid(1)), t)
        nt.store(y, (1, 2 * n + nt.bid(1)), t)
        return nothing
    end
    # Those of one grid point may, and tiles far apart do not.
    function interleaved!(y, x, tiles)
        for again in 1:3, i in 1:100
            nt.store(y, (1, nt.bid(1) + 1000 * (i - 1)), nt.load(x, (1, again), tiles))
        end
        return nothing
    end
    narrow_index!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, Int((nt.bid(1) * 100) % Int8)), tiles)); nothing)
    no_sign!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, Int((nt.bid(1) - 2) % UInt32) + 1), tiles)); nothing)
    checked_index!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, Int16(nt.bid(1))), tiles)); nothing)
    # An `Int32` that is an `Int` after the first iteration.
    function of_two_types!(y, x, tiles)
        k = nt.bid(1)
        for i in 1:size(x, 1)
            k = k + 1
        end
        nt.store(y, (1, k), nt.load(x, (1, nt.bid(1)), tiles))
        return nothing
    end
    past_end!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1) + 100), tiles)); nothing)
    const DIVISION_LINE = @__LINE__() + 2
    function divides!(y, x, n::Int, tiles)
        for i in 1:cld(size(x, 1), n)
            nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles))
        end
        return nothing
    end
    shared_store!(y, x, tiles) = (nt.store(y, (1, 1), nt.load(x, (1, nt.bid(1)), tiles)); nothing)
    before_first!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1) - 1), tiles)); nothing)
    second_axis!(y, x, tiles) = (nt.store(y, (1, nt.bid(2)), nt.load(x, (1, nt.bid(2)), tiles)); nothing)
    axis_of_data!(y, x, tiles) = (nt.store(y, (1, nt.bid(size(x, 1))), nt.load(x, (1, 1), tiles)); nothing)
    third_dimension!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (size(x, 3), 1), tiles)); nothing)
    one_index!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, nt.bid(1), tiles)); nothing)
    size_of_data!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), (size(x, 1), 16))); nothing)
    stores_nothing!(y, x, tiles) = (nt.load(x, (1, nt.bid(1)), tiles); nothing)
    returns!(y, x, tiles) = nt.bid(1)
    other_view!(y, x, tiles) = (nt.store(nt.eachtile(y, (32, 16)), (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles)); nothing)
    chosen_array!(y, x, n::Int, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(n > 1 ? x : y, (1, nt.bid(1)), tiles)); nothing)
    untyped!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), Base.inferencebarrier(nt.load(x, (1, nt.bid(1)), tiles))); nothing)
    untyped_call!(y, x, tiles) = (Base.inferencebarrier(nt.store)(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles)); nothing)
    function throws_first!(y, x, tiles)
        n = nt.bid(1) > 2 ? 1 : 2
        IRON.kernel_problem("tiles of 5 are not made")
        nt.store(y, (1, n), nt.load(x, (1, n), tiles))
        return nothing
    end
    const PROBLEM_LINE = @__LINE__() + 3
    function throws_sometimes!(y, x, tiles)
        copy_columns!(y, x, tiles)
        size(x, 1) > 64 && IRON.kernel_problem("more than 64 rows are not made")
        return nothing
    end
    const MISNAMED_LOAD_LINE = @__LINE__() + 1
    misnamed_load!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles; speed = 1)); nothing)
    misnamed_tiles!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(nt.eachtile(x, tiles; speed = 1), (1, nt.bid(1)))); nothing)
    # The hint of cuTile.jl for a GPU.
    hinted_load!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles; latency = 1)); nothing)
    hinted_store!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles); latency = 1); nothing)
    hinted_tiles!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(nt.eachtile(x, tiles; latency = 1), (1, nt.bid(1)))); nothing)
    const PRINTING_LINE = @__LINE__() + 2
    function printing!(y, x, tiles)
        println("grid point ", nt.bid(1))
        copy_columns!(y, x, tiles)
        return nothing
    end

    # --- structs ---

    struct Layer{A, B, S, F}
        W::A
        b::B
        scale::S
        f::F
        parts::Int32
        on::Bool
    end
    IRON.Adapt.@adapt_structure Layer
    struct Unadapted{A}
        W::A
    end
    struct AnyInteger
        n::Integer
    end

    function layer!(y, W, b, scale::Float32, f::F, parts::Int32, on::Bool, x, tiles) where {F}
        for i in 1:parts
            on && nt.load(b, i, (first(tiles),))
            nt.store(y, (i, nt.bid(1)), f(nt.load(W, (i, nt.bid(1)), tiles), nt.load(x, (1, nt.bid(1)), tiles), scale))
        end
        return nothing
    end
    struct_layer!(y, l, x, tiles) = layer!(y, l.W, l.b, l.scale, l.f, l.parts, l.on, x, tiles)
    tuple_layer!(y, l, x, tiles) = layer!(y, l.W, l.rest[1], l.rest[2][1], first_of, l.rest[2][2], true, x, tiles)
    trailing!(y, xs...) = copy_columns!(y, xs[1], xs[2])
    first_of(a, b, scale) = a
    # A function that captures a number.
    further_on(n) = j -> j + n
    applied!(y, x, f, tiles) = (nt.store(y, (1, f(nt.bid(1))), nt.load(x, (1, nt.bid(1)), tiles)); nothing)
end

@testset "tile kernels" begin
    A(n, T = Int32) = nt.TileArray{T, n}
    C(x) = typeof(nt.Constant(x))
    analyzed(f, types...) = IRON.tile_kernel(f, Tuple{types...})
    accesses(kernel) = [(a.kind, a.arg, a.shape) for a in kernel.accesses]
    axis, counter = IRON.GridAxis, IRON.LoopCounter
    function kernel_error(f)
        try
            f()
        catch e
            e isa IRON.KernelError || rethrow()
            return sprint(showerror, e)
        end
        return ""
    end
    # The error of the kernel `f` of two matrices and the sizes of its tiles.
    rejected(f, tiles = (64, 16)) = kernel_error(() -> analyzed(f, A(2), A(2), C(tiles)))

    @testset "derived mappings" begin
        kernel = analyzed(TileKernels.dense_columns!, A(2), A(2), A(2), A(1), C((32, 16, 128)))
        @test accesses(kernel) == [(:load, 3, [128, 16]), (:load, 2, [32, 128]), (:load, 4, [32]), (:store, 1, [32, 16])]
        @test all(a -> occursin("tile.jl", a.line), kernel.accesses)
        plan = IRON.plan_launch(kernel; sizes = [(512, 1024), (512, 128), (128, 1024), (512,)], grid = (64,))
        @test only(values(plan.trips)) == 16
        x, w, b, y = plan.mappings
        loop = counter(only(keys(plan.trips)))
        @test x.axes == [1] && isempty(x.counters) && isempty(x.shared) && x.padded == x.dims
        @test isempty(w.axes) && w.shared == [1] && w.counters == [loop.loop] && w.trips == [16]
        @test isempty(b.axes) && b.counters == [loop.loop]
        @test y.axes == [1] && y.counters == [loop.loop]
        @test [m.access.step for m in plan.mappings] == [[128, 16], [32, 128], [32], [32, 16]]

        # Arrays that do not hold whole tiles are padded.
        padded = IRON.plan_launch(kernel; sizes = [(100, 200), (100, 128), (128, 200), (100,)], grid = (13,))
        @test [m.padded for m in padded.mappings] == [(128, 208), (128, 128), (128,), (128, 208)]
        @test occursin("; array padded (100, 200) -> (128, 208)", sprint(show, MIME("text/plain"), padded))

        # An integer argument is an offset that a launch knows, and tiles may overlap.
        kernel = analyzed(TileKernels.shifted!, A(2), A(2), Int, C((64, 16)))
        plan = IRON.plan_launch(kernel; sizes = [(64, 64), (64, 128)], grid = (4,), integers = (40,))
        @test plan.mappings[1].access.step == [64, 1]
        @test IRON.tile_corner(plan.mappings[1], merge(plan.mappings[1].values, Dict(axis(1) => 2))) == [0, 16 + 40]

        kernel = analyzed(TileKernels.blocks!, A(2), A(2), C((8, 4)))
        plan = IRON.plan_launch(kernel; sizes = [(32, 32), (32, 32)], grid = (4, 8))
        @test accesses(kernel) == [(:load, 2, [8, 4]), (:store, 1, [8, 4]), (:load, 1, [8, 4]), (:store, 1, [8, 4])]
        @test all(m -> m.axes == [1, 2] && m.access.step == [8, 4], plan.mappings)

        # An array has one padded size, that of the tile furthest past its end.
        plan = IRON.plan_launch(analyzed(TileKernels.nested!, A(3), A(3), Int, C((16, 8, 4))); sizes = [(60, 16, 8), (64, 32, 8)], grid = (2,), integers = (3,))
        @test all(m -> m.padded == (m.access.arg == 1 ? (64, 16, 8) : (64, 32, 8)), plan.mappings)
    end

    @testset "a plan has the tiles of a run" begin
        # The tiles of `kernel` for the grid point `point`: of its plan, and of a run in plain Julia.
        function planned(plan, point)
            made = Any[]
            for m in plan.mappings, counters in Iterators.product((0:(n - 1) for n in m.trips)...)
                values = Dict{IRON.IndexVariable, Int}(axis(i) => p for (i, p) in enumerate(point))
                merge!(values, m.values, Dict(counter(l) => t for (l, t) in zip(m.access.loops, counters)))
                push!(made, (m.access.kind, m.access.arg, Tuple(IRON.tile_corner(m, values)), Tuple(m.access.shape)))
            end
            return made
        end
        recorder = Recorded.nt
        function run(f, sizes, grid, point, integers, tiles)
            recorder.POINT[], recorder.GRID[] = point, grid
            empty!(recorder.MADE)
            getfield(Recorded, nameof(f))((recorder.Array(i, dims) for (i, dims) in enumerate(sizes))..., integers..., tiles)
            return copy(recorder.MADE)
        end
        for (f, tiles, sizes, grids, launches) in (
                (TileKernels.nested!, (16, 8, 4), [(64, 40, 8), (60, 200, 7)], [(1,), (5,)], [(1,), (2,), (3,)]),
                (TileKernels.windows!, (16, 8), [(64, 100), (61, 40)], [(1, 1), (4, 3)], [(1,), (2,), (5,), (64,)]),
                (TileKernels.stepped!, (16, 8), [(160, 40), (150, 40)], [(1,), (5,)], [()]),
                (TileKernels.converted!, (8, 16), [(256, 512), (64, 200)], [(4,)], [(Int8(1), true), (Int8(5), false)]),
            )
            N = length(tiles)
            for integers in launches, grid in grids
                y, x = (NPUArray{Int32, N}(nothing, zeros(Int32, dims)) for dims in sizes)
                g, leaves = IRON.flat_arguments(f, (y, x, integers..., nt.Constant(tiles)))
                kernel = IRON.tile_kernel(g, Tuple{map(IRON.kernel_argtype, leaves)...})
                plan = IRON.plan_launch(kernel; sizes, grid, integers = filter(a -> a isa Int, leaves))
                @test !isempty(plan.mappings) && all(CartesianIndices(grid)) do point
                    sort(planned(plan, Tuple(point))) == sort(run(f, sizes, grid, Tuple(point), integers, tiles))
                end
            end
        end
    end

    @testset "what a launch computes" begin
        kernel = analyzed(TileKernels.launch_values!, A(2), A(2), Int32, C((32, 16)))
        launch(n, columns = 64) = IRON.plan_launch(kernel; sizes = [(320, columns), (320, columns)], grid = (4,), integers = (n,))
        rows(plan) = map(filter(m -> !isempty(m.counters), plan.mappings)) do m
            loop, trips = counter(only(m.counters)), only(m.trips)
            [first(IRON.tile_corner(m, merge(m.values, Dict(axis(1) => 1, loop => t)))) ÷ 32 + 1 for t in 0:(trips - 1)]
        end
        # 10 rows of tiles, from the first or the `n`th on.
        @test all(==(1:4:10), rows(launch(1))) && all(==(5:4:10), rows(launch(5)))
        @test length(launch(5).mappings) == 2 && length(launch(7).mappings) == 4
        # A loop that takes no tile has no load.
        @test length(launch(5, 128).mappings) == 2 && isempty(launch(12).mappings)
        @test IRON.coefficient(launch(1).mappings[2].access.index[2], axis(1)) == -1
    end

    @testset "affine expressions" begin
        j, t = IRON.Affine(axis(1)), IRON.Affine(counter(2))
        a = j * 3 + t - IRON.Affine(4)
        @test string(a) == "3*nt.bid(1) + t2 + -4" && string(a - a) == "0"
        @test a - j * 3 == t + IRON.Affine(-4) && IRON.is_constant(a * 0) && !IRON.is_constant(a)
        @test IRON.coefficient(a, axis(1)) == 3 && IRON.coefficient(a, axis(2)) == 0
        @test IRON.evaluate_affine(a, Dict(axis(1) => 2, counter(2) => 5)) == 7
    end

    @testset "what a plan prints" begin
        kernel = analyzed(TileKernels.dense_columns!, A(2), A(2), A(2), A(1), C((32, 16, 128)))
        plan = IRON.plan_launch(kernel; sizes = [(512, 1024), (512, 128), (128, 1024), (512,)], grid = (64,))
        loop = only(keys(plan.trips))
        @test sprint(show, MIME("text/plain"), plan) == """
            tile kernel `dense_columns!` on the grid (64,):
              load  x         tile 128x16 at (1, nt.bid(1)); depends on nt.bid(1)
              load  W         tile 32x128 at (t$loop + 1, 1); depends on no grid axis; shared along axis 1; 16 tiles along loop $loop at tile.jl:$(TileKernels.DENSE_LINE)
              load  b         tile 32 at (t$loop + 1); depends on no grid axis; shared along axis 1; 16 tiles along loop $loop at tile.jl:$(TileKernels.DENSE_LINE)
              store y         tile 32x16 at (t$loop + 1, nt.bid(1)); depends on nt.bid(1); 16 tiles along loop $loop at tile.jl:$(TileKernels.DENSE_LINE)"""
        @test sprint(show, plan) == "LaunchPlan of `dense_columns!` on the grid (64,)"
        shifted = IRON.plan_launch(analyzed(TileKernels.shifted!, A(2), A(2), Int, C((64, 16))); sizes = [(64, 64), (64, 128)], grid = (4,), integers = (40,))
        @test occursin(r"load  x         tile 64x16 step 64x1 at \(1, 16\*nt.bid\(1\) \+ n(\d+) \+ -15\).*; n\1 = 40 \(`shift`\)", sprint(show, MIME("text/plain"), shifted))
        # A number that the launch computes has the line of its last step, a constant range that of its `end`.
        printed = sprint(
            show, MIME("text/plain"),
            IRON.plan_launch(analyzed(TileKernels.launch_values!, A(2), A(2), Int32, C((32, 16))); sizes = [(64, 64), (64, 64)], grid = (4,), integers = (1,)),
        )
        @test occursin(r"at \(4\*t\d \+ n(\d+), .*; 1 tile along loop \d at tile.jl:\d+; n\1 = 1 \(tile.jl:\d+\)", printed)
        again = IRON.plan_launch(analyzed(TileKernels.interleaved!, A(2), A(2), C((64, 16))); sizes = [(64, 1600000), (64, 48)], grid = (1000,))
        @test occursin(r"3 times in loop 1 that ends at tile.jl:\d+; 100 tiles along loop 2 that ends at tile.jl:\d+", sprint(show, MIME("text/plain"), again))
        trailing = IRON.plan_launch(analyzed(TileKernels.trailing!, A(2), A(2), C((64, 16))); sizes = [(64, 64), (64, 64)], grid = (4,))
        @test occursin("load  arg2 ", sprint(show, MIME("text/plain"), trailing))
    end

    @testset "kernels that are rejected" begin
        for (f, message) in (
                TileKernels.squared_index! => "along dimension 2 that is not a sum of constant multiples of `nt.bid`s, loop counters and values known when the launch starts: it is a product of two values that both vary, (nt.bid(1)) * (nt.bid(1))",
                TileKernels.data_index! => "the store at",
                TileKernels.data_range! => "a launch cannot tell its iterations",
                TileKernels.every_other! => "the loop at $(@__FILE__):$(TileKernels.OTHER_LINE) has loads or stores, and a launch cannot tell its iterations",
                TileKernels.data_branch! => "the condition at",
                TileKernels.checked_index! => "write `i % Int32` and not `Int32(i)`",
                TileKernels.of_two_types! => "is not of one type but a `Union{Int32, Int64}`",
                TileKernels.data_while! => "is not a `for` loop over a range",
                TileKernels.axis_of_data! => "the axis of a grid is a constant from 1, not a value computed at run time",
                TileKernels.third_dimension! => "the dimension of a `size` of an array of 2 dimensions is a constant from 1 to 2",
                TileKernels.one_index! => "a load of an array of 2 dimensions has a tile of 2 dimensions and 2 indices; got a tile of (64, 16) and 1 index",
                TileKernels.stores_nothing! => "it stores nothing",
                TileKernels.returns! => "must return nothing, got Int32",
                TileKernels.other_view! => "has the shape that it was given",
                TileKernels.untyped_call! => r"none of its `nt.store`s is compiled.*The first value without a type.*is .* at .*tile\.jl:\d+",
                TileKernels.throws_first! => "tiles of 5 are not made",
                TileKernels.throws_sometimes! => "more than 64 rows are not made ($(@__FILE__):$(TileKernels.PROBLEM_LINE))",
            )
            problem = rejected(f)
            @test occursin(message, problem) && occursin(string(nameof(f)), problem)
            @test f === TileKernels.returns! || f === TileKernels.stores_nothing! || occursin(r"tile\.jl:\d+", problem)
        end
        # All that is wrong with a kernel is said at once, and a loop once.
        @test count("\n  - ", rejected(TileKernels.every_other!)) == 1
        @test count("\n  - ", rejected(TileKernels.two_problems!)) == 2
        @test occursin("a tile has at least one element", rejected(TileKernels.copy_columns!, (0, 16)))
        @test occursin("a store of an array of Int8 moves a tile of Int8, not of Int32", kernel_error(() -> analyzed(TileKernels.copy_columns!, A(2, Int8), A(2), C((64, 16)))))
        @test occursin("the array of a load is an argument of the kernel", kernel_error(() -> analyzed(TileKernels.chosen_array!, A(2), A(2), Int, C((64, 16)))))
        @test occursin("takes at most 32 arguments", kernel_error(() -> analyzed(TileKernels.trailing!, fill(Int, 33)...)))

        problem = rejected(TileKernels.counts_down!)
        @test occursin("A loop over a range must count up", problem) && occursin("($(@__FILE__):$(TileKernels.DOWN_LINE))", problem)
        @test occursin(r"the type of the tile that is stored at .*tile\.jl:\d+ is not known. The first value without a type", rejected(TileKernels.untyped!))
        problem = rejected(TileKernels.size_of_data!)
        @test occursin("the shape of the tile that is loaded at $(@__FILE__):", problem) && occursin("is not a constant", problem)
        # What cuTile.jl has and the NPU does not, and what a core cannot run, by the line of the kernel.
        here = @__FILE__
        misnamed = rejected(TileKernels.misnamed_load!)
        @test occursin("`shape` and `tile` of cuTile.jl, for a store `overlap`, and no other", misnamed) && occursin("$here:$(TileKernels.MISNAMED_LOAD_LINE)", misnamed)
        @test occursin("`nt.eachtile` takes the keyword `step`", rejected(TileKernels.misnamed_tiles!))
        for hinted! in (TileKernels.hinted_load!, TileKernels.hinted_store!, TileKernels.hinted_tiles!)
            @test occursin("`latency` is cuTile.jl's hint for the scheduler of a GPU and has no effect on an NPU", rejected(hinted!))
        end
        @test occursin(
            "`printing!` cannot run on a core: `println`, which it calls, handles errors with `try` ($here:$(TileKernels.PRINTING_LINE))",
            rejected(TileKernels.printing!),
        )
    end

    @testset "launches that are rejected" begin
        problem(f, grid; sizes = [(64, 64), (64, 64)], integers = ()) = kernel_error() do
            IRON.plan_launch(analyzed(f, A(2), A(2), map(typeof, integers)..., C((64, 16))); sizes, grid, integers)
        end
        @test problem(TileKernels.copy_columns!, (4,)) == ""
        @test occursin("does not depend on `nt.bid(1)`", problem(TileKernels.shared_store!, (4,)))
        @test problem(TileKernels.shared_store!, (1,)) == ""
        @test occursin("does not depend on `nt.bid(2)`", problem(TileKernels.copy_columns!, (4, 2)))
        @test occursin("starts at element -15 along dimension 2", problem(TileKernels.before_first!, (4,)))
        @test occursin("uses axis 2 of the grid", problem(TileKernels.second_axis!, (4,)))
        @test occursin("at least one point along every axis", problem(TileKernels.copy_columns!, (0,)))
        @test occursin("2 arrays, and 1 sizes are given", problem(TileKernels.copy_columns!, (4,); sizes = [(64, 64)]))
        @test occursin("an array of 2 dimensions, and its size is given as (64,)", problem(TileKernels.copy_columns!, (4,); sizes = [(64, 64), (64,)]))
        given = kernel_error(() -> IRON.plan_launch(analyzed(TileKernels.copy_columns!, A(2), A(2), C((64, 16))); sizes = [(64, 64), (64, 64)], grid = (4,), integers = (1,)))
        @test occursin("0 integer arguments, and 1 are given", given)
        # A tile past the end is in the padding, as those of a grid with more points than the array has tiles.
        @test problem(TileKernels.past_end!, (1,)) == ""
        @test occursin("the division at $(@__FILE__):$(TileKernels.DIVISION_LINE) is 64 by 0", problem(TileKernels.divides!, (4,); integers = (0,)))
        # `nt.num_tiles` is an `Int32`.
        @test occursin("a dimension that an `Int32` does not hold", problem(TileKernels.copy_columns!, (4,); sizes = [(64, 64), (64, 2^31)]))
        # An index that its type does not hold for some grid point.
        wide = [(64, 6400), (64, 6400)]
        @test occursin("is computed as `Int8`, which does not hold its values from 100 to 400", problem(TileKernels.narrow_index!, (4,); sizes = wide))
        @test problem(TileKernels.narrow_index!, (1,); sizes = wide) == ""
        @test occursin("is computed as `UInt32`, which does not hold its values from -1 to 2", problem(TileKernels.no_sign!, (4,); sizes = wide))
    end

    @testset "stores of two grid points" begin
        problem(f, grid, columns = 640; integers = ()) = kernel_error() do
            IRON.plan_launch(analyzed(f, A(2), A(2), map(typeof, integers)..., C((64, 16))); sizes = [(64, columns), (64, 64)], grid, integers)
        end
        message = problem(TileKernels.sum_store!, (2, 2))
        @test occursin("the store at $(@__FILE__):$(TileKernels.SUM_LINE) writes element (1, 33) of an array both for grid point (1, 2) and for grid point (2, 1)", message)
        # In two axes of which one has one point, and in tiles that share columns.
        @test problem(TileKernels.sum_store!, (4, 1)) == problem(TileKernels.sum_store!, (1, 4)) == ""
        @test occursin("for grid point (1,) and for grid point (4,)", problem(TileKernels.window_store!, (4,)))
        @test occursin("for grid point (1,) in iteration 4 of its loop and for grid point (4,) in iteration 1", problem(TileKernels.loop_store!, (4,)))
        @test problem(TileKernels.loop_store!, (1,)) == ""
        # A store can say that grid points store the same values.
        @test occursin("or store with `overlap = true` if both", problem(TileKernels.window_store!, (4,)))
        @test problem(TileKernels.window_stores!, (4,)) == ""
        @test occursin("two stores at", problem(TileKernels.one_overlaps!, (4,)))
        # A constant index is that of one point only.
        @test problem(TileKernels.first_column!, (1,), 16) == ""
        @test occursin("nt.bid(1)", problem(TileKernels.first_column!, (4,), 16))
        # Two stores, of which the one of a grid point is into a tile that the loop of another stores.
        @test occursin(r"two stores at .* and .* write element \(1, \d+\) of an array both", problem(TileKernels.two_stores!, (4,); integers = (4,)))
        @test problem(TileKernels.two_stores!, (2,); integers = (4,)) == ""
        # As many grid points as tiles from one iteration to the next, and one more.
        @test problem(TileKernels.interleaved!, (1000,), 1_600_000) == ""
        @test occursin("(1, 16001) of an array both for grid point (1001,) in iterations (1, 1) of its loops and for grid point (1,) in iterations", problem(TileKernels.interleaved!, (1001,), 1_600_016))
    end

    @testset "the language on the host" begin
        x = NPUArray{Int32, 2}(nothing, zeros(Int32, 64, 64))
        for (name, call) in (
                "nt.bid" => () -> nt.bid(1), "nt.num_blocks" => () -> nt.num_blocks(1),
                "nt.load" => () -> nt.load(x, (1, 1), (32, 16)), "nt.load" => () -> nt.load(x; index = (1, 1), shape = (32, 16)),
                "nt.store" => () -> nt.store(x, (1, 1), x), "nt.eachtile" => () -> nt.eachtile(x, (32, 16)),
                "nt.num_tiles" => () -> nt.num_tiles(x, 1, (32, 16)),
            )
            @test_throws "IRON: `$name` is called in a tile kernel, which runs on the cores of the NPU; it was called on the host" call()
        end
        @test_throws "is a number, a `Symbol`, a type or a tuple of numbers and `Symbol`s; got a `Vector{Int64}`" nt.Constant([1, 2])
        @test nt.Constant((1, :a, 1.0f0))[] == (1, :a, 1.0f0)
    end

    @testset "structs as arguments" begin
        array(T, dims...) = NPUArray{T, length(dims)}(nothing, zeros(T, dims...))
        y, W, b, x = array(Int32, 64, 64), array(Int32, 64, 64), array(Int32, 64), array(Int32, 64, 64)
        tiles, f = nt.Constant((32, 16)), TileKernels.first_of
        function flat(kernel, args...)
            g, leaves = IRON.flat_arguments(kernel, args)
            return leaves, IRON.tile_kernel(g, Tuple{map(IRON.kernel_argtype, leaves)...})
        end
        apart = TileKernels.layer!
        @test IRON.flat_arguments(apart, (y, W, tiles)) === (apart, (y, W, tiles))
        layer = TileKernels.Layer(W, b, 2.0f0, f, Int32(2), true)
        leaves, kernel = flat(TileKernels.struct_layer!, y, layer, x, tiles)
        # The leaves are the arguments, and the arrays are the kernel's.
        @test leaves === (y, W, b, 2.0f0, 2, 1, x, tiles) && kernel.arrays == [1, 2, 3, 7] && kernel.integers == [5, 6]
        @test accesses(kernel) == [(:load, 3, [32]), (:load, 2, [32, 16]), (:load, 7, [32, 16]), (:store, 1, [32, 16])]
        @test string(kernel.f) == string(TileKernels.struct_layer!) == repr("text/plain", kernel.f)
        # Integers in a struct are known when a launch starts.
        plan(parts, on) = IRON.plan_launch(kernel; sizes = [(64, 64), (64, 64), (64,), (64, 64)], grid = (4,), integers = (parts, on))
        @test plan(2, 1).mappings[1].trips == [2] && length(plan(2, 0).mappings) == 3 && isempty(plan(0, 1).mappings)
        @test IRON.argument_names(kernel.f, kernel.argtypes) == ["y", "l.W", "l.b", "l.scale", "l.parts", "l.on", "x", "tiles"]
        leaves, kernel = flat(TileKernels.tuple_layer!, y, (; W, rest = (b, (2.0f0, Int32(2)))), x, tiles)
        @test leaves === (y, W, b, 2.0f0, 2, x, tiles) && IRON.argument_names(kernel.f, kernel.argtypes)[3:5] == ["l.rest[1]", "l.rest[2][1]", "l.rest[2][2]"]
        # A function that captures values is one kernel for every value.
        further = [flat(TileKernels.applied!, y, x, TileKernels.further_on(n), tiles) for n in (1, 2)]
        @test further[1][2].f === further[2][2].f && [leaves[3] for (leaves, _) in further] == [1, 2]
        # An integer has its own type in the kernel, also as an argument by itself.
        leaves, kernel = flat(apart, y, W, b, 2.0f0, f, Int32(2), true, x, tiles)
        @test leaves === (y, W, b, 2.0f0, f, 2, 1, x, tiles) && kernel.integers == [6, 7]
        @test IRON.argument_names(kernel.f, kernel.argtypes) == ["y", "W", "b", "scale", "f", "parts", "on", "x", "tiles"]
        # A kernel is a function of its arguments alone.
        captures = let n = 2
            (y, x, tiles) -> (nt.store(y, (n, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles)); nothing)
        end
        @test occursin("captures values. Give them to it as arguments", kernel_error(() -> flat(captures, y, x, tiles)))
        # What a kernel cannot take is named by its field.
        problem(l) = kernel_error(() -> flat(TileKernels.struct_layer!, y, l, x, tiles))
        @test occursin("the field `W` is an `NPUArray` that `Adapt.adapt` leaves as it is", problem(TileKernels.Unadapted(W)))
        @test occursin("the field `scale` is a `Float64`", problem(TileKernels.Layer(W, b, 2.0, f, Int32(1), true)))
        @test occursin("the field `a[2].f` is a `Symbol`", problem((; a = (1, TileKernels.Layer(W, b, 2.0f0, :relu, Int32(1), true)))))
        @test occursin("does not hold it", problem((typemax(UInt64), W)))
        @test occursin("is an `NPUArray`, an integer", kernel_error(() -> IRON.kernel_argtype(1.5)))
        @test occursin("the field `n` can hold any `Integer`", problem(TileKernels.AnyInteger(1)))
        @test IRON.kernel_argtype.((x, 1, 1.0f0, sin, Int32, tiles)) == (A(2), Int, Float32, typeof(sin), Type{Int32}, typeof(tiles))
    end
end
