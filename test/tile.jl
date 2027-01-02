# Tests of the language of tile kernels, of the analysis of their indices and of the code of a
# core (`src/tile`), without the toolchain or an NPU.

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
        nt.store(views; index, tile = nt.load(nt.eachtile(x, tiles); index))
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
    chosen_trailing!(y, xs...) = copy_columns!(y, xs[Int(nt.bid(1))], (16, 16))
    first_of(a, b, scale) = a
    # A function that captures a number.
    further_on(n) = j -> j + n
    applied!(y, x, f, tiles) = (nt.store(y, (1, f(nt.bid(1))), nt.load(x, (1, nt.bid(1)), tiles)); nothing)

    # --- kernels whose code is made for a core

    # A number for all points, one for each, and a loop that the size of `x` ends.
    function scale!(y, x, s::Float32, tiles)
        j = nt.bid(1)
        for i in 1:nt.num_tiles(x, 1, tiles)
            nt.store(y, (i, j), nt.load(x, (i, j), tiles) .* s .+ Float32(j))
        end
        return nothing
    end
    # A broadcast over two tiles by `f`.
    function broadcast_of!(y, a, b, f, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), f(nt.load(a, (1, j), tiles), nt.load(b, (1, j), tiles)))
        return nothing
    end
    relu_sum(a, b) = max.(a .+ b, zero(eltype(a)))
    narrowed_sum(a, b) = Int8.(a .+ b)
    doubled16(a, b) = twice16.(a) .+ b
    twice16(v::IRON.Vec{16}) = v + v
    exp_quotient(a, b) = exp.(a) ./ (b .+ 1)
    without_dots(a, b) = -(2.0f0 * (a + b) / 3.0f0) - map(max, a, b)
    # A tile of three dimensions and a number for each of its last one, or for each of the middle one.
    function by_image!(y, x, b, tiles, per)
        j = nt.bid(1)
        nt.store(y, (1, 1, j), nt.load(x, (1, 1, j), tiles) .+ nt.load(b, (1, 1, j), per))
        return nothing
    end
    # A tile filled with an element of another one.
    function filled_with!(y, x, tiles)
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles)
        nt.store(y, (1, j), fill(t[1, 1], tiles))
        return nothing
    end
    # A loop of one iteration, whose counter is a constant once the loop is gone.
    function one_block!(y, x, sizes)
        m, n, blocks = sizes
        j = nt.bid(1)
        t, u = nt.load(x, (1, j), (m, n)), zeros(Float32, m, n)
        for block in 1:blocks, k in 1:n
            vstore!(vload(Vec{16, Float32}, t, 1, k + (block - 1) * n), u, 1, k)
        end
        nt.store(y, (1, j), u)
        return nothing
    end
    # A division `f` of the number of a grid point.
    function divided_number!(y, x, f)
        n = nt.bid(1)
        nt.store(y, (1, n), nt.load(x, (1, n), (32, 16)) .+ f(n) % Int32)
        return nothing
    end
    # Infinities and a `NaN`, in tiles of their own and in broadcasts.
    const INFINITE = (
        (t, T) -> fill(T(-Inf), size(t)),
        (t, T) -> fill(T(NaN), size(t)),
        (t, T) -> max.(fill(T(-Inf), size(t)), t),
        (t, T) -> t .+ ifelse.(t .> T(0), T(0), T(-Inf)),
        (t, T) -> fill(T(Inf), size(t)) .- t,
    )
    # What each of the functions `fs` gives for a tile, one after the other in `y`.
    function infinite!(y, x, fs)
        j = nt.bid(1)
        store_each!(y, nt.load(x, (1, j), (64, 16)), length(fs) * (j - 1), fs...)
        return nothing
    end
    @inline store_each!(y, t, before) = nothing
    @inline function store_each!(y, t, before, f, rest...)
        nt.store(y, (1, before + 1), f(t, eltype(y)))
        return store_each!(y, t, before + 1, rest...)
    end
    # The last tile that a loop loads.
    function last_one!(y, x, n::Int, tiles)
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles)
        for i in 1:n
            t = nt.load(x, (i + 1, j), tiles)
        end
        nt.store(y, (1, j), t)
        return nothing
    end
    # A tile that a loop computes anew for its next iteration.
    const CARRIED_LINE = @__LINE__() + 5
    function carried!(y, x, n::Int, tiles)
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles)
        for i in 1:n
            t = t .* 2.0f0      # `CARRIED_LINE`
        end
        nt.store(y, (1, j), t)
        return nothing
    end
    # A tile that a loop loads and keeps for its next iteration, with `keep`.
    const KEPT_LINE = @__LINE__() + 5
    function previous!(y, x, n::Int, keep, tiles)
        j = nt.bid(1)
        previous = nt.load(x, (1, j), tiles)
        for i in 1:n
            t = nt.load(x, (i + 1, j), tiles)      # `KEPT_LINE`
            nt.store(y, (i, j), previous .+ t)
            previous = keep(previous, t)
        end
        return nothing
    end
    # One of two loaded tiles, times 32. It is read many times, so that another tile would arrive in
    # its place if it were given back.
    function picked!(y, x, w, n::Int, tiles)
        j = nt.bid(1)
        a, b = nt.load(x, (1, j), tiles), nt.load(w, (1, 1), tiles)
        t, sums = ifelse(n > 2, a, b), zeros(eltype(y), tiles)
        for _ in 1:32
            sums .+= t
        end
        nt.store(y, (1, j), sums)
        return nothing
    end
    # Tiles that a loop uses in every iteration and others that it makes, with a store in each
    # branch. The tests name the operations by their lines from `MIXED_LINE` on.
    const MIXED_LINE = @__LINE__() + 1
    function mixed!(y, x, w, n::Int, tiles)
        j = nt.bid(1)
        a = nt.load(x, (1, j), tiles)
        for i in 1:n
            c = nt.load(w, (i, 1), tiles)
            b = nt.load(x, (i + 1, j), tiles)
            r = a .+ b .* c
            if n > 2
                nt.store(y, (2i, j), r)
            else
                nt.store(y, (2i, j), r .+ 1.0f0)
            end
            u = b .- c
            nt.store(y, (2i + 1, j), u .* 2.0f0)
        end
        return nothing
    end
    # A tile that is stored after another one, and one that is used after its store.
    function crossed!(y, x, tiles)
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles)
        a = t .+ 1.0f0
        b = t .* 2.0f0
        nt.store(y, (1, j), b)
        nt.store(y, (2, j), a)
        nt.store(y, (3, j), b .+ 3.0f0)
        return nothing
    end
    # A column of each grid point and a row that all share, with tiles that arrive in two
    # objects, and a tile that is stored after another one.
    function bounded!(y, x, columns, row, n::Int, tiles)
        rows, cols = tiles
        j = nt.bid(1)
        column = nt.load(columns, (j,), (rows,))
        row = nt.load(row, (1, 1), (1, cols))
        for i in 1:n
            upper = max.(nt.load(x, (i, j), tiles), row)
            sum = upper .+ column
            difference = sum .- row
            nt.store(y, (2i - 1, j), fill(column[2], tiles))
            nt.store(y, (2i, j), difference)
        end
        return nothing
    end
    bounded(x, column, row) = vcat(fill(column[2], size(x)), max.(x, row) .+ column .- row)
    # A comparison that is kept in a tile.
    function masked!(y, x, tiles)
        t = nt.load(x, (1, nt.bid(1)), tiles)
        positive = t .> 0.0f0
        nt.store(y, (1, nt.bid(1)), ifelse.(positive, t, -1.0f0))
        return nothing
    end
    applied_to!(y, x, f, tiles) = (nt.store(y, (1, nt.bid(1)), f(nt.load(x, (1, nt.bid(1)), tiles))); nothing)
    scaled!(y, x, s, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles) .* s); nothing)
    # Two axes of a grid.
    function plus_one!(y, x, tiles)
        at = (nt.bid(1), nt.bid(2))
        nt.store(y, at, nt.load(x, at, tiles) .+ Int32(1))
        return nothing
    end
    # Integers of several types, one in an index and the others computed with.
    function numbers!(y, x, first, options, u, tiles)
        j = nt.bid(1)
        shift = options.on ? Int32(options.n) : Int32(u)
        nt.store(y, (1, j), nt.load(x, (1, j + first - Int32(1)), tiles) .+ shift)
        return nothing
    end
    # A number that the cores choose, as it is a `Float32`.
    function chosen!(y, x, on, a, b, tiles)
        nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles) .* (on ? a : b))
        return nothing
    end
    # Two grid points store the same tile, one through each array.
    function both_store!(y, x, tiles)
        nt.store(y, (1, nt.bid(1)), zeros(Int32, tiles))
        nt.store(x, (1, nt.bid(1) + 1), zeros(Int32, tiles))
        return nothing
    end
    from_next!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1) + 1), tiles)); nothing)
    # A tile is loaded in every iteration, and the one `ahead` of it stored.
    function moved!(y, x, ahead, tiles)
        for i in 1:(nt.num_tiles(x, 1, tiles) - 1)
            t = nt.load(x, (i + max(-ahead, 0), nt.bid(1)), tiles)
            nt.store(y, (i + max(ahead, 0), nt.bid(1)), t)
        end
        return nothing
    end
    # A tile is loaded that was stored before.
    function stored_first!(y, x, tiles)
        nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles) .+ Int32(1))
        nt.store(y, (1, nt.bid(1)), nt.load(y, (1, nt.bid(1)), tiles) .+ Int32(1))
        return nothing
    end
    # Tiles of `w` that are the same for all grid points.
    function add_shared!(y, x, w, tiles)
        for i in 1:nt.num_tiles(x, 1, tiles)
            nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles) .+ nt.load(w, (i, 1), tiles))
        end
        return nothing
    end
    # Tiles of two arrays that take turns on a stream, the second of which are smaller.
    function turns!(y, x, w, tiles)
        for i in 1:nt.num_tiles(x, 1, tiles)
            a, b = nt.load(x, (i, nt.bid(1)), tiles), nt.load(w, (i, nt.bid(1)), (8, 8))
            nt.store(y, (i, nt.bid(1)), a .+ b[1, 1])
        end
        return nothing
    end
    # Tiles of two element types on a stream.
    function narrow!(y, x, w, tiles)
        a, b = nt.load(x, (1, nt.bid(1)), tiles), nt.load(w, (1, nt.bid(1)), tiles)
        nt.store(y, (1, nt.bid(1)), a .+ ifelse(b[1, 1] > 0, Int8(1), Int8(0)))
        return nothing
    end
    # A point of a grid with three axes.
    function three_axes!(y, x)
        nt.store(y, (nt.bid(1), nt.bid(2), nt.bid(3)), nt.load(x, (nt.bid(1), nt.bid(2), nt.bid(3)), (16, 1, 1)))
        return nothing
    end
end

# The words of the header of a stage of the kernel of `plan` on a grid of `points` points that
# one core computes: the first kernel of the core, its rounds, the index of the first point along
# the first axis and its step, the same for the second axis, and what a launch knows. `sizes`
# are those of the arrays, and `numbers` the other arguments, by their positions in the call.
function header_words(plan, points::Int, sizes, numbers)
    kernel = plan.kernel
    integers = Dict{Int, Integer}(i => n for (i, n) in numbers if n isa Integer)
    env = IRON.LaunchValues(kernel, Dict(sizes), (points,), integers, Dict{IRON.RegionIR.Value, Any}())
    words = Int32[1, points, 1, 1, 1, 0]
    for v in plan.fields
        T = IRON.RegionIR.type(kernel.ir, v)
        x = T === Float32 ? only(n for (_, n) in numbers if n isa Float32) : IRON.launch_value(env, v)
        push!(words, IRON.field_word(T, x, kernel.f))
    end
    return words
end

# The streams of a core that runs `kernel`: an object holds the largest tile of its stream.
function core_streams(kernel)
    on(slot) = filter(a -> IRON.access_slot(a) == slot, kernel.accesses)
    eltypes = ntuple(slot -> isempty(on(slot)) ? Float32 : first(on(slot)).eltype, 3)
    return IRON.CoreStreams(eltypes, ntuple(slot -> maximum(IRON.tile_bytes, on(slot); init = 64) ÷ sizeof(eltypes[slot]), 3))
end
core_plan(kernel) = IRON.core_plan(kernel, core_streams(kernel))

# A design of one core that runs the kernel of `plan`, with arrays of `objects` objects on its streams.
function core_program(plan, objects = (2, 1, 1); stack_size = 2048)
    fifo(slot, name) = ObjectFifo{IRON.stream_tile(plan.streams, slot)}(name)
    own, shared, out = fifo(1, "own"), fifo(2, "shared"), fifo(3, "out")
    has_shared = any(a -> IRON.access_slot(a) == 2, plan.kernel.accesses)
    inputs = has_shared ? [own, shared] : [own]
    words = Tile{Int32, Tuple{IRON.HEADER_FIXED + length(plan.fields)}}
    rt = Runtime()
    start!(
        rt, Worker(
            IRON.tile_core, [map(consumer, inputs); producer(out)], Val((plan.key,));
            manual = true, scratch = (words, plan.buffers...), stack_size,
        )
    )
    foreach(((i, f),) -> fill!(rt, producer(f), i), enumerate(inputs))
    drain!(rt, consumer(out), length(inputs) + 1)
    slots = has_shared ? (1, 2, 3) : (1, 3)
    arrays = [Tile{plan.streams.eltypes[slot], Tuple{objects[slot] * plan.streams.chunks[slot]}} for slot in slots]
    return Program(npu2, rt, arrays)
end
# The MLIR of the core that runs `kernel`.
core_code(kernel) = first(split(generate_mlir(core_program(core_plan(kernel))), "aie.end"))

@testset "tile kernels" begin
    A(n, T = Int32) = nt.TileArray{T, n}
    F(n) = A(n, Float32)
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
        # Arrays that do not hold whole tiles are padded.
        padded = IRON.plan_launch(kernel; sizes = [(100, 200), (100, 128), (128, 200), (100,)], grid = (13,))
        @test [m.padded for m in padded.mappings] == [(128, 208), (128, 128), (128,), (128, 208)]
        @test occursin("; array padded (100, 200) -> (128, 208)", sprint(show, MIME("text/plain"), padded))

        kernel = analyzed(TileKernels.blocks!, A(2), A(2), C((8, 4)))
        plan = IRON.plan_launch(kernel; sizes = [(32, 32), (32, 32)], grid = (4, 8))
        @test accesses(kernel) == [(:load, 2, [8, 4]), (:store, 1, [8, 4]), (:load, 2, [8, 4]), (:store, 1, [8, 4])]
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
                kernel = IRON.called_kernel(IRON.TileCall(g, leaves, grid))
                plan = IRON.plan_launch(kernel; sizes, grid, integers = filter(a -> a isa Integer, leaves))
                @test !isempty(plan.mappings) && all(CartesianIndices(grid)) do point
                    sort(planned(plan, Tuple(point))) == sort(run(f, sizes, grid, Tuple(point), integers, tiles))
                end
            end
        end
    end

    @testset "what a launch computes" begin
        kernel = analyzed(TileKernels.launch_values!, A(2), A(2), Int32, C((32, 16)))
        launch(n, columns = 64) = IRON.plan_launch(kernel; sizes = [(320, columns), (320, columns)], grid = (4,), integers = (Int32(n),))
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
        shifted = IRON.plan_launch(analyzed(TileKernels.shifted!, A(2), A(2), Int, C((64, 16))); sizes = [(64, 64), (64, 128)], grid = (4,), integers = (40,))
        @test occursin(r"load  x         tile 64x16 step 64x1 at \(1, 16\*nt.bid\(1\) \+ n(\d+) \+ -15\).*; n\1 = 40 \(`shift`\)", sprint(show, MIME("text/plain"), shifted))
        # A number that the launch computes has the line of its last step, a constant range that of its `end`.
        printed = sprint(
            show, MIME("text/plain"),
            IRON.plan_launch(analyzed(TileKernels.launch_values!, A(2), A(2), Int32, C((32, 16))); sizes = [(64, 64), (64, 64)], grid = (4,), integers = (Int32(1),)),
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
        @test occursin("the array of a load is an argument of the kernel", kernel_error(() -> analyzed(TileKernels.chosen_trailing!, A(2), A(2), A(2))))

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
        @test occursin("`latency` is cuTile.jl's hint for the scheduler of a GPU and has no effect on an NPU", rejected(TileKernels.hinted_load!))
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
        @test occursin("for grid point (1,) in iteration 4 of its loop and for grid point (4,) in iteration 1", problem(TileKernels.loop_store!, (4,)))
        @test problem(TileKernels.loop_store!, (1,)) == ""
        # A store can say that grid points store the same values.
        message = problem(TileKernels.window_store!, (4,))
        @test occursin("for grid point (1,) and for grid point (4,)", message) && occursin("or store with `overlap = true` if both", message)
        @test problem(TileKernels.window_stores!, (4,)) == ""
        @test occursin("two stores at", problem(TileKernels.one_overlaps!, (4,)))
        # Two stores, of which the one of a grid point is into a tile that the loop of another stores.
        @test occursin(r"two stores at .* and .* write element \(1, \d+\) of an array both", problem(TileKernels.two_stores!, (4,); integers = (4,)))
        @test problem(TileKernels.two_stores!, (2,); integers = (4,)) == ""
        # Two arguments that share their memory: both stored into, or one loaded from.
        shared(f, grid, integers...; sizes = [(64, 64), (64, 64)]) = kernel_error() do
            IRON.plan_launch(analyzed(f, A(2), A(2), map(typeof, integers)..., C((16, 4))); sizes, grid, integers, memory = (1, 1))
        end
        @test occursin("two stores at", shared(TileKernels.both_store!, (4,)))
        @test shared(TileKernels.plus_one!, (4, 4)) == shared(TileKernels.copy_columns!, (16,)) == ""
        @test occursin("a multiple of 4 points; got 13", shared(TileKernels.copy_columns!, (13,)))
        @test occursin("have other sizes, 64 x 64 and 32 x 128", shared(TileKernels.copy_columns!, (16,); sizes = [(64, 64), (32, 128)]))
        @test occursin("reads element (1, 5) of an array for grid point (1,), and the store", shared(TileKernels.from_next!, (4,)))
        # One grid point may store what it has loaded, and not load what it has stored.
        @test shared(TileKernels.moved!, (16,), -1) == ""
        @test occursin("for grid point (1,) in iteration 2 of its loop, and the store", shared(TileKernels.moved!, (16,), 1))
        @test occursin("use the tile that was stored", problem(TileKernels.stored_first!, (4,)))
        # As many grid points as tiles from one iteration to the next, and one more.
        @test problem(TileKernels.interleaved!, (1000,), 1_600_000) == ""
        @test occursin("(1, 16001) of an array both for grid point (1001,) in iterations (1, 1) of its loops and for grid point (1,) in iterations", problem(TileKernels.interleaved!, (1001,), 1_600_016))
    end

    @testset "the code of a core" begin
        dense = analyzed(TileKernels.dense_columns!, A(2, BFloat16), A(2, BFloat16), A(2, BFloat16), A(1, BFloat16), C((32, 16, 128)))
        streams = IRON.CoreStreams((BFloat16, BFloat16, BFloat16), (128 * 16, 32 * 128 ÷ 16, 32 * 16))
        plan = IRON.core_plan(dense, streams)
        # The tile of the input and that of the bias are used where they arrive, the tile of the weights is
        # copied from its 16 objects, and the result is computed in the object that is sent.
        @test sort([(l.objects, l.hold) for l in values(plan.loads)]) == [(1, 0), (1, 0), (16, 1)]
        @test only(values(plan.stores)).bound && plan.scratch == [Tile{BFloat16, Tuple{32, 128}}]

        # A tile that a loop keeps has to be copied, which the error says. It has a buffer then, as
        # the loop loads from its stream too.
        previous(keep) = core_plan(analyzed(TileKernels.previous!, F(2), F(2), Int, C(keep), C((16, 4))))
        message = kernel_error(() -> previous((kept, t) -> t))
        @test occursin("the tile loaded at $(@__FILE__):$(TileKernels.KEPT_LINE) is kept for the next iteration of the loop", message)
        @test occursin("with `kept .= t`", message)
        @test sort!([l.hold > 0 for l in values(previous((kept, t) -> (kept .= t)).loads)]) == [false, true]
        made = kernel_error(() -> core_plan(analyzed(TileKernels.carried!, F(2), F(2), Int, C((16, 4)))))
        @test occursin("the tile made at $(@__FILE__):$(TileKernels.CARRIED_LINE) is kept for the next iteration of the loop", made)

        # What would give wrong numbers on a core, or leave it waiting, is an error.
        for (problem, f, types...) in (
                ("is kept for the next iteration of the loop", TileKernels.last_one!, F(2), F(2), Int, C((16, 4))),
                ("uses axis 3", TileKernels.three_axes!, F(3), F(3)),
                ("a core has no tiles of `Bool`", TileKernels.masked!, F(2), F(2), C((16, 4))),
                ("moves no `Bool`s", TileKernels.copy_columns!, A(2, Bool), A(2, Bool), C((64, 16))),
                ("argument 3 of the tile kernel `scaled!` is a BFloat16", TileKernels.scaled!, A(2), A(2), BFloat16, C((32, 4))),
            )
            @test occursin(problem, kernel_error(() -> core_plan(analyzed(f, types...))))
        end
        bytes = analyzed(TileKernels.copy_columns!, A(2, Int8), A(2, Int8), C((64, 1)))
        for (problem, kernel, types, objects) in (
                ("moves tiles of BFloat16 on the stream shared by the cores of a column", dense, (BFloat16, Float32, BFloat16), streams.chunks),
                ("a tile is a whole number of objects", dense, streams.eltypes, (1500, 256, 512)),
                ("the header of a stage is 32-bit words", bytes, (Int8, Int8, Int8), (6, 64, 64)),
            )
            @test occursin(problem, kernel_error(() -> IRON.core_plan(kernel, IRON.CoreStreams(types, objects))))
        end
        # A core finds its kernels by the keys of their plans: one for each kernel, its sizes and its streams.
        copies(tiles, n) = IRON.core_plan(analyzed(TileKernels.copy_columns!, F(2), F(2), C(tiles)), IRON.CoreStreams((Float32, Float32, Float32), (n, 16, 64)))
        @test allunique([plan.key; [copies(tiles, n).key for (tiles, n) in (((16, 4), 32), ((16, 4), 64), ((32, 2), 64))]])
    end

    @testset "where the tiles of a core are" begin
        in_order(plan, list) = (layout = IRON.CodeLayout(plan.kernel.ir); sort!(collect(list); by = p -> IRON.position_of(layout, first(p))))
        line(plan, op) = parse(Int, last(split(IRON.kernel_line(plan.kernel.ir, op), ":"))) - TileKernels.MIXED_LINE
        plan = core_plan(analyzed(TileKernels.mixed!, F(2), F(2), F(2), Int, C((16, 4))))
        # `a` is copied, as `b` arrives on the same stream before the last use of `a`. The object of
        # `c` and that of `b` are given back after `u`, which is the last to be computed from them.
        @test [(l.slot, l.hold > 0) for (_, l) in in_order(plan, plan.loads)] == [(1, true), (2, false), (1, false)]
        @test [(line(plan, op), sort(slots)) for (op, slots) in in_order(plan, plan.releases)] == [(12, [1, 2])]
        # `r` is stored in one branch only, so it has a buffer, and so has `u`, which is not stored.
        # The two share it, and `a`, which the next iteration reads, has one of its own.
        @test [(line(plan, op), n > 0) for (op, n) in in_order(plan, plan.tiles)] == [(6, true), (10, false), (12, true), (13, false)]
        @test [s.bound for (_, s) in in_order(plan, plan.stores)] == [false, true, true]
        @test length(plan.scratch) == 3 && plan.buffer == [1, 2, 2]
        # A tile is not made in the object of its store if another store comes in between, or if it
        # is used after the store.
        plan = core_plan(analyzed(TileKernels.crossed!, F(2), F(2), C((16, 4))))
        @test [s.bound for (_, s) in in_order(plan, plan.stores)] == [false, false, true] && plan.buffer == [1, 2]
        # `ifelse` gives either tile, so neither object is given back before the last use of what it gives.
        plan = core_plan(analyzed(TileKernels.picked!, F(2), F(2), F(2), Int, C((16, 4))))
        @test all(l -> l.hold > 0, values(plan.loads)) && allunique(plan.buffer) && isempty(plan.releases)
    end

    @testset "what a header holds" begin
        words = [IRON.field_word(typeof(x), x, sin) for x in (1.5f0, 0xffffffff, -3, true)]
        @test words == Int32[reinterpret(Int32, 1.5f0), -1, -3, 1]
        @test occursin("a core is sent 32-bit integers", kernel_error(() -> IRON.field_word(Int, 2^40, sin)))
    end

    @testset "broadcasts" begin
        broadcast_of(f, T, shape = (64, 16); O = T) = analyzed(TileKernels.broadcast_of!, A(2, O), A(2, T), A(2, T), C(f), C(shape))
        # The lanes of the vectors of a broadcast, all the same but where a function computes 32 in halves.
        function lanes(kernel; pick = only)
            found = Set{Int}()
            IRON.RegionIR.walk(kernel.ir) do op
                for result in IRON.RegionIR.results(kernel.ir, op)
                    V = IRON.RegionIR.type(kernel.ir, result)
                    V isa DataType && V <: IRON.Vec && push!(found, IRON.lanes(V))
                end
            end
            return pick(found)
        end
        # As many as fill a register with the widest element type, which may be that of the result.
        @test [lanes(broadcast_of(TileKernels.relu_sum, T)) for T in (Int8, Int16, BFloat16, Float32, Int32)] == [64, 32, 32, 16, 16]
        @test lanes(broadcast_of(TileKernels.narrowed_sum, Int32; O = Int8)) == 16
        @test lanes(broadcast_of(TileKernels.exp_quotient, BFloat16); pick = maximum) == 32
        # Not more than the rows of the tile are a multiple of.
        @test [lanes(broadcast_of(TileKernels.relu_sum, T, (rows, 16))) for (T, rows) in ((Int8, 32), (Int8, 48), (BFloat16, 16))] == [32, 16, 16]
        # A function with a method for 16 lanes only is applied to 16.
        @test lanes(broadcast_of(TileKernels.doubled16, Int8)) == 16
        # `Float32` bounds of `BFloat16` elements: 32 lanes at a time, and not the 16 of a `Float32`.
        bounded(a, b) = clamp.(a, -1.005f0, 1.01171875f0) .+ b
        code = core_code(broadcast_of(bounded, BFloat16, (64, 1)))
        @test occursin("vector<32xbf16>", code) && !occursin("vector<16xbf16>", code)
        # A number takes the element type of the tile it is with, so no tile of a wider type is made,
        # also where operators have no dot.
        made(p) = unique(IRON.RegionIR.type(p.kernel.ir, IRON.RegionIR.result(p.kernel.ir, op)) for op in keys(p.tiles))
        for (f, T) in (((a, b) -> (a .* 2.0f0 .+ 1.0) .* (0.5 .* 4) .- b, BFloat16), ((a, b) -> a .* 2 .+ b, Int32), ((a, b) -> a .^ 2 .+ b, Int32), (TileKernels.without_dots, Float32))
            @test made(core_plan(broadcast_of(f, T))) == [Tile{T, Tuple{64, 16}}]
        end
        roots(a, b) = nt.rsqrt.(convert(nt.Tile{Float32}, a)) .+ fill!(ones(Float32, 64, 16), 2)
        @test occursin("math.rsqrt", core_code(broadcast_of(roots, Int32; O = Float32)))
        message = kernel_error(() -> broadcast_of((a, b) -> a .+ reshape(b, 32, 32), Float32))
        @test occursin(r"tiles of \(64, 16\), \(32, 32\) do not broadcast to one shape.*tile\.jl:\d+"s, message)
        @test occursin("has 24 rows, which is no multiple of that", kernel_error(() -> broadcast_of((a, b) -> a .+ b, Float32, (24, 1))))
    end

    @testset "shapes of tiles" begin
        applied(f) = core_plan(analyzed(TileKernels.applied_to!, F(2), F(2), C(f), C((16, 4))))
        # Tiles of other sizes would be read or written past their end.
        for (problem, f) in (
                ("a broadcast that gives a tile of (32, 2) is stored in one of (16, 4)", t -> (zeros(Float32, 16, 4) .= reshape(t, 32, 2) .+ 1)),
                ("`copyto!` of a tile of 64 elements to one of 32", t -> copyto!(zeros(Float32, 16, 2), t)),
                ("a tile of (16, 4) has 64 elements, and one of (5, 5) has 25", t -> reshape(t, 5, 5)),
            )
            @test occursin(problem, kernel_error(() -> applied(f)))
        end
        # These fit. Sizes may be integers of any type.
        for f in (t -> t .+ zeros(Float32, Int32(16), 4), t -> copyto!(fill(1.0f0, 16, 4), t), t -> reshape(reshape(t, 32, :), 16, 4))
            @test only(values(applied(f).stores)).objects == 1
        end
        # Three dimensions, with a number for each image, which is a column of the loop.
        by_image(per) = analyzed(TileKernels.by_image!, F(3), F(3), F(3), C((32, 4, 2)), C(per))
        plan = core_plan(by_image((1, 1, 2)))
        @test only(values(plan.stores)).bound && plan.scratch == [Tile{Float32, Tuple{32, 4, 2}}]
        @test occursin("`reshape` them", kernel_error(() -> by_image((1, 4, 1))))
    end

    @testset "a tile filled with a value that is computed" begin
        # Vectors, also for one and a half registers.
        code(T, tiles) = core_code(analyzed(TileKernels.filled_with!, A(2, T), A(2, T), C(tiles)))
        for (T, tiles) in ((BFloat16, (48, 1)), (Float32, (16, 4)))
            text = code(T, tiles)
            # The one store of an element is that of the header of the stage.
            @test occursin("broadcast", text) && count("memref.store", text) == 1
        end
        @test count("memref.store", code(Float32, (4, 1))) > 1
    end

    @testset "constants and the numbers of a grid point" begin
        # A core is not sent what is a constant.
        @test isempty(core_plan(analyzed(TileKernels.one_block!, F(2), F(2), C((16, 4, 1)))).fields)
        # A literal makes an `Int` of a grid number, whose division a core computes in 32 bits where the sum
        # always fits them: up to both ends of `UInt32` and `Int32`, and not one further.
        for (f, division) in (
                (n -> (n - 1) ÷ 7) => "divui i32", (n -> (n + 2147483648) % 7) => "remui i32", (n -> (n - 2147483649) ÷ 7) => "divsi i32",
                (n -> (n + 2147483649) % 7) => "remsi index", (n -> (n - 2147483650) ÷ 7) => "divsi index",
            )
            code = core_code(analyzed(TileKernels.divided_number!, A(2, Int32), A(2, Int32), C(f)))
            @test unique(join(m.captures, " ") for m in eachmatch(r"arith\.((?:div|rem)[us]i) .* : (i32|index)", code)) == [division]
        end
        code = core_code(analyzed(TileKernels.infinite!, F(2), F(2), C(TileKernels.INFINITE)))
        @test occursin("0xFF800000", code) && occursin("0x7F800000", code)
    end

    @testset "the transfers of a launch" begin
        dealt(grid) = [(s.column, s.base, s.count) for s in IRON.column_rounds(grid)]
        # The last column ends with the grid, and computes three points that the one before it has too.
        @test dealt((13,)) == [(1, 0, 1), (2, 4, 1), (3, 8, 1), (4, 9, 1)]
        @test dealt((4, 11)) == [(1, 0, 2), (2, 2, 2), (3, 4, 2), (4, 6, 1), (5, 7, 1), (6, 8, 1), (7, 9, 1), (8, 10, 1)]
        @test occursin("has 4 points, one for each core", kernel_error(() -> IRON.column_rounds((3, 5))))
        @test occursin("at least 4 points", kernel_error(() -> IRON.column_rounds((3,))))

        # The elements that the transfers of a column move, one after the other, against the tiles that its
        # cores load and store in turn: as (host buffer, element), with 0 for what fills up an object.
        for (f, types, tiles, sizes, grids) in (
                    (TileKernels.copy_columns!, (A(2), A(2)), (64, 16), ((64, 2080), (64, 2080)), ((4,), (13,), (130,))),
                    (TileKernels.blocks!, (A(2), A(2)), (16, 8), ((64, 88), (64, 88)), ((4, 11),)),
                    (TileKernels.stepped!, (A(2), A(2)), (16, 8), ((192, 80), (192, 80)), ((10,),)),
                    (TileKernels.dense_columns!, (F(2), F(2), F(2), F(1)), (32, 16, 64), ((96, 640), (96, 64), (64, 640), (96,)), ((16,), (40,))),
                    (TileKernels.crossed!, (F(2), F(2)), (16, 4), ((48, 80), (16, 80)), ((20,), (13,))),
                    (TileKernels.turns!, (A(2), A(2), A(2)), (16, 8), ((32, 64), (32, 64), (16, 64)), ((8,),)),
                    (TileKernels.narrow!, (A(2, Int8), A(2, Int8), F(2)), (16, 8), ((64, 64), (64, 64), (16, 64)), ((8,),)),
                ), grid in grids
            kernel = analyzed(f, types..., C(tiles))
            design = IRON.TileDesign([kernel])
            plan = IRON.plan_launch(kernel; sizes, grid)
            arrays = eachindex(sizes)
            stage = IRON.StageLaunch(1, plan, Dict(a => a for a in arrays), Dict(a => 0 for a in arrays))
            lengths = [collect(Int, map(prod, sizes)); zeros(Int, 15 - length(sizes)); 2^20]
            for rounds in IRON.column_rounds(grid), slot in 1:3
                parts, times = IRON.stream_parts(IRON.ColumnContext(design, stage, rounds, lengths, 0), slot)
                moved = repeat([(b, b == 16 ? 0 : e) for (b, p) in parts for e in IRON.positions(p)], times)
                wanted = Tuple{Int, Int}[]
                # All tiles of a stream are in the same loop, or in none.
                nodes = [m for m in plan.mappings if IRON.access_slot(m.access) == slot]
                for t in 0:(rounds.count - 1), i in 0:(isempty(nodes) ? -1 : prod(first(nodes).trips) - 1), m in nodes, r in 1:(slot == 2 ? 1 : 4)
                    a = m.access
                    values = merge(IRON.round_point(grid, rounds, r, t), Dict(counter(l) => i for l in a.loops))
                    whole = LinearIndices(m.dims)
                    corner = IRON.tile_corner(m, merge(m.values, values))
                    append!(wanted, [(a.arg, whole[i] - 1) for i in CartesianIndices(Tuple(range(c + 1; length = n) for (c, n) in zip(corner, a.shape)))])
                    bytes = design.streams.chunks[slot] * sizeof(design.streams.eltypes[slot]) - IRON.tile_bytes(a)
                    append!(wanted, fill((16, 0), bytes ÷ sizeof(design.streams.eltypes[1])))
                end
                # A tile may be filled up with the elements after it.
                @test length(moved) == length(wanted) && all(((m, w),) -> m == w || w[1] == 16, zip(moved, wanted))
            end
        end

        # The header of each core, as it reads it: the objects of four cores take turns on the stream of a column.
        kernel = analyzed(TileKernels.scale!, F(2), F(2), Float32, C((16, 4)))
        design = IRON.TileDesign([analyzed(TileKernels.copy_columns!, F(2), F(2), C((16, 4))), kernel])
        sizes = ((64, 52), (64, 52))
        stage(grid) = IRON.StageLaunch(2, IRON.plan_launch(kernel; sizes, grid), Dict(1 => 1, 2 => 2), Dict(1 => 0, 2 => 0))
        words, floats = IRON.header_words(design, [stage((13,)), stage((4,))])
        objects = reshape(words[1:(2 * 8 * IRON.header_elements(design))], design.streams.chunks[1], 4, :, 8, 2)
        # Kind, rounds, the first point and its step, the same for the second axis, whether the loop runs and
        # its iterations, and `s`, which each run of the launch fills in.
        for (c, base) in ((1, 0), (4, 9)), r in 1:4
            header = vec(objects[:, r, :, c, 1])
            @test header[1:9] == [2, 1, base + r, 4, 1, 0, 1, 4, 0]
        end
        @test objects[1:6, 2, 1, 1, 2] == [2, 1, 2, 4, 1, 0] && all(iszero, objects[:, :, :, 2, 2])
        @test length.(only.(floats)) == [16, 4] && all(iszero, words[only(floats[1])])

        # Both stages in one sequence, for which the design need not be made again.
        types, lengths = fill!(Vector{Type}(undef, 16), Float32), fill(64 * 52, 16)
        lengths[16] = IRON.header_layout(design, 2).length
        launch(stages...; lengths = lengths) = IRON.launch_program(design, collect(stages), lengths, types; stack = IRON.bank_stack(design))
        program = launch(stage((13,)), stage((4,)))
        @test occursin("runtime_sequence", IRON.generate_sequence(program))
        # The second kernel copies a tile of its stream's element type, and one of another type as its bits.
        kernels = [kernel, analyzed(TileKernels.narrow!, A(2, Int8), A(2, Int8), F(2), C((16, 8)))]
        @test count("aie.core", generate_mlir(IRON.canonical_program(IRON.TileDesign(kernels)))) == 32

        # What a launch cannot do yet.
        problem(f, types, sizes, grid) = kernel_error() do
            kernel = analyzed(f, types..., C((16, 8)))
            design = IRON.TileDesign([kernel])
            stage = IRON.StageLaunch(1, IRON.plan_launch(kernel; sizes, grid), Dict(a => a for a in eachindex(sizes)), Dict(a => 0 for a in eachindex(sizes)))
            lengths = [collect(Int, map(prod, sizes)); zeros(Int, 15 - length(sizes)); IRON.header_layout(design, 1).length]
            IRON.launch_program(design, [stage], lengths, fill!(Vector{Type}(undef, 16), Int32); stack = 2048)
        end
        two, three = (A(2), A(2)), (A(2), A(2), A(2))
        @test problem(TileKernels.copy_columns!, two, ((64, 64), (64, 64)), (8,)) == ""
        @test occursin("tiles past the end of its array, which is 64 x 60", problem(TileKernels.copy_columns!, two, ((64, 60), (64, 60)), (8,)))
        @test occursin("at most 16 are possible", problem(TileKernels.turns!, three, ((320, 64), (320, 64), (160, 64)), (8,)))
        @test occursin("bytes of its 65536: ", kernel_error(() -> IRON.TileDesign([analyzed(TileKernels.copy_columns!, two..., C((128, 64)))])))
    end

    @testset "`@npu` and `@tile` without a device" begin
        host(T, dims...) = NPUArray{T, length(dims)}(nothing, zeros(T, dims))
        x, y, tiles = host(Float32, 64, 64), host(Float32, 64, 64), nt.Constant((16, 4))
        scale!, copy! = TileKernels.scale!, TileKernels.copy_columns!
        problem(f) = kernel_error(f)
        # A kernel with tile sizes and a grid by default, which the call may leave out.
        nt.default_tiles(::typeof(copy!), y, x) = (size(x, 1), 16)
        nt.default_grid(::typeof(copy!), y, x, tiles) = (size(x, 2) ÷ tiles[][2],)
        call = IRON.tile_call(copy!, (y, x))
        @test call.args === (y, x, nt.Constant((64, 16))) && call.grid == (4,)
        @test occursin("has no grid by default", problem(() -> IRON.program_stages(() -> @tile scale!(y, x, 2.0f0, tiles))))
        @test_throws "launch a tile kernel with `grid" @npu scale!(y, x, 2.0f0, tiles)

        # A program is run on the host, and its stages are launched when it returns.
        program(then) = function ()
            @tile grid = (16,) scale!(y, x, 2.0f0, tiles)
            then()
            return 7
        end
        calls, result = IRON.program_stages(program(Returns(nothing)))
        @test result == 7 && only(calls).grid == (16,) && only(calls).args === (y, x, 2.0f0, tiles)
        other = IRON.CompiledProgram(Program(npu2, Runtime(), Type[Tile{Float32, Tuple{64, 64}}]), UInt8[], UInt32[])
        # Nothing else is launched in it, before its first stage either, and no array of a stage is used on the host.
        @test occursin("launches nothing by itself", problem(() -> @npu program(() -> @npu grid = (16,) scale!(y, x, 2.0f0, tiles))()))
        @test occursin("launches nothing by itself", problem(() -> IRON.program_stages(() -> IRON.run!(other, y))))
        @test occursin("launches nothing by itself", problem(() -> IRON.program_stages(() -> nt.design(program(Returns(nothing))))))
        @test occursin("an array of a stage it has called", problem(() -> IRON.program_stages(program(() -> Array(reshape(y, 32, 128))))))
        @test IRON.PROGRAM[] === nothing
        @test occursin("has no stage", problem(() -> @npu Returns(1)(y)))
        @test occursin("to launch", problem(() -> @tile grid = (16,) scale!(y, x, 2.0f0, tiles)))
        # Nor by a task of it that is still there after it has returned, which is like any other then.
        ready = Channel{Nothing}(1)
        later(f) = (task = last(IRON.program_stages(() -> (@tile(grid = (16,), scale!(y, x, 2.0f0, tiles)); Threads.@spawn (take!(ready); f())))); put!(ready, nothing); fetch(task))
        @test occursin("in a task of a program that has returned", later(() -> problem(() -> @tile grid = (16,) scale!(y, x, 2.0f0, tiles))))
        @test later(() -> Array(y)) == y.data
        @test occursin("argument 3 of the tile kernel `scale!` is a Float64", problem(() -> IRON.program_stages(() -> @tile grid = (16,) scale!(y, x, 2.0, tiles))))
        @test occursin("leave out `grid`", problem(() -> @npu grid = (16,) program(Returns(nothing))()))
        arrays!(y, x) = (@tile grid = (16,) scale!(y, x, 2.0f0, tiles); nothing)
        @test occursin("is launched without `grid`", problem(() -> @npu grid = (16,) arrays!(y, x)))
        @test_throws "takes the options `grid = ...`, `design = ...`" @macroexpand @npu tiles = 3 scale!(y, x)
        @test_throws "without keyword arguments" @macroexpand @npu scale!(y, x; s = 2)

        # A launch that its design cannot run is an error before the design is built.
        short() = @npu grid = (16,) scale!(y, host(Float32, 64, 62), 2.0f0, tiles)
        @test occursin("tiles past the end", problem(short))
        integers, numbers! = (host(Int32, 64, 64), host(Int32, 64, 64)), TileKernels.numbers!
        number(n) = @npu grid = (4,) numbers!(integers..., Int32(1), (; n, on = true), 0x0001, tiles)
        @test occursin("as `Int32(n)` does", problem(() -> number(2^40)))
        # What `@fuse` has collected is launched first: here a product that cannot be.
        product() = IRON.mul!(host(Int32, 512, 1024), host(BFloat16, 512, 128), host(BFloat16, 128, 1024))
        @test_throws "stored as Float32" IRON.fusing(() -> (product(); short()))
        @test occursin("launches nothing by itself", problem(() -> IRON.fusing(() -> IRON.program_stages(product))))

        # The header of a launch: an integer that the host computes, and two `Float32`s of which the cores choose one.
        function parts(f, args...)
            call = IRON.tile_call(f, args; grid = (4,))
            kernel = IRON.called_kernel(call)
            stage = IRON.TileStage(kernel, (4,), Integer[a for a in call.args if a isa Integer], [1, 2])
            return IRON.launch_parts(IRON.TileDesign([kernel]), [stage], IRON.array_arguments(call), [1, 2])
        end
        @test 7777 in parts(numbers!, integers..., Int32(1), (; n = 7777, on = true), 0x0001, tiles).header
        @test map(length, only(parts(TileKernels.chosen!, y, x, true, 2.0f0, 3.0f0, tiles).floats)) == [4, 4]

        # The arrays of a launch: one for an array and its `reshape` to the same size, and not too many.
        arrays(xs...) = IRON.launch_arrays([IRON.TileCall(copy!, xs, (4,))])
        @test length(arrays(x, reshape(x, :, 64), y)) == 2 && length(arrays(x, reshape(x, 32, 128))) == 2
        part = NPUArray{Float32, 2}(nothing, unsafe_wrap(Array, pointer(x.data) + 64, (64, 63)))
        @test_throws "overlaps in part" arrays(x, part)
        @test occursin("at most 15 are possible", problem(() -> arrays((host(Int32, 4) for _ in 1:16)...)))
    end

    @testset "the language on the host" begin
        x = NPUArray{Int32, 2}(nothing, zeros(Int32, 64, 64))
        for (name, call) in ("nt.bid" => () -> nt.bid(1), "nt.load" => () -> nt.load(x; index = (1, 1), shape = (32, 16)), "nt.eachtile" => () -> nt.eachtile(x, (32, 16)))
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
            return leaves, IRON.called_kernel(IRON.TileCall(g, leaves, (1,)))
        end
        apart = TileKernels.layer!
        @test IRON.flat_arguments(apart, (y, W, Int32(2), true, tiles)) === (apart, (y, W, Int32(2), true, tiles))
        layer = TileKernels.Layer(W, b, 2.0f0, f, Int32(2), true)
        leaves, kernel = flat(TileKernels.struct_layer!, y, layer, x, tiles)
        # The leaves are the arguments, and the arrays are the kernel's.
        @test leaves === (y, W, b, 2.0f0, Int32(2), true, x, tiles) && kernel.arrays == [1, 2, 3, 7] && kernel.integers == [5, 6]
        @test accesses(kernel) == [(:load, 3, [32]), (:load, 2, [32, 16]), (:load, 7, [32, 16]), (:store, 1, [32, 16])]
        @test string(kernel.f) == string(TileKernels.struct_layer!) == repr("text/plain", kernel.f)
        # Integers in a struct are known when a launch starts.
        plan(parts, on) = IRON.plan_launch(kernel; sizes = [(64, 64), (64, 64), (64,), (64, 64)], grid = (4,), integers = (Int32(parts), on))
        @test plan(2, true).mappings[1].trips == [2] && length(plan(2, false).mappings) == 3 && isempty(plan(0, true).mappings)
        @test IRON.argument_names(kernel.f, kernel.argtypes) == ["y", "l.W", "l.b", "l.scale", "l.parts", "l.on", "x", "tiles"]
        leaves, kernel = flat(TileKernels.tuple_layer!, y, (; W, rest = (b, (2.0f0, Int32(2)))), x, tiles)
        @test leaves === (y, W, b, 2.0f0, Int32(2), x, tiles) && IRON.argument_names(kernel.f, kernel.argtypes)[3:5] == ["l.rest[1]", "l.rest[2][1]", "l.rest[2][2]"]
        # A function that captures values is one kernel for every value.
        further = [flat(TileKernels.applied!, y, x, TileKernels.further_on(n), tiles) for n in (1, 2)]
        @test further[1][2].f === further[2][2].f && [leaves[3] for (leaves, _) in further] == [1, 2]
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
        @test occursin("the field `[1]` is the integer 18446744073709551615, and an `Int` does not hold it", problem((typemax(UInt64), W)))
        @test occursin("the field `n` can hold any `Integer`", problem(TileKernels.AnyInteger(1)))
    end
end
