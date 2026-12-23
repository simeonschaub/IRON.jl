# Loads that the compiler moves out of loops (`src/tile/motion.jl`): what moves,
# what stays and why, and, on a machine with an NPU, that the results are those
# of the kernel as it is written.
#
#     julia --project=test test/tile_motion.jl

using IRON
import IRON.NPUTile as nt
import RegionIR
using BFloat16s: BFloat16
using Microfloats: Microfloats
using Random: Xoshiro
using Test

module MovedLoads
    using IRON
    import IRON.NPUTile as nt
    using BFloat16s: BFloat16

    # A dense layer that loads its tile of `x` for every tile of rows of `W`.
    function naive!(y, W, x, ::Type{S}, tiles) where {S}
        tm, tn, K = tiles
        j = nt.bid(1)
        for i in 1:nt.num_tiles(W, 1, (tm, K))
            xs = nt.load(x, (1, j), (K, tn))
            nt.store(y, (i, j), muladd(nt.load(W, (i, 1), (tm, K)), xs, zeros(S, tm, tn)))
        end
        return nothing
    end
    # The same with the load where it is moved to.
    function by_hand!(y, W, x, ::Type{S}, tiles) where {S}
        tm, tn, K = tiles
        j = nt.bid(1)
        xs = nt.load(x, (1, j), (K, tn))
        for i in 1:nt.num_tiles(W, 1, (tm, K))
            nt.store(y, (i, j), muladd(nt.load(W, (i, 1), (tm, K)), xs, zeros(S, tm, tn)))
        end
        return nothing
    end

    # `parts` times a product: the tile of the weights is that of every
    # iteration, and the loop carries the sums.
    function repeated!(y, W, x, parts::Int, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        acc = zeros(Float32, tm, tn)
        for _ in 1:parts
            acc = muladd(nt.load(W, (1, 1), (tm, K)), nt.load(x, (1, j), (K, tn)), acc)
        end
        nt.store(y, (1, j), acc)
        return nothing
    end

    # A tile of `x` and one of `w`, which the loop steps along, and what is
    # done with the first: `how`, a constant, says what.
    function used!(y, w, x, how, tiles)
        M, tn = tiles
        j = nt.bid(1)
        for i in 1:nt.num_tiles(w, 1, (M, tn))
            xs = nt.load(x, (1, j), (M, tn))
            ws = nt.load(w, (i, 1), (M, tn))
            nt.store(y, (i, j), use(Val(how), xs, ws))
        end
        return nothing
    end
    @inline use(::Val{:read}, xs, ws) = xs .+ ws
    @inline use(::Val{:copied}, xs, ws) = copyto!(zeros(Float32, size(xs)...), xs) .+ ws
    @inline use(::Val{:part}, xs, ws) = nt.insert(ws, (1, 1), nt.extract(xs, (1, 1), (size(xs, 1), 8)))
    @inline use(::Val{:element}, xs, ws) = (xs[1, 1] = 2.0f0; xs .+ ws)
    @inline use(::Val{:broadcast}, xs, ws) = (xs .= xs .+ ws; xs)
    @inline function use(::Val{:view}, xs, ws)
        flat = reshape(xs, length(xs))
        flat[1] = 2.0f0
        return xs .+ ws
    end
    @inline use(::Val{:inserted}, xs, ws) = nt.insert(xs, (1, 1), nt.extract(ws, (1, 1), (size(xs, 1), 8)))
    @inline function use(::Val{:carried}, xs, ws)
        acc = xs
        for _ in 1:3
            acc = acc .+ ws
        end
        return acc
    end

    # A load of the array that the kernel stores into.
    function stored!(x, w, tiles)
        M, tn = tiles
        j = nt.bid(1)
        for i in 1:nt.num_tiles(w, 1, (M, tn))
            nt.store(x, (i + 1, j), nt.load(x, (1, j), (M, tn)) .+ nt.load(w, (i, 1), (M, tn)))
        end
        return nothing
    end

    # Two loads on the stream of a core's own grid points.
    function two_own!(y, w, x, z, tiles)
        M, tn = tiles
        j = nt.bid(1)
        for i in 1:nt.num_tiles(w, 1, (M, tn))
            xs, zs = nt.load(x, (1, j), (M, tn)), nt.load(z, (1, j), (M, tn))
            nt.store(y, (i, j), xs .+ zs .+ nt.load(w, (i, 1), (M, tn)))
        end
        return nothing
    end

    # Loops in loops: `P`, a constant, is the iterations of the inner one, or
    # `nothing` for as many as `w` has tiles of columns. `which` says what the
    # tile of `x` depends on.
    function nested!(y, w, x, which, P, tiles)
        M, tn = tiles
        j = nt.bid(1)
        for i in 1:nt.num_tiles(w, 1, (M, tn))
            acc = zeros(Float32, M, tn)
            for p in 1:(P === nothing ? nt.num_tiles(w, 2, (M, tn)) : P)
                xs = nt.load(x, (which === :outer ? i : 1, j), (M, tn))
                acc = acc .+ xs .+ nt.load(w, (i, p), (M, tn))
            end
            nt.store(y, (i, j), acc)
        end
        return nothing
    end

    # A load under a condition that a launch knows, in a loop of `n` iterations.
    function counted!(y, w, x, n::Int, flag::Int, tiles)
        M, tn = tiles
        j = nt.bid(1)
        for i in 1:n
            ws = nt.load(w, (i, 1), (M, tn))
            if flag > 0
                nt.store(y, (i, j), ws .+ nt.load(x, (1, j), (M, tn)))
            else
                nt.store(y, (i, j), ws .+ 1.0f0)
            end
        end
        return nothing
    end
    function counted_all!(y, w, x, n::Int, tiles)
        M, tn = tiles
        j = nt.bid(1)
        for i in 1:n
            nt.store(y, (i, j), nt.load(w, (i, 1), (M, tn)) .+ nt.load(x, (1, j), (M, tn)))
        end
        return nothing
    end

    # A grid of two axes: the tile of `x` is that of a column of cores.
    function two_axes!(y, w, x, n::Int, tiles)
        M, tn = tiles
        acc = zeros(Float32, M, tn)
        for i in 1:n
            acc = acc .+ nt.load(x, (1, nt.bid(2)), (M, tn)) .+ nt.load(w, (i, nt.bid(1)), (M, tn))
        end
        nt.store(y, (nt.bid(1), nt.bid(2)), acc)
        return nothing
    end

    # Tiles of `nt.eachtile`, with an index that is computed in the loop.
    function each!(y, w, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        columns = nt.eachtile(x, (M, tn); step = (M, 1))
        for i in 1:nt.num_tiles(w, 1, (M, tn))
            xs = nt.load(columns, (1, tn * (j - 1) + 1))
            nt.store(y, (i, j), xs .+ nt.load(w, (i, 1), (M, tn)))
        end
        return nothing
    end

    # Weights in low precision: their tile is the same for every part of `x`.
    function low!(y, W, x, tiles)
        tm, tn, Kp = tiles
        j = nt.bid(1)
        acc = zeros(Float32, tm, tn)
        for p in 1:nt.num_tiles(x, 1, (Kp, tn))
            w = nt.load(W, (1, 1), (tm, Kp); edge = (:overlap, :pad))
            acc = muladd(w, nt.load(x, (p, j), (Kp, tn); edge = (:pad, :overlap)), acc)
        end
        nt.store(y, (1, j), acc; edge = :overlap)
        return nothing
    end

    # The same tile loaded twice, the second changed or not, and one that is not used.
    function twice!(y, x, change, tiles)
        at = (1, nt.bid(1))
        a, b = nt.load(x, at, tiles), nt.load(x, at, tiles)
        nt.load(x, at, tiles)
        change && (b[1, 1] = 2.0f0)
        nt.store(y, at, a .+ b)
        return nothing
    end
end

@testset "loads moved out of loops" begin
    A(n, T = Float32) = nt.TileArray{T, n}
    C(x) = typeof(nt.Constant(x))
    host(a) = NPUArray{eltype(a), ndims(a)}(nothing, collect(a))
    # What became of the loads of a kernel, in the order they are made: the
    # argument, the loops around it, and the loops it left or why it stays.
    function loads(f, T; distinct = true)
        kernel = IRON.tile_kernel(f, T; distinct)
        return [(a.arg, a.loops, get(kernel.moved, a.op, get(kernel.stays, a.op, nothing))) for a in kernel.accesses if a.kind === :load]
    end
    tiles = C((32, 16))

    @testset "a load that is only read" begin
        for (T, S, K) in ((BFloat16, Float32, 128), (Int8, Int32, 64))
            types = Tuple{A(2, S), A(2, T), A(2, T), Type{S}, C((32, 16, K))}
            moved, by_hand = IRON.tile_kernel(MovedLoads.naive!, types), IRON.tile_kernel(MovedLoads.by_hand!, types)
            x, w, y = moved.accesses
            @test (x.arg, x.loops, w.arg, w.loops, y.loops) == (3, [], 2, [1], [1])
            @test moved.moved == Dict(x.op => [1]) && isempty(moved.stays) && moved.apart == [(3, 1)]
            @test isempty(by_hand.moved) && isempty(by_hand.stays) && isempty(by_hand.apart)
            # The streams, the buffers and the transfers are those of the kernel moved by hand.
            same(a, b) = (a.kind, a.arg, a.shape, a.loops, string.(a.index)) == (b.kind, b.arg, b.shape, b.loops, string.(b.index))
            @test all(splat(same), zip(moved.accesses, by_hand.accesses))
            designs = map(IRON.kernel_design, (moved, by_hand))
            @test designs[1].streams == designs[2].streams && designs[1].pool == designs[2].pool
            @test only(designs[1].plans).loads[x.op].hold == 0
            sizes = [(96, 64), (96, K), (K, 64)]
            plans = [IRON.plan_launch(k; sizes, grid = (4,)) for k in (moved, by_hand)]
            told(plan) = [sprint(IRON.describe_mapping, m, "a") for m in plan.mappings]
            @test told(plans[1]) == told(plans[2]) && !any(contains("the same tile"), told(plans[1]))
            # As it is written, the tile is sent for every iteration, and kept in a buffer.
            written = IRON.tile_kernel(MovedLoads.naive!, types; distinct = false)
            @test isempty(written.moved) && first(written.accesses).loops == [1]
            @test any(contains("the same tile 3 times in loop 1"), told(IRON.plan_launch(written; sizes, grid = (4,))))
            @test sum(sizeof, IRON.kernel_design(written).pool; init = 0) >= sum(sizeof, designs[1].pool; init = 0)
        end
        # A copy of the tile, a part of it, and what a broadcast computes from it.
        for how in (:read, :copied, :part)
            @test loads(MovedLoads.used!, Tuple{A(2), A(2), A(2), C(how), tiles}) == [(3, [], [1]), (2, [1], nothing)]
        end
        # Both loads of a loop, each on a stream of its own, and a loop that is left without any.
        repeated = IRON.tile_kernel(MovedLoads.repeated!, Tuple{A(2), A(2, BFloat16), A(2, BFloat16), Int, C((32, 16, 64))})
        @test [a.loops for a in repeated.accesses] == [[], [], []] && sort!(collect(values(repeated.moved))) == [[1], [1]]
        @test isempty(IRON.plan_launch(repeated; sizes = [(32, 64), (32, 64), (64, 64)], grid = (4,), integers = (3,)).trips)
        @test all(l -> l.hold == 0, values(only(IRON.kernel_design(repeated).plans).loads))
        # Tiles of `nt.eachtile`, whose index is computed in the loop.
        @test loads(MovedLoads.each!, Tuple{A(2), A(2), A(2), tiles}) == [(3, [], [1]), (2, [1], nothing)]
        # A tile in low precision.
        F6 = Microfloats.Float6_E2M3FN
        for T in (Packed{F6}, MX{F6})
            W = QuantizedMatrix{T}(host(parent(IRON.chunk_storage(T, ones(Float32, 64, 96)))), (64, 96))
            call = IRON.tile_call(MovedLoads.low!, (host(zeros(Float32, 64, 40)), W, host(zeros(BFloat16, 96, 40)), nt.Constant((64, 4, 32))); grid = (10,))
            low = IRON.analyzed(call)
            w = first(low.accesses)
            @test w.eltype === T && isempty(w.loops) && low.moved[w.op] == [1] && IRON.access_slot(w) == IRON.SHARED_STREAM
            plan = IRON.plan_launch(low; sizes = map(size, IRON.array_arguments(call)), grid = (10,), integers = IRON.integer_values(call))
            @test plan.trips == Dict(1 => 3) && !occursin("the same tile", sprint(IRON.describe_mapping, first(plan.mappings), "W"))
        end
    end

    @testset "a tile that an iteration changes" begin
        for how in (:element, :broadcast, :view, :inserted, :carried)
            x, w = loads(MovedLoads.used!, Tuple{A(2), A(2), A(2), C(how), tiles})
            @test x[2] == [1] && occursin("an iteration needs a tile of its own", x[3]) && occursin("tile_motion.jl", x[3])
            @test w == (2, [1], nothing)
        end
    end

    @testset "arrays that are stored into" begin
        x, w = loads(MovedLoads.stored!, Tuple{A(2), A(2), tiles})
        @test x == (1, [1], "the kernel stores into its array")
        # Two arguments that are one buffer: the loads are where they are written.
        x, w = loads(MovedLoads.used!, Tuple{A(2), A(2), A(2), C(:read), tiles}; distinct = false)
        @test x[2] == [1] && occursin("share a buffer", x[3])
        y, ws, xs = host(zeros(Float32, 96, 64)), host(zeros(Float32, 96, 16)), host(zeros(Float32, 32, 64))
        call(y, x) = IRON.tile_call(MovedLoads.used!, (y, ws, x, nt.Constant(:read), nt.Constant((32, 16))); grid = (4,))
        apart = IRON.analyzed(call(y, xs))
        @test !isempty(apart.moved) && apart.apart == [(3, 1)]
        y1 = host(zeros(Float32, 32, 64))
        shaped = reshape(y1, 32, 64)
        for one in (IRON.analyzed(call(y1, y1)), IRON.analyzed(call(y1, reshape(y1, 32, 64))), IRON.analyzed(call(reshape(y1, 32, 64), y1)))
            @test isempty(one.moved) && isempty(one.apart) && IRON.kernel_identity(one) != IRON.kernel_identity(apart)
            @test [a.loops for a in one.accesses] == [[1], [1], [1]]
        end
        # A launch tells its arrays apart by identity: an array and its `reshape`
        # are two to it, and such a stage is not one that is computed in place.
        # The kernel of the call is the one with its loads as they are written.
        stage = IRON.TileStage(IRON.analyzed(call(y1, shaped)), call(y1, shaped), NPUArray[y1, ws, shaped])
        @test stage.arrays == [1, 2, 3] && !IRON.in_place(stage.kernel, Dict(zip(stage.kernel.arrays, stage.arrays)))
        @test IRON.in_place(stage.kernel, Dict(1 => 1, 2 => 2, 3 => 1)) && isempty(stage.kernel.moved)
        # A launch is made for the arrays that share a buffer.
        other = host(zeros(Float32, 32, 64))
        mark = IRON.argument_mark(other, NPUArray[y1, other])
        @test IRON.same_mark(mark, other, NPUArray[y1, other]) && !IRON.same_mark(mark, shaped, NPUArray[y1, shaped])
    end

    @testset "loads that stay, and why" begin
        # Two loads on one stream in the loop: the tile of one would need a buffer.
        x, z, w = loads(MovedLoads.two_own!, Tuple{A(2), A(2), A(2), A(2), tiles})
        @test x[2] == z[2] == [1] && all(l -> occursin("could be moved at the price of a buffer of 2048 bytes", l[3]), (x, z))
        # Under a condition.
        w, x = loads(MovedLoads.counted!, Tuple{A(2), A(2), A(2), Int, Int, tiles})
        @test x[2] == [1] && occursin("under a condition", x[3]) && w == (2, [1], nothing)
        # The report says both.
        y, ws, xs = host(zeros(Float32, 96, 64)), host(zeros(Float32, 96, 16)), host(zeros(Float32, 32, 64))
        report(f, args...) = sprint(io -> nt.report(io, f, args...; grid = (4,)))
        moved = report(MovedLoads.used!, y, ws, xs, nt.Constant(:read), nt.Constant((32, 16)))
        @test occursin("moved before loop 1: its tile is the same in every iteration, and is loaded once", moved)
        @test !occursin("the same tile", moved) && !occursin("stays in loop", moved)
        stays = report(MovedLoads.two_own!, y, ws, xs, host(zeros(Float32, 32, 64)), nt.Constant((32, 16)))
        @test count("stays in loop 1, where its tile is the same in every iteration: the load at", stays) == 2
        @test count("the same tile 3 times in loop 1", stays) == 2 && !occursin("moved before", stays)
        shared = report(MovedLoads.used!, xs, host(zeros(Float32, 32, 16)), xs, nt.Constant(:read), nt.Constant((32, 16)))
        @test occursin("stays in loop 1", shared) && occursin("two arrays of the call may share a buffer", shared)
    end

    @testset "loops in loops, and loops that do not run" begin
        nested(which, P) = loads(MovedLoads.nested!, Tuple{A(2), A(2), A(2), C(which), C(P), tiles})
        # Out of both loops, the innermost first, where nothing is between them.
        @test nested(:none, 2) == [(3, [], [2, 1]), (2, [1, 2], nothing)]
        # A tile that depends on the outer loop leaves the inner one.
        @test nested(:outer, 2) == [(3, [1], [2]), (2, [1, 2], nothing)]
        @test nested(:outer, nothing) == [(3, [1], [2]), (2, [1, 2], nothing)]
        # An inner loop that may run no iteration is under a condition, which the load stays under.
        @test nested(:none, nothing) == [(3, [1], [2]), (2, [1, 2], nothing)]
        kernel = IRON.tile_kernel(MovedLoads.nested!, Tuple{A(2), A(2), A(2), C(:none), C(nothing), tiles})
        @test occursin("under a condition", only(values(kernel.stays)))
        # A loop that runs no iteration loads nothing: the load is moved before
        # the loop, under the condition that the loop runs.
        counted = IRON.tile_kernel(MovedLoads.counted_all!, Tuple{A(2), A(2), A(2), Int, tiles})
        @test only(values(counted.moved)) == [1] && only(counted.order) isa IRON.BranchNode
        sizes = [(96, 64), (96, 16), (32, 64)]
        @test isempty(IRON.plan_launch(counted; sizes, grid = (4,), integers = (0,)).mappings)
        @test length(IRON.plan_launch(counted; sizes, grid = (4,), integers = (3,)).mappings) == 3
        # On a grid of two axes, the tile that a column of cores shares.
        x, w = loads(MovedLoads.two_axes!, Tuple{A(2), A(2), A(2), Int, tiles})
        @test x == (3, [], [1]) && w == (2, [1], nothing)
        two = IRON.tile_kernel(MovedLoads.two_axes!, Tuple{A(2), A(2), A(2), Int, tiles})
        @test IRON.access_slot(first(two.accesses)) == IRON.SHARED_STREAM
        @test length(IRON.plan_launch(two; sizes = [(128, 64), (96, 64), (32, 64)], grid = (4, 4), integers = (3,)).mappings) == 3
    end

    @testset "what other passes may do with a load" begin
        # IRON runs no pass but the motion on the code of a kernel after its
        # loads are operations. With the summary of a load, `cse!` makes one of
        # two loads of a tile that is only read, and `dce!` drops one that is
        # not used; neither touches a load whose tile is changed, or any load
        # of a kernel whose arrays may be one.
        count_loads(ir) = (n = Ref(0); RegionIR.walk(op -> n[] += RegionIR.kind(ir, op) == RegionIR.Kind(:nputile, :load), ir); n[])
        code(change; distinct = true) = IRON.tile_kernel_ir(MovedLoads.twice!, Tuple{A(2), A(2), C(change), tiles}; distinct)
        ir = code(false)
        @test count_loads(ir) == 3 && RegionIR.dce!(ir).ops == 1 && count_loads(ir) == 2
        @test RegionIR.cse!(ir) == 1 && count_loads(ir) == 1
        ir = code(true)
        @test RegionIR.dce!(ir).ops == 1 && RegionIR.cse!(ir) == 0 && count_loads(ir) == 2
        ir = code(false; distinct = false)
        @test RegionIR.dce!(ir).ops == 0 && RegionIR.cse!(ir) == 0 && count_loads(ir) == 3
        # The kernel as it is compiled keeps the three loads: three transfers.
        @test length(IRON.tile_kernel(MovedLoads.twice!, Tuple{A(2), A(2), C(false), tiles}).accesses) == 4
    end
end

include("npu_present.jl")

if npu_present()
    @testset "moved loads on the NPU" begin
        quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)
        rng = Xoshiro(11)
        # A dense layer with the load in the loop, moved by the compiler and by hand.
        for (T, S, K) in ((BFloat16, Float32, 128), (Int8, Int32, 72)), (M, N) in ((96, 64), (100, 40))
            W, X = T.(rand(rng, -4:4, M, K)), T.(rand(rng, -4:4, K, N))
            for f in (MovedLoads.naive!, MovedLoads.by_hand!)
                y = NPUArray{S}(undef, M, N)
                quiet(() -> @npu grid = (cld(N, 16),) f(y, NPUArray(W), NPUArray(X), S, nt.Constant((32, 16, K))))
                @test Array(y) == S.(W) * S.(X)
            end
        end
        # A tile that is moved, one that every iteration changes, and one array
        # for the tiles that are loaded and stored.
        W, X = Float32.(rand(rng, -4:4, 96, 16)), Float32.(rand(rng, -4:4, 32, 64))
        want(how) = vcat((X .+ (how === :carried ? 3 : 1) .* repeat(W[rows, :], 1, 4) for rows in (1:32, 33:64, 65:96))...)
        for how in (:read, :carried)
            y = NPUArray{Float32}(undef, 96, 64)
            quiet(() -> @npu grid = (4,) MovedLoads.used!(y, NPUArray(W), NPUArray(X), nt.Constant(how), nt.Constant((32, 16))))
            @test Array(y) == want(how)
        end
        # Loads that leave a loop which carries sums, run 1, 3 and no times.
        W2, X2 = BFloat16.(rand(rng, -4:4, 32, 64)), BFloat16.(rand(rng, -4:4, 64, 64))
        for parts in (1, 3, 0)
            y = NPUArray{Float32}(undef, 32, 64)
            quiet(() -> @npu grid = (4,) MovedLoads.repeated!(y, NPUArray(W2), NPUArray(X2), parts, nt.Constant((32, 16, 64))))
            @test Array(y) == parts .* (Float32.(W2) * Float32.(X2))
        end
        x = NPUArray(X)
        quiet(() -> @npu grid = (4,) MovedLoads.used!(x, NPUArray(W[1:32, :]), x, nt.Constant(:read), nt.Constant((32, 16))))
        @test Array(x) == X .+ repeat(W[1:32, :], 1, 4)
    end
end
