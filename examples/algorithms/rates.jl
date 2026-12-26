# What a core takes for a tile of each example when nothing moves: the kernels
# with their arithmetic repeated `repeats` times on tiles that a core has
# loaded once. The time of a launch grows by the same amount with each repeat,
# and that amount times the clock is the cycles of a core for a tile.
#
#     IRON_RUN=1 julia --project=examples examples/algorithms/rates.jl [lorenz] [nearest] [blur] [fft]

include(joinpath(@__DIR__, "lorenz.jl"))
include(joinpath(@__DIR__, "nearest.jl"))
include(joinpath(@__DIR__, "blur.jl"))
include(joinpath(@__DIR__, "fft.jl"))

# `what` chooses the part of `nearest!` that is repeated: the `:product`, also
# the `:norms` of the points, or `:all` with the search for the smallest.
function nearest_rate!(distance, index, q, p, repeats::Int, what, tiles)
    tq, tp, d = tiles
    j = nt.bid(1)
    qs = nt.load(q, (j, 1), (tq, d))
    q2 = sum(Float32.(qs) .* Float32.(qs); dims = 2)
    minus2q = qs .* -2.0f0
    best = fill(floatmax(Float32), tq, 1)
    where = zeros(Int32, tq, 1)
    ps = nt.load(p, (1, 1), (d, tp))
    dist = zeros(Float32, tq, tp)
    for i in 1:repeats
        if what === :product
            dist = muladd(minus2q, ps, dist)
        else
            p2 = sum(Float32.(ps) .* Float32.(ps); dims = 1)
            dist = muladd(minus2q, ps, dist .+ p2)
        end
        if what === :all
            for c in 1:tp
                column = nt.extract(dist, (1, c), (tq, 1))
                where = ifelse.(column .< best, (tp * (i - 1) + c) % Int32, where)
                best = min.(column, best)
            end
        end
    end
    nt.store(distance, (j, 1), best .+ q2 .+ nt.extract(dist, (1, 1), (tq, 1)))
    nt.store(index, (j, 1), where)
    return nothing
end

# `what` is `:product`, the pass down the columns, or `:all`.
function blur_rate!(y, x, band, weights, scale, repeats::Int, what, tiles)
    tm, tn, km, kn = tiles
    j = nt.bid(1)
    b = nt.load(band, (1, 1), (tm, km))
    t = nt.load(nt.eachtile(x, (km, kn); step = (tm, tn)), (1, j))
    down = zeros(eltype(y) <: Integer ? Int32 : Float32, tm, kn)
    out = zeros(eltype(down), tm, tn)
    for _ in 1:repeats
        down = muladd(b, t, down)
        if what === :all
            out = out .+ along_rows(down, weights, tm, tn)
        end
    end
    nt.store(y, (1, j), scale(out .+ nt.extract(down, (1, 1), (tm, tn))))
    return nothing
end

# The transform of the first signal of a grid point, and then of its result, `repeats` times.
function fft_rate!(y, x, between, roots_long, roots_short, order, repeats::Int, tiles)
    N, per = tiles
    L = N ÷ 16
    j = nt.bid(1)
    tr, ti = reshape(nt.load(between, (1, 1), (1, N)), 16, L), reshape(nt.load(between, (1, 2), (1, N)), 16, L)
    long, short = L ÷ 2 * trailing_zeros(L), 8 * 4
    lr, li = nt.load(roots_long, (1, 1), (1, long)), nt.load(roots_long, (1, 2), (1, long))
    sr, si = nt.load(roots_short, (1, 1), (1, short)), nt.load(roots_short, (1, 2), (1, short))
    columns, rows = nt.load(order, (1, 1), (1, L)), nt.load(order, (1, 2), (1, L))
    column = per * (j - 1) + 1
    xr, xi = reshape(nt.load(x, (1, column), (N, 1)), 16, L), reshape(nt.load(x, (2, column), (N, 1)), 16, L)
    for _ in 1:repeats
        ar, ai = stages_from_natural(xr, xi, lr, li, Val(L))
        br, bi = ar .* tr .- ai .* ti, ar .* ti .+ ai .* tr
        cr, ci = transposed(br, bi, rows, columns)
        dr, di = stages_to_natural(cr, ci, sr, si, Val(16))
        xr, xi = reshape(dr, 16, L), reshape(di, 16, L)
    end
    nt.store(y, (1, column), reshape(xr, N, 1))
    nt.store(y, (2, column), reshape(xi, N, 1))
    return nothing
end

# The cycles of a core for one more repeat of `launch(repeats)`, from the times
# with `few` and with `many` repeats, and the clock.
function cycles_per_repeat(launch, few, many)
    launch(few); launch(many)
    a, b = timed(() -> launch(few); calls = 10, warmup = 0.3), timed(() -> launch(many); calls = 10, warmup = 0.3)
    return 1.0e-3 * (b.min - a.min) / (many - few) * 1.0e6 * b.clock, b.clock
end

function rate(name, launch, few, many; unit, per)
    cycles, clock = cycles_per_repeat(launch, few, many)
    @printf("%-44s %10.0f cycles a tile, %8.2f a %s (%d MHz)\n", name, cycles, cycles / per, unit, clock)
    return flush(stdout)
end

# `which` names the examples to measure.
function rates(which = ("lorenz", "nearest", "blur", "fft"))
    RUN || return println("rates: set IRON_RUN=1 to run them on the NPU")
    rng = Xoshiro(5)
    "lorenz" in which && let tiles = (16, 16), columns = 512
        arrays = [NPUArray(rand(rng, Float32, 16, columns)) for _ in 1:7]
        h = 0.005f0
        launch(n) = @npu grid = (32,) lorenz_rk4!(arrays..., 10.0f0, 8.0f0 / 3, h, h / 2, h / 6, n, nt.Constant(tiles))
        rate("lorenz, 256 trajectories", launch, 100, 600; unit = "step of 16 trajectories", per = 16)
    end
    "nearest" in which && let (tq, tp, d) = (32, 64, 64)
        distance, index = NPUArray{Float32}(undef, 32 * tq, 1), NPUArray{Int32}(undef, 32 * tq, 1)
        q, p = NPUArray(BFloat16.(randn(rng, Float32, 32 * tq, d))), NPUArray(BFloat16.(randn(rng, Float32, d, tp)))
        for what in (:product, :norms, :all)
            launch(n) = @npu grid = (32,) nearest_rate!(distance, index, q, p, n, nt.Constant(what), nt.Constant((tq, tp, d)))
            rate("nearest $what, 32 x 64 pairs of 64", launch, 20, 220; unit = "pair of a query and a point", per = tq * tp)
        end
    end
    "blur" in which && let r = 2, weights = binomial_weights(r)
        floats = map(w -> Float32(w) / 4^r, weights)
        let (tm, tn) = (64, 32)
            x, y = NPUArray(BFloat16.(rand(rng, 0:255, tm + 2r, 32 * tn + 2r))), NPUArray{Float32}(undef, tm, 32 * tn)
            band = NPUArray(band_matrix(BFloat16, floats, tm, tm + 2r))
            for what in (:product, :all)
                launch(n) = @npu grid = (32,) blur_rate!(y, x, band, nt.Constant(floats), identity, n, nt.Constant(what), nt.Constant((tm, tn, tm + 2r, tn + 2r)))
                rate("blur BFloat16 $what, 64 x 32 pixels", launch, 20, 220; unit = "pixel", per = tm * tn)
            end
        end
        let (tm, tn, km, kn) = (64, 24, 72, 32)
            x, y = NPUArray(rand(rng, Int8, km, 32 * tn + 8)), NPUArray{Int8}(undef, tm, 32 * tn)
            band = NPUArray(band_matrix(Int8, weights, tm, km))
            for what in (:product, :all)
                launch(n) = @npu grid = (32,) blur_rate!(y, x, band, nt.Constant(map(Int32, weights)), shifted8, n, nt.Constant(what), nt.Constant((tm, tn, km, kn)))
                rate("blur Int8 $what, 64 x 24 pixels", launch, 20, 220; unit = "pixel", per = tm * tn)
            end
        end
    end
    "fft" in which && let N = 512
        x, y = NPUArray(randn(rng, Float32, 2N, 32)), NPUArray{Float32}(undef, 2N, 32)
        arrays = map(NPUArray, fft_arrays(N))
        launch(n) = @npu grid = (32,) fft_rate!(y, x, arrays..., n, nt.Constant((N, 1)))
        rate("fft, a signal of 512 points", launch, 1, 41; unit = "point", per = N)
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && (isempty(ARGS) ? rates() : rates(ARGS))
