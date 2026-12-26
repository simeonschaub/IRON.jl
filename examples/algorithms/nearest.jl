# Nearest neighbors: for each query the index of the closest of many points and
# the square of the distance to it.
#
# The squared distance of a query `q` and a point `p` is `|q|^2 - 2 q'p + |p|^2`,
# so the distances of a tile of queries and a tile of points are one matrix
# product and two sums of squares. What follows the product is what this
# example is about: the smallest element of each row and where it is.
#
# A grid point is a tile of queries. All cores are sent the same points, a
# tile at a time, and keep the smallest distance of each query so far.
#
#     IRON_RUN=1 julia --project=examples -t 2 examples/algorithms/nearest.jl

include(joinpath(@__DIR__, "common.jl"))
using LinearAlgebra: BLAS, mul!

"""
    nearest!(distance, index, q, p, tiles)

For each row of `q`, a query, the index of the column of `p`, a point, that is
closest to it, and the square of their distance. `tiles` are the queries and
the points of a tile and the dimension of the space. Of points at the same
distance, the first is chosen.
"""
function nearest!(distance, index, q, p, tiles)
    tq, tp, d = tiles
    j = nt.bid(1)
    qs = nt.load(q, (j, 1), (tq, d))
    q2 = sum(Float32.(qs) .* Float32.(qs); dims = 2)    # |q|^2 for each query
    minus2q = qs .* -2.0f0                              # exact in `BFloat16`
    # Of |p|^2 - 2 q'p. Not `Inf32`: the compiler of the cores does not read
    # the constant that a tile of infinities becomes.
    best = fill(floatmax(Float32), tq, 1)
    where = zeros(Int32, tq, 1)
    for i in 1:nt.num_tiles(p, 2, (d, tp))
        ps = nt.load(p, (1, i), (d, tp))
        p2 = sum(Float32.(ps) .* Float32.(ps); dims = 1) # |p|^2 for each point, a row
        dist = muladd(minus2q, ps, zeros(Float32, tq, tp) .+ p2)
        # There is no `argmin`: the columns in turn, against the best so far.
        for c in 1:tp
            column = nt.extract(dist, (1, c), (tq, 1))
            where = ifelse.(column .< best, (tp * (i - 1) + c) % Int32, where)
            best = min.(column, best)
        end
    end
    nt.store(distance, (j, 1), best .+ q2)
    nt.store(index, (j, 1), where)
    return nothing
end

# The host's version: the same sums, with the product by BLAS, for the queries
# of `block` rows at a time.
function nearest_host!(distance, index, q, p; block = 256)
    p2 = sum(abs2, p; dims = 1)
    ranges = [r:min(r + block - 1, size(q, 1)) for r in 1:block:size(q, 1)]
    Threads.@threads for rows in ranges
        dist = q[rows, :] * p
        dist .= p2 .- 2 .* dist
        @inbounds for (n, r) in enumerate(rows)
            best, at = Inf32, 0
            @simd for c in axes(dist, 2)
                better = dist[n, c] < best
                best = ifelse(better, dist[n, c], best)
                at = ifelse(better, c, at)
            end
            index[r] = at
            distance[r] = best + sum(abs2, view(q, r, :))
        end
    end
    return nothing
end

# The squared distance of each query to the point that `index` names for it.
distances_to(q, p, index) = [sum(abs2, q[r, :] .- p[:, index[r]]) for r in axes(q, 1)]

function main(; queries = 4096, points = 4096, d = 64, tiles = (32, 64, d))
    RUN || return println("nearest: set IRON_RUN=1 to run it on the NPU")
    rng = Xoshiro(2)
    grid = (cld(queries, tiles[1]),)
    distance, index = NPUArray{Float32}(undef, queries, 1), NPUArray{Int32}(undef, queries, 1)
    launch(q, p) = @npu grid = grid nearest!(distance, index, q, p, nt.Constant(tiles))
    D, I = zeros(Float32, queries), zeros(Int, queries)

    # Small integers: every sum is exact, so the NPU's answers are the host's.
    Q, P = Float32.(rand(rng, -4:4, queries, d)), Float32.(rand(rng, -4:4, d, points))
    q, p = NPUArray(BFloat16.(Q)), NPUArray(BFloat16.(P))
    REPORT && IRON.@device_code_tiles program = true grid = grid nearest!(distance, index, q, p, nt.Constant(tiles))
    launch(q, p)
    CHECK || return nothing
    nearest_host!(D, I, Q, P)
    check(vec(Array(index)) == I && vec(Array(distance)) == D, "nearest: the NPU's neighbors of points of integers are not the host's")

    # Any numbers: the sums are rounded, so the NPU may choose a point that is
    # as close as the closest but for the rounding.
    Q, P = Float32.(BFloat16.(randn(rng, Float32, queries, d))), Float32.(BFloat16.(randn(rng, Float32, d, points)))
    copyto!(q, BFloat16.(Q)); copyto!(p, BFloat16.(P))
    launch(q, p)
    nearest_host!(D, I, Q, P)
    found, exact = vec(Array(index)), distances_to(Q, P, I)
    check(all(in(1:points), found), "nearest: an index is not that of a point")
    chosen = distances_to(Q, P, found)
    @printf(
        "nearest: %d queries, %d points of %d dimensions: %d of the NPU's neighbors are the host's, the others are farther by a relative %.1e at most; distances differ by %.1e at most\n",
        queries, points, d, count(found .== I), maximum(chosen ./ exact .- 1), maximum(abs.(vec(Array(distance)) .- chosen) ./ chosen),
    )
    check(all(chosen .<= exact .* (1 + 1.0f-4)) && all(isapprox.(vec(Array(distance)), chosen; rtol = 1.0f-4)), "nearest: the NPU's neighbors are not the closest points")

    Qb, Pb = BFloat16.(Q), BFloat16.(P)
    total() = begin
        copyto!(q, Qb); copyto!(p, Pb)
        launch(q, p)
        copyto!(D, vec(Array(distance))); copyto!(I, vec(Array(index)))
    end
    BLAS.set_num_threads(1)     # the threads are those of the blocks of queries
    summarize(
        "nearest $(queries) of $(points) in $d", timed(() -> launch(q, p)), timed(total), timed_host(() -> nearest_host!(D, I, Q, P); calls = 5);
        # A product and a sum for each coordinate of each pair, and a comparison for each pair.
        operations = queries * points * (2 * d + 1), bytes = sizeof(Qb) + sizeof(Pb) + 8 * queries,
    )
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
