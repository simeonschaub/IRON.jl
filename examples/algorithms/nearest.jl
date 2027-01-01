# Nearest neighbors: for each query the index of the closest of many points and
# the square of the distance to it.
#
# The squared distance of a query `q` and a point `p` is `|q|^2 - 2 q'p + |p|^2`.
# The points do not change from one set of queries to the next, so the host
# prepares them once (`prepared_points`): each point as `-2p`, followed by
# `|p|^2` in three `BFloat16`s that add up to it. A query is followed by three
# ones (`prepared_queries`). `|p|^2 - 2 q'p` for a tile of queries and a tile
# of points is then one matrix product, and what follows the product is what
# this example is about: the smallest element of each row and where it is,
# `findmin(dist; dims = 2)`.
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
closest to it, and the square of their distance. `q` and `p` are what
`prepared_queries` and `prepared_points` give. `tiles` are the queries and the
points of a tile and the rows of `p`, three more than the dimension of the
space. Of points at the same distance, the first is chosen.
"""
function nearest!(distance, index, q, p, tiles)
    tq, tp, k = tiles
    j = nt.bid(1)
    qs = nt.load(q, (j, 1), (tq, k))
    # |q|^2 for each query, without its three ones.
    q2 = sum(Float32.(qs) .* Float32.(qs); dims = 2) .- 3.0f0
    # Of |p|^2 - 2 q'p. Not `Inf32`: the compiler of the cores does not read
    # the constant that a tile of infinities becomes.
    best = fill(floatmax(Float32), tq, 1)
    where = zeros(Int32, tq, 1)
    for i in 1i32:nt.num_tiles(p, 2, (k, tp))
        dist = muladd(qs, nt.load(p, (1, i), (k, tp)), zeros(Float32, tq, tp))
        # The closest of this tile of points, against the best so far.
        closest, at = findmin(dist; dims = 2)
        where = ifelse.(closest .< best, at .+ (tp * (i - 1)) % Int32, where)
        best = min.(closest, best)
    end
    nt.store(distance, (j, 1), best .+ q2)
    nt.store(index, (j, 1), where)
    return nothing
end

# The points `P`, a column each, as `nearest!` takes them: `-2p`, which is
# exact, and under it `|p|^2` as three `BFloat16`s that add up to it.
function prepared_points(P::Matrix{Float32})
    d, points = size(P)
    out = Matrix{BFloat16}(undef, d + 3, points)
    out[1:d, :] .= BFloat16.(-2 .* P)
    for c in 1:points
        rest = sum(abs2, view(P, :, c))
        for i in 1:3
            limb = BFloat16(rest)
            out[d + i, c] = limb
            rest -= Float32(limb)
        end
    end
    return out
end

# The queries `Q`, a row each, each followed by three ones, into `out`.
function prepared_queries!(out::Matrix{BFloat16}, Q::Matrix{Float32})
    d = size(Q, 2)
    out[:, 1:d] .= BFloat16.(Q)
    out[:, (d + 1):(d + 3)] .= one(BFloat16)
    return out
end
prepared_queries(Q::Matrix{Float32}) = prepared_queries!(Matrix{BFloat16}(undef, size(Q, 1), size(Q, 2) + 3), Q)

# The host's version: the same sums, with the product by BLAS, for `BLOCK`
# queries at a time, a thread to a share of the blocks. `qt` and `pt` are the
# queries and the points transposed, so that the sums of a query are a column,
# and `sums` a matrix for every block; a caller keeps all of them between calls.
const BLOCK = 256

host_sums(queries, points) = [Matrix{Float32}(undef, points, BLOCK) for _ in 1:cld(queries, BLOCK)]

# The smallest of `p2[c] - 2 sums[c, n]` and the first `c` it is at. The
# smallest is found first, which the compiler makes vector code of, as it does
# not of a loop that keeps the place too.
function smallest(sums, n, p2)
    best = Inf32
    @inbounds @simd for c in axes(sums, 1)
        best = min(best, p2[c] - 2 * sums[c, n])
    end
    @inbounds for c in axes(sums, 1)
        p2[c] - 2 * sums[c, n] == best && return best, c
    end
    return best, 0
end

function nearest_host!(distance, index, qt, p, pt, sums)
    p2 = vec(sum(abs2, p; dims = 1))
    queries = size(qt, 2)
    Threads.@threads for b in 1:cld(queries, BLOCK)
        block = ((b - 1) * BLOCK + 1):min(b * BLOCK, queries)
        products = view(sums[b], :, 1:length(block))
        mul!(products, pt, view(qt, :, block))
        for (n, r) in enumerate(block)
            best, at = smallest(products, n, p2)
            index[r] = at
            distance[r] = best + sum(abs2, view(qt, :, r))
        end
    end
    return nothing
end

# The squared distance of each query to the point that `index` names for it.
distances_to(q, p, index) = [sum(abs2, q[r, :] .- p[:, index[r]]) for r in axes(q, 1)]

function main(; queries = 4096, points = 4096, d = 64, tiles = (64, 16, d + 3))
    RUN || return println("nearest: set IRON_RUN=1 to run it on the NPU")
    rng = Xoshiro(2)
    grid = (cld(queries, tiles[1]),)
    distance, index = NPUArray{Float32}(undef, queries, 1), NPUArray{Int32}(undef, queries, 1)
    launch(q, p) = @npu grid = grid nearest!(distance, index, q, p, nt.Constant(tiles))
    D, I = zeros(Float32, queries), zeros(Int, queries)

    # Small integers: every sum is exact, so the NPU's answers are the host's.
    Q, P = Float32.(rand(rng, -4:4, queries, d)), Float32.(rand(rng, -4:4, d, points))
    q, p = NPUArray(prepared_queries(Q)), NPUArray(prepared_points(P))
    REPORT && IRON.@device_code_tiles program = true grid = grid nearest!(distance, index, q, p, nt.Constant(tiles))
    launch(q, p)
    CHECK || return nothing
    sums = host_sums(queries, points)
    nearest_host!(D, I, permutedims(Q), P, permutedims(P), sums)
    check(vec(Array(index)) == I && vec(Array(distance)) == D, "nearest: the NPU's neighbors of points of integers are not the host's")

    # Any numbers: the sums are rounded, so the NPU may choose a point that is
    # as close as the closest but for the rounding.
    Q, P = Float32.(BFloat16.(randn(rng, Float32, queries, d))), Float32.(BFloat16.(randn(rng, Float32, d, points)))
    copyto!(q, prepared_queries(Q)); copyto!(p, prepared_points(P))
    launch(q, p)
    Qt, Pt = permutedims(Q), permutedims(P)
    nearest_host!(D, I, Qt, P, Pt, sums)
    found, exact = vec(Array(index)), distances_to(Q, P, I)
    check(all(in(1:points), found), "nearest: an index is not that of a point")
    chosen = distances_to(Q, P, found)
    @printf(
        "nearest: %d queries, %d points of %d dimensions: %d of the NPU's neighbors are the host's, the others are farther by a relative %.1e at most; distances differ by %.1e at most\n",
        queries, points, d, count(found .== I), maximum(chosen ./ exact .- 1), maximum(abs.(vec(Array(distance)) .- chosen) ./ chosen),
    )
    check(all(chosen .<= exact .* (1 + 1.0f-4)) && all(isapprox.(vec(Array(distance)), chosen; rtol = 1.0f-4)), "nearest: the NPU's neighbors are not the closest points")

    # The points are prepared once; the queries each time.
    Qb = prepared_queries(Q)
    total() = begin
        copyto!(q, prepared_queries!(Qb, Q))
        launch(q, p)
        copyto!(D, vec(Array(distance))); copyto!(I, vec(Array(index)))
    end
    BLAS.set_num_threads(1)     # the threads are those of the blocks of queries
    summarize(
        "nearest $(queries) of $(points) in $d", timed(() -> launch(q, p)), timed(total), timed_host(() -> nearest_host!(D, I, Qt, P, Pt, sums); calls = 5);
        # A product and a sum for each coordinate of each pair, and a comparison for each pair.
        operations = queries * points * (2 * d + 1), bytes = sizeof(Qb) + sizeof(BFloat16) * length(p) + 8 * queries,
    )
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
