# A batch of fast Fourier transforms: every column of an array is a signal of
# `N` complex numbers, with the real parts in its first `N` rows and the
# imaginary parts in the `N` after them.
#
# A signal of `N = 16 C` points is a tile of 16 rows and `C` columns, so that a
# column is one vector of a core. A stage of the transform (radix 2, decimation
# in frequency) takes the left half of the columns plus and minus the right
# half, and the differences times roots of unity. Every stage is the same code
# on the same shape, a transform of constant geometry:
#
# - The sums and the products are written as the upper and the lower rows of a
#   tile of 32 rows, with `nt.insert`. Seen as a tile of 16 rows (`reshape`),
#   its columns are the sums and the products in turn, with nothing copied.
# - After the stages that combine whole columns, the tile is transposed
#   (`transpose`), and seen as 16 rows again. The elements of a column of
#   before are then in different columns, and the same stage combines them.
# - The roots of unity of each stage are a tile of their own, which the host
#   prepares (`fft_network`), as a core has no sine.
#
# Nothing puts the points in their natural order. The result has frequency
# `order[p]` at position `p`, which `fft_network` gives too, and a second
# transform that undoes the stages in reverse (`inverse`) starts from that
# order. `filter.jl` multiplies by the spectrum of a filter in between.
#
# A product of `Float32` is 8 products of `BFloat16` on a core, which has no
# multiplier for `Float32`. Most of the time of a transform is that.
#
# A grid point is `per` signals, which a core transforms one after another.
#
#     IRON_RUN=1 julia --project=examples -t 2 examples/algorithms/fft.jl

include(joinpath(@__DIR__, "common.jl"))
using FFTW: FFTW

# A stage: of `x = xr + im * xi`, tiles of 16 x C, the left half of the
# columns plus the right half, and their difference times `w = wr + im * wi`,
# tiles of 16 x C/2, as the columns of the result in turn.
@inline function forward2(xr, xi, wr, wi)
    R, C = size(xr)
    half = (R, C ÷ 2)
    ar, ai = nt.extract(xr, (1, 1), half), nt.extract(xi, (1, 1), half)
    br, bi = nt.extract(xr, (1, 2), half), nt.extract(xi, (1, 2), half)
    dr, di = ar .- br, ai .- bi
    # A core computes these broadcasts in one loop, which splits each factor
    # of the products once and stores every vector where it is inserted.
    yr = nt.insert(nt.insert(nt.Tile{Float32}(undef, 2R, C ÷ 2), (1, 1), ar .+ br), (2, 1), dr .* wr .- di .* wi)
    yi = nt.insert(nt.insert(nt.Tile{Float32}(undef, 2R, C ÷ 2), (1, 1), ai .+ bi), (2, 1), dr .* wi .+ di .* wr)
    return reshape(yr, R, C), reshape(yi, R, C)
end

# The stage that undoes `forward2`, up to a factor of 2: of the columns of `x`
# in turn, the first plus and minus the second times the conjugate of `w`, as
# the left and the right half of the result.
@inline function inverse2(xr, xi, wr, wi)
    R, C = size(xr)
    half = (R, C ÷ 2)
    tr, ti = reshape(xr, 2R, C ÷ 2), reshape(xi, 2R, C ÷ 2)
    er, ei = nt.extract(tr, (1, 1), half; step = half), nt.extract(ti, (1, 1), half; step = half)
    or, oi = nt.extract(tr, (2, 1), half; step = half), nt.extract(ti, (2, 1), half; step = half)
    pr, pi = or .* wr .+ oi .* wi, oi .* wr .- or .* wi
    yr = nt.insert(nt.insert(nt.Tile{Float32}(undef, R, C), (1, 1), er .+ pr), (1, 2), er .- pr)
    yi = nt.insert(nt.insert(nt.Tile{Float32}(undef, R, C), (1, 1), ei .+ pi), (1, 2), ei .- pi)
    return yr, yi
end

# The roots of stage `s`: column `s` of a tile that has a stage in each column.
@inline stage_roots(w, s, ::Val{C}) where {C} = reshape(nt.extract(w, (1, s), (8C, 1)), 16, C ÷ 2)

# The transform of `x`, tiles of 16 x C, with the frequencies in the order
# that `fft_network` gives: the stages over whole columns, a transpose, and
# the 4 stages within what the columns were.
@inline function forward(xr, xi, wr, wi, ::Val{C}) where {C}
    first = trailing_zeros(C)
    for s in 1:first
        xr, xi = forward2(xr, xi, stage_roots(wr, s, Val(C)), stage_roots(wi, s, Val(C)))
    end
    xr, xi = reshape(transpose(xr), 16, C), reshape(transpose(xi), 16, C)
    for s in (first + 1):(first + 4)
        xr, xi = forward2(xr, xi, stage_roots(wr, s, Val(C)), stage_roots(wi, s, Val(C)))
    end
    return xr, xi
end

# What undoes `forward`, up to a factor of `16 C`: its steps in reverse.
@inline function inverse(xr, xi, wr, wi, ::Val{C}) where {C}
    first = trailing_zeros(C)
    for t in 1:4
        s = first + 5 - t
        xr, xi = inverse2(xr, xi, stage_roots(wr, s, Val(C)), stage_roots(wi, s, Val(C)))
    end
    xr, xi = transpose(reshape(xr, C, 16)), transpose(reshape(xi, C, 16))
    for t in 1:first
        s = first + 1 - t
        xr, xi = inverse2(xr, xi, stage_roots(wr, s, Val(C)), stage_roots(wi, s, Val(C)))
    end
    return xr, xi
end

# For 256 points both halves of the transform are 4 stages, and a loop over the
# two has the code of a stage once, with a transpose after each half: the
# second is not needed, but the frequencies may be in any order. A kernel
# with `forward` and `inverse` fits the 16 KiB of a core's program only so.
@inline function forward(xr, xi, wr, wi, ::Val{16})
    for round in 1:2
        for t in 1:4
            s = 4 * (round - 1) + t
            xr, xi = forward2(xr, xi, stage_roots(wr, s, Val(16)), stage_roots(wi, s, Val(16)))
        end
        xr, xi = transpose(xr), transpose(xi)
    end
    return xr, xi
end
@inline function inverse(xr, xi, wr, wi, ::Val{16})
    for round in 1:2
        xr, xi = transpose(xr), transpose(xi)
        for t in 1:4
            s = 9 - 4 * (round - 1) - t
            xr, xi = inverse2(xr, xi, stage_roots(wr, s, Val(16)), stage_roots(wi, s, Val(16)))
        end
    end
    return xr, xi
end

"""
    fft!(y, x, roots, tiles)

The transform of each column of `x`, a signal of `N` real parts and `N`
imaginary parts, into the same column of `y`, with the frequencies in the
order that `fft_network(N)` gives. `tiles` are `N`, a power of two from 256
on, and the signals of a grid point, and `roots` is what `fft_network(N)`
gives.
"""
function fft!(y, x, roots, tiles)
    N, per = tiles
    C = N ÷ 16
    stages = trailing_zeros(N)
    j = nt.bid(1)
    wr, wi = nt.load(roots, (1, 1), (8C, stages)), nt.load(roots, (1, 2), (8C, stages))
    for c in 1:per
        column = per * (j - 1) + c
        xr, xi = reshape(nt.load(x, (1, column), (N, 1)), 16, C), reshape(nt.load(x, (2, column), (N, 1)), 16, C)
        fr, fi = forward(xr, xi, wr, wi, Val(C))
        nt.store(y, (1, column), reshape(fr, N, 1))
        nt.store(y, (2, column), reshape(fi, N, 1))
    end
    return nothing
end

# --- on the host ----------------------------------------------------------------------------

# What a position of the tile holds between two stages: element `k` of a
# transform of `B` points that gives the frequencies `f + (N / B) * (0:(B - 1))`.
struct Point
    B::Int
    k::Int
    f::Int
end

# `forward2` on such points: the points of the result and the roots it takes.
function forward2(points::Matrix{Point}, N)
    C = size(points, 2)
    left, right = points[:, 1:(C ÷ 2)], points[:, (C ÷ 2 + 1):C]
    all(((a, b),) -> a.B == b.B && a.f == b.f && b.k == a.k + a.B ÷ 2, zip(left, right)) || error("the stage combines elements that do not belong together")
    roots = [cispi(-2 * big(a.k) / a.B) for a in left]
    sums = [Point(a.B ÷ 2, a.k, a.f) for a in left]
    products = [Point(a.B ÷ 2, a.k, a.f + N ÷ a.B) for a in left]
    return reshape(vcat(sums, products), 16, C), roots
end

"""
    fft_network(N) -> (roots, order)

What the stages of `forward` take for `N` points: the roots of unity of each
stage, as a column of real parts for each stage and then one of imaginary
parts, and the frequency (from 0) that each position of the result holds.
The steps of `forward` are done here on what the positions hold, which also
checks that every stage combines what belongs together.
"""
function fft_network(N)
    (ispow2(N) && N >= 256) || error("a transform here is of a power of two from 256 on, not $N")
    C = N ÷ 16
    first = trailing_zeros(C)
    points = reshape([Point(N, i, 0) for i in 0:(N - 1)], 16, C)
    roots = Matrix{Complex{BigFloat}}[]
    for s in 1:(first + 4)
        points, w = forward2(points, N)
        push!(roots, w)
        # After the stages over whole columns, and for 256 points after the last ones too.
        (s == first || (C == 16 && s == 8)) && (points = reshape(permutedims(points), 16, C))
    end
    all(p -> p.B == 1, points) || error("the stages do not finish the transform")
    planes = hcat((Float32.(vec(real.(w))) for w in roots)..., (Float32.(vec(imag.(w))) for w in roots)...)
    return planes, [p.f for p in vec(points)]
end

# The transform of signal `c` in `Y`, real parts and then imaginary ones with
# frequency `f` at `at[f]`, as complex numbers in their natural order.
function natural_column!(spectrum, Y, at::Vector{Int32}, c)
    N = length(at)
    @inbounds @simd ivdep for f in 1:N
        spectrum[f, c] = complex(Y[at[f], c], Y[N + at[f], c])
    end
    return nothing
end

function main(; N = 512, signals = 2048, per = signals ÷ 32)
    RUN || return println("fft: set IRON_RUN=1 to run it on the NPU")
    rng = Xoshiro(4)
    signal = randn(rng, ComplexF32, N, signals)
    planes(z) = Float32[real.(z); imag.(z)]
    table, order = fft_network(N)
    x, y, roots = NPUArray(planes(signal)), NPUArray{Float32}(undef, 2N, signals), NPUArray(table)
    grid = (cld(signals, per),)
    tiles = nt.Constant((N, per))
    launch() = @npu grid = grid fft!(y, x, roots, tiles)
    REPORT && IRON.@device_code_tiles program = true grid = grid fft!(y, x, roots, tiles)
    launch()
    CHECK || return nothing
    FFTW.set_num_threads(Threads.nthreads())
    plan = FFTW.plan_fft(signal, 1)
    expected = plan * signal
    # The frequencies in their natural order: a copy on the host.
    at = Int32.(invperm(order .+ 1))
    Y, spectrum = zeros(Float32, 2N, signals), similar(signal)
    natural!(spectrum, Y) = Threads.@threads for c in axes(spectrum, 2)
        natural_column!(spectrum, Y, at, c)
    end
    copyto!(Y, y)
    natural!(spectrum, Y)
    difference = maximum(abs.(spectrum .- expected))
    @printf("fft: %d signals of %d points: largest difference from FFTW %.2e of %.1f\n", signals, N, difference, maximum(abs, expected))
    check(difference <= 1.0f-4 * maximum(abs, expected), "fft: the NPU's transforms are not FFTW's")
    X, result = planes(signal), similar(signal)
    total() = begin
        copyto!(x, X)
        launch()
        copyto!(Y, y)
        natural!(result, Y)
    end
    summarize(
        "fft $signals x $N points", timed(launch), timed(total), timed_host(() -> FFTW.mul!(spectrum, plan, signal));
        # A butterfly is 10 operations of real numbers, and there are N / 2 for each of log2(N) stages.
        operations = 10 * (N ÷ 2) * round(Int, log2(N)) * signals, bytes = sizeof(X) + sizeof(Y),
    )
    # What the time with copies is made of, besides the launch.
    there, back = timed_host(() -> copyto!(x, X)), timed_host(() -> copyto!(Y, y))
    ordered = timed_host(() -> natural!(result, Y))
    @printf("fft: the signals to the NPU %.3f ms, the result back %.3f ms, its natural order %.3f ms\n", there.min, back.min, ordered.min)
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
