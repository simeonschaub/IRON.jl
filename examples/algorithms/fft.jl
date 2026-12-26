# A batch of fast Fourier transforms: every column of an array is a signal of
# `N` complex numbers, with the real parts in its first `N` rows and the
# imaginary parts in the `N` after them.
#
# The transform of `N = 16 L` points is done in the six steps of Bailey's
# method, on the signal as a matrix of 16 rows and `L` columns:
#
# 1. a transform of `L` points along each row,
# 2. a product with the roots of unity `w_N^(row * column)`,
# 3. a transform of 16 points down each column.
#
# A transform along the rows combines whole columns of a tile, which are parts
# that `nt.extract` gives and `nt.insert` writes, and all rows are computed at
# once. For step 3 the tile is transposed, so that it is again a transform
# along rows.
#
# Every stage of a transform is the same code (a transform of constant
# geometry). In step 1 a stage is the left half of the columns plus and minus
# the right half, the differences times roots of unity, and the two results
# with their columns in turn, which leaves the columns in bit-reversed order.
# In step 3 a stage is the reverse: it takes its columns in bit-reversed order
# and leaves them in the natural one.
#
# What tile operations there are not:
#
# - the transpose: `permutedims(t, (2, 1))` and `transpose(t)` have no method
#   for a tile;
# - rows or columns in an order that a table gives: the index of `nt.extract`
#   cannot come from data.
#
# `transposed` below does both between the steps, an element at a time.
#
# A grid point is `per` signals, which a core transforms one after another.
#
#     IRON_RUN=1 julia --project=examples -t 2 examples/algorithms/fft.jl

include(joinpath(@__DIR__, "common.jl"))
using FFTW: FFTW

# The transposes of `tr` and `ti` with their rows in the order of `rows` and
# their columns in that of `columns` first, element by element: what
# `permutedims` of the rows and columns looked up would be.
@inline function transposed(tr, ti, rows, columns)
    M, N = size(tr)
    outr, outi = nt.Tile{Float32}(undef, N, M), nt.Tile{Float32}(undef, N, M)
    for i in 1:M
        row = Int(rows[1, i])
        for j in 1:N
            column = Int(columns[1, j])
            outr[j, i] = tr[row, column]
            outi[j, i] = ti[row, column]
        end
    end
    return outr, outi
end

# The stages of a transform of `n` points along the rows of `xr + im * xi`,
# tiles of `n` columns, that leave the columns in bit-reversed order. In stage
# `t`, column `u` of the left half and column `u` of the right half give the
# columns `2u - 1` and `2u` of the next tile: their sum, and their difference
# times the root in column `u` of row `t` of `wr + im * wi`.
#
# The products are one piece of code for all stages. A product of `Float32`
# is about 600 bytes of a core's 16 KB of program, and a kernel that had four
# of them for every stage did not fit.
@inline function stages_from_natural(xr, xi, wr, wi, ::Val{n}) where {n}
    R = size(xr, 1)
    half, column = (R, n ÷ 2), (R, 1)
    for t in 1:trailing_zeros(n)
        ar, ai = nt.extract(xr, (1, 1), half), nt.extract(xi, (1, 1), half)
        br, bi = nt.extract(xr, (1, 2), half), nt.extract(xi, (1, 2), half)
        cr, ci = nt.extract(wr, (1, t), (1, n ÷ 2)), nt.extract(wi, (1, t), (1, n ÷ 2))
        sr, si, dr, di = ar .+ br, ai .+ bi, ar .- br, ai .- bi
        pr, pi = dr .* cr .- di .* ci, dr .* ci .+ di .* cr
        yr, yi = zeros(Float32, R, n), zeros(Float32, R, n)
        for u in 1:(n ÷ 2)
            yr = nt.insert(yr, (1, 2u - 1), nt.extract(sr, (1, u), column))
            yr = nt.insert(yr, (1, 2u), nt.extract(pr, (1, u), column))
            yi = nt.insert(yi, (1, 2u - 1), nt.extract(si, (1, u), column))
            yi = nt.insert(yi, (1, 2u), nt.extract(pi, (1, u), column))
        end
        xr, xi = yr, yi
    end
    return xr, xi
end

# The stages of a transform of `n` points along the rows of tiles whose
# columns are in bit-reversed order, which leave them in the natural one: the
# stages above in reverse. In each, the columns `2u - 1` and `2u` give column
# `u` of the left half and of the right half: the first plus and minus the
# second times a root.
@inline function stages_to_natural(xr, xi, wr, wi, ::Val{n}) where {n}
    R = size(xr, 1)
    half, column = (R, n ÷ 2), (R, 1)
    last = trailing_zeros(n)
    for t in 1:last
        er, ei, or, oi = zeros(Float32, half), zeros(Float32, half), zeros(Float32, half), zeros(Float32, half)
        for u in 1:(n ÷ 2)
            er = nt.insert(er, (1, u), nt.extract(xr, (1, 2u - 1), column))
            or = nt.insert(or, (1, u), nt.extract(xr, (1, 2u), column))
            ei = nt.insert(ei, (1, u), nt.extract(xi, (1, 2u - 1), column))
            oi = nt.insert(oi, (1, u), nt.extract(xi, (1, 2u), column))
        end
        cr, ci = nt.extract(wr, (1, last + 1 - t), (1, n ÷ 2)), nt.extract(wi, (1, last + 1 - t), (1, n ÷ 2))
        pr, pi = or .* cr .- oi .* ci, or .* ci .+ oi .* cr
        yr, yi = zeros(Float32, R, n), zeros(Float32, R, n)
        yr, yi = nt.insert(yr, (1, 1), er .+ pr), nt.insert(yi, (1, 1), ei .+ pi)
        xr, xi = nt.insert(yr, (1, 2), er .- pr), nt.insert(yi, (1, 2), ei .- pi)
    end
    return xr, xi
end

# `n` with its `bits` lowest bits reversed.
reversed_bits(n, bits) = sum(((n >> b) & 1) << (bits - 1 - b) for b in 0:(bits - 1); init = 0)

"""
    fft!(y, x, between, roots_long, roots_short, order, tiles)

The transform of each column of `x`, a signal of `N` real parts and `N`
imaginary parts, into the same column of `y`. `tiles` are `N`, a power of two
from 256 on, and the signals of a grid point. The four arrays after `x` are
what `fft_arrays(N)` gives.
"""
function fft!(y, x, between, roots_long, roots_short, order, tiles)
    N, per = tiles
    L = N ÷ 16
    j = nt.bid(1)
    tr, ti = reshape(nt.load(between, (1, 1), (1, N)), 16, L), reshape(nt.load(between, (1, 2), (1, N)), 16, L)
    long, short = L ÷ 2 * trailing_zeros(L), 8 * 4
    lr, li = nt.load(roots_long, (1, 1), (1, long)), nt.load(roots_long, (1, 2), (1, long))
    sr, si = nt.load(roots_short, (1, 1), (1, short)), nt.load(roots_short, (1, 2), (1, short))
    columns, rows = nt.load(order, (1, 1), (1, L)), nt.load(order, (1, 2), (1, L))
    for c in 1:per
        column = per * (j - 1) + c
        xr, xi = reshape(nt.load(x, (1, column), (N, 1)), 16, L), reshape(nt.load(x, (2, column), (N, 1)), 16, L)
        # 1. `L` points along the rows of 16 x L
        ar, ai = stages_from_natural(xr, xi, lr, li, Val(L))
        # 2. the roots of unity between the two transforms, in the order of the columns
        br, bi = ar .* tr .- ai .* ti, ar .* ti .+ ai .* tr
        # 3. 16 points along the rows of L x 16
        cr, ci = transposed(br, bi, rows, columns)
        dr, di = stages_to_natural(cr, ci, sr, si, Val(16))
        nt.store(y, (1, column), reshape(dr, N, 1))
        nt.store(y, (2, column), reshape(di, N, 1))
    end
    return nothing
end

# The arrays that `fft!` takes for `N` points, a row each: `w_N^(r c)` for the
# rows `r` of 16 x L and its columns `c` in bit-reversed order, the real parts
# and then the imaginary ones; likewise the roots of the stages of `L` points
# and of 16 points; and where the columns are after the transform of `L`
# points, and then the order in which the transform of 16 points takes the
# rows.
function fft_arrays(N)
    L = N ÷ 16
    root(k, n) = cispi(-2 * big(k) / n)
    reversed = [reversed_bits(c, trailing_zeros(L)) for c in 0:(L - 1)]
    between = [root(r * c, N) for r in 0:15, c in reversed]
    # For stage `t` of `n` points, the root of each column of the left half.
    stage_roots(n) = [root(u >> (t - 1), n >> (t - 1)) for u in 0:(n ÷ 2 - 1), t in 1:trailing_zeros(n)]
    planes(z) = reshape(Float32[vec(real.(z)); vec(imag.(z))], 1, :)
    order = zeros(Int32, 1, 2L)
    order[1, 1:L] = reversed .+ 1
    order[1, (L + 1):(L + 16)] = [reversed_bits(r, 4) + 1 for r in 0:15]
    return planes(between), planes(stage_roots(L)), planes(stage_roots(16)), order
end

function main(; N = 512, signals = 2048, per = signals ÷ 32)
    RUN || return println("fft: set IRON_RUN=1 to run it on the NPU")
    rng = Xoshiro(4)
    signal = randn(rng, ComplexF32, N, signals)
    planes(z) = Float32[real.(z); imag.(z)]
    x, y, roots = NPUArray(planes(signal)), NPUArray{Float32}(undef, 2N, signals), map(NPUArray, fft_arrays(N))
    grid = (cld(signals, per),)
    tiles = nt.Constant((N, per))
    launch() = @npu grid = grid fft!(y, x, roots..., tiles)
    REPORT && IRON.@device_code_tiles program = true grid = grid fft!(y, x, roots..., tiles)
    launch()
    CHECK || return nothing
    FFTW.set_num_threads(Threads.nthreads())
    plan = FFTW.plan_fft(signal, 1)
    expected = plan * signal
    got = Array(y)
    difference = maximum(abs.(complex.(got[1:N, :], got[(N + 1):2N, :]) .- expected))
    @printf("fft: %d signals of %d points: largest difference from FFTW %.2e of %.1f\n", signals, N, difference, maximum(abs, expected))
    check(difference <= 1.0f-4 * maximum(abs, expected), "fft: the NPU's transforms are not FFTW's")
    X, Y, spectrum = planes(signal), zeros(Float32, 2N, signals), similar(signal)
    total() = begin
        copyto!(x, X)
        launch()
        copyto!(Y, y)
    end
    summarize(
        "fft $signals x $N points", timed(launch), timed(total), timed_host(() -> FFTW.mul!(spectrum, plan, signal));
        # A butterfly is 10 operations of real numbers, and there are N / 2 for each of log2(N) stages.
        operations = 10 * (N ÷ 2) * round(Int, log2(N)) * signals, bytes = sizeof(X) + sizeof(Y),
    )
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
