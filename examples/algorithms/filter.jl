# A filter of long signals by fast Fourier transforms (overlap-save): a
# transform of a block of a signal, a product with the spectrum of the filter,
# and the transform that undoes the first, all in one kernel, so that only
# signals go in and out.
#
# - Every column of an array is a real signal. Two of them are the real and
#   the imaginary part of one complex block: the filter is real, so each part
#   of the result is one signal filtered.
# - A block is `N` samples, and a block starts `S` samples after the one
#   before: neighbors share `N - S` samples, which is the length of the filter
#   less one. `nt.eachtile(x, (N, 1); step = (S, 1))` are those blocks. Of a
#   filtered block the last `S` samples are right, a part at a step that is
#   stored alone.
# - The spectrum of the filter is in the order in which `forward` of `fft.jl`
#   leaves the frequencies, and `inverse` starts from that order: nothing is
#   put in its natural order on the way.
# - The filter is one for all signals, or one for each pair of them.
# - A block is 256 samples here: for that length the two transforms are one
#   loop each (see `fft.jl`), and with more their code does not fit a core.
#
# The result is the part of the convolution that needs no samples from before
# the start of a signal: `y[t] = sum(h[k] * x[t + K - k] for k in 1:K)`. For a
# result that starts with the first sample, the host puts `K - 1` zeros before
# the signal: a tile cannot start before the first element of its array.
#
# `fir!` is the same filter computed directly, a product for each coefficient
# and sample, for short filters whose coefficients are constants of the kernel.
# `fir_mac!` and `fir_shifted!` are that for the element types that the vector
# unit multiplies directly: samples and coefficients of `BFloat16` with sums of
# `Float32`, and samples of `Int16` with whole coefficients.
#
#     IRON_RUN=1 julia --project=examples -t 4 examples/algorithms/filter.jl

include(joinpath(@__DIR__, "fft.jl"))
using LinearAlgebra: mul!

# The last `S` rows of `t`, a tile of `N` rows and a column, as a tile of its own.
@inline valid(t, N, S) = nt.extract(t, (N - S + 1, 1), (S, 1); step = (1, 1))

"""
    fft_filter!(y, x, spectrum, roots, tiles)

The columns of `x` filtered, into the same columns of `y`. `tiles` are the
length `N` of a block, the step `S` from a block to the next, the pairs of
columns of a grid point, and whether each pair has a filter of its own.
`spectrum` is what `filter_spectrum` gives for the filters and `roots` what
`fft_network(N)` gives. `x` has `N - S` more rows than `y`, whose rows are a
multiple of `S`.
"""
function fft_filter!(y, x, spectrum, roots, tiles)
    N, S, per, each = tiles
    C = N ÷ 16
    stages = trailing_zeros(N)
    j = nt.bid(1)
    wr, wi = nt.load(roots, (1, 1), (8C, stages)), nt.load(roots, (1, 2), (8C, stages))
    blocks = nt.eachtile(x, (N, 1); step = (S, 1))
    for c in 1:per
        pair = per * (j - 1) + c
        filter = each ? pair : 1
        gr, gi = reshape(nt.load(spectrum, (1, filter), (N, 1)), 16, C), reshape(nt.load(spectrum, (2, filter), (N, 1)), 16, C)
        for i in 1i32:nt.num_tiles(y, 1, (S, 1))
            xr, xi = reshape(nt.load(blocks, (i, 2pair - 1)), 16, C), reshape(nt.load(blocks, (i, 2pair)), 16, C)
            fr, fi = forward(xr, xi, wr, wi, Val(C))
            zr, zi = fr .* gr .- fi .* gi, fr .* gi .+ fi .* gr
            ur, ui = inverse(zr, zi, wr, wi, Val(C))
            nt.store(y, (i, 2pair - 1), valid(reshape(ur, N, 1), N, S))
            nt.store(y, (i, 2pair), valid(reshape(ui, N, 1), N, S))
        end
    end
    return nothing
end

# The sum of `taps[k] .* part(k)` over the coefficients, from `k` on. The
# broadcasts follow each other, so a core computes them in one loop.
@inline weighted(part::F, k, w) where {F} = w .* part(k)
@inline weighted(part::F, k, w, rest...) where {F} = w .* part(k) .+ weighted(part, k + 1, rest...)
# The same of a tuple of coefficients, 16 at a time: a function of more
# arguments than that is not made part of the kernel's code.
@inline function weighted_parts(part::F, from, taps::NTuple{K, Any}) where {F, K}
    K <= 16 && return weighted(part, from, taps...)
    first16, others = ntuple(k -> taps[k], Val(16)), ntuple(k -> taps[16 + k], Val(K - 16))
    return weighted(part, from, first16...) .+ weighted_parts(part, from + 16, others)
end

"""
    fir!(y, x, taps, tiles)

The same filter computed directly, for short filters: `taps` are the
coefficients, constants of the kernel, and `tiles` the rows `S` and the columns
of a tile of the result and the rows `km` of the tile it is computed from, a
multiple of the 16 that are read at a time and at least `S` plus the length of
the filter less one. A tile is loaded once, and each coefficient multiplies a
part of it that starts a row further up.
"""
function fir!(y, x, taps, tiles)
    S, columns, km = tiles
    K = length(taps)
    j = nt.bid(1)
    blocks = nt.eachtile(x, (km, columns); step = (S, columns))
    for i in 1i32:nt.num_tiles(y, 1, (S, columns))
        t = nt.load(blocks, (i, j))
        nt.store(y, (i, j), weighted_parts(k -> nt.extract(t, (K - k + 1, 1), (S, columns); step = (1, columns)), 1, taps))
    end
    return nothing
end

# Sums of `Float32` of products of `BFloat16`: the multiplier of the vector unit
# adds each product to the sums, 16 lanes at a time.
@inline macs(part::F, k, sums, w) where {F} = muladd.(Float32.(part(k)), w, sums)
@inline macs(part::F, k, sums, w, rest...) where {F} = macs(part, k + 1, muladd.(Float32.(part(k)), w, sums), rest...)

"""
    fir_mac!(y, x, taps, tiles)

[`fir!`](@ref) for samples and coefficients of `BFloat16` and results of
`Float32`: a product of two `BFloat16` is exact in `Float32`, and the
multiplier adds it to the sums, where a product of `Float32` is eight products
of parts. The rows `km` of the tile that is loaded are a multiple of 16.
"""
function fir_mac!(y, x, taps, tiles)
    S, columns, km = tiles
    K = length(taps)
    j = nt.bid(1)
    blocks = nt.eachtile(x, (km, columns); step = (S, columns))
    for i in 1i32:nt.num_tiles(y, 1, (S, columns))
        t = nt.load(blocks, (i, j))
        nt.store(y, (i, j), macs(k -> nt.extract(t, (K - k + 1, 1), (S, columns); step = (1, columns)), 1, zeros(Float32, S, columns), taps...))
    end
    return nothing
end

# The bits of a whole coefficient that are behind the point.
const FRACTION = 6
@inline scaled(sums) = sums .>> FRACTION

"""
    fir_shifted!(y, x, taps, tiles)

[`fir!`](@ref) for samples of `Int16` and whole coefficients, `2^$FRACTION`
times those of the filter: the sums are shifted right by $FRACTION bits, which
rounds down. A core computes 64 lanes at a time, so the rows `km` of the tile
that is loaded are a multiple of 64. The sums wrap as those of `Int16` do on
the host: the samples and coefficients are to leave them room.
"""
function fir_shifted!(y, x, taps, tiles)
    S, columns, km = tiles
    K = length(taps)
    j = nt.bid(1)
    blocks = nt.eachtile(x, (km, columns); step = (S, columns))
    for i in 1i32:nt.num_tiles(y, 1, (S, columns))
        t = nt.load(blocks, (i, j))
        nt.store(y, (i, j), scaled(weighted_parts(k -> nt.extract(t, (K - k + 1, 1), (S, columns); step = (1, columns)), 1, taps)))
    end
    return nothing
end

# --- on the host ----------------------------------------------------------------------------

"""
    filter_spectrum(filters, N) -> Matrix{Float32}

For each column of `filters`, the coefficients of a filter, a column of its
spectrum for blocks of `N` samples, as `fft_filter!` takes it: divided by `N`,
in the order of `fft_network(N)`, the real parts and then the imaginary ones.
"""
function filter_spectrum(filters::AbstractMatrix, N)
    order = last(fft_network(N))
    spectrum = zeros(Float32, 2N, size(filters, 2))
    for c in axes(filters, 2)
        padded = zeros(ComplexF64, N)
        padded[1:size(filters, 1)] = filters[:, c]
        natural = FFTW.fft(padded) ./ N
        spectrum[1:N, c] = real.(natural[order .+ 1])
        spectrum[(N + 1):2N, c] = imag.(natural[order .+ 1])
    end
    return spectrum
end

# The host's version with FFTW: the same blocks, with a transform of real
# signals, a thread to a share of the signals. `filters` has a column or one
# for each pair of signals.
function filter_host!(out, x, filters, N, S)
    K = size(filters, 1)
    blocks = size(out, 1) ÷ S
    block = zeros(Float32, N)
    plan = FFTW.plan_rfft(block; flags = FFTW.MEASURE)
    back = FFTW.plan_irfft(zeros(ComplexF32, N ÷ 2 + 1), N; flags = FFTW.MEASURE)
    spectra = [plan * Float32[filters[:, c]; zeros(N - K)] for c in axes(filters, 2)]
    Threads.@threads for c in axes(x, 2)
        buffer, spectrum, result = zeros(Float32, N), zeros(ComplexF32, N ÷ 2 + 1), zeros(Float32, N)
        H = spectra[size(filters, 2) == 1 ? 1 : (c + 1) ÷ 2]
        for i in 1:blocks
            copyto!(buffer, 1, x, (c - 1) * size(x, 1) + (i - 1) * S + 1, N)
            mul!(spectrum, plan, buffer)
            spectrum .*= H
            mul!(result, back, spectrum)
            copyto!(out, (c - 1) * size(out, 1) + (i - 1) * S + 1, result, N - S + 1, S)
        end
    end
    return out
end

# The sums themselves in `Float64`, for the check.
function filter_direct(x, filters, rows)
    K = size(filters, 1)
    out = zeros(Float64, rows, size(x, 2))
    Threads.@threads for c in axes(x, 2)
        h = view(filters, :, size(filters, 2) == 1 ? 1 : (c + 1) ÷ 2)
        @inbounds for k in 1:K
            w = Float64(h[k])
            @simd for t in 1:rows
                out[t, c] += w * x[t + K - k, c]
            end
        end
    end
    return out
end

# The host's direct filter: every result from its samples in one pass, with the
# coefficients as a tuple, which the compiler turns into vector code without a
# loop over them. Coefficients beyond 16 are added in a pass of their own, and
# `scale` is applied to the sums in the last pass.
@inline function sum_at(x, t, c, taps::NTuple{K, T}) where {K, T}
    s = zero(T)
    for k in 1:K
        s = muladd(taps[k], @inbounds(x[t - k, c]), s)
    end
    return s
end
function fir_column!(out, x, c, last, taps::NTuple{K, T}, add::Bool, scale::F) where {K, T, F}
    if add
        @inbounds @simd ivdep for t in axes(out, 1)
            out[t, c] = scale(out[t, c] + sum_at(x, t + last, c, taps))
        end
    else
        @inbounds @simd ivdep for t in axes(out, 1)
            out[t, c] = scale(sum_at(x, t + last, c, taps))
        end
    end
    return nothing
end
function fir_host!(out, x, taps, scale::F = identity) where {F}
    K = length(taps)
    pieces = [(from, Tuple(taps[from:min(from + 15, K)])) for from in 1:16:K]
    Threads.@threads for c in axes(x, 2)
        for (from, piece) in pieces
            # Coefficient `k` multiplies the sample `t + K - k`.
            fir_column!(out, x, c, K - from + 1, piece, from > 1, from + 16 > K ? scale : identity)
        end
    end
    return out
end

# Make a signal in `data` where it is: `pattern` again and again, which costs
# what writing the samples costs and nothing for computing them.
function repeated!(data, pattern)
    for from in 1:length(pattern):length(data)
        copyto!(data, from, pattern, 1, min(length(pattern), length(data) - from + 1))
    end
    return nothing
end

function lowpass(K, cutoff)
    middle = (K - 1) / 2
    return Float32[
        (t == middle ? 2cutoff : sin(2pi * cutoff * (t - middle)) / (pi * (t - middle))) * (0.54 - 0.46 * cos(2pi * t / (K - 1))) for t in 0:(K - 1)
    ]
end

function main(; N = 256, K = 65, blocks = 128, signals = 128, per = signals ÷ 64, fir = (9, 17, 33))
    RUN || return println("filter: set IRON_RUN=1 to run it on the NPU")
    rng = Xoshiro(6)
    S = N - K + 1
    S % 16 == 0 || error("the length of the filter less one is a multiple of 16 here: fill it up with zeros")
    rows = S * blocks
    signal = randn(rng, Float32, rows + N - S, signals)
    table, _ = fft_network(N)
    x, y, roots = NPUArray(signal), NPUArray{Float32}(undef, rows, signals), NPUArray(table)
    grid = (cld(signals, 2per),)
    result = zeros(Float32, rows, signals)
    FFTW.set_num_threads(1)
    for each in (false, true)
        filters = each ? hcat((lowpass(K, 0.05 + 0.4 * c / signals) for c in 1:(signals ÷ 2))...) : reshape(lowpass(K, 0.125), K, 1)
        spectrum = NPUArray(filter_spectrum(filters, N))
        tiles = nt.Constant((N, S, per, each))
        launch() = @npu grid = grid fft_filter!(y, x, spectrum, roots, tiles)
        REPORT && IRON.@device_code_tiles program = true grid = grid fft_filter!(y, x, spectrum, roots, tiles)
        launch()
        CHECK || continue
        expected = filter_direct(signal, filters, rows)
        difference = maximum(abs.(Array(y) .- expected))
        hosts = maximum(abs.(filter_host!(result, signal, filters, N, S) .- expected))
        what = each ? "a filter for each pair" : "one filter"
        @printf(
            "filter, %s of %d coefficients, %d signals of %d samples: largest difference from the sums in Float64 %.2e of %.1f (FFTW on the host: %.2e)\n",
            what, K, signals, rows, difference, maximum(abs, expected), hosts,
        )
        check(difference <= 2.0f-5 * maximum(abs, expected), "filter: the NPU's signals are not the sums")
        total() = begin
            copyto!(x, signal)
            launch()
            copyto!(result, y)
        end
        summarize(
            "filter $(signals)x$(rows), $K, $what", timed(launch), timed(total), timed_host(() -> filter_host!(result, signal, filters, N, S));
            # Two transforms and the product for each block of a pair of signals.
            operations = (2 * 10 * (N ÷ 2) * round(Int, log2(N)) + 6N) * blocks * (signals ÷ 2), bytes = sizeof(signal) + sizeof(result),
        )
    end

    # The same sums directly, for short filters.
    for K in fir
        taps = lowpass(K, 0.125)
        (tm, tn) = (64, 16)
        km = 16 * cld(tm + K - 1, 16)
        rows = (S * blocks) ÷ tm * tm
        columns = 32 * tn
        signal = randn(rng, Float32, rows + km - tm, columns)
        x, y = NPUArray(signal), NPUArray{Float32}(undef, rows, columns)
        tiles, h = nt.Constant((tm, tn, km)), nt.Constant(Tuple(taps))
        launch() = @npu grid = (32,) fir!(y, x, h, tiles)
        REPORT && IRON.@device_code_tiles program = true grid = (32,) fir!(y, x, h, tiles)
        launch()
        CHECK || continue
        expected = filter_direct(signal, reshape(taps, K, 1), rows)
        difference = maximum(abs.(Array(y) .- expected))
        @printf("filter, the sums of %d coefficients directly: largest difference from the sums in Float64 %.2e\n", K, difference)
        check(difference <= 2.0f-5 * maximum(abs, expected), "filter: the NPU's sums are not the host's")
        result = zeros(Float32, rows, columns)
        total() = begin
            copyto!(x, signal)
            launch()
            copyto!(result, y)
        end
        summarize(
            "filter $(columns)x$(rows), $K, directly", timed(launch), timed(total), timed_host(() -> fir_host!(result, signal, taps));
            operations = 2 * K * rows * columns, bytes = sizeof(signal) * km ÷ tm + sizeof(result),
        )
    end

    # The same in the types that the vector unit multiplies directly, for signals of
    # whole numbers, which every type holds. A tile has 256 rows: a transfer moves
    # the rows of a tile in one run, and runs of 512 bytes move fastest.
    for K in filter(<=(17), collect(fir)), T in (BFloat16, Int16)
        taps = lowpass(K, 0.125)
        (tm, tn) = (256, 8)
        lanes = T === Int16 ? 64 : 16
        km = lanes * cld(tm + K - 1, lanes)
        rows = (S * blocks) ÷ tm * tm
        columns = 32 * tn
        whole = rand(rng, -255:255, rows + km - tm, columns)
        signal = T.(whole)
        O = T === Int16 ? Int16 : Float32
        x, y = NPUArray(signal), NPUArray{O}(undef, rows, columns)
        tiles = nt.Constant((tm, tn, km))
        quantized = round.(Int16, taps .* 2^FRACTION)
        h = nt.Constant(T === Int16 ? Tuple(quantized) : Tuple(BFloat16.(taps)))
        kernel = T === Int16 ? fir_shifted! : fir_mac!
        launch() = @npu grid = (32,) kernel(y, x, h, tiles)
        REPORT && IRON.@device_code_tiles program = true grid = (32,) kernel(y, x, h, tiles)
        launch()
        CHECK || continue
        expected = filter_direct(Float32.(whole), reshape(taps, K, 1), rows)
        # The host in its best type for each: `Float32`, and `Int16` with the same whole coefficients.
        hosts_signal = T === Int16 ? signal : Float32.(whole)
        hosts_taps, scale = T === Int16 ? (Tuple(quantized), s -> s >> FRACTION) : (Tuple(taps), identity)
        result = zeros(O, rows, columns)
        fir_host!(result, hosts_signal, hosts_taps, scale)
        difference = maximum(abs.(Array(y) .- expected))
        @printf(
            "filter, the sums of %d coefficients directly in %s: largest difference from the sums in Float64 %.2e of %.1f (the host in %s: %.2e)\n",
            K, T, difference, maximum(abs, expected), eltype(hosts_signal), maximum(abs.(result .- expected)),
        )
        T === Int16 && check(Array(y) == result, "filter: the NPU's sums of Int16 are not the host's")
        T === BFloat16 && check(difference <= 4.0f-3 * maximum(abs, expected), "filter: the NPU's sums of BFloat16 are not the host's")
        back = zeros(O, rows, columns)
        total() = begin
            copyto!(x, signal)
            launch()
            copyto!(back, y)
        end
        summarize(
            "filter $(columns)x$(rows), $K, directly, $T", timed(launch), timed(total), timed_host(() -> fir_host!(result, hosts_signal, hosts_taps, scale));
            operations = 2 * K * rows * columns, bytes = sizeof(signal) * km ÷ tm + sizeof(result),
        )
        # A program whose data is in the NPU's arrays pays no copies: the signal is made
        # in the array, and the result is read where it is. The host does the same in its own.
        pattern, hosts_pattern = signal[1:4096], hosts_signal[1:4096]
        in_place() = begin
            IRON.on_host(data -> repeated!(data, pattern), x; read = false)
            launch()
            IRON.on_host(sum, y; write = false)
        end
        on_the_host() = begin
            repeated!(hosts_signal, hosts_pattern)
            fir_host!(result, hosts_signal, hosts_taps, scale)
            sum(result)
        end
        there, here = timed(in_place), timed_host(on_the_host)
        @printf(
            "    with the signal made in the array and the result added up there: NPU %8.3f ms  host (%d threads) %8.3f ms  NPU/host %6.2f\n",
            there.min, Threads.nthreads(), here.min, there.min / here.min,
        )
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
