# A separable blur of an image: every pixel becomes a weighted mean of the
# pixels of a window around it, first down the columns and then along the rows.
# Past its borders the image continues with its outermost pixels.
#
# A grid point is a strip of columns of the image, which a core blurs a tile at
# a time. A tile is loaded with a border of `r` pixels on every side, which it
# shares with its neighbors.
#
# What tile operations there are for the two passes:
#
# - A window is a part of a tile at a step: `nt.extract(tile, (k, 1), shape;
#   step = (1, n))` is the part that starts `k - 1` rows down, and with a step
#   along the columns the one that starts `k - 1` columns in. The parts
#   overlap, and are read where they are in the tile. A pass is one broadcast
#   over the `2r + 1` parts.
# - The pass down the columns is also a product with a band matrix, for the
#   element types that have products: the two kernels below do it both ways.
# - A tile cannot start before the first element of its array, so the host
#   copies the image into an array with the border around it.
#
#     IRON_RUN=1 julia --project=examples -t 2 examples/algorithms/blur.jl

include(joinpath(@__DIR__, "common.jl"))

# The weights of a binomial window of radius `r`, which add up to `4^r`.
binomial_weights(r) = ntuple(k -> binomial(2r, k - 1), 2r + 1)

# The sum of `weights[k] .* tile(k)` over the weights, from `k` on. A tuple is
# taken apart by its type: a core has no indexing of one by a loop counter
# ("no lowering for julia.boundscheck").
@inline weighted(tile::F, k, w) where {F} = w .* tile(k)
@inline weighted(tile::F, k, w, rest...) where {F} = w .* tile(k) .+ weighted(tile, k + 1, rest...)
# The blur along the rows of `down`, a tile with `2r` more columns than the
# result: the weighted sum of its parts of `tn` columns, a column apart.
@inline along_rows(down, weights, tm, tn) = weighted(k -> nt.extract(down, (1, k), (tm, tn); step = (tm, 1)), 1, weights...)

# The sums divided by 2^8 and rounded, halves upwards. The shift is a literal:
# a core shifts by nothing else. It rounds down, so half is added first.
@inline shifted8(sums) = (sums .+ 128) .>> 8

"""
    blur_band!(y, x, band, weights, tiles)

The blur of the image in `x`, which has a border of `r` pixels around it, with
the pass down the columns as a product: `band` is the matrix of `tm` rows that
has the weights of the window of row `i` in the columns `i` to `i + 2r`, and
`tiles` are the rows and columns `(tm, tn)` of a tile of the result and those
`(km, kn)` of the tile it is computed from, `2r` more or, where a product asks
for multiples of 8, as many more as it takes, with weights of zero for them.
For `BFloat16` with sums of `Float32`, and for `Int8` with sums of `Int32`.
"""
function blur_band!(y, x, band, weights, scale, tiles)
    tm, tn, km, kn = tiles
    j = nt.bid(1)
    halo = nt.eachtile(x, (km, kn); step = (tm, tn))
    b = nt.load(band, (1, 1), (tm, km))
    for i in 1i32:nt.num_tiles(y, 1, (tm, tn))
        down = muladd(b, nt.load(halo, (i, j)), zeros(eltype(y) <: Integer ? Int32 : Float32, tm, kn))
        nt.store(y, (i, j), scale(along_rows(down, weights, tm, tn)))
    end
    return nothing
end

"""
    blur_windows!(y, x, weights, tiles)

The same blur for any element type that has a broadcast, with both passes over
parts of a tile: `tiles` are the rows and columns `(tm, tn)` of a tile of the
result, the rows `km` of the tile it is computed from, a multiple of the 16
that are read at a time and at least `tm + 2r`, and `r`.
"""
function blur_windows!(y, x, weights, tiles)
    tm, tn, km, r = tiles
    j = nt.bid(1)
    halo = nt.eachtile(x, (km, tn + 2r); step = (tm, tn))
    for i in 1i32:nt.num_tiles(y, 1, (tm, tn))
        t = nt.load(halo, (i, j))
        down = weighted(k -> nt.extract(t, (k, 1), (tm, tn + 2r); step = (1, tn + 2r)), 1, weights...)
        nt.store(y, (i, j), along_rows(down, weights, tm, tn))
    end
    return nothing
end

# --- on the host ----------------------------------------------------------------------------

# `image` with a border of `r` pixels around it that repeats its outermost
# pixels, and zeros up to `size`, in `padded`.
function with_border!(padded, image, r)
    H, W = size(image)
    rows = size(padded, 1)
    Threads.@threads for c in 1:size(padded, 2)
        column = view(padded, :, c)
        if c > W + 2r
            fill!(column, zero(eltype(padded)))
        else
            source = view(image, :, clamp(c - r, 1, W))
            fill!(view(column, 1:r), source[1])
            copyto!(column, r + 1, source, 1, H)
            fill!(view(column, (H + r + 1):(H + 2r)), source[H])
            fill!(view(column, (H + 2r + 1):rows), zero(eltype(padded)))
        end
    end
    return padded
end

# The band matrix of `tm` rows and `km` columns of the weights.
function band_matrix(::Type{T}, weights, tm, km) where {T}
    band = zeros(T, tm, km)
    for i in 1:tm, (k, w) in enumerate(weights)
        band[i, i + k - 1] = w
    end
    return band
end

# The host's version: both passes for the rows of a strip of columns at a time,
# a thread to a share of the strips, over the image with its border, so that
# the loops are nothing but sums of products that the compiler makes vector
# code of. `S` is the type of the sums and `scale` what makes a pixel of a sum.
# `buffers` are the image with its border and the sums of every strip, which a
# caller keeps between calls.
@inline function sum_down(x, i, c, weights::NTuple{K, Any}, ::Type{S}) where {K, S}
    sum = zero(S)
    for k in 1:K
        sum += S(weights[k]) * S(@inbounds x[i + k - 1, c])
    end
    return sum
end

@inline function sum_along(x, i, n, weights::NTuple{K, Any}, ::Type{S}) where {K, S}
    sum = zero(S)
    for k in 1:K
        sum += S(weights[k]) * @inbounds x[i, n + k - 1]
    end
    return sum
end

function blur_strip!(out, padded, down, columns, weights::NTuple{K, Any}, ::Type{S}, scale::F) where {K, S, F}
    H = size(out, 1)
    @inbounds for n in 1:(length(columns) + K - 1)
        c = first(columns) + n - 1
        @simd ivdep for i in 1:H
            down[i, n] = sum_down(padded, i, c, weights, S)
        end
    end
    @inbounds for (n, c) in enumerate(columns)
        @simd ivdep for i in 1:H
            out[i, c] = scale(sum_along(down, i, n, weights, S))
        end
    end
    return nothing
end

const STRIP = 32

function blur_buffers(image, weights, ::Type{S}) where {S}
    H, W = size(image)
    r = length(weights) ÷ 2
    return (zeros(eltype(image), H + 2r, W + 2r), [Matrix{S}(undef, H, STRIP + 2r) for _ in 1:cld(W, STRIP)])
end

function blur_host!(out, image, weights, ::Type{S}, scale, buffers = blur_buffers(image, weights, S)) where {S}
    W = size(image, 2)
    padded, sums = buffers
    with_border!(padded, image, length(weights) ÷ 2)
    # Converted here: a conversion that can fail keeps a loop from becoming vector code.
    converted = map(S, weights)
    Threads.@threads for s in 1:cld(W, STRIP)
        blur_strip!(out, padded, sums[s], ((s - 1) * STRIP + 1):min(s * STRIP, W), converted, S, scale)
    end
    return out
end

function main(; H = 1024, W = 1024, r = 2)
    RUN || return println("blur: set IRON_RUN=1 to run it on the NPU")
    rng = Xoshiro(3)
    weights = binomial_weights(r)
    total = 4^r

    # `BFloat16` pixels, whole numbers up to 255, and a result of `Float32`:
    # all sums are exact, so the results are the host's.
    let (tm, tn) = (64, 32), image = BFloat16.(rand(rng, 0:255, H, W))
        floats = map(w -> Float32(w) / total, weights)
        x, y = NPUArray{BFloat16}(undef, H + 2r, W + 2r), NPUArray{Float32}(undef, H, W)
        band = NPUArray(band_matrix(BFloat16, floats, tm, tm + 2r))
        grid = (cld(W, tn),)
        tiles = nt.Constant((tm, tn, tm + 2r, tn + 2r))
        launch() = @npu grid = grid blur_band!(y, x, band, nt.Constant(floats), identity, tiles)
        REPORT && IRON.@device_code_tiles program = true grid = grid blur_band!(y, x, band, nt.Constant(floats), identity, tiles)
        IRON.on_host(p -> with_border!(p, image, r), x; read = false)
        launch()
        if CHECK
            # The host has the pixels as `Float32`, the type it computes fastest in.
            pixels = Float32.(image)
            expected = blur_host!(zeros(Float32, H, W), pixels, floats, Float32, identity)
            buffers = blur_buffers(pixels, floats, Float32)
            difference = maximum(abs.(Array(y) .- expected))
            println("blur, BFloat16 by a band matrix: largest difference from the host ", difference)
            check(difference <= 1.0f-4, "blur: the NPU's image of BFloat16 is not the host's")
            result = zeros(Float32, H, W)
            whole() = begin
                IRON.on_host(p -> with_border!(p, image, r), x; read = false)
                launch()
                copyto!(result, y)
            end
            summarize(
                "blur BFloat16 $(H)x$(W), band", timed(launch), timed(whole), timed_host(() -> blur_host!(result, pixels, floats, Float32, identity, buffers));
                operations = 2 * 2 * (2r + 1) * H * W, bytes = sizeof(BFloat16) * (H + 2r) * (W + 2r) + sizeof(Float32) * H * W,
            )
        end
    end

    # `Int8` pixels and whole weights: the sums are divided by `4^2r` and
    # rounded, halves upwards.
    let (tm, tn, km, kn) = (64, 24, 72, 32), image = rand(rng, Int8, H, W)
        r == 2 || error("the blur of Int8 here is for r = 2")
        scale = shifted8
        x, y = NPUArray{Int8}(undef, H + 2r, W + 2r), NPUArray{Int8}(undef, H, W)
        band = NPUArray(band_matrix(Int8, weights, tm, km))
        grid = (cld(W, tn),)
        tiles = nt.Constant((tm, tn, km, kn))
        ints = nt.Constant(map(Int32, weights))
        launch() = @npu grid = grid blur_band!(y, x, band, ints, scale, tiles)
        REPORT && IRON.@device_code_tiles program = true grid = grid blur_band!(y, x, band, ints, scale, tiles)
        IRON.on_host(p -> with_border!(p, image, r), x; read = false)
        launch()
        if CHECK
            # The sums of pixels of `Int8` and these weights are within `Int16`.
            rounded = s -> ((s + oftype(s, 128)) >> 8) % Int8
            expected = blur_host!(zeros(Int8, H, W), image, weights, Int32, rounded)
            buffers = blur_buffers(image, weights, Int16)
            check(blur_host!(zeros(Int8, H, W), image, weights, Int16, rounded, buffers) == expected, "blur: the host's sums of Int16 are not those of Int32")
            wrong = count(Array(y) .!= expected)
            println("blur, Int8 by a band matrix: ", wrong, " pixels differ from the host's")
            check(wrong == 0, "blur: the NPU's image of Int8 is not the host's")
            result = zeros(Int8, H, W)
            whole() = begin
                IRON.on_host(p -> with_border!(p, image, r), x; read = false)
                launch()
                copyto!(result, y)
            end
            summarize(
                "blur Int8 $(H)x$(W), band", timed(launch), timed(whole), timed_host(() -> blur_host!(result, image, weights, Int16, rounded, buffers));
                operations = 2 * 2 * (2r + 1) * H * W, bytes = (H + 2r) * (W + 2r) + H * W,
            )
        end
    end

    # `Float32` pixels, for which there is no product: both passes over
    # parts of the tile. A tile has 16 more rows than its result, as it is
    # read 16 rows at a time, so the array has that many more than the image.
    let (tm, tn, km) = (64, 32, 80), image = rand(rng, Float32, H, W)
        floats = map(w -> Float32(w) / total, weights)
        x, y = NPUArray{Float32}(undef, H + km - tm, W + 2r), NPUArray{Float32}(undef, H, W)
        grid = (cld(W, tn),)
        tiles = nt.Constant((tm, tn, km, r))
        launch() = @npu grid = grid blur_windows!(y, x, nt.Constant(floats), tiles)
        REPORT && IRON.@device_code_tiles program = true grid = grid blur_windows!(y, x, nt.Constant(floats), tiles)
        IRON.on_host(p -> with_border!(p, image, r), x; read = false)
        launch()
        if CHECK
            expected = blur_host!(zeros(Float32, H, W), image, floats, Float32, identity)
            buffers = blur_buffers(image, floats, Float32)
            difference = maximum(abs.(Array(y) .- expected))
            println("blur, Float32 by parts of a tile: largest difference from the host ", difference)
            check(difference <= 1.0f-5, "blur: the NPU's image of Float32 is not the host's")
            result = zeros(Float32, H, W)
            whole() = begin
                IRON.on_host(p -> with_border!(p, image, r), x; read = false)
                launch()
                copyto!(result, y)
            end
            summarize(
                "blur Float32 $(H)x$(W), parts", timed(launch), timed(whole), timed_host(() -> blur_host!(result, image, floats, Float32, identity, buffers));
                operations = 2 * 2 * (2r + 1) * H * W, bytes = sizeof(Float32) * ((H + km - tm) * (W + 2r) + H * W),
            )
        end
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
