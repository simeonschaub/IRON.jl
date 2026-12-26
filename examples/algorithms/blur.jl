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
# - Along the rows a window is whole columns of a tile, which `nt.extract`
#   gives one at a time.
# - Down the columns a window starts within a column, and there is no part of
#   a tile that does (see `column_windows!` below for the error). The ways
#   around it here: a product with a band matrix, for the element types that
#   have products, and loading every tile once for each row of the window.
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
# The same sum with a tile at a time added to `sum`, for tiles that are loaded:
# a core then holds one of them, not all.
@inline added(sum, tile::F, k) where {F} = sum
@inline added(sum, tile::F, k, w, rest...) where {F} = added(sum .+ w .* tile(k), tile, k + 1, rest...)

# The blur along the rows of `down`, a tile with `2r` more columns than the
# result: for each column of the result the weighted sum of `2r + 1` columns.
@inline function along_rows(down, weights, tm, tn)
    out = zeros(eltype(down), tm, tn)
    for c in 1:tn
        out = nt.insert(out, (1, c), weighted(k -> nt.extract(down, (1, c + k - 1), (tm, 1)), 1, weights...))
    end
    return out
end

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
    for i in 1:nt.num_tiles(y, 1, (tm, tn))
        down = muladd(b, nt.load(halo, (i, j)), zeros(eltype(y) <: Integer ? Int32 : Float32, tm, kn))
        nt.store(y, (i, j), scale(along_rows(down, weights, tm, tn)))
    end
    return nothing
end

"""
    blur_shifted!(y, x, weights, tiles)

The same blur for any element type that has a broadcast, with the pass down the
columns as a sum of tiles that start a row apart: the host sends every pixel
`2r + 1` times.
"""
function blur_shifted!(y, x, weights, tiles)
    tm, tn, r = tiles
    j = nt.bid(1)
    rows = nt.eachtile(x, (tm, tn + 2r); step = (1, tn))
    for i in 1:nt.num_tiles(y, 1, (tm, tn))
        row(k) = nt.load(rows, (tm * (i - 1) + k, j))
        down = added(weights[1] .* row(1), row, 2, Base.tail(weights)...)
        nt.store(y, (i, j), along_rows(down, weights, tm, tn))
    end
    return nothing
end

# What cannot be written: the windows down the columns as parts of the tile.
# IRON answers "a part of a tile that is not contiguous, as the first rows of a
# matrix, is the second factor of `muladd` only".
function column_windows!(y, x, weights, tiles)
    tm, tn, r = tiles
    j = nt.bid(1)
    t = nt.load(nt.eachtile(x, (tm + 2r, tn); step = (tm, tn)), (1, j))
    nt.store(y, (1, j), weighted(k -> nt.extract(t, (k, 1), (tm, tn)), 1, weights...))
    return nothing
end

# --- on the host ----------------------------------------------------------------------------

# `image` with a border of `r` pixels around it that repeats its outermost
# pixels, and zeros up to `size`, in `padded`.
function with_border!(padded, image, r)
    H, W = size(image)
    fill!(padded, zero(eltype(padded)))
    @inbounds for c in 1:(W + 2r), i in 1:(H + 2r)
        padded[i, c] = image[clamp(i - r, 1, H), clamp(c - r, 1, W)]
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
# a thread to a share of the strips. `S` is the type of the sums and `scale`
# what makes a pixel of a sum.
function blur_host!(out, image, weights, ::Type{S}, scale; strip = 64) where {S}
    H, W = size(image)
    r = length(weights) ÷ 2
    strips = [c:min(c + strip - 1, W) for c in 1:strip:W]
    Threads.@threads for columns in strips
        down = zeros(S, H, length(columns) + 2r)
        @inbounds for (n, c) in enumerate((first(columns) - r):(last(columns) + r))
            source = clamp(c, 1, W)
            for (k, w) in enumerate(weights)
                @simd for i in 1:H
                    down[i, n] += S(w) * S(image[clamp(i + k - 1 - r, 1, H), source])
                end
            end
        end
        @inbounds for (n, c) in enumerate(columns)
            @simd for i in 1:H
                sum = zero(S)
                for (k, w) in enumerate(weights)
                    sum += S(w) * down[i, n + k - 1]
                end
                out[i, c] = scale(sum)
            end
        end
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
            expected = blur_host!(zeros(Float32, H, W), image, floats, Float32, identity)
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
                "blur BFloat16 $(H)x$(W), band", timed(launch), timed(whole), timed_host(() -> blur_host!(result, image, floats, Float32, identity));
                operations = 2 * 2 * (2r + 1) * H * W, bytes = sizeof(BFloat16) * (H + 2r) * (W + 2r) + sizeof(Float32) * H * W,
            )
        end
    end

    # `Int8` pixels and whole weights: the sums are divided by `4^2r` and
    # rounded, halves upwards.
    let (tm, tn, km, kn) = (64, 24, 72, 32), image = rand(rng, Int8, H, W)
        shift = 4r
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
            rounded = s -> ((s + (1 << (shift - 1))) >> shift) % Int8
            expected = blur_host!(zeros(Int8, H, W), image, weights, Int32, rounded)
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
                "blur Int8 $(H)x$(W), band", timed(launch), timed(whole), timed_host(() -> blur_host!(result, image, weights, Int32, rounded));
                operations = 2 * 2 * (2r + 1) * H * W, bytes = (H + 2r) * (W + 2r) + H * W,
            )
        end
    end

    # `Float32` pixels, for which there is no product: every tile is loaded
    # `2r + 1` times.
    let (tm, tn) = (64, 32), image = rand(rng, Float32, H, W)
        floats = map(w -> Float32(w) / total, weights)
        x, y = NPUArray{Float32}(undef, H + 2r, W + 2r), NPUArray{Float32}(undef, H, W)
        grid = (cld(W, tn),)
        tiles = nt.Constant((tm, tn, r))
        launch() = @npu grid = grid blur_shifted!(y, x, nt.Constant(floats), tiles)
        REPORT && IRON.@device_code_tiles program = true grid = grid blur_shifted!(y, x, nt.Constant(floats), tiles)
        IRON.on_host(p -> with_border!(p, image, r), x; read = false)
        launch()
        if CHECK
            expected = blur_host!(zeros(Float32, H, W), image, floats, Float32, identity)
            difference = maximum(abs.(Array(y) .- expected))
            println("blur, Float32 by tiles a row apart: largest difference from the host ", difference)
            check(difference <= 1.0f-5, "blur: the NPU's image of Float32 is not the host's")
            result = zeros(Float32, H, W)
            whole() = begin
                IRON.on_host(p -> with_border!(p, image, r), x; read = false)
                launch()
                copyto!(result, y)
            end
            summarize(
                "blur Float32 $(H)x$(W), shifted", timed(launch), timed(whole), timed_host(() -> blur_host!(result, image, floats, Float32, identity));
                operations = 2 * 2 * (2r + 1) * H * W, bytes = sizeof(Float32) * ((2r + 1) * (H + 2r) * (W + 2r) + H * W),
            )
        end
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
