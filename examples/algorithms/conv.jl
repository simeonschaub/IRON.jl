# A convolution written with tile operations, next to `nt.conv!`, the library's
# kernel for it, whose core code is written by hand.
#
# Both kernels here are one product of tiles for all positions and channels at
# once. A core fills a tile with patches of the image, a row for each position of
# the result and a column for each element of a kernel, and multiplies it with
# the weights. The product adds in another order than `nt.conv!`: with whole
# numbers in the images, as here, the results are the same.
#
# - `conv_patches!` is the convolution alone.
# - `conv_pooled!` adds a bias, `relu` and a max pooling, which are operations of
#   tiles too: a row of its results is whole vectors, so that the positions of a
#   window are parts of tiles. It loads an image in a tile that is larger, and the
#   memory tiles add the zeros (`nt.memory_tile_padding`).
#
#     IRON_RUN=1 julia --project=examples -t 4 examples/algorithms/conv.jl

include(joinpath(@__DIR__, "common.jl"))
import NNlib
using NNlib: relu, conv, maxpool

"""
    conv_patches!(y, w, x, sizes)

The convolution of the images `x` (`W x H x Cin x N`) with the kernels `w` (`KW x KH x Cin x C`)
as one product of tiles, for `sizes = (W, H, Cin, KW, KH, C, B)`. The result `y` is
`W - KW + 1 x H - KH + 1 x C x N`.

- A row of the result is computed for `width` positions, whole vectors: more than the image has,
  whose rows are loaded with zeros behind them. The memory tiles add these, and leave out the
  results that they give.
- `patches` has the element of the image that each element of a kernel meets at each position. For
  one element of a kernel that is a part of the image, `width x rows` from that element on.
  `NNlib.conv` turns its kernels round, so the last element of a kernel is the first of the image.
- A core has `1 / B` of the rows at a time, so that `patches` fits its memory.
"""
function conv_patches!(y, w, x, sizes)
    W, H, Cin, KW, KH, C, B = sizes
    # Rounded up: a row of the results is whole vectors of 16.
    width = 16 * cld(W - KW + 1, 16)
    # A block has `1 / B` of the rows, which `B` divides.
    rows = (H - KH + 1) ÷ B
    lanes = width % 32 == 0 ? 32 : 16
    padded = lanes * cld(width + KW - 1, lanes)     # the width of the image with its zeros
    n = nt.bid(1)
    image = nt.load(x, (1, 1, 1, n), (padded, H, Cin, 1))
    weights = nt.load(w, (1, 1, 1, 1), (KW, KH, Cin, C))
    results = zeros(BFloat16, width, rows * B, C, 1)
    for block in 1:B
        patches = zeros(BFloat16, width, rows, KW, KH, Cin)
        for ci in 1:Cin, kh in 1:KH, kw in 1:KW
            first_position = (KW - kw + 1, KH - kh + 1 + (block - 1) * rows, ci)
            part = nt.extract(image, first_position, (width, rows, 1); step = (1, 1, 1))
            patches = nt.insert(patches, (1, 1, kw, kh, ci), part)
        end
        products = muladd(reshape(patches, width * rows, :), reshape(weights, :, C), zeros(Float32, width * rows, C))
        results = nt.insert(results, (1, block, 1, 1), BFloat16.(reshape(products, width, rows, C)))
    end
    nt.store(y, (1, 1, 1, n), results)
    return nothing
end
nt.memory_tile_padding(::typeof(conv_patches!)) = true

# The times of `conv_patches!` for `images` and `kernels`, in blocks of `1 / B` of the rows, whose
# results are `expected`: of the launch, and with the copies.
function patches_times(images, kernels, expected, B)
    (W, H, Cin, N), (KW, KH, _, C) = size(images), size(kernels)
    x, w, y = NPUArray(images), NPUArray(kernels), NPUArray{BFloat16}(undef, size(expected))
    sizes = nt.Constant((W, H, Cin, KW, KH, C, B))
    launch() = @npu grid = (N,) conv_patches!(y, w, x, sizes)
    REPORT && IRON.@device_code_tiles program = true grid = (N,) conv_patches!(y, w, x, sizes)
    total() = (copyto!(x, images); launch(); Array(y))
    total()
    CHECK || return nothing
    check(Array(y) == expected, "conv: the results of `conv_patches!` are not the host's")
    return timed(launch), timed(total)
end

"""
    conv_pooled!(y, w, b, x, sizes)

A convolution of the images `x` (`W x H x Cin x N`) with the kernels `w` (`KW x KH x Cin x C`)
and a bias `b` (`1 x C`), `relu`, and a max pooling of `window x window`, as one product of tiles, for
`sizes = (W, H, Cin, KW, KH, C, window, B)`. The result `y` is `(W - KW + 1) ÷ window x (H - KH + 1) ÷ window x C x N`.

- A row of the result is computed for `width` positions, whole vectors and whole windows: more
  than the image has, whose rows are loaded with zeros behind them. The memory tiles add these,
  and leave out the results that they give.
- `patches` has the element of the image that each element of a kernel meets at each position. For
  one element of a kernel that is a part of the image, `width x rows` from that element on.
  `NNlib.conv` turns its kernels round, so the last element of a kernel is the first of the image.
- `relu` comes after the pooling, on a part of the elements, as it commutes with `max`.
- A core has `1 / B` of the rows at a time, so that `patches` fits its memory.
"""
function conv_pooled!(y, w, b, x, sizes)
    W, H, Cin, KW, KH, C, window, B = sizes
    # Rounded up: a row of the results is whole vectors of 16 and whole windows.
    width = lcm(16, window) * cld(W - KW + 1, lcm(16, window))
    # Rounded down: as `maxpool`, only whole windows. A block has `1 / B` of them.
    rows = window * ((H - KH + 1) ÷ window) ÷ B
    lanes = width % 32 == 0 ? 32 : 16
    padded = lanes * cld(width + KW - 1, lanes)     # the width of the image with its zeros
    PW, PH = width ÷ window, rows ÷ window
    n = nt.bid(1)
    image = nt.load(x, (1, 1, 1, n), (padded, H, Cin, 1))
    weights = nt.load(w, (1, 1, 1, 1), (KW, KH, Cin, C))
    bias = nt.load(b, (1, 1), (1, C))
    pooled = zeros(BFloat16, PW, PH * B, C, 1)
    for block in 1:B
        patches = zeros(BFloat16, width, rows, KW, KH, Cin)
        for ci in 1:Cin, kh in 1:KH, kw in 1:KW
            first_position = (KW - kw + 1, KH - kh + 1 + (block - 1) * rows, ci)
            part = nt.extract(image, first_position, (width, rows, 1); step = (1, 1, 1))
            patches = nt.insert(patches, (1, 1, kw, kh, ci), part)
        end
        products = muladd(reshape(patches, width * rows, :), reshape(weights, :, C), zeros(Float32, width * rows, C))
        sums = BFloat16.(products .+ bias)
        largest = maximum(reshape(sums, window, PW, window, PH, C); dims = (1, 3))
        pooled = nt.insert(pooled, (1, block, 1, 1), relu.(reshape(largest, PW, PH, C)))
    end
    nt.store(y, (1, 1, 1, n), pooled)
    return nothing
end
nt.memory_tile_padding(::typeof(conv_pooled!)) = true

# `conv_pooled!` and the same with `@fuse`, which is `nt.conv!` with the function and the pooling in its
# kernel, for `images`, `kernels` and a `bias` for each channel, in blocks of `1 / B` of the rows.
function pooled(images, kernels, bias, B; window = 2)
    (W, H, Cin, N), (KW, KH, _, C) = size(images), size(kernels)
    x, w, b, b4 = NPUArray(images), NPUArray(kernels), NPUArray(permutedims(bias)), NPUArray(reshape(bias, 1, 1, C, 1))
    y, Y = (NPUArray{BFloat16}(undef, (W - KW + 1) ÷ window, (H - KH + 1) ÷ window, C, N) for _ in 1:2)
    sizes = nt.Constant((W, H, Cin, KW, KH, C, window, B))
    launch() = @npu grid = (N,) conv_pooled!(y, w, b, x, sizes)
    REPORT && IRON.@device_code_tiles program = true grid = (N,) conv_pooled!(y, w, b, x, sizes)
    total() = (copyto!(x, images); launch(); Array(y))
    fused() = @fuse Y .= BFloat16.(maxpool(relu.(conv(x, w) .+ b4), (window, window)))
    total()
    fused()
    CHECK || return nothing
    expected = BFloat16.(maxpool(relu.(conv(Float32.(images), Float32.(kernels)) .+ reshape(Float32.(bias), 1, 1, C, 1)), (window, window)))
    check(Array(y) == expected, "conv: the pooled results are not the host's")
    check(Array(Y) == expected, "conv: the pooled results of `@fuse` are not the host's")
    l, t, f = timed(launch), timed(total), timed(fused)
    @printf(
        "    pooled, with bias and `relu`: launch %8.3f ms  with copies %8.3f ms  (%.0f cycles an image of a core)  `@fuse` launch %8.3f ms\n",
        l.min, t.min, l.min * 1.0e-3 * l.clock * 1.0e6 * 32 / N, f.min,
    )
    return nothing
end

function main(; N = 256, layers = (((28, 28, 1), (5, 5), 6, 3), ((12, 12, 6), (5, 5), 16, 2)))
    RUN || return println("conv: set IRON_RUN=1 to run it on the NPU")
    rng = Xoshiro(7)
    for ((W, H, Cin), (KW, KH), C, B) in layers
        kernel = IRON.ConvKernel{1, (W, H, Cin), (KW, KH), C, Nothing, BFloat16}()
        output = IRON.conv_geometry(kernel).output
        images = BFloat16.(rand(rng, -2:2, W, H, Cin, N))
        kernels = BFloat16.(rand(rng, -2:2, KW, KH, Cin, C))
        wide, wide_kernels = Float32.(images), Float32.(kernels)
        expected = BFloat16.(conv(wide, wide_kernels))

        columns = IRON.pack_conv_weights!(zeros(BFloat16, 16, IRON.weight_columns(kernel)), kernels, (), kernel)
        x, w, y = NPUArray(reshape(images, :, N)), NPUArray(columns), NPUArray{BFloat16}(undef, output, N)
        by_hand() = @npu nt.conv!(y, w, x, nt.Constant(kernel))
        REPORT && IRON.@device_code_tiles program = true nt.conv!(y, w, x, nt.Constant(kernel))
        by_hand()
        check(reshape(Array(y), size(expected)) == expected, "conv: the results of `nt.conv!` are not the host's")

        times = patches_times(images, kernels, expected, B)
        if CHECK
            launch, total = times
            summarize(
                "conv $(W)x$(H)x$(Cin) to $C, $N images", launch, total, timed_host(() -> conv(wide, wide_kernels));
                operations = 2 * KW * KH * Cin * output * N, bytes = sizeof(images) + sizeof(expected),
            )
            @printf("    `nt.conv!`, the kernel written by hand: launch %8.3f ms\n", timed(by_hand).min)
        end
        pooled(images, kernels, BFloat16.(rand(rng, -3:3, C)), Cin == 1 ? 3 : 2)
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
