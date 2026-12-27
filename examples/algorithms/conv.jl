# A convolution written with tile operations, next to `nt.conv!`, the library's
# kernel for it, whose core code is written by hand.
#
# - An image is a column of `x`, `W x H x Cin` elements, and its result a column
#   of `y`, as `reshape` gives them from arrays of `W x H x C x N`.
# - The weights are the 16 rows of `w`: a column for each element of a kernel,
#   with an output channel in each row, as `IRON.pack_conv_weights!` writes them
#   for `nt.conv!`. The 16 lanes of a vector are 16 output channels.
# - For every position of the result, a core adds the product of an element of
#   the image and a column of the weights to 16 sums of `Float32`: an element of
#   a tile is a number in a broadcast, and the vector unit multiplies it with
#   the lanes of `BFloat16` directly.
# - The 16 sums are stored one element at a time, since the channels of a
#   result are planes of an image and not neighbors.
#
# Both kernels compute the same sums in the same order, so their results are
# the same bits.
#
# `conv_patches!` below is a third form, one product of tiles for all positions
# and channels at once. With whole numbers in the images, as here, its results
# are the same too; the product adds in another order. It is the better choice
# for a convolution alone, which it computes in a third to a half of the time of
# `nt.conv!`. A convolution that is pooled uses `nt.conv!`: every other position
# in both directions is no part of a tile that a product can take, since the
# rows of an image are no multiple of the 16 lanes of a vector.
#
#     IRON_RUN=1 julia --project=examples -t 4 examples/algorithms/conv.jl

include(joinpath(@__DIR__, "common.jl"))
import NNlib

"""
    conv_tiles!(y, w, x, sizes)

The convolution of the images in the columns of `x` with the weights `w`, for
`sizes = (W, H, Cin, KW, KH, C, G)`: images of `W x H` with `Cin` channels,
kernels of `KW x KH`, `C` output channels, of which there are at most 16, and
`G` images for a grid point.
"""
function conv_tiles!(y, w, x, sizes)
    W, H, Cin, KW, KH, C, G = sizes
    OW, OH = W - KW + 1, H - KH + 1
    j = nt.bid(1)
    images = nt.load(x, (1, j), (W * H * Cin, G))
    weights = nt.load(w, (1, 1), (16, KW * KH * Cin))
    results = nt.Tile{BFloat16}(undef, OW * OH * C, G)
    for image in 1:G, oh in 0:(OH - 1), ow in 0:(OW - 1)
        sums = zeros(Float32, 16, 1)
        for ci in 0:(Cin - 1), kh in 0:(KH - 1), kw in 1:KW
            column = nt.extract(weights, (1, (ci * KH + kh) * KW + kw), (16, 1))
            sums = muladd.(Float32.(column), images[(ci * H + oh + kh) * W + ow + kw, image], sums)
        end
        value = BFloat16.(sums)
        for co in 1:C
            results[oh * OW + ow + 1 + (co - 1) * OW * OH, image] = value[co, 1]
        end
    end
    nt.store(y, (1, j), results)
    return nothing
end

"""
    conv_patches!(y, w, x, sizes, geometry)

The same convolution as one product of tiles, `results = patches * weights`, for
`sizes = (W, H, Cin, KW, KH, C, RC, B)` and `geometry = Val((W, KW, KH, P))`.

- A row of `patches` is a position of the result and a column an element of a
  kernel: column `k` is the image from the offset of element `k` on, so filling
  it is one copy of a part of the image at a step.
- The positions are all `W` of each row of the result, also the `KW - 1` at the
  end of a row that are of no result: so a column is one piece of the image.
  The host leaves them out when it reads the results.
- A core has the positions of `1 / B` of the rows at a time (`P` of them, a
  multiple of 16), so that `patches` fits its memory.
- A channel of an image is `RC` rows of `x`, a multiple of 16 with room for what
  the last column reads past the image; `w` is `KW * KH * Cin` rows of weights
  with a column for each output channel.
"""
function conv_patches!(y, w, x, sizes, geometry)
    W, H, Cin, KW, KH, C, RC, B = sizes
    P = (H - KH + 1) * W ÷ B                    # the positions of a block
    L = P + 16 * cld((KH - 1) * W + KW - 1, 16) # the elements of a channel that a block reads
    j = nt.bid(1)
    image = reshape(nt.load(x, (1, j), (RC * Cin, 1)), 16, RC * Cin ÷ 16)
    weights = nt.load(w, (1, 1), (KW * KH * Cin, C))
    results = nt.Tile{BFloat16}(undef, P, B * C)
    for block in 0:(B - 1)
        patches = nt.Tile{BFloat16}(undef, P, KW * KH * Cin)
        for ci in 0:(Cin - 1)
            chunk = reshape(identity.(nt.extract(image, (1, ci * (RC ÷ 16) + block * (P ÷ 16) + 1), (16, L ÷ 16); step = (16, 1))), L, 1)
            patches = filled(patches, chunk, ci, geometry)
        end
        sums = muladd(patches, weights, zeros(Float32, P, C))
        results = nt.insert(results, (1, block + 1), BFloat16.(sums))
    end
    nt.store(y, (1, j), reshape(results, P * B * C, 1))
    return nothing
end
# Column `ci * KW * KH + k` of `patches` for each element `k` of a kernel, from `chunk`, the
# part of channel `ci` that a block reads. A fold over a tuple and not a loop: a part at a
# step starts at a row that is known when the kernel is compiled, which an element of a
# tuple of constants is and a loop's counter is not.
filled(patches, chunk, ci, ::Val{S}) where {S} = foldl(ntuple(identity, Val(S[2] * S[3])); init = patches) do patches, k
    kh, kw = divrem(k - 1, S[2])
    nt.insert(patches, (1, ci * S[2] * S[3] + k), identity.(nt.extract(chunk, (kh * S[1] + kw + 1, 1), (S[4], 1); step = (1, 1))))
end

# `conv_patches!` for `images` and `kernels`: its launch, its launch with the images copied
# to the NPU and the results back, and whether the results are `expected`.
function patches_times(images, kernels, expected, B)
    (W, H, Cin, N), (KW, KH, _, C) = size(images), size(kernels)
    OW, OH = W - KW + 1, H - KH + 1
    P, K = OH * W ÷ B, KW * KH * Cin
    RC = 16 * cld(W * H + KW - 1, 16) + 16
    # The weights of a kernel's element in a row, in the order `NNlib.conv` reads the image in.
    weights = zeros(BFloat16, K, C)
    for c in 1:C, ci in 0:(Cin - 1), kh in 0:(KH - 1), kw in 1:KW
        weights[(ci * KH + kh) * KW + kw, c] = kernels[KW - kw + 1, KH - kh, ci + 1, c]
    end
    padded = zeros(BFloat16, RC, Cin, N)
    x, w, y = NPUArray(reshape(padded, RC * Cin, N)), NPUArray(weights), NPUArray{BFloat16}(undef, P * B * C, N)
    sizes, geometry = nt.Constant((W, H, Cin, KW, KH, C, RC, B)), nt.Constant(Val((W, KW, KH, P)))
    launch() = @npu grid = (N,) conv_patches!(y, w, x, sizes, geometry)
    REPORT && IRON.@device_code_tiles program = true grid = (N,) conv_patches!(y, w, x, sizes, geometry)
    # The results of a block are its positions for each channel, `(W, OH ÷ B, C, B)` of an image.
    result = zeros(BFloat16, OW, OH, C, N)
    total() = begin
        padded[1:(W * H), :, :] .= reshape(images, W * H, Cin, N)
        copyto!(x, reshape(padded, RC * Cin, N))
        launch()
        got = reshape(Array(y), W, OH ÷ B, C, B, N)
        for block in 1:B
            rows = ((block - 1) * (OH ÷ B) + 1):(block * (OH ÷ B))
            result[:, rows, :, :] .= @view got[1:OW, :, :, block, :]
        end
    end
    total()
    CHECK || return nothing
    check(result == expected, "conv: the results of `patches * weights` are not the host's")
    return timed(launch), timed(total)
end

function main(; N = 256, layers = (((28, 28, 1), (5, 5), 6, 3), ((12, 12, 6), (5, 5), 16, 1)))
    RUN || return println("conv: set IRON_RUN=1 to run it on the NPU")
    rng = Xoshiro(7)
    for ((W, H, Cin), (KW, KH), C, B) in layers
        kernel = IRON.ConvKernel{1, (W, H, Cin), (KW, KH), C, Nothing, BFloat16}()
        g = IRON.conv_geometry(kernel)
        images = BFloat16.(rand(rng, -2:2, W, H, Cin, N))
        kernels = BFloat16.(rand(rng, -2:2, KW, KH, Cin, C))
        columns = IRON.pack_conv_weights!(zeros(BFloat16, 16, IRON.weight_columns(kernel)), kernels, (), kernel)
        x, w = NPUArray(reshape(images, :, N)), NPUArray(columns)
        y, library = NPUArray{BFloat16}(undef, g.output, N), NPUArray{BFloat16}(undef, g.output, N)
        sizes, constant = nt.Constant((W, H, Cin, KW, KH, C, 1)), nt.Constant(kernel)
        launch() = @npu grid = (N,) conv_tiles!(y, w, x, sizes)
        by_hand() = @npu nt.conv!(library, w, x, constant)
        REPORT && IRON.@device_code_tiles program = true grid = (N,) conv_tiles!(y, w, x, sizes)
        REPORT && IRON.@device_code_tiles program = true nt.conv!(library, w, x, constant)
        launch()
        by_hand()
        CHECK || (patches_times(images, kernels, nothing, B); continue)
        wide, wide_kernels = Float32.(images), Float32.(kernels)
        expected = NNlib.conv(wide, wide_kernels)
        check(reshape(Array(y), size(expected)) == BFloat16.(expected), "conv: the NPU's results are not the host's")
        check(Array(y) == Array(library), "conv: the results are not those of `nt.conv!`")
        result = zeros(BFloat16, g.output, N)
        total() = begin
            copyto!(x, reshape(images, :, N))
            launch()
            copyto!(result, y)
        end
        name = "conv $(W)x$(H)x$(Cin) to $C, $N images"
        summarize(
            name, timed(launch), timed(total), timed_host(() -> NNlib.conv(wide, wide_kernels));
            operations = 2 * KW * KH * Cin * g.output * N, bytes = sizeof(images) + sizeof(result),
        )
        hand = timed(by_hand)
        @printf("    `nt.conv!`, the kernel written by hand: launch %8.3f ms\n", hand.min)
        product, with_copies = patches_times(images, kernels, BFloat16.(expected), B)
        @printf("    as `patches * weights`: launch %8.3f ms  with copies %8.3f ms\n", product.min, with_copies.min)
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
