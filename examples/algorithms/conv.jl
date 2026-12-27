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

function main(; N = 256, layers = (((28, 28, 1), (5, 5), 6), ((12, 12, 6), (5, 5), 16)))
    RUN || return println("conv: set IRON_RUN=1 to run it on the NPU")
    rng = Xoshiro(7)
    for ((W, H, Cin), (KW, KH), C) in layers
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
        CHECK || continue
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
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
