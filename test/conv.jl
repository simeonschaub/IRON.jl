# Tests for convolutions of `NPUArray`s: `NNlib.conv` and `NNlib.maxpool` of them,
# the `@fuse` rewrite and the fused function, the calls of their tile kernels and
# the launches. None of them needs the toolchain or an NPU.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

using IRON: Conv, Pooled, Statement, ConvStyle, lazy_call, fuse_conv
using NNlib: conv, maxpool, relu, DenseConvDims

# The function that the lazy expression `f(c)` is of a convolution `c`, as the
# cores apply it.
function conv_epilogue(f)
    c = Conv(host_array(BFloat16, 28, 28, 1, 8), host_array(BFloat16, 5, 5, 1, 6))
    return fuse_conv(Broadcast.instantiate(f(c)))[1]
end
# `BFloat16.(maxpool(relu.(c .+ bias), (2, 2)))`.
pooled_relu(c) = Broadcast.broadcasted(
    BFloat16, maxpool(IRON.Unevaluated(Broadcast.broadcasted(relu, Broadcast.broadcasted(+, c, host_array(BFloat16, 1, 1, 6)))), (2, 2)),
)

const NNlibExt = Base.get_extension(IRON, :IRONNNlibExt)

@testset "NNlib's conv and maxpool of NPUArrays" begin
    X, K = host_array(BFloat16, 28, 28, 1, 8), host_array(BFloat16, 5, 5, 1, 6)
    node(args...; kwargs...) = NNlibExt.conv_node(args...; kwargs...)
    @test node(X, K) isa Conv{Float32}
    @test !node(X, K).flipped && node(X, K; flipped = true).flipped
    @test size(node(X, K)) == (24, 24, 6, 8)
    # What NNlib calls no stride, padding or dilation, in all its forms.
    @test node(X, K; stride = (1, 1), pad = (0, 0, 0, 0), dilation = (1, 1), groups = 1) isa Conv
    @test_throws "got stride = 2" node(X, K; stride = 2)
    @test_throws "got pad = (1, 1), dilation = 2" node(X, K; pad = (1, 1), dilation = 2)
    @test_throws "groups = 2" node(X, K; groups = 2)
    # The form Flux's `Conv` calls.
    x, w = zeros(Float32, 28, 28, 1, 8), zeros(Float32, 5, 5, 1, 6)
    @test node(X, K, DenseConvDims(x, w; flipkernel = true)).flipped
    @test !node(X, K, DenseConvDims(x, w)).flipped
    @test_throws "stride = (2, 2)" node(X, K, DenseConvDims(x, w; stride = 2))
    @test_throws DimensionMismatch node(X, K, DenseConvDims(zeros(Float32, 24, 24, 1, 8), w))
    @test_throws "no keyword" node(X, K, DenseConvDims(x, w); stride = 1)

    @test_throws "BFloat16 images" Conv(host_array(Float32, 28, 28, 1, 8), K)
    @test_throws DimensionMismatch Conv(X, host_array(BFloat16, 5, 5, 2, 6))
    @test_throws "no elements to compute" Conv(X, host_array(BFloat16, 5, 5, 1, 0))
    @test_throws "no elements until" Conv(X, K)[1]
    @test Broadcast.BroadcastStyle(typeof(Conv(X, K))) === ConvStyle()

    c = Conv(X, K)
    @test maxpool(c, (2, 2)) isa Pooled{Float32}
    @test size(maxpool(c, (2, 2); stride = 2)) == (12, 12, 6, 8)
    @test size(maxpool(c, (5, 5))) == (4, 4, 6, 8)
    # Windows of one element pool nothing.
    @test maxpool(c, (1, 1)) === c && size(maxpool(maxpool(c, (1, 1)), (2, 2))) == (12, 12, 6, 8)
    @test_throws "stride = (2, 2)" maxpool(c, (1, 1); stride = (2, 2))
    @test_throws "a window of 2 x 3" maxpool(c, (2, 3))
    @test_throws "stride = (1, 1)" maxpool(c, (2, 2); stride = (1, 1))
    @test_throws "pad = 1" maxpool(c, (2, 2); pad = 1)
    @test_throws "ceil_mode" maxpool(c, (2, 2); ceil_mode = true)
    @test_throws "pooled once" maxpool(maxpool(c, (2, 2)), (2, 2))
    @test_throws "as part of the convolution" maxpool(X, (2, 2))
    @test_throws ArgumentError maxpool(c, (25, 25))
    # The destination of a convolution is no array of the buffer of an operand.
    X, K = host_array(BFloat16, 8, 8, 1, 2), host_array(BFloat16, 5, 5, 1, 4)
    @test_throws "cannot be one of its operands" IRON.conv_statement(reshape(X, 4, 4, 4, 2), nothing, Conv(X, K), Any[])
end

@testset "@fuse and convolutions" begin
    # `conv` of host arrays, or a function of another name, is that function's.
    @test lazy_call(+, 1, 2) == 3
    x, w = rand(Float32, 6, 6, 2, 3), rand(Float32, 3, 3, 2, 4)
    b = rand(Float32, 1, 1, 4)
    @test (@fuse maxpool(relu.(conv(x, w) .+ b), (2, 2))) == maxpool(relu.(conv(x, w) .+ b), (2, 2))
    @test lazy_call(conv, x, w; flipped = true) == conv(x, w; flipped = true)

    # A network written for `NPUArray`s means the same on host arrays.
    @fuse function net(x, w1, b1, W, c)
        h = BFloat16.(maxpool(relu.(conv(x, w1) .+ b1), (2, 2)))
        return W * reshape(h, :, size(h, 4)) .+ c
    end
    W, c = rand(Float32, 5, 2 * 2 * 4), rand(Float32, 5)
    @test net(x, w, b, W, c) == W * reshape(BFloat16.(maxpool(relu.(conv(x, w) .+ b), (2, 2))), 16, 3) .+ c

    X, K = host_array(BFloat16, 28, 28, 1, 8), host_array(BFloat16, 5, 5, 1, 6)
    @test lazy_call(conv, X, K) isa Conv{Float32}
    # A destination of `BFloat16` stores the conversion, with or without a
    # function, as if it were written; one of `Float32` stores the convolution.
    Y, Y32, bias = host_array(BFloat16, 24, 24, 6, 8), host_array(Float32, 24, 24, 6, 8), host_array(BFloat16, 1, 1, 6)
    converted = only(statements_of(() -> @fuse Y .= BFloat16.(conv(X, K))))
    @test string(converted.fused) == "Epilogue(BFloat16(x))"
    @test only(statements_of(() -> @fuse Y .= conv(X, K))).fused === converted.fused
    @test launch_ranges(statements_of(() -> @fuse Y .= conv(X, K))) == [1:1]
    with_bias = only(statements_of(() -> @fuse Y .= relu.(conv(X, K) .+ bias)))
    @test with_bias.fused === only(statements_of(() -> @fuse Y .= BFloat16.(relu.(conv(X, K) .+ bias)))).fused
    @test launch_ranges([with_bias]) == [1:1]
    @test only(statements_of(() -> @fuse Y32 .= conv(X, K))).fused === nothing
    words = host_array(Int32, 24, 24, 6, 8)
    @test_throws "stored as Float32, or as BFloat16" statements_of(() -> @fuse words .= conv(X, K))
    @test lazy_call(conv, X, K; flipped = true).flipped
    @test_throws "stride = 2" lazy_call(conv, X, K; stride = 2)
end

@testset "convolutions of a launch with tiles of different sizes" begin
    pooled(y, x, w, b) = statements_of(() -> @fuse y .= BFloat16.(maxpool(relu.(conv(x, w) .+ b), (2, 2))))
    two(y, h, x, w1, b1, w2, b2) = statements_of() do
        @fuse begin
            h .= BFloat16.(maxpool(relu.(conv(x, w1) .+ b1), (2, 2)))
            y .= BFloat16.(maxpool(relu.(conv(h, w2) .+ b2), (2, 2)))
        end
    end
    # The grid of each convolution, launch by launch.
    function grids(statements)
        launches = IRON.launches_of(statements)
        return [[only(stage.grid) for stage in launch.tiles.stages] for launch in launches]
    end
    # A grid point is an image, or several where they are small.
    N = 1000
    for (A, B, together) in ((1, 16, [1000, 63]), (3, 8, [1000, 63]))
        x, w1, b1 = host_array(BFloat16, 16, 16, A, N), host_array(BFloat16, 5, 5, A, B), host_array(BFloat16, 1, 1, B)
        h, w2, b2 = host_array(BFloat16, 6, 6, B, N), host_array(BFloat16, 5, 5, B, 16), host_array(BFloat16, 1, 1, 16)
        y = host_array(BFloat16, 1, 1, 16, N)
        @test grids(pooled(h, x, w1, b1)) == [[1000]] && grids(pooled(y, h, w2, b2)) == [[63]]
        @test grids(two(y, h, x, w1, b1, w2, b2)) == [together]
    end
    # Dense layers after a convolution are planned with it, for batches of
    # which a core has one tile of images or none.
    network(p, h, d, x, w, b, W1, c1, W2, c2) = statements_of() do
        @fuse begin
            h .= BFloat16.(maxpool(relu.(conv(x, w) .+ b), (2, 2)))
            d .= BFloat16.(relu.(W1 * reshape(h, 576, :) .+ c1))
            p .= W2 * d .+ c2
        end
    end
    for N in (16, 1024)
        arrays = (
            host_array(Float32, 10, N), host_array(BFloat16, 6, 6, 16, N), host_array(BFloat16, 120, N),
            host_array(BFloat16, 16, 16, 1, N), host_array(BFloat16, 5, 5, 1, 16), host_array(BFloat16, 1, 1, 16),
            host_array(BFloat16, 120, 576), host_array(BFloat16, 120), host_array(BFloat16, 10, 120), host_array(BFloat16, 10),
        )
        planned = IRON.launches_of(network(arrays...))
        @test sum(launch -> length(launch.tiles.stages), planned) == 3
    end
    # In LeNet the convolutions and the dense layers have a design each, which every
    # run loads: that of the dense layers is on half of the array, which is loaded in
    # less time. Alone, it is on all of it.
    N = 1024
    images, weights = host_array(BFloat16, 4, 4, 16, N), host_array(BFloat16, 120, 256)
    convolutions = two(
        images, host_array(BFloat16, 12, 12, 6, N), host_array(BFloat16, 28, 28, 1, N), host_array(BFloat16, 5, 5, 1, 6),
        host_array(BFloat16, 1, 1, 6), host_array(BFloat16, 5, 5, 6, 16), host_array(BFloat16, 1, 1, 16),
    )
    hidden, result = host_array(BFloat16, 120, N), host_array(Float32, 10, N)
    b1, weights2, b2 = host_array(BFloat16, 120), host_array(BFloat16, 10, 120), host_array(BFloat16, 10)
    dense = statements_of() do
        @fuse begin
            hidden .= BFloat16.(relu.(weights * reshape(images, 256, :) .+ b1))
            result .= weights2 * hidden .+ b2
        end
    end
    columns(run) = [launch.tiles.cols for launch in IRON.launches_of(run)]
    @test columns([convolutions; dense]) == [IRON.CORE_COLUMNS, IRON.NARROW_COLUMNS]
    @test columns(dense) == [IRON.CORE_COLUMNS]
end

@testset "functions fused into a convolution" begin
    X, K = host_array(BFloat16, 28, 28, 1, 8), host_array(BFloat16, 5, 5, 1, 6)
    bias = host_array(BFloat16, 1, 1, 6)
    c = Conv(X, K)
    inner = Broadcast.broadcasted(relu, Broadcast.broadcasted(+, c, bias))
    pooled = maxpool(IRON.Unevaluated(inner), (2, 2))
    @test pooled isa Pooled{Float32}
    @test size(pooled) == (12, 12, 6, 8)
    fused, product, arguments = fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(BFloat16, pooled)))
    @test product === c && only(arguments) === bias
    @test string(fused) == "Epilogue(BFloat16(relu(maxpool(+(x, a1), 2))))" && IRON.nargs(fused) == 1 && IRON.pool_window(fused) == 2
    @test fused === conv_epilogue(pooled_relu)
    # The convolution itself, as `copy` computes it.
    @test fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(identity, c)))[1] === nothing
    # A `BFloat16` number is an argument, given at run time; a `Float32` is compiled in.
    fused, _, arguments = fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(*, Broadcast.broadcasted(+, c, BFloat16(2)), 0.5f0)))
    @test arguments == [BFloat16(2)]
    @test string(fused) == "Epilogue(*(+(x, a1), 0.5f0))" && IRON.nargs(fused) == 1

    @test_throws "a BFloat16 element per output channel" fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(+, c, host_array(Float32, 1, 1, 6))))
    @test_throws "1 x 1 x channels" fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(+, c, host_array(BFloat16, 1, 24, 6))))
    twice = Broadcast.broadcasted(+, pooled, maxpool(IRON.Unevaluated(Broadcast.broadcasted(relu, c)), (2, 2)))
    @test_throws "different poolings" fuse_conv(Broadcast.instantiate(twice))
    @test_throws "one convolution" fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(+, c, Conv(X, host_array(BFloat16, 5, 5, 1, 6)))))
    @test_throws "one convolution" fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(+, c, Conv(X, K; flipped = true))))
end

@testset "layout of convolutions on the array" begin
    op(x, w, y; fused = nothing, arguments = []) = Statement(fused, y, Conv(x, w), collect(Any, arguments))
    pool = conv_epilogue(pooled_relu)
    lenet(N) = begin
        x = host_array(BFloat16, 28, 28, 1, N)
        h1 = host_array(BFloat16, 12, 12, 6, N)
        h2 = host_array(BFloat16, 4, 4, 16, N)
        b1, b2 = host_array(BFloat16, 1, 1, 6), host_array(BFloat16, 1, 1, 16)
        [
            op(x, host_array(BFloat16, 5, 5, 1, 6), h1; fused = pool, arguments = [b1]),
            op(h1, host_array(BFloat16, 5, 5, 6, 16), h2; fused = pool, arguments = [b2]),
        ]
    end

    # Batches of other sizes, and results of other types, are other launches
    # of the design of convolutions. Tile kernels run them in one.
    ops = [lenet(64)[1], lenet(128)[2]]
    launches(statements) = [launch.statements for launch in IRON.launches_of(statements)]
    @test launches([lenet(64)[1], lenet(128)[2]]) == [1:2]
    @test launches(lenet(64)) == [1:2]
    product = Statement(
        nothing, host_array(Float32, 64, 64),
        IRON.MatMul(host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64)), Any[],
    )
    @test launches([lenet(64)[1], product, lenet(64)[2]]) == [1:3]
end

@testset "a pooling and the functions around it" begin
    c = Conv(host_array(BFloat16, 28, 28, 1, 8), host_array(BFloat16, 5, 5, 1, 6))
    bias = host_array(BFloat16, 1, 1, 6)
    lazy(f, args...) = IRON.Unevaluated(Broadcast.instantiate(Broadcast.broadcasted(f, args...)))
    fused(bc) = fuse_conv(Broadcast.instantiate(bc))[1]
    sides(f) = map(string, IRON.pool_sides(f))
    # `relu` and conversions keep the order of numbers, so they are computed of the largest alone.
    f = fused(Broadcast.broadcasted(BFloat16, maxpool(lazy(relu, lazy(+, c, bias)), (2, 2))))
    @test sides(f) == ("Epilogue(+(x, a1))", "Epilogue(BFloat16(relu(x)))")
    @test IRON.keeps_order(last(IRON.pool_sides(f))) && IRON.pooled_eltype(f, BFloat16) === BFloat16
    @test IRON.pooled_eltype(f, Float32) === Float32
    # Others stay where they are, and what follows a pooling may be any function.
    f = fused(Broadcast.broadcasted(-, maxpool(lazy(abs, c), (2, 2))))
    @test sides(f) == ("Epilogue(abs(x))", "Epilogue(-(x))")
    @test !IRON.keeps_order(last(IRON.pool_sides(f))) && IRON.pooled_eltype(f, BFloat16) === Float32
    f = fused(Broadcast.broadcasted(+, maxpool(c, (2, 2)), bias))
    @test first(IRON.pool_sides(f)) === nothing && IRON.has_arguments(last(IRON.pool_sides(f)))
    f = fused(Broadcast.broadcasted(relu, c))
    @test first(IRON.pool_sides(f)) === nothing && last(IRON.pool_sides(f)) === f
    @test IRON.pool_sides(nothing) == (nothing, nothing)
end

@testset "how a core computes a convolution" begin
    # The stage of a convolution of images with `kernel` kernels, pooled `p x p`.
    function stage(image, kernel, C, p; N = 64)
        x, w, b = host_array(BFloat16, image..., N), host_array(BFloat16, kernel..., image[3], C), host_array(BFloat16, 1, 1, C)
        y = host_array(BFloat16, (image[1] - kernel[1] + 1) ÷ p, (image[2] - kernel[2] + 1) ÷ p, C, N)
        run = p == 1 ? statements_of(() -> @fuse y .= BFloat16.(relu.(conv(x, w) .+ b))) :
            p == 2 ? statements_of(() -> @fuse y .= BFloat16.(maxpool(relu.(conv(x, w) .+ b), (2, 2)))) :
            statements_of(() -> @fuse y .= BFloat16.(maxpool(relu.(conv(x, w) .+ b), (3, 3))))
        return only(only(IRON.launches_of(run)).tiles.stages)
    end
    template(s) = s.kernel.f
    # Images that a core holds whole, with all kernels, are one a grid point.
    for (image, kernel, C, p) in (((28, 28, 1), (5, 5), 6, 2), ((12, 12, 6), (5, 5), 16, 2), ((28, 28, 1), (3, 3), 8, 1), ((20, 20, 1), (3, 3), 5, 3))
        s = stage(image, kernel, C, p)
        # The columns of 48 positions are two vectors, and a loop over them is short.
        @test template(s) === (p == 3 ? IRON.fused_conv_short_copies! : IRON.fused_conv_tiles!) && s.grid == (64,)
    end
    # Several small images are one, of which the last may have some of the ones before it again. Of
    # a part of them two positions a row are copied in one short loop, and six are not.
    for (image, kernel, C, p, conv!) in (((6, 6, 16), (5, 5), 16, 2, IRON.fused_conv_short_copies!), ((8, 8, 2), (3, 3), 4, 1, IRON.fused_conv_tiles!))
        s = stage(image, kernel, C, p; N = 1000)
        @test template(s) === conv! && s.grid == (63,)
    end
    @test stage((8, 8, 2), (3, 3), 4, 1; N = 3).grid == (3,)
    # With more channels they are loaded in parts, and the cores of a column share the result.
    for kernel in ((3, 3), (1, 1))
        s = stage((14, 14, 64), kernel, 64, 1)
        @test template(s) === IRON.fused_conv_tiles! && s.grid == (4, 64)
    end
    # An odd number of weights, and results that are no whole vectors.
    for (image, kernel, C, p) in (((8, 8, 3), (5, 3), 1, 1), ((13, 9, 3), (1, 3), 1, 2), ((2, 2, 1), (2, 2), 1, 1), ((7, 3, 3), (5, 1), 3, 1))
        @test stage(image, kernel, C, p) isa Any
    end
    @testset "images in strips" begin
        tiles_of(s) = only(q for q in s.kernel.argtypes.parameters if q <: nt.Constant).parameters[2]
        # An image that no core has room for is loaded in strips: a block of rows of the result has the
        # columns that it needs, of which the last ones are the first of the next strip.
        for (image, kernel, C, p) in (((64, 64, 3), (3, 3), 8, 2), ((65, 63, 3), (3, 3), 8, 1), ((67, 70, 2), (4, 5), 5, 3), ((32, 32, 16), (3, 3), 32, 2), ((128, 128, 1), (3, 3), 4, 1))
            tiles = tiles_of(stage(image, kernel, C, p))
            @test tiles.strips && last(tiles.image) == last(tiles.positions) + last(kernel) - 1
            @test tiles.blocks * last(tiles.positions) >= (image[2] - kernel[2] + 1) ÷ p * p
        end
        # A form of whole images can pass by its sizes and have no room next to what else a core holds.
        @test tiles_of(stage((62, 62, 3), (3, 3), 8, 2)).strips
        # Of one that fits, no tiles are strips, whatever these would take.
        for (image, kernel, C, p) in (((50, 50, 3), (3, 3), 8, 2), ((28, 28, 1), (5, 5), 6, 2), ((14, 14, 64), (3, 3), 64, 1), ((6, 6, 16), (5, 5), 16, 2))
            @test !tiles_of(stage(image, kernel, C, p)).strips
        end
        # The rows of an image are what limits it.
        @test tiles_of(stage((336, 336, 3), (3, 3), 8, 2; N = 2)).strips
        @test_throws "a core has no room for the tile kernel of images of 352 x 352 x 3" stage((352, 352, 3), (3, 3), 8, 2; N = 2)
    end
end

@testset "the forms of a convolution" begin
    # What a transfer moves of an array: words of two `BFloat16`, of what is in one piece.
    @test IRON.whole_words(BFloat16, (5, 5, 6, 1), (5, 5, 6, 64)) && !IRON.whole_words(BFloat16, (5, 5, 3, 1), (5, 5, 6, 64))
    # The steps between pieces are too: from channel to channel, and from image to image.
    @test !IRON.whole_words(BFloat16, (13, 12, 2, 1), (13, 13, 2, 64)) && IRON.whole_words(BFloat16, (13, 12, 1, 1), (13, 14, 1, 64))
    @test !IRON.whole_words(BFloat16, (4, 1, 1, 1), (5, 1, 1, 64)) && IRON.whole_words(BFloat16, (4, 1, 1, 1), (5, 1, 1, 1))
    @test !IRON.whole_words(BFloat16, (5, 4, 6, 1), (7, 4, 6, 64)) && IRON.whole_words(Float32, (5, 5, 3, 1), (5, 5, 6, 64))
    function forms(image, kernel, C, p, f; N = 64, alone = true)
        x, w, b = host_array(BFloat16, image..., N), host_array(BFloat16, kernel..., image[3], C), host_array(BFloat16, 1, 1, C)
        y = host_array(BFloat16, (image[1] - kernel[1] + 1) ÷ p, (image[2] - kernel[2] + 1) ÷ p, C, N)
        s = p == 1 ? statements_of(() -> @fuse y .= BFloat16.(f.(conv(x, w) .+ b))) :
            statements_of(() -> @fuse y .= BFloat16.(maxpool(f.(conv(x, w) .+ b), (p, p))))
        read = only(first(IRON.stage_reads(s)))
        planning = IRON.Planning(; reasons = String[])
        found = sort!(IRON.conv_forms(read.info, typemax(Int)); by = form -> IRON.conv_time(planning, read.info, form; alone), alg = MergeSort)
        return found, form -> IRON.conv_call(planning, read.info, form, read.types; alone), planning, read
    end
    # A form that is listed compiles, also where a pooling leaves rows and columns of the image that no
    # result needs, and where the core cuts rows and columns of several channels.
    for (image, kernel, C, p) in (((14, 14, 1), (4, 4), 6, 2), ((7, 10, 3), (3, 3), 20, 3), ((13, 13, 2), (3, 3), 8, 2), ((9, 11, 3), (3, 3), 5, 1), ((5, 5, 1), (5, 5), 3, 1)), alone in (true, false)
        found, call, planning, read = forms(image, kernel, C, p, relu; alone)
        compiles(form) = call(form) !== nothing || occursin("has no room", IRON.conv_problem(planning, read.info, [form], read.types))
        @test compiles(first(found)) && any(form -> call(form) !== nothing, first(found, 3))
        # Of those that have the core cut or pad, one of each kind.
        pads(form) = form.tiles.loaded != form.tiles.image
        cuts(form) = form.tiles.stored != form.tiles.positions .÷ p
        for kind in unique(form -> (pads(form), cuts(form), form.tiles.blocks > 1, form.tiles.parts > 1), filter(form -> pads(form) || cuts(form), found))
            @test compiles(kind)
        end
    end
    # The host copies images that are loaded with more rows than they have where the cores of a column share the
    # channels, as no memory tile pads there: tiles with the rows of the image come before those.
    let found = first(forms((28, 28, 1), (3, 3), 32, 2, relu; N = 2048))
        split = filter(form -> !form.tiles.all && !form.tiles.strips && form.tiles.positions == (32, 26) && form.tiles.stored == (13, 13), found)
        @test map(form -> form.tiles.loaded, split) == [(28, 28), (64, 28)]
        @test first(found) == first(split)
    end
    # Nor are the tiles smaller than what is loaded into them, of any layer.
    function fitting(image, kernel, C, p; N)
        found, call, planning, read = forms(image, kernel, C, p, relu; N)
        append!(found, IRON.conv_forms(read.info, typemax(Int); strips = true))
        return found, form -> call(form) !== nothing || occursin("has no room", IRON.conv_problem(planning, read.info, [form], read.types)), call
    end
    inside(form) = all(form.tiles.loaded .<= form.tiles.image) && all(form.tiles.stored .<= form.tiles.positions .* form.tiles.blocks)
    # A pooling leaves out the last row, which is the first of another register.
    for (image, C, N) in (((33, 2, 1), 1, 1), ((65, 4, 1), 2, 3))
        found, compiles, call = fitting(image, (1, 1), C, 2; N)
        @test all(inside, found) && all(compiles, found) && any(form -> call(form) !== nothing, found)
    end
    rng = Xoshiro(20)
    for _ in 1:20
        image = (rand(rng, 1:70), rand(rng, 1:40), rand(rng, (1, 2, 3, 4, 8)))
        p = rand(rng, 1:min(3, image[1], image[2]))
        kernel = (rand(rng, 1:min(5, image[1] - p + 1)), rand(rng, 1:min(5, image[2] - p + 1)))
        found, compiles, _ = fitting(image, kernel, rand(rng, (1, 3, 4, 8)), p; N = rand(rng, (1, 5, 64)))
        @test all(inside, found)
        # One of each kind.
        kind((; loaded, image, strips, G, stored, positions, together, blocks, parts)) =
            (loaded != image, stored != positions .÷ p, strips, G, together, blocks > 1, parts > 1)
        @test all(compiles, unique(form -> kind(form.tiles), found))
    end
    # In strips of three columns of such an image the core can't pad, as they are no whole words, but the host can.
    found, _, call = fitting((33, 647, 3), (1, 2), 4, 2; N = 2)
    @test !isempty(found) && all(inside, found) && any(form -> form.tiles.strips && call(form) !== nothing, found)
    # The step from one strip to the next is whole words.
    found, = fitting((21, 262, 8), (1, 4), 4, 1; N = 5)
    @test !isempty(found) && all(form -> !form.tiles.strips || iseven(form.images[1] * last(form.tiles.positions)), found)
    # Why there is no call: no tiles fit a core, or no kernel compiles.
    found, _, planning, read = forms((384, 384, 3), (3, 3), 8, 2, relu)
    @test isempty(found) && isempty(IRON.conv_forms(read.info, typemax(Int); strips = true))
    @test occursin("no such parts fit the 65536 bytes", IRON.conv_problem(planning, read.info, found, read.types))
    found, call, planning, read = forms((8, 8, 1), (3, 3), 4, 1, relu)
    wrong = IRON.ConvForm(merge(first(found).tiles, (; flipped = nothing)), (getfield(first(found), n) for n in 2:fieldcount(IRON.ConvForm))...)
    @test call(wrong) === nothing && occursin("with its function compiles: IRON: ", IRON.conv_problem(planning, read.info, [wrong], read.types))
end

@testset "the sequence of a large batch" begin
    # A channel repeats a transfer 256 times at most, so tiles that are sent once a round are several
    # transfers for more rounds, each with descriptors of its own: also with 313 rounds they are enough.
    N = 10000
    sizes = (((12, 12, 6, N), (5, 5, 1, 6), (28, 28, 1, N), (1, 1, 6)), ((4, 4, 16, N), (5, 5, 6, 16), (12, 12, 6, N), (1, 1, 16)))
    (H, W1, X, B1), (Y, W2, _, B2) = map(some -> map(dims -> host_array(BFloat16, dims...), some), sizes)
    layers = statements_of() do
        @fuse begin
            H .= BFloat16.(maxpool(relu.(conv(X, W1) .+ B1), (2, 2)))
            Y .= BFloat16.(maxpool(relu.(conv(H, W2) .+ B2), (2, 2)))
        end
    end
    stages = only(IRON.launches_of(IRON.Planning(), layers)).tiles.stages
    design = IRON.kernels_design([stage.kernel for stage in stages])
    shims = Dict(string(name, c) => c - 1 for name in ("own_in", "shared_in", "out_out") for c in 1:8)
    for (n, stage) in enumerate(stages)
        plan = IRON.plan_launch(stage.kernel; sizes = sizes[n], stage.grid, stage.integers)
        arrays = stage.kernel.arrays
        launch = IRON.StageLaunch(n, plan, Dict(a => b for (b, a) in enumerate(arrays)), Dict(a => 0 for a in arrays))
        lengths = fill(IRON.header_layout(design, 1).length, IRON.TILE_BUFFERS)
        lengths[1:4] = [prod(plan.mappings[findfirst(m -> m.access.arg == a, plan.mappings)].padded) for a in arrays]
        @test IRON.launch_program(design, [launch], lengths, Type[fill(BFloat16, IRON.TILE_BUFFERS)...]; stack = IRON.bank_stack(design), shims) isa IRON.Program
    end
end

@testset "reshaping an NPUArray" begin
    a = host_array(BFloat16, 4, 4, 16, 3)
    flat = reshape(a, 256, :)
    @test flat isa NPUArray{BFloat16, 2} && size(flat) == (256, 3)
    flat.data[1, 2] = 1
    @test a.data[1, 1, 1, 2] == 1
    @test vec(a) isa NPUArray{BFloat16, 1}
    @test_throws DimensionMismatch reshape(a, 255, 3)
end

@testset "convolutions that read what the launch stores" begin
    # The first of these convolutions reads `A`, which the second stores.
    A, B = host_array(BFloat16, 12, 12, 1, 1), host_array(BFloat16, 12, 12, 4, 1)
    W1, W2 = host_array(BFloat16, 1, 1, 1, 4), host_array(BFloat16, 1, 1, 4, 1)
    back = statements_of() do
        @fuse begin
            B .= BFloat16.(conv(A, W1))
            A .= BFloat16.(conv(B, W2))
        end
    end
    @test launch_ranges(back) == [1:2]
    # Kernels of an odd number of elements that the convolution before computes, alone and many.
    for (n, count) in ((3, 4), (3, 512), (5, 2))
        images, x, w = host_array(BFloat16, 8, 8, 2, 64), host_array(BFloat16, n, n, 1, count), host_array(BFloat16, 1, 1, 1, 2)
        K = host_array(BFloat16, n, n, 2, count)
        computed = statements_of() do
            @fuse begin
                K .= BFloat16.(conv(x, w))
                BFloat16.(conv(images, K))
            end
        end
        @test reduce(vcat, launch_ranges(computed)) == 1:2
    end
    # The result between two convolutions may have an odd number of elements: what its tiles
    # hold past the end of an image does not matter.
    for (image, p, N) in (((9, 11, 3), 1, 33), ((9, 11, 3), 1, 32), ((13, 13, 1), 2, 64), ((15, 15, 1), 1, 64))
        x, w1, w2 = host_array(BFloat16, image..., N), host_array(BFloat16, 3, 3, image[3], 5), host_array(BFloat16, 3, 3, 5, 7)
        odd = p == 1 ?
            statements_of() do
                @fuse begin
                    h = BFloat16.(relu.(conv(x, w1)))
                    BFloat16.(conv(h, w2))
                end
        end :
            statements_of() do
                @fuse begin
                    h = BFloat16.(maxpool(relu.(conv(x, w1)), (2, 2)))
                    BFloat16.(conv(h, w2))
                end
        end
        @test reduce(vcat, launch_ranges(odd)) == 1:2
    end
    # A `reshape` of what an earlier convolution stores is another array,
    # whose stand-in would be filled before the launch. One to the size it
    # has is the array itself.
    D = host_array(BFloat16, 24, 6, 1, 1)
    alias = statements_of() do
        @fuse begin
            B .= BFloat16.(conv(A, W1))
            D .= BFloat16.(conv(reshape(B, 24, 6, 4, 1), W2))
        end
    end
    @test launch_ranges(alias) == [1:1, 2:2]
    # Batches that are run as they are read the buffer itself.
    A64, B64 = host_array(BFloat16, 12, 12, 1, 64), host_array(BFloat16, 12, 12, 4, 64)
    direct = statements_of() do
        @fuse begin
            B64 .= BFloat16.(conv(A64, W1))
            A64 .= BFloat16.(conv(reshape(B64, 12, 12, 4, 64), W2))
        end
    end
    @test launch_ranges(direct) == [1:2]
    # The kernels of a convolution may be what an earlier one of the launch computes.
    X, V = host_array(BFloat16, 3, 3, 1, 4), host_array(BFloat16, 1, 1, 1, 2)
    K, images, Y = host_array(BFloat16, 3, 3, 2, 4), host_array(BFloat16, 8, 8, 2, 4), host_array(BFloat16, 6, 6, 4, 4)
    computed = statements_of() do
        @fuse begin
            K .= BFloat16.(conv(X, V))
            Y .= BFloat16.(conv(images, K))
        end
    end
    @test launch_ranges(computed) == [1:2]
    W44 = host_array(BFloat16, 1, 1, 4, 4)
    @test_throws "or a `reshape` of one" copyto!(reshape(B, 12, 12, 4, 1), Broadcast.instantiate(Broadcast.broadcasted(BFloat16, lazy_call(conv, B, W44))))
end

@testset "convolutions that are too much code together" begin
    # A core holds the code of every convolution of its launch.
    X, H, Y = host_array(BFloat16, 12, 12, 4, 8), host_array(BFloat16, 12, 12, 4, 8), host_array(BFloat16, 12, 12, 4, 8)
    W1, W2 = host_array(BFloat16, 1, 1, 4, 4), host_array(BFloat16, 1, 1, 4, 4)
    pair = statements_of() do
        @fuse begin
            H .= BFloat16.(conv(X, W1))
            Y .= BFloat16.(conv(H, W2))
        end
    end
    @test launch_ranges(pair) == [1:2]
    # A convolution whose images do not fit a core in strips is an error.
    let x = host_array(BFloat16, 2048, 64, 1, 2), w = host_array(BFloat16, 3, 3, 1, 4), y = host_array(BFloat16, 2046, 62, 4, 2)
        @test_throws "For images of 2048 x 64 x 1 and weights of 3 x 3 x 1 x 4 no such parts fit the 65536 bytes of a core" IRON.launches_of(
            statements_of(() -> @fuse y .= BFloat16.(conv(x, w)))
        )
    end
    # What still does not fit is an error that says what to do under `@fuse`.
    message = sprint(showerror, IRON.ProgramOverflow("main_core_0_2", 1856))
    @test occursin("1856 bytes larger than the program memory", message)
    @test occursin("fewer of them into one `@fuse` expression", message)
end
