# Tests for convolutions of `NPUArray`s: `NNlib.conv` and `NNlib.maxpool` of them,
# the `@fuse` rewrite and the fused function, the layout of a launch, the weights
# as the cores read them and the design. None of them needs the toolchain or an
# NPU.

using IRON: Conv, Pooled, Statement, launch_stages, ConvKernel, ConvStage, ConvStyle, lazy_call,
    fuse_conv, conv_program, conv_geometry, pack_conv_weights!, object_length,
    conv_shares, weight_columns, share_view, conv_core_bytes, CORE_MEMORY,
    access_pattern
using NNlib: conv, maxpool, DenseConvDims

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
    @test_throws "no elements until" Conv(X, K)[1]
    @test Broadcast.BroadcastStyle(typeof(Conv(X, K))) === ConvStyle()

    c = Conv(X, K)
    @test maxpool(c, (2, 2)) isa Pooled{Float32}
    @test size(maxpool(c, (2, 2); stride = 2)) == (12, 12, 6, 8)
    @test size(maxpool(c, (5, 5))) == (4, 4, 6, 8)
    @test_throws "a window of 2 x 3" maxpool(c, (2, 3))
    @test_throws "stride = (1, 1)" maxpool(c, (2, 2); stride = (1, 1))
    @test_throws "pad = 1" maxpool(c, (2, 2); pad = 1)
    @test_throws "ceil_mode" maxpool(c, (2, 2); ceil_mode = true)
    @test_throws "pooled once" maxpool(maxpool(c, (2, 2)), (2, 2))
    @test_throws "as part of the convolution" maxpool(X, (2, 2))
    @test_throws ArgumentError maxpool(c, (25, 25))
end

@testset "@fuse and convolutions" begin
    calls(ex) = ex isa Expr ? vcat((ex.head === :call ? [ex.args[1]] : [])..., map(calls, ex.args)...) : []
    lazy(ex) = count(==(lazy_call), calls(IRON.fuse_products(ex, false)))
    @test lazy(:(h = BFloat16.(maxpool(relu.(conv(x, w) .+ b), (2, 2))))) == 1
    @test lazy(:(h .= relu.(NNlib.conv(x, w; flipped = true)))) == 1
    @test lazy(:(h = conv(x, w))) == 0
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
    converted = only(queued(() -> @fuse Y .= BFloat16.(conv(X, K))))
    @test string(converted.fused) == "Epilogue(BFloat16(x))"
    @test only(queued(() -> @fuse Y .= conv(X, K))).fused === converted.fused
    @test launch_ranges(queued(() -> @fuse Y .= conv(X, K))) == [1:1]
    with_bias = only(queued(() -> @fuse Y .= relu.(conv(X, K) .+ bias)))
    @test with_bias.fused === only(queued(() -> @fuse Y .= BFloat16.(relu.(conv(X, K) .+ bias)))).fused
    @test launch_ranges([with_bias]) == [1:1]
    @test only(queued(() -> @fuse Y32 .= conv(X, K))).fused === nothing
    @test_throws "stored as Float32, or as BFloat16" queued(() -> @fuse host_array(Int32, 24, 24, 6, 8) .= conv(X, K))
    @test lazy_call(conv, X, K; flipped = true).flipped
    @test_throws "stride = 2" lazy_call(conv, X, K; stride = 2)
end

@testset "convolutions of a launch with tiles of different sizes" begin
    pooled(y, x, w, b) = queued(() -> @fuse y .= BFloat16.(maxpool(relu.(conv(x, w) .+ b), (2, 2))))
    two(y, h, x, w1, b1, w2, b2) = queued() do
        @fuse begin
            h .= BFloat16.(maxpool(relu.(conv(x, w1) .+ b1), (2, 2)))
            y .= BFloat16.(maxpool(relu.(conv(h, w2) .+ b2), (2, 2)))
        end
    end
    # The grid of each convolution, launch by launch.
    function grids(statements)
        launches = Base.ScopedValues.with(() -> IRON.launches_of(statements), IRON.ON_TILES => true)
        return [[only(stage.grid) for stage in launch.tiles.stages] for launch in launches]
    end
    # Alone, each convolution takes eight images at a grid point. The cores of
    # one design have no room for that twice, so one of the two takes two.
    N = 1000
    for (A, B, together) in ((1, 16, [125, 500]), (3, 8, [500, 125]))
        x, w1, b1 = host_array(BFloat16, 16, 16, A, N), host_array(BFloat16, 5, 5, A, B), host_array(BFloat16, 1, 1, B)
        h, w2, b2 = host_array(BFloat16, 6, 6, B, N), host_array(BFloat16, 5, 5, B, 16), host_array(BFloat16, 1, 1, 16)
        y = host_array(BFloat16, 1, 1, 16, N)
        @test grids(pooled(h, x, w1, b1)) == [[125]] == grids(pooled(y, h, w2, b2))
        @test grids(two(y, h, x, w1, b1, w2, b2)) == [together]
    end
    # Dense layers after a convolution are planned with it, for batches of
    # which a core has one tile of images or none.
    network(p, h, d, x, w, b, W1, c1, W2, c2) = queued() do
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
        planned = Base.ScopedValues.with(() -> IRON.launches_of(network(arrays...)), IRON.ON_TILES => true)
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
    dense = queued() do
        @fuse begin
            hidden .= BFloat16.(relu.(weights * reshape(images, 256, :) .+ b1))
            result .= weights2 * hidden .+ b2
        end
    end
    columns(run) = Base.ScopedValues.with(() -> [launch.tiles.cols for launch in IRON.launches_of(run)], IRON.ON_TILES => true)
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
    @test string(fused) == "Epilogue(BFloat16(maxpool(relu(+(x, a1)), 2)))" && IRON.nargs(fused) == 1 && IRON.pool_window(fused) == 2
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
    # The layout reads the statements as the stages of their IR.
    conv_layout(statements) = IRON.conv_layout(launch_stages(statements))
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
    for N in (1, 3, 4, 64, 1000, 1024, 10000)
        layout = conv_layout(lenet(N))
        G = layout.G
        shapes = [conv_geometry(k) for k in layout.kernels]
        @test all(s -> G * s.input % layout.X == 0 && G * s.output % layout.Y == 0, shapes)
        @test 16 <= layout.X <= 1024 && 16 <= layout.Y <= 1024 && G in IRON.CONV_IMAGES
        xb = maximum(s -> s.input, shapes)
        @test conv_core_bytes(layout.X, layout.Y, BFloat16, layout.columns, G * 864, G * 864, xb, IRON.CONV_STACK) <= CORE_MEMORY
        @test layout.columns == 16 * 25 * 6 ÷ 16 + 1
    end
    # The cores take the fewest images at a time with which they copy whole
    # registers, whatever the batch has beyond that.
    @test [conv_layout(lenet(N)).G for N in (1, 3, 7, 8, 64, 10000)] == [1, 1, 1, 2, 2, 2]
    @test conv_layout(lenet(64)).X == 32 && conv_layout(lenet(1)).X == 16
    @test conv_layout(lenet(10000)[2:2]).G == 1
    # Fewer images than a column's four cores take are sent object by object,
    # each to all four. Where an image is many objects, the batch is run as one
    # of four times what a core takes instead.
    @test [IRON.conv_batch(conv_layout(lenet(N)), N) for N in (1, 2, 3, 4, 7, 8, 9)] == [4, 4, 4, 4, 7, 8, 9]
    @test [IRON.conv_batch(conv_layout(lenet(N)[1:1]), N) for N in (1, 3, 4)] == [1, 3, 4]
    @test [IRON.conv_batch(conv_layout(lenet(N)[2:2]), N) for N in (1, 3, 4)] == [1, 3, 4]
    busiest(N, G) = maximum(column -> sum(share -> share.rounds, column), conv_shares(N, G)) * G
    @test busiest(10000, 2) == 314 && busiest(1024, 2) == 32 && busiest(33, 2) == 2

    # Every image is computed, by the four cores of each column in ranges of the
    # batch that follow each other; the last ends with the batch.
    for (N, G) in ((4, 1), (5, 1), (33, 1), (100, 4), (1000, 4), (10001, 2), (1023, 16), (65, 16)), limit in (typemax(Int), 3)
        shares = conv_shares(N, G; limit)
        @test length(shares) <= 8
        rounds = [sum(share -> share.rounds, column) for column in shares]
        @test maximum(rounds) - minimum(rounds) <= 1 && issorted(rounds; rev = true)
        @test 0 <= 4 * G * sum(rounds) - N < 4 * G
        ranges = [share.first .+ (1:(4 * share.rounds * G)) for column in shares for share in column]
        @test all(share -> share.spread && share.rounds <= limit, Iterators.flatten(shares))
        @test first(first(ranges)) == 1 && last(last(ranges)) == N
        @test all(i -> first(ranges[i + 1]) <= last(ranges[i]) + 1, 1:(length(ranges) - 1))
        @test all(i -> first(ranges[i + 1]) == last(ranges[i]) + 1, 1:(length(ranges) - 2))
    end
    # Fewer images than four cores take: a column computes the same in all four.
    @test conv_shares(3, 1) == [[(first = i, rounds = 1, spread = false)] for i in 0:2]
    @test conv_shares(7, 2) == [[(first = i, rounds = 1, spread = false)] for i in (0, 2, 4, 5)]
    @test conv_shares(1, 1) == [[(first = 0, rounds = 1, spread = false)]]
    @test_throws "take 2 images at a time" conv_shares(1, 2)
    # Batches of other sizes, and results of other types, are other launches
    # of the design of convolutions. Tile kernels run them in one.
    ops = [lenet(64)[1], lenet(128)[2]]
    @test conv_layout(ops) === nothing
    launches(statements) = [launch.statements for launch in last(IRON.schedule(statements))]
    @test launches([lenet(64)[1], lenet(128)[2]]) == (IRON.ON_TILES[] ? [1:2] : [1:1, 2:2])
    @test launches(lenet(64)) == [1:2]
    product = Statement(
        nothing, host_array(Float32, 64, 64),
        IRON.MatMul(host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64)), Any[],
    )
    @test launches([lenet(64)[1], product, lenet(64)[2]]) == (IRON.ON_TILES[] ? [1:3] : [1:1, 2:2, 3:3])
    @test object_length(784 * 4, BFloat16) == 448
    @test object_length(864 * 2, BFloat16) == 864
    @test object_length(17, BFloat16) === nothing && object_length(34, BFloat16) == 34
    @test object_length(2 * 1031, BFloat16) == 2 && object_length(9, Float32) == 9
    # Images that are not whole 32-bit words are convolved two at a time.
    odd(N) = [op(host_array(BFloat16, 5, 5, 1, N), host_array(BFloat16, 2, 2, 1, 3), host_array(Float32, 4, 4, 3, N))]
    @test conv_layout(odd(2)).G == 2 && conv_layout(odd(40)).G == 2
    @test_throws "an even number at a time" conv_layout(odd(3))

    # A column's images: the cores' next objects one after another.
    share = (first = 12, rounds = 3, spread = true)
    pattern = access_pattern(A -> share_view(A, share, 1, 10, 6), (400,))
    @test pattern.offset == 120 && pattern.dims == [(5, 6), (4, 30), (6, 1)]
    @test IRON.round_limit(conv_layout(lenet(64)).kernels[1]) == 2^22 ÷ (2 * 2 * 864)
end

@testset "weights as the cores read them" begin
    w = BFloat16.(randn(Float32, 3, 2, 2, 20))
    bias = BFloat16.(randn(Float32, 20))
    biased = typeof(IRON.hole(conv_epilogue(c -> Broadcast.broadcasted(+, c, host_array(BFloat16, 1, 1, 6)))))
    kernel = ConvKernel{1, (8, 8, 2), (3, 2), 20, biased, Float32}()
    @test weight_columns(kernel) == 2 * (12 + 1)
    columns = pack_conv_weights!(zeros(BFloat16, 16, 26), w, [bias], kernel)
    # Channel `o` is lane `(o - 1) % 16 + 1` of the block `(o - 1) ÷ 16`; the
    # kernel element read with image element `(kw, kh, ci)` (0-based but `kw`) is
    # the flipped one.
    for o in 1:20, ci in 0:1, kh in 0:1, kw in 1:3
        b, lane = divrem(o - 1, 16)
        @test columns[lane + 1, 13b + (ci * 2 + kh) * 3 + kw] == w[3 - kw + 1, 2 - kh, ci + 1, o]
    end
    @test columns[:, 13] == bias[1:16]
    @test columns[1:4, 26] == bias[17:20]
    @test all(iszero, columns[5:16, 14:26])
    @test_throws DimensionMismatch pack_conv_weights!(zeros(BFloat16, 16, 26), w, [], kernel)
    # Kernels flipped already (a cross-correlation) are read as they are, and a
    # number is the same in every lane of its column.
    columns = pack_conv_weights!(zeros(BFloat16, 16, 26), w, [BFloat16(3)], kernel; flipped = true)
    for o in 1:20, ci in 0:1, kh in 0:1, kw in 1:3
        b, lane = divrem(o - 1, 16)
        @test columns[lane + 1, 13b + (ci * 2 + kh) * 3 + kw] == w[kw, kh + 1, ci + 1, o]
    end
    @test all(==(BFloat16(3)), columns[:, 13]) && all(==(BFloat16(3)), columns[1:4, 26])
    # Up to 8 channels pooled 2 x 2: the second half of each column repeats the
    # first, for the window's second position in a row.
    pool = typeof(IRON.hole(conv_epilogue(c -> Broadcast.broadcasted(identity, maxpool(IRON.Unevaluated(Broadcast.broadcasted(+, c, host_array(BFloat16, 1, 1, 6))), (2, 2))))))
    small = ConvKernel{1, (8, 8, 2), (3, 2), 6, pool, Float32}()
    @test conv_geometry(small).S == 2 && conv_geometry(kernel).S == 1
    columns = pack_conv_weights!(zeros(BFloat16, 16, 13), w[:, :, :, 1:6], [bias[1:6]], small)
    @test columns[9:14, :] == columns[1:6, :]
    @test columns[1:6, 13] == bias[1:6]
    @test all(iszero, columns[[7:8; 15:16], :])
end

@testset "convolution design" begin
    pool = typeof(IRON.hole(conv_epilogue(pooled_relu)))
    k1 = ConvKernel{2, (28, 28, 1), (5, 5), 6, pool, BFloat16}()
    k2 = ConvKernel{2, (12, 12, 6), (5, 5), 16, pool, BFloat16}()
    stages(N) = [ConvStage(; kernel = k1, x = 1, y = 2, N), ConvStage(; kernel = k2, x = 2, y = 3, N)]
    program(N; canonical = false) = conv_program(stages(N); X = 32, Y = 64, weights = 4, columns = 151, canonical)
    mlir = generate_mlir(program(64))
    @test count("aie.core", mlir) == 32
    @test program(64).argtypes == [
        Tile{BFloat16, Tuple{64 * 784}}, Tile{BFloat16, Tuple{64 * 864}},
        Tile{BFloat16, Tuple{64 * 256}}, Tile{BFloat16, Tuple{16, 151, 2}},
        Tile{BFloat16, Tuple{32, 4, 8, 2}},
    ]
    # Each column's memory tile splits the images, broadcasts the weights and
    # joins the results.
    @test count("aie.objectfifo.link", mlir) == 3 * 8
    # The cores multiply 16 output channels at a time in Float32 and pool with
    # the largest of the window.
    @test occursin(r"vector\.fma .*vector<16xf32>", mlir)
    @test occursin(r"arith\.maxsi .*vector<16xi32>", mlir)

    # The design is compiled from a program that is the same for every batch,
    # with as many buffers: the cores read their rounds from a header.
    canonical = program(64; canonical = true)
    @test generate_mlir(canonical) == generate_mlir(program(3; canonical = true))
    @test length(canonical.argtypes) == 5 && canonical.argtypes[4] === Tile{BFloat16, Tuple{16, 151}}
    # A batch: a header for every column, then the images and results of the
    # columns that have any, each convolution after the one before it.
    transfers(N) = IRON.transfers(program(N).runtime)
    on(N, name) = count(t -> t.endpoint.fifo.name == name, transfers(N))
    @test on(64, "x_in1") == 4 && on(64, "y_out1") == 2 && on(64, "w_in1") == 1
    @test on(8, "x_in1") == 4 && on(8, "x_in2") == 2 && on(8, "y_out2") == 0
    @test IRON.conv_headers(stages(64)) == ones(Int, 8, 2)
    @test IRON.conv_headers(stages(10)) == [1 1; 1 1; 0 0; 0 0; 0 0; 0 0; 0 0; 0 0]
    @test IRON.conv_headers([ConvStage(; kernel = ConvKernel{1, (28, 28, 1), (5, 5), 6, pool, BFloat16}(), x = 1, y = 2, N = 37)])[:, 1] == [2, 2, 1, 1, 1, 1, 1, 1]
    # A batch that four cores do not share: each object is sent four times,
    # three objects to a transfer.
    narrow = filter(t -> t.endpoint.fifo.name == "x_in2", transfers(4))
    @test length(narrow) == 2 + cld(49, 3) + cld(54, 3) && all(t -> length(t.parts) == 12, narrow[2:17])
    @test length(narrow[18].parts) == 4
    @test IRON.generate_sequence(program(4)) != IRON.generate_sequence(program(6))

    stage(; kwargs...) = ConvStage(; kernel = k1, x = 1, y = 2, N = 64, kwargs...)
    @test_throws "whole objects" conv_program([stage()]; X = 48, Y = 64, weights = 3, columns = 151)
    @test_throws "take 2 images at a time" conv_program([stage(; N = 1)]; X = 32, Y = 64, weights = 3, columns = 151)
    @test_throws "more than the" conv_program([stage(), stage(; kernel = k2, x = 2, y = 3)]; X = 32, Y = 64, weights = 4, columns = 26)
    @test_throws "bytes of its" conv_program([stage(; kernel = ConvKernel{16, (28, 28, 1), (5, 5), 6, pool, BFloat16}(), N = 512)]; X = 32, Y = 64, weights = 3, columns = 151)
    @test_throws "at least one" conv_program(ConvStage[]; X = 32, Y = 64, weights = 1, columns = 151)
    @test_throws "more than this convolution design streams" conv_program([stage(; N = 500_000)]; X = 32, Y = 64, weights = 3, columns = 151)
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
    # A batch of one image is run as one of four, on stand-ins. The first of
    # these convolutions reads `A`, which the second stores: `A` is copied to
    # its stand-in, and `B`, which the first stores, is not.
    A, B = host_array(BFloat16, 12, 12, 1, 1), host_array(BFloat16, 12, 12, 4, 1)
    W1, W2 = host_array(BFloat16, 1, 1, 1, 4), host_array(BFloat16, 1, 1, 4, 1)
    back = queued() do
        @fuse begin
            B .= BFloat16.(conv(A, W1))
            A .= BFloat16.(conv(B, W2))
        end
    end
    try
        empty!(IRON.SCHEDULES)
        @test launch_ranges(back) == [1:2]
        stages = launch_stages(back)
        layout = IRON.conv_layout(stages)
        @test IRON.conv_batch(layout, 1) == 4
        @test [s.arrays for s in stages] == [(1, 3, 2), (2, 4, 1)]
        @test IRON.staged_images(stages) == [[1], Int[]]
        # So a launch copies `A` to its stand-in, which leaves what is past it
        # there, and does not touch the stand-in of `B`.
        A.data .= BFloat16.(reshape(1:144, 12, 12, 1, 1))
        fill!(B.data, BFloat16(7))
        padded = NPUArray[host_array(BFloat16, 4 * 144), host_array(BFloat16, 4 * 576)]
        foreach(p -> fill!(p.data, BFloat16(-1)), padded)
        IRON.stage_images!(padded, stages, Any[A, B, W1, W2])
        @test padded[1].data[1:144] == vec(A.data) && all(==(BFloat16(-1)), padded[1].data[145:end])
        @test all(==(BFloat16(-1)), padded[2].data)
        # An image that two convolutions read is copied once.
        C = host_array(BFloat16, 12, 12, 4, 1)
        twice = queued() do
            @fuse begin
                B .= BFloat16.(conv(A, W1))
                C .= BFloat16.(conv(A, W1))
            end
        end
        @test IRON.staged_images(launch_stages(twice)) == [[1], Int[]]
        # A `reshape` of what an earlier convolution stores is another array,
        # whose stand-in would be filled before the launch. One to the size it
        # has is the array itself.
        D = host_array(BFloat16, 24, 6, 1, 1)
        alias = queued() do
            @fuse begin
                B .= BFloat16.(conv(A, W1))
                D .= BFloat16.(conv(reshape(B, 24, 6, 4, 1), W2))
            end
        end
        @test launch_ranges(alias) == [1:1, 2:2]
        same = queued() do
            @fuse begin
                B .= BFloat16.(conv(A, W1))
                A .= BFloat16.(conv(reshape(B, 12, 12, 4, 1), W2))
            end
        end
        @test launch_ranges(same) == [1:2] && IRON.staged_images(launch_stages(same)) == [[1], Int[]]
        # Batches that are run as they are read the buffer itself.
        A64, B64 = host_array(BFloat16, 12, 12, 1, 64), host_array(BFloat16, 12, 12, 4, 64)
        direct = queued() do
            @fuse begin
                B64 .= BFloat16.(conv(A64, W1))
                A64 .= BFloat16.(conv(reshape(B64, 12, 12, 4, 64), W2))
            end
        end
        @test IRON.conv_batch(IRON.conv_layout(launch_stages(direct)), 64) == 64
        @test launch_ranges(direct) == [1:2]
        # Kernels are packed on the host before the launch, so a convolution
        # with kernels that an earlier one computes is a launch of its own.
        X, V = host_array(BFloat16, 3, 3, 1, 4), host_array(BFloat16, 1, 1, 1, 2)
        K, images, Y = host_array(BFloat16, 3, 3, 2, 4), host_array(BFloat16, 8, 8, 2, 4), host_array(BFloat16, 6, 6, 4, 4)
        computed = queued() do
            @fuse begin
                K .= BFloat16.(conv(X, V))
                Y .= BFloat16.(conv(images, K))
            end
        end
        @test launch_ranges(computed) == [1:1, 2:2]
    finally
        empty!(IRON.SCHEDULES)
    end
    @test_throws "or a `reshape` of one" queued(() -> @fuse reshape(B, 12, 12, 4, 1) .= BFloat16.(conv(B, host_array(BFloat16, 1, 1, 4, 4))))
end

@testset "convolutions that are too much code together" begin
    # A core holds the code of every convolution of its launch. A launch whose
    # design is known not to fit has no plan, and its convolutions are then
    # scheduled as shorter launches.
    X, H, Y = host_array(BFloat16, 12, 12, 4, 8), host_array(BFloat16, 12, 12, 4, 8), host_array(BFloat16, 12, 12, 4, 8)
    W1, W2 = host_array(BFloat16, 1, 1, 4, 4), host_array(BFloat16, 1, 1, 4, 4)
    pair = queued() do
        @fuse begin
            H .= BFloat16.(conv(X, W1))
            Y .= BFloat16.(conv(H, W2))
        end
    end
    saved = copy(IRON.CONV_DESIGNS)
    try
        empty!(IRON.SCHEDULES)
        @test launch_ranges(pair) == [1:2]
        launch = only(last(IRON.schedule(pair)))
        layout = IRON.conv_layout(launch.stages)
        @test IRON.fits_launch(Val(:conv), launch.stages)
        IRON.CONV_DESIGNS[IRON.conv_kind(launch.stages, layout)] = nothing
        @test !IRON.fits_launch(Val(:conv), launch.stages)
        plans = length(IRON.PLANS)
        @test IRON.plan!(launch) === nothing && !isassigned(launch.plan)
        @test isempty(IRON.SCHEDULES) && length(IRON.PLANS) == plans
        # Tile kernels have no design of a kind that could be too much code:
        # the two stay one launch.
        @test launch_ranges(pair) == (IRON.ON_TILES[] ? [1:2] : [1:1, 2:2])
    finally
        empty!(IRON.CONV_DESIGNS)
        merge!(IRON.CONV_DESIGNS, saved)
        empty!(IRON.SCHEDULES)
    end
    # That is what `conv_design` holds for several convolutions whose build
    # fails for the code of a core, which is then not built again; one
    # convolution that does not fit is the error, every time.
    try
        stages = launch_stages(pair)
        layout = IRON.conv_layout(stages)
        canonical = IRON.Program(npu2, Runtime(), DataType[])
        builds = Ref(0)
        overflow(build) = (builds[] += 1; throw(IRON.ProgramOverflow("main_core_0_2", 1856)))
        @test IRON.conv_design(stages, layout, canonical; compiling = overflow) === nothing
        @test IRON.CONV_DESIGNS[IRON.conv_kind(stages, layout)] === nothing
        @test IRON.conv_design(stages, layout, canonical; compiling = overflow) === nothing && builds[] == 1
        @test !IRON.fits_launch(Val(:conv), stages)
        alone = stages[1:1]
        single = IRON.conv_layout(alone)
        @test_throws IRON.ProgramOverflow IRON.conv_design(alone, single, canonical; compiling = overflow)
        @test_throws IRON.ProgramOverflow IRON.conv_design(alone, single, canonical; compiling = overflow)
        @test builds[] == 3 && !haskey(IRON.CONV_DESIGNS, IRON.conv_kind(alone, single))
        @test IRON.fits_launch(Val(:conv), alone)
        # Any other failure of the build is that failure.
        @test_throws "no route" IRON.conv_design(alone, single, canonical; compiling = build -> error("no route"))
    finally
        empty!(IRON.CONV_DESIGNS)
        merge!(IRON.CONV_DESIGNS, saved)
    end
    # What still does not fit is an error that says what to do under `@fuse`.
    message = sprint(showerror, IRON.ProgramOverflow("main_core_0_2", 1856))
    @test occursin("1856 bytes larger than the program memory", message)
    @test occursin("fewer of them into one `@fuse` expression", message)
end
