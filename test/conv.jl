# Tests for convolutions of `NPUArray`s: `NNlib.conv` and `NNlib.maxpool` of them,
# the `@fuse` rewrite and the fused function, the layout of a launch, the weights
# as the cores read them and the design. None of them needs the toolchain or an
# NPU.

using IRON: Conv, Pooled, Pool, ConvOp, ConvKernel, ConvStage, ConvStyle, lazy_call,
    fuse_conv, conv_layout, conv_program, conv_geometry, pack_conv_weights!, object_length,
    conv_rounds, weight_columns, column_view, shares_launch, conv_core_bytes, CORE_MEMORY,
    access_pattern
using NNlib: conv, maxpool, DenseConvDims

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
    # The destination of a convolution is no array of the buffer of an operand.
    X, K = host_array(BFloat16, 8, 8, 1, 2), host_array(BFloat16, 5, 5, 1, 4)
    @test_throws "cannot be one of its operands" IRON.fused_conv!(reshape(X, 4, 4, 4, 2), nothing, Conv(X, K), Any[])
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
    @test lazy_call(conv, X, K; flipped = true).flipped
    @test_throws "stride = 2" lazy_call(conv, X, K; stride = 2)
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
    @test fused === Fused{Apply{Type{BFloat16}, Tuple{Pool{2, Apply{typeof(relu), Tuple{Apply{typeof(+), Tuple{Product, Argument{1}}}}}}}}, 1}()
    # The convolution itself, as `copy` computes it.
    @test fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(identity, c)))[1] === nothing
    # A `BFloat16` number is an argument, given at run time; a `Float32` is compiled in.
    fused, _, arguments = fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(*, Broadcast.broadcasted(+, c, BFloat16(2)), 0.5f0)))
    @test arguments == [BFloat16(2)]
    @test fused === Fused{Apply{typeof(*), Tuple{Apply{typeof(+), Tuple{Product, IRON.Scalar{1, BFloat16}}}, Literal{0.5f0}}}, 1}()

    @test_throws "a BFloat16 element per output channel" fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(+, c, host_array(Float32, 1, 1, 6))))
    @test_throws "1 x 1 x channels" fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(+, c, host_array(BFloat16, 1, 24, 6))))
    twice = Broadcast.broadcasted(+, pooled, maxpool(IRON.Unevaluated(Broadcast.broadcasted(relu, c)), (2, 2)))
    @test_throws "different poolings" fuse_conv(Broadcast.instantiate(twice))
    @test_throws "one convolution" fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(+, c, Conv(X, host_array(BFloat16, 5, 5, 1, 6)))))
    @test_throws "one convolution" fuse_conv(Broadcast.instantiate(Broadcast.broadcasted(+, c, Conv(X, K; flipped = true))))
end

@testset "layout of convolutions on the array" begin
    op(x, w, y; fused = nothing, arguments = []) = ConvOp(fused, y, x, w, false, arguments)
    pool = Fused{Apply{Type{BFloat16}, Tuple{Pool{2, Apply{typeof(relu), Tuple{Apply{typeof(+), Tuple{Product, Argument{1}}}}}}}}, 1}()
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
    for N in (4, 64, 1000, 1024, 10000)
        layout = conv_layout(lenet(N))
        G = layout.G
        shapes = [conv_geometry(k) for k in layout.kernels]
        @test all(s -> G * s.input % layout.X == 0 && G * s.output % layout.Y == 0, shapes)
        @test 16 <= layout.X <= 1024 && 16 <= layout.Y <= 1024
        # Every image is computed, by cores that each take as many.
        L = layout.bands * G
        @test 4 * L <= N <= layout.cols * 4 * L
        xb = maximum(s -> s.input, shapes)
        @test conv_core_bytes(layout.X, layout.Y, BFloat16, layout.columns, G * 864, G * 864, xb, IRON.CONV_STACK) <= CORE_MEMORY
        @test layout.columns == 16 * 25 * 6 ÷ 16 + 1
    end
    # Fewest images per core first: a batch of 10000 is 313 or 314 per core.
    @test conv_layout(lenet(10000)).bands * conv_layout(lenet(10000)).G <= 315
    @test conv_layout(lenet(1024)).bands * conv_layout(lenet(1024)).G == 32
    @test conv_rounds(1000, 4) == (bands = 8, cols = 8)
    @test conv_rounds(100, 4) == (bands = 1, cols = 7)
    @test_throws "at least 4 images" conv_layout(lenet(3))
    # Batches of other sizes, and results of other types, are other launches.
    ops = [lenet(64)[1], lenet(128)[2]]
    @test conv_layout(ops) === nothing
    @test !shares_launch([lenet(64)[1]], lenet(128)[2])
    @test shares_launch([lenet(64)[1]], lenet(64)[2])
    # A convolution that reads the result of one before it through a `reshape` of
    # it runs after that one's launch.
    first, second = lenet(64)
    later = op(reshape(reshape(second.x, length(second.x)), size(second.x)), second.w, second.y; second.fused, second.arguments)
    @test !shares_launch([first], later)
    # Nor one whose weights are what one before it stores, which the launch packs on
    # the host before it runs; the same array, or another of its buffer.
    x1, w1, y1 = host_array(BFloat16, 9, 9, 1, 8), host_array(BFloat16, 5, 5, 1, 1), host_array(BFloat16, 5, 5, 1, 8)
    x2, y2 = host_array(BFloat16, 9, 9, 1, 8), host_array(BFloat16, 5, 5, 8, 8)
    @test conv_layout([op(x1, w1, y1), op(x2, w1, y2)]) !== nothing
    @test !shares_launch([op(x1, w1, y1)], op(x2, y1, y2))
    @test !shares_launch([op(x1, w1, y1)], op(x2, reshape(reshape(y1, length(y1)), size(y1)), y2))
    # Nor one whose fused arrays are what one before it stores, which the launch also
    # packs on the host with the weights.
    biased = Fused{Apply{Type{BFloat16}, Tuple{Apply{typeof(relu), Tuple{Apply{typeof(+), Tuple{Product, Argument{1}}}}}}}, 1}()
    w3, y3 = host_array(BFloat16, 5, 5, 1, 200), host_array(BFloat16, 5, 5, 200, 8)
    @test shares_launch([op(x1, w1, y1)], op(x2, w3, y3; fused = biased, arguments = [host_array(BFloat16, 1, 1, 200)]))
    @test !shares_launch([op(x1, w1, y1)], op(x2, w3, y3; fused = biased, arguments = [y1]))
    # Nor one that stores into the images or the weights that one before it reads.
    for read in (x1, w1), c in (read, reshape(read, size(read)))
        @test IRON.clashes([op(x1, w1, y1)], op(x2, w3, c))
    end
    # The error for cores with too little stack says what needs it.
    short = [op(x1, w1, y1; fused = unique_fusion())]
    layout = conv_layout(short)
    stage = ConvStage(; kernel = only(layout.kernels), x = 1, y = 2, N = 8, layout.cols, layout.bands)
    keep_shortfall(conv_program([stage]; layout.X, layout.Y, weights = 3, layout.columns), 9000, 8000)
    @test_throws "need 9000 bytes of stack for the functions fused into these convolutions, and they have 8000" IRON.make_conv_plan(short)
    # A plan is built in a directory of its own, which is removed. Its buffers
    # are the NPU's.
    npu_present() && mktempdir() do dir
        withenv("TMPDIR" => dir) do
            redirect_stdio(() -> IRON.conv_plan(lenet(64)); stdout = devnull, stderr = devnull)
        end
        @test isempty(readdir(dir))
    end
    @test !shares_launch([lenet(64)[1]], IRON.MatMulOp(nothing, host_array(Float32, 64, 64), host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64), IRON.NPUArray[]))
    @test object_length(784 * 4, BFloat16) == 448
    @test object_length(864 * 2, BFloat16) == 864
    @test object_length(17, BFloat16) === nothing
    @test object_length(2 * 1031, BFloat16) === nothing

    # A column's images: the cores' next objects one after another.
    pattern = access_pattern(A -> column_view(A, 2, 3, 40, 10, 6), (400,))
    @test pattern.offset == 120 && pattern.dims == [(5, 6), (4, 30), (6, 1)]
    # The last column ends with the batch.
    @test access_pattern(A -> column_view(A, 4, 3, 40, 10, 6), (400,)).offset == 280
end

@testset "weights as the cores read them" begin
    w = BFloat16.(randn(Float32, 3, 2, 2, 20))
    bias = BFloat16.(randn(Float32, 20))
    kernel = ConvKernel{1, (8, 8, 2), (3, 2), 20, Fused{Apply{typeof(+), Tuple{Product, Argument{1}}}, 1}, Float32}()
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
    pool = Fused{Pool{2, Apply{typeof(+), Tuple{Product, Argument{1}}}}, 1}
    small = ConvKernel{1, (8, 8, 2), (3, 2), 6, pool, Float32}()
    @test conv_geometry(small).S == 2 && conv_geometry(kernel).S == 1
    columns = pack_conv_weights!(zeros(BFloat16, 16, 13), w[:, :, :, 1:6], [bias[1:6]], small)
    @test columns[9:14, :] == columns[1:6, :]
    @test columns[1:6, 13] == bias[1:6]
    @test all(iszero, columns[[7:8; 15:16], :])
end

@testset "convolution design" begin
    pool = Fused{Apply{Type{BFloat16}, Tuple{Pool{2, Apply{typeof(relu), Tuple{Apply{typeof(+), Tuple{Product, Argument{1}}}}}}}}, 1}
    k1 = ConvKernel{2, (28, 28, 1), (5, 5), 6, pool, BFloat16}()
    k2 = ConvKernel{2, (12, 12, 6), (5, 5), 16, pool, BFloat16}()
    stages = [
        ConvStage(; kernel = k1, x = 1, y = 2, N = 64, cols = 8, bands = 1),
        ConvStage(; kernel = k2, x = 2, y = 3, N = 64, cols = 8, bands = 1),
    ]
    program = conv_program(stages; X = 32, Y = 64, weights = 4, columns = 151)
    mlir = generate_mlir(program)
    @test count("aie.core", mlir) == 32
    @test program.argtypes == [
        Tile{BFloat16, Tuple{64 * 784}}, Tile{BFloat16, Tuple{64 * 864}},
        Tile{BFloat16, Tuple{64 * 256}}, Tile{BFloat16, Tuple{16, 151, 2}},
    ]
    # Each column's memory tile splits the images, broadcasts the weights and
    # joins the results.
    @test count("aie.objectfifo.link", mlir) == 3 * 8
    # The cores multiply 16 output channels at a time in Float32 and pool with
    # the largest of the window.
    @test occursin(r"vector\.fma .*vector<16xf32>", mlir)
    @test occursin(r"arith\.maxsi .*vector<16xi32>", mlir)

    stage(; kwargs...) = ConvStage(; kernel = k1, x = 1, y = 2, N = 64, cols = 8, bands = 1, kwargs...)
    @test_throws "whole objects" conv_program([stage()]; X = 48, Y = 64, weights = 3, columns = 151)
    @test_throws "cover from" conv_program([stage(; N = 65)]; X = 32, Y = 64, weights = 3, columns = 151)
    @test_throws "more than the" conv_program([stage(), stage(; kernel = k2, x = 2, y = 3)]; X = 32, Y = 64, weights = 4, columns = 26)
    @test_throws "same columns" conv_program([stage(), stage(; kernel = k2, x = 2, y = 3, cols = 4, bands = 2)]; X = 32, Y = 64, weights = 4, columns = 151)
    @test_throws "bytes of its" conv_program([stage(; kernel = ConvKernel{16, (28, 28, 1), (5, 5), 6, pool, BFloat16}(), N = 512)]; X = 32, Y = 64, weights = 3, columns = 151)
    @test_throws "at least one" conv_program(ConvStage[]; X = 32, Y = 64, weights = 1, columns = 151)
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
