# Tests for matrix products of `NPUArray`s: the `@fuse` rewrite, fused functions,
# the layout of products on the array and the staged design. None of them needs the
# toolchain or an NPU: the arrays have no device buffer behind them, and the checks
# are on expressions, layouts and the generated MLIR.

using IRON: MatMulOp, MatMulStage, Product, Argument, Literal, Apply, lazy_product,
    fuse_products, launch_layout, row_layout, column_layout, inner_layout

host_array(::Type{T}, dims...) where {T} = NPUArray{T, length(dims)}(nothing, zeros(T, dims...))

relu(x) = max(x, zero(x))
shifted_relu(x, y) = max(x - y, zero(x))

# One load of 16 Float32, the elementwise function, one store.
function clamp_tile!(a::Tile{Float32, Tuple{16}}, o::Tile{Float32, Tuple{16}})
    V = Vec{16, Float32}
    vstore!(min(relu(vload(V, a, 1)), 6.0f0), o, 1)
    return nothing
end

function select_tile!(a::Tile{Int32, Tuple{32}}, o::Tile{Int32, Tuple{16}})
    V = Vec{16, Int32}
    x, y = vload(V, a, 1), vload(V, a, 17)
    vstore!(vselect(vlt(x, y), x & y, xor(x, y) << 2), o, 1)
    return nothing
end

function narrow_tile!(a::Tile{Float32, Tuple{16}}, o::Tile{BFloat16, Tuple{32}})
    v = vload(Vec{16, Float32}, a, 1)
    vstore!(Vec{16, BFloat16}(v), o, 1)
    vstore!(vreinterpret(Vec{16, BFloat16}, vreinterpret(Vec{16, Int16}, Vec{16, BFloat16}(v))), o, 17)
    return nothing
end

function subtract_widened!(a::Tile{Float32, Tuple{16}}, b::Tile{BFloat16, Tuple{16}})
    vstore!(vload(Vec{16, Float32}, a, 1) - Vec{16, Float32}(vload(Vec{16, BFloat16}, b, 1)), a, 1)
    return nothing
end

function bits_tile!(a::Tile{Float32, Tuple{16}}, o::Tile{BFloat16, Tuple{32}})
    vstore!(vreinterpret(Vec{32, BFloat16}, vload(Vec{16, Float32}, a, 1)), o, 1)
    return nothing
end

@testset "integer and bit-level vector operations" begin
    ir = lower(select_tile!, Tuple{Tile{Int32, Tuple{32}}, Tile{Int32, Tuple{16}}})
    for op in ("arith.cmpi", "arith.select", "arith.andi", "arith.xori", "arith.shli")
        @test occursin(Regex("$(replace(op, "." => "\\.")).*vector<16xi"), ir)
    end

    # The vector unit has no Float32 maximum: the positive and negative parts of
    # the lanes are compared as integers.
    ir = lower(clamp_tile!, Tuple{Tile{Float32, Tuple{16}}, Tile{Float32, Tuple{16}}})
    @test !occursin("maxnumf", ir) && !occursin("maximumf", ir) && !occursin("cmpf", ir)
    @test !occursin("arith.select", ir) && !occursin("arith.xori", ir)
    @test occursin(r"arith\.bitcast .*vector<16xf32>.* to vector<16xi32>", ir)
    @test occursin(r"arith\.maxsi .*vector<16xi32>", ir)
    @test occursin(r"arith\.minsi .*vector<16xi32>", ir)

    # A widened subtrahend is not subtracted directly, which the toolchain gets
    # wrong, but as the sum of itself and zero.
    ir = lower(subtract_widened!, Tuple{Tile{Float32, Tuple{16}}, Tile{BFloat16, Tuple{16}}})
    @test occursin(r"%(\w+) = arith\.extf [^\n]*\n(?:[^\n]*\n)*?[^\n]*%(\w+) = arith\.addf %\1, [^\n]*\n[^\n]*arith\.subf %\w+, %\2 ", ir)

    # Narrowing is a truncation; reinterpreting keeps the bits, and changes the
    # number of lanes with them where the lane sizes differ.
    ir = lower(narrow_tile!, Tuple{Tile{Float32, Tuple{16}}, Tile{BFloat16, Tuple{32}}})
    @test occursin(r"arith\.truncf .*vector<16xf32>.* to vector<16xbf16>", ir)
    @test occursin(r"arith\.bitcast .*vector<16xbf16>.* to vector<16xi16>", ir)
    ir = lower(bits_tile!, Tuple{Tile{Float32, Tuple{16}}, Tile{BFloat16, Tuple{32}}})
    @test occursin(r"vector\.bitcast .*vector<16xf32>.* to vector<32xbf16>", ir)
end

@testset "@fuse rewrites products under a broadcast" begin
    products(ex) = count(==(lazy_product), collect_calls(fuse_products(ex, false)))
    collect_calls(ex) = ex isa Expr ?
        vcat((ex.head === :call ? [ex.args[1]] : [])..., map(collect_calls, ex.args)...) : []
    @test products(:(c .= relu.(a * b .+ e))) == 1
    @test products(:(h = BFloat16.(relu.(a * b .+ e)))) == 1
    @test products(:(a * b .+ e)) == 1
    @test products(:(c .= a * b)) == 1
    @test products(:(c .+= a * b)) == 1
    @test products(:(softmax(a * b .+ e; dims = 1))) == 1
    # A product that is not the operand of a broadcast is left alone, as are the
    # operands of a product and other operators.
    @test products(:(c = a * b)) == 0
    @test products(:(f(a * b))) == 0
    @test products(:(relu.((a * b) * d))) == 1
    @test products(:(relu.(a + b))) == 0
    @test products(:(x -> x .* (a * b))) == 1
    @test products(:(a * b * d .+ e)) == 0

    # On anything but NPUArrays the expression means what it means without the macro.
    a, b, e = rand(Float32, 4, 3), rand(Float32, 3, 5), rand(Float32, 4)
    @test (@fuse relu.(a * b .+ e)) == relu.(a * b .+ e)
    c = zeros(Float32, 4, 5)
    @fuse c .= relu.(a * b .- e)
    @test c == relu.(a * b .- e)
    @fuse d = a * b .+ 1
    @test d == a * b .+ 1
    @fuse layer(w, x, bias) = relu.(w * x .+ bias)
    @test layer(a, b, e) == relu.(a * b .+ e)
    @fuse function two_layers(w, x, bias)
        h = relu.(w * x .+ bias)
        return h .+ w * x
    end
    @test two_layers(a, b, e) == relu.(a * b .+ e) .+ a * b
    @test lazy_product(2, 3) == 6

    A, B = host_array(BFloat16, 64, 128), host_array(BFloat16, 128, 256)
    @test lazy_product(A, B) isa MatMul{Float32, BFloat16}
    @test size(lazy_product(A, B)) == (64, 256)
    @test lazy_product(host_array(Int8, 8, 8), host_array(Int8, 8, 8)) isa MatMul{Int32, Int8}
    @test_throws DimensionMismatch MatMul(A, A)
    @test_throws "one element type" MatMul(A, host_array(Int8, 128, 8))
    @test_throws "Int16" MatMul(host_array(Int16, 8, 8), host_array(Int16, 8, 8))
    @test_throws "has no elements until it is computed" lazy_product(A, B)[1, 1]
end

@testset "intermediate results of @fuse" begin
    using IRON: intermediates, pooled, keep!, release!, FuseScope, ARRAY_POOL, empty_pool!
    # Assigned a broadcast over a product and then only multiplied.
    network = quote
        h1 = BFloat16.(relu.(W1 * x .+ b1))
        h2 = BFloat16.(relu.(W2 * h1 .+ b2))
        return softmax(W3 * h2 .+ b3; dims = 1)
    end
    @test intermediates(network) == [:h1, :h2]
    looped = quote
        h = x
        for W in Ws
            h = BFloat16.(relu.(W * h))
        end
        softmax(W3 * h .+ b3)
    end
    @test intermediates(looped) == [:h]
    # Whatever is returned, assigned on, passed to a function, captured, read
    # before the expression assigns it or not the result of a product is not one.
    @test intermediates(:(h = BFloat16.(relu.(W * x)); h)) == []
    @test intermediates(:(h = BFloat16.(relu.(W * x)))) == []
    @test intermediates(:(a = h = BFloat16.(relu.(W * x)); W * h)) == []
    @test intermediates(:(h = BFloat16.(relu.(W * x)); g(h); W * h)) == []
    @test intermediates(:(h = BFloat16.(relu.(W * x)); map(i -> W * h, 1:2))) == []
    @test intermediates(:(h = BFloat16.(relu.(W * x)); c .= W * h; h .= 0)) == []
    @test intermediates(:(h = BFloat16.(relu.(W * x)); @views W * h)) == []
    read_first = quote
        for W in Ws
            h = BFloat16.(relu.(W * h))
        end
        softmax(W3 * h)
    end
    @test intermediates(read_first) == []
    @test intermediates(:(h = BFloat16.(x .+ 1); W * h)) == []

    # The macro makes them variables of its own function and marks their values.
    count_pooled(ex) = ex === pooled ? 1 : ex isa Expr ? sum(count_pooled, ex.args; init = 0) : 0
    expanded = @macroexpand @fuse function net(x, W1, b1, W2, b2, W3, b3)
        h1 = BFloat16.(relu.(W1 * x .+ b1))
        h2 = BFloat16.(relu.(W2 * h1 .+ b2))
        return W3 * h2 .+ b3
    end
    @test count_pooled(expanded) == 2
    @test count_pooled(@macroexpand @fuse h = BFloat16.(relu.(W * x))) == 0
    # They do not replace variables around the expression.
    a, b = rand(Float32, 4, 4), rand(Float32, 4, 4)
    h = nothing
    c = @fuse begin
        h = relu.(a * b)
        a * h
    end
    @test h === nothing && c == a * relu.(a * b)

    # The arrays go back to the pool when the expression ends, unless something
    # else has seen them.
    empty_pool!()
    x, y = host_array(BFloat16, 4, 4), host_array(BFloat16, 4, 4)
    scope = FuseScope(MatMulOp[], NPUArray[x, y])
    task_local_storage(IRON.PENDING_KEY, scope) do
        @test keep!(x) === x
        @test keep!(3) == 3
    end
    @test only(scope.temporaries) === y
    release!(scope)
    @test isempty(scope.temporaries)
    @test length(ARRAY_POOL) == 1 && ARRAY_POOL[1][3] === y
    empty_pool!()
    @test isempty(ARRAY_POOL)
    @test IRON.pending() === nothing
end

@testset "fused functions" begin
    A, B = host_array(BFloat16, 64, 128), host_array(BFloat16, 128, 256)
    bias, other = host_array(BFloat16, 64), host_array(BFloat16, 64)
    p = MatMul(A, B)
    lazy(f, args...) = Broadcast.broadcasted(f, args...)

    fused, product, arguments = IRON.fuse(lazy(relu, lazy(+, p, bias)))
    @test fused === Fused{Apply{typeof(relu), Tuple{Apply{typeof(+), Tuple{Product, Argument{1}}}}}, 1}()
    @test product === p
    @test length(arguments) == 1 && arguments[1] === bias

    # The same vector twice is one argument; numbers are part of the function.
    fused, _, arguments = IRON.fuse(lazy(shifted_relu, lazy(+, p, bias, other), bias))
    @test fused isa Fused{
        Apply{typeof(shifted_relu), Tuple{Apply{typeof(+), Tuple{Product, Argument{1}, Argument{2}}}, Argument{1}}}, 2,
    }
    @test length(arguments) == 2
    fused, _, arguments = IRON.fuse(lazy(BFloat16, lazy(min, lazy(relu, p), 6.0f0)))
    @test fused === Fused{Apply{Type{BFloat16}, Tuple{Apply{typeof(min), Tuple{Apply{typeof(relu), Tuple{Product}}, Literal{6.0f0}}}}}, 0}()
    @test isempty(arguments)
    # The product alone is no function at all.
    @test IRON.fuse(lazy(identity, p))[1] === nothing

    # The element type is the one broadcasting gives.
    @test Broadcast.combine_eltypes(relu, (lazy(+, p, bias),)) === Float32
    @test Broadcast.combine_eltypes(BFloat16, (lazy(relu, p),)) === BFloat16
    @test Broadcast.BroadcastStyle(typeof(p)) isa IRON.MatMulStyle

    @test_throws "two" IRON.fuse(lazy(+, p, MatMul(A, B)))
    @test_throws "one per row" IRON.fuse(lazy(+, p, host_array(BFloat16, 256)))
    @test_throws "one per row" IRON.fuse(lazy(+, p, host_array(Float32, 64)))
    @test_throws "vectors along its rows" IRON.fuse(lazy(+, p, host_array(BFloat16, 64, 256)))
    @test_throws "captures" (y = 2.0f0; IRON.fuse(lazy(x -> x + y, p)))
    @test_throws "cannot fuse" IRON.fuse(lazy(+, p, zeros(Float32, 64)))
    # A function a core cannot run is rejected when the expression is evaluated.
    @test_throws "`exp` cannot be fused" IRON.fuse(lazy(exp, p))
    @test_throws "`*` cannot be fused" IRON.fuse(lazy(*, p, 2.0f0))
    # Without a product there is nothing to fuse into, and no loop on the host.
    @test_throws "only fused into a matrix product" relu.(bias)
    @test_throws "only fused into a matrix product" bias .+ other
    @test_throws "cannot be one of its operands" mul!(A, A, host_array(BFloat16, 128, 128))
    @test_throws DimensionMismatch mul!(host_array(Float32, 64, 64), A, B)
end

@testset "layout of products on the array" begin
    # Rows: the work of the busiest core first, then the padding.
    @test row_layout(512, 16:16:64) == (bands = 1, cols = 8, tilerows = 64)
    @test row_layout(4096, 16:16:64) == (bands = 8, cols = 8, tilerows = 64)
    @test row_layout(10, 16:16:64) == (bands = 1, cols = 1, tilerows = 16)
    @test row_layout(100, 16:16:64) == (bands = 1, cols = 7, tilerows = 16)
    @test row_layout(300, 16:16:32) == (bands = 3, cols = 7, tilerows = 16)
    @test row_layout(300, 16:16:64) == (bands = 1, cols = 7, tilerows = 48)
    @test column_layout(1024, 1:64) == (n = 64, rows = 4, N = 1024)
    @test column_layout(1000, 1:64) == (n = 50, rows = 4, N = 1000)
    @test column_layout(7, 1:64) == (n = 2, rows = 4, N = 8)
    # Three rows of cores without padding rather than four with.
    @test column_layout(4095, 1:64) == (n = 39, rows = 3, N = 4095)
    @test_throws "at most" column_layout(256 * 4 * 64 + 1, 1:64)
    @test inner_layout(BFloat16, 784) == (k = 64, K = 784)
    @test inner_layout(BFloat16, 513) == (k = 64, K = 514)
    @test inner_layout(BFloat16, 20) == (k = 64, K = 64)
    @test inner_layout(Int8, 1024) == (k = 64, K = 1024)
    @test inner_layout(Int8, 100) == (k = 8, K = 104)

    # The layers of an MLP as one launch: the hidden activations are used where
    # they are, the 10-row last layer runs on one column with padded copies.
    x = host_array(BFloat16, 784, 1024)
    W1, W2, W3 = host_array(BFloat16, 512, 784), host_array(BFloat16, 512, 512), host_array(BFloat16, 10, 512)
    h1, h2 = host_array(BFloat16, 512, 1024), host_array(BFloat16, 512, 1024)
    logits = host_array(Float32, 10, 1024)
    ops = [
        MatMulOp(nothing, h1, W1, x, NPUArray[]), MatMulOp(nothing, h2, W2, h1, NPUArray[]),
        MatMulOp(nothing, logits, W3, h2, NPUArray[]),
    ]
    layout, padded = launch_layout(ops)
    @test (layout.m, layout.k, layout.n, layout.rows) == (64, 64, 64, 4)
    @test [(s.M, s.bands, s.cols, s.tilerows, s.K, s.N, s.out) for s in layout.stages] ==
        [(512, 1, 8, 64, 784, 1024, BFloat16), (512, 1, 8, 64, 512, 1024, BFloat16), (64, 1, 1, 16, 512, 1024, Float32)]
    # x, h1 and h2 are each one buffer of the design wherever they appear.
    @test [(s.a, s.b, s.c) for s in layout.stages] == [(1, 2, 3), (4, 3, 5), (6, 5, 7)]
    @test all(p -> p.a === p.b === p.c === nothing, padded[1:2])
    # A Float32 result among BFloat16 ones takes two elements of a tile each.
    @test padded[3].a == (64, 512) && padded[3].b === nothing && padded[3].c == (32, 1024)
    @test IRON.launch_key(ops) == IRON.launch_key(copy(ops))
    @test IRON.launch_key(ops) != IRON.launch_key(ops[[1, 3]])

    # Float32 results alone are accumulated in place, in tiles of their own type.
    c = host_array(Float32, 512, 1024)
    layout, padded = launch_layout([MatMulOp(nothing, c, W2, h1, NPUArray[])])
    @test only(layout.stages).tilerows == 64 && only(padded).c === nothing

    # Layers of other heights share the launch's tiles: on fewer columns, and in
    # blocks that overlap where the height is not a multiple of the tile's.
    narrow, small = host_array(BFloat16, 256, 1024), host_array(BFloat16, 100, 1024)
    Wn, Ws = host_array(BFloat16, 256, 512), host_array(BFloat16, 100, 256)
    layout, padded = launch_layout(
        [ops[1], MatMulOp(nothing, narrow, Wn, h1, NPUArray[]), MatMulOp(nothing, small, Ws, narrow, NPUArray[])]
    )
    @test [(s.M, s.bands, s.cols, s.tilerows) for s in layout.stages] == [(512, 1, 8, 64), (256, 1, 4, 64), (100, 1, 2, 64)]
    @test all(p -> p.a === p.b === p.c === nothing, padded)
    @test row_layout(256, 16:16:64) == (bands = 1, cols = 8, tilerows = 32)
    layout, padded = launch_layout([MatMulOp(nothing, host_array(Float32, 300, 1000), host_array(BFloat16, 300, 784), host_array(BFloat16, 784, 1000), NPUArray[])])
    @test (layout.m, layout.n, layout.rows) == (48, 50, 4)
    @test only(layout.stages).M == 300 && only(padded) == (a = nothing, b = nothing, c = nothing, blockrows = 300, mc = 48)

    # What cannot share a launch: a result that the next product would read from
    # a padded copy, other numbers of columns, other element types.
    odd = host_array(BFloat16, 33, 1024)
    Wo, Wn = host_array(BFloat16, 33, 512), host_array(BFloat16, 512, 33)
    @test launch_layout([MatMulOp(nothing, odd, Wo, h1, NPUArray[])])[2][1].c == (48, 1024)
    @test launch_layout([MatMulOp(nothing, odd, Wo, h1, NPUArray[]), MatMulOp(nothing, h2, Wn, odd, NPUArray[])]) === nothing
    @test launch_layout([ops[1], MatMulOp(nothing, host_array(Float32, 512, 512), W2, W2, NPUArray[])]) === nothing
    i8 = host_array(Int8, 64, 64)
    @test launch_layout([ops[1], MatMulOp(nothing, host_array(Int32, 64, 64), i8, i8, NPUArray[])]) === nothing
    @test_throws "stored as Float32" launch_layout([MatMulOp(nothing, host_array(Int32, 512, 1024), W2, h1, NPUArray[])])
    square = host_array(BFloat16, 33, 33)
    @test_throws "both operands" launch_layout([MatMulOp(nothing, host_array(Float32, 33, 33), square, square, NPUArray[])])
end

@testset "staged matmul design" begin
    hidden = Fused{Apply{Type{BFloat16}, Tuple{Apply{typeof(relu), Tuple{Apply{typeof(+), Tuple{Product, Argument{1}}}}}}}, 1}()
    output = Fused{Apply{typeof(+), Tuple{Product, Argument{1}}}, 1}()
    stages = [
        MatMulStage(; M = 80, bands = 1, cols = 3, tilerows = 32, K = 100, N = 64, fused = hidden, out = BFloat16, a = 1, b = 2, c = 3, arguments = 6),
        MatMulStage(; M = 64, bands = 2, cols = 1, tilerows = 16, K = 80, N = 64, fused = output, out = Float32, a = 4, b = 3, c = 5, arguments = 7),
    ]
    program = matmul_program(BFloat16, stages; m = 32, n = 16, rows = 2)
    mlir = generate_mlir(program)

    # 2 x 3 cores for two products; the buffers are the products' operands,
    # results and arguments, the Float32 result in rows of half the tile. The
    # first product's result is the second's B.
    @test count("aie.core", mlir) == 6
    @test program.argtypes == [
        Tile{BFloat16, Tuple{80, 100}}, Tile{BFloat16, Tuple{100, 64}}, Tile{BFloat16, Tuple{80, 64}},
        Tile{BFloat16, Tuple{64, 80}}, Tile{Float32, Tuple{32, 64}},
        Tile{BFloat16, Tuple{80, 64}}, Tile{BFloat16, Tuple{64, 64}},
    ]
    # The third block of the first product's 80 rows starts 32 rows before the
    # end, in A as in the result.
    @test occursin(r"static_offset = 48 : i32, static_sizes = array<i64: 1, 1, 64, 32>[^\n]*memref<100x80xbf16>", mlir)
    @test occursin(r"static_offset = 48 : i32, static_sizes = array<i64: 1, 1, 64, 32>[^\n]*memref<64x80xbf16>", mlir)
    # Each core has a Float32 tile to accumulate in and a tile for the arguments.
    @test count(r"aie\.buffer.*scratch\d_1.*memref<1x16x32xf32>", mlir) == 6
    @test count(r"aie\.buffer.*scratch\d_2.*memref<1x1x32xbf16>", mlir) == 6
    # A band of A goes out as a chain: the arguments, the whole tiles, and a last
    # tile that overlaps them where K is not a multiple of k.
    @test count("aie.next_bd", mlir) >= 3 * 2 + 2 * 2
    # The cores narrow the first product and send the bits of the second.
    @test occursin(r"arith\.truncf .*vector<16xf32>.* to vector<16xbf16>", mlir)
    @test occursin(r"vector\.bitcast .*vector<16xf32>.* to vector<32xbf16>", mlir)
    @test occursin(r"arith\.maxsi .*vector<16xi32>", mlir)

    # One product, as `mul!` runs it: three buffers, no function.
    plain = matmul_program(BFloat16, 512, 128, 256)
    @test plain.argtypes ==
        [Tile{BFloat16, Tuple{512, 128}}, Tile{BFloat16, Tuple{128, 256}}, Tile{Float32, Tuple{512, 256}}]
    @test count("aie.core", generate_mlir(plain)) == 32

    stage(; kwargs...) = MatMulStage(; M = 512, bands = 1, cols = 8, tilerows = 64, K = 64, N = 256, out = Float32, a = 1, b = 2, c = 3, kwargs...)
    @test_throws "must cover" matmul_program(BFloat16, [stage(; M = 600)])
    @test_throws "must cover" matmul_program(BFloat16, [stage(; M = 501)])
    @test_throws "whole blocks" matmul_program(BFloat16, [stage(; M = 500, tilerows = 32), stage(; out = BFloat16, c = 4)])
    @test_throws "at most 32" matmul_program(BFloat16, [stage(), stage(; out = BFloat16, c = 4)])
    @test_throws "K of at least" matmul_program(BFloat16, [stage(; K = 32)])
    @test_throws "N a multiple" matmul_program(BFloat16, [stage(; N = 100)])
    @test_throws "buffer of arguments" matmul_program(BFloat16, [stage(; fused = hidden, out = BFloat16)])
    @test_throws "is used as" matmul_program(BFloat16, [stage(), stage(; K = 128)])
    @test_throws "without gaps" matmul_program(BFloat16, [stage(; c = 5)])
    @test_throws "bytes of a core's" matmul_program(BFloat16, [stage(; tilerows = 64)]; m = 128)
    @test_throws "at least one" matmul_program(BFloat16, MatMulStage[])
end

@testset "Int8 matmul designs" begin
    mlir = generate_mlir(matmul_program(Int8, 1024, 1024, 1024))
    @test count("aie.core", mlir) == 32
    @test count("aie.objectfifo.link", mlir) == 8 + 8 + 4
    @test occursin("vector.contract", mlir)
    @test_throws "whole tiles" matmul_program(Int8, 1000, 1024, 1024)
    @test count("aie.core", generate_mlir(matmul_transposed_program(1024, 1024, 1024))) == 32
end
