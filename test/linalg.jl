# Tests for matrix products of `NPUArray`s: the `@fuse` rewrite, fused functions,
# the layout of products on the array and the staged design. None of them needs the
# toolchain or an NPU: the arrays have no device buffer behind them, and the checks
# are on expressions, layouts and the generated MLIR.

using IRON: MatMulOp, MatMulStage, Product, Argument, Literal, Scalar, Apply, lazy_product,
    fuse_products, launch_layout, row_layout, column_layout, inner_layout,
    inner_layouts, is_staged, narrowing, pack_arguments!, fuse, node_type
using IRON: QuantizedMatrix, chunk_columns, chunk_rows, chunked, unchunked, stored_size,
    chunk_storage, chunk_values, operand_family, acctype, core_bytes, write_arguments!

import NNlib
using NNlib: relu

host_array(::Type{T}, dims...) where {T} = NPUArray{T, length(dims)}(nothing, zeros(T, dims...))

# Keeps in the on-disk cache that the cores of `program` need `needed` bytes of stack and
# have `given`, as a build that fails for it does.
function keep_shortfall(program, needed, given)
    key = IRON.design_key(generate_mlir(program), IRON.AIE_LLVM_Toolchain_jll.artifact_dir, String[])
    IRON.ObjCache.put!(IRON.STACK_NAMESPACE, IRON.ObjCache.keyhash(1, key...), IRON.pack_shortfall(IRON.StackShortfall(needed, given)))
    return nothing
end
# A function to fuse that no other run of the tests has: `keep_shortfall` is for good.
unique_fusion() = Fused{Apply{Type{BFloat16}, Tuple{Apply{typeof(+), Tuple{Product, IRON.Literal{rand(Float32)}}}}}, 0}()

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

    # A widened subtrahend is subtracted directly.
    ir = lower(subtract_widened!, Tuple{Tile{Float32, Tuple{16}}, Tile{BFloat16, Tuple{16}}})
    @test occursin(r"%(\w+) = arith\.extf [^\n]*\n[^\n]*arith\.subf %\w+, %\1 ", ir)
    @test !occursin("arith.addf", ir)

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
    @test products(:(a * b + d)) == 0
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
    @test_throws "with each other" MatMul(A, host_array(Int8, 128, 8))
    @test_throws "Int16" MatMul(host_array(Int16, 8, 8), host_array(Int16, 8, 8))
    @test_throws "has no elements until it is computed" lazy_product(A, B)[1, 1]
end

@testset "results of @fuse are arrays of their own" begin
    # `@fuse` adds nothing to an expression but the lazy products and the
    # function that collects them: no variables of its own, no arrays kept.
    expanded = @macroexpand @fuse function net(x, W1, b1, W2, b2, W3, b3)
        h1 = BFloat16.(relu.(W1 * x .+ b1))
        h2 = BFloat16.(relu.(W2 * h1 .+ b2))
        return W3 * h2 .+ b3
    end
    heads(ex) = ex isa Expr ? vcat(ex.head, map(heads, ex.args)...) : Symbol[]
    @test !(:local in heads(expanded))
    # A function defined in a function assigns the variables it captures, as it
    # does without the macro.
    a, b = rand(Float32, 4, 4), rand(Float32, 4, 4)
    function captured()
        h = nothing
        @fuse inner() = begin
            h = relu.(a * b)
            a * h
        end
        return inner(), h
    end
    @test captured() == (a * relu.(a * b), relu.(a * b))

    # The array for a result, to store into with `.=` or `mul!`: of the size of
    # the product, and of its element type unless another is given.
    W, x = host_array(BFloat16, 64, 128), host_array(BFloat16, 128, 256)
    @test size(MatMul(W, x)) == (64, 256)
    @test_throws DimensionMismatch MatMul(x, W)
    # (Allocating needs a device; which methods there are does not.)
    @test which(similar, Tuple{MatMul}).module === IRON
    @test which(similar, Tuple{MatMul, Type{BFloat16}}).module === IRON
end

# The ops that `f` collects under `@fuse`, which are not run.
function collected_ops(f)
    queue = Any[]
    task_local_storage(f, IRON.PENDING_KEY, queue)
    return queue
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

    # The same vector twice is one argument.
    fused, _, arguments = IRON.fuse(lazy(shifted_relu, lazy(+, p, bias, other), bias))
    @test fused isa Fused{
        Apply{typeof(shifted_relu), Tuple{Apply{typeof(+), Tuple{Product, Argument{1}, Argument{2}}}, Argument{1}}}, 2,
    }
    @test length(arguments) == 2
    # A `Float32` is compiled in.
    fused, _, arguments = IRON.fuse(lazy(BFloat16, lazy(min, lazy(relu, p), 6.0f0)))
    @test fused === Fused{Apply{Type{BFloat16}, Tuple{Apply{typeof(min), Tuple{Apply{typeof(relu), Tuple{Product}}, Literal{6.0f0}}}}}, 0}()
    @test isempty(arguments) && IRON.runtime_arguments(BFloat16, 6.0f0) === nothing
    # A number of the type of the vector arguments is taken at run time: a new
    # value is the same function.
    fused, _, arguments = IRON.fuse(lazy(*, lazy(+, p, bias), BFloat16(0.5)))
    @test fused === Fused{Apply{typeof(*), Tuple{Apply{typeof(+), Tuple{Product, Argument{1}}}, Scalar{2, BFloat16}}}, 2}()
    @test arguments[1] === bias && arguments[2] === BFloat16(0.5)
    # `@fastmath` under `@fuse` reaches the function that is fused.
    c = host_array(BFloat16, 64, 256)
    @test only(collected_ops(() -> @fuse @fastmath c .= tanh.(BFloat16.(A * B)))).fused ===
        Fused{Apply{typeof(Base.FastMath.tanh_fast), Tuple{Apply{Type{BFloat16}, Tuple{Product}}}}, 0}()
    @test IRON.fuse(lazy(*, lazy(+, p, bias), BFloat16(2)))[1] === fused
    @test IRON.node_type(Scalar{1, BFloat16}, Float32, BFloat16) === Vec{16, BFloat16}
    # Numbers of other types are compiled in.
    @test IRON.fuse(lazy(/, p, 2))[1] === Fused{Apply{typeof(/), Tuple{Product, Literal{2}}}, 0}()
    # The product alone is no function at all.
    @test IRON.fuse(lazy(identity, p))[1] === nothing

    # The element type is the one broadcasting gives.
    @test Broadcast.combine_eltypes(relu, (lazy(+, p, bias),)) === Float32
    @test Broadcast.combine_eltypes(BFloat16, (lazy(relu, p),)) === BFloat16
    @test Broadcast.BroadcastStyle(typeof(p)) isa IRON.MatMulStyle

    @test_throws "two" IRON.fuse(lazy(+, p, MatMul(A, host_array(BFloat16, 128, 256))))
    @test_throws "one per row" IRON.fuse(lazy(+, p, host_array(BFloat16, 256)))
    @test_throws "one per row" IRON.fuse(lazy(+, p, host_array(Float32, 64)))
    @test_throws "vectors along its rows" IRON.fuse(lazy(+, p, host_array(BFloat16, 64, 256)))
    @test_throws "captures" (y = 2.0f0; IRON.fuse(lazy(x -> x + y, p)))
    @test_throws "cannot fuse" IRON.fuse(lazy(+, p, zeros(Float32, 64)))
    # A function a core cannot run is rejected when the expression is evaluated.
    @test_throws "`cbrt` cannot be fused" IRON.fuse(lazy(cbrt, p))
    @test IRON.fuse(lazy(exp10, p))[1] === Fused{Apply{typeof(exp10), Tuple{Product}}, 0}()
    # Float32 lanes have a product and a quotient, made of BFloat16 multiplies.
    @test IRON.fuse(lazy(*, p, 2.0f0))[1] === Fused{Apply{typeof(*), Tuple{Product, Literal{2.0f0}}}, 0}()
    @test IRON.fuse(lazy(/, p, bias))[1] === Fused{Apply{typeof(/), Tuple{Product, Argument{1}}}, 1}()
    # Without a product there is nothing to fuse into, and no loop on the host.
    @test_throws "only fused into a matrix product" relu.(bias)
    @test_throws "only fused into a matrix product" bias .+ other
    @test_throws "cannot be one of its operands" mul!(A, A, host_array(BFloat16, 128, 128))
    # Nor an array of the buffer of one, which the launch would read as it stores into it.
    @test_throws "cannot be one of its operands" mul!(reshape(reshape(A, length(A)), size(A)), A, host_array(BFloat16, 128, 128))
    @test_throws "cannot be one of its operands" @fuse reshape(A, 64, 128) .= BFloat16.(A * host_array(BFloat16, 128, 128))
    # A number fused into a product is no array of any buffer.
    c, v = host_array(Float32, 64, 128), host_array(BFloat16, 64)
    @test length(collected_ops(() -> (@fuse c .= (A * host_array(BFloat16, 128, 128)) .* BFloat16(0.5)))) == 1
    @test length(collected_ops(() -> (@fuse c .= max.(A * host_array(BFloat16, 128, 128) .+ v, BFloat16(0.25))))) == 1
    W8, x8, d8 = host_array(Int8, 64, 128), host_array(Int8, 128, 64), host_array(Int8, 64, 64)
    @test length(collected_ops(() -> (@fuse d8 .= shift_round_saturate.(Int8, W8 * x8 .+ Int32(-3), 7)))) == 1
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
    @test only(layout.stages).M == 300 && only(padded) == (a = nothing, b = nothing, c = nothing, intermediate = nothing, blockrows = 300, mc = 48)

    # What cannot share a launch: a result that the next product would read from
    # a padded copy, other numbers of columns, other element types.
    odd = host_array(BFloat16, 33, 1024)
    Wo, Wn = host_array(BFloat16, 33, 512), host_array(BFloat16, 512, 33)
    @test launch_layout([MatMulOp(nothing, odd, Wo, h1, NPUArray[])])[2][1].c == (48, 1024)
    # The error for cores with too little stack names the launch's tiles.
    op = MatMulOp(unique_fusion(), host_array(BFloat16, 512, 1024), W1, x, NPUArray[])
    layout, _ = launch_layout([op])
    keep_shortfall(IRON.matmul_program(BFloat16, layout.stages; layout.m, layout.k, layout.n, layout.rows), 9000, 8000)
    @test_throws "the cores need 9000 bytes of stack for the functions fused into this launch, and its tiles of $(layout.m) x $(layout.k) of BFloat16" IRON.make_plan([op])
    @test launch_layout([MatMulOp(nothing, odd, Wo, h1, NPUArray[]), MatMulOp(nothing, h2, Wn, odd, NPUArray[])]) === nothing
    @test launch_layout([ops[1], MatMulOp(nothing, host_array(Float32, 512, 512), W2, W2, NPUArray[])]) === nothing
    i8 = host_array(Int8, 64, 64)
    @test launch_layout([ops[1], MatMulOp(nothing, host_array(Int32, 64, 64), i8, i8, NPUArray[])]) === nothing
    @test_throws "stored as Float32" launch_layout([MatMulOp(nothing, host_array(Int32, 512, 1024), W2, h1, NPUArray[])])
    square = host_array(BFloat16, 33, 33)
    @test_throws "both operands" launch_layout([MatMulOp(nothing, host_array(Float32, 33, 33), square, square, NPUArray[])])
    # A plain `Int8` product has a design with a buffer for each operand; a
    # matrix that is both is one buffer, of a staged design.
    i8, j8 = host_array(Int8, 128, 128), host_array(Int8, 128, 128)
    @test !is_staged([MatMulOp(nothing, host_array(Int32, 128, 128), i8, j8, NPUArray[])])
    squared = [MatMulOp(nothing, host_array(Int32, 128, 128), i8, i8, NPUArray[])]
    @test is_staged(squared)
    layout, padded = launch_layout(squared)
    @test only(layout.stages).a == only(layout.stages).b == 1 && only(layout.stages).c == 2
    @test only(padded).a === only(padded).b === only(padded).c === nothing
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

@testset "fused exp" begin
    # `exp` of a product is computed by the cores: clamped to the range in which
    # it is finite, then products of BFloat16 limbs and a shift onto the exponent.
    a, b = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 256)
    fused, _, _ = fuse(Broadcast.broadcasted(exp, MatMul(a, b)))
    @test fused === Fused{Apply{typeof(exp), Tuple{Product}}, 0}()
    @test node_type(typeof(fused).parameters[1], Float32, BFloat16) === Vec{16, Float32}
    @test IRON.EXP_RANGE == (-87.0f0, 88.0f0)
    @test isfinite(exp(IRON.EXP_RANGE[2])) && !issubnormal(exp(IRON.EXP_RANGE[1]))
    mlir = generate_mlir(matmul_program(BFloat16, 512, 64, 256; fused, out = Float32))
    @test !occursin("math.exp", mlir)
    @test occursin(r"arith\.shli .*vector<16xi32>", mlir)
    @test occursin("dense<0x4B400000>", mlir) && occursin("dense<0.693124175>", mlir)
    # 6 products for x * log2(e), 1 + 3 * 3 for the polynomial, in each core.
    @test count("vector.fma", mlir) >= 32 * 16
end

# What a softmax is made of, on one column of 16 Float32: the largest lane and the
# sum in every lane, a product and a reciprocal.
function column_tile!(a::Tile{Float32, Tuple{16}}, o::Tile{Float32, Tuple{64}})
    x = vload(Vec{16, Float32}, a, 1)
    vstore!(IRON.reduce_lanes(max, IRON.keep_lanes(max, x, Val(10))), o, 1)
    vstore!(IRON.reduce_lanes(+, IRON.keep_lanes(+, x, Val(16)), x), o, 17)
    vstore!(x * x, o, 33)
    vstore!(inv(x), o, 49)
    return nothing
end

function reduce_tile!(a::Tile{Int32, Tuple{16}}, o::Tile{Int32, Tuple{2}})
    v = vload(Vec{16, Int32}, a, 1)
    o[1] = sum(v)
    o[2] = maximum(v)
    return nothing
end

@testset "products and reductions of Float32 lanes" begin
    # Float32 lanes have no multiply, divide or compare: products are BFloat16
    # multiply-accumulates, the reciprocal starts from the bits, the largest lane
    # is found among integers, and a reduction is rotations of the vector.
    fa, fo = ObjectFifo{Tile{Float32, Tuple{16}}}("a"), ObjectFifo{Tile{Float32, Tuple{64}}}("o")
    rt = Runtime()
    start!(rt, Worker(column_tile!, [consumer(fa), producer(fo)]))
    fill!(rt, producer(fa), 1)
    drain!(rt, consumer(fo), 2)
    mlir = generate_mlir(Program(npu2, rt, [Tile{Float32, Tuple{16}}, Tile{Float32, Tuple{64}}]))
    @test !occursin("arith.mulf", replace(mlir, r"[^\n]*vector<16xbf16>[^\n]*" => ""))
    @test !occursin("arith.divf", mlir) && !occursin("arith.maximumf", mlir)
    @test !occursin("vector.reduction", mlir)
    # Rotations by 8, 4, 2 and 1 lanes for each reduction, and one that keeps 10.
    @test count("aievec.shift", mlir) == 9
    @test count(r"arith\.maxsi .*vector<16xi32>", mlir) >= 4
    # 8 multiply-accumulates for a product, 3 + 8 + 4 for a reciprocal.
    @test count("vector.fma", mlir) == 8 + 15
    @test occursin("$(IRON.INVERSE_ESTIMATE)", mlir)

    # `sum` and `maximum` of a vector as numbers are reductions.
    fi, fr = ObjectFifo{Tile{Int32, Tuple{16}}}("a"), ObjectFifo{Tile{Int32, Tuple{2}}}("o")
    rt = Runtime()
    start!(rt, Worker(reduce_tile!, [consumer(fi), producer(fr)]))
    fill!(rt, producer(fi), 1)
    drain!(rt, consumer(fr), 2)
    mlir = generate_mlir(Program(npu2, rt, [Tile{Int32, Tuple{16}}, Tile{Int32, Tuple{2}}]))
    @test occursin(r"vector\.reduction.*kind<add>|vector\.reduction <add>", mlir)
    @test occursin(r"vector\.reduction.*kind<maxsi>|vector\.reduction <maxsi>", mlir)
end

@testset "softmax in the cores" begin
    using NNlib: softmax
    using IRON: Columnwise, Unevaluated, ColumnReduction, column_nodes,
        reduces_columns, fused_call, unevaluated_call, unevaluated

    # What `@fuse` makes of a call with an expression over a product: the
    # function gets the expression as it is written, and what it returns is
    # computed unless it is an operand of a broadcast or stored with `.=`.
    calls(ex) = ex isa Expr ? vcat((ex.head === :call ? [ex.args[1]] : [])..., map(calls, ex.args)...) : []
    expanded = fuse_products(:(softmax(a * b .+ e; dims = 1)), false)
    @test expanded.args[1] === fused_call && Meta.isexpr(expanded.args[2], :parameters)
    @test expanded.args[3] === :softmax && expanded.args[4].args[1] === unevaluated
    @test calls(fuse_products(:(p .= softmax(a * b; dims = 1)), false)) == [unevaluated_call, lazy_product]
    @test unevaluated_call in calls(fuse_products(:(x ./ sum(exp.(a * b); dims = 1)), false))
    @test !(fused_call in calls(fuse_products(:(x ./ sum(exp.(a * b); dims = 1)), false)))
    @test calls(fuse_products(:(f(a * b)), false)) == [fused_call, lazy_product]
    @test calls(fuse_products(:(f(a + b, c)), false)) == [:f, :+]
    @test calls(fuse_products(:(a * b + d), false)) == [:+, :*]
    @test calls(
        fuse_products(
            :(
                map(a * b .+ e) do x
                    x
                end
            ), false
        )
    )[1] === :map

    # On host arrays the calls mean what they mean without the macro.
    a, b, e = rand(Float32, 4, 3), rand(Float32, 3, 5), rand(Float32, 4)
    @test (@fuse softmax(a * b .+ e; dims = 1)) == softmax(a * b .+ e; dims = 1)
    @test (@fuse sum(a * b .+ e; dims = 1)) == sum(a * b .+ e; dims = 1)
    @test (@fuse exp.(a * b) ./ sum(exp.(a * b); dims = 1)) == exp.(a * b) ./ sum(exp.(a * b); dims = 1)
    @test (@fuse size(a * b)) == (4, 5)
    @test (@fuse identity((1:3) .* (2 * 1))) === identity((1:3) .* (2 * 1))
    p = zeros(Float32, 4, 5)
    @fuse p .= softmax(a * b; dims = 1)
    @test p == softmax(a * b; dims = 1)
    @test all(x -> isapprox(x, 1; atol = 1.0e-6), sum(softmax(a * b; dims = 1); dims = 1))
    @test softmax(a * b; dims = 2) ≈ exp.(a * b) ./ sum(exp.(a * b); dims = 2)
    @test softmax([1.0f4 1.0f4; -1.0f4 1.0f4]) == [1.0f0 0.5f0; 0.0f0 0.5f0]

    # The expression softmax builds over a product of NPUArrays: the largest of
    # the column taken off, the exponential, and that times the reciprocal of its
    # sum, with the column's 10 rows in the nodes that reduce it.
    W, h, bias = host_array(BFloat16, 10, 128), host_array(BFloat16, 128, 256), host_array(BFloat16, 10)
    logits = unevaluated.(MatMul(W, h) .+ bias)
    @test logits isa Unevaluated{Float32} && size(logits) == (10, 256)
    @test unevaluated.(a .+ 1) == a .+ 1
    @test maximum(logits; dims = 1) isa ColumnReduction{Float32} && size(sum(logits; dims = 1)) == (1, 256)
    @test_throws "not on their own" copy(sum(logits; dims = 1))
    @test_throws "has no elements until" logits[1, 1]
    p = softmax(logits; dims = 1)
    @test p isa Unevaluated{Float32} && size(p) == (10, 256)
    fused, product, arguments = fuse(p.broadcast)
    x = Apply{typeof(+), Tuple{Product, Argument{1}}}
    powers = Apply{typeof(exp), Tuple{Apply{typeof(IRON.above_softmax_floor), Tuple{Apply{typeof(-), Tuple{x, Columnwise{typeof(max), 10, x}}}}}}}
    scale = Apply{typeof(inv), Tuple{Columnwise{typeof(+), 10, powers}}}
    @test fused === Fused{Apply{typeof(*), Tuple{powers, scale}}, 1}()
    @test product.a === W && product.b === h && only(arguments) === bias
    @test node_type(typeof(fused).parameters[1], Float32, BFloat16) === Vec{16, Float32}
    @test reduces_columns(fused) && !reduces_columns(Fused{x, 1}()) && !reduces_columns(nothing)
    # Computed once for a column, in this order.
    @test column_nodes(typeof(fused).parameters[1]) ==
        [Columnwise{typeof(max), 10, x}, Columnwise{typeof(+), 10, powers}, scale]
    # The same product may occur again in the expression, another may not.
    again = Broadcast.broadcasted(/, MatMul(W, h), sum(MatMul(W, h); dims = 1))
    @test fuse(Broadcast.instantiate(again))[1] ===
        Fused{Apply{typeof(/), Tuple{Product, Columnwise{typeof(+), 10, Product}}}, 0}()
    other = Broadcast.broadcasted(/, MatMul(W, h), sum(MatMul(W, host_array(eltype(h), size(h)...)); dims = 1))
    @test_throws "this expression has two" fuse(Broadcast.instantiate(other))
    @test_throws "that have the size of the product" fuse(Broadcast.broadcasted(identity, sum(MatMul(W, h); dims = 1)))
    @test_throws "takes Float32 values" node_type(Columnwise{typeof(+), 10, Apply{Type{BFloat16}, Tuple{Product}}}, Float32, BFloat16)
    @test_throws "takes Float32 values" node_type(Columnwise{typeof(max), 16, Product}, Int32, Int8)

    # A column of up to 64 rows is reduced by the core that holds it: the product
    # is one tile of one column of the array, in a launch of its own if the tiles
    # of the others would be too small for it.
    out(M) = host_array(Float32, M, 256)
    soft(M) = (
        W = host_array(BFloat16, M, 128); f = fuse(softmax(unevaluated.(MatMul(W, h) .+ host_array(BFloat16, M))).broadcast);
        MatMulOp(f[1], out(M), W, h, f[3])
    )
    layout, _ = launch_layout([soft(10)])
    @test (only(layout.stages).bands, only(layout.stages).cols, only(layout.stages).tilerows) == (1, 1, 16)
    layout, _ = launch_layout([soft(100 - 36)])
    @test (only(layout.stages).bands, only(layout.stages).cols, only(layout.stages).tilerows) == (1, 1, 64)
    hidden = MatMulOp(Fused{Apply{Type{BFloat16}, Tuple{Product}}, 0}(), host_array(BFloat16, 128, 256), host_array(BFloat16, 128, 128), h, NPUArray[])
    layout, _ = launch_layout([hidden, soft(32)])
    @test (layout.stages[2].cols, layout.stages[2].tilerows) == (1, 32)
    @test launch_layout([hidden, soft(40)]) === nothing

    # The design: every core of the first column of the array has the function,
    # and a larger stack for the vectors of a column.
    stage = MatMulStage(; M = 16, bands = 1, cols = 1, tilerows = 16, K = 128, N = 256, fused, out = Float32, a = 1, b = 2, c = 3, arguments = 4)
    mlir = generate_mlir(matmul_program(BFloat16, [stage]; m = 16))
    @test count("aie.core", mlir) == 4
    @test count("stack_size = $(IRON.COLUMN_STACK)", mlir) == 4
    @test !occursin("arith.divf", mlir) && !occursin("math.exp", mlir)
    # 16 for the exponential, 15 for the reciprocal and 8 for the product.
    @test count("vector.fma", mlir) >= 4 * (16 + 15 + 8)
    # The least exponent, as the bits its magnitude is compared by.
    @test occursin("dense<$(reinterpret(Int32, -IRON.SOFTMAX_FLOOR))>", mlir)
    wide = Fused{Columnwise{typeof(+), 40, Product}, 0}()
    @test_throws "of the 32 rows of its tile" matmul_program(
        BFloat16, [MatMulStage(; M = 32, bands = 1, cols = 1, tilerows = 32, K = 128, N = 256, fused = wide, out = Float32, a = 1, b = 2, c = 3)]; m = 32,
    )
    @test_throws "of the 32 rows of its tile" matmul_program(
        BFloat16, [MatMulStage(; M = 64, bands = 2, cols = 1, tilerows = 32, K = 128, N = 256, fused = Fused{Columnwise{typeof(+), 32, Product}, 0}(), out = Float32, a = 1, b = 2, c = 3)]; m = 32,
    )
end

@testset "functions of columns longer than a tile" begin
    using NNlib: softmax
    using IRON: Columnwise, ColumnPass, ColumnStage, MatMul, unevaluated, split_columns,
        element_nodes, column_reductions, stage_code, access_pattern, positions

    # The function as two: of the elements, which the product's cores apply,
    # and of the columns of that.
    h = host_array(BFloat16, 128, 1024)
    function soft(M; N = 1024, O = Float32, expression = x -> softmax(x))
        W = host_array(BFloat16, M, 128)
        b = N == 1024 ? h : host_array(BFloat16, 128, N)
        f = fuse(expression(unevaluated.(MatMul(W, b) .+ host_array(BFloat16, M))).broadcast)
        return MatMulOp(f[1], host_array(O, M, N), W, b, f[3])
    end
    x = Apply{typeof(+), Tuple{Product, Argument{1}}}
    powers(x, M) = Apply{typeof(exp), Tuple{Apply{typeof(IRON.above_softmax_floor), Tuple{Apply{typeof(-), Tuple{x, Columnwise{typeof(max), M, x}}}}}}}
    tree(x, M) = Apply{typeof(*), Tuple{powers(x, M), Apply{typeof(inv), Tuple{Columnwise{typeof(+), M, powers(x, M)}}}}}
    @test soft(1000).fused === Fused{tree(x, 1000), 1}()
    @test element_nodes(tree(x, 1000)) == [x]
    @test split_columns(soft(1000).fused) === (Fused{x, 1}(), Fused{tree(Product, 1000), 0}())
    @test split_columns(Fused{tree(Product, 100), 0}()) === (nothing, Fused{tree(Product, 100), 0}())
    @test column_reductions(tree(Product, 100)) ==
        [Columnwise{typeof(max), 100, Product}, Columnwise{typeof(+), 100, powers(Product, 100)}]
    outside = Fused{Apply{typeof(+), Tuple{tree(Product, 100), Argument{1}}}, 1}()
    @test_throws "takes 2 different functions" split_columns(outside)
    # Numbers after the first reduction would be arguments of the pass.
    scaled = Fused{Apply{typeof(*), Tuple{tree(x, 1000), Scalar{2, BFloat16}}}, 2}()
    @test_throws "numbers after its first reduction" split_columns(scaled)

    # The product is stored in whole blocks of 32 rows and kept in the launch;
    # the pass takes the tallest blocks that a tile of B holds whole columns of.
    geometry(M; kwargs...) = (
        (layout, padded) = launch_layout([soft(M; kwargs...)]); s = only(layout.stages);
        (s.tilerows, s.cols, s.columns.rows, s.columns.block, s.columns.columns, s.columns.cols, only(padded).intermediate)
    )
    @test geometry(65) == (32, 3, 65, 32, 64, 2, (96, 1024))
    @test geometry(100) == (32, 4, 100, 128, 16, 4, (128, 1024))
    @test geometry(1000) == (32, 8, 1000, 1024, 2, 8, (1024, 1024))
    @test geometry(4096) == (32, 8, 4096, 512, 4, 8, (4096, 1024))
    @test geometry(3000) == (32, 8, 3000, 512, 4, 8, (3072, 1024))
    @test geometry(2048) == (32, 8, 2048, 2048, 1, 8, (2048, 1024))
    @test geometry(1000; N = 100) == (32, 8, 1000, 32, 25, 1, (1024, 100))
    layout, padded = launch_layout([soft(1000)])
    @test layout.m == 64 && only(layout.stages).out === Float32
    @test only(layout.stages).fused === Fused{x, 1}()
    @test only(layout.stages).columns.fused === Fused{tree(Product, 1000), 0}()
    @test only(padded).c == (1024, 1024) && launch_layout([soft(4096)])[2][1].c === nothing
    # Next to other layers, in their launch.
    hidden = MatMulOp(Fused{Apply{Type{BFloat16}, Tuple{Product}}, 0}(), host_array(BFloat16, 128, 1024), host_array(BFloat16, 128, 128), h, NPUArray[])
    layout, _ = launch_layout([hidden, soft(1000)])
    @test layout.stages[1].columns === nothing && layout.stages[2].columns.block == 1024
    @test_throws "stored as Float32; this one is a product of BFloat16 stored as BFloat16" launch_layout(
        [soft(100; O = BFloat16, expression = x -> IRON.Unevaluated(Broadcast.broadcasted(BFloat16, softmax(x))))]
    )
    @test_throws "takes 2 different functions" launch_layout([soft(100; expression = x -> IRON.Unevaluated(Broadcast.broadcasted(+, softmax(x), host_array(BFloat16, 100))))])

    # What a core does: with its columns whole, every reduction and the result
    # from one block; otherwise a block per step, and the padding passed over.
    calls(ex, f) = ex isa Expr ? (ex.head === :call && ex.args[1] === f) + sum(a -> calls(a, f), ex.args; init = 0) : 0
    F = typeof(Fused{tree(Product, 100), 0}())
    whole = stage_code(ColumnStage{2, 4, 4, 1, 128, 16, 100, F}, false)
    @test (calls(whole, :take_block!), calls(whole, :reduce_block!), calls(whole, :store_block!)) == (1, 2, 1)
    @test occursin("Val(100)", string(whole))
    # The exponentials are computed once where the core holds the columns: kept
    # by the reduction that sums them, and scaled for the result.
    @test IRON.keeps_operand(tree(Product, 100)) && count("Val(true)", string(whole)) == 2
    @test !IRON.keeps_operand(Apply{typeof(-), Tuple{Product, Columnwise{typeof(max), 100, Product}}})
    @test !IRON.keeps_operand(Apply{typeof(+), Tuple{Product, tree(Product, 100)}})
    parts = stage_code(ColumnStage{2, 4, 4, 5, 32, 64, 100, F}, false)
    @test (calls(parts, :take_block!), calls(parts, :reduce_block!), calls(parts, :store_block!)) == (5, 4, 1)
    @test occursin("Val(4)", string(parts)) && occursin("1:3", string(parts)) && occursin("1:4", string(parts))
    @test !occursin("Val(true)", string(parts))
    idle = stage_code(ColumnStage{0, 4, 4, 5, 32, 64, 100, F}, false)
    @test calls(idle, :acquire!) == 1 && occursin("1:$(4 * 5 * 4 * 3)", string(idle))
    @test_throws "needs the cores' buffer" stage_code(ColumnStage{2, 4, 4, 1, 128, 16, 100, F}, true)

    # The design. Each core takes its block from the objects that go to its row
    # of the array and returns it where it came from: followed here through the
    # transfers of the host, for whole columns and for blocks.
    function check_pass(; M, Mc, N, n, cols, block, bands = Mc ÷ (32 * cols), used = cols)
        q = 32 * n ÷ block
        pass = ColumnPass(; fused = Fused{tree(Product, M), 0}(), rows = M, block, columns = q, cols, out = 4)
        stage = MatMulStage(; M = 2 * Mc, bands, cols = used, tilerows = 32, K = 64, N, out = Float32, a = 1, b = 2, c = 3, columns = pass)
        program = matmul_program(BFloat16, [stage]; m = 64, k = 64, n, rows = 4)
        tile = 32 * n
        stream(name, arg) = [
            collect(Iterators.partition(positions(access_pattern(pattern, (Mc, N))), tile)) for t in program.runtime.sequence
                if t isa IRON.Transfer && t.endpoint.fifo.name == name for (buffer, pattern) in t.parts if buffer == arg
        ]
        sent = [reduce(vcat, stream("b_in$r", 3)) for r in 1:4]
        received = [reduce(vcat, stream("c_out$c", 4)) for c in 1:cols]
        blocks, rounds = Mc ÷ block, N ÷ (q * 4 * cols)
        steps = blocks == 1 ? 1 : 3
        @test all(s -> length(s) == rounds * steps * blocks * cols, sent)
        @test all(s -> length(s) == rounds * blocks * 4, received)
        @test sort!(reduce(vcat, reduce(vcat, received))) == 0:(Mc * N - 1)
        ok = true
        for round in 1:rounds, r in 1:4, c in 1:cols, b in 1:blocks
            out = received[c][((round - 1) * blocks + b - 1) * 4 + r]
            for step in 1:steps
                ok &= sent[r][(((round - 1) * steps + step - 1) * blocks + b - 1) * cols + c] == out
            end
            # Whole columns, or their rows from one block to the next.
            ok &= out == [(j - 1) * Mc + (b - 1) * block + i - 1 for j in (out[1] ÷ Mc) .+ (1:q) for i in 1:block]
        end
        @test ok
        return program
    end
    program = check_pass(; M = 100, Mc = 128, N = 64, n = 16, cols = 1, block = 128)
    mlir = generate_mlir(program)
    @test count("aie.core", mlir) == 4 && count("stack_size = $(IRON.COLUMN_STACK)", mlir) == 4
    @test !occursin("math.exp", mlir) && count("vector.fma", mlir) >= 4 * 2 * (16 + 8)
    check_pass(; M = 1000, Mc = 1024, N = 1024, n = 64, cols = 8, block = 1024)
    check_pass(; M = 65, Mc = 96, N = 1024, n = 64, cols = 2, block = 32, bands = 1, used = 3)
    program = check_pass(; M = 4096, Mc = 4096, N = 1024, n = 64, cols = 8, block = 512)
    @test length(generate_mlir(program)) > 0
    check_pass(; M = 3000, Mc = 3072, N = 1024, n = 64, cols = 8, block = 512)
    check_pass(; M = 2048, Mc = 2048, N = 1024, n = 64, cols = 8, block = 2048)
    check_pass(; M = 1000, Mc = 1024, N = 100, n = 25, cols = 1, block = 32)

    stage(; kwargs...) = MatMulStage(; M = 256, bands = 4, cols = 1, tilerows = 32, K = 64, N = 64, out = Float32, a = 1, b = 2, c = 3, kwargs...)
    pass(; kwargs...) = ColumnPass(; fused = Fused{tree(Product, 100), 0}(), rows = 100, block = 128, columns = 4, cols = 1, out = 4, kwargs...)
    @test_throws "at most 1023 rows; got 1024 of 2048" matmul_program(
        BFloat16, [MatMulStage(; M = 4096, bands = 8, cols = 8, tilerows = 32, K = 64, N = 1024, out = Float32, a = 1, b = 2, c = 3, columns = pass(; block = 1024, columns = 2, cols = 8))],
    )
    @test_throws "blocks of 256 x 4" matmul_program(BFloat16, [stage(; columns = pass(; block = 256))]; n = 16)
    @test_throws "uses columns of the array that its product does" matmul_program(BFloat16, [stage(; columns = pass(; cols = 2))]; n = 16)
    @test_throws "has the 200 rows" matmul_program(BFloat16, [stage(; columns = pass(; rows = 200))]; n = 16)
    @test_throws "takes no arguments and has one or two reductions" matmul_program(
        BFloat16, [stage(; columns = pass(; fused = Fused{Apply{typeof(+), Tuple{Product, Argument{1}}}, 1}()))]; n = 16,
    )
end

@testset "@fuse outside functions" begin
    # At top level, as in the REPL: globals, and what is assigned afterwards.
    m = Module()
    Core.eval(
        m, quote
            using IRON
            relu(x) = max(x, zero(x))
            a, b, e = rand(Float32, 4, 3), rand(Float32, 3, 5), rand(Float32, 4)
            c = zeros(Float32, 4, 5)
            n = 1
        end
    )
    a, b, e = m.a, m.b, m.e
    top(code) = include_string(m, code)
    @test top("@fuse relu.(a * b .+ e)") == relu.(a * b .+ e)
    @test top("@fuse d = relu.(a * b .+ e)") == relu.(a * b .+ e)
    @test m.d == relu.(a * b .+ e)
    @test top("@fuse c .= relu.(a * b .- e)") === m.c
    @test m.c == relu.(a * b .- e)
    @test top("@fuse p, q = a * b .+ 1, 2") == (a * b .+ 1, 2)
    @test m.p == a * b .+ 1 && m.q == 2
    @test top("@fuse n += size(a * b .+ e, 1)") == 5 && m.n == 5
    # A block assigns what its statements assign, and has the globals' values.
    value = top(
        """
        @fuse begin
            h = relu.(a * b)
            g, k = h .+ 1, n
            n += 1
            c .= h .- e
            h .* 2
        end
        """
    )
    @test value == relu.(a * b) .* 2
    @test m.h == relu.(a * b) && m.g == m.h .+ 1 && m.k == 5 && m.n == 6
    @test m.c == m.h .- e
    @test top("@fuse y = begin\n t = a * b\n relu.(t .- e)\n end") == relu.(a * b .- e)
    @test m.t == a * b && m.y == relu.(a * b .- e)
    # A variable of a loop in the expression stays the loop's.
    @test top("@fuse sum([sum(relu.(a * b .+ i)) for i in 1:2])") ≈ sum(relu.(a * b .+ 1)) + sum(relu.(a * b .+ 2))
    @test !isdefined(m, :i)

    # In a function the same holds for its local variables.
    function locals(a, b, e)
        n = 1
        @fuse begin
            h = relu.(a * b)
            n += 1
        end
        @fuse out = h .+ e
        @fuse out .= out .* n
        return out
    end
    @test locals(a, b, e) == (relu.(a * b) .+ e) .* 2

    # What a function of its own cannot do is an error when the macro is expanded.
    expand(ex) = macroexpand(m, ex)
    @test_throws "nested in the fused expression" expand(
        :(
            @fuse if n > 0
                h = relu.(a * b)
            end
        )
    )
    @test_throws "nested in the fused expression" expand(:(@fuse relu.((t = a * b) .+ e)))
    @test_throws "nested in the fused expression" expand(
        :(
            @fuse begin
                h = (t = a * b) .+ e
            end
        )
    )
    @test_throws "would not return" expand(
        :(
            @fuse begin
                h = relu.(a * b)
                return h
            end
        )
    )
    @test_throws "would not return" expand(:(@fuse n > 0 && return a * b))
    # Keyword arguments, comparisons and definitions are not assignments.
    @test expand(:(@fuse sum(a * b .+ e; dims = 1))) isa Expr
    @test expand(:(@fuse (a * b .+ e) == c)) isa Expr
    @test expand(:(@fuse f(x) = (h = relu.(a * x); return h))) isa Expr
end

# Defined at top level, to be defined again in the test.
activation_helper(x) = max(x, zero(x))
activation(x) = activation_helper(x) + x

overlaid_helper(x) = x
overlaid_activation(x) = overlaid_helper(x) - x

@testset "plans, tasks and redefinitions" begin
    a, b, c = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64)
    fused = Fused{Apply{Type{BFloat16}, Tuple{Apply{typeof(activation), Tuple{Product}}}}, 0}()
    ops = [MatMulOp(fused, c, a, b, NPUArray[])]
    key() = Base.invokelatest(IRON.launch_key, ops)
    first_key = key()
    @test key() == first_key
    # A definition that the function does not use leaves the launch what it was.
    @eval unrelated_definition(x) = x + 1
    @test key() == first_key
    # Defining something the function calls again, or the function, makes it
    # another launch, so that its plan is compiled from the new code.
    @eval activation_helper(x) = min(x, zero(x))
    second_key = key()
    @test second_key != first_key
    @eval activation(x) = activation_helper(x) - x
    @test key() != second_key
    @test IRON.fused_world(nothing, BFloat16) == 0
    # So does defining again a method of the cores' own that the function calls.
    @eval Base.Experimental.@overlay IRON.IRONMethodTable overlaid_helper(x::Vec{16, Float32}) = x
    overlaid = [MatMulOp(Fused{Apply{typeof(overlaid_activation), Tuple{Product}}, 0}(), host_array(Float32, 64, 64), a, b, NPUArray[])]
    overlaid_key = Base.invokelatest(IRON.launch_key, overlaid)
    @test Base.invokelatest(IRON.launch_key, overlaid) == overlaid_key
    @eval Base.Experimental.@overlay IRON.IRONMethodTable overlaid_helper(x::Vec{16, Float32}) = x + x
    @test Base.invokelatest(IRON.launch_key, overlaid) != overlaid_key
    # A launch that differs in a number the cores take at run time is the same.
    p = MatMul(a, b)
    function scaled(x)
        f, _, args = Base.invokelatest(fuse, Broadcast.broadcasted(*, p, x))
        return Base.invokelatest(IRON.launch_key, [MatMulOp(f, host_array(Float32, 64, 64), a, b, args)])
    end
    @test scaled(BFloat16(0.5)) == scaled(BFloat16(3))
    @test scaled(0.5f0) != scaled(3.0f0)
    # Forgetting the plans forgets what was looked up for them.
    @test !isempty(IRON.FUSED_WORLDS)
    IRON.empty_plans!()
    @test isempty(IRON.FUSED_WORLDS) && isempty(IRON.MATMUL_PLANS)

    # A product that reads what one before it stores, through another array of
    # its buffer, runs in a launch after it: a launch knows of its arrays, not of
    # their buffers.
    w, x, s, h = (host_array(BFloat16, 64, 64) for _ in 1:4)
    z = host_array(Float32, 64, 64)
    stores = MatMulOp(nothing, h, w, x, NPUArray[])
    @test IRON.shares_launch([stores], MatMulOp(nothing, z, s, h, NPUArray[]))
    @test !IRON.shares_launch([stores], MatMulOp(nothing, z, s, reshape(reshape(h, 64 * 64), 64, 64), NPUArray[]))
    @test IRON.shares_launch([stores], MatMulOp(nothing, z, s, reshape(reshape(x, 64 * 64), 64, 64), NPUArray[]))
    # So does one that stores into what one before it reads, in either operand or an
    # argument, and through the same array or another of the buffer: a launch reads
    # its operands as it stores.
    v = host_array(BFloat16, 64)
    fused, _, arguments = fuse(Broadcast.instantiate(Broadcast.broadcasted(+, lazy_product(w, x), v)))
    reads = MatMulOp(fused, z, w, x, arguments)
    for y in (w, x), c in (y, reshape(reshape(y, 64 * 64), 64, 64))
        @test !IRON.shares_launch([reads], MatMulOp(nothing, c, s, h, NPUArray[]))
    end
    @test IRON.clashes([reads], MatMulOp(nothing, reshape(v, 64, 1), s, host_array(BFloat16, 64, 1), NPUArray[]))
    # Nor do two that store into one buffer through two arrays, since a launch stores
    # its results one after another, some from copies it pads.
    ops = collected_ops() do
        a, b, h = host_array(BFloat16, 32, 64), host_array(BFloat16, 64, 64), host_array(BFloat16, 32, 64)
        c = host_array(Float32, 32, 64)
        @fuse begin
            h .= BFloat16.(a * b)
            mul!(c, host_array(BFloat16, 32, 64), host_array(BFloat16, 64, 64))
            reshape(c, 32, 64) .= NNlib.softmax(host_array(BFloat16, 32, 64) * host_array(BFloat16, 64, 64); dims = 1)
        end
    end
    @test length(ops) == 3 && IRON.shares_launch(ops[1:1], ops[2]) && !IRON.shares_launch(ops[1:2], ops[3])

    # A plan is built in a directory of its own, which is removed.
    mktempdir() do dir
        withenv("TMPDIR" => dir) do
            product = MatMulOp(nothing, (host_array(BFloat16, 64, 64) for _ in 1:3)..., NPUArray[])
            redirect_stdio(() -> IRON.matmul_plan([product]); stdout = devnull, stderr = devnull)
        end
        @test isempty(readdir(dir))
    end

    # The products an expression collects are its task's own.
    seen = Threads.Atomic{Int}(0)
    @sync for _ in 1:16
        Threads.@spawn for _ in 1:50
            IRON.fusing() do
                queue = IRON.pending()
                isempty(queue) || error("another task's products")
                yield()
                IRON.pending() === queue || error("another task's queue")
                Threads.atomic_add!(seen, 1)
            end
        end
    end
    @test seen[] == 800
    @test IRON.pending() === nothing
    # One launch at a time, and a plan's buffers for one call at a time.
    @test IRON.DEVICE_LOCK isa ReentrantLock
    @test fieldtype(IRON.MatMulPlan, :lock) === ReentrantLock
end

@testset "fused products of Int8" begin
    srs = shift_round_saturate
    # Halves round upwards, and the result is limited to the type's range.
    @test srs.(Int8, Int32[0, 63, 64, 65, -63, -64, -65, 191, 192, -192, -193], 7) ==
        Int8[0, 0, 1, 1, 0, 0, -1, 1, 2, -1, -2]
    @test srs.(Int8, Int32[16256, 16320, 40000, -16448, -40000, typemax(Int32), typemin(Int32)], 7) ==
        Int8[127, 127, 127, -128, -128, 127, -128]
    @test srs(Int8, Int32(300), 0) === Int8(127) && srs(Int16, Int32(300), 0) === Int16(300)
    @test srs(Int8, typemax(Int32), 31) === Int8(1)
    @test_throws DomainError srs(Int8, Int32(1), 32)

    # The broadcast expression of a quantized layer as a fused function: the bias
    # is an `Int32` vector, and the narrowing is the outermost node.
    W, x = host_array(Int8, 64, 128), host_array(Int8, 128, 256)
    bias = host_array(Int32, 64)
    bc = Broadcast.broadcasted(srs, Int8, Broadcast.broadcasted(relu, Broadcast.broadcasted(+, MatMul(W, x), bias)), 7)
    fused, product, arguments = fuse(bc)
    inner = Apply{typeof(relu), Tuple{Apply{typeof(+), Tuple{Product, Argument{1}}}}}
    @test fused === Fused{Apply{typeof(srs), Tuple{Literal{Int8}, inner, Literal{7}}}, 1}()
    @test only(arguments) === bias && eltype(product) === Int32
    # An `Int32` is taken at run time, and the shift, as any type, compiled in.
    let (f, _, args) = fuse(Broadcast.broadcasted(srs, Int8, Broadcast.broadcasted(+, MatMul(W, x), Int32(-3)), Int32(7)))
        @test f === Fused{Apply{typeof(srs), Tuple{Literal{Int8}, Apply{typeof(+), Tuple{Product, Scalar{1, Int32}}}, Literal{Int32(7)}}}, 1}()
        @test args == [Int32(-3)]
    end
    @test Broadcast.combine_eltypes(bc.f, bc.args) === Int8
    @test narrowing(typeof(fused).parameters[1], Int8) == (inner, 7)
    @test node_type(inner, Int32, Int8) === Vec{16, Int32}
    @test_throws "outermost function" narrowing(inner, Int8)
    @test_throws "elements of Int32" fuse(Broadcast.broadcasted(+, MatMul(W, x), host_array(Int8, 64)))
    @test_throws "outermost function" IRON.fused_matmul!(host_array(Int8, 64, 256), nothing, MatMul(W, x), ())
    @test_throws "computes Int32 values" IRON.fused_matmul!(
        host_array(Int32, 64, 256), Fused{Apply{Type{Float32}, Tuple{Product}}, 0}(), MatMul(W, x), (),
    )

    # The bytes of the arguments as a core finds them: a strip's 8 values twice,
    # down the 8 rows of the strip and along 8 columns.
    values = Int32[i * 1000003 - 7 for i in 1:16]
    bytes = pack_arguments!(zeros(Int8, 16, 8), values)
    for strip in 1:2
        lanes = reinterpret(Int32, vec(bytes[(8 * (strip - 1) + 1):(8 * strip), :]))
        @test lanes == repeat(values[(8 * (strip - 1) + 1):(8 * strip)], 2)
    end
    @test_throws DimensionMismatch pack_arguments!(zeros(Int8, 12, 8), zeros(Int32, 12))

    # A plain product keeps the design with taller tiles; anything fused, or
    # several products, are stages of one design with one `k` and one result type.
    op(c, a, b, f = nothing, args = NPUArray[]) = MatMulOp(f, c, a, b, args)
    quantized(O, M, K, N) = op(host_array(O, M, N), host_array(Int8, M, K), host_array(Int8, K, N), O === Int8 ? fused : nothing)
    @test !is_staged([quantized(Int32, 512, 512, 1024)])
    @test is_staged([quantized(Int8, 512, 512, 1024)])
    @test inner_layouts(Int8, [784, 512, 512]) == [(k = 16, K = 784), (k = 16, K = 512), (k = 16, K = 512)]
    @test inner_layouts(Int8, [100]) == [(k = 56, K = 112)]
    x0 = host_array(Int8, 784, 1024)
    h1, h2, y = host_array(Int8, 512, 1024), host_array(Int8, 512, 1024), host_array(Int8, 10, 1024)
    network = [
        op(h1, host_array(Int8, 512, 784), x0, fused, NPUArray[host_array(Int32, 512)]),
        op(h2, host_array(Int8, 512, 512), h1, fused, NPUArray[host_array(Int32, 512)]),
        op(y, host_array(Int8, 10, 512), h2, fused, NPUArray[host_array(Int32, 10)]),
    ]
    layout, padded = launch_layout(network)
    @test (layout.m, layout.k, layout.n, layout.rows) == (64, 16, 64, 4)
    # Only the last layer's 10 rows are copied.
    @test [(p.a, p.b, p.c) for p in padded] == [(nothing, nothing, nothing), (nothing, nothing, nothing), ((64, 512), nothing, (64, 1024))]
    # An `Int32` result does not share the result FIFOs with `Int8` ones.
    @test launch_layout([network[1], quantized(Int32, 512, 512, 1024)]) === nothing

    # The design: strips of 8 rows in the cores, the function 16 lanes at a time,
    # the narrowing 64 at a time with the vector unit set to saturate.
    stages = [
        MatMulStage(; M = 128, bands = 1, cols = 2, tilerows = 64, K = 32, N = 64, fused, out = Int8, a = 1, b = 2, c = 3, arguments = 4),
    ]
    program = matmul_program(Int8, stages; m = 64, k = 16, n = 32, rows = 2)
    mlir = generate_mlir(program)
    @test program.argtypes == [
        Tile{Int8, Tuple{128, 32}}, Tile{Int8, Tuple{32, 64}}, Tile{Int8, Tuple{128, 64}}, Tile{Int8, Tuple{128, 16}},
    ]
    @test count("aie.core", mlir) == 4
    @test count(r"aie\.buffer.*scratch\d_1.*memref<8x32x8xi32>", mlir) == 4
    @test count(r"aie\.buffer.*scratch\d_2.*memref<8x1x64xi8>", mlir) == 4
    # The narrowing is marked as one that has to saturate, which is what makes
    # `aiecc` set the core up for it.
    @test count(r"\"aievec\.srs\"\(%\w+, %\w+\) \{saturate\} : \(vector<64xi32>, i32\) -> vector<64xi8>", mlir) == 4
    @test occursin(r"vector\.bitcast .*vector<64xi8>.* to vector<16xi32>", mlir)
    @test occursin(r"arith\.maxsi .*vector<16xi32>", mlir)
    @test !occursin("set.ctrl.reg", mlir)
    @test !occursin("iron.external_call", mlir)
    # A design that stores `Int32` does not narrow.
    plain = generate_mlir(matmul_program(Int8, [MatMulStage(; M = 128, bands = 1, cols = 2, tilerows = 64, K = 32, N = 64, out = Int32, a = 1, b = 2, c = 3)]; m = 64, k = 16, n = 32, rows = 2))
    @test !occursin("aievec.srs", plain)

    stage(; kwargs...) = MatMulStage(; M = 128, bands = 1, cols = 2, tilerows = 64, K = 32, N = 64, out = Int32, a = 1, b = 2, c = 3, kwargs...)
    @test_throws "whole tiles" matmul_program(Int8, [stage(; K = 40)]; k = 16, n = 32, rows = 2)
    @test_throws "whole tiles" matmul_program(Int8, [stage(; M = 100)]; k = 16, n = 32, rows = 2)
    @test_throws "one element type" matmul_program(Int8, [stage(), stage(; out = Int8, c = 4)]; k = 16, n = 32, rows = 2)
    @test_throws "whole blocks" matmul_program(Int8, [stage()]; k = 16, n = 16, rows = 4)
    @test_throws "at most 2 vector arguments" matmul_program(
        Int8, [stage(; fused = Fused{Apply{typeof(+), Tuple{Product, Argument{3}}}, 3}(), arguments = 4)]; k = 16, n = 32, rows = 2,
    )
end

@testset "low-precision operands" begin
    F4, F6, E4 = Microfloats.Float4_E2M1FN, Microfloats.Float6_E2M3FN, Microfloats.Float8_E4M3FN
    kinds = (Packed{F4}, Packed{F6}, MX{E4}, MX{F6}, MX{F4}, MX{Int8})
    # A matrix in chunks without a device buffer behind it.
    function quantized(::Type{T}, M, K) where {T}
        rows, columns = stored_size(T, (M, K))
        data = host_array(T, rows ÷ 64 * chunk_rows(T, 64), columns ÷ chunk_columns(T, 64))
        return QuantizedMatrix{T}(data, (M, K))
    end

    @testset "stack of a core that decodes" begin
        # What the tiles leave of a core's memory, in whole vectors.
        stage = MatMulStage(; M = 64, bands = 1, cols = 1, tilerows = 64, K = 64, N = 256, out = Float32, a = 1, b = 2, c = 3)
        stacks(program) = unique(w.stack_size for w in program.runtime.workers)
        @test stacks(matmul_program(BFloat16, [stage])) == [IRON.FUSED_STACK]
        for T in (E4, kinds...)
            used = core_bytes(T, BFloat16, Float32, 64, 64, 64, 0)
            @test stacks(matmul_program(BFloat16, [stage]; a = T)) ==
                [IRON.FUSED_STACK + (IRON.CORE_MEMORY - used) ÷ 64 * 64]
        end
        @test core_bytes(MX{E4}, BFloat16, Float32, 64, 64, 64, 1, IRON.COLUMN_STACK) ==
            core_bytes(MX{E4}, BFloat16, Float32, 64, 64, 64, 1) + 2048

        # A product not yet computed has the size of its result, whatever its
        # operands are stored as.
        w, x = quantized(MX{F4}, 10, 512), host_array(BFloat16, 512, 96)
        @test size(MatMul(w, x)) == (10, 96) && eltype(MatMul(w, x)) === Float32

        # The reason `aiecc` gives for a stack that is too small.
        mktempdir() do dir
            log = joinpath(dir, "aiecc.log")
            @test IRON.stack_shortfall(log) === nothing
            write(log, "a line\naie.mlir:59:11: error: stack_size = 7808 is insufficient: this core needs 8384 bytes; increase\n")
            @test IRON.stack_shortfall(log) == IRON.StackShortfall(8384, 7808)
            write(log, "nothing of the kind\n")
            @test IRON.stack_shortfall(log) === nothing
        end
    end

    @testset "small products of every element type compile" begin
        # `aiecc` rejects a core that needs more stack than it has. What a core needs
        # depends on the sizes of its tiles, and tiles of 32 columns of B, which only few
        # columns of a product give, take the most for `Int8`.
        stack(program) = only(unique(w.stack_size for w in program.runtime.workers))
        @test stack(matmul_program(Int8, 16, 64, 32; m = 16, n = 32, rows = 1, cols = 1)) == IRON.FUSED_STACK
        @test stack(matmul_program(Int8, 16, 64, 64; m = 16, rows = 1, cols = 1)) == 1024
        # Not more than the tiles leave.
        @test stack(matmul_program(Int8, 128, 144, 32; k = 144, n = 32, rows = 1, cols = 1)) == IRON.CORE_MEMORY - 2 * (128 + 32) * 144 - 4 * 128 * 32
        plan(A, N) = redirect_stdio(; stdout = devnull, stderr = devnull) do
            T, S = A isa NPUArray ? (eltype(A), IRON.acctype(eltype(A))) : (BFloat16, Float32)
            M, K = size(A)
            IRON.matmul_plan([MatMulOp(nothing, host_array(S, M, N), A, host_array(T, K, N), NPUArray[])])
        end
        for (M, K, N) in ((64, 64, 32), (128, 64, 64), (16, 40, 32), (64, 64, 256))
            layout = plan(host_array(Int8, M, K), N).layout
            @test (layout.k, layout.n) == (K, N == 256 ? 64 : 32)
        end
        for A in (host_array(BFloat16, 64, 64), host_array(BFloat16, 16, 64), host_array(E4, 64, 64), (quantized(T, 64, 64) for T in kinds)...)
            @test plan(A, 32).layout.k == 64
        end
    end

    @testset "functions of columns and Float32 lanes" begin
        lazy(f, args...) = Broadcast.instantiate(Broadcast.broadcasted(f, args...))
        stacks(program) = unique(w.stack_size for w in program.runtime.workers)
        x, bias = host_array(BFloat16, 512, 256), host_array(BFloat16, 10)
        # The design of one fused product, as a plan makes it.
        function design(bc, W, O)
            fused, product, arguments = fuse(bc)
            @test product.a === W && product.b === x
            op = MatMulOp(fused, host_array(O, 10, 256), W, x, arguments)
            layout, _ = launch_layout([op])
            s = only(layout.stages)
            stage = MatMulStage(;
                s.M, s.bands, s.cols, s.tilerows, s.K, s.N, s.fused, s.out, s.a, s.b, s.c,
                arguments = isempty(arguments) ? 0 : 4,
            )
            program = matmul_program(
                BFloat16, [stage]; layout.m, layout.k, layout.n, layout.rows, a = layout.a, b = layout.b,
            )
            return fused, layout, program
        end
        for W in (host_array(E4, 10, 512), quantized(Packed{F4}, 10, 512), quantized(MX{F6}, 10, 512))
            TA = eltype(W)
            p = MatMul(W, x)
            # The softmax of the last layer of a network, computed by the cores
            # that decode its weights.
            fused, layout, program = design(NNlib.softmax(IRON.unevaluated.(p .+ bias); dims = 1).broadcast, W, Float32)
            @test IRON.reduces_columns(fused) && layout.a === TA && only(layout.stages).tilerows == 16
            used = core_bytes(TA, BFloat16, Float32, layout.m, layout.k, layout.n, 1, IRON.COLUMN_STACK)
            @test used <= IRON.CORE_MEMORY
            @test stacks(program) == [IRON.COLUMN_STACK + (IRON.CORE_MEMORY - used) ÷ 64 * 64]
            mlir = generate_mlir(program)
            @test count("aie.core", mlir) == 4 && count("stack_size = $(only(stacks(program)))", mlir) == 4
            # A sum of columns broadcast with the product again, and functions of
            # `Float32` lanes, stored as they are or narrowed.
            powers = IRON.unevaluated.(exp.(p))
            fused, _, program = design(lazy(/, powers, sum(powers; dims = 1)), W, Float32)
            @test IRON.reduces_columns(fused) && count("aie.core", generate_mlir(program)) == 4
            fused, _, program = design(lazy(/, p, lazy(exp, p)), W, Float32)
            @test !IRON.reduces_columns(fused) && occursin("aie.core", generate_mlir(program))
            fused, _, program = design(lazy(BFloat16, lazy(*, lazy(inv, lazy(exp, p)), 0.25f0)), W, BFloat16)
            @test occursin("aie.core", generate_mlir(program))
            # The product has the size of its result.
            @test size(p) == (10, 256)
        end
        # Columns of more rows than a tile go through a pass of their own after
        # the product, which a microfloat per byte in A leaves as it is.
        tall(W) = fuse(NNlib.softmax(IRON.unevaluated.(MatMul(W, x) .+ host_array(BFloat16, 100)); dims = 1).broadcast)
        fused, _, arguments = tall(host_array(E4, 100, 512))
        layout, padded = launch_layout([MatMulOp(fused, host_array(Float32, 100, 256), host_array(E4, 100, 512), x, arguments)])
        @test layout.a === E4 && only(layout.stages).columns isa IRON.ColumnPass
        @test only(padded).intermediate !== nothing
        for (W, B) in ((quantized(MX{F6}, 100, 512), x), (host_array(BFloat16, 100, 512), host_array(E4, 512, 256)))
            fused, product, arguments = fuse(NNlib.softmax(IRON.unevaluated.(MatMul(W, B) .+ host_array(BFloat16, 100)); dims = 1).broadcast)
            @test_throws "its pass uses B's FIFO" launch_layout([MatMulOp(fused, host_array(Float32, 100, 256), W, B, arguments)])
        end
    end

    @testset "chunks" begin
        # A chunk is the fewest columns of a band of 64 rows that are whole groups.
        @test [chunk_columns(T, 64) for T in kinds] == [1, 2, 16, 16, 16, 16]
        @test [chunk_rows(T, 64) for T in kinds] == [32, 96, 1056, 800, 544, 1056]
        @test chunk_columns(BFloat16, 64) == 1 && chunk_rows(E4, 48) == 48
        @test chunk_columns(Packed{F4}, 32) == 2 && chunk_rows(Packed{F4}, 32) == 32

        X = reshape(1:(128 * 6), 128, 6)
        C = chunked(X, 64, 2)
        @test size(C) == (256, 3)
        # Chunk 2 of band 1 is columns 3 and 4 of rows 1 to 64, end to end.
        @test C[1:128, 2] == vec(X[1:64, 3:4]) && C[129:256, 3] == vec(X[65:128, 5:6])
        @test unchunked(C, 64, 2) == X
        @test_throws "whole chunks" chunked(X, 64, 4)

        # Padded to whole bands and to at least a tile of columns, in whole chunks
        # and multiples of 4.
        @test stored_size(Packed{F4}, (100, 70)) == (128, 72)
        @test stored_size(Packed{F6}, (10, 513)) == (64, 516)
        @test stored_size(MX{Int8}, (512, 784)) == (512, 784)
        @test stored_size(MX{E4}, (65, 20)) == (128, 64)

        rng = Xoshiro(7)
        W = randn(rng, Float32, 100, 70)
        for F in (F4, F6)
            stored = chunk_storage(Packed{F}, W)
            @test stored isa PackedArray{F, 2}
            @test size(parent(stored)) == (2 * chunk_rows(Packed{F}, 64), 72 ÷ chunk_columns(Packed{F}, 64))
            @test chunk_values(parent(stored), (100, 70)) == F.(W)
            # The padding is zeros.
            @test all(iszero, chunk_values(parent(stored), (128, 72))[101:128, :])
        end
        for F in (E4, F6, F4, Int8)
            stored = chunk_storage(MX{F}, W)
            @test size(parent(stored)) == (2 * chunk_rows(MX{F}, 64), 5)
            values = chunk_values(parent(stored), (100, 70))
            # The blocks are 32 rows of a band, down a column: the conversion is
            # that of each such block on its own.
            block = zeros(Float32, 1024)
            block[1:32] .= W[33:64, 3]
            @test values[33:64, 3] == MXArray{F}(block)[1:32]
            @test maximum(abs, values .- W) <= (F === F4 ? 0.5 : 0.13) * maximum(abs, W)
        end
        # An `MXArray` keeps its blocks and their scales.
        mx = MXArray{E4}(randn(rng, Float32, 1024, 64))
        @test chunk_values(parent(chunk_storage(MX{E4}, mx)), (1024, 64)) == mx

        q = quantized(MX{F4}, 100, 70)
        @test size(q) == (100, 70) && size(q, 2) == 70 && eltype(q) === MX{F4}
        @test size(q.data) == (2 * 544, 5)
        @test sprint(show, q) == "100×70 QuantizedMatrix{MX{$F4}}"
        @test_throws "is stored as" QuantizedMatrix{Packed{F4}}(host_array(Packed{F4}, 64, 70), (100, 70))
    end

    @testset "products" begin
        x, b = host_array(BFloat16, 70, 30), host_array(BFloat16, 100)
        @test operand_family(E4) === BFloat16 && operand_family(MX{Int8}) === BFloat16
        @test operand_family(Int8) === Int8 && acctype(Packed{F4}) === Float32
        @test_throws "Float32 is not one of them" operand_family(Float32)
        for W in (quantized(Packed{F4}, 100, 70), quantized(MX{Int8}, 100, 70), host_array(E4, 100, 70))
            p = lazy_product(W, x)
            @test p isa MatMul{Float32} && size(p) == (100, 30)
            @test lazy_product(host_array(BFloat16, 30, 100), W) isa MatMul{Float32}
            @test_throws DimensionMismatch lazy_product(W, host_array(BFloat16, 71, 30))
            @test_throws "Int8 matrices with each other" lazy_product(W, host_array(Int8, 70, 30))
        end
        @test_throws "as a `QuantizedMatrix`" lazy_product(host_array(Packed{F4}, 64, 70), x)
        @test occursin("Packed", sprint(show, MIME"text/plain"(), lazy_product(quantized(Packed{F4}, 100, 70), x)))
    end

    @testset "layout" begin
        # A microfloat that fills a byte is laid out like BFloat16, in tiles of
        # whole runs of 32 codes and with K a multiple of 4 bytes.
        x = host_array(BFloat16, 784, 1024)
        c = host_array(Float32, 512, 1024)
        layout, padded = launch_layout([MatMulOp(nothing, c, host_array(E4, 512, 784), x, NPUArray[])])
        @test (layout.m, layout.k, layout.n, layout.rows, layout.a, layout.b) == (64, 64, 64, 4, E4, BFloat16)
        @test only(padded).a === only(padded).b === only(padded).c === nothing
        layout, padded = launch_layout(
            [MatMulOp(nothing, host_array(Float32, 100, 30), host_array(E4, 100, 70), host_array(BFloat16, 70, 30), NPUArray[])]
        )
        @test layout.m == 32 && only(layout.stages).M == 100 && only(layout.stages).K == 72
        @test only(padded).a == (100, 72) && only(padded).b == (72, 30)
        layout, padded = launch_layout(
            [MatMulOp(nothing, host_array(Float32, 48, 64), host_array(E4, 48, 64), host_array(BFloat16, 64, 64), NPUArray[])]
        )
        @test layout.m == 32 && only(layout.stages).tilerows == 32 && only(padded).a === nothing

        # Chunks are used as they are stored: bands of 64 rows, one per core, and
        # the other operand and the result padded to them.
        for T in kinds
            layout, padded = launch_layout([MatMulOp(nothing, c, quantized(T, 512, 784), x, NPUArray[])])
            @test (layout.m, layout.k, layout.n, layout.a) == (64, 64, 64, T)
            @test only(padded).a === only(padded).b === only(padded).c === nothing
            s = only(layout.stages)
            @test (s.M, s.bands, s.cols, s.tilerows, s.K, s.N) == (512, 1, 8, 64, 784, 1024)

            small = MatMulOp(nothing, host_array(Float32, 100, 30), quantized(T, 100, 70), host_array(BFloat16, 70, 30), NPUArray[])
            layout, padded = launch_layout([small])
            s = only(layout.stages)
            K = stored_size(T, (100, 70))[2]
            @test (s.M, s.bands, s.cols, s.tilerows, s.K, s.N) == (128, 1, 2, 64, K, 30)
            @test only(padded) == (a = nothing, b = (K, 30), c = (128, 30), intermediate = nothing, blockrows = 100, mc = 64)

            # As B, its columns are those of the design, in tiles of whole chunks.
            other = MatMulOp(nothing, host_array(Float32, 30, 70), host_array(BFloat16, 30, 100), quantized(T, 100, 70), NPUArray[])
            layout, padded = launch_layout([other])
            s = only(layout.stages)
            @test (layout.b, s.K, s.N) == (T, 128, K) && layout.n % chunk_columns(T, 64) == 0
            @test only(padded).a == (30, 128) && only(padded).b === nothing && only(padded).c == (30, K)
        end
        # 9 bands take two passes over the array.
        layout, _ = launch_layout(
            [MatMulOp(nothing, host_array(Float32, 576, 64), quantized(Packed{F4}, 576, 128), host_array(BFloat16, 128, 64), NPUArray[])]
        )
        @test (only(layout.stages).bands, only(layout.stages).cols) == (2, 5)
        @test_throws "be a multiple of 64" launch_layout(
            [MatMulOp(nothing, host_array(Float32, 64, 64), quantized(Packed{F4}, 64, 100), quantized(Packed{F4}, 100, 64), NPUArray[])]
        )

        # The layers of an MLP with weights in low precision are one launch: the
        # last layer's 10 rows are the first of a band.
        for T in (E4, kinds...)
            weights(M, K) = T === E4 ? host_array(E4, M, K) : quantized(T, M, K)
            h1, h2 = host_array(BFloat16, 512, 1024), host_array(BFloat16, 512, 1024)
            ops = [
                MatMulOp(nothing, h1, weights(512, 784), x, NPUArray[]), MatMulOp(nothing, h2, weights(512, 512), h1, NPUArray[]),
                MatMulOp(nothing, host_array(Float32, 10, 1024), weights(10, 512), h2, NPUArray[]),
            ]
            layout, padded = launch_layout(ops)
            # Tiles that are decoded as they are, without chunks, are whole runs of
            # 32 codes.
            @test [(s.M, s.cols, s.tilerows, s.K, s.out) for s in layout.stages] ==
                [(512, 8, 64, 784, BFloat16), (512, 8, 64, 512, BFloat16), (64, 1, T === E4 ? 32 : 16, 512, Float32)]
            @test all(p -> p.b === p.c === nothing, padded[1:2]) && padded[3].c == (32, 1024)
            @test IRON.launch_key(ops) != IRON.launch_key([MatMulOp(nothing, h1, host_array(BFloat16, 512, 784), x, NPUArray[]); ops[2:3]])
        end
        # Weights of different kinds do not share a launch's FIFOs.
        h = host_array(BFloat16, 512, 1024)
        @test launch_layout(
            [MatMulOp(nothing, h, quantized(MX{E4}, 512, 784), x, NPUArray[]), MatMulOp(nothing, c, host_array(BFloat16, 512, 512), h, NPUArray[])]
        ) === nothing
    end

    @testset "design" begin
        hidden = Fused{Apply{Type{BFloat16}, Tuple{Apply{typeof(relu), Tuple{Apply{typeof(+), Tuple{Product, Argument{1}}}}}}}, 1}()
        stage(; kwargs...) = MatMulStage(; M = 128, bands = 1, cols = 2, tilerows = 64, K = 144, N = 256, out = Float32, a = 1, b = 2, c = 3, kwargs...)

        # The staged design at the sizes of the MLP: what a core holds.
        # A byte per code halves A's two tiles on the FIFO and adds a BFloat16
        # tile to decode into, which comes to the same; smaller codes save, and the
        # scales of MX blocks cost 256 bytes.
        @test core_bytes(BFloat16, BFloat16, BFloat16, 64, 64, 64, 1) == 61568
        @test core_bytes(E4, BFloat16, BFloat16, 64, 64, 64, 1) == 61568
        @test core_bytes(Packed{F4}, BFloat16, BFloat16, 64, 64, 64, 1) == 57472
        @test core_bytes(Packed{F6}, BFloat16, BFloat16, 64, 64, 64, 1) == 59520
        @test core_bytes(MX{E4}, BFloat16, BFloat16, 64, 64, 64, 1) == 61824
        @test core_bytes(MX{E4}, MX{E4}, Float32, 64, 64, 64, 0) == 53888
        @test_throws "bytes of a core's" matmul_program(BFloat16, [stage(; M = 256)]; m = 128, a = MX{E4})

        for (T, rows, tile) in ((Packed{F4}, 64, "1x64x32"), (Packed{F6}, 192, "1x32x96"), (MX{Int8}, 2112, "1x4x1056"))
            program = matmul_program(BFloat16, [stage(; fused = hidden, out = BFloat16, arguments = 4)]; n = 16, a = T)
            K = 144 ÷ chunk_columns(T, 64)
            @test program.argtypes == [
                Tile{T, Tuple{rows, K}}, Tile{BFloat16, Tuple{144, 256}}, Tile{BFloat16, Tuple{128, 256}},
                Tile{T, Tuple{rows, 64 ÷ chunk_columns(T, 64)}},
            ]
            mlir = generate_mlir(program)
            @test count("aie.core", mlir) == 8
            # A's FIFOs carry the bytes; every core has a tile to decode one into,
            # besides the one to accumulate in and the arguments.
            @test occursin("memref<$(tile)xi8>", mlir)
            @test count(r"aie\.buffer.*scratch\d_1.*memref<1x16x64xf32>", mlir) == 8
            @test count(r"aie\.buffer.*scratch\d_2.*memref<1x1x64xbf16>", mlir) == 8
            @test count(r"aie\.buffer.*scratch\d_3.*memref<1x64x64xbf16>", mlir) == 8
            @test !occursin("scratch0_4", mlir)
            # The arguments are read from the bytes of a tile of A.
            @test occursin(r"vector\.bitcast .*vector<32xi8>.* to vector<16xbf16>", mlir)
        end

        # A B in low precision is decoded into a buffer of its own.
        program = matmul_program(BFloat16, [stage(; K = 128)]; n = 16, a = E4, b = Packed{F4})
        @test program.argtypes == [Tile{E4, Tuple{128, 128}}, Tile{Packed{F4}, Tuple{64, 256}}, Tile{Float32, Tuple{128, 256}}]
        mlir = generate_mlir(program)
        @test count(r"aie\.buffer.*scratch\d_2.*memref<1x64x64xbf16>", mlir) == 8
        @test count(r"aie\.buffer.*scratch\d_3.*memref<1x16x64xbf16>", mlir) == 8

        @test_throws "whole bands" matmul_program(BFloat16, [stage(; M = 100)]; a = Packed{F4})
        @test_throws "K a multiple of 16" matmul_program(BFloat16, [stage(; K = 136)]; a = MX{E4})
        @test_throws "K a multiple of 64" matmul_program(BFloat16, [stage()]; n = 16, b = Packed{F4})
        @test_throws "whole chunks" matmul_program(BFloat16, [stage(; K = 128)]; n = 8, b = MX{E4})
        @test_throws "whole runs of 32" matmul_program(BFloat16, [stage(; M = 96, tilerows = 48)]; m = 48, a = E4)
        @test_throws "32-bit words of A" matmul_program(BFloat16, [stage(; M = 66, tilerows = 64)]; a = E4)
        @test_throws "that are or decode to" matmul_program(BFloat16, [stage()]; a = Int8)
    end

    @testset "arguments in bytes" begin
        # Two blocks of 32 rows of a 40-row product, one argument: the second
        # block starts 8 rows in, and its bytes are the tile's from the first on.
        values = reshape(BFloat16.(1:40), 40, 1)
        bytes = zeros(E4, 64, 64)
        write_arguments!(bytes, values, 32, 32)
        bits(x) = reinterpret(UInt16, x)
        read(block, r) = reinterpret(UInt8, bytes[32 * block + (2r - 2) % 32 + 1, (2r - 2) ÷ 32 + 1]) |
            UInt16(reinterpret(UInt8, bytes[32 * block + (2r - 1) % 32 + 1, (2r - 1) ÷ 32 + 1])) << 8
        @test [read(0, r) for r in 1:32] == bits.(values[1:32, 1])
        @test [read(1, r) for r in 1:32] == bits.(values[9:40, 1])
        @test all(iszero, reinterpret(UInt8, bytes[:, 3:end]))
    end
end

@testset "Int8 matmul designs" begin
    mlir = generate_mlir(matmul_program(Int8, 1024, 1024, 1024))
    @test count("aie.core", mlir) == 32
    @test count("aie.objectfifo.link", mlir) == 8 + 8 + 4
    @test occursin("vector.contract", mlir)
    @test_throws "whole tiles" matmul_program(Int8, 1000, 1024, 1024)
    @test count("aie.core", generate_mlir(matmul_transposed_program(1024, 1024, 1024))) == 32
end

@testset "a failed launch leaves its results undefined" begin
    # The first product cannot be laid out, so neither it nor the one queued
    # after it runs; both destinations are then unusable until stored into.
    square = host_array(BFloat16, 33, 33)
    first = host_array(Float32, 33, 33)
    W, x = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64)
    second = host_array(Float32, 64, 64)
    ops = [MatMulOp(nothing, first, square, square, NPUArray[]), MatMulOp(nothing, second, W, x, NPUArray[])]
    @test_throws "both operands" IRON.run_ops!(ops)
    for c in (first, second)
        @test occursin("did not complete", c.shared.undefined)
        @test_throws "no defined contents" Array(c)
        @test_throws "no defined contents" @allowscalar c[1]
        @test_throws "no defined contents" copyto!(zeros(Float32, size(c)), c)
    end
    # Under `@fuse`, the products of the expression are run when it ends.
    c = host_array(Float32, 33, 33)
    @test_throws "both operands" @fuse c .= square * square
    @test_throws "no defined contents" Array(c)
    # Storing into all of an array defines it again.
    fill!(first, 1)
    @test first.shared.undefined === nothing && Array(first) == ones(Float32, 33, 33)
    copyto!(second, zeros(Float32, 64, 64))
    @test second.shared.undefined === nothing && Array(second) == zeros(Float32, 64, 64)
    # That the contents are not defined is known of the buffer: to a `reshape` made
    # before a launch fails and to one made after it, until either is stored into.
    c = host_array(Float32, 33, 33)
    before = reshape(c, 33 * 33)
    c.shared.undefined = "test"
    after = reshape(c, 11, 99)
    @test_throws "no defined contents" Array(before)
    @test_throws "no defined contents" Array(after)
    fill!(before, 1)
    @test all(x -> x.shared.undefined === nothing && all(==(1), Array(x)), (c, before, after))
end

# An array that nothing refers to but the call it is given to, and that counts
# when the GC frees it.
const FREED = Ref(0)
@noinline function counted_array()
    a = host_array(Float32, 1024)
    finalizer(_ -> (FREED[] += 1), a)
    return a
end
collected(_) = (GC.gc(); GC.gc(); FREED[])

@testset "parts of an array on the host" begin
    # The array is kept while the function has its memory, also where nothing
    # else is done with it after the call.
    FREED[] = 0
    kept() = @inline IRON.on_host(collected, counted_array(); read = false, write = false)
    @test kept() == 0
    a = host_array(Float32, 4, 3)
    @test IRON.on_host(data -> (data[2, :] .= 5; sum(data)), a) == 15
    @test Array(a)[2, :] == [5, 5, 5]
    # The function gets the memory of the array and not a copy, and an `Array`
    # itself, so that the same code runs on both.
    @test pointer(IRON.on_host(identity, a; write = false)) == pointer(a.data)
    A = zeros(3)
    @test IRON.on_host(identity, A) === A
    a.shared.undefined = "test"
    @test_throws "no defined contents" IRON.on_host(sum, a)
    # One that is written whole without being read may have none, and has them after.
    IRON.on_host(data -> fill!(data, 2), a; read = false)
    @test a.shared.undefined === nothing && all(==(2), Array(a))
    # The first write of a part after a launch syncs from the device.
    for write! in (a -> (@allowscalar a[2] = 1), a -> copyto!(a, ones(Float32, 3)))
        a.shared.newer = IRON.DEVICE_NEWER
        write!(a)
        @test a.shared.newer == IRON.HOST_NEWER
    end
end

@testset "what a launch reads and stores" begin
    arrays = NPUArray[NPUArray{Float32, 1}(nothing, zeros(Float32, 4)) for _ in 1:5]
    flags(uses) = (u = IRON.launch_uses(arrays[1:maximum(maximum, uses)], uses); (map(x -> x.reads, u), map(x -> x.writes, u)))
    # The second product reads what the first one stores, not what was there before.
    @test flags([(1, 2, 3), (4, 3, 5)]) == ([true, true, false, true, false], [false, false, true, false, true])
    @test flags([(1, 2)]) == ([true, false], [false, true])
    # A `reshape` of what the first one stores.
    arrays[4] = reshape(arrays[3], 2, 2)
    @test flags([(1, 2, 3), (1, 4, 5)]) == ([true, true, false, false, false], [false, false, true, false, true])
end

@testset "vector arguments given as matrices of one column" begin
    # A bias may be an `M x 1` matrix; it is gathered like a vector.
    for (T, E, k) in ((BFloat16, BFloat16, 64), (Int8, Int32, 16))
        M = 32
        W, x = host_array(T, M, k), host_array(T, k, 64)
        bias = NPUArray{E, 2}(nothing, reshape(E.(1:M), M, 1))
        c = host_array(IRON.acctype(T), M, 64)
        fused, product, arguments = fuse(Broadcast.instantiate(Broadcast.broadcasted(+, lazy_product(W, x), bias)))
        @test only(arguments) === bias
        op = MatMulOp(fused, c, W, x, arguments)
        gathered = IRON.Staged(0, host_array(T, M, k), M, M)
        layout, _ = launch_layout([op])
        IRON.gather_arguments!(gathered, op, layout, only(layout.stages))
        expected = host_array(T, M, k)
        IRON.gather!(IRON.Staged(0, expected, M, M), 1, E.(1:M))
        @test gathered.padded.data == expected.data
        @test any(!iszero, expected.data)
    end
end

@testset "launches that do not fit a core are split" begin
    # An `Int8` network whose layers share k = 16 when they share a launch,
    # which leaves room for two `Int32` arguments: a first layer with three runs
    # on its own, with tiles of k = 56.
    N = 256
    x = host_array(Int8, 784, N)
    W1, W2, W3 = host_array(Int8, 512, 784), host_array(Int8, 512, 512), host_array(Int8, 512, 512)
    h1, h2, y = host_array(Int8, 512, N), host_array(Int8, 512, N), host_array(Int8, 512, N)
    b1, b2, b3 = host_array(Int32, 512), host_array(Int32, 512), host_array(Int32, 512)
    layer(c, W, h, f) = begin
        fused, _, arguments = fuse(Broadcast.instantiate(f(lazy_product(W, h))))
        MatMulOp(fused, c, W, h, arguments)
    end
    bc = Broadcast.broadcasted
    ops = [
        layer(h1, W1, x, p -> bc(shift_round_saturate, Int8, bc(-, bc(+, p, b1, b2), b3), 7)),
        layer(h2, W2, h1, p -> bc(shift_round_saturate, Int8, bc(+, p, b1), 7)),
        layer(y, W3, h2, p -> bc(shift_round_saturate, Int8, bc(+, p, b2), 7)),
    ]
    @test IRON.nargs(ops[1].fused) == 3
    @test inner_layouts(Int8, [784, 512, 512]) == [(k = 16, K = 784), (k = 16, K = 512), (k = 16, K = 512)]
    @test launch_layout(ops) === nothing
    @test launch_layout(ops[1:2]) === nothing
    @test first(launch_layout(ops[1:1])).k == 56
    @test first(launch_layout(ops[2:3])).k == 64

    # The same for the memory of a core: a function of whole columns keeps a
    # larger stack, next to `BFloat16` results that need a tile of their own.
    h = host_array(BFloat16, 512, 1024)
    W = host_array(BFloat16, 64, 512)
    biases = [host_array(BFloat16, 64) for _ in 1:24]
    many = layer(host_array(BFloat16, 64, 1024), W, h, p -> bc(BFloat16, bc(+, p, biases...)))
    soft = layer(host_array(Float32, 64, 1024), W, h, p -> NNlib.softmax(IRON.Unevaluated(bc(+, p, biases[1]))).broadcast)
    @test launch_layout([many]) !== nothing && launch_layout([soft]) !== nothing
    @test launch_layout([soft, many]) === nothing
    layout = first(launch_layout([soft]))
    @test IRON.staged_core(BFloat16, BFloat16, [layout.stages; first(launch_layout([many])).stages]; layout.m, layout.k, layout.n).used > IRON.CORE_MEMORY
end

@testset "NNlib's functions fuse" begin
    using NNlib: softmax
    A, B = host_array(BFloat16, 64, 128), host_array(BFloat16, 128, 256)
    bias = host_array(BFloat16, 64)
    lazy(f, args...) = Broadcast.broadcasted(f, args...)
    # `relu` of a vector is the larger of it and zero, which the cores compile.
    fused, _, _ = fuse(lazy(relu, lazy(+, MatMul(A, B), bias)))
    @test fused === Fused{Apply{typeof(relu), Tuple{Apply{typeof(+), Tuple{Product, Argument{1}}}}}, 1}()
    @test node_type(typeof(fused).parameters[1], Float32, BFloat16) === Vec{16, Float32}
    @test node_type(Apply{typeof(relu), Tuple{Product}}, Int32, Int8) === Vec{16, Int32}
    fused, _, _ = fuse(lazy(relu, MatMul(A, B)))
    mlir = generate_mlir(matmul_program(BFloat16, 512, 64, 256; fused, out = Float32))
    @test count("aie.core", mlir) == 32
    # `softmax` of a product not yet computed is the cores' expression, and
    # `@fuse` hands it the product.
    @test IRON.fuses(softmax)
    @test softmax(IRON.unevaluated.(MatMul(A, B) .+ bias)) isa IRON.Unevaluated{Float32}
    @test !isdefined(IRON, :softmax)
    # On host arrays nothing changes.
    a, b, e = rand(Float32, 4, 3), rand(Float32, 3, 5), rand(Float32, 4)
    @test (@fuse relu.(a * b .- e)) == relu.(a * b .- e)
    @test (@fuse softmax(a * b .+ e; dims = 1)) == softmax(a * b .+ e; dims = 1)
end
