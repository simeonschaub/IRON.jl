# Tests for matrix products of `NPUArray`s: `@fuse`, fused functions and the
# launches of products. None of them needs the toolchain or an NPU: the arrays
# have no device buffer behind them, and the checks are on expressions, launches
# and the generated MLIR.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

using IRON: Statement, MatMul, Epilogue, nargs, fuse, narrowing
using IRON: QuantizedMatrix, chunk_columns, chunk_rows, chunked, unchunked, stored_size,
    chunk_storage, chunk_values, operand_family, acctype

# A product as a statement.
statement(fused, c, a, b, arguments) = Statement(fused, c, MatMul(a, b), collect(Any, arguments))
# What tells the launches of two runs apart: the calls of tile kernels of each,
# and which arrays of its stages share a buffer.
run_key(statements) = [
    (
        [(IRON.kernel_identity(s.kernel), s.grid, s.integers, s.arrays) for s in l.tiles.stages],
        [(s.buffers, s.argument_buffers, s.more_buffers) for s in l.stages],
    ) for l in IRON.launches_of(statements)
]

import NNlib
using NNlib: relu

# The conversion of a product to `BFloat16`, as a destination of `BFloat16`
# records it.
narrowed_product() =
    first(fuse(IRON.as_eltype(BFloat16, MatMul(host_array(BFloat16, 16, 64), host_array(BFloat16, 64, 16)))))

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

# The function that `f` makes of a product `x` of matrices of `T` with `M` rows,
# as the cores apply it: `f` gives the lazy value of a dotted expression
# (`unevaluated.(...)`, or what `softmax` gives of one).
function epilogue_of(f; M = 64, T = BFloat16)
    x = MatMul(host_array(T, M, 128), host_array(T, 128, 256))
    return fuse(f(x).broadcast)[1]
end

# A fused function that shifts its `Int32` lanes right.
quarter(v) = v >> 2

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

@testset "@fuse on arrays of the host, and products not yet computed" begin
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

    A, B = host_array(BFloat16, 64, 128), host_array(BFloat16, 128, 256)
    @test MatMul(A, B) isa MatMul{Float32, BFloat16}
    @test size(MatMul(A, B)) == (64, 256)
    @test MatMul(host_array(Int8, 8, 8), host_array(Int8, 8, 8)) isa MatMul{Int32, Int8}
    @test_throws DimensionMismatch MatMul(A, A)
    @test_throws "with each other" MatMul(A, host_array(Int8, 128, 8))
    @test_throws "Int16" MatMul(host_array(Int16, 8, 8), host_array(Int16, 8, 8))
    @test_throws "has no elements until it is computed" MatMul(A, B)[1, 1]
    # The transpose of the first of two matrices of `Int8`, and of no other factor.
    C, D = host_array(Int8, 8, 24), host_array(Int8, 8, 16)
    for turned in (C', transpose(C))
        @test MatMul(turned, D) isa MatMul{Int32, Int8} && size(MatMul(turned, D)) == (24, 16)
        @test IRON.storage(MatMul(turned, D).a) === C
    end
    @test_throws DimensionMismatch MatMul(C, D)
    @test_throws DimensionMismatch MatMul(C', host_array(Int8, 9, 9))
    @test_throws "only the first factor can be the transpose" MatMul(host_array(Int8, 24, 8), D')
    @test_throws "only the first factor can be the transpose" A' * A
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
    # Compiled on its own, the function cannot assign a variable that
    # Julia keeps in a box for the code around it.
    @test_throws "assigns the variable `h`, which the code around it has too" captured()

    # The array for a result, to store into with `.=` or `mul!`: of the size of
    # the product, and of its element type unless another is given.
    W, x = host_array(BFloat16, 64, 128), host_array(BFloat16, 128, 256)
    @test size(MatMul(W, x)) == (64, 256)
    @test_throws DimensionMismatch MatMul(x, W)
    # (Allocating needs a device; which methods there are does not.)
    @test which(similar, Tuple{MatMul}).module === IRON
    @test which(similar, Tuple{MatMul, Type{BFloat16}}).module === IRON
end

@testset "fused functions" begin
    A, B = host_array(BFloat16, 64, 128), host_array(BFloat16, 128, 256)
    bias, other = host_array(BFloat16, 64), host_array(BFloat16, 64)
    p = MatMul(A, B)
    lazy(f, args...) = Broadcast.broadcasted(f, args...)

    fused, product, arguments = fuse(lazy(relu, lazy(+, p, bias)))
    @test fused isa Epilogue && string(fused) == "Epilogue(relu(+(x, a1)))" && nargs(fused) == 1
    # The same expression of other arrays is the same function.
    @test fused === epilogue_of(x -> unevaluated.(relu.(x .+ host_array(BFloat16, 64))))
    @test product === p
    @test length(arguments) == 1 && arguments[1] === bias
    # Its code for a column of a tile of the product: the structured code of `+`
    # and `relu` for vectors, written out for a column of one vector and in a
    # loop over those of a longer one.
    for rows in (16, 64)
        column, bias_column = Tile{Float32, Tuple{rows, 4}}, Tile{BFloat16, Tuple{rows}}
        ir = RegionIR.IR(RegionIR.JuliaInfo, Any[Nothing, column, column, Int, Int, bias_column])
        builder = RegionIR.Builder(ir)
        acc, out, j, offset, bias_tile = RegionIR.arguments(ir, RegionIR.ROOT)[2:end]
        IRON.stage_column_code!(builder, fused, acc, out, j, offset, Any[bias_tile])
        RegionIR.return!(builder, RegionIR.Literal(nothing))
        RegionIR.verify(ir; profile = :single_exit)
        kinds = RegionIR.Kind[]
        called = Any[]
        RegionIR.walk(ir) do op
            push!(kinds, RegionIR.kind(ir, op))
            RegionIR.kind(ir, op) in (k"julia.call", k"julia.invoke") && push!(called, something(RegionIR.callee(ir, op)))
        end
        @test !any(k -> startswith(string(k), "npu."), kinds)
        @test any(k -> startswith(string(k), "scf."), kinds) == (rows > 16)
        @test count(==(IRON.vload), called) == 2 && count(==(IRON.vstore!), called) == 1
        @test !(relu in called) && !(IRON.inlined_call in called)
    end

    # The same vector twice is one argument.
    fused, _, arguments = fuse(lazy(shifted_relu, lazy(+, p, bias, other), bias))
    @test string(fused) == "Epilogue(shifted_relu(+(x, a1, a2), a1))" && nargs(fused) == 2
    @test length(arguments) == 2
    # A `Float32` is taken at run time, a number of another type is compiled in.
    fused, _, arguments = fuse(lazy(BFloat16, lazy(min, lazy(relu, p), 6.0f0)))
    @test string(fused) == "Epilogue(BFloat16(min(relu(x), a1)))" && nargs(fused) == 1
    @test only(arguments) === 6.0f0 && IRON.runtime_arguments(BFloat16, 6.0) === nothing
    @test IRON.runtime_arguments(Int8, 6.0f0) === nothing && IRON.runtime_arguments(IRON.Conv, 6.0f0) === nothing
    # A number of the type of the vector arguments is taken at run time: a new
    # value is the same function.
    fused, _, arguments = fuse(lazy(*, lazy(+, p, bias), BFloat16(0.5)))
    @test string(fused) == "Epilogue(*(+(x, a1), a2))" && nargs(fused) == 2
    @test arguments[1] === bias && arguments[2] === BFloat16(0.5)
    @test fuse(lazy(*, lazy(+, p, bias), BFloat16(2)))[1] === fused
    # Such an expression is recorded once: other arrays of these sizes and other
    # numbers are found by its type. Another size, the same array for two
    # operands and a number that is compiled in are recorded.
    kinds = length(IRON.RECORDED)
    again, _, arguments = fuse(lazy(*, lazy(+, MatMul(host_array(BFloat16, 64, 128), B), other), BFloat16(3)))
    @test again === fused && arguments[1] === other && arguments[2] === BFloat16(3) && length(IRON.RECORDED) == kinds
    @test fuse(lazy(*, lazy(+, MatMul(A, host_array(BFloat16, 128, 16)), bias), BFloat16(2)))[1] === fused
    @test length(IRON.RECORDED) == kinds + 1
    # `empty_plans!` forgets what was recorded, which is recorded again as the
    # same function.
    IRON.empty_plans!()
    @test isempty(IRON.RECORDED) && isempty(IRON.STRUCTURED)
    @test fuse(lazy(*, lazy(+, p, bias), BFloat16(0.5)))[1] === fused && length(IRON.RECORDED) == 1
    twice(x, y) = fuse(lazy(+, lazy(+, p, x), y))
    @test nargs(twice(bias, other)[1]) == 2 && nargs(twice(bias, bias)[1]) == 1 && only(twice(other, other)[3]) === other
    @test fuse(lazy(/, p, 2))[1] !== fuse(lazy(/, p, 3))[1]
    # Numbers of other types are compiled in.
    @test string(fuse(lazy(/, p, 2))[1]) == "Epilogue(/(x, 2))"
    # The product alone is no function at all.
    @test fuse(lazy(identity, p))[1] === nothing

    # The element type is the one broadcasting gives.
    @test Broadcast.combine_eltypes(relu, (lazy(+, p, bias),)) === Float32
    @test Broadcast.combine_eltypes(BFloat16, (lazy(relu, p),)) === BFloat16
    @test Broadcast.BroadcastStyle(typeof(p)) isa IRON.MatMulStyle

    @test_throws "two" fuse(lazy(*, p, MatMul(A, host_array(BFloat16, 128, 256))))
    @test_throws "one per row" fuse(lazy(+, p, host_array(BFloat16, 256)))
    @test_throws "one per row" fuse(lazy(+, p, host_array(Float32, 64)))
    @test_throws "vectors along its rows" fuse(lazy(+, p, host_array(BFloat16, 64, 256)))
    @test_throws "captures" (y = 2.0f0; fuse(lazy(x -> x + y, p)))
    @test_throws "cannot fuse" fuse(lazy(+, p, zeros(Float32, 64)))
    # A function a core cannot run is rejected when the expression is evaluated.
    @test_throws "`cbrt` cannot be fused" fuse(lazy(cbrt, p))
    @test string(fuse(lazy(exp10, p))[1]) == "Epilogue(exp10(x))"
    # Float32 lanes have a product and a quotient, made of BFloat16 multiplies.
    @test string(fuse(lazy(*, p, 2.0f0))[1]) == "Epilogue(*(x, a1))"
    @test string(fuse(lazy(/, p, bias))[1]) == "Epilogue(/(x, a1))"
    # Without a product there is nothing to fuse into, and no loop on the host.
    @test_throws "runs on the NPU only under `@fuse`" relu.(bias)
    @test_throws "runs on the NPU only under `@fuse`" bias .+ other
    @test_throws "cannot be one of its operands" mul!(A, A, host_array(BFloat16, 128, 128))
    # Nor an array of the buffer of one, which the launch would read as it stores into it.
    @test_throws "cannot be one of its operands" mul!(reshape(reshape(A, length(A)), size(A)), A, host_array(BFloat16, 128, 128))
    @test_throws DimensionMismatch mul!(host_array(Float32, 64, 64), A, B)
end

@testset "layout of products on the array" begin

    # The layers of an MLP as one launch: the hidden activations are used where
    # they are, the 10-row last layer runs on one column with padded copies.
    x = host_array(BFloat16, 784, 1024)
    W1, W2, W3 = host_array(BFloat16, 512, 784), host_array(BFloat16, 512, 512), host_array(BFloat16, 10, 512)
    h1, h2 = host_array(BFloat16, 512, 1024), host_array(BFloat16, 512, 1024)
    logits = host_array(Float32, 10, 1024)
    ops = [
        statement(nothing, h1, W1, x, NPUArray[]), statement(nothing, h2, W2, h1, NPUArray[]),
        statement(nothing, logits, W3, h2, NPUArray[]),
    ]
    @test run_key(ops) == run_key(copy(ops))
    @test run_key(ops) != run_key(ops[[1, 3]])

    # Float32 results alone are accumulated in place, in tiles of their own type.
    c = host_array(Float32, 512, 1024)

    # Layers of other heights share the launch's tiles: on fewer columns, and in
    # blocks that overlap where the height is not a multiple of the tile's.
    narrow, small = host_array(BFloat16, 256, 1024), host_array(BFloat16, 100, 1024)
    Wn, Ws = host_array(BFloat16, 256, 512), host_array(BFloat16, 100, 256)

    # What cannot share a launch: a result that the next product would read from
    # a padded copy, other numbers of columns, other element types.
    odd = host_array(BFloat16, 33, 1024)
    Wo, Wn = host_array(BFloat16, 33, 512), host_array(BFloat16, 512, 33)
    i8 = host_array(Int8, 64, 64)
    square = host_array(BFloat16, 33, 33)
    # A plain `Int8` product has a design with a buffer for each operand; a
    # matrix that is both is one buffer, of a staged design.
    i8, j8 = host_array(Int8, 128, 128), host_array(Int8, 128, 128)
    squared = [statement(nothing, host_array(Int32, 128, 128), i8, i8, NPUArray[])]
end

@testset "fused exp" begin
    # `exp` of a product is computed by the cores: clamped to the range in which
    # it is finite, then products of BFloat16 limbs and a shift onto the exponent.
    a, b = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 256)
    fused, _, _ = fuse(Broadcast.broadcasted(exp, MatMul(a, b)))
    @test string(fused) == "Epilogue(exp(x))" && IRON.result_eltype(fused, Float32) === Float32
    @test IRON.EXP_RANGE == (-87.0f0, 88.0f0)
    @test isfinite(exp(IRON.EXP_RANGE[2])) && !issubnormal(exp(IRON.EXP_RANGE[1]))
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
    using IRON: Unevaluated, ColumnReduction
    reduces_columns(f) = IRON.column_rows(f) > 0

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
    powers = "exp(above_softmax_floor(-(+(x, a1), maximum(+(x, a1)))))"
    @test string(fused) == "Epilogue(*($powers, inv(sum($powers))))"
    @test product.a === W && product.b === h && only(arguments) === bias
    @test IRON.result_eltype(fused, Float32) === Float32 && IRON.column_rows(fused) == 10
    @test reduces_columns(fused) && !reduces_columns(epilogue_of(x -> unevaluated.(x .+ bias); M = 10)) && !reduces_columns(nothing)
    # What a column shares is computed once for it, in this order: the two
    # reductions and the reciprocal of the sum; the exponentials are one value.
    kinds = [RegionIR.kind(fused.ir, op) for op in fused.ops]
    @test kinds == [k"npu.input", k"npu.map", k"npu.reduce_cols", k"npu.map", k"npu.reduce_cols", k"npu.map", k"npu.map"]
    @test [IRON.is_column_map(fused, op) for op in fused.ops] == [false, false, false, false, false, true, false]
    @test IRON.reduction_function.(Ref(fused), IRON.reductions(fused)) == [max, +]
    # The same product may occur again in the expression, another may not.
    again = Broadcast.broadcasted(/, MatMul(W, h), sum(MatMul(W, h); dims = 1))
    @test string(fuse(Broadcast.instantiate(again))[1]) == "Epilogue(/(x, sum(x)))"
    other = Broadcast.broadcasted(/, MatMul(W, h), sum(MatMul(W, host_array(eltype(h), size(h)...)); dims = 1))
    @test_throws "this expression has two" fuse(Broadcast.instantiate(other))
    @test_throws "that have the size of the product" fuse(Broadcast.broadcasted(identity, sum(MatMul(W, h); dims = 1)))
    @test_throws "takes Float32 values" fuse(Broadcast.broadcasted(/, MatMul(W, h), sum(unevaluated.(BFloat16.(MatMul(W, h))); dims = 1)))
    @test_throws "takes Float32 values" epilogue_of(x -> unevaluated.(x .- maximum(x; dims = 1)); T = Int8)

    # A column of up to 64 rows is reduced by the core that holds it: the product
    # is one tile of one column of the array, in a launch of its own if the tiles
    # of the others would be too small for it.
    out(M) = host_array(Float32, M, 256)
    soft(M) = (
        W = host_array(BFloat16, M, 128); f = fuse(softmax(unevaluated.(MatMul(W, h) .+ host_array(BFloat16, M))).broadcast);
        statement(f[1], out(M), W, h, f[3])
    )
    hidden = statement(narrowed_product(), host_array(BFloat16, 128, 256), host_array(BFloat16, 128, 128), h, NPUArray[])

    wide = epilogue_of(x -> unevaluated.(x ./ sum(x; dims = 1)); M = 40)
end

@testset "functions of columns longer than a tile" begin
    using NNlib: softmax
    using IRON: split_columns, access_pattern, positions

    # The function as two: of the elements, which the product's cores apply,
    # and of the columns of that.
    h = host_array(BFloat16, 128, 1024)
    function soft(M; N = 1024, O = Float32, expression = x -> softmax(x))
        W = host_array(BFloat16, M, 128)
        b = N == 1024 ? h : host_array(BFloat16, 128, N)
        f = fuse(expression(unevaluated.(MatMul(W, b) .+ host_array(BFloat16, M))).broadcast)
        return statement(f[1], host_array(O, M, N), W, b, f[3])
    end
    elements, columns = split_columns(soft(1000).fused)
    @test string(elements) == "Epilogue(+(x, a1))" && nargs(elements) == 1 && IRON.column_rows(elements) == 0
    soft_of(M) = epilogue_of(softmax; M)
    @test string(columns) == string(soft_of(1000)) && nargs(columns) == 0 && IRON.column_rows(columns) == 1000
    @test split_columns(soft_of(100)) === (nothing, soft_of(100))
    @test IRON.reduction_function.(Ref(columns), IRON.reductions(columns)) == [max, +]
    outside = epilogue_of(x -> unevaluated.(softmax(x) .+ host_array(BFloat16, 100)); M = 100)
    @test occursin("takes 2 different functions", split_columns(outside))
    # Numbers after the first reduction would be arguments of the pass.
    scaled = epilogue_of(x -> unevaluated.(softmax(unevaluated.(x .+ host_array(BFloat16, 1000))) .* BFloat16(2)); M = 1000)
    @test occursin("numbers after its first reduction", split_columns(scaled))

    # Next to other layers, in their launch.
    hidden = statement(narrowed_product(), host_array(BFloat16, 128, 1024), host_array(BFloat16, 128, 128), h, NPUArray[])

    # What a core does: with its columns whole, every reduction and the result
    # from one block; otherwise a block per step, and the padding passed over.
    calls(ex, f) = ex isa Expr ? (ex.head === :call && ex.args[1] === f) + sum(a -> calls(a, f), ex.args; init = 0) : 0
    F = typeof(IRON.hole(soft_of(100)))
    @test !IRON.keeps_operand(epilogue_of(x -> unevaluated.(x .- maximum(x; dims = 1)); M = 100))
    @test !IRON.keeps_operand(epilogue_of(x -> unevaluated.(x .+ softmax(x)); M = 100))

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
    # A macro call in the expression is checked as what it expands to.
    @test_throws "would not return" expand(
        :(
            @fuse begin
                @inbounds if n > 0
                    return 7
                end
            end
        )
    )
    @test_throws "nested in the fused expression" expand(:(@fuse @inbounds h = relu.(a * b)))
    @test_throws "nested in the fused expression" expand(
        :(
            @fuse begin
                @inbounds h = relu.(a * b)
            end
        )
    )
    # A store in a macro call is none of these, and a variable that the macro
    # makes for itself is its own.
    @test top("c .= 0; @fuse @inbounds c .= relu.(a * b); c") == relu.(a * b)
    @test top("@fuse sum(@inbounds relu.(a * b))") ≈ sum(relu.(a * b))
    # A definition that a macro call gives is a definition.
    @test top("@fuse @inline macro_made(a, b) = relu.(a * b); macro_made(a, b)") == relu.(a * b)
    # A named tuple names fields and assigns nothing, also where a macro
    # makes one, as `@timed` does. A variable of the code around the
    # expression with the name of a field stays that variable.
    @test top("@fuse begin\n named = (value = 1, time = 2)\n h = relu.(a * b)\n end; (named, h)") == ((value = 1, time = 2), relu.(a * b))
    @test top("value = 3f0; @fuse ((value = 1, product = (a * b) .* value)).product") == (a * b) .* 3.0f0
    @test top("(@fuse @timed relu.(a * b)).value") == relu.(a * b)
    # `ccall` is no variable of the expression.
    @test top("@fuse begin\n h = relu.(a * b)\n threads = ccall(:jl_cpu_threads, Cint, ())\n end; (h, threads > 0)") == (relu.(a * b), true)
    # An expression that the macro of another module puts under `@fuse` has
    # the names of the code that calls that macro.
    wrapping = Module()
    Core.eval(wrapping, :(using IRON))
    Core.eval(
        wrapping, :(
            macro fused(ex)
                return quote
                    @fuse $(esc(ex))
                end
            end
        )
    )
    Core.eval(m, :(wrapping = $wrapping))
    @test top("wrapping.@fused relu.(a * b)") == relu.(a * b)
    @test top("c .= 0; wrapping.@fused c .= relu.(a * b); c") == relu.(a * b)
    # Keyword arguments, comparisons and definitions are not assignments.
    @test expand(:(@fuse sum(a * b .+ e; dims = 1))) isa Expr
    @test expand(:(@fuse (a * b .+ e) == c)) isa Expr
    @test expand(:(@fuse f(x) = (h = relu.(a * x); return h))) isa Expr
end

# Defined at top level, to be defined again in the test.
activation_helper(x) = max(x, zero(x))
activation(x) = activation_helper(x) + x

overlaid_helper(x) = x
redefined_result(x) = x + x
overlaid_activation(x) = overlaid_helper(x) - x

@testset "plans, tasks and redefinitions" begin
    a, b, c = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64)
    # The kernel of a statement is of the code that its function has when the launches are made.
    activated = epilogue_of(x -> unevaluated.(BFloat16.(activation.(x))))
    key() = Base.invokelatest(() -> run_key([statement(activated, c, a, b, NPUArray[])]))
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
    @test IRON.fused_world(nothing) == 0
    # An expression is recorded again after a definition: what its function
    # returns is part of what is recorded.
    result() = IRON.result_eltype(Base.invokelatest(epilogue_of, x -> unevaluated.(redefined_result.(x))), Float32)
    @test result() === Float32
    @eval redefined_result(x) = IRON.convert_elements(BFloat16, x)
    @test result() === BFloat16
    # So does defining again a method of the cores' own that the function calls.
    @eval Base.Experimental.@overlay IRON.IRONMethodTable overlaid_helper(x::Vec{16, Float32}) = x
    overlaid = epilogue_of(x -> unevaluated.(overlaid_activation.(x)))
    result_array = host_array(Float32, 64, 64)
    overlaid_key() = Base.invokelatest(() -> run_key([statement(overlaid, result_array, a, b, NPUArray[])]))
    first_overlaid = overlaid_key()
    @test overlaid_key() == first_overlaid
    @eval Base.Experimental.@overlay IRON.IRONMethodTable overlaid_helper(x::Vec{16, Float32}) = x + x
    @test overlaid_key() != first_overlaid
    # A launch that differs in a number the cores take at run time is the same.
    p = MatMul(a, b)
    function scaled(x)
        f, _, args = Base.invokelatest(fuse, Broadcast.broadcasted(*, p, x))
        return Base.invokelatest(run_key, [statement(f, host_array(Float32, 64, 64), a, b, args)])
    end
    @test scaled(BFloat16(0.5)) == scaled(BFloat16(3)) && scaled(0.5f0) == scaled(3.0f0)
    # So is one that differs in a `Float64`, which is taken as a `Float32`; an integer is compiled in.
    @test scaled(0.5) == scaled(3.0) == scaled(3.0f0)
    @test scaled(1) != scaled(3)
    # Forgetting the plans forgets what was looked up for them.
    @test !isempty(IRON.FUSED_WORLDS)
    IRON.empty_plans!()
    @test isempty(IRON.FUSED_WORLDS) && isempty(IRON.PLANS)
end

@testset "tables of a session" begin
    # A table is used as a `Dict` is. The entries of one that is of a world age
    # are gone once a method is defined, and every table of the package is
    # emptied with the session, but those that tell others apart.
    table = IRON.SessionCache{Symbol, Int}()
    @test isempty(table) && get(table, :a, 0) == 0 && get!(() -> 1, table, :a) == 1 && table[:a] == 1
    table[:b] = 2
    @test length(table) == 2 && haskey(table, :b) && sort(values(table)) == [1, 2] && Set(keys(table)) == Set((:a, :b))
    @test !haskey(delete!(table, :b), :b) && isempty(empty!(table))
    of_world = IRON.SessionCache{Symbol, Int}(; by_world = true)
    of_world[:a] = 1
    @test haskey(of_world, :a)
    @eval a_new_method() = 1
    @test isempty(of_world) && get!(() -> 2, of_world, :a) == 2
    # What is made while a method is defined is returned and not kept: it may be of the one before.
    for entry! in (get!, IRON.once!)
        empty!(of_world)
        made = entry!(of_world, :b) do
            before = Base.invokelatest(a_new_method)
            @eval a_new_method() = $before + 1
            before
        end
        @test made == Base.invokelatest(a_new_method) - 1 && get(of_world, :b, 0) == 0
        @test entry!(() -> Base.invokelatest(a_new_method), of_world, :b) == made + 1 == get(of_world, :b, 0)
    end
    # The locks of a world age go with its entries.
    @eval a_new_method() = 0
    @test isempty(of_world) && isempty(of_world.making)
    @test allunique(map(objectid, IRON.SESSION_CACHES)) && any(c -> c === IRON.PLANS, IRON.SESSION_CACHES)
    kept = (IRON.EPILOGUES, IRON.INTERNED_KERNELS, IRON.TILE_KERNELS, IRON.CORE_PLANS)
    @test all(c -> c.identities == any(k -> k === c, kept), IRON.SESSION_CACHES)
end

@testset "plans and designs made by several tasks" begin
    # Tasks that ask for the same entry while it is made get the one that is
    # made, once; a task that asks for another does not wait for it; and what
    # is found there takes no making.
    table, made = IRON.SessionCache{Any, Any}(), Threads.Atomic{Int}(0)
    started, release = Channel{Nothing}(1), Channel{Nothing}(1)
    function slow()
        Threads.atomic_add!(made, 1)
        put!(started, nothing)
        take!(release)
        return :slow
    end
    # Whether a task waits for `lock`, which another has.
    waits_for(lock) = !isempty(lock.cond_wait.waitq)
    # A task that is to finish without waiting for what the test holds back:
    # one that waits anyway fails its test here and does not hang the tests.
    finishes(task) = timedwait(() -> istaskdone(task), 60) === :ok
    builders = [Threads.@spawn IRON.once!(slow, table, :design) for _ in 1:4]
    take!(started)
    @test !any(istaskdone, builders)
    # The lock of the table is free while the design is built.
    another = Threads.@spawn IRON.once!(() -> :other, table, :another)
    @test finishes(another) && fetch(another) === :other
    @test trylock(table.lock)
    unlock(table.lock)
    put!(release, nothing)
    @test all(finishes, builders) && all(t -> fetch(t) === :slow, builders)
    @test made[] == 1
    @test table.entries == Dict(:design => :slow, :another => :other)
    @test IRON.once!(() -> error("made again"), table, :design) === :slow
    # What is not kept is made again, and an error leaves nothing behind.
    @test IRON.once!(() -> nothing, table, :none; keep = !isnothing) === nothing
    @test get(table, :none, missing) === missing
    @test_throws "no design" IRON.once!(() -> error("no design"), table, :failed)
    @test IRON.once!(() -> :now, table, :failed) === :now
    # After a build that fails, the task that waited for it and one that asks
    # only then make the entry one after the other, and the second finds it.
    building, most, builds = Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)
    failing, fail, retrying, retry = (Channel{Nothing}(1) for _ in 1:4)
    function build(start, go, result)
        Threads.atomic_add!(builds, 1)
        Threads.atomic_max!(most, Threads.atomic_add!(building, 1) + 1)
        put!(start, nothing)
        take!(go)
        Threads.atomic_sub!(building, 1)
        result === nothing && error("the build failed")
        return result
    end
    failed = Threads.@spawn IRON.once!(() -> build(failing, fail, nothing), table, :again)
    take!(failing)
    waiting = Threads.@spawn IRON.once!(() -> build(retrying, retry, :second), table, :again)
    @test timedwait(() -> waits_for(table.making[:again]), 60) === :ok
    put!(fail, nothing)
    @test finishes(failed) && failed.result isa ErrorException
    # The waiting task builds now, while a third asks.
    @test timedwait(() -> isready(retrying), 60) === :ok
    take!(retrying)
    late = Threads.@spawn IRON.once!(() -> build(retrying, retry, :third), table, :again)
    @test timedwait(() -> waits_for(table.making[:again]), 60) === :ok
    @test !istaskdone(late) && builds[] == 2
    put!(retry, nothing)
    @test finishes(waiting) && fetch(waiting) === :second
    @test finishes(late) && fetch(late) === :second
    @test builds[] == 2 && most[] == 1 && get(table, :again, nothing) === :second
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
    @test string(fused) == "Epilogue(shift_round_saturate(Int8, relu(+(x, a1)), 7))" && nargs(fused) == 1
    @test only(arguments) === bias && eltype(product) === Int32
    # An `Int32` is taken at run time, and the shift, as any type, compiled in.
    let (f, _, args) = fuse(Broadcast.broadcasted(srs, Int8, Broadcast.broadcasted(+, MatMul(W, x), Int32(-3)), Int32(7)))
        @test string(f) == "Epilogue(shift_round_saturate(Int8, +(x, a1), 7))" && narrowing(f)[2] === Int32(7)
        @test args == [Int32(-3)]
    end
    @test Broadcast.combine_eltypes(bc.f, bc.args) === Int8
    inner, shift = narrowing(fused)
    @test string(inner) == "Epilogue(relu(+(x, a1)))" && shift === 7 && IRON.result_eltype(inner, Int32) === Int32
    @test_throws "outermost function" narrowing(inner)
    @test_throws "elements of Int32" fuse(Broadcast.broadcasted(+, MatMul(W, x), host_array(Int8, 64)))
    @test_throws "outermost function" IRON.matmul_statement(host_array(Int8, 64, 256), nothing, MatMul(W, x), ())
    @test_throws "computes Int32 values" IRON.matmul_statement(
        host_array(Int32, 64, 256), fuse(Broadcast.broadcasted(Float32, MatMul(W, x)))[1], MatMul(W, x), (),
    )
    # Julia's numbers are `Int64`, and so would be the results.
    @test_throws "computes Int64: a number in it is an `Int32`" IRON.matmul_statement(
        host_array(Int32, 64, 256), fuse(Broadcast.broadcasted(+, MatMul(W, x), 7))[1], MatMul(W, x), (),
    )

    # The bytes of the arguments as a core finds them: a strip's 8 values twice,
    # down the 8 rows of the strip and along 8 columns.
    values = Int32[i * 1000003 - 7 for i in 1:16]

    # A plain product keeps the design with taller tiles; anything fused, or
    # several products, are stages of one design with one `k` and one result type.
    op(c, a, b, f = nothing, args = NPUArray[]) = statement(f, c, a, b, args)
    quantized(O, M, K, N) = op(
        host_array(O, M, N), host_array(Int8, M, K), host_array(Int8, K, N),
        (O === Int8 ? (fused, [host_array(Int32, M)]) : (nothing, NPUArray[]))...,
    )
    x0 = host_array(Int8, 784, 1024)
    h1, h2, y = host_array(Int8, 512, 1024), host_array(Int8, 512, 1024), host_array(Int8, 10, 1024)
    network = [
        op(h1, host_array(Int8, 512, 784), x0, fused, NPUArray[host_array(Int32, 512)]),
        op(h2, host_array(Int8, 512, 512), h1, fused, NPUArray[host_array(Int32, 512)]),
        op(y, host_array(Int8, 10, 512), h2, fused, NPUArray[host_array(Int32, 10)]),
    ]

    # A fused function shifts the product right with `>>`: its 16 `Int32` lanes
    # fill a register. There is no `>>>` to fuse.
    quartered = epilogue_of(p -> unevaluated.(shift_round_saturate.(Int8, quarter.(p), 3)); T = Int8)
    @test string(quartered) == "Epilogue(shift_round_saturate(Int8, quarter(x), 3))"
    @test_throws "cannot be fused into a matrix product" epilogue_of(p -> unevaluated.((v -> v >>> 2).(p)); T = Int8)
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

    @testset "the size of a product and the stack of a core" begin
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

    @testset "functions of columns and Float32 lanes" begin
        lazy(f, args...) = Broadcast.instantiate(Broadcast.broadcasted(f, args...))
        x, bias = host_array(BFloat16, 512, 256), host_array(BFloat16, 10)
        for W in (host_array(E4, 10, 512), quantized(Packed{F4}, 10, 512), quantized(MX{F6}, 10, 512))
            TA = eltype(W)
            p = MatMul(W, x)
            # A function of `Float32` lanes is one of the product.
            @test unevaluated.(exp.(p)) isa IRON.Unevaluated
            # The product has the size of its result.
            @test size(p) == (10, 256)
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
            # The last band is the last 64 rows, and the padding is zeros.
            bands = chunk_values(parent(stored), (128, 72))
            @test bands[65:128, 1:70] == F.(W)[37:100, :] && all(iszero, bands[:, 71:72])
            @test IRON.end_aligned(Packed{F}, 100) && !IRON.end_aligned(Packed{F}, 101)
            @test !IRON.end_aligned(Packed{F}, 128) && !IRON.end_aligned(Packed{F}, 60)
            odd = chunk_storage(Packed{F}, W[1:99, :])
            @test chunk_values(parent(odd), (99, 70)) == F.(W[1:99, :])
            @test all(iszero, chunk_values(parent(odd), (128, 72))[100:128, :])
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
            p = MatMul(W, x)
            @test p isa MatMul{Float32} && size(p) == (100, 30)
            @test MatMul(host_array(BFloat16, 30, 100), W) isa MatMul{Float32}
            @test_throws DimensionMismatch MatMul(W, host_array(BFloat16, 71, 30))
            @test_throws "Int8 matrices with each other" MatMul(W, host_array(Int8, 70, 30))
        end
        @test_throws "as a `QuantizedMatrix`" MatMul(host_array(Packed{F4}, 64, 70), x)
        @test occursin("Packed", sprint(show, MIME"text/plain"(), MatMul(quantized(Packed{F4}, 100, 70), x)))
    end

    @testset "how the weights are stored" begin
        x = host_array(BFloat16, 784, 1024)
        # With the last band stored as the last rows, the bands are blocks
        # that overlap and the result is written where it is.
        for T in kinds
            @test IRON.end_aligned(T, 100) == (T <: Packed) && IRON.end_aligned(T, 96)
        end
        # What the weights are stored as is part of what identifies a run.
        for T in (E4, kinds...)
            weights(M, K) = T === E4 ? host_array(E4, M, K) : quantized(T, M, K)
            h1, h2 = host_array(BFloat16, 512, 1024), host_array(BFloat16, 512, 1024)
            ops = [
                statement(nothing, h1, weights(512, 784), x, NPUArray[]), statement(nothing, h2, weights(512, 512), h1, NPUArray[]),
                statement(nothing, host_array(Float32, 10, 1024), weights(10, 512), h2, NPUArray[]),
            ]
            @test run_key(ops) != run_key([statement(nothing, h1, host_array(BFloat16, 512, 784), x, NPUArray[]); ops[2:3]])
        end
    end
end

@testset "Int8 matmul designs" begin
    @test count("aie.core", generate_mlir(matmul_transposed_program(1024, 1024, 1024))) == 32
end

@testset "an array without defined contents" begin
    # What a launch that failed was to store cannot be read until it is
    # stored into again.
    first, second = host_array(Float32, 33, 33), host_array(Float32, 64, 64)
    for c in (first, second)
        IRON.undefine!(c, "the launch that was to store into it did not complete")
        @test_throws "no defined contents" Array(c)
        @test_throws "no defined contents" @allowscalar c[1]
        @test_throws "no defined contents" copyto!(zeros(Float32, size(c)), c)
        @test_throws "no defined contents" IRON.check_defined(c)
    end
    # Storing into all of an array defines it again.
    fill!(first, 1)
    @test first.shared.undefined === nothing && Array(first) == ones(Float32, 33, 33)
    copyto!(second, zeros(Float32, 64, 64))
    @test second.shared.undefined === nothing && Array(second) == zeros(Float32, 64, 64)
    # That the contents are not defined is known of the buffer: to a `reshape` made
    # before a launch fails and to one made after it, until either is stored into.
    c = host_array(Float32, 33, 33)
    before = reshape(c, 33 * 33)
    IRON.undefine!(c, "test")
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
    IRON.undefine!(a, "test")
    @test_throws "no defined contents" IRON.on_host(sum, a)
    # One that is written whole without being read may have none, and has them after.
    IRON.on_host(data -> fill!(data, 2), a; read = false)
    @test a.shared.undefined === nothing && all(==(2), Array(a))
    # The first write of a part after a launch syncs from the device.
    for write! in (a -> (@allowscalar a[2] = 1), a -> copyto!(a, ones(Float32, 3)))
        IRON.shared_buffer(a).newer = IRON.DEVICE_NEWER
        write!(a)
        @test IRON.shared_buffer(a).newer == IRON.HOST_NEWER
    end
end

@testset "vector arguments given as matrices of one column" begin
    # A bias may be an `M x 1` matrix; it is an argument like a vector.
    for (T, E, k) in ((BFloat16, BFloat16, 64), (Int8, Int32, 16))
        M = 32
        W, x = host_array(T, M, k), host_array(T, k, 64)
        bias = NPUArray{E, 2}(nothing, reshape(E.(1:M), M, 1))
        fused, product, arguments = fuse(Broadcast.instantiate(Broadcast.broadcasted(+, MatMul(W, x), bias)))
        @test only(arguments) === bias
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
        fused, _, arguments = fuse(Broadcast.instantiate(f(MatMul(W, h))))
        statement(fused, c, W, h, arguments)
    end
    bc = Broadcast.broadcasted
    ops = [
        layer(h1, W1, x, p -> bc(shift_round_saturate, Int8, bc(-, bc(+, p, b1, b2), b3), 7)),
        layer(h2, W2, h1, p -> bc(shift_round_saturate, Int8, bc(+, p, b1), 7)),
        layer(y, W3, h2, p -> bc(shift_round_saturate, Int8, bc(+, p, b2), 7)),
    ]
    @test IRON.nargs(ops[1].fused) == 3
    # Tile kernels have all three in one launch.
    launches(statements) = [launch.statements for launch in IRON.launches_of(statements)]
    @test launches(ops) == [1:3]
end

@testset "NNlib's functions fuse" begin
    using NNlib: softmax
    A, B = host_array(BFloat16, 64, 128), host_array(BFloat16, 128, 256)
    bias = host_array(BFloat16, 64)
    lazy(f, args...) = Broadcast.broadcasted(f, args...)
    # `relu` of a vector is the larger of it and zero, which the cores compile.
    fused, _, _ = fuse(lazy(relu, lazy(+, MatMul(A, B), bias)))
    @test string(fused) == "Epilogue(relu(+(x, a1)))" && IRON.result_eltype(fused, Float32) === Float32
    @test IRON.result_eltype(epilogue_of(x -> unevaluated.(relu.(x)); T = Int8), Int32) === Int32
    fused, _, _ = fuse(lazy(relu, MatMul(A, B)))
    # `softmax` of a product not yet computed is the cores' expression, and
    # `@fuse` hands it the product.
    @test IRON.fuses(softmax)
    @test softmax(unevaluated.(MatMul(A, B) .+ bias)) isa IRON.Unevaluated{Float32}
    @test !isdefined(IRON, :softmax)
    # On host arrays nothing changes.
    a, b, e = rand(Float32, 4, 3), rand(Float32, 3, 5), rand(Float32, 4)
    @test (@fuse relu.(a * b .- e)) == relu.(a * b .- e)
    @test (@fuse softmax(a * b .+ e; dims = 1)) == softmax(a * b .+ e; dims = 1)
end

@testset "storing into another element type" begin
    # A destination of another element type than the expression's stores the
    # conversion, which is recorded as if it were written: the cores compute it.
    W, x, b = host_array(BFloat16, 64, 128), host_array(BFloat16, 128, 256), host_array(BFloat16, 64)
    h, c = host_array(BFloat16, 64, 256), host_array(Float32, 64, 256)
    written = only(statements_of(() -> @fuse h .= BFloat16.(relu.(W * x .+ b))))
    plain = only(statements_of(() -> @fuse h .= BFloat16.(W * x)))
    @test string(plain.fused) == "Epilogue(BFloat16(x))" && plain.fused === narrowed_product()
    for (statements, fused) in (
            statements_of(() -> @fuse h .= relu.(W * x .+ b)) => written.fused,
            statements_of(() -> @fuse h .= W * x) => plain.fused,
            statements_of(() -> mul!(h, W, x)) => plain.fused,
        )
        statement = only(statements)
        @test statement.fused === fused && statement.dest === h
        @test IRON.result_eltype(statement.fused, Float32) === BFloat16
        # The run is IR that the verifier accepts, of one launch.
        @test launch_ranges(statements) == [1:1]
        @test only(only(IRON.launches_of(statements)).stages).out === BFloat16
    end
    # A destination of the expression's own element type stores it as it is,
    # and one of `Float32` widens what was narrowed.
    @test only(statements_of(() -> @fuse c .= W * x)).fused === nothing
    @test only(statements_of(() -> mul!(c, W, x))).fused === nothing
    widened = only(statements_of(() -> @fuse c .= BFloat16.(relu.(W * x .+ b))))
    @test IRON.result_eltype(widened.fused, Float32) === Float32 && launch_ranges([widened]) == [1:1]
    # In a run, the next product reads what was stored converted.
    W2, h2 = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 256)
    both = statements_of() do
        @fuse begin
            h .= relu.(W * x .+ b)
            h2 .= W2 * h
        end
    end
    @test launch_ranges(both) == [1:2]
    # What has no conversion in the cores is an error where it is written.
    A, B = host_array(Int8, 64, 128), host_array(Int8, 128, 256)
    bytes, words = host_array(Int8, 64, 256), host_array(Int32, 64, 256)
    @test_throws "stored as Int32, or as Int8" statements_of(() -> @fuse bytes .= A * B)
    @test_throws "are not stored into an array of BFloat16" statements_of(() -> @fuse h .= A * B)
    @test only(statements_of(() -> @fuse words .= A * B)).fused === nothing
end

@testset "the layers of a network of `Int8` are one launch" begin
    N = 1000
    x = host_array(Int8, 784, N)
    W = [host_array(Int8, o, i) for (o, i) in ((300, 784), (100, 300), (10, 100))]
    b = [host_array(Int32, o) for o in (300, 100, 10)]
    h1, h2, y = host_array(Int8, 300, N), host_array(Int8, 100, N), host_array(Int8, 10, N)
    statements = statements_of() do
        @fuse begin
            h1 .= shift_round_saturate.(Int8, relu.(W[1] * x .+ b[1]), 7)
            h2 .= shift_round_saturate.(Int8, relu.(W[2] * h1 .+ b[2]), 7)
            y .= shift_round_saturate.(Int8, W[3] * h2 .+ b[3], 7)
        end
    end
    try
        @test only(IRON.launches_of(statements)).statements == 1:3
        @test launch_ranges(statements) == [1:3]
    finally
    end
end

@testset "arrays of one buffer in a launch" begin
    stage(arrays, arguments = Int[]; buffers = arrays, argument_buffers = arguments) = IRON.StageInfo(
        :matmul, nothing, (BFloat16, BFloat16), Float32, (64, 64, 64), arrays, arguments, buffers, argument_buffers,
    )
    none, direct = [Int[], Int[]], [false, false]
    # A stage reads what the one before it stored where it is: through the
    # array itself, or through a `reshape` of it (array 6 on the buffer of 3).
    chain = [stage((1, 2, 3)), stage((4, 3, 5))]
    aliased = [stage((1, 2, 3)), stage((4, 6, 5); buffers = (4, 3, 5))]

    # Arrays are told apart by their buffers: a `reshape` is another array of
    # the same one, and the key of a run says which of its arrays share one.
    W1, X, W2 = host_array(BFloat16, 50, 64), host_array(BFloat16, 64, 256), host_array(BFloat16, 32, 50)
    h, y = host_array(BFloat16, 50, 256), host_array(Float32, 32, 256)
    @test IRON.same_buffer(h, reshape(h, :, 256)) && !IRON.same_buffer(h, host_array(BFloat16, 50, 256))
    run(second) = statements_of() do
        @fuse begin
            h .= W1 * X
            y .= W2 * second
        end
    end
    # One to the size that the array has is that array.
    @test last(IRON.run_slots(run(reshape(h, :, 256)))) == [1, 2, 3, 4, 5]
    @test run_key(run(reshape(h, :, 256))) != run_key(run(host_array(BFloat16, 50, 256)))
    @test run_key(run(reshape(h, :, 256))) == run_key(run(h))
    # One to another size is not.
    W3, y3 = host_array(BFloat16, 32, 25), host_array(Float32, 32, 512)
    resized() = statements_of() do
        @fuse begin
            h .= W1 * X
            y3 .= W3 * reshape(h, 25, 512)
        end
    end
    @test last(IRON.run_slots(resized())) == [1, 2, 3, 4, 3, 6]
    V1, V2, g = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 256)
    y64 = host_array(Float32, 64, 256)
    whole(second) = statements_of() do
        @fuse begin
            g .= V1 * X
            y64 .= V2 * second
        end
    end
    # The second product reads `h`, of 50 rows, from a padded stand-in, which
    # is filled before the launch: it is a launch of its own, whether it is
    # given `h` or a `reshape` of it.
    try
        # A launch of tile kernels has one stand-in for an array, which its
        # stages read and write one after the other: only a `reshape` of `h` to
        # another size, whose tiles are others, is read in a launch of its own.
        let
            @test launch_ranges(run(h)) == [1:2]
            @test launch_ranges(run(reshape(h, :, 256))) == [1:2]
            @test launch_ranges(resized()) == [1:1, 2:2]
            @test launch_ranges(whole(g)) == [1:2]
            @test launch_ranges(whole(reshape(g, 64, 256))) == [1:2]
        end
    finally
    end
    # A statement's destination is none of the operands of its product,
    # through whichever array. A fused function computes such a stage into an
    # array that it keeps.
    square = host_array(BFloat16, 64, 64)
    other = host_array(BFloat16, 64, 64)
    @test_throws "or a `reshape` of one" mul!(reshape(square, 64, 64), other, square)
    # Whether the contents are defined is so of the buffer: of an array and
    # its `reshape`s together, whenever they were made and whichever of them
    # is stored into.
    broken = host_array(Float32, 64, 64)
    early = reshape(broken, 64 * 64)
    IRON.undefine!(broken, "it was never stored")
    late = reshape(broken, 32, 128)
    @test_throws "no defined contents" IRON.check_defined(early)
    @test_throws "no defined contents" IRON.check_defined(late)
    fill!(late, 0)
    @test broken.shared.undefined === early.shared.undefined === late.shared.undefined === nothing
    IRON.undefine!(early, "its launch failed")
    @test broken.shared.undefined == "its launch failed"
    @test host_array(Float32, 64, 64).shared.undefined === nothing
end

@testset "functions looked up by several tasks" begin
    # Tasks that plan at the same time look up the world ages of their
    # functions together, and all find the same.
    W, x = host_array(BFloat16, 64, 128), host_array(BFloat16, 128, 256)
    scaled(i) = first(fuse(Broadcast.instantiate(Broadcast.broadcasted(*, MatMul(W, x), 1 + i))))
    functions = [scaled(i) for i in 1:200]
    @test allunique(f.key for f in functions)
    empty!(IRON.FUSED_WORLDS)
    worlds = fetch.(
        [
            Threads.@spawn [IRON.fused_world(f) for f in $order]
                for order in (functions, reverse(functions), functions[[101:200; 1:100]], functions, reverse(functions), functions)
        ]
    )
    @test worlds[1] == IRON.fused_world.(functions) == reverse(worlds[2])
    @test all(w -> Set(w) == Set(worlds[1]), worlds)
end

function root_tile!(a::Tile{Float32, Tuple{16}}, o::Tile{Float32, Tuple{32}})
    x = vload(Vec{16, Float32}, a, 1)
    vstore!(IRON.inverse_sqrt(x), o, 1)
    vstore!(x * IRON.inverse_sqrt(x), o, 17)
    return nothing
end

@testset "layer normalization" begin
    mean(x; dims = :) = sum(x; dims) ./ (dims === (:) ? length(x) : size(x, dims))
    mean(f, x) = sum(f, x) / length(x)
    x = randn(Float32, 128, 5) .* 3.0f0 .+ 1.0f0
    y = layernorm(x)
    @test size(y) == size(x) && eltype(y) === Float32
    m = mean(x; dims = 1)
    @test y ≈ (x .- m) ./ sqrt.(mean(abs2.(x .- m); dims = 1) .+ 1.0f-5)
    @test all(c -> abs(mean(c)) < 1.0e-5, eachcol(y)) && all(c -> isapprox(mean(abs2, c), 1; atol = 1.0e-4), eachcol(y))
    # The constant keeps a column of equal elements at zero.
    @test layernorm(fill(2.0f0, 16, 2)) == zeros(Float32, 16, 2)
    @test layernorm(x; eps = 1.0f0) ≈ (x .- m) ./ sqrt.(mean(abs2.(x .- m); dims = 1) .+ 1.0f0)
    @test IRON.inverse_sqrt(4.0f0) == 0.5f0
    @test (@fuse layernorm(x * x')) == layernorm(x * x')

    # Over a product of NPUArrays it is a function of the columns that the cores
    # compute: two sums of a column, the second of the squares of what the first
    # is taken from.
    W, h = host_array(BFloat16, 128, 64), host_array(BFloat16, 64, 256)
    lazy = layernorm(MatMul(W, h))
    @test lazy isa IRON.Unevaluated{Float32, 2} && size(lazy) == (128, 256)
    fused, _, arguments = fuse(lazy.broadcast)
    centered = "-(x, scaled(sum(x), 0.0078125f0))"
    @test string(fused) == "Epilogue(*($centered, normalizer(sum(squared($centered)), 0.0078125f0, 1.0f-5)))"
    @test isempty(arguments) && IRON.column_rows(fused) > 0 && IRON.result_eltype(fused, Float32) === Float32
    @test IRON.column_rows(fused) == 128

    # The reciprocal root is the core's instruction for it, and the root a
    # product with it: no square root and no division.
    fa, fo = ObjectFifo{Tile{Float32, Tuple{16}}}("a"), ObjectFifo{Tile{Float32, Tuple{32}}}("o")
    rt = Runtime()
    start!(rt, Worker(root_tile!, [consumer(fa), producer(fo)]))
    fill!(rt, producer(fa), 1)
    drain!(rt, consumer(fo), 2)
    mlir = generate_mlir(Program(npu2, rt, [Tile{Float32, Tuple{16}}, Tile{Float32, Tuple{32}}]))
    @test occursin("math.rsqrt", mlir) && !occursin("math.sqrt", mlir) && !occursin("arith.divf", mlir)

    # A column of more than 64 rows is normalized in a tile of up to 128, whose
    # code loops over the vectors of the column: the kernels of its launch.
    function normalized(M, N, T)
        a, b = host_array(BFloat16, M, 128), host_array(BFloat16, 128, N)
        lazy = layernorm(MatMul(a, b))
        f, product, args = fuse(T === Float32 ? lazy.broadcast : Broadcast.instantiate(Broadcast.broadcasted(T, lazy)))
        launch = only(IRON.launches_of([Statement(f, host_array(T, M, N), product, collect(Any, args))]))
        return [stage.kernel.f for stage in launch.tiles.stages]
    end
    for (M, N) in [(128, 64), (100, 16), (128, 1000)]
        @test normalized(M, N, BFloat16) == [IRON.fused_columns_parts!]
    end
    # 129 rows are more than a tile has: the columns go through a pass of
    # their own, whose result is of `Float32`, and storing it as `BFloat16`
    # is an error that says so. Which kernel computes the product is a matter of its estimate.
    kernels = normalized(144, 64, Float32)
    @test length(kernels) == 2 && last(kernels) === IRON.fused_column_pass!
    @test_throws "whole columns of 144 rows, more than a tile of the product holds (128), and such a result is stored as `Float32`, not as `BFloat16`" normalized(144, 64, BFloat16)
end

@testset "what tile kernels do not compute says why" begin
    planned(f; options...) = IRON.launches_of(IRON.Planning(; options = IRON.PlanOptions(; options...)), statements_of(f))
    kernels(f) = [stage.kernel.f for stage in only(planned(f)).tiles.stages]
    function soft(M, K, N, T)
        W, h, p = host_array(BFloat16, M, K), host_array(BFloat16, K, N), host_array(T, M, N)
        return () -> @fuse p .= NNlib.softmax(W * h; dims = 1)
    end
    function soft_sum(M, N)
        W, h, U, x = host_array(BFloat16, M, 64), host_array(BFloat16, 64, N), host_array(BFloat16, M, 32), host_array(BFloat16, 32, N)
        p = host_array(Float32, M, N)
        return () -> @fuse p .= NNlib.softmax(W * h .+ U * x; dims = 1)
    end
    # Columns of more rows than a tile of the product holds take a pass, in
    # the launch of the product.
    @test kernels(soft(2048, 512, 64, Float32)) == [IRON.fused_bands_parts!, IRON.fused_column_pass!]
    # The pass is a launch of its own where a core has no room for both
    # kernels: that of the product, with the stage and no statement, as the
    # statement is not computed after it, and that of the pass over the
    # array that both store.
    apart = planned(soft(4000, 512, 64, Float32))
    @test [l.statements for l in apart] == [1:0, 1:1] && [length(l.stages) for l in apart] == [1, 0]
    @test [[stage.kernel.f for stage in l.tiles.stages] for l in apart] == [[IRON.fused_bands_parts!], [IRON.fused_column_pass!]]
    @test apart[2].arrays == [apart[1].arrays[only(apart[1].stages).arrays[3]]] && isempty(apart[2].numbers)
    # And where one launch would wait for many more transfers than two: the
    # stages of a large batch.
    batch = soft(2048, 512, 4096, Float32)
    @test length(planned(batch)) == 2
    # The options set it either way.
    @test length(planned(batch; apart = false)) == 1
    @test length(planned(soft(2048, 512, 64, Float32); apart = true)) == 2
    # A stage with a pass apart shares no launch with the stages around it.
    function layers(M, N)
        W1, W2, x = host_array(BFloat16, 512, 512), host_array(BFloat16, M, 512), host_array(BFloat16, 512, N)
        h, p = host_array(BFloat16, 512, N), host_array(Float32, M, N)
        return () -> @fuse begin
            h .= BFloat16.(W1 * x)
            p .= NNlib.softmax(W2 * h; dims = 1)
        end
    end
    @test [l.statements for l in planned(layers(2048, 4096))] == [1:1, 2:1, 2:2]
    # Columns that the memory of a core has no room for.
    @test_throws r"does not compute this 5280 x 512 x 64 matrix product .* whole columns of 5280 rows, which a pass over the columns of the product computes in a launch of its own, and a core has room for columns of at most 5264 rows: a core of this tile design needs \d+ bytes of its 65536" planned(
        soft(5280, 512, 64, Float32)
    )
    @test length(planned(soft(5264, 512, 64, Float32))) == 2
    # A function of whole columns of more than 128 rows that is stored as `BFloat16`.
    @test kernels(soft(128, 64, 8, BFloat16)) == [IRON.fused_columns!]
    @test_throws "whole columns of 129 rows, more than a tile of the product holds (128), and such a result is stored as `Float32`, not as `BFloat16`: store it into an array of `Float32`" planned(
        soft(129, 64, 8, BFloat16)
    )
    # A sum of products under a function of columns of more than 128 rows.
    @test kernels(soft_sum(128, 8)) == [IRON.fused_sum_columns!]
    @test_throws "sum of 2 matrix products of `BFloat16` and `BFloat16` with its function: the function of a sum of products is one of whole columns of 129 rows, and a tile holds at most 128" planned(
        soft_sum(129, 8)
    )
end

@testset "sums of products" begin
    d, N = 128, 16
    unit, x, G, P, bo = host_array(BFloat16, d, d), host_array(BFloat16, d, N), host_array(BFloat16, d, 512),
        host_array(BFloat16, 512, N), host_array(BFloat16, d)
    sum2 = MatMul(unit, x) + MatMul(G, P)
    @test sum2 isa MatMul{Float32} && size(sum2) == (d, N)
    @test sum2.a === unit && sum2.b === x && all(sum2.more .=== [G, P])
    @test isempty(MatMul(unit, x).more)
    @test IRON.producer_shape(sum2) == (d, d, N, 512) && IRON.producer_shape(MatMul(unit, x)) == (d, d, N)
    three = sum2 + MatMul(unit, x)
    @test length(three.more) == 4 && IRON.producer_shape(three) == (d, d, N, 512, d)
    @test IRON.same_product(sum2, MatMul(unit, x) + MatMul(G, P)) && !IRON.same_product(sum2, MatMul(unit, x))
    @test occursin("1 more added", sprint(show, MIME"text/plain"(), sum2))
    @test_throws DimensionMismatch MatMul(unit, x) + MatMul(G, host_array(BFloat16, 512, 32))
    @test_throws "BFloat16 matrices that are stored as such" MatMul(host_array(Int8, 64, 64), host_array(Int8, 64, 64)) +
        MatMul(host_array(Int8, 64, 64), host_array(Int8, 64, 64))

    # Broadcast addition of products is the sum, and whatever else is added is
    # the function of it.
    out = host_array(BFloat16, d, N)
    statements = statements_of() do
        @fuse out .= BFloat16.(unit * x .+ G * P .+ bo)
    end
    s = only(statements)
    @test string(s.fused) == "Epilogue(BFloat16(+(x, a1)))" && all(s.more .=== [G, P])
    # On the host it is the sum.
    A, B, C, D = randn(Float32, 8, 4), randn(Float32, 4, 3), randn(Float32, 8, 2), randn(Float32, 2, 3)
    @test (@fuse A * B .+ C * D) == A * B .+ C * D

    # A stage knows the operands of the terms and their sizes.
    info = only(only(IRON.launches_of(statements)).stages)
    @test length(info.more) == 2 && info.terms == [512]

    # Stages of one launch have each their own number of columns.
    wide = host_array(BFloat16, d, 64)
    P4, K4, Q4, mask = host_array(BFloat16, d, 64), host_array(BFloat16, d, d), host_array(BFloat16, 512, N), host_array(BFloat16, d, 64)
    statements = statements_of() do
        @fuse begin
            P4 .= BFloat16.(K4 * reshape(Q4, d, 4N) .+ unit * mask)
            out .= BFloat16.(unit * x .+ G * reshape(P4, 512, N) .+ bo)
        end
    end
    @test length(IRON.launches_of(statements)) == 1

    # A design has 16 host buffers: more terms than that are an error for one
    # product, and several products are then several launches.
    function summed(terms)
        many = MatMul(unit, x)
        for _ in 2:terms
            many = many + MatMul(host_array(BFloat16, d, d), host_array(BFloat16, d, N))
        end
        fused, product, arguments = fuse(Broadcast.instantiate(Broadcast.broadcasted(BFloat16, many)))
        return IRON.launches_of([Statement(fused, host_array(BFloat16, d, N), product, collect(Any, arguments))])
    end
    @test [stage.kernel.f for stage in only(summed(7)).tiles.stages] == [IRON.fused_sum_columns!]
    @test_throws "sum of 8 matrix products of `BFloat16` and `BFloat16` with its function: a launch takes at most 15 arrays" summed(8)
    # Each of these sums brings two arrays, and a launch has the buffers for
    # six of them: the seventh starts another launch, which reads what the
    # first stored.
    weights = [host_array(BFloat16, d, d) for _ in 1:8]
    results = [host_array(BFloat16, d, N) for _ in 1:8]
    statements = statements_of() do
        head, rest = (results[1], weights[1]), Tuple(zip(results[2:8], weights[2:8]))
        @fuse begin
            head[1] .= BFloat16.(unit * x .+ head[2] * x)
            foldl(rest; init = head[1]) do before, (result, weight)
                result .= BFloat16.(unit * before .+ weight * before)
                result
            end
        end
    end
    scheduled = IRON.launches_of(statements)
    @test [launch.statements for launch in scheduled] == [1:6, 7:8]
    @test all(launch -> length(launch.arrays) + 1 <= IRON.HOST_BUFFERS, scheduled)
    sixth = findfirst(x -> x === results[6], first(IRON.run_slots(statements)))
    @test sixth in scheduled[1].arrays && sixth in scheduled[2].arrays
end

# `test/fuse_pass.jl` has the designs of fused functions.
@testset "the dry run of a shared design" begin
    d, N = 128, 16
    T = BFloat16
    unit, x, z, q, h, out = host_array(T, d, d), host_array(T, d, N), host_array(T, d, N), host_array(T, 4d, N),
        host_array(T, 4d, N), host_array(T, d, N)
    Wq, bq, W1, W2, c2 = host_array(T, 4d, d), host_array(T, 4d), host_array(T, 4d, d), host_array(T, d, 4d), host_array(T, d)
    logits, Wout = host_array(Float32, 95, N), host_array(T, 95, d)
    first!() = @fuse begin
        z .= T.(layernorm(unit * x))
        q .= T.(Wq * z .+ bq)
    end
    second!() = @fuse begin
        h .= T.(relu.(W1 * z))
        out .= T.(unit * x .+ W2 * h .+ c2)
        logits .= Wout * out
    end
    # A build that is not run: these tests are of what is asked of one.
    unbuilt = nothing
    fails(err) = _ -> throw(err)
    IRON.empty_plans!()

    # A design is made by a dry run: the launches are recorded and not run, and
    # what they were to store cannot be read until the dry run is over.
    IRON.undefine!(z, "not stored yet")
    design = IRON.SharedDesign(; compiling = unbuilt) do
        @test IRON.SCOPE[].design === nothing && IRON.dry_run()
        first!()
        @test_throws "dry run for an `IRON.SharedDesign`" IRON.check_defined(q)
        @test_throws "dry run for an `IRON.SharedDesign`" IRON.check_defined(z)
        IRON.check_defined(x)
        second!()
        @test_throws "is in another's" IRON.SharedDesign(first!; compiling = unbuilt)
    end
    @test IRON.SCOPE[].instead === nothing && q.shared.undefined === nothing && z.shared.undefined == "not stored yet"
    IRON.undefine!(z, nothing)
    IRON.undefine!(z, nothing)
    @test IRON.SCOPE[].design === nothing && IRON.shared_mode(IRON.SCOPE[]) === nothing
    # A second dry run adds to a design, in a new one.
    doubled!() = @fuse q .= T.(2.0f0 .* (Wq * z))
    more = IRON.SharedDesign(() -> (first!(); doubled!()), design; compiling = unbuilt)
    @test more.id == design.id + 1 && issubset(design.tiles.ids, more.tiles.ids) && more.tiles.ids != design.tiles.ids
    twin = IRON.SharedDesign(() -> (first!(); second!()); compiling = unbuilt)
    @test twin.id != design.id && twin.tiles.ids == design.tiles.ids
    @test fieldnames(IRON.SharedDesign) == (:id, :tiles)
    # How the dry run groups its products into launches does not matter.
    apart = IRON.SharedDesign(; compiling = unbuilt) do
        @fuse z .= T.(layernorm(unit * x))
        @fuse q .= T.(Wq * z .+ bq)
        second!()
    end
    @test apart.tiles.ids == design.tiles.ids

    IRON.shared(design; strict = true) do
        @test IRON.SCOPE[].strict
        # A scope in a strict one is strict unless it says otherwise.
        IRON.shared(() -> @test(IRON.SCOPE[].strict), twin)
        IRON.shared(() -> @test(!IRON.SCOPE[].strict), twin; strict = false)
    end
    @test !IRON.SCOPE[].strict
    IRON.empty_plans!()

    IRON.empty_plans!()

    # An error in the dry run leaves the arrays as they were, whether or not
    # an `@fuse` expression in it had collected products.
    @test all(a -> a.shared.undefined === nothing, (z, q, h, out))
    @test !IRON.dry_run()
    @test_throws "stop" IRON.SharedDesign(; compiling = unbuilt) do
        @test IRON.dry_run()
        first!()
        @fuse begin
            out .= T.(unit * x)
            z .= T.(unit * x)
            error("stop")
        end
    end
    @test !IRON.dry_run() && all(a -> a.shared.undefined === nothing, (z, q, h, out))
    # Tasks started in the dry run record as well, and the dry run waits for
    # them. One that reaches a product after the dry run has ended fails, and
    # the product's destination is as it was.
    busy = IRON.SharedDesign(; compiling = unbuilt) do
        foreach(wait, [Threads.@spawn(foreach(_ -> first!(), 1:200)) for _ in 1:4])
    end
    @test busy.tiles.ids == IRON.SharedDesign(first!; compiling = unbuilt).tiles.ids
    go = Base.Event()
    late = Ref{Task}()
    IRON.SharedDesign(; compiling = unbuilt) do
        first!()
        late[] = Threads.@spawn (wait(go); second!())
    end
    notify(go)
    failure = try
        fetch(late[])
    catch err
        sprint(showerror, err.task.exception)
    end
    @test occursin("after the dry run had ended", failure)
    # Nobody may look at that error: what the task was to store cannot be
    # read, and for it the dry run is over.
    @test all(a -> a.shared.undefined === nothing, (z, q))
    @test all(a -> occursin("after the dry run had", a.shared.undefined), (h, out, logits))
    foreach(a -> IRON.undefine!(a, nothing), (h, out, logits))
    closed = IRON.DryRun{Vector{IRON.Statement}}()
    @atomic closed.closed = true
    Base.ScopedValues.with(IRON.SCOPE => IRON.LaunchScope(; instead = closed)) do
        @test !IRON.dry_run()
        @test_throws "after the dry run had ended" mul!(h, W1, z)
        # An `@fuse` expression that fails there leaves what it collected
        # undefined, as outside a dry run.
        @test_throws "stop" @fuse (out .= T.(unit * x); error("stop"))
    end
    @test occursin("after the dry run had", h.shared.undefined) && occursin("threw an error first", out.shared.undefined)
    foreach(a -> IRON.undefine!(a, nothing), (h, out))

    IRON.empty_plans!()
end

# A function of a kind of a shared design, defined again below.
shared_scale(x) = 2.0f0 * x

@testset "another definition under a shared design" begin
    T = BFloat16
    W, x, y, z = host_array(T, 64, 64), host_array(T, 64, 16), host_array(T, 64, 16), host_array(T, 64, 16)
    scaled!() = @fuse y .= T.(shared_scale.(W * x))
    plain!() = @fuse z .= T.(relu.(W * x))
    design = IRON.SharedDesign(() -> (scaled!(); plain!()); compiling = nothing)
    @eval shared_scale(x) = 3.0f0 * x
    @eval shared_scale(x) = 2.0f0 * x
    # A design of tile kernels has the kernel of that function made again, and
    # its launches stay on it.
    let
        tiles = Base.invokelatest(() -> IRON.SharedDesign(() -> (scaled!(); plain!()); compiling = nothing))
        function kernels_of(f)
            launch = only(IRON.shared(() -> IRON.launches_of(statements_of(f)), tiles))
            return map(s -> IRON.kernel_identity(s.kernel), launch.tiles.stages)
        end
        old = Base.invokelatest(() -> map(kernels_of, (scaled!, plain!)))
        mode = Base.invokelatest(() -> IRON.shared(() -> IRON.shared_mode(IRON.SCOPE[]), tiles))
        @eval shared_scale(x) = 3.0f0 * x
        new = Base.invokelatest(() -> map(kernels_of, (scaled!, plain!)))
        # Both functions are in the one kernel of the design.
        @test old[1] == old[2] && new[1] == new[2] && old[1] != new[1]
        @test map(IRON.kernel_identity, tiles.tiles.design) == new[1] && length(tiles.tiles.kernels) == 2
        @test Base.invokelatest(() -> IRON.shared(() -> IRON.shared_mode(IRON.SCOPE[]), tiles)) != mode
        # A design that adds to this one has the function as it is now.
        more = Base.invokelatest(() -> IRON.SharedDesign(() -> plain!(), tiles; compiling = nothing))
        @test more.tiles.ids == tiles.tiles.ids
        @eval shared_scale(x) = 2.0f0 * x
    end
end

@testset "one kernel for the stages of a shared design" begin
    T = BFloat16
    N = Dict(n => (x = host_array(T, 512, n), y = host_array(T, 1536, n), z = host_array(T, 512, n), u = host_array(T, 128, n)) for n in (16, 64, 128, 256))
    W1, b1, W2, c2, D = host_array(T, 1536, 512), host_array(T, 1536), host_array(T, 512, 1536), host_array(T, 512), host_array(T, 512, 512)
    W3 = host_array(T, 128, 512)
    biased!(a) = @fuse a.y .= T.(relu.(W1 * a.x .+ b1))
    plain!(a) = @fuse a.u .= T.(tanh.(W3 * a.x))
    scaled!(a, s) = @fuse a.u .= T.(s .* (W3 * a.x))
    added!(a) = @fuse a.z .= T.(D * a.x .+ W2 * a.y .+ c2)
    # Over rows, where all kernels can be, and over columns.
    for rows in (true, false)
        IRON.with_options(; tiles = IRON.TileOptions(; rows)) do
            design = IRON.SharedDesign(; compiling = nothing) do
                biased!(N[16]); plain!(N[16]); scaled!(N[16], 2.0f0); added!(N[16])
            end
            # Four stages on two kernels: one for a product, one for a sum of two.
            @test length(design.tiles.kernels) == 4 && length(design.tiles.design) == 2
            @test all(k -> IRON.written_kernel(k.f) === IRON.fused_shared!, design.tiles.design)
            stage_of(f) = only(only(IRON.shared(() -> IRON.launches_of(statements_of(f)), design)).tiles.stages)
            ids = map(IRON.kernel_identity, design.tiles.design)
            program(stage) = get(IRON.SAME_PROGRAM, IRON.kernel_identity(stage.kernel), IRON.kernel_identity(stage.kernel))
            for (n, a) in N
                stages = map(stage_of, (() -> biased!(a), () -> plain!(a), () -> scaled!(a, 2.0f0), () -> added!(a)))
                @test all(s -> program(s) in ids, stages)
                @test program(stages[1]) == program(stages[2]) == program(stages[3]) != program(stages[4])
                # The number of its function is the last integer of a launch.
                @test sort([last(s.integers) for s in stages[1:3]]) == [1, 2, 3]
                # The tiles that a core has of the columns make up all of them.
                for s in stages
                    tm, tn, held, forms, (over_bands, step) = IRON.kernel_tiles(s.kernel)
                    blocks = s.integers[1]
                    @test s.integers[2] * IRON.CORE_ROWS == step <= held * IRON.CORE_ROWS
                    @test tn * step * (over_bands ? blocks : s.grid[2]) == n
                end
            end
            @test IRON.over_rows(design.tiles.design, IRON.TileOptions(; rows)) == rows
            # Launches whose stages are the same kernel on arrays of the same sizes, with another
            # function each, are different plans: a plan sends the number of one function.
            function plan_key(f)
                arrays, launches = IRON.shared(() -> (statements = statements_of(f); (first(IRON.run_slots(statements)), IRON.launches_of(statements))), design)
                launch = only(launches)
                return IRON.shared(() -> IRON.plan_key(IRON.Planning(IRON.SCOPE[]), launch.tiles, IRON.NPUArray[arrays[launch.arrays]...]), design)
            end
            plans = map(plan_key, (() -> plain!(N[16]), () -> scaled!(N[16], 2.0f0), () -> scaled!(N[16], 3.0f0)))
            @test plans[1] != plans[2] == plans[3]
            @test plans[1][[2; 4:end]] == plans[2][[2; 4:end]]
            # Tile kernels also take a sum of products along 512 and 200, which no other design does.
            V, v = host_array(T, 512, 200), host_array(T, 200, 16)
            uneven!(a) = @fuse a.z .= T.(D * a.x .+ V * v .+ c2)
            @test length(IRON.SharedDesign(() -> uneven!(N[16]); compiling = nothing).tiles.kernels) == 1
            # The cores of a row are sent the same `x` over rows, which has the columns in blocks.
            many = (x = host_array(T, 512, 2048), y = host_array(T, 1536, 2048))
            rows && @test first(last(IRON.kernel_tiles(stage_of(() -> biased!(many)).kernel)))
            # More columns are more tiles for a core.
            @test last(last(IRON.kernel_tiles(stage_of(() -> biased!(N[16])).kernel))) == IRON.CORE_ROWS
            @test last(last(IRON.kernel_tiles(stage_of(() -> biased!(N[128])).kernel))) > IRON.CORE_ROWS
            # What a function has no argument for is sent as zeros of the size of the stage.
            launch = only(IRON.shared(() -> IRON.launches_of(statements_of(() -> plain!(N[16]))), design))
            @test any(p -> p isa IRON.UnusedArgument && first(p.size) == 128, launch.tiles.packed)
            rows && return
            # Many groups of columns are three transfers each, that of the results first, and what a
            # column is sent again for every band is one transfer that repeats.
            tiles = IRON.kernels_design(design.tiles.design; options = IRON.TileOptions(; rows))
            function transfers(f, sizes)
                stage = stage_of(f)
                plan = IRON.plan_launch(stage.kernel; sizes, stage.grid, stage.integers)
                of = Dict(a => b for (b, a) in enumerate(stage.kernel.arrays))
                launch = IRON.StageLaunch(findfirst(==(program(stage)), ids), plan, of, Dict(a => 0 for a in keys(of)))
                lengths = fill(IRON.header_layout(tiles, 1).length, IRON.TILE_BUFFERS)
                foreach(((b, size),) -> lengths[b] = prod(size), enumerate(sizes))
                shims = Dict(string(name, c) => c - 1 for name in ("own_in", "shared_in", "out_out") for c in 1:8)
                sequence = IRON.launch_program(tiles, [launch], lengths, Type[fill(T, IRON.TILE_BUFFERS)...]; stack = IRON.bank_stack(tiles), shims).runtime.sequence
                @test waits_in_order(sequence)
                return stage, filter(op -> op isa IRON.Transfer && endswith(op.endpoint.fifo.name, "1"), sequence)
            end
            stage, found = transfers(() -> biased!(many), ((1536, 2048), (1536, 512), (512, 2048), (1536,)))
            groups = stage.integers[1] * 3
            @test length(found) == 1 + 3 * groups && found[2].endpoint.fifo.name == "out_out1"
            tall = (W = host_array(T, 2048, 512), b = host_array(T, 2048), y = host_array(T, 2048, 16))
            _, found = transfers(() -> (@fuse tall.y .= T.(relu.(tall.W * N[16].x .+ tall.b))), ((2048, 16), (2048, 512), (512, 16), (2048,)))
            @test length(found) == 4 && [t.repeat for t in found if t.endpoint.fifo.name == "own_in1"] == [1, 4]
        end
    end
end

@testset "kernels that are the same program" begin
    first_tile(y, x, tiles) = (IRON.NPUTile.store(y, (IRON.NPUTile.bid(1),), IRON.NPUTile.load(x, (IRON.NPUTile.bid(1),), (64,)) .+ 1.0f0); nothing)
    next_tile(y, x, tiles) = (IRON.NPUTile.store(y, (IRON.NPUTile.bid(1),), IRON.NPUTile.load(x, (IRON.NPUTile.bid(1) + 1,), (64,)) .+ 1.0f0); nothing)
    other_sum(y, x, tiles) = (IRON.NPUTile.store(y, (IRON.NPUTile.bid(1),), IRON.NPUTile.load(x, (IRON.NPUTile.bid(1),), (64,)) .+ 2.0f0); nothing)
    kernel(f, tiles) = IRON.tile_kernel(f, Tuple{IRON.NPUTile.TileArray{Float32, 1}, IRON.NPUTile.TileArray{Float32, 1}, typeof(IRON.Constant(tiles))})
    @test IRON.same_core_code(kernel(first_tile, 1), kernel(first_tile, 2))
    @test IRON.same_core_code(kernel(first_tile, 1), kernel(next_tile, 1))
    @test !IRON.same_core_code(kernel(first_tile, 1), kernel(other_sum, 1))
    # Launches of two of them on the same arrays move other tiles, and are not kept under one key.
    arrays = IRON.NPUArray[host_array(Float32, 256), host_array(Float32, 512)]
    stages = [IRON.TileStage[IRON.TileStage(kernel(f, 1), (4,), Int[], [1, 2])] for f in (first_tile, next_tile)]
    @test allequal(s -> IRON.stages_key(s, arrays), stages)
    @test !allequal(s -> IRON.launch_key(s, arrays, false), stages)
end
