# Tests for matrix products of `NPUArray`s: the `@fuse` rewrite, fused functions,
# the layout of products on the array and the staged design. None of them needs the
# toolchain or an NPU: the arrays have no device buffer behind them, and the checks
# are on expressions, layouts and the generated MLIR.

using IRON: Statement, launch_stages, MatMulStage, MatMul, Epilogue, unevaluated, nargs, fuse, lazy_product,
    fuse_products, row_layout, column_layout, inner_layout,
    inner_layouts, narrowing, pack_arguments!
using IRON: QuantizedMatrix, chunk_columns, chunk_rows, chunked, unchunked, stored_size,
    chunk_storage, chunk_values, operand_family, acctype, core_bytes, write_arguments!

# A product as it is queued, and the layouts of a launch of such statements,
# which read them as the stages of their IR.
statement(fused, c, a, b, arguments) = Statement(fused, c, MatMul(a, b), collect(Any, arguments))
launch_layout(statements; kwargs...) = IRON.launch_layout(launch_stages(statements); kwargs...)
generic_layout(statements) = IRON.generic_layout(launch_stages(statements))
is_staged(statements) = IRON.is_staged(launch_stages(statements))

import NNlib
using NNlib: relu

host_array(::Type{T}, dims...) where {T} = NPUArray{T, length(dims)}(nothing, zeros(T, dims...))

# The statements that `f()` queues, as a `@fuse` expression around it collects
# them, without running them.
function queued(f)
    storage = task_local_storage()
    storage[IRON.PENDING_KEY] = Statement[]
    try
        f()
        return copy(storage[IRON.PENDING_KEY])
    finally
        delete!(storage, IRON.PENDING_KEY)
    end
end
launch_ranges(statements) = [launch.statements for launch in last(IRON.schedule(statements))]
# What the designs of products do where tile kernels do something else,
# whatever the session's switch says.
on_old_designs(f) = Base.ScopedValues.with(f, IRON.ON_TILES => false)
# Whether tile kernels run every launch of `statements`.
on_tiles_only(statements) =
    Base.ScopedValues.with(() -> all(launch -> launch.tiles !== nothing, last(IRON.schedule(statements))), IRON.ON_TILES => true)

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
    if IRON.FUSE_PASS[]
        # Compiled on its own, the function cannot assign a variable that
        # Julia keeps in a box for the code around it.
        @test_throws "assigns the variable `h`, which the code around it has too" captured()
    else
        @test captured() == (a * relu.(a * b), relu.(a * b))
    end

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
    # and `relu` for vectors, four vectors to a column.
    let A = Tile{Float32, Tuple{64, 64, 1}}, E = Tile{BFloat16, Tuple{64, 4, 1}}
        ir = RegionIR.IR(RegionIR.JuliaInfo, Any[Nothing, A, A, E, Int])
        builder = RegionIR.Builder(ir)
        acc, out, ev, j = RegionIR.arguments(ir, RegionIR.ROOT)[2:end]
        IRON.column_code!(builder, fused, A, A, E, acc, out, ev, j, Val(64), Float32)
        RegionIR.return!(builder, RegionIR.Literal(nothing))
        RegionIR.verify(ir; profile = :single_exit)
        kinds = RegionIR.Kind[]
        called = Any[]
        RegionIR.walk(ir) do op
            push!(kinds, RegionIR.kind(ir, op))
            RegionIR.kind(ir, op) in (k"julia.call", k"julia.invoke") && push!(called, something(RegionIR.callee(ir, op)))
        end
        @test !any(k -> startswith(string(k), "npu.") || startswith(string(k), "scf."), kinds)
        @test count(==(IRON.vload), called) == 8 && count(==(IRON.vstore!), called) == 4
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
    # Its bits take the place of two elements of the column of an argument, the
    # low half first.
    column = zeros(BFloat16, 6)
    IRON.float32_bits!(column, 6.0f0)
    @test reinterpret(Float32, column) == fill(6.0f0, 3)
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
    @test_throws "`exp10` cannot be fused" fuse(lazy(exp10, p))
    # Float32 lanes have a product and a quotient, made of BFloat16 multiplies.
    @test string(fuse(lazy(*, p, 2.0f0))[1]) == "Epilogue(*(x, a1))"
    @test string(fuse(lazy(/, p, bias))[1]) == "Epilogue(/(x, a1))"
    # Without a product there is nothing to fuse into, and no loop on the host.
    @test_throws "runs on the NPU only under `@fuse`" relu.(bias)
    @test_throws "runs on the NPU only under `@fuse`" bias .+ other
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
        statement(nothing, h1, W1, x, NPUArray[]), statement(nothing, h2, W2, h1, NPUArray[]),
        statement(nothing, logits, W3, h2, NPUArray[]),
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
    @test IRON.run_key(ops) == IRON.run_key(copy(ops))
    @test IRON.run_key(ops) != IRON.run_key(ops[[1, 3]])

    # Float32 results alone are accumulated in place, in tiles of their own type.
    c = host_array(Float32, 512, 1024)
    layout, padded = launch_layout([statement(nothing, c, W2, h1, NPUArray[])])
    @test only(layout.stages).tilerows == 64 && only(padded).c === nothing

    # Layers of other heights share the launch's tiles: on fewer columns, and in
    # blocks that overlap where the height is not a multiple of the tile's.
    narrow, small = host_array(BFloat16, 256, 1024), host_array(BFloat16, 100, 1024)
    Wn, Ws = host_array(BFloat16, 256, 512), host_array(BFloat16, 100, 256)
    layout, padded = launch_layout(
        [ops[1], statement(nothing, narrow, Wn, h1, NPUArray[]), statement(nothing, small, Ws, narrow, NPUArray[])]
    )
    @test [(s.M, s.bands, s.cols, s.tilerows) for s in layout.stages] == [(512, 1, 8, 64), (256, 1, 4, 64), (100, 1, 2, 64)]
    @test all(p -> p.a === p.b === p.c === nothing, padded)
    @test row_layout(256, 16:16:64) == (bands = 1, cols = 8, tilerows = 32)
    layout, padded = launch_layout([statement(nothing, host_array(Float32, 300, 1000), host_array(BFloat16, 300, 784), host_array(BFloat16, 784, 1000), NPUArray[])])
    @test (layout.m, layout.n, layout.rows) == (48, 50, 4)
    @test only(layout.stages).M == 300 && only(padded) == (a = nothing, b = nothing, c = nothing, intermediate = nothing, blockrows = 300, mc = 48)

    # What cannot share a launch: a result that the next product would read from
    # a padded copy, other numbers of columns, other element types.
    odd = host_array(BFloat16, 33, 1024)
    Wo, Wn = host_array(BFloat16, 33, 512), host_array(BFloat16, 512, 33)
    @test launch_layout([statement(nothing, odd, Wo, h1, NPUArray[])])[2][1].c == (48, 1024)
    @test launch_layout([statement(nothing, odd, Wo, h1, NPUArray[]), statement(nothing, h2, Wn, odd, NPUArray[])]) === nothing
    @test launch_layout([ops[1], statement(nothing, host_array(Float32, 512, 512), W2, W2, NPUArray[])]) === nothing
    i8 = host_array(Int8, 64, 64)
    @test launch_layout([ops[1], statement(nothing, host_array(Int32, 64, 64), i8, i8, NPUArray[])]) === nothing
    @test_throws "stored as Float32" launch_layout([statement(nothing, host_array(Int32, 512, 1024), W2, h1, NPUArray[])])
    square = host_array(BFloat16, 33, 33)
    @test_throws "both operands" launch_layout([statement(nothing, host_array(Float32, 33, 33), square, square, NPUArray[])])
    # A plain `Int8` product has a design with a buffer for each operand; a
    # matrix that is both is one buffer, of a staged design.
    i8, j8 = host_array(Int8, 128, 128), host_array(Int8, 128, 128)
    @test !is_staged([statement(nothing, host_array(Int32, 128, 128), i8, j8, NPUArray[])])
    squared = [statement(nothing, host_array(Int32, 128, 128), i8, i8, NPUArray[])]
    @test is_staged(squared)
    layout, padded = launch_layout(squared)
    @test only(layout.stages).a == only(layout.stages).b == 1 && only(layout.stages).c == 2
    @test only(padded).a === only(padded).b === only(padded).c === nothing
end

@testset "staged matmul design" begin
    hidden = epilogue_of(x -> unevaluated.(BFloat16.(relu.(x .+ host_array(BFloat16, 64)))))
    output = epilogue_of(x -> unevaluated.(x .+ host_array(BFloat16, 64)))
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
    @test string(fused) == "Epilogue(exp(x))" && IRON.result_eltype(fused, Float32) === Float32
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
    using IRON: Unevaluated, ColumnReduction,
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
    layout, _ = launch_layout([soft(10)])
    @test (only(layout.stages).bands, only(layout.stages).cols, only(layout.stages).tilerows) == (1, 1, 16)
    layout, _ = launch_layout([soft(100 - 36)])
    @test (only(layout.stages).bands, only(layout.stages).cols, only(layout.stages).tilerows) == (1, 1, 64)
    hidden = statement(narrowed_product(), host_array(BFloat16, 128, 256), host_array(BFloat16, 128, 128), h, NPUArray[])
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
    wide = epilogue_of(x -> unevaluated.(x ./ sum(x; dims = 1)); M = 40)
    @test_throws "of the 32 rows of its tile" matmul_program(
        BFloat16, [MatMulStage(; M = 32, bands = 1, cols = 1, tilerows = 32, K = 128, N = 256, fused = wide, out = Float32, a = 1, b = 2, c = 3)]; m = 32,
    )
    @test_throws "of the 32 rows of its tile" matmul_program(
        BFloat16, [MatMulStage(; M = 64, bands = 2, cols = 1, tilerows = 32, K = 128, N = 256, fused = epilogue_of(x -> unevaluated.(x ./ sum(x; dims = 1)); M = 32), out = Float32, a = 1, b = 2, c = 3)]; m = 32,
    )
end

@testset "functions of columns longer than a tile" begin
    using NNlib: softmax
    using IRON: ColumnPass, ColumnStage, split_columns, stage_code, access_pattern, positions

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
    @test string(elements) == "Epilogue(+(x, a1))" && nargs(elements) == 1 && !reduces_columns(elements)
    soft_of(M) = epilogue_of(softmax; M)
    @test string(columns) == string(soft_of(1000)) && nargs(columns) == 0 && IRON.column_rows(columns) == 1000
    @test split_columns(soft_of(100)) === (nothing, soft_of(100))
    @test IRON.reduction_function.(Ref(columns), IRON.reductions(columns)) == [max, +]
    outside = epilogue_of(x -> unevaluated.(softmax(x) .+ host_array(BFloat16, 100)); M = 100)
    @test_throws "takes 2 different functions" split_columns(outside)
    # Numbers after the first reduction would be arguments of the pass.
    scaled = epilogue_of(x -> unevaluated.(softmax(unevaluated.(x .+ host_array(BFloat16, 1000))) .* BFloat16(2)); M = 1000)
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
    @test only(layout.stages).fused === elements && only(layout.stages).columns.fused === columns
    @test only(padded).c == (1024, 1024) && launch_layout([soft(4096)])[2][1].c === nothing
    # Next to other layers, in their launch.
    hidden = statement(narrowed_product(), host_array(BFloat16, 128, 1024), host_array(BFloat16, 128, 128), h, NPUArray[])
    layout, _ = launch_layout([hidden, soft(1000)])
    @test layout.stages[1].columns === nothing && layout.stages[2].columns.block == 1024
    @test_throws "stored as Float32; this one is a product of BFloat16 stored as BFloat16" launch_layout(
        [soft(100; O = BFloat16, expression = x -> IRON.Unevaluated(Broadcast.broadcasted(BFloat16, softmax(x))))]
    )
    @test_throws "takes 2 different functions" launch_layout([soft(100; expression = x -> IRON.Unevaluated(Broadcast.broadcasted(+, softmax(x), host_array(BFloat16, 100))))])

    # What a core does: with its columns whole, every reduction and the result
    # from one block; otherwise a block per step, and the padding passed over.
    calls(ex, f) = ex isa Expr ? (ex.head === :call && ex.args[1] === f) + sum(a -> calls(a, f), ex.args; init = 0) : 0
    F = typeof(IRON.hole(soft_of(100)))
    whole = stage_code(ColumnStage{2, 4, 4, 1, 128, 16, 100, F}, false)
    @test (calls(whole, :take_block!), calls(whole, :reduce_block!), calls(whole, :store_block!)) == (1, 2, 1)
    @test occursin("Val(100)", string(whole))
    # The exponentials are computed once where the core holds the columns: kept
    # by the reduction that sums them, and scaled for the result.
    @test IRON.keeps_operand(soft_of(100)) && count("Val(true)", string(whole)) == 2
    @test !IRON.keeps_operand(epilogue_of(x -> unevaluated.(x .- maximum(x; dims = 1)); M = 100))
    @test !IRON.keeps_operand(epilogue_of(x -> unevaluated.(x .+ softmax(x)); M = 100))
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
        pass = ColumnPass(; fused = soft_of(M), rows = M, block, columns = q, cols, out = 4)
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
    pass(; kwargs...) = ColumnPass(; fused = soft_of(100), rows = 100, block = 128, columns = 4, cols = 1, out = 4, kwargs...)
    @test_throws "at most 1023 rows; got 1024 of 2048" matmul_program(
        BFloat16, [MatMulStage(; M = 4096, bands = 8, cols = 8, tilerows = 32, K = 64, N = 1024, out = Float32, a = 1, b = 2, c = 3, columns = pass(; block = 1024, columns = 2, cols = 8))],
    )
    @test_throws "blocks of 256 x 4" matmul_program(BFloat16, [stage(; columns = pass(; block = 256))]; n = 16)
    @test_throws "uses columns of the array that its product does" matmul_program(BFloat16, [stage(; columns = pass(; cols = 2))]; n = 16)
    @test_throws "has the 200 rows" matmul_program(BFloat16, [stage(; columns = pass(; rows = 200))]; n = 16)
    @test_throws "takes no arguments and has one or two reductions" matmul_program(
        BFloat16, [stage(; columns = pass(; fused = epilogue_of(x -> unevaluated.(x .+ host_array(BFloat16, 64)))))]; n = 16,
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
    # What identifies a statement is taken when it is queued.
    activated = epilogue_of(x -> unevaluated.(BFloat16.(activation.(x))))
    key() = Base.invokelatest(() -> IRON.run_key([statement(activated, c, a, b, NPUArray[])]))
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
    overlaid_key() = Base.invokelatest(() -> IRON.run_key([statement(overlaid, result_array, a, b, NPUArray[])]))
    first_overlaid = overlaid_key()
    @test overlaid_key() == first_overlaid
    @eval Base.Experimental.@overlay IRON.IRONMethodTable overlaid_helper(x::Vec{16, Float32}) = x + x
    @test overlaid_key() != first_overlaid
    # A launch that differs in a number the cores take at run time is the same.
    p = MatMul(a, b)
    function scaled(x)
        f, _, args = Base.invokelatest(fuse, Broadcast.broadcasted(*, p, x))
        return Base.invokelatest(IRON.run_key, [statement(f, host_array(Float32, 64, 64), a, b, args)])
    end
    @test scaled(BFloat16(0.5)) == scaled(BFloat16(3)) && scaled(0.5f0) == scaled(3.0f0)
    # So is one that differs in a `Float64`, which is taken as a `Float32`; an integer is compiled in.
    @test scaled(0.5) == scaled(3.0) == scaled(3.0f0)
    @test scaled(1) != scaled(3)
    # Forgetting the plans forgets what was looked up for them.
    @test !isempty(IRON.FUSED_WORLDS)
    IRON.empty_plans!()
    @test isempty(IRON.FUSED_WORLDS) && isempty(IRON.PLANS)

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
end

@testset "one reading of SHAPE_GENERIC a run" begin
    @test IRON.shape_generic() == IRON.SHAPE_GENERIC[]
    saved = IRON.SHAPE_GENERIC[]
    try
        for at_start in (true, false)
            Base.ScopedValues.with(IRON.RUN_SHAPE_GENERIC => at_start) do
                IRON.SHAPE_GENERIC[] = !at_start
                @test IRON.shape_generic() == at_start
            end
            @test IRON.shape_generic() == !at_start
        end
        # A run keeps what it read when it started, in the keys of its
        # schedule too.
        W, x, y = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64), host_array(Float32, 64, 64)
        products = [statement(nothing, y, W, x, NPUArray[])]
        empty!(IRON.SCHEDULES)
        IRON.SHAPE_GENERIC[] = false
        Base.ScopedValues.with(IRON.RUN_SHAPE_GENERIC => true) do
            IRON.schedule(products)
        end
        @test only(keys(IRON.SCHEDULES))[1] === true
    finally
        IRON.SHAPE_GENERIC[] = saved
        empty!(IRON.SCHEDULES)
    end
end

@testset "plans and designs made by several tasks" begin
    # Tasks that ask for the same entry while it is made get the one that is
    # made, once; a task that asks for another does not wait for it; and what
    # is found there takes no making.
    table, made = Dict{Any, Any}(), Threads.Atomic{Int}(0)
    started, release = Channel{Nothing}(1), Channel{Nothing}(1)
    function slow()
        Threads.atomic_add!(made, 1)
        put!(started, nothing)
        take!(release)
        return :slow
    end
    # A task that is to finish without waiting for what the test holds back:
    # one that waits anyway fails its test here and does not hang the tests.
    finishes(task) = timedwait(() -> istaskdone(task), 60) === :ok
    builders = [Threads.@spawn IRON.once!(slow, table, :design) for _ in 1:4]
    take!(started)
    @test !any(istaskdone, builders)
    # `PLANS_LOCK` is free while the design is built.
    another = Threads.@spawn IRON.once!(() -> :other, table, :another)
    @test finishes(another) && fetch(another) === :other
    @test trylock(IRON.PLANS_LOCK)
    unlock(IRON.PLANS_LOCK)
    put!(release, nothing)
    @test all(finishes, builders) && all(t -> fetch(t) === :slow, builders)
    @test made[] == 1
    @test table == Dict(:design => :slow, :another => :other)
    @test IRON.once!(() -> error("made again"), table, :design) === :slow
    @test isempty(IRON.MAKING)
    # What is not kept is made again, and an error leaves nothing behind.
    @test IRON.once!(() -> nothing, table, :none; keep = !isnothing) === nothing
    @test !haskey(table, :none)
    @test_throws "no design" IRON.once!(() -> error("no design"), table, :failed)
    @test IRON.once!(() -> :now, table, :failed) === :now
    @test isempty(IRON.MAKING)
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
    @test timedwait(() -> IRON.MAKING[(objectid(table), :again)].tasks == 2, 60) === :ok
    put!(fail, nothing)
    @test finishes(failed) && failed.result isa ErrorException
    # The waiting task builds now, while a third asks.
    @test timedwait(() -> isready(retrying), 60) === :ok
    take!(retrying)
    late = Threads.@spawn IRON.once!(() -> build(retrying, retry, :third), table, :again)
    @test timedwait(() -> IRON.MAKING[(objectid(table), :again)].tasks == 2, 60) === :ok
    @test !istaskdone(late) && builds[] == 2
    put!(retry, nothing)
    @test finishes(waiting) && fetch(waiting) === :second
    @test finishes(late) && fetch(late) === :second
    @test builds[] == 2 && most[] == 1 && table[:again] === :second
    @test isempty(IRON.MAKING)

    # A launch that has its plan takes it without `PLANS_LOCK`, which another
    # task may hold.
    W, x, y = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64), host_array(Float32, 64, 64)
    launch = only(last(IRON.schedule([statement(nothing, y, W, x, NPUArray[])])))
    launch.plan[] = :planned
    held, done = Channel{Nothing}(1), Channel{Nothing}(1)
    holder = Threads.@spawn @lock IRON.PLANS_LOCK (put!(held, nothing); take!(done))
    take!(held)
    planning = Threads.@spawn IRON.plan!(launch)
    @test finishes(planning) && fetch(planning) === :planned
    put!(done, nothing)
    wait(holder)
    @test isassigned(launch.plan) && launch.plan[] === :planned
    @test !isassigned(IRON.PlanSlot())
    @test_throws UndefRefError IRON.PlanSlot()[]
    empty!(IRON.SCHEDULES)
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
    @test_throws "outermost function" IRON.fused_matmul!(host_array(Int8, 64, 256), nothing, MatMul(W, x), ())
    @test_throws "computes Int32 values" IRON.fused_matmul!(
        host_array(Int32, 64, 256), fuse(Broadcast.broadcasted(Float32, MatMul(W, x)))[1], MatMul(W, x), (),
    )
    # Julia's numbers are `Int64`, and so would be the results.
    @test_throws "computes Int64: a number in it is an `Int32`" IRON.fused_matmul!(
        host_array(Int32, 64, 256), fuse(Broadcast.broadcasted(+, MatMul(W, x), 7))[1], MatMul(W, x), (),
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
    op(c, a, b, f = nothing, args = NPUArray[]) = statement(f, c, a, b, args)
    quantized(O, M, K, N) = op(
        host_array(O, M, N), host_array(Int8, M, K), host_array(Int8, K, N),
        (O === Int8 ? (fused, [host_array(Int32, M)]) : (nothing, NPUArray[]))...,
    )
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
        Int8, [stage(; fused = epilogue_of(x -> unevaluated.(x .+ host_array(Int32, 64) .+ host_array(Int32, 64) .+ host_array(Int32, 64)); T = Int8), arguments = 4)]; k = 16, n = 32, rows = 2,
    )

    # A fused function shifts the product right with `>>`: its 16 `Int32` lanes
    # fill a register. There is no `>>>` to fuse.
    quartered = epilogue_of(p -> unevaluated.(shift_round_saturate.(Int8, quarter.(p), 3)); T = Int8)
    @test string(quartered) == "Epilogue(shift_round_saturate(Int8, quarter(x), 3))"
    mlir = generate_mlir(matmul_program(Int8, [stage(; fused = epilogue_of(p -> unevaluated.(quarter.(p)); T = Int8))]; k = 16, n = 32, rows = 2))
    @test count(r"arith\.shrsi %\w+, %\w+ : vector<16xi32>", mlir) == 4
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
            @test IRON.stack_shortfall(log) == (given = 7808, needed = 8384)
            write(log, "nothing of the kind\n")
            @test IRON.stack_shortfall(log) === nothing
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
            op = statement(fused, host_array(O, 10, 256), W, x, arguments)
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
        layout, padded = launch_layout([statement(fused, host_array(Float32, 100, 256), host_array(E4, 100, 512), x, arguments)])
        @test layout.a === E4 && only(layout.stages).columns isa IRON.ColumnPass
        @test only(padded).intermediate !== nothing
        for (W, B) in ((quantized(MX{F6}, 100, 512), x), (host_array(BFloat16, 100, 512), host_array(E4, 512, 256)))
            fused, product, arguments = fuse(NNlib.softmax(IRON.unevaluated.(MatMul(W, B) .+ host_array(BFloat16, 100)); dims = 1).broadcast)
            @test_throws "its pass uses B's FIFO" launch_layout([statement(fused, host_array(Float32, 100, 256), W, B, arguments)])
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
        layout, padded = launch_layout([statement(nothing, c, host_array(E4, 512, 784), x, NPUArray[])])
        @test (layout.m, layout.k, layout.n, layout.rows, layout.a, layout.b) == (64, 64, 64, 4, E4, BFloat16)
        @test only(padded).a === only(padded).b === only(padded).c === nothing
        layout, padded = launch_layout(
            [statement(nothing, host_array(Float32, 100, 30), host_array(E4, 100, 70), host_array(BFloat16, 70, 30), NPUArray[])]
        )
        @test layout.m == 32 && only(layout.stages).M == 100 && only(layout.stages).K == 72
        @test only(padded).a == (100, 72) && only(padded).b == (72, 30)
        layout, padded = launch_layout(
            [statement(nothing, host_array(Float32, 48, 64), host_array(E4, 48, 64), host_array(BFloat16, 64, 64), NPUArray[])]
        )
        @test layout.m == 32 && only(layout.stages).tilerows == 32 && only(padded).a === nothing

        # Chunks are used as they are stored: bands of 64 rows, one per core, and
        # the other operand and the result padded to them.
        for T in kinds
            layout, padded = launch_layout([statement(nothing, c, quantized(T, 512, 784), x, NPUArray[])])
            @test (layout.m, layout.k, layout.n, layout.a) == (64, 64, 64, T)
            @test only(padded).a === only(padded).b === only(padded).c === nothing
            s = only(layout.stages)
            @test (s.M, s.bands, s.cols, s.tilerows, s.K, s.N) == (512, 1, 8, 64, 784, 1024)

            small = statement(nothing, host_array(Float32, 100, 30), quantized(T, 100, 70), host_array(BFloat16, 70, 30), NPUArray[])
            layout, padded = launch_layout([small])
            s = only(layout.stages)
            K = stored_size(T, (100, 70))[2]
            # With the last band stored as the last rows, the bands are blocks
            # that overlap and the result is written where it is.
            rows = IRON.end_aligned(T, 100) ? 100 : 128
            @test IRON.end_aligned(T, 100) == (T <: Packed) && IRON.end_aligned(T, 96)
            @test (s.M, s.bands, s.cols, s.tilerows, s.K, s.N) == (rows, 1, 2, 64, K, 30)
            @test only(padded) == (
                a = nothing, b = (K, 30), c = rows == 100 ? nothing : (128, 30), intermediate = nothing,
                blockrows = 100, mc = 64,
            )

            # As B, its columns are those of the design, in tiles of whole chunks.
            other = statement(nothing, host_array(Float32, 30, 70), host_array(BFloat16, 30, 100), quantized(T, 100, 70), NPUArray[])
            layout, padded = launch_layout([other])
            s = only(layout.stages)
            @test (layout.b, s.K, s.N) == (T, rows, K) && layout.n % chunk_columns(T, 64) == 0
            # The last band is then the last tile along K, which overlaps.
            @test only(padded).a == (rows == 100 ? nothing : (30, 128)) && only(padded).b === nothing && only(padded).c == (30, K)
        end
        # 9 bands take two passes over the array.
        layout, _ = launch_layout(
            [statement(nothing, host_array(Float32, 576, 64), quantized(Packed{F4}, 576, 128), host_array(BFloat16, 128, 64), NPUArray[])]
        )
        @test (only(layout.stages).bands, only(layout.stages).cols) == (2, 5)
        @test_throws "be a multiple of 64" launch_layout(
            [statement(nothing, host_array(Float32, 64, 64), quantized(Packed{F4}, 64, 100), quantized(Packed{F4}, 100, 64), NPUArray[])]
        )

        # The layers of an MLP with weights in low precision are one launch: the
        # last layer's 10 rows are the first of a band.
        for T in (E4, kinds...)
            weights(M, K) = T === E4 ? host_array(E4, M, K) : quantized(T, M, K)
            h1, h2 = host_array(BFloat16, 512, 1024), host_array(BFloat16, 512, 1024)
            ops = [
                statement(nothing, h1, weights(512, 784), x, NPUArray[]), statement(nothing, h2, weights(512, 512), h1, NPUArray[]),
                statement(nothing, host_array(Float32, 10, 1024), weights(10, 512), h2, NPUArray[]),
            ]
            layout, padded = launch_layout(ops)
            # Tiles that are decoded as they are, without chunks, are whole runs of
            # 32 codes.
            @test [(s.M, s.cols, s.tilerows, s.K, s.out) for s in layout.stages] ==
                [(512, 8, 64, 784, BFloat16), (512, 8, 64, 512, BFloat16), (64, 1, T === E4 ? 32 : 16, 512, Float32)]
            @test all(p -> p.b === p.c === nothing, padded[1:2]) && padded[3].c == (32, 1024)
            @test IRON.run_key(ops) != IRON.run_key([statement(nothing, h1, host_array(BFloat16, 512, 784), x, NPUArray[]); ops[2:3]])
        end
        # Weights of different kinds do not share a launch's FIFOs.
        h = host_array(BFloat16, 512, 1024)
        @test launch_layout(
            [statement(nothing, h, quantized(MX{E4}, 512, 784), x, NPUArray[]), statement(nothing, c, host_array(BFloat16, 512, 512), h, NPUArray[])]
        ) === nothing
    end

    @testset "design" begin
        hidden = epilogue_of(x -> unevaluated.(BFloat16.(relu.(x .+ host_array(BFloat16, 64)))))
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

        # The bands of an A in chunks are blocks of rows like any others, and
        # those of a B in chunks tiles along K.
        program = matmul_program(BFloat16, [stage(; M = 100, bands = 1, cols = 2)]; a = Packed{F4})
        @test program.argtypes[[1, 3]] == [Tile{Packed{F4}, Tuple{64, 144}}, Tile{Float32, Tuple{100, 256}}]
        program = matmul_program(BFloat16, [stage(; K = 100)]; n = 16, b = Packed{F4})
        @test program.argtypes[1:2] == [Tile{BFloat16, Tuple{128, 100}}, Tile{Packed{F4}, Tuple{64, 256}}]
        @test_throws "K a multiple of 16" matmul_program(BFloat16, [stage(; K = 136)]; a = MX{E4})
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
    ops = [statement(nothing, first, square, square, NPUArray[]), statement(nothing, second, W, x, NPUArray[])]
    # What a launch of `statements` checks and marks before it runs.
    define_results!(statements) = IRON.define_results!(launch_stages(statements), Base.first(IRON.run_slots(statements)))
    # The designs of products refuse a square product of 33 rows, for which
    # tile kernels have a kernel.
    on_old_designs(() -> @test_throws "both operands" IRON.run_statements!(ops))
    @test on_tiles_only(ops)
    for c in (first, second)
        @test occursin("did not complete", c.undefined)
        @test_throws "no defined contents" Array(c)
        @test_throws "no defined contents" @allowscalar c[1]
        @test_throws "no defined contents" copyto!(zeros(Float32, size(c)), c)
        @test_throws "no defined contents" IRON.check_defined(c)
    end
    # A product that stores into such an array before another reads it in the
    # same launch defines it.
    h = host_array(BFloat16, 64, 64)
    h.undefined = "test"
    define_results!([statement(nothing, h, W, x, NPUArray[]), statement(nothing, host_array(Float32, 64, 64), W, h, NPUArray[])])
    @test h.undefined === nothing
    # Under `@fuse`, the products of the expression are run when it ends.
    # The designs of `src/linalg` refuse a matrix that is both operands where
    # it is not whole tiles; tile kernels compute it (see `test/npu.jl`).
    c = host_array(Float32, 33, 33)
    if !IRON.ON_TILES[]
        @test_throws "both operands" @fuse c .= square * square
        @test_throws "no defined contents" Array(c)
    end
    # Storing into all of an array defines it again.
    fill!(first, 1)
    @test first.undefined === nothing && Array(first) == ones(Float32, 33, 33)
    copyto!(second, zeros(Float32, 64, 64))
    @test second.undefined === nothing && Array(second) == zeros(Float32, 64, 64)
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
        op = statement(fused, c, W, x, arguments)
        gathered = IRON.Staged(0, host_array(T, M, k), M, M)
        layout, _ = launch_layout([op])
        IRON.gather_arguments!(gathered, collect(Any, arguments), only(launch_stages([op])), layout, only(layout.stages))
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
        statement(fused, c, W, h, arguments)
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
    # What shares a launch is worked out once for a kind of run of ops: the same
    # layers of other arrays are found again, and those connected differently
    # are not.
    # A shape-generic design has all three in one launch.
    launches(statements) = [launch.statements for launch in last(IRON.schedule(statements))]
    @test launches(ops) == [1:3]
    # Without the shape-generic design, which is on again whatever happens.
    IRON.SHAPE_GENERIC[] = false
    try
        if IRON.ON_TILES[]
            # Tile kernels are no design of a kind that holds three arguments at
            # most: the layers stay one launch without the shape-generic design.
            @test launches(ops) == [1:3]
        else
            kinds = length(IRON.SCHEDULES)
            @test launches(ops) == [1:1, 2:3] && length(IRON.SCHEDULES) == kinds + 1
            # The launches know their arrays among those of the run, and their stages
            # know theirs among those of the launch.
            arrays, numbers, (first_launch, second_launch) = IRON.schedule(ops)
            @test isempty(numbers) && all(splat(===), zip(arrays, (W1, x, b1, b2, b3, h1, W2, h2, W3, y)))
            @test first_launch.arrays == [1, 2, 6, 3, 4, 5] && second_launch.arrays == [7, 6, 8, 9, 10, 3, 4]
            @test [(s.arrays, s.arguments) for s in second_launch.stages] == [((1, 2, 3), [6]), ((4, 3, 5), [7])]
            again = [
                layer(host_array(Int8, 512, N), W1, x, p -> bc(shift_round_saturate, Int8, bc(-, bc(+, p, b1, b2), b3), 7)),
                ops[2], ops[3],
            ]
            @test launches(again) == [1:1, 2:3] && length(IRON.SCHEDULES) == kinds + 2
            again[2] = layer(h2, W2, again[1].dest, p -> bc(shift_round_saturate, Int8, bc(+, p, b1), 7))
            @test last(IRON.schedule(again)) === last(IRON.schedule(ops)) && length(IRON.SCHEDULES) == kinds + 2
            # A function's arguments are gathered before the launch, so that one that
            # an earlier product stores takes the product a launch of its own.
            v = host_array(Int32, 512, 1)
            dependent = [
                statement(nothing, v, W2, host_array(Int8, 512, 1), Any[]),
                layer(h2, W2, h1, p -> bc(shift_round_saturate, Int8, bc(+, p, v), 7)),
            ]
            @test launches(dependent) == [1:1, 2:2]
        end
    finally
        IRON.SHAPE_GENERIC[] = true
    end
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
    @test string(fused) == "Epilogue(relu(+(x, a1)))" && IRON.result_eltype(fused, Float32) === Float32
    @test IRON.result_eltype(epilogue_of(x -> unevaluated.(relu.(x)); T = Int8), Int32) === Int32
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

@testset "storing into another element type" begin
    # A destination of another element type than the expression's stores the
    # conversion, which is recorded as if it were written: the cores compute it.
    W, x, b = host_array(BFloat16, 64, 128), host_array(BFloat16, 128, 256), host_array(BFloat16, 64)
    h, c = host_array(BFloat16, 64, 256), host_array(Float32, 64, 256)
    written = only(queued(() -> @fuse h .= BFloat16.(relu.(W * x .+ b))))
    plain = only(queued(() -> @fuse h .= BFloat16.(W * x)))
    @test string(plain.fused) == "Epilogue(BFloat16(x))" && plain.fused === narrowed_product()
    for (statements, fused) in (
            queued(() -> @fuse h .= relu.(W * x .+ b)) => written.fused,
            queued(() -> @fuse h .= W * x) => plain.fused,
            queued(() -> mul!(h, W, x)) => plain.fused,
        )
        statement = only(statements)
        @test statement.fused === fused && statement.dest === h
        @test IRON.result_eltype(statement.fused, Float32) === BFloat16
        # The run is IR that the verifier accepts, of one launch.
        @test launch_ranges(statements) == [1:1]
        @test only(only(last(IRON.schedule(statements))).stages).out === BFloat16
    end
    # A destination of the expression's own element type stores it as it is,
    # and one of `Float32` widens what was narrowed.
    @test only(queued(() -> @fuse c .= W * x)).fused === nothing
    @test only(queued(() -> mul!(c, W, x))).fused === nothing
    widened = only(queued(() -> @fuse c .= BFloat16.(relu.(W * x .+ b))))
    @test IRON.result_eltype(widened.fused, Float32) === Float32 && launch_ranges([widened]) == [1:1]
    # In a run, the next product reads what was stored converted.
    W2, h2 = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 256)
    both = queued() do
        @fuse begin
            h .= relu.(W * x .+ b)
            h2 .= W2 * h
        end
    end
    @test launch_ranges(both) == [1:2]
    # What has no conversion in the cores is an error where it is written.
    A, B = host_array(Int8, 64, 128), host_array(Int8, 128, 256)
    @test_throws "stored as Int32, or as Int8" queued(() -> @fuse host_array(Int8, 64, 256) .= A * B)
    @test_throws "are not stored into an array of BFloat16" queued(() -> @fuse h .= A * B)
    @test only(queued(() -> @fuse host_array(Int32, 64, 256) .= A * B)).fused === nothing
end

@testset "launches without a shape-generic design" begin
    # The three layers of this network share a launch on a shape-generic
    # design, and no design made for their sizes takes more than one of them.
    N = 1000
    x = host_array(Int8, 784, N)
    W = [host_array(Int8, o, i) for (o, i) in ((300, 784), (100, 300), (10, 100))]
    b = [host_array(Int32, o) for o in (300, 100, 10)]
    h1, h2, y = host_array(Int8, 300, N), host_array(Int8, 100, N), host_array(Int8, 10, N)
    statements = queued() do
        @fuse begin
            h1 .= shift_round_saturate.(Int8, relu.(W[1] * x .+ b[1]), 7)
            h2 .= shift_round_saturate.(Int8, relu.(W[2] * h1 .+ b[2]), 7)
            y .= shift_round_saturate.(Int8, W[3] * h2 .+ b[3], 7)
        end
    end
    saved = copy(IRON.GENERIC_DESIGNS)
    try
        empty!(IRON.GENERIC_DESIGNS)
        empty!(IRON.SCHEDULES)
        launch = only(last(IRON.schedule(statements)))
        @test launch.statements == 1:3
        @test IRON.launch_layout(launch.stages) === nothing
        @test all(i -> IRON.launch_layout(launch.stages[i:i]) !== nothing, 1:3)
        # Its design turns out not to fit the cores, which is what
        # `generic_design` then holds for its kind. The launch has no plan, the
        # schedules are forgotten, and the run is scheduled again without that
        # design: the first two layers on the shape-generic design of two, the
        # last one alone.
        layout = first(IRON.generic_layout(launch.stages))
        kind = IRON.generic_kind(layout; cols = IRON.generic_cols(layout.stages), header = IRON.buffers(layout) + 1)
        IRON.GENERIC_DESIGNS[kind] = nothing
        plans = length(IRON.PLANS)
        @test IRON.plan!(launch) === nothing && !isassigned(launch.plan)
        @test isempty(IRON.SCHEDULES) && length(IRON.PLANS) == plans
        # Tile kernels need no such design, and keep the layers together.
        @test launch_ranges(statements) == (IRON.ON_TILES[] ? [1:3] : [1:2, 3:3])
        # Without the design of those two either, the last two share one.
        pair = first(last(IRON.schedule(statements)))
        layout = first(IRON.generic_layout(pair.stages))
        kind = IRON.generic_kind(layout; cols = IRON.generic_cols(layout.stages), header = IRON.buffers(layout) + 1)
        IRON.GENERIC_DESIGNS[kind] = nothing
        @test IRON.plan!(pair) === nothing
        @test launch_ranges(statements) == (IRON.ON_TILES[] ? [1:3] : [1:1, 2:3])
    finally
        empty!(IRON.GENERIC_DESIGNS)
        merge!(IRON.GENERIC_DESIGNS, saved)
        empty!(IRON.SCHEDULES)
    end
end

# States the designs of `src/linalg` and `src/nn` and the queue of statements.
Base.ScopedValues.@with IRON.ON_TILES => false IRON.FUSE_PASS => false @testset "launches of a run that share a design" begin
    # The layers of this network are a launch each. The first two differ in
    # the columns of cores they need and in nothing else that their design is
    # compiled for, so both are planned on the columns of the first: one
    # design for the two of them. The third is of another class.
    N = 1000
    x = host_array(BFloat16, 784, N)
    T = MX{Microfloats.Float6_E2M3FN}
    function quantized(M, K)
        rows, columns = stored_size(T, (M, K))
        data = host_array(T, rows ÷ 64 * chunk_rows(T, 64), columns ÷ chunk_columns(T, 64))
        return QuantizedMatrix{T}(data, (M, K))
    end
    W = [quantized(o, i) for (o, i) in ((300, 784), (100, 300), (10, 100))]
    b = [host_array(BFloat16, o) for o in (300, 100, 10)]
    h1, h2, y = host_array(BFloat16, 300, N), host_array(BFloat16, 100, N), host_array(BFloat16, 10, N)
    network = queued() do
        @fuse begin
            h1 .= BFloat16.(relu.(W[1] * x .+ b[1]))
            h2 .= BFloat16.(relu.(W[2] * h1 .+ b[2]))
            y .= BFloat16.(W[3] * h2 .+ b[3])
        end
    end
    try
        empty!(IRON.SCHEDULES)
        launches = last(IRON.schedule(network))
        @test [l.statements for l in launches] == [1:1, 2:2, 3:3]
        classes = [IRON.design_class(Val(:matmul), l.stages) for l in launches]
        @test last.(classes) == [8, 2, 1]
        @test isequal(first(classes[1]), first(classes[2])) && !isequal(first(classes[1]), first(classes[3]))
        @test [l.cols for l in launches] == [8, 8, 1]
        @test IRON.shared_columns([l.stages for l in reverse(launches)]) == [1, 8, 8]
        # A run of the second layer alone is planned on the columns it needs.
        second = queued(() -> @fuse h2 .= BFloat16.(relu.(W[2] * h1 .+ b[2])))
        @test only(last(IRON.schedule(second))).cols == 2
        # A launch on a design made for its sizes has no class.
        IRON.SHAPE_GENERIC[] = false
        @test all(l -> l.cols == 0, last(IRON.schedule(network)))
    finally
        IRON.SHAPE_GENERIC[] = true
        empty!(IRON.SCHEDULES)
    end
end

@testset "arrays of one buffer in a launch" begin
    reads_stale = IRON.reads_stale
    stage(arrays, arguments = Int[]; buffers = arrays, argument_buffers = arguments) = IRON.StageInfo(
        :matmul, nothing, (BFloat16, BFloat16), Float32, (64, 64, 64), arrays, arguments, buffers, argument_buffers,
    )
    none, direct = [Int[], Int[]], [false, false]
    # A stage reads what the one before it stored where it is: through the
    # array itself, or through a `reshape` of it (array 6 on the buffer of 3).
    chain = [stage((1, 2, 3)), stage((4, 3, 5))]
    aliased = [stage((1, 2, 3)), stage((4, 6, 5); buffers = (4, 3, 5))]
    @test !reads_stale(chain, none, direct)
    @test !reads_stale(aliased, none, direct)
    # What a launch stores and what it reads of what was there before it, for
    # the work it comes after: the last stage reads what the first one stored.
    @test IRON.launch_uses(chain, 5) == ([false, false, true, false, true], [true, true, false, true, false])
    @test IRON.launch_uses(aliased, 6) == ([false, false, true, false, true, false], [true, true, false, true, false, false])
    @test IRON.launch_uses([stage((1, 2, 1))], 2) == ([true, false], [true, true])
    # Not from a copy that the host makes before the launch.
    @test reads_stale(chain, [Int[], [3]], direct)
    @test reads_stale(aliased, [Int[], [6]], direct)
    @test !reads_stale(aliased, [Int[], [4]], direct)
    # Nor as an argument of its function, which is gathered before the launch.
    @test reads_stale([stage((1, 2, 3)), stage((4, 5, 6), [3])], none, direct)
    @test reads_stale([stage((1, 2, 3)), stage((4, 5, 6), [7]; argument_buffers = [3])], none, direct)
    @test !reads_stale([stage((1, 2, 3), [7]), stage((4, 5, 7))], none, direct)
    # A result that is in a stand-in until the launch is over is not read, or
    # stored over, through another array of its buffer.
    @test reads_stale(aliased, none, [true, false])
    @test !reads_stale(aliased, none, [false, true])
    @test reads_stale([stage((1, 2, 3)), stage((4, 5, 6); buffers = (4, 5, 3))], none, [true, false])
    @test !reads_stale([stage((1, 2, 3)), stage((4, 5, 6); buffers = (4, 5, 3))], none, [false, true])

    # Arrays are told apart by their buffers: a `reshape` is another array of
    # the same one, and the key of a run says which of its arrays share one.
    W1, X, W2 = host_array(BFloat16, 50, 64), host_array(BFloat16, 64, 256), host_array(BFloat16, 32, 50)
    h, y = host_array(BFloat16, 50, 256), host_array(Float32, 32, 256)
    @test IRON.same_buffer(h, reshape(h, :, 256)) && !IRON.same_buffer(h, host_array(BFloat16, 50, 256))
    run(second) = queued() do
        @fuse begin
            h .= W1 * X
            y .= W2 * second
        end
    end
    # One to the size that the array has is that array.
    @test last(IRON.run_slots(run(reshape(h, :, 256)))) == [1, 2, 3, 4, 5]
    @test IRON.run_key(run(reshape(h, :, 256))) != IRON.run_key(run(host_array(BFloat16, 50, 256)))
    @test IRON.run_key(run(reshape(h, :, 256))) == IRON.run_key(run(h))
    # One to another size is not.
    W3, y3 = host_array(BFloat16, 32, 25), host_array(Float32, 32, 512)
    resized() = queued() do
        @fuse begin
            h .= W1 * X
            y3 .= W3 * reshape(h, 25, 512)
        end
    end
    @test last(IRON.run_slots(resized())) == [1, 2, 3, 4, 3, 6]
    V1, V2, g = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 256)
    y64 = host_array(Float32, 64, 256)
    whole(second) = queued() do
        @fuse begin
            g .= V1 * X
            y64 .= V2 * second
        end
    end
    # The second product reads `h`, of 50 rows, from a padded stand-in, which
    # is filled before the launch: it is a launch of its own, whether it is
    # given `h` or a `reshape` of it.
    try
        empty!(IRON.SCHEDULES)
        on_old_designs() do
            @test launch_ranges(run(h)) == [1:1, 2:2]
            @test launch_ranges(run(reshape(h, :, 256))) == [1:1, 2:2]
            @test launch_ranges(resized()) == [1:1, 2:2]
            stages = launch_stages(resized())
            @test stages[2].arrays == (4, 5, 6) && stages[2].buffers == (4, 3, 6)
            @test IRON.launch_layout(stages) === nothing && IRON.generic_layout(stages) === nothing
            # Matrices of whole tiles are read where they are, and the two share a
            # launch: the cores read the buffer after they have written it.
            @test launch_ranges(whole(g)) == [1:2]
            @test launch_ranges(whole(reshape(g, 64, 256))) == [1:2]
        end
        # A launch of tile kernels has one stand-in for an array, which its
        # stages read and write one after the other: only a `reshape` of `h` to
        # another size, whose tiles are others, is read in a launch of its own.
        on_tile_kernels() do
            @test launch_ranges(run(h)) == [1:2]
            @test launch_ranges(run(reshape(h, :, 256))) == [1:2]
            @test launch_ranges(resized()) == [1:1, 2:2]
            @test launch_ranges(whole(g)) == [1:2]
            @test launch_ranges(whole(reshape(g, 64, 256))) == [1:2]
            @test all(launch -> launch.tiles !== nothing, last(IRON.schedule(whole(reshape(g, 64, 256)))))
        end
    finally
        empty!(IRON.SCHEDULES)
    end
    # A destination is none of the operands of its product, through whichever
    # array.
    square = host_array(BFloat16, 64, 64)
    @test_throws "or a `reshape` of one" queued(() -> @fuse reshape(square, 64, 64) .= BFloat16.(host_array(BFloat16, 64, 64) * square))
    # Whether the contents are defined is so of the buffer: of an array and
    # its `reshape`s together, whenever they were made and whichever of them
    # is stored into.
    broken = host_array(Float32, 64, 64)
    early = reshape(broken, 64 * 64)
    broken.undefined = "it was never stored"
    late = reshape(broken, 32, 128)
    @test_throws "no defined contents" IRON.check_defined(early)
    @test_throws "no defined contents" IRON.check_defined(late)
    fill!(late, 0)
    @test broken.undefined === early.undefined === late.undefined === nothing
    early.undefined = "its launch failed"
    @test broken.undefined == "its launch failed"
    IRON.define_results!([stage((1, 2, 3))], Any[square, square, late])
    @test broken.undefined === nothing
    @test host_array(Float32, 64, 64).undefined === nothing
    @test propertynames(broken) == (:bo, :data, :undefined)
    # The plan of a launch is the same whichever of its arrays share a buffer.
    @test IRON.stage_kind(stage((1, 2, 3); buffers = (1, 2, 1))) == IRON.stage_kind(stage((1, 2, 3)))
end

@testset "an error in a @fuse expression" begin
    # What the expression had queued does not run, and its destinations have
    # no defined contents; those of expressions that completed are untouched.
    W, x = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64)
    y, z, other = host_array(Float32, 64, 64), host_array(Float32, 64, 64), host_array(Float32, 64, 64)
    queued_before = Ref(0)
    @test_throws "thrown by the user" IRON.fusing() do
        mul!(y, W, x)
        mul!(z, W, x)
        queued_before[] = length(IRON.pending())
        error("thrown by the user")
    end
    @test queued_before[] == 2
    @test IRON.pending() === nothing
    for c in (y, z)
        @test occursin("threw an error first", c.undefined)
        @test_throws "no defined contents" Array(c)
    end
    @test other.undefined === nothing
    fill!(y, 0)
    @test Array(y) == zeros(Float32, 64, 64)
    # An expression inside another collects with it. What the inner one had
    # collected when it threw is not run, though the outer one catches the
    # error; what the outer one collected before and after is.
    a, b, c, d = (host_array(Float32, 64, 64) for _ in 1:4)
    left = IRON.fusing() do
        mul!(a, W, x)
        @test_throws "thrown inside" IRON.fusing() do
            mul!(b, W, x)
            mul!(c, W, x)
            error("thrown inside")
        end
        mul!(d, W, x)
        left = [s.dest for s in IRON.pending()]
        empty!(IRON.pending())
        left
    end
    @test length(left) == 2 && left[1] === a && left[2] === d
    @test a.undefined === d.undefined === nothing
    @test occursin("threw an error first", b.undefined) && occursin("threw an error first", c.undefined)
    # With nothing collected before, and when the queue was flushed inside.
    alone = IRON.fusing() do
        @test_throws "thrown inside" IRON.fusing(() -> (mul!(b, W, x); error("thrown inside")))
        length(IRON.pending())
    end
    @test alone == 0 && occursin("threw an error first", b.undefined)
    flushed = IRON.fusing() do
        mul!(a, W, x)
        @test_throws "thrown inside" IRON.fusing() do
            empty!(IRON.pending())      # what a flush leaves
            mul!(c, W, x)
            error("thrown inside")
        end
        length(IRON.pending())
    end
    @test flushed == 0 && occursin("threw an error first", c.undefined)
    # A run that cannot be laid out stores nothing, and what it was to store
    # says why: no launch of it failed. The designs of products cannot lay out
    # the square of a matrix of 50 rows, which tile kernels compute.
    e, f = host_array(Float32, 64, 64), host_array(Float32, 50, 50)
    Q = host_array(BFloat16, 50, 50)
    on_old_designs() do
        @test_throws "needs padding" IRON.fusing() do
            mul!(e, W, x)
            mul!(f, Q, Q)
        end
        @test occursin("the run of statements it is in failed with: IRON: ", e.undefined)
        @test occursin("needs padding", e.undefined) && !occursin("one before it", e.undefined)
    end
    @test on_tiles_only(queued(() -> (mul!(e, W, x); mul!(f, Q, Q))))
end

@testset "statements queued by several tasks" begin
    # Tasks that queue statements at the same time look up the world ages of
    # their functions together: each function is looked at once, and all of
    # them are found.
    W, x = host_array(BFloat16, 64, 128), host_array(BFloat16, 128, 256)
    scaled(i) = first(fuse(Broadcast.instantiate(Broadcast.broadcasted(*, MatMul(W, x), 1 + i))))
    functions = [scaled(i) for i in 1:200]
    @test allunique(f.key for f in functions)
    @lock IRON.FUSED_WORLDS_LOCK empty!(IRON.FUSED_WORLDS)
    kinds = fetch.(
        [
            Threads.@spawn [Statement(f, host_array(Float32, 64, 256), MatMul(W, x), Any[]).kind for f in $order]
                for order in (functions, reverse(functions), functions[[101:200; 1:100]], functions, reverse(functions), functions)
        ]
    )
    @test all(f -> haskey(IRON.FUSED_WORLDS, f.key), functions)
    world(f) = IRON.FUSED_WORLDS[f.key][2]
    @test [k[3] for k in kinds[1]] == world.(functions) == [k[3] for k in reverse(kinds[2])]
    @test all(k -> Set(k) == Set(kinds[1]), kinds)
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
    @test isempty(arguments) && IRON.reduces_columns(fused) && IRON.result_eltype(fused, Float32) === Float32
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
    # code loops over the vectors of the column.
    for (M, N) in [(128, 64), (100, 16), (128, 1000)]
        a, b = host_array(BFloat16, M, 128), host_array(BFloat16, 128, N)
        f, product, args = fuse(Broadcast.instantiate(Broadcast.broadcasted(BFloat16, layernorm(MatMul(a, b)))))
        stages = IRON.launch_stages([IRON.Statement(f, host_array(BFloat16, M, N), product, collect(Any, args))])
        layout, padded = IRON.generic_layout(stages)
        stage = only(layout.stages)
        @test (layout.m, stage.tilerows, stage.bands, stage.cols) == (cld(M, 16) * 16, cld(M, 16) * 16, 1, 1)
        @test layout.n <= IRON.TALL_WIDTH
    end
    a, b = host_array(BFloat16, 128, 128), host_array(BFloat16, 128, 64)
    f, product, args = fuse(Broadcast.instantiate(Broadcast.broadcasted(BFloat16, layernorm(MatMul(a, b)))))
    stages = IRON.launch_stages([IRON.Statement(f, host_array(BFloat16, 128, 64), product, collect(Any, args))])
    layout, _ = IRON.generic_layout(stages)
    mlir = generate_mlir(IRON.generic_program(layout; cols = 1, header = IRON.buffers(layout) + 1, canonical = true))
    @test occursin("scf.for", mlir) || occursin("affine.for", mlir) || occursin("cf.cond_br", mlir)
    # 129 rows are more than a tile has.
    a, b = host_array(BFloat16, 144, 128), host_array(BFloat16, 128, 64)
    f, product, args = fuse(Broadcast.instantiate(Broadcast.broadcasted(BFloat16, layernorm(MatMul(a, b)))))
    @test IRON.generic_layout(IRON.launch_stages([IRON.Statement(f, host_array(BFloat16, 144, 64), product, collect(Any, args))])) === nothing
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
    statements = queued() do
        @fuse out .= BFloat16.(unit * x .+ G * P .+ bo)
    end
    s = only(statements)
    @test string(s.fused) == "Epilogue(BFloat16(+(x, a1)))" && all(s.more .=== [G, P])
    @test s.kind[6] == (d, d, N, 512)
    # On the host it is the sum.
    A, B, C, D = randn(Float32, 8, 4), randn(Float32, 4, 3), randn(Float32, 8, 2), randn(Float32, 2, 3)
    @test (@fuse A * B .+ C * D) == A * B .+ C * D

    # The IR of the launch has the operands of the terms after the product's
    # own, and a stage knows them and their sizes.
    ir, launches = IRON.run_ir(statements)
    @test isempty(RegionIR.verify(ir))
    stage = only(IRON.launch_stages(statements))
    @test stage.size == (d, d, N) && stage.terms == [512] && length(stage.more) == 2
    @test allunique([stage.arrays..., stage.more...])

    # The layout uses the terms where they are, and the cores are told the tiles
    # of all terms as those of one product.
    layout, padded = IRON.generic_layout([stage])
    only_stage = only(layout.stages)
    @test only_stage.more == ((stage.more[1], stage.more[2], 512),)
    @test IRON.buffers(layout) == 6
    cols = IRON.generic_cols(layout.stages)
    headers = IRON.generic_headers(layout.stages; layout.k, layout.n, layout.rows, cols)
    @test headers[findfirst(==(:full), IRON.HEADER_FIELDS), 1] == (d + 512) ÷ layout.k
    program = IRON.generic_program(layout; cols, header = 7)
    @test length(program.argtypes) == 7
    a_parts = only(t for t in IRON.transfers(program.runtime) if t.endpoint.fifo.name == "a_in1").parts
    @test first.(a_parts) == [7, 6, stage.arrays[1], stage.more[1]]
    @test_throws "whole tiles" IRON.matmul_program(
        BFloat16, [MatMulStage(; M = 128, bands = 1, cols = 1, tilerows = 128, K = 128, N = 16, out = BFloat16, a = 1, b = 2, c = 3, more = ((4, 5, 100),))];
        m = 128, k = 64, n = 4, rows = 4, generic = IRON.GenericLayout(; cols = 1, header = 6),
    )

    # A term that is not whole tiles along the size its operands share, or a
    # product of fewer columns than a shape-generic design takes, is an error.
    short = host_array(BFloat16, d, 100)
    @test_throws "sum of matrix products" IRON.generic_layout(
        IRON.launch_stages(queued(() -> @fuse out .= BFloat16.(unit * x .+ short * host_array(BFloat16, 100, N))))
    )

    # Stages of one launch have each their own number of columns.
    wide = host_array(BFloat16, d, 64)
    P4, K4, Q4, mask = host_array(BFloat16, d, 64), host_array(BFloat16, d, d), host_array(BFloat16, 512, N), host_array(BFloat16, d, 64)
    statements = queued() do
        @fuse begin
            P4 .= BFloat16.(K4 * reshape(Q4, d, 4N) .+ unit * mask)
            out .= BFloat16.(unit * x .+ G * reshape(P4, 512, N) .+ bo)
        end
    end
    ir, launches = IRON.run_ir(statements)
    @test length(launches) == 1
    layout, _ = IRON.generic_layout(IRON.launch_stages(statements))
    @test [s.N for s in layout.stages] == [64, 16] && layout.n == 4
    headers = IRON.generic_headers(layout.stages; layout.k, layout.n, layout.rows, cols = 1)
    @test headers[findfirst(==(:groups), IRON.HEADER_FIELDS), :] == [4, 1]

    # A design has 16 host buffers: more terms than that are an error for one
    # product, and several products are then several launches.
    many = MatMul(unit, x)
    for _ in 1:7
        many = many + MatMul(host_array(BFloat16, d, d), host_array(BFloat16, d, N))
    end
    @test_throws "host buffers" IRON.generic_layout(
        IRON.launch_stages(queued(() -> IRON.fused_matmul!(out, nothing, many, NPUArray[])))
    )
    # Each of these sums brings two arrays, and a launch has the buffers for
    # six of them: the seventh starts another launch, which reads what the
    # first stored.
    weights = [host_array(BFloat16, d, d) for _ in 1:8]
    results = [host_array(BFloat16, d, N) for _ in 1:8]
    statements = queued() do
        @fuse begin
            results[1] .= BFloat16.(unit * x .+ weights[1] * x)
            for i in 2:8
                results[i] .= BFloat16.(unit * results[i - 1] .+ weights[i] * results[i - 1])
            end
        end
    end
    _, _, scheduled = IRON.schedule(statements)
    @test [launch.statements for launch in scheduled] == [1:6, 7:8]
    @test all(launch -> length(launch.arrays) + 1 <= IRON.HOST_BUFFERS, scheduled)
    sixth = findfirst(x -> x === results[6], first(IRON.run_slots(statements)))
    @test sixth in scheduled[1].arrays && sixth in scheduled[2].arrays
end

# States the designs of `src/linalg` and `src/nn` and the queue of statements.
Base.ScopedValues.@with IRON.ON_TILES => false IRON.FUSE_PASS => false @testset "shared designs" begin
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
    stages(f) = IRON.launch_stages(queued(f))
    # A build that is not run: these tests are of what is asked of one.
    unbuilt = nothing
    fails(err) = _ -> throw(err)
    forms() = count(key -> key isa Tuple && first(key) === :shared, collect(keys(IRON.GENERIC_DESIGNS)))
    IRON.empty_plans!()

    # A design is made by a dry run: the launches are recorded and not run, and
    # what they were to store cannot be read until the dry run is over.
    z.undefined = "not stored yet"
    design = IRON.SharedDesign(; compiling = unbuilt) do
        @test IRON.SHARED[] === nothing && IRON.DRY_RUN[] !== nothing
        first!()
        @test_throws "dry run for an `IRON.SharedDesign`" IRON.check_defined(q)
        @test_throws "dry run for an `IRON.SharedDesign`" IRON.check_defined(z)
        IRON.check_defined(x)
        second!()
        @test_throws "is in another's" IRON.SharedDesign(first!; compiling = unbuilt)
    end
    @test IRON.DRY_RUN[] === nothing && q.undefined === nothing && z.undefined == "not stored yet"
    z.undefined = nothing
    # A layer normalization, a product with a bias (twice), one with a `relu`
    # and one stored as `Float32`. The first needs tiles of 128 rows.
    @test length(design.kinds) == 4 && design.rows == 128 && !design.draft && !design.remainder
    @test [IRON.kind_rows(k) for k in design.kinds] == [128, 128, 128, 16]
    @test design.kinds[4].parameters[1:2] == Core.svec(Nothing, Float32)
    @test occursin("4 kinds", sprint(show, design)) && occursin("128 rows", sprint(show, design))
    @test IRON.SHARED[] === nothing && IRON.shared_mode() === nothing
    # A second dry run adds to the kinds of a design, in a new one.
    doubled!() = @fuse q .= T.(2.0f0 .* (Wq * z))
    more = IRON.SharedDesign(() -> (first!(); doubled!()), design; compiling = unbuilt)
    @test more.kinds[1:4] == design.kinds && length(more.kinds) == 5 && more.id == design.id + 1 && more.rows == 128
    @test length(design.kinds) == 4
    @test_throws (IRON.ON_TILES[] ? "recorded no launch that tile kernels run" : "recorded no product") IRON.SharedDesign(
        () -> nothing; compiling = unbuilt,
    )
    # Without a function of tall columns the tiles have 64 rows.
    small = IRON.SharedDesign(doubled!; compiling = unbuilt)
    @test small.rows == 64 && first(IRON.shared_layout(stages(doubled!), small)).m == 64

    IRON.shared(design) do
        @test IRON.shared_mode() == (design.id, UInt[IRON.fused_world(f) for f in design.functions])
        # Every launch has tiles of 128 rows, whatever its products need, and the
        # result tiles carry `BFloat16`.
        for f in (first!, second!)
            layout, padded = IRON.shared_layout(stages(f), design)
            @test (layout.m, layout.k, layout.n, layout.rows) == (128, 64, 4, 4)
            @test all(s -> IRON.shared_kind(s) in design.kinds, layout.stages)
        end
        @test IRON.fits_launch(Val(:matmul), stages(second!))
        layout, padded = IRON.shared_layout(stages(second!), design)
        @test [s.tilerows for s in layout.stages] == [128, 128, 16]
        # A product has one header, which says which kind it is and how many
        # columns of the array compute it, after the sizes that a shape-generic
        # design reads too.
        @test IRON.SHARED_FIELDS == (:bands, :groups, :columns, :last, :full, :k0, :cols, :kind)
        headers = IRON.generic_headers(layout.stages; layout.k, layout.n, layout.rows, cols = 8, kinds = design.kinds)
        @test size(headers) == (length(IRON.SHARED_FIELDS), 3)
        field(name) = headers[findfirst(==(name), IRON.SHARED_FIELDS), :]
        @test field(:kind) == [3, 2, 4] && field(:full) == [2, 2 + 8, 2] && field(:cols) == [s.cols for s in layout.stages]
        own = IRON.generic_headers(layout.stages; layout.k, layout.n, layout.rows, cols = 8)
        for name in (:bands, :groups, :columns, :last, :full, :k0)
            @test field(name) == own[findfirst(==(name), IRON.HEADER_FIELDS), 1:8:end]
        end
        # The design has 16 buffers whatever a launch uses, the headers last:
        # a tile of B for each product, sent to every row of the array ahead
        # of the product's own tiles.
        program = IRON.generic_program(layout; cols = 8, header = 16, kinds = design.kinds)
        @test length(program.argtypes) == 16
        @test program.argtypes[16] === Tile{BFloat16, Tuple{64, 4 * 3}} && program.argtypes[15] === program.argtypes[16]
        to_rows = [t for t in IRON.transfers(program.runtime) if startswith(t.endpoint.fifo.name, "b_in")]
        @test count(t -> first(first(t.parts)) == 16, to_rows) == 3 * 4
        @test !any(t -> any(p -> first(p) == 16, t.parts), [t for t in IRON.transfers(program.runtime) if startswith(t.endpoint.fifo.name, "a_in")])
        canonical = IRON.generic_program(layout; cols = 8, header = 16, canonical = true, kinds = design.kinds)
        mlir = generate_mlir(canonical)
        @test count("aie.core", mlir) >= 32
        # The cores of another launch of these kinds are the same.
        other, _ = IRON.shared_layout(stages(first!), design)
        same = generate_mlir(IRON.generic_program(other; cols = 8, header = 16, canonical = true, kinds = design.kinds))
        @test same == mlir
    end
    # A size along `K` that is not whole tiles is a last pair of tiles that
    # overlaps the one before, as on a shape-generic design. The cores have the
    # code for it only if the dry run recorded such a product.
    partial!() = @fuse q .= T.(host_array(T, 4d, 100) * host_array(T, 100, N) .+ bq)
    IRON.shared(design) do
        @test IRON.shared_layout(stages(partial!), design) === nothing
        @test launch_ranges(queued(partial!)) == [1:1]
    end
    IRON.shared(design; strict = true) do
        launch = only(last(IRON.schedule(queued(partial!))))
        @test_throws "is not whole tiles of 64" IRON.check_shared_launch(launch, design, true)
    end
    whole = IRON.SharedDesign(() -> (first!(); partial!()), design; compiling = unbuilt)
    @test whole.remainder && whole.kinds == design.kinds
    @test IRON.SharedDesign(first!, whole; compiling = unbuilt).remainder
    IRON.shared(whole) do
        layout, padded = IRON.shared_layout(stages(partial!), whole)
        @test all(p -> p.a === p.b === nothing, padded)
        headers = IRON.generic_headers(layout.stages; layout.k, layout.n, layout.rows, cols = 8, kinds = whole.kinds)
        k0 = findfirst(==(:k0), IRON.SHARED_FIELDS)
        @test headers[k0, 1] == 64 - 36 + 1 && headers[k0 - 1, 1] == 1
        # That code is a second copy of the loops over a pair of tiles.
        layout, _ = IRON.shared_layout(stages(first!), whole)
        program(design) = IRON.generic_program(
            layout; cols = 8, header = 16, canonical = true, design.kinds, design.remainder,
        )
        @test length(generate_mlir(program(whole))) > length(generate_mlir(program(design))) + 10_000
        @test IRON.shared_form_key(whole, layout.n) != IRON.shared_form_key(design, layout.n)
        @test_throws "whose K is whole tiles of 64" IRON.generic_program(
            first(IRON.shared_layout(stages(partial!), whole)); cols = 8, header = 16, design.kinds, design.remainder,
        )
    end

    # What a shared design does not take runs as it does outside the scope, and
    # asking is no error: a product of `Int8` matrices, one of fewer than 16
    # columns, a kind that the dry run did not record, and what the tiles of
    # the design do not hold but those of the launch's own design do.
    refused = [
        () -> @fuse(host_array(Int32, 64, 64) .= host_array(Int8, 64, 64) * host_array(Int8, 64, 64)),
        () -> @fuse(host_array(Float32, 64, 8) .= host_array(T, 64, 64) * host_array(T, 64, 8)),
        doubled!,
        () -> @fuse(host_array(Float32, 100, N) .= softmax(host_array(T, 100, 128) * host_array(T, 128, N); dims = 1)),
        () -> @fuse(host_array(Float32, 100, N) .= layernorm(host_array(T, 100, 128) * host_array(T, 128, N))),
        () -> @fuse(host_array(T, 64, N) .= T.(host_array(T, 64, 64) * host_array(T, 64, N) .+ host_array(T, 64, 128) * host_array(T, 128, N))),
    ]
    for f in refused
        outside = launch_ranges(queued(f))
        IRON.shared(design) do
            @test IRON.shared_layout(stages(f), design) === nothing
            @test IRON.shared_takes(stages(f)) === nothing
            @test IRON.fits_launch(Val(:matmul), stages(f))
            @test IRON.scope_form_key(Val(:matmul), stages(f)) === nothing
            @test launch_ranges(queued(f)) == outside
        end
    end
    # With `strict`, such a launch is an error that says why, before anything
    # is compiled for it.
    IRON.shared(design; strict = true) do
        @test IRON.SHARED_STRICT[]
        launch = only(last(IRON.schedule(queued(doubled!))))
        @test_throws "the dry run did not record a product with the function" IRON.check_shared_launch(launch, design, true)
        launch = only(last(IRON.schedule(queued(refused[1]))))
        @test_throws "does not compute products of these operands and sizes" IRON.check_shared_launch(launch, design, true)
        @test IRON.check_shared_launch(only(last(IRON.schedule(queued(first!)))), design, true) === nothing
    end
    @test !IRON.SHARED_STRICT[]
    @test_throws "was given one of another" IRON.generic_program(
        first(IRON.shared_layout(stages(second!), design)); cols = 8, header = 16, kinds = design.kinds[1:1],
    )

    # A plan is for the compiled form of its design: what the form is compiled
    # for is the tiles and the kinds with their code, and two designs of the
    # same kinds share it. Nothing of a design is counted or kept in it.
    layout = first(IRON.shared_layout(stages(first!), design))
    twin = IRON.SharedDesign(() -> (first!(); second!()); compiling = unbuilt)
    @test twin.id != design.id && twin.kinds == design.kinds
    @test IRON.shared_form_key(design, layout.n) == IRON.shared_form_key(twin, layout.n)
    @test IRON.shared_form_key(design, layout.n) != IRON.shared_form_key(more, layout.n)
    @test IRON.shared(() -> IRON.scope_form_key(Val(:matmul), stages(first!)), design) == IRON.shared_form_key(design, layout.n)
    @test IRON.scope_form_key(Val(:matmul), stages(first!)) === nothing
    @test fieldnames(IRON.SharedDesign) == (:id, :rows, :remainder, :kinds, :functions, :draft, :tiles)
    @test design.tiles === nothing

    # A build that fails leaves nothing behind: the design is not made, and
    # the next one builds again.
    @test forms() == 0
    @test_throws "6000 bytes of stack" IRON.SharedDesign(first!; compiling = fails(ErrorException("the cores need 6000 bytes of stack")))
    @test forms() == 0 && isempty(IRON.PLANS)
    # Kinds whose code does not fit a core are an error that names them, where
    # the design is made.
    message = try
        IRON.SharedDesign(() -> (first!(); second!()); compiling = fails(IRON.ProgramOverflow("core_0_2", 1200)))
    catch err
        sprint(showerror, err)
    end
    @test occursin("1200 bytes more than the program memory", message) && occursin("Record fewer kinds", message)
    @test count("a product with", message) == 4 && occursin("stored as Float32, of which a core computes 16 rows at a time", message)
    # That a form does not fit is remembered, as for a shape-generic design:
    # the launches with these tiles then run as outside the scope.
    # Every width of tile that a launch can have was asked for.
    @test IRON.shared_widths(128) == (4, 8, 16) && IRON.shared_widths(64) == (4, 8, 16, 32, 64)
    @test forms() == 3 && all(n -> IRON.GENERIC_DESIGNS[IRON.shared_form_key(design, n)] === nothing, (4, 8, 16))
    IRON.shared(design) do
        @test IRON.shared_takes(stages(first!)) === nothing
        @test IRON.fits_launch(Val(:matmul), stages(first!))
        @test IRON.scope_form_key(Val(:matmul), stages(first!)) === nothing
    end
    IRON.empty_plans!()
    @test forms() == 0
    IRON.shared(() -> @test(IRON.shared_takes(stages(first!)) !== nothing), design)

    # With `strict`, a launch whose form does not fit is an error too.
    IRON.shared_form(design, 4; compiling = fails(IRON.ProgramOverflow("core_0_2", 8)))
    IRON.shared(design; strict = true) do
        launch = only(last(IRON.schedule(queued(first!))))
        @test_throws "does not fit a core in the tiles of this launch" IRON.check_shared_launch(launch, design, true)
        # A scope in a strict one is strict unless it says otherwise.
        IRON.shared(() -> @test(IRON.SHARED_STRICT[]), twin)
        IRON.shared(() -> @test(!IRON.SHARED_STRICT[]), twin; strict = false)
    end
    IRON.empty_plans!()
    # A plan made because the form did not fit is not kept as the plan on the
    # form, and a launch without a plan has none to keep.
    @test IRON.keeps_plan(nothing, :plan) && !IRON.keeps_plan(nothing, nothing)
    @test !IRON.keeps_plan(IRON.shared_form_key(design, 4), :own) && !IRON.on_shared(:own)

    # A design is compiled for every width of tile when it is made, from a
    # program that is the one of a launch of that width.
    programs, asked = Any[], ReentrantLock()
    capture(build) = (@lock(asked, push!(programs, build.program)); throw(IRON.ProgramOverflow("core_0_2", 8)))
    @test_throws "more than the program memory" IRON.compile_forms(design; compiling = capture)
    @test length(programs) == 3 && forms() == 3
    launched = IRON.generic_program(layout; cols = 8, header = 16, canonical = true, design.kinds, design.remainder)
    @test layout.n == 4 && generate_mlir(launched) in map(generate_mlir, programs)
    IRON.empty_plans!()
    empty!(programs)
    @test_throws "1 kind of products" IRON.SharedDesign(doubled!; compiling = capture)
    @test length(programs) == 5
    # Whatever the first kind is: here one that uses 16 rows of a tile of 128.
    @test_throws "2 kinds of products" IRON.SharedDesign(; compiling = capture) do
        @fuse logits .= Wout * out
        @fuse z .= T.(layernorm(unit * x))
    end
    @test length(programs) == 8
    IRON.empty_plans!()

    # A run has a schedule for each design it runs on, and one outside
    # `IRON.shared`, whose key is what it is without shared designs.
    IRON.schedule(queued(first!))
    @test only(keys(IRON.SCHEDULES)) isa Tuple{Bool, Union{Nothing, Tuple{Int, Bool, Nothing}}, Any}
    @test isconcretetype(typeof(only(keys(IRON.SCHEDULES))))
    IRON.shared(() -> IRON.schedule(queued(first!)), design)
    IRON.shared(() -> IRON.schedule(queued(first!)), twin)
    IRON.shared(() -> IRON.schedule(queued(first!)), twin)
    @test length(IRON.SCHEDULES) == 3
    @test count(key -> key isa Tuple{Bool, Tuple{Tuple{Int, Vector{UInt}}, Any}, Any}, collect(keys(IRON.SCHEDULES))) == 2
    IRON.empty_plans!()

    # A design that adds to one of shorter tiles cannot take what needs taller
    # ones, and says so.
    @test_throws r"tiles of 64 rows, and the dry run recorded what needs tiles of 128: a product with the function .*normalizer" IRON.SharedDesign(
        () -> (doubled!(); first!()), small; compiling = unbuilt,
    )
    @test IRON.SharedDesign(doubled!, small; compiling = unbuilt).kinds == small.kinds
    # How the dry run groups its products into launches does not matter.
    apart = IRON.SharedDesign(; compiling = unbuilt) do
        @fuse z .= T.(layernorm(unit * x))
        @fuse q .= T.(Wq * z .+ bq)
        second!()
    end
    @test apart.kinds == design.kinds && apart.rows == design.rows
    @test occursin("1 kind of products", sprint(show, small))

    # An error in the dry run leaves the arrays as they were, whether or not
    # an `@fuse` expression in it had collected products.
    @test all(a -> a.undefined === nothing, (z, q, h, out))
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
    @test !IRON.dry_run() && all(a -> a.undefined === nothing, (z, q, h, out))
    # In an `@fuse` expression the dry run has a queue of its own: nothing of
    # it is left to the expression, whose queue is what it was.
    left = queued() do
        own = IRON.pending()
        try
            IRON.SharedDesign(; compiling = unbuilt) do
                @test isempty(own) && IRON.pending() === nothing
                first!()
                mul!(h, W1, z)
                error("stop")
            end
        catch err
            @test err == ErrorException("stop")
        end
        @test IRON.pending() === own
        inner = IRON.SharedDesign(() -> (first!(); mul!(h, W1, z)); compiling = unbuilt)
        @test length(inner.kinds) == 3 && IRON.pending() === own
    end
    @test isempty(left) && all(a -> a.undefined === nothing, (z, q, h))
    # Tasks started in the dry run record as well, and the dry run waits for
    # them. One that queues a product after the dry run has ended fails, and
    # the product's destination is as it was.
    busy = IRON.SharedDesign(; compiling = unbuilt) do
        foreach(wait, [Threads.@spawn(foreach(_ -> first!(), 1:200)) for _ in 1:4])
    end
    @test length(busy.kinds) == 2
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
    @test all(a -> a.undefined === nothing, (z, q))
    @test all(a -> occursin("after the dry run had", a.undefined), (h, out, logits))
    foreach(a -> a.undefined = nothing, (h, out, logits))
    closed = IRON.DryRun()
    @atomic closed.closed = true
    Base.ScopedValues.with(IRON.DRY_RUN => closed) do
        @test !IRON.dry_run()
        @test_throws "after the dry run had ended" mul!(h, W1, z)
        # An `@fuse` expression that fails there leaves what it collected
        # undefined, as outside a dry run.
        @test_throws "stop" @fuse (out .= T.(unit * x); error("stop"))
    end
    @test occursin("after the dry run had", h.undefined) && occursin("threw an error first", out.undefined)
    foreach(a -> a.undefined = nothing, (h, out))

    # A build that fails does not leave the others running, and the errors
    # of all that fail are reported, each with where it came from.
    IRON.empty_plans!()
    running, ended = Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)
    function uneven(build)
        Threads.atomic_add!(running, 1)
        try
            width = build.program.argtypes[2].parameters[2].parameters[2]
            width == 4 && error("the build of width 4 failed")
            sleep(0.3)
            width == 16 && error("the build of width 16 failed")
            throw(IRON.ProgramOverflow("core_0_2", 8))
        finally
            Threads.atomic_add!(ended, 1)
            Threads.atomic_sub!(running, 1)
        end
    end
    failed = try
        IRON.compile_forms(design; compiling = uneven)
    catch err
        err
    end
    @test running[] == 0 && ended[] == 3
    @test failed isa CompositeException && length(failed) == 2 && all(e -> e isa TaskFailedException, failed)
    @test [e.task.exception.msg for e in failed] == ["the build of width 4 failed", "the build of width 16 failed"]
    @test occursin("width 4 failed", sprint(showerror, failed)) && occursin("1 more exception", sprint(showerror, failed))
    @test any(frame -> frame.func === :uneven, stacktrace(first(failed).task.backtrace))
    IRON.empty_plans!()
    lone = try
        IRON.SharedDesign(first!; compiling = build -> build.program.argtypes[2].parameters[2].parameters[2] == 8 ? error("only this one") : throw(IRON.ProgramOverflow("core_0_2", 8)))
    catch err
        err
    end
    @test lone isa TaskFailedException && occursin("only this one", sprint(showerror, lone))
    IRON.empty_plans!()

    # With `strict`, a launch whose plan turns out not to be on the design is
    # refused once it has the plan: here one given a plan of its own, as for a
    # form that did not fit its cores when the launch asked for it.
    IRON.shared(design; strict = true) do
        arrays, numbers, launches = IRON.schedule(queued(first!))
        launch = only(launches)
        IRON.check_shared_launch(launch, design, true)
        form = IRON.scope_form_key(Val(:matmul), launch.stages)
        key = (true, form, Any[IRON.stage_kind(s) for s in launch.stages], launch.cols)
        IRON.PLANS[key] = :own
        @test_throws "does not run on the shared design" IRON.run_launch!(launch, arrays, numbers, true)
        delete!(IRON.PLANS, key)
    end
    IRON.empty_plans!()

    # With `IRON.SHAPE_GENERIC[]` off there is no shared design to make, and
    # the launches of a scope run as outside it, which `strict` says.
    IRON.SHAPE_GENERIC[] = false
    try
        @test_throws "`IRON.SHAPE_GENERIC[]` is off" IRON.SharedDesign(() -> error("not called"); compiling = unbuilt)
        IRON.shared(design) do
            @test IRON.shared_takes(stages(doubled!)) === nothing
            @test launch_ranges(queued(doubled!)) == [1:1]
        end
        IRON.shared(design; strict = true) do
            launch = only(last(IRON.schedule(queued(doubled!))))
            @test_throws "`IRON.SHAPE_GENERIC[]` is off" IRON.check_shared_launch(launch, design, false)
        end
    finally
        IRON.SHAPE_GENERIC[] = true
    end
    IRON.empty_plans!()

    # Tasks that need the same form wait for the one that builds it.
    builds = Threads.Atomic{Int}(0)
    slow(_) = (Threads.atomic_add!(builds, 1); sleep(0.2); throw(IRON.ProgramOverflow("core_0_2", 8)))
    results = fetch.([Threads.@spawn IRON.shared_form(design, layout.n; compiling = slow) for _ in 1:4])
    @test all(isnothing, results) && builds[] == 1
    IRON.empty_plans!()
end

# A function of a kind of a shared design, defined again below.
shared_scale(x) = 2.0f0 * x

# States the designs of `src/linalg` and `src/nn` and the queue of statements.
Base.ScopedValues.@with IRON.ON_TILES => false IRON.FUSE_PASS => false @testset "another definition under a shared design" begin
    T = BFloat16
    W, x, y, z = host_array(T, 64, 64), host_array(T, 64, 16), host_array(T, 64, 16), host_array(T, 64, 16)
    scaled!() = @fuse y .= T.(shared_scale.(W * x))
    plain!() = @fuse z .= T.(relu.(W * x))
    design = IRON.SharedDesign(() -> (scaled!(); plain!()); compiling = nothing)
    form() = IRON.shared_form_key(design, 4)
    before = (IRON.shared(IRON.shared_mode, design), form())
    @eval shared_scale(x) = 3.0f0 * x
    after = Base.invokelatest() do
        (IRON.shared(IRON.shared_mode, design), form())
    end
    # The form is compiled again, for all launches of the design: also for
    # those of the kind whose function is what it was.
    @test before[1][1] == after[1][1] == design.id && before[1][2] != after[1][2]
    @test before[2] != after[2] && before[2][1:4] == after[2][1:4]
    @eval shared_scale(x) = 2.0f0 * x
    # A design of tile kernels has the kernel of that function made again, and
    # its launches stay on it.
    on_tile_kernels() do
        tiles = Base.invokelatest(() -> IRON.SharedDesign(() -> (scaled!(); plain!()); compiling = nothing))
        function kernels_of(f)
            launch = only(IRON.shared(() -> last(IRON.schedule(queued(f))), tiles))
            return map(s -> IRON.kernel_identity(s.kernel), launch.tiles.stages)
        end
        old = Base.invokelatest(() -> map(kernels_of, (scaled!, plain!)))
        mode = Base.invokelatest(() -> IRON.shared(IRON.shared_mode, tiles))
        @eval shared_scale(x) = 3.0f0 * x
        new = Base.invokelatest(() -> map(kernels_of, (scaled!, plain!)))
        # Both functions are in the one kernel of the design.
        @test old[1] == old[2] && new[1] == new[2] && old[1] != new[1]
        @test map(IRON.kernel_identity, tiles.tiles.design) == new[1] && length(tiles.tiles.kernels) == 2
        @test Base.invokelatest(() -> IRON.shared(IRON.shared_mode, tiles)) != mode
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
        Base.ScopedValues.with(IRON.ON_TILES => true, IRON.TILE_ROWS => rows) do
            design = IRON.SharedDesign(; compiling = nothing) do
                biased!(N[16]); plain!(N[16]); scaled!(N[16], 2.0f0); added!(N[16])
            end
            # Four stages on two kernels: one for a product, one for a sum of two.
            @test length(design.tiles.kernels) == 4 && length(design.tiles.design) == 2
            @test all(k -> IRON.written_kernel(k.f) === IRON.fused_shared!, design.tiles.design)
            stage_of(f) = only(only(IRON.shared(() -> last(IRON.schedule(queued(f))), design)).tiles.stages)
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
            @test IRON.over_rows(design.tiles.design) == rows
            # Launches whose stages are the same kernel on arrays of the same sizes, with another
            # function each, are different plans: a plan sends the number of one function.
            function plan_key(f)
                arrays, _, launches = IRON.shared(() -> IRON.schedule(queued(f)), design)
                launch = only(launches)
                return IRON.shared(() -> IRON.plan_key(launch.tiles, IRON.NPUArray[arrays[launch.arrays]...]), design)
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
            launch = only(IRON.shared(() -> last(IRON.schedule(queued(() -> plain!(N[16])))), design))
            @test any(p -> p isa IRON.UnusedArgument && first(p.size) == 128, launch.tiles.packed)
            rows && return
            # Many groups of columns are three transfers each, that of the results first, and what a
            # column is sent again for every band is one transfer that repeats.
            tiles = IRON.kernels_design(design.tiles.design)
            function transfers(f, sizes)
                stage = stage_of(f)
                plan = IRON.plan_launch(stage.kernel; sizes, stage.grid, stage.integers)
                of = Dict(a => b for (b, a) in enumerate(stage.kernel.arrays))
                launch = IRON.StageLaunch(findfirst(==(program(stage)), ids), plan, of, Dict(a => 0 for a in keys(of)))
                lengths = fill(IRON.header_layout(tiles, 1).length, IRON.TILE_BUFFERS)
                foreach(((b, size),) -> lengths[b] = prod(size), enumerate(sizes))
                shims = Dict(string(name, c) => c - 1 for name in ("own_in", "shared_in", "out_out") for c in 1:8)
                sequence = IRON.launch_program(tiles, [launch], lengths, Type[fill(T, IRON.TILE_BUFFERS)...]; shims).runtime.sequence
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
end
