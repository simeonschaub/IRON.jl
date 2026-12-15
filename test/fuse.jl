# Tests for the `npu` dialect of RegionIR that `@fuse` records into: its kinds
# and type rules, and what this package adds to RegionIR for it. None of them
# needs the toolchain or an NPU.

using IRON: RegionIR
using IRON.RegionIR: @k_str
using IRON: Arr, NPUTypes, lanes, build_map!, BodyArgument, BodyLiteral, BodyCall,
    structural_hash, isequivalent, inline!, IRONInterpreter

fuse_relu(x) = max(x, zero(x))

# `relu.(x .+ b)` and `x ./ sum(x; dims = 1)` of an input, built by hand.
function sample_function(; scale = 2.0f0)
    ir = RegionIR.IR(Any[Nothing])
    RegionIR.setlayer!(ir, NPUTypes())
    b = RegionIR.Builder(ir)
    x = RegionIR.value!(b, k"npu.input"; type = Arr{Float32, 2}, attributes = (; index = 1))
    bias = RegionIR.value!(b, k"npu.input"; type = Arr{BFloat16, 1}, attributes = (; index = 2))
    V = lanes(Float32)
    sum_call = BodyCall(+, Any[BodyArgument(1), BodyArgument(2)], V)
    body = BodyCall(*, Any[BodyCall(fuse_relu, Any[sum_call], V), BodyLiteral(scale)], V)
    y = build_map!(b, body, [x, bias], (:elem, :row), (V, lanes(BFloat16)), Arr{Float32, 2})
    total = RegionIR.value!(b, k"npu.reduce_cols", y; type = Arr{Float32, 2}, attributes = (; op = +))
    z = build_map!(
        b, BodyCall(/, Any[BodyArgument(1), BodyArgument(2)], V), [y, total], (:elem, :col), (V, V),
        Arr{Float32, 2},
    )
    RegionIR.return!(b, z)
    return ir
end

@testset "the npu dialect" begin
    ir = sample_function()
    RegionIR.verify(ir)
    text = sprint(show, MIME"text/plain"(), ir)
    @test occursin(r"npu\.input \{index = 1\} :: (IRON\.)?Arr\{Float32, 2\}", text)
    @test occursin(r"npu\.map %\d+, %\d+ \{bcast = \(:elem, :row\)\}", text)
    @test occursin(r"npu\.reduce_cols %\d+ \{op = \+\}", text)
    kinds = RegionIR.Kind[]
    RegionIR.walk(op -> push!(kinds, RegionIR.kind(ir, op)), ir)
    @test count(==(k"npu.map"), kinds) == 2 && count(==(k"julia.call"), kinds) == 4

    # The kinds have no effects, so what nothing uses goes.
    b = RegionIR.Builder(ir, RegionIR.before(RegionIR.terminator(ir, RegionIR.ROOT)))
    unused = RegionIR.value!(b, k"npu.input"; type = Arr{Float32, 2}, attributes = (; index = 3))
    RegionIR.value!(b, k"npu.pool", unused; type = Arr{Float32, 2}, attributes = (; window = 2))
    @test RegionIR.dce!(ir).ops == 2

    # The rules of the layer: what each operation is of, and what a map's body takes.
    problems(ir) = [issue.message for issue in RegionIR.verify(ir; throw = false)]
    function with(build)
        ir = RegionIR.IR(Any[Nothing])
        RegionIR.setlayer!(ir, NPUTypes())
        b = RegionIR.Builder(ir)
        input(T, i) = RegionIR.value!(b, k"npu.input"; type = T, attributes = (; index = i))
        build(b, input)
        RegionIR.return!(b, RegionIR.Literal(nothing))
        return problems(ir)
    end
    @test occursin("columns of an", only(with((b, input) -> RegionIR.value!(b, k"npu.reduce_cols", input(Arr{Int32, 2}, 1); type = Arr{Float32, 2}, attributes = (; op = +)))))
    @test only(with((b, input) -> RegionIR.value!(b, k"npu.reduce_cols", input(Arr{Float32, 2}, 1); type = Arr{Float32, 2}, attributes = (; op = min)))) ==
        "columns are reduced with `max` or `+`, not `min`"
    @test occursin("is pooled", only(with((b, input) -> RegionIR.value!(b, k"npu.pool", input(Arr{BFloat16, 4}, 1); type = Arr{BFloat16, 4}, attributes = (; window = 2)))))
    @test occursin("is narrowed", only(with((b, input) -> RegionIR.value!(b, k"npu.narrow", input(Arr{Float32, 2}, 1), RegionIR.Literal(7); type = Arr{Int8, 2}))))
    @test occursin("literal integer", only(with((b, input) -> RegionIR.value!(b, k"npu.narrow", input(Arr{Int32, 2}, 1), RegionIR.Literal(40); type = Arr{Int8, 2}))))
    V = lanes(Float32)
    @test occursin("broadcast as row", only(with((b, input) -> build_map!(b, BodyArgument(1), [input(Arr{Float32, 2}, 1), input(Arr{BFloat16, 1}, 2)], (:elem, :row), (V, V), Arr{Float32, 2}))))
    @test occursin("whose body yields", only(with((b, input) -> build_map!(b, BodyArgument(1), [input(Arr{Float32, 2}, 1)], (:elem,), (V,), Arr{BFloat16, 2}))))
    @test occursin("how each operand is broadcast", first(with((b, input) -> build_map!(b, BodyArgument(1), [input(Arr{Float32, 2}, 1)], (:diagonal,), (V,), Arr{Float32, 2}))))
end

@testset "structure of IR" begin
    a, b = sample_function(), sample_function()
    @test structural_hash(a) == structural_hash(b)
    @test isequivalent(a, RegionIR.ROOT, b, RegionIR.ROOT)
    # A literal is part of the structure, by value and by type.
    for scale in (3.0f0, 2.0, 2)
        other = sample_function(; scale)
        @test structural_hash(a) != structural_hash(other)
        @test !isequivalent(a, RegionIR.ROOT, other, RegionIR.ROOT)
    end
    # The numbers of the handles are not: the same maps of an IR, built one after
    # the other, are equivalent, and those of different operands are not.
    maps = RegionIR.Op[]
    RegionIR.walk(op -> RegionIR.kind(a, op) == k"npu.map" && push!(maps, op), a)
    @test !isequivalent(a, maps[1], maps[2])
    x = RegionIR.operands(a, maps[2], :args)
    builder = RegionIR.Builder(a, RegionIR.before(RegionIR.terminator(a, RegionIR.ROOT)))
    V = lanes(Float32)
    divide() = build_map!(builder, BodyCall(/, Any[BodyArgument(1), BodyArgument(2)], V), collect(x), (:elem, :col), (V, V), Arr{Float32, 2})
    again = RegionIR.defining_op(a, divide())
    @test isequivalent(a, maps[2], again)
    @test structural_hash(a, maps[2]) == structural_hash(a, again)
    swapped = RegionIR.defining_op(a, build_map!(builder, BodyCall(/, Any[BodyArgument(1), BodyArgument(2)], V), reverse(collect(x)), (:col, :elem), (V, V), Arr{Float32, 2}))
    @test !isequivalent(a, maps[2], swapped)
    @test structural_hash(a, maps[2]) != structural_hash(a, swapped)
    # In two IRs, the values defined outside are paired by where they are used.
    bmaps = RegionIR.Op[]
    RegionIR.walk(op -> RegionIR.kind(b, op) == k"npu.map" && push!(bmaps, op), b)
    @test isequivalent(a, maps[2], b, bmaps[2]) && !isequivalent(a, maps[1], b, bmaps[2])
    @test structural_hash(a, maps[2]) == structural_hash(b, bmaps[2])
end

@testset "inlining structured code" begin
    V, W = Vec{16, Float32}, Vec{16, BFloat16}
    structured(f, types) = only(RegionIR.code_structured(f, types; profile = :single_exit, interp = IRONInterpreter()))
    ir = RegionIR.IR(Any[Nothing, V, W])
    _, x, bias = RegionIR.arguments(ir, RegionIR.ROOT)
    plus, T = structured(+, (V, W))
    @test T === V
    total = inline!(ir, RegionIR.ROOT, plus, Any[RegionIR.Literal(+), x, bias])
    relu, _ = structured(fuse_relu, (V,))
    result = inline!(ir, RegionIR.ROOT, relu, Any[RegionIR.Literal(fuse_relu), total])
    RegionIR.return!(RegionIR.Builder(ir), result)
    RegionIR.verify(ir; profile = :single_exit)
    @test result isa RegionIR.Value && RegionIR.type(ir, result) === V
    # The calls are of functions that are known, whatever they were read from.
    RegionIR.walk(ir) do op
        RegionIR.kind(ir, op) in (k"julia.call", k"julia.invoke") || return
        @test RegionIR.callee(ir, op) !== nothing
    end
    @test_throws "takes 3 arguments" inline!(ir, RegionIR.ROOT, plus, Any[RegionIR.Literal(+), x])
    # A function that returns from inside a branch: RegionIR's `inline!` gives
    # the branch a result, and the copy of this package refuses.
    branches(x::Int) = x > 0 ? 1 : 2
    early, _ = structured(branches, (Int,))
    scratch = RegionIR.IR(Any[Nothing, Int])
    inlined() = inline!(scratch, RegionIR.ROOT, early, Any[RegionIR.Literal(branches), RegionIR.arguments(scratch, RegionIR.ROOT)[2]])
    if isdefined(RegionIR, :inline!)
        @test inlined() isa RegionIR.Value
    elseif RegionIR.kind(early, RegionIR.terminator(early, RegionIR.ROOT)) != k"core.return"
        @test_throws "returns from inside" inlined()
    end
end

@testset "a run of products and convolutions as IR" begin
    host(T, dims...) = IRON.NPUArray{T, length(dims)}(nothing, zeros(T, dims...))
    lazy(f, args...) = Broadcast.broadcasted(f, args...)
    function layer(c, W, h, f)
        fused, _, arguments = IRON.fuse(Broadcast.instantiate(f(IRON.MatMul(W, h))))
        return IRON.Statement(fused, c, IRON.MatMul(W, h), arguments)
    end
    N = 1024
    x, W1, b1 = host(BFloat16, 784, N), host(BFloat16, 512, 784), host(BFloat16, 512)
    W2, W3, b3 = host(BFloat16, 512, 512), host(BFloat16, 10, 512), host(BFloat16, 10)
    h1, h2, logits, p = host(BFloat16, 512, N), host(BFloat16, 512, N), host(Float32, 10, N), host(Float32, 10, N)
    ops = [
        layer(h1, W1, x, q -> lazy(BFloat16, lazy(fuse_relu, lazy(+, q, b1)))),
        # The same vector again, and a number that the cores take at run time.
        layer(h2, W2, h1, q -> lazy(BFloat16, lazy(*, lazy(fuse_relu, lazy(+, q, b1)), 0.5f0))),
        IRON.Statement(nothing, logits, IRON.MatMul(W3, h2), Any[]),
        layer(p, W3, h2, q -> IRON.column_softmax(IRON.unevaluated.(lazy(+, q, b3))).broadcast),
    ]
    ir, arrays, numbers = IRON.record_run(ops)
    RegionIR.verify(ir)
    # The arrays are the arguments of the IR in the order they are first used,
    # each once, and the numbers follow them.
    arrays_of_run = (W1, x, b1, h1, W2, h2, W3, logits, b3, p)
    @test length(arrays) == 10 && all(splat(===), zip(arrays, arrays_of_run))
    @test numbers == Any[0.5f0]
    @test [RegionIR.type(ir, a) for a in RegionIR.arguments(ir, RegionIR.ROOT)][[2, 4, 9, 12]] ==
        [Arr{BFloat16, 2}, Arr{BFloat16, 1}, Arr{Float32, 2}, Float32]
    kinds() = [string(RegionIR.kind(ir, op)) for op in RegionIR.ops(ir, RegionIR.ROOT)]
    @test count(==("npu.matmul"), kinds()) == 4 == count(==("npu.store"), kinds())
    # A product reads what the one before it stored, not the array it was.
    products = [op for op in RegionIR.ops(ir, RegionIR.ROOT) if RegionIR.kind(ir, op) == k"npu.matmul"]
    stored = RegionIR.defining_op(ir, RegionIR.operand(ir, products[2], :b))
    @test RegionIR.kind(ir, stored) == k"npu.store" && IRON.array_position(ir, RegionIR.result(ir, stored)) == 4
    @test RegionIR.attributes(ir, products[2]).size == (512, 512, N)

    # A stage is a product, its function and the store, and has the function
    # that was recorded for the expression.
    @test IRON.fuse!(ir) == 4 && kinds() == [fill("npu.stage", 4); "core.return"]
    RegionIR.verify(ir)
    stages = IRON.stages(ir)
    @test [IRON.stage_epilogue(ir, s) for s in stages] == [op.fused for op in ops]
    @test all(s -> RegionIR.attributes(ir, s).producer === :matmul, stages)
    positions(s) = [IRON.array_position(ir, v) for v in RegionIR.operands(ir, s) if RegionIR.type(ir, v) <: Arr]
    @test positions.(stages) == [[1, 2, 3, 4], [5, 4, 3, 6], [7, 6, 8], [7, 6, 9, 10]]

    info = IRON.stage_info(ir, stages[2])
    @test info.producer === :matmul && info.fused === ops[2].fused && info.size == (512, 512, N)
    @test info.operands == (BFloat16, BFloat16) && info.out === BFloat16
    @test info.arrays == (5, 4, 6) && info.arguments == [3, -1]
    @test IRON.stage_info(ir, stages[3]).arguments == Int[] && IRON.stage_info(ir, stages[3]).out === Float32

    # Launches are consecutive stages that can share one. What a later launch
    # reads of an earlier one is a result of that launch.
    asked = Vector{Int}[]
    launches = IRON.partition!(ir) do ir, members
        push!(asked, [findfirst(==(s), stages) for s in members])
        length(members) <= 2
    end
    RegionIR.verify(ir)
    @test asked == [[1, 2], [1, 2, 3], [3, 4]]
    @test kinds() == ["npu.launch", "npu.launch", "core.return"]
    @test [IRON.stages(ir, RegionIR.region(ir, l, :body)) for l in launches] == [stages[1:2], stages[3:4]]
    @test length(RegionIR.results(ir, launches[1])) == 1 && isempty(RegionIR.results(ir, launches[2]))
    @test positions.(stages) == [[1, 2, 3, 4], [5, 4, 3, 6], [7, 6, 8], [7, 6, 9, 10]]
    @test IRON.stage_info(ir, stages[4]).arrays == (7, 6, 10) && IRON.stage_info(ir, stages[2]).arguments == [3, -1]
    # The stages of a launch count their arrays and numbers among its own,
    # those that are buffers of its design first.
    local_stages, arrays, numbers = IRON.localize([IRON.stage_info(ir, s) for s in stages[1:2]])
    @test arrays == [1, 2, 4, 5, 6, 3] && numbers == [1]
    @test [(s.arrays, s.arguments) for s in local_stages] == [((1, 2, 3), [6]), ((4, 3, 5), [6, -1])]

    # The launches of the run as the queue has them: the softmax of the last
    # product, which is computed in one tile, takes a launch of its own.
    run, found = IRON.run_ir(ops)
    @test [length(IRON.stages(run, RegionIR.region(run, l, :body))) for l in found] == [3, 1]
    given, values, scheduled = IRON.schedule(ops)
    @test all(splat(===), zip(given, arrays_of_run)) && values == Any[0.5f0]
    @test [l.statements for l in scheduled] == [1:3, 4:4]
    @test [l.arrays for l in scheduled] == [[1, 2, 4, 5, 6, 7, 8, 3], [7, 6, 10, 9]] && scheduled[1].numbers == [1]
    @test [s.arrays for s in scheduled[2].stages] == [(1, 2, 3)] && scheduled[2].stages[1].fused === ops[4].fused
    @test last(IRON.schedule(ops)) === scheduled

    # The rules of the kinds.
    problems(ir) = [issue.message for issue in RegionIR.verify(ir; throw = false)]
    # A launch is of products or of convolutions, and none of its functions
    # takes what an earlier stage of it stores.
    v = host(BFloat16, 512, 1)
    dependent = [
        layer(v, W2, host(BFloat16, 512, 1), q -> lazy(BFloat16, q)),
        layer(h2, W2, h1, q -> lazy(BFloat16, lazy(+, q, v))),
    ]
    together, = IRON.record_run(dependent)
    IRON.fuse!(together)
    IRON.partition!((ir, members) -> true, together)
    @test any(contains("what an earlier stage of its launch stores"), problems(together))
    @test length(last(IRON.run_ir(dependent))) == 2
    function with(build, types...)
        ir = RegionIR.IR(Any[Nothing, types...])
        RegionIR.setlayer!(ir, NPUTypes())
        b = RegionIR.Builder(ir)
        build(b, RegionIR.arguments(ir, RegionIR.ROOT)[2:end]...)
        RegionIR.return!(b, RegionIR.Literal(nothing))
        return problems(ir)
    end
    M, V = Arr{BFloat16, 2}, Arr{Float32, 2}
    product!(b, x, y; type = V) = RegionIR.value!(b, k"npu.matmul", x, y; type, attributes = (; size = (1, 1, 1)))
    @test isempty(with((b, x, y, c) -> RegionIR.value!(b, k"npu.store", product!(b, x, y), c; type = V), M, M, V))
    @test occursin("multiplied as one element type", only(with((b, x, y) -> product!(b, x, y), M, Arr{Int8, 2})))
    @test occursin("is an $V", only(with((b, x, y) -> product!(b, x, y; type = M), M, M)))
    @test occursin("is not stored into", only(with((b, x, y, c) -> RegionIR.value!(b, k"npu.store", product!(b, x, y), c; type = V), M, M, M)))
    @test occursin("a convolution of two", only(with((b, x, w) -> RegionIR.value!(b, k"npu.conv", x, w; type = V, attributes = (; size = ())), M, M)))
end
