# Tests for the `npu` dialect of RegionIR that `@fuse` records into: its kinds
# and type rules, and what of RegionIR it relies on. None of them needs the
# toolchain or an NPU.

using IRON: RegionIR
using IRON.RegionIR: @k_str
using IRON: Arr, NPUTypes, lanes, build_map!, BodyArgument, BodyLiteral, BodyCall, IRONInterpreter
import IRON.NPUTile as nt

# A product of `Int8` whose kernel stores its sums if `stored` is 1.
function stored_or_not!(y, W, x, stored::Int)
    j, i = nt.bid(1), nt.bid(2)
    for g in 1:16
        sums = zeros(Int32, 64, 32)
        for p in 1:2
            sums = muladd(nt.load(W, (i, p), (64, 64)), nt.load(x, (p, 4 * (g - 1) + j), (64, 32)), sums)
        end
        stored == 1 && nt.store(y, (i, 4 * (g - 1) + j), sums)
    end
    return nothing
end

fuse_relu(x) = max(x, zero(x))

# Whether `sequence` waits for the transfers of every channel in the order in which they were
# started, for all of them, and never has more buffer descriptors in use than a shim tile has.
function waits_in_order(sequence)
    outstanding = Dict{String, Vector{IRON.Transfer}}()
    in_order, most = true, 0
    for op in sequence
        if op isa IRON.Transfer
            push!(get!(() -> IRON.Transfer[], outstanding, op.endpoint.fifo.name), op)
            column = last(op.endpoint.fifo.name)
            most = max(most, sum(length(t.parts) for (name, ts) in outstanding if last(name) == column for t in ts))
        else
            queue = outstanding[op.transfer.endpoint.fifo.name]
            op isa IRON.Await && (in_order &= first(filter(t -> t.wait, queue)) === op.transfer)
            filter!(t -> t !== op.transfer, queue)
        end
    end
    return in_order && all(isempty, values(outstanding)) && most <= IRON.SHIM_DESCRIPTORS
end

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

# An `Epilogue` is found again by the structure of its IR (see `intern`).
@testset "structure of IR" begin
    a, b = sample_function(), sample_function()
    @test RegionIR.structural_hash(a) == RegionIR.structural_hash(b)
    @test RegionIR.isequivalent(a, b)
    # A literal is part of the structure, by value and by type.
    for scale in (3.0f0, 2.0, 2)
        other = sample_function(; scale)
        @test RegionIR.structural_hash(a) != RegionIR.structural_hash(other)
        @test !RegionIR.isequivalent(a, other)
    end
end

@testset "inlining structured code" begin
    V, W = Vec{16, Float32}, Vec{16, BFloat16}
    world = Base.get_world_counter()
    structured(f, types) = only(RegionIR.code_structured(f, types; profile = :single_exit, interp = IRONInterpreter(), world))
    ir = RegionIR.IR(RegionIR.JuliaInfo, Any[Nothing, V, W]; world)
    builder = RegionIR.Builder(ir)
    _, x, bias = RegionIR.arguments(ir, RegionIR.ROOT)
    plus, T = structured(+, (V, W))
    @test T === V
    total = RegionIR.inline!(builder, plus, Any[RegionIR.Literal(+), x, bias])
    relu, _ = structured(fuse_relu, (V,))
    result = RegionIR.inline!(builder, relu, Any[RegionIR.Literal(fuse_relu), total])
    RegionIR.return!(builder, result)
    RegionIR.verify(ir; profile = :single_exit)
    @test result isa RegionIR.Value && RegionIR.type(ir, result) === V
    # The calls are of functions that are known, whatever they were read from.
    RegionIR.walk(ir) do op
        RegionIR.kind(ir, op) in (k"julia.call", k"julia.invoke") || return
        @test RegionIR.callee(ir, op) !== nothing
    end
    # A function that returns from both arms of a branch gives the branch a result.
    branches(x::Int) = x > 0 ? 1 : 2
    early, _ = structured(branches, (Int,))
    scratch = RegionIR.IR(RegionIR.JuliaInfo, Any[Nothing, Int]; world)
    y = RegionIR.inline!(RegionIR.Builder(scratch), early, Any[RegionIR.Literal(branches), RegionIR.arguments(scratch, RegionIR.ROOT)[2]])
    @test RegionIR.kind(scratch, RegionIR.defining_op(scratch, y)) == k"core.if"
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
        layer(p, W3, h2, q -> IRON.column_softmax(unevaluated.(lazy(+, q, b3))).broadcast),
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

    # Tile kernels run it as one launch, each stage as a call of a kernel.
    let
        run, found = IRON.run_ir(ops)
        body_kinds(l) = [string(RegionIR.kind(run, op)) for op in RegionIR.ops(run, RegionIR.region(run, l, :body))]
        @test map(body_kinds, found) == [[fill("nputile.stage", 4); "core.yield"]]
        given, values, scheduled = IRON.schedule(ops)
        @test all(splat(===), zip(given, arrays_of_run)) && values == Any[0.5f0]
        @test [l.statements for l in scheduled] == [1:4] && only(scheduled).numbers == [1]
        @test length(only(scheduled).tiles.stages) == 4 && only(scheduled).tiles.floats == [1]
        # The arrays of a call are those of its kernel's arguments among the
        # launch's: the destination, the operands and the vectors of the function.
        @test only(scheduled).arrays == [1, 2, 4, 5, 6, 7, 8, 10, 3, 9]
        @test [s.arrays for s in only(scheduled).tiles.stages] == [[3, 1, 2, 9], [5, 4, 3, 9], [7, 6, 5], [8, 6, 5, 10]]
        @test last(IRON.schedule(ops)) === scheduled
    end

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
    # A tile kernel loads the arguments of a function as it loads the
    # operands: where the stage before left them.
    @test length(last(IRON.run_ir(dependent))) == 1
    # The launches of an expression, as IR, without running them.
    printed(f) = (io = IOBuffer(); IRON.@device_code_npu io = io f(); String(take!(io)))
    shown = printed(() -> @fuse h1 .= fuse_relu.(W1 * x .+ b1))
    @test occursin("npu.launch", shown) && occursin("nputile.stage", shown)
    @test_throws "has no defined contents" Array(h1)
    @test occursin("has no matrix products", printed(() -> nothing))
    function with(build, types...)
        ir = RegionIR.IR(Any[Nothing, types...])
        RegionIR.setlayer!(ir, NPUTypes())
        b = RegionIR.Builder(ir)
        build(b, RegionIR.arguments(ir, RegionIR.ROOT)[2:end]...)
        RegionIR.return!(b, RegionIR.Literal(nothing))
        return problems(ir)
    end
    M, V = Arr{BFloat16, 2}, Arr{Float32, 2}
    product!(b, x, y; type = V) = RegionIR.value!(b, k"npu.matmul", x, y; type, attributes = (; size = (1, 1, 1), turned = false))
    @test isempty(with((b, x, y, c) -> RegionIR.value!(b, k"npu.store", product!(b, x, y), c; type = V), M, M, V))
    @test occursin("multiplied as one element type", only(with((b, x, y) -> product!(b, x, y), M, Arr{Int8, 2})))
    @test occursin("is an $V", only(with((b, x, y) -> product!(b, x, y; type = M), M, M)))
    @test occursin("is not stored into", only(with((b, x, y, c) -> RegionIR.value!(b, k"npu.store", product!(b, x, y), c; type = V), M, M, M)))
    @test occursin("a convolution of two", only(with((b, x, w) -> RegionIR.value!(b, k"npu.conv", x, w; type = V, attributes = (; size = ())), M, M)))
end

@testset "stages as calls of tile kernels" begin
    host(T, dims...) = IRON.NPUArray{T, length(dims)}(nothing, zeros(T, dims...))
    lazy(f, args...) = Broadcast.broadcasted(f, args...)
    function layer(c, W, h, f)
        fused, _, arguments = IRON.fuse(Broadcast.instantiate(f(IRON.MatMul(W, h))))
        return IRON.Statement(fused, c, IRON.MatMul(W, h), arguments)
    end
    biased(b) = q -> lazy(BFloat16, lazy(+, q, b))
    softmax_of(b) = q -> IRON.column_softmax(unevaluated.(lazy(+, q, b))).broadcast
    # The calls of tile kernels of the launches of a run: template, tiles and grid.
    constant(stage) = only(T for T in stage.kernel.argtypes.parameters if T <: IRON.NPUTile.Constant).parameters[2]
    launches(statements) = IRON.launches_of(statements)
    # What `f` gives, or `nothing` where tile kernels compute no launch for it.
    function taken(f)
        try
            return f()
        catch e
            (e isa ErrorException && startswith(e.msg, "IRON: the NPU does not compute")) || rethrow()
            return nothing
        end
    end
    calls(statements) = [
        launch.tiles === nothing ? nothing : [(s.kernel.f, constant(s), s.grid) for s in launch.tiles.stages]
            for launch in launches(statements)
    ]

    # The rules of `nputile.stage`: a call of an analyzed kernel has its
    # arguments and the extents of its grid, and one whose kernel is yet to be
    # made from a template may have tile sizes after them.
    function stage_problems(; kernel, template = nothing, arguments = 2, axes = 1, stores = (1,), operands = 3, results = 1)
        ir = RegionIR.IR(Any[Nothing, Arr{BFloat16, 2}, Arr{BFloat16, 2}])
        RegionIR.setlayer!(ir, NPUTypes())
        b = RegionIR.Builder(ir)
        y, x = RegionIR.arguments(ir, RegionIR.ROOT)[2:end]
        given = Any[y, x, map(RegionIR.Literal, fill(4, operands - 2))...]
        RegionIR.add!(
            b, k"nputile.stage", given...; types = ntuple(Returns(Arr{BFloat16, 2}), results),
            attributes = (; kernel, template, arguments, axes, stores),
        )
        RegionIR.return!(b, RegionIR.Literal(nothing))
        return [issue.message for issue in RegionIR.verify(ir; throw = false)]
    end
    @test isempty(stage_problems(; kernel = UInt(1)))
    @test occursin("has 4 operands", only(stage_problems(; kernel = UInt(1), operands = 4)))
    @test isempty(stage_problems(; kernel = nothing, template = IRON.fused_columns!, operands = 5))
    @test occursin("an analyzed kernel, or the function", only(stage_problems(; kernel = nothing)))
    @test occursin("among its arguments", only(stage_problems(; kernel = UInt(1), stores = (3,))))
    @test occursin("a result for every array", only(stage_problems(; kernel = UInt(1), results = 2)))

    # The forms of a dense layer, the one to prefer first: tiles of 64 rows,
    # the columns that leave each core one, and the weights in parts where a
    # core does not hold a tile of all their columns.
    forms(M, K, N; limit = typemax(Int), common = nothing) = IRON.dense_forms(M, K, N, nothing, limit, common)
    # Many columns are in groups over bands of the weights, in tiles whose parts
    # are as long as fit; few columns are one tile for each core, and weights
    # of few bands are sent whole.
    groups(M, K, N) = first(filter(form -> form.kind === :groups, forms(M, K, N)))
    @test groups(1024, 1024, 1024) == groups(1024, 1024, 256) == IRON.DenseForm(64, 32, 64, :groups)
    @test groups(1024, 2048, 512) == IRON.DenseForm(64, 16, 128, :groups)
    @test first(forms(1024, 1024, 256)).kind === :groups
    @test first(forms(256, 1024, 1024)).kind === :columns
    @test first(forms(2048, 512, 64)).kind === :bands
    # The groups divide the columns, and their parts those of the weights.
    @test !any(form -> form.kind === :groups, forms(1024, 1024, 250))
    @test !any(form -> form.kind === :groups && 1000 % form.Kp != 0, forms(1024, 1000, 256))
    @test first(forms(512, 128, 1024)) == IRON.DenseForm(64, 32, 64, :groups)
    # A part over bands has at least 64 columns where they divide the weights.
    @test first(forms(1000, 1024, 100)) == IRON.DenseForm(64, 25, 64, :bands)
    # A part has an even number of columns: of 790 the largest divisor up to 129 is 79,
    # and the parts are 128 columns then, the last with padding.
    @test first(forms(235, 790, 333)) == IRON.DenseForm(64, 8, 128)
    @test first(forms(512, 784, 1024)) == IRON.DenseForm(64, 16, 112, :groups)
    @test first(forms(64, 787, 1024)) == IRON.DenseForm(64, 16, 128)
    @test first(forms(10, 128, 1024)) == IRON.DenseForm(16, 16, 128)
    @test first(forms(10, 512, 1024)) == IRON.DenseForm(16, 16, 512)
    @test first(forms(10, 512, 1024; limit = 4096)) == IRON.DenseForm(16, 4, 512)
    @test isempty(forms(130, 65, 264))
    # Few columns are dealt to the four cores of a column of the array, and
    # the weights in bands to the columns of the array.
    @test first(forms(512, 128, 1)) == IRON.DenseForm(64, 1, 128, :bands)
    @test first(forms(512, 784, 64)) == IRON.DenseForm(64, 16, 56, :bands)
    @test IRON.dense_grid(IRON.DenseForm(64, 16, 56, :bands), 512, 64) == (4, 8)
    @test IRON.dense_grid(IRON.DenseForm(64, 16, 112), 512, 1024) == (64,)
    # The parts of weights are a step apart, and overlap where the columns of
    # a tile do not divide those of the weights.
    @test IRON.dense_parts(IRON.DenseForm(64, 16, 112), 784) == 7
    @test IRON.part_step(512, 112) == 100 && IRON.dense_parts(IRON.DenseForm(64, 8, 112, :columns, 100), 512) == 5
    @test IRON.part_step(784, 128) == 82 && IRON.part_step(513, 112) === nothing
    # The terms of a sum have parts of the same columns, those of the widest
    # where the others have a step for them, or else the most that all have one for.
    @test IRON.sum_parts(64, (784, 512)) == (112, [112, 100])
    @test IRON.sum_parts(16, (784, 300)) == (392, [392, 300])
    @test IRON.part_step(512, 392) === nothing && IRON.sum_parts(16, (784, 512)) == (516, [268, 512])
    @test IRON.sum_parts(16, (512, 784)) == (516, [512, 268])
    # The forms with the tiles that the stages of a launch have in common, over
    # columns and over bands: weights of few rows in tiles of the low height.
    both(tm, Kp, step) = [IRON.DenseForm(tm, 8, Kp, kind, step) for kind in (:columns, :groups)]
    @test forms(512, 512, 1024; common = (112, 8, 64, 32, false)) == reverse(both(64, 112, 100))
    @test forms(10, 512, 1024; common = (112, 8, 64, 32, false)) == both(32, 112, 100)
    @test forms(512, 64, 1024; common = (112, 8, 64, 32, false)) == reverse(both(64, 64, 64))
    @test Set(form.kind for form in forms(512, 512, 4; common = (112, 1, 64, 16, false))) == Set((:columns, :bands))

    N = 64
    W, x, b = host(BFloat16, 512, 128), host(BFloat16, 128, N), host(BFloat16, 512)
    dense = layer(host(BFloat16, 512, N), W, x, biased(b))
    @test calls([dense]) == [[(IRON.fused_bands_parts!, (64, 16, 64, 0, 64), (4, 8))]]
    # A result of one column is computed on the cores of four, and takes no
    # more transfers than one of four columns.
    function parts(stage, sizes...)
        kernel = stage.kernel
        plan = IRON.plan_launch(kernel; sizes, stage.grid, stage.integers, reach = IRON.grid_reach(stage.grid))
        held = [maximum(prod(m.padded) for m in plan.mappings if m.access.arg == a) for a in kernel.arrays]
        launch = IRON.StageLaunch(1, plan, Dict(a => b for (b, a) in enumerate(kernel.arrays)), Dict(a => 0 for a in kernel.arrays))
        design = IRON.kernels_design([kernel])
        return [
            sum(length(IRON.stream_parts(IRON.StreamContext(design, launch, slot, share, held, 0))) for share in IRON.launch_shares(plan))
                for slot in 1:3
        ]
    end
    for (M, K) in [(512, 784), (512, 128), (128, 512), (1000, 64)]
        few = map((1, 4)) do n
            statement = layer(host(BFloat16, M, n), host(BFloat16, M, K), host(BFloat16, K, n), biased(host(BFloat16, M)))
            stage = only(only(launches([statement])).tiles.stages)
            stage.kernel.f, parts(stage, (M, n), (M, K), (K, n), (M,))
        end
        first(few[1]) === first(few[2]) && @test last(few[1]) == last(few[2])
        @test sum(last(few[1])) <= 64
    end
    # A result that a launch pads for a later stage, which loads it in taller
    # tiles, is laid out in its padded buffer, and the kernel sees its own
    # rows: as many tiles as on an array of a user's.
    held = IRON.fused_kernel(
        IRON.fused_columns_parts!,
        Tuple{
            IRON.NPUTile.TileArray{BFloat16, 2}, IRON.NPUTile.TileArray{BFloat16, 2}, IRON.NPUTile.TileArray{BFloat16, 2}, Int,
            typeof(IRON.NPUTile.Constant((64, 8, 112, 320, 112))), Type{BFloat16},
        }, nothing,
    )
    for rows in (320, 384)
        sizes = ((300, 1000), (300, 784), (784, 1000))
        plan = IRON.plan_launch(held; sizes, buffers = ((rows, 1000), sizes[2:end]...), grid = (125,), integers = (7,))
        @test sort!(unique(reduce(vcat, (m.trips for m in plan.mappings)))) == [5, 7]
        @test only(m.padded for m in plan.mappings if m.access.kind === :store) == (rows, 1000)
    end
    # The sequence waits for the transfers of a channel in the order in which
    # they were started, as the channel reports them, and never has more than
    # a shim tile has descriptors for: also in the last round of a column with
    # a tile that is moved back, whose transfers follow those of whole rounds
    # in the order of the kernel.
    M, K, N = 512, 784, 1001
    statement = layer(host(BFloat16, M, N), host(BFloat16, M, K), host(BFloat16, K, N), biased(host(BFloat16, M)))
    stage = only(only(launches([statement])).tiles.stages)
    @test stage.kernel.f === IRON.fused_columns_parts!
    plan = IRON.plan_launch(stage.kernel; sizes = ((M, N), (M, K), (K, N), (M,)), stage.grid, stage.integers)
    @test any(IRON.has_overlap, plan.mappings) && all(m -> m.padded == m.dims, plan.mappings)
    design = IRON.kernels_design([stage.kernel])
    launch = IRON.StageLaunch(1, plan, Dict(a => b for (b, a) in enumerate(stage.kernel.arrays)), Dict(a => 0 for a in stage.kernel.arrays))
    lengths = fill(IRON.header_layout(design, 1).length, IRON.TILE_BUFFERS)
    lengths[1:4] = [M * N, M * K, K * N, M]
    shims = Dict(string(name, c) => c - 1 for name in ("own_in", "shared_in", "out_out") for c in 1:8)
    program = IRON.launch_program(design, [launch], lengths, Type[fill(BFloat16, IRON.TILE_BUFFERS)...]; shims)
    @test waits_in_order(program.runtime.sequence)
    # Over rows, each row of cores is sent its tiles on the shim tile of the
    # column of its number, once for every round of the column with the most,
    # and each column its rounds: a column with fewer takes the rest of what its
    # rows are sent, and one with none only that.
    for M in (512, 300)
        statement = layer(host(BFloat16, M, 64), host(BFloat16, M, 784), host(BFloat16, 784, 64), biased(host(BFloat16, M)))
        stage = only(only(launches([statement])).tiles.stages)
        @test IRON.row_kernel(stage.kernel)
        sizes = ((M, 64), (M, 784), (784, 64), (M,))
        plan = IRON.plan_launch(stage.kernel; sizes, stage.grid, stage.integers)
        design = IRON.kernels_design([stage.kernel])
        @test design.rows && !Base.ScopedValues.with(() -> IRON.kernels_design([stage.kernel]).rows, IRON.TILE_ROWS => false)
        # A launch over rows takes up most columns of the array.
        @test IRON.rows_pay([stage.grid], [1], 1) && !IRON.rows_pay([(4, 2)], [10^6], 1) && !IRON.rows_pay([(4, 8), (40,)], [10^6, 1], 1)
        # Where the stages differ, those over most columns have to save enough:
        # nothing where the cores of a column share as much as they have.
        @test IRON.rows_pay([(4, 8), (4, 1)], [10^6, 1], 1) && !IRON.rows_pay([(4, 8), (4, 1)], [10^5, 10^6], 1)
        @test !IRON.rows_pay([(4, 8), (4, 1)], [10^6, 1], 4) && IRON.shared_weight(design.streams) == 4
        launch = IRON.StageLaunch(1, plan, Dict(a => b for (b, a) in enumerate(stage.kernel.arrays)), Dict(a => 0 for a in stage.kernel.arrays))
        lengths = fill(IRON.header_layout(design, 1).length, IRON.TILE_BUFFERS)
        lengths[1:4] .= map(prod, sizes)
        shims = Dict(string(name, c) => c - 1 for name in ("shared_in", "out_out") for c in 1:8)
        foreach(r -> shims["row_in$r"] = IRON.row_column(r) - 1, 1:4)
        program = IRON.launch_program(design, [launch], lengths, Type[fill(BFloat16, IRON.TILE_BUFFERS)...]; shims)
        transfers = filter(op -> op isa IRON.Transfer, program.runtime.sequence)
        shares = IRON.launch_shares(plan)
        most = maximum(share -> share.rounds, shares)
        rows = filter(t -> startswith(t.endpoint.fifo.name, "row_in"), transfers)
        @test sort!(unique(t.endpoint.fifo.name for t in rows)) == ["row_in$r" for r in 1:4]
        @test all(t -> first(first(t.parts)) == IRON.TILE_HEADER_BUFFER || t.repeat == most, rows)
        @test Set(t.endpoint.fifo.name for t in transfers if startswith(t.endpoint.fifo.name, "shared_in")) == Set("shared_in$c" for c in 1:8)
        words, _ = IRON.header_words(design, [launch])
        T = design.streams.eltypes[IRON.OWN_STREAM]
        per_round = IRON.row_objects(design, launch)
        columns = map(1:8) do c
            start = IRON.column_part(design, 1, c) * sizeof(T) ÷ 4
            words[(start + 1):(start + IRON.COLUMN_WORDS)]
        end
        @test sum(first, columns) == plan.reach[2] && all(w -> w[1] * per_round + w[4] == most * per_round, columns)
        @test (M == 300) == any(w -> w[1] == 0, columns)
    end
    # The last part of the weights, which a kernel loads after its loop over
    # the others, is in one part of a transfer with them: a band of 1024
    # columns in one, and all 8 bands of 256 columns of a column of the array.
    for (K, parts) in ((1024, 8), (256, 1))
        plain = only(only(launches([layer(host(Float32, 4096, 16), host(BFloat16, 4096, K), host(BFloat16, K, 16), q -> lazy(identity, q))])).tiles.stages)
        @test plain.kernel.f === IRON.fused_bands_parts!
        plan = IRON.plan_launch(plain.kernel; sizes = ((4096, 16), (4096, K), (K, 16)), plain.grid, plain.integers)
        launch = IRON.StageLaunch(1, plan, Dict(1 => 1, 2 => 2, 3 => 3), Dict(1 => 0, 2 => 0, 3 => 0))
        context = IRON.StreamContext(IRON.kernels_design([plain.kernel]), launch, IRON.SHARED_STREAM, first(IRON.launch_shares(plan)), [4096 * 16, 4096 * K, K * 16], 0)
        @test length(IRON.stream_parts(context)) == parts
    end
    # Where the transfers of a stage over rows do not fit the shim tiles at
    # once, those of the rows and columns go in the order of the kernel, and
    # the sequence waits for each, in the order of its channel, only once all
    # that the kernel takes up to its end is started.
    M, K, N = 132, 700, 300
    W, h = host(Int8, M, K), host(Int8, K, N)
    fused, _, arguments = IRON.fuse(Broadcast.instantiate(lazy(identity, IRON.MatMul(W, h))))
    product = IRON.Statement(fused, host(Int32, M, N), IRON.MatMul(W, h), arguments)
    stage = Base.ScopedValues.with(IRON.DENSE_FORM => IRON.DenseForm(32, 8, 256, :groups, 256)) do
        only(only(launches([product])).tiles.stages)
    end
    # The cores have no elements of 64 bits: a result of them is an error that says so.
    wide, _, given = IRON.fuse(Broadcast.instantiate(lazy(*, IRON.MatMul(W, h), 0.1)))
    @test_throws "at most 32 bits" launches([IRON.Statement(wide, host(Float64, M, N), IRON.MatMul(W, h), given)])
    # The launches of a run are kept for the columns and rows of the array that
    # the scope gives them and for a form that it sets: each of these changes them.
    let turned = IRON.Statement(fused, host(Int32, M, N), IRON.MatMul(host(Int8, K, M)', h), arguments)
        # A first factor that is a transpose is another kernel and another launch, of the same tiles.
        @test turned.kind != product.kind
        given, usual = (only(only(launches([s])).tiles.stages) for s in (turned, product))
        @test IRON.written_kernel(given.kernel.f) === IRON.written_kernel(usual.kernel.f) && given.kernel !== usual.kernel
        @test IRON.kernel_tiles(given.kernel) == IRON.kernel_tiles(usual.kernel)
    end
    let
        kept() = last(IRON.schedule([product]))
        usual = kept()
        @test kept() === usual
        for switch in (IRON.TILE_ROWS => false, IRON.TILE_COLUMNS => 4, IRON.KEEP_SHARED => true, IRON.DENSE_FORM => IRON.DenseForm(32, 8, 256, :groups, 256))
            other = Base.ScopedValues.with(kept, switch)
            @test other !== usual && Base.ScopedValues.with(kept, switch) === other
        end
        @test only(only(Base.ScopedValues.with(kept, IRON.DENSE_FORM => IRON.DenseForm(32, 8, 256, :groups, 256))).tiles.stages).kernel === stage.kernel
        @test kept() === usual
    end
    sizes = ((M, N), (M, K), (K, N))
    plan = IRON.plan_launch(stage.kernel; sizes, stage.grid, stage.integers)
    # The estimate copies the arrays that the launch pads: none here, as the
    # last part of the weights and `x` ends with them.
    padded = [
        maximum(prod(m.padded) for m in plan.mappings if m.access.arg == a) * sizeof(T)
            for (a, s, T) in zip(stage.kernel.arrays, sizes, (Int32, Int8, Int8)) if any(m -> m.access.arg == a && m.padded != s, plan.mappings)
    ]
    @test sort(padded) == sort(IRON.padded_bytes(IRON.DenseForm(32, 8, 256, :groups, 256), M, K, N)) == []
    @test isempty(IRON.padded_bytes(IRON.DenseForm(32, 32, 176, :groups, 176), 132, 704, 300))
    @test length(IRON.padded_bytes(IRON.DenseForm(16, 16, 112, :columns, 112), 10, 100, 1000)) == 3
    @test length(IRON.padded_bytes(IRON.DenseForm(32, 32, 256, :groups, 256), 132, 702, 300)) == 2
    # A core makes the rows of `x` that its last part has in common with the
    # part before zeros, and is sent how many those are: none where the launch
    # pads the parts, as it does if other dimensions with as many elements, in
    # tiles of as many, are padded (the columns of one round of tiles are).
    for (M, K, N) in ((64, 200, 200), (200, 200, 64), (200, 200, 200), (200, 200, 1000), (200, 64, 200)), kind in (:groups, :bands, :columns), tm in (32, 64)
        form = IRON.DenseForm(tm, 64, 64, kind, 64)
        W8, h8 = host(Int8, M, K), host(Int8, K, N)
        fused8, _, arguments8 = IRON.fuse(Broadcast.instantiate(lazy(identity, IRON.MatMul(W8, h8))))
        launch = Base.ScopedValues.with(IRON.DENSE_FORM => form) do
            taken(() -> only(launches([IRON.Statement(fused8, host(Int32, M, N), IRON.MatMul(W8, h8), arguments8)])))
        end
        launch === nothing && continue
        product8 = only(launch.tiles.stages)
        plan = IRON.plan_launch(product8.kernel; sizes = ((M, N), (M, K), (K, N)), product8.grid, product8.integers)
        inner = product8.kernel.arrays[2:3]
        parts_of_x = filter(m -> m.access.arg == inner[2] && m.access.shape[1] < K, plan.mappings)
        @test K == 64 || !isempty(parts_of_x)
        # The size of an array that all of its tiles are in.
        padded_to(arg, d) = maximum(m.padded[d] for m in plan.mappings if m.access.arg == arg)
        for m in parts_of_x
            Kp = m.access.shape[1]
            whole = padded_to(inner[2], 1) == cld(K, Kp) * Kp
            @test whole ? m.last[1] == typemax(Int) : padded_to(inner[2], 1) == K && m.last[1] == K - Kp
            @test whole == (K == N && Kp == m.access.shape[2] && padded_to(inner[2], 2) > N)
            @test plan.values.overlaps[][(inner[2], 1, Kp)] == (whole ? 0 : cld(K, Kp) * Kp - K)
            # The parts of the weights are the same columns.
            @test padded_to(inner[1], 2) == padded_to(inner[2], 1) && all(w -> w.last[2] == m.last[1], filter(w -> w.access.arg == inner[1], plan.mappings))
        end
    end
    # Parts of `Int8` that overlap: the rows that a part has in common with the
    # one before are zeros in it, so every row of `x` counts once.
    @test all(Iterators.product(8:8:2048, (56, 64, 112, 128))) do (K, Kp)
        step = IRON.block_step(K, Kp)
        (K <= Kp || step == Kp) && return true
        counted = zeros(Int, K)
        for p in 1:IRON.dense_parts(IRON.DenseForm(64, 64, Kp, :groups, step), K)
            counted[(step * (p - 1)) .+ ((p == 1 ? 1 : Kp - step + 1):Kp)] .+= 1
        end
        return step % 8 == 0 && 2 * step >= Kp && all(==(1), counted)
    end
    # The tiles of `x` that a core loads of a group make it up whole, or columns of the
    # result would not be stored.
    whole(form) = form.kind !== :groups || form.tn % IRON.loaded_columns(form.tn, form.Kp) == 0
    for W in (Microfloats.Float8_E4M3FN, IRON.MX{Microfloats.Float8_E4M3FN}), K in (256, 512, 1024), N in (100, 200, 202, 300, 400, 808, 1000)
        @test all(whole, IRON.typed_forms(W, BFloat16, 512, K, N, nothing, typemax(Int)))
        @test all(whole(form) for Kp in (32, 64, 128), tn in 1:128 for form in IRON.typed_forms(W, BFloat16, 512, K, N, nothing, typemax(Int), (Kp, tn, 64, 64, false)))
    end
    let W = host(Microfloats.Float8_E4M3FN, 128, 512), x = host(BFloat16, 512, 400)
        fused, _, arguments = IRON.fuse(Broadcast.instantiate(lazy(identity, IRON.MatMul(W, x))))
        statement = IRON.Statement(fused, host(Float32, 128, 400), IRON.MatMul(W, x), arguments)
        forced(tn) = Base.ScopedValues.with(() -> only(launches([statement])).tiles, IRON.DENSE_FORM => IRON.DenseForm(64, tn, 128, :groups))
        @test forced(48) !== nothing
        @test_throws "not whole tiles" forced(50)
    end
    @test IRON.block_step(512, 112) == 80 && IRON.block_step(512, 128) == 128 && IRON.block_step(700, 112) == 112
    for (M, K, N) in ((256, 512, 256), (200, 272, 272), (260, 184, 300))
        W8, h8 = host(Int8, M, K), host(Int8, K, N)
        fused8, _, arguments8 = IRON.fuse(Broadcast.instantiate(lazy(identity, IRON.MatMul(W8, h8))))
        statement = IRON.Statement(fused8, host(Int32, M, N), IRON.MatMul(W8, h8), arguments8)
        step = IRON.block_step(K, 112)
        overlapping(step) = Base.ScopedValues.with(() -> only(launches([statement])).tiles, IRON.DENSE_FORM => IRON.DenseForm(64, 64, 112, :groups, step))
        product8 = only(overlapping(step).stages)
        @test IRON.kernel_tiles(product8.kernel) == (64, 64, 112, step)
        # The launch has every part as it is, without padding `K`.
        mappings = IRON.plan_launch(product8.kernel; sizes = ((M, N), (M, K), (K, N)), product8.grid, product8.integers).mappings
        inner = product8.kernel.arrays[2:3]
        @test all(m -> m.access.arg != inner[1] || m.padded[2] == K, mappings) && all(m -> m.access.arg != inner[2] || m.padded[1] == K, mappings)
        # Parts that are not evenly apart are of no such kernel.
        @test (K - 112) % (step + 8) != 0 && taken(() -> overlapping(step + 8)) === nothing
    end
    # A group of columns is one tile of `x`, or its halves or quarters.
    for tn in (8, 16, 32, 40, 48, 64), Kp in 16:2:128
        n = IRON.loaded_columns(tn, Kp)
        @test tn % n == 0 && (Kp * n <= IRON.GROUP_COLUMN_ELEMENTS || tn == IRON.LOADS_OF_GROUP * n)
    end
    # A core has its columns in the fewest groups, of no more columns than those take.
    @test map(IRON.group_width, (1024, 1000, 300, 257, 100, 10)) == (64, 64, 40, 40, 32, 8)
    @test all(1:3000) do N
        tn, own = IRON.group_width(N), cld(N, IRON.CORE_ROWS)
        tn % 8 == 0 && tn <= 64 && cld(own, tn) == cld(own, 64) && (tn == 8 || cld(own, tn - 8) > cld(own, tn))
    end
    # Weights in low precision are decoded once for every group of columns,
    # which are wide for that.
    for T in (Float8_E4M3FN, IRON.MX{Float8_E4M3FN})
        for (K, N, tn, Kp) in ((512, 1024, 64, 128), (784, 1024, 64, 112), (512, 300, 40, 128), (784, 300, 40, 112))
            @test first(IRON.typed_forms(T, BFloat16, 512, K, N, nothing, typemax(Int))) == IRON.DenseForm(64, tn, Kp, :groups)
        end
    end
    # The last tiles of rows of the weights and of the result are the same rows,
    # padded or moved back: a last tile of `Int8` may only start at a whole
    # 32-bit word, and one of the sums may start at any row.
    for (M, K, N) in ((129, 701, 125), (130, 702, 126), (131, 703, 127), (132, 704, 128), (129, 256, 64), (200, 200, 200), (201, 201, 201)),
            (tm, tn, Kp, kind) in ((32, 8, 256, :columns), (32, 8, 64, :columns), (32, 32, 64, :groups), (128, 32, 64, :groups))
        W8, h8 = host(Int8, M, K), host(Int8, K, N)
        fused8, _, arguments8 = IRON.fuse(Broadcast.instantiate(lazy(identity, IRON.MatMul(W8, h8))))
        launch = Base.ScopedValues.with(IRON.DENSE_FORM => IRON.DenseForm(tm, tn, Kp, kind, Kp)) do
            only(launches([IRON.Statement(fused8, host(Int32, M, N), IRON.MatMul(W8, h8), arguments8)]))
        end
        product8 = only(launch.tiles.stages)
        mappings = IRON.plan_launch(product8.kernel; sizes = ((M, N), (M, K), (K, N)), product8.grid, product8.integers).mappings
        rows = [m.last[1] for m in mappings if m.access.arg in product8.kernel.arrays[1:2]]
        @test length(rows) >= 2 && allequal(rows)
    end
    # Weights of `Int8` of many rows are in tiles of 128, with which a column
    # is sent `x` and reads the weights in runs half as often as with 64, and
    # those of fewer in tiles that more columns have one of.
    for (M, K, N, tm) in [(1000, 1024, 10, 128), (2048, 2048, 16, 128), (3000, 256, 12, 128), (4096, 1024, 32, 128), (500, 700, 30, 128), (450, 900, 24, 64)]
        form = first(IRON.typed_forms(Int8, Int8, M, K, N, nothing, typemax(Int)))
        @test form == IRON.DenseForm(tm, 8, 8192 ÷ tm, :groups)
    end
    # A tile of the last columns of `x` for each core of a column, in tiles of
    # fewer rows, rather than a second group that is sent the weights again.
    @test first(filter(form -> form.hold == 0, IRON.typed_forms(Int8, Int8, 1152, 512, 384, nothing, typemax(Int)))) == IRON.DenseForm(64, 96, 64, :groups)
    # The launch has the first of the forms, in the order of their estimates,
    # whose kernels fit the cores: the forms of larger parts that come first
    # here need more memory than a core has.
    let (M, K, N) = (512, 1024, 256)
        W8, h8 = host(Int8, M, K), host(Int8, K, N)
        fused8, _, arguments8 = IRON.fuse(Broadcast.instantiate(lazy(q -> max(q, Int32(0)), IRON.MatMul(W8, h8))))
        product8 = IRON.Statement(fused8, host(Int32, M, N), IRON.MatMul(W8, h8), arguments8)
        tiles_of(launch) = IRON.kernel_tiles(only(launch.tiles.stages).kernel)[1:3]
        ranked = IRON.typed_forms(Int8, Int8, M, K, N, nothing, typemax(Int))
        fitting = findfirst(ranked) do form
            Base.ScopedValues.with(() -> taken(() -> tiles_of(only(launches([product8])))), IRON.DENSE_FORM => form) !== nothing
        end
        @test fitting > 1 && tiles_of(only(launches([product8]))) == (ranked[fitting].tm, ranked[fitting].tn, ranked[fitting].Kp)
        # A core has the code of `fused_bands_groups!` once, which calls it in
        # a loop, after the loop, and in another loop for few columns.
        kernel8 = only(only(launches([product8])).tiles.stages).kernel
        plan8 = IRON.core_plan(kernel8, IRON.design_streams([kernel8]))
        repeated = IRON.RegionIR.Op[]
        IRON.RegionIR.walk(kernel8.ir) do op
            string(IRON.RegionIR.kind(kernel8.ir, op)) == "core.if" && !(op in plan8.skipped) && IRON.repeated_code(plan8, op) !== nothing && push!(repeated, op)
        end
        @test kernel8.f === IRON.fused_bands_groups! && IRON.repeated_code(plan8, first(repeated)).copies == 3
    end
    @test length(IRON.padded_bytes(IRON.DenseForm(32, 80, 88, :groups, 88), 132, 704, 300)) == 2
    # The columns of the array take the bands of rows in turn where enough of
    # the bytes are in matrices with columns of 4096 bytes or more: the
    # weights of the first two, and the results of the third.
    in_turn = map([(4096, 1024, 32), (5000, 512, 16), (2048, 1024, 256), (2048, 2048, 16), (1024, 1024, 64), (512, 512, 64)]) do (M, K, N)
        W8, h8 = host(Int8, M, K), host(Int8, K, N)
        fused8, _, arguments8 = IRON.fuse(Broadcast.instantiate(lazy(identity, IRON.MatMul(W8, h8))))
        product = only(only(launches([IRON.Statement(fused8, host(Int32, M, N), IRON.MatMul(W8, h8), arguments8)])).tiles.stages)
        IRON.deals_in_turn(IRON.plan_launch(product.kernel; sizes = ((M, N), (M, K), (K, N)), product.grid, product.integers))
    end
    @test in_turn == [true, true, true, false, false, false]
    # The sequence of a stage over rows, whose transfers a shim tile has the
    # descriptors for and which are awaited in the order of their channel.
    function checked_sequence(stage, plan)
        design = IRON.kernels_design([stage.kernel])
        launch = IRON.StageLaunch(1, plan, Dict(a => b for (b, a) in enumerate(stage.kernel.arrays)), Dict(a => 0 for a in stage.kernel.arrays))
        lengths = fill(IRON.header_layout(design, 1).length, IRON.TILE_BUFFERS)
        # The padded arrays of the launch.
        for (b, a) in enumerate(stage.kernel.arrays)
            lengths[b] = maximum(prod(m.padded) for m in plan.mappings if m.access.arg == a)
        end
        shims = Dict(string(name, c) => c - 1 for name in ("shared_in", "out_out") for c in 1:8)
        foreach(r -> shims["row_in$r"] = IRON.row_column(r) - 1, 1:4)
        program = IRON.launch_program(design, [launch], lengths, Type[Int32, Int8, Int8, fill(Int8, IRON.TILE_BUFFERS - 3)...]; shims)
        outstanding = Dict{String, Vector{IRON.Transfer}}()
        in_order, most = true, Dict{Int, Int}()
        for op in program.runtime.sequence
            if op isa IRON.Transfer
                push!(get!(() -> IRON.Transfer[], outstanding, op.endpoint.fifo.name), op)
                tile = shims[op.endpoint.fifo.name]
                held = sum(length(t.parts) for (name, ts) in outstanding if shims[name] == tile for t in ts)
                most[tile] = max(get(most, tile, 0), held)
            else
                queue = outstanding[op.transfer.endpoint.fifo.name]
                in_order &= first(queue) === op.transfer
                filter!(t -> t !== op.transfer, queue)
            end
        end
        @test design.rows && in_order && all(isempty, values(outstanding)) && maximum(values(most)) <= IRON.SHIM_DESCRIPTORS
        return program.runtime.sequence
    end
    of_fifo(sequence, name) = filter(op -> op isa IRON.Transfer && startswith(op.endpoint.fifo.name, name), sequence)
    rows = of_fifo(checked_sequence(stage, plan), "row_in")
    @test all(t -> t.wait && t.repeat == 1 && length(t.parts) <= IRON.ROUND_PARTS, rows) && length(rows) > 4
    # A column of a product of many rounds is sent a band of the weights as one
    # transfer for all 16 groups of columns, and no round waits for the end of
    # the one before it.
    large = Base.ScopedValues.with(IRON.DENSE_FORM => IRON.DenseForm(128, 64, 64, :groups, 64)) do
        W8, h8 = host(Int8, 4096, 256), host(Int8, 256, 4096)
        fused8, _, arguments8 = IRON.fuse(Broadcast.instantiate(lazy(identity, IRON.MatMul(W8, h8))))
        only(only(launches([IRON.Statement(fused8, host(Int32, 4096, 4096), IRON.MatMul(W8, h8), arguments8)])).tiles.stages)
    end
    sequence = checked_sequence(large, IRON.plan_launch(large.kernel; sizes = ((4096, 4096), (4096, 256), (256, 4096)), large.grid, large.integers))
    weights = of_fifo(sequence, "shared_in1")
    @test [(length(t.parts), t.repeat) for t in weights] == [(1, 1); fill((1, 16), 4)]
    awaited(t) = findfirst(op -> op isa IRON.Await && op.transfer === t, sequence)
    @test all(findfirst(==(weights[i + 1]), sequence) < awaited(weights[i]) for i in 2:4)
    # Columns that are no whole groups make the results two parts, with which a
    # round of a column still is queued ahead: its weights are one transfer for all groups.
    for (M, rounds) in ((512, 1), (1024, 2))
        rest = Base.ScopedValues.with(IRON.DENSE_FORM => IRON.DenseForm(64, 64, 112, :groups, 80)) do
            W8, h8 = host(Int8, M, 512), host(Int8, 512, 4040)
            fused8, _, arguments8 = IRON.fuse(Broadcast.instantiate(lazy(identity, IRON.MatMul(W8, h8))))
            only(only(launches([IRON.Statement(fused8, host(Int32, M, 4040), IRON.MatMul(W8, h8), arguments8)])).tiles.stages)
        end
        sequence = checked_sequence(rest, IRON.plan_launch(rest.kernel; sizes = ((M, 4040), (M, 512), (512, 4040)), rest.grid, rest.integers))
        @test count(t -> t.repeat == 16, of_fifo(sequence, "shared_in1")) == rounds
        @test [length(t.parts) for t in of_fifo(sequence, "out_out1")] == fill(2, rounds)
    end
    # A result of few bands is of few columns of the array. The others have no
    # rounds, and one of them shares its shim tile with a row of cores, whose
    # tiles are as many transfers as for any result.
    for M in (10, 100)
        few = Base.ScopedValues.with(IRON.DENSE_FORM => IRON.DenseForm(64, 64, 64, :groups, 64)) do
            W8, h8 = host(Int8, M, 128), host(Int8, 128, 4096)
            fused8, _, arguments8 = IRON.fuse(Broadcast.instantiate(lazy(identity, IRON.MatMul(W8, h8))))
            only(only(launches([IRON.Statement(fused8, host(Int32, M, 4096), IRON.MatMul(W8, h8), arguments8)])).tiles.stages)
        end
        plan = IRON.plan_launch(few.kernel; sizes = ((M, 4096), (M, 128), (128, 4096)), few.grid, few.integers)
        @test few.grid == (4, cld(M, 64)) && length(IRON.launch_shares(plan)) == cld(M, 64)
        checked_sequence(few, plan)
    end
    # One object of many parts, as the padded tiles of the cores of a column, is
    # moved by several transfers.
    pattern(n) = Pair{Int, Any}[1 => IRON.AccessPattern(4i, [(4, 1)]) for i in 0:(n - 1)]
    @test map(length, IRON.whole_objects(pattern(32), 32 * 16, Type[Int32])) == fill(IRON.ROUND_PARTS, 8)
    @test map(length, IRON.whole_objects(pattern(12), 2 * 16, Type[Int32])) == [4, 4, 4]
    @test map(length, IRON.whole_objects(pattern(12), 6 * 16, Type[Int32])) == [6, 6]
    # The kernels of stages with the same code are one.
    again = layer(host(BFloat16, 512, N), host(BFloat16, 512, 128), x, biased(host(BFloat16, 512)))
    stages = only(launches([dense, again])).tiles.stages
    @test stages[1].kernel === stages[2].kernel
    # A function of columns that a tile of the product holds is computed with
    # it, and one of longer columns in a pass of its own over what the first
    # call stores. Such a result is of `Float32`.
    soft(M) = layer(host(Float32, M, N), host(BFloat16, M, 128), x, softmax_of(host(BFloat16, M)))
    @test calls([soft(100)]) == [[(IRON.fused_columns_parts!, (112, 2, 64, 112, 64), (32,))]]
    # The product is stored in the tiles that are padded least to the objects
    # of the stream that they share with those of the pass.
    @test calls([soft(200)]) == [[(IRON.fused_bands_groups!, (64, 8, 128, 0), (4, 4)), (IRON.fused_column_pass!, (208, 2), (32,))]]

    # The stages of a launch are made with smaller tiles where the cores of
    # one design have no room for the kernels otherwise.
    h1, h2 = host(BFloat16, 512, 1024), host(BFloat16, 512, 1024)
    wide = [
        layer(h1, host(BFloat16, 512, 784), host(BFloat16, 784, 1024), biased(b)),
        layer(h2, host(BFloat16, 512, 512), h1, biased(b)),
        IRON.Statement(nothing, host(Float32, 10, 1024), IRON.MatMul(host(BFloat16, 10, 512), h2), Any[]),
    ]
    # Without arguments that are arrays, the kernel is one for results of any rows.
    @test calls(wide[3:3]) == [[(IRON.fused_columns!, (16, 8, 512, 0), (128,))]]
    # The stages of a launch have tiles in common, which the host sends
    # without padding: the same tiles of `x`, and weights in parts of as many
    # columns, of a height that makes the results as many bytes. Parts of 64 do
    # not divide 784, and are 60 apart there.
    @test only(calls(wide)) == [
        (IRON.fused_bands_groups!, (64, 32, 64, 60), (4, 8)), (IRON.fused_bands_groups!, (64, 32, 64, 0), (4, 8)),
        (IRON.fused_bands_groups!, (32, 32, 64, 0), (4, 1)),
    ]
    # A launch over columns has tiles of more columns than a stage has alone
    # only if there is one for every core.
    for N in (256, 1024)
        first_h = host(BFloat16, 128, N)
        few = [
            layer(first_h, host(BFloat16, 128, 784), host(BFloat16, 784, N), biased(host(BFloat16, 128))),
            IRON.Statement(nothing, host(Float32, 10, N), IRON.MatMul(host(BFloat16, 10, 128), first_h), Any[]),
        ]
        @test all(call -> length(last(call)) == 2 || prod(last(call)) >= 32, only(calls(few)))
    end
    # A last stage that takes whole columns runs on that design over rows as
    # well: each core is sent the columns of its row. Batches need not be whole
    # rounds of tiles, and with fewer columns than one it is over columns.
    function whole_columns(M, N)
        first_h, second_h = host(BFloat16, 512, N), host(BFloat16, 512, N)
        return [
            layer(first_h, host(BFloat16, 512, 784), host(BFloat16, 784, N), biased(b)),
            layer(second_h, host(BFloat16, 512, 512), first_h, biased(b)),
            layer(host(Float32, M, N), host(BFloat16, M, 512), second_h, p -> IRON.column_softmax(p).broadcast),
        ]
    end
    spread(form) = form.kind === :spread
    soft = first(IRON.fuse(Broadcast.instantiate(IRON.column_softmax(IRON.MatMul(host(BFloat16, 10, 512), h2)).broadcast)))
    for N in (1024, 1000, 10000)
        found = filter(spread, IRON.dense_forms(10, 512, N, soft, typemax(Int), (64, 16, 64, 32, false)))
        @test only(found) == IRON.DenseForm(32, 16, 64, :spread) && IRON.dense_grid(only(found), 10, N) == (4, 8)
    end
    @test !any(spread, IRON.dense_forms(10, 512, 480, soft, typemax(Int), (64, 16, 64, 32, false)))
    # A softmax of columns that no tile of a product holds is a pass of its own,
    # over rows with any number of columns: the host pads the last ones.
    for N in (1000, 1024)
        one = Base.ScopedValues.with(() -> calls(whole_columns(1000, N)), IRON.PASS_APART => false)
        @test last(only(one)) == (IRON.fused_spread_pass!, (1008, 1), (4, 8))
    end
    # By the rule the pass of this batch is a launch of its own, and so is
    # its product: after the launch of the first two layers.
    apart = calls(whole_columns(1000, 1000))
    @test map(length, apart) == [2, 1, 1] && first(only(last(apart))) === IRON.fused_column_pass!
    # The stages of a launch are over rows or over columns, which can be asked for.
    asked = map((true, false)) do rows
        ir, = IRON.record_run(whole_columns(10, 1024))
        IRON.fuse!(ir)
        members = IRON.stages(ir)
        found = IRON.fused_launch(ir, members, first(IRON.localize([IRON.stage_info(ir, s) for s in members])); rows)
        return IRON.over_rows(IRON.TileKernel[only(stage).kernel for stage in found])
    end
    @test asked == (true, false)
    # The estimate of a stage on all cores is that of what is sent of `x` over rows,
    # whatever its parts, and that of its transfers over columns.
    let W = host(BFloat16, 10, 512), x = host(BFloat16, 512, 4096)
        fused, _, arguments = IRON.fuse(Broadcast.instantiate(IRON.column_softmax(IRON.MatMul(W, x)).broadcast))
        ir, = IRON.record_run([IRON.Statement(fused, host(Float32, 10, 4096), IRON.MatMul(W, x), arguments)])
        IRON.fuse!(ir)
        members = IRON.stages(ir)
        infos = first(IRON.localize([IRON.stage_info(ir, s) for s in members]))
        seconds(Kp, rows) = let
            Base.ScopedValues.with(IRON.DENSE_FORM => IRON.DenseForm(16, 16, Kp, :spread), IRON.TILE_ROWS => rows) do
                IRON.launch_seconds(IRON.fused_launch(ir, members, infos))
            end
        end
        @test seconds(64, true) < 1.1 * seconds(128, true)
        @test seconds(64, false) > 1.5 * seconds(128, false) > 1.5 * seconds(128, true)
    end
    # Where no stage has parts that suit the others, they are of a width that
    # does: 112 columns of 784, 300 and, with the columns of the last stage in
    # one part, 100. As `Int8`, parts of any width end
    # with the weights: 112 columns of 256 are 72 apart.
    rounded(b) = q -> lazy(IRON.shift_round_saturate, Int8, lazy(+, q, b), 7)
    function network(T, sizes, N)
        hs = [host(T, K, N) for K in sizes]
        bias(M) = T === Int8 ? rounded(host(Int32, M)) : biased(host(BFloat16, M))
        return [layer(hs[i + 1], host(T, sizes[i + 1], sizes[i]), hs[i], bias(sizes[i + 1])) for i in 1:(length(sizes) - 1)]
    end
    @test only(calls(network(BFloat16, (784, 300, 100, 10), 64))) == [
        (IRON.fused_bands_parts!, (64, 16, 112, 0, 112), (4, 5)),
        (IRON.fused_bands_parts!, (64, 16, 112, 0, 94), (4, 2)),
        (IRON.fused_columns!, (64, 16, 100, 64), (4,)),
    ]
    @test only(calls(network(Int8, (784, 256, 64), 64))) == [
        (IRON.fused_bands_groups!, (64, 16, 112, 0), (4, 4)), (IRON.fused_bands_groups!, (64, 16, 112, 72), (4, 1)),
    ]
    # So have layers of `BFloat16` all 96 columns of the last weights. With few
    # columns of `x`, copying a tile from several objects costs less than a last
    # stage over bands does, and with many it costs more. The tiles have 64 rows,
    # with which half as many columns of the array are sent `x`, although the
    # first stage alone has tiles of 32.
    function sums_last(sizes, N)
        K, b = sizes[end - 1], host(BFloat16, sizes[end])
        first_ones = network(BFloat16, sizes[1:(end - 1)], N)
        sums = layer(host(Float32, sizes[end], N), host(BFloat16, sizes[end], K), last(first_ones).dest, q -> lazy(+, q, b))
        return only(calls([first_ones; sums]))
    end
    @test sums_last((600, 96, 24), 1) == [
        (IRON.fused_bands_parts!, (64, 1, 96, 0, 84), (4, 2)), (IRON.fused_columns!, (32, 1, 96, 32), (1,)),
    ]
    @test sums_last((512, 128, 32), 16) == [
        (IRON.fused_bands_parts!, (64, 4, 128, 0, 128), (4, 2)), (IRON.fused_bands!, (32, 4, 128, 0), (4, 1)),
    ]
    @test last(sums_last((784, 256, 128, 10), 100))[1] === IRON.fused_bands_parts!
    # Layers with weights of 784, 72 and 72 columns have the 72 of the last two
    # in common: only equal tiles are in strips on the streams of one design.
    stages = only(launches(network(Int8, (784, 72, 72, 10), 72))).tiles.stages
    @test allequal(stage -> IRON.kernel_tiles(stage.kernel)[1:3], stages)
    streams = IRON.kernels_design(unique(IRON.kernel_identity, [stage.kernel for stage in stages])).streams
    @test IRON.in_strips(streams, IRON.OWN_STREAM) && IRON.in_strips(streams, IRON.SHARED_STREAM)
    # The two wide layers save a design over rows more than the last costs it,
    # which is over bands for that.
    @test only(calls(network(Int8, (784, 512, 512, 10), 1024))) == [
        (IRON.fused_bands_groups!, (64, 64, 128, 0), (4, 8)), (IRON.fused_bands_groups!, (64, 64, 128, 0), (4, 8)),
        (IRON.fused_bands_groups!, (64, 64, 128, 0), (4, 1)),
    ]
    # Over columns a stream of a column is sent `x` for four cores. A round of
    # more groups of columns than a shim tile has descriptors for waits for the
    # one before it there, and is queued over rows.
    int8(form, M, K, N; over = true, sums = true) = IRON.dense_time(form, M, K, N, Int8, Int8; rows = over, sums)
    groups = IRON.DenseForm(64, 64, 56, :groups)
    @test int8(groups, 512, 784, 1024; over = false) > 1.25 * int8(groups, 512, 784, 1024)
    many = IRON.DenseForm(128, 64, 64, :groups)
    @test int8(many, 512, 512, 4096; over = false) > 4 * int8(many, 512, 512, 2048; over = false)
    @test int8(many, 4096, 512, 4096) < 2.2 * int8(many, 4096, 512, 2048)
    # Sums that are stored as they are do not leave a core from strips in tiles
    # of more than 255 columns, so a product that is wide is in narrower ones.
    strips(form; sums) = IRON.takes_strips(form, 512, sums)
    broad = IRON.DenseForm(32, 256, 32, :groups)
    @test !strips(broad; sums = true) && strips(broad; sums = false) && strips(many; sums = true)
    @test int8(broad, 512, 512, 1024) > int8(broad, 512, 512, 1024; sums = false)
    for (M, K, N) in ((512, 512, 1024), (256, 256, 1024), (512, 512, 2048), (1024, 512, 2048), (256, 1024, 4096), (512, 512, 4096))
        form = first(IRON.typed_forms(Int8, Int8, M, K, N, nothing, typemax(Int)))
        @test IRON.takes_strips(form, K, true)
    end
    # Where it pays, a memory tile holds several tiles of `x`, which `@fuse` has
    # to say for all loads of its template for the design to do so.
    for (hold, sizes) in ((512, (1024, 1024, 1024)), (256, (512, 1280, 768)), (256, (64, 256, 64)))
        M, K, N = sizes
        left, right, sums = host(Int8, M, K), host(Int8, K, N), host(Int32, M, N)
        plain, _, none = IRON.fuse(Broadcast.instantiate(lazy(identity, IRON.MatMul(left, right))))
        launch = Base.ScopedValues.with(IRON.DENSE_FORM => IRON.DenseForm(64, 64, 64, :groups, 64, hold)) do
            only(launches([IRON.Statement(plain, sums, IRON.MatMul(left, right), none)]))
        end
        stage = only(launch.tiles.stages)
        @test IRON.kernel_tiles(stage.kernel) == (64, 64, 64, 0, hold)
        @test IRON.stages_memory(IRON.TileKernel[stage.kernel], [stage], [map(size, (sums, left, right))[findfirst(==(b), stage.arrays)] for b in 1:3]).held == hold ÷ 64
    end
    # The weights stay in the memory tiles where sending them again for every group of
    # columns would take longer, which the estimate tells as the launch does.
    for (M, K, N, form, kept) in (
            (1024, 1024, 1024, (64, 64, 128, 1024), true), (2048, 2048, 2048, (64, 64, 128, 1024), true),
            (1024, 2048, 512, (64, 64, 128, 512), true), (512, 512, 512, (64, 64, 128, 512), false),
            (3000, 512, 200, (128, 32, 64, 512), false), (1984, 256, 512, (128, 16, 64, 256), true),
            (1000, 1000, 1000, (128, 32, 40, 0), true), (256, 1024, 4096, (32, 32, 256, 1024), true),
        )
        tm, tn, Kp, hold = form
        wanted = IRON.DenseForm(tm, tn, Kp, :groups, Kp, hold)
        left, right, sums = host(Int8, M, K), host(Int8, K, N), host(Int32, M, N)
        plain, _, none = IRON.fuse(Broadcast.instantiate(lazy(identity, IRON.MatMul(left, right))))
        launch = Base.ScopedValues.with(IRON.DENSE_FORM => wanted) do
            only(launches([IRON.Statement(plain, sums, IRON.MatMul(left, right), none)]))
        end
        # So does that of a layer, whose bias is of other elements than its weights.
        layer8, _, bias = IRON.fuse(Broadcast.instantiate(lazy(IRON.shift_round_saturate, Int8, lazy(+, IRON.MatMul(left, right), host(Int32, M)), 9)))
        narrow = host(Int8, M, N)
        with_bias = Base.ScopedValues.with(IRON.DENSE_FORM => wanted) do
            only(launches([IRON.Statement(layer8, narrow, IRON.MatMul(left, right), bias)]))
        end
        @test with_bias.tiles !== nothing
        for (given, some, out) in ((launch, (sums, left, right), 4), (with_bias, (narrow, left, right, only(bias)), 1))
            stage = only(given.tiles.stages)
            arrays = [map(size, some)[findfirst(==(b), stage.arrays)] for b in eachindex(some)]
            memory(keep) = Base.ScopedValues.with(() -> IRON.stages_memory(IRON.TileKernel[stage.kernel], [stage], arrays), IRON.KEEP_SHARED => keep)
            @test memory(nothing).kept == IRON.int8_kept(wanted, M, K, N, true, out, length(some) > 3)
            @test memory(true).kept && !memory(false).kept
        end
    end
    # The results of a round tell that the memory tile has sent what it keeps for it. A launch whose
    # kernel stores nothing in its rounds has none, so its weights are not kept.
    for stored in ([1], [0], [1, 0], [1, 1])
        arrays = IRON.NPUArray[host(Int32, 2048, 2048), host(Int8, 2048, 128), host(Int8, 128, 2048)]
        calls = [IRON.tile_call(stored_or_not!, (arrays..., n); grid = (4, 32)) for n in stored]
        kernel = IRON.analyzed(first(calls))
        stages = [IRON.TileStage(kernel, call, arrays) for call in calls]
        memory = Base.ScopedValues.with(() -> IRON.stages_memory(IRON.TileKernel[kernel], stages, map(size, arrays)), IRON.KEEP_SHARED => true)
        @test memory.kept == all(==(1), stored)
    end
    # The tasks of a launch take no more descriptors than the memory tile has left.
    let form = IRON.DenseForm(64, 64, 128, :groups, 128, 0), room = IRON.int8_kept_bytes(form, 1)
        used(K, beside) = IRON.int8_kept_descriptors(form, 2048, K, 2048, room, beside)
        @test used(2048, false) == (received = 7, sent = 5) && used(2048, true) == (received = 5, sent = 6)
        @test all(K -> IRON.descriptors_fit(used(K, true)) && IRON.descriptors_fit(used(K, false)), 128:128:(room ÷ 64))
        @test IRON.descriptors_fit((received = 12, sent = 8)) && !IRON.descriptors_fit((received = 13, sent = 1))
        @test !IRON.descriptors_fit((received = 2, sent = 17)) && !IRON.descriptors_fit((received = 12, sent = 9))
    end
    # Parts in host memory are as many runs as they have elements apart.
    @test IRON.part_runs([(128, 2048), (64, 1)]) == 128 && IRON.part_runs([(2, 100000), (128, 64), (64, 1)]) == 2
    @test IRON.part_runs([(4, 9), (8, 1), (1, 5)]) == 4 && IRON.part_runs([(64, 2)]) == 64 && IRON.part_runs([(3, 999), (256, 1)], 128) == 6
    # Halves of a memory tile are not whole banks, which these weights would not fit.
    @test IRON.int8_kept_bytes(IRON.DenseForm(64, 88, 128, :groups, 128, 384), 4) == 276480 >= 64 * 4224
    # Such a form goes right before the one without, where the estimate says that
    # it pays and the rows of `x` are whole objects of the memory tile.
    of_bytes(M, K, N; out = 4) = IRON.typed_forms(Int8, Int8, M, K, N, nothing, typemax(Int); out)
    sent(f) = Base.ScopedValues.with(f, IRON.KEEP_SHARED => false)
    held(M, K, N; out = 4) = [form.hold for form in sent(() -> of_bytes(M, K, N; out))]
    @test first(held(1024, 1024, 1024)) == first(held(2048, 2048, 2048)) == 512
    # Few columns gain from it too, but those of 128 a tile lose with 512 rows.
    @test first(held(1024, 1024, 128)) == 512 && first(held(512, 512, 512)) != 512
    @test all(iszero, held(1024, 1000, 1024))
    @test first(held(128, 256, 32)) == 0
    sent() do
        forms = IRON.typed_forms(Int8, Int8, 1024, 1024, 1024, nothing, typemax(Int))
        plain = filter(form -> form.hold == 0, forms)
        @test issorted(plain; by = form -> IRON.dense_time(form, 1024, 1024, 1024, Int8, Int8))
        tiles(form) = (form.tm, form.tn, form.Kp, form.kind)
        @test all(i -> forms[i].hold == 0 || tiles(forms[i]) == tiles(forms[i + 1]), eachindex(forms))
    end
    # Those whose memory tiles keep the weights come first where they pay, in the order of the
    # estimate, and nowhere else.
    keeps(form, dims...) = IRON.int8_kept(form, dims..., IRON.alone_over_rows(form, dims[1], dims[3]), 4)
    for (dims, pays) in (((2048, 2048, 2048), true), ((4096, 4096, 4096), true), ((256, 1024, 4096), true), ((512, 512, 512), false), ((1984, 256, 512), false), ((1024, 4096, 512), false))
        all_forms = of_bytes(dims...)
        @test keeps(first(all_forms), dims...) == pays
        n = pays ? count(form -> keeps(form, dims...), all_forms) : 0
        @test all(form -> keeps(form, dims...), all_forms[1:n])
        @test issorted(all_forms[1:n]; by = form -> IRON.groups_time(form, dims..., 4; kept = true))
        # Else the forms are those of launches that all send their weights.
        @test pays || all_forms == sent(() -> of_bytes(dims...))
    end
    # A transfer goes at most 4 MB from one column to the next.
    function tall(M)
        left, right = host(Int8, M, 8), host(Int8, 8, 1)
        plain, _, none = IRON.fuse(Broadcast.instantiate(lazy(identity, IRON.MatMul(left, right))))
        return launches([IRON.Statement(plain, host(Int32, M, 1), IRON.MatMul(left, right), none)])
    end
    @test length(tall(2^20)) == 1
    @test_throws "a matrix of `Int32` can have at most 1048576 rows, got 1048577; multiply in several parts" tall(2^20 + 1)
    # A small product is in tiles of more rows on fewer columns of the array,
    # which have fewer transfers to start.
    @test first(IRON.typed_forms(Int8, Int8, 128, 256, 32, nothing, typemax(Int))).tm == 64
    # No part of up to 129 columns suits these three. A launch of tiles that
    # are padded is still less than three designs in turns.
    @test [launch.statements for launch in launches(network(BFloat16, (792, 528, 730, 64), 64))] == [1:3]
    @test !IRON.switches_pay(700, 60, 3) && IRON.switches_pay(30_000, 60, 3) && !IRON.switches_pay(30_000, 29_000, 3)
    # Kernels whose code a build found to be too much for a core together are
    # not in one launch from then on.
    try
        kernels = sort([s.kernel.id for s in only(launches(wide)).tiles.stages[1:2]])
        @lock IRON.TILE_KERNELS_LOCK (push!(IRON.PROGRAM_OVERFLOWS, kernels); empty!(IRON.KERNELS_FIT))
        @test all(launch -> !issubset(kernels, [s.kernel.id for s in launch.tiles.stages]), launches(wide))
    finally
        IRON.empty_plans!()
    end
    @test [launch.statements for launch in launches(wide)] == [1:3]
end
