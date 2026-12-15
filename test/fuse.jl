# Tests for the `npu` dialect of RegionIR that `@fuse` records into: its kinds
# and type rules, and what this package adds to RegionIR for it. None of them
# needs the toolchain or an NPU.

import RegionIR
using RegionIR: @k_str
using IRON: Arr, Chunked, NPUTypes, lanes, build_map!, BodyArgument, BodyLiteral, BodyCall,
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

    # The kinds have no effects but `npu.store`, so what nothing uses goes.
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
    @test isempty(with((b, input) -> RegionIR.value!(b, k"npu.matmul", input(Arr{BFloat16, 2}, 1), input(Arr{Float8_E4M3FN, 2}, 2); type = Arr{Float32, 2})))
    @test isempty(with((b, input) -> RegionIR.value!(b, k"npu.matmul", input(Chunked{Packed{Float8_E4M3FN}}, 1), input(Arr{BFloat16, 2}, 2); type = Arr{Float32, 2})))
    @test only(with((b, input) -> RegionIR.value!(b, k"npu.matmul", input(Arr{BFloat16, 2}, 1), input(Arr{Int8, 2}, 2); type = Arr{Float32, 2}))) ==
        "$(Arr{BFloat16, 2}) and $(Arr{Int8, 2}) are not operands of one matrix product"
    @test occursin("this product is an", only(with((b, input) -> RegionIR.value!(b, k"npu.matmul", input(Arr{Int8, 2}, 1), input(Arr{Int8, 2}, 2); type = Arr{Float32, 2}))))
    @test occursin("not operands of one", only(with((b, input) -> RegionIR.value!(b, k"npu.matmul", input(Arr{Packed{Float8_E4M3FN}, 2}, 1), input(Arr{BFloat16, 2}, 2); type = Arr{Float32, 2}))))
    @test occursin("columns of an", only(with((b, input) -> RegionIR.value!(b, k"npu.reduce_cols", input(Arr{Int32, 2}, 1); type = Arr{Float32, 2}, attributes = (; op = +)))))
    @test only(with((b, input) -> RegionIR.value!(b, k"npu.reduce_cols", input(Arr{Float32, 2}, 1); type = Arr{Float32, 2}, attributes = (; op = min)))) ==
        "columns are reduced with `max` or `+`, not `min`"
    @test occursin("is pooled", only(with((b, input) -> RegionIR.value!(b, k"npu.pool", input(Arr{BFloat16, 4}, 1); type = Arr{BFloat16, 4}, attributes = (; window = 2)))))
    @test occursin("is narrowed", only(with((b, input) -> RegionIR.value!(b, k"npu.narrow", input(Arr{Float32, 2}, 1), RegionIR.Literal(7); type = Arr{Int8, 2}))))
    @test occursin("literal integer", only(with((b, input) -> RegionIR.value!(b, k"npu.narrow", input(Arr{Int32, 2}, 1), RegionIR.Literal(40); type = Arr{Int8, 2}))))
    @test occursin("cannot be stored", only(with((b, input) -> RegionIR.add!(b, k"npu.store", input(Arr{BFloat16, 2}, 1), input(Arr{Float32, 2}, 2)))))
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
    # A function that returns from inside a branch is not copied wrongly.
    branches(x::Int) = x > 0 ? 1 : 2
    early, _ = structured(branches, (Int,))
    scratch = RegionIR.IR(Any[Nothing, Int])
    if any(op -> RegionIR.kind(early, op) == k"core.if", RegionIR.ops(early, RegionIR.ROOT)) &&
            RegionIR.kind(early, RegionIR.terminator(early, RegionIR.ROOT)) != k"core.return"
        @test_throws "returns from inside" inline!(scratch, RegionIR.ROOT, early, Any[RegionIR.Literal(branches), RegionIR.arguments(scratch, RegionIR.ROOT)[2]])
    end
end
