# Tests for `@fuse` as a pass over typed code (`src/fuse/program.jl`). None of
# them needs the toolchain or an NPU: the stages are written to a list and not run.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

using IRON: Recorder, Kept, compile_fused

pass_relu(x) = max(x, zero(x))
# A helper that is no fused function itself.
pass_layer(W, x, b) = pass_relu.(W * x .+ b)
pass_dense!(y, W, x, b) = (y .= BFloat16.(pass_layer(W, x, b)); y)
function pass_layers!(y, x, Ws, bs)
    h = x
    for l in eachindex(Ws)
        h = BFloat16.(pass_layer(Ws[l], h, bs[l]))
    end
    y .= h .+ x
    return y
end
pass_half_typed!(y, x, W, Ws) = (y .= BFloat16.(W * x) .+ x; y .= BFloat16.(Ws[1] * y); y)
pass_typed(W, x, T) = T.(W * x)
pass_chain(W, x, V) = BFloat16.(V * BFloat16.(pass_relu.(W * x)))
function pass_given_on(W, x, V)
    h = BFloat16.(pass_relu.(W * x))
    mul!(h, V, BFloat16.(h .+ h))
    return h
end
# Functions of a product that its cores compute with it.
function pass_shares(W, x, b)
    h = pass_relu.(W * x .+ b)
    return h ./ sum(h; dims = 1)
end
pass_normed(W, x, b) = BFloat16.(layernorm(W * x .+ b))
pass_sums(x) = x ./ sum(x; dims = 1)
pass_quantized!(y, W, x, b, shift) = (y .= shift_round_saturate.(Int8, pass_relu.(W * x .+ b), shift); y)
# Fused functions that a fused function calls are part of it.
@fuse pass_fused_layer(W, x, b) = BFloat16.(pass_relu.(W * x .+ b))
@fuse pass_fused_two(W, V, x, b) = pass_fused_layer(V, pass_fused_layer(W, x, b), b)
# A product that two stages use, and a stage in a branch.
function pass_twice(W, x, b)
    h = W * x
    return BFloat16.(h .+ b), BFloat16.(pass_relu.(h))
end
function pass_branch(W, x, b, n)
    h = W * x
    y = BFloat16.(h .+ b)
    if n > 1
        y = BFloat16.(pass_relu.(h) .+ y)
    end
    return y
end
function pass_later(W, x, b)
    h = pass_relu.(W * x .+ b)
    p = h ./ sum(h; dims = 1)
    return p, BFloat16.(h)
end
pass_refused!(y, W, x, full) = (y .= layernorm(W * x .+ full); y)
# A sum of two products, with a `reshape` to a size of the other operand
# between them, whose check of the size can only throw.
pass_reshaped_sum!(y, U, x, V, p) = (y .= BFloat16.(U * x .+ V * reshape(p, :, size(x, 2))); y)
# Another array on the buffer of one that a stage stores.
function pass_reshaped!(y, h, W, x, b)
    h .= BFloat16.(pass_relu.(W * x .+ b))
    y .= BFloat16.(W * reshape(h, 16, :))
    return y
end
# Code that is not about arrays and too large to inline: a call.
@noinline pass_note(n) = (n * 7) % 5 + 2
pass_noted!(y, W, x, b, n) = (m = pass_note(n); y .= BFloat16.(pass_relu.(W * x .+ b) .* Float32(m)); y)
pass_reads(W, x) = Array(W * x)
const PASS_CALLS = Ref(0)
pass_counts(W, x) = (PASS_CALLS[] += 1; BFloat16.(W * x))

# A function that holds an array.
struct PassHolding{B}
    b::B
end
(h::PassHolding)(y, W, x) = (y .= BFloat16.(pass_relu.(W * x .+ h.b)); y)
# A call from compiled code, with the type of the closure known.
@noinline call_compiled_code(call::C, f::F, r::Recorder, args::Tuple) where {C, F} = call(f, r, 0, args)

@testset "@fuse as a pass over typed code" begin
    y, W, x, b = host_array(BFloat16, 8, 4), host_array(BFloat16, 8, 16), host_array(BFloat16, 16, 4), host_array(BFloat16, 8)
    code = compile_fused(pass_dense!, typeof((y, W, x, b)))
    # The product, the helper's broadcast and the caller's are one stage.
    @test length(code.stages) == 1
    # The text of a stage with the numbers of its values left out.
    text(stage) = replace(stage, r"%\d+" => "%")
    @test occursin("of = % * %, f = p -> BFloat16(pass_relu(p + %)), into = true", text(only(code.stages)))
    @test occursin("fuse_value", code.before) && !occursin("fuse_value", code.marked)
    # Every computed array is a stage at first: the product, the helper's
    # broadcast and the store. Joined, they are one, which is lowered to a call.
    @test count("npu.fused", code.marked) == 3 && count("npu.fused", code.after) == 1
    @test occursin("joined_store!", code.lowered) && !occursin("npu.fused", code.lowered)

    # Compiled code that calls the closure passes it its arguments rightly.
    # On Julia 1.13 a compiled call of an opaque closure reads its arguments
    # wrongly if three or more are boxed and none is not
    # (JuliaLang/julia#65933). The closure takes the arguments of the fused
    # function in one tuple, so only the function and the recorder can be
    # boxed arguments of their own, and it takes an `Int` besides.
    @test Tuple(typeof(code.call).parameters[1].parameters[2:3]) == (Recorder, Int)
    r = Recorder()
    r.kept = Kept(code.slots)
    for _ in 1:3
        IRON.reset!(r)
        @test call_compiled_code(code.call, pass_dense!, r, (y, W, x, b)) === y
        @test length(r.arrays) == 4 && all(map(===, r.arrays, (W, x, b, y)))
        @test length(r.kinds) == 1
    end
    # The same with a function that holds a value and is boxed itself.
    holding = PassHolding(b)
    held = compile_fused(holding, typeof((y, W, x)))
    r.kept = Kept(held.slots)
    for _ in 1:3
        IRON.reset!(r)
        @test call_compiled_code(held.call, holding, r, (y, W, x)) === y
        @test length(r.arrays) == 4 && all(map(===, r.arrays, (W, x, b, y)))
    end

    # A stage in a loop is an error: a function is one list of stages.
    Ws, bs = [host_array(BFloat16, 16, 16) for _ in 1:3], [host_array(BFloat16, 16) for _ in 1:3]
    y2 = host_array(BFloat16, 16, 4)
    @test_throws r"the stage at .*fuse_pass.jl:\d+.* is in a loop" compile_fused(pass_layers!, typeof((y2, x, Ws, bs)))

    # A type that is an argument is known to the pass.
    typed = compile_fused(pass_typed, IRON.types_of((W, x, BFloat16)))
    @test occursin("f = p -> BFloat16(p), into = false, kept = false", only(typed.stages))
    @test IRON.types_of((W, BFloat16)) == Tuple{typeof(W), IRON.TypeArgument{BFloat16}}

    # An array that only stages use is kept, the one that is returned is not;
    # one that a store gives on to the caller is not either.
    chain = compile_fused(pass_chain, typeof((W, x, host_array(BFloat16, 8, 8))))
    @test occursin("kept = true", chain.stages[1]) && occursin("kept = false", chain.stages[2]) && chain.slots == 3
    given_on = compile_fused(pass_given_on, typeof((W, x, host_array(BFloat16, 8, 8))))
    @test occursin("kept = false", given_on.stages[1]) && occursin("into = true", given_on.stages[end])

    # The sums of the columns are part of the stage of the product, which is
    # then in it twice and is one operation.
    shares = compile_fused(pass_shares, typeof((W, x, b)))
    @test count("npu.fused", shares.marked) == 4
    @test occursin("of = % * %, f = p -> pass_relu(p + %) / sum(pass_relu(p + %); dims = 1)", text(only(shares.stages)))
    @test occursin("whole_value!", shares.lowered)
    normed = compile_fused(pass_normed, typeof((W, x, b)))
    @test occursin("f = p -> BFloat16(layernorm(p + %; eps = 1.0f-5))", text(only(normed.stages)))
    # Of an array that no operation of the function computes, they are an error.
    @test_throws "`sum` at" compile_fused(pass_sums, typeof((x,)))

    # A product that more than one stage uses, or one stage and other code,
    # is a stage of its own and is computed once.
    code = compile_fused(pass_twice, typeof((W, x, b)))
    @test count(" * ", code.after) == 1
    @test occursin(r"of = %\d+ \* %\d+, f = (identity|p -> pass_relu\(p \+ %\d+\)), into = false, kept = true", code.after)
    @test_throws r"the stage at .*fuse_pass.jl:\d+ is in a branch" compile_fused(pass_branch, typeof((W, x, b, 2)))
    # The column sums of an array that is used again later have no operation
    # to run with.
    @test_throws "`sum` at" compile_fused(pass_later, typeof((W, x, b)))

    # A function that is computed with a product cannot be split from it: a
    # product that does not take the expression for its sizes is an error
    # that names the line.
    refused = compile_fused(pass_refused!, typeof((host_array(Float32, 8, 4), W, x, host_array(BFloat16, 8, 4))))
    @test occursin("IRON.Whole", refused.lowered)
    rr = Recorder()
    rr.kept = Kept(refused.slots)
    @test_throws r"the stage at .*fuse_pass.jl:\d+ cannot run with arrays of these sizes" call_compiled_code(
        refused.call, pass_refused!, rr, (host_array(Float32, 8, 4), W, x, host_array(BFloat16, 8, 4)),
    )

    # `reshape` of an array makes another one on its buffer and reads nothing.
    h3, x2 = host_array(BFloat16, 8, 8), host_array(BFloat16, 16, 8)
    reshaped = compile_fused(pass_reshaped!, typeof((y, h3, W, x2, b)))
    @test length(reshaped.stages) == 2 && occursin("IRON.reshaped", reshaped.lowered)
    rs = Recorder()
    rs.kept = Kept(reshaped.slots)
    @test call_compiled_code(reshaped.call, pass_reshaped!, rs, (y, h3, W, x2, b)) === y
    @test length(rs.kinds) == 2 && size(rs.arrays[end - 1]) == (16, 4)
    # Its check of the size, which only throws, is not between two stages
    # that belong together: the sum of two products stays one stage.
    summed = compile_fused(pass_reshaped_sum!, typeof((h3, h3, h3, h3, host_array(BFloat16, 16, 4))))
    @test length(summed.stages) == 1 && occursin("IRON.reshaped", summed.lowered)

    # A call of code that is not about arrays stays a call.
    noted = compile_fused(pass_noted!, typeof((y, W, x, b, 2)))
    @test occursin("pass_note", noted.lowered)
    rn = Recorder()
    rn.kept = Kept(noted.slots)
    @test call_compiled_code(noted.call, pass_noted!, rn, (y, W, x, b, 2)) === y
    @test rn.floats == Float32[6]

    # A type among the arguments of a broadcast is part of the stage's type.
    W8, x8, b32 = host_array(Int8, 8, 16), host_array(Int8, 16, 4), host_array(Int32, 8)
    y8 = host_array(Int8, 8, 4)
    quantized = compile_fused(pass_quantized!, typeof((y8, W8, x8, b32, 4)))
    @test occursin("f = p -> shift_round_saturate(Int8, pass_relu(p + %), %)", text(only(quantized.stages)))
    r8 = Recorder()
    r8.kept = Kept(quantized.slots)
    @test call_compiled_code(quantized.call, pass_quantized!, r8, (y8, W8, x8, b32, 4)) === y8
    @test occursin("RefValue{Type{Int8}}", string(only(r8.kinds)))

    two = let
        IRON.fused_code(pass_fused_two, W, host_array(BFloat16, 8, 8), x, b)
    end
    @test length(two.stages) == 2 && occursin("kept = true", two.stages[1])

    # What a fused function may not do is an error that names the line.
    @test_throws "reads the contents of an array" compile_fused(pass_reads, typeof((W, x)))
    @test_throws "fuse_pass.jl:" compile_fused(pass_reads, typeof((W, x)))
    @test_throws "neither a stage nor arithmetic" compile_fused(pass_counts, typeof((W, x)))
    # A call that the types do not give is an error next to a stage that they
    # give. A function with no such stage runs as it is written, and what it
    # stores is on the list of the task (see the tests of such functions).
    @test_throws "needs concrete types" compile_fused(pass_half_typed!, typeof((y2, x, Ws[1], Any[Ws...])))
    @test_throws "needs concrete types" compile_fused(pass_layers!, typeof((y2, x, Any[Ws...], bs)))
end

const PASS_GLOBAL_SCALE = 0.5f0
pass_shadowed(n) = n

@testset "@fuse on an expression" begin
    using IRON: free_variables
    # What an expression reads and does not make itself is what the function of
    # the expression takes. Constants of the module are left to it.
    @test free_variables(:(y .= BFloat16.(pass_relu.(W * x .+ b)) .* PASS_GLOBAL_SCALE), @__MODULE__) == [:y, :W, :x, :b]
    @test free_variables(:(a.h .= Base.max.(p.W * x, 0)), @__MODULE__) == [:a, :p, :x]
    @test free_variables(:(defined_later(W * x; dims = 1)), @__MODULE__) == [:defined_later, :W, :x]
    @test free_variables(
        :(
            for l in 1:n
                h = f(Ws[l], h)
            end
        ), @__MODULE__
    ) == [:n, :f, :Ws]
    @test free_variables(:(x[end] + map(v -> v + c, y)), @__MODULE__) == [:x, :y]
    # A function of the module that is used as a value is passed: a variable
    # of the code around the macro may have its name.
    @test free_variables(:(pass_relu.(W * pass_relu)), @__MODULE__) == [:pass_relu, :W]
    @test free_variables(:(pass_relu.(W * x) .* PASS_GLOBAL_SCALE), @__MODULE__) == [:W, :x]

    # The function of an expression has the variables as arguments, and
    # captures none.
    expansion = @macroexpand @fuse y .= BFloat16.(pass_relu.(W * x .+ b))
    raw = expansion.args[2]
    @test Meta.isexpr(raw, :->) && raw.args[1] == :((y, W, x, b)) && expansion.args[3:end] == [:y, :W, :x, :b]

    y, W, x, b = host_array(BFloat16, 8, 4), host_array(BFloat16, 8, 16), host_array(BFloat16, 16, 4), host_array(BFloat16, 8)
    function asked(f)
        query = IRON.CodeQuery(Ref{Any}(nothing))
        Base.ScopedValues.with(f, IRON.SCOPE => IRON.LaunchScope(; instead = query))
        return query.asked[]
    end
    # An expression in a function: the variables are those of the function.
    function in_function(y, W, x, b)
        return asked(() -> @fuse y .= BFloat16.(pass_relu.(W * x .+ b)))
    end
    g, given = in_function(y, W, x, b)
    @test given === (y, W, x, b) && fieldcount(typeof(g)) == 0
    code = compile_fused(g, IRON.types_of(given))
    @test occursin("f = p -> BFloat16(pass_relu(p + %)), into = true", replace(only(code.stages), r"%\d+" => "%"))
    # A variable that has the name of a function of the module and is assigned
    # twice is passed like any other, and not captured in a box.
    let
        pass_shadowed = host_array(BFloat16, 8, 4)
        pass_shadowed = W
        g, given = (() -> asked(() -> @fuse y .= BFloat16.(pass_shadowed * x)))()
        @test given === (y, W, x) && fieldcount(typeof(g)) == 0
    end

    # Arguments that hold no array of the NPU: the expression runs on the host
    # as it is written.
    @test !IRON.may_hold_arrays(Tuple{Matrix{Float32}, Float32, typeof(pass_relu), Type{BFloat16}, @NamedTuple{W::Matrix{Float32}}}, 0)
    @test IRON.may_hold_arrays(Tuple{typeof(y)}, 0) && IRON.may_hold_arrays(Tuple{@NamedTuple{W::typeof(W)}}, 0)
    @test IRON.may_hold_arrays(Tuple{Vector{Any}}, 0) && IRON.may_hold_arrays(Tuple{Core.Box}, 0)
    A, X = rand(Float32, 4, 4), rand(Float32, 4, 4)
    on_host = let
        @fuse pass_relu.(A * X .- 0.5f0)
    end
    @test on_host == pass_relu.(A * X .- 0.5f0)

    # A list whose launches cannot be made leaves what it was to store without
    # defined contents, as a run of statements that fails does: here for want
    # of a device.
    if !npu_present()
        square, c33 = host_array(BFloat16, 33, 33), host_array(Float32, 33, 33)
        let
            @test_throws "an error of planning the stage at" @fuse c33 .= square * square
        end
        @test occursin("did not complete", something(c33.shared.undefined, ""))
    end

    # A block: the variables that its statements assign are assigned after it.
    block = @macroexpand @fuse begin
        h = BFloat16.(pass_relu.(W * x .+ b))
        y .= h
    end
    @test occursin("@isdefined", string(block)) || occursin("isdefined", string(block))
end

# A sum of products under a function: one stage.
function pass_summed!(y, A, x, B, z, b)
    y .= BFloat16.(pass_relu.(A * x .+ B * z .+ b))
    return y
end
pass_summed_normed!(y, A, x, B, z) = (y .= BFloat16.(layernorm(A * x .+ B * z)); y)
pass_mixed!(y, A, x, W8, x8) = (y .= Float32.(A * x .+ W8 * x8); y)

@testset "sums of operations in a stage" begin
    y, A, x, b = host_array(BFloat16, 8, 4), host_array(BFloat16, 8, 16), host_array(BFloat16, 16, 4), host_array(BFloat16, 8)
    B, z = host_array(BFloat16, 8, 32), host_array(BFloat16, 32, 4)
    text(stage) = replace(stage, r"%\d+" => "%")
    summed = compile_fused(pass_summed!, typeof((y, A, x, B, z, b)))
    @test occursin("of = (% * %) + (% * %), f = p -> BFloat16(pass_relu(p + %)), into = true", text(only(summed.stages))) ||
        occursin("of = % * % + % * %, f = p -> BFloat16(pass_relu(p + %)), into = true", text(only(summed.stages)))
    r = Recorder()
    r.kept = Kept(summed.slots)
    @test call_compiled_code(summed.call, pass_summed!, r, (y, A, x, B, z, b)) === y
    # One stage, whose product has the other as a further term.
    @test length(r.kinds) == 1
    recorded = only(IRON.recorded_stages(r))
    product = IRON.operation_of(recorded[2])
    @test product.a === A && product.b === x && length(product.more) == 2 && product.more[1] === B && product.more[2] === z
    normed = compile_fused(pass_summed_normed!, typeof((y, A, x, B, z)))
    @test length(normed.stages) == 1 && occursin("f = p -> BFloat16(layernorm(p; eps = 1.0f-5))", only(normed.stages))
    # Operations that do not take each other stay a stage each.
    @test !IRON.adds(typeof(IRON.MatMul(A, x)), typeof(IRON.MatMul(host_array(Int8, 8, 16), host_array(Int8, 16, 4))))
    mixed = compile_fused(pass_mixed!, typeof((host_array(Float32, 8, 4), A, x, host_array(Int8, 8, 16), host_array(Int8, 16, 4))))
    @test length(mixed.stages) == 2
end

pass_plain!(y, A, x, B, z, b) = (@.(y = BFloat16(max($(A * x) + $(B * z) + b, 0) * 2 - b)); y)
pass_fastmath!(y, A, x, B, z, b) = (@fastmath(@.(y = BFloat16(max($(A * x) + $(B * z) + b, 0) * 2 - b))); y)
pass_largest!(y, A, x, B, z, b) = (y .= BFloat16.(maximum(A * x .+ b; dims = 1)); y)
pass_fast_largest!(y, A, x, B, z, b) = (@fastmath(y .= BFloat16.(maximum(A * x .+ b; dims = 1))); y)
pass_fast_tanh!(y, A, x, b) = (@fastmath(y .= tanh.(BFloat16.(A * x .+ b))); y)
@testset "`@fastmath` in a fused function" begin
    y, A, x, b = host_array(BFloat16, 8, 4), host_array(BFloat16, 8, 16), host_array(BFloat16, 16, 4), host_array(BFloat16, 8)
    B, z, row = host_array(BFloat16, 8, 32), host_array(BFloat16, 32, 4), host_array(BFloat16, 1, 4)
    # Planned as without it, but for the line: one stage, with both products in it. (Within
    # `@.` the macro replaces the operators too.)
    stages(f, y) = [replace(s, r".* = npu.fused" => "", r"%\d+" => "%") for s in compile_fused(f, typeof((y, A, x, B, z, b))).stages]
    @test length(stages(pass_fastmath!, y)) == 1 && stages(pass_fastmath!, y) == stages(pass_plain!, y)
    @test length(stages(pass_fast_largest!, row)) == 1 && stages(pass_fast_largest!, row) == stages(pass_largest!, row)
    # The functions that the vector unit approximates stay what they are.
    @test occursin("tanh_fast", only(compile_fused(pass_fast_tanh!, typeof((y, A, x, b))).stages))
    # So it is for an expression of a product that is made without the pass.
    lazy_maximum(f) = IRON.fuse(Broadcast.instantiate(Broadcast.broadcasted(-, IRON.MatMul(A, x), f(IRON.MatMul(A, x); dims = 1))))[1]
    @test lazy_maximum(Base.FastMath.maximum_fast) === lazy_maximum(maximum)
end

# An operation of a package that uses IRON, whose methods for planning are
# defined again below, as in a session at the REPL.
struct PassTwice{T, A <: NPUArray{T, 2}} <: IRON.Operation{T, 2}
    x::A
end
Base.size(p::PassTwice) = size(p.x)
pass_twice!(y, x, f, tiles) = nothing
IRON.kernel(::PassTwice) = pass_twice!
pass_doubled(x) = 2 * x
pass_twiced!(y, x, s) = (y .= pass_doubled.(PassTwice(x) .* s); y)

# Add to `seen` the codes of fused functions that the session has now.
function pass_codes!(seen)
    foreach(slot -> slot[] === nothing || push!(seen, objectid(slot[])), values(@atomic IRON.CODE_TABLE.slots))
    return seen
end

@testset "methods for planning that are defined again" begin
    y, x = host_array(Float32, 8, 4), host_array(Float32, 8, 4)
    args = (y, x, 0.5f0)
    # What a call does: the code of the signature, made again if it is not right any more.
    code_of(f, args) = IRON.compiled_code(IRON.code_slot(Tuple{typeof(f), IRON.types_of(args)}), f, args)
    # The numbers of the stages that a launch passes when it runs.
    function passed(f, args)
        r = Recorder()
        code = code_of(f, args)
        r.kept = Kept(code.slots)
        call_compiled_code(code.call, f, r, args)
        return copy(r.floats)
    end
    compiled() = length(pass_codes!(codes))
    codes = Set{UInt}()
    before = compiled()
    @test passed(pass_twiced!, args) == [0.5f0]
    @test compiled() == before + 1 && !code_of(pass_twiced!, args).unknown
    # A method that the code does not go by leaves it as it is.
    @eval pass_unrelated(x) = x
    @test Base.invokelatest(passed, pass_twiced!, args) == [0.5f0]
    @test compiled() == before + 1
    # The operation takes no numbers at run time from now on.
    @eval IRON.runtime_numbers(::PassTwice) = BFloat16
    @test Base.invokelatest(passed, pass_twiced!, args) == Float32[]
    @test compiled() == before + 2
    @eval IRON.runtime_numbers(::PassTwice) = Float32
    @test Base.invokelatest(passed, pass_twiced!, args) == [0.5f0]
    @test compiled() == before + 3
    # The function of the expression is compiled with the kernels of the
    # launches, which are made again after any new method: the code that
    # records the stages stays.
    @eval pass_doubled(x) = 3 * x
    @test Base.invokelatest(passed, pass_twiced!, args) == [0.5f0]
    @test compiled() == before + 3
end

# Arrays that a fused function makes: of an array of the host, and new.
pass_uploads!(y, W, x) = (y .= BFloat16.(pass_relu.(W * NPUArray(x))); y)
pass_all_uploaded(A, B, C, D) = NNlib.softmax(NPUArray(A) * NPUArray(B) .+ NPUArray(C) * NPUArray(D); dims = 1)
function pass_allocates(W, x, n)
    h = NPUArray{BFloat16}(undef, size(W, 1), size(x, 2))
    h .= BFloat16.(W * x)
    scale = Float32(n) / 2
    return BFloat16.(h .* scale)
end

@testset "arrays made in a fused function" begin
    y, W, x = host_array(BFloat16, 8, 4), host_array(BFloat16, 8, 16), host_array(BFloat16, 16, 4)
    # An array of the host is made one of the NPU where the code says so.
    uploads = compile_fused(pass_uploads!, typeof((y, W, zeros(BFloat16, 16, 4))))
    @test length(uploads.stages) == 1 && occursin("IRON.uploaded", uploads.lowered)
    # Also where all arguments are arrays of the host, in a function of any size.
    A, B = zeros(BFloat16, 128, 128), zeros(BFloat16, 128, 64)
    all_uploaded = compile_fused(pass_all_uploaded, typeof((A, B, A, B)))
    @test all_uploaded.call !== nothing && length(all_uploaded.stages) == 1
    # A new array is stored into and used.
    allocates = compile_fused(pass_allocates, typeof((W, x, 3)))
    @test length(allocates.stages) == 2 && occursin("IRON.new_array", allocates.lowered)
    @test occursin("into = true", allocates.stages[1])
end

# Functions that take arrays of the host only and make them arrays of the NPU
# themselves: too large for Julia to inline, with keywords, declared
# `@noinline`, and ones that return a number.
pass_host_sum(a, b, c, d) = NNlib.softmax(NPUArray(a) * NPUArray(b) .+ NPUArray(c) * NPUArray(d); dims = 1)
pass_host_keywords(a, b; c, d, scale = 1.0f0) = NNlib.softmax((NPUArray(a) * NPUArray(b) .+ NPUArray(c) * NPUArray(d)) .* scale; dims = 1)
pass_host_rows(a, b, c, d) = size(pass_host_sum(a, b, c, d), 1)
@noinline pass_host_hidden(a, b) = BFloat16.(pass_relu.(NPUArray(a) * NPUArray(b)))
@noinline pass_host_hidden_rows(a, b) = size(BFloat16.(pass_relu.(NPUArray(a) * NPUArray(b))), 1)
# Without a device: the arrays have no buffer.
pass_on_host(A::Array{T, N}) where {T, N} = NPUArray{T, N}(nothing, A)
@noinline function pass_host_launches(a, b)
    y = host_array(Float32, size(a, 1), size(b, 2))
    mul!(y, pass_on_host(a), pass_on_host(b))
    return size(y, 1)
end

# Host code without anything of the NPU: arithmetic on sizes, a function too
# large to inline, one that logs, and one outside of Base that only throws.
pass_host_padded(n, m) = 64 * cld(n, 64) + rem(m, 64)
function pass_host_large(x::Float32, n::Int)
    y = x
    for i in 1:n
        y = muladd(y, 0.5f0, sin(y) * cos(y + i)) + exp(-abs(y)) + log1p(abs(y)) + sqrt(abs(y) + 1) + tanh(y) + atan(y, 1.0f0)
        y = y > 100 ? y / 3 : y < -100 ? y / 5 : y + hypot(y, 1.0f0) - cbrt(y) + sinh(clamp(y, -1, 1)) + expm1(clamp(y, -1, 1))
    end
    return y
end
@noinline pass_host_refuses(n) = throw(ArgumentError("no layer of $n rows"))
function pass_host_logged(a, b)
    size(a, 2) == size(b, 1) || pass_host_refuses(size(a, 2))
    @debug "a product on the host" size(a) size(b)
    return a * b
end

@testset "functions that make arrays of the NPU of arrays of the host" begin
    a, b = zeros(BFloat16, 128, 128), zeros(BFloat16, 128, 64)
    x = host_array(BFloat16, 128, 64)
    hosts = typeof((a, b, a, b))
    stages(f, types = hosts) = (code = compile_fused(f, types); code.call === nothing ? nothing : length(code.stages))
    # The pass looks into them, whatever their size: with arrays of the host
    # only, and next to a stage of an array of the NPU.
    @test stages((a, b, c, d) -> pass_host_sum(a, b, c, d)) == 1
    @test stages((a, b, c, d) -> (y = pass_host_sum(a, b, c, d); BFloat16.(y .+ y))) == 2
    @test stages((a, b, c, d) -> pass_host_keywords(a, b; c, d)) == 1
    @test stages((a, b, c, d) -> pass_host_keywords(a, b; c, d, scale = 0.5f0)) == 1
    @test stages((x, a, b) -> (y = pass_host_sum(a, b, a, b); (BFloat16.(pass_relu.(x)), y)), typeof((x, a, b))) == 2
    # A function that returns a number of what it computed.
    @test stages((x, a, b) -> BFloat16.(x .* Float32(pass_host_rows(a, b, a, b))), typeof((x, a, b))) == 2
    # Called for each element of a tuple.
    ws = (a, a, a)
    @test stages((b, ws) -> map(w -> pass_host_sum(w, b, w, b), ws), typeof((b, ws))) == 3
    @test stages((b, ws) -> map((w, v) -> pass_host_sum(w, b, v, b), ws, ws), typeof((b, ws))) == 3
    @test stages((x, ws) -> foldl((h, w) -> BFloat16.(pass_relu.(NPUArray(w) * h .+ NPUArray(w) * h)), ws; init = x), typeof((x, ws))) == 3
    # Host code that has nothing to do with the NPU is as before: in a fused
    # function with stages, arithmetic on sizes and a large function of
    # numbers; and a function of arrays of the host runs as it is written,
    # with its log and its checks.
    @test stages((x, s) -> BFloat16.(x .* pass_host_large(s, pass_host_padded(size(x, 1), size(x, 2)))), typeof((x, 0.5f0))) == 1
    ones_a, ones_b = ones(Float32, 4, 3), ones(Float32, 3, 2)
    @test compile_fused(pass_host_logged, typeof((ones_a, ones_b))).call === nothing
    @test IRON.fused(pass_host_logged, ones_a, ones_b) == fill(3.0f0, 4, 2)
    @test_throws "no layer of 3 rows" IRON.fused(pass_host_logged, ones_a, ones_a)
    @test IRON.fused(pass_host_logged, ones_a, ones_b) == fill(3.0f0, 4, 2)
    # One declared `@noinline` is an error that names the call.
    @test_throws r"the call of `pass_host_hidden` at .*fuse_pass.jl:\d+ takes or returns arrays of the NPU and is not a stage" compile_fused(
        (a, b) -> (y = pass_host_hidden(a, b); BFloat16.(y .* 2.0f0)), typeof((a, b)),
    )
    @test_throws r"the call of `pass_host_hidden_rows` at .*fuse_pass.jl:\d+ has effects" compile_fused(
        (x, a, b) -> BFloat16.(x .* Float32(pass_host_hidden_rows(a, b))), typeof((x, a, b)),
    )
    # A fused function without a stage in its own code runs as it is written.
    # A function that it calls and that the pass did not look into is no
    # launch of its own then: it is an error that names the place.
    unseen = (a, b) -> pass_host_launches(a, b) + 1
    @test compile_fused(unseen, typeof((a, b))).call === nothing
    message = try
        IRON.fused(unseen, a, b)
        "no error"
    catch err
        sprint(showerror, err)
    end
    @test occursin(r"a function under `@fuse`, computes on the NPU at .*fuse_pass.jl:\d+ in code whose stages the pass did not see", message)
    @test occursin(r"fuse_pass.jl:\d+", message)
    # The task is as it was: the function alone is a launch of its own, which
    # fails here only for the device it has not.
    @test IRON.fused((a, b) -> size(a, 1) + size(b, 2), a, b) == 192
    @test !occursin(
        "the pass did not see", try
            pass_host_launches(a, b)
            ""
        catch err
            sprint(showerror, err)
        end
    )
end

@testset "lists of launches are forgotten with the plans" begin
    r = Recorder()
    key = IRON.ListKey(r, nothing)
    @test isequal(key, IRON.ListKey(r, nothing)) && isequal(copy(key), key) && hash(copy(key)) == hash(key)
    # Launches made in the scope of a shared design are not those of another scope.
    @test !isequal(key, IRON.ListKey(r, (1, UInt[])))
    # Nor are those for other columns of the array, or without tile kernels over its rows.
    mode() = IRON.list_mode(IRON.SCOPE[])
    usual = mode()
    @test isequal(usual, mode()) && !isequal(usual, IRON.with_options(mode; apart = true))
    # An option that is not given is that of the scope around.
    options(; given...) = IRON.with_options(() -> IRON.with_options(() -> IRON.SCOPE[].options; given...); apart = true)
    @test options(form = nothing).apart === true && options(apart = nothing).apart === nothing
    @test all(o -> !isequal(usual, IRON.with_options(mode; tiles = IRON.TileOptions(; o...))), ((; rows = false), (; columns = 4), (; keep = true)))
    IRON.empty_plans!()
    @test !isequal(key, IRON.ListKey(r, nothing))
end

# The result of `f()` and the lists of its stages, which are not launched.
function pass_lists(f)
    result = Ref{Any}()
    lists = IRON.stage_lists(() -> result[] = f())
    return result[], lists
end
# What the launches of the lists of `f()` depend on (`IRON.ListKey`).
function pass_keys(f)
    lists = IRON.StageLists()
    Base.ScopedValues.with(f, IRON.SCOPE => IRON.LaunchScope(IRON.SCOPE[]; instead = lists))
    return lists.keys
end
# The code that the pass makes of the fused function `f` for `args`.
pass_code(f, args...) = IRON.fused_code(f, args...)
@fuse pass_called!(y, W, x) = (y .= BFloat16.(W * x); y)

@testset "compiled fused code is of the session" begin
    y, W, x = host_array(BFloat16, 8, 4), host_array(BFloat16, 8, 16), host_array(BFloat16, 16, 4)
    codes = Set{UInt}()
    before = length(pass_codes!(codes))
    result, lists = pass_lists(() -> (pass_called!(y, W, x); pass_called!(y, W, x)))
    @test result === y && length(lists) == 2 && length(pass_codes!(codes)) == before + 1
    @test first(only(lists[1])) === y
    # The code is in a table that a session can empty, and no method holds it.
    @test !isempty(@atomic IRON.CODE_TABLE.slots)
    IRON.forget_compiled!()
    @test isempty(@atomic IRON.CODE_TABLE.slots)
    pass_lists(() -> pass_called!(y, W, x))
    @test length(pass_codes!(codes)) == before + 2

    # A package that calls a fused function while it is precompiled does not
    # keep the compiled code in its image: loaded in a new process, the
    # function is compiled there. Without a device only, as the process loads IRON.
    if !npu_present()
        mktempdir() do dir
            mkpath(joinpath(dir, "FusedInImage", "src"))
            write(
                joinpath(dir, "FusedInImage", "src", "FusedInImage.jl"), """
                module FusedInImage
                using IRON, BFloat16s
                array(dims...) = IRON.NPUArray{BFloat16, length(dims)}(nothing, zeros(BFloat16, dims...))
                @fuse layer!(y, W, x) = (y .= BFloat16.(W * x); y)
                function work()
                    y, W, x = array(8, 4), array(8, 16), array(16, 4)
                    same = false
                    IRON.stage_lists(() -> same = layer!(y, W, x) === y && layer!(y, W, x) === y)
                    return same
                end
                work() || error("the fused function did not return its array")
                end
                """
            )
            script = """
            push!(LOAD_PATH, $(repr(dir)))
            using IRON
            compiled() = count(slot -> slot[] !== nothing, values(IRON.CODE_TABLE.slots))
            before = compiled()
            using FusedInImage
            print(FusedInImage.work() && FusedInImage.work(), " ", compiled() - before)
            """
            command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
            @test read(pipeline(command; stderr = devnull), String) == "true 1"
        end
    end
end

# Host code that a fused function calls and that is not inlined.
const PASS_GLOBAL = host_array(BFloat16, 16, 4)
@noinline pass_poke!() = (copyto!(PASS_GLOBAL, fill(BFloat16(1), 16, 4)); nothing)
@fuse function pass_poked!(y, W, b)
    t = W * PASS_GLOBAL
    pass_poke!()
    y .= BFloat16.(pass_relu.(t .+ b))
    return y
end
# Without effects: only its result matters.
@noinline pass_steps(n::Int) = (n * 7) % 5 + 1
@fuse function pass_computed!(y, W, x, b, n)
    t = W * x
    m = pass_steps(n)
    y .= BFloat16.(pass_relu.(t .+ b) .* Float32(m))
    return y
end
pass_hook() = 1.0f0
const PASS_HOOK = Ref{Any}(pass_hook)
@noinline pass_hooked() = (PASS_HOOK[])()::Float32
@fuse pass_scaled!(y, W, x) = (y .= BFloat16.((W * x) .* pass_hooked()); y)
# The method that runs returns an array, and under `@fuse` indexing gives an element.
@noinline pass_pick() = IRON.GPUArraysCore.@allowscalar PASS_GLOBAL[1:2]
@fuse pass_picked!(y, W, x) = (v = pass_pick(); y .= BFloat16.(W * x); v)
@fuse pass_prints!(y, W, x) = (println(devnull, "a layer of ", size(W)); y .= BFloat16.(W * x); y)
@fuse function pass_spawns!(y, W, x)
    # On a line of its own: one problem of a line is shown, and Julia 1.14 inlines the loop of `wait`.
    wait(@async nothing)
    y .= BFloat16.(W * x)
    return y
end
@fuse function pass_reads_between!(y, W, x)
    y .= BFloat16.(W * x)
    s = sum(Array(y))
    y .= y .* s
    return y
end
@fuse function pass_checked!(y, W, x)
    size(x, 1) == size(W, 2) || error("$(size(W, 2)) rows, not $(size(x, 1)): ", collect(size(W)))
    y .= BFloat16.(W * x)
    return y
end

# A return in a branch, and an error after it.
@fuse function pass_returns_early!(y, W, x)
    if size(W, 2) == size(x, 1)
        pass_poke!()
        y .= BFloat16.(W * x)
        return y
    end
    error("no product of these sizes")
end

@testset "host code that a fused function calls" begin
    y, W, x, b = host_array(BFloat16, 8, 4), host_array(BFloat16, 8, 16), host_array(BFloat16, 16, 4), host_array(BFloat16, 8)
    # A call that only computes stays a call, and no stage ends at it.
    computed = pass_code(pass_computed!, y, W, x, b, 1)
    @test length(computed.stages) == 1 && occursin("pass_steps", computed.lowered)
    # A call that may write an array, or that calls a function which is
    # known only when it runs, is an error with the line.
    @test_throws r"the call of `pass_poke!` at .*fuse_pass.jl:\d+ has effects" pass_lists(() -> pass_poked!(y, W, b))
    @test_throws r"the call of `pass_hooked` at .*fuse_pass.jl:\d+ has effects" pass_lists(() -> pass_scaled!(y, W, x))
    @test_throws r"the call of `pass_poke!` at .*fuse_pass.jl:\d+ has effects" pass_lists(() -> pass_returns_early!(y, W, x))
    # So is a call whose code means something else under `@fuse`.
    @test_throws r"the call of `pass_pick` at .*fuse_pass.jl:\d+ returns a" pass_lists(() -> pass_picked!(y, W, x))
    # Printing, a task and a host read in the function itself.
    # (Julia 1.14 inlines the printing as far as the call to C.)
    @test_throws r"fuse_pass.jl:\d+ (has effects|calls C)" pass_lists(() -> pass_prints!(y, W, x))
    # (It makes a task by a function of its own as well, which 1.13 has as a call to C.)
    @test_throws r"the code at .*fuse_pass.jl:\d+ calls C, as starting a task|the call of `_task` at .*fuse_pass.jl:\d+" pass_lists(() -> pass_spawns!(y, W, x))
    @test_throws r"the code at .*fuse_pass.jl:\d+ reads the contents of an array" pass_lists(() -> pass_reads_between!(y, W, x))
    # A check that only throws may call anything on its way.
    _, lists = pass_lists(() -> pass_checked!(y, W, x))
    @test length(only(lists)) == 1
    @test_throws "16 rows, not 8: [8, 16]" pass_lists(() -> pass_checked!(y, W, host_array(BFloat16, 8, 4)))
end

# Stages that the pass joins, where a join could change what is computed.
@fuse function pass_into!(y, W, x)
    t = W * x
    y .= BFloat16.(pass_relu.(t))
    return y
end
@fuse function pass_doubled(W, x)
    t = W * x
    return BFloat16.(t .+ t)
end
@fuse function pass_squared(W, x)
    t = W * x
    return BFloat16.(t .* t)
end
@fuse function pass_doubled_int(W, x)
    t = W * x
    return shift_round_saturate.(Int8, t .+ t, 4)
end

@testset "joins keep the values" begin
    y, W, x = host_array(BFloat16, 8, 4), host_array(BFloat16, 8, 8), host_array(BFloat16, 8, 4)
    # A store into another array than the product reads is one stage.
    result, lists = pass_lists(() -> pass_into!(y, W, x))
    @test result === y && length(only(lists)) == 1 && first(only(only(lists))) === y
    # Into an operand of the product, which is known when it runs, it is the
    # stage into another array and a copy: the product reads `x` as it was.
    result, lists = pass_lists(() -> pass_into!(x, W, x))
    (between, expression), (dest, copied) = only(lists)
    @test result === x && dest === x && between !== x && size(between) == size(x)
    @test copied.f === identity && only(copied.args) === between
    @test expression.args[1].args[1].b === x
    # The array between is kept: the same one in the next call.
    _, again = pass_lists(() -> pass_into!(x, W, x))
    @test first(only(again)[1]) === between

    # A product that is added to itself is computed once: the sum is a stage
    # of its own over the array of the product. So is one that is multiplied
    # with itself.
    _, lists = pass_lists(() -> pass_doubled(W, x))
    (t, product), (_, sum) = only(lists)
    @test product isa IRON.MatMul && isempty(product.more) && all(a -> a === t, sum.args[1].args)
    @test length(pass_code(pass_squared, W, x).stages) == 2
    # For `Int8` matrices too, where products are not added in one stage.
    W8, x8 = host_array(Int8, 8, 8), host_array(Int8, 8, 4)
    _, lists = pass_lists(() -> pass_doubled_int(W8, x8))
    @test length(only(lists)) == 2 && only(lists)[1][2] isa IRON.MatMul
end

# Code that makes the message of an error.
@fuse function pass_sized!(y, W, x)
    size(W, 2) == size(x, 1) || error("sizes: ", size(W), " and ", size(x), " in ", typeof(y))
    y .= BFloat16.(W * x)
    return y
end
@fuse function pass_shown!(y, W, x)
    size(W, 2) == size(x, 1) || error("sizes, and an element: ", Array(W)[1])
    y .= BFloat16.(W * x)
    return y
end

@testset "branches that throw" begin
    y, W, x = host_array(BFloat16, 8, 4), host_array(BFloat16, 8, 8), host_array(BFloat16, 8, 4)
    # The message of an error is made of values of any type.
    @test first(pass_lists(() -> pass_sized!(y, W, x))) === y
    @test_throws "sizes: (8, 8) and (4, 4) in " pass_lists(() -> pass_sized!(y, W, host_array(BFloat16, 4, 4)))
    # Reading an array of the NPU for it is refused with the line, as it is everywhere.
    @test_throws r"the code at .*fuse_pass.jl:\d+ reads the contents of an array" pass_lists(() -> pass_shown!(y, W, x))
end

# What a fused function keeps and uses again from call to call.
@fuse function pass_kept(W, x)
    h = BFloat16.(W * x)
    return BFloat16.(W * h)
end
@fuse function pass_two!(y, z, W, x)
    y .= BFloat16.(W * x)
    z .= BFloat16.(pass_relu.(W * x))
    return z
end
@fuse function pass_failing!(y, W, x, V)
    y .= BFloat16.(W * x)
    return BFloat16.(V * x)
end

@fuse function pass_stops!(y, W, x, stops)
    y .= BFloat16.(W * x)
    stops && error("it stops")
    return y
end

pass_changed(v) = max(v, zero(v))
@fuse function pass_calls_changed!(y, W, x)
    h = BFloat16.(pass_changed.(W * x))
    y .= BFloat16.(pass_changed.(W * h))
    return y
end

@testset "a method that a fused function calls is defined again" begin
    W, x = host_array(BFloat16, 8, 8), host_array(BFloat16, 8, 4)
    # A task keeps the arrays of the function once, and its lists are those of the new code.
    keeps = fetch(
        Threads.@spawn begin
            for i in 1:3
                i == 1 || @eval pass_changed(v) = max(v, zero(v)) + $(Float32(i))
                key = only(invokelatest(pass_keys, () -> pass_calls_changed!(host_array(BFloat16, 8, 4), W, x)))
                program = invokelatest(pass_code, pass_calls_changed!, x, W, x).program
                program.entries[key] = IRON.Entry(key, IRON.EntryLaunch[], false)
            end
            task_local_storage(IRON.RECORDER_KEY).keeps
        end
    )
    @test length(keeps) == 1
    program = only(keys(keeps))
    @test program === invokelatest(pass_code, pass_calls_changed!, x, W, x).program
    @test only(values(program.entries)).key.world == Base.get_world_counter()
    # The launches of a list that were made while the method was defined are not found again.
    keys_now() = only(invokelatest(pass_keys, () -> pass_calls_changed!(host_array(BFloat16, 8, 4), W, x)))
    key = keys_now()
    empty!(program.entries)
    entry = IRON.once!(program.entries, key) do
        @eval pass_changed(v) = max(v, zero(v)) - 1.0f0
        IRON.Entry(key, IRON.EntryLaunch[], false)
    end
    @test entry.key === key && !isequal(key, keys_now()) && isempty(program.entries)
end

@testset "`stage_lists` leaves the arrays as they are" begin
    y, W, x = host_array(BFloat16, 8, 4), host_array(BFloat16, 8, 8), host_array(BFloat16, 8, 4)
    @test IRON.undefine!(y, "a failed launch") === nothing
    stops!(stops) = pass_stops!(y, W, x, stops)
    for f in (() -> stops!(false), () -> mul!(y, W, x), () -> (y .= pass_relu.(MatMul(W, x))))
        @test length(statements_of(f)) == 1 && y.shared.undefined == "a failed launch"
    end
    # In a dry run the lists are those of the dry run, which records them.
    seen = Ref{Any}(nothing)
    design = IRON.SharedDesign(() -> (seen[] = IRON.stage_lists(() -> (mul!(y, W, x); @test IRON.dry_run()))); compiling = nothing)
    @test isempty(seen[]) && length(design.tiles.kernels) == 1 && y.shared.undefined == "a failed launch"
    # A stage that is stored outside of a fused function is none of one.
    @test_throws "`mul!` is no function defined with `@fuse`" IRON.fused_code(mul!, y, W, x)
    IRON.undefine!(y, nothing)
    @test_throws "it stops" statements_of(() -> stops!(true))
    @test y.shared.undefined === nothing
    # Results outside of a fused function are arrays of the host as well.
    X, K = host_array(BFloat16, 8, 8, 8, 1), host_array(BFloat16, 3, 3, 8, 8)
    for f in (() -> W * x, () -> pass_relu.(MatMul(W, x)), () -> copy(MatMul(W, x)), () -> NNlib.conv(X, K), () -> pass_relu.(IRON.lazy_call(NNlib.conv, X, K)))
        @test length(statements_of(f)) == 1
    end
end

@testset "a fused function that is called again" begin
    y, W, x = host_array(BFloat16, 8, 4), host_array(BFloat16, 8, 8), host_array(BFloat16, 8, 4)
    # The second call writes the same stages as the first, whose launches it finds.
    (first_result, second_result), lists = pass_lists(() -> (pass_kept(W, x), pass_kept(W, x)))
    code = pass_code(pass_kept, W, x)
    @test length(lists) == 2 && isequal(pass_keys(() -> (pass_kept(W, x), pass_kept(W, x)))...)
    # What only collects lists makes no launches and keeps none.
    @test isempty(code.program.entries) && code.program.last === nothing
    # The array between the stages is kept, the result is new in every call.
    @test first(lists[1][1]) === first(lists[2][1]) && first_result !== second_result
    @test lists[2][2][2].args[1].b === first(lists[1][1])
    # Those of `stage_lists` are arrays of the host, which a call that runs does
    # not take: it makes another, which takes a device.
    kept_arrays = task_local_storage(IRON.RECORDER_KEY).keeps[code.program]
    held = kept_arrays.arrays[1]
    @test held === first(lists[1][1])
    @test IRON.kept!(IRON.LaunchScope(; instead = IRON.StageLists()), kept_arrays, 1, BFloat16, size(held)) === held
    another() = IRON.kept!(IRON.USUAL_SCOPE, kept_arrays, 1, BFloat16, size(held))
    npu_present() ? (@test another() !== held) : (@test_throws Exception another())
    # Other sizes are another list, and another array between the stages.
    wide = host_array(BFloat16, 8, 6)
    _, lists = pass_lists(() -> pass_kept(W, wide))
    @test size(first(only(lists)[1])) == (8, 6)
    @test !isequal(pass_keys(() -> (pass_kept(W, x), pass_kept(W, wide)))...)

    # Which arrays share a buffer is part of a list: its launches are made
    # for arrays that do, or that do not.
    z = host_array(BFloat16, 8, 4)
    same, again, shared = pass_keys(() -> (pass_two!(y, z, W, x), pass_two!(z, y, W, x), pass_two!(y, reshape(y, 8, 4), W, x)))
    @test isequal(same, again) && !isequal(same, shared)

    # A call that fails leaves what it was to store without defined contents.
    @test_throws DimensionMismatch pass_failing!(y, W, x, host_array(BFloat16, 8, 5))
    @test occursin("threw an error first", y.shared.undefined)
    recorder = task_local_storage(IRON.RECORDER_KEY)
    @test recorder.depth == 0 && isempty(recorder.kinds) && IRON.RECORDING[] == 0
    result, lists = pass_lists(() -> pass_failing!(y, W, x, W))
    @test length(only(lists)) == 2 && result !== y
end

@testset "the tiles of a stage without an operation" begin
    # A broadcast over tiles computes 16 rows at a time.
    @test IRON.elementwise_rows.((1, 8, 16, 24, 64, 96, 100, 128, 784)) == (16, 16, 16, 32, 64, 48, 64, 64, 16)
    y, x = host_array(BFloat16, 8, 32), host_array(Float32, 8, 32)
    @test IRON.nt.default_tiles(IRON.elementwise!, y, x, identity) == (16, 16)
end

# Host code whose result has another type when it runs than in the code of
# the pass, which is inferred with the overlays: here by an overlay of the
# test's own.
pass_inner(n::Int) = n
Base.Experimental.@overlay IRON.FusedMethodTable pass_inner(n::Int) = 1.0f0
@noinline pass_outer(n::Int) = n > 0 ? pass_inner(n) : 2.0f0
@fuse pass_typed_host(W, x, n) = BFloat16.((W * x) .* pass_outer(n))

@testset "the type of host code when it runs" begin
    W, x = host_array(BFloat16, 8, 8), host_array(BFloat16, 8, 4)
    @test Base.infer_effects(pass_outer, (Int,)).effect_free === Core.Compiler.ALWAYS_TRUE
    # The call has no effects, and is an error all the same.
    @test_throws r"the call of `pass_outer` at .*fuse_pass.jl:\d+ returns a Union\{Float32, Int64\} when it runs" pass_lists(() -> pass_typed_host(W, x, 0))
end

# An operation of a user with a kernel, a sum of two of it, and one of any
# number of arrays.
struct PassAdded{A <: NPUArray{BFloat16, 2}} <: IRON.Operation{Float32, 2}
    a::A
    b::A
end
Base.size(p::PassAdded) = size(p.a)
struct PassAddedTwice{A <: NPUArray{BFloat16, 2}} <: IRON.Operation{Float32, 2}
    terms::NTuple{4, A}
end
Base.size(p::PassAddedTwice) = size(p.terms[1])
Base.:+(p::PassAdded, q::PassAdded) = PassAddedTwice((p.a, p.b, q.a, q.b))
IRON.adds(::Type{<:PassAdded}, ::Type{<:PassAdded}) = true
struct PassMany{A <: NPUArray} <: IRON.Operation{Float32, 2}
    terms::Vector{A}
end
Base.size(p::PassMany) = size(p.terms[1])
pass_added!(y, operands...) = nothing
IRON.kernel(::Union{PassAdded, PassAddedTwice, PassMany}) = pass_added!
@fuse pass_added_normed(a, b) = BFloat16.(layernorm(PassAdded(a, b)))
@fuse function pass_added_sums(a, b)
    s = PassAdded(a, b)
    return BFloat16.(s ./ sum(s; dims = 1))
end
@fuse function pass_added_copied(a, b)
    s = copy(PassAdded(a, b))
    return BFloat16.(s ./ maximum(s; dims = 1))
end
@fuse pass_added_twice(a, b, bias) = BFloat16.(pass_relu.(PassAdded(a, b) .+ PassAdded(b, a) .+ bias))
@fuse pass_many(terms) = BFloat16.(PassMany(terms))
@fuse pass_cube!(y, x) = (y .= x .+ x; y)

@testset "a user's operation is planned like a product" begin
    a, b, bias = host_array(BFloat16, 8, 32), host_array(BFloat16, 8, 32), host_array(BFloat16, 8)
    W, x = host_array(BFloat16, 8, 8), host_array(BFloat16, 8, 32)
    # A function of whole columns is computed by the cores of an operation
    # that says so, as products do; otherwise it is an error with the line,
    # and nothing of it runs on the host.
    @test IRON.computes(typeof(IRON.MatMul(W, x)), layernorm) && !IRON.computes(typeof(PassAdded(a, b)), layernorm)
    @test !IRON.computes(typeof(IRON.MatMul(W, x)), pass_relu)
    for (f, name) in ((pass_added_normed, "layernorm"), (pass_added_sums, "sum"), (pass_added_copied, "maximum"))
        message = try
            pass_lists(() -> f(a, b))
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("`$name` at $(@__FILE__):", message) && occursin("over a `PassAdded`", message)
        @test !occursin("product", message) && !occursin("convolution", message)
    end
    # Operations that one broadcast adds are one operation, with the rest of
    # the broadcast as its function.
    twice = pass_code(pass_added_twice, a, b, bias)
    @test occursin("of = PassAdded(%, %) + PassAdded(%, %), f = p -> BFloat16(pass_relu(p + %))", replace(only(twice.stages), r"%\d+" => "%"))
    _, lists = pass_lists(() -> pass_added_twice(a, b, bias))
    summed = IRON.operation_of(last(only(only(lists))))
    @test summed isa PassAddedTwice && summed.terms === (a, b, b, a)

    # A field that is a vector of arrays, of one concrete type or of any.
    for terms in ([a, b], NPUArray[a, b], [a, b, x])
        _, lists = pass_lists(() -> pass_many(terms))
        many = IRON.operation_of(last(only(only(lists))))
        @test many isa PassMany{eltype(terms)} && length(many.terms) == length(terms) && all(many.terms .=== terms)
    end

    # An error of planning names the line of the stage.
    cube, stored = host_array(BFloat16, 4, 4, 4), host_array(BFloat16, 4, 4, 4)
    message = try
        pass_cube!(stored, cube)
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("one over matrices", message) && occursin("the stage at $(@__FILE__):", message)
end

# Arrays made inside of a matrix of the host, global arrays, and a signature
# that takes an argument apart.
const PASS_GLOBAL_W = host_array(BFloat16, 8, 8)
@fuse pass_uploads(A) = (v = NPUArray(A); BFloat16.(v * v))
@fuse pass_of_globals() = BFloat16.(PASS_GLOBAL_W * PASS_GLOBAL_W)
@fuse pass_of_globals(n::Int) = BFloat16.(PASS_GLOBAL_W * PASS_GLOBAL_W)
@fuse pass_apart((W, x), b) = BFloat16.(pass_relu.(W * x .+ b))
@fuse pass_apart_named((; W, x)) = BFloat16.(W * x)
@fuse pass_on_host(A, B) = pass_relu.(A * B)
struct PassModel{A}
    W::A
end
@fuse (m::PassModel)(x) = BFloat16.(m.W * x)

@testset "every fused function goes through the pass" begin
    W, x, b = host_array(BFloat16, 8, 8), host_array(BFloat16, 8, 4), host_array(BFloat16, 8)
    A = zeros(BFloat16, 8, 8)
    for f in (() -> pass_uploads(A), () -> pass_of_globals(), () -> pass_of_globals(1), () -> pass_apart((W, x), b), () -> pass_apart_named((; W, x)), () -> PassModel(W)(x))
        result, lists = pass_lists(f)
        @test result isa NPUArray{BFloat16, 2} && length(lists) == 1 && length(only(lists)) == 1
    end
    @test IRON.argument_names(:(f((W, x), b))) == [:W, :x, :b] && IRON.argument_names(:(f((; W, x)))) == [:W, :x]
    code = pass_code(pass_apart, (W, x), b)
    @test occursin("f = p -> BFloat16(pass_relu(p + %))", replace(only(code.stages), r"%\d+" => "%"))
    # Code of the host only runs as it is written, and makes no list.
    H, G = rand(Float32, 4, 4), rand(Float32, 4, 4)
    result, lists = pass_lists(() -> pass_on_host(H, G))
    @test result == pass_relu.(H * G) && isempty(lists)
    @test pass_code(pass_on_host, H, G).call === nothing
end

@testset "`return` in a loop of a fused expression" begin
    # `return` in a loop of a fused expression is none of the function around
    # it, as outside of a loop.
    @test_throws "`return` in a fused expression" @macroexpand @fuse begin
        for i in 1:n
            i == 2 && return 42
            y .= BFloat16.(W * x)
        end
    end
    # A loop may still assign its own variables.
    @test (
        @macroexpand @fuse for i in 1:n
            t = BFloat16.(W * x)
            y .= t
        end
    ) isa Expr
end

@fuse pass_scaled(W, x, s) = Float32.((W * x) .* s)
@fuse pass_scaled8(W, x, s) = IRON.shift_round_saturate.(Int8, (W * x) .* s, 4)

@testset "numbers of a stage that a launch passes" begin
    W8, x8 = host_array(Int8, 8, 8), host_array(Int8, 8, 4)
    _, lists = pass_lists(() -> pass_scaled8(W8, x8, Int32(16777216)))
    @test length(only(lists)) == 1
    # An `Int32` is passed by its bits, as the tile kernels take it: every one
    # of them arrives, and the stage that is read back has the same number.
    for s in Int32[16777217, -16777219, 3]
        _, lists = pass_lists(() -> pass_scaled8(W8, x8, s))
        _, x = only(only(lists))
        @test IRON.stage_numbers!(Float32[], x, false, Int32) == [reinterpret(Float32, s)]
        # The planner of products has the same number for the stage, by its
        # bits, so the stage is a launch of tile kernels and no fallback.
        planned = IRON.plan_stages(IRON.ProductPlanner(), IRON.Planning(), only(lists), 0)
        @test planned !== nothing && only(planned).floats == [1]
    end
    # A `Float64` is passed as the `Float32` next to it, by both as well.
    _, lists = pass_lists(() -> pass_scaled(host_array(BFloat16, 8, 8), host_array(BFloat16, 8, 4), 0.1))
    _, x = only(only(lists))
    @test IRON.stage_numbers(x) == [0.1f0]
    @test only(IRON.plan_stages(IRON.ProductPlanner(), IRON.Planning(), only(lists), 0)).floats == [1]
    # Another integer is passed as the `Float32` that equals it, or is an
    # error that names the line of the stage.
    @test IRON.received_number(Int32, reinterpret(Float32, Int32(-16777219))) === Int32(-16777219)
    @test IRON.received_number(BFloat16, 0.5f0) === BFloat16(0.5) && IRON.received_number(Int64, 3.0f0) === 3
    r = IRON.Recorder()
    @test IRON.launch_number(r, Int64(16777216)) === 1.6777216f7
    @test_throws "no `Float32` equals it" IRON.launch_number(r, Int64(16777217))
    push!(r.lines, Symbol("network.jl:7"))
    @test_throws "the stage at network.jl:7 is passed to the cores" IRON.launch_number(r, Int64(-16777219))
end

# Host code that reads memory which a stage or other host code writes keeps
# its place among them.
const PASS_FACTOR = Ref(1.0f0)
@noinline pass_factor() = PASS_FACTOR[]
@noinline pass_set_factor!(v::Float32) = (PASS_FACTOR[] = v; nothing)
const PASS_SEEN = host_array(BFloat16, 16, 4)
@noinline pass_peek() = Float32(Array(PASS_SEEN)[1]) + 2.0f0
@fuse function pass_read_between!(y, W)
    PASS_SEEN .= BFloat16.(W * PASS_GLOBAL)
    s = pass_peek()
    y .= BFloat16.((W * PASS_GLOBAL) .* s)
    return y
end
@fuse function pass_ref_between!(y, W, x)
    t = W * x
    pass_set_factor!(3.0f0)
    s = pass_factor()
    y .= BFloat16.(t .* s)
    return y
end

@testset "host code that reads what was written" begin
    y, W, x = host_array(BFloat16, 16, 4), host_array(BFloat16, 16, 16), host_array(BFloat16, 16, 4)
    effects = Base.infer_effects(pass_factor, ())
    @test Core.Compiler.is_effect_free(effects) && !Core.Compiler.is_consistent(effects)
    # Host code that reads an array, or a `Ref` that other code may write,
    # has no place among the stages: both are errors.
    @test_throws r"the call of `pass_peek` at .*fuse_pass.jl:\d+" pass_lists(() -> pass_read_between!(y, W))
    @test_throws r"the call of `pass_factor` at .*fuse_pass.jl:\d+ has effects" pass_lists(() -> pass_ref_between!(y, W, x))
end

# All that a user's operation needs: a kernel and its tiles. The planner asks
# it for nothing else, and estimates it by the data that it moves.
IRON.nt.default_tiles(::typeof(pass_added!), y, operands...) = (size(y, 1), 16)
IRON.nt.default_grid(::typeof(pass_added!), y, operands...) = (cld(size(y, 2), 16),)
@fuse pass_added_biased(a, b, bias) = BFloat16.(pass_relu.(PassAdded(a, b) .+ bias))
# An operation that gives choices of its own.
struct PassChosen{A <: NPUArray{BFloat16, 2}} <: IRON.Operation{Float32, 2}
    a::A
    wide::Bool
end
Base.size(p::PassChosen) = size(p.a)
function IRON.choices(p::PassChosen, dest::NPUArray, f::IRON.StageFunction, asked::IRON.Asked)
    size(p, 1) == 16 || return IRON.StageChoice[]
    call(columns) = IRON.tile_call(pass_added!, (dest, p.a, f); grid = (cld(size(p, 2), columns),))
    return IRON.StageChoice[IRON.StageChoice(IRON.TileCall[call(columns)]) for columns in (asked.alone ? (32, 16) : ())]
end
@fuse pass_chosen(a) = BFloat16.(PassChosen(a, true))

@testset "the choices of a stage" begin
    a, b, bias = host_array(BFloat16, 16, 32), host_array(BFloat16, 16, 32), host_array(BFloat16, 16)
    _, lists = pass_lists(() -> pass_added_biased(a, b, bias))
    dest, x = only(only(lists))
    choice = only(IRON.stage_choices(dest, x))
    call = only(choice.calls)
    @test IRON.written_kernel(call.f) === pass_added! && call.grid == (2,) && isempty(choice.between)
    @test all(splat(===), zip(IRON.array_arguments(call), (dest, a, b, bias))) && length(IRON.array_arguments(call)) == 4

    # Choices of an operation's own, in its order.
    _, lists = pass_lists(() -> pass_chosen(a))
    dest, x = only(only(lists))
    found = IRON.stage_choices(dest, x)
    @test map(c -> only(c.calls).grid, found) == [(1,), (2,)]
    # The first is taken, or the one with the shortest estimate where they have one, and one that
    # cannot run is passed over: here one whose kernel is given a text or a symbol for an array.
    f = IRON.StageFunction{IRON.Result}((), ())
    choice_of(args, columns; seconds = nothing) = IRON.StageChoice(
        IRON.TileCall[IRON.tile_call(IRON.elementwise!, (args..., f, IRON.nt.Constant((16, columns))); grid = (cld(32, columns),))]; seconds,
    )
    wide(; seconds...) = choice_of((dest, a), 32; seconds...)
    narrow(; seconds...) = choice_of((dest, a), 16; seconds...)
    text(; seconds...) = choice_of((dest, "text"), 32; seconds...)
    symbol(; seconds...) = choice_of((dest, :symbol), 32; seconds...)
    picked(choices...) = only(IRON.picked_choice(IRON.Planning(), collect(choices), "`PassChosen`").calls).grid
    @test picked(wide(), narrow()) == (1,) && picked(narrow(), wide()) == (2,)
    @test picked(wide(seconds = 2), narrow(seconds = 1)) == (2,)
    @test picked(wide(seconds = 1), narrow(seconds = 1)) == (1,)
    @test picked(text(), narrow()) == (2,) && picked(text(seconds = 1), narrow(seconds = 2)) == (2,)
    @test_throws "1 of the 2 choices of `PassChosen` have no `seconds`" picked(wide(seconds = 2), narrow())
    @test_throws "`NaN`" picked(wide(seconds = NaN), narrow(seconds = 1))
    @test_throws r"none of the 2 choices of `PassChosen` can run. The one to prefer: .*String" picked(text(), symbol())
    @test_throws r"The one to prefer: .*Symbol" picked(text(seconds = 2), symbol(seconds = 1))
    # A launch that cannot be made says what was tried: the kernel and the
    # grid of every stage.
    stored, cube = host_array(BFloat16, 16, 32), host_array(BFloat16, 16, 32)
    _, lists = pass_lists(() -> pass_cube!(stored, cube))
    planned = only(IRON.plan_list(IRON.Planning(), only(lists), 0))
    unmade = IRON.unmade_launch(IRON.KernelError("the kernels do not fit", " at a place"), planned.stages)
    @test unmade.at == " at a place" && startswith(unmade.msg, "the kernels do not fit\nTried as one launch")
    @test occursin("`elementwise!` on a grid of 2", unmade.msg)
    # No choice is an error that says what was asked.
    @test_throws "`PassChosen` has no kernel for this stage (asked for with other stages)" IRON.stage_choices(
        dest, x, IRON.Asked(; alone = false),
    )
end

# An operation without a tile kernel is an error that says which method is
# missing, where its stage is planned.
struct PassKernelless{A <: NPUArray{BFloat16, 2}} <: IRON.Operation{Float32, 2}
    a::A
end
Base.size(p::PassKernelless) = size(p.a)
@fuse pass_kernelless!(y, a) = (y .= BFloat16.(PassKernelless(a)); y)

@testset "an operation without a kernel" begin
    y, a = host_array(BFloat16, 16, 32), host_array(BFloat16, 16, 32)
    @test_throws "the operation `PassKernelless` has no tile kernel: define `IRON.kernel(::PassKernelless) = kernel!`" IRON.kernel(
        PassKernelless(a),
    )
    _, lists = pass_lists(() -> pass_kernelless!(y, a))
    dest, x = only(only(lists))
    @test_throws "the operation `PassKernelless` has no tile kernel" IRON.stage_choices(dest, x)
end

# A destination of another size than the result is an error that names both.
@fuse pass_into!(y, W, x) = (y .= BFloat16.(W * x); y)

@testset "a destination of another size" begin
    W, x = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 16)
    @test_throws r"DimensionMismatch.*\(64, 16\).*\(64,\)"s pass_into!(host_array(BFloat16, 64), W, x)
    @test_throws DimensionMismatch pass_into!(host_array(BFloat16, 32, 16), W, x)
    @test IRON.stage_size(Broadcast.broadcasted(+, (1, 2, 3), Val(1))) == (3,)
end

# A product and the pass over its columns that are two launches stay two next
# to stages of other planners, which are otherwise joined into one design.
@fuse pass_soft_scaled!(p, y, W, x) = (p .= NNlib.softmax(W * x; dims = 1); y .= p .* 2.0f0; y)

@testset "a pass in a launch of its own is not joined" begin
    p, y = host_array(Float32, 1000, 64), host_array(Float32, 1000, 64)
    W, x = host_array(BFloat16, 1000, 64), host_array(BFloat16, 64, 64)
    _, lists = pass_lists(() -> pass_soft_scaled!(p, y, W, x))
    stages = only(lists)
    @test [typeof(planner) for (planner, _) in IRON.stage_runs(stages)] == [IRON.ProductPlanner, IRON.KernelPlanner]
    planned(apart) = IRON.plan_stages(IRON.ProductPlanner(), IRON.Planning(; options = IRON.PlanOptions(; apart)), stages[1:1], 0)
    @test [l.apart for l in planned(true)] == [true, true] && IRON.joined(IRON.Planning(), planned(true)) === nothing
    @test [l.apart for l in planned(false)] == [false]
    IRON.empty_plans!()
end

# A function without a name is said by its place, and an array of the host
# that a fused function makes by what the user wrote.
const pass_allocating = @fuse (y, W, x) -> begin
    t = zeros(Float32, 4)
    y .= BFloat16.(W * x .+ t[1])
    return y
end
@testset "messages about an anonymous function and an array of the host" begin
    y, W, x = host_array(BFloat16, 64, 16), host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 16)
    @test_throws r"^IRON: the anonymous function at \S+fuse_pass.jl:\d+ under `@fuse` cannot be compiled:\n  - the code at \S+fuse_pass.jl:\d+ makes an array of the host \(as `zeros`"s pass_allocating(y, W, x)
end

# `@device_code_npu` prints the launches of a list in place of running it.
@fuse function pass_classify!(p, h, x, W1, b1, W2, b2)
    h .= BFloat16.(pass_relu.(W1 * x .+ b1))
    p .= NNlib.softmax(W2 * h .+ b2; dims = 1)
    return p
end

@testset "the plan of a list as text" begin
    plan_of(f) = replace(sprint(io -> IRON.@device_code_npu io = io f()), r" at \S+:\d+" => "")
    # The calls of tile kernels are of the planner's choice: a kernel, its tiles and its grid. So is
    # the memory that the tiles need of an array that they do not divide.
    kernels(text) = filter(startswith("    `"), split(text, '\n'))
    copies(text) = filter(startswith("  copies "), split(text, '\n'))
    rest(text) = join(filter(line -> !startswith(line, "    `") && !startswith(line, "  copies "), split(text, '\n')), '\n')
    is_call(line) = occursin(r"^    `\w+!` for tiles \(\d+(, \d+)*\) on a grid of \d+( x \d+)*$", line)

    x, W1, b1 = host_array(BFloat16, 784, 1024), host_array(BFloat16, 512, 784), host_array(BFloat16, 512)
    W2, b2 = host_array(BFloat16, 10, 512), host_array(BFloat16, 10)
    h, p = host_array(BFloat16, 512, 1024), host_array(Float32, 10, 1024)
    text = plan_of(() -> pass_classify!(p, h, x, W1, b1, W2, b2))
    @test rest(text) == """
        launch 1:
          stage 1: a4 = BFloat16.(pass_relu.((a1 * a2) .+ a3))
            a1 512 x 784 BFloat16, a2 784 x 1024 BFloat16, a3 512 BFloat16 -> a4 512 x 1024 BFloat16
          stage 2: a7 = softmax((a5 * a4) .+ a6; dims = 1)
            a5 10 x 512 BFloat16, a4 512 x 1024 BFloat16 (of stage 1), a6 10 BFloat16 -> a7 10 x 1024 Float32
        """
    @test length(kernels(text)) == 2 && all(is_call, kernels(text))
    # The arrays with 10 rows, and not the others.
    @test Set(first.(split.(copies(text), " every time: its tiles need memory of "))) == Set("  copies a$q" for q in (5, 6, 7))
    @test_throws "`@device_code_npu` printed its plan instead" IRON.check_defined(p)

    # A pass over columns in a launch of its own, and a stage of another
    # planner after it.
    s, y = host_array(Float32, 1000, 64), host_array(Float32, 1000, 64)
    W, v = host_array(BFloat16, 1000, 64), host_array(BFloat16, 64, 64)
    text = IRON.with_options(() -> plan_of(() -> pass_soft_scaled!(s, y, W, v)); apart = true)
    @test rest(text) == """
        launch 1:
          stage 1: a3 = softmax(a1 * a2; dims = 1)
            a1 1000 x 64 BFloat16, a2 64 x 64 BFloat16 -> a3 1000 x 64 Float32
        launch 2, with other kernels than launch 1: another design:
          stage 1, the rest of it:
        launch 3, with other kernels than launch 2: another design:
          stage 2: a4 = a3 .* 2.0f0
            a3 1000 x 64 Float32 -> a4 1000 x 64 Float32
        """
    @test length(kernels(text)) == 3 && all(is_call, kernels(text)) && startswith(kernels(text)[3], "    `elementwise!`")
    # In one launch, the stages of two planners may become one design.
    text = IRON.with_options(() -> plan_of(() -> pass_soft_scaled!(s, y, W, v)); apart = false)
    @test count("launch ", text) == 3 && length(kernels(text)) == 3
    @test endswith(text, "These launches are one if their kernels fit the cores of one design, which is known when it is built.\n")

    # A product outside of a fused function is a list of one stage, and code
    # without stages says so.
    c = host_array(Float32, 64, 64)
    text = plan_of(() -> mul!(c, v, v))
    @test rest(text) == "launch 1:\n  stage 1: a2 = a1 * a1\n    a1 64 x 64 BFloat16 -> a2 64 x 64 Float32\n" && isempty(copies(text))
    @test plan_of(() -> nothing) == "`@device_code_npu`: the expression has no stages on the NPU\n"
    foreach(a -> IRON.undefine!(a, nothing), (p, h, s, y, c))
    IRON.empty_plans!()
end

# The launches of a list are made again when the kernels of one turn out not
# to fit a core, and it is an error that names the kernels if that goes on.
struct PassUnfit{A <: NPUArray{BFloat16, 2}} <: IRON.Operation{Float32, 2}
    x::A
end
Base.size(p::PassUnfit) = size(p.x)
struct PassUnfitPlanner <: IRON.StagePlanner end
IRON.planner(::PassUnfit) = PassUnfitPlanner()
const PASS_UNFIT = (; tries = Ref(0), stages = Ref(IRON.TileStage[]))
function IRON.plan_stages(::PassUnfitPlanner, planning, stages, before::Int)
    PASS_UNFIT.tries[] += 1
    unfit = IRON.PlannedLaunch(PASS_UNFIT.stages[], NPUArray[], Int[], Int[], Tuple{Vector{Int}, Int}[], false, () -> nothing, Int[])
    return IRON.PlannedLaunch[unfit]
end

@fuse pass_unfit_product!(y, W, x) = (y .= BFloat16.(W * x); y)

@testset "kernels that never fit a core" begin
    y, W, x = host_array(BFloat16, 16, 32), host_array(BFloat16, 16, 16), host_array(BFloat16, 16, 32)
    _, lists = pass_lists(() -> pass_unfit_product!(y, W, x))
    PASS_UNFIT.stages[] = only(IRON.launches_of(IRON.stage_statements(only(lists)))).tiles.stages
    @test_throws r"made 16 times.*The last one: `fused_\w+!` on a grid of \d+"s IRON.ready_launches(IRON.Planning(), Any[(host_array(Float32, 16, 32), PassUnfit(x))])
    @test PASS_UNFIT.tries[] == IRON.PLAN_ATTEMPTS == 16
    IRON.empty_plans!()
end

# A function of whole columns uses its argument several times: the expression
# is one value of the stage, and its number is passed once.
@fuse pass_normed_scaled!(y, W, x, s) = (y .= BFloat16.(layernorm((W * x) .* s)); y)

@testset "an expression that a function of columns uses again" begin
    y, W, x = host_array(BFloat16, 16, 32), host_array(BFloat16, 16, 16), host_array(BFloat16, 16, 32)
    _, lists = pass_lists(() -> pass_normed_scaled!(y, W, x, 3.0f0))
    list = only(lists)
    dest, stage = only(list)
    @test dest === y && IRON.stage_numbers(stage) == [3.0f0]
    # The planner of products has the same numbers, so its launches are taken.
    @test Float32.(IRON.run_slots(IRON.stage_statements(list))[2]) == [3.0f0]
    # Other numbers are another call of the same list.
    _, again = pass_lists(() -> pass_normed_scaled!(y, W, x, 5.0f0))
    @test IRON.stage_numbers(last(only(only(again)))) == [5.0f0]
end

# A fused function calls fused functions with arguments of known types, and
# their stages are its own. A function whose code does not give the types of
# what it calls, as one with its layers in a `Vector{Any}`, is no fused
# function.
@fuse pass_inner!(y, W, x) = (y .= BFloat16.(pass_relu.(W * x)); y)
@fuse pass_inner_chain!(y, W, V, x) = (y .= BFloat16.(V * BFloat16.(pass_relu.(W * x))); y)
@fuse function pass_two_layers!(layers, x)
    (y, W), (z, V) = layers
    pass_inner!(y, W, x)
    return pass_inner!(z, V, y)
end
@fuse function pass_chain_twice!(y, z, W, V, x)
    pass_inner_chain!(y, W, V, x)
    return pass_inner_chain!(z, W, V, x)
end
@fuse function pass_untyped!(layers::Vector{Any}, x)
    h = x
    for (y, W) in layers
        pass_inner!(y, W, h)
        h = y
    end
    return h
end
@fuse function pass_all_untyped!(given::Vector{Any})
    h = given[2]
    for (y, W) in given[1]
        pass_inner!(y, W, h)
        h = y
    end
    return h
end
@fuse pass_untyped_sizes(layers::Vector{Any}) = size(first(first(layers)))
@fuse pass_half_typed_layers!(y, layers::Vector{Any}, x) = (y .= BFloat16.(last(layers[1]) * x); pass_inner!(y, last(layers[2]), y))

# Whether two lists hold the same arrays.
pass_same(a, b) = length(a) == length(b) && all(splat(===), zip(a, b))

@testset "fused functions that call fused functions" begin
    x = host_array(BFloat16, 16, 32)
    y, z = host_array(BFloat16, 16, 32), host_array(BFloat16, 16, 32)
    W, V = host_array(BFloat16, 16, 16), host_array(BFloat16, 16, 16)
    # With known types the stages of both calls are stages of the caller:
    # one list, launched when it returns.
    code = pass_code(pass_two_layers!, ((y, W), (z, V)), x)
    @test !code.untyped && length(code.stages) == 2
    result, lists = pass_lists(() -> pass_two_layers!(((y, W), (z, V)), x))
    @test result === z && pass_same(map(first, only(lists)), [y, z])
    @test IRON.operation_of(last(only(lists)[2])).b === y
    # On its own, each function launches at its end.
    _, lists = pass_lists(() -> (pass_inner!(y, W, x); pass_inner!(z, V, y)))
    @test pass_same(map(l -> first(only(l)), lists), [y, z])
    # A function that is called twice has arrays of its own for each call,
    # and the same ones at the next call of the caller.
    _, lists = pass_lists(() -> pass_chain_twice!(y, z, W, V, x))
    stages = only(lists)
    @test length(stages) == 4 && pass_same(map(first, stages)[[2, 4]], [y, z]) && first(stages[1]) !== first(stages[3])
    _, again = pass_lists(() -> pass_chain_twice!(y, z, W, V, x))
    @test pass_same(map(first, only(again)), map(first, stages))

    # A function without a stage whose code does not give the types of what
    # it calls runs as it is written, which is right for arrays of the host
    # in such a container; a fused function that it reaches with arrays of
    # the NPU is an error that names both.
    layers = Any[(y, W), (z, V)]
    code = pass_code(pass_all_untyped!, Any[layers, x])
    @test code.untyped && code.call === nothing && isempty(code.stages)
    @test_throws r"the fused function `pass_inner!` was called at .*fuse_pass.jl:\d+ while `pass_all_untyped!`, a function under `@fuse`, ran as it is written" pass_lists(() -> pass_all_untyped!(Any[layers, x]))
    # With an array of the NPU among its arguments, that is an error when
    # the function is compiled, which names the lines.
    @test_throws r"the call of `[^`]*` at .*fuse_pass.jl:\d+ has arguments of the types \(Any.*which do not give.*Take `@fuse` off this function"s pass_lists(() -> pass_untyped!(layers, x))
    host = Any[(zeros(Float32, 16, 32), rand(Float32, 16, 16)), (zeros(Float32, 16, 32), rand(Float32, 16, 16))]
    hx = rand(Float32, 16, 32)
    result, lists = pass_lists(() -> pass_all_untyped!(Any[host, hx]))
    @test result === host[2][1] && isempty(lists)
    rounded(a) = Float32.(BFloat16.(a))
    @test result == rounded(pass_relu.(host[2][2] * rounded(pass_relu.(host[1][2] * hx))))
    sizes, lists = pass_lists(() -> pass_untyped_sizes(layers))
    @test sizes == (16, 32) && isempty(lists)
    # The task has no function open afterwards.
    _, lists = pass_lists(() -> pass_inner!(z, V, y))
    @test first(only(only(lists))) === z
    # With a stage of its own, a call that the types do not give is an error
    # when the function is compiled, with the line and what to do.
    @test_throws r"fuse_pass.jl:\d+.* a fused function needs concrete types. Take `@fuse` off this function" pass_lists(() -> pass_half_typed_layers!(y, layers, x))
end

# Two objects of one buffer in the stages of a list.
@fuse function pass_through_reshape(x, z)
    r = reshape(x, size(x))
    r .= z .+ z
    return x .+ z
end
@fuse function pass_other_size(x, z)
    r = reshape(x, 8, :)
    r .= z .+ z
    return x .+ x
end
@fuse pass_stored_twice!(y, a, b) = (y .= a .+ b; y .+ a)
@fuse pass_in_place!(y) = (y .= pass_relu.(y); y)
@fuse pass_updated!(y, x) = (y .+= x; y)
# An operation with a kernel that tile kernels can run.
struct PassDiff{A <: NPUArray{BFloat16, 2}} <: IRON.Operation{Float32, 2}
    a::A
    b::A
end
Base.size(p::PassDiff) = size(p.a)
function pass_diff!(y, a, b, f::F, tiles) where {F}
    j = IRON.nt.bid(1)
    for i in 1:IRON.nt.num_tiles(a, 1, tiles)
        d = Float32.(IRON.nt.load(a, (i, j), tiles)) .- Float32.(IRON.nt.load(b, (i, j), tiles))
        IRON.nt.store(y, (i, j), f(d, (i, j)))
    end
    return nothing
end
IRON.kernel(::PassDiff) = pass_diff!
IRON.nt.default_tiles(::typeof(pass_diff!), y, a, b, f) = (16, 16)
IRON.nt.default_grid(::typeof(pass_diff!), y, a, b, f, tiles) = (cld(size(a, 2), 16),)
@fuse pass_diff_in_place!(a, b) = (a .= BFloat16.(PassDiff(a, b)); a)
@fuse pass_diff_two(a, b) = BFloat16.(pass_relu.(PassDiff(a, b) .+ PassDiff(b, a)))

@testset "arrays of one buffer in a launch" begin
    x, z, wide = host_array(BFloat16, 16, 32), host_array(BFloat16, 16, 32), host_array(BFloat16, 8, 64)
    @test IRON.same_place(x, x) && IRON.same_place(x, reshape(x, 16, 32)) && !IRON.same_place(x, z)
    @test !IRON.same_place(x, reshape(x, 8, 64)) && IRON.may_overlap(x, reshape(x, 8, 64))
    @test !IRON.may_overlap(x, reshape(x, 16, 32)) && !IRON.may_overlap(x, z)

    # A `reshape` to the size that the array has is the array: the second
    # stage reads what the first stores.
    result, lists = pass_lists(() -> pass_through_reshape(x, z))
    planned = only(IRON.plan_list(IRON.Planning(), only(lists), 0))
    @test length(planned.arrays) == 3 && planned.arrays[1] !== x && IRON.same_place(planned.arrays[1], x)
    @test [s.arrays for s in planned.stages] == [[1, 2], [3, 1, 2]]
    @test planned.checks == [([2], 1), ([1, 2], 3)]
    # So is an array that the caller gives twice by two objects.
    _, lists = pass_lists(() -> pass_stored_twice!(reshape(x, 16, 32), x, z))
    planned = only(IRON.plan_list(IRON.Planning(), only(lists), 0))
    @test length(planned.arrays) == 3 && [s.arrays[1:2] for s in planned.stages] == [[1, 1], [3, 1]]

    # A `reshape` to another size overlaps the array: the launch ends before
    # the stage that reads it, and the two are not joined to one.
    _, lists = pass_lists(() -> pass_other_size(x, wide))
    planned = IRON.plan_list(IRON.Planning(), only(lists), 0)
    @test length(planned) == 2 && map(l -> length(l.stages), planned) == [1, 1]
    @test size(planned[1].arrays[1]) == (8, 64) && planned[2].arrays[2] === x
    @test IRON.joined(IRON.Planning(), planned) === nothing

    # A broadcast that stores into an array it reads does so in place: every
    # element needs its own place only.
    _, lists = pass_lists(() -> pass_in_place!(x))
    planned = only(IRON.plan_list(IRON.Planning(), only(lists), 0))
    @test only(planned.arrays) === x && only(planned.stages).arrays == [1, 1] && isempty(planned.fresh)
    _, lists = pass_lists(() -> pass_updated!(x, z))
    planned = only(IRON.plan_list(IRON.Planning(), only(lists), 0))
    @test length(planned.arrays) == 2 && only(planned.stages).arrays[1:2] == [1, 1] && planned.checks == [([1, 2], 1)]
    # An operation that reads its destination stores into an array of the
    # launch, which a second stage copies.
    a, b = host_array(BFloat16, 16, 32), host_array(BFloat16, 16, 32)
    _, lists = pass_lists(() -> pass_diff_in_place!(a, b))
    planned = only(IRON.plan_list(IRON.Planning(), only(lists), 0))
    spare = only(planned.fresh)
    @test spare == 1 && [s.arrays for s in planned.stages] == [[1, 2, 3], [2, 1]]
    @test planned.arrays[2] === a && planned.arrays[3] === b && planned.checks == [([2, 3], 2)]
    @test IRON.written_kernel(planned.stages[2].kernel.f) === IRON.elementwise!

    # Two operations in one expression, of which neither takes the other
    # (see `IRON.adds`): the second is a stage of its own, and the expression
    # takes its result as an array.
    two = compile_fused(pass_diff_two, typeof((a, b)))
    @test length(two.stages) == 2 && occursin("of = PassDiff(", two.stages[1]) && occursin("f = identity", two.stages[1])
    @test occursin("of = PassDiff(", two.stages[2]) && occursin("f = p -> BFloat16(pass_relu(p + ", two.stages[2])
    _, lists = pass_lists(() -> pass_diff_two(a, b))
    planned = only(IRON.plan_list(IRON.Planning(), only(lists), 0))
    @test [IRON.written_kernel(s.kernel.f) for s in planned.stages] == [pass_diff!, pass_diff!]
    @test planned.stages[2].arrays[4] == planned.stages[1].arrays[1]
end

# An array that a later stage stores into, or gives its operation, is not
# joined into that stage.
pass_stored_relu(W, x, b) = (h = W * x .+ b; h .= pass_relu.(h); x)
pass_used_twice(W, x) = (h = pass_relu.(x); BFloat16.(W * h .+ h))
pass_taken_twice(W, x) = (t = W * x; BFloat16.(t .* 2.0f0 .+ t))
pass_multiplied(W, x) = (t = W * x; t .* t)
pass_shifted_twice(x) = (t = pass_relu.(x); BFloat16.(t .* 2.0f0 .+ t))
pass_captures(W, x, s) = (v -> v * s).(W * x)
pass_dims(W, x, d) = BFloat16.(sum(W * x; dims = d))

@testset "which stages are joined, and their functions" begin
    W, x, b = host_array(BFloat16, 16, 16), host_array(BFloat16, 16, 32), host_array(BFloat16, 16)
    stored = compile_fused(pass_stored_relu, typeof((W, x, b)))
    @test length(stored.stages) == 2 && occursin("into = true", stored.stages[2]) && occursin("f = pass_relu(", stored.stages[2])
    twice = compile_fused(pass_used_twice, typeof((W, x)))
    @test length(twice.stages) == 2 && occursin("kept = true", twice.stages[1]) && occursin("f = p -> BFloat16(p + ", twice.stages[2])
    # The result of an operation that a stage takes twice is computed once:
    # it stays an array. A broadcast without an operation is joined.
    for f in (pass_taken_twice, pass_multiplied)
        code = compile_fused(f, typeof((W, x)))
        @test length(code.stages) == 2 && occursin("f = identity", code.stages[1]) && occursin("of = nothing", code.stages[2])
    end
    @test length(compile_fused(pass_shifted_twice, typeof((x,))).stages) == 1
    # A function that holds a value is an error that names the line.
    @test_throws r"the function of the expression at .*fuse_pass.jl:\d+ is not a constant" compile_fused(
        pass_captures, typeof((W, x, 2.0f0)),
    )
    # So are `dims` in a variable.
    @test_throws r"`sum` at .*fuse_pass.jl:\d+ has `dims` that are not the constant 1" compile_fused(pass_dims, typeof((W, x, 1)))
end

# Functions whose stages share a launch, or do not.
@fuse function pass_dependent!(h, W, u, x)
    v = BFloat16.(W * u)
    h .= BFloat16.(W * x .+ v)
    return h
end
@fuse function pass_conv_after!(h, y, x, K, W, z)
    y .= W * z
    h .= NNlib.conv(x, K)
    return h
end

@testset "stages that tile kernels run in one launch" begin
    planned(list) = IRON.plan_stages(IRON.ProductPlanner(), IRON.Planning(), list, 0)
    # A function of a product takes what the product before it stores: a tile
    # kernel loads it where the stage before left it.
    W, u = host_array(BFloat16, 512, 512), host_array(BFloat16, 512, 1)
    x, h = host_array(BFloat16, 512, 64), host_array(BFloat16, 512, 64)
    _, lists = pass_lists(() -> pass_dependent!(h, W, u, x))
    @test length(only(lists)) == 2
    launch = only(planned(only(lists)))
    @test length(launch.stages) == 2 && length(launch.arrays) == 5
    # A convolution after a product.
    N = 64
    x4, K, h4 = host_array(BFloat16, 28, 28, 1, N), host_array(BFloat16, 5, 5, 1, 6), host_array(BFloat16, 24, 24, 6, N)
    V, z, y = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64), host_array(Float32, 64, 64)
    _, lists = pass_lists(() -> pass_conv_after!(h4, y, x4, K, V, z))
    @test length(only(lists)) == 2
    launch = only(planned(only(lists)))
    @test length(launch.stages) == 2 && length(launch.arrays) == 6
end

# A fused function is one list of stages for the types of its arguments.
@fuse pass_layer!(h, l, x) = (h .= BFloat16.(pass_relu.(l.W * x .+ l.b)); h)
@fuse pass_network!(hs, layers, x) = foldl((x, (h, l)) -> pass_layer!(h, l, x), zip(hs, layers); init = x)
# Several values: the state is a tuple.
@fuse pass_counted_zip!(hs, layers, x) =
    foldl(((x, last), (i, (h, l))) -> (pass_layer!(h, l, x), i), enumerate(zip(hs, layers)); init = (x, 0))
@fuse function pass_nested_folds!(hs, layers, x)
    foreach(hs) do h
        foreach(layers) do l
            h .= BFloat16.(l.W * x)
        end
    end
    return x
end
@fuse function pass_vector_loop!(hs::Vector, layers::Vector, x)
    for (h, l) in zip(hs, layers)
        x = pass_layer!(h, l, x)
    end
    return x
end
@fuse function pass_range_loop!(h, l, x, n)
    for _ in 1:n
        pass_layer!(h, l, x)
    end
    return h
end
@fuse function pass_tuple_loop!(hs, layers, x)
    for (h, l) in zip(hs, layers)
        x = pass_layer!(h, l, x)
    end
    return x
end
@fuse function pass_branch!(y, W, x, flag)
    if flag
        y .= BFloat16.(W * x)
    else
        y .= BFloat16.(pass_relu.(W * x))
    end
    return y
end
@fuse pass_branch_number!(y, W, x, n) = (y .= BFloat16.((W * x) .* Float32(n > 2 ? n : 2 * n)); y)
@fuse pass_by_type!(y, W, x, f::F) where {F} = (f === identity ? (y .= BFloat16.(W * x)) : (y .= BFloat16.(f.(W * x))); y)

@testset "one list of stages for a call" begin
    x = host_array(BFloat16, 16, 32)
    hs = (host_array(BFloat16, 16, 32), host_array(BFloat16, 16, 32), host_array(BFloat16, 16, 32))
    layer(T = BFloat16) = (W = host_array(T, 16, 16), b = host_array(BFloat16, 16))
    same = (layer(), layer(), layer())
    # `foldl` over tuples is a stage for each element: with layers of one
    # type, and of different types.
    for layers in (same, (layer(), (W = host_array(BFloat16, 16, 16), b = 2.0f0), layer()))
        code = pass_code(pass_network!, hs, layers, x)
        @test length(code.stages) == 3 && !occursin("core.loop", code.lowered)
        result, lists = pass_lists(() -> pass_network!(hs, layers, x))
        @test result === hs[3] && pass_same(map(first, only(lists)), collect(hs))
        @test IRON.operation_of(last(only(lists)[3])).a === layers[3].W
        @test IRON.operation_of(last(only(lists)[2])).b === hs[1]
    end
    # A network of many layers.
    many, outs = ntuple(_ -> layer(), 40), ntuple(_ -> host_array(BFloat16, 16, 32), 40)
    result, lists = pass_lists(() -> pass_network!(outs, many, x))
    @test result === outs[40] && pass_same(map(first, only(lists)), collect(outs))
    # `enumerate` of `zip`, as stages.
    (result, n), lists = pass_lists(() -> pass_counted_zip!(hs, same, x))
    @test result === hs[3] && n == 3 && length(only(lists)) == 3
    # A fold in a fused block.
    x1 = let hs = hs, same = same, x = x
        () -> @fuse begin
            h = foldl((h, (y, l)) -> pass_layer!(y, l, h), zip(hs, same); init = x)
            h
        end
    end
    result, lists = pass_lists(x1)
    @test result === hs[3] && length(only(lists)) == 3
    # `foreach` in `foreach`.
    _, lists = pass_lists(() -> pass_nested_folds!(hs[1:2], same, x))
    @test length(only(lists)) == 6
    # The same function with arrays of the host.
    host = ((W = rand(Float32, 4, 4), b = rand(Float32, 4)), (W = rand(Float32, 4, 4), b = rand(Float32, 4)))
    hx, hh = rand(Float32, 4, 2), (zeros(Float32, 4, 2), zeros(Float32, 4, 2))
    result, lists = pass_lists(() -> pass_network!(hh, host, hx))
    rounded(a) = Float32.(BFloat16.(a))
    @test isempty(lists) && result == rounded(pass_relu.(host[2].W * rounded(pass_relu.(host[1].W * hx .+ host[1].b)) .+ host[2].b))

    # A stage in a loop is an error that shows the form to write: over a
    # tuple, a `Vector` and a range.
    in_loop = r"the stage at .*fuse_pass.jl:\d+.* is in a loop.*`x = foldl\(\(x, l\) -> l\(x\), layers; init = x\)`"s
    @test_throws in_loop pass_lists(() -> pass_tuple_loop!(hs, same, x))
    @test_throws in_loop pass_lists(() -> pass_vector_loop!(collect(hs), collect(same), x))
    @test_throws in_loop pass_lists(() -> pass_range_loop!(hs[1], same[1], x, 2))
    # So is a stage in a branch on a value of the call.
    y, W = hs[1], same[1].W
    @test_throws r"the stage at .*fuse_pass.jl:\d+ is in a branch on a value that is known only when the function runs" pass_lists(() -> pass_branch!(y, W, x, true))
    # A branch that computes a number, and one that a type decides, are none.
    _, lists = pass_lists(() -> pass_branch_number!(y, W, x, 3))
    @test length(only(lists)) == 1
    for f in (identity, pass_relu)
        _, lists = pass_lists(() -> pass_by_type!(y, W, x, f))
        @test length(only(lists)) == 1
    end
end

# Arrays, types and variables that the pass refuses.
pass_relu0(x) = max(x, zero(x))
@fuse pass_mixed(w, x, b) = BFloat16.(pass_relu0.(w * x .+ b))
@fuse pass_lay!(y, w, x) = (y .= BFloat16.(pass_relu0.(w * x)); y)
@fuse pass_any_outer!(ys::Vector{Any}, w, x) = (pass_lay!(ys[1], w, x); pass_lay!(ys[1], w, x); ys[1])
module PassGlobals
    SHIFT::Float32 = 1.0f0
    const R = Ref(2.0f0)
    const SCALE = 2.0f0
end
@fuse pass_global(w, x) = BFloat16.((w * x) .* PassGlobals.SHIFT)
@fuse pass_ref(w, x) = BFloat16.((w * x) .* PassGlobals.R[])
@fuse pass_constant(w, x) = BFloat16.((w * x) .* PassGlobals.SCALE)
@fuse function pass_boxed(ws, x)
    h = x
    foreach(ws) do w
        h = BFloat16.(pass_relu0.(w * h))
    end
    return h
end
@fuse function pass_tried(ws, x)
    try
        x = foldl((h, w) -> BFloat16.(pass_relu0.(w * h)), ws; init = x)
    catch
    end
    return x
end
@fuse function pass_tried_before(w, x)
    n = try
        size(w, 1) > 3 ? 1 : error("small")
    catch
        0
    end
    return BFloat16.((w * x) .* Float32(n))
end
@fuse pass_folded(ws, x) = foldl((h, w) -> BFloat16.(pass_relu0.(w * h)), ws; init = x)
@noinline pass_first(a) = Array(a)[1]
@fuse function pass_helper(w, x)
    y = BFloat16.(w * x)
    size(x, 2) == 32 || error("an element: ", pass_first(w))
    return y
end
pass_step(w, h) = BFloat16.(pass_relu0.(w * h))
@fuse pass_steps(ws, x) = foldl((h, w) -> pass_step(w, h), ws; init = x)

# The seconds of processor time that this process has used, in all threads.
pass_processor_seconds() = ccall(:clock, Clong, ()) / 1.0e6

@testset "messages about arrays, types and variables" begin
    W, x, b = host_array(BFloat16, 16, 16), host_array(BFloat16, 16, 32), host_array(BFloat16, 16)
    # An array of the host among arrays of the NPU is an error with the
    # line, which is found at once: the generic product of the host took 50 s
    # of compiling. The limit is on the time of the processor, which a busy
    # machine or a stopped process does not add to.
    # An adjoint and a view are arrays of the host too.
    host = zeros(BFloat16, 16, 16)
    for args in (
            (W, x, zeros(BFloat16, 16)), (host, x, b), (W, zeros(BFloat16, 16, 32), b), (host', x, b), (view(host, :, :), x, b),
            (W, view(zeros(BFloat16, 16, 32), :, 1:32), b), (W, x, zeros(BFloat16, 16)'),
        )
        before = pass_processor_seconds()
        @test_throws r"at .*fuse_pass.jl:\d+ .* an array of the host, a [^:]*BFloat16[^:]*: .*with `NPUArray\(a\)`"s pass_code(pass_mixed, args...)
        @test pass_processor_seconds() - before < 20
    end
    # A product of arrays of the NPU that are not two matrices is no stage.
    @test_throws r"the product at .*fuse_pass.jl:\d+ is of a .*, which is no stage" pass_code(pass_mixed, W, host_array(BFloat16, 16), b)
    @test length(pass_code(pass_mixed, W, x, b).stages) == 1
    # A fused function whose call has no types is named.
    @test_throws r"the call of the fused function `pass_lay!` at .*fuse_pass.jl:\d+.* has arguments of the types \(Any, " pass_code(pass_any_outer!, Any[x], W, x)
    # A global variable that is no constant, and what a `Ref` holds.
    @test_throws r"reads the global variable `Main\.(\w+\.)*PassGlobals.SHIFT` when the function runs.*Pass the value"s pass_code(pass_global, W, x)
    @test_throws r"reads the global variable `Main\.(\w+\.)*PassGlobals.R` when the function runs" pass_code(pass_ref, W, x)
    @test length(pass_code(pass_constant, W, x).stages) == 1
    # A variable in a box is named.
    @test_throws r"the variable `h` is assigned more than once and used by a function that is defined in the fused function.*`foldl` returns the new value"s pass_code(pass_boxed, (W, W), x)
    # A `try` around stages is refused, and one without stages is not.
    @test_throws r"the stage at .*fuse_pass.jl:\d+ is in a `try`.*Catch errors in the function that calls"s pass_code(pass_tried, (W, W), x)
    @test length(pass_code(pass_tried_before, W, x).stages) == 1
    @test length(pass_code(pass_folded, (W, W, W), x).stages) == 3
    # The calls of a fold are made anew when a method that they call is.
    @test length(pass_code(pass_steps, (W, W, W), x).stages) == 3
    @eval pass_step(w, h) = BFloat16.(pass_relu0.(w * BFloat16.(w * h)))
    @test length(Base.invokelatest(pass_code, pass_steps, (W, W, W), x).stages) == 6
    @eval @fuse pass_steps(ws, x) = foldl((h, w) -> pass_step(w, h), Base.tail(ws); init = x)
    @test length(Base.invokelatest(pass_code, pass_steps, (W, W, W), x).stages) == 4
    # Code that the pass does not see, on the way to an error, reads an
    # array: that is an error which says so, and nothing was launched.
    @test length(pass_code(pass_helper, W, x).stages) == 1
    @test_throws "the host reads or writes an array of the NPU, or waits for the NPU, while a fused function runs" pass_lists(() -> pass_helper(W, host_array(BFloat16, 16, 8)))
    recorder = task_local_storage(IRON.RECORDER_KEY)
    @test IRON.RECORDING[] == 0 && recorder.depth == 0 && isempty(recorder.kinds)
    _, lists = pass_lists(() -> pass_helper(W, x))
    @test length(only(lists)) == 1
end

# Boxes and branches around stages.
struct PassDense{A, F}
    w::A
    f::F
end
(d::PassDense)(x) = BFloat16.(d.f.(d.w * x))
@fuse function pass_keyword_branch(ls, x; flag = true)
    flag && (x = ls[1](x))
    return x
end
@fuse function pass_other_box(ls, x, flag::Bool)
    n = 0
    bump() = (n += 1)
    if flag
        x = ls[1](x)
    end
    return x
end

@testset "messages about boxes and branches" begin
    x = host_array(BFloat16, 16, 32)
    d1, d2 = PassDense(host_array(BFloat16, 16, 16), pass_relu0), PassDense(host_array(BFloat16, 16, 16), identity)
    # A box that is not the problem is not named.
    message = try
        pass_code(pass_other_box, (d1, d2), x, true)
    catch e
        sprint(showerror, e)
    end
    @test occursin("is in a branch on a value", message) && !occursin("assigned more than once", message)
    # A function with keyword arguments has its name in a message.
    @test_throws r"the fused function `pass_keyword_branch` cannot be compiled" pass_code((ls, x) -> pass_keyword_branch(ls, x; flag = true), (d1, d2), x)
end

# Stages that the types do not show, and what a list is launched for.
struct PassUntyped
    W
    b
end
(l::PassUntyped)(x) = BFloat16.(pass_relu0.(l.W * x .+ l.b))
@fuse pass_untyped_chain(ls, x) = foldl((x, l) -> l(x), ls; init = x)
@fuse pass_dict(d) = d[:W] * BFloat16.(pass_relu0.(d[:W] * d[:x]))
@fuse pass_vector_of_any(v) = v[1] * BFloat16.(v[1] * v[2])
@fuse pass_dict_broadcast(d) = BFloat16.(d[:x] .* 2.0f0)
@fuse pass_map_vector(Ws, x) = map(W -> BFloat16.(W * x), Ws)
@fuse pass_three_factors(W, x) = W * W * x
@fuse pass_two_products(W, x) = W * BFloat16.(W * x)
@fuse pass_prints(W, x) = (IRON.@device_code_npu io = devnull pass_called!(x, W, x); BFloat16.(W * x))
@fuse pass_designs(W, x) = IRON.SharedDesign(() -> pass_called!(x, W, x))
@fuse pass_enters(design, W, x) = IRON.shared(() -> BFloat16.(W * x), design)
@fuse pass_product(W, x) = BFloat16.(pass_relu0.(W * x))
@fuse pass_product!(y, W, x) = (y .= BFloat16.(pass_relu0.(W * x)); y)
@fuse pass_two_stores!(y, z, W, x) = (y .= BFloat16.(W * x); z .= BFloat16.(W * y); z)
@fuse pass_adds!(y, a, b) = (y .= BFloat16.(a .+ b); y)
@fuse pass_adds_many!(y, a, bs) = (y .= BFloat16.(foldl((s, b) -> s .+ b, bs; init = a)); y)

# The arrays of the NPU in the expression `x` of a stage, by identity.
pass_arrays_of(x) = pass_arrays!(Set{UInt}(), x, 0)
function pass_arrays!(found::Set{UInt}, @nospecialize(x), depth::Int)
    x isa NPUArray && return push!(found, objectid(x))
    (depth > 8 || x isa Union{Number, Function, Type, Symbol, AbstractString, Array}) && return found
    for i in 1:nfields(x)
        isdefined(x, i) && pass_arrays!(found, getfield(x, i), depth + 1)
    end
    return found
end

@testset "stages that the pass does not see, and lists without launches" begin
    W, x = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 16)
    message(f) =
    try
        f()
        "no error"
    catch e
        sprint(showerror, e)
    end

    # Values without types hide the stages from the pass. The function then
    # runs as it is written, and its first product or broadcast is an error
    # that names the function and the place, never a launch of its own.
    unseen = r"`pass_\w+`, a function under `@fuse`, computes on the NPU at .*fuse_pass.jl:\d+ in code whose stages the pass did not see"
    for call in (
            () -> pass_dict(Dict{Symbol, Any}(:W => W, :x => x)), () -> pass_vector_of_any(Any[W, x]),
            () -> pass_dict_broadcast(Dict{Symbol, Any}(:x => x)),
        )
        (_, lists) = pass_lists(() -> @test occursin(unseen, message(call)))
        @test isempty(lists)
    end
    @test occursin("and not a `Dict` or a `Vector` of `Any`", message(() -> pass_vector_of_any(Any[W, x])))
    # Layers with fields without types, in a tuple: the message has a line.
    untyped = message(() -> pass_code(pass_untyped_chain, (PassUntyped(W, x), PassUntyped(W, x)), x))
    @test occursin("which do not give the method", untyped) && occursin(r"fuse_pass.jl:\d+", untyped)
    @test !occursin("an unknown line", untyped)
    # `map` over a `Vector` is a loop.
    @test_throws "is in a loop" pass_code(pass_map_vector, [W, W], x)
    # A product of three factors says how to write it.
    @test_throws r"the product at .*fuse_pass.jl:\d+ has three factors or more.*Write `A \* BFloat16.\(B \* C\)`" pass_code(pass_three_factors, W, x)
    @test length(only(last(pass_lists(() -> pass_two_products(W, x))))) == 2

    # Printing launches, and making or entering a shared design, are for the
    # code around a fused function: an error with the line, and the pass does
    # not go into the code that plans.
    design = (out = host_array(BFloat16, 64, 16); IRON.SharedDesign(() -> pass_called!(out, W, x); compiling = nothing))
    for call in (() -> pass_code(pass_prints, W, x), () -> pass_code(pass_designs, W, x), () -> pass_code(pass_enters, design, W, x))
        before = pass_processor_seconds()
        @test_throws r"the code at .*fuse_pass.jl:\d+ prints the launches of an expression \(`@device_code_npu`\), or makes or enters a shared design" call()
        @test pass_processor_seconds() - before < 300
    end

    # Stages that store into arrays without elements are no launch, as Julia
    # computes nothing for them, and their results can be read.
    empty(M, K, N) = (host_array(BFloat16, M, N), host_array(BFloat16, M, K), host_array(BFloat16, K, N))
    for (M, K, N) in ((64, 64, 0), (0, 64, 16), (0, 0, 0))
        y, A, B = empty(M, K, N)
        IRON.undefine!(y, "new")
        @test pass_product!(y, A, B) === y && y.shared.undefined === nothing
        out = host_array(Float32, M, N)
        @test mul!(out, A, B) === out
    end
    y = host_array(BFloat16, 64, 0)
    @test pass_adds!(y, host_array(BFloat16, 64, 0), host_array(BFloat16, 64, 0)) === y
    # An array without elements among stages that store elements is an
    # error: Julia's zeros for a product without columns to multiply are
    # nothing that a core computes.
    y, A, B = empty(64, 0, 16)
    @test_throws r"an array of size 64 x 0 has no elements, in stages that store into arrays which have elements.*fuse_pass.jl:\d+"s pass_product!(y, A, B)
    @test_throws "an array of size 64 x 0 has no elements" mul!(host_array(Float32, 64, 16), A, B)
    @test_throws "an array of size 0 x 64 has no elements" pass_two_stores!(host_array(BFloat16, 64, 16), host_array(BFloat16, 0, 16), host_array(BFloat16, 0, 64), x)

    # A stage with more arrays than a launch takes says to write two statements.
    @test_throws r"a stage computes with 18 arrays, its result included, and a launch takes 15: write the expression as two statements.*fuse_pass.jl:\d+"s pass_adds_many!(
        host_array(BFloat16, 64, 16), x, ntuple(_ -> host_array(BFloat16, 64, 16), 16),
    )

    # `empty_plans!` empties the lists of launches of the fused functions.
    key = only(pass_keys(() -> pass_product(W, x)))
    program = pass_code(pass_product, W, x).program
    @atomic program.last = program.entries[key] = IRON.Entry(key, IRON.EntryLaunch[], false)
    IRON.empty_plans!()
    @test isempty(program.entries) && program.last === nothing

    # Fused functions on several tasks: each call has the list of its own
    # stages, with its own arrays.
    tasks, calls = 4, 25
    inputs = [[host_array(BFloat16, 64, 16) for _ in 1:calls] for _ in 1:tasks]
    (results, lists) = pass_lists() do
        map(fetch, [Threads.@spawn([pass_two_products(W, a) for a in inputs[t]]) for t in 1:tasks])
    end
    @test length(lists) == tasks * calls && all(list -> length(list) == 2, lists)
    # The second stage of a list stores the result of its call, and computes
    # with what the first stored of the input of that call.
    of_result = IdDict(last(list)[1] => list for list in lists)
    @test length(of_result) == tasks * calls
    @test all(
        haskey(of_result, results[t][c]) && pass_arrays_of(of_result[results[t][c]][1][2]) == Set([objectid(W), objectid(inputs[t][c])])
            for t in 1:tasks, c in 1:calls
    )
    IRON.empty_plans!()
end

@fuse pass_inner(W, x) = BFloat16.(W * x)
const PASS_CONSTANTS = (host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 16))
const PASS_HIDDEN_LINE = @__LINE__() + 1
@noinline pass_hidden(n) = size(pass_inner(PASS_CONSTANTS...), 1) + n
@fuse pass_wraps(n::Int) = pass_hidden(n)
# A tile kernel, with tile sizes and a grid by default.
function pass_copied!(y, x, tiles)
    j = IRON.NPUTile.bid(1)
    IRON.NPUTile.store(y, (1, j), IRON.NPUTile.load(x, (1, j), tiles))
    return nothing
end
IRON.NPUTile.default_tiles(::typeof(pass_copied!), y, x) = (size(x, 1), 16)
IRON.NPUTile.default_grid(::typeof(pass_copied!), y, x, tiles) = (cld(size(x, 2), 16),)
@fuse pass_launches_tiles(W, x, y) = (IRON.@npu pass_copied!(y, x); BFloat16.(W * x))
@fuse pass_designs_tiles(W, x, y) = (IRON.NPUTile.design(() -> pass_copied!(y, x)); BFloat16.(W * x))
@fuse pass_prints_tiles(W, x, y) = (IRON.@device_code_tiles io = devnull pass_copied!(y, x); BFloat16.(W * x))

# An operation whose planning ends with an error, and with `held` waits before
# until the test says so.
struct PassHeld{held, A} <: IRON.Operation{BFloat16, 2}
    x::A
    PassHeld{held}(x) where {held} = new{held, typeof(x)}(x)
end
Base.size(op::PassHeld) = size(op.x)
const PASS_PLANNING, PASS_RELEASE = Channel{Nothing}(1), Channel{Nothing}(1)
function IRON.choices(op::PassHeld{held}, dest::NPUArray, f::IRON.StageFunction, asked::IRON.Asked) where {held}
    held && (put!(PASS_PLANNING, nothing); take!(PASS_RELEASE))
    return error("this stage was planned")
end

@testset "lists that are made while others are, or while plans are forgotten" begin
    W, x = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 16)

    # While the launches of a list are made, which can take a build, other tasks
    # make those of other lists, and the plans can be forgotten.
    finishes(task) = timedwait(() -> istaskdone(task), 60) === :ok
    planned(held) = Threads.@spawn try
        copyto!(host_array(BFloat16, 64, 16), Broadcast.broadcasted(identity, PassHeld{held}(x)))
    catch e
        sprint(showerror, e)
    end
    making = planned(true)
    take!(PASS_PLANNING)
    other, emptying = planned(false), Threads.@spawn IRON.empty_plans!()
    @test finishes(other) && finishes(emptying) && !istaskfailed(emptying)
    @test !istaskdone(making)
    put!(PASS_RELEASE, nothing)
    @test finishes(making) && all(task -> contains(fetch(task), "this stage was planned"), (making, other))

    # It releases the arrays that functions keep between calls as well.
    kept() = count(!isnothing, Iterators.flatten(k.arrays for k in (w.value for w in IRON.ALL_KEPT) if k !== nothing); init = 0)
    pass_lists(() -> pass_two_products(W, x))
    @test kept() > 0
    IRON.empty_plans!()
    @test kept() == 0
    @test length(only(last(pass_lists(() -> pass_two_products(W, x))))) == 2

    # A destination without elements has to be of the size of its stage.
    mismatch = try
        pass_product!(host_array(BFloat16, 64, 0), W, x)
    catch e
        e
    end
    @test mismatch isa DimensionMismatch
    @test occursin(r"the result of a stage has dimensions \(64, 16\) but its destination has \(64, 0\).*fuse_pass.jl:\d+"s, mismatch.msg)
    @test_throws DimensionMismatch mul!(host_array(Float32, 64, 0), W, x)
    # Stages that compute nothing are no launch for a dry run or for
    # `@device_code_npu` either.
    xe, ye, fe = host_array(BFloat16, 64, 0), host_array(BFloat16, 64, 0), host_array(Float32, 64, 0)
    @test_throws "the dry run recorded no matrix product" IRON.SharedDesign(() -> (pass_product!(ye, W, xe); mul!(fe, W, xe)); compiling = nothing)
    printed = sprint(io -> IRON.@device_code_npu io = io (pass_product!(ye, W, xe); mul!(fe, W, xe)))
    @test count("1 stage stores into arrays without elements, which is no launch", printed) == 2
    @test ye.shared.undefined === nothing && fe.shared.undefined === nothing

    # A function under `@fuse` without a stage that calls a fused function
    # where the pass does not look: the error names the line of that call.
    @test_throws Regex(
        "the fused function `pass_inner` was called at .*fuse_pass.jl:$PASS_HIDDEN_LINE while `pass_wraps`, a function " *
            "under `@fuse`, ran as it is written: the pass found no stage in it, and did not see this call"
    ) pass_wraps(1)
    # Tile kernels are launched, made into designs and printed around a
    # fused function, not in it.
    y = host_array(Float32, 64, 16)
    for f in (pass_launches_tiles, pass_designs_tiles, pass_prints_tiles)
        @test_throws r"the code at .*fuse_pass.jl:\d+ launches a tile kernel \(`@npu`\), makes a design of tile kernels" pass_code(f, W, x, y)
    end
    IRON.empty_plans!()
end

# Folds over tuples (see `src/fuse/folds.jl`).
@fuse pass_fold(ls, x) = foldl((h, l) -> l(h), ls; init = x)
@fuse pass_fold_first(xs) = foldl((h, l) -> l(h), xs)
@fuse pass_fold_zip(ws, fs, x) = foldl((h, (w, f)) -> BFloat16.(f.(w * h)), zip(ws, fs); init = x)
@fuse pass_fold_odd(ls, x) = foldl((h, (i, l)) -> isodd(i) ? l(h) : h, enumerate(ls); init = x)
@fuse pass_fold_back(ls, x) = foldl((h, l) -> l(h), Iterators.reverse(ls); init = x)
@fuse pass_fold_pairs(ls, x) = foldl((h, (name, l)) -> name === :skip ? h : l(h), pairs(ls); init = x)
@fuse pass_map(ls, x) = last(map(l -> l(x), ls))
@fuse pass_each!(hs, ls, x) = (foreach((h, l) -> (h .= BFloat16.(l.f.(l.w * x)); nothing), hs, ls); hs)
@fuse pass_fold_twice(ls, x) = foldl((h, l) -> l(l(h)), ls; init = x)
@fuse pass_fold_blocks(blocks, x) = foldl((h, block) -> foldl((h, l) -> l(h), block; init = h), blocks; init = x)
pass_again(ls, x, n) = (x = foldl((h, l) -> l(h), ls; init = x); n <= 1 ? x : pass_again(ls, x, n - 1))
@fuse pass_recurring(ls, x) = pass_again(ls, x, 2)
pass_grow(l, x, acc, n) = n == 0 ? foldl((h, _) -> l(h), acc; init = x) : pass_grow(l, x, (acc, 1), n - 1)
@fuse pass_growing(l, x) = pass_grow(l, x, (), 3)

@testset "folds over tuples are a stage for each element" begin
    # The overlays do what Base does: the calls in their order, as many
    # as the shortest tuple has elements, and Base's own method for what
    # has no length in its type.
    calls = Any[]
    seen(xs...) = (push!(calls, xs); length(calls))
    for ts in (((1, 2.0, :a),), ((1, 2.0, :a), (4, 5)), ((1, 2), (), (3,)), ((),), ntuple(_ -> ntuple(identity, 40), 2))
        empty!(calls)
        ours, ourcalls = IRON.map_fixed(seen, ts...), copy(calls)
        empty!(calls)
        @test ours === map(seen, ts...) && ourcalls == calls
        empty!(calls)
        @test IRON.foreach_fixed(seen, ts...) === nothing && calls == ourcalls
    end
    for itr in (
            (1, 2.0, 3), (), (a = 1, b = 2.0), zip((1, 2, 3), (4.0, 5)), enumerate((1, 2.0)), Iterators.reverse((1, 2.0, 3)),
            enumerate(zip((1, 2), Iterators.reverse((3.0, 4)))), zip((1, 2), [3, 4, 5]), ntuple(i -> isodd(i) ? i : Float64(i), 40),
        )
        @test IRON.fold_fixed(=>, 0, itr) === foldl(=>, itr; init = 0)
        isempty(itr) || @test IRON.fold_fixed(=>, IRON.NoInit(), itr) === foldl(=>, itr)
    end
    @test_throws ArgumentError IRON.fold_fixed(=>, IRON.NoInit(), ())
    # `pairs` of a `NamedTuple`, and of a tuple, which is left to Base.
    named = (a = 1, b = 2.0)
    @test IRON.fold_fixed((s, (k, v)) -> (s..., k, v), (), pairs(named)) === foldl((s, (k, v)) -> (s..., k, v), pairs(named); init = ())
    @test IRON.fold_fixed(=>, 0, pairs((1, 2.0))) === foldl(=>, pairs((1, 2.0)); init = 0)

    x = host_array(BFloat16, 16, 32)
    d1, d2 = PassDense(host_array(BFloat16, 16, 16), pass_relu0), PassDense(host_array(BFloat16, 16, 16), identity)
    W1, W2 = d1.w, d2.w
    # The matrices of the products of the only list of `lists`.
    weights(lists) = [IRON.operation_of(last(stage)).a for stage in only(lists)]
    # Each form with 3 and with 40 layers of two types: one list, with the
    # products in the order of plain Julia.
    for n in (3, 40)
        ls = ntuple(i -> isodd(i) ? d1 : d2, n)
        ws = collect(Any, map(l -> l.w, ls))
        hs = ntuple(_ -> host_array(BFloat16, 16, 32), n)
        for (f, args, expected) in (
                (pass_fold, (ls, x), ws), (pass_fold_first, ((x, ls...),), ws), (pass_fold_back, (ls, x), reverse(ws)),
                (pass_fold_zip, (map(l -> l.w, ls), map(l -> l.f, ls), x), ws), (pass_fold_odd, (ls, x), ws[1:2:end]),
                (pass_map, (ls, x), ws), (pass_each!, (hs, ls, x), ws), (pass_fold_twice, (ls, x), repeat(ws; inner = 2)),
            )
            result, lists = pass_lists(() -> f(args...))
            @test pass_same(weights(lists), expected)
            f === pass_each! && @test result === hs && pass_same(map(first, only(lists)), collect(hs))
        end
    end
    # A `NamedTuple`, a fold in a fold, tuples of different lengths, and no element.
    _, lists = pass_lists(() -> pass_fold((a = d1, b = d2), x))
    @test pass_same(weights(lists), [W1, W2])
    _, lists = pass_lists(() -> pass_fold_pairs((a = d1, skip = d1, b = d2), x))
    @test pass_same(weights(lists), [W1, W2])
    _, lists = pass_lists(() -> pass_fold_blocks(((d1, d2), (d2,), (), (d1,)), x))
    @test pass_same(weights(lists), [W1, W2, W2, W1])
    hs = (host_array(BFloat16, 16, 32), host_array(BFloat16, 16, 32))
    _, lists = pass_lists(() -> pass_each!(hs, (d1, d2, d1), x))
    @test pass_same(weights(lists), [W1, W2])
    result, lists = pass_lists(() -> pass_fold((), x))
    @test result === x && isempty(lists)
    # The same functions with arrays of the host are plain Julia.
    h1, h2 = PassDense(rand(Float32, 4, 4), pass_relu0), PassDense(rand(Float32, 4, 4), identity)
    hx = rand(Float32, 4, 2)
    result, lists = pass_lists(() -> pass_fold_twice((h1, h2), hx))
    @test isempty(lists) && result == h2(h2(h1(h1(hx))))
    # A function that calls itself is refused as recursion is, with a
    # signature that grows and with one that stays.
    @test_throws r"the fused function `pass_growing` cannot be compiled" pass_code(pass_growing, d1, x)
    @test_throws r"the fused function `pass_recurring` cannot be compiled" pass_code(pass_recurring, (d1, d2), x)
end

# Shared designs of fused functions (`IRON.SharedDesign`): the dry run records
# the lists of the functions that the pass compiled, and makes one design of
# the tile kernels of their products.
@fuse pass_shared_layer!(h, l, x) = (h .= BFloat16.(l.f.(l.w * x)); h)
@fuse pass_shared_net!(hs, ls, x) = foldl((x, (h, l)) -> pass_shared_layer!(h, l, x), zip(hs, ls); init = x)
@fuse pass_shared_tanh!(y, W, x) = (y .= BFloat16.(tanh.(W * x)); y)
@fuse pass_shared_plain!(y, x) = (y .= BFloat16.(pass_relu0.(x)); y)
@fuse function pass_shared_mixed!(y, z, W, x)
    y .= BFloat16.(pass_relu.(W * x))
    z .= x .+ x
    return y
end

@testset "shared designs of fused functions" begin
    N = 16
    x, W = host_array(BFloat16, 64, N), host_array(BFloat16, 64, 64)
    ls = (PassDense(W, pass_relu0), PassDense(host_array(BFloat16, 64, 64), identity), PassDense(W, pass_relu0))
    hs = ntuple(_ -> host_array(BFloat16, 64, N), 3)
    y, z = host_array(BFloat16, 64, N), host_array(BFloat16, 64, N)
    net!() = pass_shared_net!(hs, ls, x)
    kernel_ids(design) = design.tiles.ids
    IRON.empty_plans!()

    # The dry run goes through the pass, with its folds, and launches nothing:
    # what the stages were to store cannot be read until it is over.
    codes = Set{UInt}()
    compiled = length(pass_codes!(codes))
    IRON.undefine!(hs[1], "not stored yet")
    design = let
        IRON.SharedDesign(; compiling = nothing) do
            @test IRON.dry_run() && IRON.SCOPE[].design === nothing
            @test net!() === hs[3]
            @test_throws "dry run for an `IRON.SharedDesign`" IRON.check_defined(hs[3])
            @test_throws "dry run for an `IRON.SharedDesign`" IRON.check_defined(hs[1])
            IRON.check_defined(x)
            @test_throws "is in another's" IRON.SharedDesign(net!; compiling = nothing)
        end
    end
    @test length(pass_codes!(codes)) > compiled && !IRON.dry_run()
    @test hs[1].shared.undefined == "not stored yet" && hs[2].shared.undefined === nothing && hs[3].shared.undefined === nothing
    IRON.undefine!(hs[1], nothing)
    @test !isempty(kernel_ids(design))
    @test occursin("tile kernels", sprint(show, design))
    # A stage without a product is not computed in the dry run either, and
    # the design has nothing of it; a dry run of such stages only is an error.
    let
        same = IRON.SharedDesign(; compiling = nothing) do
            net!()
            pass_shared_plain!(z, x)
            @test_throws "dry run for an `IRON.SharedDesign`" IRON.check_defined(z)
        end
        @test kernel_ids(same) == kernel_ids(design) && z.shared.undefined === nothing
        @test_throws "recorded no matrix product and no convolution" IRON.SharedDesign(() -> pass_shared_plain!(z, x); compiling = nothing)
        @test z.shared.undefined === nothing
        # A second dry run adds to the kernels of a design, in a new one.
        more = IRON.SharedDesign(() -> pass_shared_tanh!(y, W, x), design; compiling = nothing)
        @test issubset(kernel_ids(design), kernel_ids(more)) && length(kernel_ids(more)) > length(kernel_ids(design))
        @test more.id > design.id
    end

    # An error in the dry run leaves the arrays as they were.
    IRON.undefine!(y, "before")
    let
        @test_throws "stop" IRON.SharedDesign(; compiling = nothing) do
            pass_shared_tanh!(y, W, x)
            error("stop")
        end
    end
    @test y.shared.undefined == "before" && !IRON.dry_run()
    IRON.undefine!(y, nothing)

    # A task started in the dry run records too. One that calls a fused
    # function after the dry run has ended fails, and what it was to store
    # cannot be read.
    go = Channel{Nothing}(1)
    late = Ref{Task}()
    tasked = let
        IRON.SharedDesign(; compiling = nothing) do
            wait(Threads.@spawn net!())
            late[] = Threads.@spawn (take!(go); pass_shared_tanh!(y, W, x))
        end
    end
    @test kernel_ids(tasked) == kernel_ids(design)
    put!(go, nothing)
    @test_throws "after the dry run had ended" fetch(late[])
    @test occursin("after the dry run had ended", something(y.shared.undefined, ""))
    IRON.undefine!(y, nothing)

    # What a build throws. Code that is too much for a core is an error
    # that names the kernels, where the design is made; a stack that does
    # not fit has the tiles made smaller first, and is that error at last.
    builds = Ref(0)
    fails(err) = _ -> (builds[] += 1; throw(err))
    let
        @test_throws r"the code of the tile kernels `.*` does not fit the program memory of a core" IRON.SharedDesign(
            net!; compiling = fails(IRON.ProgramOverflow("core_0_2", 100)),
        )
        @test builds[] == 1
        @test_throws r"needs 6000 bytes of stack" IRON.SharedDesign(net!; compiling = fails(IRON.StackShortfall(6000, 1000)))
        @test builds[] > 2
        # Any other failure of a build is its error, and leaves nothing
        # behind: the next design is built again.
        builds[] = 0
        @test_throws "no toolchain" IRON.SharedDesign(net!; compiling = fails(ErrorException("no toolchain")))
        built = IRON.SharedDesign(net!; compiling = _ -> (builds[] += 1; nothing))
        @test builds[] == 2 && kernel_ids(built) == kernel_ids(design)
    end

    # In `IRON.shared` with `strict`, a fused function that the design does
    # not take is an error that says why and names the line, before anything
    # is compiled: one whose kernels the dry run did not record, and one
    # with a stage that is no product.
    let
        IRON.shared(design; strict = true) do
            @test_throws r"with `strict`, a fused function does not run on the shared design: the dry run recorded no launch whose tile kernels compute its stages.*fuse_pass.jl:\d+"s pass_shared_tanh!(y, W, x)
            @test occursin("did not complete", something(y.shared.undefined, ""))
            @test_throws r"does not run on the shared design: it has a broadcast without an operation.*fuse_pass.jl:\d+"s pass_shared_plain!(z, x)
        end
    end
    foreach(a -> IRON.undefine!(a, nothing), (y, z))

    # Without `strict`, what the kernels of the design do not compute is
    # planned as outside of `IRON.shared`, on a design of its own, which
    # `IRON.run_counts` counts.
    fallback(f) = last(IRON.planned_launches(IRON.Planning(IRON.SCOPE[]), only(last(pass_lists(f)))))
    IRON.shared(design) do
        @test !IRON.SCOPE[].strict
        @test !fallback(net!)
        @test fallback(() -> pass_shared_tanh!(y, W, x))
        @test IRON.launches_of(statements_of(() -> pass_shared_tanh!(y, W, x))) === nothing
    end
    @test !fallback(() -> pass_shared_tanh!(y, W, x))
    # `@device_code_npu` prints the launches that would run: a list with a stage
    # that is no product runs outside of the shared design as a whole.
    text(f) = sprint(io -> IRON.@device_code_npu io = io f())
    mixed() = pass_shared_mixed!(y, z, W, x)
    outside = text(mixed)
    IRON.shared(design) do
        @test !contains(text(net!), "outside of `IRON.shared`")
        @test text(mixed) == "The kernels of the shared design do not compute these stages: they run as outside of `IRON.shared`.\n" * outside
    end
    @test_throws "it has a broadcast without an operation" IRON.shared(() -> text(mixed), design; strict = true)
    IRON.empty_plans!()
end
