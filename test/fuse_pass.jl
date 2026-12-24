# Tests for `@fuse` as a pass over typed code (`src/fuse/program.jl`). None of
# them needs the toolchain or an NPU: the stages are written to a list and not run.

using IRON: Recorder, Kept, compile_fused

pass_array(T, dims...) = NPUArray{T, length(dims)}(nothing, zeros(T, dims...))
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
pass_typed(W, x, T) = T.(W * x)
pass_chain(W, x, V) = BFloat16.(V * BFloat16.(pass_relu.(W * x)))
function pass_given_on(W, x, V)
    h = BFloat16.(pass_relu.(W * x))
    mul!(h, V, BFloat16.(h .+ h))
    return h
end
pass_reads(W, x) = Array(W * x)
const PASS_CALLS = Ref(0)
pass_counts(W, x) = (PASS_CALLS[] += 1; BFloat16.(W * x))

# A call from compiled code, with the type of the closure known.
@noinline call_compiled_code(call::C, f::F, r::Recorder, args::Tuple) where {C, F} = call(f, r, 0, args)

@testset "@fuse as a pass over typed code" begin
    y, W, x, b = pass_array(BFloat16, 8, 4), pass_array(BFloat16, 8, 16), pass_array(BFloat16, 16, 4), pass_array(BFloat16, 8)
    code = compile_fused(pass_dense!, typeof((y, W, x, b)))
    # The product, the helper's broadcast and the caller's are one stage.
    @test length(code.stages) == 1
    @test occursin("of = %7 * %8, f = p -> BFloat16(pass_relu(p + %9)), into = true", only(code.stages))
    @test occursin("fuse_value", code.before) && !occursin("fuse_value", code.marked)
    # Every computed array is a stage at first: the product, the helper's
    # broadcast and the store. Joined, they are one, which is lowered to a call.
    @test count("npu.fused", code.marked) == 3 && count("npu.fused", code.after) == 1
    @test occursin("split_value!", code.lowered) && !occursin("npu.fused", code.lowered)

    # Compiled code that calls the closure passes it its arguments rightly. All
    # of them are boxed, which goes wrong on Julia 1.13 without the argument
    # that `fused_entry` adds (JuliaLang/julia#65933).
    r = Recorder()
    r.kept = Kept(code.slots)
    for _ in 1:3
        IRON.reset!(r)
        @test call_compiled_code(code.call, pass_dense!, r, (y, W, x, b)) === y
        @test length(r.arrays) == 4 && all(map(===, r.arrays, (W, x, b, y)))
        @test length(r.kinds) == 1
    end

    # A loop: a stage every time around, with the arrays between the layers,
    # and the last store reads the first argument again.
    Ws, bs = [pass_array(BFloat16, 16, 16) for _ in 1:3], [pass_array(BFloat16, 16) for _ in 1:3]
    y2 = pass_array(BFloat16, 16, 4)
    looped = compile_fused(pass_layers!, typeof((y2, x, Ws, bs)))
    @test length(looped.stages) == 2

    # A type that is an argument is known to the pass.
    typed = compile_fused(pass_typed, Tuple{typeof(W), typeof(x), Type{BFloat16}})
    @test occursin("f = p -> BFloat16(p), into = false, kept = false", only(typed.stages))
    @test IRON.types_of((W, BFloat16)) == Tuple{typeof(W), Type{BFloat16}}

    # An array that only stages use is kept, the one that is returned is not;
    # one that a store gives on to the caller is not either.
    chain = compile_fused(pass_chain, typeof((W, x, pass_array(BFloat16, 8, 8))))
    @test occursin("kept = true", chain.stages[1]) && occursin("kept = false", chain.stages[2]) && chain.slots == 3
    given_on = compile_fused(pass_given_on, typeof((W, x, pass_array(BFloat16, 8, 8))))
    @test occursin("kept = false", given_on.stages[1]) && occursin("into = true", given_on.stages[end])

    # What a fused function may not do is an error that names the line.
    @test_throws "reads the contents of an array" compile_fused(pass_reads, typeof((W, x)))
    @test_throws "fuse_pass.jl:" compile_fused(pass_reads, typeof((W, x)))
    @test_throws "neither a stage nor arithmetic" compile_fused(pass_counts, typeof((W, x)))
    @test_throws "needs concrete types" compile_fused(pass_layers!, typeof((y2, x, Any[Ws...], bs)))
end
