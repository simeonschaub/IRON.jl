# What a method defined between two calls costs a fused function, and that a
# method it uses is followed.
#   world.jl host     builds the designs, NPU hidden (first, outside the NPU lock)
#   world.jl          on the NPU
using IRON, NNlib, BFloat16s, Random, LinearAlgebra, Printf
using IRON: NPUArray, nt

bf(dims...) = BFloat16.(rand(MersenneTwister(sum(dims)), Float32, dims...) .- 0.5f0)
f32(a) = Float32.(a)
bent(x) = max(x, zero(x))
helper(W, x, b) = bent.(W * x .+ b)
@fuse two(x, W1, b1, W2, b2) = BFloat16.(helper(W2, BFloat16.(helper(W1, x, b1)), b2))
@fuse convolved(x, w, b) = BFloat16.(NNlib.maxpool(NNlib.relu.(NNlib.conv(x, w) .+ b), (2, 2)))

# An operation defined here, whose tiles are chosen again below.
struct Added{A <: NPUArray{BFloat16, 2}, B <: NPUArray{BFloat16, 2}} <: IRON.Operation{Float32, 2}
    a::A
    b::B
end
Base.size(op::Added) = size(op.a)
function added!(y, a, b, f::F, tiles) where {F}
    M, tn = tiles
    j = nt.bid(1)
    sums = Float32.(nt.load(a, (1, j), (M, tn))) .+ Float32.(nt.load(b, (1, j), (M, tn)))
    nt.store(y, (1, j), f(sums, (1, j)))
    return nothing
end
IRON.kernel(::Added) = added!
const TILES_ASKED = Int[]
nt.default_tiles(::typeof(added!), y, a, b, f) = (push!(TILES_ASKED, 16); (size(a, 1), 16))
nt.default_grid(::typeof(added!), y, a, b, f, tiles) = (cld(size(a, 2), tiles[][2]),)
@fuse custom(a, b, bias) = BFloat16.(bent.(Added(a, b) .+ bias))

on_pass(f) = Base.ScopedValues.with(f, IRON.ON_TILES => true, IRON.FUSE_PASS => true)
x, W1, b1, W2, b2 = bf(128, 64), bf(128, 128) ./ 8, bf(128), bf(64, 128) ./ 8, bf(64)
X4, K4, kb = bf(28, 28, 1, 8), bf(5, 5, 1, 6) ./ 4, bf(1, 1, 6)
const HOST = get(ARGS, 1, "") == "host"
if HOST
    @eval IRON run_launch(launch::TileLaunch, arrays::Vector{NPUArray}, floats::Vector{Float32} = Float32[]; whole_stores::Bool = false) = nothing
    @eval IRON _npu_empty(::Type{T}, dims::Dims{N}) where {T, N} = NPUArray{T, N}(nothing, zeros(T, dims))
    npu(a) = NPUArray{eltype(a), ndims(a)}(nothing, a)
else
    npu(a) = NPUArray(a)
end
n = map(npu, (; x, W1, b1, W2, b2, X4, K4, kb))
run_two() = on_pass(() -> Array(two(n.x, n.W1, n.b1, n.W2, n.b2)))
run_conv() = on_pass(() -> Array(convolved(n.X4, n.K4, n.kb)))
reference(g) = BFloat16.(g.(f32(W2) * f32(BFloat16.(g.(f32(W1) * f32(x) .+ f32(b1)))) .+ f32(b2)))
err(a, b) = maximum(abs.(f32(a) .- f32(b)))
compiles() = IRON.COMPILED_FUSED[]

for (name, run) in (("two", run_two), ("convolved", run_conv))
    run()
    t0 = minimum(@elapsed(run()) for _ in 1:20)
    before = compiles()
    @eval unrelated(::Val{$(QuoteNode(Symbol(name)))}) = 1
    t1 = @elapsed run()
    t2 = @elapsed run()
    @printf(
        "%-9s a call %.0f us; the first call after an unrelated method %.2f ms, the next %.0f us; compiled again: %d\n",
        name, 1.0e6 * t0, 1.0e3 * t1, 1.0e6 * t2, compiles() - before,
    )
end

println("two: error ", err(run_two(), reference(v -> max(v, 0.0f0))))
# The function of the elements is defined again: the stages are what they
# were, and their kernels are made again.
before = compiles()
@eval bent(x) = max(x, zero(x)) + one(x)
t = @elapsed y = run_two()
@printf("after `bent` was defined again: %.2f s, error %.2e against the new function, compiled again: %d\n", t, err(y, reference(v -> max(v, 0.0f0) + 1.0f0)), compiles() - before)
# The helper is defined again: the typed code is another.
before = compiles()
@eval helper(W, x, b) = bent.(W * x .+ b) .* 0.5f0
t = @elapsed y = run_two()
g2 = v -> (max(v, 0.0f0) + 1.0f0) * 0.5f0
@printf("after `helper` was defined again: %.2f s, error %.2e against the new function, compiled again: %d\n", t, err(y, reference(g2)), compiles() - before)

# The tiles of an operation's kernel are chosen by another method: the launch
# is made again with them. `bent` is the function that was defined again above.
A, B, bias = bf(64, 64), bf(64, 63), bf(64)
B = hcat(B, bf(64, 1))
na, nb, nbias = npu(A), npu(B), npu(bias)
run_custom() = on_pass(() -> Array(custom(na, nb, nbias)))
want = BFloat16.(max.(f32(A) .+ f32(B) .+ f32(bias), 0.0f0) .+ 1.0f0)
println("custom: error ", err(run_custom(), want), ", tiles asked for: ", unique(TILES_ASKED))
empty!(TILES_ASKED)
before = compiles()
@eval nt.default_tiles(::typeof(added!), y, a, b, f) = (push!(TILES_ASKED, 8); (size(a, 1), 8))
t = @elapsed y = run_custom()
@printf("after `default_tiles` was defined again: %.2f s, error %.2e, tiles asked for: %s, compiled again: %d\n", t, err(y, want), unique(TILES_ASKED), compiles() - before)
# The operation takes no numbers at run time from now on: its stages are other stages.
before = compiles()
@eval IRON.runtime_numbers(::Added) = BFloat16
t = @elapsed y = run_custom()
@printf("after `runtime_numbers` was defined again: %.2f s, error %.2e, compiled again: %d\n", t, err(y, want), compiles() - before)
