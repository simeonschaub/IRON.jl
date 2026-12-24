# Where the first call of a fused function goes in a new process, NPU hidden
# and designs built (run it once before, to build them):
#   first.jl time [packages...]      the pass and the first launches of `dense`, then of `three`
#   first.jl profile [packages...]   a flat profile of the first launches of `dense`
# With `--trace-compile=FILE --trace-compile-timing`, FILE lists what was compiled.
# The packages are loaded after IRON, as a session does (`NNlib`, `REPL`).
using IRON, BFloat16s, Profile, Printf
using IRON: NPUArray
const MODE = get(ARGS, 1, "time")
for name in Symbol.(ARGS[2:end])
    Core.eval(Main, :(using $name))
end
@eval IRON run_launch(launch::TileLaunch, arrays::Vector{NPUArray}, floats::Vector{Float32} = Float32[]; whole_stores::Bool = false) = nothing
@eval IRON _npu_empty(::Type{T}, dims::Dims{N}) where {T, N} = NPUArray{T, N}(nothing, zeros(T, dims))
npu(T, dims...) = NPUArray{T, length(dims)}(nothing, zeros(T, dims))
bent(x) = max(x, zero(x))
@fuse dense(W, x, b) = BFloat16.(bent.(W * x .+ b))
@fuse function three(x, W1, b1, W2, b2, W3, b3)
    h1 = BFloat16.(bent.(W1 * x .+ b1))
    h2 = BFloat16.(bent.(W2 * h1 .+ b2))
    return W3 * h2 .+ b3
end
on_pass(f) = Base.ScopedValues.with(f, IRON.ON_TILES => true, IRON.FUSE_PASS => true)
x, W1, b1 = npu(BFloat16, 784, 64), npu(BFloat16, 512, 784), npu(BFloat16, 512)
W2, b2, W3, b3 = npu(BFloat16, 512, 512), npu(BFloat16, 512), npu(BFloat16, 10, 512), npu(BFloat16, 10)
run_dense() = on_pass(() -> dense(W1, x, b1))
run_three() = on_pass(() -> three(x, W1, b1, W2, b2, W3, b3))
# The pass alone, then the call, which makes the launches.
function parts(name, f, g, args)
    Base.cumulative_compile_timing(true)
    c0 = Base.cumulative_compile_time_ns()
    pass = @elapsed on_pass(() -> IRON.fused_code(g, args...))
    c1 = Base.cumulative_compile_time_ns()
    first = @elapsed f()
    c2 = Base.cumulative_compile_time_ns()
    second = @elapsed f()
    Base.cumulative_compile_timing(false)
    return @printf(
        "%-6s the pass %.2f s (%.2f s of it compiling, %.2f s again), the first launches %.2f s (%.2f s, %.2f s), a second call %.6f s\n",
        name, pass, (c1[1] - c0[1]) / 1.0e9, (c1[2] - c0[2]) / 1.0e9, first, (c2[1] - c1[1]) / 1.0e9, (c2[2] - c1[2]) / 1.0e9, second
    )
end
if MODE == "profile"
    on_pass(() -> IRON.fused_code(dense, W1, x, b1))
    Profile.init(; n = 10^7, delay = 0.002)
    @profile run_dense()
    Profile.print(IOContext(stdout, :displaysize => (300, 230)); C = haskey(ENV, "C_FRAMES"), format = :flat, sortedby = :count, mincount = parse(Int, get(ENV, "MINCOUNT", "100")), noisefloor = 0)
else
    println("loaded after IRON: ", isempty(ARGS[2:end]) ? "nothing" : join(ARGS[2:end], ", "))
    parts("dense", run_dense, dense, (W1, x, b1))
    parts("three", run_three, three, (x, W1, b1, W2, b2, W3, b3))
end
