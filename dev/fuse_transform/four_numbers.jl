# The launch that did not complete on the NPU ("the device reports TIMEOUT"):
# a network of 784-300-100-10 at 1000 columns whose last stage, the softmax of
# scaled logits, takes its factor as four run-time numbers.
#
# Before the argument of a function of whole columns was written to the list
# of stages once, the pass wrote it at each of the four places where `softmax`
# uses it, and the planner of products took the factor four times. The variant
# `pass` puts that back; `chain` is four different factors on the queue, and
# `one` a single factor, which runs.
#
#   four_numbers.jl build VARIANT   NPU hidden: builds the designs, and prints the launches
#   four_numbers.jl npu VARIANT     runs it twice on the NPU and compares with the host
#
# with VARIANT one of `pass`, `chain`, `one`. Run `npu` under the lock, with a
# timeout of a minute: a launch that hangs ends with the device's timeout.
using IRON, LinearAlgebra
using BFloat16s: BFloat16
using NNlib: relu, softmax
const MODE, VARIANT = ARGS[1], ARGS[2]
if MODE == "build"
    isdir("/dev/accel") && !isempty(readdir("/dev/accel")) && error("hide the device from this process: it would be opened")
    @eval IRON begin
        _npu_empty(::Type{T}, dims::Dims{N}) where {T, N} = NPUArray{T, N}(nothing, zeros(T, dims))
        function run_launch(launch::TileLaunch, arrays::Vector{NPUArray}, floats::Vector{Float32} = Float32[]; whole_stores::Bool = false)
            println("launch: ", length(launch.sequence.insts), " words of sequence, header ", size(launch.header), ", numbers at ", launch.floats, " = ", floats)
            for (i, a) in enumerate(arrays)
                padded = launch.padded[i] === nothing ? "" : ", padded to $(size(launch.padded[i]))"
                println("  ", i, ": ", eltype(a), " ", size(a), padded, launch.stores[i] ? ", stored" : "", launch.loads[i] ? ", loaded" : "")
            end
            return nothing
        end
    end
end
# The argument of a function of whole columns written out wherever it occurs,
# as it was before.
VARIANT == "pass" && @eval IRON begin
    @inline record_tree!(r::Recorder, x::Unevaluated, compiled::Bool, ::Type{R}) where {R} = record_tree!(r, x.broadcast, true, R)
    rebuilt(::Type{U}, c::Cursor, compiled::Bool, @nospecialize(R)) where {B, U <: Unevaluated{<:Any, <:Any, B}} = U(rebuilt(B, c, true, R))
end

@fuse function scaled!(h1, h2, p, x, W1, b1, W2, b2, W3, b3, s)
    h1 .= BFloat16.(relu.(W1 * x .+ b1))
    h2 .= BFloat16.(relu.(W2 * h1 .+ b2))
    p .= softmax((W3 * h2 .+ b3) .* s; dims = 1)
    return p
end
@fuse function chained!(h1, h2, p, x, W1, b1, W2, b2, W3, b3, s1, s2, s3, s4)
    h1 .= BFloat16.(relu.(W1 * x .+ b1))
    h2 .= BFloat16.(relu.(W2 * h1 .+ b2))
    p .= softmax((W3 * h2 .+ b3) .* s1 .* s2 .* s3 .* s4; dims = 1)
    return p
end

sizes, batch = (784, 300, 100, 10), 1000
weight(outputs, inputs) = BFloat16.(randn(Float32, outputs, inputs) .* sqrt(2.0f0 / inputs))
bias(outputs) = BFloat16.(0.1f0 .* randn(Float32, outputs, 1))
host = (weight(300, 784), bias(300), weight(100, 300), bias(100), weight(10, 100), bias(10))
x = BFloat16.(randn(Float32, sizes[1], batch))
arrays = map(NPUArray, host)
npu_x = NPUArray(x)
h1, h2 = NPUArray{BFloat16}(undef, 300, batch), NPUArray{BFloat16}(undef, 100, batch)
p = NPUArray{Float32}(undef, 10, batch)
factors = VARIANT == "chain" ? (0.5f0, 2.0f0, 0.25f0, 2.0f0) : (0.5f0,)
run() = VARIANT == "chain" ? chained!(h1, h2, p, npu_x, arrays..., factors...) : scaled!(h1, h2, p, npu_x, arrays..., factors...)
switches = VARIANT == "pass" ? (IRON.ON_TILES => true, IRON.FUSE_PASS => true) : (IRON.ON_TILES => true,)
for call in 1:2
    Base.ScopedValues.with(() -> (Base.invokelatest(run); IRON.synchronize()), switches...)
    println("call ", call, " of `", VARIANT, "` returned")
    flush(stdout)
end
if MODE == "npu"
    W1, b1, W2, b2, W3, b3 = map(a -> Float32.(a), host)
    a1 = BFloat16.(relu.(W1 * Float32.(x) .+ b1))
    a2 = BFloat16.(relu.(W2 * Float32.(a1) .+ b2))
    expected = softmax((W3 * Float32.(a2) .+ b3) .* prod(factors); dims = 1)
    println("largest difference from the host: ", maximum(abs, Array(p) .- expected))
end
