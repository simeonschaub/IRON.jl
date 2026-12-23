# Values, launches and times of the prototype of the compiled `@fuse` against the queue.
#   bench.jl host     build the designs, with the NPU hidden (nothing runs)
#   bench.jl check    values and launches, on the NPU
#   bench.jl time     times per call, on the NPU
#   bench.jl first <queue|path>   the first call of `mlp` in a fresh process
include(joinpath(@__DIR__, "cases.jl"))
using Statistics, Printf
const MODE = get(ARGS, 1, "host")

# Every launch that is run: for the checks. `SKIP` leaves the NPU out, so that
# what is timed is the host's work before a launch.
const SEEN = Ref{Any}(nothing)
const SKIP = Ref(MODE == "host")
@eval IRON function run_launch(launch::TileLaunch, arrays::Vector{NPUArray}, floats::Vector{Float32} = Float32[]; whole_stores::Bool = false)
    Main.SEEN[] === nothing || push!(Main.SEEN[], (launch, copy(arrays), copy(floats)))
    Main.SKIP[] && return nothing
    return @lock launch.lock submit_launch!(launch, arrays, floats; whole_stores)
end
if MODE == "host"
    # Arrays without a device.
    @eval IRON _npu_empty(::Type{T}, dims::Dims{N}) where {T, N} = NPUArray{T, N}(nothing, zeros(T, dims))
    npu(a) = NPUArray{eltype(a), ndims(a)}(nothing, a)
else
    npu(a) = NPUArray(a)
end

const N = 64
x784, x128 = bf(784, N), bf(128, N + 1)[:, 1:N]
W1, b1 = bf(256, 784) ./ 16, bf(256)
W2, b2 = bf(128, 256) ./ 8, bf(128)
W3, b3 = bf(10, 128), bf(10)
Ws, bs = [bf(128, 128 + l)[:, 1:128] ./ 4 for l in 1:3], [bf(128 + l)[1:128] for l in 1:3]
A, B = bf(128, N), bf(128, N + 2)[:, 1:N]
X, K, kb = bf(28, 28, 1, 8), bf(5, 5, 1, 6) ./ 4, bf(1, 1, 6)

f32(a) = Float32.(a)
ref_dense(W, x, b) = BFloat16.(relu.(f32(W) * f32(x) .+ f32(b)))
function ref_deep(x, Ws, bs, s)
    h = x
    for l in eachindex(Ws)
        h = BFloat16.(relu.(f32(Ws[l]) * f32(h) .+ f32(bs[l])) .* s)
    end
    return h
end

n(a) = npu(a)
cases = [
    ("dense", () -> dense(n1.W1, n1.x, n1.b1), () -> ref_dense(W1, x784, b1)),
    (
        "mlp", () -> mlp(n1.x, n1.W1, n1.b1, n1.W2, n1.b2, n1.W3, n1.b3),
        () -> softmax(f32(W3) * f32(ref_dense(W2, ref_dense(W1, x784, b1), b2)) .+ f32(b3); dims = 1),
    ),
    ("deep", () -> deep(n1.x128, n1.Ws, n1.bs, 0.75f0), () -> ref_deep(x128, Ws, bs, 0.75f0)),
    ("custom", () -> custom(n1.A, n1.B), () -> BFloat16.(half_relu.(f32(A) .+ f32(B)))),
    ("custom_scaled", () -> custom_scaled(n1.A, n1.B, 0.25f0), () -> BFloat16.(relu.(f32(A) .+ f32(B)) .* 0.25f0)),
    ("custom_biased", () -> custom_biased(n1.A, n1.B, n1.bs[1], 0.25f0), () -> BFloat16.(relu.(f32(A) .+ f32(B) .+ f32(bs[1])) .* 0.25f0)),
    (
        "custom_then_dense", () -> custom_then_dense(n1.A, n1.B, n1.Ws[1], n1.bs[1]),
        () -> ref_dense(Ws[1], BFloat16.(relu.(f32(A) .+ f32(B))), bs[1]),
    ),
    ("without_function", () -> without_function(n1.A, n1.B, n1.bs[1], 0.25f0), () -> BFloat16.(relu.(f32(A) .+ f32(B) .+ f32(bs[1])) .* 0.25f0)),
    ("without_function_alone", () -> without_function_alone(n1.A, n1.B), () -> f32(A) .+ f32(B)),
    ("plain", () -> plain(n1.A, n1.B, n1.bs[1], 0.25f0), () -> BFloat16.(relu.(f32(A) .+ f32(B) .+ f32(bs[1])) .* 0.25f0)),
    ("plain_same_type", () -> plain_same_type(n1.A, n1.B), () -> max.(A, B)),
    ("plain_after_dense", () -> plain_after_dense(n1.Ws[1], n1.x128, n1.bs[1], n1.A), () -> max.(ref_dense(Ws[1], x128, bs[1]), A)),
    (
        "convolved", () -> convolved(n1.X, n1.K, n1.kb),
        () -> BFloat16.(NNlib.maxpool(relu.(NNlib.conv(f32(X), f32(K)) .+ f32(kb)), (2, 2))),
    ),
    (
        "read_between", () -> read_between(n1.x, n1.W1, n1.b1, n1.W2, n1.b2), () -> begin
            h = ref_dense(W1, x784, b1)
            BFloat16.((f32(W2) * f32(h) .+ f32(b2)) .* inv(Float32(maximum(f32(h)))))
        end,
    ),
]
append!(
    cases, [
        ("dense!", () -> dense!(n1.h1, n1.W1, n1.x, n1.b1), cases[1][3]),
        ("mlp!", () -> mlp!(n1.p, n1.h1, n1.h2, n1.x, n1.W1, n1.b1, n1.W2, n1.b2, n1.W3, n1.b3), cases[2][3]),
        ("deep!", () -> deep!(n1.hs, n1.x128, n1.Ws, n1.bs, 0.75f0), cases[3][3]),
        ("custom!", () -> custom!(n1.y, n1.A, n1.B), cases[4][3]),
        ("custom_then_dense!", () -> custom_then_dense!(n1.y, n1.y2, n1.A, n1.B, n1.Ws[1], n1.bs[1]), cases[7][3]),
    ]
)
const n1 = (;
    h1 = n(zeros(BFloat16, 256, N)), h2 = n(zeros(BFloat16, 128, N)), p = n(zeros(Float32, 10, N)),
    hs = [n(zeros(BFloat16, 128, N)) for _ in 1:3], y = n(zeros(BFloat16, 128, N)), y2 = n(zeros(BFloat16, 128, N)), x = n(x784), W1 = n(W1), b1 = n(b1), W2 = n(W2), b2 = n(b2), W3 = n(W3), b3 = n(b3),
    x128 = n(x128), Ws = map(n, Ws), bs = map(n, bs), A = n(A), B = n(B), X = n(X), K = n(K), kb = n(kb),
)
products = ("dense", "mlp", "deep", "read_between", "dense!", "mlp!", "deep!", "convolved")

function launches_of(run, f)
    SEEN[] = Any[]
    run(f)
    IRON.synchronize()
    seen = SEEN[]
    SEEN[] = nothing
    return seen
end

# Whether two runs passed the same launches the same arrays: the same object
# where it is an argument, and one of the same type and size where it is a
# result, which every call allocates.
function same_launches(a, b)
    length(a) == length(b) || return false
    for ((la, xa, fa), (lb, xb, fb)) in zip(a, b)
        (la === lb && fa == fb && length(xa) == length(xb)) || return false
        for (p, q) in zip(xa, xb)
            (p === q || (typeof(p) === typeof(q) && size(p) == size(q))) || return false
        end
        [findfirst(y -> y === x, xa) for x in xa] == [findfirst(y -> y === x, xb) for x in xb] || return false
    end
    return true
end

function times(run, f; calls = 2000)
    run(f)
    IRON.synchronize()
    ts = Float64[]
    for _ in 1:calls
        t = time_ns()
        run(f)
        SKIP[] || IRON.synchronize()
        push!(ts, (time_ns() - t) / 1.0e3)
    end
    bytes = @allocated run(f)
    IRON.synchronize()
    return minimum(ts), median(ts), bytes
end

if MODE == "host"
    for (name, f, _) in cases
        t = @elapsed on_path(f)
        again = @elapsed on_path(f)
        name in products && on_queue(f)
        @printf("%-22s made in %.1f s, again %.2e s, lists without launches so far: %d\n", name, t, again, IRON.FALLBACKS[])
    end
elseif MODE == "check"
    for (name, f, ref) in cases
        want = Float32.(ref())
        got_path = Float32.(Array(on_path(f)))
        got_again = Float32.(Array(on_path(f)))
        err(a) = maximum(abs.(a .- want)) / max(maximum(abs.(want)), 1.0f-6)
        line = @sprintf("%-22s error of the path %.2e, again %.2e", name, err(got_path), err(got_again))
        if name in products
            got_queue = Float32.(Array(on_queue(f)))
            line *= @sprintf(
                ", of the queue %.2e; same values: %s; same launches: %s", err(got_queue),
                got_path == got_queue && got_again == got_queue, same_launches(launches_of(on_queue, f), launches_of(on_path, f))
            )
        end
        println(line, "; launches on the path: ", length(launches_of(on_path, f)))
    end
elseif MODE == "time"
    for skip in (false, true), (name, f, _) in cases
        SKIP[] = skip
        name == "read_between" && skip && continue
        q = name in products ? times(on_queue, f) : (NaN, NaN, 0)
        p = times(on_path, f)
        @printf(
            "%-22s %s  queue %7.2f / %7.2f us %6d B   path %7.2f / %7.2f us %6d B\n", name,
            skip ? "host only " : "whole call", q..., p...
        )
    end
elseif MODE == "first"
    run = ARGS[2] == "queue" ? on_queue : on_path
    f = cases[2][2]
    t1 = @elapsed (run(f); IRON.synchronize())
    t2 = @elapsed (run(f); IRON.synchronize())
    @printf("first call of mlp, %s: %.2f s, second %.6f s\n", ARGS[2], t1, t2)
end
