# `@fuse` as a pass over typed code (`src/fuse/program.jl`): the examples.
#   pass.jl host            the IR before and after the pass and the stages; builds the launches, NPU hidden
#   pass.jl check           values against a reference on the host and against the queue, on the NPU
#   pass.jl time            times per call against the queue, on the NPU
#   pass.jl first <queue|pass>   the first call of `three` in a fresh process
#   pass.jl wide            where `three` with 128 columns differs from the host; `widehost` builds its launches
#   pass.jl errors          what the pass refuses, NPU hidden
#   pass.jl profile [flat]  where the first call of `three` spends its time, NPU hidden (designs built before)
using IRON, NNlib, BFloat16s, Microfloats, Random, LinearAlgebra, Statistics, Printf, Profile
using IRON: nt, NPUArray
using NNlib: relu, softmax
const MODE = get(ARGS, 1, "host")

# --- the examples --------------------------------------------------------------------------

# A dense layer.
@fuse dense(W, x, b) = BFloat16.(relu.(W * x .+ b))
@fuse unrounded(W, x, b) = relu.(W * x .+ b)

# A helper without `@fuse`, whose result the caller computes further.
layer(W, x, b) = relu.(W * x .+ b)
@fuse residual(W, x, b) = BFloat16.(layer(W, x, b) .+ x)
@fuse scaled(W, x, b, s) = BFloat16.(layer(W, x, b) .* s)

# Three layers: the arrays between them never leave the function.
@fuse function three(x, W1, b1, W2, b2, W3, b3)
    h1 = BFloat16.(relu.(W1 * x .+ b1))
    h2 = BFloat16.(relu.(W2 * h1 .+ b2))
    return BFloat16.(relu.(W3 * h2 .+ b3))
end

# A loop over layers, with a number that the cores take when the launch runs.
@fuse function deep(x, Ws, bs, s)
    h = x
    for l in eachindex(Ws)
        h = BFloat16.(relu.(Ws[l] * h .+ bs[l]) .* s)
    end
    return h
end

# An operation that is neither a product nor a convolution, defined here.
struct Added{A <: NPUArray{BFloat16, 2}, B <: NPUArray{BFloat16, 2}} <: IRON.Operation{Float32, 2}
    a::A
    b::B
end
Base.size(op::Added) = size(op.a)
added(a::NPUArray, b::NPUArray) = copy(Added(a, b))
added(a::AbstractArray, b::AbstractArray) = Float32.(a) .+ Float32.(b)
function added!(y, a, b, f::F, tiles) where {F}
    M, tn = tiles
    j = nt.bid(1)
    sums = Float32.(nt.load(a, (1, j), (M, tn))) .+ Float32.(nt.load(b, (1, j), (M, tn)))
    nt.store(y, (1, j), f(sums, (1, j)))
    return nothing
end
IRON.kernel(::Added) = added!
nt.default_tiles(::typeof(added!), y, a, b, f) = (size(a, 1), 16)
nt.default_grid(::typeof(added!), y, a, b, f, tiles) = (cld(size(a, 2), 16),)
@fuse custom(a, b, bias, s) = BFloat16.(relu.(added(a, b) .+ bias) .* s .+ a)

# What else the cores of a product or a convolution compute with it.
@fuse convolved(x, w, b) = BFloat16.(NNlib.maxpool(relu.(NNlib.conv(x, w) .+ b), (2, 2)))
@fuse classify(W, x, b) = softmax(W * x .+ b; dims = 1)
@fuse normed(W, x, b) = BFloat16.(layernorm(W * x .+ b))
@fuse function shares(W, x, b)
    h = relu.(W * x .+ b)
    return h ./ sum(h; dims = 1)
end
# `Int8` matrices, with the sums scaled back by a shift.
@fuse quantized(W, x, b, shift) = shift_round_saturate.(Int8, relu.(W * x .+ b), shift)
# A fused function that calls fused functions.
@fuse nested(x, W1, b1, W2, b2) = dense(W2, dense(W1, x, b1), b2)

# `lenet!` of `examples/mnist.jl`: stores into arrays, and a `reshape` of one.
function lenet_body!(a, x, p, T)
    a.h1 .= T.(NNlib.maxpool(relu.(NNlib.conv(x, p.w1) .+ p.b1), (2, 2)))
    a.h2 .= T.(NNlib.maxpool(relu.(NNlib.conv(a.h1, p.w2) .+ p.b2), (2, 2)))
    a.h3 .= T.(relu.(p.W3 * reshape(a.h2, 256, :) .+ p.b3))
    a.h4 .= T.(relu.(p.W4 * a.h3 .+ p.b4))
    a.p .= softmax(p.W5 * a.h4 .+ p.b5; dims = 1)
    return a.p
end
@fuse lenet!(a, x, p, T) = lenet_body!(a, x, p, T)
# `attend!` of `examples/transformer.jl`: sums of two products, and arrays
# that a launch stores and reads again through a `reshape`.
quick_gelu(x) = x * inv(1 + exp(-1.702f0 * x))
function attend_body!(a, x, cache, mask, w, unit, T)
    queries = reshape(a.q, 128, :)
    a.p .= T.(softmax(cache.keys * queries .+ unit * mask; dims = 1))
    return mix_body!(a, x, cache, w, unit, T)
end
# What follows the attention weights `a.p`.
function mix_body!(a, x, cache, w, unit, T)
    a.x .= T.(unit * x .+ cache.values * reshape(a.p, :, size(x, 2)) .+ w.bo)
    a.z .= T.(layernorm(unit * a.x))
    a.h .= T.(quick_gelu.(w.W1 * a.z .+ w.c1))
    a.out .= T.(unit * a.x .+ w.W2 * a.h .+ w.c2)
    return a.out
end
# Written out, since the queue takes the products from the syntax of the
# function that `@fuse` is applied to.
@fuse function attend!(a, x, cache, mask, w, unit, T)
    queries = reshape(a.q, 128, :)
    a.p .= T.(softmax(cache.keys * queries .+ unit * mask; dims = 1))
    a.x .= T.(unit * x .+ cache.values * reshape(a.p, :, size(x, 2)) .+ w.bo)
    a.z .= T.(layernorm(unit * a.x))
    a.h .= T.(quick_gelu.(w.W1 * a.z .+ w.c1))
    a.out .= T.(unit * a.x .+ w.W2 * a.h .+ w.c2)
    return a.out
end
@fuse function mix!(a, x, cache, w, unit, T)
    a.x .= T.(unit * x .+ cache.values * reshape(a.p, :, size(x, 2)) .+ w.bo)
    a.z .= T.(layernorm(unit * a.x))
    a.h .= T.(quick_gelu.(w.W1 * a.z .+ w.c1))
    a.out .= T.(unit * a.x .+ w.W2 * a.h .+ w.c2)
    return a.out
end
rounded(x) = Float32(BFloat16(x))

on_pass(f) = Base.ScopedValues.with(f, IRON.ON_TILES => true, IRON.FUSE_PASS => true)
on_queue(f) = Base.ScopedValues.with(f, IRON.ON_TILES => true)
bf(dims...) = BFloat16.(rand(MersenneTwister(sum(dims)), Float32, dims...) .- 0.5f0)
f32(a) = Float32.(a)

# --- the harness ---------------------------------------------------------------------------

const SEEN = Ref{Any}(nothing)
const SKIP = Ref(MODE in ("host", "errors", "profile", "widehost"))
@eval IRON function run_launch(launch::TileLaunch, arrays::Vector{NPUArray}, floats::Vector{Float32} = Float32[]; whole_stores::Bool = false)
    Main.SEEN[] === nothing || push!(Main.SEEN[], (launch, copy(arrays), copy(floats)))
    Main.SKIP[] && return nothing
    return @lock launch.lock submit_launch!(launch, arrays, floats; whole_stores)
end
if SKIP[]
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
ref_dense(W, x, b) = BFloat16.(relu.(f32(W) * f32(x) .+ f32(b)))
function ref_deep(x, Ws, bs, s)
    h = x
    for l in eachindex(Ws)
        h = BFloat16.(relu.(f32(Ws[l]) * f32(h) .+ f32(bs[l])) .* s)
    end
    return h
end
X4, K4, kb = bf(28, 28, 1, 8), bf(5, 5, 1, 6) ./ 4, bf(1, 1, 6)
i8(dims...) = rand(MersenneTwister(sum(dims)), Int8(-8):Int8(8), dims...)
W8, x8, b8 = i8(64, 128), i8(128, N), Int32.(i8(64))
const n = (;
    X4 = npu(X4), K4 = npu(K4), kb = npu(kb), W8 = npu(W8), x8 = npu(x8), b8 = npu(b8),
    x = npu(x784), x128 = npu(x128), W1 = npu(W1), b1 = npu(b1), W2 = npu(W2), b2 = npu(b2), W3 = npu(W3), b3 = npu(b3),
    Ws = map(npu, Ws), bs = map(npu, bs), A = npu(A), B = npu(B),
)

# The arrays of `lenet!` and `attend!`, on the host and on the NPU.
empty_like(make, T, dims...) = make(zeros(T, dims...))
lenet_arrays(make, T) = (
    h1 = empty_like(make, T, 12, 12, 6, 8), h2 = empty_like(make, T, 4, 4, 16, 8), h3 = empty_like(make, T, 120, 8),
    h4 = empty_like(make, T, 84, 8), p = empty_like(make, Float32, 10, 8),
)
const lenet_host = (
    w1 = K4, b1 = kb, w2 = bf(5, 5, 6, 16) ./ 8, b2 = bf(1, 1, 16), W3 = bf(120, 256) ./ 8, b3 = bf(120),
    W4 = bf(84, 120) ./ 4, b4 = bf(84), W5 = bf(10, 84), b5 = bf(10),
)
const lenet_npu, lenet_a = map(npu, lenet_host), lenet_arrays(npu, BFloat16)
attend_arrays(make, T) = (
    z = empty_like(make, T, 128, 16), q = make(T.(bf(512, 16))), p = make(T.(bf(128, 64))),
    x = empty_like(make, T, 128, 16), h = empty_like(make, T, 512, 16), out = empty_like(make, T, 128, 16),
)
const attend_host = (;
    x = bf(128, 16), cache = (; keys = bf(128, 128) ./ 8, values = bf(128, 512) ./ 8), mask = bf(128, 64),
    w = (; bo = bf(128), W1 = bf(512, 128) ./ 8, c1 = bf(512), W2 = bf(128, 512) ./ 16, c2 = bf(128)),
    unit = BFloat16.(Matrix{Float32}(I, 128, 128)),
)
deep_map(f, x::NamedTuple) = map(v -> deep_map(f, v), x)
deep_map(f, x) = f(x)
const attend_npu, attend_a, mix_a = deep_map(npu, attend_host), attend_arrays(npu, BFloat16), attend_arrays(npu, BFloat16)

# name, the call, the reference on the host, and whether the queue runs the same function.
cases = [
    ("dense", () -> dense(n.W1, n.x, n.b1), () -> ref_dense(W1, x784, b1), true),
    (
        "residual", () -> residual(n.Ws[1], n.x128, n.bs[1]),
        () -> BFloat16.(relu.(f32(Ws[1]) * f32(x128) .+ f32(bs[1])) .+ f32(x128)), false,
    ),
    (
        "scaled", () -> scaled(n.Ws[1], n.x128, n.bs[1], 0.75f0),
        () -> BFloat16.(relu.(f32(Ws[1]) * f32(x128) .+ f32(bs[1])) .* 0.75f0), false,
    ),
    (
        "three", () -> three(n.x, n.W1, n.b1, n.W2, n.b2, n.W3, n.b3),
        () -> ref_dense(W3, ref_dense(W2, ref_dense(W1, x784, b1), b2), b3), true,
    ),
    ("deep", () -> deep(n.x128, n.Ws, n.bs, 0.75f0), () -> ref_deep(x128, Ws, bs, 0.75f0), true),
    (
        "custom", () -> custom(n.A, n.B, n.bs[1], 0.25f0),
        () -> BFloat16.(relu.(f32(A) .+ f32(B) .+ f32(bs[1])) .* 0.25f0 .+ f32(A)), false,
    ),
    (
        "convolved", () -> convolved(n.X4, n.K4, n.kb),
        () -> BFloat16.(NNlib.maxpool(relu.(NNlib.conv(f32(X4), f32(K4)) .+ f32(kb)), (2, 2))), true,
    ),
    ("classify", () -> classify(n.W3, n.x128, n.b3), () -> softmax(f32(W3) * f32(x128) .+ f32(b3); dims = 1), true),
    ("normed", () -> normed(n.Ws[1], n.x128, n.bs[1]), () -> BFloat16.(layernorm(f32(Ws[1]) * f32(x128) .+ f32(bs[1]))), true),
    (
        "shares", () -> shares(n.Ws[1], n.x128, n.bs[1]),
        () -> (h = relu.(f32(Ws[1]) * f32(x128) .+ f32(bs[1])); h ./ sum(h; dims = 1)), false,
    ),
    (
        "quantized", () -> quantized(n.W8, n.x8, n.b8, 4),
        () -> shift_round_saturate.(Int8, relu.(Int32.(W8) * Int32.(x8) .+ b8), 4), true,
    ),
    ("nested", () -> nested(n.x, n.W1, n.b1, n.W2, n.b2), () -> ref_dense(W2, ref_dense(W1, x784, b1), b2), true),
    (
        "lenet", () -> lenet!(lenet_a, n.X4, lenet_npu, BFloat16),
        () -> lenet_body!(lenet_arrays(identity, Float32), f32(X4), map(f32, lenet_host), rounded), false,
    ),
    (
        "attend", () -> attend!(attend_a, attend_npu.x, attend_npu.cache, attend_npu.mask, attend_npu.w, attend_npu.unit, BFloat16),
        () -> (
            h = deep_map(f32, attend_host);
            attend_body!(attend_arrays(identity, Float32), h.x, h.cache, h.mask, h.w, h.unit, rounded)
        ), true,
    ),
    (
        "mix", () -> mix!(mix_a, attend_npu.x, attend_npu.cache, attend_npu.w, attend_npu.unit, BFloat16),
        () -> (
            h = deep_map(f32, attend_host);
            mix_body!(attend_arrays(identity, Float32), h.x, h.cache, h.w, h.unit, rounded)
        ), true,
    ),
]
# Weights of 6 bits in MX blocks, on the NPU only.
if !SKIP[]
    const Wm = IRON.QuantizedMatrix{MX{Float6_E2M3FN}}(f32(Ws[1]))
    push!(cases, ("lowp", () -> dense(Wm, n.x128, n.bs[1]), () -> ref_dense(Array(Wm), x128, bs[1]), true))
end
# `pass.jl <mode> name,name` runs only those.
MODE in ("first", "profile", "wide", "widehost") || isempty(get(ARGS, 2, "")) || filter!(c -> c[1] in split(ARGS[2], ','), cases)
signatures = Dict(
    "dense" => (dense, (n.W1, n.x, n.b1)), "residual" => (residual, (n.Ws[1], n.x128, n.bs[1])),
    "scaled" => (scaled, (n.Ws[1], n.x128, n.bs[1], 0.75f0)), "three" => (three, (n.x, n.W1, n.b1, n.W2, n.b2, n.W3, n.b3)),
    "deep" => (deep, (n.x128, n.Ws, n.bs, 0.75f0)), "custom" => (custom, (n.A, n.B, n.bs[1], 0.25f0)),
    "convolved" => (convolved, (n.X4, n.K4, n.kb)), "classify" => (classify, (n.W3, n.x128, n.b3)),
    "normed" => (normed, (n.Ws[1], n.x128, n.bs[1])), "shares" => (shares, (n.Ws[1], n.x128, n.bs[1])),
    "quantized" => (quantized, (n.W8, n.x8, n.b8, 4)), "nested" => (nested, (n.x, n.W1, n.b1, n.W2, n.b2)),
    "lenet" => (lenet!, (lenet_a, n.X4, lenet_npu, BFloat16)),
    "attend" => (attend!, (attend_a, attend_npu.x, attend_npu.cache, attend_npu.mask, attend_npu.w, attend_npu.unit, BFloat16)),
    "mix" => (mix!, (mix_a, attend_npu.x, attend_npu.cache, attend_npu.w, attend_npu.unit, BFloat16)),
)

function launches_of(run, f)
    SEEN[] = Any[]
    run(f)
    IRON.synchronize()
    seen = SEEN[]
    SEEN[] = nothing
    return seen
end
function same_launches(a, b)
    length(a) == length(b) || return false
    for ((la, xa, fa), (lb, xb, fb)) in zip(a, b)
        (la === lb && fa == fb && length(xa) == length(xb)) || return false
        for (p, q) in zip(xa, xb)
            (p === q || (typeof(p) === typeof(q) && size(p) == size(q))) || return false
        end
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

# The text of an IR with the types of broadcasts and of the calls that are compiled left out.
function short(text::String)
    out = IOBuffer()
    for line in split(text, '\n')
        line = replace(line, r" \{target = .*?\}(?= ::|$)" => "", "IRON." => "", "Main." => "", "NNlib." => "")
        # A type `Broadcasted{...}` with everything in its braces.
        while (m = findfirst("Base.Broadcast.Broadcasted{", line)) !== nothing
            depth, stop = 0, last(m)
            for i in last(m):lastindex(line)
                isvalid(line, i) || continue
                line[i] == '{' && (depth += 1)
                line[i] == '}' && (depth -= 1)
                depth == 0 && (stop = i; break)
            end
            line = line[1:(first(m) - 1)] * "Broadcasted" * line[nextind(line, stop):end]
        end
        line = replace(line, "IRON.NPUArrayStyle{2}(), " => "", ", Base.Broadcast.nothing" => "", "NPUArray{BFloat16, 2}" => "Matrix16", "NPUArray{Float32, 2}" => "Matrix32", "NPUArray{BFloat16, 1}" => "Vector16")
        println(out, line)
    end
    return String(take!(out))
end

if MODE == "host"
    println("In the IR below, Matrix16 is NPUArray{BFloat16, 2}, Matrix32 is NPUArray{Float32, 2}, Vector16 is NPUArray{BFloat16, 1},")
    println("the type parameters of a `Broadcasted` are left out, and so is the target of an `invoke`.\n")
    for (name, f, _, queued) in cases
        g, args = signatures[name]
        t = @elapsed code = on_pass(() -> IRON.fused_code(g, args...))
        # The launches of the queue, which `check` compares with.
        queued && on_queue(f)
        println("=== ", name, " ===  (pass: ", round(t; digits = 2), " s)")
        println("--- typed code, before the pass")
        print(short(code.before))
        println("--- every computed array as a stage")
        print(short(code.marked))
        println("--- after the pass: stages joined, kept arrays marked")
        print(short(code.after))
        println("--- lowered to the stores of a call")
        print(short(code.lowered))
        println("--- stages")
        foreach(s -> println("  ", s), code.stages)
        t = @elapsed on_pass(f)
        again = @elapsed on_pass(f)
        seen = launches_of(on_pass, f)
        @printf("--- launches: %d (of %s arrays); made in %.1f s, again %.2e s; lists without launches so far: %d\n\n", length(seen), join((length(l[2]) for l in seen), ", "), t, again, IRON.FALLBACKS[])
    end
    # The launches of `three` with twice the columns, which `check` runs too.
    if any(c -> c[1] == "three", cases)
        wide_x = npu(bf(784, 2N))
        foreach(run -> run(() -> three(wide_x, n.W1, n.b1, n.W2, n.b2, n.W3, n.b3)), (on_queue, on_pass))
        println("three with $(2N) columns: launches made")
    end
elseif MODE == "check"
    for (name, f, ref, queued) in cases
        want = Float32.(ref())
        refused = try
            on_pass(f)
            nothing
        catch err
            err isa IRON.ProgramError || rethrow()
            first(split(sprint(showerror, err), ": its cores"))
        end
        if refused !== nothing
            @printf("%-9s refused by the pass (%s)\n", name, refused)
            continue
        end
        got = Float32.(Array(on_pass(f)))
        again = Float32.(Array(on_pass(f)))
        third = Float32.(Array(on_pass(f)))
        err(a) = maximum(abs.(a .- want)) / max(maximum(abs.(want)), 1.0f-6)
        line = @sprintf("%-9s error of the pass %.2e, again %.2e, a third time %.2e", name, err(got), err(again), err(third))
        if queued
            got_queue = Float32.(Array(on_queue(f)))
            line *= @sprintf(
                "; of the queue %.2e; same values: %s; same launches: %s", err(got_queue), got == got_queue && again == got_queue,
                same_launches(launches_of(on_queue, f), launches_of(on_pass, f))
            )
        end
        seen = launches_of(on_pass, f)
        println(line, "; launches: ", length(seen), " (of ", join((length(l[2]) for l in seen), ", "), " arrays)")
    end
    # Two tasks at once, and sizes that change, with arrays that are kept.
    wide = (; x = npu(bf(784, 2N)))
    want3 = Float32.(ref_dense(W3, ref_dense(W2, ref_dense(W1, x784, b1), b2), b3))
    want_wide = Float32.(ref_dense(W3, ref_dense(W2, ref_dense(W1, bf(784, 2N), b1), b2), b3))
    err2(a, w) = maximum(abs.(a .- w)) / maximum(abs.(w))
    for (name, run) in (("queue", on_queue), ("pass", on_pass))
        y = run(() -> three(wide.x, n.W1, n.b1, n.W2, n.b2, n.W3, n.b3))
        println("three with $(2N) columns, one task, ", name, ": error ", err2(Float32.(Array(y)), want_wide))
    end
    worst = Threads.Atomic{Float32}(0)
    @sync for task in 1:2
        Threads.@spawn on_pass() do
            for i in 1:200
                y = three(isodd(i + task) ? n.x : wide.x, n.W1, n.b1, n.W2, n.b2, n.W3, n.b3)
                i % 20 == 0 && Threads.atomic_max!(worst, err2(Float32.(Array(y)), size(y, 2) == N ? want3 : want_wide))
            end
        end
    end
    println("three, 2 tasks at once, 200 calls each, the columns changing between $N and $(2N): largest error ", worst[])
    results = on_pass(() -> [three(n.x, n.W1, n.b1, n.W2, n.b2, n.W3, n.b3) for _ in 1:50])
    println("three, 50 calls before any is read: largest error ", maximum(err2(Float32.(Array(y)), want3) for y in results))
elseif MODE == "time"
    for skip in (false, true), (name, f, _, queued) in cases
        SKIP[] = skip
        q = queued ? times(on_queue, f) : (NaN, NaN, 0)
        p = times(on_pass, f)
        @printf("%-9s %s  queue %7.2f / %7.2f us %6d B   pass %7.2f / %7.2f us %6d B\n", name, skip ? "host only " : "whole call", q..., p...)
    end
elseif MODE in ("wide", "widehost")
    # The first layer with 128 columns, with and without the rounding to
    # `BFloat16`, against the host in `Float32` and in `Float64`.
    xw = bf(784, 2N)
    nx = npu(xw)
    rounded_layer = on_queue(() -> dense(n.W1, nx, n.b1))
    plain_layer = on_queue(() -> unrounded(n.W1, nx, n.b1))
    all_layers = on_queue(() -> three(nx, n.W1, n.b1, n.W2, n.b2, n.W3, n.b3))
    if MODE == "wide"
        got16, got32 = Array(rounded_layer), Array(plain_layer)
        host32 = relu.(f32(W1) * f32(xw) .+ f32(b1))
        host64 = relu.(Float64.(W1) * Float64.(xw) .+ Float64.(b1))
        ulp(v) = Float32(nextfloat(BFloat16(v))) - Float32(BFloat16(v))
        differ = findall(got16 .!= BFloat16.(host32))
        @printf("first layer in Float32: largest difference from the host's Float32 %.2e, from Float64: NPU %.2e, host %.2e\n", maximum(abs.(got32 .- host32)), maximum(abs.(got32 .- host64)), maximum(abs.(host32 .- host64)))
        @printf("first layer rounded: %d of %d elements differ from the host's; all by one step of BFloat16: %s\n", length(differ), length(got16), all(i -> abs(Float32(got16[i]) - Float32(BFloat16(host32[i]))) <= ulp(host32[i]), differ))
        # How far the exact value of a differing element is from the middle
        # between two `BFloat16`, in units of the difference of the two sums.
        middles = [abs(host64[i] - (Float64(Float32(got16[i])) + Float64(Float32(BFloat16(host32[i])))) / 2) for i in differ]
        @printf("the exact values of those elements are within %.2e of the middle between two BFloat16 (a step there is %.2e)\n", maximum(middles; init = 0.0), isempty(differ) ? 0.0 : maximum(ulp(host32[i]) for i in differ))
        @printf("each NPU value is the rounding of the NPU's own Float32 sum: %s\n", got16 == BFloat16.(got32))
        # The three layers on the host from the NPU's first layer.
        rest = ref_dense(W3, ref_dense(W2, got16, b2), b3)
        final = Array(all_layers)
        @printf("three layers: %d of %d elements differ from the host's; from a host that starts with the NPU's first layer: %d\n", count(final .!= ref_dense(W3, ref_dense(W2, ref_dense(W1, xw, b1), b2), b3)), length(final), count(final .!= rest))
    end
elseif MODE == "profile"
    g, args = signatures["three"]
    f = cases[4][2]
    if get(ARGS, 2, "") == "flat"
        Profile.init(; n = 10^7, delay = 0.005)
        @profile on_pass(f)
        Profile.print(IOContext(stdout, :displaysize => (200, 220)); format = :flat, sortedby = :count, mincount = 150, noisefloor = 0)
    else
        t0 = @elapsed code = on_pass(() -> IRON.fused_code(g, args...))
        t1 = @elapsed on_pass(f)
        t2 = @elapsed on_pass(f)
        g2, args2 = signatures["dense"]
        t3 = @elapsed on_pass(() -> IRON.fused_code(g2, args2...))
        t4 = @elapsed on_pass(cases[1][2])
        @printf("three: the pass %.2f s, then the first call %.2f s, the second %.6f s; dense after it: the pass %.2f s, the first call %.2f s\n", t0, t1, t2, t3, t4)
    end
elseif MODE == "first"
    run = ARGS[2] == "queue" ? on_queue : on_pass
    f = cases[4][2]
    t1 = @elapsed (run(f); IRON.synchronize())
    t2 = @elapsed (run(f); IRON.synchronize())
    @printf("first call of three, %s: %.2f s, second %.6f s\n", ARGS[2], t1, t2)
end

# --- what the pass refuses -------------------------------------------------------------------

@fuse function reads_between(W, x, b)
    h = BFloat16.(relu.(W * x .+ b))
    scale = maximum(Array(h))
    return BFloat16.(h .* inv(Float32(scale)))
end
@fuse function of_unknown_types(x, Ws)
    h = x
    for W in Ws
        h = BFloat16.(W * h)
    end
    return h
end
@fuse function prints(W, x)
    println("a layer of ", size(W, 1), " rows")
    return BFloat16.(W * x)
end
const LOG = Float64[]
@fuse function times_itself(W, x)
    push!(LOG, time())
    return BFloat16.(W * x)
end
@fuse refused(W, x, full) = softmax(W * x .+ full; dims = 1)
if MODE == "errors"
    for (name, f) in [
            ("a host read between two stages", () -> reads_between(n.Ws[1], n.x128, n.bs[1])),
            ("layers in a Vector{Any}", () -> of_unknown_types(n.x128, Any[n.Ws...])),
            ("printing", () -> prints(n.Ws[1], n.x128)),
            ("a store into host memory", () -> times_itself(n.Ws[1], n.x128)),
            ("`softmax` of a product with an array of its size", () -> refused(n.Ws[1], n.x128, n.A)),
        ]
        println("=== ", name)
        try
            on_pass(f)
            println("no error")
        catch e
            showerror(stdout, e)
            println()
        end
    end
end
