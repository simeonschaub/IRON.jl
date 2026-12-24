# What the review of the pass found, on the NPU: values of fused functions
# whose stages the pass may not join, or joins in another way.
#   review.jl host    builds the launches, NPU hidden
#   review.jl npu     runs them and compares with the host
using IRON, BFloat16s, Random, LinearAlgebra, Printf
using IRON: NPUArray, shift_round_saturate
const MODE = get(ARGS, 1, "host")
const SKIP = MODE == "host"
@eval IRON function run_launch(launch::TileLaunch, arrays::Vector{NPUArray}, floats::Vector{Float32} = Float32[]; whole_stores::Bool = false)
    Main.SKIP && return nothing
    return @lock launch.lock submit_launch!(launch, arrays, floats; whole_stores)
end
if SKIP
    @eval IRON _npu_empty(::Type{T}, dims::Dims{N}) where {T, N} = NPUArray{T, N}(nothing, zeros(T, dims))
    npu(a) = NPUArray{eltype(a), ndims(a)}(nothing, copy(a))
    host(a) = a.data
else
    npu(a) = NPUArray(a)
    host(a) = Array(a)
end
on_pass(f) = Base.ScopedValues.with(f, IRON.ON_TILES => true, IRON.FUSE_PASS => true)
bf(seed, dims...) = BFloat16.(rand(MersenneTwister(seed), Float32, dims...) .- 0.5f0)
relu0(x) = max(x, zero(x))
rounded(x) = Float32(BFloat16(x))
report(name, ok, more = "") = println(rpad(name, 44), ok ? "ok" : "WRONG", isempty(more) ? "" : "  ($more)")
close_to(got, want, tolerance = 0.02f0) = maximum(abs.(Float32.(got) .- Float32.(want))) <= tolerance * max(maximum(abs.(Float32.(want))), 1.0f-6)
worst(got, want) = @sprintf("largest difference %.2e of %.2e", maximum(abs.(Float32.(got) .- Float32.(want))), maximum(abs.(Float32.(want))))

const M, K, N = 8, 8, 32
const Wh, xh, bh = bf(1, M, K), bf(2, K, N), bf(3, M)
const Gh = bf(4, K, N)
const W, x, b = npu(Wh), npu(xh), npu(bh)
const G = npu(Gh)

# 1. Host code that writes a global array between a product and its use.
@noinline poke!() = (copyto!(G, fill(BFloat16(1), K, N)); nothing)
@fuse function written_between(y, W, b)
    t = W * G
    poke!()
    y .= BFloat16.(relu0.(t .+ b))
    return y
end
# 2. A product that is used twice in a sum.
@fuse function twice(W, x)
    t = W * x
    return t .+ t
end
@fuse doubled(W, x) = (W * x) .* 2.0f0
# 3. A rounding between two statements.
@fuse function rounded_between(W, x)
    h = BFloat16.(W * x)
    return Float32.(h) .* 3.0f0
end
# 4. A store into an array that the expression reads, by way of a variable.
@fuse function into_operand!(x, W)
    t = W * x
    x .= BFloat16.(relu0.(t))
    return x
end
# 5. A call that fails after its first store, and one that succeeds.
@fuse function two_stores!(y, W, x, V)
    y .= BFloat16.(W * x)
    return BFloat16.(V * y)
end
# 6. An integer that the cores take when the launch runs, and that no `Float32` equals.
@fuse added8(W, x, s) = shift_round_saturate.(Int8, W * x .+ s, 4)

function main()
    y = npu(zeros(BFloat16, M, N))
    wide(a) = Float32.(a)
    product = wide(Wh) * wide(Gh)

    copyto!(G, Gh)
    on_pass(() -> written_between(y, W, b))
    SKIP || report("1 host write between product and use", close_to(host(y), relu0.(product .+ wide(bh))), worst(host(y), relu0.(product .+ wide(bh))))
    SKIP || report("1 the write itself", host(G) == fill(BFloat16(1), K, N))
    # Again, with the launches of the first call.
    copyto!(G, Gh)
    on_pass(() -> written_between(y, W, b))
    SKIP || report("1 again", close_to(host(y), relu0.(product .+ wide(bh))), worst(host(y), relu0.(product .+ wide(bh))))
    copyto!(G, Gh)

    sum_of_two, times_two = on_pass(() -> twice(W, x)), on_pass(() -> doubled(W, x))
    if !SKIP
        a, d = host(sum_of_two), host(times_two)
        report("2 t .+ t bit for bit as 2t", reinterpret(UInt32, a) == reinterpret(UInt32, d), "$(count(reinterpret(UInt32, a) .!= reinterpret(UInt32, d))) of $(length(a)) differ")
        report("2 against the host", close_to(a, 2 .* (wide(Wh) * wide(xh))), worst(a, 2 .* (wide(Wh) * wide(xh))))
    end

    kept = on_pass(() -> rounded_between(W, x))
    if !SKIP
        r = host(kept) ./ 3.0f0
        report("3 the rounding between statements", all(v -> rounded(v) == v, r), "$(count(v -> rounded(v) != v, r)) of $(length(r)) are no BFloat16")
        report("3 against the host", close_to(host(kept), 3 .* rounded.(wide(Wh) * wide(xh))), worst(host(kept), 3 .* rounded.(wide(Wh) * wide(xh))))
    end

    square = npu(bf(5, K, N))
    before = copy(host(square))
    on_pass(() -> into_operand!(square, W))
    SKIP || report("4 x .= f.(t) with t = W * x", close_to(host(square), relu0.(wide(Wh) * wide(before))), worst(host(square), relu0.(wide(Wh) * wide(before))))
    before = copy(host(square))
    on_pass(() -> into_operand!(square, W))
    SKIP || report("4 again", close_to(host(square), relu0.(wide(Wh) * wide(before))), worst(host(square), relu0.(wide(Wh) * wide(before))))

    Vh = bf(6, M, M)
    V, bad = npu(Vh), npu(bf(7, M, M + 1))
    threw = try
        on_pass(() -> two_stores!(y, W, x, bad))
        false
    catch e
        e isa DimensionMismatch
    end
    report("5 the call that fails throws", threw)
    report("5 its destination has no contents", y.undefined !== nothing, string(y.undefined))
    unreadable = try
        Array(y)
        SKIP
    catch
        true
    end
    report("5 reading it is an error", unreadable)
    z = on_pass(() -> two_stores!(y, W, x, V))
    report("5 after a call that succeeds it has", y.undefined === nothing)
    if !SKIP
        first_layer = rounded.(wide(Wh) * wide(xh))
        report("5 y against the host", close_to(host(y), first_layer), worst(host(y), first_layer))
        report("5 the result against the host", close_to(host(z), wide(Vh) * first_layer), worst(host(z), wide(Vh) * first_layer))
    end

    W8h, x8h = rand(MersenneTwister(8), Int8(-20):Int8(20), M, K), rand(MersenneTwister(9), Int8(-20):Int8(20), K, N)
    W8, x8 = npu(W8h), npu(x8h)
    # Tile kernels take no `Int8` product with an `Int32` number at run time
    # (the old designs run it), so only the error is checked here: it is
    # thrown where the stage is written to its list.
    message = try
        on_pass(() -> added8(W8, x8, Int32(16777217)))
        "no error"
    catch e
        sprint(showerror, e)
    end
    report("6 Int32(16777217) is an error", occursin("no `Float32` equals it", message), first(message, 90))
    println("lists without launches: ", IRON.FALLBACKS[])
    return nothing
end
main()
