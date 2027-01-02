# Tests that run designs on an NPU, each result against the host. They are skipped
# on a machine without one.

# What one core running `kernel` on the tiles `a` and `b` leaves in its output
# tile, of type `C`.
function run_on_npu(kernel, a::Array, b::Array, ::Type{C}; stack_size::Int = 1024) where {C <: Tile}
    A, B = Tile{eltype(a), Tuple{size(a)...}}, Tile{eltype(b), Tuple{size(b)...}}
    compiled = redirect_stdio(; stdout = devnull, stderr = devnull) do
        IRON.compile(kernel_program(kernel, A, B, C; stack_size))
    end
    c = NPUArray{eltype(C)}(undef, C)
    IRON.run!(compiled, NPUArray(a), NPUArray(b), c)
    IRON.close_design!(compiled)
    return Array(c)
end

# Lanes that are narrowed (`how` as for `NarrowedAndWidened`) and converted to
# `BFloat16` in the same core.
struct NarrowedToFloat{how} end
@inline narrowed(::NarrowedToFloat{how}, v) where {how} =
    how === :wrap ? Vec{16, Int16}(v) : vsrs(Vec{16, Int16}, v, Int32(how))
function (k::NarrowedToFloat)(a::Tile{Int32, Tuple{16}}, b::Tile{Int32, Tuple{16}}, o::Tile{BFloat16, Tuple{16}})
    vstore!(Vec{16, BFloat16}(narrowed(k, vload(Vec{16, Int32}, a, 1))), o, 1)
    return nothing
end

# Lanes that are narrowed in one of three ways (`how` is the shift of a `vsrs`,
# `:clamp` or `:wrap`) and widened again in the same core.
struct NarrowedAndWidened{N, T, W, how} end
@inline narrowed(::NarrowedAndWidened{N, T, W, how}, v) where {N, T, W, how} =
    how === :clamp ? clamp(v, T) : how === :wrap ? v % T : vsrs(Vec{N, T}, v, Int32(how))
function (k::NarrowedAndWidened{N, T, W})(a::Tile{S, Tuple{N}}, b::Tile{S, Tuple{N}}, o::Tile{W, Tuple{N}}) where {N, T, W, S}
    vstore!(Vec{N, W}(narrowed(k, vload(Vec{N, S}, a, 1))), o, 1)
    return nothing
end

# A core that does what the tiles from `orders` say, until one says 5: a tile of the order's
# number, nothing with a tile of `b`, or four tiles of `b` passed on.
const OrderBuf = Tile{Int32, Tuple{16}}
function follows_orders!(orders, b, o)
    order = Int32(0)
    while order < 5
        tile = acquire!(orders)
        order = tile[1]
        release!(orders)
        if order == 1
            to = acquire!(o)
            to[1] = order
            release!(o)
        elseif order == 2
            from = acquire!(b)
            release!(b)
        elseif order == 3
            for _ in 1:4
                from, to = acquire!(b), acquire!(o)
                to[1] = from[1]
                release!(o)
                release!(b)
            end
        end
    end
    return nothing
end

# A kernel that Peano compiles to a jump to an address from a table.
function eight_cases!(a, b, o)
    for i in 1:64
        x = a[i]
        o[i] = x == 0 ? Int32(12345) : x == 1 ? x * b[16] : x == 2 ? b[3] - Int32(9) : x == 3 ? b[4] * Int32(7) :
            x == 4 ? xor(b[5], Int32(77)) : x == 5 ? b[6] << 3 : x == 6 ? b[7] + b[8] : x == 7 ? b[9] & Int32(55) : x
    end
    return nothing
end

# Lanes of `Float16`, which a core loads, stores and moves, and does not compute with.
function moves_float16!(a::Tile{Float16, Tuple{32}}, b::Tile{Float16, Tuple{32}}, o::Tile{Float16, Tuple{32}})
    vstore!(vload(Vec{16, Float16}, a, 17), o, 1)
    vstore!(vload(Vec{16, Float16}, b, 1), o, 17)
    return nothing
end

# Lanes shifted by counts that are not below their width or negative: constants of
# the kernel, and counts that the core reads from `b`.
function shifted_far!(a::Tile{T, Tuple{N}}, b::Tile{T, Tuple{N}}, o::Tile{T, Tuple{N, 8}}) where {T, N}
    x, w = vload(Vec{N, T}, a, 1), 8 * sizeof(T)
    vstore!(x >> w, o, 1, 1)
    vstore!(x >> (w + 8), o, 1, 2)
    vstore!(x << w, o, 1, 3)
    vstore!(x << -1, o, 1, 4)
    vstore!(x >> -2, o, 1, 5)
    vstore!(x >> b[1], o, 1, 6)
    vstore!(x << b[2], o, 1, 7)
    vstore!(x >> b[3], o, 1, 8)
    return nothing
end

# Lanes without a sign shifted left by counts that the core reads from `b`.
function shifted_left!(a::Tile{T, Tuple{N}}, b::Tile{T, Tuple{N}}, o::Tile{T, Tuple{N, 3}}) where {T, N}
    x = vload(Vec{N, T}, a, 1)
    vstore!(x << b[1], o, 1, 1)
    vstore!(x << b[2], o, 1, 2)
    vstore!(x << b[3], o, 1, 3)
    return nothing
end

# Vector accesses whose offsets are multiples of a vector, multiples of 32 bytes, and no such
# multiples, and with `b[1]` ones that only the input says: `offset_results` for the results.
function offset_accesses!(a::Tile{Float32, Tuple{256}}, b::Tile{Int32, Tuple{16}}, o::Tile{Float32, Tuple{256}})
    V = Vec{16, Float32}
    n = Int(b[1])
    for i in 1:16:64
        vstore!(vload(V, a, i), o, i)
    end
    for k in 0:3
        vstore!(vload(V, a, 8k + 9), o, 16k + 65)
    end
    for k in 0:3
        vstore!(vload(V, a, 3k + 2), o, 16k + 129)
    end
    vstore!(vload(V, a, n + 1), o, 16n + 1)
    vstore!(vload(V, a, 1), o, n + 200)
    return nothing
end
# The elements that `offset_accesses!` stores for `n = 12`, each with the one of `a` that it is.
offset_results(n) = [
    [i => i for i in 1:64]; [16k + 64 + i => 8k + 8 + i for k in 0:3 for i in 1:16];
    [16k + 128 + i => 3k + 1 + i for k in 0:3 for i in 1:16]; [16n + i => n + i for i in 1:16]; [n + 199 + i => i for i in 1:16]
]

# What a core gives for each function of `fs`, which capture nothing, of the
# elements of `a` and `b`, as elements of type `O`: one element at a time, or `N`
# lanes.
on_core(fs::Tuple, a, b, O::Type = eltype(a); kwargs...) =
    split_results(OnElements{Tuple{map(typeof, fs)...}}(), fs, a, b, O; kwargs...)
on_lanes(fs::Tuple, N::Int, a, b, O::Type = eltype(a); kwargs...) =
    split_results(OnLanes{Tuple{map(typeof, fs)...}, N}(), fs, a, b, O; kwargs...)
function split_results(kernel, fs::Tuple, a::Vector, b::Vector, ::Type{O}; stack_size::Int = 4096) where {O}
    n = length(a)
    out = run_on_npu(kernel, a, b, Tile{O, Tuple{length(fs) * n}}; stack_size)
    return [out[((j - 1) * n + 1):(j * n)] for j in eachindex(fs)]
end

# Functions for `on_lanes`: of `x`, which keep the low bits of their results, and of `y`,
# limited to `T`, which makes the whole core saturate.
shifted_low_bits(::Type{T}, ::Val{K}) where {T, K} = (x, y) -> (x >> K) % T
low_bits_and_limits(::Type{T}) where {T} =
    ((x, y) -> clamp(y, T), (x, y) -> x % T, (x, y) -> (x + x) % T, (x, y) -> (x * x) % T)

# `copysign` of the elements as they are, `N` lanes at a time or, for `N` of 1, as numbers.
struct CopiesSigns{N} end
function (::CopiesSigns{N})(a::Tile{T, Tuple{L}}, b::Tile{T, Tuple{L}}, o::Tile{T, Tuple{L}}) where {N, T, L}
    for i in 1:N:L
        if N == 1
            o[i] = copysign(a[i], b[i])
        else
            vstore!(copysign(vload(Vec{N, T}, a, i), vload(Vec{N, T}, b, i)), o, i)
        end
    end
    return nothing
end

# 16 lanes of `Int64` narrowed to `T`.
function narrows_wide!(a::Tile{Int64, Tuple{16}}, b::Tile{Int64, Tuple{16}}, o::Tile{T, Tuple{16}}) where {T}
    vstore!(vsrs(Vec{16, T}, vload(Vec{16, Int64}, a, 1), Int32(3)), o, 1)
    return nothing
end

# A range of run-time bounds, one with a step, and a `while` loop.
function sums_of_ranges!(a, b, o)
    m, n = Int(a[1]), Int(a[2])
    s = t = Int32(0)
    for i in m:n
        s += b[i]
    end
    for i in m:3:n
        t += b[i]
    end
    k, x = Int32(0), a[3]
    while x != Int32(1)
        x = x % Int32(2) == Int32(0) ? x >> 1 : Int32(3) * x + Int32(1)
        k += Int32(1)
    end
    o[1], o[2], o[3] = s, t, k
    return nothing
end

# 2 where `a < b`, 1 where `a == b` and 0 elsewhere.
function orders!(a::Tile{BFloat16, Tuple{N}}, b::Tile{BFloat16, Tuple{N}}, o::Tile{BFloat16, Tuple{N}}) where {N}
    V = Vec{N, BFloat16}
    x, y = vload(V, a, 1), vload(V, b, 1)
    vstore!(vselect(vlt(x, y), V(2), vselect(veq(x, y), V(1), V(0))), o, 1)
    return nothing
end

function narrows_one!(a::Tile{Int32, Tuple{64}}, b::Tile{Int32, Tuple{64}}, o::Tile{Int8, Tuple{64}})
    vstore!(vsrs(Vec{64, Int8}, vload(Vec{64, Int32}, a, 1), Int32(2)), o, 1)
    return nothing
end

# Squares of `BFloat16` lanes, each rounded once, in a core that also narrows
# integer lanes without a shift.
function squares_and_narrows!(a::Tile{BFloat16, Tuple{32}}, b::Tile{Int32, Tuple{16}}, o::Tile{BFloat16, Tuple{48}})
    x = vload(Vec{32, BFloat16}, a, 1)
    vstore!(x * x, o, 1)
    vstore!(Vec{16, BFloat16}(vsrs(Vec{16, Int16}, vload(Vec{16, Int32}, b, 1), Int32(0))), o, 33)
    return nothing
end

# The same squares in a core that shifts integer lanes with `>>`, which rounds
# down whatever the core's rounding is.
function squares_and_shifts!(a::Tile{BFloat16, Tuple{32}}, b::Tile{Int32, Tuple{16}}, o::Tile{BFloat16, Tuple{48}})
    x = vload(Vec{32, BFloat16}, a, 1)
    vstore!(x * x, o, 1)
    vstore!(Vec{16, BFloat16}(Vec{16, Int16}(vload(Vec{16, Int32}, b, 1) >> 1)), o, 33)
    return nothing
end

if npu_present()
    @testset "functions of lanes on one core" begin
        rng = Xoshiro(5)
        special = Float32[0, -0.0, 1, -1, Inf, -Inf, NaN, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.0f38, -1.0f-30, 8388609]
        spread(n) = Float32[(rand(rng) + 0.5f0) * 2.0f0^rand(rng, -6:6) * rand(rng, (-1, 1)) for _ in 1:n]
        ordered = filter(!isnan, special)
        # With every special value, and without the NaN that orders differently.
        a, b = [special; spread(48)], [reverse(special); spread(48)]
        c, d = [ordered; spread(49)], [reverse(ordered); spread(49)]
        d[20:30] .= c[20:30]
        quarters = Float32[k / 4 for k in -32:31]
        # The floats next to a power of two, and the largest halves.
        edges = Float32[prevfloat.(2.0f0 .^ (0:22)); nextfloat.(2.0f0 .^ (0:22)); 8388607.5f0; 4194303.5f0]
        edges = [edges; -edges[1:16]]
        small = Float32[rand(rng) * 16 - 8 for _ in 1:64]

        @testset "signs and comparisons of Float32 lanes" begin
            # Exact: none of these adds two numbers that are not zero. A
            # negation is of one accumulator, `max` and `min` subtract a zero or
            # from a zero, and the others compare and select bits.
            fs = ((x, y) -> -x, (x, y) -> abs(x), (x, y) -> copysign(x, y))
            got = on_lanes(fs, 16, a, b)
            @test agrees(got, fs, a, b)
            fs = (
                (x, y) -> max(x, y), (x, y) -> min(x, y),
                (x, y) -> sign(x), (x, y) -> clamp(x, -1, 1.5f0), (x, y) -> ifelse(x < y, x, y),
                (x, y) -> ifelse(x <= y, y, x), (x, y) -> ifelse(x == y, x, -y), (x, y) -> ifelse(x != y, 2.0f0, y),
            )
            got = on_lanes(fs, 16, c, d)
            @test agrees(got, fs, c, d)
        end

        @testset "rounding of Float32 lanes" begin
            # Exact: `round` adds 2^23 to a magnitude below it, which the adder
            # aligns to the last place of 2^23, a one, with halves to even; that
            # is the rounding. What is added and subtracted after it are
            # integers below 2^24, which lose no bits when aligned.
            fs = ((x, y) -> round(x), (x, y) -> floor(x), (x, y) -> ceil(x), (x, y) -> trunc(x))
            for x in ([special; spread(48)], quarters, edges)
                got = on_lanes(fs, 16, x, x)
                @test agrees(got, fs, x, x)
            end
            fs = ((x, y) -> round(Int32, x), (x, y) -> floor(Int32, x), (x, y) -> ceil(Int32, x), (x, y) -> trunc(Int32, x))
            x = [quarters; 1000 .* small]
            got = on_lanes(fs, 16, x, x, Int32)
            @test agrees(got, fs, x, x)
            # With a narrowing in the same core, which sets how the core rounds
            # what it narrows: the float adder rounds as before. The sum is of
            # two integers below 2^24, so it is exact.
            wide = rand(rng, Int32(-70000):Int32(70000), 64)
            narrowed = on_lanes(((x, y) -> round(x) + Vec{16, Float32}(Vec{16, Int32}(clamp(y >> 1, Int16))),), 16, quarters, wide)
            @test only(narrowed) == round.(quarters) .+ clamp.(wide .>> 1, Int16)
        end

        @testset "products and quotients of Float32 lanes" begin
            fs = (
                (x, y) -> x^2, (x, y) -> abs2(x) - x^3, (x, y) -> x^-2, (x, y) -> muladd(x, y, x),
                (x, y) -> evalpoly(x, (0.5f0, -1.0f0, 0.25f0)), (x, y) -> x / 3 + inv(y),
            )
            x, y = small, small[end:-1:1] .+ 9
            got = on_lanes(fs, 16, x, y)
            wanted = [Float32.(f.(Float64.(x), Float64.(y))) for f in fs]
            @test all(isapprox(got[j], wanted[j]; rtol = 5.0e-6) for j in eachindex(fs))
            @test isapprox(got[1], wanted[1]; rtol = 3.0e-7)
        end

        @testset "roots and exponentials of Float32 lanes" begin
            x = abs.(c)
            got = on_lanes(((x, y) -> sqrt(x), (x, y) -> IRON.inverse_sqrt(x + 1)), 16, x, x)
            @test isapprox(got[1], sqrt.(x); rtol = IRON.SQRT_ERROR)
            @test got[1][findall(v -> v == 0 || isinf(v), x)] == filter(v -> v == 0 || isinf(v), x)
            @test isapprox(got[2], Float32.(inv.(sqrt.(Float64.(x) .+ 1))); rtol = IRON.INVERSE_SQRT_ERROR)
            @test all(isnan, only(on_lanes(((x, y) -> sqrt(x),), 16, -small .- 9, small)))
            fs = ((x, y) -> exp2(x), (x, y) -> tanh(x), (x, y) -> IRON.logistic(x))
            # With three `x` at which `t / (t + 2)` is above one by its error,
            # one at which `logistic` is small, and two tiny ones.
            x = [small; -60.0f0; 60.0f0; 4 .* small[1:8]; 8.75f0; -15.25f0; 19.375f0; -69.72438f0; 1.0f-6; -3.0f-20]
            got = on_lanes(fs, 16, x, x; stack_size = 8192)
            wide = Float64.(x)
            @test isapprox(got[1], Float32.(exp2.(wide)); rtol = 1.2e-5)
            # Relative, for the small ones too, and not above one.
            @test all(isapprox.(got[2], tanh.(wide); rtol = IRON.TANH_ERROR)) && all(abs.(got[2]) .<= 1)
            @test maximum(abs, got[3] .- IRON.logistic.(wide)) < IRON.LOGISTIC_ERROR
            @test all(isapprox.(got[3], IRON.logistic.(wide); rtol = IRON.LOGISTIC_SMALL_ERROR))
        end

        @testset "logarithms, sines and their relatives" begin
            # Whether what a core gives for the first function of each row is
            # within the row's bound of what the second gives on the host in
            # `Float64`: a bound on the relative error, or with `false` on the
            # absolute one, or with `:large` on the relative one of values above one
            # and the absolute one of others. The functions of a table are one design.
            function within(rows, x, y = x; stack_size = 12288, N = 16)
                got = on_lanes(map(first, rows), N, x, y; stack_size)
                return all(enumerate(rows)) do (j, (_, host, bound, relative))
                    want = host.(Float64.(x), Float64.(y))
                    errors = abs.(Float64.(got[j]) .- want)
                    relative == true && (errors = [e == 0 ? 0.0 : e / abs(w) for (e, w) in zip(errors, want)])
                    relative == :large && (errors = errors ./ max.(1, abs.(want)))
                    worst = maximum(errors)
                    worst <= bound || @error "function $j is off by more than its bound" worst bound at = x[argmax(errors)]
                    worst <= bound
                end
            end
            # Whether every element is close to what is wanted: `isapprox` of two
            # arrays compares their norms, which one wrong element of many passes.
            each(got, want; kwargs...) = all(isapprox.(got, want; kwargs...))
            # Magnitudes from 1e-27 to 1e27 and around one, where a logarithm is small.
            positive = Float32[exp2.(range(-90.0f0, 90.0f0; length = 96)); range(0.5f0, 2.0f0; length = 96)]
            signed = Float32[range(-20.0f0, 20.0f0; length = 128); 1.0f-20; -1.0f-20; exp2.(range(-60.0f0, 6.0f0; length = 30)); -exp2.(range(-60.0f0, 6.0f0; length = 32))]
            @test within(
                (
                    ((x, y) -> log(x), (x, y) -> log(x), IRON.LOG_ERROR, true),
                    ((x, y) -> log2(x), (x, y) -> log2(x), IRON.LOG_ERROR, true),
                    ((x, y) -> log10(x), (x, y) -> log10(x), IRON.LOG_ERROR, true),
                    ((x, y) -> log1p(x), (x, y) -> log1p(x), IRON.LOG_ERROR, true),
                ), positive,
            )
            @test within(
                (
                    ((x, y) -> expm1(x), (x, y) -> expm1(x), IRON.EXPM1_ERROR, true),
                    ((x, y) -> expm1(-abs(x)), (x, y) -> expm1(-abs(x)), IRON.EXPM1_ERROR, true),
                ), signed,
            )
            # Up to the ends of the ranges.
            far = Float32[range(60.0f0, 88.0f0; length = 128);]
            @test within(
                (
                    ((x, y) -> expm1(x), (x, y) -> expm1(x), IRON.EXPM1_ERROR, true),
                    ((x, y) -> sinh(-y), (x, y) -> sinh(-y), IRON.HYPERBOLIC_ERROR, true),
                    ((x, y) -> cosh(y), (x, y) -> cosh(y), IRON.HYPERBOLIC_ERROR, true),
                    ((x, y) -> IRON.logistic(-y), (x, y) -> IRON.logistic(-y), IRON.LOGISTIC_LEAST_ERROR, true),
                ), far, min.(far, min(IRON.LOGISTIC_LIMIT, IRON.HYPERBOLIC_LIMIT)),
            )
            # Zeros, negative numbers, infinities and a NaN.
            x = Float32[0, -0.0, -1, Inf, NaN, 1.0f-40, 1, -Inf, 2, 2, 2, 2, 2, 2, 2, 2]
            got = on_lanes(((x, y) -> log(x), (x, y) -> log1p(x), (x, y) -> expm1(x)), 16, x, x; stack_size = 12288)
            @test isequal(got[1][1:8], Float32[-Inf, -Inf, NaN, Inf, NaN, -Inf, 0, NaN])
            @test isequal(got[2][[1, 3, 4, 5]], Float32[0, -Inf, Inf, NaN]) && got[3][[1, 8]] == [0, -1]
            # Sines and cosines, of small arguments and of large ones up to the ends
            # of the ranges, which are 20 times as far for `sinpi` and `cospi`.
            large = Float32[(-1)^k * 2.0f5 * (k / 64)^2 for k in 1:64]
            turns = Float32[range(-10.0f0, 10.0f0; length = 96); large]
            @test within(
                (
                    ((x, y) -> sin(x), (x, y) -> sin(x), IRON.SIN_ERROR, false),
                    ((x, y) -> cos(x), (x, y) -> cos(x), IRON.SIN_ERROR, false),
                    ((x, y) -> sinpi(y), (x, y) -> sinpi(y), IRON.SIN_ERROR, false),
                    ((x, y) -> cospi(y), (x, y) -> cospi(y), IRON.SIN_ERROR, false),
                    ((x, y) -> +(sincos(x)...), (x, y) -> sin(x) + cos(x), 2 * IRON.SIN_ERROR, false),
                ), turns, Float32[turns[1:96] ./ 4; 20 .* large],
            )
            # The floats nearest to eight zeros of the sine and to eight of the
            # cosine, then a small number and the ends of the ranges.
            x = Float32[
                pi, 505.79642, 8092.7427, -16185.485, 40290.926, 96079.33, 105032.87, -192158.66,
                pi / 2, 4.712389, 252.89821, 2238.3848, -12913.517, 48039.664, 52516.434, -153072.53,
                1.0f-20, 2.0f5, -2.0f5, nextfloat(2.0f5), 3.0f5, Inf, -Inf, NaN,
                4.0f6, nextfloat(4.0f6), prevfloat(1.0f0), nextfloat(-3.0f0), nextfloat(1.0f3), 0.5, prevfloat(2.5f0), nextfloat(-0.5f0),
            ]
            got = on_lanes(((x, y) -> sin(x), (x, y) -> cos(x), (x, y) -> tan(x), (x, y) -> sinpi(y), (x, y) -> cospi(y)), 16, x, x; stack_size = 12288)
            for (j, f, part) in ((1, sin, 1:8), (2, cos, 9:16))
                wide = Float64.(x[part])
                want, errors = f.(wide), abs.(got[j][part] .- f.(wide))
                # Next to a zero the error is that of the reduced argument, which
                # is a relative one up to `SIN_ZERO_RANGE`.
                @test all(errors .<= IRON.REDUCED_ERROR[1] .+ IRON.REDUCED_ERROR[2] .* abs.(wide) .+ 1.0e-6 .* abs.(want))
                nearby = abs.(wide) .<= IRON.SIN_ZERO_RANGE
                @test all(errors[nearby] .<= IRON.SIN_ZERO_ERROR .* abs.(want[nearby]))
            end
            # The tangent next to its zeros and its poles.
            nearby = [1:4; 9:13]
            @test each(got[3][nearby], tan.(Float64.(x[nearby])); rtol = 2 * IRON.SIN_ZERO_ERROR)
            # A small `x` is its own sine, and beyond the ranges there is none.
            @test got[1][17] == 1.0f-20 && all(j -> all(isfinite, got[j][17:19]), 1:3)
            @test all(j -> all(isnan, got[j][20:26]), 1:3)
            @test all(isfinite, got[4][[1:21; 25; 27:32]]) && all(isnan, got[4][[22, 23, 24, 26]])
            # Next to zeros of `sinpi`, and of `cospi`.
            @test each(got[4][[17; 27:29]], sinpi.(Float64.(x[[17; 27:29]])); rtol = IRON.SINPI_ZERO_ERROR)
            @test each(got[5][30:32], cospi.(Float64.(x[30:32])); rtol = IRON.SINPI_ZERO_ERROR)
            # The error function.
            @test within(
                (
                    ((x, y) -> IRON.erf(x), (x, y) -> SpecialFunctions.erf(x), IRON.ERF_ERROR, false),
                    ((x, y) -> IRON.erfc(x), (x, y) -> SpecialFunctions.erfc(x), IRON.ERF_ERROR, false),
                    ((x, y) -> SpecialFunctions.erf(y), (x, y) -> SpecialFunctions.erf(y), IRON.ERF_ERROR, true),
                    ((x, y) -> NNlib.gelu_erf(x), (x, y) -> NNlib.gelu_erf(x), 5.0e-6, false),
                ), signed, signed ./ 20,
            )
            # Where the second polynomial is above one by its error: `erf` is not,
            # and so its complement is not negative.
            x = Float32[isodd(k) ? -v : v for (k, v) in enumerate(range(3.45f0, 3.6f0; length = 16))]
            got = on_lanes(((x, y) -> IRON.erf(x), (x, y) -> IRON.erfc(x)), 16, x, x; stack_size = 12288)
            @test all(abs.(got[1]) .<= 1) && all(0 .<= got[2] .<= 2)
            # One with its sign for a NaN.
            x = repeat(Float32[NaN, -NaN, Inf, -Inf], 4)
            got = on_lanes(((x, y) -> tanh(x), (x, y) -> IRON.erf(x), (x, y) -> exp2(x)), 16, x, x; stack_size = 12288)
            @test all(==(repeat(Float32[1, -1], 8)), got[1:2])
            @test all(==(Inf), got[3][3:4:end]) && all(iszero, got[3][4:4:end])
            @test within(
                (
                    ((x, y) -> NNlib.softplus(x), (x, y) -> NNlib.softplus(x), 5.0e-6, :large),
                    ((x, y) -> NNlib.mish(x), (x, y) -> NNlib.mish(x), 5.0e-6, :large),
                    ((x, y) -> NNlib.tanh_fast(x), (x, y) -> tanh(x), IRON.FAST_TANH_ERROR, false),
                ), signed,
            )
            @test within(
                (
                    ((x, y) -> NNlib.gelu_tanh(x), (x, y) -> NNlib.gelu_tanh(x), 6.0e-6, :large),
                    ((x, y) -> NNlib.swish(x) + NNlib.elu(x), (x, y) -> NNlib.swish(x) + NNlib.elu(x), 6.0e-6, :large),
                ), signed,
            )
            # Powers, hyperbolic and inverse functions.
            bases, powers = exp2.(range(-6.0f0, 6.0f0; length = 96)), Float32[range(-4.0f0, 4.0f0; length = 96);]
            @test within(
                (
                    ((x, y) -> x^y, (x, y) -> x^y, IRON.POWER_ERROR, true),
                    ((x, y) -> x^2.5f0, (x, y) -> x^2.5, IRON.POWER_ERROR, true),
                    ((x, y) -> 2^y, (x, y) -> 2^y, IRON.POWER_ERROR, true),
                ), bases, powers,
            )
            @test within(
                (
                    ((x, y) -> sinh(x), (x, y) -> sinh(x), IRON.HYPERBOLIC_ERROR, true),
                    ((x, y) -> cosh(x), (x, y) -> cosh(x), IRON.HYPERBOLIC_ERROR, true),
                    ((x, y) -> asinh(x), (x, y) -> asinh(x), IRON.INVERSE_HYPERBOLIC_ERROR, true),
                    ((x, y) -> acosh(y), (x, y) -> acosh(y), IRON.INVERSE_HYPERBOLIC_ERROR, true),
                ), signed, abs.(signed) .+ 1,
            )
            unit = Float32[range(-1.0f0, 1.0f0; length = 129)[2:128]; 1.0f-20; prevfloat(1.0f0); -prevfloat(1.0f0); fill(0.25f0, 14)]
            @test within(
                (
                    ((x, y) -> atan(y), (x, y) -> atan(y), IRON.ATAN_ERROR, true),
                    ((x, y) -> atan(y, x), (x, y) -> atan(y, x), IRON.ATAN_ERROR, false),
                    ((x, y) -> asin(x), (x, y) -> asin(x), IRON.ATAN_ERROR, true),
                ), unit, 9 .* reverse(unit),
            )
            @test within(
                (
                    ((x, y) -> acos(x), (x, y) -> acos(x), IRON.ATAN_ERROR, false),
                    ((x, y) -> atanh(x), (x, y) -> atanh(x), IRON.INVERSE_HYPERBOLIC_ERROR, true),
                ), unit,
            )
            x = Float32[0, -0.0, -1, 1, Inf, -Inf, 2, -2, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
            got = on_lanes(((x, y) -> atan(x), (x, y) -> atan(x, y), (x, y) -> asin(x)), 16, x, zero(x); stack_size = 12288)
            append!(got, on_lanes(((x, y) -> atanh(x), (x, y) -> x^0.5f0), 16, x, x; stack_size = 12288))
            quarter = Float32(pi / 2)
            @test got[1][1:6] == [0, 0, -quarter / 2, quarter / 2, quarter, -quarter]
            @test got[2][1:8] == [0, 0, -quarter, quarter, quarter, -quarter, quarter, -quarter]
            @test got[3][1:4] == [0, 0, -quarter, quarter] && all(isnan, got[3][5:8])
            @test got[4][1:4] == [0, 0, -Inf, Inf] && all(isnan, got[4][5:8])
            @test all(isnan, got[5][[3, 6, 8]]) && got[5][4] == 1 && iszero(got[5][1])
            # `acosh` below one, and a power with a NaN in either operand.
            x = Float32[2, NaN, -NaN, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
            y = Float32[NaN, 2, 2, -NaN, 0.5, 0, -0.0, -1, -1.0f6, -1.0f8, -1.0f20, -Inf, prevfloat(1.0f0), 1, 3, 3]
            got = on_lanes(((x, y) -> acosh(y), (x, y) -> x^y), 16, x, y; stack_size = 12288)
            @test all(isnan, got[1][5:13]) && got[1][14] == 0 && all(isnan, got[2][1:4]) && got[2][15] ≈ 8
            # BFloat16 lanes, within the last place, and single numbers.
            x = BFloat16.(positive[1:2:end])
            fs = ((x, y) -> log(x), (x, y) -> log1p(x), (x, y) -> expm1(-y), (x, y) -> exp(-y))
            got = on_lanes(fs, 16, x, BFloat16.(positive[97:192]); stack_size = 12288)
            for (j, f) in enumerate((x -> log(x), x -> log1p(x), x -> expm1(-x), x -> exp(-x)))
                want = f.(Float64.(j > 2 ? BFloat16.(positive[97:192]) : x))
                @test all(abs.(Float64.(got[j]) .- want) .<= Float64.(eps.(BFloat16.(want))))
            end
            # 32 lanes that are computed in halves, each of its own numbers.
            x = BFloat16.(positive[97:192][1:3:end])
            got = on_lanes(((x, y) -> log2(x), (x, y) -> inv(x)), 32, x, x; stack_size = 12288)
            for (j, f) in enumerate((log2, inv))
                want = f.(Float64.(x))
                @test all(abs.(Float64.(got[j]) .- want) .<= Float64.(eps.(BFloat16.(want))))
            end
            x, y = positive[81:96], signed[57:72]
            fs = ((x, y) -> log(x), (x, y) -> expm1(y), (x, y) -> log2(x) + log10(x), (x, y) -> log1p(x))
            got = on_core(fs, x, y; stack_size = 12288)
            @test each(got[1], log.(Float64.(x)); rtol = IRON.LOG_ERROR) && each(got[2], expm1.(Float64.(y)); rtol = IRON.EXPM1_ERROR)
            @test each(got[3], log2.(Float64.(x)) .+ log10.(Float64.(x)); rtol = 2 * IRON.LOG_ERROR) && each(got[4], log1p.(Float64.(x)); rtol = IRON.LOG_ERROR)
            # Single numbers of the other functions.
            x = bases[41:56]
            got = on_core(((x, y) -> sin(y), (x, y) -> IRON.erf(y), (x, y) -> x^y), x, y; stack_size = 12288)
            append!(got, on_core(((x, y) -> atan(y, x), (x, y) -> NNlib.swish(y)), x, y; stack_size = 12288))
            wide = (Float64.(x), Float64.(y))
            @test each(got[1], sin.(wide[2]); atol = IRON.SIN_ERROR) && each(got[2], SpecialFunctions.erf.(wide[2]); atol = IRON.ERF_ERROR)
            @test each(got[3], wide[1] .^ wide[2]; rtol = 5 * IRON.POWER_ERROR) && each(got[4], atan.(wide[2], wide[1]); atol = IRON.ATAN_ERROR)
            @test each(got[5], NNlib.swish.(wide[2]); atol = 5.0e-6)
        end

        @testset "functions of BFloat16 lanes, of every number" begin
            # Within a unit in the last place, for the `x` between `low` and `high` with a
            # normal result.
            function places(got, f, x, low, high)
                worst = 0.0
                for (g, v) in zip(got, x)
                    want = f(big(v))
                    (low <= v <= high && floatmin(Float32) <= abs(want) <= floatmax(BFloat16)) || continue
                    worst = max(worst, Float64(abs(g - want) / exp2(exponent(want) - 7)))
                end
                return worst
            end
            normal = filter(v -> isfinite(v) && !issubnormal(v), reinterpret(BFloat16, UInt16.(0:65535)))
            logistic(x) = 1 / (1 + exp(-x))
            gelu(x) = x * logistic(sqrt(8 / big(pi)) * (x + big"0.044715" * x^3))
            fs = (
                (exp, exp, -87, 88), (exp2, exp2, -126, 128), (exp10, exp10, -37.75, 38), (log, x -> x > 0 ? log(x) : x * 0, 0, Inf), (tanh, tanh, -Inf, Inf),
                (sinpi, sinpi, -Inf, Inf), (cospi, cospi, -Inf, Inf), (IRON.logistic, logistic, -87, Inf), (NNlib.swish, x -> x * logistic(x), -87, Inf), (NNlib.gelu_tanh, gelu, -10, Inf),
            )
            # 1024 numbers a launch: all that are up to 128 in magnitude and more than 2^-10.
            x = filter(v -> 2.0f0^-10 < abs(v) <= 128, normal)
            append!(x, filter(v -> !(2.0f0^-10 < abs(v) <= 128), normal)[1:97:end])
            append!(x, zeros(BFloat16, mod(-length(x), 1024)))
            for N in (16, 32), (f, exact, low, high) in fs
                got = reduce(vcat, only(on_lanes(((x, y) -> f(x),), N, part, part)) for part in map(collect, Iterators.partition(x, 1024)))
                @test places(got, exact, x, low, high) < 1
            end
            # The approximations of `@fastmath`, in relative terms.
            for N in (16, 32), (f, exact, low, limit, error) in (
                        (x -> @fastmath(tanh(x)), tanh, 0, Inf, 0.082), (x -> @fastmath(tanh(x)), tanh, 1, Inf, 0.018),
                        (x -> @fastmath(exp2(x)), exp2, 0, 126, 0.062),
                        (x -> @fastmath(exp(x)), exp, 0, 10, 0.086), (x -> @fastmath(exp(x)), exp, 0, 87, 0.36),
                    )
                got = reduce(vcat, only(on_lanes(((x, y) -> f(x),), N, part, part)) for part in map(collect, Iterators.partition(x, 1024)))
                @test all(abs(g / exact(big(v)) - 1) < error for (g, v) in zip(got, x) if low < abs(v) <= limit)
            end
            x = repeat(BFloat16[0, -0.0, 1.0f-39, -1.0f-39, 89, 128, 200, Inf, -126, -127, -128, -200, 1.0f20, -Inf, NaN, -NaN], 2)
            for N in (16, 32)
                t, e, p = on_lanes(((x, y) -> @fastmath(tanh(x)), (x, y) -> @fastmath(exp(x)), (x, y) -> @fastmath(exp2(x))), N, x, x)
                @test t[1:4] == x[1:4] && all(==(1), t[[5:8; 13]]) && all(==(-1), t[[9:12; 14]])
                @test all(v -> prevfloat(one(BFloat16)) <= v <= 1, [e[1:4]; p[1:4]])
                @test all(==(Inf), [e[[5:8; 13]]; p[[6:8; 13]]]) && iszero(e[14]) && iszero(p[14])
                @test all(v -> 0 <= v < floatmin(Float32), [e[9:12]; p[9:12]])
                @test all(isnan, [t[15:16]; e[15:16]; p[15:16]])
            end
            x = BFloat16[0, -0.0, Inf, -Inf, NaN, 1.0f-39, -1.0f-39, -1, 1, 200, -200, 2, 2, 2, 2, 2]
            fs = ((x, y) -> log(x), (x, y) -> tanh(x), (x, y) -> IRON.logistic(x), (x, y) -> exp(x))
            got = on_lanes(fs, 16, x, x; stack_size = 12288)
            @test isequal(got[1][[1:5; 8:9]], BFloat16[-Inf, -Inf, Inf, NaN, NaN, NaN, 0])
            @test got[2][[1:4; 10:11]] == [0, 0, 1, -1, 1, -1]
            @test got[3][[1:3; 10]] == [0.5, 0.5, 1, 1] && 0 < got[3][4] < 1.0e-36
            @test got[4][1:2] == [1, 1] && 0 < got[4][4] < 1.0e-36 && isfinite(got[4][3])
            # The zeros of the sines, and numbers above 128, which are all integers.
            x = repeat(BFloat16[0, -0.0, 0.5, -0.5, 1, -1, 1.5, 2.5, 127, 129, -129, 200, 255, 256, 1000, 1.0f30], 2)
            for N in (16, 32)
                got = on_lanes(((x, y) -> sinpi(x), (x, y) -> cospi(x)), N, x, x)
                @test got[1] == sinpi.(Float64.(x)) && got[2] == cospi.(Float64.(x))
            end
            # A NaN gives a NaN, and an infinity the limit or the value at the end of the range.
            x = repeat(BFloat16[NaN, -NaN, Inf, -Inf], 8)
            for N in (16, 32), (f, above, below) in (
                        (exp, >(1.6f38), <(1.0f-36)), (exp2, ==(Inf), iszero), (exp10, >(0.9f38), <(1.0f-36)),
                        (sinpi, isnan, isnan), (cospi, isnan, isnan), (log, ==(Inf), isnan), (tanh, ==(1), ==(-1)),
                        (IRON.logistic, ==(1), <(1.0f-36)), (NNlib.swish, ==(Inf), v -> -1.0f-35 < v < 0),
                        (NNlib.gelu_tanh, ==(Inf), v -> -1.0f-36 < v < 0), (sqrt, ==(Inf), isnan),
                    )
                got = reshape(only(on_lanes(((x, y) -> f(x),), N, x, x)), 4, :)
                @test all(isnan, got[1:2, :]) && all(above, got[3, :]) && all(below, got[4, :])
            end
        end

        @testset "errors of Float32 lanes over the range of the guide's table" begin
            # Relative to the value in `BigFloat`, over 60 decades for the roots,
            # 28 for the factors of a product, and the exponents of normal results.
            r = Xoshiro(11)
            relative(got, f, x...) = maximum(abs.(Float64.(got) ./ Float64.(f.(map(v -> big.(v), x)...)) .- 1))
            w = Float32[10.0f0^(60 * rand(r) - 30) for _ in 1:512]
            got = on_lanes(((x, y) -> sqrt(x), (x, y) -> IRON.inverse_sqrt(x)), 16, w, w)
            @test relative(got[1], sqrt, w) < 5.0e-7 && relative(got[2], x -> 1 / sqrt(x), w) < 2.0e-7
            e = Float32[[255 * rand(r, Float32) - 126.5f0 for _ in 1:500]; -126; 127.99; 0; 1; -1; 0.5; -0.5; 126.99; -125.99; 10; 64; -64]
            e = clamp.(e, -126, 127.99f0)
            t = clamp.(0.3f0 .* e, -37.75f0, 38.0f0)
            got = on_lanes(((x, y) -> exp2(x), (x, y) -> exp10(y)), 16, e, t)
            @test relative(got[1], exp2, e) < 1.2e-5 && relative(got[2], exp10, t) < 1.2e-5
            # Next to 128 the distance to the nearest integer loses a bit.
            e = Float32[range(127.5f0, prevfloat(128.0f0, 2); length = 510); prevfloat(128.0f0); 128]
            got = only(on_lanes(((x, y) -> exp2(x),), 16, e, e))
            @test relative(got[1:510], exp2, e[1:510]) < 1.3e-5 && all(==(Inf), got[511:512])
            p = Float32[10.0f0^(28 * rand(r) - 14) * rand(r, (-1, 1)) for _ in 1:512]
            q = reverse(p)
            got = on_lanes(((x, y) -> x * y, (x, y) -> x^2, (x, y) -> inv(x), (x, y) -> x / y), 16, p, q)
            @test relative(got[1], *, p, q) < 3.0e-7 && relative(got[2], x -> x^2, p) < 3.0e-7
            @test relative(got[3], inv, p) < 3.0e-7 && relative(got[4], /, p, q) < 3.0e-7
        end

        @testset "inverse roots of zeros and infinities" begin
            x = Float32[Inf, -Inf, NaN, 0, -0.0, 1.0f-40, floatmin(Float32), floatmax(Float32), -1, 1, 4, 0.25, -1.0f-40, 2, 16, 100]
            got = only(on_lanes(((x, y) -> IRON.inverse_sqrt(x),), 16, x, x))
            # A zero for an infinity, and an infinity for a zero and for a number below
            # `floatmin`, with the sign of either.
            @test reinterpret(UInt32, got[1]) == 0 && all(isnan, got[[2, 3, 9]])
            @test got[[4, 5, 6, 13]] == Float32[Inf, -Inf, Inf, -Inf]
            normal = [7, 8, 10, 11, 12, 14, 15, 16]
            @test isapprox(got[normal], Float32.(inv.(sqrt.(Float64.(x[normal])))); rtol = IRON.INVERSE_SQRT_ERROR)
            h = BFloat16.(x)
            got = only(on_lanes(((x, y) -> IRON.inverse_sqrt(x),), 16, h, h))
            @test reinterpret(UInt16, got[1]) == 0 && all(isnan, got[[2, 3, 9]])
            @test got[[4, 5, 6, 13]] == BFloat16[Inf, -Inf, Inf, -Inf]
        end

        @testset "reciprocals of infinite Float32 lanes" begin
            x = Float32[Inf, -Inf, 1, -1, 0.5, 2, 4, 1.0f30, 3, 5, 7, 9, 11, 13, 15, 17]
            y = Float32[2, 2, 0, 3, Inf, 1, -4, 6, 1, 1, 1, 1, 1, 1, 1, 1]
            got = on_lanes(((x, y) -> inv(x), (x, y) -> y / x), 16, x, y)
            @test reinterpret.(UInt32, got[1][1:2]) == reinterpret.(UInt32, Float32[0, -0.0])
            @test all(isapprox.(got[1][3:end], inv.(x[3:end]); rtol = 3.0f-7))
            @test all(iszero, got[2][1:2])
        end

        # What the core compiler got wrong once: lock instructions too close to each other,
        # an instruction of the vector unit under the mode of the next one, and what
        # follows a jump through a table.
        @testset "locks, modes and jumps of a core" begin
            orders = Int32[1, 3, 2, 1, 3, 1, 1, 5]
            fa, fb, fo = ObjectFifo{OrderBuf}("orders"), ObjectFifo{OrderBuf}("b"), ObjectFifo{OrderBuf}("o")
            rt = Runtime()
            start!(rt, Worker(follows_orders!, [consumer(fa), consumer(fb), producer(fo)]; manual = true))
            fill!(rt, producer(fa), 1)
            fill!(rt, producer(fb), 2)
            drain!(rt, consumer(fo), 3)
            program = Program(npu2, rt, [Tile{Int32, Tuple{16, n}} for n in (8, 9, 12)])
            compiled = redirect_stdio(() -> IRON.compile(program); stdout = devnull, stderr = devnull)
            given, b = NPUArray(repeat(orders', 16)), NPUArray(repeat(Int32.(101:109)', 16))
            for _ in 1:20
                o = NPUArray{Int32}(undef, 16, 12)
                IRON.run!(compiled, given, b, o)
                @test Array(o)[1, :] == [1; 101:104; 1; 106:109; 1; 1]
            end
            IRON.close_design!(compiled)

            rng = Xoshiro(1)
            a, b = rand(rng, Int32(-300):Int32(300), 256), rand(rng, Int32(-90):Int32(90), 256)
            @test run_on_npu(shifts_and_limits!, a, b, Tile{Int8, Tuple{256}}; stack_size = 4096) == clamp.((a .+ b) .>> 1, Int8)
            a, b = rand(rng, Int32(0):Int32(9), 64), rand(rng, Int32(-90):Int32(90), 64)
            o = zeros(Int32, 64)
            eight_cases!(a, b, o)
            @test run_on_npu(eight_cases!, a, b, Tile{Int32, Tuple{64}}) == o
        end

        # The core compiler has failed on a loop with nothing but one function in it,
        # which compiled in a larger one.
        @testset "functions of lanes alone in a loop" begin
            alone(f, N, x, y, O::Type = eltype(x)) = only(on_lanes((f,), N, x, y, O))
            tiny = 1.0f-40
            x = [Float32[0, -0.0, Inf, -Inf, NaN, tiny, -tiny, floatmin(Float32), 2, -3, 5, -7, 1.0f20, -1.0f20, 0.5, -1]; spread(48)]
            y = [Float32[2, -3, 5, -7, 1, 3, -3, 1.0f-20, Inf, Inf, -Inf, -Inf, 1.0f20, 3, -1, 1]; spread(48)]
            # Where neither is a zero, an infinity, a NaN or below `floatmin`.
            finite = 13:64
            for (T, rtol) in ((Float32, 5.0e-7), (BFloat16, 2.0^-7))
                u, v = T.(x), T.(y)
                right(f, u, v) =
                    all(isapprox.(alone(f, 16, u, v), T.(f.(Float64.(u), Float64.(v))); rtol)[finite])
                @test right((x, y) -> x / y, u, v)
                @test right((x, y) -> x / (1 + abs(y)), u, v)
                @test right((x, y) -> x / y + x, u, abs.(v))
                # A number over an infinity is a zero.
                @test all(iszero, alone((x, y) -> x / y, 16, u, v)[9:12])
                T === Float32 || continue
                for f in ((x, y) -> inv(x), (x, y) -> 1 / x, (x, y) -> x^-1)
                    @test right(f, u, v)
                end
                # From 2^126 on, the reciprocal is a zero.
                w = Float32[0, -0.0, tiny, Inf, -Inf, floatmax(Float32), 2.0f0^126, -nextfloat(2.0f0^126), NaN]
                w = [w; 2.0f0^125; -2.0f0^125; 1.0f30; -1.0f-30; ones(Float32, 51)]
                got = alone((x, y) -> inv(x), 16, w, w)
                @test reinterpret.(UInt32, got[1:8]) == reinterpret.(UInt32, Float32[Inf, -Inf, Inf, 0, -0.0, 0, 0, -0.0])
                @test iszero(got[9]) && isapprox(got[10:11], inv.(w[10:11]); rtol = 0.01)
                @test all(isapprox.(got[12:64], inv.(w[12:64]); rtol = 5.0e-7))
            end
            for (f, error) in (((x, y) -> tanh(x), IRON.TANH_ERROR), ((x, y) -> IRON.logistic(x), IRON.LOGISTIC_ERROR))
                @test maximum(abs, alone(f, 16, small, small) .- f.(Float64.(small), 0)) < error
            end
            @test isapprox(alone((x, y) -> exp(x), 16, small, small), exp.(small); rtol = 1.2e-5)
            for f in ((x, y) -> abs(x), (x, y) -> sign(x), (x, y) -> clamp(x, -1, 1.5f0), (x, y) -> ifelse(x < y, x, y), (x, y) -> round(x), (x, y) -> floor(x))
                @test agrees([alone(f, 16, c, d)], (f,), c, d)
            end
            roots = BFloat16.(abs.(c))
            @test alone((x, y) -> sqrt(x), 16, roots, roots) == BFloat16.(sqrt.(Float32.(roots)))
            for (T, N) in ((Int8, 64), (Int16, 32), (Int32, 16))
                u, v = rand(rng, T, 64), rand(rng, T, 64)
                u[1:4] .= (typemin(T), typemax(T), zero(T), T(7))
                for f in ((x, y) -> sign(x), (x, y) -> abs(x), (x, y) -> clamp(x, Int8(3), Int8(100)), (x, y) -> x >> 3, (x, y) -> x << 3)
                    @test agrees([alone(f, N, u, v)], (f,), u, v)
                end
            end
        end

        @testset "BFloat16 lanes" begin
            h(v) = BFloat16.(v)
            fs = (
                (x, y) -> -x, (x, y) -> abs(x), (x, y) -> copysign(x, y), (x, y) -> sign(x), (x, y) -> x^2,
                (x, y) -> clamp(x, -1, 2), (x, y) -> ifelse(x <= y, x, y), (x, y) -> ifelse(x == y, -x, y),
            )
            # Exact: the square is one product, which `Float32` holds whole, and
            # is rounded once to `BFloat16`; the others add nothing.
            x, y = h([c; c]), h([d; d])
            got = on_lanes(fs, 32, x, y)
            @test agrees(got, fs, x, y)
            # Sixteen lanes go through `Float32`.
            fs = ((x, y) -> round(x), (x, y) -> floor(x), (x, y) -> abs(x), (x, y) -> copysign(x, y), (x, y) -> sign(x))
            x = h([quarters[1:48]; special])
            got = on_lanes(fs, 16, x, reverse(x))
            @test agrees(got, fs, x, reverse(x))
            fs = ((x, y) -> sqrt(x), (x, y) -> x / y, (x, y) -> tanh(x), (x, y) -> inv(y))
            x, y = h([abs.(small[1:(end - 2)]); 1.0f-6; 3.0f-20]), h(small .+ 9)
            got = on_lanes(fs, 16, x, y)
            wanted = [f.(Float64.(x), Float64.(y)) for f in fs]
            # Within one place of a `BFloat16`, the small ones too.
            @test all(all(isapprox.(Float64.(got[j]), wanted[j]; rtol = 2.0^-7)) for j in eachindex(fs))
            # Integer lanes of the same width, 32 at a time. `x + x` has two
            # operands of one exponent, which the adder adds exactly.
            x = h(quarters)
            got = on_lanes(((x, y) -> trunc(Int16, x), (x, y) -> Vec{32, Int16}(x + x)), 32, x, x, Int16)
            @test got[1] == trunc.(Int16, x) && got[2] == trunc.(Int16, x .+ x)
            n = rand(rng, Int16(-200):Int16(200), 64)
            @test only(on_lanes(((x, y) -> Vec{32, BFloat16}(x),), 32, n, n, BFloat16)) == BFloat16.(n)
            # Integers that a `BFloat16` does not hold round to the nearest, with halves to even.
            n = Int16[257, 259, 261, 383, 385, 387, 511, 513, 1001, 16385, 24575, -24577, 32639, 32641, -32641, 32767]
            n = [n; -n; rand(Xoshiro(12), Int16, 32)]
            @test only(on_lanes(((x, y) -> Vec{32, BFloat16}(x),), 32, n, n, BFloat16)) == BFloat16.(Float32.(n))
            @test only(on_lanes(((x, y) -> Vec{16, BFloat16}(x),), 16, n, n, BFloat16)) == BFloat16.(Float32.(n))
        end

        @testset "integer lanes" begin
            for (T, N) in ((Int32, 16), (Int16, 32), (UInt32, 16))
                x, y = rand(rng, T, 64), rand(rng, T, 64)
                x[1:4] .= (typemin(T), typemax(T), zero(T), T(7))
                y[20:30] .= x[20:30]
                fs = (
                    (x, y) -> -x, (x, y) -> abs(x), (x, y) -> sign(x), (x, y) -> ~x & 0x0f0f, (x, y) -> x * y,
                    (x, y) -> x^2 - x^3, (x, y) -> clamp(x, 0x03, 0x64), (x, y) -> ifelse(x <= y, x, y),
                    (x, y) -> ifelse(x != y, x, -y), (x, y) -> muladd(x, y, x),
                )
                got = on_lanes(fs, N, x, y)
                @test agrees(got, fs, x, y)
            end
            x, y = rand(rng, Int8, 64), rand(rng, Int8, 64)
            x[1:4] .= (typemin(Int8), typemax(Int8), Int8(0), Int8(7))
            fs = ((x, y) -> -x, (x, y) -> abs(x), (x, y) -> sign(x), (x, y) -> x * y, (x, y) -> x^3, (x, y) -> clamp(x, y, y | 3))
            got = on_lanes(fs, 64, x, y)
            @test agrees(got, fs, x, y)

            # To other element types.
            x = rand(rng, Int32(-70000):Int32(70000), 64)
            x[1:4] .= (typemin(Int32), typemax(Int32), Int32(127), Int32(-129))
            @test only(on_lanes(((x, y) -> clamp(x, Int8),), 16, x, x, Int8)) == clamp.(x, Int8)
            fs = ((x, y) -> clamp(x, Int16),)
            @test agrees(on_lanes(fs, 16, x, x, Int16), fs, x, x)
            fs = ((x, y) -> x % Int16,)
            @test agrees(on_lanes(fs, 16, x, x, Int16), fs, x, x)
            # Limits of one function leave the low bits that another keeps in the same core alone.
            fs = ((x, y) -> clamp(x, Int16), (x, y) -> x % Int16)
            @test agrees(on_lanes(fs, 16, x, x, Int16), fs, x, x)
            x[1:2] .= (Int32(-16777216), Int32(16777215))
            @test only(on_lanes(((x, y) -> Vec{16, Float32}(x),), 16, x, x, Float32)) == Float32.(x)
            # And integers that a `Float32` does not hold, which round to the nearest.
            x[1:16] .= (16777217, 16777219, -16777217, 33554434, 33554438, 2147483583, 2147483584, -2147483521, 99999999, 123456789, -123456789, typemax(Int32), typemin(Int32), 33554433, 33554435, 1 << 30 + 65)
            @test only(on_lanes(((x, y) -> Vec{16, Float32}(x),), 16, x, x, Float32)) == Float32.(x)
        end

        @testset "scalar signs, shifts and comparisons" begin
            fs = (
                (x, y) -> -x, (x, y) -> abs(x), (x, y) -> copysign(x, y), (x, y) -> max(x, y), (x, y) -> min(x, y),
                (x, y) -> ifelse(x < y, x, 2y), (x, y) -> ifelse(x <= y, 2x, y), (x, y) -> muladd(x, y, x),
            )
            # Scalar float arithmetic is software routines that round correctly.
            x, y = c[1:16], d[1:16]
            got = on_core(fs, x, y)
            @test agrees(got[1:7], fs[1:7], x, y)
            @test isapprox(got[8], fs[8].(x, y); nans = true)
            x, y = BFloat16.(x), BFloat16.(y)
            fs = ((x, y) -> -x, (x, y) -> abs(x), (x, y) -> ifelse(x < y, x, y), (x, y) -> ifelse(x == y, x, -y))
            got = on_core(fs, x, y)
            @test agrees(got, fs, x, y)
            # Each alone in its loop: Peano makes calls of those that hold for a NaN.
            # The smallest number is subnormal as a `Float16`.
            values = [0, -0.0, 1, -1, 3.0e-6, Inf, -Inf, NaN]
            pairs = vec([(x, y) for x in values, y in values])
            for T in (Float16, BFloat16, Float32, Float64), f in ((x, y) -> ifelse(!(x < y), x, one(x)), (x, y) -> ifelse(x != y, y, one(x)), (x, y) -> ifelse(isinf(x), y, one(x)))
                x, y = T.(first.(pairs)), T.(last.(pairs))
                @test agrees(on_core((f,), x, y), (f,), x, y)
            end
            x, y = rand(rng, Int32, 16), rand(rng, Int32(0):Int32(40), 16)
            fs = (
                (x, y) -> -x, (x, y) -> abs(x), (x, y) -> flipsign(y, x), (x, y) -> x << (y % UInt32),
                (x, y) -> x >> (y % UInt32), (x, y) -> x >>> (y % UInt32), (x, y) -> xor(x << 3, x >> 5),
                (x, y) -> count_ones(x) % Int32 + leading_zeros(y) % Int32 + trailing_zeros(x) % Int32,
            )
            got = on_core(fs, x, y)
            @test agrees(got, fs, x, y)
        end
    end

    @testset "one core on the NPU" begin
        # Vector accesses at offsets that are multiples of a vector, beside others that aren't.
        @testset "vector accesses at any element" begin
            a, n = Float32.(1:256), Int32[12; zeros(Int32, 15)]
            o = run_on_npu(offset_accesses!, a, n, Tile{Float32, Tuple{256}})
            @test all(((i, j),) -> o[i] == a[j], offset_results(12))
        end

        @testset "cursors of views" begin
            a = Int32.(1:64)
            c = run_on_npu(moves_parts!, a, fill(Int32(3), 16), Tile{Int32, Tuple{64}})
            @test c == [zeros(Int32, 32); a[17:32]; a[49:64]]
            a = reshape(Int32.(1:128), 32, 4)
            @test run_on_npu(sums_columns!, a, fill(Int32(32), 16), Tile{Int32, Tuple{32}}) == vec(sum(a; dims = 2))
        end

        @testset "loops that carry pointers" begin
            a, b = reshape(Int32.(1:256), 64, 4), reshape(Int32.(1000 .+ 3 .* (1:256)), 64, 4)
            b[1, 1] = 3
            @test run_on_npu(walks_tiles!, a, b, Tile{Int32, Tuple{64, 8}}) == walked_tiles(a, b)
        end

        @testset "subtracting a widened vector" begin
            # Small integers: aligning either operand to the other drops no
            # bits, so the core's adder, which does not round correctly, is
            # exact. No difference is zero, which the adder gives as `+0.0`.
            a = Float32[3i - 20 for i in 1:16]
            b = BFloat16[7 - i for i in 1:16]
            c = run_on_npu(subtracts_widened!, a, b, Tile{Float32, Tuple{16}})
            @test c == a .- Float32.(b)
        end

        @testset "narrowing saturates and rounds halves upwards" begin
            a = Int32[-1000, -514, -513, -512, -6, -2, -1, 0, 1, 2, 5, 6, 506, 509, 510, 1000]
            a = repeat(a, 4)
            c = run_on_npu(narrows_one!, a, a, Tile{Int8, Tuple{64}})
            @test c == [shift_round_saturate(Int8, x, 2) for x in a]
            @test extrema(c) == (-128, 127)
            a = Int64[-2^40, -2^34 - 4, -262148, -262140, -12, -4, -3, 0, 3, 4, 12, 262140, 262148, 2^34 + 4, 2^40, typemax(Int64)]
            for T in (Int16, Int32)
                c = run_on_npu(narrows_wide!, a, a, Tile{T, Tuple{16}})
                @test c == [shift_round_saturate(T, x, 3) for x in a]
            end
        end

        @testset "`copysign` keeps every bit" begin
            bits(x::Vector{T}) where {T} = reinterpret(Base.uinttype(T), x)
            for (T, N) in ((Float16, 1), (BFloat16, 1), (Float32, 1), (Float64, 1), (Float32, 16), (BFloat16, 16), (BFloat16, 32))
                positive = T[0, 1, 1.5, Inf, NaN, floatmin(T), nextfloat(zero(T)), floatmax(T)]
                special = [positive; -positive]
                a, b = repeat(special; inner = 16), repeat(special; outer = 16)
                c = run_on_npu(CopiesSigns{N}(), a, b, Tile{T, Tuple{256}})
                # Not `copysign` of the host, which takes the sign from a `BFloat16` that is a `NaN`.
                sign = only(bits([T(-0.0)]))
                @test bits(c) == bits(a) .& ~sign .| bits(b) .& sign
            end
        end

        @testset "functions that keep the sign of a zero" begin
            fs, x = map(f -> (x, y) -> f(x), SIGN_KEEPING), [SMALL_FLOATS; SMALL_FLOATS]
            for (f, got) in zip(fs, on_lanes(fs, 16, x, x; stack_size = 20480))
                @test signbit.(got) == signbit.(f.(x, x))
            end
        end

        @testset "a narrowing without a shift leaves halves to the even" begin
            # The square of 1 + k/16 with an odd k below 6 is half way between
            # two `BFloat16`, at any power of two and with either sign.
            a = BFloat16[[s * (1 + k / 16) * 2.0^j for k in (1, 3, 5) for s in (1, -1) for j in 0:4]; 1.5; 3.0]
            b = Int32[-100, -64, -33, -6, -2, -1, 0, 1, 2, 5, 6, 50, 96, 100, 120, 3]
            c = run_on_npu(squares_and_narrows!, a, b, Tile{BFloat16, Tuple{48}}; stack_size = 4096)
            @test c[1:32] == BFloat16.(Float32.(a) .^ 2)
            @test c[33:48] == BFloat16.(b)
        end

        @testset "a shift of lanes leaves halves to the even and rounds down" begin
            a = BFloat16[[s * (1 + k / 16) * 2.0^j for k in (1, 3, 5) for s in (1, -1) for j in 0:4]; 1.5; 3.0]
            b = Int32[-101, -65, -33, -7, -3, -1, 0, 1, 2, 5, 7, 51, 97, 101, 121, 3]
            c = run_on_npu(squares_and_shifts!, a, b, Tile{BFloat16, Tuple{48}}; stack_size = 4096)
            @test c[1:32] == BFloat16.(Float32.(a) .^ 2)
            @test c[33:48] == BFloat16.(b .>> 1)
        end

        @testset "products keep their low bits next to a narrowing" begin
            a = Int16.(-3200:101:3163)
            b = Int32[-70000, -32769, -32768, -32767, -129, -1, 0, 1, 127, 128, 255, 32766, 32767, 32768, 65535, 70000]
            c = run_on_npu(squares_and_limits!, a, b, Tile{Int16, Tuple{80}}; stack_size = 4096)
            @test c[1:64] == a .* a
            @test c[65:80] == clamp.(b, Int16)
        end

        @testset "lanes keep their low bits beside lanes that are limited" begin
            limits = Int32[-70000, -32769, -32768, -32767, -129, -128, -1, 0, 1, 127, 128, 255, 32767, 32768, 65535, 70000]
            # Lanes of one, two and four registers, which are narrowed in different ways.
            for (N, S, T) in (
                    (16, Int32, Int16), (16, Int32, Int8), (32, Int16, Int8), (32, Int32, Int16), (32, Int32, Int8),
                    (64, Int16, Int8), (16, Int64, Int16), (64, Int32, Int8),
                )
                w, d = 8 * sizeof(S), 8 * sizeof(T)
                edges = S[typemin(S), typemax(S), S(1) << (w - 2), S(1) << (d - 1), -(S(1) << (d - 1)) - S(1), -1, 0, 1]
                x, y = [edges; rand(Xoshiro(N + d), S, 56)], repeat(limits, 4)
                fs = low_bits_and_limits(T)
                # Lanes are shifted, added and multiplied a whole register at a time.
                fs = N * w == 512 ? (fs..., map(k -> shifted_low_bits(T, Val(k)), (3, w - d - 1, w - d))...) : fs[1:2]
                @test on_lanes(fs, N, x, y, T) == [f.(x, y) for f in fs]
            end
        end

        @testset "narrowed lanes that are converted to floats" begin
            # Not the lanes from before the narrowing, as `aie-opt` gave.
            a = Int32[-1000, -514, -512, -6, -2, -1, 0, 1, 2, 5, 6, 504, 70000, 508, 1000, -40000]
            for how in (0, 2, :wrap)
                c = run_on_npu(NarrowedToFloat{how}(), a, a, Tile{BFloat16, Tuple{16}}; stack_size = 4096)
                @test c == BFloat16.(how === :wrap ? a .% Int16 : IRON.shift_round_saturate.(Int16, a, how))
            end
        end

        @testset "BFloat16 lanes at zeros, infinities and below floatmin" begin
            tiny = reinterpret.(BFloat16, UInt16[0x0001, 0x007f, 0x8001])
            x = BFloat16[0, -0.0, Inf, -Inf, NaN, tiny..., floatmin(BFloat16), floatmax(BFloat16), -floatmax(BFloat16), 1, -1, 0.5, 2, 4]
            fs = ((x, y) -> sqrt(x), (x, y) -> log(x), (x, y) -> tanh(x), (x, y) -> atan(x), (x, y) -> log1p(x))
            root, logarithm, tangent, angle, shifted = on_lanes(fs, 16, x, x; stack_size = 12288)
            bits(v) = reinterpret.(UInt16, v)
            host(f, lanes) = BFloat16.(f.(Float32.(x[lanes])))
            normal = [9, 10, 12, 14, 15, 16]
            # The root of a zero, of an infinity and of a number below `floatmin` is the operand.
            same = [1, 2, 3, 6, 7, 8]
            @test bits(root[same]) == bits(x[same])
            @test all(isnan, root[[4, 5, 11, 13]])
            @test root[normal] == host(sqrt, normal)
            @test logarithm[1:3] == BFloat16[-Inf, -Inf, Inf] && all(isnan, logarithm[[4, 5, 11, 13]])
            @test logarithm[normal] == host(log, normal)
            # Up to `floatmin` the hyperbolic tangent is a zero, of either sign.
            @test tangent[[3; 4; 10:16]] == host(tanh, [3; 4; 10:16]) && all(iszero, tangent[[1; 2; 6:9]])
            @test angle[[3; 4; 9:16]] == host(atan, [3; 4; 9:16]) && all(iszero, angle[[1, 2]])
            @test shifted[3] == Inf && shifted[13] == -Inf && isnan(shifted[4]) && all(iszero, shifted[[1, 2]])
        end

        # The core compiler converts no fewer than 16 lanes of 8 bits.
        @testset "8 lanes to and from 8 bits" begin
            signed8(x, y) = x % Int8
            unsigned8(x, y) = x % UInt8
            for (T, f, S) in ((Int16, signed8, Int8), (Int32, signed8, Int8), (UInt16, unsigned8, UInt8), (UInt32, unsigned8, UInt8))
                a = rand(Xoshiro(4), T, 64)
                @test only(on_lanes((f,), 8, a, a, S)) == f.(a, a)
            end
            wider(x, y) = x % Int32
            wide16(x, y) = x % Int16
            again(x, y) = (x % Int8) % Int32
            for (T, f, S) in ((Int8, wider, Int32), (UInt8, wider, Int32), (Int8, wide16, Int16), (UInt8, wide16, Int16), (Int32, again, Int32), (Int16, again, Int32))
                a = rand(Xoshiro(4), T, 64)
                @test only(on_lanes((f,), 8, a, a, S)) == f.(a, a)
            end
        end

        @testset "lanes without a sign that are widened" begin
            plain(::Type{S}) where {S} = (x, y) -> x % S
            narrowed(::Type{S}, ::Type{W}) where {S, W} = (x, y) -> (x % S) % W
            for (N, S, W) in ((8, UInt8, UInt32), (16, UInt8, UInt16), (16, UInt8, UInt32), (16, UInt16, UInt32), (32, UInt8, UInt16), (32, UInt16, UInt32), (64, UInt8, UInt16))
                a, b = rand(Xoshiro(5), S, 128), rand(Xoshiro(5), W, 128)
                @test only(on_lanes((plain(W),), N, a, a, W)) == a .% W
                @test only(on_lanes((narrowed(S, W),), N, b, b, W)) == (b .% S) .% W
            end
        end

        @testset "narrowed lanes that are widened again" begin
            # Not the lanes from before the narrowing, as `aie-opt` gave.
            values = Int32[2, -2, 6, -6, 200000, -200000, 131, -131, 510, -514, 32767, -32768, 32768, 127, -129, 0]
            narrow(x, T, how) = how === :clamp ? clamp(x, T) : how === :wrap ? x % T : IRON.shift_round_saturate(T, x, how)
            for (N, T, W) in ((16, Int16, Int32), (64, Int8, Int32), (32, Int8, Int16)), how in (2, :clamp, :wrap)
                a = repeat(values, N ÷ 16)
                c = run_on_npu(NarrowedAndWidened{N, T, W, how}(), a, a, Tile{W, Tuple{N}})
                @test c == [W(narrow(x, T, how)) for x in a]
            end
            # `Int16` lanes, which only wrap.
            a = repeat(Int16[1, -1, 127, 128, -128, -129, 300, -300], 4)
            @test run_on_npu(NarrowedAndWidened{32, Int8, Int16, :wrap}(), a, a, Tile{Int16, Tuple{32}}) == Int16.(a .% Int8)
        end

        @testset "BFloat16 lanes compare as numbers" begin
            # Signed zeros and NaNs among ordinary values.
            x = BFloat16[0.0, -0.0, -0.0, 0.0, -0.0, NaN, 1.0, NaN, -1.5, 2.0, 3.0, -3.0, 0.5, -0.0, 0.0, 7.0]
            y = BFloat16[-0.0, 0.0, -0.0, 0.0, 1.0, 1.0, NaN, NaN, -1.5, 3.0, 2.0, -2.0, 0.5, -1.0, -1.0, 7.0]
            for N in (16, 32)
                a, b = repeat(x, N ÷ 16), repeat(y, N ÷ 16)
                c = run_on_npu(orders!, a, b, Tile{BFloat16, Tuple{N}})
                @test c == BFloat16.(2 .* (a .< b) .+ (a .== b))
            end
        end

        @testset "right shifts of signed lanes" begin
            rng = Xoshiro(3)
            for (T, N) in ((Int8, 64), (Int16, 32), (Int32, 16))
                a, b = rand(rng, T, N), rand(rng, T, N)
                a[1:4] .= (typemin(T), typemax(T), T(-1), T(7))
                c = run_on_npu(shifts_right!, a, b, Tile{T, Tuple{N}})
                @test c == @. xor(a >> 3, b >> 1)
            end
        end

        @testset "lanes of Float16 are moved unchanged" begin
            # Zeros, numbers below `floatmin`, infinities, NaNs with their payloads, and others.
            bits = UInt16[0x0000, 0x8000, 0x0001, 0x03ff, 0x8001, 0x7c00, 0xfc00, 0x7c01, 0x7e00, 0xffff, 0x3c00, 0xbc00, 0x7bff, 0x0400, 0x1234, 0xabcd]
            a, b = [reverse(bits); bits], [bits; reverse(bits)]
            c = run_on_npu(moves_float16!, collect(reinterpret(Float16, a)), collect(reinterpret(Float16, b)), Tile{Float16, Tuple{32}})
            @test reinterpret(UInt16, c) == [bits; bits]
        end

        @testset "shifts of lanes by any count" begin
            rng = Xoshiro(4)
            for (T, N) in ((Int8, 64), (Int16, 32), (Int32, 16))
                w = T(8 * sizeof(T))
                a = rand(rng, T, N)
                a[1:4] .= (typemin(T), typemax(T), T(-1), T(7))
                for counts in ((2, 3, -1), (w, w, -w), (w - T(1), w - T(1), T(1) - w), (w + T(1), w + T(9), typemin(T)), (0, -3, 0))
                    b = zeros(T, N)
                    b[1:3] .= counts
                    c = run_on_npu(shifted_far!, a, b, Tile{T, Tuple{N, 8}})
                    @test c == [a .>> Int(w) a .>> (w + 8) a .<< Int(w) a .<< -1 a .>> -2 a .>> b[1] a .<< b[2] a .>> b[3]]
                end
            end
        end

        @testset "shifts of lanes without a sign by counts of the data" begin
            rng = Xoshiro(6)
            for (T, N) in ((UInt8, 64), (UInt16, 32), (UInt32, 16))
                w = T(8 * sizeof(T))
                a = [typemax(T); rand(rng, T, N - 1)]
                for counts in ((0, 1, 3), (w - T(1), w, w + T(1)), (2w, typemax(T) - T(1), typemax(T)))
                    b = zeros(T, N)
                    b[1:3] .= counts
                    c = run_on_npu(shifted_left!, a, b, Tile{T, Tuple{N, 3}})
                    @test c == [a .<< b[1] a .<< b[2] a .<< b[3]]
                end
            end
        end

        @testset "loops with bounds of the data" begin
            b = collect(Int32, 1:16) .^ 2
            for (m, n, x) in ((2, 16, 27), (5, 5, 1), (9, 3, 6))
                got = run_on_npu(sums_of_ranges!, Int32[m; n; x; 4:16], b, Tile{Int32, Tuple{16}})
                want = zeros(Int32, 16)
                sums_of_ranges!(Int32[m; n; x; 4:16], b, want)
                @test got[1:3] == want[1:3]
            end
        end

        @testset "functions of single numbers" begin
            x, y = FLOATS, reverse(FLOATS)
            @test agrees(on_core(FLOAT_FUNCTIONS, x, y), FLOAT_FUNCTIONS, x, y)
            for T in (Float16, Float32, BFloat16)
                x, y = T.(FLOATS), T.(reverse(FLOATS))
                @test agrees(on_core(CLASS_FUNCTIONS, x, y), CLASS_FUNCTIONS, x, y)
            end
            # The product and the sum are rounded one after the other, by software
            # routines that round correctly.
            local rng = Xoshiro(5)
            x, y = 100 .* randn(rng, Float32, 256), randn(rng, Float32, 256)
            @test only(on_core(((x, y) -> muladd(x, y, x),), x, y)) == x .* y .+ x
            x, y = BFloat16.(FLOATS), BFloat16.(reverse(FLOATS))
            fs = ((x, y) -> -x, (x, y) -> abs(x), (x, y) -> ifelse(x < y, x, y), (x, y) -> ifelse(x == y, x, -y))
            @test agrees(on_core(fs, x, y), fs, x, y)
            x, y = Float64.(FLOATS), Float64.(reverse(FLOATS))
            fs = ((x, y) -> -x, (x, y) -> abs(x), (x, y) -> ifelse(x < y, x, y))
            @test agrees(on_core(fs, x, y), fs, x, y)
            # Orders and signs of `Float16` and `BFloat16`, which a core computes as `Float32`.
            for T in (Float16, BFloat16)
                x, y = T.(ORDERED_FLOATS[1]), T.(ORDERED_FLOATS[2])
                fs = (
                    (x, y) -> ifelse(x < y, x, y), (x, y) -> ifelse(x <= y, x, -y), (x, y) -> max(x, y), (x, y) -> min(x, y),
                    (x, y) -> ifelse(cmp(x, y) < 0, x, y), (x, y) -> ifelse(isless(x, y), x, y), (x, y) -> sign(x),
                    (x, y) -> copysign(x, y),
                )
                T === BFloat16 && (fs = fs[[1, 2, 5, 6, 7, 8]])
                @test agrees(on_core(fs, x, y), fs, x, y)
            end
            x, y = INTEGERS, COUNTS
            @test agrees(on_core(INTEGER_FUNCTIONS, x, y), INTEGER_FUNCTIONS, x, y)
            x, y = INTEGERS, Float32.(COUNTS) .- 0.5f0
            @test agrees(on_core(INT_FUNCTIONS, x, y, Float32), INT_FUNCTIONS, x, y)
            for T in (Int8, Int16, Int32, UInt8, UInt16, UInt32)
                x, y = ORDERED_INTEGERS[1] .% T, ORDERED_INTEGERS[2] .% T
                @test agrees(on_core(ORDER_FUNCTIONS, x, y, Int32), ORDER_FUNCTIONS, x, y)
            end
            x, y = ORDERED_FLOATS
            @test agrees(on_core(ORDER_FUNCTIONS, x, y, Int32), ORDER_FUNCTIONS, x, y)
            x, y = INTEGERS, reverse(INTEGERS)
            @test agrees(on_core(BOOL_FUNCTIONS, x, y), BOOL_FUNCTIONS, x, y)
            # Quotients, of which `1 / x` is not an approximate inverse.
            x = Float32[[(k + 0.5f0) * 2.0f0^(k % 41 - 20) * (-1)^k for k in 1:56]; 7; 3; 2.0f9; 3.0f38; 1.0f-38; 10; 0.1; 49]
            y = Float32[[(k + 0.25f0) * 2.0f0^(20 - k % 41) * (-1)^(k ÷ 2) for k in 1:56]; 3; 7; 0.3; 1.0f-3; 5.0f37; 3; 1.0f-30; 7]
            fs = ((x, y) -> inv(x), (x, y) -> x^-1, (x, y) -> x^-2, (x, y) -> x / y)
            @test agrees(on_core(fs, x, y), fs, x, y)
            x, y = BFloat16.(x), BFloat16.(y)
            fs = ((x, y) -> inv(x), (x, y) -> x / y)
            @test agrees(on_core(fs, x, y), fs, x, y)
            # Correctly rounded, also where a `Float32` in between would round twice,
            # and past the largest `Float16`, 65504, where the next tie is 65520.
            top = Int32[65504 + d for d in (-1, 0, 1, 15, 16, 17)]
            for T in (Int8, UInt16, Int32, UInt32)
                x = rounded_integers(T)
                x = [x[1:max(1, end ÷ 512):end]; zeros(T, 512)][1:(T === Int32 ? 506 : 512)]
                T === Int32 && append!(x, top)
                fs = ((x, y) -> Float16(x),)
                @test agrees(on_core(fs, x, x, Float16), fs, x, x)
                fs = ((x, y) -> BFloat16(x),)
                @test agrees(on_core(fs, x, x, BFloat16), fs, x, x)
            end
            x = rounded_integers(Int32)[1:512]
            fs = ((x, y) -> Float16(Int(x) << 7 + Int(y)), (x, y) -> Float16(x > y))
            @test agrees(on_core(fs, x, reverse(x), Float16), fs, x, reverse(x))
            fs = ((x, y) -> BFloat16(Int(x) << 7 + Int(y)), (x, y) -> BFloat16(Int(x) << 31 + Int(y)), (x, y) -> BFloat16(x > y))
            @test agrees(on_core(fs, x, reverse(x), BFloat16), fs, x, reverse(x))
            fs = ((x, y) -> Float32(Int(x) << 7 + Int(y)), (x, y) -> Float32(Int(x) << 31 + Int(y)))
            @test agrees(on_core(fs, x, reverse(x), Float32), fs, x, reverse(x))
            x, y = BFloat16.(COUNTS), Float32.(INTEGERS)
            fs = (
                (x, y) -> Float32(Int(unsafe_trunc(Int32, x)) + 1), (x, y) -> Float32(unsafe_trunc(Int, x) + 1),
                (x, y) -> Float32(unsafe_trunc(Int, y)), (x, y) -> Float32(unsafe_trunc(Int, y * 4096.0f0) + 1),
                (x, y) -> Float32(unsafe_trunc(UInt64, abs(y) * 4096.0f0)),
                (x, y) -> Float32(unsafe_trunc(Int, y * 1073741824.0f0)), (x, y) -> Float32(unsafe_trunc(UInt64, abs(y) * 1073741824.0f0)),
            )
            @test agrees(on_core(fs, x, y, Float32), fs, x, y)
        end
    end

    @testset "launches of tile kernels" begin
        ramp(T, dims...) = reshape(T.(mod.(1:prod(dims), 101)), dims)
        like(x) = NPUArray{eltype(x)}(undef, size(x)...)
        quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)
        columns(x, n) = Float32.(cld.(axes(x, 2)', n))      # `nt.bid(1)` of each column
        (; scale!, add_shared!, plus_one!, turns!, narrow!, numbers!) = TileKernels
        tiles = nt.Constant((64, 16))

        # One design for arrays and grids of all sizes, also of 13 points, and for all values of a `Float32`.
        for (M, points) in ((256, 64), (64, 13), (192, 130)), s in (2.0f0, -0.5f0)
            x = ramp(Float32, M, 16 * points)
            y, held = like(x), NPUArray(x)
            quiet(() -> @npu grid = (points,) scale!(y, held, s, tiles))
            @test Array(y) == s .* x .+ columns(x, 16)
        end
        # Two axes, and a kernel that loads what it stores into.
        x = ramp(Int32, 64, 16 * 11)
        y = NPUArray(x)
        quiet(() -> @npu grid = (4, 11) plus_one!(y, y, nt.Constant((16, 16))))
        @test Array(y) == x .+ 1
        # Tiles that the cores of a column share.
        x, w = ramp(Float32, 128, 16 * 64), 3 .* ramp(Float32, 128, 16)
        y = like(x)
        quiet(() -> @npu grid = (64,) add_shared!(y, NPUArray(x), NPUArray(w), tiles))
        @test Array(y) == x .+ repeat(w, 1, 64)
        # Tiles that are smaller than an object of their stream, and tiles that move as their bits.
        x, w = ramp(Int32, 16, 64), Int32(7) .* ramp(Int32, 8, 64)
        y = like(x)
        quiet(() -> @npu grid = (8,) turns!(y, NPUArray(x), NPUArray(w), nt.Constant((16, 8))))
        @test Array(y) == [x[i, j] + w[8 * cld(i, 16) - 7, 8 * cld(j, 8) - 7] for i in axes(x, 1), j in axes(x, 2)]
        x, w = ramp(Int8, 16, 256), ramp(Float32, 16, 256) .- 50
        y = like(x)
        quiet(() -> @npu grid = (32,) narrow!(y, NPUArray(x), NPUArray(w), nt.Constant((16, 8))))
        @test Array(y) == [x[i, j] + (w[1, 8 * cld(j, 8) - 7] > 0) for i in axes(x, 1), j in axes(x, 2)]

        # Integers of several types, also in a tuple, of which one is known to the launch and two to the cores.
        x = ramp(Int32, 16, 64)
        for (first, n, on, u) in ((Int32(1), Int8(-5), true, 0xffff), (Int32(5), Int8(7), false, 0x0003), (Int32(1), 5, true, 0x0001))
            y = NPUArray(zero(x))
            quiet(() -> @npu grid = (4,) numbers!(y, NPUArray(x), first, (; n, on), u, nt.Constant((16, 8))))
            shift, wanted = 8 * (Int(first) - 1), zero(x)
            wanted[:, 1:32] .= x[:, shift .+ (1:32)] .+ (on ? Int32(n) : Int32(u))
            @test Array(y) == wanted
        end

        # Two programs on one design: a stage loads what the one before it has stored, and a kernel runs twice
        # with another number each time.
        x = ramp(Float32, 256, 1024)
        held, h, y = NPUArray(x), like(x), like(x)
        on(f, y, x, arguments...) = @tile grid = (size(x, 2) ÷ 16,) f(y, x, arguments..., tiles)
        twice!() = (on(scale!, h, held, 3.0f0); on(scale!, y, h, -1.0f0))
        mixed!() = (on(scale!, h, held, 2.0f0); on(add_shared!, y, h, held); :done)
        design = quiet(() -> nt.design(twice!, mixed!))
        @npu design = design twice!()
        once = 3 .* x .+ columns(x, 16)
        @test Array(h) == once && Array(y) == columns(x, 16) .- once
        @test (@npu design = design mixed!()) === :done
        once = 2 .* x .+ columns(x, 16)
        @test Array(y) == once .+ repeat(x[:, 1:16], 1, 64)
        other! = TileKernels.copy_columns!
        @test_throws "was not made for the tile kernel" @npu design = design grid = (64,) other!(y, h, tiles)

        # A kernel that is defined again is compiled again, and one that is not keeps its design.
        known = length(values(IRON.TILE_DESIGNS))
        for shift in (1, 2)
            kernel! = @eval again!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles) .+ Int32($shift)); nothing)
            x = ramp(Int32, 16, 64)
            y = like(x)
            quiet(() -> @invokelatest(IRON.npu_call(kernel!, (y, NPUArray(x), nt.Constant((16, 8))); grid = (8,))))
            @test Array(y) == x .+ shift
        end
        quiet(() -> @npu grid = (64,) scale!(h, held, 1.0f0, tiles))
        @test length(values(IRON.TILE_DESIGNS)) == known + 2
    end

    @testset "one core runs a tile kernel" begin
        arrays(T, dims...) = map(N -> nt.TileArray{T, N}, dims)
        planned(f, types...) = core_plan(IRON.tile_kernel(f, Tuple{types...}))
        compiled(plan, objects) = redirect_stdio(() -> IRON.compile(core_program(plan, objects)); stdout = devnull, stderr = devnull)
        # An object of `n` elements with the header, for a stream of `T`.
        function header(T, n, arguments...)
            words = reinterpret(T, header_words(arguments...))
            return [words; zeros(T, n - length(words))]
        end
        # A matrix as its tiles of `M` rows for `points` grid points, those of a point one after the other.
        in_tiles(a, M, points) = vec(permutedims(reshape(a, M, :, 4, points), (1, 3, 2, 4)))

        # Tiles that are used in their objects. An object for the header, and six tiles.
        plan = planned(TileKernels.scale!, arrays(Float32, 2, 2)..., Float32, typeof(nt.Constant((32, 4))))
        design = compiled(plan, (7, 1, 6))
        # Arrays of three columns of two tiles, and of two columns of three: one core program for both.
        integers(dims...) = Float32.(rand(-99:99, dims...))
        for (s, points, numbers) in ((0.5f0, 3, integers), (-3.0f0, 2, integers), (0.5f0, 3, (dims...) -> randn(Float32, dims...)))
            x = numbers(32 * 6 ÷ points, 4 * points)
            y = NPUArray{Float32}(undef, length(x))
            own = [header(Float32, 128, plan, points, (1 => size(x), 2 => size(x)), (3 => s,)); in_tiles(x, 32, points)]
            IRON.run!(design, NPUArray(own), y)
            added = repeat(Float32.(1:points); inner = 4)'
            want = in_tiles(x .* s .+ added, 32, points)
            if numbers === integers
                @test Array(y) == want
            else
                # The adder of a core rounds the smaller number to the last place of the larger one before it
                # adds them. Of 115200 such sums, 13% differ from the host's, by at most one unit in that place,
                # and a core program with `vload` and `vstore!` alone gives the same bits. The sum is then
                # rounded, which could make it two.
                @test all(abs.(Array(y) .- want) .<= 2 .* in_tiles(eps.(max.(abs.(x .* s), added)), 32, points))
            end
        end
        IRON.close_design!(design)

        # A tile that `ifelse` picks, for more grid points than a stream has objects: the next tiles arrive
        # while the core computes.
        M, points = 128, 8
        plan = planned(TileKernels.picked!, arrays(BFloat16, 2, 2, 2)..., Int, typeof(nt.Constant((M, 4))))
        design = compiled(plan, (1 + points, points, points))
        x, w = BFloat16.(rand(-4:4, M, 4points)), BFloat16.(rand(-4:4, M, 4))
        for n in (2, 3)
            own = [header(BFloat16, 4M, plan, points, (1 => size(x), 2 => size(x), 3 => size(w)), (4 => n,)); in_tiles(x, M, points)]
            y = NPUArray{BFloat16}(undef, length(x))
            IRON.run!(design, NPUArray(own), NPUArray(repeat(vec(w), points)), y)
            @test Array(y) == in_tiles((n > 2 ? x : repeat(w, 1, points)) .* 32, M, points)
        end
        IRON.close_design!(design)

        # Tiles that are copied, from two objects, in buffers that they share, in vectors of 32 and of 64 lanes.
        M, points, n = 64, 2, 3
        for T in (BFloat16, Int8)
            kernel = IRON.tile_kernel(TileKernels.bounded!, Tuple{arrays(T, 2, 2, 1, 2)..., Int, typeof(nt.Constant((M, 4)))})
            plan = IRON.core_plan(kernel, IRON.CoreStreams((T, T, T), (2M, 64, 4M)))
            @test length(plan.buffers) < length(plan.scratch) && !all(s -> s.bound, values(plan.stores))
            # The header, and for each point its column and two objects a tile. The row once for each point.
            design = compiled(plan, (1 + points * (1 + 2n), points, 2n * points))
            x, columns, row = T.(rand(-9:9, M * n, 4points)), T.(rand(-9:9, M, points)), T.(rand(-9:9, 1, 4))
            own = header(T, 2M, plan, points, (1 => (2M * n, 4points), 2 => size(x), 3 => (M * points,), 4 => (1, 4)), (5 => n,))
            want = T[]
            for j in 1:points
                tiles = [x[((i - 1) * M + 1):(i * M), (4j - 3):4j] for i in 1:n]
                append!(own, columns[:, j], zeros(T, M), vec.(tiles)...)
                foreach(t -> append!(want, in_tiles(TileKernels.bounded(t, columns[:, j], row), M, 1)), tiles)
            end
            y = NPUArray{T}(undef, length(want))
            IRON.run!(design, NPUArray(own), NPUArray(repeat([vec(row); zeros(T, 60)], points)), y)
            @test Array(y) == want
            IRON.close_design!(design)
        end
    end

    @testset "designs on the NPU" begin
        @testset "a memory tile that sends what it keeps" begin
            rng = Xoshiro(29)
            compiled = IRON.compile(kept_program(1024, 5); checkpoint = true)
            # Sent once by the host, twice up to 64 times, and every time beyond that or where it does not fit.
            # Then several in a row: some sent once with the one before, and with waits between them.
            for (K, times, wait) in (
                    (1024, 5, false), (1024, 32, false), (1024, 33, false), (1024, 63, false), (1024, 64, false), (1024, 65, false),
                    (4096, 40, false), (8192, 3, false), (1024, (4, 1, 1, 1, 1), false), (1024, (5, 1, 3, 7, 1, 2), true),
                )
                sequence = IRON.instructions(compiled, kept_program(K, times...; wait))
                x = rand(rng, Int8, 16, K * length(times))
                y = NPUArray(zeros(Int8, 16, K * sum(times)))
                IRON.run!(sequence, NPUArray(x), y)
                copies = map(enumerate(times)) do (i, n)
                    objects = eachslice(reshape(view(x, :, (i - 1) * K .+ (1:K)), 16, 32, :); dims = 3)
                    repeat(mapreduce(object -> vec(in_strips(object)), vcat, objects), n)
                end
                @test vec(Array(y)) == reduce(vcat, copies)
            end
            IRON.close_design!(compiled)
        end

        @testset "two links that keep what they send on one memory tile" begin
            rng = Xoshiro(31)
            compiled = IRON.compile(two_kept_program(1024, 5); checkpoint = true)
            for (K, times) in ((1024, 5), (2048, 7))
                sequence = IRON.instructions(compiled, two_kept_program(K, times))
                a, b = rand(rng, Int8, 16, K), rand(rng, Int8, 16, K)
                c = NPUArray(zeros(Int8, 16, K * times))
                IRON.run!(sequence, NPUArray(a), NPUArray(b), c)
                @test Array(c) == repeat(a .+ b, 1, times)
            end
            IRON.close_design!(compiled)
        end

        @testset "another sequence on a compiled design" begin
            rng = Xoshiro(23)
            compiled = IRON.compile(add_one_words_program(256); checkpoint = true)
            for n in (256, 1024, 4096)
                sequence = IRON.instructions(compiled, add_one_words_program(n))
                x = NPUArray(rand(rng, Int32(-100):Int32(100), n))
                y = NPUArray(zeros(Int32, n))
                IRON.run!(sequence, x, y)
                @test Array(y) == Array(x) .+ Int32(1)
            end
            # Closing the design releases the instruction buffers of its
            # sequences with its own, and a sequence opens it again.
            sequence = IRON.instructions(compiled, add_one_words_program(1024))
            x, y = NPUArray(rand(rng, Int32(-100):Int32(100), 1024)), NPUArray(zeros(Int32, 1024))
            IRON.run!(sequence, x, y)
            @test compiled.open !== nothing && haskey(compiled.open.instructions, sequence)
            IRON.close_design!(compiled)
            @test compiled.open === nothing
            fill!(y, 0)
            IRON.run!(sequence, x, y)
            @test Array(y) == Array(x) .+ Int32(1)
            @test length(compiled.open.instructions) == 1
            IRON.close_design!(compiled)
        end

        @testset "objects of pieces of two buffers" begin
            rng = Xoshiro(29)
            of_in, of_out = ObjectFifo{Words}("in"), ObjectFifo{Words}("out")
            rt = Runtime()
            start!(rt, Worker(add_one_words, [consumer(of_in), producer(of_out)]))
            # The first 100 words of an object are of one buffer and the other 156 of
            # the other.
            parts = [i => A -> view(A, :, j) for j in 1:4 for i in 1:2]
            fill!(rt, producer(of_in), parts)
            drain!(rt, consumer(of_out), 3)
            shapes = ((100, 4), (156, 4), (256, 4))
            compiled = IRON.compile(Program(npu2, rt, [Tile{Int32, Tuple{s...}} for s in shapes]))
            x, y = (rand(rng, Int32(-100):Int32(100), s) for s in shapes)
            z = NPUArray(zeros(Int32, 256, 4))
            IRON.run!(compiled, NPUArray(x), NPUArray(y), z)
            @test Array(z) == vcat(x, y) .+ Int32(1)
        end

        @testset "parts of an array on the host" begin
            compiled = IRON.compile(add_one_words_program(256))
            x, y = NPUArray(collect(Int32, 1:256)), NPUArray(zeros(Int32, 256))
            # What the host writes, the NPU reads, with no sync of the launch.
            IRON.on_host(data -> (data[1:2] .= -10; nothing), x)
            IRON.run!(compiled, x, y; sync = false)
            # What the NPU stored, the host reads.
            @test IRON.on_host(copy, y; write = false) == [-9; -9; 4:257]
            IRON.on_host(data -> (data[256] = 0; nothing), y)
            @test Array(y) == [-9; -9; 4:256; 0]
            # Nor does a write of a part undo what the NPU stored next to it, in the
            # cache line that the host has had since it read the array.
            for write! in (y -> (@allowscalar y[100] = 5), y -> copyto!(y, Int32[5]))
                for k in 1:10
                    fill!(x, k)
                    IRON.run!(compiled, x, y; sync = false)
                    @test all(==(k + 1), Array(y))
                    fill!(x, 1000 + k)
                    IRON.run!(compiled, x, y; sync = false)
                    write!(y)
                    @test count(==(1001 + k), Array(y)) == 255
                end
            end
        end

        @testset "a destination of the buffer of an operand" begin
            # The launch reads `q` as it stores, which gave a wrong product.
            rng = Xoshiro(7)
            Q = BFloat16.(rand(rng, -1:1, 64, 1024))
            S = BFloat16.((rand(rng, 1024, 1024) .< 0.01) .* rand(rng, (-1, 1), 1024, 1024))
            q, s = NPUArray(Q), NPUArray(S)
            @test_throws "cannot be one of its operands" @fuse reshape(q, 64, 1024) .= BFloat16.(q * s)
            d = NPUArray{BFloat16}(undef, 64, 1024)
            @fuse d .= BFloat16.(q * s)
            @test Array(q) == Q && Array(d) == BFloat16.(Float32.(Q) * Float32.(S))
        end

        @testset "numbers fused into products, and launches of one buffer" begin
            rng = Xoshiro(8)
            small(T, dims...) = T.(rand(rng, -2:2, dims...))
            A, B, V = small(BFloat16, 64, 128), small(BFloat16, 128, 64), small(BFloat16, 64)
            a, b, v = NPUArray(A), NPUArray(B), NPUArray(V)
            P = Float32.(A) * Float32.(B)
            c = NPUArray{Float32}(undef, 64, 64)
            @fuse c .= (a * b) .* BFloat16(0.5)
            @test Array(c) == P .* 0.5f0
            @fuse c .= max.(a * b .+ v, BFloat16(0.25))
            @test Array(c) == max.(P .+ Float32.(V), 0.25f0)
            W8, X8 = small(Int8, 64, 128), small(Int8, 128, 64)
            d8 = NPUArray{Int8}(undef, 64, 64)
            @fuse d8 .= shift_round_saturate.(Int8, NPUArray(W8) * NPUArray(X8) .+ Int32(-3), 1)
            @test Array(d8) == shift_round_saturate.(Int8, Int32.(W8) * Int32.(X8) .- Int32(3), 1)
            # Two products that store into one buffer through two arrays: the last wins.
            As, Bs = [small(BFloat16, 32, 64) for _ in 1:3], [small(BFloat16, 64, 64) for _ in 1:3]
            h, c = NPUArray{BFloat16}(undef, 32, 64), NPUArray{Float32}(undef, 32, 64)
            @fuse begin
                h .= BFloat16.(NPUArray(As[1]) * NPUArray(Bs[1]))
                mul!(c, NPUArray(As[2]), NPUArray(Bs[2]))
                reshape(c, 32, 64) .= NNlib.softmax(NPUArray(As[3]) * NPUArray(Bs[3]); dims = 1)
            end
            @test Array(c) ≈ NNlib.softmax(Float32.(As[3]) * Float32.(Bs[3]); dims = 1) rtol = 1.0e-2
            # A convolution whose weights are what the one before it stores.
            X1, W1, X2 = small(BFloat16, 9, 9, 1, 8), small(BFloat16, 5, 5, 1, 1), small(BFloat16, 9, 9, 1, 8)
            y1, y2 = NPUArray{BFloat16}(undef, 5, 5, 1, 8), NPUArray{Float32}(undef, 5, 5, 8, 8)
            x2 = NPUArray(X2)
            @fuse begin
                y1 .= BFloat16.(NNlib.conv(NPUArray(X1), NPUArray(W1)))
                y2 .= NNlib.conv(x2, y1)
            end
            Y1 = BFloat16.(NNlib.conv(Float32.(X1), Float32.(W1)))
            @test Array(y1) == Y1 && Array(y2) == NNlib.conv(Float32.(X2), Float32.(Y1))
        end
    end
end
