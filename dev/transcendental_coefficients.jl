# The coefficients of the polynomials in `src/device/transcendental.jl`:
#
#     julia dev/transcendental_coefficients.jl
#
# prints each set as the file has it, from the highest coefficient down, with
# its error before and after the coefficients are rounded, and compares it with
# the constants of that name in the file. It needs nothing but Julia.
#
# Method: the Remez exchange algorithm in BigFloat for the weighted minimax
# problem  min_p max_x |w(x) (p(x) - g(x))|  over polynomials p with the given
# powers of x. The reference points start at Chebyshev nodes; each round solves
# the linear system that makes the weighted error alternate with equal
# magnitude on them, and moves every point to the largest error of its sign
# change interval, found on a dense grid and refined by golden section. The
# weight is 1/|f| of the function that is finally computed, so the bound is on
# the relative error. The coefficient of the highest power is rounded to a
# BFloat16, which the code multiplies by in one limb, and the others are fitted
# again and rounded to Float32. The bounds that are documented come from
# running the code, not from here.
setprecision(BigFloat, 256)

evalp(c, powers, x) = sum(c[j] * x^powers[j] for j in eachindex(c))

function remez(g, w, powers, a, b; rounds = 40, grid = 4000)
    n = length(powers)
    a, b = big(a), big(b)
    xs = [(a + b) / 2 - (b - a) / 2 * cos(big(pi) * k / n) for k in 0:n]
    c, E = zeros(BigFloat, n), big(0.0)
    err(x) = w(x) * (evalp(c, powers, x) - g(x))
    for _ in 1:rounds
        A = [j <= n ? xs[i]^powers[j] : (-1)^i / w(xs[i]) for i in 1:(n + 1), j in 1:(n + 1)]
        sol = A \ [g(x) for x in xs]
        c, E = sol[1:n], abs(sol[end])
        # Extrema of the error between its sign changes.
        ts = [a + (b - a) * big(k) / grid for k in 0:grid]
        es = err.(ts)
        cuts = [1; [k for k in 2:length(ts) if sign(es[k]) != sign(es[k - 1]) && es[k] != 0]; length(ts) + 1]
        ext = BigFloat[]
        for s in 1:(length(cuts) - 1)
            seg = cuts[s]:(cuts[s + 1] - 1)
            k = seg[argmax(abs.(es[seg]))]
            lo, hi = ts[max(k - 1, 1)], ts[min(k + 1, length(ts))]
            for _ in 1:60
                m1, m2 = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
                abs(err(m1)) > abs(err(m2)) ? (hi = m2) : (lo = m1)
            end
            push!(ext, (lo + hi) / 2)
        end
        length(ext) < n + 1 && break
        # Keep n + 1 consecutive extrema that hold the largest one.
        if length(ext) > n + 1
            k = argmax(abs.(err.(ext)))
            start = clamp(k - n ÷ 2, 1, length(ext) - n)
            ext = ext[start:(start + n)]
        end
        worst = maximum(abs.(err.(ext)))
        xs = ext
        worst / E - 1 < 1.0e-6 && break
    end
    ts = [a + (b - a) * big(k) / (4 * grid) for k in 0:(4 * grid)]
    return c, Float64(maximum(abs.(err.(ts))))
end

# The BFloat16 nearest to `x`, as a BigFloat: 8 significant bits.
function bf16(x)
    x == 0 && return big(0.0)
    e = floor(Int, log2(abs(x)))
    return round(x / big(2.0)^(e - 7)) * big(2.0)^(e - 7)
end

# The same fit with the coefficient of the highest power a BFloat16, which the
# code multiplies by in one limb: it is rounded and the others are fitted again.
function remez_top(g, w, powers, a, b; kwargs...)
    c, _ = remez(g, w, powers, a, b; kwargs...)
    top = bf16(c[end])
    rest, e = remez(x -> g(x) - top * x^powers[end], w, powers[1:(end - 1)], a, b; kwargs...)
    return [rest; top], e
end
bits16(x) = "0x" * string(reinterpret(UInt32, Float32(x)) >> 16; base = 16, pad = 4)

# erf by its series; BigFloat has none in Base.
function erf_big(x)
    term, total, n = x, x, 0
    while abs(term) > big(2.0)^-240 * abs(total)
        n += 1
        term *= -x^2 / n
        total += term / (2n + 1)
    end
    return 2 / sqrt(big(pi)) * total
end

const SOURCE = read(joinpath(@__DIR__, "..", "src", "device", "transcendental.jl"), String)

# The value of the constant `name` of the source, which is a literal.
function constant(name)
    at = findfirst("const $name = ", SOURCE)
    at === nothing && error("the source has no constant $name")
    return Core.eval(Main, Meta.parse(SOURCE, last(at) + 1)[1])
end

# Fit, print as the source has it, and compare with its constants `top`, the
# bits of the highest coefficient, and `poly`, the others from the highest down.
# `as_rounded` is `g` with the constants in it that the source has rounded.
function fitted(top, poly, g, w, degree, a, b; as_rounded = g)
    c, e = remez_top(g, w, 0:degree, a, b)
    first, rest = parse(UInt16, bits16(c[end])), Tuple(reverse(Float32.(c[1:(end - 1)])))
    # The error with the coefficients as the source has them, rounded to `Float32`.
    rounded = [big.(Float32.(c[1:(end - 1)])); c[end]]
    points = [big(a) + (big(b) - big(a)) * big(k) / 16000 for k in 0:16000]
    left = Float64(maximum(abs(w(t) * (evalp(rounded, 0:degree, t) - as_rounded(t))) for t in points))
    same = constant(top) == first && constant(poly) == rest
    println(top, ", ", poly, ": error ", round(e; sigdigits = 3), ", and ", round(left; sigdigits = 3), " as rounded; ", same ? "the source has these" : "THE SOURCE HAS OTHERS")
    println("  0x", string(first; base = 16, pad = 4), "\n  (", join(repr.(rest), ", "), ")")
    return same
end

# A weight that is zero at zero leaves the system singular, so the intervals
# in z = x^2 start just above it.
const R = (sqrt(big(0.5)) - 1, sqrt(big(2.0)) - 1)
log_g(r) = abs(r) < big(1.0e-30) ? big(-0.5) : (log1p(r) - r) / r^2
log_w(r) = abs(r) < big(1.0e-30) ? big(0.0) : abs(r^2 / log1p(r))
const HALF = big(0.5) + big(2.0)^-10
const SIN_Z = (big(pi) / 2 * (1 + big(1) / 32))^2
# The polynomials of `BFloat16` lanes are in `t`, the distance to about the middle of the interval.
const TANH_MIDDLE, TANH_END = big(5.0), big(3.484375)^2
tanh_g(t) = t == -TANH_MIDDLE ? big(1.0) : tanh(sqrt(t + TANH_MIDDLE)) / sqrt(t + TANH_MIDDLE)
logistic_g(t) = 1 / (1 + exp(-(t + 3)))
gelu_g(t) = 1 / (1 + big(2.0)^-(t + 4))
const ATAN_Z = (1 + big(2.0)^-10)^2
const ERF_C0 = 2 / sqrt(big(pi))
const ERF_MIDDLE, ERF_HALF = big(2.3), big(1.3)

all_found = all(
    [
        # log(1 + r) = r + r^2 u(r), relative to log(1 + r).
        fitted("LOG_TOP", "LOG_POLY", log_g, log_w, 5, R...),
        # The same for `BFloat16` lanes.
        fitted("SHORT_LOG_TOP", "SHORT_LOG_POLY", log_g, log_w, 3, R...),
        # tanh(x) / x with x^2 = t + 5, for |x| <= 3.484375, relative.
        fitted("SHORT_TANH_TOP", "SHORT_TANH_POLY", tanh_g, t -> 1 / tanh_g(t), 7, -TANH_MIDDLE, TANH_END - TANH_MIDDLE),
        # 1 / (1 + exp(-(t + 3))) for 0 <= t + 3 <= 7, and 1 / (1 + 2^-(t + 4)) for 0 <= t + 4 <= 10, relative.
        fitted("SHORT_LOGISTIC_TOP", "SHORT_LOGISTIC_POLY", logistic_g, t -> 1 / logistic_g(t), 6, big(-3.0), big(4.0)),
        fitted("SHORT_GELU_TOP", "SHORT_GELU_POLY", gelu_g, t -> 1 / gelu_g(t), 6, big(-4.0), big(6.0)),
        # 2^f - 1 = f q(f) for |f| <= 1/2, relative to 2^f - 1.
        fitted(
            "EXPM1_TOP", "EXPM1_POLY", f -> abs(f) < big(1.0e-30) ? log(big(2.0)) : (big(2.0)^f - 1) / f,
            f -> abs(f) < big(1.0e-30) ? 1 / log(big(2.0)) : abs(f / (big(2.0)^f - 1)), 5, -HALF, HALF,
        ),
        # sin(f) = f + f z s(z) with z = f^2, for |f| <= pi/2 and a little more, relative to sin(f).
        fitted(
            "SIN_TOP", "SIN_POLY", z -> (sin(sqrt(z)) - sqrt(z)) / (sqrt(z) * z),
            z -> sqrt(z) * z / sin(sqrt(z)), 3, SIN_Z / 2^20, SIN_Z,
        ),
        # erf(x) = x (c0 + z p(z)) with z = x^2 and c0 = 2 / sqrt(pi), for |x| <= 1, relative to erf(x).
        fitted(
            "ERF_NEAR_TOP", "ERF_NEAR", z -> (erf_big(sqrt(z)) / sqrt(z) - ERF_C0) / z,
            z -> sqrt(z) * z / erf_big(sqrt(z)), 4, big(1.0) / 2^20, big(1.0);
            as_rounded = z -> (erf_big(sqrt(z)) / sqrt(z) - Float32(ERF_C0)) / z,
        ),
        # erf(2.3 + v) for 1 <= 2.3 + v <= 3.6, absolute.
        fitted(
            "ERF_FAR_TOP", "ERF_FAR", v -> erf_big(ERF_MIDDLE + v), v -> big(1.0), 10, -ERF_HALF, ERF_HALF;
            as_rounded = v -> erf_big(Float32(ERF_MIDDLE) + v),
        ),
        # atan(w) = w + w z p(z) with z = w^2, for 0 <= w <= 1 and a little more, relative to atan(w).
        fitted(
            "ATAN_TOP", "ATAN_POLY", z -> (atan(sqrt(z)) - sqrt(z)) / (sqrt(z) * z),
            z -> sqrt(z) * z / atan(sqrt(z)), 6, ATAN_Z / 2^20, ATAN_Z,
        ),
    ]
)
slope = constant("ERF_SLOPE") == Float32(ERF_C0)
println("ERF_SLOPE = ", Float32(ERF_C0), slope ? "; the source has it" : "; THE SOURCE HAS ANOTHER")
exit(all_found && slope ? 0 : 1)
