# The coefficients of the polynomials in `src/device/transcendental.jl` and
# `transcendental_bf16.jl`:
#
#     julia --project=dev -e 'using Pkg; Pkg.instantiate()'
#     julia --project=dev dev/transcendental_coefficients.jl
#
# prints each set as the files have it, from the lowest coefficient up, with its
# error before and after the coefficients are rounded, and compares it with the
# constants of that name there.
#
# Remez.jl fits them in BigFloat, so that the largest `w(x) * abs(p(x) - g(x))` is the least.
# The weight `w` is 1/|f| of the function that is finally computed, so the bound is on
# the relative error. The coefficient of the highest power is rounded to a `BFloat16`,
# which the code multiplies by in one limb, and the others are fitted again and rounded
# to `Float32`. The bounds that are documented come from running the code, not from here.
using Remez: ratfn_minimax
using SpecialFunctions: erf

setprecision(BigFloat, 256)

fit(g, w, degree, a, b) = ratfn_minimax(g, (big(a), big(b)), degree, 0, (x, _) -> w(x))[[1, 3]]

# The same fit with a `BFloat16`, which has 8 significant bits, as the coefficient of the highest power.
function fit_top(g, w, degree, a, b)
    top = round(last(first(fit(g, w, degree, a, b))); sigdigits = 8, base = 2)
    rest, e = fit(x -> g(x) - top * x^degree, w, degree - 1, a, b)
    return [rest; top], e
end

const SOURCE = join(read(joinpath(@__DIR__, "..", "src", "device", file), String) for file in ("transcendental.jl", "transcendental_bf16.jl"))

# The value of the constant `name` of the source, which is a literal.
function constant(name)
    at = findfirst("const $name = ", SOURCE)
    at === nothing && error("the source has no constant $name")
    return Core.eval(Main, Meta.parse(SOURCE, last(at) + 1)[1])
end

# Fit, print as the source has it, and compare with its constant `name`, the
# coefficients from the lowest up. `as_rounded` is `g` with the constants in it
# that the source has rounded.
function fitted(name, g, w, degree, a, b; as_rounded = g)
    c, e = fit_top(g, w, degree, a, b)
    poly = Tuple(Float32.(c))
    points = [big(a) + (big(b) - big(a)) * big(k) / 16000 for k in 0:16000]
    left = Float64(maximum(abs(w(t) * (evalpoly(t, big.(poly)) - as_rounded(t))) for t in points))
    same = constant(name) == poly
    println(name, ": error ", round(Float64(e); sigdigits = 3), ", and ", round(left; sigdigits = 3), " as rounded; ", same ? "the source has these" : "THE SOURCE HAS OTHERS")
    println("  (", join(repr.(poly), ", "), ")")
    return same
end

# The fit divides by the weight, so where that is zero at zero the interval in z = x^2
# starts just above it.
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
sinpi_g(z) = z == 0 ? big(pi) : sinpi(sqrt(z)) / sqrt(z)
const ATAN_Z = (1 + big(2.0)^-10)^2
const ERF_C0 = 2 / sqrt(big(pi))
const ERF_MIDDLE, ERF_HALF = big(2.3), big(1.3)

all_found = all(
    [
        # log(1 + r) = r + r^2 u(r), relative to log(1 + r).
        fitted("LOG_POLY", log_g, log_w, 5, R...),
        # The same for `BFloat16` lanes.
        fitted("SHORT_LOG_POLY", log_g, log_w, 3, R...),
        # tanh(x) / x with x^2 = t + 5, for |x| <= 3.484375, relative.
        fitted("SHORT_TANH_POLY", tanh_g, t -> 1 / tanh_g(t), 7, -TANH_MIDDLE, TANH_END - TANH_MIDDLE),
        # 1 / (1 + exp(-(t + 3))) for 0 <= t + 3 <= 7, and 1 / (1 + 2^-(t + 4)) for 0 <= t + 4 <= 10, relative.
        fitted("SHORT_LOGISTIC_POLY", logistic_g, t -> 1 / logistic_g(t), 6, big(-3.0), big(4.0)),
        fitted("SHORT_GELU_POLY", gelu_g, t -> 1 / gelu_g(t), 6, big(-4.0), big(6.0)),
        # sin(pi f) / f with z = f^2, for |f| <= 1/2, relative.
        fitted("SHORT_SINPI_POLY", sinpi_g, z -> 1 / sinpi_g(z), 2, big(0.0), big(0.25)),
        # 2^f - 1 = f q(f) for |f| <= 1/2, relative to 2^f - 1.
        fitted(
            "EXPM1_POLY", f -> abs(f) < big(1.0e-30) ? log(big(2.0)) : (big(2.0)^f - 1) / f,
            f -> abs(f) < big(1.0e-30) ? 1 / log(big(2.0)) : abs(f / (big(2.0)^f - 1)), 5, -HALF, HALF,
        ),
        # sin(f) = f + f z s(z) with z = f^2, for |f| <= pi/2 and a little more, relative to sin(f).
        fitted(
            "SIN_POLY", z -> (sin(sqrt(z)) - sqrt(z)) / (sqrt(z) * z),
            z -> sqrt(z) * z / sin(sqrt(z)), 3, SIN_Z / 2^20, SIN_Z,
        ),
        # erf(x) = x (c0 + z p(z)) with z = x^2 and c0 = 2 / sqrt(pi), for |x| <= 1, relative to erf(x).
        fitted(
            "ERF_NEAR", z -> (erf(sqrt(z)) / sqrt(z) - ERF_C0) / z,
            z -> sqrt(z) * z / erf(sqrt(z)), 4, big(1.0) / 2^20, big(1.0);
            as_rounded = z -> (erf(sqrt(z)) / sqrt(z) - Float32(ERF_C0)) / z,
        ),
        # erf(2.3 + v) for 1 <= 2.3 + v <= 3.6, absolute.
        fitted(
            "ERF_FAR", v -> erf(ERF_MIDDLE + v), v -> big(1.0), 10, -ERF_HALF, ERF_HALF;
            as_rounded = v -> erf(Float32(ERF_MIDDLE) + v),
        ),
        # atan(w) = w + w z p(z) with z = w^2, for 0 <= w <= 1 and a little more, relative to atan(w).
        fitted(
            "ATAN_POLY", z -> (atan(sqrt(z)) - sqrt(z)) / (sqrt(z) * z),
            z -> sqrt(z) * z / atan(sqrt(z)), 6, ATAN_Z / 2^20, ATAN_Z,
        ),
    ]
)
slope = constant("ERF_SLOPE") == Float32(ERF_C0)
println("ERF_SLOPE = ", Float32(ERF_C0), slope ? "; the source has it" : "; THE SOURCE HAS ANOTHER")
exit(all_found && slope ? 0 : 1)
