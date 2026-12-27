# The functions of numbers that a `Vec` has for its lanes (`src/device/elementwise.jl`),
# as the MLIR they are lowered to. `npu.jl` runs them.

using IRON: inverse_sqrt, logistic
import NNlib, SpecialFunctions

# A kernel that stores `F` of the `N` lanes of `T` at the start of its first tile.
struct Lanewise{F, T, N} end
(::Lanewise{F, T, N})(a, o) where {F, T, N} = vstore!(F.instance(vload(Vec{N, T}, a, 1)), o, 1)

# The MLIR of that kernel for the function `f`, which captures nothing.
function lanewise(f, ::Type{T}, N::Int, ::Type{O} = T) where {T, O}
    return lower(Lanewise{typeof(f), T, N}(), Tuple{Tile{T, Tuple{64}}, Tile{O, Tuple{64}}})
end

# A kernel that stores `F` of the first element of its first tile.
struct Elementwise{F} end
(::Elementwise{F})(a, o) where {F} = (o[1] = F.instance(a[1]); nothing)
elementwise(f, ::Type{T}, ::Type{O} = T) where {T, O} =
    lower(Elementwise{typeof(f)}(), Tuple{Tile{T, Tuple{16}}, Tile{O, Tuple{16}}})

@testset "functions of the lanes of a vector" begin
    @testset "powers are products" begin
        # A square is one product: eight multiply-accumulates of `Float32` lanes.
        for f in (x -> x^2, abs2, x -> x * x)
            @test count("vector.fma", lanewise(f, Float32, 16)) == 8
        end
        @test count("vector.fma", lanewise(x -> x^3, Float32, 16)) == 16
        @test count("vector.fma", lanewise(x -> x^8, Float32, 16)) == 24
        @test count("arith.mulf", lanewise(x -> x^5, BFloat16, 32)) == 3
        @test !occursin("fma", lanewise(x -> x^0, Float32, 16))
        # A negative power is a reciprocal, which integers do not have.
        @test occursin("vector.fma", lanewise(x -> x^-2, Float32, 16))
        @test_throws "`^` with the negative integer -1 does not compile for Int32 lanes" lanewise(x -> x^-1, Int32, 16)
        @test_throws "`^` has no method for (Vec{16, Float32}, Rational{Int64})" lanewise(x -> x^(1 // 2), Float32, 16)
        # A power that is a constant of the kernel is known as a literal is.
        @test count("vector.fma", lanewise(x -> x^(2 + 1), Float32, 16)) == 16
    end

    @testset "integer products" begin
        # The converter leaves these vectors' product alone while an addition uses
        # it, and has no lowering for it otherwise.
        for (T, N) in ((Int8, 32), (Int16, 32), (Int32, 16), (UInt32, 16), (Int32, 32))
            ir = lanewise(x -> x * x, T, N)
            @test count("arith.muli", ir) == 1 && count("arith.addi", ir) == 2 && count("arith.subi", ir) == 1
        end
        for (T, N) in ((Int8, 64), (Int16, 64), (Int16, 16))
            ir = lanewise(x -> x * x, T, N)
            @test count("arith.muli", ir) == 1 && !occursin("arith.addi", ir)
        end
        @test count("arith.muli", lanewise(x -> x^3, Int32, 16)) == 2
    end

    @testset "a kernel that always throws" begin
        @test_throws "always throws: `cbrt` has no method for (Vec{16, Float32})" lanewise(cbrt, Float32, 16)
        @test_throws "always throws: `exp10` has no method for (Vec{32, BFloat16})" lanewise(x -> exp10(x) + x, BFloat16, 32)
    end

    @testset "signs" begin
        for (T, N) in ((Float32, 16), (BFloat16, 16), (BFloat16, 32))
            @test occursin(Regex("arith\\.negf .*vector<$(N)x"), lanewise(-, T, N))
        end
        # A magnitude orders the bits of a lane and of its negation; nothing here
        # is an operation on the sign bit, which the core compiler cannot compile.
        for f in (abs, x -> copysign(x, x + 1), sign)
            ir = lanewise(f, Float32, 16)
            @test !occursin("arith.andi", ir) && !occursin("arith.xori", ir) && !occursin("arith.ori", ir)
        end
        @test occursin(r"arith\.maxsi .*vector<16xi32>", lanewise(abs, Float32, 16))
        @test occursin(r"arith\.maxsi .*vector<32xi16>", lanewise(abs, BFloat16, 32))
        @test occursin(r"arith\.cmpf olt, .*vector<32xbf16>", lanewise(sign, BFloat16, 32))
        @test_throws "`-` does not compile for Vec{8, Float32}" lanewise(-, Float32, 8)

        @test occursin("arith.maxsi", lanewise(abs, Int32, 16)) && occursin("arith.subi", lanewise(-, Int32, 16))
        ir = lanewise(sign, Int16, 32)
        @test occursin("arith.maxsi", ir) && occursin("arith.minsi", ir)
        @test !occursin("arith.", replace(lanewise(abs, UInt16, 32), "arith.constant" => ""))
        @test_throws "`abs` does not compile for Vec{16, Int16}" lanewise(abs, Int16, 16)
        @test_throws "`sign` does not compile for Vec{8, Int32}" lanewise(sign, Int32, 8)
    end

    @testset "comparisons and `ifelse`" begin
        ir = lanewise(x -> ifelse(x <= Int32(3), -x, ifelse(x != Int32(9), x, x + x)), Int32, 16)
        @test occursin("arith.cmpi sle", ir) && occursin("arith.cmpi ne", ir) && count("arith.select", ir) == 2
        # A number is compared in the lanes' type, and `>` is `<` the other way.
        ir = lanewise(x -> ifelse(x > 1, x, 2), BFloat16, 32)
        @test occursin(r"arith\.cmpf olt, .*vector<32xbf16>", ir)
        @test occursin("arith.cmpf ole", lanewise(x -> ifelse(x >= 1, x, 2), BFloat16, 16))
        # `Float32` lanes compare as integers and select as bits.
        ir = lanewise(x -> ifelse(x < 0.5f0, x * 0.1f0, x), Float32, 16)
        @test occursin(r"arith\.cmpi slt, .*vector<16xi32>", ir) && !occursin("arith.cmpf", ir)
        @test occursin(r"arith\.select .*vector<16xi32>", ir)
        @test_throws "`!=` does not compile for BFloat16 lanes" lanewise(x -> ifelse(x != 1, x, -x), BFloat16, 32)
        @test_throws "`vle` does not compile for Vec{64, Int8}" lanewise(x -> ifelse(x <= Int8(1), x, -x), Int8, 64)
        # Numbers promote as on the host: an `Int` makes the lanes 64 bits wide.
        @test_throws "Vec{16, Int64}" lanewise(x -> ifelse(x <= 3, x, x), Int32, 16)

        ir = lanewise(x -> clamp(x, -1, 0.5f0), Float32, 16)
        @test occursin("arith.maxsi", ir) && occursin("arith.minsi", ir)
        ir = lanewise(x -> clamp(x, Int16(-9), Int16(9)), Int16, 32)
        @test occursin("arith.maxsi", ir) && occursin("arith.minsi", ir)
    end

    @testset "integer lanes of other types" begin
        @test occursin("aievec.srs", lanewise(x -> clamp(x, Int8), Int32, 64, Int8))
        @test occursin("aievec.srs", lanewise(x -> clamp(x, Int16), Int32, 16, Int16))
        @test_throws "`vsrs` does not compile from Vec{32, Int16} to Vec{32, Int8}" lanewise(x -> clamp(x, Int8), Int16, 32, Int8)
        @test_throws "`max` and `min` do not compile for Vec{64, Int32}" lanewise(x -> clamp(x, Int32(-100), Int32(100)), Int32, 64)
        @test_throws "`vsrs` does not compile from Vec{8, Int32} to Vec{8, Int16}" lanewise(x -> clamp(x, Int16), Int32, 8, Int16)
        @test occursin(r"arith\.trunci .*to vector<16xi16>", lanewise(x -> x % Int16, Int32, 16, Int16))
        # Narrowed lanes that are widened again are not what they were before.
        # `aie-opt` takes the sign extension of an `aievec.srs` or a truncation
        # for the wide lanes, so their complement is widened instead.
        for ir in (
                lanewise(x -> Vec{16, Int32}(clamp(x, Int16)), Int32, 16),
                lanewise(x -> Vec{16, Int32}(vsrs(Vec{16, Int16}, x, Int32(3))), Int32, 16),
                lanewise(x -> Vec{16, Int32}(x % Int16), Int32, 16),
            )
            @test count("arith.xori", ir) == 2 && count("arith.extsi", ir) == 1
        end
        @test !occursin("arith.xori", lanewise(x -> Vec{16, Int32}(x), Int16, 16, Int32))
        @test occursin(r"arith\.extsi .*to vector<16xi32>", lanewise(x -> x % UInt32, Int16, 16, UInt32))
        ir = lanewise(x -> xor(~x & 0x0f, 1) | Int8(2), Int16, 32)
        @test all(occursin(ir), ("arith.xori", "arith.andi", "arith.ori"))
    end

    @testset "float and integer lanes convert" begin
        @test occursin(r"arith\.fptosi .*to vector<16xi32>", lanewise(x -> Vec{16, Int32}(x), Float32, 16, Int32))
        @test occursin(r"arith\.sitofp .*to vector<16xf32>", lanewise(x -> Vec{16, Float32}(x), Int32, 16, Float32))
        @test occursin(r"arith\.fptosi .*to vector<32xi16>", lanewise(x -> trunc(Int16, x), BFloat16, 32, Int16))
        @test occursin(r"arith\.sitofp .*to vector<32xbf16>", lanewise(x -> Vec{32, BFloat16}(x), Int16, 32, BFloat16))
        @test occursin("arith.fptosi", lanewise(x -> round(Int32, x), Float32, 16, Int32))
        @test occursin("arith.fptosi", lanewise(x -> floor(Int32, x), Float32, 16, Int32))
        @test_throws "cannot convert Vec{16, BFloat16} to Vec{16, Int32}" lanewise(x -> Vec{16, Int32}(x), BFloat16, 16, Int32)
        @test_throws "`vstore!` of a Vec{16, Float32} into a tile of BFloat16" lanewise(x -> clamp(x, -1, 0.5f0), BFloat16, 16)
        @test_throws "cannot convert Vec{32, Int32} to Vec{32, Float32}" lanewise(x -> Vec{32, Float32}(x), Int32, 32, Float32)
    end

    @testset "rounding" begin
        # No rounding operation is emitted: the adder rounds.
        for f in (round, floor, ceil, trunc, x -> round(x, RoundDown))
            ir = lanewise(f, Float32, 16)
            @test occursin("arith.addf", ir) && occursin("arith.subf", ir) && !occursin("math.", ir)
        end
        @test occursin("arith.truncf", lanewise(round, BFloat16, 16))
        @test_throws "`floor` of BFloat16 lanes is computed as Float32, 16 lanes at a time" lanewise(floor, BFloat16, 32)
    end

    @testset "roots, reciprocals and exponentials" begin
        @test count("math.rsqrt", lanewise(inverse_sqrt, Float32, 16)) == 1
        ir = lanewise(sqrt, Float32, 16)
        @test count("math.rsqrt", ir) == 1 && count("vector.fma", ir) == 8 && count("arith.select", ir) == 2
        @test count("vector.fma", lanewise(sqrt, BFloat16, 16)) == 2
        @test_throws "`inverse_sqrt` does not compile for Vec{8, Float32}" lanewise(inverse_sqrt, Float32, 8)
        @test_throws "`sqrt` of BFloat16 lanes is computed as Float32" lanewise(sqrt, BFloat16, 32)
        # A quotient by a number is one product, and by lanes two more for each
        # step of the reciprocal.
        @test count("vector.fma", lanewise(x -> x / 3, Float32, 16)) == 8
        @test occursin("vector.fma", lanewise(x -> x / (x + 1), BFloat16, 16))
        # Functions this large are inlined into the kernel like any other.
        for f in (exp2, tanh, logistic, x -> x * logistic(x), x -> evalpoly(x, (0.5f0, -1.0f0, 0.25f0)))
            @test occursin("vector.fma", lanewise(f, Float32, 16))
        end
        @test occursin("arith.truncf", lanewise(tanh, BFloat16, 16))
        @test_throws "`tanh` of BFloat16 lanes is computed as Float32" lanewise(tanh, BFloat16, 32)
        # `muladd` of plain `Float32` lanes is the product that starts from its
        # third operand.
        @test count("vector.fma", lanewise(x -> muladd(x, x, 1), Float32, 16)) == 8
        @test count("vector.fma", lanewise(x -> fma(2, x, x), Float32, 16)) == 8
        @test logistic(0.0f0) == 0.5f0 && inverse_sqrt(4.0f0) == 0.5f0
    end
end

# The functions of `src/device/transcendental.jl`, by what they are made of.
const LOGARITHMS = (log, log2, log10, log1p, expm1)
const SINES = (sin, cos, tan, sinpi, cospi, x -> +(sincos(x)...))
const ERROR_FUNCTIONS = (IRON.erf, IRON.erfc, SpecialFunctions.erf, SpecialFunctions.erfc)
const POWERS = (x -> x^x, x -> x^abs(x))
const INVERSES = (sinh, cosh, asinh, acosh, atanh, atan, x -> atan(x, x + 1), asin, acos)
# NNlib's activations that are made of them: those with a method for lanes of
# their own, and some of those that NNlib's own code gives.
const ACTIVATIONS = (
    NNlib.softplus, NNlib.mish, NNlib.gelu_tanh, NNlib.gelu_erf, NNlib.swish, NNlib.elu, NNlib.selu,
    NNlib.logσ, NNlib.logcosh, NNlib.celu, NNlib.lisht, NNlib.tanhshrink,
)

@testset "logarithms, sines and their relatives" begin
    for f in (LOGARITHMS..., SINES..., ERROR_FUNCTIONS..., POWERS..., INVERSES..., ACTIVATIONS...)
        # Products of limbs for `Float32` lanes; `BFloat16` lanes are computed as
        # `Float32` and rounded,
        # or in one limb.
        @test occursin("vector.fma", lanewise(f, Float32, 16))
        @test occursin("arith.truncf", lanewise(f, BFloat16, 16))
        # A single number is computed as a lane and read from the vector: no call
        # of a routine is left.
        for T in (Float32, BFloat16)
            ir = elementwise(f, T)
            @test occursin("vector.fma", ir) && occursin("vector.reduction", ir) && !occursin("call", ir)
        end
    end
    # Functions that a single number already had are computed as lanes too.
    for f in (exp, exp2, tanh, sqrt, logistic, NNlib.σ)
        @test occursin("vector.reduction", elementwise(f, Float32))
    end
    # A power with a float that is a number, of either operand.
    for f in (x -> x^2.5f0, x -> x^0.5, x -> 2^x, x -> 1.5f0^x), T in (Float32, BFloat16)
        @test occursin("vector.fma", lanewise(f, T, 16))
    end
    @test_throws "`log` of BFloat16 lanes is computed as Float32" lanewise(log, BFloat16, 32)
    @test_throws "`atan` of BFloat16 lanes is computed as Float32" lanewise(atan, BFloat16, 32)
    # `exp`, `exp2` and `log` of 16 `BFloat16` lanes multiply one limb with one.
    for f in (exp, exp2, log)
        @test count("vector.fma", lanewise(f, BFloat16, 16)) <= 8 < count("vector.fma", lanewise(f, Float32, 16))
    end

    # On the host `IRON.erf` is the same polynomials in `Float64`.
    for x in (-4.0, -1.2, -0.3, 0.0, 1.0e-9, 0.5, 0.999, 1.0, 1.7, 3.5, 3.7, Inf)
        @test isapprox(IRON.erf(x), SpecialFunctions.erf(x); atol = 2.0e-6, rtol = 2.0e-6)
        @test isapprox(IRON.erfc(x), SpecialFunctions.erfc(x); atol = 2.0e-6)
    end
    @test IRON.erf(0.5f0) isa Float32 && IRON.erf(1) isa Float64 && IRON.erf(-Inf) == -1
    # Not above one where the second polynomial is, by its error.
    @test all(x -> abs(IRON.erf(x)) <= 1 && 0 <= IRON.erfc(x) <= 2, -3.7:0.001:3.7)
end

@testset "scalar signs, shifts and comparisons" begin
    # The sign of a float is its highest bit.
    @test occursin(r"arith\.xori .*i32", elementwise(-, Float32))
    @test occursin(r"arith\.andi .*i32", elementwise(abs, Float32))
    @test occursin(r"arith\.xori .*i16", elementwise(-, BFloat16))
    ir = elementwise(x -> copysign(x, x - 1), Float32)
    @test occursin("arith.andi", ir) && occursin("arith.ori", ir)
    @test occursin("arith.cmpf olt", elementwise(x -> ifelse(x < 1.0f0, x, 2x), Float32))
    @test occursin("arith.cmpf ole", elementwise(x -> ifelse(x <= 1.0f0, x, 2x), Float32))
    @test occursin("arith.cmpf oeq", elementwise(x -> ifelse(x != 1.0f0, x, 2x), Float32))
    ir = elementwise(x -> max(x, 1.0f0) + min(x, 2.0f0), Float32)
    @test occursin("arith.cmpf", ir) && occursin("arith.select", ir)
    ir = elementwise(x -> muladd(x, x, x), Float32)
    @test occursin("arith.mulf", ir) && occursin("arith.addf", ir)

    @test occursin("arith.subi", elementwise(-, Int32))
    @test occursin("arith.shrsi", elementwise(abs, Int32))
    @test occursin("arith.shli", elementwise(x -> x << 3, Int32))
    @test occursin("arith.shrsi", elementwise(x -> x >> 3, Int16))
    @test occursin("arith.shrui", elementwise(x -> x >>> 3, UInt32))
    # A count that is not a literal may be the width or more, which MLIR leaves
    # undefined.
    ir = elementwise(x -> x << (x % UInt32), Int32)
    @test occursin("arith.shli", ir) && occursin("arith.cmpi ult", ir) && occursin("arith.select", ir)
    @test !occursin("arith.shli", elementwise(x -> x << 40, Int32))
    @test occursin("math.ctpop", elementwise(x -> count_ones(x) % Int32, Int32))
    @test occursin("math.ctlz", elementwise(x -> leading_zeros(x) % Int32, Int32))
    @test occursin("math.cttz", elementwise(x -> trailing_zeros(x) % Int32, Int32))
end
