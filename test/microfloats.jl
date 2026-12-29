# Tests for floats of 8 bits and fewer: their formats, packed storage and MX
# blocks. None of them needs an NPU.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

# A 7-bit microfloat, for packed storage with a single spare bit per byte.
Microfloats.@microfloat Float7_E3M3FN exponent = 3 significand = 3 nonfinite = Microfloats.FiniteOnly

# FP8 operands converted one element at a time, which a microfloat cannot be.
function matmul_fp8!(
        a::Tile{F, Tuple{M, K}}, b::Tile{F, Tuple{K, N}}, c::Tile{Float32, Tuple{M, N}}
    ) where {F, M, K, N}
    for i in 1:M, j in 1:N
        acc = zero(Float32)
        for k in 1:K
            acc += Float32(a[i, k]) * Float32(b[k, j])
        end
        c[i, j] = acc
    end
    return nothing
end

# Every microfloat type of the two packages.
const MICROFLOATS = Type[
    Microfloats.Float8_E5M2, Microfloats.Float8_E4M3, Microfloats.Float8_E3M4,
    Microfloats.Float8_E4M3FN, Microfloats.Float8_E8M0FNU, Microfloats.Float8_E5M3FNU,
    Microfloats.Float6_E2M3FN, Microfloats.Float6_E3M2FN, Microfloats.Float4_E2M1FN,
    DLFP8Types.Float8_E4M3FN, DLFP8Types.Float8_E5M2,
    DLFP8Types.Float8_E4M3FNUZ, DLFP8Types.Float8_E5M2FNUZ,
]

# A byte-sized float whose format reaches past BFloat16's largest value.
primitive type TooLarge <: AbstractFloat 8 end
IRON.mlir_eltype(ctx::IR.Context, ::Type{TooLarge}) = IRON.mlir_eltype(ctx, Int8)
IRON.microfloat_format(::Type{TooLarge}) =
    IRON.MicrofloatFormat(; exponent = 7, significand = 0, bias = -100, nonfinite = :none)

isnan_bits(u::UInt16) = (u & 0x7fff) > 0x7f80
isnan_bits(u::UInt32) = (u & 0x7fffffff) > 0x7f800000

# The BFloat16 bits IRON's decoder gives the code in byte `c`, computed on the host.
decoded_bits(format, c::UInt8) =
    reinterpret(UInt16, IRON.bf16_bits(format, Int16(reinterpret(Int8, c))))

@testset "microfloat formats" begin
    ctx = context()
    MF = IRON.MicrofloatFormat
    @test IRON.microfloat_format(Float32) === nothing
    @test IRON.microfloat_format(Float8_E4M3FN) === MF{1, 4, 3, 7, :nan_all_ones}()
    @test IRON.microfloat_format(Float8_E5M2) === MF{1, 5, 2, 15, :ieee}()
    @test IRON.microfloat_format(DLFP8Types.Float8_E4M3FNUZ) ===
        MF{1, 4, 3, 8, :nan_negative_zero}()
    @test IRON.microfloat_format(Microfloats.Float8_E8M0FNU) ===
        MF{0, 8, 0, 127, :nan_all_ones}()
    @test IRON.microfloat_format(Microfloats.Float6_E3M2FN) === MF{1, 3, 2, 3, :none}()

    @testset "$F" for F in MICROFLOATS
        format = IRON.microfloat_format(F)
        S, E, M = typeof(format).parameters
        @test IRON.check_bf16_subset(format) === nothing

        # LLVM has no float under 16 bits: a tile is bytes, decoded in the kernel.
        @test string(IRON.mlir_eltype(ctx, F)) == "i8"
        @test IRON.bitwidth(F) == 8

        # The decoder agrees with the package's own conversion on every byte.
        # That conversion is to Float32; the half of it BFloat16 lacks being
        # zero is what makes the format a subset of BFloat16.
        want = [reinterpret(UInt32, Float32(reinterpret(F, c))) for c in 0x00:0xff]
        @test all(u -> isnan_bits(u) || iszero(u % UInt16), want)
        got = [decoded_bits(format, c) for c in 0x00:0xff]
        @test all(zip(got, want)) do (g, w)
            isnan_bits(w) ? isnan_bits(g) : UInt32(g) << 16 == w
        end

        ir = lower(Tuple{Tile{F, Tuple{64}}, Tile{BFloat16, Tuple{64}}}) do a, o
            for i in 1:32:64
                vstore!(Vec{32, BFloat16}(vload(Vec{32, F}, a, i)), o, i)
            end
        end
        @test occursin("memref<64xi8>", ir)
        # Bytes widen to 16-bit lanes, are rearranged with integer operations
        # and reinterpreted: no float conversion is involved.
        @test occursin(r"vector\.load .*, vector<32xi8>", ir)
        @test count("arith.extsi", ir) == 1
        @test occursin(r"arith\.extsi .*: vector<32xi8> to vector<32xi16>", ir)
        @test count("arith.bitcast", ir) == 1
        @test occursin(r"arith\.bitcast .*: vector<32xi16> to vector<32xbf16>", ir)
        @test !occursin("arith.extf", ir)
        @test !occursin(r"arith\.muli .*vector", ir)
        # One minimum per class of subnormals and a select for zero, or a select
        # for the smallest code of a format without significand bits, and one
        # for the non-finite codes of a format that has them. The sign of a
        # code that fills its byte is the top bit of the widened lane; one
        # further down is selected on rather than shifted up.
        nonfinite = typeof(format).parameters[5] === :none ? 0 : 1
        far_sign = S == 1 && E + M < 7 ? 1 : 0
        # A class whose formula can pass 2^15 is selected by a comparison.
        classes = IRON.classes_fit(format) ? 0 : M
        @test count("arith.select", ir) == 1 + nonfinite + far_sign + classes
        @test count("arith.minsi", ir) == M - classes

        # Nothing else converts: not one element, not another lane count, not
        # to another float type, and not to the microfloat.
        @test_throws "has no scalar conversion" lower(
            matmul_fp8!, Tuple{
                Tile{F, Tuple{2, 2}}, Tile{F, Tuple{2, 2}}, Tile{Float32, Tuple{2, 2}},
            }
        )
        @test_throws "its only conversion is from a `Vec{32}`" lower(
            (a, o) -> vstore!(vconvert(Vec{16, BFloat16}, vload(Vec{16, F}, a, 1)), o, 1),
            Tuple{Tile{F, Tuple{64}}, Tile{BFloat16, Tuple{64}}},
        )
        @test_throws "its only conversion is" lower(
            (a, o) -> vstore!(Vec{32, Float16}(vload(Vec{32, F}, a, 1)), o, 1),
            Tuple{Tile{F, Tuple{64}}, Tile{Float16, Tuple{64}}},
        )
        @test_throws "nothing converts to it" lower(
            (a, o) -> vstore!(Vec{32, F}(vload(Vec{32, BFloat16}, a, 1)), o, 1),
            Tuple{Tile{BFloat16, Tuple{64}}, Tile{F, Tuple{64}}},
        )
    end

    @testset "formats outside the packages" begin
        # Subnormals that are subnormal in BFloat16 too, down to its smallest.
        format = MF(; exponent = 4, significand = 3, bias = 127, nonfinite = :none)
        @test IRON.check_bf16_subset(format) === nothing
        for c in 0x00:0xff
            e, m = (c >> 3) & 0x0f, c & 0x07
            value = e == 0 ? m / 8 * 2.0^(1 - 127) : (1 + m / 8) * 2.0^(e - 127)
            want = reinterpret(UInt32, Float32(c >> 7 == 1 ? -value : value))
            @test UInt32(decoded_bits(format, c)) << 16 == want
        end

        # A format that is not a subset of BFloat16 is rejected, not approximated.
        @test_throws "below BFloat16's" IRON.check_bf16_subset(
            MF(; exponent = 4, significand = 3, bias = 128, nonfinite = :none)
        )
        @test_throws "BFloat16 ends below 2^128" IRON.check_bf16_subset(
            MF(; sign = 0, exponent = 8, significand = 0, nonfinite = :none)
        )
        @test_throws "does not fit the byte" IRON.check_bf16_subset(
            MF(; exponent = 5, significand = 3, nonfinite = :ieee)
        )
        @test_throws "cannot be decoded to BFloat16: it reaches 2^227" lower(
            (a, o) -> vstore!(Vec{32, BFloat16}(vload(Vec{32, TooLarge}, a, 1)), o, 1),
            Tuple{Tile{TooLarge, Tuple{64}}, Tile{BFloat16, Tuple{64}}},
        )
    end
end

@testset "packed microfloats" begin
    F4, F6a, F6b = Microfloats.Float4_E2M1FN, Microfloats.Float6_E2M3FN, Microfloats.Float6_E3M2FN
    raw(x) = Microfloats.raw_bits(x)
    code(F, c) = Microfloats.from_raw_bits(F, UInt8(c))
    byte(p, i...) = reinterpret(UInt8, parent(p)[i...])

    @test packed_size(F4, 128, 3) == (64, 3)
    @test packed_size(F6a, (256, 3)) == (192, 3)
    @test_throws "groups of 64 codes" packed_size(F4, 96)
    @test_throws "groups of 128 codes" packed_size(F6b, 64, 2)
    @test_throws "fills its byte" packed_size(Float8_E5M2, 64)
    @test_throws "is not a microfloat" packed_size(Float32, 64)
    @test_throws "groups of 96 bytes" PackedArray(zeros(Packed{F6a}, 64))
    @test string(IRON.mlir_eltype(context(), Packed{F4})) == "i8"

    @test packed_size(Float7_E3M3FN, 256) == (224,)
    @testset "$F" for F in (F4, F6a, F6b, Float7_E3M3FN)
        bits = Microfloats.bitwidth(F)
        group = 32 * IRON.codes_per_unit(bits)
        # Every code in every position of a group, in two columns.
        A = [code(F, (i + 5j) % 2^bits) for i in 1:(group * 2^bits), j in 1:2]
        p = pack(A)
        @test p isa PackedArray{F, 2}
        @test size(p) == size(A)
        @test size(parent(p)) == packed_size(F, size(A))
        @test raw.(unpack(p)) == raw.(A)
        @test raw.(unpack(parent(p))) == raw.(A)
        @test raw.(PackedArray(parent(p))) == raw.(A)
        # Writing one code leaves the others alone.
        q = pack(A)
        q[group + 3, 2] = code(F, 2^bits - 1)
        q[group + 35, 2] = code(F, 0)
        B = copy(A)
        B[group + 3, 2] = code(F, 2^bits - 1)
        B[group + 35, 2] = code(F, 0)
        @test raw.(q) == raw.(B)

        # The decoder takes a code from where it is packed: above the spare bits
        # of a sign-extended byte, whatever those bits hold.
        format = IRON.microfloat_format(F)
        spare = 8 - bits
        @test all(
            decoded_bits(format, UInt8(c)) == reinterpret(
                UInt16, IRON.bf16_bits(
                    format, Int16(reinterpret(Int8, UInt8(c << spare | junk))), Val(spare)
                )
            )
                for c in 0:(2^bits - 1), junk in 0:(2^spare - 1)
        )
        # So it does with the sign read from the top of the lane, where the
        # sign extension of the byte has put a copy.
        @test all(
            decoded_bits(format, UInt8(c)) == reinterpret(
                UInt16, IRON.bf16_bits(
                    format, Int16(reinterpret(Int8, UInt8(c << spare | junk))), Val(spare),
                    IRON.extended_sign(7),
                )
            )
                for c in 0:(2^bits - 1), junk in 0:(2^spare - 1)
        )
    end

    # Two 4-bit codes to a byte: code j low, code j + 32 high.
    p = pack([code(F4, (i * 7) % 16) for i in 1:64])
    @test all(byte(p, j) == raw(p[j]) | raw(p[j + 32]) << 4 for j in 1:32)
    # Four 6-bit codes to three bytes: codes j + 32, j + 64 and j + 96 in the
    # upper bits of bytes j, j + 32 and j + 64, and code j in the bits below.
    p = pack([code(F6a, (i * 11) % 64) for i in 1:128])
    @test all(byte(p, j + 32m) >> 2 == raw(p[j + 32(m + 1)]) for j in 1:32, m in 0:2)
    @test all(
        raw(p[j]) == byte(p, j) & 0x03 | (byte(p, j + 32) & 0x03) << 2 |
            (byte(p, j + 64) & 0x03) << 4 for j in 1:32
    )

    ir = lower(Tuple{Tile{Packed{F4}, Tuple{64}}, Tile{BFloat16, Tuple{128}}}) do a, o
        for g in 0:1
            vstore!(vunpack(Vec{32, BFloat16}, a, 1, 32g + 1), o, 64g + 1)
            vstore!(vunpack(Vec{32, BFloat16}, a, 2, 32g + 1), o, 64g + 33)
        end
    end
    @test occursin("memref<64xi8>", ir)
    @test count("vector.load", ir) == 2
    @test count("arith.bitcast", ir) == 2
    # The decoder shifts left only.
    @test !occursin("arith.shr", ir)
    @test !occursin("scf.if", ir)

    ir = lower(Tuple{Tile{Packed{F6b}, Tuple{96, 2}}, Tile{BFloat16, Tuple{128, 2}}}) do a, o
        for q in 1:2
            vstore!(vunpack(Vec{32, BFloat16}, a, 1, 1, q), o, 1, q)
            vstore!(vunpack(Vec{32, BFloat16}, a, 2, 1, q), o, 33, q)
            vstore!(vunpack(Vec{32, BFloat16}, a, 3, 1, q), o, 65, q)
            vstore!(vunpack(Vec{32, BFloat16}, a, 4, 1, q), o, 97, q)
        end
    end
    @test occursin("memref<2x96xi8>", ir)
    # The first run gathers its code from all three byte vectors.
    @test count("vector.load", ir) == 6
    @test count("arith.bitcast", ir) == 4
    @test !occursin("arith.shr", ir)

    # Eight 7-bit codes to seven bytes: the first run gathers a bit from each.
    ir = lower(Tuple{Tile{Packed{Float7_E3M3FN}, Tuple{224}}, Tile{BFloat16, Tuple{256}}}) do a, o
        vstore!(vunpack(Vec{32, BFloat16}, a, 1, 1), o, 1)
        vstore!(vunpack(Vec{32, BFloat16}, a, 8, 1), o, 225)
    end
    @test count("vector.load", ir) == 8
    @test count("arith.bitcast", ir) == 2

    O = Tile{BFloat16, Tuple{64}}
    first_run(a, o) = vstore!(vunpack(Vec{32, BFloat16}, a, 1, 1), o, 1)
    @test_throws "named by a literal from 1 to 2, not 3" lower(
        (a, o) -> vstore!(vunpack(Vec{32, BFloat16}, a, 3, 1), o, 1),
        Tuple{Tile{Packed{F4}, Tuple{64}}, O},
    )
    @test_throws "unpack to Vec{32, BFloat16}" lower(
        (a, o) -> vstore!(vunpack(Vec{16, BFloat16}, a, 1, 1), o, 1),
        Tuple{Tile{Packed{F4}, Tuple{64}}, O},
    )
    @test_throws "not a multiple of the 96 bytes" lower(first_run, Tuple{Tile{Packed{F6a}, Tuple{64}}, O})
    @test_throws "fills its byte" lower(first_run, Tuple{Tile{Packed{Float8_E5M2}, Tuple{64}}, O})
    @test_throws "is not a tile of `Packed` codes" lower(first_run, Tuple{Tile{F4, Tuple{64}}, O})
    # A group starts on a vector boundary.
    @test_throws "starts at element offset 16" lower(
        (a, o) -> vstore!(vunpack(Vec{32, BFloat16}, a, 1, 17), o, 1),
        Tuple{Tile{Packed{F4}, Tuple{64}}, Tile{BFloat16, Tuple{64}}},
    )
end

@testset "matrices in block floating point" begin
    bytes(x) = Int.(reinterpret(Int8, vec(parent(x))[1:9]))
    # A matrix whose first group is `x`.
    group(x...) = (v = zeros(Float32, 8, 16); v[1:length(x), 1] .= x; BFP16Array(v; dims = 1))
    # The exponent is that of the largest, and the others are multiples of 1/64 of it.
    @test bytes(group(1, -0.5, 1 / 64, 0)) == [127, 64, -32, 1, 0, 0, 0, 0, 0]
    # Halves go to even, and what rounds up past 127 takes the next exponent.
    @test bytes(group(1, 1 / 128, 3 / 128, -5 / 128, 7 / 128)) == [127, 64, 0, 2, -2, 4, 0, 0, 0]
    @test bytes(group(1.9921875, 1)) == [-128, 64, 32, 0, 0, 0, 0, 0, 0]
    @test bytes(group(-1.9921875, 1)) == [127, -128, 64, 0, 0, 0, 0, 0, 0]
    # An outlier takes the others with it, and only those of its group.
    x = group(1000, 1, 3, 100)
    @test x[1:4, 1] == [1000, 0, 0, 96] && x isa AbstractMatrix{Float32}
    @test all(iszero, group(1.0f-40, -0.0f0))
    for v in (Inf32, -Inf32, NaN32, floatmax(BFloat16), reinterpret(Float32, 0x7fff0000))
        x = group(1, v)
        @test all(isnan, x[:, 1]) && all(iszero, x[:, 2:16])
    end
    # The mantissas reach -128, so the most negative number keeps its exponent.
    x = group(2.0f0^125, -floatmax(BFloat16))
    @test bytes(x) == [-2, 16, -128, 0, 0, 0, 0, 0, 0] && x[1:3, 1] == [2.0f0^125, -Inf32, 0]

    # Every number is within half a unit of its group, and is where it was.
    values = randn(Xoshiro(1), Float32, 32, 48)
    for (D, v) in ((1, values), (2, permutedims(values)))
        x = BFP16Array(v; dims = D)
        @test size(x) == size(v) && size(parent(x)) == (144 * size(v, D) ÷ 8, size(v, 3 - D) ÷ 16)
        peak = repeat(maximum(abs, reshape(D == 1 ? x : permutedims(x), 8, :); dims = 1); inner = (8, 1))
        off = reshape(abs.(D == 1 ? x .- v : permutedims(x .- v)), 8, :)
        @test all(off .<= 2.0f0 .^ exponent.(peak) ./ 128)
        # Rounded numbers stay as they are, but for a group with the mantissa -128:
        # that is a power of two, which takes the next exponent.
        @test BFP16Array(x; dims = D) == x && BFP16Array(parent(x)) == x
        @test typeof(x) === typeof(BFP16Array{D}(v))
    end
    @test BFP16Array(permutedims(values); dims = 2) == permutedims(BFP16Array(values; dims = 1))

    @test_throws "a multiple of 8 numbers along dimension 2 and a multiple of 16" BFP16Array(zeros(8, 8); dims = 2)
    @test_throws "a multiple of 8 numbers along dimension 1" BFP16Array(zeros(12, 16); dims = 1)
    @test_throws "along dimension 1 or 2, not 3" BFP16Array(zeros(8, 16); dims = 3)
    @test_throws MethodError BFP16Array(zeros(16); dims = 1)
    @test_throws "pairs of blocks of 144 bytes" BFP16Array(zeros(IRON.BFP16{1}, 72, 1))
    @test_throws BoundsError group(1)[9, 1]
end

@testset "MX blocks" begin
    ELEMENTS = (
        Microfloats.Float8_E4M3FN, Microfloats.Float8_E5M2, Float8_E4M3FN, Float8_E5M2,
        Microfloats.Float6_E2M3FN, Microfloats.Float6_E3M2FN, Microfloats.Float4_E2M1FN,
        Int8,
    )
    byte(mx, i...) = reinterpret(UInt8, parent(mx)[i...])

    @test mx_size(Float8_E5M2, 2048, 3) == (2112, 3)
    @test mx_size(Microfloats.Float6_E3M2FN, 1024) == (800,)
    @test mx_size(Microfloats.Float4_E2M1FN, (1024, 2)) == (544, 2)
    @test mx_size(Int8, 1024) == (1056,)
    @test_throws "superblocks of 1024 values" mx_size(Float8_E5M2, 512)
    @test_throws "neither a microfloat nor Int8" mx_size(Float32, 1024)
    @test_throws "zero or normal numbers in BFloat16" mx_size(Microfloats.Float8_E8M0FNU, 1024)
    @test_throws "superblocks of 544 bytes" MXArray(zeros(MX{Microfloats.Float4_E2M1FN}, 1024))
    @test string(IRON.mlir_eltype(context(), MX{Float8_E5M2})) == "i8"

    # The value of an element under a scale, by the rules of the specification.
    @test IRON.mx_value(0x7f, Float8_E5M2(1.5f0)) === 1.5f0
    @test IRON.mx_value(0x82, Float8_E5M2(-1.5f0)) === -12.0f0
    @test IRON.mx_value(0x00, Float8_E5M2(1.0f0)) === ldexp(1.0f0, -127)
    @test IRON.mx_value(0xff, Float8_E5M2(1.0f0)) === NaN32
    @test IRON.mx_value(0x10, Float8_E5M2(Inf32)) === Inf32
    @test isnan(IRON.mx_value(0x10, Float8_E5M2(NaN32)))
    @test IRON.mx_value(0xfe, Float8_E5M2(4.0f0)) === Inf32
    @test IRON.mx_value(0x00, Float8_E5M2(-0.0f0)) === -0.0f0

    # What a kernel makes of a value: the BFloat16 it is, infinity beyond the
    # largest, and zero for a nonzero value below the smallest normal number.
    function decoded(v::Float32)
        u = reinterpret(UInt32, v)
        isnan(v) && return 0x7fc0
        (v != 0 && abs(v) < floatmin(Float32)) && return UInt16((u >> 16) & 0x8000)
        iszero(u % UInt16) || error("MX value $v is not a BFloat16")
        return (u >> 16) % UInt16
    end

    @testset "$F" for F in ELEMENTS
        format = IRON.check_mx(F)
        bits = IRON.code_bits(format)
        ncodes = 2^bits
        element(c) = IRON.from_code_byte(F, UInt8(c))

        # The scaling a kernel runs, on every code under every scale.
        wrong = 0
        for x in 0x00:0xff, c in 0:(ncodes - 1)
            want = decoded(IRON.mx_value(x, element(c)))
            got = reinterpret(
                UInt16, IRON.mx_scaled(
                    format, IRON.bf16_bits(format, Int16(reinterpret(Int8, UInt8(c)))), Int16(x),
                )
            )
            wrong += !(isnan_bits(want) ? isnan_bits(got) : got == want)
        end
        @test wrong == 0

        # Scales and elements go in and come back out, and index as values.
        rng = Xoshiro(1)
        scales = UInt8.(rand(rng, 100:150, 64, 2))
        codes = [element(rand(rng, 0:(ncodes - 1))) for _ in 1:2048, _ in 1:2]
        mx = MXArray(scales, codes)
        @test size(mx) == (2048, 2)
        @test size(parent(mx)) == mx_size(F, 2048, 2)
        @test IRON.scales(mx) == scales
        @test IRON.code_byte.(IRON.elements(mx)) == IRON.code_byte.(codes)
        @test all(
            isequal(mx[i, j], IRON.mx_value(scales[(i - 1) ÷ 32 + 1, j], codes[i, j]))
                for i in 1:2048, j in 1:2
        )
        @test MXArray(parent(mx)) == mx || any(isnan, mx)
        # A superblock starts with its 32 scales.
        @test all(byte(mx, b, 2) == scales[b, 2] for b in 1:32)
        @test all(byte(mx, size(parent(mx), 1) ÷ 2 + b, 1) == scales[32 + b, 1] for b in 1:32)

        # Conversion divides a block by the largest power of two up to its
        # largest magnitude, over the largest power of two in the element type.
        # Values that are elements times a power of two convert exactly unless
        # that takes the largest one past the largest element.
        largest = IRON.largest_element(F)
        values = [IRON.element_value(element(rand(rng, 0:(ncodes - 1)))) for _ in 1:1024]
        values = ifelse.(isfinite.(values) .& (abs.(values) .<= largest), values, 1.0f0)
        values[1:32] .= 0
        values[33] = largest
        quantized = MXArray{F}(values .* 2.0f0^-20)
        peaks = [maximum(abs, values[(32b - 31):(32b)]) for b in 1:32]
        fits = [significand(peak) <= significand(largest) for peak in peaks]
        @test all(
            quantized[i] == values[i] * 2.0f0^-20 for b in findall(fits) for i in (32b - 31):(32b)
        )
        @test fits[1] && fits[2] && count(fits) >= 16
        # A block whose largest magnitude does not fit has it clamped.
        @test all(
            abs(quantized[(32b - 31):(32b)][argmax(abs.(values[(32b - 31):(32b)]))]) ==
                largest / 2.0f0^exponent(largest) * 2.0f0^(exponent(peaks[b]) - 20)
                for b in findall(!, fits)
        )
        @test IRON.scales(quantized)[2] == 127 - 20
        @test IRON.scales(quantized)[1] == 0
        @test IRON.check_bf16_exact(quantized) === nothing
        @test_throws "built from finite values" MXArray{F}(fill(Inf32, 1024))
        @test_throws "one per 32 elements" MXArray(zeros(UInt8, 31), fill(element(0), 1024))

        # A nonzero value below BFloat16's normal range is not uploaded.
        tiny = MXArray(zeros(UInt8, 32), fill(element(1), 1024))
        @test_throws "is below 2^-126" IRON.check_bf16_exact(tiny)
    end

    # E4M3FN has no 1.875 x 2^8: its top binade ends at 1.75 x 2^8 = 448. A block
    # whose largest magnitude is 240 = 1.875 x 2^7 gets the scale 2^-1, under
    # which 240 would be the element 480 and is clamped to 448, so it reads 224.
    # The rest of the block is exact.
    for F in (Float8_E4M3FN, Microfloats.Float8_E4M3FN)
        block = zeros(Float32, 1024)
        block[1:4] .= (240, -240, 1, 0.0234375)
        mx = MXArray{F}(block)
        @test IRON.scales(mx)[1] == 126
        @test mx[1:4] == Float32[224, -224, 1, 0.0234375]
        @test Float32.(IRON.elements(mx)[1:4]) == Float32[448, -448, 2, 0.046875]
        # With 224 as the largest magnitude the same scale loses nothing.
        block[1:2] .= (224, -224)
        @test MXArray{F}(block) == block
        @test IRON.scales(MXArray{F}(block))[1] == 126
        # Without the clamp the block takes the next scale, under which 240 is
        # an element, and here nothing else is lost.
        block[1:2] .= (240, -240)
        exact = MXArray{F}(block; clamp = false)
        @test IRON.scales(exact)[1] == 127 && exact == block
        @test Float32.(IRON.elements(exact)[1:4]) == Float32[240, -240, 1, 0.0234375]
        # A peak that rounds to the largest element is not clamped, and what
        # fits is converted the same either way.
        block[1:2] .= (230, -224)
        @test MXArray{F}(block; clamp = false) == MXArray{F}(block)
        @test MXArray{F}(block; clamp = false)[1] == 224
        # Halfway between 448 and 480, 464 rounds to the even 448: not clamped.
        block[1:2] .= (232, -224)
        @test IRON.scales(MXArray{F}(block; clamp = false))[1] == 126
        @test MXArray{F}(block; clamp = false)[1] == 224
    end

    # E5M2's largest element is 1.75 x 2^15, odd in its last bit, so the peak
    # halfway to 2^16 rounds to 2^16 and is clamped: without the clamp the block
    # takes the next scale, under which 1.875 x 2^15 rounds to 2^16 as well.
    for F in (Float8_E5M2, Microfloats.Float8_E5M2)
        block = zeros(Float32, 1024)
        block[1] = 1.875f0 * 2.0f0^15
        @test IRON.scales(MXArray{F}(block))[1] == 127 && MXArray{F}(block)[1] == 1.75f0 * 2.0f0^15
        @test IRON.scales(MXArray{F}(block; clamp = false))[1] == 128
        @test MXArray{F}(block; clamp = false)[1] == 2.0f0^16
    end

    # MXINT8: an element is its byte over 64. Conversion rounds ties to even and
    # clamps to 127/64 in either direction, so it never yields -128, which
    # stands for -2 all the same.
    block = zeros(Float32, 1024)
    block[1:6] .= (1, 2.5f0 / 64, 3.5f0 / 64, -2.5f0 / 64, 1.9999f0, -1.9999f0)
    block[33:34] .= (-2, 0.5f0)
    mx = MXArray{Int8}(block)
    @test IRON.elements(mx)[1:6] == Int8[64, 2, 4, -2, 127, -127]
    @test IRON.elements(mx)[33:34] == Int8[-64, 16]
    @test IRON.scales(mx)[1:2] == [127, 128]
    @test mx[5] == 127.0f0 / 64 && mx[33] == -2
    # 127.5 / 64 is halfway to 2, which its byte cannot hold: clamped to 127/64,
    # or without the clamp the next scale, under which it rounds to 2.
    block[1:6] .= (127.5f0 / 64, 0, 0, 0, 0, 0)
    @test IRON.scales(MXArray{Int8}(block))[1] == 127 && MXArray{Int8}(block)[1] == 127.0f0 / 64
    @test IRON.scales(MXArray{Int8}(block; clamp = false))[1] == 128
    @test MXArray{Int8}(block; clamp = false)[1] == 2
    @test MXArray(fill(0x80, 32), fill(Int8(-128), 1024))[1] == -4
    @test all(
        reinterpret(UInt16, IRON.bf16_bits(IRON.ScaledInt8(), Int16(c))) ==
            reinterpret(UInt16, BFloat16(c / 64)) for c in -128:127
    )
    ir = lower(Tuple{Tile{MX{Int8}, Tuple{1056}}, Tile{BFloat16, Tuple{1024}}}) do a, o
        for g in 1:32
            vstore!(vunpack(Vec{32, BFloat16}, a, 1, g, 1), o, 32g - 31)
        end
    end
    @test count("vector.load", ir) == 1
    @test occursin(r"arith\.maxsi .* : vector<32xi16>", ir)
    @test !occursin("arith.shr", ir)
    @test !occursin(r"arith\.muli .*vector", ir)

    ir = lower(Tuple{Tile{MX{Float8_E4M3FN}, Tuple{1056}}, Tile{BFloat16, Tuple{1024}}}) do a, o
        for g in 1:32
            vstore!(vunpack(Vec{32, BFloat16}, a, 1, g, 1), o, 32g - 31)
        end
    end
    @test occursin("memref<1056xi8>", ir)
    # The scale is read as a scalar, and what it comes to is broadcast.
    @test occursin(r"memref\.load .* : memref<1056xi8>", ir)
    @test occursin(r"arith\.extui .* : i8 to i16", ir)
    @test occursin(r"arith\.select .* : i16", ir)
    @test occursin(r"vector\.broadcast %\d+ : i16 to vector<32xi16>", ir)
    @test count("vector.load", ir) == 1
    @test !occursin("arith.shr", ir)
    @test !occursin("scf.if", ir)

    F4 = Microfloats.Float4_E2M1FN
    ir = lower(Tuple{Tile{MX{F4}, Tuple{544}}, Tile{BFloat16, Tuple{1024}}}) do a, o
        for g in 1:16
            vstore!(vunpack(Vec{32, BFloat16}, a, 1, g, 1), o, 64g - 63)
            vstore!(vunpack(Vec{32, BFloat16}, a, 2, g, 1), o, 64g - 31)
        end
    end
    @test occursin("memref<544xi8>", ir)
    @test count("memref.load", ir) == 2
    @test count("vector.load", ir) == 2

    O = Tile{BFloat16, Tuple{64}}
    first_block(a, o) = vstore!(vunpack(Vec{32, BFloat16}, a, 1, 1, 1), o, 1)
    @test_throws "named by a literal from 1 to 1, not 2" lower(
        (a, o) -> vstore!(vunpack(Vec{32, BFloat16}, a, 2, 1, 1), o, 1),
        Tuple{Tile{MX{Float8_E5M2}, Tuple{1056}}, O},
    )
    @test_throws "not a multiple of the 544 bytes" lower(first_block, Tuple{Tile{MX{F4}, Tuple{1056}}, O})
    @test_throws "zero or normal numbers" lower(
        first_block, Tuple{Tile{MX{Microfloats.Float8_E8M0FNU}, Tuple{1056}}, O}
    )
end
