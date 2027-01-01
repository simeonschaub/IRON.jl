# The functions of numbers that a kernel calls, on single numbers and on the lanes of
# a `Vec` (`src/device/elementwise.jl`): the MLIR they are lowered to, and what the
# host computes with that of single numbers. `npu.jl` runs both on a core.

using IRON: inverse_sqrt, logistic
import NNlib, SpecialFunctions

# A kernel that stores `F` of the first element of its first tile.
struct Elementwise{F} end
(::Elementwise{F})(a, o) where {F} = (o[1] = F.instance(a[1]); nothing)

# The MLIR of that kernel for the function `f`, which captures nothing.
elementwise(f, ::Type{T}, ::Type{O} = T) where {T, O} =
    lower(Elementwise{typeof(f)}(), Tuple{Tile{T, Tuple{16}}, Tile{O, Tuple{16}}})

# A value that the core compiler sees as computed: it compiles some operations on
# what a kernel loaded that it cannot compile on what the kernel computed.
@inline computed(x::AbstractFloat) = x * one(x)
@inline computed(x::Vec{N, T}) where {N, T <: AbstractFloat} = -(-x)
@inline computed(x) = x

# A kernel that calls each function of `Fs` with the elements of its two tiles,
# and stores their results one after another.
struct OnElements{Fs <: Tuple} end
@generated function (::OnElements{Fs})(a::Tile, b::Tile, o::Tile) where {Fs}
    stores = [:(o[i + $(j - 1) * n] = $(F.instance)(x, y)) for (j, F) in enumerate(Fs.parameters)]
    return quote
        n = length(typeof(a))
        for i in 1:n
            x, y = computed(a[i]), computed(b[i])
            $(stores...)
        end
        return nothing
    end
end

# The same with `N` lanes at a time.
struct OnLanes{Fs <: Tuple, N} end
@generated function (::OnLanes{Fs, N})(a::Tile{S}, b::Tile{T}, o::Tile) where {Fs, N, S, T}
    stores = [:(vstore!($(F.instance)(x, y), o, i + $(j - 1) * n)) for (j, F) in enumerate(Fs.parameters)]
    return quote
        n = length(typeof(a))
        for i in 1:$N:n
            x, y = computed(vload(Vec{$N, S}, a, i)), computed(vload(Vec{$N, T}, b, i))
            $(stores...)
        end
        return nothing
    end
end

# Whether the results `got` are what the host gives for each function of `fs`:
# the same numbers, and a NaN where the host has one. A zero may have the other
# sign, which the vector unit's negation does not keep. The first element that differs
# is shown.
#
# The comparison is exact, so it is for functions that a core computes without
# rounding, or rounds correctly as its routines for single numbers do. The vector
# unit's `Float32` adder does not in general: it aligns the operand with the smaller
# exponent to the last place of the other without guard bits, so a sum or difference
# is exact only where that drops no bits, and is otherwise off by up to
# `1.5 * eps(max(abs(a), abs(b)))`. It also reads a subnormal number as zero. The
# tests of lanes that call this say why their functions are exact for their inputs,
# none of which is subnormal.
function agrees(got, fs::Tuple, a::Vector, b::Vector)
    agreed = true
    for j in eachindex(fs)
        want = fs[j].(a, b)
        i = findfirst(k -> !(isequal(got[j][k], want[k]) || got[j][k] == want[k]), eachindex(want))
        i === nothing && continue
        @error "function $j of $(length(fs)) differs from the host" a = a[i] b = b[i] core = got[j][i] host = want[i]
        agreed = false
    end
    return agreed
end

# The functions of single numbers that a kernel has, each of the type of its
# arguments, and two vectors of arguments for them.
const FLOAT_FUNCTIONS = (
    (x, y) -> -x, (x, y) -> abs(x), (x, y) -> copysign(x, y), (x, y) -> max(x, y), (x, y) -> min(x, y),
    (x, y) -> sign(x), (x, y) -> ifelse(x < y, x, 2y), (x, y) -> ifelse(x <= y, 2x, y), (x, y) -> ifelse(x == y, x, -y),
    (x, y) -> ifelse(isinf(x) | (x === y), y, -x),
)
# `isinf` and `isfinite`, of each float type.
const CLASS_FUNCTIONS = ((x, y) -> ifelse(isinf(x), y, -x), (x, y) -> ifelse(isfinite(x), x, y))
const FLOATS = Float32[0, -0.0, 1, -1, Inf, -Inf, NaN, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.0f38, -1.0f-30, 8388609]
const INTEGER_FUNCTIONS = (
    (x, y) -> -x, (x, y) -> abs(x), (x, y) -> sign(x), (x, y) -> flipsign(y, x), (x, y) -> x ÷ Int32(7), (x, y) -> x ÷ (y + Int32(1)), (x, y) -> x << (y % UInt32),
    (x, y) -> x >> (y % UInt32), (x, y) -> x >>> (y % UInt32), (x, y) -> xor(x << 3, x >> 5),
    (x, y) -> count_ones(x) % Int32 + leading_zeros(y) % Int32 + trailing_zeros(x) % Int32,
    # The sign of an `Int` in an `Int32`, which LLVM computes as a three-way comparison.
    (x, y) -> sign(Int(x)) % Int32, (x, y) -> clamp(x, -1, 1) % Int32,
    # Shifts by signed counts, which shift the other way when negative, and the bits of 64-bit integers.
    (x, y) -> x << (y - Int32(8)), (x, y) -> x >> Int(y - Int32(8)),
    (x, y) -> (count_ones(Int(x)) + leading_zeros(x % UInt64) + trailing_zeros(Int(y))) % Int32,
)
# A shift of an integer of the type `S` by a count of the type `C`, as an `Int32`.
struct Shift{F, S, C} end
(::Shift{F, S, C})(x, y) where {F, S, C} = F(x % S, y % C) % Int32
const INTEGER_TYPES = (Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64)
# The second are the counts of shifts, some of which are the width or more.
const INTEGERS = Int32[0, 1, -1, 7, -7, 123456, -123456, typemax(Int32), typemin(Int32), 2^30, -2^30, 85, -86, 6, 12, -300]
const COUNTS = Int32[0, 1, 2, 3, 5, 8, 31, 32, 33, 40, 31, 0, 30, 4, 16, 7]

# Julia's `Int` is an `index` in MLIR, unlike every other integer.
const INT_FUNCTIONS = ((x, y) -> Float32(Int(x)), (x, y) -> Float32(Int(unsafe_trunc(Int32, y)) + x), (x, y) -> Float32(Int(x) - 1) * y)

# Orders of numbers of one type, and what `Bool` converts to and from, as `Int32`.
const ORDER_FUNCTIONS = (
    (x, y) -> cmp(x, y) % Int32, (x, y) -> Int32(isless(x, y)), (x, y) -> cmp(y, x) < 0 ? Int32(3) : Int32(4),
    (x, y) -> Int32(isless((x, y), (y, x))),
)
# Pairs of numbers to order: each against another and against itself, and the
# zeros of both signs against each other.
const ORDERED_INTEGERS = ([INTEGERS; INTEGERS], [reverse(INTEGERS); INTEGERS])
const ORDERED_FLOATS = (Float32[FLOATS; FLOATS; 0; -0.0], Float32[reverse(FLOATS); FLOATS; -0.0; 0])
const BOOL_FUNCTIONS = (
    (x, y) -> Int32((x < y) % Int8), (x, y) -> Int32(Int8(x < y)), (x, y) -> Int32(UInt8(x < y)),
    (x, y) -> Int32((x < y) % Int16), (x, y) -> Int32(x < y), (x, y) -> (x < y) % UInt32 % Int32,
    (x, y) -> Int(x < y) % Int32, (x, y) -> ifelse(x % Bool, x, y), (x, y) -> ifelse(Int(x) % Bool, x, y),
    (x, y) -> unsafe_trunc(Int32, Float32(x < y)), (x, y) -> ((x < y) + (x == y)) % Int32,
)

# Integers of the type `T` whose narrow floats are worth a test: all of them if they
# are few, and otherwise the numbers between two neighboring floats of 8 and 11 bits,
# and those next to them, of every magnitude and both signs.
function rounded_integers(T)
    sizeof(T) <= 2 && return collect(typemin(T):typemax(T))
    numbers = [
        s * ((big(m) << e) + d) for e in 0:(8 * sizeof(T) - 8) for m in (129, 255, 257, 259, 511, 513, 2049, 2051, 4095, 4097)
            for d in -1:1 for s in (1, -1)
    ]
    return T.(filter(x -> typemin(T) <= x <= typemax(T), [typemin(T); typemax(T); numbers]))
end

# The numbers of type `S` in the first tile as those of the second: a `Bool` as a word
# that is not zero, and a 64-bit integer as two words.
struct NarrowFloats{S} end
number(::Type{S}, a, i) where {S} = a[i]
number(::Type{Bool}, a, i) = a[i] != Int32(0)
number(::Type{Int64}, a, i) = (Int(a[2i]) << 32) | (Int(a[2i - 1]) & 0xffffffff)
number(::Type{UInt64}, a, i) = number(Int64, a, i) % UInt64
# Constants, which Julia may fold before the kernel is compiled, and whose results
# would differ from those of the host if rounded twice.
struct NarrowConstants end
function (::NarrowConstants)(a, b::Tile{T}) where {T}
    b[1] = T(2155872257)
    b[2] = T(0x80800001)
    b[3] = T(-2155872257)
    b[4] = T(Int32(-16777217) * a[1])
    b[5] = T(0x0000000080800001 * (a[1] % UInt64))
    b[6] = T(Int32(2049))
    b[7] = T(true)
    b[8] = T(Int8(-3))
    return nothing
end
# Constants that only Julia's optimizer finds, which leaves their conversions to IRON.
struct FoundConstants end
function (::FoundConstants)(a, b::Tile{T}) where {T}
    x, y = Ref(Int32(-2049)), Ref(0x80800001)
    b[1] = T(x[])
    b[2] = T(y[])
    return nothing
end
function (::NarrowFloats{S})(a, b::Tile{T}) where {S, T}
    for i in 1:length(b)
        b[i] = T(number(S, a, i))
    end
    return nothing
end

@testset "functions of single numbers" begin
    @test occursin(r"arith\.negf .*: f32", elementwise(-, Float32)) && occursin(r"arith\.negf .*: bf16", elementwise(-, BFloat16))
    @test occursin(r"math\.absf .*: f32", elementwise(abs, Float32))
    # The sign of a float is its highest bit.
    ir = elementwise(x -> copysign(x, x - 1), Float32)
    @test occursin("arith.andi", ir) && occursin("arith.ori", ir)
    @test_throws "change of the sign of a Float64" elementwise(x -> copysign(x, -x), Float64)
    @test occursin("arith.cmpf olt", elementwise(x -> ifelse(x < 1.0f0, x, 2x), Float32))
    @test occursin("arith.cmpf ole", elementwise(x -> ifelse(x <= 1.0f0, x, 2x), Float32))
    @test occursin(r"arith\.cmpf (oeq|une)", elementwise(x -> ifelse(x != 1.0f0, x, 2x), Float32))
    ir = elementwise(x -> max(x, 1.0f0) + min(x, 2.0f0), Float32)
    @test occursin("arith.maximumf", ir) && occursin("arith.minimumf", ir) && !occursin("arith.cmpf", ir)
    ir = elementwise(x -> muladd(x, x, x), Float32)
    @test occursin("arith.mulf", ir) && occursin("arith.addf", ir)

    @test occursin("arith.shrsi", elementwise(abs, Int32))
    # Base's `sign`, `clamp` and `cmp` of integers compile as they are: two comparisons
    # that LLVM makes one three-way comparison, which Peano compiles.
    @test count("arith.cmpi", elementwise(sign, Int32)) == 2
    @test occursin("arith.cmpi", elementwise(x -> clamp(Int(x), -1, 1) % Int32, Int32))
    @test occursin("arith.cmpi", elementwise(x -> cmp(x, Int32(3)) % Int32, Int32))
    # A `Bool` is one bit in MLIR and a byte in Julia.
    @test occursin(r"arith\.extui .* : i1 to i8", elementwise(x -> (x < Int32(3)) % Int8, Int32, Int8))
    # A count that is not a literal may be the width or more, which MLIR leaves
    # undefined.
    ir = elementwise(x -> x << (x % UInt32), Int32)
    @test occursin("arith.shli", ir) && occursin("arith.cmpi ult", ir) && occursin("arith.select", ir)
    ir = elementwise(x -> x >> (x % UInt32), Int32)
    @test occursin("arith.shrsi", ir) && occursin("arith.cmpi ult", ir) && occursin("arith.select", ir)
    @test !occursin("arith.shli", elementwise(x -> x << 40, Int32))

    # `Int` goes through the 64-bit integer that it is.
    ir = elementwise(x -> Float32(Int(x)), Int32, Float32)
    @test occursin(r"arith\.index_cast .* : index to i64", ir) && occursin(r"arith\.sitofp .* : i64 to f32", ir)
    ir = elementwise(x -> unsafe_trunc(Int, x) % Int32, Float32, Int32)
    @test occursin(r"arith\.fptosi .* : f32 to i64", ir) && occursin(r"arith\.index_cast .* : i64 to index", ir)

    @testset "in the cores of a design" begin
        # Comparisons and sums of floats are calls of compiler-rt there.
        core(fs, T) = generate_mlir(
            kernel_program(OnElements{Tuple{map(typeof, fs)...}}(), Tile{T, Tuple{16}}, Tile{T, Tuple{16}}, Tile{T, Tuple{16 * length(fs)}})
        )
        ir = core(((x, y) -> ifelse(x < y, x, y), (x, y) -> ifelse(x == y, x, 2y)), Float32)
        @test all(routine -> occursin("@$routine", ir), ("__ltsf2", "__eqsf2")) && !occursin("arith.cmpf", ir)
        # The core compiler reads a `Float16` as a `BFloat16`, and has no `max` of a `Float64`.
        ir = core((max,), Float16)
        @test occursin(r"arith\.maximumf .*: f32", ir) && occursin("@__truncsfhf2", ir)
        @test_throws "`max` or `min` of a Float64" core((max,), Float64)
        ir = core(((x, y) -> muladd(x, y, x),), Float32)
        @test occursin("@__addsf3", ir) && !occursin("arith.addf", ir)
        ir = core(((x, y) -> muladd(x, y, x),), BFloat16)
        @test occursin("@__addsf3", ir) && occursin("@__truncsfbf2", ir) && !occursin(r"arith\.(add|mul)f .* : bf16", ir)
        # Peano has no routine that converts a float to 64 bits.
        for T in (Float32, BFloat16)
            @test_throws "unsafe_trunc(Int32, x)" core(((x, y) -> y + (unsafe_trunc(Int, x) == 3),), T)
            @test occursin(r"arith\.fptosi .* : f32 to i32", core(((x, y) -> y + (unsafe_trunc(Int32, x) == 3),), T))
        end
    end

    @testset "integers to narrow floats" begin
        for T in (Float16, BFloat16), S in (Bool, Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64)
            x = S === Bool ? [false, true] : rounded_integers(S)
            # A tile of `Int` or `Bool` is no argument of a kernel.
            words = S === Bool ? Int32.(x) : sizeof(S) == 8 ? collect(reinterpret(Int32, x)) : x
            y = zeros(T, length(x))
            argtypes = Tuple{Tile{eltype(words), Tuple{length(words)}}, Tile{T, Tuple{length(x)}}}
            run_kernel(NarrowFloats{S}(), argtypes, words, y; core = true)
            @test isequal(y, T.(x))
        end
        for T in (Float16, BFloat16)
            y = zeros(T, 8)
            run_kernel(NarrowConstants(), Tuple{Tile{Int32, Tuple{1}}, Tile{T, Tuple{8}}}, Int32[1], y; core = true)
            @test isequal(y, T[2155872257, 0x80800001, -2155872257, Int32(-16777217), 0x80800001, 2049, true, Int8(-3)])
        end
        for T in (Float16, Float32, BFloat16)
            y, argtypes = zeros(T, 2), Tuple{Tile{Int32, Tuple{1}}, Tile{T, Tuple{2}}}
            @test !occursin(r"arith\.[su]itofp", lower(FoundConstants(), argtypes))
            run_kernel(FoundConstants(), argtypes, Int32[1], y; core = true)
            @test isequal(y, T[Int32(-2049), 0x80800001])
        end
    end

    @testset "computed on the host" begin
        function on_host(fs, a::Vector{S}, b::Vector{T}, ::Type{O} = S) where {S, T, O}
            n, out = length(a), zeros(O, length(fs) * length(a))
            kernel = OnElements{Tuple{map(typeof, fs)...}}()
            run_kernel(kernel, Tuple{Tile{S, Tuple{n}}, Tile{T, Tuple{n}}, Tile{O, Tuple{length(out)}}}, a, b, out)
            return [out[((j - 1) * n + 1):(j * n)] for j in eachindex(fs)]
        end
        x, y = FLOATS, reverse(FLOATS)
        @test agrees(on_host(FLOAT_FUNCTIONS, x, y), FLOAT_FUNCTIONS, x, y)
        for T in (Float16, Float32, BFloat16)
            x, y = T.(FLOATS), T.(reverse(FLOATS))
            @test agrees(on_host(CLASS_FUNCTIONS, x, y), CLASS_FUNCTIONS, x, y)
        end
        # Of a `BFloat16` as well, they are a subtraction and comparisons: Peano
        # cannot compile what LLVM makes of BFloat16s' comparisons of the bits.
        BT = Tile{BFloat16, Tuple{16}}
        ir = lower((a, b) -> (b[1] = ifelse(isinf(a[1]) | isfinite(a[2]), a[1], a[2]); nothing), Tuple{BT, BT})
        @test count("arith.subf", ir) == 2
        # Of equal zeros `max` and `min` give the one that they give on the host.
        zeros1, zeros2 = Float32[0, -0.0, 0, -0.0], Float32[0, 0, -0.0, -0.0]
        @test isequal(on_host((max, min), zeros1, zeros2), [max.(zeros1, zeros2), min.(zeros1, zeros2)])
        @test agrees(on_host(INTEGER_FUNCTIONS, INTEGERS, COUNTS), INTEGER_FUNCTIONS, INTEGERS, COUNTS)
        # Shifts of integers of each width by counts of each type, some of them negative.
        for S in (Int8, UInt16, Int32, Int64)
            fs = Tuple(Shift{F, S, C}() for C in INTEGER_TYPES for F in (<<, >>, >>>))
            x, y = INTEGERS, COUNTS .- Int32(8)
            @test agrees(on_host(fs, x, y, Int32), fs, x, y)
        end
        x, y = INTEGERS, Float32.(COUNTS) .- 0.5f0
        @test agrees(on_host(INT_FUNCTIONS, x, y, Float32), INT_FUNCTIONS, x, y)
        for T in (Int8, Int16, Int32, UInt8, UInt16, UInt32)
            x, y = ORDERED_INTEGERS[1] .% T, ORDERED_INTEGERS[2] .% T
            @test agrees(on_host(ORDER_FUNCTIONS, x, y, Int32), ORDER_FUNCTIONS, x, y)
        end
        x, y = ORDERED_FLOATS
        @test agrees(on_host(ORDER_FUNCTIONS, x, y, Int32), ORDER_FUNCTIONS, x, y)
        x, y = INTEGERS, reverse(INTEGERS)
        @test agrees(on_host(BOOL_FUNCTIONS, x, y), BOOL_FUNCTIONS, x, y)
    end
end

# A kernel that stores `F` of the `N` lanes of `T` at the start of its first tile.
struct Lanewise{F, T, N} end
(::Lanewise{F, T, N})(a, o) where {F, T, N} = vstore!(F.instance(vload(Vec{N, T}, a, 1)), o, 1)

# The MLIR of that kernel for the function `f`, which captures nothing.
function lanewise(f, ::Type{T}, N::Int, ::Type{O} = T) where {T, O}
    return lower(Lanewise{typeof(f), T, N}(), Tuple{Tile{T, Tuple{64}}, Tile{O, Tuple{64}}})
end

# Lanes that keep their low bits, in a core that also limits others.
function wraps_and_narrows!(a::Tile{Int32, Tuple{64}}, b::Tile{Int32, Tuple{16}}, o::Tile{Int16, Tuple{32}})
    vstore!(vload(Vec{16, Int32}, a, 1) % Int16, o, 1)
    vstore!(clamp(vload(Vec{16, Int32}, b, 1), Int16), o, 17)
    return nothing
end
function squares_and_limits!(a::Tile{Int16, Tuple{64}}, b::Tile{Int32, Tuple{16}}, o::Tile{Int16, Tuple{80}})
    x = vload(Vec{64, Int16}, a, 1)
    vstore!(x * x, o, 1)
    vstore!(clamp(vload(Vec{16, Int32}, b, 1), Int16), o, 65)
    return nothing
end

# A kernel with a `>>` of `Int32` and a narrowing to `Int8` four times in an iteration.
function shifts_and_limits!(a::Tile{Int32, Tuple{256}}, b::Tile{Int32, Tuple{256}}, o::Tile{Int8, Tuple{256}})
    V = Vec{16, Int32}
    for i in 1:64:256
        Base.Cartesian.@nexprs 4 k -> begin
            at_k = i + 16 * (k - 1)
            vstore!(clamp((vload(V, a, at_k) + vload(V, b, at_k)) >> 1, Int8), o, at_k)
        end
    end
    return nothing
end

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
        for (T, N) in ((Int8, 32), (Int8, 64), (Int16, 16), (Int16, 32), (Int16, 64), (Int32, 16), (UInt32, 16), (Int32, 32))
            ir = lanewise(x -> x * x, T, N)
            @test count("arith.muli", ir) == 1 && !occursin("arith.addi", ir)
        end
        @test count("arith.muli", lanewise(x -> x^3, Int32, 16)) == 2
    end

    @testset "a kernel that always throws" begin
        @test_throws "always throws: `cbrt` has no method for (Vec{16, Float32})" lanewise(cbrt, Float32, 16)
        @test_throws "always throws: `cbrt` has no method for (Vec{32, BFloat16})" lanewise(x -> cbrt(x) + x, BFloat16, 32)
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
        # The vector unit has no product of those.
        products = (
            (x -> x * 2, Int32), (x -> x * x, UInt64), (x -> muladd(x, x, x), Int64), (x -> muladd(x, 2, x), Int32),
            (x -> fma(x, x, x), Int64), (x -> x^3, UInt64), (abs2, Int64), (x -> evalpoly(x, (1, 2, 3)), Int32),
        )
        for (f, T) in products
            @test_throws "`*` and `muladd` do not compile for Vec{16, $(T === UInt64 ? T : Int64)}" lanewise(f, T, 16)
        end
        # A signed and an unsigned integer have an unsigned common type, which does
        # not order them as the host does.
        signs = "a signed and an unsigned integer are compared as numbers on the host"
        @test_throws signs lanewise(x -> ifelse(x < 0x00000010, x, -x), Int32, 16)
        @test_throws signs lanewise(x -> ifelse(Int32(16) <= x, x, x + x), UInt32, 16)
        @test_throws signs lanewise(x -> ifelse(x == Int8(-1), x, x + x), UInt32, 16)
        @test occursin("arith.cmpi ult", lanewise(x -> ifelse(x < 0x10, x, x + x), UInt32, 16))
        # A number converts to `Float32` before it is compared with `Float32` lanes.
        ir = lanewise(x -> ifelse(x < 16777217, x, -x), Float32, 16)
        @test occursin("1266679808", ir) || occursin("0x4B800000", ir) || occursin("1.6777216e+07", ir)

        ir = lanewise(x -> clamp(x, -1, 0.5f0), Float32, 16)
        @test occursin("arith.maxsi", ir) && occursin("arith.minsi", ir)
        ir = lanewise(x -> clamp(x, Int16(-9), Int16(9)), Int16, 32)
        @test occursin("arith.maxsi", ir) && occursin("arith.minsi", ir)
    end

    @testset "integer lanes of other types" begin
        @test occursin("aievec.srs", lanewise(x -> clamp(x, Int8), Int32, 64, Int8))
        @test occursin("aievec.srs", lanewise(x -> clamp(x, Int16), Int32, 16, Int16))
        # 8 bytes are widened as half of 16.
        for ir in (
                lanewise(x -> x % Int32, Int8, 8, Int32), lanewise(x -> x % Int16, Int8, 8, Int16),
                lanewise(x -> x % UInt16, UInt8, 8, UInt16),
            )
            @test occursin(r"arith\.extsi .*vector<16xi8> to vector<16xi32>", ir) && occursin("aievec.ext", ir)
        end
        @test_throws "`vsrs` does not compile from Vec{32, Int16} to Vec{32, Int8}" lanewise(x -> clamp(x, Int8), Int16, 32, Int8)
        @test_throws "`max` and `min` do not compile for Vec{64, Int32}" lanewise(x -> clamp(x, Int32(-100), Int32(100)), Int32, 64)
        @test_throws "`vsrs` does not compile from Vec{8, Int32} to Vec{8, Int16}" lanewise(x -> clamp(x, Int16), Int32, 8, Int16)
        @test occursin(r"arith\.trunci .*to vector<16xi16>", lanewise(x -> x % Int16, Int32, 16, Int16))
        @test occursin(r"arith\.extsi .*to vector<16xi32>", lanewise(x -> x % UInt32, Int16, 16, UInt32))
        ir = lanewise(x -> xor(~x & 0x0f, 1) | Int8(2), Int16, 32)
        @test all(occursin(ir), ("arith.xori", "arith.andi", "arith.ori"))
    end

    @testset "the values of lanes" begin
        function on_host(f, x::Vector{T}, ::Type{O}; keywords...) where {T, O}
            n = length(x)
            o = zeros(O, n)
            run_kernel(Lanewise{typeof(f), T, n}(), Tuple{Tile{T, Tuple{n}}, Tile{O, Tuple{n}}}, x, o; keywords...)
            return o
        end
        # Narrowed lanes that are widened again or converted to floats.
        x = Int32[-70000, -32769, -32768, -32767, -129, -128, -1, 0, 1, 127, 128, 255, 32767, 32768, 65535, 70000]
        @test on_host(x -> Vec{16, Int32}(x % Int16), x, Int32) == x .% Int16
        @test on_host(x -> Vec{16, BFloat16}(x % Int16), x, BFloat16) == BFloat16.(x .% Int16)
        # 8 lanes are narrowed to bytes as 16.
        @test on_host(x -> x % Int8, x[5:12], Int8) == x[5:12] .% Int8
        @test on_host(x -> x % UInt8, UInt16[0, 1, 127, 128, 255, 256, 40000, 65535], UInt8) == [0, 1, 127, 128, 255, 0, 0x40, 255]
        # A polynomial of `BFloat16` lanes, with values that it rounds none of.
        cubic(x) = evalpoly(x, (0.5f0, -1.0f0, 0.25f0, 2.0f0))
        @test on_host(cubic, BFloat16.(-2:0.25:1.75), Float32) == cubic.(-2:0.25f0:1.75)
        # Unsigned lanes are widened as signed ones and lose the bits of the sign.
        @test on_host(x -> x % UInt32, collect(0x7ff8:0x8007), UInt32) == 0x7ff8:0x8007
        @test on_host(x -> x % UInt16, UInt8[0:15; 120:135], UInt16) == [0:15; 120:135]

        # The forms of a core that also has a saturating `aievec.srs`.
        operations(name, block) = filter(op -> IRON.IR.name(op) == name, IRON.nested_operations!(IRON.IR.Operation[], block))
        narrowed(bits) = (ctx, block) -> IRON.narrow_low_bits!(ctx, only(operations("arith.trunci", block)), bits)
        @test on_host(x -> x % Int16, x, Int16; change! = narrowed(16)) == x .% Int16
        @test on_host(x -> x % Int8, x, Int8; change! = narrowed(8)) == x .% Int8
    end

    @testset "lanes in a core that saturates" begin
        core(kernel, S, N) = generate_mlir(kernel_program(kernel, Tile{S, Tuple{64}}, Tile{Int32, Tuple{16}}, Tile{Int16, Tuple{N}}))
        operand(ir, name) = only(eachmatch(Regex("$name\\\"?\\(?(?:<.*?>)? ?(%\\w+)"), ir))[1]
        # Lanes keep their low bits next to a `vsrs`: they are moved to where its limits
        # change nothing before they are narrowed.
        ir = core(wraps_and_narrows!, Int32, 32)
        @test occursin("aievec.srs", ir) && occursin(Regex("$(operand(ir, "arith.trunci")) = \"?arith\\.subi"), ir)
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
        # 32 lanes are computed as `Float32` in two halves.
        @test count("arith.truncf", lanewise(floor, BFloat16, 32)) == 2 * count("arith.truncf", lanewise(floor, BFloat16, 16))
    end

    @testset "roots, reciprocals and exponentials" begin
        @test count("math.rsqrt", lanewise(inverse_sqrt, Float32, 16)) == 1
        ir = lanewise(sqrt, Float32, 16)
        @test count("math.rsqrt", ir) == 1 && count("vector.fma", ir) == 8 && count("arith.select", ir) == 2
        @test count("vector.fma", lanewise(sqrt, BFloat16, 16)) == 2
        # A reciprocal is there for 32 lanes too, which the vector unit does not compare.
        @test all(N -> !occursin("arith.cmpi", lanewise(inv, Float32, N)), (16, 32))
        @test_throws "`inverse_sqrt` does not compile for Vec{8, Float32}" lanewise(inverse_sqrt, Float32, 8)
        @test occursin("vector.fma", lanewise(sqrt, BFloat16, 32))
        # A quotient by a number is one product, and by lanes two more for each
        # step of the reciprocal.
        @test count("vector.fma", lanewise(x -> x / 3, Float32, 16)) == 8
        @test occursin("vector.fma", lanewise(x -> x / (x + 1), BFloat16, 16))
        # Functions this large are inlined into the kernel like any other.
        for f in (exp2, exp10, tanh, logistic, x -> x * logistic(x), x -> evalpoly(x, (0.5f0, -1.0f0, 0.25f0)))
            @test occursin("vector.fma", lanewise(f, Float32, 16))
        end
        @test occursin("arith.truncf", lanewise(tanh, BFloat16, 16))
        # `muladd` of plain `Float32` lanes is the product that starts from its
        # third operand.
        @test count("vector.fma", lanewise(x -> muladd(x, x, 1), Float32, 16)) == 8
        @test count("vector.fma", lanewise(x -> fma(2, x, x), Float32, 16)) == 8
        @test logistic(0.0f0) == 0.5f0 && inverse_sqrt(4.0f0) == 0.5f0
        # NNlib's names of them, which IRON's extension defines for lanes: its `tanh_fast`
        # is `@fastmath tanh` of `Float32`.
        @test lanewise(NNlib.sigmoid, Float32, 16) == lanewise(NNlib.sigmoid_fast, Float32, 16) == lanewise(logistic, Float32, 16)
        products(f, T, N) = count("vector.fma", lanewise(f, T, N))
        @test products(NNlib.tanh_fast, Float32, 16) < products(tanh, Float32, 16)
        @test count("vector.fma", elementwise(x -> @fastmath(tanh(x)), Float32)) == products(NNlib.tanh_fast, Float32, 16)
        @test lanewise(NNlib.tanh_fast, BFloat16, 32) == lanewise(tanh, BFloat16, 32)
        # `@fastmath` takes the instructions of the vector unit for these, two for 32 lanes,
        # and is nothing else for other functions and for numbers.
        for (f, op, steps) in (
                    (x -> @fastmath(tanh(x)), "tanh", 0), (x -> @fastmath(exp2(x)), "exp2", 0),
                    (x -> @fastmath(exp(x)), "exp2", 1),        # of the product with `log2(e)`
                ), N in (16, 32)
            ir = lanewise(f, BFloat16, N)
            @test count("aievec.$op", ir) == count(r"aievec\.(tanh|exp2)", ir) == N ÷ 16
            @test count("vector.fma", ir) == steps * N ÷ 16
        end
        @test occursin("arith.constant 1.445310e+00 : bf16", lanewise(x -> @fastmath(exp(x)), BFloat16, 16))
        @test lanewise(x -> @fastmath(tanh(x)), Float32, 16) == lanewise(NNlib.tanh_fast, Float32, 16)
        for (T, N) in ((Float32, 16), (BFloat16, 16), (BFloat16, 32))
            @test lanewise(x -> @fastmath(max(x^2 + 2x, 1)), T, N) == lanewise(x -> max(x^2 + 2x, 1), T, N)
            @test lanewise(x -> @fastmath(logistic(x) - log(x) / 3), T, N) == lanewise(x -> logistic(x) - log(x) / 3, T, N)
        end
        @test lanewise(x -> @fastmath(exp(x) + exp2(x)), Float32, 16) == lanewise(x -> exp(x) + exp2(x), Float32, 16)
        for T in (Float32, BFloat16)
            @test elementwise(x -> @fastmath(exp(x) * x - 2x / 3), T) == elementwise(x -> exp(x) * x - 2x / 3, T)
            @test elementwise(x -> @fastmath(x < 1 ? x^2 : -x), T) == elementwise(x -> x < 1 ? x^2 : -x, T)
            @test elementwise(x -> @fastmath(exp2(x) + log(x)), T) == elementwise(x -> exp2(x) + log(x), T)
        end
        @test elementwise(x -> @fastmath(x^2.5f0), Float32) == elementwise(x -> x^2.5f0, Float32)
        @test elementwise(x -> @fastmath(tanh(x)), BFloat16) == elementwise(tanh, BFloat16)
        # Each step of a polynomial of `BFloat16` lanes is one product.
        @test count("vector.fma", lanewise(x -> evalpoly(x, (0.5f0, -1.0f0, 0.25f0, 2.0f0)), BFloat16, 32, Float32)) == 3
        @test lanewise(NNlib.relu6, BFloat16, 32) == lanewise(x -> clamp(x, 0, 6), BFloat16, 32)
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
    NNlib.logσ, NNlib.logcosh, NNlib.celu, NNlib.lisht, NNlib.tanhshrink, NNlib.gelu_sigmoid, NNlib.quick_gelu,
)

@testset "logarithms, sines and their relatives" begin
    for f in (LOGARITHMS..., SINES..., ERROR_FUNCTIONS..., POWERS..., INVERSES..., ACTIVATIONS...)
        # Products of limbs for `Float32` lanes; `BFloat16` lanes are computed in one
        # limb, or as `Float32` and rounded.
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
    for f in (exp, exp2, exp10, tanh, sqrt, logistic, NNlib.σ, NNlib.sigmoid_fast, NNlib.tanh_fast)
        @test occursin("vector.reduction", elementwise(f, Float32))
    end
    # A power with a float that is a number, of either operand.
    for f in (x -> x^2.5f0, x -> x^0.5, x -> 2^x, x -> 1.5f0^x), T in (Float32, BFloat16)
        @test occursin("vector.fma", lanewise(f, T, 16))
    end
    for f in (log2, atan, NNlib.mish, x -> x^2.5f0, x -> 1.5f0^x)
        @test occursin("vector.fma", lanewise(f, BFloat16, 32))
    end
    # These have code of their own for `BFloat16` lanes, with fewer products, which 32
    # lanes take too.
    for f in (exp, exp2, exp10, log, tanh, sinpi, cospi, logistic, NNlib.swish, NNlib.gelu_tanh)
        products = count("vector.fma", lanewise(f, BFloat16, 16))
        @test products == count("vector.fma", lanewise(f, BFloat16, 32)) < count("vector.fma", lanewise(f, Float32, 16))
    end

    # The root of 32 lanes is that of 16 twice, and not that of `Float32` lanes.
    @test count("vector.fma", lanewise(sqrt, BFloat16, 32)) == 2 * count("vector.fma", lanewise(sqrt, BFloat16, 16))
    @test_throws "`^` of BFloat16 lanes takes 16 or 32 of them" lanewise(x -> x^2.5f0, BFloat16, 8)
    @test_throws "`^` of BFloat16 lanes takes 16 or 32 of them" lanewise(x -> 1.5f0^x, BFloat16, 64)
    for f in (exp, tanh, sqrt, log2), N in (8, 64)
        @test_throws "takes 16 or 32 of them, and is not for Vec{$N, BFloat16}" lanewise(f, BFloat16, N)
    end

    # On the host `IRON.erf` is the same polynomials in `Float64`.
    for x in (-4.0, -1.2, -0.3, 0.0, 1.0e-9, 0.5, 0.999, 1.0, 1.7, 3.5, 3.7, Inf)
        @test isapprox(IRON.erf(x), SpecialFunctions.erf(x); atol = 2.0e-6, rtol = 2.0e-6)
        @test isapprox(IRON.erfc(x), SpecialFunctions.erfc(x); atol = 2.0e-6)
    end
    @test IRON.erf(0.5f0) isa Float32 && IRON.erf(1) isa Float64 && IRON.erf(-Inf) == -1 && abs(IRON.erf(NaN)) == 1
    # Not above one where the second polynomial is, by its error.
    @test all(x -> abs(IRON.erf(x)) <= 1 && 0 <= IRON.erfc(x) <= 2, -3.7:0.001:3.7)
end

# The polynomials as the source has them, computed in `Float64`, with the error that
# the comment on each states.
@testset "coefficients of the functions of lanes" begin
    relative(f, g, xs) = maximum(abs(f(x) / g(x) - 1) for x in xs)
    absolute(f, g, xs) = maximum(abs(f(x) - g(x)) for x in xs)
    p(x, c) = evalpoly(x, c)
    steps(low, high) = range(low, high; length = 2000)
    mantissas = steps(sqrt(0.5) - 1, sqrt(2) - 1)
    h(a) = 1 / (1 + exp(-a))
    for (worst, bound) in (
            (relative(r -> r + r^2 * p(r, IRON.LOG_POLY), log1p, mantissas), 1.4e-6),
            (relative(r -> r + r^2 * p(r, IRON.SHORT_LOG_POLY), log1p, mantissas), 6.1e-5),
            (relative(f -> p(f, IRON.EXP2_POLY), exp2, steps(-0.5, 0.5)), 1.0e-5),
            (relative(f -> f * p(f, IRON.EXPM1_POLY), f -> expm1(f * log(2)), steps(-0.5, 0.5)), 2.5e-8),
            (relative(f -> f + f^3 * p(f^2, IRON.SIN_POLY), sin, steps(0.001, 1.6)), 1.0e-8),
            (relative(f -> f * p(f^2, IRON.SHORT_SINPI_POLY), sinpi, steps(0.001, 0.5)), 1.2e-4),
            (relative(w -> w + w^3 * p(w^2, IRON.ATAN_POLY), atan, steps(0.001, 1.0)), 1.3e-7),
            (relative(x -> x * (IRON.ERF_SLOPE + x^2 * p(x^2, IRON.ERF_NEAR)), SpecialFunctions.erf, steps(0.001, 1.0)), 1.0e-7),
            (absolute(x -> p(x - IRON.ERF_MIDDLE, IRON.ERF_FAR), SpecialFunctions.erf, steps(1.0, 3.6)), 7.9e-7),
            (relative(x -> x * p(x^2 - IRON.SHORT_TANH_MIDDLE, IRON.SHORT_TANH_POLY), tanh, steps(0.001, 3.48)), 1.3e-3),
            (relative(a -> p(a - IRON.SHORT_LOGISTIC_MIDDLE, IRON.SHORT_LOGISTIC_POLY), h, steps(0.0, 7.0)), 6.2e-4),
            (relative(a -> p(a - IRON.SHORT_GELU_MIDDLE, IRON.SHORT_GELU_POLY), a -> h(a * log(2)), steps(0.0, 10.0)), 6.2e-4),
        )
        @test worst <= bound
    end
    # The limbs of a constant are `BFloat16`s and add up to it.
    for (x, n) in ((big(pi), 5), (1 / log(big(2)), 3), (log(big(2)) / 128, 2))
        limbs = IRON.constant_limbs(x, n)
        @test all(limb -> BFloat16(limb) == limb, limbs) && abs(sum(big, limbs) - x) <= eps(BFloat16(last(limbs)))
    end
end
