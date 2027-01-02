function while_upto!(a::Buf, b::Buf)
    n = Int(a[1])
    i = 1
    while i <= n
        b[i] = Int32(1)
        i += 1
    end
    return nothing
end

function while_sum!(a::Buf, b::Buf)
    n, i, s = Int(a[1]), 1, Int32(0)
    while i <= n
        s += a[i]
        i += 1
    end
    b[1] = s
    return nothing
end

# Only i goes around the back edge. The condition also forwards i² to the
# body and the loop results, so the kernel can read the final square.
function square_ceiling!(a::Buf, b::Buf)
    n = a[1]
    i = Int32(0)
    local x
    while true
        x = i * i
        x < n || break
        i += Int32(1)
    end
    b[1] = x
    return nothing
end

# Conditions with `&&` that choose a value: a path that leaves the first
# condition assigns nothing to what only the other paths read.
function chosen_values!(a::Buf, b::Buf)
    s = Int32(0)
    for i in 1:32
        b[i] = (a[i] > Int32(4) && a[i] < Int32(9)) ? a[i] * Int32(2) : a[i] + Int32(100)
        if a[i] > Int32(3) && a[i] < Int32(20) && a[i] != Int32(7)
            s += a[i]
        else
            s -= Int32(1)
        end
    end
    b[33] = s
    return nothing
end

function chosen_lanes!(a::Buf, b::Buf)
    for i in 1:16:64
        v = vload(Vec{16, Int32}, a, i)
        vstore!((a[i] > Int32(4) && a[i] < Int32(40)) ? v + v : v - Int32(1), b, i)
    end
    return nothing
end

# The range is not empty, so that `x` is assigned.
function last_assigned!(a::Buf, b::Buf)
    local x
    for i in 1:4
        x = a[i]
    end
    b[1] = x
    return nothing
end

# `UInt64` constants above `typemax(Int64)`, and conversions between it and `Int`.
function unsigned64!(a::Buf, b::Buf)
    for i in UInt64(1):(a[1] % UInt64)
        b[i % Int] = Int32(3)
    end
    x = ~(Int(a[2]) % UInt64)
    b[20] = (x >> 40) % Int32
    b[21] = (x % Int) % Int32
    b[22] = reinterpret(Int, xor(x, 0xffffffffffffffff)) % Int32
    return nothing
end

# A value of the type `T` that a condition with `&&` chooses, of `x` and `y` of the
# tile `t`, for each type that a slot can have.
struct ChosenOf{T} end
function (::ChosenOf{T})(a::Buf, t::Tile) where {T}
    for i in 1:16:48
        x, y = T <: Vec ? (vload(T, t, i), vload(T, t, i + 16)) : (t[i], t[i + 1])
        v = (a[i] > Int32(4) && a[i] < Int32(9)) ? x : y
        T <: Vec ? vstore!(v, t, i) : (t[i] = v)
    end
    return nothing
end
function chosen_bools!(a::Buf, b::Buf)
    for i in 1:32
        v = (a[i] > Int32(4) && a[i] < Int32(9)) ? a[i] > Int32(6) : a[i] < Int32(2)
        b[i] = ifelse(v, Int32(1), Int32(0))
    end
    return nothing
end

# `Float64` and `Int` reinterpreted as each other.
function reinterpreted64!(a::Buf, b::Buf)
    x = reinterpret(Int, Float64(a[1]) * 2.0)
    b[1] = ((x % UInt64) ÷ 0x0000000100000000) % Int32
    b[2] = unsafe_trunc(Int32, reinterpret(Float64, Int(a[2]) % Int + 0x4000000000000000 % Int))
    return nothing
end

# 128-bit constants: one of 64 bits, and one wider, which MLIR cannot take.
function narrow128!(a::Buf, b::Buf)
    b[1] = (UInt128(a[1] % UInt32) | UInt128(0x7000000000000000)) % Int32
    return nothing
end
function wide128!(a::Buf, b::Buf)
    x = UInt128(a[1] % UInt32) | 0x00000007000000000000000000000000
    b[1] = (x ÷ 0x00000001000000000000000000000000) % Int32
    return nothing
end
negative128!(a::Buf, b::Buf) = (b[1] = (Int128(a[1]) + Int128(-5)) % Int32; nothing)

function last_step!(a::Buf, b::Buf)
    for i in (typemax(Int) - 9):3:typemax(Int)
        b[i - (typemax(Int) - 10)] = Int32(1)
    end
    return nothing
end

function last_step32!(a::Buf, b::Buf)
    for i in (typemax(Int32) - Int32(9)):Int32(3):typemax(Int32)
        b[Int(i - (typemax(Int32) - Int32(10)))] = Int32(1)
    end
    return nothing
end

function upto_n!(a::Buf, b::Buf)
    n = Int(a[1])
    for i in 1:n
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

function below_n!(a::Buf, b::Buf)
    n = Int(a[1])
    for i in 0:(n - 1)
        b[i + 1] = a[i + 1] + Int32(1)
    end
    return nothing
end

function int32_m_to_n!(a::Buf, b::Buf)
    m = a[2]
    n = a[1]
    for i in m:n
        b[Int(i)] = a[Int(i)] + Int32(1)
    end
    return nothing
end

function int64_m_to_n!(a::Buf, b::Buf)
    m = Int(a[2])
    n = Int(a[1])
    for i in m:n
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

function int64_stepped!(a::Buf, b::Buf)
    n = Int(a[1])
    for i in 1:2:n
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

function int32_stepped!(a::Buf, b::Buf)
    n = a[1]
    for i in Int32(1):Int32(3):n
        b[Int(i)] = a[Int(i)] + Int32(1)
    end
    return nothing
end

# A step that is a power of two above 2, with a counter of type `T`.
struct Stepped{T} end
function (::Stepped{T})(a::Buf, b::Buf) where {T}
    for i in T(1):T(4):(a[1] % T)
        b[Int(i)] = a[Int(i)] + Int32(1)
    end
    return nothing
end

function to_top!(a::Buf, b::Buf)
    n = typemax(Int) - Int(a[1])
    for i in (typemax(Int) - 3):n
        b[i - (typemax(Int) - 4)] = Int32(1)
    end
    return nothing
end

function to_top32!(a::Buf, b::Buf)
    n = a[1]
    for i in (typemax(Int32) - Int32(3)):n
        b[Int(i - (typemax(Int32) - Int32(4)))] = Int32(1)
    end
    return nothing
end

# With a step of 3, the first loop can reach `typemax - 1` and the second
# can reach `typemax`. In both cases the next increment would overflow.
function stepped_to_top!(a::Buf, b::Buf)
    n = typemax(Int) - Int(a[1])
    count, sum = 0, 0
    for i in (typemax(Int) - 10):3:n
        count += 1
        sum += typemax(Int) - i
    end
    b[1] = count % Int32
    b[2] = sum % Int32
    count, sum = 0, 0
    for i in (typemax(Int) - 9):3:n
        count += 1
        sum += typemax(Int) - i
    end
    b[3] = count % Int32
    b[4] = sum % Int32
    return nothing
end

function stepped_to_top32!(a::Buf, b::Buf)
    n = typemax(Int32) - a[1]
    count, sum = Int32(0), Int32(0)
    for i in (typemax(Int32) - Int32(10)):Int32(3):n
        count += Int32(1)
        sum += typemax(Int32) - i
    end
    b[1] = count
    b[2] = sum
    count, sum = Int32(0), Int32(0)
    for i in (typemax(Int32) - Int32(9)):Int32(3):n
        count += Int32(1)
        sum += typemax(Int32) - i
    end
    b[3] = count
    b[4] = sum
    return nothing
end

# Count iterations and sum the offsets from the first element.
@inline function walk(m, s, n)
    count, dist = zero(m), zero(m)
    for i in m:s:n
        count += one(m)
        dist += i - m
    end
    return count, dist
end

# Exercise runtime bounds near zero and both integer limits. The fifth
# range gets its step from the tile shape, which is known at compile time.
function stepped_from!(a::Buf, b::Buf)
    x, y = a[1], a[2]
    store!(b, 1, walk(Int(x), 3, Int(y)))
    store!(b, 2, walk(typemin(Int) + Int(x), 3, typemin(Int) + Int(y)))
    store!(b, 3, walk(typemax(Int) - Int(y), 3, typemax(Int) - Int(x)))
    store!(b, 4, walk(-5, 2, Int(y)))
    store!(b, 5, walk(1, length(typeof(a)) ÷ 256, Int(y)))
    store!(b, 6, walk(x, Int32(3), y))
    store!(b, 7, walk(typemin(Int32) + x, Int32(3), typemin(Int32) + y))
    store!(b, 8, walk(typemax(Int32) - y, Int32(3), typemax(Int32) - x))
    store!(b, 9, walk(Int32(-5), Int32(2), y))
    return nothing
end
@inline function store!(b::Buf, k, (count, dist))
    b[2k - 1] = count % Int32
    b[2k] = dist % Int32
    return nothing
end

# Here `stop - start` overflows. Store the distance from the nearest type
# limit so it fits in the output tile. For a step of `typemin(Int)`, store
# the low bits and sign of the last element separately.
function stepped_last!(a::Buf, b::Buf)
    x, y = a[1], a[2]
    up = (typemin(Int) + Int(y)):3:(typemax(Int) - Int(x))
    down = (typemax(Int) - Int(x)):-3:(typemin(Int) + Int(y))
    b[1] = (typemax(Int) - last(up)) % Int32
    b[2] = (last(down) - typemin(Int)) % Int32
    up32 = (typemin(Int32) + y):Int32(3):(typemax(Int32) - x)
    down32 = (typemax(Int32) - x):Int32(-3):(typemin(Int32) + y)
    b[3] = typemax(Int32) - last(up32)
    b[4] = last(down32) - typemin(Int32)
    l = last((typemax(Int) - Int(x)):typemin(Int):(typemin(Int) + Int(y)))
    b[5] = l % Int32
    b[6] = Int32(l < 0)
    b[7] = last((typemax(Int32) - x):typemin(Int32):(typemin(Int32) + y))
    return nothing
end

# Invoke the overlay directly on the host so we can compare it with Base,
# including the exception for a zero step.
const STEPRANGE_LAST = only(
    Base._methods_by_ftype(
        Tuple{typeof(Base.steprange_last), Int, Int, Int}, IRON.IRONMethodTable, -1,
        Base.get_world_counter(),
    )
).method
overlay_steprange_last(a, s, b) = invoke(Base.steprange_last, STEPRANGE_LAST, a, s, b)
function last_or_argumenterror(f, a, s, b)
    try
        return f(a, s, b)
    catch e
        iszero(s) && e isa ArgumentError || rethrow()
        return ArgumentError
    end
end
function steprange_last_mismatches(xs)
    n = 0
    for a in xs, s in xs, b in xs
        last_or_argumenterror(overlay_steprange_last, a, s, b) ===
            last_or_argumenterror(Base.steprange_last, a, s, b) || (n += 1)
    end
    return n
end

@testset "runtime while bounds" begin
    @test occursin("scf.while", lower(while_upto!, Tuple{Buf, Buf}))
    for n in (-1, 0, 1, 5, 1024)
        a = Int32[n; 2:1024]
        b = zero(a)
        run_kernel(while_upto!, Tuple{Buf, Buf}, a, b)
        @test b == Int32[i <= n for i in 1:1024]
        fill!(b, 0)
        run_kernel(while_sum!, Tuple{Buf, Buf}, a, b)
        @test b == Int32[sum(a[1:n]); zeros(Int32, 1023)]
    end
    for (n, square) in ((0, 0), (1, 1), (5, 9), (1024, 1024))
        a = Int32[n; 2:1024]
        b = zero(a)
        run_kernel(square_ceiling!, Tuple{Buf, Buf}, a, b)
        @test b[1] == square
    end
end

@testset "inclusive final step at typemax" begin
    for f in (last_step!, last_step32!)
        a = zeros(Int32, 1024)
        b = zero(a)
        run_kernel(f, Tuple{Buf, Buf}, a, b)
        @test b == Int32[i in 1:3:10 for i in 1:1024]
    end
end

@testset "computed loop bounds" begin
    ir = lower(upto_n!, Tuple{Buf, Buf})
    @test occursin("scf.for", ir)
    @test occursin(r"arith\.index_cast %\w+ : i32 to index", ir)

    # The first two tile elements hold the range bounds.
    input(n, m = 1) = Int32[n; m; 3:1024]
    expected(a, range) = Int32[i in range ? a[i] + 1 : 0 for i in 1:1024]
    for n in (-3, 0, 1, 2, 1000, 1024)
        a = input(n)
        b = zeros(Int32, 1024)
        run_kernel(upto_n!, Tuple{Buf, Buf}, a, b)
        @test b == expected(a, 1:n)
        b = zeros(Int32, 1024)
        run_kernel(below_n!, Tuple{Buf, Buf}, a, b)
        @test b == expected(a, 1:n)
    end
    for (m, n) in ((1, 5), (3, 3), (4, 3), (1000, 1024), (-5, -7))
        a = input(n, m)
        b = zeros(Int32, 1024)
        run_kernel(int32_m_to_n!, Tuple{Buf, Buf}, a, b)
        @test b == expected(a, m:n)
    end

    # A computed Int range may need a separate last iteration. The
    # outer loop selects the bounds for each trip of the inner one.
    ir = lower(int64_m_to_n!, Tuple{Buf, Buf})
    @test count("scf.for", ir) == 2 && occursin("arith.select", ir)
    for (m, n) in ((1, 5), (3, 3), (4, 3), (1000, 1024), (-5, -7))
        a = input(n, m)
        b = zeros(Int32, 1024)
        run_kernel(int64_m_to_n!, Tuple{Buf, Buf}, a, b)
        @test b == expected(a, m:n)
    end
    for n in (-3, 0, 1, 2, 3, 4, 1000, 1023, 1024)
        a = input(n)
        b = zeros(Int32, 1024)
        run_kernel(int64_stepped!, Tuple{Buf, Buf}, a, b)
        @test b == expected(a, 1:2:n)
        b = zeros(Int32, 1024)
        run_kernel(int32_stepped!, Tuple{Buf, Buf}, a, b)
        @test b == expected(a, 1:3:n)
    end
    for T in (Int8, UInt8, Int16, UInt32, Int)
        @test count("scf.for", lower(Stepped{T}(), Tuple{Buf, Buf})) == 1
        for n in (0, 1, 4, 5, 124, 125, Int(min(typemax(T), 1024)))
            a, b = input(n), zeros(Int32, 1024)
            run_kernel(Stepped{T}(), Tuple{Buf, Buf}, a, b)
            @test b == expected(a, 1:4:n)
        end
    end

    # The last element is `typemax - d`, so `d = 0` runs up to `typemax` itself.
    for d in (0, 1, 3, 4, 100)
        b = zeros(Int32, 1024)
        run_kernel(to_top!, Tuple{Buf, Buf}, input(d), b)
        @test b == Int32[1 <= i <= 4 - d for i in 1:1024]
        b = zeros(Int32, 1024)
        run_kernel(to_top32!, Tuple{Buf, Buf}, input(typemax(Int32) - Int32(d)), b)
        @test b == Int32[1 <= i <= 4 - d for i in 1:1024]
    end
    stats(top, n) = [
        f(r) for r in ((top - 10):3:n, (top - 9):3:n)
            for f in (length, r -> sum(top - i for i in r; init = 0))
    ]
    for d in (0, 1, 2, 3, 4, 9, 10, 100)
        b = zeros(Int32, 1024)
        run_kernel(stepped_to_top!, Tuple{Buf, Buf}, input(d), b)
        @test b[1:4] == stats(typemax(Int), typemax(Int) - d)
        b = zeros(Int32, 1024)
        run_kernel(stepped_to_top32!, Tuple{Buf, Buf}, input(d), b)
        @test b[1:4] == stats(typemax(Int32), typemax(Int32) - Int32(d))
    end
end

@testset "stepped ranges from a computed or negative start" begin
    for (x, y) in ((0, 0), (1, 0), (0, 1), (0, 2), (0, 3), (2, 9), (3, 9), (7, 100), (0, 1000))
        b = zeros(Int32, 1024)
        run_kernel(stepped_from!, Tuple{Buf, Buf}, Int32[x; y; 3:1024], b)
        x32, y32 = Int32(x), Int32(y)
        walks = (
            walk(x, 3, y),
            walk(typemin(Int) + x, 3, typemin(Int) + y),
            walk(typemax(Int) - y, 3, typemax(Int) - x),
            walk(-5, 2, y),
            walk(1, 4, y),
            walk(x32, Int32(3), y32),
            walk(typemin(Int32) + x32, Int32(3), typemin(Int32) + y32),
            walk(typemax(Int32) - y32, Int32(3), typemax(Int32) - x32),
            walk(Int32(-5), Int32(2), y32),
        )
        @test b[1:18] == [w[i] % Int32 for w in walks for i in 1:2]
    end
end

# The vectors of a tile up to an element that the input says.
function vectors_up_to!(a::Buf, b::Buf)
    for i in 1:16:Int(a[1])
        vstore!(vload(Vec{16, Int32}, a, i), b, i)
    end
    return nothing
end

# Ranges with a step of four, also next to both limits of an integer.
function stepped_by_four!(a::Buf, b::Buf)
    x, y = Int(a[1]), Int(a[2])
    store!(b, 1, walk(x, 4, y))
    store!(b, 2, walk(typemin(Int) + x, 4, typemin(Int) + y + 8))
    store!(b, 3, walk(typemax(Int) - y - 8, 4, typemax(Int) - x))
    return nothing
end

@testset "a stepped range up to a computed element counts its iterations" begin
    # `count_iterations!` calls this function, which RegionIR doesn't export. If it is gone,
    # look at the end of `RegionIR.exclusive_loops!` for what replaces it.
    @test hasmethod(IRON.RegionIR.complete_with_carries!, Tuple{IRON.RegionIR.IR, IRON.RegionIR.Op})

    text = lower(vectors_up_to!, Tuple{Buf, Buf})
    # One loop, in which a subscript is a multiple of 16 for every value of its counter.
    @test count("scf.for", text) == 1
    counter = match(r"scf\.for (%\w+) = %c0", text)[1]
    @test occursin(Regex("arith\\.muli $counter, %c16"), text)

    for (x, y) in ((0, 0), (1, 0), (0, 3), (0, 4), (1, 6), (0, 1000), (5, -8))
        b = zeros(Int32, 1024)
        run_kernel(stepped_by_four!, Tuple{Buf, Buf}, Int32[x; y; 3:1024], b)
        walks = (walk(x, 4, y), walk(typemin(Int) + x, 4, typemin(Int) + y + 8), walk(typemax(Int) - y - 8, 4, typemax(Int) - x))
        @test b[1:6] == [w[i] % Int32 for w in walks for i in 1:2]
    end
end

@testset "values that some paths leave unassigned" begin
    a = collect(Int32, 1:1024)
    b = zeros(Int32, 1024)
    run_kernel(chosen_values!, Tuple{Buf, Buf}, a, b)
    @test b[1:32] == [4 < x < 9 ? 2x : x + 100 for x in 1:32]
    @test b[33] == sum(3 < x < 20 && x != 7 ? x : -1 for x in 1:32)
    run_kernel(chosen_lanes!, Tuple{Buf, Buf}, a, b)
    @test b[1:64] == [16 < x <= 48 ? 2x : x - 1 for x in 1:64]
    run_kernel(last_assigned!, Tuple{Buf, Buf}, a, b)
    @test b[1] == 4
end

@testset "64-bit unsigned integers" begin
    for (n, x) in ((5, 3), (0, -9))
        a, b = Int32[n; x; 3:1024], zeros(Int32, 1024)
        run_kernel(unsigned64!, Tuple{Buf, Buf}, a, b)
        y = ~(x % UInt64)
        @test b[1:19] == [i <= n ? 3 : 0 for i in 1:19]
        @test b[20:22] == [(y >> 40) % Int32, y % Int32, x]
    end
end

@testset "chosen values of each type" begin
    for T in (Float32, Float64, BFloat16, Int, UInt64, Vec{16, Float32})
        @test lower(ChosenOf{T}(), Tuple{Buf, Tile{T <: Vec ? Float32 : T, Tuple{64}}}) isa AbstractString
    end
    a, b = collect(Int32, 1:1024), zeros(Int32, 1024)
    run_kernel(chosen_bools!, Tuple{Buf, Buf}, a, b)
    @test b[1:32] == [(4 < x < 9 ? x > 6 : x < 2) for x in 1:32]
end

@testset "64-bit reinterpretations and 128-bit constants" begin
    a, b = Int32[3; 1; 3:1024], zeros(Int32, 1024)
    run_kernel(reinterpreted64!, Tuple{Buf, Buf}, a, b)
    @test b[1] == reinterpret(Int, 6.0) >> 32
    @test b[2] == unsafe_trunc(Int32, reinterpret(Float64, 1 + 0x4000000000000000 % Int))
    run_kernel(narrow128!, Tuple{Buf, Buf}, a, b)
    @test b[1] == 3
    @test_throws ["0x00000007000000000000000000000000", "only numbers from 0 to typemax(Int64)"] lower(wide128!, Tuple{Buf, Buf})
    @test_throws "the constant -5 of Int128" lower(negative128!, Tuple{Buf, Buf})
end

@testset "the last element of a stepped range" begin
    for (x, y) in ((0, 0), (1, 0), (0, 2), (5, 7), (1000, 3))
        b = zeros(Int32, 1024)
        run_kernel(stepped_last!, Tuple{Buf, Buf}, Int32[x; y; 3:1024], b)
        up = (typemin(Int) + y):3:(typemax(Int) - x)
        down = (typemax(Int) - x):-3:(typemin(Int) + y)
        up32 = (typemin(Int32) + Int32(y)):Int32(3):(typemax(Int32) - Int32(x))
        down32 = (typemax(Int32) - Int32(x)):Int32(-3):(typemin(Int32) + Int32(y))
        l = last((typemax(Int) - x):typemin(Int):(typemin(Int) + y))
        @test b[1:7] == [
            typemax(Int) - last(up), last(down) - typemin(Int),
            typemax(Int32) - last(up32), last(down32) - typemin(Int32),
            l % Int32, l < 0,
            last((typemax(Int32) - Int32(x)):typemin(Int32):(typemin(Int32) + Int32(y))),
        ]
    end
end

@testset "steprange_last agrees with Base" begin
    # Check every 8-bit triple and sample wider types near zero and both limits.
    for T in (Int8, UInt8)
        @test steprange_last_mismatches(typemin(T):typemax(T)) == 0
    end
    for T in (Int16, Int32, Int64, Int128, UInt16, UInt32, UInt64, UInt128)
        xs = unique(
            T[
                typemin(T) .+ (0:3); typemax(T) .- (0:3); (-3:3) .% T;
                typemax(T) .÷ (2:9); typemin(T) .÷ (2:9); typemax(T) .÷ (2:9) .+ one(T);
            ]
        )
        @test steprange_last_mismatches(xs) == 0
    end
end
