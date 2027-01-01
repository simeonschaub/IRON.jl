# Kernels that call functions of numbers with the elements of two tiles, one at a
# time or in lanes, the functions of single numbers that a kernel has, and
# arguments for them. `elementwise.jl` compiles them and computes them on the
# host, and `npu.jl` runs them on a core.

using IRON
using Test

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
# `isinf`, `isfinite` and `copysign`, of each float type.
const CLASS_FUNCTIONS = (
    (x, y) -> ifelse(isinf(x), y, -x), (x, y) -> ifelse(isfinite(x), x, y), (x, y) -> copysign(x, y),
)
const FLOATS = Float32[0, -0.0, 1, -1, Inf, -Inf, NaN, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.0f38, -1.0f-30, 8388609]
# Functions whose results have the sign of their argument, also a zero.
const SIGN_KEEPING = (round, trunc, tanh, sinh, asinh, atan, IRON.erf)
const SMALL_FLOATS = Float32[0, -0.0, -0.2, 0.2, -0.5, 0.5, -3, 3]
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

# Lanes that keep their low bits, in a core that also limits others.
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

# Every shuffle mode of the vector unit on the bytes of `a`, one after the other.
@generated function shuffles!(a::Tile{T, Tuple{L}}, b::Tile{T, Tuple{L}}, o::Tile{T, Tuple{M}}) where {T, L, M}
    V, body = Vec{L ÷ 2, T}, Expr(:block)
    for (k, mode) in enumerate(IRON.SHUFFLE_MODES)
        IRON.shuffle_shape(mode).bits >= 8 * sizeof(T) || continue
        vectors = IRON.shuffle_shape(mode).two ? (:(vload($V, a, 1)), :(vload($V, a, $(L ÷ 2 + 1)))) : (:(vload($V, a, 1)),)
        push!(body.args, :(vstore!(IRON.vshuffled($(vectors...), Val($(QuoteNode(mode)))), o, $((k - 1) * (L ÷ 2) + 1))))
    end
    return :($body; nothing)
end
# What `shuffles!` stores for `a`: the lanes that `IRON.shuffled_bytes` names.
function shuffles(a::Vector{T}) where {T}
    bytes, o = reinterpret(UInt8, a), zeros(T, length(a) ÷ 2, length(IRON.SHUFFLE_MODES))
    for (k, mode) in enumerate(IRON.SHUFFLE_MODES)
        IRON.shuffle_shape(mode).bits >= 8 * sizeof(T) || continue
        o[:, k] = reinterpret(T, bytes[IRON.shuffled_bytes(mode)])
    end
    return vec(o)
end
