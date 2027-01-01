# Tests that run designs on an NPU: products and convolutions on tile kernels,
# fused functions and the runtime sequences they are built on, each result
# against the host. `runtests.jl` includes this file, whose tests run when the
# machine has an NPU (see `npu_present` in `setup.jl`), and it also runs on its own:
#
#     julia --project=test test/npu.jl
#
# The first run compiles the designs, which the on-disk cache then keeps.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

using IRON
using IRON: PLANS, shift_round_saturate
import Microfloats
import IRON.NPUTile as nt
using BFloat16s: BFloat16
import NNlib, SpecialFunctions
using NNlib: relu, softmax, conv, maxpool
using Random: Xoshiro
using Test

# The kernels of functions of numbers, with `test/elementwise.jl`.
@isdefined(OnElements) || include("core_functions.jl")

# The launches of the lists that were run since the plans were last emptied, of
# more than one list in no order.
function made_launches()
    codes = [slot[] for slot in values(IRON.CODE_TABLE.slots)]
    programs = [IRON.LONE_STAGES; [code.program for code in codes if code isa IRON.FusedCode]]
    return [launch for program in programs for entry in values(program.entries.entries) for launch in entry.launches]
end

# What one core running `kernel` on the tiles `a` and `b` leaves in its output
# tile, of type `C`.
function run_on_npu(kernel, a::Array, b::Array, ::Type{C}; stack_size::Int = 1024) where {C <: Tile}
    A, B = Tile{eltype(a), Tuple{size(a)...}}, Tile{eltype(b), Tuple{size(b)...}}
    fa, fb, fc = ObjectFifo{A}("a"), ObjectFifo{B}("b"), ObjectFifo{C}("c")
    rt = Runtime()
    start!(rt, Worker(kernel, [consumer(fa), consumer(fb), producer(fc)]; stack_size))
    fill!(rt, producer(fa), 1)
    fill!(rt, producer(fb), 2)
    drain!(rt, consumer(fc), 3)
    compiled = redirect_stdio(; stdout = devnull, stderr = devnull) do
        IRON.compile(Program(npu2, rt, [A, B, C]))
    end
    c = NPUArray{eltype(C)}(undef, C)
    IRON.run!(compiled, NPUArray(a), NPUArray(b), c)
    IRON.close_design!(compiled)
    return Array(c)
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

# Lanes that are narrowed (`how` as for `NarrowedAndWidened`) and converted to
# `BFloat16` in the same core.
struct NarrowedToFloat{how} end
@inline narrowed(::NarrowedToFloat{how}, v) where {how} =
    how === :wrap ? Vec{16, Int16}(v) : vsrs(Vec{16, Int16}, v, Int32(how))
function (k::NarrowedToFloat)(a::Tile{Int32, Tuple{16}}, b::Tile{Int32, Tuple{16}}, o::Tile{BFloat16, Tuple{16}})
    vstore!(Vec{16, BFloat16}(narrowed(k, vload(Vec{16, Int32}, a, 1))), o, 1)
    return nothing
end

# Sums that are narrowed to `Int16`, in "narrowed lanes that are widened again".
clamped_to_16(x) = clamp(x, Int16)
wrapped_to_16(x) = x % Int16
@fuse clamped_sums(a, b) = Int32.(clamped_to_16.(a * b))
@fuse wrapped_sums(a, b) = Int32.(wrapped_to_16.(a * b))

# Lanes that are narrowed in one of three ways (`how` is the shift of a `vsrs`,
# `:clamp` or `:wrap`) and widened again in the same core.
struct NarrowedAndWidened{N, T, W, how} end
@inline narrowed(::NarrowedAndWidened{N, T, W, how}, v) where {N, T, W, how} =
    how === :clamp ? clamp(v, T) : how === :wrap ? v % T : vsrs(Vec{N, T}, v, Int32(how))
function (k::NarrowedAndWidened{N, T, W})(a::Tile{S, Tuple{N}}, b::Tile{S, Tuple{N}}, o::Tile{W, Tuple{N}}) where {N, T, W, S}
    vstore!(Vec{N, W}(narrowed(k, vload(Vec{N, S}, a, 1))), o, 1)
    return nothing
end

# Copies parts of a tile through cursors of views: the second quarter of `a` through a view of a
# view, and the part that `b` has the number of, which the core computes, into parts of `o`.
function moves_parts!(a::Tile{Int32, Tuple{64}}, b::Tile{Int32, Tuple{16}}, o::Tile{Int32, Tuple{64}})
    part = Tile{Int32, Tuple{16}}
    half = IRON.tile_view(Tile{Int32, Tuple{32}}, a, 0)
    n = Int(@inbounds b[1])
    vstore!(vload(Vec{64, Int32}, IRON.cursor(a, 0)) * Int32(0), IRON.cursor(o, 0))
    vstore!(vload(Vec{16, Int32}, IRON.cursor(IRON.tile_view(part, half, 16), 0)), IRON.cursor(IRON.tile_view(part, o, 32), 0))
    vstore!(vload(Vec{16, Int32}, IRON.cursor(IRON.tile_view(part, a, 16 * n), 0)), IRON.cursor(IRON.tile_view(part, o, 16 * n), 0))
    return nothing
end

# Loops over vectors whose addresses are those of stepped pointers: nested and stepped loops, a
# place that the core reads from `b`, a start in the tile, accesses in an `if`, and a triangle.
function walks_tiles!(a::Tile{Int32, Tuple{64, 4}}, b::Tile{Int32, Tuple{64, 4}}, o::Tile{Int32, Tuple{64, 8}})
    V = Vec{16, Int32}
    n = Int(@inbounds b[1, 1])
    for j in 1:4, i in 1:16:64
        vstore!(vload(V, a, i, j) + vload(V, b, i, j), o, i, j)
    end
    for i in 1:32:64
        vstore!(vload(V, a, i, 1) - vload(V, a, i, n), o, i, 5)
    end
    for i in 1:32:64
        vstore!(vload(V, a, i, 1), o, i + 16, 5)
    end
    for i in 0:3
        x = vload(V, a, 16i + 1, 2)
        i == 2 && (x += vload(V, b, 16i + 1, 2))
        vstore!(x, o, 16i + 1, 6)
    end
    for j in 7:8, i in 1:16:64
        vstore!(zero(V), o, i, j)
    end
    for j in 7:8, i in 1:16:(16 * (j - 6))
        vstore!(vload(V, a, i, j - 4), o, i, j)
    end
    # As often as the core reads from `b`: twice, and not at all.
    for k in 0:(n - 2)
        vstore!(vload(V, a, 16k + 1, 2), o, 16k + 33, 7)
    end
    for k in 0:(n - 4)
        vstore!(vload(V, a, 16k + 1, 2), o, 16k + 1, 1)
    end
    return nothing
end
function walked_tiles(a, b)
    o = zeros(Int32, 64, 8)
    o[:, 1:4] = a + b
    n = b[1, 1]
    for i in (1, 33)
        o[i:(i + 15), 5] = a[i:(i + 15), 1] - a[i:(i + 15), n]
        o[(i + 16):(i + 31), 5] = a[i:(i + 15), 1]
    end
    o[:, 6] = a[:, 2]
    o[33:48, 6] += b[33:48, 2]
    o[1:16, 7] = a[1:16, 3]
    o[1:32, 8] = a[1:32, 4]
    o[33:64, 7] = a[1:32, 2]
    return o
end

# A fused function that shifts its `Int32` lanes right.
halved(v) = v >> 1

# Fused functions of the kind that a user writes for numbers.
squared(x) = x^2
gelu_like(x) = 0.5f0 * x * (1 + tanh(0.7978846f0 * (x + 0.044715f0 * x^3)))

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

# A product whose rows of cores share the tiles of `x`, and whose columns share those of `W`.
function product_by_rows!(y, W, x, parts::Int, groups::Int, tiles)
    tm, tn, Kp = tiles
    j, i = nt.bid(1), nt.bid(2)
    for g in 1:groups
        sums = zeros(Int32, tm, tn)
        for p in 1:parts
            w = nt.load(W, (i, p), (tm, Kp); edge = :overlap)
            sums = muladd(w, nt.load(x, (p, 4 * (g - 1) + j), (Kp, tn); edge = (:overlap, :pad)), sums)
        end
        nt.store(y, (i, 4 * (g - 1) + j), sums; edge = (:overlap, :pad))
    end
    return nothing
end

# The same of the transpose of `W`. With `indexed`, the sums are used so that the tiles are not in strips.
function product_transposed!(y, Wt, x, parts::Int, groups::Int, tiles, indexed)
    tm, tn, Kp = tiles
    j, i = nt.bid(1), nt.bid(2)
    for g in 1:groups
        sums = zeros(Int32, tm, tn)
        for p in 1:parts
            w = nt.load(Wt, (p, i), (Kp, tm); edge = :overlap)
            sums = muladd(w', nt.load(x, (p, 4 * (g - 1) + j), (Kp, tn); edge = (:overlap, :pad)), sums)
        end
        indexed && (sums[1, 1] += Int32(1))
        nt.store(y, (i, 4 * (g - 1) + j), sums; edge = (:overlap, :pad))
    end
    return nothing
end

# A product with a bias whose sums are of `S`, rounded in every step or exact, and results of `Int8`.
# The last tiles of the rows and columns end as `edge` says.
function product_rounded!(y, W, x, b, parts::Int, tiles, ::Type{S}, turned, edge) where {S}
    tm, tn, Kp, shift, last = tiles
    j, i = nt.bid(1), nt.bid(2)
    bias = nt.load(b, (i,), (tm,); edge)
    c = zeros(S, tm, tn) .+ (S === Int32 ? bias : shift_round_saturate.(S, bias, shift))
    for p in 1:parts
        w = turned ? nt.load(W, (p, i), (Kp, tm); edge = (:pad, edge))' : nt.load(W, (i, p), (tm, Kp); edge = (edge, :pad))
        xs = nt.load(x, (p, j), (Kp, tn); edge = (:pad, edge))
        c = S === Int32 ? muladd(w, xs, c) : nt.muladd_rounded(w, xs, c; shift)
    end
    nt.store(y, (i, j), S === Int8 ? c : shift_round_saturate.(Int8, c, last); edge)
    return nothing
end

# Rounded sums of a product as `Int8`, and as `BFloat16` beside them.
function rounded_floats!(z, y, W, x, shifts)
    index = (nt.bid(2), nt.bid(1))
    w, xs = nt.load(W, (nt.bid(2), 1), (32, 64)), nt.load(x, (1, nt.bid(1)), (64, 32))
    c = nt.muladd_rounded(w, xs, zeros(Int16, 32, 32); shift = shifts[1])
    nt.store(y, index, shift_round_saturate.(Int8, c, shifts[2]))
    nt.store(z, index, BFloat16.(Float32.(Int32.(c))))
    return nothing
end

# The low bits of a number as an `S`, as a function that a core can be sent.
low_bits(::Type{S}) where {S} = (x, _) -> x % S

# `f` of the elements of two arrays into `y`, and beside it a rounding of `w` into `z`.
function beside_rounding!(y, z, a, b, w, f)
    index = (nt.bid(1), nt.bid(2))
    nt.store(y, index, f.(nt.load(a, index, (32, 32)), nt.load(b, index, (32, 32))))
    nt.store(z, index, shift_round_saturate.(Int8, nt.load(w, index, (32, 32)), 3))
    return nothing
end

# A rounded product, from 32 to 16 bits, and in the same loop a shift, from 64 to 32 bits, that is narrowed to 8.
function rounded_widths!(y, z, W, x, parts::Int, tiles)
    tm, tn, Kp = tiles
    i, j = nt.bid(2), nt.bid(1)
    c, d = zeros(Int16, tm, tn), zeros(Int32, tm, tn)
    for p in 1:parts
        c = nt.muladd_rounded(nt.load(W, (i, p), (tm, Kp)), nt.load(x, (p, j), (Kp, tn)), c; shift = 5)
        d = d .+ Int32.(shift_round_saturate.(Int8, (Int32.(c) .* Int32(70001)) .>> 4, 17))
    end
    nt.store(y, (i, j), shift_round_saturate.(Int8, c, 4))
    nt.store(z, (i, j), d)
    return nothing
end
# What `product_rounded!` computes, with the rounding of the host.
function rounded_product(W, x, b, (Kp, shift, last), ::Type{S}) where {S}
    c = shift_round_saturate.(S, repeat(b, 1, size(x, 2)), S === Int32 ? 0 : shift)
    for k in Iterators.partition(axes(x, 1), Kp)
        sums = Int64.(W[:, k]) * Int64.(x[k, :])
        c = S === Int32 ? Int32.(c .+ sums) : shift_round_saturate.(S, (Int64.(c) .<< shift) .+ sums, shift)
    end
    return S === Int8 ? c : shift_round_saturate.(Int8, c, last)
end

# Products of parts of tiles that start after their first element: the second part of the weights
# with both parts of `x`, one after the other, added to the second part of the sums. With `turned`
# the weights are those of `W'`.
function product_of_parts!(y, W, x, turned)
    j = nt.bid(1)
    w = nt.load(W, (1, 1), turned ? (32, 128) : (64, 64))
    xs, sums = nt.load(x, (1, j), (32, 32)), zeros(eltype(y), 64, 32)
    for g in 1:2
        part, before = nt.extract(xs, (1, g), (32, 16)), nt.extract(sums, (1, 2), (64, 16))
        product = turned ? muladd(nt.extract(w, (1, 2), (32, 64))', part, before) :
            muladd(nt.extract(w, (1, 2), (64, 32)), part, before)
        sums = nt.insert(sums, (1, 2), product)
    end
    nt.store(y, (1, j), sums)
    return nothing
end

# `a >> 3` in a core that also narrows `b` with `vsrs`, which rounds halves
# upwards: the shifted lanes first, then the narrowed ones.
function shifted_and_narrowed!(a::Tile{T, Tuple{N}}, b::Tile{Int32, Tuple{N}}, o::Tile{T, Tuple{M}}) where {T, N, M}
    vstore!(vload(Vec{N, T}, a, 1) >> 3, o, 1)
    vstore!(vsrs(Vec{N, T}, vload(Vec{N, Int32}, b, 1), Int32(2)), o, N + 1)
    return nothing
end
function shifted_and_narrowed!(a::Tile{Int32, Tuple{16}}, b::Tile{Int32, Tuple{16}}, o::Tile{Int16, Tuple{32}})
    vstore!(clamp(vload(Vec{16, Int32}, a, 1) >> 3, Int16), o, 1)
    vstore!(vsrs(Vec{16, Int16}, vload(Vec{16, Int32}, b, 1), Int32(2)), o, 17)
    return nothing
end

# 2 where `a < b`, 1 where `a == b` and 0 elsewhere.
function orders!(a::Tile{BFloat16, Tuple{N}}, b::Tile{BFloat16, Tuple{N}}, o::Tile{BFloat16, Tuple{N}}) where {N}
    V = Vec{N, BFloat16}
    x, y = vload(V, a, 1), vload(V, b, 1)
    vstore!(vselect(vlt(x, y), V(2), vselect(veq(x, y), V(1), V(0))), o, 1)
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

# Functions for `on_lanes`: `x`, shifted right by `K` and narrowed to `T`, which keeps the
# low bits, and `y` limited to `T`, which makes the whole core saturate.
struct ShiftedNarrowed{T, K} end
(::ShiftedNarrowed{T, K})(x, y) where {T, K} = K == 0 ? x % T : (x >> K) % T
struct SumNarrowed{T} end
(::SumNarrowed{T})(x, y) where {T} = (x + x) % T
struct SquareNarrowed{T} end
(::SquareNarrowed{T})(x, y) where {T} = (x * x) % T
struct Limited{T} end
(::Limited{T})(x, y) where {T} = clamp(y, T)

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
                (x, y) -> max(x, y), (x, y) -> min(x, y), (x, y) -> NNlib.relu(x),
                (x, y) -> sign(x), (x, y) -> clamp(x, -1, 1.5f0), (x, y) -> ifelse(x < y, x, y),
                (x, y) -> ifelse(x <= y, y, x), (x, y) -> ifelse(x == y, x, -y), (x, y) -> ifelse(x != y, 2.0f0, y),
            )
            got = on_lanes(fs, 16, c, d)
            @test agrees(got, fs, c, d)
            # A NaN stays one if it has no sign bit, as that of `Inf - Inf` on a core.
            x = repeat(Float32[NaN, -NaN, Inf, -Inf], 4)
            got = on_lanes(((x, y) -> NNlib.relu(x), (x, y) -> NNlib.relu(x - x)), 16, x, x)
            @test isequal(got[1], repeat(Float32[NaN, 0, Inf, 0], 4)) && all(isnan, got[2])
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
            # The bits of the host, also for infinities and a NaN, if one factor is a number that a `BFloat16` holds.
            fs = ((x, y) -> 3x, (x, y) -> x * -0.5f0)
            x = [special; spread(48)]
            got = on_lanes(fs, 16, x, x)
            @test agrees(got, fs, x, x)
            # An infinity times a widened factor is a NaN.
            product = only(on_lanes(((x, y) -> x * Vec{16, Float32}(Vec{16, BFloat16}(y)),), 16, x, small))
            @test all(isnan, product[isinf.(x)]) && isapprox(product[17:64], (x .* Float32.(BFloat16.(small)))[17:64]; rtol = 5.0e-6)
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
            got = on_lanes(((x, y) -> tanh(x), (x, y) -> IRON.erf(x)), 16, x, x; stack_size = 12288)
            @test all(==(repeat(Float32[1, -1], 8)), got)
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
            # Sums are the nearest `BFloat16`, but that a subnormal number moves one by up to `floatmin`.
            sums = ((x, y) -> x + y, (x, y) -> x - y, (x, y) -> muladd(x, y, x))
            numbers = filter(v -> !(2.0f0^60 < abs(v) < Inf32), reinterpret(BFloat16, UInt16.(0:65535)))
            some = rand(Xoshiro(3), numbers, 1024)
            for other in (rand(Xoshiro(4), numbers, 1024), -some, filter(issubnormal, numbers)[1:128], BFloat16[0, -0.0, Inf, -Inf, NaN, 1, -1, 2])
                other = repeat(other, 1024 ÷ length(other))
                for N in (16, 32), (got, f) in zip(on_lanes(sums, N, some, other), sums)
                    want = BFloat16.(f.(Float32.(some), Float32.(other)))
                    off = [any(issubnormal, (x, y, w)) ? floatmin(BFloat16) : zero(w) for (x, y, w) in zip(some, other, want)]
                    @test all(isnan(w) ? isnan(g) : g == w || abs(g - w) <= o for (g, w, o) in zip(got, want, off))
                end
            end
            # The product of two widened lanes is exact, and that of one with a `Float32` has the
            # bits that the products of all limbs give.
            wide(v::Vec{N}) where {N} = Vec{N, Float32}(v)
            in_limbs(a, b) = IRON.limbs_muladd(IRON.bf16_limbs3(a), IRON.bf16_limbs3(b), zero(a))
            products = (
                (x, y) -> wide(x) * wide(y), (x, y) -> in_limbs(wide(x), wide(y)),
                (x, y) -> wide(x) * (wide(y) + 1.0f0 / 3), (x, y) -> in_limbs(wide(x), wide(y) + 1.0f0 / 3),
            )
            some = filter(v -> v == 0 || 2.0f0^-40 < abs(v) < 2.0f0^40, numbers)
            x, y = rand(Xoshiro(5), some, 1024), rand(Xoshiro(6), some, 1024)
            for N in (16, 32)
                got = on_lanes(products, N, x, y, Float32)
                @test got[1] == got[2] == Float32.(x) .* Float32.(y)
                @test got[3] == got[4]
            end
            # The approximations of `@fastmath`, in relative terms: a unit in the last place is
            # between 2^-8 and 2^-7 of the value.
            for N in (16, 32), (f, exact, limit, error) in (
                        (x -> @fastmath(tanh(x)), tanh, Inf, 0.082), (x -> @fastmath(exp2(x)), exp2, 126, 0.062),
                        (x -> @fastmath(exp(x)), exp, 10, 0.086), (x -> @fastmath(exp(x)), exp, 86, 0.36),
                    )
                got = reduce(vcat, only(on_lanes(((x, y) -> f(x),), N, part, part)) for part in map(collect, Iterators.partition(x, 1024)))
                @test all(abs(g / exact(big(v)) - 1) < error for (g, v) in zip(got, x) if 0 < abs(v) <= limit)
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
            e = Float32[[254 * rand(r, Float32) - 126.5f0 for _ in 1:500]; -126; 127; 0; 1; -1; 0.5; -0.5; 126.99; -125.99; 10; 64; -64]
            e = clamp.(e, -126, 127)
            t = clamp.(0.3f0 .* e, -37.75f0, 38.0f0)
            got = on_lanes(((x, y) -> exp2(x), (x, y) -> exp10(y)), 16, e, t)
            @test relative(got[1], exp2, e) < 1.2e-5 && relative(got[2], exp10, t) < 1.2e-5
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
            # Single numbers are computed as `Float32` lanes are, and those of `BFloat16` rounded once. Lanes of
            # `BFloat16` have a `logistic` of their own.
            fs = ((x, y) -> IRON.inverse_sqrt(x), (x, y) -> IRON.logistic(x))
            for numbers in (x, h)
                lanes = on_lanes(fs, 16, Float32.(numbers), Float32.(numbers))
                @test isequal(on_core(fs, numbers, numbers), [eltype(numbers).(l) for l in lanes])
            end
        end

        @testset "reciprocals of infinite Float32 lanes" begin
            x = Float32[Inf, -Inf, 1, -1, 0.5, 2, 4, 1.0f30, 3, 5, 7, 9, 11, 13, 15, 17]
            y = Float32[2, 2, 0, 3, Inf, 1, -4, 6, 1, 1, 1, 1, 1, 1, 1, 1]
            got = on_lanes(((x, y) -> inv(x), (x, y) -> y / x), 16, x, y; stack_size = 12288)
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

        @testset "NaNs and infinities that a kernel asks for" begin
            fs = (
                (x, y) -> ifelse(isnan(x), y, x), (x, y) -> ifelse(isinf(x), y, x), (x, y) -> ifelse(isfinite(x), x, y),
                (x, y) -> ifelse(isnan(x), x, ifelse(isnan(y), y, max(x, y))),
            )
            for (T, lanes) in ((Float32, (16,)), (BFloat16, (16, 32))), N in lanes
                x = repeat(T[NaN, -NaN, Inf, -Inf, 0, 1, -1, floatmax(T), -floatmax(T), 0.5, 100, -3, 2, -2, 7, 8], 8)
                y = circshift(x, 5)
                for (got, f) in zip(on_lanes(fs, N, x, y), fs)
                    @test isequal(got, f.(x, y))
                end
            end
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

        @testset "subtracting a widened vector" begin
            # Small integers: aligning either operand to the other drops no
            # bits, so the core's adder, which does not round correctly, is
            # exact. No difference is zero, which the adder gives as `+0.0`.
            a = Float32[3i - 20 for i in 1:16]
            b = BFloat16[7 - i for i in 1:16]
            c = run_on_npu(subtracts_widened!, a, b, Tile{Float32, Tuple{16}})
            @test c == a .- Float32.(b)
        end

        @testset "every shuffle mode moves the bytes it is said to" begin
            # All bytes differ, and the lanes of 16 and 32 bits include those of a NaN.
            for (T, L) in ((Int8, 128), (BFloat16, 64), (Int32, 32))
                a = collect(reinterpret(T, UInt8.(L == 128 ? (0:127) : (128:255))))
                c = run_on_npu(shuffles!, a, a, Tile{T, Tuple{56 * L ÷ 2}})
                @test reinterpret(UInt8, c) == reinterpret(UInt8, shuffles(a))
            end
        end

        @testset "cursors of views" begin
            a = Int32.(1:64)
            c = run_on_npu(moves_parts!, a, fill(Int32(3), 16), Tile{Int32, Tuple{64}})
            @test c == [zeros(Int32, 32); a[17:32]; a[49:64]]
        end

        @testset "loops that carry pointers" begin
            a, b = reshape(Int32.(1:256), 64, 4), reshape(Int32.(1000 .+ 3 .* (1:256)), 64, 4)
            b[1, 1] = 3
            @test run_on_npu(walks_tiles!, a, b, Tile{Int32, Tuple{64, 8}}) == walked_tiles(a, b)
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
            for (N, S, T) in (
                    (16, Int32, Int16), (16, Int32, Int8), (32, Int32, Int16), (32, Int32, Int8), (64, Int32, Int8),
                    (32, Int16, Int8), (64, Int16, Int8), (16, Int64, Int16),
                )
                w, d = 8 * sizeof(S), 8 * sizeof(T)
                edges = S[typemin(S), typemax(S), S(1) << (w - 2), -(S(1) << (w - 2)), S(1) << (d - 1), -(S(1) << (d - 1)) - S(1), -1, 0]
                x, y = [edges; rand(Xoshiro(N + d), S, 56)], repeat(limits, 4)
                fs = Any[ShiftedNarrowed{T, 0}(), Limited{T}()]
                # Lanes are shifted and multiplied a whole register at a time.
                if N * w == 512
                    append!(fs, ShiftedNarrowed{T, k}() for k in unique((1, 3, w - d - 1, w - d, w - d + 1, w - 1)))
                    push!(fs, SumNarrowed{T}())
                    S === Int64 || push!(fs, SquareNarrowed{T}())
                end
                @test on_lanes(Tuple(fs), N, x, y, T) == [f.(x, y) for f in fs]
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
            # The same in one stage of a fused function: the sums of a product
            # of `Int8`, most of which are not an `Int16`.
            A, B = rand(Xoshiro(5), Int8, 64, 128), rand(Xoshiro(6), Int8, 128, 128)
            sums = Int32.(A) * Int32.(B)
            @test count(sums .!= clamped_to_16.(sums)) > 2000
            @test Array(clamped_sums(NPUArray(A), NPUArray(B))) == Int32.(clamped_to_16.(sums))
            @test Array(wrapped_sums(NPUArray(A), NPUArray(B))) == Int32.(wrapped_to_16.(sums))
            IRON.empty_plans!()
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

        @testset "larger and smaller integers of a part of a register" begin
            fs = ((x, y) -> max(x, y), (x, y) -> min(x, y))
            for (T, N) in ((Int8, 16), (Int8, 32), (Int8, 64), (Int16, 8), (Int16, 16), (UInt16, 8), (UInt16, 16), (Int32, 8), (Int32, 16))
                x, y = rand(Xoshiro(N), T, 64), rand(Xoshiro(N + 1), T, 64)
                x[1:4], y[1:4] = [typemin(T), typemax(T), zero(T), T(5)], [typemax(T), typemin(T), zero(T), T(5)]
                @test agrees(on_lanes(fs, N, x, y), fs, x, y)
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
            # A shift rounds down next to a narrowing that rounds halves upwards.
            for (T, N) in ((Int8, 64), (Int16, 32), (Int32, 16))
                a, b = rand(rng, T(-100):T(100), N), rand(rng, Int32(-100):Int32(100), N)
                a[1:4] .= (4, -4, 12, -12)
                b[1:4] .= (2, -2, 6, -6)
                O = T === Int32 ? Int16 : T
                c = run_on_npu(shifted_and_narrowed!, a, b, Tile{O, Tuple{2N}})
                @test c[1:N] == a .>> 3
                @test c[(N + 1):end] == (b .+ 2) .>> 2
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
end

# The floor of a softmax written out, in "lock instructions that are too close".
softmax_floor(x) = IRON.above_softmax_floor(x)

if npu_present()
    @testset "on the NPU" begin
        rng = Xoshiro(7)
        # Small integers, so that every product and sum is exact in `Float32` and
        # in `BFloat16` and the results are compared for equality.
        ints(dims...) = BFloat16.(rand(rng, -4:4, dims...))
        exact(x) = Float32.(Float64.(x))

        # A design that adds one to 256 words at a time, for host buffers of `n` words.
        words(n) = Tile{Int32, Tuple{n}}
        function add_one_tile(a, b)
            for i in 1:256
                b[i] = a[i] + Int32(1)
            end
            return nothing
        end
        function program(n)
            of_in, of_out = ObjectFifo{words(256)}("in"), ObjectFifo{words(256)}("out")
            rt = Runtime()
            start!(rt, Worker(add_one_tile, [consumer(of_in), producer(of_out)]))
            fill!(rt, producer(of_in), 1)
            drain!(rt, consumer(of_out), 2)
            return Program(npu2, rt, [words(n), words(n)])
        end

        @testset "a memory tile that sends what it keeps" begin
            object, strips = Tile{Int8, Tuple{16, 32}}, x -> PermutedDimsArray(reshape(x, 8, 2, 32), (1, 3, 2))
            pass_on!(y, x) = (copyto!(y, x); nothing)
            function kept(K, times)
                rt = Runtime()
                a_in, a, c = ObjectFifo{object}("a_in"), ObjectFifo{object}("a"; to_stream = strips), ObjectFifo{object}("c")
                start!(rt, Worker(pass_on!, [producer(c), consumer(a)]))
                link!(rt, a_in => a; kept = 65536, col = 0)
                fill!(rt, producer(a_in), 1; repeat = times, wait = true)
                drain!(rt, consumer(c), 2; repeat = times)
                return Program(npu2, rt, [Tile{Int8, Tuple{16, K}}, Tile{Int8, Tuple{16, K}}])
            end
            compiled = quiet(() -> IRON.compile(kept(1024, 5); checkpoint = true))
            # Sent once by the host, twice up to 64 times, and every time beyond that or where it does not fit.
            for (K, times) in ((1024, 5), (1024, 32), (1024, 33), (1024, 63), (1024, 64), (1024, 65), (4096, 40), (8192, 3))
                sequence = quiet(() -> IRON.instructions(compiled, kept(K, times)))
                x = rand(rng, Int8, 16, K)
                y = NPUArray(zeros(Int8, 16, K))
                IRON.run!(sequence, NPUArray(x), y)
                @test Array(y) == mapslices(tile -> vec(collect(strips(tile))), reshape(x, 512, :); dims = 1) |> y -> reshape(y, 16, K)
            end
            IRON.close_design!(compiled)
        end

        @testset "two links that keep what they send on one memory tile" begin
            compiled = quiet(() -> IRON.compile(two_kept_program(1024, 5); checkpoint = true))
            for (K, times) in ((1024, 5), (2048, 7))
                sequence = quiet(() -> IRON.instructions(compiled, two_kept_program(K, times)))
                a, b = rand(rng, Int8, 16, K), rand(rng, Int8, 16, K)
                c = NPUArray(zeros(Int8, 16, K * times))
                IRON.run!(sequence, NPUArray(a), NPUArray(b), c)
                @test Array(c) == repeat(a .+ b, 1, times)
            end
            IRON.close_design!(compiled)
        end

        @testset "another sequence on a compiled design" begin
            compiled = quiet(() -> IRON.compile(program(256); checkpoint = true))
            for n in (256, 1024, 4096)
                sequence = quiet(() -> IRON.instructions(compiled, program(n)))
                x = NPUArray(rand(rng, Int32(-100):Int32(100), n))
                y = NPUArray(zeros(Int32, n))
                IRON.run!(sequence, x, y)
                @test Array(y) == Array(x) .+ Int32(1)
            end
            # Closing the design releases the instruction buffers of its
            # sequences with its own, and a sequence opens it again.
            sequence = quiet(() -> IRON.instructions(compiled, program(1024)))
            x, y = NPUArray(rand(rng, Int32(-100):Int32(100), 1024)), NPUArray(zeros(Int32, 1024))
            IRON.run!(sequence, x, y)
            @test haskey(compiled.open.instructions, sequence)
            IRON.close_design!(compiled)
            @test compiled.open === nothing
            fill!(y, 0)
            IRON.run!(sequence, x, y)
            @test Array(y) == Array(x) .+ Int32(1)
            @test collect(keys(compiled.open.instructions)) == [sequence]
            IRON.close_design!(compiled)
        end

        @testset "objects of pieces of two buffers" begin
            local rng = Xoshiro(29)
            of_in, of_out = ObjectFifo{words(256)}("in"), ObjectFifo{words(256)}("out")
            rt = Runtime()
            start!(rt, Worker(add_one_tile, [consumer(of_in), producer(of_out)]))
            # The first 100 words of an object are of one buffer and the other 156 of
            # the other.
            parts = [i => A -> view(A, :, j) for j in 1:4 for i in 1:2]
            fill!(rt, producer(of_in), parts)
            drain!(rt, consumer(of_out), 3)
            shapes = ((100, 4), (156, 4), (256, 4))
            compiled = quiet(() -> IRON.compile(Program(npu2, rt, [Tile{Int32, Tuple{s...}} for s in shapes])))
            x, y = (rand(rng, Int32(-100):Int32(100), s) for s in shapes)
            z = NPUArray(zeros(Int32, 256, 4))
            IRON.run!(compiled, NPUArray(x), NPUArray(y), z)
            @test Array(z) == vcat(x, y) .+ Int32(1)
        end

        @testset "parts of an array on the host" begin
            compiled = quiet(() -> IRON.compile(program(256)))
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
            # A launch that read `q` as it stored gave a wrong product: the product is
            # stored into an array of its own and copied into `q` (see `stage_steps`).
            local rng = Xoshiro(7)
            Q = BFloat16.(rand(rng, -1:1, 64, 1024))
            S = BFloat16.((rand(rng, 1024, 1024) .< 0.01) .* rand(rng, (-1, 1), 1024, 1024))
            q, s = NPUArray(Q), NPUArray(S)
            @fuse reshape(q, 64, 1024) .= BFloat16.(q * s)
            @test Array(q) == BFloat16.(Float32.(Q) * Float32.(S))
            copyto!(q, Q)
            d = NPUArray{BFloat16}(undef, 64, 1024)
            @fuse d .= BFloat16.(q * s)
            @test Array(q) == Q && Array(d) == BFloat16.(Float32.(Q) * Float32.(S))
        end

        @testset "numbers fused into products, and launches of one buffer" begin
            local rng = Xoshiro(8)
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

        @testset "plain products of any size" begin
            IRON.empty_plans!()
            # Whole tiles, columns and rows that are not, the smallest sizes, odd
            # sizes that take stand-ins, very tall and very wide ones, and more
            # rows than one pass over the array takes.
            shapes = [
                (64, 64, 64), (130, 700, 300), (16, 64, 16), (18, 66, 19), (63, 65, 33), (10, 64, 100),
                (2050, 64, 20), (16, 64, 4100), (1100, 130, 257), (62, 64, 63),
            ]
            for (M, K, N) in shapes
                A, B = ints(M, K), ints(K, N)
                C = quiet(() -> NPUArray(A) * NPUArray(B))
                @test Array(C) == exact(A) * exact(B)
            end
            # A size that is no multiple of the tiles.
            let
                A, B = ints(130, 700), ints(700, 300)
                C = quiet(() -> NPUArray(A) * NPUArray(B))
                @test Array(C) == exact(A) * exact(B)
            end
        end

        @testset "fused products of any size" begin
            IRON.empty_plans!()
            # The last has rounds that are joined over the rows of cores, with a bias in each.
            for (M, K, N) in [(512, 784, 1024), (130, 700, 300), (100, 130, 77), (16, 64, 16), (33, 65, 127), (3072, 128, 32)]
                A, B, v = ints(M, K), ints(K, N), ints(M)
                a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
                expected = max.(exact(A) * exact(B) .+ exact(v), 0)
                c = quiet(() -> @fuse relu.(a * b .+ bias))
                @test Array(c) == expected
                h = quiet(() -> @fuse BFloat16.(relu.(a * b .+ bias)))
                @test Array(h) == BFloat16.(expected)
                # A number that the cores take at run time: another value is the
                # same launch.
                for x in (0.5f0, -1.7f0)
                    s = quiet(() -> @fuse x .* (a * b))
                    @test Array(s) ≈ x .* (exact(A) * exact(B))
                end
            end
            # The softmax of columns that a tile holds.
            for (M, K, N) in [(10, 512, 1000), (64, 100, 77), (3, 70, 16)]
                A, B, v = ints(M, K) ./ BFloat16(8), ints(K, N) ./ BFloat16(8), ints(M)
                a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
                p = quiet(() -> @fuse softmax(a * b .+ bias; dims = 1))
                @test isapprox(Array(p), softmax(exact(A) * exact(B) .+ exact(v); dims = 1); rtol = 1.0e-4, atol = 1.0e-7)
            end
        end

        @testset "networks of any size" begin
            IRON.empty_plans!()
            @fuse function network(x, W1, b1, W2, b2, W3, b3)
                h1 = BFloat16.(relu.(W1 * x .+ b1))
                h2 = BFloat16.(relu.(W2 * h1 .+ b2))
                return softmax(W3 * h2 .+ b3; dims = 1)
            end
            for (d0, d1, d2, d3, N) in [(784, 512, 512, 10, 1024), (100, 512, 256, 10, 300), (784, 300, 100, 10, 1000), (66, 130, 258, 7, 50)]
                X = ints(d0, N)
                W = [BFloat16.(rand(rng, -2:2, o, i)) ./ BFloat16(16) for (o, i) in ((d1, d0), (d2, d1), (d3, d2))]
                b = [ints(o) ./ BFloat16(4) for o in (d1, d2, d3)]
                arrays = map(NPUArray, (X, W[1], b[1], W[2], b[2], W[3], b[3]))
                p = quiet(() -> network(arrays...))
                expected = network(map(exact, (X, W[1], b[1], W[2], b[2], W[3], b[3]))...)
                @test isapprox(Array(p), expected; rtol = 5.0e-2, atol = 1.0e-3)
                @test all(x -> isapprox(x, 1; atol = 1.0e-5), sum(Array(p); dims = 1))
            end
            IRON.empty_plans!()
        end

        @testset "Int8 products of any size" begin
            IRON.empty_plans!()
            small(T, dims...) = rand(rng, T(-9):T(9), dims...)
            layer(A, B, v, shift; f = relu) = shift_round_saturate.(Int8, f.(Int32.(A) * Int32.(B) .+ v), shift)
            # Rows, `K` and columns that are not whole tiles; a last tile along
            # `K` that the host fills up; fewer than four tiles of columns; and
            # sizes that are not whole 32-bit words, which take stand-ins.
            shapes = [(132, 700, 300), (100, 132, 77), (20, 40, 100), (96, 70, 33)]
            for (M, K, N) in shapes
                A, B, v = small(Int8, M, K), small(Int8, K, N), small(Int32, M)
                a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
                h = quiet(() -> @fuse shift_round_saturate.(Int8, relu.(a * b .+ bias), 3))
                @test Array(h) == layer(A, B, v, 3)
            end
            A, B = small(Int8, 132, 700), small(Int8, 700, 300)
            @test Array(quiet(() -> NPUArray(A) * NPUArray(B))) == Int32.(A) * Int32.(B)
            # A network whose layers are not whole tiles is one launch.
            IRON.empty_plans!()
            @fuse function quantized(x, W1, b1, W2, b2, W3, b3, shift)
                h1 = shift_round_saturate.(Int8, relu.(W1 * x .+ b1), shift)
                h2 = shift_round_saturate.(Int8, relu.(W2 * h1 .+ b2), shift)
                return shift_round_saturate.(Int8, W3 * h2 .+ b3, shift)
            end
            X = small(Int8, 784, 1000)
            W = [small(Int8, o, i) for (o, i) in ((300, 784), (100, 300), (10, 100))]
            b = [small(Int32, o) for o in (300, 100, 10)]
            y = quiet(() -> quantized(map(NPUArray, (X, W[1], b[1], W[2], b[2], W[3], b[3]))..., 7))
            expected = layer(W[3], layer(W[2], layer(W[1], X, b[1], 7), b[2], 7), b[3], 7; f = identity)
            @test Array(y) == expected
            IRON.empty_plans!()
        end

        @testset "right shifts in fused functions" begin
            IRON.empty_plans!()
            small(T, dims...) = rand(Xoshiro(11), T(-9):T(9), dims...)
            A, B, v = small(Int8, 132, 700), small(Int8, 700, 300), small(Int32, 132)
            a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
            shifted = halved.(Int32.(A) * Int32.(B) .+ v)
            # With and without the narrowing that sets the rounding of the cores.
            h = quiet(() -> @fuse shift_round_saturate.(Int8, halved.(a * b .+ bias), 3))
            @test Array(h) == shift_round_saturate.(Int8, shifted, 3)
            h = quiet(() -> @fuse halved.(a * b .+ bias))
            @test Array(h) == shifted
            IRON.empty_plans!()
        end

        @testset "functions of numbers in fused functions" begin
            IRON.empty_plans!()
            A, B, v = ints(16, 64) ./ BFloat16(8), ints(64, 16) ./ BFloat16(4), ints(16) ./ BFloat16(2)
            a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
            product = exact(A) * exact(B) .+ exact(v)
            # Exact for these values, which are eighths.
            for f in (squared, x -> abs(x) - x^3, x -> clamp(x, -1, 0.5f0), x -> round(4x) + floor(x), x -> ifelse(x < 0.25f0, -x, x), x -> copysign(x + 1, x))
                c = quiet(() -> @fuse f.(a * b .+ bias))
                @test Array(c) == f.(product)
            end
            for f in (tanh, NNlib.sigmoid, x -> sqrt(abs(x)) / (abs(x) + 1), gelu_like, x -> exp2(x) * IRON.inverse_sqrt(abs2(x) + 1))
                c = quiet(() -> @fuse f.(a * b .+ bias))
                @test isapprox(Array(c), Float32.(f.(Float64.(product))); rtol = 1.0e-4, atol = 1.0e-5)
            end
            # Logarithms, sines and their relatives; `IRON.erf` is on the host what it is on a core.
            for f in (x -> log1p(abs(x)), sin, x -> IRON.erf(x / 8), atan, x -> abs(x)^1.5f0, NNlib.mish)
                c = quiet(() -> @fuse f.(a * b .+ bias))
                @test isapprox(Array(c), Float32.(f.(Float64.(product))); rtol = 1.0e-4, atol = 1.0e-5)
            end
            # Several of them in one function need more stack than the 4096 bytes
            # of these designs, which tile kernels have.
            for f in (x -> log1p(abs(x)) + sin(x), x -> IRON.erf(x / 8) * abs(x)^1.5f0 + atan(x))
                c = Array(quiet(() -> @fuse f.(a * b .+ bias)))
                @test isapprox(c, Float32.(f.(Float64.(product))); rtol = 1.0e-4, atol = 1.0e-5)
                IRON.empty_plans!()
            end
            h = quiet(() -> @fuse BFloat16.(squared.(a * b .+ bias)))
            @test Array(h) == BFloat16.(squared.(product))

            small(T, dims...) = rand(Xoshiro(12), T(-9):T(9), dims...)
            A, B, v = small(Int8, 16, 64), small(Int8, 64, 16), small(Int32, 16)
            a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
            product = Int32.(A) * Int32.(B) .+ v
            for f in (squared, x -> abs(x) - sign(x), x -> ifelse(x <= Int32(3), -x, x * Int32(3)), x -> clamp(~x, Int32(-20), Int32(30)) << 1)
                c = quiet(() -> @fuse f.(a * b .+ bias))
                @test Array(c) == f.(product)
            end
            c = quiet(() -> @fuse shift_round_saturate.(Int8, squared.(a * b .+ bias), 5))
            @test Array(c) == shift_round_saturate.(Int8, squared.(product), 5)
            IRON.empty_plans!()
        end

        @testset "numbers of every type in fused functions" begin
            run(f) = Array(quiet(f))
            IRON.empty_plans!()
            A, B = ints(32, 48), ints(48, 16)
            a, b = NPUArray(A), NPUArray(B)
            product = exact(A) * exact(B)
            # A `Float64` is taken as a `Float32`.
            for v in (-3, Int32(-3), Int16(-5), Int8(-128), 0x03, 0xffff, UInt64(3), true, BFloat16(3), 0.3f0, 0.1)
                want = product .* Float32(v) .+ Float32(v)
                @test isapprox(run(() -> @fuse Float32.(a * b .* v .+ v)), want; rtol = 1.0e-5)
            end
            @test run(() -> @fuse BFloat16.(a * b ./ size(b, 2))) == BFloat16.(product ./ 16)
            # One that a `Float32` is too small for is not taken as infinite.
            @test_throws "too large for a `Float32`" run(() -> @fuse a * b .* 1.0e300)
            # The function of a layer, with the number in it twice.
            for v in (-7, Int8(-5), 0xff, true)
                @test run(() -> @fuse BFloat16.(relu.(a * b .+ v) .* v)) == BFloat16.(relu.(product .+ v) .* v)
            end
            @test run(() -> @fuse BFloat16.(relu.(a * b .* 3) .- 2)) == BFloat16.(relu.(product .* 3) .- 2)
            @test_throws "Float64" run(() -> @fuse a * b .* 0.1)
            A, B = rand(rng, Int8(-5):Int8(5), 32, 48), rand(rng, Int8(-5):Int8(5), 48, 16)
            a, b = NPUArray(A), NPUArray(B)
            product = Int32.(A) * Int32.(B)
            for v in (Int32(-3), Int16(-3), 0x03, true)
                @test run(() -> @fuse a * b .* v .+ v) == product .* v .+ v
            end
            IRON.empty_plans!()
        end
        @testset "destinations of another element type" begin
            # A destination of `BFloat16` stores what the expression computes
            # converted, in the cores: with a function, without one, by `mul!`,
            # and of a convolution.
            IRON.empty_plans!()
            A, B, v = ints(130, 700), ints(700, 300), ints(130)
            a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
            product = exact(A) * exact(B)
            h = NPUArray{BFloat16}(undef, 130, 300)
            quiet(() -> @fuse h .= relu.(a * b .+ bias))
            @test Array(h) == BFloat16.(max.(product .+ exact(v), 0))
            quiet(() -> @fuse h .= a * b)
            @test Array(h) == BFloat16.(product)
            fill!(h, zero(BFloat16))
            quiet(() -> mul!(h, a, b))
            @test Array(h) == BFloat16.(product)
            x, w = ints(16, 16, 1, 8), ints(5, 5, 1, 6)
            y = NPUArray{BFloat16}(undef, 12, 12, 6, 8)
            quiet(() -> @fuse y .= conv(NPUArray(x), NPUArray(w)))
            @test Array(y) == BFloat16.(conv(exact(x), exact(w)))
            IRON.empty_plans!()
        end

        @testset "operands in lower precision of any size" begin
            IRON.empty_plans!()
            F6 = Microfloats.Float6_E2M3FN
            kinds = [
                W -> NPUArray(Microfloats.Float8_E4M3FN.(W)),
                W -> IRON.QuantizedMatrix{Packed{F6}}(F6.(W)),
                W -> IRON.QuantizedMatrix{MX{F6}}(W),
            ]
            for make in kinds
                # Rows that are not whole bands, which the last band stores as
                # the last 64 rows, and `K` and columns that are not whole tiles.
                W, X, v = Float32.(rand(rng, -2:2, 160, 144)), ints(144, 300), ints(160)
                a, x, bias = make(W), NPUArray(X), NPUArray(v)
                # For these values the matrix holds what it was given.
                @test Float32.(Array(a)) == W
                h = quiet(() -> @fuse BFloat16.(relu.(a * x .+ bias)))
                @test Array(h) == BFloat16.(max.(W * exact(X) .+ exact(v), 0))
                W, X = Float32.(rand(rng, -2:2, 96, 64)), ints(64, 16)
                @test Array(quiet(() -> make(W) * NPUArray(X))) == W * exact(X)
            end
            IRON.empty_plans!()
        end

        @testset "halves round to the even next to decoded weights" begin
            # The decoding widens lanes of `Int8`, which must not change how
            # the core rounds its `BFloat16` results.
            IRON.empty_plans!()
            W = Float32.(rand(rng, -2:2, 64, 64)) ./ 2
            X = Float32.(rand(rng, -80:80, 64, 32))
            wanted = BFloat16.(W * X)
            rounded = count(i -> Float32(wanted[i]) != (W * X)[i], eachindex(wanted))
            @test rounded > 100
            for make in (
                    W -> IRON.QuantizedMatrix{Packed{Microfloats.Float4_E2M1FN}}(W),
                    W -> IRON.QuantizedMatrix{MX{Microfloats.Float6_E2M3FN}}(W),
                    W -> IRON.QuantizedMatrix{MX{Int8}}(W),
                )
                a, x = make(W), NPUArray(BFloat16.(X))
                @test Float32.(Array(a)) == W
                @test Array(quiet(() -> @fuse BFloat16.(a * x))) == wanted
            end
            IRON.empty_plans!()
        end

        @testset "layers that are a launch each, and one of them alone" begin
            # Three layers on MX weights. The second and the third read a
            # `reshape` of what the layer before stored, and a launch has no
            # two arrays on the same memory, so each is a launch. The second
            # alone has other tiles, on a design of its own.
            IRON.empty_plans!()
            F6 = Microfloats.Float6_E2M3FN
            mx(W) = IRON.QuantizedMatrix{MX{F6}}(W)
            Ws = [Float32.(rand(rng, -2:2, o, i)) for (o, i) in ((300, 784), (100, 100), (10, 50))]
            X, vs = ints(784, 1000), [ints(o) for o in (300, 100, 10)]
            w, b, x = map(mx, Ws), map(NPUArray, vs), NPUArray(X)
            h1, h2, y = (NPUArray(zeros(BFloat16, d)) for d in ((300, 1000), (100, 3000), (10, 6000)))
            layers!() = @fuse begin
                h1 .= BFloat16.(relu.(w[1] * x .+ b[1]))
                h2 .= BFloat16.(relu.(w[2] * reshape(h1, 100, :) .+ b[2]))
                y .= BFloat16.(w[3] * reshape(h2, 50, :) .+ b[3])
            end
            @test length(IRON.launches_of(IRON.statements_of(layers!))) == 3
            quiet(layers!)
            # Each layer against the host's on what the layer before it
            # stored, to a step of `BFloat16`: the cores round a sum halfway
            # between two of them to either.
            held = [Float32.(Array(a)) for a in w]
            near(got, want) = all(abs.(Float32.(Array(got)) .- want) .<= abs.(want) ./ 128 .+ 1.0f-5 * maximum(abs, want))
            layer(i, input; f = identity) = f.(held[i] * Float32.(Array(input)) .+ exact(vs[i]))
            @test near(h1, layer(1, x; f = v -> max(v, 0)))
            @test near(h2, layer(2, reshape(Array(h1), 100, :); f = v -> max(v, 0)))
            @test near(y, layer(3, reshape(Array(h2), 50, :)))
            built = length(IRON.TILE_DESIGNS)
            alone = quiet(() -> @fuse BFloat16.(relu.(w[2] * reshape(h1, 100, :) .+ b[2])))
            @test length(IRON.TILE_DESIGNS) == built + 1
            @test Array(alone) == Array(h2)
            # A call that only collects its stages leaves nothing that a call which runs takes.
            again!(h) = @fuse h .= BFloat16.(relu.(w[2] * reshape(h1, 100, :) .+ b[2]))
            fill!(h2, 0)
            @test length(IRON.statements_of(again!, h2)) == 1 && iszero(Array(h2))
            quiet(() -> again!(h2))
            @test Array(h2) == Array(alone)
            IRON.empty_plans!()
        end

        @testset "stages that read what their run stores" begin
            IRON.empty_plans!()
            # A product that reads a `reshape` of what the one before it
            # stores, from a padded stand-in (50 rows along `K`) and where it
            # is (64).
            for M in (50, 64)
                W1, X, W2 = ints(M, 64), ints(64, 256), ints(32, M)
                w1, x, w2 = map(NPUArray, (W1, X, W2))
                h, y = NPUArray{BFloat16}(undef, M, 256), NPUArray{Float32}(undef, 32, 256)
                quiet() do
                    @fuse begin
                        h .= w1 * x
                        y .= w2 * reshape(h, :, size(h, 2))
                    end
                end
                H = BFloat16.(exact(W1) * exact(X))
                @test Array(h) == H
                @test Array(y) == exact(W2) * exact(H)
                IRON.empty_plans!()
            end
            # A batch of one image, run as one of four on stand-ins: the first
            # convolution reads the array that the second stores.
            A0, V1, V2 = ints(12, 12, 1, 1), ints(1, 1, 1, 4), ints(1, 1, 4, 1)
            a, v1, v2 = map(NPUArray, (A0, V1, V2))
            b = NPUArray{BFloat16}(undef, 12, 12, 4, 1)
            quiet() do
                @fuse begin
                    b .= BFloat16.(conv(a, v1))
                    a .= BFloat16.(conv(b, v2))
                end
            end
            B = BFloat16.(conv(exact(A0), exact(V1)))
            @test Array(b) == B
            @test Array(a) == BFloat16.(conv(exact(B), exact(V2)))
            # Kernels that the convolution before computes.
            X0, U, I0 = ints(3, 3, 1, 4), ints(1, 1, 1, 2), ints(8, 8, 2, 4)
            x0, u, images = map(NPUArray, (X0, U, I0))
            k, y = NPUArray{BFloat16}(undef, 3, 3, 2, 4), NPUArray{BFloat16}(undef, 6, 6, 4, 4)
            quiet() do
                @fuse begin
                    k .= BFloat16.(conv(x0, u))
                    y .= BFloat16.(conv(images, k))
                end
            end
            K = BFloat16.(conv(exact(X0), exact(U)))
            @test Array(k) == K
            @test Array(y) == BFloat16.(conv(exact(I0), exact(K)))
            IRON.empty_plans!()
        end

        @testset "tasks that need the same new design" begin
            # Each of them plans the launch and runs it: there is one plan in
            # the end, and the launches run one after another. That a build is
            # made once while tasks wait for it is tested on the host, where
            # it can be held back ("plans and designs made by several tasks").
            IRON.empty_plans!()
            A, B = ints(96, 128), ints(128, 48)
            a, b = NPUArray(A), NPUArray(B)
            products = quiet() do
                map(fetch, [Threads.@spawn Array(a * b) for _ in 1:4])
            end
            @test all(==(exact(A) * exact(B)), products)
            @test length(IRON.TILE_DESIGNS) == 1
            IRON.empty_plans!()
        end

        @testset "convolutions of batches of any size" begin
            lenet(x, w1, b1, w2, b2) = @fuse begin
                h = BFloat16.(maxpool(relu.(conv(x, w1) .+ b1), (2, 2)))
                BFloat16.(maxpool(relu.(conv(h, w2) .+ b2), (2, 2)))
            end
            weights = (ints(5, 5, 1, 6), ints(1, 1, 6), ints(5, 5, 6, 4) ./ BFloat16(8), ints(1, 1, 4))
            on_npu = map(NPUArray, weights)
            # Small integers: the first convolution is exact, the second takes
            # its rounded results and is compared within their precision.
            batches = (1, 2, 3, 4, 5, 7, 8, 30, 33, 100, 257, 1000)
            for N in batches
                x = ints(16, 16, 1, N)
                y = quiet(() -> lenet(NPUArray(x), on_npu...))
                @test isapprox(Array(y), lenet(exact(x), map(exact, weights)...); rtol = 2.0e-2, atol = 1.0e-2)
                plain = quiet(() -> conv(NPUArray(x), on_npu[1]))
                @test Array(plain) == conv(exact(x), exact(weights[1]))
            end
            # An image of 25 elements is no whole number of 32-bit words.
            odd, kernels = ints(5, 5, 1, 10), ints(2, 2, 1, 3)
            @test Array(quiet(() -> conv(NPUArray(odd), NPUArray(kernels)))) == conv(exact(odd), exact(kernels))
            few = odd[:, :, :, 1:3]
            @test Array(quiet(() -> conv(NPUArray(few), NPUArray(kernels)))) == conv(exact(few), exact(kernels))
        end

        @testset "convolutions of odd sizes" begin
            # Who adds zeros to an image and cuts a result, the core, a memory tile or the host, depends on
            # which sizes are even, on the pooling and on the number of images.
            layer(x, w, b, ::Val{1}) = @fuse BFloat16.(relu.(conv(x, w) .+ b))
            layer(x, w, b, ::Val{2}) = @fuse BFloat16.(maxpool(relu.(conv(x, w) .+ b), (2, 2)))
            layer(x, w, b, ::Val{3}) = @fuse BFloat16.(maxpool(relu.(conv(x, w) .+ b), (3, 3)))
            for (image, kernel, C, p, N) in (
                    ((13, 13, 1), (4, 4), 6, 2, 64), ((14, 14, 1), (4, 4), 6, 2, 64), ((7, 10, 3), (3, 3), 20, 3, 31), ((9, 11, 3), (3, 3), 5, 1, 33),
                    ((13, 13, 2), (3, 3), 8, 2, 64), ((5, 5, 1), (5, 5), 3, 1, 64), ((5, 5, 1), (5, 5), 3, 1, 1000), ((5, 5, 1), (5, 5), 3, 1, 33), ((1, 1, 64), (1, 1), 10, 1, 1000),
                    ((33, 2, 1), (1, 1), 1, 2, 1), ((65, 4, 1), (1, 1), 2, 2, 3),
                )
                x, w, b = ints(image..., N), ints(kernel..., image[3], C), ints(1, 1, C)
                y = quiet(() -> layer(NPUArray(x), NPUArray(w), NPUArray(b), Val(p)))
                @test Array(y) == BFloat16.(layer(exact(x), exact(w), exact(b), Val(p)))
            end
            # Windows of one element pool nothing, and the functions before and after them are applied.
            single(x, w, b) = @fuse BFloat16.(.-(maxpool(abs.(conv(x, w) .+ b), (1, 1))))
            x, w, b = ints(7, 7, 2, 33), ints(3, 3, 2, 5), ints(1, 1, 5)
            @test Array(quiet(() -> single(NPUArray(x), NPUArray(w), NPUArray(b)))) == BFloat16.(.-(abs.(conv(exact(x), exact(w)) .+ exact(b))))
            # Images that a core has no room for, in strips.
            for (image, kernel, C, p, N) in (((64, 64, 3), (3, 3), 8, 2, 33), ((65, 63, 3), (3, 3), 8, 1, 4), ((67, 70, 2), (4, 5), 5, 3, 5), ((32, 32, 16), (3, 3), 32, 2, 32), ((336, 336, 3), (3, 3), 8, 2, 2), ((21, 262, 8), (1, 4), 4, 1, 5), ((33, 647, 3), (1, 2), 4, 2, 2))
                x, w, b = ints(image..., N), ints(kernel..., image[3], C), ints(1, 1, C)
                y = quiet(() -> layer(NPUArray(x), NPUArray(w), NPUArray(b), Val(p)))
                @test Array(y) == BFloat16.(layer(exact(x), exact(w), exact(b), Val(p)))
            end
            # Kernels that are flipped already, with numbers as arguments: whole images and parts of the channels.
            turned(x, w, s) = @fuse BFloat16.(relu.(conv(x, w; flipped = true) .+ s))
            for (image, kernel, C) in (((8, 7, 2), (3, 2), 20), ((12, 12, 32), (3, 3), 32))
                x, w, s = ints(image..., 32), ints(kernel..., image[3], C), BFloat16(3)
                @test Array(quiet(() -> turned(NPUArray(x), NPUArray(w), s))) == BFloat16.(turned(exact(x), exact(w), 3.0f0))
            end
            # Two convolutions with an odd number of elements between them, and others.
            pair(x, w1, b1, w2, b2) = @fuse begin
                h = BFloat16.(relu.(conv(x, w1) .+ b1))
                BFloat16.(conv(h, w2) .+ b2)
            end
            for (image, C1, C2, N) in (((9, 11, 3), 5, 7, 33), ((10, 12, 3), 5, 7, 32), ((15, 15, 1), 6, 4, 64))
                given = (ints(image..., N), ints(3, 3, image[3], C1), ints(1, 1, C1), ints(3, 3, C1, C2), ints(1, 1, C2))
                @test Array(quiet(() -> pair(map(NPUArray, given)...))) == BFloat16.(pair(map(exact, given)...))
            end
            IRON.empty_plans!()
            @test isempty(PLANS)
        end

        @testset "functions of columns of up to 128 rows" begin
            IRON.empty_plans!()
            mean(x; dims) = sum(x; dims) ./ size(x, dims)
            for (M, K, N) in [(128, 128, 64), (100, 70, 16), (128, 64, 130), (48, 64, 16)]
                A, B = ints(M, K) ./ BFloat16(4), ints(K, N) ./ BFloat16(2)
                a, b = NPUArray(A), NPUArray(B)
                product = exact(A) * exact(B)
                y = quiet(() -> @fuse layernorm(a * b))
                @test eltype(y) === Float32
                @test isapprox(Array(y), layernorm(product); rtol = 1.0e-4, atol = 1.0e-5)
                p = quiet(() -> @fuse softmax(a * b; dims = 1))
                @test isapprox(Array(p), softmax(product; dims = 1); rtol = 1.0e-4, atol = 1.0e-7)
                rounded = quiet(() -> @fuse BFloat16.(layernorm(a * b)))
                @test isapprox(Float32.(Array(rounded)), layernorm(product); rtol = 1.0e-2, atol = 1.0e-2)
            end
            # Columns of more rows than a tile holds take a pass: in the launch
            # of the product, or as a launch of its own after it, for a large
            # batch and for columns that leave a core no room for both kernels.
            for (M, K, N, runs) in [(1000, 64, 64, 1), (2048, 512, 1024, 2), (4096, 64, 64, 2), (5264, 64, 32, 2)]
                A, B = ints(M, K) ./ BFloat16(16), ints(K, N) ./ BFloat16(2)
                a, b, p = NPUArray(A), NPUArray(B), NPUArray{Float32}(undef, M, N)
                wanted = softmax(exact(A) * exact(B); dims = 1)
                quiet(() -> @fuse p .= softmax(a * b; dims = 1))
                IRON.synchronize()
                IRON.reset_run_counts!()
                @fuse p .= softmax(a * b; dims = 1)
                IRON.synchronize()
                @test IRON.run_counts().runs == runs
                @test isapprox(Array(p), wanted; rtol = 1.0e-4, atol = 1.0e-7)
                # A lane adds the exponentials of 2048 rows one after the other, 128 of them, each sum
                # rounded: that alone is up to 1.1e-6.
                @test all(s -> abs(s - 1) <= 2.0f-6, sum(Array(p); dims = 1))
                # Either way gives the same.
                other = NPUArray{Float32}(undef, M, N)
                M <= 2048 && quiet(() -> IRON.with_options(() -> (@fuse other .= softmax(a * b; dims = 1)); apart = runs == 1))
                M <= 2048 && @test Array(other) == Array(p)
            end
            # A pass that is a launch of its own stays one next to a stage of
            # another planner, which would otherwise join the launches of the
            # list into one design.
            let (M, K, N) = (1000, 64, 64)
                A, B = ints(M, K) ./ BFloat16(16), ints(K, N) ./ BFloat16(2)
                a, b, p, y = NPUArray(A), NPUArray(B), NPUArray{Float32}(undef, M, N), NPUArray{Float32}(undef, M, N)
                both!() = @fuse begin
                    p .= softmax(a * b; dims = 1)
                    y .= p .* 2.0f0
                end
                for (apart, runs) in ((true, 3), (false, 1))
                    IRON.with_options(; apart) do
                        quiet(both!)
                        IRON.synchronize()
                        IRON.reset_run_counts!()
                        both!()
                        IRON.synchronize()
                        @test IRON.run_counts().runs == runs
                    end
                    @test isapprox(Array(y), 2 .* softmax(exact(A) * exact(B); dims = 1); rtol = 1.0e-4, atol = 1.0e-7)
                end
            end
            # A constant column of rows that are a power of two is zero, and the
            # constant under the root counts.
            a, b = NPUArray(ones(BFloat16, 128, 64)), NPUArray(ones(BFloat16, 64, 16))
            @test all(iszero, Array(quiet(() -> @fuse layernorm(a * b))))
            A, B = ints(64, 64) ./ BFloat16(8), ints(64, 16) ./ BFloat16(8)
            y = quiet(() -> @fuse layernorm(NPUArray(A) * NPUArray(B); eps = 0.5f0))
            @test isapprox(Array(y), layernorm(exact(A) * exact(B); eps = 0.5f0); rtol = 1.0e-4, atol = 1.0e-5)

            # Columns that are hard to normalize, against `Float64` arithmetic:
            # equal elements, a spread far below the mean or below the constant
            # under the root. An element is within the documented bound, also
            # with rows that are not a power of two.
            identity(n) = NPUArray(BFloat16.([i == j for i in 1:n, j in 1:n]))
            # The exact result, and the root that the columns are divided by.
            function exactly(x; eps = 1.0e-5)
                centered = x .- sum(x; dims = 1) ./ size(x, 1)
                root = sqrt.(sum(abs2, centered; dims = 1) ./ size(x, 1) .+ eps)
                return centered ./ root, root
            end
            for M in (48, 100, 128)
                columns = [
                    fill(1000.0f0, M, 16), fill(3.3f0, M, 16), zeros(Float32, M, 16),
                    1000 .+ 8 .* randn(Float32, M, 16), 1 .+ 1.0f-3 .* randn(Float32, M, 16), randn(Float32, M, 16),
                ]
                # Made outside of `@fuse`: under it, a call that returns an
                # array of the NPU has to be a stage.
                unit = identity(M)
                for column in columns
                    X = BFloat16.(column)
                    y = Array(quiet(() -> @fuse layernorm(unit * NPUArray(X))))
                    expected, root = exactly(Float64.(X))
                    bound = IRON.LAYERNORM_ERROR .* maximum(abs, Float64.(X); dims = 1) ./ root .+
                        IRON.INVERSE_SQRT_ERROR .* abs.(expected)
                    @test all(abs.(y .- expected) .<= bound)
                end
            end

            # `inverse_sqrt` over the range it is documented for.
            X = BFloat16.(10.0f0 .^ reshape(range(-30, 30; length = 64 * 16), 64, 16))
            unit64 = identity(64)
            roots = Array(quiet(() -> @fuse IRON.inverse_sqrt.(unit64 * NPUArray(X))))
            expected = 1 ./ sqrt.(Float64.(X))
            @test eltype(roots) === Float32 && all(abs.(roots .- expected) .<= IRON.INVERSE_SQRT_ERROR .* expected)
            IRON.empty_plans!()
        end

        @testset "sums of products" begin
            IRON.empty_plans!()
            unit(n) = BFloat16.([i == j for i in 1:n, j in 1:n])
            for (M, K, K2, N) in [(128, 128, 512, 16), (64, 64, 128, 100), (130, 192, 64, 33)]
                A, B, C, D, v = ints(M, K), ints(K, N), ints(M, K2), ints(K2, N), ints(M)
                a, b, c, d, bias = map(NPUArray, (A, B, C, D, v))
                expected = exact(A) * exact(B) .+ exact(C) * exact(D)
                @test Array(quiet(() -> @fuse a * b .+ c * d)) == expected
                @test Array(quiet(() -> @fuse BFloat16.(relu.(a * b .+ c * d .+ bias)))) == BFloat16.(max.(expected .+ exact(v), 0))
                # Three terms, the last of them an array as it is.
                X = ints(M, N)
                id, x = NPUArray(unit(M)), NPUArray(X)
                if M % 64 == 0
                    @test Array(quiet(() -> @fuse a * b .+ c * d .+ id * x)) == expected .+ exact(X)
                end
            end
            # A mask before a softmax: the scores it is added to do not count.
            T, d, N = 128, 128, 64
            keys, queries = ints(T, d) ./ BFloat16(8), ints(d, N) ./ BFloat16(8)
            mask = BFloat16.([key > 40 ? -1.0f4 : 0.0f0 for key in 1:T, _ in 1:N])
            ones_of_keys = unit(T)
            p = Array(quiet(() -> @fuse softmax(NPUArray(keys) * NPUArray(queries) .+ NPUArray(ones_of_keys) * NPUArray(mask); dims = 1)))
            @test isapprox(p[1:40, :], softmax((exact(keys) * exact(queries))[1:40, :]; dims = 1); rtol = 1.0e-4, atol = 1.0e-7)
            @test maximum(p[41:end, :]) < 1.0e-20

            # Stages of one launch with different numbers of columns: each column
            # of the second reads four of the first.
            scores, out = NPUArray{BFloat16}(undef, T, N), NPUArray{BFloat16}(undef, d, N ÷ 4)
            K, Q, U, M, X, G = map(NPUArray, (keys, queries, unit(T), mask, ints(d, N ÷ 4), ints(d, 4T) ./ BFloat16(64)))
            @fuse function attend!(scores, out, K, Q, U, M, X, G)
                scores .= BFloat16.(softmax(K * Q .+ U * M; dims = 1))
                out .= BFloat16.(U * X .+ G * reshape(scores, :, size(X, 2)))
                return out
            end
            statements = statements_of(() -> attend!(scores, out, K, Q, U, M, X, G))
            @test length(IRON.launches_of(statements)) == 1
            quiet(() -> attend!(scores, out, K, Q, U, M, X, G))
            weights = Float32.(Array(scores))
            @test isapprox(weights[1:40, :], p[1:40, :]; rtol = 1.0e-2, atol = 1.0e-3)
            expected = exact(Array(X)) .+ exact(Array(G)) * reshape(weights, :, N ÷ 4)
            @test isapprox(Float32.(Array(out)), expected; rtol = 1.0e-2, atol = 1.0e-2)

            # More arrays than a design has buffers for: the sums are two
            # launches, of which the second reads what the first stored.
            d, N = 128, 16
            Ws, X0 = [ints(d, d) ./ BFloat16(64) for _ in 1:8], ints(d, N)
            # Tuples: under `@fuse` `foreach` over them is a stage for each element.
            u, ws, x0 = NPUArray(unit(d)), Tuple(map(NPUArray, Ws)), NPUArray(X0)
            ys = ntuple(_ -> NPUArray{BFloat16}(undef, d, N), 8)
            chain() = @fuse begin
                ys[1] .= BFloat16.(u * x0 .+ ws[1] * x0)
                foreach(Base.tail(ys), Base.tail(ws), Base.front(ys)) do y, w, x
                    y .= BFloat16.(u * x .+ w * x)
                end
            end
            IRON.reset_run_counts!()
            quiet(chain)
            @test IRON.run_counts().runs == 2
            expected = exact(X0)
            for (W, y) in zip(Ws, ys)
                expected = Float32.(BFloat16.(expected .+ exact(W) * expected))
                @test isapprox(Float32.(Array(y)), expected; rtol = 1.0e-2, atol = 1.0e-2)
            end
            IRON.empty_plans!()
        end

        @testset "launches on a shared design" begin
            IRON.empty_plans!()
            T, d, N = BFloat16, 128, 16
            unit = NPUArray(T.([i == j for i in 1:d, j in 1:d]))
            X, W1, b1, W2, b2, W3 = ints(d, N), ints(4d, d) ./ T(16), ints(4d), ints(d, 4d) ./ T(32), ints(d), ints(10, d) ./ T(8)
            x, w1, c1, w2, c2, w3 = map(NPUArray, (X, W1, b1, W2, b2, W3))
            z, h, y = NPUArray{T}(undef, d, N), NPUArray{T}(undef, 4d, N), NPUArray{T}(undef, d, N)
            p = NPUArray{Float32}(undef, 10, N)
            normalize!() = @fuse z .= T.(layernorm(unit * x))
            hidden!() = @fuse begin
                h .= T.(relu.(w1 * z .+ c1))
                y .= T.(unit * x .+ w2 * h .+ c2)
            end
            classify!() = @fuse p .= softmax(w3 * y; dims = 1)
            launches!() = (normalize!(); hidden!(); classify!())
            run!() = (launches!(); Array(p))
            separate = quiet(run!)
            Z = T.(layernorm(exact(X)))
            H = T.(max.(exact(W1) * exact(Z) .+ exact(b1), 0))
            Y = T.(exact(X) .+ exact(W2) * exact(H) .+ exact(b2))
            expected = softmax(exact(W3) * exact(Y); dims = 1)
            @test isapprox(separate, expected; rtol = 5.0e-2, atol = 1.0e-3)
            # Each kind of launch had its design; on a shared one they are the
            # same design, with the same results.
            IRON.reset_run_counts!()
            quiet(run!)
            @test IRON.run_counts().runs == 3 && IRON.run_counts().switches == 3
            # The dry run computes nothing: the arrays keep what they hold, and
            # what a launch was to store cannot be read in it.
            fill!(p, -1)
            IRON.reset_run_counts!()
            design = quiet() do
                IRON.SharedDesign() do
                    @test IRON.dry_run()
                    # Tasks of the dry run are part of it.
                    wait(Threads.@spawn normalize!())
                    launches!()
                    @test_throws "dry run for an `IRON.SharedDesign`" Array(p)
                    @test_throws "dry run for an `IRON.SharedDesign`" IRON.on_host(first, z)
                    @test_throws "dry run for an `IRON.SharedDesign`" copyto!(zeros(Float32, 10, N), p)
                    @test_throws "dry run for an `IRON.SharedDesign`" @allowscalar(z[1, 1])
                    @test_throws "dry run for an `IRON.SharedDesign`" sprint(show, MIME("text/plain"), h)
                    @test Array(x) == X
                end
            end
            @test !IRON.dry_run()
            @test IRON.run_counts().runs == 0 && all(==(-1), Array(p)) && Array(z) == Z
            @test quiet(() -> IRON.shared(run!, design)) == separate
            IRON.reset_run_counts!()
            for _ in 1:3
                @test quiet(() -> IRON.shared(run!, design; strict = true)) == separate
            end
            counts = IRON.run_counts()
            @test counts.runs == 9 && counts.switches == 0 && counts.fallbacks == 0
            # Another size of the same kinds is another sequence on the design,
            # and tiles of another width another compiled form of it, which is
            # there since the design was made.
            X2 = ints(d, 24)
            x2, z2 = NPUArray(X2), NPUArray{T}(undef, d, 24)
            quiet(() -> IRON.shared(() -> (@fuse z2 .= T.(layernorm(unit * x2))), design; strict = true))
            @test isapprox(Float32.(Array(z2)), layernorm(exact(X2)); rtol = 1.0e-2, atol = 1.0e-2)
            X3 = ints(d, 40)
            x3, z3 = NPUArray(X3), NPUArray{T}(undef, d, 40)
            quiet(() -> IRON.shared(() -> (@fuse z3 .= T.(layernorm(unit * x3))), design; strict = true))
            @test isapprox(Float32.(Array(z3)), layernorm(exact(X3)); rtol = 1.0e-2, atol = 1.0e-2)

            # A kind that was not recorded runs as outside the scope, on a
            # design of its own, and is counted; with `strict` it is an error.
            doubled = NPUArray{T}(undef, d, N)
            double!() = @fuse doubled .= T.(2.0f0 .* (unit * x))
            IRON.reset_run_counts!()
            quiet(() -> IRON.shared(() -> (double!(); normalize!()), design))
            @test Array(doubled) == T.(2 .* exact(X))
            counts = IRON.run_counts()
            @test counts.runs == 2 && counts.fallbacks == 1 && counts.switches == 2
            @test_throws "the dry run recorded no launch whose tile kernels compute" IRON.shared(double!, design; strict = true)
            # So does what the tiles of the design do not hold: a `softmax` of
            # 100 rows that is stored as `Float32`.
            W4, Y4 = ints(100, d) ./ T(8), ints(d, N) ./ T(8)
            w4, y4, p4 = NPUArray(W4), NPUArray(Y4), NPUArray{Float32}(undef, 100, N)
            long!() = @fuse p4 .= softmax(w4 * y4; dims = 1)
            quiet(long!)
            outside = Array(p4)
            fill!(p4, 0)
            IRON.reset_run_counts!()
            quiet(() -> IRON.shared(long!, design))
            @test Array(p4) == outside && IRON.run_counts().fallbacks == 1
            @test isapprox(outside, softmax(exact(W4) * exact(Y4); dims = 1); rtol = 1.0e-3, atol = 1.0e-6)
            # A design with the kinds of both takes the new kind too.
            more = quiet(() -> IRON.SharedDesign(double!, design))
            fill!(doubled, 0)
            IRON.reset_run_counts!()
            @test quiet(() -> IRON.shared(() -> (double!(); run!()), more; strict = true)) == separate
            @test Array(doubled) == T.(2 .* exact(X))
            @test IRON.run_counts().runs == 4 && IRON.run_counts().switches == 1

            # A size along `K` that is not whole tiles, and tiles of 64 rows
            # for a design without a function of tall columns.
            A5, B5, v5 = ints(64, 100), ints(100, 32), ints(64)
            a5, b5, c5, o5 = NPUArray(A5), NPUArray(B5), NPUArray(v5), NPUArray{T}(undef, 64, 32)
            partial!() = @fuse o5 .= T.(relu.(a5 * b5 .+ c5))
            small = quiet(() -> IRON.SharedDesign(partial!))
            # The first design has no code for such a size, so there the
            # launch runs on a design of its own.
            IRON.reset_run_counts!()
            quiet(() -> IRON.shared(partial!, design))
            @test IRON.run_counts().fallbacks == 1
            @test Array(o5) == T.(max.(exact(A5) * exact(B5) .+ exact(v5), 0))
            fill!(o5, zero(T))
            quiet(() -> IRON.shared(partial!, small; strict = true))
            @test Array(o5) == T.(max.(exact(A5) * exact(B5) .+ exact(v5), 0))
            # The same in a design with tiles of 128 rows, next to a kind of
            # that many.
            tall = quiet(() -> IRON.SharedDesign(() -> (partial!(); normalize!())))
            fill!(o5, zero(T))
            fill!(z, zero(T))
            quiet(() -> IRON.shared(() -> (partial!(); normalize!()), tall; strict = true))
            @test Array(o5) == T.(max.(exact(A5) * exact(B5) .+ exact(v5), 0)) && Array(z) == Z

            # Two tasks on one design, each with arrays of its own, while a
            # third makes another design.
            making = Threads.@spawn IRON.SharedDesign(() -> (double!(); partial!()), design)
            results = fetch.(
                [
                    Threads.@spawn begin
                        mine = NPUArray{T}(undef, d, N)
                        good = true
                        for _ in 1:50
                            IRON.shared(() -> (@fuse mine .= T.(layernorm(unit * x))), design; strict = true)
                            good &= Array(mine) == Array(z)
                        end
                        good
                    end for _ in 1:2
                ]
            )
            @test all(results) && fetch(making) isa IRON.SharedDesign
            IRON.empty_plans!()
        end

        @testset "fused functions on a shared design of tile kernels" begin
            IRON.empty_plans!()
            let
                T = BFloat16
                d, N = 128, 16
                X, W1, B1, W2 = ints(d, N), ints(d, d) ./ T(8), ints(d), ints(d, d) ./ T(8)
                x, w1, b1, w2 = NPUArray(X), NPUArray(W1), NPUArray(B1), NPUArray(W2)
                h, o, t = NPUArray{T}(undef, d, N), NPUArray{T}(undef, d, N), NPUArray{T}(undef, d, N)
                hidden!() = @fuse h .= T.(relu.(w1 * x .+ b1))
                out!() = @fuse o .= T.(w2 * h)
                other!() = @fuse t .= T.(tanh.(w1 * x))
                run!() = (hidden!(); out!(); Array(o))
                # Outside of a scope, each on a design of its own.
                separate = quiet(run!)
                H = T.(max.(exact(W1) * exact(X) .+ exact(B1), 0))
                @test isapprox(Float32.(separate), exact(W2) * exact(H); rtol = 1.0e-2, atol = 1.0e-2)
                # The dry run launches nothing.
                fill!(o, -1)
                IRON.reset_run_counts!()
                design = quiet(() -> IRON.SharedDesign(() -> (hidden!(); out!())))
                @test IRON.run_counts().runs == 0 && all(==(-1), Array(o))
                # In the scope both run on the design, although their launches
                # outside of it were made before: the same values, no other design.
                @test quiet(() -> IRON.shared(run!, design; strict = true)) == separate
                IRON.reset_run_counts!()
                for _ in 1:3
                    @test quiet(() -> IRON.shared(run!, design; strict = true)) == separate
                end
                counts = IRON.run_counts()
                @test counts.runs == 6 && counts.switches == 0 && counts.fallbacks == 0
                # Outside again they have their own designs again.
                IRON.reset_run_counts!()
                @test quiet(run!) == separate && IRON.run_counts().switches >= 1
                # A function that the dry run did not record runs as outside
                # of the scope and is counted; with `strict` it is an error.
                IRON.reset_run_counts!()
                quiet(() -> IRON.shared(() -> (other!(); hidden!()), design))
                @test isapprox(Float32.(Array(t)), tanh.(exact(W1) * exact(X)); rtol = 2.0e-2, atol = 2.0e-2)
                @test IRON.run_counts().fallbacks == 1
                alone = Array(t)
                @test_throws "does not run on the shared design" IRON.shared(other!, design; strict = true)
                # The other way round: a function that first runs in a scope
                # has a design of its own outside of it, and the shared one
                # again in the scope.
                u = NPUArray{T}(undef, d, N)
                fresh!() = @fuse u .= T.(w2 * x)
                single = quiet(() -> IRON.SharedDesign(fresh!))
                inside = quiet(() -> IRON.shared(() -> (fresh!(); fresh!(); Array(u)), single; strict = true))
                @test isapprox(Float32.(inside), exact(W2) * exact(X); rtol = 1.0e-2, atol = 1.0e-2)
                IRON.reset_run_counts!()
                @test quiet(() -> (fresh!(); fresh!(); Array(u))) == inside
                @test IRON.run_counts().switches == 1 && IRON.run_counts().fallbacks == 0
                IRON.reset_run_counts!()
                @test quiet(() -> IRON.shared(() -> (fresh!(); fresh!(); Array(u)), single; strict = true)) == inside
                @test IRON.run_counts().switches == 1
                # Tasks that need the same new design wait for the one that builds it.
                built = length(IRON.TILE_DESIGNS)
                made = quiet(() -> fetch.([Threads.@spawn IRON.SharedDesign(() -> (other!(); hidden!())) for _ in 1:2]))
                @test made[1].tiles.ids == made[2].tiles.ids && length(IRON.TILE_DESIGNS) == built + 1
                @test quiet(() -> IRON.shared(() -> (fill!(t, 0); other!(); Array(t)), made[2]; strict = true)) == alone
            end
            IRON.empty_plans!()
        end

        @testset "a matrix that is both factors of a product, on tile kernels" begin
            IRON.empty_plans!()
            for n in (33, 64)
                let
                    S = ints(n, n)
                    s, c = NPUArray(S), NPUArray{BFloat16}(undef, n, n)
                    product = exact(S) * exact(S)
                    @test Array(quiet(() -> @fuse s * s)) == product
                    quiet(() -> @fuse c .= BFloat16.(relu.(s * s)))
                    @test Array(c) == BFloat16.(max.(product, 0))
                    # The product of the result with itself, in the same list.
                    twice = quiet() do
                        @fuse begin
                            p = BFloat16.(s * s)
                            p * p
                        end
                    end
                    @test Array(twice) == exact(BFloat16.(product)) * exact(BFloat16.(product))
                    n == 64 && @test Array(quiet(() -> @fuse s * s .+ s * s)) == 2 .* product
                end
            end
            IRON.empty_plans!()
        end

        # Launches of a shared design whose stages are the same kernel on
        # arrays of the same sizes, with another function each: each runs its
        # own function, whichever of them was run first.
        @testset "functions of one kernel on a shared design" begin
            IRON.empty_plans!()
            noise(dims...) = BFloat16.(randn(rng, Float32, dims...) ./ 4)
            K, M = 512, 200
            W2 = NPUArray(noise(K, M))
            plain!(l, h) = @fuse l .= BFloat16.(relu.(W2 * h))
            scaled!(l, h, s) = @fuse l .= BFloat16.(s .* (W2 * h))
            results(N) = (NPUArray{BFloat16}(undef, K, N), NPUArray{BFloat16}(undef, K, N))
            # Element by element, to a step of `BFloat16`: see the layers of a network above.
            near(got, want) = all(abs.(Float32.(Array(got)) .- want) .<= abs.(want) ./ 128 .+ 1.0f-5 * maximum(abs, want))
            begin
                let
                    design = quiet() do
                        IRON.SharedDesign() do
                            h, (l, m) = NPUArray(noise(M, 16)), results(16)
                            plain!(l, h)
                            scaled!(m, h, 1.0f0)
                        end
                    end
                    @test length(design.tiles.design) == 1
                    for (N, plain_first) in ((16, true), (48, false), (128, true), (256, false))
                        h, (l, m) = NPUArray(noise(M, N)), results(N)
                        runs = (() -> plain!(l, h), () -> scaled!(m, h, 0.5f0))
                        product = Float32.(Array(W2)) * Float32.(Array(h))
                        # Once more when both have their plans.
                        for order in (plain_first ? runs : reverse(runs), runs)
                            fill!(l, 0); fill!(m, 0)
                            quiet(() -> IRON.shared(() -> foreach(f -> f(), order), design; strict = true))
                            @test near(l, max.(product, 0))
                            @test near(m, 0.5f0 .* product)
                        end
                    end
                end
                IRON.empty_plans!()
            end
            IRON.empty_plans!()
        end

        @testset "products with rounded sums" begin
            rng = Xoshiro(1)
            # Data that saturate at both ends, and sums of which many are halves once they are divided by 8.
            full = (rand(rng, Int8, 128, 192), rand(rng, Int8, 192, 256))
            halves = (rand(rng, Int8(-3):Int8(3), 128, 192) .* Int8(4), rand(rng, Int8(-3):Int8(3), 192, 256))
            cases = [
                (full, (32, 64, 64, 14, 0), Int8), (full, (32, 64, 64, 0, 0), Int8), (full, (32, 64, 64, 23, 0), Int8),
                (halves, (32, 64, 64, 3, 0), Int8), (halves, (64, 32, 96, 3, 0), Int8),
                (full, (32, 64, 64, 10, 4), Int16), (full, (32, 64, 64, 0, 9), Int16), (full, (32, 64, 64, 15, 0), Int16),
                (halves, (32, 64, 64, 2, 1), Int16), (full, (32, 64, 64, 0, 14), Int32),
            ]
            for ((W, columns), (tm, tn, Kp, shift, last), S) in cases, turned in (false, true)
                x = columns[:, 1:(4 * tn)]
                b = rand(rng, Int32(-100):Int32(100), 128) .<< (S === Int32 ? 14 : shift)
                y = NPUArray(zeros(Int8, 128, 4 * tn))
                w = NPUArray(turned ? permutedims(W) : W)
                @npu grid = (4, 128 ÷ tm) product_rounded!(y, w, NPUArray(x), NPUArray(b), 192 ÷ Kp, nt.Constant((tm, tn, Kp, shift, last)), S, nt.Constant(turned), nt.Constant(:pad))
                want = rounded_product(W, x, b, (Kp, shift, last), S)
                @test Array(y) == want
                # Limited to `Int8` or, before the last step, to `Int16`.
                shift == 0 && S !== Int32 && @test extrema(want) == (S === Int8 ? (-128, 127) : (-64, 64))
            end
            # A tile of more columns than a DMA of a core puts back from strips: the core rounds it into columns.
            W, x, b = rand(rng, Int8, 32, 64), rand(rng, Int8, 64, 1056), zeros(Int32, 32)
            for S in (Int16, Int32)
                shift, last = S === Int16 ? (9, 4) : (0, 13)
                y = NPUArray(zeros(Int8, 32, 1056))
                @npu grid = (4, 2) product_rounded!(y, NPUArray(W), NPUArray(x), NPUArray(b), 2, nt.Constant((16, 264, 32, shift, last)), S, nt.Constant(false), nt.Constant(:pad))
                @test Array(y) == rounded_product(W, x, b, (32, shift, last), S)
            end
            # Arrays that are no whole number of tiles.
            W, x, b = rand(rng, Int8, 100, 150), rand(rng, Int8, 150, 118), rand(rng, Int32(-100):Int32(100), 100) .<< 9
            for S in (Int8, Int16), edge in (:pad, :overlap), turned in (false, true)
                last = S === Int8 ? 0 : 4
                y = NPUArray(zeros(Int8, 100, 118))
                w = NPUArray(turned ? permutedims(W) : W)
                @npu grid = (4, 4) product_rounded!(y, w, NPUArray(x), NPUArray(b), 3, nt.Constant((32, 32, 64, 9, last)), S, nt.Constant(turned), nt.Constant(edge))
                @test Array(y) == rounded_product(W, x, b, (64, 9, last), S)
            end
        end

        # A core with a shift that rounds has every half of its `BFloat16` results round upwards,
        # and one without rounds them to even, as the host does.
        @testset "floats beside rounded sums" begin
            rng = Xoshiro(2)
            W, x = rand(rng, Int8, 128, 64), rand(rng, Int8, 64, 128)
            is_half(v) = reinterpret(UInt32, v) & 0xffff == 0x8000
            upwards(v) = is_half(v) ? reinterpret(BFloat16, (reinterpret(UInt32, v) >> 16) % UInt16 + UInt16(v > 0)) : BFloat16(v)
            for (shifts, rounded) in ((5, 4) => upwards, (0, 0) => BFloat16)
                z, y = NPUArray(zeros(BFloat16, 128, 128)), NPUArray(zeros(Int8, 128, 128))
                @npu grid = (4, 4) rounded_floats!(z, y, NPUArray(W), NPUArray(x), nt.Constant(shifts))
                c = shift_round_saturate.(Int16, Int32.(W) * Int32.(x), shifts[1])
                @test Array(y) == shift_round_saturate.(Int8, Int32.(c), shifts[2])
                @test count(upwards.(Float32.(c)) .!= BFloat16.(Float32.(c))) > 50
                @test Array(z) == rounded.(Float32.(c))
            end
        end

        # The core compiler sets a mode of the vector unit before every rounding, one
        # for accumulators of 32 bits and one for those of 64.
        @testset "roundings of two widths in one loop" begin
            parts = 4
            for (tm, tn, Kp) in ((16, 8, 8), (16, 16, 32), (32, 32, 32))
                W, x = rand(Xoshiro(1), Int8, 4tm, Kp * parts), rand(Xoshiro(2), Int8, Kp * parts, 4tn)
                y, z = NPUArray(zeros(Int8, 4tm, 4tn)), NPUArray(zeros(Int32, 4tm, 4tn))
                @npu grid = (4, 4) rounded_widths!(y, z, NPUArray(W), NPUArray(x), parts, nt.Constant((tm, tn, Kp)))
                c, d = zeros(Int16, 4tm, 4tn), zeros(Int32, 4tm, 4tn)
                for part in Iterators.partition(axes(W, 2), Kp)
                    c = shift_round_saturate.(Int16, (Int32.(c) .<< 5) .+ Int32.(W[:, part]) * Int32.(x[part, :]), 5)
                    d .+= shift_round_saturate.(Int8, (Int32.(c) .* Int32(70001)) .>> 4, 17)
                end
                @test Array(y) == shift_round_saturate.(Int8, Int32.(c), 4)
                @test Array(z) == d
            end
        end

        # A rounding has the vector unit limit integers to the type they are narrowed to, in the
        # whole core. Other integers of the core have the values that they have anywhere.
        @testset "integers beside a rounding" begin
            rng = Xoshiro(3)
            w = rand(rng, Int32(-2000):Int32(2000), 128, 256)
            narrowed = [
                (T, S) => low_bits(S) for (T, S) in
                    ((Int16, Int8), (Int32, Int8), (Int32, Int16), (UInt16, UInt8), (UInt32, UInt8), (UInt32, UInt16), (Int16, UInt8))
            ]
            for ((T, S), f) in [narrowed; [(T, T) => (x, u) -> x * u + x for T in (Int8, Int16, Int32)]]
                a, b = rand(rng, T, 128, 256), rand(rng, T, 128, 256)
                y, z = NPUArray(zeros(S, 128, 256)), NPUArray(zeros(Int8, 128, 256))
                @npu grid = (4, 8) beside_rounding!(y, z, NPUArray(a), NPUArray(b), NPUArray(w), f)
                @test Array(y) == f.(a, b)
                @test Array(z) == shift_round_saturate.(Int8, w, 3)
            end
        end

        @testset "stages on tile kernels" begin
            IRON.empty_plans!()
            noise(dims...) = BFloat16.(randn(rng, Float32, dims...) ./ 4)
            # What `f` gives of the arrays as the host has them in `Float32`, what
            # it gives on the NPU, and the kernels of its launches.
            function both(f, arrays...)
                host = f(map(a -> a isa AbstractArray ? Float32.(a) : a, arrays)...)
                return host, on_npu(f, arrays...)...
            end
            used = Ref(Int[]) # the columns of the designs of the last call
            function on_npu(f, arrays...)
                given = map(a -> a isa AbstractArray ? NPUArray(a) : a, arrays)
                new = quiet(() -> Array(f(given...)))
                launches = made_launches()
                used[] = [key[end - 1] for key in keys(IRON.TILE_DESIGNS)]
                IRON.empty_plans!()
                return new, [[IRON.written_kernel(s.kernel.f) for s in l.stages] for l in launches]
            end
            # The NPU's result is the host's in `Float32` to the precision of
            # `BFloat16` operands and stages: each element to 3% of itself and
            # of the root mean square of all. Only for floating point: integers
            # are compared for equality.
            function like_host(host, new)
                (eltype(new) <: AbstractFloat && size(new) == size(host)) || return false
                want, got = Float32.(host), Float32.(new)
                scale = sqrt(sum(abs2, want) / length(want))
                return all(abs.(got .- want) .<= 3.0f-2 .* (abs.(want) .+ scale))
            end
            # A core for which Peano once put two lock instructions too close to each
            # other, which made its results wrong.
            @testset "lock instructions that were too close" begin
                @fuse function scaled(x, W1, b1, W2, b2, W3, b3, s1, s2, s3, s4)
                    h1 = BFloat16.(relu.(W1 * x .+ b1))
                    h2 = BFloat16.(relu.(W2 * h1 .+ b2))
                    return exp.(softmax_floor.((W3 * h2 .+ b3) .* s1 .- maximum((W3 * h2 .+ b3) .* s2; dims = 1))) .*
                        inv.(sum(exp.(softmax_floor.((W3 * h2 .+ b3) .* s3 .- maximum((W3 * h2 .+ b3) .* s4; dims = 1))); dims = 1))
                end
                arrays = (noise(128, 128), noise(64, 128), noise(64, 1), noise(64, 64), noise(64, 1), noise(10, 64), noise(10, 1))
                given = map(NPUArray, arrays)
                factors = (0.5f0, 0.5000001f0, 0.5000002f0, 0.5000003f0)
                x, W1, b1, W2, b2, W3, b3 = map(exact, arrays)
                h = exact(BFloat16.(relu.(W1 * x .+ b1)))
                h = exact(BFloat16.(relu.(W2 * h .+ b2)))
                expected = softmax((W3 * h .+ b3) .* 0.5f0; dims = 1)
                for _ in 1:4
                    @test isapprox(quiet(() -> Array(scaled(given..., factors...))), expected; rtol = 2.0e-2)
                end
                IRON.empty_plans!()
            end
            # Networks whose layers have no parts of weights in common of their
            # own: each is one launch of common tiles.
            @testset "layers of common tiles" begin
                rounded(q) = shift_round_saturate(Int8, q, 7)
                function dense_bf(x, W1, b1, W2, b2, W3, b3)
                    @fuse begin
                        h1 = BFloat16.(relu.(W1 * x .+ b1))
                        h2 = BFloat16.(relu.(W2 * h1 .+ b2))
                        W3 * h2 .+ b3
                    end
                end
                function dense_i8(x, W1, b1, W2, b2)
                    @fuse begin
                        h = shift_round_saturate.(Int8, relu.(W1 * x .+ b1), 7)
                        shift_round_saturate.(Int8, W2 * h .+ b2, 7)
                    end
                end
                for sizes in ((784, 300, 100, 10), (784, 500, 250, 10))
                    weights = [BFloat16.(rand(rng, -4:4, sizes[i + 1], sizes[i])) ./ BFloat16(32) for i in 1:3]
                    biases = [noise(M) for M in sizes[2:end]]
                    x = noise(sizes[1], 64)
                    new, launches = on_npu(dense_bf, x, weights[1], biases[1], weights[2], biases[2], weights[3], biases[3])
                    h = foldl(1:2; init = Float32.(x)) do h, i
                        relu.(Float32.(weights[i]) * h .+ Float32.(biases[i]))
                    end
                    @test isapprox(new, Float32.(weights[3]) * h .+ Float32.(biases[3]); rtol = 2.0e-2)
                    @test length(only(launches)) == 3
                end
                for (K, M, L) in ((784, 256, 64), (784, 300, 100))
                    x, W1, W2 = (rand(rng, Int8(-7):Int8(7), size...) for size in ((K, 64), (M, K), (L, M)))
                    b1, b2 = rand(rng, Int32(-99):Int32(99), M), rand(rng, Int32(-99):Int32(99), L)
                    new, launches = on_npu(dense_i8, x, W1, b1, W2, b2)
                    h = rounded.(relu.(Int32.(W1) * Int32.(x) .+ b1))
                    @test new == rounded.(Int32.(W2) * Int32.(h) .+ b2) && length(only(launches)) == 2
                end
            end
            dense(W, x, b) = @fuse BFloat16.(relu.(W * x .+ b))
            # Tiles of many columns for each core; few columns dealt to the
            # cores of a column and the weights in bands, whole or in parts;
            # rows and columns that are not whole tiles; weights in parts.
            for (M, K, N, template) in [
                    (128, 128, 1024, IRON.fused_columns!), (512, 128, 1024, IRON.fused_bands_groups!), (512, 128, 1, IRON.fused_bands!), (512, 128, 64, IRON.fused_bands_parts!),
                    (100, 100, 100, IRON.fused_bands_parts!), (1000, 64, 64, IRON.fused_bands!), (64, 787, 40, IRON.fused_columns_parts!),
                ]
                host, new, launches = both(dense, noise(M, K), noise(K, N), noise(M))
                @test like_host(host, new)
                @test launches == [[template]]
            end
            # A number is given when a launch runs: one launch for all of them.
            scaled(W, x, b, s) = @fuse BFloat16.((W * x .+ b) .* s)
            W, x, b = noise(96, 128), noise(128, 64), noise(96)
            for s in (0.37f0, BFloat16(-1.5))
                host, new, launches = both(scaled, W, x, b, s)
                @test like_host(host, new)
                @test launches == [[IRON.fused_bands_parts!]]
            end
            # Functions of columns: in the tile of the product, and of longer
            # columns in a pass of their own.
            soft(W, x, b) = @fuse softmax(W * x .+ b; dims = 1)
            # The pass and the product store tiles of one size where they
            # can, as with whole columns of 1024 rows. The tiles of 1000 rows
            # are smaller than the objects of their stream, so the rounds of
            # a column are many transfers, the first after its header.
            passed(template) = [template, IRON.fused_column_pass!]
            for (M, N, templates) in [
                    (64, 64, [IRON.fused_columns!]), (200, 64, passed(IRON.fused_bands_groups!)),
                    (1000, 64, passed(IRON.fused_bands_parts!)), (1024, 1024, passed(IRON.fused_columns!)),
                ]
                host, new, launches = both(soft, noise(M, 128), noise(128, N), noise(M))
                @test like_host(host, new)
                @test launches == [templates]
            end
            # Sums of products, whose terms a core adds to one tile of sums:
            # with weights that a core holds whole and in parts, an argument
            # of the function, and a function of columns.
            residual(U, x, V, p, b) = @fuse BFloat16.(U * x .+ V * p .+ b)
            attention(U, x, V, p) = @fuse BFloat16.(softmax(U * x .+ V * p; dims = 1))
            host, new, launches = both(residual, noise(128, 128), noise(128, 64), noise(128, 512), noise(512, 64), noise(128))
            @test like_host(host, new)
            @test launches == [[IRON.fused_sum_columns!]]
            host, new, launches = both(attention, noise(128, 128), noise(128, 256), noise(128, 128), noise(128, 256))
            @test like_host(host, new)
            @test launches == [[IRON.fused_sum_columns!]]
            # Terms whose weights have 784 and 512 columns, for which parts of
            # the first alone leave the second without a step: no other
            # design computes this sum. Each element is the host's to a step
            # of `BFloat16`.
            for N in (16, 1000)
                given = (noise(10, 784), noise(784, N), noise(10, 512), noise(512, N), noise(10))
                z = quiet(() -> Array(residual(map(NPUArray, given)...)))
                launches = made_launches()
                @test [[IRON.written_kernel(s.kernel.f) for s in l.stages] for l in launches] == [[IRON.fused_sum_columns!]]
                U, x, V, p, b = map(a -> Float32.(a), given)
                want = U * x .+ V * p .+ b
                @test all(abs.(Float32.(z) .- want) .<= abs.(want) ./ 128 .+ 1.0f-5 * maximum(abs, want))
                IRON.empty_plans!()
            end
            # The tiles of the product overlap where its rows are not whole
            # tiles, and those of a pass in place, which holds whole columns,
            # do not: the array of the result alone is run as a stand-in that
            # holds whole tiles. What the product stores for the pass to load
            # is not copied to it before the launch.
            W, x, b = map(NPUArray, (noise(200, 128), noise(128, 64), noise(200)))
            quiet(() -> soft(W, x, b))
            launch = only(made_launches()).launch
            copied = findall(!isnothing, launch.copied)
            @test launch.stores[copied] == [true] && launch.loads[copied] == [false]
            IRON.empty_plans!()
            # Without a pass no array is copied.
            quiet(() -> dense(W, x, b))
            launch = only(made_launches()).launch
            @test all(isnothing, launch.copied)
            IRON.empty_plans!()
            # Products of `Int8` whose parts do not divide `K`: the last part is
            # the last rows, the rows it has in common with the part before are
            # zeros in it, and no array is copied.
            product!(y, a, b) = @fuse y .= a * b
            for (M, K, N, form, template) in [
                    (128, 700, 256, IRON.DenseForm(32, 8, 256, :columns, 256), IRON.fused_columns_parts!),
                    (132, 700, 300, IRON.DenseForm(32, 32, 256, :groups, 256), IRON.fused_bands_groups!),
                    (64, 700, 128, IRON.DenseForm(32, 32, 256, :bands, 256), IRON.fused_bands_parts!),
                    (64, 196, 128, IRON.DenseForm(32, 32, 96, :groups, 96), IRON.fused_bands_groups!),
                ]
                A, B = rand(rng, Int8(-9):Int8(9), M, K), rand(rng, Int8(-9):Int8(9), K, N)
                y = NPUArray{Int32}(undef, M, N)
                IRON.with_options(; form) do
                    quiet(() -> product!(y, NPUArray(A), NPUArray(B)))
                end
                @test Array(y) == Int32.(A) * Int32.(B)
                launch = only(made_launches())
                @test [s.kernel.f for s in launch.stages] == [template] && all(isnothing, launch.launch.copied)
                IRON.empty_plans!()
            end
            # The same with as many columns as rows of `x`, whose columns the
            # launch pads: the last rows count once and are not lost. In 204 rows
            # the last part of 64 has 52 that count already, which are not whole
            # strips of 8. Then tiles of which a core computes a last column of
            # blocks alone, with other steps along `K` than those in its loop.
            groups(tn) = IRON.DenseForm(32, tn, 64, :groups, 64)
            for (M, K, N, form) in (
                    (64, 200, 200, groups(64)), (200, 200, 200, groups(64)), (200, 200, 1000, groups(64)), (64, 204, 256, groups(16)),
                    (96, 208, 96, IRON.DenseForm(48, 24, 104, :groups, 104)), (64, 80, 64, IRON.DenseForm(16, 8, 40, :groups, 40)),
                    (128, 144, 96, IRON.DenseForm(64, 24, 72, :groups, 72)),
                )
                A, B = rand(rng, Int8(-9):Int8(9), M, K), rand(rng, Int8(-9):Int8(9), K, N)
                y = NPUArray{Int32}(undef, M, N)
                IRON.with_options(; form) do
                    quiet(() -> product!(y, NPUArray(A), NPUArray(B)))
                end
                @test Array(y) == Int32.(A) * Int32.(B)
                @test [s.kernel.f for s in only(made_launches()).stages] == [IRON.fused_bands_groups!]
                IRON.empty_plans!()
            end
            # Results of so few bands that most columns of the array have none, and
            # layers whose results are padded to the objects of their stream,
            # each core's in many parts.
            for M in (10, 100)
                A, B = rand(rng, Int8(-9):Int8(9), M, 128), rand(rng, Int8(-9):Int8(9), 128, 4096)
                y = NPUArray{Int32}(undef, M, 4096)
                IRON.with_options(; form = IRON.DenseForm(64, 64, 64, :groups, 64)) do
                    quiet(() -> product!(y, NPUArray(A), NPUArray(B)))
                end
                @test Array(y) == Int32.(A) * Int32.(B)
                @test [s.grid for s in only(made_launches()).stages] == [(4, cld(M, 64))]
                IRON.empty_plans!()
            end
            three_layers!(h1, h2, h3, W1, W2, W3, x) = @fuse begin
                h1 .= shift_round_saturate.(Int8, W1 * x, 7)
                h2 .= shift_round_saturate.(Int8, W2 * h1, 5)
                h3 .= shift_round_saturate.(Int8, W3 * h2, 7)
            end
            let sizes = (621, 16, 256, 128), N = 41
                weights = [rand(rng, Int8(-9):Int8(9), sizes[i + 1], sizes[i]) for i in 1:3]
                x = rand(rng, Int8(-9):Int8(9), sizes[1], N)
                results = [NPUArray{Int8}(undef, n, N) for n in sizes[2:4]]
                quiet(() -> three_layers!(results..., map(NPUArray, weights)..., NPUArray(x)))
                for (W, result, shift) in zip(weights, results, (7, 5, 7))
                    x = shift_round_saturate.(Int8, Int32.(W) * Int32.(x), shift)
                    @test Array(result) == x
                end
                IRON.empty_plans!()
            end
            # Tiles of `x` that a memory tile holds, where `K` is a multiple of
            # what it does, and next to that; with a bias and results of `Int8`
            # too, and as two stages of a launch.
            scaled!(y, a, b, c) = @fuse y .= shift_round_saturate.(Int8, relu.(a * b .+ c), 7)
            held = IRON.DenseForm(32, 16, 32, :groups, 32, 128)
            for (M, K, N, whole) in ((256, 256, 128, true), (129, 128, 125, true), (255, 384, 131, true), (300, 256, 66, true), (160, 255, 128, false), (164, 260, 124, false), (192, 129, 64, false), (200, 160, 72, false))
                A, B, c = rand(rng, Int8(-9):Int8(9), M, K), rand(rng, Int8(-9):Int8(9), K, N), rand(rng, Int32(-999):Int32(999), M)
                sums = Int32.(A) * Int32.(B)
                y, z = NPUArray{Int32}(undef, M, N), NPUArray{Int8}(undef, M, N)
                IRON.with_options(; form = held) do
                    quiet(() -> product!(y, NPUArray(A), NPUArray(B)))
                    quiet(() -> scaled!(z, NPUArray(A), NPUArray(B), NPUArray(c)))
                end
                @test Array(y) == sums
                @test Array(z) == shift_round_saturate.(Int8, max.(sums .+ c, Int32(0)), 7)
                @test all(key -> key[end - 2] == (whole ? 4 : 1), keys(IRON.TILE_DESIGNS))
                IRON.empty_plans!()
            end
            # Memory tiles that keep the weights and send them again. The sequence of a launch
            # says how much and how often, so launches of several sizes run on one
            # design in turns: with bands of half of what a memory tile has for them and of
            # all of it, sent twice to 64 times, in one round and in several, of which two send
            # as often as the locks count.
            IRON.with_options(; form = IRON.DenseForm(32, 32, 64, :groups, 64), tiles = IRON.TileOptions(; keep = true)) do
                launches = map(((512, 256, 384), (256, 128, 512), (768, 4096, 256), (256, 8192, 256), (300, 256, 250), (256, 64, 4096), (512, 64, 8192))) do (M, K, N)
                    A, B = rand(rng, Int8(-9):Int8(9), M, K), rand(rng, Int8(-9):Int8(9), K, N)
                    (y = NPUArray{Int32}(undef, M, N), a = NPUArray(A), b = NPUArray(B), want = Int32.(A) * Int32.(B))
                end
                for (y, a, b, want) in (launches..., reverse(launches)..., launches...)
                    fill!(y, 0)
                    quiet(() -> product!(y, a, b))
                    @test Array(y) == want
                end
                @test all(key -> key[end - 4], keys(IRON.TILE_DESIGNS)) && length(IRON.TILE_DESIGNS) == 1
                IRON.empty_plans!()
                # The first factor given as its transpose, whose weights the host sends in whole columns, but for
                # 8192 rows, which are too many.
                turned!(y, at, b) = (@fuse y .= at' * b; nothing)
                foreach(((y, a, b, want),) -> (fill!(y, 0); quiet(() -> turned!(y, NPUArray(permutedims(Array(a))), b)); @test Array(y) == want), launches)
                @test all(key -> key[end - 4], keys(IRON.TILE_DESIGNS)) && length(IRON.TILE_DESIGNS) == 1
                IRON.empty_plans!()
                # With a bias, which goes to the cores once for each round, before the weights.
                for (M, K, N) in ((512, 256, 384), (300, 256, 250))
                    A, B, c = rand(rng, Int8(-9):Int8(9), M, K), rand(rng, Int8(-9):Int8(9), K, N), rand(rng, Int32(-999):Int32(999), M)
                    z = NPUArray{Int8}(undef, M, N)
                    quiet(() -> scaled!(z, NPUArray(A), NPUArray(B), NPUArray(c)))
                    @test Array(z) == shift_round_saturate.(Int8, max.(Int32.(A) * Int32.(B) .+ c, Int32(0)), 7)
                    @test all(key -> key[end - 4], keys(IRON.TILE_DESIGNS))
                    IRON.empty_plans!()
                end
            end
            # So do those of a kernel written by hand, where a launch is worth it.
            for (M, K, N, kept) in ((512, 1024, 2048, true), (512, 256, 512, false), (500, 1024, 2048, true), (1024, 64, 8192, true))
                A, B = rand(rng, Int8(-9):Int8(9), M, K), rand(rng, Int8(-9):Int8(9), K, N)
                y, a, b = NPUArray{Int32}(undef, M, N), NPUArray(A), NPUArray(B)
                quiet(() -> @npu grid = (4, cld(M, 64)) product_by_rows!(y, a, b, cld(K, 64), cld(N, 4 * 32), nt.Constant((64, 32, 64))))
                @test Array(y) == Int32.(A) * Int32.(B)
                @test only(keys(IRON.TILE_DESIGNS))[end - 4] == kept
                # The same launch without that is another one.
                fill!(y, 0)
                call = IRON.tile_call(product_by_rows!, (y, a, b, cld(K, 64), cld(N, 4 * 32), nt.Constant((64, 32, 64))); grid = (4, cld(M, 64)))
                quiet(() -> IRON.launch_tiles([call]; options = IRON.TileOptions(; keep = false)))
                @test Array(y) == Int32.(A) * Int32.(B) && length(IRON.TILE_DESIGNS) == 1 + kept
                IRON.empty_plans!()
            end
            # Several stages on a design that keeps: weights that the host sends once, twice, and every
            # time, as they are taken too often or do not fit.
            products!(stages) = foreach(stages) do (y, a, b)
                (M, K), N = size(a), size(b, 2)
                @tile grid = (4, cld(M, 64)) product_by_rows!(y, a, b, cld(K, 64), cld(N, 4 * 32), nt.Constant((64, 32, 64)))
            end
            for (sizes, sent) in [
                    ((512, 1024, 2048), (512, 64, 4224), (512, 256, 1024)) => [1, 2, 1],
                    ((512, 1024, 2048), (500, 64, 12288)) => [1, 96],
                    ((512, 12288, 256), (512, 64, 4224)) => [2, 2],
                ]
                stages = map(sizes) do (M, K, N)
                    (NPUArray{Int32}(undef, M, N), NPUArray(rand(rng, Int8(-9):Int8(9), M, K)), NPUArray(rand(rng, Int8(-9):Int8(9), K, N)))
                end
                quiet(() -> IRON.launch_tiles(first(IRON.program_stages(products!, stages)); options = IRON.TileOptions(; keep = true)))
                for (y, a, b) in stages
                    @test Array(y) == Int32.(Array(a)) * Int32.(Array(b))
                end
                design = only(values(IRON.TILE_DESIGNS)).design
                @test design.kept > 0
                link = IRON.shared_link(design)
                @test [IRON.kept_host_repeat(link, 64 * K, cld(N, 128)) for (_, K, N) in sizes] == sent
                IRON.empty_plans!()
            end
            # The first factor given as its transpose.
            for (M, K, N, indexed) in ((512, 1024, 2048, false), (500, 1024, 250, false), (128, 192, 256, true))
                A, B = rand(rng, Int8, M, K), rand(rng, Int8, K, N)
                y, a, b = NPUArray{Int32}(undef, M, N), NPUArray(permutedims(A)), NPUArray(B)
                quiet(() -> @npu grid = (4, cld(M, 64)) product_transposed!(y, a, b, cld(K, 64), cld(N, 4 * 32), nt.Constant((64, 32, 64)), nt.Constant(indexed)))
                want = Int32.(A) * Int32.(B)
                indexed && (want[1:64:end, 1:32:end] .+= Int32(1))
                @test Array(y) == want
                IRON.empty_plans!()
            end
            # The same in `@fuse` and with `*`: a launch over columns, bands and groups of columns,
            # a network whose second factor is computed, and a matrix with itself. A kernel that is
            # given a transpose loads tiles of it.
            turned_layer(At, x, b) = @fuse shift_round_saturate.(Int8, relu.(At' * x .+ b), 7)
            turned_layers(At, x, b, C) = @fuse begin
                h = shift_round_saturate.(Int8, relu.(transpose(At) * x .+ b), 7)
                h, C * h
            end
            for (M, K, N) in ((64, 64, 512), (64, 64, 64), (500, 1000, 250), (37, 50, 11), (256, 784, 100))
                A, x, C = rand(rng, Int8, M, K), rand(rng, Int8, K, N), rand(rng, Int8, 100, M)
                b, at = rand(rng, Int32(-999):Int32(999), M), permutedims(A)
                sums = Int32.(A) * Int32.(x)
                h = shift_round_saturate.(Int8, max.(sums .+ b, Int32(0)), 7)
                @test quiet(() -> Array(NPUArray(at)' * NPUArray(x))) == sums
                IRON.empty_plans!()
                @test first(on_npu(turned_layer, at, x, b)) == h
                got = quiet(() -> map(Array, turned_layers(NPUArray(at), NPUArray(x), NPUArray(b), NPUArray(C))))
                @test got == (h, Int32.(C) * Int32.(h))
                IRON.empty_plans!()
            end
            let A = rand(rng, Int8, 192, 128), a = NPUArray(A)
                @test quiet(() -> Array(a' * a)) == Int32.(A') * Int32.(A)
                IRON.empty_plans!()
                y = NPUArray{Int32}(undef, 128, 128)
                quiet(() -> @npu grid = (4, 2) product_by_rows!(y, a', a, 3, 1, nt.Constant((64, 32, 64))))
                @test Array(y) == Int32.(A') * Int32.(A)
                IRON.empty_plans!()
            end
            # Parts of tiles, which start after the first element of the tile.
            for (T, turned) in ((Int8, false), (Int8, true), (BFloat16, false))
                W, B = T.(rand(rng, -100:100, (turned ? (32, 128) : (64, 64))...)), T.(rand(rng, -100:100, 32, 128))
                S = T === Int8 ? Int32 : Float32
                y = NPUArray{S}(undef, 64, 128)
                quiet(() -> @npu grid = (4,) product_of_parts!(y, NPUArray(W), NPUArray(B), nt.Constant(turned)))
                part = turned ? permutedims(W[:, 65:128]) : W[:, 33:64]
                want = zeros(S, 64, 128)
                for j in 1:32:128, g in (0, 16)
                    want[:, (j + 16):(j + 31)] .+= S.(part) * S.(B[:, (j + g):(j + g + 15)])
                end
                @test Array(y) == want
                IRON.empty_plans!()
            end
            two_layers!(z, h, A, x, b, C, c) = @fuse begin
                h .= shift_round_saturate.(Int8, relu.(A * x .+ b), 7)
                z .= shift_round_saturate.(Int8, C * h .+ c, 5)
            end
            for (M, whole) in ((256, true), (160, false))
                A, x, C = (rand(rng, Int8(-9):Int8(9), dims) for dims in ((M, 128), (128, 128), (200, M)))
                b, c = rand(rng, Int32(-999):Int32(999), M), rand(rng, Int32(-99):Int32(99), 200)
                h, z = NPUArray{Int8}(undef, M, 128), NPUArray{Int8}(undef, 200, 128)
                IRON.with_options(; form = held) do
                    quiet(() -> two_layers!(z, h, NPUArray(A), NPUArray(x), NPUArray(b), NPUArray(C), NPUArray(c)))
                end
                want = shift_round_saturate.(Int8, max.(Int32.(A) * Int32.(x) .+ b, Int32(0)), 7)
                @test Array(h) == want && Array(z) == shift_round_saturate.(Int8, Int32.(C) * Int32.(want) .+ c, 5)
                @test length(only(made_launches()).stages) == 2
                @test only(keys(IRON.TILE_DESIGNS))[end - 2] == (whole ? 4 : 1)
                IRON.empty_plans!()
            end
            # `BFloat16` products in groups of columns are also right for
            # rows that are not whole tiles.
            for (M, K, N) in ((512, 128, 256), (500, 128, 256))
                A, B = BFloat16.(rand(rng, -4:4, M, K) ./ 8), BFloat16.(rand(rng, -4:4, K, N) ./ 8)
                y = NPUArray{Float32}(undef, M, N)
                IRON.with_options(; form = IRON.DenseForm(64, 32, 64, :groups)) do
                    quiet(() -> product!(y, NPUArray(A), NPUArray(B)))
                end
                @test Array(y) == Float32.(A) * Float32.(B)
                launch = only(made_launches())
                @test IRON.written_kernel(only(launch.stages).kernel.f) == IRON.fused_bands_groups!
                IRON.empty_plans!()
            end
            # Parts of `Int8` that overlap: the rows they have in common count
            # once, also with the largest products there are and with as many
            # columns as rows of `x`.
            overlapping = IRON.DenseForm(64, 32, 112, :groups, 80)
            for (M, K, N) in ((128, 512, 256), (100, 272, 272), (64, 192, 133)), x in (nothing, Int8(-128))
                A, B = (x === nothing ? rand(rng, Int8, dims) : fill(x, dims) for dims in ((M, K), (K, N)))
                c = rand(rng, Int32(-99999):Int32(99999), M)
                sums = Int32.(A) * Int32.(B)
                y, z = NPUArray{Int32}(undef, M, N), NPUArray{Int8}(undef, M, N)
                IRON.with_options(; form = overlapping) do
                    quiet(() -> product!(y, NPUArray(A), NPUArray(B)))
                    quiet(() -> scaled!(z, NPUArray(A), NPUArray(B), NPUArray(c)))
                end
                @test Array(y) == sums
                @test Array(z) == shift_round_saturate.(Int8, max.(sums .+ c, Int32(0)), 7)
                IRON.empty_plans!()
            end
            # Weights in low precision, a tile of which is decoded for the columns
            # of `x` of a group in one tile, in two or in four, and batches that are not whole groups.
            for W in (Microfloats.Float8_E4M3FN, MX{Microfloats.Float8_E4M3FN}), (K, Kp, tn) in ((256, 32, 64), (256, 64, 64), (392, 56, 64), (392, 112, 64), (256, 128, 40)), N in (512, 300)
                A = W <: MX ? IRON.QuantizedMatrix{W}(noise(128, K)) : NPUArray(W.(noise(128, K)))
                B = BFloat16.(rand(rng, -4:4, K, N) ./ 4)
                y = NPUArray{Float32}(undef, 128, N)
                W <: MX && Kp == 56 && continue # not whole chunks
                IRON.with_options(; form = IRON.DenseForm(64, tn, Kp, :groups)) do
                    quiet(() -> product!(y, A, NPUArray(B)))
                end
                @test isapprox(Array(y), Float32.(Float64.(Array(A)) * Float64.(B)); rtol = 1.0e-5)
                @test IRON.written_kernel(only(only(made_launches()).stages).kernel.f) == IRON.fused_bands_groups!
                IRON.empty_plans!()
            end
            # `softmax` in the design over rows of the layer before it: of columns
            # that a tile holds and of longer ones, with batches that are whole
            # rounds of tiles or not, a factor known when it is launched, and
            # inputs so large or so alike that only their differences count.
            classes!(p, h, x, W1, b1, W2, b2, s) = @fuse begin
                h .= BFloat16.(relu.(W1 * x .+ b1))
                p .= softmax((W2 * h .+ b2) .* s; dims = 1)
            end
            for (K, H, M, N, template) in (
                        (784, 512, 10, 4096, IRON.fused_spread_columns!), (784, 512, 10, 4000, IRON.fused_spread_columns!), (256, 256, 10, 1000, nothing),
                        (256, 256, 1, 1024, nothing), (256, 256, 1000, 256, IRON.fused_spread_pass!), (256, 256, 1000, 100, nothing),
                    ), s in (1.7f0, 2000.0f0, 0.0f0)
                W1, b1, W2, b2, x = noise(H, K), noise(H), noise(M, H), noise(M), noise(K, N)
                h, p = NPUArray{BFloat16}(undef, H, N), NPUArray{Float32}(undef, M, N)
                quiet(() -> classes!(p, h, map(NPUArray, (x, W1, b1, W2, b2))..., s))
                want = softmax((Float64.(W2) * Float64.(Array(h)) .+ Float64.(b2)) .* s; dims = 1)
                @test isapprox(Array(p), want; atol = 2.0e-3)
                found = [IRON.written_kernel(stage.kernel.f) for l in made_launches() for stage in l.stages]
                @test template === nothing || template in found
                IRON.empty_plans!()
            end
            # Sizes that are not multiples of 4, so that parts, tiles of rows and
            # groups of columns that end with an array would start at other than
            # a whole 32-bit word, and the launch pads some of the arrays.
            narrowed!(y, a, b, c) = @fuse y .= shift_round_saturate.(Int8, relu.(a * b .+ c), 7)
            for form in (
                        IRON.DenseForm(32, 8, 256, :columns, 256), IRON.DenseForm(32, 32, 256, :groups, 256),
                        IRON.DenseForm(32, 32, 256, :bands, 256), IRON.DenseForm(128, 32, 64, :groups, 64),
                    ), (M, K, N) in ((129, 701, 125), (130, 702, 126), (131, 703, 127), (128, 702, 128), (130, 254, 126))
                form.kind === :bands && K > form.Kp && continue
                A, B, c = rand(rng, Int8(-9):Int8(9), M, K), rand(rng, Int8(-9):Int8(9), K, N), rand(rng, Int32(-999):Int32(999), M)
                sums = Int32.(A) * Int32.(B)
                y, z = NPUArray{Int32}(undef, M, N), NPUArray{Int8}(undef, M, N)
                IRON.with_options(; form) do
                    quiet(() -> product!(y, NPUArray(A), NPUArray(B)))
                    quiet(() -> narrowed!(z, NPUArray(A), NPUArray(B), NPUArray(c)))
                end
                @test Array(y) == sums
                @test Array(z) == shift_round_saturate.(Int8, max.(sums .+ c, Int32(0)), 7)
                IRON.empty_plans!()
            end
            # The same in the forms that `@fuse` picks itself, with the weights
            # in parts over the columns: an odd number of rows of `BFloat16`,
            # and one of `Int8` that is not a multiple of 4.
            for (T, M, K, N) in ((BFloat16, 83, 641, 30), (BFloat16, 101, 272, 333), (Int8, 13, 810, 333))
                A, B = T.(rand(rng, -4:4, M, K)), T.(rand(rng, -4:4, K, N))
                y = NPUArray{T === Int8 ? Int32 : Float32}(undef, M, N)
                quiet(() -> product!(y, NPUArray(A), NPUArray(B)))
                @test Array(y) == Int32.(A) * Int32.(B)
                launch = only(made_launches())
                @test only(launch.stages).kernel.f == IRON.fused_columns_parts!
                IRON.empty_plans!()
            end
            # A number of `Int32` is one of the launch, sent by its bits: also
            # those of a `NaN`, and more of them than a `Float32` has. The
            # design is the same for all of them.
            shifted!(y, a, b, t) = @fuse y .= a * b .+ t
            times!(y, a, b, s) = @fuse y .= shift_round_saturate.(Int8, (a * b) .* s, 6)
            let (M, K, N) = (130, 96, 40)
                A, B = rand(rng, Int8(-9):Int8(9), M, K), rand(rng, Int8(-9):Int8(9), K, N)
                sums = Int32.(A) * Int32.(B)
                y, z = NPUArray{Int32}(undef, M, N), NPUArray{Int8}(undef, M, N)
                for t in Int32[-8388607, 2143289345, 16777217, 0], s in Int32[3, -5]
                    quiet(() -> shifted!(y, NPUArray(A), NPUArray(B), t))
                    quiet(() -> times!(z, NPUArray(A), NPUArray(B), s))
                    @test Array(y) == sums .+ t
                    @test Array(z) == shift_round_saturate.(Int8, sums .* s, 6)
                end
                @test all(l -> l.float_positions == [1], made_launches())
                @test length(IRON.TILE_DESIGNS) == 2
                IRON.empty_plans!()
            end
            # Weights with long columns, whose bands of rows the columns of the
            # array take in turn: 65 bands, the last of them moved back to end
            # with the weights where they do not divide the rows.
            for M in (4160, 4100)
                A, B = rand(rng, Int8(-9):Int8(9), M, 128), rand(rng, Int8(-9):Int8(9), 128, 16)
                y = NPUArray{Int32}(undef, M, 16)
                quiet(() -> product!(y, NPUArray(A), NPUArray(B)))
                @test Array(y) == Int32.(A) * Int32.(B)
                stage = only(only(made_launches()).stages)
                @test IRON.deals_in_turn(IRON.plan_launch(stage.kernel; sizes = ((M, 16), (M, 128), (128, 16)), stage.grid, stage.integers), 8)
                IRON.empty_plans!()
            end
            # The layers of a network in one launch.
            mlp(x, W1, b1, W2, b2, W3, b3) = @fuse begin
                h1 = BFloat16.(relu.(W1 * x .+ b1))
                h2 = BFloat16.(relu.(W2 * h1 .+ b2))
                softmax(W3 * h2 .+ b3; dims = 1)
            end
            for (M1, M2, templates) in [
                    (512, 128, [IRON.fused_bands_parts!, IRON.fused_bands_parts!, IRON.fused_columns_parts!]),
                    (2048, 2048, [IRON.fused_bands_groups!, IRON.fused_bands_groups!, IRON.fused_spread_columns!]),
                ]
                host, new, launches = both(mlp, noise(128, 256), noise(M1, 128), noise(M1), noise(M2, M1), noise(M2), noise(10, M2), noise(10))
                @test like_host(host, new)
                @test launches == [templates]
            end
            # A shared design of tile kernels: the kernels of a dry run with
            # few columns run the launches of more columns, on one design.
            layers(x, W1, b1, W2, b2) = @fuse begin
                h = BFloat16.(relu.(W1 * x .+ b1))
                BFloat16.(W2 * h .+ b2)
            end
            weights = map(NPUArray, (noise(512, 128), noise(512), noise(128, 512), noise(128)))
            inputs = Dict(N => NPUArray(noise(128, N)) for N in (16, 64))
            expected = Dict(N => quiet(() -> Array(layers(inputs[N], weights...))) for N in (16, 64))
            IRON.empty_plans!()
            let
                design = quiet(() -> IRON.SharedDesign(() -> layers(inputs[16], weights...)))
                @test occursin("tile kernels", sprint(show, design))
                IRON.reset_run_counts!()
                for N in (16, 64)
                    @test quiet(() -> IRON.shared(() -> Array(layers(inputs[N], weights...)), design; strict = true)) == expected[N]
                end
                @test IRON.run_counts().fallbacks == 0
                ran = [s.kernel.id for l in made_launches() for s in l.stages]
                programs = map(id -> get(IRON.SAME_PROGRAM, id, id), ran)
                @test length(ran) == 4 && issubset(programs, map(IRON.kernel_identity, design.tiles.design))
                # A launch that the dry run did not record has no kernels in the design.
                other(x, W) = @fuse BFloat16.(tanh.(W * x))
                @test_throws "recorded no launch whose tile kernels" quiet() do
                    IRON.shared(() -> other(inputs[16], weights[1]), design; strict = true)
                end
            end
            IRON.empty_plans!()
            # Functions with and without arguments, and sums of products, on
            # one design, for batches of other sizes than those of its dry run.
            stages(x, W1, b1, W2, W3, b3, s) = begin
                h = @fuse BFloat16.(relu.(W1 * x .+ b1))
                l = @fuse BFloat16.(s .* (W2 * h))
                h, l, @fuse(BFloat16.(W3 * x .+ W2 * h .+ b3)), @fuse(W3 * l)
            end
            for (K, M) in ((128, 512), (512, 200))
                given = map(NPUArray, (noise(M, K), noise(M), noise(K, M), noise(K, K), noise(K)))
                batches = Dict(N => NPUArray(noise(K, N)) for N in (4, 16, 48, 128, 256))
                W1, b1, W2, W3, b3 = map(a -> Float32.(Array(a)), given)
                # Each element of each stage against the host's on what the device
                # stored of the stages before it, to a step of `BFloat16`.
                near(got, want) = all(abs.(Float32.(got) .- want) .<= abs.(want) ./ 128 .+ 1.0f-5 * maximum(abs, want))
                let
                    design = quiet(() -> IRON.SharedDesign(() -> stages(batches[16], given..., 1.0f0)))
                    for (N, x) in batches
                        h, l, added, product = quiet(() -> IRON.shared(() -> map(Array, stages(x, given..., 0.5f0)), design; strict = true))
                        X, H, L = Float32.(Array(x)), Float32.(h), Float32.(l)
                        @test near(h, max.(W1 * X .+ b1, 0))
                        @test near(l, 0.5f0 .* (W2 * H))
                        @test near(added, W3 * X .+ W2 * H .+ b3)
                        @test near(product, W3 * L)
                    end
                end
                IRON.empty_plans!()
            end
            # Layers whose weights have no number of columns in common: tiles
            # of one size for all, in parts that overlap.
            for (N, templates) in [(1, [IRON.fused_bands_parts!, IRON.fused_bands_parts!, IRON.fused_columns_parts!]), (1024, [IRON.fused_bands_groups!, IRON.fused_bands_groups!, IRON.fused_columns_parts!])]
                host, new, launches = both(mlp, noise(784, N), noise(512, 784), noise(512), noise(512, 512), noise(512), noise(10, 512), noise(10))
                @test like_host(host, new)
                @test launches == [templates]
            end
            # Designs on some of the columns of the array, over its columns and
            # over its rows, for tiles of columns that all cores of a row are sent,
            # and batches that are not whole rounds.
            for cols in (4, 6), (sizes, N, template) in (
                        ((64, 64, 512, 10), 1024, IRON.fused_columns!), ((784, 512, 512, 10), 1000, IRON.fused_columns_parts!),
                        ((256, 256, 256, 1000), 300, IRON.fused_spread_pass!),
                    )
                K, M1, M2, M3 = sizes
                arrays = (noise(K, N), noise(M1, K), noise(M1), noise(M2, M1), noise(M2), noise(M3, M2), noise(M3))
                host, new, launches = IRON.with_options(() -> both(mlp, arrays...); tiles = IRON.TileOptions(; columns = cols))
                @test like_host(host, new)
                @test template in reduce(vcat, launches)
                @test !isempty(used[]) && all(<=(cols), used[])
            end
            # Convolutions with their functions and pooling.
            lenet(x, w1, b1, w2, b2) = @fuse begin
                h = BFloat16.(maxpool(relu.(conv(x, w1) .+ b1), (2, 2)))
                BFloat16.(maxpool(relu.(conv(h, w2) .+ b2), (2, 2)))
            end
            for N in (3, 64)
                host, new, launches = both(lenet, noise(28, 28, 1, N), noise(5, 5, 1, 6), noise(1, 1, 6), noise(5, 5, 6, 16), noise(1, 1, 16))
                @test like_host(host, new)
                @test length(only(launches)) == 2 && all(==(IRON.fused_conv_tiles!), only(launches))
            end
            # The cores of one design hold an image of both convolutions, whose tiles share memory.
            given = map(NPUArray, (noise(28, 28, 1, 1000), noise(5, 5, 1, 6), noise(1, 1, 6), noise(5, 5, 6, 16), noise(1, 1, 16)))
            host = lenet(map(a -> Float32.(Array(a)), given)...)
            new = quiet(() -> Array(lenet(given...)))
            stages = only(made_launches()).stages
            @test like_host(host, new)
            @test [s.grid for s in stages] == [(1000,), (1000,)]
            IRON.empty_plans!()
            # They hold an image of the first of these and 16 of the other, small ones at a time.
            # The numbers are small integers, so the host computes the same ones.
            whole(dims...) = BFloat16.(rand(rng, -2:2, dims...))
            arrays = (whole(16, 16, 1, 1000), whole(5, 5, 1, 16), whole(1, 1, 16), whole(5, 5, 16, 16), whole(1, 1, 16))
            given = map(NPUArray, arrays)
            new = quiet(() -> Array(lenet(given...)))
            stages = only(made_launches()).stages
            @test [s.grid for s in stages] == [(1000,), (63,)]
            @test new == lenet(map(exact, arrays)...)
            @test any(!iszero, new)
            IRON.empty_plans!()
        end

        @testset "parts of an array on the host, and what ran" begin
            a = NPUArray(ints(64, 64))
            before = Array(a)
            @test IRON.on_host(data -> data[3, 5], a; write = false) == before[3, 5]
            IRON.on_host(data -> (data[:, 2] .= 1; nothing), a)
            @test Array(a)[:, 2] == ones(BFloat16, 64) && Array(a)[:, 3] == before[:, 3]
            @test IRON.on_host(sum, [1, 2, 3]) == 6
            b = NPUArray(ints(64, 16))
            quiet(() -> a * b)
            IRON.reset_run_counts!()
            @test IRON.run_counts().runs == 0 && IRON.run_counts().seconds == 0
            c = quiet(() -> a * b)
            # What the NPU stored is what the host then reads.
            @test IRON.on_host(copy, c; write = false) == exact(Array(a)) * exact(Array(b))
            quiet(() -> a * b)
            counts = IRON.run_counts()
            @test counts.runs == 2 && counts.switches == 0 && counts.designs >= 1 && counts.seconds > 0
            IRON.empty_plans!()
        end

        @testset "what a list keeps, and when it is launched" begin
            dense(W, x) = @fuse BFloat16.(relu.(W * x))
            dense!(y, W, x) = @fuse y .= BFloat16.(relu.(W * x))
            # Sums of 64 products of at most 3 in size are whole numbers below
            # 256, which `BFloat16` holds.
            want(W, x) = BFloat16.(max.(exact(W) * exact(x), 0))
            W0, x0 = BFloat16.(rand(rng, -1:1, 64, 64)), BFloat16.(rand(rng, -3:3, 64, 16))
            # The list of a fused function does not keep the arrays of a call
            # alive, also not the result that it made.
            # The call is in a function of its own, with variables of its
            # own, so that nothing here holds the arrays but what IRON keeps.
            @noinline function called()
                local W, x = NPUArray(W0), NPUArray(x0)
                local y = quiet(() -> dense(W, x))
                return Array(y) == want(W0, x0), (WeakRef(W), WeakRef(x), WeakRef(y))
            end
            right, refs = called()
            @test right
            IRON.synchronize()
            foreach(_ -> GC.gc(), 1:3)
            @test map(ref -> ref.value === nothing, refs) == (true, true, true)
            # The launches of the list are still those of the next call.
            before = IRON.run_counts().designs
            @test Array(quiet(() -> dense(NPUArray(W0), NPUArray(x0)))) == want(W0, x0)
            @test IRON.run_counts().designs == before

            # A run that fails leaves what it was to store without defined
            # contents: here it reads an array that is marked as one that a
            # failed launch was to store into.
            W, y = NPUArray(W0), NPUArray(x0)
            never = NPUArray(x0)
            IRON.undefine!(never, IRON.LAUNCH_FAILED)
            @test_throws "no defined contents" quiet(() -> dense!(y, W, never))
            @test_throws "did not complete" Array(y)
            quiet(() -> dense!(y, W, NPUArray(x0)))
            @test Array(y) == want(W0, x0)

            # Stages that store into arrays without elements are no launch,
            # and their results are arrays without elements, as Julia's.
            runs = IRON.run_counts().runs
            for (M, K, N) in ((64, 64, 0), (0, 64, 16))
                A, B = NPUArray(ints(M, K)), NPUArray(ints(K, N))
                @test size(Array(quiet(() -> dense(A, B)))) == (M, N)
                @test size(Array(quiet(() -> A * B))) == (M, N)
            end
            @test IRON.run_counts().runs == runs
            @test_throws "an array of size 64 x 0 has no elements" quiet(() -> dense(NPUArray(ints(64, 0)), NPUArray(ints(0, 16))))
            IRON.empty_plans!()
        end
    end
else
    @info "No NPU here: the tests that run on one are skipped"
end
