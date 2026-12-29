# Reductions of tiles: `sum`, `maximum` and `minimum` over any of their dimensions. The file is
# part of the module `NPUTile`.

# sum(tile; dims), maximum(tile; dims), minimum(tile; dims)
#
# The sum, the largest or the smallest over the dimensions `dims` of a tile, an
# integer or a tuple of integers, as in cuTile.jl: a tile in which those
# dimensions have the size 1, of the same element type. A dimension that the
# tile does not have changes nothing. Without `dims`, or with `dims = :`, of
# the whole tile, as a number.
#
# The dimensions are reduced one after the other, the last one first, each in
# the fastest of these ways that its sizes allow (`reduction_steps`):
#
# - Elements that are whole vectors apart, as those of a row of a matrix whose
#   rows are a multiple of 16: the vectors are combined (`reduce_slabs`).
# - Neighbors, or pieces of a power of two of elements that are neighbors, in
#   an even number: a shuffle of each two registers puts every other piece
#   into one vector, and the two vectors are combined (`reduce_pairs`). A
#   power of two takes that many rounds.
# - Pieces of another size, as 24 elements of 16 bits, where `gather!` can store the
#   results: the pieces are taken out of the registers they lie in and
#   combined, and the results put one after the other (`reduce_gathered`).
# - Anything else: the elements are copied one at a time to where they are
#   whole vectors apart (`reduce_elements`), 8 to 10 cycles each.
#
# Sums of `BFloat16` are kept in `Float32` (`kept_type`) and rounded once, at the end,
# but for those of two neighbors, which are rounded once anyway.
const REDUCED = Union{Float32, BFloat16, Int32, Int16, UInt16, Int8, UInt8}
@inline Base.sum(t::Tile; dims = :) = reduce_tile(+, t, dims)
@inline Base.maximum(t::Tile; dims = :) = reduce_tile(max, t, dims)
@inline Base.minimum(t::Tile; dims = :) = reduce_tile(min, t, dims)

@inline reduce_tile(op, t::Tile, dims) = kernel_problem(
    "`sum`, `maximum` and `minimum` are of a tile of `Float32`, `BFloat16`, `Int32`, `Int16`, `UInt16`, `Int8` or `UInt8`, \
    over `dims` that is an integer or a tuple of integers: convert a tile of another type first"
)
@inline reduce_tile(op::F, t::Tile{T}, ::Colon) where {F, T <: REDUCED} =
    tile_view(Tile{T, Tuple{1}}, reduced(op, t, Val(ntuple(identity, ndims(t)))), 0)[1]
@inline reduce_tile(op::F, t::Tile{T}, dims::Integer) where {F, T <: REDUCED} = reduced(op, t, Val((Int(dims),)))
@inline reduce_tile(op::F, t::Tile{T}, dims::Tuple{Vararg{Integer}}) where {F, T <: REDUCED} = reduced(op, t, Val(map(Int, dims)))

# The type in which what is combined of elements of `T` is kept.
kept_type(::Type, ::Type{T}) where {T} = T
kept_type(::Type{typeof(+)}, ::Type{BFloat16}) = Float32

# The lanes of the vectors of `T` that are combined, the most first.
reduction_lanes(::Type{T}) where {T} = (register_lanes(T),)
reduction_lanes(::Type{BFloat16}) = (32, 16)

"""
    reduction_steps(T, shape, dims) -> (steps, shape)

How a tile of `T` of the size `shape` is reduced over `dims`, and the size of
the result. A step is `(way, S, K, O, L)`: `K` pieces of `S` elements each, `O`
times, become one piece, with vectors of `L` lanes, and `way` is `:slabs`,
`:pairs` (which halves `K`), `:gathered` or `:elements`.
"""
function reduction_steps(@nospecialize(T), shape::Dims, dims)
    shape, steps = collect(shape), Tuple{Symbol, Int, Int, Int, Int}[]
    R, lanes = register_lanes(T), reduction_lanes(T)
    # What the memory of the tile holds: whole registers for all but what the kernel made.
    held = prod(shape)
    for d in sort(unique(collect(Int, dims)); rev = true)
        d > length(shape) && continue
        S, K, O = prod(shape[1:(d - 1)]), shape[d], prod(shape[(d + 1):end])
        shape[d] = 1
        while K > 1
            at = findfirst(L -> S % L == 0, lanes)
            if at !== nothing
                push!(steps, (:slabs, S, K, O, lanes[at]))
                K = 1
            elseif R % S == 0 && (S * K) % R == 0 && S * K > R
                # The pieces at the same place of a register first.
                push!(steps, (:slabs, R, S * K ÷ R, O, R))
                K = R ÷ S
            elseif iseven(K) && R % 2S == 0 && held >= R * cld(S * K * O, R)
                push!(steps, (:pairs, S, K, O, R))
                K ÷= 2
            elseif S > 1 && gathers(T, S, O) && held >= R * cld(S * K * O, R)
                push!(steps, (:gathered, S, K, O, R))
                K = 1
            else
                push!(steps, (:elements, S, K, O, first(lanes)))
                K = 1
            end
            held = R * cld(S * K * O, R)
        end
    end
    return steps, Tuple(shape)
end

@generated function reduced(op::F, t::Tile{T, D}, ::Val{Dims}) where {F, T, D, Dims}
    all(d -> d isa Int && d >= 1, Dims) ||
        return :(kernel_problem($("the dimensions that a tile is reduced over are positive integers, not $Dims")))
    shape = (D.parameters...,)
    steps, result = reduction_steps(T, shape, Dims)
    kept = isempty(steps) || (length(steps) == 1 && steps[1][1] === :pairs) ? T : kept_type(F, T)
    kept === T || ((steps, result) = reduction_steps(kept, shape, Dims))
    code = Expr(:block, Expr(:meta, :inline), :(flat = tile_view(Tile{T, Tuple{$(prod(shape))}}, t, 0)))
    # `reduce_pairs` keeps the type of the elements, so they are converted first. They are whole vectors then.
    kept !== T && steps[1][1] === :pairs && push!(code.args, :(flat = converted($kept, flat, Val($(prod(shape))))))
    for (way, S, K, O, L) in steps
        f = way === :slabs ? :reduce_slabs : way === :pairs ? :reduce_pairs : way === :gathered ? :reduce_gathered : :reduce_elements
        push!(code.args, :(flat = $f(op, flat, Val($S), Val($K), Val($O), Val($L))))
    end
    kept === T || push!(code.args, :(flat = converted(T, flat, Val($(prod(result))))))
    push!(code.args, :(return tile_view(Tile{T, Tuple{$(result...)}}, flat, 0)))
    return code
end

# A new tile for `n` elements of `T`, of whole registers: a step reads and writes vectors.
@inline registers_tile(::Type{T}, n::Int) where {T} = Tile{T}(undef, register_lanes(T) * cld(n, register_lanes(T)))

# The first `n` elements of `from`, whose memory holds whole vectors of 16, as `T`.
@inline function converted(::Type{T}, from::Tile{S}, ::Val{n}) where {T, S, n}
    to = registers_tile(T, n)
    for i in 1:16:n
        vstore!(Vec{16, T}(vload(Vec{16, S}, from, i)), to, i)
    end
    return to
end

# `K` pieces of `S` elements, whole vectors of `L` lanes, to one, `O` times. Four vectors of the result in each
# iteration where they come in fours, of one piece or of four: a core starts the next loads while one is on its
# way, and a loop of one vector an iteration waits for each (see `copy_whole!`).
@inline function reduce_slabs(op::F, from::Tile{T}, ::Val{S}, ::Val{K}, ::Val{O}, ::Val{L}) where {F, T, S, K, O, L}
    V, Kept = Vec{L, T}, kept_type(F, T)
    to = registers_tile(Kept, S * O)
    if S % 4L == 0
        for o in 0:(O - 1), i in 1:4L:S
            slabs!(op, to, o * S + i, from, o * K * S + i, V, Val(L), Val(S), Val(K))
        end
    elseif S == L && O % 4 == 0
        for o in 0:4:(O - 1)
            slabs!(op, to, o * S + 1, from, o * K * S + 1, V, Val(K * S), Val(S), Val(K))
        end
    else
        for o in 0:(O - 1), i in 1:L:S
            v = Vec{L, Kept}(vload(V, from, o * K * S + i))
            for k in 1:(K - 1)
                v = combined(op, v, vload(V, from, (o * K + k) * S + i))
            end
            vstore!(v, to, o * S + i)
        end
    end
    return to
end
# Four vectors of the result from `at` on: each of the `K` vectors `S` elements apart, the first of
# them at `first`, `first + step` and so on.
@inline function slabs!(op::F, to::Tile{Kept}, at::Int, from::Tile, first::Int, ::Type{Vec{L, T}}, ::Val{step}, ::Val{S}, ::Val{K}) where {F, Kept, L, T, step, S, K}
    V, W = Vec{L, T}, Vec{L, Kept}
    a, b = W(vload(V, from, first)), W(vload(V, from, first + step))
    c, d = W(vload(V, from, first + 2step)), W(vload(V, from, first + 3step))
    for k in 1:(K - 1)
        a = combined(op, a, vload(V, from, first + k * S))
        b = combined(op, b, vload(V, from, first + step + k * S))
        c = combined(op, c, vload(V, from, first + 2step + k * S))
        d = combined(op, d, vload(V, from, first + 3step + k * S))
    end
    vstore!(a, to, at)
    vstore!(b, to, at + L)
    vstore!(c, to, at + 2L)
    vstore!(d, to, at + 3L)
    return nothing
end

# Each two pieces of `S` elements that follow each other to one: every other
# piece of two registers is one vector, and the pieces between them another.
# The last register of an odd number is taken twice. Two vectors of the result
# in each iteration where they come in twos.
@inline function reduce_pairs(op::F, from::Tile{T}, ::Val{S}, ::Val{K}, ::Val{O}, ::Val{R}) where {F, T, S, K, O, R}
    V = Vec{R, T}
    modes = shuffle_halves(Val(8 * sizeof(T) * S), Val(R ÷ S), Val(false))
    registers = cld(S * K * O, R)
    to = registers_tile(T, S * K * O ÷ 2)
    if registers % 4 == 0
        for k in 0:2:(registers ÷ 2 - 1)
            a, b = vload(V, from, 2k * R + 1), vload(V, from, (2k + 1) * R + 1)
            c, d = vload(V, from, (2k + 2) * R + 1), vload(V, from, (2k + 3) * R + 1)
            vstore!(paired(op, a, b, modes), to, k * R + 1)
            vstore!(paired(op, c, d, modes), to, (k + 1) * R + 1)
        end
    else
        for k in 0:(registers ÷ 2 - 1)
            vstore!(paired(op, vload(V, from, 2k * R + 1), vload(V, from, (2k + 1) * R + 1), modes), to, k * R + 1)
        end
        if isodd(registers)
            a = vload(V, from, (registers - 1) * R + 1)
            vstore!(paired(op, a, a, modes), to, (registers ÷ 2) * R + 1)
        end
    end
    return to
end
@inline paired(op::F, a::Vec, b::Vec, (low, high)) where {F} = combined(op, vshuffled(a, b, low), vshuffled(a, b, high))

# `K` pieces of `S` elements to one, `O` times, where `gather!` can store the results.
@inline function reduce_gathered(op::F, from::Tile{T}, ::Val{S}, ::Val{K}, ::Val{O}, ::Val) where {F, T, S, K, O}
    Kept = kept_type(F, T)
    to = registers_tile(Kept, S * O)
    gather!(to, CombinedPieces{Kept, S, K, F, typeof(from)}(op, from), Val(S), Val(O))
    return to
end
struct CombinedPieces{Kept, S, K, F, V <: Tile}
    op::F
    from::V
end
@generated function (c::CombinedPieces{Kept, S, K, F, V})(n::Int, ::Val{p}, ::Val{k}, ::Val{m}) where {Kept, S, K, F, V, p, k, m}
    R = register_lanes(Kept)
    lanes(at) = :($(Vec{R, Kept})(vload($(Vec{R, eltype(V)}), c.from, n * $(K * S) + $(at + 1))))
    code = Expr(:block, Expr(:meta, :inline))
    for i in 0:(K - 1)
        first = (p * K + i) * S + k
        low, high = first & -R, (first + m - 1) & -R
        piece = first == low ? lanes(low) : :(vwindow($(lanes(low)), $(lanes(high)), $(first - low)))
        push!(code.args, i == 0 ? :(v = $piece) : :(v = combined(c.op, v, $piece)))
    end
    push!(code.args, :(return v))
    return code
end

# The pieces one after the other, each from a multiple of `L` elements on, an
# element at a time, and then as `reduce_slabs`.
@inline function reduce_elements(op::F, from::Tile{T}, ::Val{S}, ::Val{K}, ::Val{O}, ::Val{L}) where {F, T, S, K, O, L}
    P = L * cld(S * O, L)
    apart = registers_tile(T, P * K)
    for o in 0:(O - 1), k in 0:(K - 1), i in 1:S
        apart[k * P + o * S + i] = from[(o * K + k) * S + i]
    end
    return reduce_slabs(op, apart, Val(P), Val(K), Val(1), Val(L))
end

@inline combined(op::F, a::Vec, b::Vec) where {F} = op(a, b)
# The multiplier adds in every cycle, the unit's adder in every other.
@inline combined(::typeof(+), sum::Vec{N, Float32}, x::Vec{N, BFloat16}) where {N} = muladd(Vec{N, Float32}(x), Vec{N, Float32}(one(x)), sum)

# The vector unit compares lanes of 8 bits as signed only. Unsigned ones are in the same order with their top bits
# flipped, which is undone in the result.
@inline function combined(op::Union{typeof(max), typeof(min)}, a::Vec{N, UInt8}, b::Vec{N, UInt8}) where {N}
    top = vbroadcast(Vec{N, UInt8}, 0x80)
    flipped = op(vreinterpret(Vec{N, Int8}, xor(a, top)), vreinterpret(Vec{N, Int8}, xor(b, top)))
    return xor(vreinterpret(Vec{N, UInt8}, flipped), top)
end
