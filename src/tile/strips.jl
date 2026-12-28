# Tiles in strips of 8 rows, for products of `Int8` whose factors a memory tile
# puts in that order on their way to a core. The file is part of the module
# `NPUTile`.
#
# The blocks of 8x8 that the vector unit multiplies lie one after another along
# a strip, the first 8 rows of the tile, and then along the next. A DMA reads or
# writes a matrix in this order with three counters, so a core multiplies the
# factors where they arrive, adds the products up in an object of its results,
# and its DMA sends that as columns. Which tiles are in strips is a choice of
# the compiler (see `strip_uses`): the code of a kernel does not show it.

# How many steps along K, products of 8 columns by 8 rows, are written out before and after
# the loop of a product of strips: of 0 to 5 each, 3 and 3 took the fewest cycles.
const STRIP_EDGE = 3

# The most steps along K of a product of strips, for sums that start at zero, that are all written out.
const STRIP_STEPS = 8

# The elements of a block.
const BLOCK = 64

"""
    mac_strips!(c, a, b) -> c
    mac_strips!(c, a, b, Val(true)) -> c

`c += a * b`, or `c += transpose(a) * b` with `Val(true)`, for `a` and `b` of `Int8` and `c`
of `Int32`, all in strips.

    mac_strips!(c, a, b, Val(turned), Val(shift), Val(fresh)) -> c

The same for `c` of `Int8` or `Int16` that holds sums divided by `2^shift`, which are exact within
a call and rounded and limited to the type of `c` at its end (see `nt.muladd_rounded`).
With `fresh`, the sums start at zero, whatever `c` holds.

The sums of four blocks are computed at once, as many as the vector unit has
registers for: of two rows and two columns of blocks, whose products take two
blocks of each factor, where one row or column of four would take five. So `c`
has an even number of rows of blocks.

The loop along the columns of `a` is a step an iteration, 4 products in 4 cycles of a core
(see [`Cursor`](@ref)). Its first and last `STRIP_EDGE` steps are written out: the core
loads and stores the sums meanwhile, which a loop does not overlap with what is around it.
A product of up to `STRIP_STEPS` steps whose sums start at zero has no such loop: all steps
are written out, and the core overlaps those for some sums with those for the next. A product
of tiles of 64 x 64 takes 650 cycles so, and 1120 where zeros are written, read and added to.
"""
@inline mac_strips!(c::Tile, a::Tile, b::Tile) = mac_strips!(c, a, b, Val(false))
@inline mac_strips!(c::Tile, a::Tile, b::Tile, turned::Val, shift::Val = Val(nothing)) = mac_strips!(c, a, b, turned, shift, Val(false))
@generated function mac_strips!(c::Tile{S, Tuple{M, N}}, a::Tile{Int8, Tuple{P, Q}}, b::Tile{Int8, Tuple{K, N}}, ::Val{Turned}, ::Val{Shift}, ::Val{Fresh}) where {S, M, N, K, P, Q, Turned, Shift, Fresh}
    (Turned ? (Q, P) : (P, Q)) == (M, K) || error("IRON: a product of $M x $N in strips has no factor of $P x $Q, and one of $K x $N")
    MB, NB, KB = M ÷ 8, N ÷ 8, K ÷ 8
    (iseven(MB) && (M, N, K) == 8 .* (MB, NB, KB)) ||
        error("IRON: a product in strips has rows in multiples of 16, and columns in multiples of 8; got $M x $K by $K x $N")
    # The elements from a block of `a` to the next one along K, and to that in the next rows.
    along, down = Turned ? (8 * M, BLOCK) : (BLOCK, 8 * K)
    turned(block) = Turned ? :(vtranspose($block)) : block
    row(u) = Symbol(:as_, u)
    # The sums of `U` rows of blocks in `G` columns of them, at the cursor `cs`, with the
    # blocks of `a` from a cursor for each row on and those of `b` from `bs` on.
    function blocks(U, G)
        sums = [(u, g) for u in 0:(U - 1) for g in 0:(G - 1)]
        acc(u, g) = Symbol(:acc_, u, :_, g)
        place(u, g) = :(stepped(cs, $(BLOCK * (NB * u + g))))
        # The factors of the step `k` after the cursors, and its products for a sum. Two loads
        # a cycle are of one block of each.
        left(u, k) = :($(Symbol(:a_, u, :_, k)) = $(turned(:(vload(Mat{8, 8, Int8}, stepped($(row(u)), $(along * k)))))))
        right(g, k) = :($(Symbol(:b_, g, :_, k)) = vload(Mat{8, 8, Int8}, stepped(bs, $(BLOCK * (NB * k + g)))))
        factors(k) = Any[left(0, k); (right(g, k) for g in 0:(G - 1))...; (left(u, k) for u in 1:(U - 1))...]
        product(u, g, k, added...) = :($(acc(u, g)) = vmatmul($(Symbol(:a_, u, :_, k)), $(Symbol(:b_, g, :_, k)), $(added...)))
        products(sum, steps) = Any[product(sum..., k, acc(sum...)) for k in steps]
        # Sums of fewer bits are widened and scaled up, and rounded again.
        held(sum) = :(vload(Mat{8, 8, $S}, $(place(sum...))))
        load(sum) = :($(acc(sum...)) = $(Shift === nothing ? held(sum) : :(vups(Mat{8, 8, Int32}, $(held(sum)), Val($Shift)))))
        store(sum) = :(vstore!($(Shift === nothing ? acc(sum...) : :(vsrs(Mat{8, 8, $S}, $(acc(sum...)), $(Int32(Shift))))), $(place(sum...))))
        # The first product of sums that start at zero is added to nothing.
        starts(sum) = Fresh ? Any[product(sum..., 0); products(sum, first_steps[2:end])] : Any[load(sum); products(sum, first_steps)]
        advance(n) = quote
            $((:($(row(u)) = stepped($(row(u)), $(along * n))) for u in 0:(U - 1))...)
            bs = stepped(bs, $(BLOCK * NB * n))
        end
        if Fresh && KB <= STRIP_STEPS
            step(k) = Any[factors(k); [product(sum..., k, (k == 0 ? () : (acc(sum...),))...) for sum in sums]]
            return quote
                $((e for k in 0:(KB - 1) for e in step(k))...)
                $((store(sum) for sum in sums)...)
            end
        end
        # A short product has no loop.
        loop = KB > 2 * STRIP_EDGE
        first_steps = 0:((loop ? STRIP_EDGE : cld(KB, 2)) - 1)
        last_steps = loop ? first_steps : (length(first_steps):(KB - 1))
        body = nothing
        if loop
            body = quote
                $(advance(STRIP_EDGE))
                for _ in 1:$(KB - 2 * STRIP_EDGE)
                    $(factors(0)...)
                    $((product(sum..., 0, acc(sum...)) for sum in sums)...)
                    $(advance(1))
                end
            end
        end
        return quote
            $((f for k in first_steps for f in factors(k))...)
            $((e for sum in sums for e in starts(sum))...)
            $body
            $((f for k in last_steps for f in factors(k))...)
            $((e for sum in sums for e in Any[products(sum, last_steps); store(sum)])...)
        end
    end
    # All rows of blocks, in the columns of blocks `from` to `to`, from 0.
    function columns(U, G, from, to)
        from > to && return nothing
        return quote
            for i in 0:$U:$(MB - 1)
                cs = cursor(c, $(BLOCK * NB) * i + $(BLOCK * from))
                for g in $from:$G:$to
                    $((:($(row(u)) = cursor(a, $down * i + $(down * u))) for u in 0:(U - 1))...)
                    bs = cursor(b, $BLOCK * g)
                    $(blocks(U, G))
                    cs = stepped(cs, $(BLOCK * G))
                end
            end
        end
    end
    # A last column of blocks, or the only one, is computed on its own. In a loop over columns the core
    # starts on the next sums before it has stored the last ones, and has registers for five sums: where
    # both take few cycles, in a short product, two at a time leave room for that.
    pairs = Fresh && KB <= STRIP_STEPS && NB > 2 ? 0 : NB ÷ 2
    single = pairs == 0 && NB > 1 || MB % 4 != 0 ? 2 : 4
    return quote
        Base.@_inline_meta
        $(columns(2, 2, 0, 2 * pairs - 1))
        $(columns(single, 1, 2 * pairs, NB - 1))
        return c
    end
end

# The element of a tile of `N` columns in strips before its row `i` of column
# `j`, the first row of a strip.
@inline strip_place(N::Int, i::Int, j::Int) = N * (i - 1) + 8 * (j - 1)

# Rows `i` to `i + L - 1` of column `j` of a tile in strips, 8 in each of them,
# for an `i` that a strip starts at and `L` that is 16, 32 or 64.
@inline function strip_load(::Type{Vec{L, T}}, x::Tile{T, Tuple{M, N}}, i::Int, j::Int) where {L, T, M, N}
    return strip_pieces(Vec{L, T}, tile_view(Tile{T, Tuple{M * N}}, x, 0), strip_place(N, i, j), N)
end
@inline strip_pieces(::Type{Vec{8, T}}, flat::Tile{T}, at::Int, N::Int) where {T} = vload(Vec{8, T}, flat, at + 1)
@inline function strip_pieces(::Type{Vec{L, T}}, flat::Tile{T}, at::Int, N::Int) where {L, T}
    H = L ÷ 2
    return vjoined(strip_pieces(Vec{H, T}, flat, at, N), strip_pieces(Vec{H, T}, flat, at + H * N, N))
end
@inline function strip_store!(v::Vec{L, T}, x::Tile{T, Tuple{M, N}}, i::Int, j::Int) where {L, T, M, N}
    return store_pieces!(v, tile_view(Tile{T, Tuple{M * N}}, x, 0), strip_place(N, i, j), N)
end
@inline store_pieces!(v::Vec{8, T}, flat::Tile{T}, at::Int, N::Int) where {T} = (vstore!(v, flat, at + 1); nothing)
@inline function store_pieces!(v::Vec{L, T}, flat::Tile{T}, at::Int, N::Int) where {L, T}
    store_pieces!(vhalf(v, Val(1)), flat, at, N)
    store_pieces!(vhalf(v, Val(2)), flat, at + (L ÷ 2) * N, N)
    return nothing
end

"""
    clear_rows!(x, n)

Make the first `n` rows of `x`, a matrix of `Int8`, zeros. It is an operation
of its own because its code depends on how `x` is in memory.
"""
@intrinsic clear_rows!(x::Tile{Int8}, n::Int)::Nothing

"""
    round_elements!(out, x, shift)

`out .= shift_round_saturate.(Int8, x, shift)` for whole tiles, of whose elements `x` has as many as
`out`, in vectors of 64. It is an operation of its own because it takes the elements in any order that
is the same for both tiles, so that sums in strips become a result in strips.
"""
@intrinsic round_elements!(out::Tile{Int8}, x::Tile, shift::Int32)::Nothing
const ROUNDED_LANES = 64

const RoundedTile = Base.Broadcast.Broadcasted{TileStyle, <:Any, RoundTo{Int8}, <:Tuple{Tile{<:Union{Int16, Int32}}, Integer}}
@inline function Base.copyto!(dest::Tile{Int8}, bc::RoundedTile)
    x, shift = bc.args
    (ndims(x) == 2 && size(x) == size(dest) && length(x) % ROUNDED_LANES == 0) || return copy_lanes!(dest, bc)
    round_elements!(dest, x, constant_shift(shift))
    return dest
end

@inline function round_lanes!(out::Tile{Int8, Tuple{M, N}}, x::Tile{T, Tuple{M, N}}, shift::Int32) where {T, M, N}
    to, from = tile_view(Tile{Int8, Tuple{M * N}}, out, 0), tile_view(Tile{T, Tuple{M * N}}, x, 0)
    for e in 1:ROUNDED_LANES:(M * N)
        vstore!(vsrs(Mat{8, 8, Int8}, wide_sums(vload(Mat{8, 8, T}, from, e)), shift), to, e)
    end
    return nothing
end
@inline wide_sums(m::Mat{8, 8, Int32}) = m
@inline wide_sums(m::Mat{8, 8, Int16}) = vups(Mat{8, 8, Int32}, m, Val(0))

# The same from `x` in strips to `out` in columns.
@inline function round_strips!(out::Tile{Int8, Tuple{M, N}}, x::Tile{T, Tuple{M, N}}, shift::Int32) where {T, M, N}
    for j in 1:N, i in 1:16:M
        vstore!(vsrs(Vec{16, Int8}, Vec{16, Int32}(strip_load(Vec{16, T}, x, i, j)), shift), out, i, j)
    end
    return nothing
end

# The lanes of the vectors of zeros that `clear_rows!` stores: those of 256 bits
# of `Int8`, which start at any multiple of as many elements.
const ZERO_LANES = 32

# `clear_rows!` of a tile in columns: as many whole vectors of each column as
# there are, then the rest. The vectors are counted: the compiler of a core sees that a
# multiple of `ZERO_LANES` is aligned, and not that the counter of a range with a step is,
# and stores to an address that may not be aligned one element at a time.
@inline function clear_column_rows!(x::Tile{Int8, Tuple{M, N}}, n::Int) where {M, N}
    lanes = M % ZERO_LANES == 0 ? n ÷ ZERO_LANES * ZERO_LANES : 0
    for c in 1:N
        for v in 1:(lanes ÷ ZERO_LANES)
            vstore!(zero(Vec{ZERO_LANES, Int8}), x, ZERO_LANES * (v - 1) + 1, c)
        end
        for k in (lanes + 1):n
            x[k, c] = zero(Int8)
        end
    end
    return nothing
end

# `clear_rows!` of a tile in strips: whole strips lie together and are zeros in
# vectors, and the rows of the last one are made zeros one by one.
@inline function clear_strip_rows!(x::Tile{Int8, Tuple{M, N}}, n::Int) where {M, N}
    flat = tile_view(Tile{Int8, Tuple{M * N}}, x, 0)
    whole = 8 * N * (n ÷ 8)
    for v in 1:(whole ÷ ZERO_LANES)
        vstore!(zero(Vec{ZERO_LANES, Int8}), flat, ZERO_LANES * (v - 1) + 1)
    end
    for k in 1:(n % 8), c in 0:(N - 1)
        flat[whole + 8 * c + k] = zero(Int8)
    end
    return nothing
end

"""
    strip_word(rows, columns, w) -> Int

Where word `w` of 32 bits of a tile of `Int8` in columns is once it is in
strips.
"""
@inline function strip_word(rows::Int, columns::Int, w::Int)
    c, r = (w - 1) ÷ (rows ÷ 4), (w - 1) % (rows ÷ 4)
    return 2 * columns * (r ÷ 2) + 2 * c + r % 2 + 1
end

# The word that `strip_word` moves to `w`.
@inline function column_word(rows::Int, columns::Int, w::Int)
    u, rest = (w - 1) ÷ (2 * columns), (w - 1) % (2 * columns)
    return (rest ÷ 2) * (rows ÷ 4) + 2 * u + rest % 2 + 1
end
