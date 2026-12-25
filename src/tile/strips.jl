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

# How many steps along K, products of 8 columns by 8 rows, are written out in
# the loop of a product of strips. A loop of fewer waits longer for the first
# products and the last sums.
const STRIP_STEPS = 8

"""
    mac_strips!(c, a, b) -> c

`c += a * b` for `a` and `b` of `Int8` and `c` of `Int32`, all in strips.

The sums of four blocks are computed at once, as many as the vector unit has
registers for: of two rows and two columns of blocks, whose products take two
blocks of each factor, where one row or column of four would take five. So `c`
has an even number of rows of blocks. The
tiles are used as arrays of three dimensions, a strip each, so that a core
steps from block to block rather than compute where each one is.
"""
@generated function mac_strips!(c::Tile{Int32, Tuple{M, N}}, a::Tile{Int8, Tuple{M, K}}, b::Tile{Int8, Tuple{K, N}}) where {M, N, K}
    MB, NB, KB = M ÷ 8, N ÷ 8, K ÷ 8
    (iseven(MB) && (M, N, K) == 8 .* (MB, NB, KB)) ||
        error("IRON: a product in strips has rows in multiples of 16, and columns in multiples of 8; got $M x $K by $K x $N")
    # The sums of `U` rows of blocks after the first `i` in `G` columns of them
    # after the first `g`.
    function blocks(U, G)
        us, gs = 1:U, 1:G
        acc(u, v) = Symbol(:acc_, u, :_, v)
        column(v) = :(8 * (g + $(v - 1)) + 1)
        step(k) = quote
            $((:($(Symbol(:a, u)) = vload(Mat{8, 8, Int8}, as, 1, 8 * $k + 1, i + $u)) for u in us)...)
            $((:($(Symbol(:b, v)) = vload(Mat{8, 8, Int8}, bs, 1, $(column(v)), $k + 1)) for v in gs)...)
            $((:($(acc(u, v)) = vmatmul($(Symbol(:a, u)), $(Symbol(:b, v)), $(acc(u, v)))) for u in us for v in gs)...)
        end
        loops, rest = divrem(KB, STRIP_STEPS)
        steps = Any[step(k) for k in (KB - rest):(KB - 1)]
        if loops == 1
            prepend!(steps, [step(k) for k in 0:(STRIP_STEPS - 1)])
        elseif loops > 1
            loop = :(
                for q in 0:$(loops - 1)
                    $((step(:($STRIP_STEPS * q + $k)) for k in 0:(STRIP_STEPS - 1))...)
                end
            )
            pushfirst!(steps, loop)
        end
        return quote
            $((:($(acc(u, v)) = vload(Mat{8, 8, Int32}, cs, 1, $(column(v)), i + $u)) for u in us for v in gs)...)
            $(steps...)
            $((:(vstore!($(acc(u, v)), cs, 1, $(column(v)), i + $u)) for u in us for v in gs)...)
        end
    end
    # All rows of blocks, in the columns of blocks `from` to `to`, from 0.
    function columns(U, G, from, to)
        from > to && return nothing
        return quote
            for i in 0:$U:$(MB - 1), g in $from:$G:$to
                $(blocks(U, G))
            end
        end
    end
    # A last column of blocks, or the only one, is computed on its own.
    pairs = NB ÷ 2
    return quote
        Base.@_inline_meta
        cs = tile_view(Tile{Int32, Tuple{8, N, $MB}}, c, 0)
        as = tile_view(Tile{Int8, Tuple{8, K, $MB}}, a, 0)
        bs = tile_view(Tile{Int8, Tuple{8, N, $KB}}, b, 0)
        $(columns(2, 2, 0, 2 * pairs - 1))
        $(columns(MB % 4 == 0 ? 4 : 2, 1, 2 * pairs, NB - 1))
        return c
    end
end

# The element of a tile of `N` columns in strips before its row `i` of column
# `j`, the first row of a strip.
@inline strip_place(N::Int, i::Int, j::Int) = N * (i - 1) + 8 * (j - 1)

# Rows `i` to `i + 15` of column `j` of a tile in strips, which are in two of
# them, for an `i` that a strip starts at.
@inline function strip_load(::Type{Vec{16, T}}, x::Tile{T, Tuple{M, N}}, i::Int, j::Int) where {T, M, N}
    flat, at = tile_view(Tile{T, Tuple{M * N}}, x, 0), strip_place(N, i, j)
    return vjoined(vload(Vec{8, T}, flat, at + 1), vload(Vec{8, T}, flat, at + 8 * N + 1))
end
@inline function strip_store!(v::Vec{16, T}, x::Tile{T, Tuple{M, N}}, i::Int, j::Int) where {T, M, N}
    flat, at = tile_view(Tile{T, Tuple{M * N}}, x, 0), strip_place(N, i, j)
    vstore!(vhalf(v, Val(1)), flat, at + 1)
    vstore!(vhalf(v, Val(2)), flat, at + 8 * N + 1)
    return nothing
end

"""
    clear_rows!(x, n)

Make the first `n` rows of `x`, a matrix of `Int8`, zeros. It is an operation
of its own because its code depends on how `x` is in memory.
"""
@intrinsic clear_rows!(x::Tile{Int8}, n::Int)::Nothing

# The lanes of the vectors of zeros that `clear_rows!` stores: those of 256 bits
# of `Int8`, which start at any multiple of as many elements.
const ZERO_LANES = 32

# `clear_rows!` of a tile in columns: as many whole vectors of each column as
# there are, then the rest.
@inline function clear_column_rows!(x::Tile{Int8, Tuple{M, N}}, n::Int) where {M, N}
    lanes = M % ZERO_LANES == 0 ? n ÷ ZERO_LANES * ZERO_LANES : 0
    for c in 1:N
        for k in 1:ZERO_LANES:lanes
            vstore!(zero(Vec{ZERO_LANES, Int8}), x, k, c)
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
    for e in 1:ZERO_LANES:whole
        vstore!(zero(Vec{ZERO_LANES, Int8}), flat, e)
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
