# Where the smallest or the largest element of each row or column of a tile
# is: `argmin`, `argmax`, `findmin` and `findmax` with `dims`, as cuTile.jl has
# the first two.
#
# The elements are compared as integers, 16 rows at a time. `Float32`s are
# first made the `Int32`s that are ordered as they are (`float_order`): the
# vector unit compares integers and not `Float32`s, so a search over keys
# takes one comparison and two selections for each vector, where `min` and
# `<` of `Float32` vectors would make the keys of both operands every time.

using ..IRON: float_order, ordered_float

const SEARCH_PROBLEM = "`argmin`, `argmax`, `findmin` and `findmax` are of a tile that is a matrix of `Float32` or of \
    `Int32` whose rows are a multiple of $TILE_LANES, over its columns (`dims = 1`) or its rows (`dims = 2`); convert a tile \
    of another type first"

"""
    argmin(tile; dims) -> Tile{Int32}
    argmax(tile; dims) -> Tile{Int32}
    findmin(tile; dims) -> (values, indices)
    findmax(tile; dims) -> (values, indices)

Where the smallest or the largest element of each column (`dims = 1`) or of
each row (`dims = 2`) of `tile` is: a tile of one row or of one column with
the index along that dimension, from 1, as an `Int32`. Of equal elements the
first is found, as in cuTile.jl. `findmin` and `findmax` give the elements as
well, in a tile of the same shape.

`tile` is a matrix of `Float32` or of `Int32` whose rows are a multiple of 16.
The first `NaN` of a column or a row is found before any other element, as in Julia.

    best, index = findmin(distances; dims = 2)      # for each row, over the columns
    class = argmax(scores; dims = 1)                # for each column, over the rows
"""
@inline Base.argmin(t::Tile; dims = nothing) = last(search_tile(<, t, dims, Val(false)))
@inline Base.argmax(t::Tile; dims = nothing) = last(search_tile(>, t, dims, Val(false)))
@inline Base.findmin(t::Tile; dims = nothing) = search_tile(<, t, dims, Val(true))
@inline Base.findmax(t::Tile; dims = nothing) = search_tile(>, t, dims, Val(true))

@inline search_tile(better, t::Tile, dims, values::Val) = kernel_problem(SEARCH_PROBLEM)
@inline function search_tile(better::F, t::Tile{T, Tuple{M, N}}, dims::Int, values::Val) where {F, T <: Union{Float32, Int32}, M, N}
    M % TILE_LANES == 0 || kernel_problem(SEARCH_PROBLEM)
    dims == 1 && return search_columns(better, t, values)
    dims == 2 && return search_rows(better, t, values)
    return kernel_problem(SEARCH_PROBLEM)
end

# The integers that are compared for the elements `v`, and the elements of such integers.
# Those of `Float32`s are moved so far that a `NaN` of the sign that would be the worst wraps
# around to the best; the integers of all `NaN`s are then cut to one, next to that of `Inf` or `-Inf`.
nan_shift(better) = (better === (<) ? 0x007fffff : 0xff800000) % Int32
@inline function search_key(better::F, v::Vec{N, Float32}) where {F, N}
    I, inf, shift = Vec{N, Int32}, reinterpret(Int32, Inf32), nan_shift(better)
    key = float_order(v) + I(shift)
    return better === (<) ? max(key, I(shift - inf - Int32(1))) : min(key, I(shift + inf + Int32(1)))
end
@inline search_key(better, v::Vec{N, Int32}) where {N} = v
@inline key_elements(better, ::Type{Float32}, k::Vec{N, Int32}) where {N} = ordered_float(k - Vec{N, Int32}(nan_shift(better)))
@inline key_elements(better, ::Type{Int32}, k::Vec{N, Int32}) where {N} = k

# For each row, over the columns: every lane keeps the best key so far and the
# column it was in.
@inline function search_rows(better::F, t::Tile{T, Tuple{M, N}}, ::Val{Values}) where {F, T, M, N, Values}
    I = Vec{TILE_LANES, Int32}
    indices = Tile{Int32}(undef, M, 1)
    values = Values ? Tile{T}(undef, M, 1) : nothing
    for i in 1:TILE_LANES:M
        best = search_key(better, vload(Vec{TILE_LANES, T}, t, i, 1))
        at = I(Int32(1))
        for j in 2:N
            key = search_key(better, vload(Vec{TILE_LANES, T}, t, i, j))
            found = better(key, best)
            at = ifelse(found, I(j % Int32), at)
            best = ifelse(found, key, best)
        end
        vstore!(at, indices, i, 1)
        Values && vstore!(key_elements(better, T, best), values, i, 1)
    end
    return values, indices
end

# For each column, over the rows: every lane keeps the best key of its rows and
# the row it was in. The best of the lanes is then in every lane (`reduce_lanes`),
# and the first row that has it is the smallest row among the lanes that do.
@inline function search_columns(better::F, t::Tile{T, Tuple{M, N}}, ::Val{Values}) where {F, T, M, N, Values}
    I = Vec{TILE_LANES, Int32}
    indices = Tile{Int32}(undef, 1, N)
    values = Values ? Tile{T}(undef, 1, N) : nothing
    lanes = Tile{Int32}(undef, TILE_LANES)
    kept = Values ? Tile{T}(undef, TILE_LANES) : nothing
    for l in 1:TILE_LANES
        lanes[l] = l % Int32
    end
    rows = vload(I, lanes, 1)
    for j in 1:N
        best = search_key(better, vload(Vec{TILE_LANES, T}, t, 1, j))
        at = row = rows
        for i in (TILE_LANES + 1):TILE_LANES:M
            key = search_key(better, vload(Vec{TILE_LANES, T}, t, i, j))
            found = better(key, best)
            row += I(TILE_LANES % Int32)
            at = ifelse(found, row, at)
            best = ifelse(found, key, best)
        end
        # The complement of an integer is ordered the other way, and has no overflow.
        all_best = better === (<) ? ~reduce_lanes(max, ~best) : reduce_lanes(max, best)
        first_row = ~reduce_lanes(max, ~ifelse(best == all_best, at, I(typemax(Int32))))
        vstore!(first_row, lanes, 1)
        indices[1, j] = lanes[1]
        if Values
            vstore!(key_elements(better, T, all_best), kept, 1)
            values[1, j] = kept[1]
        end
    end
    return values, indices
end
