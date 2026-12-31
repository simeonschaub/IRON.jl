# Tiles whose rows are no whole vectors, and transposes. A kernel computes such a tile with zeros behind
# its rows and cuts these from the result. They are tile operations as in any kernel, with names.

# `x` with zeros behind its rows up to `M`, or to whole vectors, and the first `M` rows of `x`.
@inline with_rows(x::Tile{T, Tuple{R, C}}, M) where {T, R, C} = M == R ? x : nt.insert(zeros(T, M, C), (1, 1), x)
@inline whole_vectors(x::Tile{T, Tuple{R, C}}) where {T, R, C} = with_rows(x, 16 * cld(R, 16))
@inline first_rows(x::Tile{T, Tuple{R, C}}, M) where {T, R, C} = M == R ? x : copy(nt.extract(x, (1, 1), (M, C); step = (1, 1)))

# The transpose of `x`, whose rows and columns are multiples of 16, in parts of 16 x 16, which
# registers transpose.
@inline function transposed(x::Tile{T, Tuple{M, N}}) where {T, M, N}
    y = zeros(T, N, M)
    for q in 1:(N ÷ 16), p in 1:(M ÷ 16)
        y = nt.insert(y, (q, p), permutedims(nt.extract(x, (p, q), (16, 16); step = (16, 16))))
    end
    return y
end

# The `G` images that are the columns of `x` as the rows of a tile, and the other way round.
@inline images_first(x::Tile{T, Tuple{M, G}}) where {T, M, G} = nt.extract(transposed(whole_vectors(x)), (1, 1), (G, M))
@inline function images_last(x::Tile{T, Tuple{G, M}}) where {T, G, M}
    M % 16 == 0 && return transposed(x)
    return first_rows(transposed(nt.insert(zeros(T, G, 16 * cld(M, 16)), (1, 1), x)), M)
end
