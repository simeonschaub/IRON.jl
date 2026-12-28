# Windows: parts of a tile that may overlap and may start at any row, as the
# rows that a stencil reads above and below its own. `nt.extract(tile, index,
# shape; step)` gives one.
#
# A window is not a tile of its own. It is the memory of its tile from the
# start of the vector that its first element is in up to the end of its last
# column, as one flat view, with what it takes to find its elements there.
# A broadcast reads it a vector at a time: where the window starts between two
# vectors of its tile, both are loaded and their lanes shifted (`vwindow`).
# The view is what the planner of a core sees, so a tile that a window is
# read from is kept as long as the window is used, and a launch checks that
# a window at a computed column lies within its tile.

"""
    Window{T, S, MP, V}

A part of a tile of `T` that [`nt.extract`](@ref) with a `step` gives: of the
shape `S`, a `Tuple` type as that of a `Tile`, in a tile of `MP` rows. `columns`
is the view (a tile of `V`) of the columns of that tile that the window is in,
and `row` the rows of the tile before the window.

A broadcast reads it where it is. Anything else that takes a tile, as `nt.insert`,
`nt.store`, `reshape` or a product, copies it to a tile of the shape `S` first.
"""
struct Window{T, S <: Tuple, MP, V <: Tile}
    columns::V
    row::Int
end

Base.eltype(::Type{<:Window{T}}) where {T} = T
Base.size(::Type{<:Window{T, S}}) where {T, S} = (S.parameters...,)
Base.size(w::Window) = size(typeof(w))
Base.size(w::Window, d::Integer) = d <= ndims(w) ? size(w)[d] : 1
Base.ndims(::Type{<:Window{T, S}}) where {T, S} = length(S.parameters)
Base.ndims(w::Window) = ndims(typeof(w))
Base.length(w::Window) = prod(size(w))

# The lanes of `T` that fill a vector register.
register_lanes(::Type{T}) where {T} = 512 ÷ (8 * sizeof(T))

# The window of `shape` of the tile `t` whose first element is `step .* (index
# .- 1)` elements from the first of `t`.
@inline function window(t::Tile{T}, index::NTuple{N, Int}, shape::NTuple{N, Int}, step::NTuple{N, Int}) where {T, N}
    dims = size(t)
    (length(dims) == N && N <= 2) || throw(
        KernelError("a part of a tile at a `step` is of a vector or a matrix, with an index, a size and a step for each dimension")
    )
    all(map((n, s) -> 1 <= s <= n, dims, shape)) ||
        throw(KernelError("`nt.extract` of a tile of $dims takes a part of no more than that, not $shape"))
    all(>(0), step) || throw(KernelError("the `step` of a part of a tile is positive, not $step"))
    MP, columns = dims[1], N == 1 ? 1 : shape[2]
    first_column = N == 1 ? 0 : (index[2] - 1) * step[2]
    view = tile_view(Tile{T, Tuple{columns * MP}}, t, first_column * MP)
    row = window_row((index[1] - 1) * step[1], Val(shape[1]), Val(MP))
    return Window{T, Tuple{shape...}, MP, typeof(view)}(view, row)
end

# window_row(row, Val(M), Val(MP)) -> row
#
# `row`, from which on `M` rows are within a tile of `MP`: a constant is checked when the
# kernel is compiled, and one that depends on the grid or on the counter of a loop by a launch.
@intrinsic window_row(row::Int, rows::Val, of::Val)::Int

Base.Broadcast.BroadcastStyle(::Type{<:Window}) = TileStyle()
Base.Broadcast.broadcastable(w::Window) = w
@inline tile_eltype(::Window{T}) where {T} = T
@inline lanes_of(::Window{T}, ::Val{L}) where {T, L} = Vec{L, T}
matrix_shape(::Type{<:Window{T, Tuple{M}}}) where {T, M} = (M, 1)
matrix_shape(::Type{<:Window{T, Tuple{M, N}}}) where {T, M, N} = (M, N)

# The vector of `L` lanes that a window has for the rows from `i` on of column
# `j` of a broadcast to `M` rows: from the two vectors of the tile that cover them, which are
# one and the same where the window starts with a vector.
@inline function lanes_at(w::Window{T, S, MP}, ::Val{M}, ::Val{L}, i::Int, j::Int) where {T, S, MP, M, L}
    R = register_lanes(T)
    A = min(L, R)                                       # what is loaded at a time
    column = (size(w, 2) == 1 ? 0 : (j - 1) * MP) + i
    low, high = w.row & -A, (w.row + A - 1) & -A        # the starts of the vectors before and after the first row
    # Through a pointer: the compiler cannot tell that a computed subscript is aligned, and would load lane by lane.
    lanes(at) = vload(Vec{A, T}, cursor(w.columns, column + at - 1))
    if L == 2R
        return vjoined(vwindow(lanes(low), lanes(high), w.row - low), vwindow(lanes(low + R), lanes(high + R), w.row - low))
    elseif 2L == R
        # Half a register at a time: a register is shifted by itself.
        both = vjoined(lanes(low), lanes(high))
        return vhalf(vwindow(both, both, w.row - low), Val(1))
    end
    return vwindow(lanes(low), lanes(high), w.row - low)
end

# The windows among the arguments of a broadcast to `M` rows that is computed
# `L` rows at a time can be read so.
@generated function check_windows(::Val{M}, ::Val{L}, args::Vararg{Any, A}) where {M, L, A}
    for W in args
        W <: Window || continue
        T, S, MP = W.parameters[1:3]
        rows = S.parameters[1]
        message = if rows != M
            "a part of a tile at a `step` has the rows of the result of its broadcast, $M, not $rows"
        elseif MP % L != 0
            "a part at a `step` of a tile of $MP rows is read $L rows at a time: the rows of the tile are a multiple of that"
        else
            continue
        end
        return :(kernel_problem($message))
    end
    return nothing
end

# What reads a window and is no broadcast takes the tile that the window is a copy of.
@inline copied(w::Window) = identity.(w)
@inline copied(t) = t
@inline store(a::TileArray, index, w::Window; options...) = store(a, index, copied(w); options...)
@inline store(a::TiledView, index, w::Window; options...) = store(a, index, copied(w); options...)
@inline insert(t::Tile, index::Tuple, w::Window) = insert(t, index, copied(w))
@inline extract(w::Window, index::Tuple, shape::Tuple; step = nothing) = extract(copied(w), index, shape; step)
const TileOrWindow = Union{Tile, Window}
@inline Base.muladd(a::Window, b::TileOrWindow, c::TileOrWindow) = muladd(copied(a), copied(b), copied(c))
@inline Base.muladd(a::Tile, b::Window, c::TileOrWindow) = muladd(a, copied(b), copied(c))
@inline Base.muladd(a::Tile, b::Tile, c::Window) = muladd(a, b, copied(c))
@inline Base.:*(a::Window, b::TileOrWindow) = copied(a) * copied(b)
@inline Base.:*(a::Tile, b::Window) = a * copied(b)
@inline Base.:*(w::Window, s::Number) = w .* s
@inline Base.:*(s::Number, w::Window) = s .* w
@inline Base.:/(w::Window, s::Number) = w ./ s
@inline Base.:-(w::Window) = -copied(w)
for op in (:+, :-)
    @eval @inline Base.$op(a::Window, b::TileOrWindow) = $op(copied(a), copied(b))
    @eval @inline Base.$op(a::Tile, b::Window) = $op(a, copied(b))
end
@inline Base.getindex(w::Window, I::Int...) = copied(w)[I...]
@inline Base.copy(w::Window) = copied(w)
@inline Base.reshape(w::Window, dims::Int...) = reshape(copied(w), dims...)
@inline Base.reshape(w::Window, dims::Tuple{Vararg{Int}}) = reshape(copied(w), dims...)
for f in (:transpose, :adjoint, :permutedims)
    @eval @inline Base.$f(w::Window) = $f(copied(w))
end
for f in (:sum, :maximum, :minimum, :argmin, :argmax, :findmin, :findmax)
    @eval @inline Base.$f(w::Window; options...) = $f(copied(w); options...)
end
@inline Base.map(f::F, w::Window, rest::TileOrWindow...) where {F} = f.(w, rest...)
@inline Base.permutedims(w::Window, perm) = permutedims(copied(w), perm)
