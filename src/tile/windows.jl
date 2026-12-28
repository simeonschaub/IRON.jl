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
    Window{T, S, MP, SHIFT, V}

A part of a tile of `T` that [`nt.extract`](@ref) with a `step` gives: of the
shape `S`, a `Tuple` type as that of a `Tile`, in a tile of `MP` rows. `span`
is the view (a tile of `V`) of that tile from `SHIFT` rows before the first
element of the window on, where a vector of the tile starts.

A broadcast reads it where it is. Anything else that takes a tile, as `nt.insert`,
`nt.store`, `reshape` or a product, copies it to a tile of the shape `S` first.
"""
struct Window{T, S <: Tuple, MP, SHIFT, V <: Tile}
    span::V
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
    MP, M = dims[1], shape[1]
    row = (index[1] - 1) * step[1]
    window_rows(Val(index[1]), Val(step[1]), Val(M), Val(MP))
    # From the vector of a full register that the first row is in.
    shift = row % register_lanes(T)
    columns = N == 1 ? 1 : shape[2]
    first_column = N == 1 ? 0 : (index[2] - 1) * step[2]
    span = (columns - 1) * MP + (MP - (row - shift))
    view = tile_view(Tile{T, Tuple{span}}, t, first_column * MP + (row - shift))
    return Window{T, Tuple{shape...}, MP, shift, typeof(view)}(view)
end
# The rows of a window are known when the kernel is compiled, and are within
# the tile.
@generated function window_rows(::Val{I}, ::Val{STEP}, ::Val{M}, ::Val{MP}) where {I, STEP, M, MP}
    (I isa Int && STEP isa Int) || return :(kernel_problem("the index along the rows of a part of a tile at a `step` is a constant"))
    row = (I - 1) * STEP
    (0 <= row && row + M <= MP) && return nothing
    message = "the part of $M rows at $I in steps of $STEP is not within a tile of $MP rows"
    return :(kernel_problem($message))
end
@inline window_rows(i, step, m, mp) = kernel_problem("the index along the rows of a part of a tile at a `step` is a constant")

Base.Broadcast.BroadcastStyle(::Type{<:Window}) = TileStyle()
Base.Broadcast.broadcastable(w::Window) = w
@inline tile_eltype(::Window{T}) where {T} = T
@inline lanes_of(::Window{T}, ::Val{L}) where {T, L} = Vec{L, T}
matrix_shape(::Type{<:Window{T, Tuple{M}}}) where {T, M} = (M, 1)
matrix_shape(::Type{<:Window{T, Tuple{M, N}}}) where {T, M, N} = (M, N)

# The vector of `L` lanes that a window has for the rows from `i` on of column
# `j` of a broadcast to `M` rows. `check_windows` has looked at the sizes.
@inline function lanes_at(w::Window{T, S, MP, SHIFT}, ::Val{M}, ::Val{L}, i::Int, j::Int) where {T, S, MP, SHIFT, M, L}
    between = SHIFT % L
    at = (size(w, 2) == 1 ? 0 : (j - 1) * MP) + (SHIFT - between) + i
    between == 0 && return vload(Vec{L, T}, w.span, at)
    R = register_lanes(T)
    # Half a register at a time: the two halves that cover the lanes, as one
    # register, shifted by itself, and the half that starts with them.
    2L == R && return vhalf(shifted_halves(vload(Vec{L, T}, w.span, at), vload(Vec{L, T}, w.span, at + L), Val(between)), Val(1))
    # Two registers at a time: each from the two that cover it.
    if L == 2R
        inner = between % R
        from = at + (between - inner)
        a, b, c = vload(Vec{R, T}, w.span, from), vload(Vec{R, T}, w.span, from + R), vload(Vec{R, T}, w.span, from + 2R)
        inner == 0 && return vjoined(a, b)
        return vjoined(vwindow(a, b, inner), vwindow(b, c, inner))
    end
    return vwindow(vload(Vec{L, T}, w.span, at), vload(Vec{L, T}, w.span, at + L), between)
end
@inline function shifted_halves(a::Vec{L, T}, b::Vec{L, T}, ::Val{B}) where {L, T, B}
    whole = vjoined(a, b)
    return vwindow(whole, whole, B)
end

# The windows among the arguments of a broadcast to `M` rows that is computed
# `L` rows at a time can be read so.
@generated function check_windows(::Val{M}, ::Val{L}, args::Vararg{Any, A}) where {M, L, A}
    for W in args
        W <: Window || continue
        T, S, MP, SHIFT = W.parameters[1:4]
        rows = S.parameters[1]
        message = if M == 1
            "a part of a tile at a `step` has more than one row in a broadcast"
        elseif rows != M
            "a part of a tile at a `step` has the rows of the result of its broadcast, $M, not $rows"
        elseif MP % L != 0
            "a part at a `step` of a tile of $MP rows is read $L rows at a time: the rows of the tile are a multiple of that"
        elseif SHIFT % L != 0 && !(L in (register_lanes(T), register_lanes(T) ÷ 2, 2 * register_lanes(T)))
            "a part of a tile of $T that starts at row $(SHIFT + 1) of a vector is read $(register_lanes(T)) rows at a time, which \
            fill a vector register, or half or twice as many. This broadcast takes $L, for an element type that is wider or \
            for rows that are no multiple of more: convert the part in a broadcast of its own, or start it at a multiple of $L rows"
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
