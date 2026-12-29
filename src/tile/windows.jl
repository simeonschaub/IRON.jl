# Windows: parts of a tile that may overlap and may start at any row, as the
# rows that a stencil reads above and below its own. `nt.extract(tile, index,
# shape; step)` gives one.
#
# A window is not a tile of its own. It is the columns of its tile that it is
# in, as one flat view, and the number of rows before its first one. A
# broadcast reads it a vector at a time: where the window starts between two
# vectors of its tile, both are loaded and their lanes shifted (`vwindow`).
# The view is what the planner of a core sees, so a tile that a window is
# read from is kept as long as the window is used. That a window lies within
# its tile is checked for each dimension (`part_start`).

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
    check_part(Val(:step), Val(dims), Val(shape), Val(N))
    all(>(0), step) || throw(KernelError("the `step` of a part of a tile is positive, not $step"))
    MP, columns = dims[1], prod(Base.tail(shape))
    first_column = elements_before(Base.tail(index), Base.tail(shape), Base.tail(step), Base.tail(dims), Val(2))
    view = tile_view(Tile{T, Tuple{columns * MP}}, t, first_column * MP)
    row = part_start((index[1] - 1) * step[1], Val(shape[1]), Val(MP), Val(1))
    return Window{T, Tuple{shape...}, MP, typeof(view)}(view, row)
end

# The elements before a part in the memory of its tile, or the columns before it, for the dimensions from `d` on.
# It is no recursion, which Julia does not inline for parts of four dimensions and more.
@inline function elements_before(index::NTuple{N, Int}, shape::NTuple{N, Int}, step::NTuple{N, Int}, dims::Tuple, ::Val{d}) where {N, d}
    before = ntuple(Val(N)) do k
        @inline
        stride = prod(ntuple(j -> j < k ? dims[j] : 1, Val(N)))
        stride * part_start((index[k] - 1) * step[k], Val(shape[k]), Val(dims[k]), Val(d + k - 1))
    end
    return sum(before; init = 0)
end

# part_start(start, Val(n), Val(of), Val(d)) -> start
#
# `start`, after which `n` elements are within dimension `d` of a tile, which has `of`: a constant is checked when
# the kernel is compiled, and one that depends on the grid or on the counter of a loop by a launch.
@intrinsic part_start(start::Int, n::Val, of::Val, d::Val)::Int

Base.Broadcast.BroadcastStyle(::Type{<:Window}) = TileStyle()
Base.Broadcast.broadcastable(w::Window) = w
@inline tile_eltype(::Window{T}) where {T} = T
@inline lanes_of(::Window{T}, ::Val{L}) where {T, L} = Vec{L, T}
matrix_shape(::Type{<:Window{T, Tuple{M}}}) where {T, M} = (M, 1)
matrix_shape(::Type{<:Window{T, Tuple{M, N}}}) where {T, M, N} = (M, N)
# The same part with its columns as those of a matrix, and in `D`, dimensions of the same rows.
@inline as_matrix(w::Window{T}, ::Val{M}) where {T, M} = with_shape(w, Tuple{M, length(w) ÷ M})
@inline with_shape(w::Window{T, S, MP, V}, ::Type{D}) where {T, S, MP, V, D} = Window{T, D, MP, V}(w.columns, w.row)

"""
    PlacedWindow{T, A, MP, One, V}

A [`Window`](@ref) of one column (`One`) or several, for a loop that takes vectors of `A` lanes from memory:
its rows start `shift` lanes into the vector from row `low` of the tile on (from 0), and `high` is the row
that the vector after it starts at, or the same row for a shift of 0. They are computed once, before the loop.
"""
struct PlacedWindow{T, A, MP, One, V <: Tile}
    columns::V
    low::Int
    high::Int
    shift::Int
end
@inline function placed(w::Window{T, S, MP, V}, ::Val{L}) where {T, S, MP, V, L}
    A = min(L, register_lanes(T))
    low = w.row & -A
    return PlacedWindow{T, A, MP, size(w, 2) == 1, V}(w.columns, low, (w.row + A - 1) & -A, w.row - low)
end
@inline placed(x, ::Val) = x

# The vector of `L` lanes that a window has for the rows from `i` on of column `j`.
@inline function lanes_at(w::PlacedWindow{T, A, MP, One}, ::Val, ::Val{L}, i::Int, j::Int) where {T, A, MP, One, L}
    column = (One ? 0 : (j - 1) * MP) + i
    lanes(at) = vload(Vec{A, T}, w.columns, column + at)
    L == 2A && return vjoined(vwindow(lanes(w.low), lanes(w.high), w.shift), vwindow(lanes(w.low + A), lanes(w.high + A), w.shift))
    return shifted(lanes(w.low), lanes(w.high), w.shift)
end

# The lanes of `a` and `b`, one after the other, from `shift` lanes on: as many as `a` has. A register
# is shifted, so one that has the lanes of a half or a quarter repeatedly.
@inline shifted(a::Vec{L, T}, b::Vec{L, T}, shift::Int) where {L, T} =
    L == register_lanes(T) ? vwindow(a, b, shift) : lower_lanes(shifted_by_itself(vjoined(a, b), shift), Val(L))
@inline shifted_by_itself(both::Vec{L, T}, shift::Int) where {L, T} =
    L == register_lanes(T) ? vwindow(both, both, shift) : shifted_by_itself(vjoined(both, both), shift)
@inline lower_lanes(v::Vec{L}, ::Val{N}) where {L, N} = L == N ? v : lower_lanes(vhalf(v, Val(1)), Val(N))

# The windows among the arguments of a broadcast to `M` rows that is computed
# `L` rows at a time can be read so.
@generated function check_windows(::Val{M}, ::Val{L}, args::Vararg{Any, A}) where {M, L, A}
    for W in args
        W <: Window || continue
        T, S, MP = W.parameters[1:3]
        rows = S.parameters[1]
        message = if M == 1
            "a part of a tile at a `step` has more than one row in a broadcast"
        elseif rows != M
            "a part of a tile at a `step` has the rows of the result of its broadcast, $M, not $rows"
        elseif MP % L != 0
            "a part at a `step` of a tile of $MP rows is read $L rows at a time: the rows of the tile are a multiple of that"
        elseif L > 2 * register_lanes(T)
            "a part at a `step` of a tile of $T is read $L rows at a time, more than two vector registers: convert it in a broadcast of its own"
        else
            continue
        end
        return :(kernel_problem($message))
    end
    return nothing
end

# --- pieces that are no whole vectors, one after the other ------------------------------------

# Whether `gather!` can put `N` pieces of `S` elements of `T` one after the other: some of them, at most
# `GATHERED_PIECES`, are whole registers, and what is left after these is a multiple of 16 bytes, the least
# that a core stores.
const GATHERED_PIECES = 8
pieces_in_registers(::Type{T}, S::Int) where {T} = register_lanes(T) ÷ gcd(S, register_lanes(T))
gathers(::Type{T}, S::Int, N::Int) where {T} = pieces_in_registers(T, S) <= GATHERED_PIECES && S * N * sizeof(T) % 16 == 0

"""
    gather!(to, pieces, Val(S), Val(N))

Store `N` pieces of `S` elements into `to`, one after the other, in whole registers and what is left
at the end in parts of one: `pieces(n, Val(p), Val(k), Val(m))` is a register whose first `m` lanes are the
elements from `k` (from 0) on of piece `n + p`, and `n` is a multiple of `pieces_in_registers`.
"""
@generated function gather!(to::Tile{T}, pieces::P, ::Val{S}, ::Val{N}) where {T, P, S, N}
    G = pieces_in_registers(T, S)
    whole = N - N % G
    return quote
        Base.@_inline_meta
        flat = tile_view(Tile{T, Tuple{$(S * N)}}, to, 0)
        for n in 0:$G:$(whole - 1)
            $(gathered(T, S, G))
        end
        $(whole == N ? nothing : :(n = $whole; $(gathered(T, S, N - whole))))
        return nothing
    end
end
# The code that stores `G` pieces from piece `n` on.
function gathered(::Type{T}, S::Int, G::Int) where {T}
    R = register_lanes(T)
    parts = [(p, k, min(R, S - k)) for p in 0:(G - 1) for k in 0:R:(S - 1)]
    code = Expr(:block)
    names = [Symbol(:part_, p, :_, k) for (p, k, _) in parts]
    # All loads come before the first store.
    for (name, (p, k, m)) in zip(names, parts)
        push!(code.args, :($name = pieces(n, Val($p), Val($k), Val($m))))
    end
    # The last `held` lanes of `rest` are what no register has been filled with yet.
    held = stored = 0
    for (name, (_, _, m)) in zip(names, parts)
        if held + m < R
            push!(code.args, :(rest = $(held == 0 ? :(vwindow($name, $name, $m)) : :(vwindow(rest, $name, $m)))))
            held += m
        else
            full = held == 0 ? name : :(vwindow(rest, $name, $(R - held)))
            push!(code.args, :(vstore!($full, flat, n * S + $(stored + 1))))
            stored += R
            held += m - R
            held == 0 || push!(code.args, :(rest = $(m == R ? name : :(vwindow($name, $name, $m)))))
        end
    end
    append!(code.args, lanes_left(R, held, :(n * S + $(stored + 1))))
    return code
end
# The code that stores the last `held` lanes of `rest` from element `from` of `flat` on, as a half and a
# quarter of a register.
lanes_left(R::Int, held::Int, from) = [
    :(vstore!(lower_lanes(vwindow(rest, rest, $(R - held % 2L)), Val($L)), flat, $from + $(held - held % 2L)))
        for L in (R ÷ 2, R ÷ 4) if held & L != 0
]

"""
    gather_shifted!(to, pieces, Val(S), Val(N))

[`gather!`](@ref) for pieces of any number of elements, of which all are a multiple of 16 bytes. The place
of a piece in its registers is computed, and not known to the compiler, so one piece is stored at a time.
"""
@generated function gather_shifted!(to::Tile{T}, pieces::P, ::Val{S}, ::Val{N}) where {T, P, S, N}
    R = register_lanes(T)
    left = S * N % R
    whole, parts = S * N - left, [(k, min(R, S - k)) for k in 0:R:(S - 1)]
    # `rest` has the last elements of the pieces so far at its end, `at` of them in all. With the next part
    # the register is complete that the last of them is in, or nothing is behind them yet.
    function piece(condition)
        code = Expr(:block)
        for (k, m) in parts
            push!(code.args, :(next = pieces(n, Val(0), Val($k), Val($m))))
            store = :(vstore!(vwindow(rest, next, $(R - 1) - ((at - 1) & $(R - 1))), flat, ((at - 1) & $(-R)) + 1))
            push!(code.args, condition === nothing ? store : :($condition && $store))
            push!(code.args, :(rest = $(m == R ? :next : :(vwindow(rest, next, $m)))), :(at += $m))
        end
        return code
    end
    # The pieces that start in the last register, which is not stored whole.
    late = count(n -> n * S + first(last(parts)) > whole, 1:(N - 1))
    return quote
        Base.@_inline_meta
        flat = tile_view(Tile{T, Tuple{$(S * N)}}, to, 0)
        rest, at, n = pieces(0, Val(0), Val(0), Val($(last(first(parts))))), 0, 0
        $(piece(:(at > 0)))
        for n in 1:$(N - late - 1)
            $(piece(nothing))
        end
        for n in $(N - late):$(N - 1)
            $(piece(:(at <= $whole)))
        end
        $(left == 0 ? :(vstore!(rest, flat, $(whole - R + 1))) : Expr(:block, lanes_left(R, left, whole + 1)...))
        return nothing
    end
end

# The columns of a window as such pieces, in a tile whose columns one after the other are whole registers. A piece
# lies in the register from element `low` on and, unless that is all of a column, the one that its last element is in.
# These start where the window's first column does, which may be at no register of the tile: a load from there is
# slower, as the compiler takes it apart.
struct WindowPieces{T, MP, V <: Tile}
    columns::V
    row::Int
end
@inline function (w::WindowPieces{T, MP})(n::Int, ::Val{p}, ::Val{k}, ::Val{m}) where {T, MP, p, k, m}
    R = register_lanes(T)
    at = (n + p) * MP + w.row + k
    low = at & -R
    first = vload(Vec{R, T}, w.columns, low + 1)
    last = MP == R ? first : vload(Vec{R, T}, w.columns, ((at + m - 1) & -R) + 1)
    return vwindow(first, last, at - low)
end

# The other way round: the columns of a tile that has no whole registers in a column to a tile that has.

# Copy the matrix `value`, a multiple of 16 bytes, into the columns of `dest` from element `offset` (0-based) of
# it on, which is the first of a column.
@inline function copy_part!(dest::Tile{T, Tuple{M, N}}, value::Tile{T, Tuple{U, V}}, offset::Int, ::Val{0}) where {T, M, N, U, V}
    R, held = register_lanes(T), U * V % register_lanes(T)
    flat, from = tile_view(Tile{T, Tuple{M * N}}, dest, 0), tile_view(Tile{T, Tuple{U * V}}, value, 0)
    register(at) = vload(Vec{R, T}, from, at + 1)
    # The last columns have elements in the register that `value` fills only `held` lanes of.
    late = cld(held, U)
    for j in 0:(V - late - 1)
        store_column!(flat, offset + j * M, register, j * U, Val(U))
    end
    late == 0 && return dest
    last = last_lanes(from, Val(held))
    ntuple(Val(late)) do p
        @inline
        j = V - late + p - 1
        store_column!(flat, offset + j * M, at -> at == U * V - held ? last : register(at), j * U, Val(U))
    end
    return dest
end

# Store the `U` elements from element `from` on of what `register(at)` has a register of from element `at` on, in
# whole registers from element `to` of `flat` on. The lanes of the last one that are behind them stay.
@inline function store_column!(flat::Tile{T}, to::Int, register::F, from::Int, ::Val{U}) where {T, F, U}
    R = register_lanes(T)
    piece(at, m) = vwindow(register(at & -R), register((at + m - 1) & -R), at - (at & -R))
    ntuple(p -> (@inline; vstore!(piece(from + (p - 1) * R, R), flat, to + (p - 1) * R + 1)), Val(U ÷ R))
    m, whole = U % R, U - U % R
    m == 0 && return nothing
    new, old = piece(from + whole, m), vload(Vec{R, T}, flat, to + whole + 1)
    vstore!(vwindow(vwindow(new, new, m), vwindow(old, old, m), R - m), flat, to + whole + 1)
    return nothing
end

# The last `m` elements of `from`, one to three quarters of a register, in the first lanes of one.
@inline function last_lanes(from::Tile{T, Tuple{E}}, ::Val{m}) where {T, E, m}
    Q = register_lanes(T) ÷ 4
    quarters(q) = vjoined(q, q)
    m == Q && return quarters(quarters(vload(Vec{Q, T}, from, E - m + 1)))
    half = vload(Vec{2Q, T}, from, E - m + 1)
    return vjoined(half, m == 2Q ? half : quarters(vload(Vec{Q, T}, from, E - Q + 1)))
end

# What reads a window and is no broadcast takes the tile that the window is a copy of. A broadcast
# makes it where its rows are whole vectors, `gather!` or `gather_shifted!` where they can, and other
# parts are copied an element at a time.
@inline function copied(w::Window{T, S, MP, V}) where {T, S, MP, V}
    M = size(w, 1)
    N = length(w) ÷ M
    M % 16 == 0 && MP % 16 == 0 && return identity.(w)
    whole_registers(T, MP, N) && M * N * sizeof(T) % 16 == 0 || return copied_by_elements(w)
    to, pieces = Tile{T}(undef, size(w)...), WindowPieces{T, MP, V}(w.columns, w.row)
    gathers(T, M, N) ? gather!(to, pieces, Val(M), Val(N)) : gather_shifted!(to, pieces, Val(M), Val(N))
    return to
end
# Whether `N` columns of `MP` rows are whole registers, or the parts of one that a register has a whole number of.
whole_registers(::Type{T}, MP::Int, N::Int) where {T} =
    MP % register_lanes(T) == 0 || (register_lanes(T) % MP == 0 && MP * N % register_lanes(T) == 0)
@inline function copied_by_elements(w::Window{T, S, MP}) where {T, S, MP}
    M = size(w, 1)
    to = Tile{T}(undef, size(w)...)
    flat = tile_view(Tile{T, Tuple{length(w)}}, to, 0)
    for j in 0:(length(w) ÷ M - 1), i in 1:M
        flat[j * M + i] = w.columns[j * MP + w.row + i]
    end
    return to
end
@inline copied(t) = t
const TileOrWindow = Union{Tile, Window}
@inline store(a::Union{TileArray, TiledView}, index, w::Window; options...) = store(a, index, copied(w); options...)
@inline insert(t::Tile, index::Tuple, w::Window) = insert(t, index, copied(w))
@inline extract(w::Window, index::Tuple, shape::Tuple; step = nothing) = extract(copied(w), index, shape; step)
@inline Base.muladd(a::Window, b::TileOrWindow, c::TileOrWindow) = muladd(copied(a), copied(b), copied(c))
@inline Base.muladd(a::Tile, b::Window, c::TileOrWindow) = muladd(a, copied(b), copied(c))
@inline Base.muladd(a::Tile, b::Tile, c::Window) = muladd(a, b, copied(c))
for op in (:+, :-, :*)
    @eval @inline Base.$op(a::Window, b::TileOrWindow) = $op(copied(a), copied(b))
    @eval @inline Base.$op(a::Tile, b::Window) = $op(a, copied(b))
end
@inline Base.:*(w::Window, s::Number) = w .* s
@inline Base.:*(s::Number, w::Window) = s .* w
@inline Base.:/(w::Window, s::Number) = w ./ s
@inline Base.map(f::F, w::Window, rest::TileOrWindow...) where {F} = f.(w, rest...)
@inline Base.copy(w::Window) = copied(w)
for f in (:-, :getindex, :reshape, :transpose, :adjoint, :permutedims, :sum, :maximum, :minimum, :argmin, :argmax, :findmin, :findmax)
    @eval @inline Base.$f(w::Window, args...; options...) = $f(copied(w), args...; options...)
end
