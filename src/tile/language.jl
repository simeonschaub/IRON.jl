# Tile kernels: what a kernel is written with. The file is part of the module
# `NPUTile`, which is used as `nt`.
#
# A tile kernel is a Julia function that computes one point of a grid on one
# core. It loads tiles of constant shape from arrays in host memory, computes
# with them, and stores tiles. The names and their meanings are those of
# cuTile.jl wherever the NPU has the same thing:
#
#     nt.bid(axis)                     the grid point's index along `axis`, from 1
#     nt.num_blocks(axis)              the extent of the grid along `axis`
#     nt.num_tiles(A, axis, shape)     cld(size(A, axis), shape[axis])
#     nt.load(A, index, shape)         the tile of `shape` at tile index `index`
#     nt.store(A, index, tile)         the same for a store
#     nt.eachtile(A, shape; step)      tiles whose origins are `step` elements apart
#     nt.Constant(x)                   an argument whose value is part of the kernel's type
#
# A tile on a core is a [`Tile`](@ref), so `Vec` code applies to it as in any
# core program. The calls that say what moves between the host and a core stay
# calls through inference (they are intrinsics) and become operations of the
# `nputile` dialect (see `dialect.jl`).

"""
    TileArray{T,N}

What a tile kernel has of an array of `N` dimensions of `T` in host memory. A
core cannot address host memory, so nothing but [`nt.load`](@ref), [`nt.store`](@ref),
[`nt.eachtile`](@ref), `size` and [`nt.num_tiles`](@ref) applies to it.
"""
struct TileArray{T, N}
    # Not a singleton, so that inference keeps two arrays of a kernel apart.
    slot::Int
end

Base.eltype(::Type{<:TileArray{T}}) where {T} = T
Base.eltype(a::TileArray) = eltype(typeof(a))
Base.ndims(::Type{<:TileArray{T, N}}) where {T, N} = N
Base.ndims(a::TileArray) = ndims(typeof(a))

"""
    nt.Constant(x)

An argument of a tile kernel whose value is part of the kernel's type: the
kernel is compiled for it, and the value is a constant in its code. Tile shapes
have to be constants, so a kernel that takes them as arguments is launched with
`nt.Constant((64, 16))`. The name is cuTile.jl's.
"""
struct Constant{T, V} end
Constant(x) = Constant{Core.Typeof(x), x}()
Base.getindex(::Constant{T, V}) where {T, V} = V

# The module is IRON's (see `src/array.jl`), whose arrays have a mode as well. Its
# docstring is resolved in it.
using ..IRON: PaddingMode
@eval PaddingMode import ..NPUTile as nt

"""
    nt.PaddingMode

What a tile that reaches past the end of its array holds there, as the keyword
`padding_mode` of [`nt.load`](@ref) and [`nt.eachtile`](@ref) says it. The
members are cuTile.jl's: `nt.PaddingMode.Zero` (the default here),
`Undetermined` (anything, of which a launch need not take care), `NegZero`, `Nan`, `PosInf` and
`NegInf`, the last four for arrays of floats.

The host pads: an array whose memory does not hold whole tiles, or whose own
`padding` (see [`NPUArray`](@ref)) is another mode, is copied to one that does,
filled with the value of the mode (see [`IRON.prepare`](@ref)). So the loads that a
launch makes of one array have one mode. Where a stage of a program loads padding
that an earlier one stored into, the program is two launches, and the host fills
the padding between them; [`nt.report`](@ref) says so.
"""
PaddingMode

# `nt.eachtile`'s result: tiles of `Shape` whose origins are `Step` elements
# apart, loaded with the padding mode `Padding`, with an `Edge` for every
# dimension, `:pad` or `:overlap`, and `Hold` rows at a time in a memory tile
# (0: as they are loaded).
struct TiledView{A, Shape, Step, Padding, Edge, Hold}
    parent::A
end

# --- what stays a call through inference ---------------------------------------------

@intrinsic block_id(axis::Int)::Int32
@intrinsic block_count(axis::Int)::Int32
@intrinsic array_size(a::TileArray, axis::Int)::Int

"""
    tile_overlap(a, axis, length) -> Int

How many elements the last tile of `length` elements along dimension `axis` of
`a` shares with the one before it in this launch: 0 where the tiles are padded,
or none reaches past the end of `a`. The launch decides that (see
`last_origins`) and sends the number, so a kernel that adds up what it loads
in tiles that overlap leaves out as many. It is of the loads and stores of the
kernel in tiles of `length`, and no index, loop or branch depends on it.
"""
@intrinsic tile_overlap(a::TileArray, axis::Int, length::Int)::Int
@intrinsic load_tile(
    a::TileArray{T}, ::Val{Shape}, ::Val{Step}, ::Val{Padding}, ::Val{Edge}, ::Val{Hold}, index::Int...,
)::Tile{T, Tuple{Shape...}} where {T, Shape, Step, Padding, Edge, Hold}
@intrinsic store_tile(a::TileArray, tile::Tile, ::Val{Step}, ::Val{Edge}, ::Val{Overlap}, index::Int...)::Nothing where {Step, Edge, Overlap}
@intrinsic new_tile(::Type{R})::R where {R <: Tile}

"""
    filled_tile(R, x) -> R

A tile of the core's own of type `R` with every element `x`: what `zeros`,
`ones` and `fill` make.
"""
@intrinsic filled_tile(::Type{R}, x)::R where {R <: Tile}

"""
    tile_mac(a, b, c, Val(coded)) -> c

`c` with `a * b` added to it, in the memory of `c`: what `muladd` of tiles is,
with `c` a copy that the core makes only where the kernel uses what it was
copied from afterwards (see `tile_copy`). `a` is the codes of a tile in low
precision of the type `coded`, a `QuantizedTile`, or the transpose of the first
factor if `coded` is `TransposedTile`, and else `coded` is `nothing`. `b` may
be a part of a tile that is not contiguous (`tile_extract`).
"""
@intrinsic tile_mac(a::Tile, b::Tile, c::R, ::Val{Coded})::R where {R <: Tile, Coded}

"""
    tile_extract(R, tile, index...) -> R

The part of `tile` of the shape of `R` at `index`, which counts parts of that
shape from 1 in every dimension (see [`nt.extract`](@ref)). It is a tile as
any other, which a core keeps where it is in the memory of `tile` (see
`core_plan`). A part that is not contiguous, as the first rows of a matrix,
is the second factor of a product (`tile_mac`) only, which reads it where it
is.
"""
@intrinsic tile_extract(::Type{R}, tile::Tile, index::Int...)::R where {R <: Tile}

"""
    tile_insert(tile, value, index...) -> tile

`tile` with its part of the shape of `value` at `index` replaced by `value`
(see [`nt.insert`](@ref)): in the memory of `tile` where nothing uses `tile`
afterwards, and in a copy of it otherwise (see `core_plan`).
"""
@intrinsic tile_insert(tile::R, value::Tile, index::Int...)::R where {R <: Tile}

"""
    tile_copy(tile) -> Tile

A tile of the core's own with the elements of `tile`: what a function without
`!` computes its result in when it changes what it was given. A core copies
nothing where `tile` and what shares its memory are not used afterwards: the
result is then that memory (see `core_plan`).
"""
@intrinsic tile_copy(tile::R)::R where {R <: Tile}

# copy(tile) -> Tile
#
# A tile with the elements of `tile`, in a kernel: what a function without `!`
# starts from when it calls one that changes its argument. A core copies
# nothing where `tile` is not used afterwards (see `tile_copy`).
@inline Base.copy(tile::Tile) = tile_copy(tile)

"""
    tile_moved(tile, operands...) -> Tile

The result of a function that computed `tile`, a new tile, from `operands`,
tiles of its type of which it read each element before it wrote that element
of `tile`: a broadcast. It is `tile`, but for a result that a loop or a branch
keeps in the memory of one of `operands`, as `acc = acc .+ x` in a loop is. A
core then computes `tile` in that memory, or copies it there where the
function reads another part of that memory too (see `core_plan`).
"""
@intrinsic tile_moved(tile::R, operands::R...)::R where {R <: Tile}

"""
    tile_view(T, tile, offset) -> T

The elements of `tile` from element `offset` (0-based, in storage order) on as a
tile of type `T`, without a copy: a tile of another shape over the same memory,
or a part of a tile. The elements of `T` have the type of those of `tile`, and
the view has to lie within it. `offset` may be known at run time only.
"""
@intrinsic tile_view(::Type{R}, tile::Tile, offset::Int)::R where {R <: Tile}

# --- the language ------------------------------------------------------------------------

# A function of the tile language that is called on the host: with an array of
# the host, or, for a function that takes none, outside the code of a kernel.
struct HostCall <: Exception
    name::String
end
Base.showerror(io::IO, e::HostCall) = print(
    io, "IRON: `", e.name, "` is called in a tile kernel, which runs on the cores of the NPU; it was called on the host. \
    A kernel is launched with `@npu grid = (...) kernel(args...)`, or called with `@tile` in a program"
)

"""
    nt.bid(axis) -> Int32

The index of the grid point a tile kernel computes along `axis` of the grid,
from 1.

In a grid of several axes, the first is the four cores of a column. The points of
the others, as many as a kernel wants, are dealt out to the columns like those of one
axis, with the earlier axes counting fastest: in a grid `(4, y, z)`, `nt.bid(2)` is
`mod1(n, y)` and `nt.bid(3)` is `cld(n, y)` of point `n` of a grid `(4, y * z)`. An index
may have these of `nt.bid(2)` too, for a `y` that is known when a launch starts.
"""
bid(axis::Integer) = throw(HostCall("nt.bid"))
Base.Experimental.@overlay IRONMethodTable @inline bid(axis::Integer) = block_id(Int(axis))

"""
    nt.num_blocks(axis) -> Int32

The extent of the grid of a launch along `axis`. It is known when a launch
starts: it may be a loop bound, or anything computed from one.
"""
num_blocks(axis::Integer) = throw(HostCall("nt.num_blocks"))
Base.Experimental.@overlay IRONMethodTable @inline num_blocks(axis::Integer) = block_count(Int(axis))

@inline Base.size(a::TileArray, axis::Integer) = array_size(a, Int(axis))
@inline Base.size(a::TileArray{T, N}) where {T, N} = ntuple(d -> array_size(a, d), Val(N))

"""
    nt.num_tiles(A, axis, shape) -> Int32

The tiles of `shape` along `axis` of `A`: `cld(size(A, axis), shape[axis])`.
"""
@inline num_tiles(a, axis::Integer, shape::Tuple) = cld(size(a, axis), shape[axis]) % Int32

@inline tile_index(index::Integer) = (Int(index),)
@inline tile_index(index::Tuple) = map(Int, index)

# The code of a generated function that reports `message`. It has a line, as what has none is on no
# line of the kernel that it is inlined into.
problem_code(message::String) = Expr(:block, LineNumberNode(@__LINE__, Symbol(@__FILE__)), :(kernel_problem($message)))

# cuTile.jl's `load` and `store` take hints for a transfer as keywords, none
# of which means anything on the NPU.
@inline check_keywords(::@NamedTuple{}) = nothing
@inline check_keywords(::NamedTuple) = kernel_problem(
    "`nt.load` and `nt.store` take `index`, `shape`, `tile` and `padding_mode` of cuTile.jl's keywords, \
    `edge`, and no other but `order` and `hold` for a load of an array, and `overlap` for a store: IRON has no \
    hints for a transfer, such as `latency`. The tiles of `nt.eachtile` have the \
    `padding_mode`, the `edge` and the `hold` it is given"
)
@inline check_view_keywords(::@NamedTuple{}) = nothing
@inline check_view_keywords(::NamedTuple) = kernel_problem(
    "`nt.eachtile` takes `step` and `padding_mode` of cuTile.jl's keywords, `edge` and `hold`, and no other: \
    IRON has no hints for a transfer, such as `latency`"
)

@inline padding(mode::PaddingMode.T) = mode
@inline padding(mode) = kernel_problem(
    "`padding_mode` is a member of `nt.PaddingMode`, such as `nt.PaddingMode.Zero`"
)

# The keyword `edge` for an array of `N` dimensions, as one of each of them.
@inline edges(edge::Symbol, n::Val) = checked_edges(ntuple(_ -> edge, n))
@inline edges(edge::NTuple{N, Symbol}, ::Val{N}) where {N} = checked_edges(edge)
@inline edges(edge, ::Val) = edge_problem()
@inline checked_edges(edge::Tuple) = (check_edge(edge...); edge)
@inline check_edge() = nothing
@inline check_edge(e::Symbol, more...) = (e === :pad || e === :overlap) ? check_edge(more...) : edge_problem()
@inline has_padding() = false
@inline has_padding(e::Symbol, more...) = e === :pad || has_padding(more...)
@inline edge_problem() = kernel_problem("`edge` is `:pad` or `:overlap`, or a tuple of one of them for every dimension of the array")

# A mode is for what is padded, so it is an error where nothing is.
@inline padding(mode::PaddingMode.T, edge::Tuple) =
    (mode === PaddingMode.Zero || has_padding(edge...)) ? mode : kernel_problem(
        "a load with `edge = :overlap` has no padding, so it takes no `padding_mode`: its last tile ends with the array"
    )

"""
    nt.load(A, index, shape; order, padding_mode = nt.PaddingMode.Zero, edge = :pad, hold = 0) -> Tile
    nt.load(nt.eachtile(A, shape; step, padding_mode, edge, hold), index) -> Tile
    nt.load(A; index, shape) -> Tile

The tile of `shape` at tile index `index` of `A`: the elements
`(index[d] - 1) * shape[d] + 1 : index[d] * shape[d]` along every dimension `d`.
`shape` is a constant of the kernel. `index` is an integer or a tuple of them,
each a sum of constant multiples of [`nt.bid`](@ref)s, of the counters of the `for`
loops around the load, and of numbers that are known when the launch starts.

The tile is the core's until the kernel returns. `index` and `shape` can be
keywords, as in cuTile.jl. `padding_mode`, a member of [`nt.PaddingMode`](@ref),
is what a tile holds past the end of `A`.

With `order`, a permutation of the dimensions of `A`, dimension `d` of the tile is dimension
`order[d]` of `A`, for `index` and `shape` too, as in cuTile.jl: `nt.load(A, (i, j), (32, 64);
order = (2, 1))` is the transpose of the tile `(j, i)` of 64 x 32. The core permutes the tile
after it arrives, as `permutedims` does and at its cost. `edge` stays in the order of `A`.

`edge` says where the last tile along a dimension of `A` is that `shape` does
not divide, and is `:pad`, `:overlap`, or a tuple of one for every dimension:

- with `:pad` it starts where the one before it ends, and is padded past the
  end of `A`: the host copies `A` to an array that holds whole tiles;
- with `:overlap` it ends with `A`, and overlaps the one before it. Nothing is
  copied.

The loads and stores of a kernel that have the same index along a dimension
move tiles that belong together, so they have the same `edge` there, and their
arrays the same size; anything else is an error. Tiles that belong together
and have other indices, as those that one loop loads and another one stores,
need the same `edge` as well, which is not checked. Do not add up what is
loaded in tiles that overlap: the elements in two of them would count twice.

An array that does not hold whole tiles is padded although `edge` is `:overlap`

- if it is shorter than a tile;
- if its last tile would not start at a whole 32-bit word of a column, as with
  1001 rows of `BFloat16` in tiles of 64;
- if the index depends on `nt.bid(1)` and the array has at most four tiles
  along the dimension, one for each core of a column, or if there are points
  past its last tile, as on a grid of fewer than four: moving a tile back
  would then take more transfers than the small copy takes time;
- if an array that is padded has as many elements along any of its dimensions,
  in tiles of the same length and as far apart: whatever their indices are, the
  tiles may belong together. So tiles with `edge = :overlap` along dimensions
  of the same size are all padded or all moved back.

The report of `@device_code_tiles` says for
every load and store whether its last tile overlaps or its array is padded, and why.

`hold` is for a loop over the tiles of rows of a matrix, and makes a launch
faster that waits for them: the host sends `hold` rows of the columns of a tile
at a time, in longer runs of memory, and a memory tile of the array holds them
and sends the cores their tiles. It is a number of rows that whole tiles have.
It changes no value, and is used where the cores of each row of the array share
the tiles (the index depends on `nt.bid(1)` and not on `nt.bid(2)`), the loop
is the innermost one around the load, goes over the tiles from the first and
loads nothing else of the core's own, all that a core loads of its own in the
launch has the same tiles and `hold`, a column of a tile is whole 32-bit words,
`hold` divides the rows that the loop goes over and none of them is past the
end of the matrix, and a memory tile has room for `hold` rows of two tiles;
otherwise the tiles are sent as without it. The report says which.
"""
@inline function load(
        a::TileArray{T, N}, index, shape::NTuple{N, Integer};
        order = nothing,
        padding_mode = PaddingMode.Zero, edge = :pad, hold::Integer = 0, unsupported...,
    ) where {T, N}
    check_keywords(values(unsupported))
    order === nothing || is_order(Val(map(Int, shape)), Val(order)) || kernel_problem(ORDER_PROBLEM)
    order === nothing && return loaded(a, tile_index(index), shape, padding_mode, edge, hold)
    into = Val(map(Int, order))
    return permutedims(loaded(a, reordered(tile_index(index), into), reordered(shape, into), padding_mode, edge, hold), order)
end
@inline function loaded(a::TileArray{T, N}, index::Tuple, shape::Tuple, padding_mode, edge, hold::Integer) where {T, N}
    dims, mode, ends = map(Int, shape), padding(padding_mode), edges(edge, Val(N))
    return load_tile(a, Val(dims), Val(dims), Val(padding(mode, ends)), Val(ends), Val(Int(hold)), index...)
end
const ORDER_PROBLEM = "`order` is a constant permutation of the dimensions of the array, such as `(2, 1)`, for a tile of \
    which at most two dimensions have more than one element"
@generated is_order(::Val{shape}, ::Val{order}) where {shape, order} =
    order isa Tuple{Vararg{Integer}} && length(order) == length(shape) && isperm(order) && count(>(1), shape) <= 2
# `x`, given for the dimensions of the tile, for those of the array.
@generated reordered(x::NTuple{N, Any}, ::Val{order}) where {N, order} = Expr(:tuple, (:(x[$d]) for d in invperm(order))...)
@inline load(a::TileArray, index, shape::Tuple; options...) =
    kernel_problem("the `shape` of a load has a size for every dimension of the array: write `1` for those that a tile has one element of")
@inline function load(
        v::TiledView{A, Shape, Step, Padding, Edge, Hold}, index; unsupported...,
    ) where {A, Shape, Step, Padding, Edge, Hold}
    check_keywords(values(unsupported))
    return load_tile(v.parent, Val(Shape), Val(Step), Val(Padding), Val(Edge), Val(Hold), tile_index(index)...)
end
@inline load(a::TileArray; index, shape, unsupported...) = load(a, index, shape; unsupported...)
@inline load(v::TiledView; index, unsupported...) = load(v, index; unsupported...)
load(::IRON.NPUArray, rest...; options...) = throw(HostCall("nt.load"))

"""
    nt.store(A, index, tile; edge = :pad, overlap = false) -> tile
    nt.store(nt.eachtile(A, shape; step, edge), index, tile; overlap = false) -> tile
    nt.store(A; index, tile) -> tile

Store `tile` at tile index `index` of `A`, as [`nt.load`](@ref) reads one, and
return what is stored, as in cuTile.jl. A tile of another element type than that
of `A` is converted to it, as `convert(nt.Tile{eltype(A)}, tile)` does. `index`
and `tile` can be keywords, as in cuTile.jl.

No two points of the grid store the same element. The cores compute the points
in no order, so which value stays would not be defined, and a launch that has such
an element is an error. One point can store an element more than once: the last
value stays. With `overlap = true`, grid points may store the same elements; which
one stays isn't defined, so they have to store the same values. That goes for two
stores only if both have it.

`edge` is that of [`nt.load`](@ref), and `A` is padded in spite of `:overlap`
where it says so. With `edge = :overlap` the elements that
the last two tiles both have are stored twice, in no order that is defined, so
a kernel must compute the same value for an element in either tile: one that
depends on the elements it is computed from, not on where in the tile it is. A
kernel cannot store tiles that overlap into an array that it also loads from,
since a tile could then be loaded after its neighbor was stored; a launch of
one is an error.
"""
@inline function store(a::TileArray{T, N}, index, tile::Tile; edge = :pad, overlap::Bool = false, unsupported...) where {T, N}
    check_keywords(values(unsupported))
    stored = convert(Tile{T}, tile)
    store_tile(a, stored, Val(size(typeof(stored))), Val(edges(edge, Val(N))), Val(overlap), tile_index(index)...)
    return stored
end
@inline function store(
        v::TiledView{A, Shape, Step, Padding, Edge}, index, tile::Tile; overlap::Bool = false, unsupported...,
    ) where {A, Shape, Step, Padding, Edge}
    check_keywords(values(unsupported))
    stored = convert(Tile{eltype(A)}, tile)
    store_tile(v.parent, stored, Val(Step), Val(Edge), Val(overlap), tile_index(index)...)
    return stored
end
@inline store(a::TileArray; index, tile, unsupported...) = store(a, index, tile; unsupported...)
@inline store(v::TiledView; index, tile, unsupported...) = store(v, index, tile; unsupported...)
store(::IRON.NPUArray, rest...; options...) = throw(HostCall("nt.store"))

"""
    nt.eachtile(A, shape; step = shape, padding_mode = nt.PaddingMode.Zero, edge = :pad, hold = 0)

`A` as tiles of `shape` whose origins are `step` elements apart, for
[`nt.load`](@ref) and [`nt.store`](@ref). With a `step` smaller than `shape`
neighboring tiles overlap, and with a `step` of 1 along a dimension a tile can
be placed at any element of it. `padding_mode`, a member of
[`nt.PaddingMode`](@ref), is what a tile that is loaded holds past the end of
`A`, `edge` says whether a tile reaches past it at all, and `hold` how many rows
a memory tile holds of what is loaded (see [`nt.load`](@ref)). The name and the
keywords but `edge` and `hold` are cuTile.jl's.
"""
@inline function eachtile(
        a::TileArray{T, N}, shape::NTuple{N, Integer};
        step::NTuple{N, Integer} = shape, padding_mode = PaddingMode.Zero, edge = :pad, hold::Integer = 0, unsupported...,
    ) where {T, N}
    check_view_keywords(values(unsupported))
    mode, ends = padding(padding_mode), edges(edge, Val(N))
    return TiledView{typeof(a), map(Int, shape), map(Int, step), padding(mode, ends), ends, Int(hold)}(a)
end
eachtile(::IRON.NPUArray, rest...; options...) = throw(HostCall("nt.eachtile"))

# --- tiles as values --------------------------------------------------------------------

# The integers that a core has vectors of.
const CoreInteger = Union{Int8, UInt8, Int16, UInt16, Int32, UInt32}

# The lanes of the vectors that the functions of whole tiles here compute with.
const TILE_LANES = 16

# The elements a vector access of a tile of `T` moves when a tile is copied or filled.
copy_lanes(::Type{T}) where {T} = 64 ÷ sizeof(T)

"""
    Tile{T}(undef, dims...) -> Tile{T, Tuple{dims...}}
    Tile{T}(undef, dims::Tuple) -> Tile{T, Tuple{dims...}}

A tile of the core's own in a tile kernel, of constant `dims`, with whatever its
memory holds. A tile that a kernel fills and then [`nt.store`](@ref)s is written
where the store sends it from, without a copy.

Such a tile is of use only to code that writes into it. Changing a tile in
place is allowed for now and discouraged: a future version may restrict it.
Prefer `zeros(T, dims...)`, `fill(x, dims...)` and functions that return new
tiles.
"""
@inline Tile{T}(::UndefInitializer, dims::Integer...) where {T} = new_tile(Tile{T, Tuple{map(Int, dims)...}})
@inline Tile{T}(::UndefInitializer, dims::Tuple{Vararg{Integer}}) where {T} = Tile{T}(undef, dims...)

# fill!(tile, x) -> tile
#
# Set every element of `tile` to `x`, a vector at a time. Discouraged in a
# kernel, as all that changes a tile in place is: `fill(x, dims...)` is a new one.
@inline Base.fill!(t::Tile{T}, x) where {T} = filled!(t, convert(T, x))
# With vectors of a register, and one of half a register for what is left of a tile that is no
# whole number of registers, such as a column of 16 `BFloat16`. Other tiles are set an element
# at a time.
@generated function filled!(t::Tile{T, D}, x::T) where {T, D}
    n, L = prod(D.parameters), copy_lanes(T)
    half = L % 2 == 0 && n % L == L ÷ 2
    (n % L == 0 || half) || return quote
        Base.@_inline_meta
        flat = tile_view(Tile{T, Tuple{$n}}, t, 0)
        for i in 1:$n
            flat[i] = x
        end
        t
    end
    whole = n - n % L
    return quote
        Base.@_inline_meta
        flat = tile_view(Tile{T, Tuple{$n}}, t, 0)
        $(
            whole == 0 ? nothing : quote
                    v = vbroadcast(Vec{$L, T}, x)
                    for i in 1:$L:$whole
                        vstore!(v, flat, i)
                end
                end
        )
        $(half ? :(vstore!(vbroadcast(Vec{$(L ÷ 2), T}, x), flat, $(whole + 1))) : nothing)
        t
    end
end

# zeros(T, dims...), ones(T, dims...), fill(x, dims...) -> Tile
#
# In the code of a core, the functions of Base that make an array make a tile
# of the core's own, of the constant `dims`, as in a kernel of cuTile.jl:
# `zeros(Float32, tm, tn)` is what a sum of products starts from. The methods
# are in the method table of IRON's interpreter, so on the host the functions
# make arrays as ever.
Base.Experimental.@overlay IRONMethodTable @inline Base.zeros(::Type{T}, dims::NTuple{N, Integer}) where {T, N} =
    filled_tile(Tile{T, Tuple{map(Int, dims)...}}, zero(T))
Base.Experimental.@overlay IRONMethodTable @inline Base.ones(::Type{T}, dims::NTuple{N, Integer}) where {T, N} =
    filled_tile(Tile{T, Tuple{map(Int, dims)...}}, one(T))
Base.Experimental.@overlay IRONMethodTable @inline Base.fill(x, dims::NTuple{N, Integer}) where {N} =
    filled_tile(Tile{typeof(x), Tuple{map(Int, dims)...}}, x)

"""
    nt.arange(n; dtype = Int32, start = 1, step = 1) -> Tile
    nt.arange((n,); ...) -> Tile

The numbers `start`, `start + step` and so on as a tile of `n` elements of type
`dtype`, as in cuTile.jl: an integer of up to 32 bits, `Float32` or `BFloat16`.
`n` is a constant; `start` and `step` may be computed. Where one of them is a float, it has
to be a number of type `dtype`, and an integer keeps the low bits that `dtype` holds.
A core writes the elements one by one, so make such a tile before a loop, not in it.

    nt.arange(32)                                   # 1:32, of `Int32`
    reshape(nt.arange(32; start = 0), 1, 32)        # 0:31 as a row
    nt.arange(20; dtype = Float32, step = 0.5f0)    # 1.0f0:0.5f0:10.5f0
"""
@inline arange((n,)::Tuple{Integer}; options...) = arange(n; options...)
@inline function arange(n::Integer; dtype::Type = Int32, start::Number = 1, step::Number = 1)
    dtype <: Union{CoreInteger, Float32, BFloat16} ||
        kernel_problem("the `dtype` of `nt.arange` is an integer type of up to 32 bits, `Float32` or `BFloat16`")
    (holds(dtype, start) && holds(dtype, step)) || kernel_problem(
        "`start` and `step` of `nt.arange` are numbers of type `dtype`: write `0.1f0` for the `Float32` that is nearest \
        to 0.1, and give a `dtype` of floats where the numbers are no integers"
    )
    return counted(dtype, Int(n), counting_number(dtype, start), counting_number(dtype, step))
end
@inline function counted(::Type{T}, n::Int, start::Integer, step::Integer) where {T <: Integer}
    t = Tile{T}(undef, n)
    for i in 1:n
        t[i] = (start + (i - 1) * step) % T
    end
    return t
end
# As a row, whose number of elements may be any.
@inline counted(::Type{T}, n::Int, start::Float32, step::Float32) where {T} =
    reshape(T.(Float32.(reshape(counted(Int32, n, 0, 1), 1, n)) .* step .+ start), n)

# Whether `T` has the number `x`, as far as `nt.arange` checks it.
@inline holds(::Type, x) = true
@inline holds(::Type{T}, x::AbstractFloat) where {T <: Integer} = isinteger(x) && typemin(T) <= x <= typemax(T)
@inline holds(::Type{<:AbstractFloat}, x::Float64) = Float32(x) == x
# What the numbers of a tile of `T` are computed from.
@inline counting_number(::Type{<:Integer}, x::Integer) = x
@inline counting_number(::Type{T}, x) where {T <: Integer} = unsafe_trunc(T, x)
@inline counting_number(::Type, x) = Float32(x)

# Tells a kernel that a tile of the size `From` is none of the size `To`, as `What` needs it.
@generated function size_problem(::Val{What}, ::Val{From}, ::Val{To}) where {What, From, To}
    message = What === :copyto! ? "`copyto!` of a tile of $(prod(From)) elements to one of $(prod(To))" :
        What === :reshape ? "a tile of $From has $(prod(From)) elements, and one of $To has $(prod(To))" :
        "a broadcast that gives a tile of $From is stored in one of $To"
    return problem_code(message)
end

# copyto!(dest::Tile, src::Tile) -> dest
#
# Copy the elements of `src` to `dest`, a tile of as many elements of the same
# type, a vector at a time. Discouraged in a kernel, as all that changes a
# tile in place is.
@inline function Base.copyto!(dest::Tile{T}, src::Tile{T}) where {T}
    n = length(dest)
    length(src) == n || size_problem(Val(:copyto!), Val(size(src)), Val(size(dest)))
    copy_whole!(tile_view(Tile{T, Tuple{n}}, dest, 0), tile_view(Tile{T, Tuple{n}}, src, 0))
    return dest
end
# Four vectors in each iteration where the elements are a multiple of that: a
# core starts the next load while one is on its way, and a loop of one vector
# an iteration waits for each (11 cycles a vector, measured, against 3).
@inline function copy_whole!(dest::Tile{T, Tuple{n}}, src::Tile{T, Tuple{n}}) where {T, n}
    L = copy_lanes(T)
    if n % 4L == 0
        for i in 1:4L:n
            a, b = vload(Vec{L, T}, src, i), vload(Vec{L, T}, src, i + L)
            c, d = vload(Vec{L, T}, src, i + 2L), vload(Vec{L, T}, src, i + 3L)
            vstore!(a, dest, i)
            vstore!(b, dest, i + L)
            vstore!(c, dest, i + 2L)
            vstore!(d, dest, i + 3L)
        end
    else
        copy_elements!(dest, 0, src, 0, n)
    end
    return nothing
end

# Copy the matrix `value` into the part of `dest` that starts at element
# `offset` (0-based) of it: an `nt.insert` of a part that is not contiguous,
# with vectors of `L` elements, or an element at a time (see `part_lanes`). The choice is
# made when the kernel is compiled: a core has no branch around a loop here.
@inline function copy_part!(dest::Tile{T, Tuple{M, N}}, value::Tile{T, Tuple{U, V}}, offset::Int, ::Val{L}) where {T, M, N, U, V, L}
    flat, from = tile_view(Tile{T, Tuple{M * N}}, dest, 0), tile_view(Tile{T, Tuple{U * V}}, value, 0)
    if V % 4 == 0
        # Four columns in each iteration, as `copy_whole!` has four vectors.
        for j in 1:4:V, i in 1:L:U
            at, to = (j - 1) * U + i, offset + (j - 1) * M + i
            a, b = vload(Vec{L, T}, from, at), vload(Vec{L, T}, from, at + U)
            c, d = vload(Vec{L, T}, from, at + 2U), vload(Vec{L, T}, from, at + 3U)
            vstore!(a, flat, to)
            vstore!(b, flat, to + M)
            vstore!(c, flat, to + 2M)
            vstore!(d, flat, to + 3M)
        end
    else
        for j in 1:V, i in 1:L:U
            vstore!(vload(Vec{L, T}, from, (j - 1) * U + i), flat, offset + (j - 1) * M + i)
        end
    end
    return dest
end
@inline function copy_part!(dest::Tile{T, Tuple{M, N}}, value::Tile{T, Tuple{U, V}}, offset::Int, ::Val{1}) where {T, M, N, U, V}
    flat, from = tile_view(Tile{T, Tuple{M * N}}, dest, 0), tile_view(Tile{T, Tuple{U * V}}, value, 0)
    for j in 1:V, i in 1:U
        flat[offset + (j - 1) * M + i] = from[(j - 1) * U + i]
    end
    return dest
end
@inline copy_part!(dest::Tile, value::Tile, offset::Int, ::Val) =
    kernel_problem("an `nt.insert` of a part that is not contiguous is of a matrix")
# Copy `n` elements, a constant, from element `from` of `src` on to element `to`
# of `dest` on, both 0-based: vectors where both start at a multiple of a vector.
@inline function copy_elements!(dest::Tile{T, Tuple{D}}, to::Int, src::Tile{T, Tuple{S}}, from::Int, n::Int) where {T, D, S}
    L = copy_lanes(T)
    if n % L == 0 && to % L == 0 && from % L == 0
        for i in 1:L:n
            vstore!(vload(Vec{L, T}, src, from + i), dest, to + i)
        end
    else
        for i in 1:n
            dest[to + i] = src[from + i]
        end
    end
    return nothing
end

"""
    nt.extract(tile, index, shape) -> Tile
    nt.extract(tile, Val(index), Val(shape)) -> Tile
    nt.extract(tile, index, shape; step) -> part of a tile

The part of `tile` of the constant `shape` at `index`, as in cuTile.jl: in
every dimension, `tile` is divided into parts of `shape[d]` elements that do
not overlap, and `index[d]` picks one of them, from 1, so the part starts
after `(index[d] - 1) * shape[d]` elements. The result is a tile of its own:
what is done to it does not change `tile`. A core keeps it where it is in the
memory of `tile`, and copies nothing for it, where `tile` is not changed
while the part is used.

Beyond cuTile.jl, which takes a constant `index` and a `shape` that divides
the size of `tile`, `index` may be computed, and `shape` need not divide
`tile` if the part lies within it. A computed index is a sum of constant
multiples of `nt.bid`s, loop counters and values known when the launch
starts, or an `ifelse` of such sums, and a launch checks that the part lies
within its tile for each of them; an index that depends on data otherwise is
an error, since a core has no bounds checks. A kernel that uses either extension does not run with cuTile.jl.

A part that is whole leading dimensions of `tile`, as columns of a matrix are,
is contiguous, and is a tile as any other. Another part, as the first rows of a
matrix, is an operand of `muladd` only, which reads it where it is.

    nt.extract(w, (1, 2), (64, 16))      # columns 17:32 of a tile of 64 x 32
    nt.extract(xs, (1, 1), (16, 8))      # the first 16 rows of a tile of 32 x 8
    nt.extract(sums, (1, i), (64, 16))   # columns 16i-15:16i of the sums, for a computed `i`
    nt.extract(w, (1, 1), (64, 56))      # the first 56 columns of a tile of 64 x 64

With `step`, a tuple of constants, the parts are `step[d]` elements apart in
dimension `d` in place of `shape[d]`, so they may overlap and may start at any
row, as the rows that a stencil reads above and below its own. cuTile.jl has
no such parts. Their index may be computed as above, along the rows too. A broadcast reads such a part where it is in
`tile`, whose rows are a multiple of the rows that the broadcast takes at a
time. Anything else that takes a tile takes the part too, and copies it first:
where several do, `p = copy(part)` is one copy for all of them.

The copy is a vector at a time where the rows of the part are a multiple of 16
bytes and those of `tile` a multiple of 64 bytes, or both a multiple of 16
elements. Most other parts are copied an element at a time, 8 to 10 cycles each,
which [`nt.report`](@ref) says.

    nt.extract(t, (2, 1), (64, 16); step = (1, 16))   # rows 2:65 of a tile of 68 x 16
    nt.extract(t, (1, c), (64, 8); step = (64, 1))    # columns c:c+7, for a computed `c`
"""
@inline function extract(
        t::Tile{T, D}, index::NTuple{N, Integer}, shape::NTuple{N, Integer}; step::Union{Nothing, Tuple} = nothing,
    ) where {T, D, N}
    step === nothing || return window(t, map(Int, index), map(Int, shape), map(Int, step))
    dims = size(t)
    check_part(Val(:extract), Val(dims), Val(map(Int, shape)), Val(N))
    return tile_extract(Tile{T, Tuple{map(Int, shape)...}}, t, padded_index(index, Val(length(dims)))...)
end
@inline extract(t, ::Val{Index}, ::Val{Shape}) where {Index, Shape} = extract(t, Index, Shape)

# Whether a part of `shape` of a tile of `dims` is contiguous: whole leading
# dimensions, a part of the next and one of each after it.
@inline contiguous(::Tuple{}, ::Tuple) = true
@inline contiguous(shape::Tuple, dims::Tuple) =
    first(shape) == first(dims) ? contiguous(Base.tail(shape), Base.tail(dims)) : all(==(1), Base.tail(shape))

# Whether a tile of `dims` has a part of `shape`. A part has one of each dimension that `shape` leaves out.
@inline is_part(::Tuple{}, ::Tuple) = true
@inline is_part(shape::Tuple, dims::Tuple) = !isempty(dims) && 1 <= first(shape) <= first(dims) && is_part(Base.tail(shape), Base.tail(dims))

# Whether `N` indices are enough for a tile of `dims`: those left out are of dimensions of size 1.
@inline is_index(::Val{N}, dims::Tuple) where {N} = N <= length(dims) && all(==(1), dims[(N + 1):end])

# Tells a kernel what is wrong with a part of `Shape`, at an index of `N` numbers, of a tile of `Dims`.
@generated function check_part(::Val{What}, ::Val{Dims}, ::Val{Shape}, ::Val{N}) where {What, Dims, Shape, N}
    of = What === :insert ? "`nt.insert` into" : What === :step ? "`nt.extract` with a `step` of" : "`nt.extract` of"
    message = if !is_index(Val(N), Dims)
        "$of a tile of $Dims has an index for each dimension, or for all but the last ones of size 1, not $N"
    elseif !is_part(Shape, Dims)
        "$of a tile of $Dims takes a part of no more than that, not $Shape"
    elseif What === :step && !contiguous(Base.tail(Shape), Base.tail(Dims))
        "$of a tile of $Dims takes columns that follow each other, not a part of $Shape: after \
        the first dimension but the rows of which it has not all, take one of each"
    else
        return nothing
    end
    return problem_code(message)
end

# `index` with a 1 for each of the `N` dimensions that it leaves out, as an index of an array may leave
# out dimensions of size 1.
@inline padded_index(index::Tuple, ::Val{N}) where {N} = ntuple(d -> d <= length(index) ? Int(index[d]) : 1, Val(N))

# The size of a part of the tile `S` that has the type `T`, in each dimension of `S`.
part_size(@nospecialize(T), @nospecialize(S)) = Int[d <= ndims(T) ? size(T)[d] : 1 for d in 1:ndims(S)]

# A part of the type `T` of the tile `S` as a matrix, whose columns are of `rows`, or of the most rows
# that are in one piece: the size of it, and the elements from one of its columns to the next in the
# memory of `S`. `nothing` if its columns are not at one distance.
function part_matrix(@nospecialize(T), @nospecialize(S), rows::Union{Nothing, Int} = nothing)
    shape, dims = (part_size(T, S)...,), size(S)
    for k in eachindex(dims)
        U = prod(shape[1:k])
        if U == something(rows, U) && (rows !== nothing || shape[k] != dims[k] || k == length(dims))
            contiguous(shape[(k + 1):end], dims[(k + 1):end]) || return nothing
            return (; size = (U, prod(shape[(k + 1):end])), stride = prod(dims[1:k]))
        end
        shape[k] == dims[k] || return nothing
    end
    return nothing
end

"""
    nt.insert(tile, index, value) -> Tile
    nt.insert(tile, Val(index), value) -> Tile

`tile` with its part at `index` replaced by `value`, a tile of the shape of the
part, as in cuTile.jl: the part that [`nt.extract`](@ref)`(tile, index,
size(value))` is. `value` may also be a number, for the element at `index`.
`index` may be computed, as for [`nt.extract`](@ref), and a launch checks
that the part lies within `tile`. Beyond cuTile.jl, the shape of `value` need
not divide `tile` if the part lies within it. The result is a new tile: `tile` is left as it is. A
core computes it in the memory of `tile` where nothing uses `tile`
afterwards, and where `value` is computed in that part, as in

    sums = nt.insert(sums, (1, j), muladd(a, b, nt.extract(sums, (1, j), (M, N))))

nothing is copied at all. Some of the rows of `tile` are copied in vectors if
they and the rows of `tile` are multiples of 16 bytes, 8 of `BFloat16`, or if they
are the first ones, the columns of `tile` are multiples of 64 bytes and `value` is one of
16 bytes, as in `nt.insert(zeros(BFloat16, 32, 28), (1, 1), t)` for a `t` of 28 x 28, and
otherwise an element at a time, 8 to 10 cycles each, which [`nt.report`](@ref) says.
"""
@inline function insert(t::Tile{T}, index::NTuple{N, Integer}, value::Tile{T}) where {T, N}
    check_part(Val(:insert), Val(size(t)), Val(size(value)), Val(N))
    return tile_insert(t, value, padded_index(index, Val(ndims(t)))...)
end
@inline insert(t::Tile, ::Val{Index}, value::Tile) where {Index} = insert(t, Index, value)
@inline insert(t::Tile{T}, index::NTuple{N, Integer}, x::Number) where {T, N} =
    insert(t, index, filled_tile(Tile{T, Tuple{ntuple(_ -> 1, Val(N))...}}, T(x)))
@inline insert(t::Tile{T}, index::Tuple, value::Tile{S}) where {T, S} =
    kernel_problem("`nt.insert` of a tile of $S into one of $T: a part has the element type of its tile")

# reshape(tile, dims...) -> Tile
#
# The elements of `tile` as a tile of the constant size `dims`, without a copy:
# the same memory, as `reshape` of an array is.
@inline function Base.reshape(t::Tile{T}, dims::Vararg{Int, N}) where {T, N}
    prod(dims) == length(t) || size_problem(Val(:reshape), Val(size(t)), Val(dims))
    return tile_view(Tile{T, Tuple{dims...}}, t, 0)
end
# One dimension may be `:`, as for an array.
@inline function Base.reshape(t::Tile, dims::Union{Int, Colon}...)
    rest = prod(d -> d isa Colon ? 1 : d, dims)
    return reshape(t, map(d -> d isa Colon ? length(t) ÷ rest : d, dims)...)
end
@inline Base.reshape(t::Tile, dims::Tuple{Vararg{Union{Int, Colon}}}) = reshape(t, dims...)

# mul!(c::Tile, a::Tile, b::Tile, true, true) -> c
#
# Add `a * b` to `c`, in place: the core's multiply-accumulate, with the
# meaning of `LinearAlgebra.mul!(C, A, B, α, β)` for `α` and `β` of `true`.
# `a` and `b` are matrices of `BFloat16`, `M x K` and `K x N`, and `c` is
# `M x N` of `Float32`, with `M` a multiple of 16. With three arguments, `c`
# is set to `a * b`. Discouraged in a kernel, as all that changes a tile in
# place is: `c = muladd(a, b, c)` costs the same where `c` is not used
# afterwards.
@inline function LinearAlgebra.mul!(
        c::Tile{Float32, Tuple{M, N}}, a::Tile{BFloat16, Tuple{M, K}}, b::Tile{BFloat16, Tuple{K, N}}, α::Bool, β::Bool,
    ) where {M, K, N}
    (α && β) || kernel_problem(MUL_PROBLEM)
    mac_columns!(
        tile_view(Tile{BFloat16, Tuple{M, K, 1}}, a, 0), tile_view(Tile{BFloat16, Tuple{K, N, 1}}, b, 0),
        tile_view(Tile{Float32, Tuple{M, N, 1}}, c, 0), Val(M), Val(1),
    )
    return c
end
# A vector is a matrix of one column.
@inline function LinearAlgebra.mul!(
        c::Tile{Float32, Tuple{M}}, a::Tile{BFloat16, Tuple{M, K}}, x::Tile{BFloat16, Tuple{K}}, α::Bool, β::Bool,
    ) where {M, K}
    mul!(reshape(c, M, 1), a, reshape(x, K, 1), α, β)
    return c
end
@inline LinearAlgebra.mul!(c::Tile, a::Tile, b::Tile) = mul!(fill!(c, zero(eltype(c))), a, b, true, true)
@inline LinearAlgebra.mul!(c::Tile, a::Tile, b::Tile, α, β) = factors_problem(a, b, MUL_PROBLEM)

const MUL_PROBLEM = "`mul!(c, a, b)` sets a tile to the product of two, and `mul!(c, a, b, true, true)` adds the \
    product to it: `a` and `b` are matrices of `BFloat16`, `M x K` and `K x N`, and `c` is one of `Float32`, \
    `M x N`, with `M` a multiple of 16. `b` may be a vector of `K`, and `c` is then one of `M`"

# muladd(a::Tile, b::Tile, c::Tile) -> Tile
#
# `a * b + c` for tiles that are matrices, as a new tile: `c` is not changed.
# The types are those of `mul!`. It is the operation `nputile.mac`, and a core
# computes the sum in the memory of `c` where the kernel does not use `c`
# afterwards, as in `acc = muladd(a, b, acc)`, and in a part of a tile where
# it is inserted there (see `nt.insert`). `b` may be the first rows of a
# tile, `nt.extract(xs, (1, 1), (U, N))`, which is not contiguous: such a part
# is an operand of `muladd` only.
@inline Base.muladd(
    a::Tile{BFloat16, Tuple{M, K}}, b::Tile{BFloat16, Tuple{K, N}}, c::Tile{Float32, Tuple{M, N}},
) where {M, K, N} = tile_mac(a, b, tile_copy(c), Val(nothing))
@inline Base.muladd(
    a::Tile{BFloat16, Tuple{M, K}}, x::Tile{BFloat16, Tuple{K}}, c::Tile{Float32, Tuple{M}},
) where {M, K} = tile_mac(a, x, tile_copy(c), Val(nothing))
@inline Base.muladd(a::Tile, b::Tile, c::Tile) = factors_problem(a, b, MULADD_PROBLEM)
# The error of a product that has no method for its factors, `problem` or what is wrong with one of them.
@inline factors_problem(a, b, problem) = kernel_problem(problem)
const MULADD_PROBLEM = "`muladd` of tiles takes matrices of `BFloat16`, `M x K` and `K x N`, and adds their product to one of \
    `Float32`, `M x N`, with `M` a multiple of 16. The second may be a vector of `K`, and the sum is then one of `M`. \
    Either may be in low precision: microfloats, or a tile of a `QuantizedMatrix`"

"""
    mac_code!(c, a, b, work..., Val(coded), Val(U)) -> c
    mac_code!(c, a, b, Val(nothing), Val(U), Val(true)) -> c

The code of `nputile.mac` (see `tile_mac`): `c += a * b[1:U, :]` in the
memory of `c`, for the first `U` rows of `b`, all of them or the part that the
product was given. `coded` is what `a` is the codes of, or `nothing`. `work`
are the tiles that `mac_work` asks for.
"""
@inline mac_code!(
    c::Tile{Float32, Tuple{M, N}}, a::Tile{BFloat16, Tuple{M, U}}, b::Tile{BFloat16, Tuple{K, N}}, ::Val{nothing}, ::Val{U},
) where {M, U, K, N} = mac_part!(c, a, b, 0, Val(U))
@inline mac_code!(
    c::Tile{Float32, Tuple{M, N}}, a::Tile{BFloat16, Tuple{M, U}}, b::Tile{BFloat16, Tuple{K, N}}, ::Val{nothing}, ::Val{U}, fresh::Val,
) where {M, U, K, N} = mac_part!(c, a, b, 0, Val(U), fresh)
@inline function mac_code!(c::Tile{Float32, Tuple{M}}, a::Tile, x::Tile{BFloat16, Tuple{K}}, rest::Vararg{Any, R}) where {M, K, R}
    mac_code!(reshape(c, M, 1), a, reshape(x, K, 1), rest...)
    return c
end

"""
    mac_work(C, A, B, Val(coded), Val(U)) -> Tuple

The types of the tiles that `mac_code!` works in for sums of type `C`, the
factors `A` and `B` and `coded` and `U` as it takes them: a core has them in
its memory while the product runs.
"""
mac_work(C::Type, A::Type, B::Type, ::Val, ::Val) = ()

# The code of `mac_part!` for `count` blocks of `rows` rows from row `top` on (from 0), in
# vectors of `lanes`. A loop has two steps in every iteration, but for
# one with four sums of two or more vectors of 32 lanes: more gains nothing there.
function mac_blocks(M::Int, N::Int, K::Int, U::Int; top::Int, count::Int, rows::Int, lanes::Int, fresh::Bool = false)
    vectors = rows ÷ lanes
    V(T) = :(Vec{$lanes, $T})
    sum(j, v) = Symbol(:sum_, j, :_, v)
    # The products of the step `k` after the place that the loop is at.
    step(J, k) = Any[
        (:($(Symbol(:x_, j)) = $(V(Float32))($(V(BFloat16))(bs[ib + $(k + K * j)]))) for j in 0:(J - 1))...,
        (:($(Symbol(:w_, v)) = $(V(Float32))(vload($(V(BFloat16)), stepped(pa, $(M * k + lanes * v))))) for v in 0:(vectors - 1))...,
        (:($(sum(j, v)) = muladd($(Symbol(:w_, v)), $(Symbol(:x_, j)), $(sum(j, v)))) for j in 0:(J - 1) for v in 0:(vectors - 1))...,
    ]
    # The sums of the next `J` columns, which `pc` is at the first of, and `at` at that of `b`.
    function columns(J)
        steps = (vectors * J < 4 || vectors == 1 || lanes == 16) && U > 1 ? 2 : 1
        place(j, v) = :(stepped(pc, $(M * j + lanes * v)))
        return quote
            $((:($(sum(j, v)) = $(fresh ? :(zero($(V(Float32)))) : :(vload($(V(Float32)), $(place(j, v)))))) for j in 0:(J - 1) for v in 0:(vectors - 1))...)
            pa, ib = cursor(as, base), at
            $(
                turns(
                    U ÷ steps, quote
                        $((x for k in 0:(steps - 1) for x in step(J, k))...)
                        pa, ib = stepped(pa, $(M * steps)), ib + $steps
                    end
                )
            )
            $((U % steps == 0 ? () : step(J, 0))...)
            $((:(vstore!($(sum(j, v)), $(place(j, v)))) for j in 0:(J - 1) for v in 0:(vectors - 1))...)
            pc, at = stepped(pc, $(M * J)), at + $(K * J)
        end
    end
    together = min(N, vectors == 1 ? 4 : vectors == 2 ? 2 : 1)
    block = quote
        pc, at = cursor(cs, base), first + 1
        $(turns(N ÷ together, columns(together)))
        $(N % together == 0 ? nothing : turns(N % together, columns(1)))
    end
    count == 1 && return :(base = $top; $block)
    return :(
        for base in $top:$rows:$(top + rows * (count - 1))
            $block
        end
    )
end

# `body` as often as `n` says: a loop of one turn is more code than its body.
function turns(n::Int, body::Expr)
    n == 1 && return body
    return quote
        for _ in 1:$n
            $body
        end
    end
end

"""
    mac_part!(c, a, b, first, Val(U), Val(fresh)) -> c

`c += a[:, 1:U] * b[(first + 1):(first + U), :]` for tiles of `BFloat16` and
sums of `Float32`. A core multiplies and adds up to 32 lanes a cycle, and an
addition takes several, so the loop has several sums of 32 lanes under way:
those of two columns for blocks of 64 rows, of four columns for 32 rows, and
of up to 128 rows where there is one column. It reads `a` through a cursor
(see [`Cursor`](@ref)). With tiles of 64 columns that is 29 products a cycle as
measured for 64 rows, 25 for 32 rows and 9 for 16; with subscripts and 16
lanes it is 12, 7 and 4. Rows that are not a multiple of 32 take 16 lanes,
which is 9 to 11 products a cycle. With `fresh`, the sums start at zero, whatever `c`
holds.
"""
@inline mac_part!(c::Tile, a::Tile, b::Tile, first::Int, u::Val) = mac_part!(c, a, b, first, u, Val(false))
@generated function mac_part!(
        c::Tile{Float32, Tuple{M, N}}, a::Tile{BFloat16, Tuple{M, C}}, b::Tile{BFloat16, Tuple{K, N}}, first::Int, ::Val{U}, ::Val{Fresh},
    ) where {M, N, C, K, U, Fresh}
    parts = Any[]
    top = 0
    # A load of 32 lanes starts at a multiple of 64 bytes, so all columns of `a` have to.
    shapes = M % 32 != 0 ? ((64, 16), (32, 16), (16, 16)) :
        N == 1 ? ((128, 32), (96, 32), (64, 32), (32, 32)) : ((64, 32), (32, 32))
    for (rows, lanes) in shapes
        count = (M - top) ÷ rows
        count == 0 && continue
        push!(parts, mac_blocks(M, N, K, U; top, count, rows, lanes, fresh = Fresh))
        top += count * rows
    end
    return quote
        Base.@_inline_meta
        as = tile_view(Tile{BFloat16, Tuple{$(M * C)}}, a, 0)
        bs = tile_view(Tile{BFloat16, Tuple{$(K * N)}}, b, 0)
        cs = tile_view(Tile{Float32, Tuple{$(M * N)}}, c, 0)
        $(parts...)
        return c
    end
end

# a::Tile * b::Tile -> Tile
#
# The product of a matrix of `BFloat16` and a matrix or a vector of `BFloat16`,
# as one of `BFloat16`: the sum is made in `Float32` and converted, as in
# cuTile.jl. `muladd` gives the sum as it is.
@inline Base.:*(a::Tile{BFloat16, Tuple{M, K}}, b::Tile{BFloat16, Tuple{K, N}}) where {M, K, N} =
    BFloat16.(tile_mac(a, b, filled_tile(Tile{Float32, Tuple{M, N}}, 0.0f0), Val(nothing)))
@inline Base.:*(a::Tile{BFloat16, Tuple{M, K}}, x::Tile{BFloat16, Tuple{K}}) where {M, K} =
    BFloat16.(tile_mac(a, x, filled_tile(Tile{Float32, Tuple{M}}, 0.0f0), Val(nothing)))
@inline Base.:*(a::Tile, b::Tile) = factors_problem(
    a, b,
    "`a * b` of tiles is the product of a matrix of `BFloat16`, `M x K` with `M` a multiple of 16, and a matrix \
    of `K x N` or a vector of `K` of `BFloat16`. The product of the elements is `a .* b`"
)

# a + b, a - b, -a, t * s, s * t, t / s, map(f, tiles...) -> Tile
#
# What cuTile.jl has without a dot: the sum and the difference of two tiles of
# one type and shape, a tile of floats times and over a number, and `map` over
# tiles of one shape. Each is the broadcast it is written as here. `-a` is
# `0 - a`, which for a zero is a positive one.
@inline Base.:+(a::Tile{T, D}, b::Tile{T, D}) where {T, D} = a .+ b
@inline Base.:-(a::Tile{T, D}, b::Tile{T, D}) where {T, D} = a .- b
@inline Base.:-(a::Tile) = negated.(a)
@inline Base.:*(a::Tile{<:AbstractFloat}, s::Number) = a .* s
@inline Base.:*(s::Number, a::Tile{<:AbstractFloat}) = s .* a
@inline Base.:/(a::Tile{<:AbstractFloat}, s::Number) = a ./ s
@inline Base.:+(a::Tile, b::Tile) = kernel_problem(SUM_PROBLEM)
@inline Base.:-(a::Tile, b::Tile) = kernel_problem(SUM_PROBLEM)
const SUM_PROBLEM = "`a + b` and `a - b` take two tiles of one element type and shape. A broadcast, `a .+ b`, \
    takes tiles of one column and of one row too"
@inline negated(x::Vec) = zero(x) - x
@inline Base.map(f::F, a::Tile{<:Any, D}, rest::Tile{<:Any, D}...) where {F, D} =
    copy(Base.Broadcast.Broadcasted{TileStyle}(f, (a, rest...)))
@inline Base.map(f, a::Tile, rest::Tile...) = kernel_problem("`map` over tiles takes tiles of one shape")

"""
    nt.rsqrt(x)

`1 / sqrt(x)` of the elements of a tile of `Float32`, in a broadcast:
`nt.rsqrt.(t)`. The name is cuTile.jl's.
"""
@inline rsqrt(x) = inverse_sqrt(x)

# --- broadcasting -----------------------------------------------------------------------
#
# A dotted expression over tiles is one loop over the vectors of the result: the
# functions are applied to `Vec`s of 16 lanes, as under `@fuse`. An operand is a
# tile of the result's shape, a tile of one column (a value per row, as a bias
# is), a tile of one row (a value per column, as a reduction over columns is),
# or a number, which takes the element type of a tile (see `ruled`).

struct TileStyle <: Base.Broadcast.BroadcastStyle end
Base.Broadcast.BroadcastStyle(::Type{<:Tile}) = TileStyle()
Base.Broadcast.BroadcastStyle(s::TileStyle, ::Base.Broadcast.DefaultArrayStyle{0}) = s
Base.Broadcast.BroadcastStyle(s::TileStyle, ::TileStyle) = s
# The shapes are checked where the loop of a broadcast is made, which says what is wrong with them.
@inline Base.Broadcast.instantiate(bc::Base.Broadcast.Broadcasted{TileStyle}) = bc
Base.Broadcast.broadcastable(t::Tile) = t

# `T.(x)` converts the elements, which for a vector is `convert_elements`.
struct ConvertTo{T} end
@inline (::ConvertTo{T})(x::Vec) where {T} = convert_elements(T, x)
@inline (::ConvertTo{T})(x::Number) where {T} = convert(T, x)
@inline Base.Broadcast.broadcasted(::TileStyle, ::Type{T}, x) where {T} =
    Base.Broadcast.Broadcasted{TileStyle}(ConvertTo{T}(), (x,))

# `shift_round_saturate.(T, x, shift)`, whose first argument is no operand.
struct RoundTo{T} end
@inline (::RoundTo{T})(x, shift::Integer) where {T} = shift_round_saturate(T, x, constant_shift(shift))

# constant_shift(shift) -> Int32
#
# The `shift` of a `shift_round_saturate` of tiles, which is a constant from 0 to 31:
# another one is an error when the kernel is compiled.
@intrinsic constant_shift(shift::T)::Int32 where {T <: Integer}
@inline Base.Broadcast.broadcasted(::TileStyle, ::typeof(shift_round_saturate), ::Base.RefValue{Type{T}}, x, shift) where {T} =
    Base.Broadcast.Broadcasted{TileStyle}(RoundTo{T}(), (x, shift))

# convert(Tile{T}, tile) -> Tile
#
# The elements of `tile` converted to `T`, as `T.(tile)`: cuTile.jl's spelling.
@inline Base.convert(::Type{Tile{T}}, t::Tile{T}) where {T} = t
@inline Base.convert(::Type{Tile{T}}, t::Tile) where {T} = T.(t)

# --- numbers in a broadcast ---------------------------------------------------------------
#
# cuTile.jl's rule: a number among the operands of a function is converted to
# the element type of the first tile among them that is of its kind (floats,
# integers, `Bool`), so that a literal does not widen a tile: `t .* 2.5` of a
# tile of `Float32` is one of `Float32`, and `t .* 2.0f0` of a tile of
# `BFloat16` one of `BFloat16`. The rule applies to each function of a nested
# expression by itself, and what a function inside it gives counts as a tile.

# A number that the rule converts to or from a `BFloat16`, which a core
# converts as a vector only: the lanes of the operand are `x` converted to `U`.
struct Splat{U, T}
    x::T
end

# What the function of a broadcast is applied to for an operand: the lanes
# of a tile, and anything else as it is.
@inline lanes_of(x) = lanes_of(x, Val(TILE_LANES))
@inline lanes_of(::Tile{T}, ::Val{L}) where {T, L} = Vec{L, T}
@inline lanes_of(::Splat{U}, ::Val{L}) where {U, L} = Vec{L, U}
@inline lanes_of(x, ::Val) = typeof(x)
# What Julia wraps so that it is not broadcast over: of `t .^ 2`, the function
# `^` and the exponent as a `Val`, which `Base.literal_pow` takes.
@inline lanes_of(x::Base.RefValue, ::Val) = typeof(x[])

# The element type of an operand that is a tile, and `Nothing` of any other.
@inline tile_eltype(::Tile{T}) where {T} = T
@inline tile_eltype(x) = Nothing
vec_eltype(::Type{Vec{N, T}}) where {N, T} = T
vec_eltype(@nospecialize(V)) = Nothing

same_kind(::Type{T}, ::Type{U}) where {T, U} = (T <: AbstractFloat && U <: AbstractFloat) ||
    (T <: Integer && T !== Bool && U <: Integer && U !== Bool) || (T === Bool && U === Bool)

# The type the rule gives a number of `T` among operands of these element types.
ruled_type(::Type{T}) where {T} = T
ruled_type(::Type{T}, ::Type{U}, rest::Type...) where {T, U} = same_kind(T, U) ? U : ruled_type(T, rest...)

@inline ruled_scalar(x, ::Tuple) = x
@inline ruled_scalar(x::Number, eltypes::Tuple) = scalar_as(ruled_type(typeof(x), eltypes...), x)
@inline scalar_as(::Type{T}, x::T) where {T} = x
@inline scalar_as(::Type{U}, x) where {U} = convert(U, x)
# A core cannot throw, so an integer that is computed, as from `nt.bid`, keeps its low bits. A
# constant is no different here, so one that does not fit is not found either.
@inline scalar_as(::Type{U}, x::Int64) where {U <: CoreInteger} = x % U
@inline scalar_as(::Type{U}, x::Int32) where {U <: Union{Int8, UInt8, Int16, UInt16, UInt32}} = x % U
@inline scalar_as(::Type{BFloat16}, x::Float32) = Splat{BFloat16, Float32}(x)
@inline scalar_as(::Type{BFloat16}, x::Float64) = Splat{BFloat16, Float32}(Float32(x))
@inline scalar_as(::Type{Float32}, x::BFloat16) = Splat{Float32, BFloat16}(x)

# The operands `args` of the function `f`, whose element types as tiles are
# `eltypes`, with the numbers converted. These functions keep their numbers as written:
#
# - the shifts and `shift_round_saturate`, whose count does not type the result,
# - `copysign` and `flipsign`, which take only the sign of their second operand,
# - `oftype`, for the number that it converts to.
const UNRULED = Union{typeof(<<), typeof(>>), typeof(>>>), typeof(copysign), typeof(flipsign), RoundTo}
@inline ruled_args(f, args::Tuple, eltypes::Tuple) = map(x -> ruled_scalar(x, eltypes), args)
@inline ruled_args(::UNRULED, args::Tuple{Any, Any}, ::Tuple) = args
@inline ruled_args(::typeof(oftype), args::Tuple{Number, Any}, ::Tuple) = args

# ruled(bc) -> Broadcasted
#
# A broadcast with the numbers of each of its functions converted by the
# rule. A part of the expression that has numbers only is computed first. A
# function that has no method for the lanes of its operands is a problem of
# the kernel that names it.
@generated ruled(bc::Base.Broadcast.Broadcasted{TileStyle}) = ruled_code(bc)

# broadcast_lanes(bc) -> Val
#
# The rows of a column that a broadcast computes at a time: as many lanes as
# fill a vector register with the widest element type of the expression, so
# 64 of `Int8`, 32 of `Int16` and of `BFloat16`, and 16 of the others. The
# operands, what every function of the expression gives, and the type that a
# number is converted to count. It is $TILE_LANES if the rows of the result
# are no multiple of more, or if a function has a method for `Vec`s of
# $TILE_LANES lanes only.
@generated broadcast_lanes(bc::Base.Broadcast.Broadcasted{TileStyle}) = ruled_code(bc; lanes = true)

# The lanes of a broadcast to `M` rows over values and element types `xs`.
@generated function widest_lanes(::Val{M}, xs::Vararg{Any, A}) where {M, A}
    bits, rows = 0, M
    for X in xs
        types = X <: Union{Tile, Window} ? (eltype(X),) : X <: Splat ? (X.parameters[1],) :
            (X <: Type && X isa DataType && !isempty(X.parameters)) ? (X.parameters[1],) : ()
        # A window is read where it is in its tile, whose rows count too.
        X <: Window && (rows = gcd(rows, X.parameters[3]))
        for T in types
            (T isa DataType && isbitstype(T) && T <: Number) && (bits = max(bits, 8 * sizeof(T)))
        end
    end
    for L in (64, 32)
        bits > 0 && L * bits <= 512 && rows % L == 0 && return :(Val($L))
    end
    return :(Val(TILE_LANES))
end

# Whether `V`, what a function gives for vectors of `L` lanes, is such a
# vector of `E`, as it is for vectors of $TILE_LANES.
same_lanes(@nospecialize(V), ::Val{L}, @nospecialize(E)) where {L} = V !== Union{} && V <: Vec{L} && vec_eltype(V) === E

# The code of `ruled` for a broadcast of type `BC`: a line for every function
# of the expression, the innermost first, so that inference follows no
# recursion.
function ruled_code(@nospecialize(BC); lanes::Bool = false)
    code = Expr(:block)
    # For the lanes: the types of the tiles, what types the lanes depend on,
    # and the functions with their operands, the innermost first.
    tiles, widths, applied = Any[], Any[], Any[]
    names = 0
    name(prefix) = Symbol(prefix, names += 1)
    operands(@nospecialize(X)) = X.parameters[4].parameters
    # The value of a part of the expression that has numbers only.
    function scalar(@nospecialize(X), at)
        X <: Base.RefValue && return :($at[])
        X <: Base.Broadcast.Broadcasted || return at
        return :($at.f($((scalar(Y, :($at.args[$i])) for (i, Y) in enumerate(operands(X)))...)))
    end
    # The variables of the broadcast, of the element type and of the lanes of
    # the function at `at`.
    function node(@nospecialize(X), at)
        values, eltypes, nested, wide = Any[], Any[], Any[], Any[]
        for (i, Y) in enumerate(operands(X))
            y = :($at.args[$i])
            if Y <: Base.Broadcast.Broadcasted{TileStyle}
                b, E, V, W = node(Y, y)
                push!(values, b); push!(eltypes, E); push!(nested, V); push!(wide, W)
            else
                v = name(:x)
                Y <: Union{Tile, Window} && push!(tiles, Y)
                push!(code.args, :($v = $(Y <: Base.Broadcast.Broadcasted ? scalar(Y, y) : y)))
                push!(values, v); push!(eltypes, :(tile_eltype($v))); push!(nested, nothing); push!(wide, nothing)
            end
        end
        f, args, operand_lanes, V, b, E, W = name(:f), name(:args), name(:lanes), name(:V), name(:b), name(:E), name(:W)
        lane(i) = nested[i] === nothing ? :(lanes_of($args[$i])) : nested[i]
        append!(
            code.args, (
                :($f = $at.f),
                :($args = ruled_args($f, ($(values...),), ($(eltypes...),))),
                :($operand_lanes = ($(map(lane, eachindex(values))...),)),
                :($V = Base.promote_op($f, $operand_lanes...)),
                :($V === Union{} && return $(lanes ? :(Val(TILE_LANES)) : :(no_lanes($f, $operand_lanes...)))),
                :($b = Base.Broadcast.Broadcasted{TileStyle}($f, $args)),
                :($E = vec_eltype($V)),
            )
        )
        append!(widths, (:($args[$i]) for i in eachindex(values) if nested[i] === nothing))
        push!(widths, E)
        push!(applied, (; f, args, wide, E, W))
        return b, E, V, W
    end
    top = node(BC, :bc)
    lanes || (push!(code.args, :(return $(top[1]))); return code)
    # The rows of the result, if the tiles broadcast: `broadcast_loop` reports
    # those that do not.
    shape = broadcast_matrix(tiles)
    M = shape isa String ? 0 : first(shape)
    l = name(:l)
    push!(code.args, :($l = widest_lanes(Val($M), $(widths...))))
    for a in applied
        operand(i) = a.wide[i] === nothing ? :(lanes_of($(a.args)[$i], $l)) : a.wide[i]
        push!(code.args, :($(a.W) = Base.promote_op($(a.f), $(map(operand, eachindex(a.wide))...))))
        push!(code.args, :(same_lanes($(a.W), $l, $(a.E)) || return Val(TILE_LANES)))
    end
    push!(code.args, :(return $l))
    return code
end

# The problem of a function of a broadcast that has no method for `lanes`,
# what it is applied to.
@generated no_lanes(::F, lanes::Vararg{Any, A}) where {F, A} = problem_code(no_lanes_message(F, lanes))
function no_lanes_message(@nospecialize(F), lanes)
    operand(@nospecialize(V)) = V <: Vec ? "a tile of $(eltype(V))" : "a $V"
    operands = Any[L.parameters[1] for L in lanes if !(L.parameters[1] <: Base.RefValue)]
    return "$(function_name(F)) has no method for $(join(map(operand, operands), ", ")): a function of tiles is \
        applied to `Vec`s of $TILE_LANES of their elements at a time, or of more of them that fill a vector \
        register, and has to have a method for them"
end
function_name(@nospecialize(F)) = Base.issingletontype(F) ? "`$(F.instance)`" : "a `$F`"
function_name(::Type{ConvertTo{T}}) where {T} = "the conversion to `$T`"
function_name(::Type{RoundTo{T}}) where {T} = "`shift_round_saturate` to `$T`"
function_name(::Type{typeof(Base.literal_pow)}) = "`^` with a literal exponent"

# The shape of a dimensionless or one-dimensional tile as a matrix.
matrix_shape(::Type{<:Tile{T, Tuple{M}}}) where {T, M} = (M, 1)
matrix_shape(::Type{<:Tile{T, Tuple{M, N}}}) where {T, M, N} = (M, N)

tiles_among(types) = Any[T for T in types if T <: Union{Tile, Window}]

# The shape of the result of a broadcast over arguments of these types, as a matrix, or a `String`
# that says why there is none.
function broadcast_matrix(types)
    tiles = tiles_among(types)
    if any(T -> ndims(T) > 2, tiles)
        split = split_dimensions(tiles)
        return split isa String ? split : map(prod, split)
    end
    shapes = Tuple{Int, Int}[matrix_shape(T) for T in tiles]
    isempty(shapes) && return "a broadcast over tiles has a tile among its arguments"
    M, N = maximum(first, shapes), maximum(last, shapes)
    for (m, n) in shapes
        ((m == M || m == 1) && (n == N || n == 1)) ||
            return "tiles of $(join(map(size, tiles), ", ")) do not broadcast to one shape"
    end
    return M, N
end

# The dimensions of the result of a broadcast over `tiles`, some of which have more than two, as those
# that make up a column of a matrix and those that make up its rows: each tile has all of either, or 1 in
# each, or a `String` that says that they have not. A column is as long as it can be, but for a part at a
# step, whose columns are apart.
function split_dimensions(tiles)
    n = maximum(ndims, tiles)
    shapes = [ntuple(d -> d <= ndims(T) ? size(T)[d] : 1, n) for T in tiles]
    full = ntuple(d -> maximum(s -> s[d], shapes), n)
    all(s -> all(d -> s[d] in (1, full[d]), 1:n), shapes) || return "tiles of $(join(shapes, ", ")) do not broadcast to one shape"
    alike(s, ds) = s[ds] == full[ds] || all(==(1), s[ds])
    # Without the last dimensions of size 1, which would make one column of all elements.
    longest = max(something(findlast(>(1), full), 1) - 1, 1)
    for k in (any(T -> T <: Window, tiles) ? 1 : longest):-1:1
        all(s -> alike(s, 1:k) && alike(s, (k + 1):n), shapes) && return full[1:k], full[(k + 1):n]
    end
    return "a broadcast over tiles of $(join(shapes, ", ")) repeats a tile along some of the first dimensions, or of the last ones: `reshape` them to matrices"
end

# The arguments of a broadcast, with those of more than two dimensions as matrices.
@generated function matrices(args::Vararg{Any, A}) where {A}
    tiles = tiles_among(args)
    any(T -> ndims(T) > 2, tiles) || return :args
    k = length(first(split_dimensions(tiles)))
    return Expr(
        :tuple, (
            T <: Union{Tile, Window} ? :(as_matrix(args[$i], Val($(prod(size(T)[1:min(k, end)]))))) : :(args[$i])
                for (i, T) in enumerate(args)
        )...
    )
end
@inline as_matrix(t::Tile, ::Val{M}) where {M} = reshape(t, M, length(t) ÷ M)

# Tells a kernel why a broadcast over these arguments is none of matrices.
@generated function check_dimensions(args::Vararg{Any, A}) where {A}
    shape = broadcast_matrix(args)
    return shape isa String ? problem_code(shape) : nothing
end

# The vector of `L` lanes that argument `x` of a broadcast to `M x N` has for
# the rows from `i` on of column `j`.
@inline function lanes_at(x::Tile{T, Tuple{M, N}}, ::Val{M}, ::Val{L}, i::Int, j::Int) where {T, M, N, L}
    return N == 1 ? vload(Vec{L, T}, x, i, 1) : vload(Vec{L, T}, x, i, j)
end
@inline lanes_at(x::Tile{T, Tuple{M}}, ::Val{M}, ::Val{L}, i::Int, j::Int) where {T, M, L} = vload(Vec{L, T}, x, i)
@inline lanes_at(x::Tile{T, Tuple{1, N}}, ::Val{M}, ::Val{L}, i::Int, j::Int) where {T, M, N, L} = vbroadcast(Vec{L, T}, x[1, N == 1 ? 1 : j])
@inline lanes_at(x::Tile{T, Tuple{1}}, ::Val{M}, ::Val{L}, i::Int, j::Int) where {T, M, L} = vbroadcast(Vec{L, T}, x[1])
@inline lanes_at(x::Number, ::Val, ::Val, i::Int, j::Int) = x
@inline lanes_at(x::Base.RefValue, ::Val, ::Val, i::Int, j::Int) = x[]
@inline lanes_at(s::Splat{U, T}, ::Val, ::Val{L}, i::Int, j::Int) where {U, T, L} =
    convert_elements(U, vbroadcast(Vec{L, T}, s.x))
@inline lanes_at(x, m::Val, i::Int, j::Int) = lanes_at(x, m, Val(TILE_LANES), i, j)

# The shape of the result of a broadcast over these arguments: a vector if every
# tile among them is one.
@generated function broadcast_shape(args::Vararg{Any, A}) where {A}
    M, N = broadcast_matrix(args)
    tiles = tiles_among(args)
    dims = maximum(ndims, tiles)
    return dims == 1 ? (M,) : dims == 2 ? (M, N) : ((split_dimensions(tiles)...)...,)
end

# The element type of the vectors that the function of a broadcast returns.
@inline lanes_eltype(::Type{Vec{L, T}}, ::Val{L}) where {L, T} = T
@generated function lanes_eltype(::Type{V}, ::Val{L}) where {V, L}
    message = "the function of a broadcast over tiles has to return a `Vec` of $L lanes for vectors of the elements; it returns a `$V`"
    return problem_code(message)
end

@inline flat(bc::Base.Broadcast.Broadcasted{TileStyle}) = Base.Broadcast.flatten(ruled(bc))

# The operands of a broadcast to `shape`, and the rows of it. Where no column is whole vectors
# but all elements are, as of a tile of one row, tiles of that shape are read as one column.
@inline as_columns(shape::Tuple{Int}, args::Tuple) = shape[1], args
@inline as_columns(shape::Tuple{Int, Int}, args::Tuple) =
    in_one_column(Val(shape), args...) ? (shape[1] * shape[2], map(one_column, args)) : (shape[1], args)
@generated function in_one_column(::Val{Shape}, args::Vararg{Any, A}) where {Shape, A}
    return Shape[1] % TILE_LANES != 0 && prod(Shape) % TILE_LANES == 0 &&
        all(X -> X <: Window ? false : X <: Tile ? size(X) == Shape : true, args)
end
@inline one_column(t::Tile) = reshape(t, length(t))
@inline one_column(x) = x

# A broadcast has whole vectors of rows. This is checked before any vector is
# read, so that a kernel is told this and not that a load is out of bounds.
@inline function check_rows(m::Val, args::Vararg{Any, A}) where {A}
    problem = rows_problem(m, args...)
    problem === nothing || kernel_problem(problem)
    return nothing
end
@generated rows_problem(::Val{M}, args::Vararg{Any, A}) where {M, A} = M % TILE_LANES == 0 || M == 1 ? nothing :
    "a broadcast over tiles computes $TILE_LANES rows at a time: the result has $M rows, which is no multiple of that" *
    (any(X -> X <: Window, args) ? ". `copy` a part of a tile at a `step` before the broadcast, if all its elements are a multiple of that" : "")

# The function of a broadcast with its operands, the shape of its result, the rows and the lanes that its loop
# takes at a time, and the operands as that loop reads them.
@inline function broadcast_loop(bc::Base.Broadcast.Broadcasted{TileStyle})
    f = flat(bc)
    check_dimensions(f.args...)
    shape = broadcast_shape(f.args...)
    args = matrices(f.args...)
    M, args = as_columns(broadcast_shape(args...), args)
    check_rows(Val(M), args...)
    l = broadcast_lanes(bc)
    check_windows(Val(M), l, args...)
    return f, shape, Val(M), l, map(x -> placed(x, l), args)
end

@inline function Base.copy(bc::Base.Broadcast.Broadcasted{TileStyle})
    f, shape, m, l, args = broadcast_loop(bc)
    rows, lanes = one_by_one(m, l)
    V = Base.promote_op(apply_lanes, typeof(f.f), typeof(rows), typeof(lanes), Int, Int, map(typeof, args)...)
    return broadcast_result(copyto!(new_tile(Tile{lanes_eltype(V, lanes), Tuple{shape...}}), bc), f.args...)
end

# The result of a broadcast over `args` that was computed in the new tile
# `made`: the operands that have its type are what a loop may keep it in.
@generated function broadcast_result(made::R, args::Vararg{Any, A}) where {R, A}
    same = Any[:(args[$i]) for i in 1:A if args[i] === R]
    return isempty(same) ? :made : :(tile_moved(made, $(same...)))
end

# dest .= f.(tiles...)
#
# A dotted expression over tiles and numbers, computed into the tile `dest`, 16
# rows of a column at a time, or the 32 or 64 that `broadcast_lanes` gives: the
# functions are applied to [`Vec`](@ref)s, as under [`@fuse`](@ref). Without `dest`, the result is a new tile of the core's.
# `dest` may be an argument of the expression that has its shape. `dest .= ...`
# is discouraged in a kernel, as all that changes a tile in place is.
@inline Base.copyto!(dest::Tile, bc::Base.Broadcast.Broadcasted{TileStyle}) = copy_lanes!(dest, bc)
@inline function copy_lanes!(dest::Tile{T}, bc::Base.Broadcast.Broadcasted{TileStyle}) where {T}
    f, shape, m, l, args = broadcast_loop(bc)
    size(dest) == shape || size_problem(Val(:broadcast), Val(shape), Val(size(dest)))
    M = lane_count(m)
    N = length(dest) ÷ M
    out = tile_view(Tile{T, Tuple{M, N}}, dest, 0)
    if M == 1
        # An element at a time, of which the vectors have one in all lanes.
        lanes = new_tile(Tile{T, Tuple{TILE_LANES}})
        for j in 1:N
            vstore!(apply_lanes(f.f, one_by_one(m, l)..., 1, j, args...), lanes, 1)
            out[1, j] = lanes[1]
        end
    else
        for j in 1:N, i in 1:lane_count(l):M
            vstore!(apply_lanes(f.f, m, l, i, j, args...), out, i, j)
        end
    end
    return dest
end
# The rows and the lanes that the function of a broadcast to `M` rows has. Of one row, each element is
# in all lanes of a vector, as those of a tile of one row are in a broadcast to more rows.
@inline one_by_one(::Val{1}, ::Val) = Val(TILE_LANES), Val(TILE_LANES)
@inline one_by_one(m::Val, l::Val) = m, l
@inline Base.Broadcast.materialize!(dest::Tile, bc::Base.Broadcast.Broadcasted{TileStyle}) = copyto!(dest, bc)
@inline Base.Broadcast.materialize!(dest::Tile, bc::Base.Broadcast.Broadcasted{<:Any}) =
    kernel_problem("a broadcast into a tile has a tile among its arguments")

@inline apply_lanes(f::F, m::Val, l::Val, i::Int, j::Int, args::Vararg{Any, A}) where {F, A} =
    f(map(x -> lanes_at(x, m, l, i, j), args)...)
lane_count(::Val{L}) where {L} = L

# --- transposes ---------------------------------------------------------------------------

# transpose(tile), permutedims(tile), permutedims(tile, perm), tile'
#
# The transpose of a matrix, as a new tile, as in cuTile.jl: with shuffles of
# whole vectors for the sizes below, and otherwise an element at a time. Of a
# vector, the row that it is, which is the same memory.
@inline Base.transpose(t::Tile{T, Tuple{M, N}}) where {T, M, N} = transposed_tile(t)
@inline Base.transpose(t::Tile{T, Tuple{M}}) where {T, M} = reshape(t, 1, M)
@inline Base.adjoint(t::Tile{T}) where {T <: Real} = transpose(t)
@inline Base.permutedims(t::Tile{T, Tuple{M, N}}) where {T, M, N} = transposed_tile(t)
@inline Base.permutedims(t::Tile{T, Tuple{M}}) where {T, M} = reshape(t, 1, M)
@inline Base.permutedims(t::Tile, perm::Tuple) = permuted_matrix(t, Val(map(Int, perm)))
# Of a tile of which at most two dimensions have more than one element.
@generated function permuted_matrix(t::Tile{T, D}, ::Val{perm}) where {T, D, perm}
    dims = (D.parameters...,)
    isperm(perm) && length(perm) == length(dims) ||
        return problem_code("`permutedims` takes a permutation of the dimensions of its tile")
    long = [d for d in perm if dims[d] > 1]
    length(long) <= 2 ||
        return problem_code("`permutedims` is of a tile with at most two dimensions of more than one element")
    shape = map(d -> dims[d], perm)
    issorted(long) && return :(reshape(t, $shape))
    return :(reshape(transpose(reshape(t, $(dims[long[2]]), $(dims[long[1]]))), $shape))
end

@inline transposed_tile(t::Tile) = transposed_elements(t)
@inline function transposed_elements(t::Tile{T, Tuple{M, N}}) where {T, M, N}
    out = Tile{T}(undef, N, M)
    for i in 1:M, j in 1:N
        out[j, i] = t[i, j]
    end
    return out
end
# Elements of 32 bits in blocks of 16 x 16: the 16 columns of a block are 16
# vectors, and four rounds of the lanes of two of them in turn
# (`interleaved_columns`) make them its rows. For sizes that are multiples of 16.
@inline function transposed_blocks(t::Tile{T, Tuple{M, N}}) where {T <: Union{Float32, Int32}, M, N}
    out = Tile{T}(undef, N, M)
    V = Vec{TILE_LANES, T}
    for i in 1:TILE_LANES:M, j in 1:TILE_LANES:N
        rows = transposed_columns(ntuple(c -> vload(V, t, i, j + c - 1), Val(TILE_LANES)))
        store_columns!(out, j, i, rows...)
    end
    return out
end
# Elements that fill a register by 16, 32 or 64, as rounds of one shuffle a vector over the
# whole tile: the lanes of the two halves of the tile in turn move the columns' index below
# the rows', once for every factor of two in the columns, and every other lane of each two
# vectors moves the rows' index above the columns'. Whichever takes fewer rounds is taken.
# That is for sizes that are powers of two, of two vectors or more, and for two rows or two
# columns of any even number of vectors. Elements of 32 bits go in blocks where they can,
# and other tiles an element at a time.
@inline function transposed_tile(t::Tile{T, Tuple{M, N}}) where {T <: Union{Int8, UInt8, Int16, UInt16, BFloat16, Float32, Int32}, M, N}
    # Blocks take a third of the cycles of rounds where there are both.
    (T <: Union{Float32, Int32} && M % TILE_LANES == 0 && N % TILE_LANES == 0) && return transposed_blocks(t)
    ((M * N) % (2 * register_lanes(T)) == 0 && ((ispow2(M) && ispow2(N)) || M == 2 || N == 2)) || return transposed_elements(t)
    flat = tile_view(Tile{T, Tuple{M * N}}, t, 0)
    joined = N == 2 || (M != 2 && trailing_zeros(N) <= trailing_zeros(M))
    return reshape(shuffled_rounds(flat, Val(trailing_zeros(joined ? N : M)), Val(joined)), N, M)
end
# `Rounds` times: the lanes of the two halves of `from` in turn (`Joined`), or every other
# lane of each two vectors of it, the first of them in the first half of the result.
@inline shuffled_rounds(from::Tile{T, Tuple{E}}, ::Val{0}, ::Val{Joined}) where {T, E, Joined} = from
@inline function shuffled_rounds(from::Tile{T, Tuple{E}}, ::Val{Rounds}, joined::Val{Joined}) where {T, E, Rounds, Joined}
    L = register_lanes(T)
    V, half = Vec{L, T}, E ÷ 2
    low, high = shuffle_halves(Val(8 * sizeof(T)), Val(L), joined)
    to = Tile{T}(undef, E)
    for k in 0:L:(half - 1)
        if Joined
            a, b = vload(V, from, k + 1), vload(V, from, half + k + 1)
            vstore!(vshuffled(a, b, low), to, 2k + 1)
            vstore!(vshuffled(a, b, high), to, 2k + L + 1)
        else
            a, b = vload(V, from, 2k + 1), vload(V, from, 2k + L + 1)
            vstore!(vshuffled(a, b, low), to, k + 1)
            vstore!(vshuffled(a, b, high), to, half + k + 1)
        end
    end
    return shuffled_rounds(to, Val(Rounds - 1), joined)
end
# The two modes that give the halves of the lanes of two vectors in turn, or of every other lane of them.
@generated function shuffle_halves(::Val{W}, ::Val{L}, ::Val{Joined}) where {W, L, Joined}
    name = Joined ? "t$(W)_2x$(L)" : "t$(W)_$(L)x2"
    return :((Val($(QuoteNode(Symbol(name, "_lo")))), Val($(QuoteNode(Symbol(name, "_hi"))))))
end
@inline store_columns!(out, i, j) = nothing
@inline function store_columns!(out, i, j, v, rest...)
    vstore!(v, out, i, j)
    return store_columns!(out, i, j + 1, rest...)
end
# The vectors that are the rows of the 16 x 16 matrix whose columns are `v`.
@inline transposed_columns(v::NTuple{16, Vec}) = interleaved_columns(interleaved_columns(interleaved_columns(interleaved_columns(v))))
# Of 16 vectors, each of the first 8 with the one 8 after it, lane by lane.
@inline interleaved_columns(v::NTuple{16, Vec}) = (
    vinterleave(v[1], v[9], Val(1)), vinterleave(v[1], v[9], Val(2)),
    vinterleave(v[2], v[10], Val(1)), vinterleave(v[2], v[10], Val(2)),
    vinterleave(v[3], v[11], Val(1)), vinterleave(v[3], v[11], Val(2)),
    vinterleave(v[4], v[12], Val(1)), vinterleave(v[4], v[12], Val(2)),
    vinterleave(v[5], v[13], Val(1)), vinterleave(v[5], v[13], Val(2)),
    vinterleave(v[6], v[14], Val(1)), vinterleave(v[6], v[14], Val(2)),
    vinterleave(v[7], v[15], Val(1)), vinterleave(v[7], v[15], Val(2)),
    vinterleave(v[8], v[16], Val(1)), vinterleave(v[8], v[16], Val(2)),
)

# The vector unit multiplies 16 `BFloat16` lanes into a `Float32` accumulator, so a
# column of C is `M / 16` accumulators, each taking a column of `a` times one
# element of `b` per step. (The unit also has a 4x8 by 8x4 `BFloat16` block
# product, reachable with `vmatmul`, but it is expanded into eight such multiplies
# plus shuffles and is several times slower than this.)
#
# The product of the first `R` rows of `a` and of its columns from `K0` on with the
# matching rows of `b`, added into the first `R` rows of `c`. A design whose
# matrices are not whole tiles uses a part of a tile this way.
#
# The loop along K is one step per iteration: it compiles to a hardware loop,
# which has no branch to amortize, and written out several steps at a time it
# needs more vector registers than there are.
#
# `k0` is `Val(K0)`, or an `Int32` for a column that is known at run time only.
# The steps from such a column on are made in runs of 32, 16, 8, 4, 2 and 1, each
# only if the number of steps has that bit set: a loop of a known number of steps
# is one whose steps the compiler overlaps, which makes a step several times
# faster than in a loop that may have none.
#
# Likewise `columns` is `nothing` for all `N` columns of the tiles of B and of the
# result, or an `Int32` for the first that many. Counts known at run time only
# are `Int32`, in which the cores count their loops without the carries of a
# 64-bit counter.
@generated function mac_columns!(
        a::Tile{BFloat16, Tuple{M, K, 1}}, b::Tile{BFloat16, Tuple{K, N, 1}},
        c::Tile{Float32, Tuple{M, N, 1}}, ::Val{R}, k0, columns = nothing,
    ) where {M, K, N, R}
    all_j = columns === Nothing ? :(1:N) : :(Int32(1):columns)
    # The columns of C, for the accumulators `us`, each of 16 rows.
    function part(us)
        acc = Dict(u => Symbol(:acc, u) for u in us)
        row = Dict(u => 16 * (u - 1) + 1 for u in us)
        load = [:($(acc[u]) = vload(Vec{16, Float32}, c, $(row[u]), Int(j), 1)) for u in us]
        # One step: column `kk` of `a` times element `kk` of the column of `b`.
        function step(kk)
            mac = map(us) do u
                av = :(Vec{16, Float32}(vload(Vec{16, BFloat16}, a, $(row[u]), $kk, 1)))
                :($(acc[u]) = muladd($av, bv, $(acc[u])))
            end
            return quote
                bv = Vec{16, Float32}(Vec{16, BFloat16}(b[$kk, Int(j), 1]))
                $(mac...)
            end
        end
        steps = if k0 <: Val
            :(
                for kk in $(k0.parameters[1]):K
                    $(step(:kk))
                end
            )
        else
            runs = map(filter(<(K), [32, 16, 8, 4, 2, 1])) do run
                quote
                    if (rest & $(Int32(run))) != 0
                        for kk in next:(next + $(Int32(run - 1)))
                            $(step(:(Int(kk))))
                        end
                        next += $(Int32(run))
                    end
                end
            end
            quote
                next = k0
                rest = Int32(K + 1) - k0
                $(runs...)
            end
        end
        store = [:(vstore!($(acc[u]), c, $(row[u]), Int(j), 1)) for u in us]
        return quote
            for j in $all_j
                $(load...)
                $steps
                $(store...)
            end
        end
    end
    # A column of more than 64 rows is accumulated 64 rows at a time: the vector
    # unit does not hold more accumulators than that takes.
    parts = [part(collect(us)) for us in Iterators.partition(1:(R ÷ 16), 4)]
    body = Expr(:block, reduce(vcat, [p.args for p in parts])..., :(return nothing))
    return Expr(:block, body.args...)
end
