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
function Constant(x)
    return try
        Constant{Core.Typeof(x), x}()
    catch e
        e isa TypeError || rethrow()
        throw(ArgumentError("the value of an `nt.Constant` is a number, a `Symbol`, a type or a tuple of numbers and `Symbol`s; got a `$(typeof(x))`"))
    end
end
Base.getindex(::Constant{T, V}) where {T, V} = V

# `nt.eachtile`'s result: tiles of `Shape` whose origins are `Step` elements apart.
struct TiledView{A, Shape, Step}
    parent::A
end

# --- what stays a call through inference ---------------------------------------------

@intrinsic block_id(axis::Int)::Int32
@intrinsic block_count(axis::Int)::Int32
@intrinsic array_size(a::TileArray, axis::Int)::Int
@intrinsic load_tile(a::TileArray{T}, ::Val{Shape}, ::Val{Step}, index::Int...)::Tile{T, Tuple{Shape...}} where {T, Shape, Step}
@intrinsic store_tile(a::TileArray, tile::Tile, ::Val{Step}, ::Val{Overlap}, index::Int...)::Nothing where {Step, Overlap}
@intrinsic new_tile(::Type{R})::R where {R <: Tile}

# --- the language ------------------------------------------------------------------------

# A function of the tile language that is called on the host: with an array of
# the host, or, for a function that takes none, outside the code of a kernel.
@noinline host_call(name) = error("IRON: `$name` is called in a tile kernel, which runs on the cores of the NPU; it was called on the host")

"""
    nt.bid(axis) -> Int32

The index of the grid point a tile kernel computes along `axis` of the grid,
from 1.
"""
bid(axis::Integer) = host_call("nt.bid")
Base.Experimental.@overlay IRONMethodTable @inline bid(axis::Integer) = block_id(Int(axis))

"""
    nt.num_blocks(axis) -> Int32

The extent of the grid of a launch along `axis`. It is known when a launch
starts: it may be a loop bound, or anything computed from one.
"""
num_blocks(axis::Integer) = host_call("nt.num_blocks")
Base.Experimental.@overlay IRONMethodTable @inline num_blocks(axis::Integer) = block_count(Int(axis))

@inline Base.size(a::TileArray, axis::Integer) = array_size(a, Int(axis))
@inline Base.size(a::TileArray{T, N}) where {T, N} = ntuple(d -> array_size(a, d), Val(N))

"""
    nt.num_tiles(A, axis, shape) -> Int32

The tiles of `shape` along `axis` of `A`: `cld(size(A, axis), shape[axis])`.
"""
@inline num_tiles(a::TileArray, axis::Integer, shape::Tuple) = cld(size(a, axis), shape[axis]) % Int32
num_tiles(::IRON.NPUArray, rest...) = host_call("nt.num_tiles")

@inline tile_index(index::Integer) = (Int(index),)
@inline tile_index(index::Tuple) = map(Int, index)

# `takes` says what the function has.
@inline check_keywords(takes, ::@NamedTuple{}) = nothing
@inline check_keywords(takes, ::NamedTuple{(:latency,)}) =
    kernel_problem("`latency` is cuTile.jl's hint for the scheduler of a GPU and has no effect on an NPU: leave it out")
@inline check_keywords(takes, ::NamedTuple) = kernel_problem(takes)
const ACCESS_KEYWORDS = "`nt.load` and `nt.store` take the keywords `index`, `shape` and `tile` of cuTile.jl, for a store `overlap`, and no other"
const VIEW_KEYWORDS = "`nt.eachtile` takes the keyword `step` of cuTile.jl, and no other"

"""
    nt.load(A, index, shape) -> Tile
    nt.load(nt.eachtile(A, shape; step), index) -> Tile
    nt.load(A; index, shape) -> Tile

The tile of `shape` at tile index `index` of `A`: the elements
`(index[d] - 1) * shape[d] + 1 : index[d] * shape[d]` along every dimension `d`.
`shape` is a constant of the kernel. `index` is an integer or a tuple of them,
each a sum of constant multiples of [`nt.bid`](@ref)s, of the counters of the `for`
loops around the load, and of numbers that are known when the launch starts.

The tile is the core's until the kernel returns. `index` and `shape` can be
keywords, as in cuTile.jl.
"""
@inline function load(a::TileArray{T, N}, index, shape::NTuple{N, Integer}; unsupported...) where {T, N}
    check_keywords(ACCESS_KEYWORDS, values(unsupported))
    dims = Val(map(Int, shape))
    return load_tile(a, dims, dims, tile_index(index)...)
end
@inline function load(v::TiledView{A, Shape, Step}, index; unsupported...) where {A, Shape, Step}
    check_keywords(ACCESS_KEYWORDS, values(unsupported))
    return load_tile(v.parent, Val(Shape), Val(Step), tile_index(index)...)
end
@inline load(a::TileArray; index, shape, unsupported...) = load(a, index, shape; unsupported...)
@inline load(v::TiledView; index, unsupported...) = load(v, index; unsupported...)
load(::IRON.NPUArray, rest...; options...) = host_call("nt.load")

"""
    nt.store(A, index, tile; overlap = false) -> tile
    nt.store(nt.eachtile(A, shape; step), index, tile; overlap = false) -> tile
    nt.store(A; index, tile) -> tile

Store `tile` at tile index `index` of `A`, as [`nt.load`](@ref) reads one, and
return it, as in cuTile.jl. The elements of `tile` have the type of those of `A`.
`index` and `tile` can be keywords, as in cuTile.jl.

No two points of the grid store the same element. The cores compute the points
in no order, so which value stays would not be defined, and a launch that has such
an element is an error. One point can store an element more than once: the last
value stays. With `overlap = true`, grid points may store the same elements; which
one stays isn't defined, so they have to store the same values. That goes for two
stores only if both have it.
"""
@inline function store(a::TileArray, index, tile::Tile; overlap::Bool = false, unsupported...)
    check_keywords(ACCESS_KEYWORDS, values(unsupported))
    store_tile(a, tile, Val(size(typeof(tile))), Val(overlap), tile_index(index)...)
    return tile
end
@inline function store(v::TiledView{A, Shape, Step}, index, tile::Tile; overlap::Bool = false, unsupported...) where {A, Shape, Step}
    check_keywords(ACCESS_KEYWORDS, values(unsupported))
    size(typeof(tile)) == Shape || kernel_problem("a tile that is stored in `nt.eachtile` has the shape that it was given")
    store_tile(v.parent, tile, Val(Step), Val(overlap), tile_index(index)...)
    return tile
end
@inline store(a::TileArray; index, tile, unsupported...) = store(a, index, tile; unsupported...)
@inline store(v::TiledView; index, tile, unsupported...) = store(v, index, tile; unsupported...)
store(::IRON.NPUArray, rest...; options...) = host_call("nt.store")

"""
    nt.eachtile(A, shape; step = shape)

`A` as tiles of `shape` whose origins are `step` elements apart, for
[`nt.load`](@ref) and [`nt.store`](@ref). With a `step` smaller than `shape`
neighboring tiles overlap, which two points of a grid can load, but store only with
`overlap = true`, and with a `step` of 1 along a dimension a tile can be placed at
any element of it. The name and the keyword are cuTile.jl's.
"""
@inline function eachtile(a::TileArray{T, N}, shape::NTuple{N, Integer}; step::NTuple{N, Integer} = shape, unsupported...) where {T, N}
    check_keywords(VIEW_KEYWORDS, values(unsupported))
    return TiledView{typeof(a), map(Int, shape), map(Int, step)}(a)
end
eachtile(::IRON.NPUArray, rest...; options...) = host_call("nt.eachtile")

"""
    Tile{T}(undef, dims...) -> Tile{T, Tuple{dims...}}
    Tile{T}(undef, dims::Tuple) -> Tile{T, Tuple{dims...}}

A tile of the core's own in a tile kernel, of constant `dims`, with whatever its
memory holds: for code that writes into it before it [`nt.store`](@ref)s it.
"""
@inline Tile{T}(::UndefInitializer, dims::Integer...) where {T} = new_tile(Tile{T, Tuple{map(Int, dims)...}})
@inline Tile{T}(::UndefInitializer, dims::Tuple{Vararg{Integer}}) where {T} = Tile{T}(undef, dims...)
