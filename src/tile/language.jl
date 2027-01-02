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

"""
    filled_tile(R, x) -> R

A tile of the core's own of type `R` with every element `x`: what `zeros`,
`ones` and `fill` make.
"""
@intrinsic filled_tile(::Type{R}, x)::R where {R <: Tile}

# --- the language ------------------------------------------------------------------------

# A function of the tile language that is called on the host: with an array of
# the host, or, for a function that takes none, outside the code of a kernel.
@noinline host_call(name) = error(
    "IRON: `$name` is called in a tile kernel, which runs on the cores of the NPU; it was called on the host. `@npu` and `@tile` \
    launch a tile kernel with `grid = (...)`, the number of grid points along each axis"
)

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

# --- tiles as values --------------------------------------------------------------------

# The integers that a core has vectors of.
const CoreInteger = Union{Int8, UInt8, Int16, UInt16, Int32, UInt32}

# The lanes of the vectors that the functions of whole tiles here compute with.
const TILE_LANES = 16

# The code of a generated function that reports `message`. It has a line, as what has none is on no
# line of the kernel that it is inlined into.
problem_code(message::String) = Expr(:block, LineNumberNode(@__LINE__, Symbol(@__FILE__)), :(kernel_problem($message)))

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
    whole = n - n % L
    half = L % 2 == 0 && n - whole == L ÷ 2
    body = if whole < n && !half
        :(
            for i in 1:$n
                flat[i] = x
            end
        )
    else
        quote
            v = vbroadcast(Vec{$L, T}, x)
            for i in 1:$L:$whole
                vstore!(v, flat, i)
            end
            $(half ? :(vstore!(vbroadcast(Vec{$(L ÷ 2), T}, x), flat, $(whole + 1))) : nothing)
        end
    end
    return quote
        Base.@_inline_meta
        flat = tile_view(t, 0, ($n,))
        $body
        t
    end
end

# In the code of a core, `zeros`, `ones` and `fill` make a tile of the core's
# own, of constant dimensions, as in a kernel of cuTile.jl. The methods are in
# the method table of IRON's interpreter, so on the host the functions
# make arrays as ever.
Base.Experimental.@overlay IRONMethodTable @inline Base.zeros(::Type{T}, dims::NTuple{N, Integer}) where {T, N} =
    filled_tile(Tile{T, Tuple{map(Int, dims)...}}, zero(T))
Base.Experimental.@overlay IRONMethodTable @inline Base.ones(::Type{T}, dims::NTuple{N, Integer}) where {T, N} =
    filled_tile(Tile{T, Tuple{map(Int, dims)...}}, one(T))
Base.Experimental.@overlay IRONMethodTable @inline Base.fill(x, dims::NTuple{N, Integer}) where {N} =
    filled_tile(Tile{typeof(x), Tuple{map(Int, dims)...}}, x)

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
    copy_whole!(tile_view(dest, 0, (n,)), tile_view(src, 0, (n,)))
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

# reshape(tile, dims...) -> Tile
#
# The elements of `tile` as a tile of the constant size `dims`, without a copy:
# the same memory, as `reshape` of an array is.
@inline function Base.reshape(t::Tile{T}, dims::Vararg{Int, N}) where {T, N}
    prod(dims) == length(t) || size_problem(Val(:reshape), Val(size(t)), Val(dims))
    return tile_view(t, 0, dims)
end
# One dimension may be `:`, as for an array.
@inline function Base.reshape(t::Tile, dims::Union{Int, Colon}...)
    rest = prod(d -> d isa Colon ? 1 : d, dims)
    return reshape(t, map(d -> d isa Colon ? length(t) ÷ rest : d, dims)...)
end
@inline Base.reshape(t::Tile, dims::Tuple{Vararg{Union{Int, Colon}}}) = reshape(t, dims...)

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
# - the shifts, whose count does not type the result,
# - `copysign` and `flipsign`, which take only the sign of their second operand,
# - `oftype`, for the number that it converts to.
const UNRULED = Union{typeof(<<), typeof(>>), typeof(>>>), typeof(copysign), typeof(flipsign)}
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
@generated broadcast_lanes(bc::Base.Broadcast.Broadcasted{TileStyle}) = lanes_code(bc)

# The lanes of a broadcast to `M` rows over values and element types `xs`.
@generated function widest_lanes(::Val{M}, xs::Vararg{Any, A}) where {M, A}
    bits = 0
    for X in xs
        # The element type of a tile, the type that a number is converted to, or, of a `Type{T}`,
        # the element type that a function gives.
        T = X <: Tile ? eltype(X) : (X <: Splat || (X <: Type && X isa DataType)) ? X.parameters[1] : Nothing
        (T isa DataType && isbitstype(T) && T <: Number) && (bits = max(bits, 8 * sizeof(T)))
    end
    for L in (64, 32)
        bits > 0 && L * bits <= 512 && M % L == 0 && return :(Val($L))
    end
    return :(Val(TILE_LANES))
end

# Whether `V`, what a function gives for vectors of `L` lanes, is such a
# vector of `E`, as it is for vectors of $TILE_LANES.
same_lanes(@nospecialize(V), ::Val{L}, @nospecialize(E)) where {L} = V !== Union{} && V <: Vec{L} && vec_eltype(V) === E

# A function of a broadcast expression: where it is in the broadcast, as code, and its operands.
# One that another function of the expression gives is the number of that function in the list,
# and any other is the code of its value.
struct BroadcastCall
    at::Any
    operands::Vector{Any}
end

operand_types(@nospecialize(BC)) = BC.parameters[4].parameters

# The code of the value of an operand of type `X` at `at` that has no tile in it: of numbers
# only, a number.
function number_code(@nospecialize(X), at)
    X <: Base.RefValue && return :($at[])
    X <: Base.Broadcast.Broadcasted || return at
    return :($at.f($((number_code(Y, :($at.args[$i])) for (i, Y) in enumerate(operand_types(X)))...)))
end

# Add the functions of the broadcast of type `BC` at `at` to `calls`, the innermost first, and
# the types of its tiles to `tiles`. Returns the number of its own function.
function broadcast_calls!(calls::Vector{BroadcastCall}, tiles::Vector{Any}, @nospecialize(BC), at)
    operands = Any[]
    for (i, X) in enumerate(operand_types(BC))
        x = :($at.args[$i])
        if X <: Base.Broadcast.Broadcasted{TileStyle}
            push!(operands, broadcast_calls!(calls, tiles, X, x))
        else
            X <: Tile && push!(tiles, X)
            push!(operands, X <: Base.Broadcast.Broadcasted ? number_code(X, x) : x)
        end
    end
    push!(calls, BroadcastCall(at, operands))
    return length(calls)
end

# The code that `ruled` and `broadcast_lanes` start with: some lines for every function of the
# expression, so that inference follows no recursion. `failed(n)` is what is returned if
# function `n` has no method for its lanes. For `t .* 2.0f0 .+ b`:
#
#     f1 = bc.args[1].f                                        # *
#     x1_1, x1_2 = bc.args[1].args[1], bc.args[1].args[2]
#     args1 = ruled_args(f1, (x1_1, x1_2), (tile_eltype(x1_1), tile_eltype(x1_2)))
#     lanes1 = (lanes_of(args1[1]), lanes_of(args1[2]))
#     V1 = Base.promote_op(f1, lanes1...)                      # what it gives for those lanes
#     V1 === Union{} && return no_lanes(f1, lanes1...)
#     E1 = vec_eltype(V1)
#     b1 = Broadcasted{TileStyle}(f1, args1)
#     f2 = bc.f                                                # +
#     x2_2 = bc.args[2]
#     args2 = ruled_args(f2, (b1, x2_2), (E1, tile_eltype(x2_2)))
#     lanes2 = (V1, lanes_of(args2[2]))
#     …
function calls_code(calls::Vector{BroadcastCall}, failed)
    code = Expr(:block)
    for (n, call) in enumerate(calls)
        f, args, lanes, V, E, b = numbered(n, :f, :args, :lanes, :V, :E, :b)
        values, eltypes, types = Any[], Any[], Any[]
        push!(code.args, :($f = $(call.at).f))
        for (i, x) in enumerate(call.operands)
            if x isa Int
                inner_V, inner_E, inner = numbered(x, :V, :E, :b)
                push!(values, inner); push!(eltypes, inner_E); push!(types, inner_V)
            else
                v = Symbol(:x, n, :_, i)
                push!(code.args, :($v = $x))
                push!(values, v); push!(eltypes, :(tile_eltype($v))); push!(types, :(lanes_of($args[$i])))
            end
        end
        append!(
            code.args, (
                :($args = ruled_args($f, ($(values...),), ($(eltypes...),))),
                :($lanes = ($(types...),)),
                :($V = Base.promote_op($f, $lanes...)),
                :($V === Union{} && return $(failed(n))),
                :($E = vec_eltype($V)),
                :($b = Base.Broadcast.Broadcasted{TileStyle}($f, $args)),
            )
        )
    end
    return code
end
numbered(n::Int, names::Symbol...) = map(name -> Symbol(name, n), names)

function ruled_code(@nospecialize(BC))
    calls = BroadcastCall[]
    top = broadcast_calls!(calls, Any[], BC, :bc)
    code = calls_code(calls, n -> :(no_lanes($(Symbol(:f, n)), $(Symbol(:lanes, n))...)))
    push!(code.args, :(return $(Symbol(:b, top))))
    return code
end

# `l` lanes, as many as the widest type allows, if every function of the expression gives the
# same type for `l` lanes of its operands as for $TILE_LANES: `W1` of the first, and so on.
function lanes_code(@nospecialize(BC))
    calls, tiles = BroadcastCall[], Any[]
    broadcast_calls!(calls, tiles, BC, :bc)
    code = calls_code(calls, n -> :(Val(TILE_LANES)))
    # What the lanes depend on: the operands that are no function's, and what the functions give.
    values = Any[:($(Symbol(:args, n))[$i]) for (n, call) in enumerate(calls) for (i, x) in enumerate(call.operands) if !(x isa Int)]
    append!(values, (Symbol(:E, n) for n in eachindex(calls)))
    # The rows of the result, if the tiles broadcast: `broadcast_loop` reports those that do not.
    shape = broadcast_matrix(tiles)
    M = shape isa String ? 0 : first(shape)
    push!(code.args, :(l = widest_lanes(Val($M), $(values...))))
    for (n, call) in enumerate(calls)
        f, args, E, W = numbered(n, :f, :args, :E, :W)
        types = [x isa Int ? Symbol(:W, x) : :(lanes_of($args[$i], l)) for (i, x) in enumerate(call.operands)]
        push!(code.args, :($W = Base.promote_op($f, $(types...))))
        push!(code.args, :(same_lanes($W, l, $E) || return Val(TILE_LANES)))
    end
    push!(code.args, :(return l))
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
function_name(::Type{typeof(Base.literal_pow)}) = "`^` with a literal exponent"

# The shape of a dimensionless or one-dimensional tile as a matrix.
matrix_shape(::Type{<:Tile{T, Tuple{M}}}) where {T, M} = (M, 1)
matrix_shape(::Type{<:Tile{T, Tuple{M, N}}}) where {T, M, N} = (M, N)

tiles_among(types) = Any[T for T in types if T <: Tile]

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

# The dimensions of the result of a broadcast over `tiles`, some of which have more than two, as
# those that make up a column of a matrix and those that make up its rows: each tile has all of
# either, or 1 in each. A column is as long as it can be. A tile of (32, 4, 2) and one of
# (1, 1, 2) are matrices of 128 x 2 and 1 x 2, which is ((32, 4), (2,)). A `String` says that the
# tiles are no such matrices, as with one of (1, 4, 1).
function split_dimensions(tiles)
    n = maximum(ndims, tiles)
    shapes = [ntuple(d -> d <= ndims(T) ? size(T)[d] : 1, n) for T in tiles]
    full = ntuple(d -> maximum(s -> s[d], shapes), n)
    all(s -> all(d -> s[d] in (1, full[d]), 1:n), shapes) ||
        return "tiles of $(join(shapes, ", ")) do not broadcast to one shape"
    alike(s, ds) = s[ds] == full[ds] || all(==(1), s[ds])
    # Without the last dimensions of size 1, which would make one column of all elements.
    longest = max(something(findlast(>(1), full), 1) - 1, 1)
    for k in longest:-1:1
        all(s -> alike(s, 1:k) && alike(s, (k + 1):n), shapes) && return full[1:k], full[(k + 1):n]
    end
    return "a broadcast over tiles of $(join(shapes, ", ")) repeats a tile along some of the first \
        dimensions, or of the last ones: `reshape` them to matrices"
end

# The arguments of a broadcast, with those of more than two dimensions as matrices.
@generated function matrices(args::Vararg{Any, A}) where {A}
    tiles = tiles_among(args)
    any(T -> ndims(T) > 2, tiles) || return :args
    k = length(first(split_dimensions(tiles)))
    return Expr(
        :tuple, (
            T <: Tile ? :(as_matrix(args[$i], Val($(prod(size(T)[1:min(k, end)]))))) : :(args[$i])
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
        all(X -> X <: Tile ? size(X) == Shape : true, args)
end
@inline one_column(t::Tile) = reshape(t, length(t))
@inline one_column(x) = x

# A broadcast has whole vectors of rows. This is checked before any vector is
# read, so that a kernel is told this and not that a load is out of bounds.
@generated check_rows(::Val{M}) where {M} = M % TILE_LANES == 0 || M == 1 ? nothing : problem_code(
        "a broadcast over tiles computes $TILE_LANES rows at a time: the result has $M rows, which is no multiple of that"
    )

# The function of a broadcast with its operands, the shape of its result, the rows and the lanes
# that its loop takes at a time, and the operands as that loop reads them.
@inline function broadcast_loop(bc::Base.Broadcast.Broadcasted{TileStyle})
    f = flat(bc)
    check_dimensions(f.args...)
    shape = broadcast_shape(f.args...)
    args = matrices(f.args...)
    M, args = as_columns(broadcast_shape(args...), args)
    check_rows(Val(M))
    return f, shape, Val(M), broadcast_lanes(bc), args
end

@inline function Base.copy(bc::Base.Broadcast.Broadcasted{TileStyle})
    f, shape, m, l, args = broadcast_loop(bc)
    rows, lanes = one_by_one(m, l)
    V = Base.promote_op(apply_lanes, typeof(f.f), typeof(rows), typeof(lanes), Int, Int, map(typeof, args)...)
    return copyto!(new_tile(Tile{lanes_eltype(V, lanes), Tuple{shape...}}), bc)
end

# dest .= f.(tiles...)
#
# A dotted expression over tiles and numbers, computed into the tile `dest`, 16
# rows of a column at a time, or the 32 or 64 that `broadcast_lanes` gives: the
# functions are applied to [`Vec`](@ref)s, as under [`@fuse`](@ref). Without `dest`,
# the result is a new tile of the core's.
# `dest` may be an argument of the expression that has its shape. `dest .= ...`
# is discouraged in a kernel, as all that changes a tile in place is.
@inline Base.copyto!(dest::Tile, bc::Base.Broadcast.Broadcasted{TileStyle}) = copy_lanes!(dest, bc)
@inline function copy_lanes!(dest::Tile{T}, bc::Base.Broadcast.Broadcasted{TileStyle}) where {T}
    f, shape, m, l, args = broadcast_loop(bc)
    size(dest) == shape || size_problem(Val(:broadcast), Val(shape), Val(size(dest)))
    M = lane_count(m)
    N = length(dest) ÷ M
    out = tile_view(dest, 0, (M, N))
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
    kernel_problem("a broadcast into a tile has a tile among its arguments; `fill!(t, x)` writes a number")

@inline apply_lanes(f::F, m::Val, l::Val, i::Int, j::Int, args::Vararg{Any, A}) where {F, A} =
    f(map(x -> lanes_at(x, m, l, i, j), args)...)
lane_count(::Val{L}) where {L} = L
