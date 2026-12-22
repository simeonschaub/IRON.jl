# Matrices in low precision in a tile kernel: `QuantizedMatrix`, `PackedArray`
# and `MXArray` on the NPU. The file is part of the module `NPUTile`.
#
# A launch is given the array of the host side, which is one `NPUArray` of
# `Packed` codes or of `MX` blocks and its size, and a kernel has a
# `QuantizedTileArray` of it (see `../arguments.jl`). Its tiles are loaded with
# indices and shapes in values:
#
#     w = nt.load(W, (i, p), (64, 32))        # a `QuantizedTile`
#     acc = muladd(w, x, acc)
#
# What is stored is *chunks*: a block of rows and columns whose codes are whole
# groups, one after the other. A tile is whole chunks, so its codes are one
# transfer, and stay as they are in the memory of a core until they are used.

"""
    nt.QuantizedTileArray{T, Chunk, State}

What a tile kernel has of a matrix in low precision, a `QuantizedMatrix`, or a
`PackedArray` or an `MXArray` that is on the NPU. [`nt.load`](@ref),
[`nt.eachtile`](@ref), `size` and [`nt.num_tiles`](@ref) apply to it as to a
[`nt.TileArray`](@ref), in values; there is no `nt.store`.

`Chunk` is `(rows, columns, bytes)`: the values along the first and the second
dimension that are stored together, in so many elements of `T`. A tile has a
multiple of `rows` and of `columns`, and of `rows` just as many where a chunk
has more than one column. `State` says for every dimension what the storage
holds where the array is not whole chunks: `:whole` if it is, `:padded` if the
last chunks are filled up with zeros, or `:ended` if the last chunks are the
last `rows` rows of the matrix, some of which are then in the chunks before
them too. So with `:ended`, a tile is loaded with `edge = :overlap`.
"""
struct QuantizedTileArray{T, Chunk, State, N}
    codes::TileArray{T, N}
    dims::NTuple{N, Int}
end

"""
    nt.QuantizedTile{T, Shape}

A tile of a [`nt.QuantizedTileArray`](@ref) in the memory of a core: `Shape`
values in low precision, stored as `T`. `muladd` and `*` take it as a factor
and decode it a few columns at a time as they multiply, so that it stays
packed. A broadcast, as `BFloat16.(t)`, takes it as a tile of `BFloat16`,
which it is decoded to.
"""
struct QuantizedTile{T, Shape, S}
    codes::S
end
@inline QuantizedTile{T, Shape}(codes::S) where {T, Shape, S} = QuantizedTile{T, Shape, S}(codes)

Base.size(::QuantizedTile{T, Shape}) where {T, Shape} = Shape
Base.size(::QuantizedTile{T, Shape}, d::Integer) where {T, Shape} = Shape[d]
Base.eltype(::Type{<:QuantizedTile}) = BFloat16

# `nt.eachtile`'s result for a `QuantizedTileArray`.
struct QuantizedTiles{T, Shape, V}
    codes::V
end

@inline Base.size(a::QuantizedTileArray) = a.dims
@inline Base.size(a::QuantizedTileArray, d::Integer) = a.dims[d]
Base.ndims(::Type{<:QuantizedTileArray{T, Chunk, State, N}}) where {T, Chunk, State, N} = N
Base.ndims(a::QuantizedTileArray) = ndims(typeof(a))
Base.eltype(::Type{<:QuantizedTileArray}) = BFloat16
@inline num_tiles(a::QuantizedTileArray, axis::Integer, shape::Tuple) = cld(size(a, axis), shape[axis])

# The size of what stores `dims` values, whole chunks of them.
@inline chunk_size(chunk::NTuple{3, Int}, dims::Tuple{Int}) = (dims[1] ÷ chunk[1] * chunk[3],)
@inline chunk_size(chunk::NTuple{3, Int}, dims::Tuple{Int, Int, Vararg{Int}}) =
    (dims[1] ÷ chunk[1] * chunk[3], dims[2] ÷ chunk[2], Base.tail(Base.tail(dims))...)

# Why tiles of `shape`, `step` apart, of an array in chunks of `chunk` cannot
# be loaded, or `nothing`.
function chunk_problem(chunk, @nospecialize(T), shape, step)
    rows, columns = chunk
    fits(dims) = dims[1] % rows == 0 && (length(dims) == 1 || dims[2] % columns == 0)
    (all(>(0), shape) && fits(shape) && fits(step) && (columns == 1 || shape[1] == rows)) && return nothing
    tall = columns == 1 ? "a multiple of $rows rows" : "$rows rows"
    wide = columns == 1 ? "any number of columns" : "a multiple of $columns columns"
    return "a tile of $(join(shape, " x "))$(step == shape ? "" : ", $(join(step, " x ")) apart,") is not whole \
        chunks of a matrix of `$T`: a tile of one has $tall and $wide"
end

const ENDED_PROBLEM = "the last tile of rows of this matrix in low precision ends with it, and overlaps the one before: \
    load it with `edge = :overlap` along the first dimension, and store what is computed from it so too"

# The `edge` of the tiles of the storage, for tiles of `Shape` values that are
# `Step` apart and have the edges `Ends`: an error if there are none.
@generated function stored_edges(
        ::QuantizedTileArray{T, Chunk, State}, ::Val{Shape}, ::Val{Step}, ::Val{Ends},
    ) where {T, Chunk, State, Shape, Step, Ends}
    problem = chunk_problem(Chunk, T, Shape, Step)
    problem === nothing || return :(kernel_problem($problem))
    any(((state, edge),) -> state === :ended && edge === :pad, zip(State, Ends)) && return :(kernel_problem($ENDED_PROBLEM))
    return map((state, edge) -> edge === :pad ? :pad : state === :whole ? :overlap : state, State, Ends)
end

@inline function eachtile(
        a::QuantizedTileArray{T, Chunk, State, N}, shape::NTuple{N, Integer};
        step::NTuple{N, Integer} = shape, padding_mode = PaddingMode.Zero, edge = :pad,
    ) where {T, Chunk, State, N}
    dims, steps, ends = map(Int, shape), map(Int, step), edges(edge, Val(N))
    mode = padding(padding(padding_mode), ends)
    mode === PaddingMode.Zero || kernel_problem("a matrix in low precision is padded with zeros, so its tiles take no `padding_mode`")
    view = TiledView{
        TileArray{T, N}, chunk_size(Chunk, dims), chunk_size(Chunk, steps), PaddingMode.Zero,
        stored_edges(a, Val(dims), Val(steps), Val(ends)),
    }(a.codes)
    return QuantizedTiles{T, dims, typeof(view)}(view)
end
@inline load(a::QuantizedTileArray{T, Chunk, State, N}, index, shape::NTuple{N, Integer}; options...) where {T, Chunk, State, N} =
    load(eachtile(a, shape; options...), index)
@inline load(v::QuantizedTiles{T, Shape}, index) where {T, Shape} = QuantizedTile{T, Shape}(load(v.codes, index))
@inline load(a::QuantizedTileArray; index, shape, options...) = load(a, index, shape; options...)
@inline store(a::QuantizedTileArray, args...; options...) = kernel_problem("a core does not encode values in low precision: there is no `nt.store` into this matrix")

# --- decoding -----------------------------------------------------------------------------

# The columns that a factor of `muladd` is decoded by at a time.
const DECODED_COLUMNS = 32

"""
    decode_columns!(out, tile, first) -> out

Decode the columns of `tile`, one that is not of `BFloat16`, from `first` (from
0) on into the tile `out` of `BFloat16` of as many rows.
"""
@inline function decode_columns!(out::Tile{BFloat16, Tuple{M, C}}, t::QuantizedTile{T, Shape, Tile{T, Tuple{P, Q}}}, first::Int) where {M, C, T, Shape, P, Q}
    per = Shape[2] ÷ Q                      # the columns of a chunk
    codes = tile_view(Tile{T, Tuple{P, C ÷ per, 1}}, t.codes, first ÷ per * P)
    decode_tile!(codes, tile_view(Tile{BFloat16, Tuple{M, C, 1}}, out, 0))
    return out
end
@inline function decode_columns!(out::Tile{BFloat16, Tuple{M, C}}, t::Tile{T, Tuple{M, K}}, first::Int) where {M, C, T, K}
    n = M * C
    n % UNIT_LANES == 0 || kernel_problem("a tile of codes is decoded $UNIT_LANES at a time: a column of it has a multiple of $UNIT_LANES rows")
    codes, values = tile_view(Tile{T, Tuple{n}}, t, first * M), tile_view(Tile{BFloat16, Tuple{n}}, out, 0)
    for i in 1:UNIT_LANES:n
        vstore!(Vec{UNIT_LANES, BFloat16}(vload(Vec{UNIT_LANES, T}, codes, i)), values, i)
    end
    return out
end

"""
    decoded(tile) -> Tile{BFloat16}

`tile` as one of `BFloat16`: itself if it is one, or of `Int8`, or a new tile
that it is decoded to.
"""
@inline decoded(t::Union{Tile{BFloat16}, Tile{Int8}}) = t
@inline decoded(t::Union{QuantizedTile, Tile}) = decode_columns!(Tile{BFloat16}(undef, size(t)...), t, 0)
@inline Base.Broadcast.broadcastable(t::QuantizedTile) = decoded(t)
@inline Base.convert(::Type{Tile{BFloat16}}, t::QuantizedTile) = decoded(t)

# --- products -------------------------------------------------------------------------------

"""
    mac_decoded!(c, a, b, Val(U)) -> c

    mac_decoded!(c, a, b, columns, Val(U)) -> c

Add the product of the first `U` columns of `a`, a tile in low precision, and
as many rows of `b` to `c`. The columns are decoded $DECODED_COLUMNS at a time,
into a tile of that many, `columns`, and then multiplied: a column is decoded
once, however many columns `b` has.
"""
@inline mac_decoded!(c::Tile{Float32, Tuple{M, N}}, a, b::Tile{BFloat16, Tuple{K, N}}, u::Val{U}) where {M, N, K, U} =
    mac_decoded!(c, a, b, Tile{BFloat16}(undef, M, min(U, DECODED_COLUMNS)), u)
@inline function mac_decoded!(
        c::Tile{Float32, Tuple{M, N}}, a, b::Tile{BFloat16, Tuple{K, N}}, columns::Tile{BFloat16, Tuple{M, C}}, ::Val{U},
    ) where {M, N, K, C, U}
    for p in 1:(U ÷ C)
        mac_rows!(c, decode_columns!(columns, a, (p - 1) * C), b, (p - 1) * C, Val(C))
    end
    rest = U % C
    rest == 0 || mac_rows!(c, decode_columns!(tile_view(Tile{BFloat16, Tuple{M, rest}}, columns, 0), a, U - rest), b, U - rest, Val(rest))
    return c
end

# `c += a[:, 1:U] * b[(first + 1):(first + U), :]`, a column of `c` at a time,
# and 64 rows of it.
@generated function mac_rows!(
        c::Tile{Float32, Tuple{M, N}}, a::Tile{BFloat16, Tuple{M, C}}, b::Tile{BFloat16, Tuple{K, N}}, first::Int, ::Val{U},
    ) where {M, N, C, K, U}
    blocks = map(Iterators.partition(1:(M ÷ 16), 4)) do us
        accs = [Symbol(:acc, u) for u in us]
        rows = [16 * (u - 1) + 1 for u in us]
        quote
            for j in 1:N
                $((:($acc = vload(Vec{16, Float32}, c, $row, j)) for (acc, row) in zip(accs, rows))...)
                for k in 1:U
                    xv = Vec{16, Float32}(Vec{16, BFloat16}(b[first + k, j]))
                    $((:($acc = muladd(Vec{16, Float32}(vload(Vec{16, BFloat16}, a, $row, k)), xv, $acc)) for (acc, row) in zip(accs, rows))...)
                end
                $((:(vstore!($acc, c, $row, j)) for (acc, row) in zip(accs, rows))...)
            end
        end
    end
    return quote
        Base.@_inline_meta
        $(blocks...)
        return nothing
    end
end

# muladd(a, b, c) and a * b with a factor in low precision: a `QuantizedTile`,
# or a tile of microfloats, one to a byte. The first is decoded as it is
# multiplied, and the second before that: a kernel that multiplies one several
# times decodes it once, with `BFloat16.(b)`.
@inline is_coded(::QuantizedTile) = true
@inline is_coded(::Tile{T}) where {T} = sizeof(T) == 1
@inline is_factor(t) = is_coded(t) || eltype(t) === BFloat16
# The codes of a factor, and what they are the codes of (see `tile_mac`).
@inline codes_of(a::QuantizedTile{T, Shape}) where {T, Shape} = a.codes, Val(QuantizedTile{T, Shape})
@inline codes_of(a::Tile) = a, Val(Tile)
@inline function coded_muladd(a, b, c::Tile{Float32, Tuple{M, N}}) where {M, N}
    (is_factor(a) && is_factor(b)) || kernel_problem(MULADD_PROBLEM)
    size(a) == (M, size(b, 1)) || kernel_problem(MULADD_PROBLEM)
    is_coded(a) || return muladd(a, decoded(b), c)
    codes, coded = codes_of(a)
    return tile_mac(codes, decoded(b), tile_copy(c), coded)
end
const MatrixTile{T, M, N} = Tile{T, Tuple{M, N}}
@inline Base.muladd(a::QuantizedTile, b::Union{MatrixTile{<:AbstractFloat}, QuantizedTile}, c::MatrixTile{Float32}) = coded_muladd(a, b, c)
@inline Base.muladd(a::MatrixTile{<:AbstractFloat}, b::QuantizedTile, c::MatrixTile{Float32}) = coded_muladd(a, b, c)
@inline Base.muladd(a::MatrixTile{<:AbstractFloat}, b::MatrixTile{<:AbstractFloat}, c::MatrixTile{Float32}) = coded_muladd(a, b, c)
@inline Base.muladd(a::QuantizedTile, x::Tile{T, Tuple{K}}, c::Tile{Float32, Tuple{M}}) where {T <: AbstractFloat, K, M} =
    reshape(muladd(a, reshape(x, K, 1), reshape(c, M, 1)), M)

@inline Base.:*(a::QuantizedTile, b::Union{MatrixTile{<:AbstractFloat}, QuantizedTile}) = coded_product(a, b)
@inline Base.:*(a::MatrixTile{<:AbstractFloat}, b::QuantizedTile) = coded_product(a, b)
@inline coded_product(a, b) = BFloat16.(muladd(a, b, filled_tile(Tile{Float32, Tuple{size(a, 1), size(b, 2)}}, 0.0f0)))

# The code of `nputile.mac` for a factor in low precision: its codes `a` as
# the tile they are of, `coded`, which is decoded into `columns`.
@inline mac_code!(
    c::Tile{Float32, Tuple{M, N}}, a::Tile, b::Tile{BFloat16, Tuple{K, N}}, columns::Tile, ::Val{Coded}, ::Val{U}, ::Val,
) where {M, N, K, Coded, U} = mac_decoded!(c, coded_tile(a, Val(Coded)), b, columns, Val(U))
mac_work(::Type{<:Tile{Float32, Tuple{M, N}}}, A::Type, B::Type, ::Val{Coded}, ::Val{U}) where {M, N, Coded, U} =
    (Tile{BFloat16, Tuple{M, min(U, DECODED_COLUMNS)}},)
mac_work(::Type{<:Tile{Float32, Tuple{M}}}, A::Type, B::Type, coded::Val{Coded}, u::Val) where {M, Coded} =
    mac_work(Tile{Float32, Tuple{M, 1}}, A, B, coded, u)
mac_work(::Type{<:Tile{Float32, Tuple{M, N}}}, A::Type, B::Type, ::Val{nothing}, ::Val) where {M, N} = ()
mac_work(::Type{<:Tile{Float32, Tuple{M}}}, A::Type, B::Type, ::Val{nothing}, ::Val) where {M} = ()
@inline coded_tile(a::Tile, ::Val{Tile}) = a
@inline coded_tile(a::Tile, ::Val{Q}) where {Q <: QuantizedTile} = Q(a)

@inline Base.view(t::QuantizedTile, I::Vararg{Union{Colon, AbstractUnitRange{<:Integer}}, 2}) =
    subtile(t, map(view_first, I), map(view_length, I, size(t)))

# The first columns of a tile in low precision, `nt.subtile(q, (1, 1), (M,
# U))`: those of its codes, where they are whole chunks.
@inline function subtile(q::QuantizedTile{T, Shape, Tile{T, Tuple{P, Q}}}, origin::NTuple{2, Integer}, shape::NTuple{2, Integer}) where {T, Shape, P, Q}
    per = Shape[2] ÷ Q
    (shape[1] == Shape[1] && first(origin) == 1 && (last(origin) - 1) % per == 0 && last(shape) % per == 0) ||
        kernel_problem("a part of a tile in low precision is whole columns of whole chunks of it, $per columns a chunk")
    codes = subtile(q.codes, (1, (last(origin) - 1) ÷ per + 1), (P, last(shape) ÷ per))
    return QuantizedTile{T, (Shape[1], Int(last(shape)))}(codes)
end
