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
        step::NTuple{N, Integer} = shape, padding_mode = PaddingMode.Zero, edge = :pad, hold::Integer = 0, unsupported...,
    ) where {T, Chunk, State, N}
    check_view_keywords(values(unsupported))
    hold == 0 || kernel_problem("a memory tile does not hold several tiles of a matrix in low precision: load it without `hold`")
    dims, steps, ends = map(Int, shape), map(Int, step), edges(edge, Val(N))
    mode = padding(padding(padding_mode), ends)
    mode === PaddingMode.Zero || kernel_problem("a matrix in low precision is padded with zeros, so its tiles take no `padding_mode`")
    view = TiledView{
        TileArray{T, N}, chunk_size(Chunk, dims), chunk_size(Chunk, steps), PaddingMode.Zero,
        stored_edges(a, Val(dims), Val(steps), Val(ends)), 0,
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
        mac_part!(c, decode_columns!(columns, a, (p - 1) * C), b, (p - 1) * C, Val(C))
    end
    rest = U % C
    rest == 0 || mac_part!(c, decode_columns!(tile_view(Tile{BFloat16, Tuple{M, rest}}, columns, 0), a, U - rest), b, U - rest, Val(rest))
    return c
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
    c::Tile{Float32, Tuple{M, N}}, a::Tile, b::Tile{BFloat16, Tuple{K, N}}, columns::Tile, ::Val{Coded}, ::Val{U},
) where {M, N, K, Coded, U} = mac_decoded!(c, coded_tile(a, Val(Coded)), b, columns, Val(U))
mac_work(::Type{<:Tile{Float32, Tuple{M, N}}}, A::Type, B::Type, ::Val{Coded}, ::Val{U}) where {M, N, Coded, U} =
    (Tile{BFloat16, Tuple{M, min(U, DECODED_COLUMNS)}},)
mac_work(::Type{<:Tile{Float32, Tuple{M}}}, A::Type, B::Type, coded::Val{Coded}, u::Val) where {M, Coded} =
    mac_work(Tile{Float32, Tuple{M, 1}}, A, B, coded, u)
mac_work(::Type{<:Tile{Float32, Tuple{M, N}}}, A::Type, B::Type, ::Val{nothing}, ::Val) where {M, N} = ()
mac_work(::Type{<:Tile{Float32, Tuple{M}}}, A::Type, B::Type, ::Val{nothing}, ::Val) where {M} = ()
@inline coded_tile(a::Tile, ::Val{Tile}) = a
@inline coded_tile(a::Tile, ::Val{Q}) where {Q <: QuantizedTile} = Q(a)

# Columns of a tile in low precision, `nt.extract(q, (1, p), (M, U))`: those
# of its codes, where they are whole chunks.
@inline function extract(q::QuantizedTile{T, Shape, Tile{T, Tuple{P, Q}}}, index::NTuple{2, Integer}, shape::NTuple{2, Integer}) where {T, Shape, P, Q}
    per = Shape[2] ÷ Q
    (shape[1] == Shape[1] && first(index) == 1 && last(shape) % per == 0 && last(shape) <= Shape[2]) ||
        kernel_problem("a part of a tile in low precision is whole columns of whole chunks of it, $per columns a chunk")
    codes = extract(q.codes, (1, last(index)), (P, last(shape) ÷ per))
    return QuantizedTile{T, (Shape[1], Int(last(shape)))}(codes)
end

# How a tile of operand elements `T` is decoded, 32 codes at a time: `R` runs make
# up a group, which is 32 codes stored one per byte (`:bytes`), a group of packed
# codes, or a group of the blocks of an MX superblock.
struct Runs{Kind, R} end
runs(::Type{T}) where {T} = Runs{:bytes, 1}()
runs(::Type{Packed{F}}) where {F} = Runs{:packed, codes_per_unit(code_bits(microfloat_format(F)))}()
runs(::Type{MX{F}}) where {F} = Runs{:mx, mx_group_blocks(code_bits(mx_format(F)))}()

"""
    decode_tile!(src::Tile{T}, dst::Tile{BFloat16})

Decode a tile of an operand in lower precision into the `BFloat16` tile `dst`,
`D x E`. `src` is the `Q` chunks of the tile, each the elements of `E / Q` columns
of `dst` end to end (see `chunk_columns`): `Q = E` columns of `D` codes for a
microfloat stored one per byte, and chunks of whole groups of packed codes or of
whole MX superblocks otherwise.
"""
decode_tile!(src::Tile{T}, dst::Tile{BFloat16}) where {T} = decode_runs!(src, dst, runs(T))

# The loop body is written out for a span of whole groups and whole columns, in
# which every run of 32 codes has a fixed place.
@generated function decode_runs!(
        src::Tile{T, Tuple{P, Q, 1}}, dst::Tile{BFloat16, Tuple{D, E, 1}}, ::Runs{Kind, R},
    ) where {T, P, Q, D, E, Kind, R}
    c = E ÷ Q                              # columns of `dst` in a chunk
    codes = Kind === :mx ? MX_SUPERBLOCK * MX_BLOCK : D * c  # in a superblock, or in the chunk
    span = lcm(D, UNIT_LANES * R)
    (D % UNIT_LANES == 0 && E % Q == 0 && codes % span == 0) || error(
        "IRON: a $D x $E tile is not whole runs of $UNIT_LANES codes in $Q chunks of $T"
    )
    spans, columns, groups = codes ÷ span, span ÷ D, span ÷ (UNIT_LANES * R)
    superblocks = D * c ÷ codes
    bytes = P ÷ superblocks                # of a superblock, or of the chunk
    extent = bytes ÷ (codes ÷ (UNIT_LANES * R))  # of a group of packed codes
    V = Vec{UNIT_LANES, BFloat16}
    body = map(0:(span ÷ UNIT_LANES - 1)) do u
        group = :($groups * v + $(u ÷ R))
        column = :($c * (q - 1) + $(codes ÷ D) * s + $columns * v + $(UNIT_LANES * u ÷ D + 1))
        run = if Kind === :mx
            :(vunpack($V, src, $(u % R + 1), $group + 1, $bytes * s + 1, q, 1))
        elseif Kind === :packed
            :(vunpack($V, src, $(u % R + 1), $extent * $group + 1, q, 1))
        else
            :($V(vload(Vec{$UNIT_LANES, $T}, src, $UNIT_LANES * $group + 1, q, 1)))
        end
        :(vstore!($run, dst, $(UNIT_LANES * u % D + 1), $column, 1))
    end
    loop = quote
        for q in 1:$Q, s in 0:$(superblocks - 1), v in 0:$(spans - 1)
            $(body...)
        end
        return nothing
    end
    return Expr(:block, loop.args...)
end
