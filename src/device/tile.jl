# The array type a kernel sees, plus the intrinsics the kernel compiler maps onto
# memref operations.

"""
    Tile{T,Dims}

A tile of device memory, as seen from inside a kernel. `T` is the element type and
`Dims` is a `Tuple` type of the extents in Julia's own order, e.g.
`Tile{Int32,Tuple{1024}}` and `Tile{Float32,Tuple{8,16}}`.

A tile is **column-major**, the convention Julia arrays follow: the first subscript
varies fastest and a `Tile{T,Tuple{M,N}}` is stored one column at a time. An MLIR
memref is row-major, so the same storage is a memref of the *reversed* shape --
`Tile{Float32,Tuple{8,16}}` lowers to `memref<16x8xf32>`, and a subscript `[i, j]`
lowers to the memref subscript `[j, i]`. That keeps the fastest-varying Julia
dimension the contiguous one, which is what a `vector.load` reads along and what a
host `NPUArray`'s column-major buffer already holds, so no transpose ever runs
between host and device. See [`memref_type`](@ref) and `subscripts!`.

A `Tile` has no host representation and is never constructed on the host: it
exists so that a kernel can be type-inferred against it, and its
`getindex`/`setindex!` are markers that the kernel compiler rewrites into
`memref.load`/`memref.store`. A kernel reads its extents with `size`, `length`,
`ndims` and `axes`, which are constants of its type. In a tile kernel,
`Tile{T}(undef, dims...)` and `zeros(T, dims...)` are tiles of the core's own
(see [`IRON.NPUTile`](@ref)).

Indexing is 1-based as everywhere else in Julia, and takes one subscript per
dimension; the compiler subtracts the offset when lowering to the underlying
0-based memref.
"""
struct Tile{T, Dims}
    # Never read, and no `Tile` is ever built. The field keeps `Tile` from being a
    # singleton type: [`acquire!`](@ref) returns a tile, and inference replaces a
    # value of singleton type with its one instance, which would detach every use
    # of the tile from the acquire that produced it.
    buffer::Ptr{T}
end

Base.eltype(::Type{Tile{T, Dims}}) where {T, Dims} = T
Base.size(::Type{Tile{T, Dims}}) where {T, Dims} = tuple(Dims.parameters...)
Base.ndims(::Type{Tile{T, Dims}}) where {T, Dims} = length(Dims.parameters)
Base.length(T::Type{<:Tile}) = prod(size(T))
Base.sizeof(::Type{Tile{T, Dims}}) where {T, Dims} = length(Tile{T, Dims}) * sizeof(T)

# A tile in a kernel has the size of its type.
Base.eltype(t::Tile) = eltype(typeof(t))
Base.size(t::Tile) = size(typeof(t))
Base.size(t::Tile, d::Integer) = size(typeof(t))[d]
Base.ndims(t::Tile) = ndims(typeof(t))
Base.length(t::Tile) = length(typeof(t))
Base.axes(t::Tile) = map(Base.OneTo, size(t))

# These two bodies are never executed and never lowered; only the call itself is
# meaningful. But they must be opaque to inference: a body that returns a literal
# lets inference conclude the load is `Const(0)` and constant-fold the arithmetic
# that consumes it, silently erasing the kernel. `inferencebarrier` keeps the
# result typed as `T` while blocking constant propagation, and `@noinline` keeps
# the call visible in the IR instead of being inlined into its (meaningless) body.
# The value behind the barrier does not matter. It is not one of `T`, which would
# need a method for every element type.

@noinline function Base.getindex(tile::Tile{T}, I::Int...) where {T}
    return Base.inferencebarrier(nothing)::T
end

@noinline function Base.setindex!(tile::Tile{T}, v::T, I::Int...) where {T}
    Base.donotdelete(tile, v, I)
    return nothing
end

"""
    mlir_eltype(ctx, T) -> IR.Type

The MLIR type that a tile element of Julia type `T` lowers to.

Overload this for element types MLIR.jl does not already map, which is how the
microfloat formats are attached -- see `ext/`.
"""
mlir_eltype(ctx::IR.Context, ::Type{T}) where {T} = IR.Type(T; context = ctx)
# The `arith` dialect takes signless integers only; signedness is a property of the
# operation (`extui` or `extsi`), not of the type.
mlir_eltype(ctx::IR.Context, ::Type{T}) where {T <: Unsigned} = IR.Type(signed(T); context = ctx)

"""
    bitwidth(T) -> Int

Width of `T` in bits as it is stored, used to pick between widening and narrowing
conversions and to find how many elements fill a vector register. A microfloat
narrower than a byte is stored one per byte and counts as 8 bits.
"""
bitwidth(::Type{T}) where {T} = 8 * sizeof(T)

# What the memory of a core and its streams hold for a `T`: a byte for a `Bool`, 0 for `false`
# (see `mask_bytes`).
stored_type(@nospecialize(T)) = T === Bool ? Int8 : T
stored_tile(::Type{Tile{T, Dims}}) where {T, Dims} = Tile{stored_type(T), Dims}

"""
    memref_type(ctx, ::Type{Tile{T,Dims}}) -> IR.Type

The `memref` type a `Tile` lowers to.

A `Tile` is column-major but a memref is row-major, so the extents are reversed:
`Tile{Float32,Tuple{8,16}}` becomes `memref<16x8xf32>`. This is the same
column-major-to-row-major reversal cuTile makes at its Julia boundary, and it is
paired with the subscript reversal in `subscripts!`. The reversed memref is a plain
contiguous (identity-layout) one, so the fast Julia dimension stays unit-stride and
`vector.load`/`vector.store` -- which walk the memref's minor dimension -- read and
write down a column.
"""
function memref_type(ctx::IR.Context, @nospecialize(tile::Type{<:Tile}))
    # Read from the parameters, so that this is compiled once and not for
    # every size of tile.
    T, Dims = tile.parameters[1]::Type, tile.parameters[2]::Type
    dims = reverse(Int[Dims.parameters...])
    element = mlir_eltype(ctx, stored_type(T))
    return IR.Type(API.mlirMemRefTypeContiguousGet(element, length(dims), dims, IR.Attribute()))
end

"""
    objectfifo_type(ctx, ::Type{<:Tile}) -> IR.Type

The `!aie.objectfifo<memref<...>>` type for a FIFO carrying this tile.
"""
objectfifo_type(ctx::IR.Context, @nospecialize(T::Type{<:Tile})) =
    parse(IR.Type, "!aie.objectfifo<$(memref_type(ctx, T))>"; context = ctx)
