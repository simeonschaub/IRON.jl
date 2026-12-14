# `vunpack`: reading a tile of packed codes or of MX blocks, 32 codes at a time.

# The format of the codes in a tile of element type `T`, or `nothing` if the tile
# is not one `vunpack` reads.
packed_format(::Type) = nothing
packed_format(::Type{Packed{F}}) where {F} = microfloat_format(F)
packed_format(::Type{MX{F}}) where {F} = mx_format(F)

# Why `vunpack(V, tile::T, k, ...)` cannot be compiled, or `nothing` if it can. `f`
# is the `packed_format` of the element type of `T`.
function unpack_obstacle(f, @nospecialize(V), @nospecialize(T), k)
    T <: Tile || return "$T is not a tile"
    eltype(T) <: Packed && return packed_unpack_obstacle(f, V, T, k)
    eltype(T) <: MX && return mx_unpack_obstacle(f, V, T, k)
    return "$T is not a tile of `Packed` codes or of `MX` blocks"
end

const CodeFormat = Union{MicrofloatFormat, ScaledInt8}

# Generated so that the answer is a constant to inference, which picks the method
# of `unpack_checked` with it. The format is an argument because a generated
# function cannot look it up: it does not see the methods the extensions add.
@generated can_unpack(f::CodeFormat, ::Type{V}, ::Type{T}, ::Val{k}) where {V, T, k} =
    unpack_obstacle(f.instance, V, T, k) === nothing

"""
    vunpack(Vec{32,BFloat16}, tile, k, I...) -> Vec{32,BFloat16}
    vunpack(Vec{32,BFloat16}, tile, k, g, I...) -> Vec{32,BFloat16}

Read 32 microfloat codes from a tile that does not store them one per byte, decoded
to `BFloat16`.

In the first form `tile` is a [`Tile`](@ref) of [`Packed`](@ref) codes and the
result is the `k`-th run of 32 codes of the group that starts at byte `I`. `k` is a
literal: 1 or 2 for a 4-bit format, whose group is 64 codes in 32 bytes, and 1 to 4
for a 6-bit format, whose group is 128 codes in 96 bytes.

```julia
# src::Tile{Packed{Float4_E2M1FN}, Tuple{32G}} holds 64G codes.
for g in 0:(G - 1)
    vstore!(vunpack(Vec{32, BFloat16}, src, 1, 32g + 1), dst, 64g + 1)
    vstore!(vunpack(Vec{32, BFloat16}, src, 2, 32g + 1), dst, 64g + 33)
end
```

In the second form `tile` is a tile of [`MX`](@ref) blocks and the result is the
values of one block, elements times scale, of the superblock of 32 blocks that
starts at byte `I`: block `k` of group `g`. A superblock of byte-sized elements is
32 groups of one block, so `k` is 1 and `g` is the block; with 4-bit elements it is
16 groups of two blocks, and with 6-bit elements 8 groups of four. `k` is a
literal and `g` may be computed.

```julia
# src::Tile{MX{Float8_E4M3FN}, Tuple{1056}} holds one superblock, 1024 values.
for g in 1:32
    vstore!(vunpack(Vec{32, BFloat16}, src, 1, g, 1), dst, 32g - 31)
end
```

`I` is the first byte of a group or superblock, so its offset along the first
dimension is a multiple of the bytes of one. As for [`vload`](@ref), a literal `I`
is checked and a computed one is the kernel's responsibility.
"""
Base.@constprop :aggressive @inline function vunpack(
        ::Type{V}, tile::Tile{T}, k::Int, I::Int...
    ) where {V <: Vec, T}
    return unpack_lanes(packed_format(T), V, tile, Val(k), I...)
end

# A call that `unpack_obstacle` has something to say about; the lowering says it.
@intrinsic vunpack_rejected(::Type{V}, tile::Tile, k)::V where {V}

@inline unpack_lanes(f, ::Type{V}, tile, k, I...) where {V} = vunpack_rejected(V, tile, k)
@inline unpack_lanes(f::CodeFormat, ::Type{V}, tile::T, k::Val, I::Int...) where {V, T} =
    unpack_checked(Val(can_unpack(f, V, T, k)), f, V, tile, k, I...)
@inline unpack_checked(::Val, f, ::Type{V}, tile, k, I...) where {V} = vunpack_rejected(V, tile, k)
@inline unpack_checked(::Val{true}, f, ::Type{V}, tile::Tile{<:Packed}, k, I::Int...) where {V} =
    vreinterpret(V, unpacked_bits(f, tile, k, I...))
@inline unpack_checked(
    ::Val{true}, f, ::Type{V}, tile::Tile{<:MX}, k, g::Int, I::Int...
) where {V} = vreinterpret(V, mx_block_bits(f, tile, k, g, I...))
