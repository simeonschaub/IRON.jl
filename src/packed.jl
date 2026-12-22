# The host side of packed storage: an array of sub-byte microfloats whose memory is
# the device layout of `Packed` (see `device/packed.jl`).

"""
    code_byte(x) -> UInt8
    from_code_byte(F, byte) -> F

The code of microfloat `x` in the low bits of a byte, and the value of type `F`
with the code in the low bits of `byte`. The defaults reinterpret a byte-sized
type; an extension overloads them for types that need something else.
"""
code_byte(x) = reinterpret(UInt8, x)
from_code_byte(::Type{F}, byte::UInt8) where {F} = reinterpret(F, byte)

"""
    PackedArray{F,N} <: AbstractArray{F,N}
    PackedArray(data::Array{Packed{F},N})
    PackedArray{F}(undef, dims...)

An array of microfloats `F` narrower than a byte in packed storage. It indexes like
an `Array{F,N}`, and its memory, `parent(p)`, is the `Array{Packed{F},N}` a
packed [`Tile`](@ref) holds: `NPUArray(p)` uploads it as it is, and
`PackedArray(Array(x))` reads an `NPUArray{Packed{F}}` back. `PackedArray(x)` of
such an array on the NPU is what a tile kernel takes to load tiles of codes with
indices in codes (see [`nt.QuantizedTileArray`](@ref)).

The first dimension is a multiple of 64 for a 4-bit `F` and of 128 for a 6-bit
one. See [`Packed`](@ref) for the layout, and [`pack`](@ref) and [`unpack`](@ref).
"""
struct PackedArray{F, N, A <: AbstractArray{Packed{F}, N}} <: AbstractArray{F, N}
    data::A

    function PackedArray{F, N}(data::A) where {F, N, A <: Union{Array{Packed{F}, N}, NPUArray{Packed{F}, N}}}
        bits = code_bits(check_packing(F))
        group = UNIT_LANES * bytes_per_unit(bits)
        N >= 1 || error("IRON: packed storage needs at least one dimension")
        size(data, 1) % group == 0 || error(
            "IRON: packed $F is stored in groups of $group bytes along the first \
            dimension, which $(size(data, 1)) is not a multiple of"
        )
        return new{F, N, A}(data)
    end
end

PackedArray(data::Union{Array{Packed{F}, N}, NPUArray{Packed{F}, N}}) where {F, N} = PackedArray{F, N}(data)
PackedArray{F}(::UndefInitializer, dims::Dims{N}) where {F, N} =
    PackedArray{F, N}(fill!(Array{Packed{F}, N}(undef, packed_size(F, dims)), zero(Packed{F})))
PackedArray{F}(u::UndefInitializer, dims::Integer...) where {F} = PackedArray{F}(u, map(Int, dims))

Base.parent(p::PackedArray) = p.data

function Base.size(p::PackedArray{F}) where {F}
    bits = code_bits(microfloat_format(F))
    bytes = size(p.data)
    return (bytes[1] ÷ bytes_per_unit(bits) * codes_per_unit(bits), Base.tail(bytes)...)
end

# Where code `i` (from 1) along the first dimension is: the first byte of its unit,
# along that dimension, and the run of its group it belongs to, from 0.
@inline function code_position(bits::Int, i::Int)
    group, r = divrem(i - 1, UNIT_LANES * codes_per_unit(bits))
    run, lane = divrem(r, UNIT_LANES)
    return group * UNIT_LANES * bytes_per_unit(bits) + lane + 1, run
end

@inline unit_byte(data::Array, b::Int, m::Int, I::Int...) =
    reinterpret(UInt8, @inbounds data[b + UNIT_LANES * m, I...])
@inline set_unit_byte!(data::Array{T}, byte::UInt8, b::Int, m::Int, I::Int...) where {T} =
    @inbounds data[b + UNIT_LANES * m, I...] = reinterpret(T, byte)

# The code of run `run` (from 0) of the unit whose first byte is at `b` of `data`.
@inline function packed_code(data::Array, bits::Int, b::Int, run::Int, I::Int...)
    spare = spare_bits(bits)
    # A run after the first is in the upper bits of one byte.
    run > 0 && return unit_byte(data, b, run - 1, I...) >> spare
    code = 0x00
    for m in 0:(bytes_per_unit(bits) - 1)
        code |= (unit_byte(data, b, m, I...) & ((0x01 << spare) - 0x01)) << (spare * m)
    end
    return code
end

@inline function packed_code!(data::Array, code::UInt8, bits::Int, b::Int, run::Int, I::Int...)
    spare = spare_bits(bits)
    low = (0x01 << spare) - 0x01
    code &= (0x01 << bits) - 0x01
    if run > 0
        byte = unit_byte(data, b, run - 1, I...)
        set_unit_byte!(data, (byte & low) | (code << spare), b, run - 1, I...)
    else
        for m in 0:(bytes_per_unit(bits) - 1)
            byte = unit_byte(data, b, m, I...)
            set_unit_byte!(data, (byte & ~low) | ((code >> (spare * m)) & low), b, m, I...)
        end
    end
    return data
end

@inline function Base.getindex(p::PackedArray{F, N}, i::Int, I::Vararg{Int, M}) where {F, N, M}
    M == N - 1 || throw(ArgumentError("a PackedArray{$F, $N} takes $N subscripts"))
    @boundscheck checkbounds(p, i, I...)
    bits = code_bits(microfloat_format(F))
    b, run = code_position(bits, i)
    return from_code_byte(F, packed_code(p.data, bits, b, run, I...))
end

@inline function Base.setindex!(p::PackedArray{F, N}, v, i::Int, I::Vararg{Int, M}) where {F, N, M}
    M == N - 1 || throw(ArgumentError("a PackedArray{$F, $N} takes $N subscripts"))
    @boundscheck checkbounds(p, i, I...)
    bits = code_bits(microfloat_format(F))
    b, run = code_position(bits, i)
    packed_code!(p.data, code_byte(convert(F, v)), bits, b, run, I...)
    return p
end

"""
    pack(A::AbstractArray{F}) -> PackedArray{F}

`A`, an array of microfloats narrower than a byte, in packed storage.
"""
pack(A::AbstractArray{F, N}) where {F, N} = copyto!(PackedArray{F}(undef, size(A)), A)

"""
    unpack(p::PackedArray{F}) -> Array{F}
    unpack(data::Array{Packed{F}}) -> Array{F}

The codes of packed storage, one per element of an `Array`.
"""
unpack(p::PackedArray) = Array(p)
unpack(data::Array{<:Packed}) = unpack(PackedArray(data))

NPUArray(p::PackedArray) = NPUArray(p.data)
