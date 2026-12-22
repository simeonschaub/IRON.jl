# The host side of MX blocks: an array of their values whose memory is the device
# layout of `MX` (see `device/mx.jl`).

"""
    MXArray{F,N} <: AbstractArray{Float32,N}
    MXArray(scales::AbstractArray{UInt8,N}, elements::AbstractArray{F,N})
    MXArray{F}(values::AbstractArray{<:Real}; clamp=true)
    MXArray(data::Array{MX{F},N})

An array of MX blocks with elements of type `F`, a microfloat or `Int8` (MXINT8,
whose elements count 64ths): 32 elements along the first dimension share a scale.
It indexes as the values, elements times scale, in `Float32`, which holds every
one of them exactly; a value beyond `Float32` is infinite. Its memory, `parent(mx)`, is the `Array{MX{F},N}` a [`Tile`](@ref) of
[`MX`](@ref) blocks holds.

`scales` has one scale code per block, so its first dimension is a 32nd of that of
`elements`, which is a multiple of 1024. [`scales`](@ref) and [`elements`](@ref scales)
give them back.

From `values`, each block is converted as the MX specification prescribes: its
scale is the largest power of two up to its largest magnitude, over the largest
power of two in `F`, and its elements are the values over the scale, rounded to
nearest, ties to even, and clamped to the largest of `F`. For `Int8` that is
127/64 in either direction: conversion leaves -128 unused. The values have to be
finite.

The clamp can change the largest value of a block even when it is an element times
a power of two. The top binade of `Float8_E4M3FN` ends at 1.75 x 2^8, so a block
whose largest magnitude is 240 = 1.875 x 2^7 gets the scale 2^-1, and 240, which
would be the element 480, becomes 448 x 2^-1 = 224. Pass scales and elements for
blocks that have to be exact, or convert with `clamp = false`: a block whose
largest magnitude would be clamped then takes the next scale up instead, under
which 240 is the element 240 and the smaller elements of the block are rounded one
bit coarser. That departs from the specification's conversion.

`NPUArray(mx)` uploads the memory as it is, after [`check_bf16_exact`](@ref): a
kernel decodes blocks to `BFloat16`, which cannot hold a nonzero value below
`2^-126`. `NPUArray(parent(mx))` uploads without the check; such a value then
decodes to zero. `MXArray(x)` of an `NPUArray{MX{F}}` is what a tile kernel
takes to load tiles of values with indices in values (see
[`nt.QuantizedTileArray`](@ref)).
"""
struct MXArray{F, N, A <: AbstractArray{MX{F}, N}} <: AbstractArray{Float32, N}
    data::A

    function MXArray{F, N}(data::A) where {F, N, A <: Union{Array{MX{F}, N}, NPUArray{MX{F}, N}}}
        superblock = mx_superblock_bytes(code_bits(check_mx(F)))
        N >= 1 || error("IRON: MX blocks need at least one dimension")
        size(data, 1) % superblock == 0 || error(
            "IRON: MX blocks of $F are stored in superblocks of $superblock bytes along \
            the first dimension, which $(size(data, 1)) is not a multiple of"
        )
        return new{F, N, A}(data)
    end
end

MXArray(data::Union{Array{MX{F}, N}, NPUArray{MX{F}, N}}) where {F, N} = MXArray{F, N}(data)
MXArray{F}(::UndefInitializer, dims::Dims{N}) where {F, N} =
    MXArray{F, N}(fill!(Array{MX{F}, N}(undef, mx_size(F, dims)), zero(MX{F})))

Base.parent(mx::MXArray) = mx.data

function Base.size(mx::MXArray{F}) where {F}
    bytes = size(mx.data)
    superblock = mx_superblock_bytes(code_bits(mx_format(F)))
    return (bytes[1] ÷ superblock * MX_SUPERBLOCK * MX_BLOCK, Base.tail(bytes)...)
end

# Where value `i` (from 1) along the first dimension is: the byte of its block's
# scale, the first byte of the unit its element is in, and the run of its group
# the element belongs to, from 0.
@inline function mx_position(bits::Int, i::Int)
    superblock, r = divrem(i - 1, MX_SUPERBLOCK * MX_BLOCK)
    block, lane = divrem(r, MX_BLOCK)
    group, run = divrem(block, mx_group_blocks(bits))
    base = superblock * mx_superblock_bytes(bits)
    return base + block + 1, base + MX_SUPERBLOCK + group * mx_group_bytes(bits) + lane + 1, run
end

@inline mx_code(data, bits::Int, b::Int, run::Int, I::Int...) =
    bits == 8 ? unit_byte(data, b, 0, I...) : packed_code(data, bits, b, run, I...)
@inline mx_code!(data, code::UInt8, bits::Int, b::Int, run::Int, I::Int...) =
    bits == 8 ? set_unit_byte!(data, code, b, 0, I...) : packed_code!(data, code, bits, b, run, I...)

# What an MX element stands for before scaling, the largest magnitude conversion
# gives one, and the element nearest to `v`, which is at most that.
element_value(element) = Float32(element)
element_value(element::Int8) = ldexp(Float32(element), -INT8_FRACTION_BITS)
largest_element(::Type{F}) where {F} = Float32(floatmax(F))
largest_element(::Type{Int8}) = element_value(typemax(Int8))
# The distance between the largest element, `largest`, and the one below it.
top_spacing(::MicrofloatFormat{S, E, M}, largest::Float32) where {S, E, M} = ldexp(1.0f0, exponent(largest) - M)
top_spacing(::ScaledInt8, largest::Float32) = ldexp(1.0f0, -INT8_FRACTION_BITS)
nearest_element(::Type{F}, v::Float32) where {F} = F(v)
nearest_element(::Type{Int8}, v::Float32) = Int8(round(ldexp(v, INT8_FRACTION_BITS), RoundNearest))

"""
    mx_value(scale::UInt8, element) -> Float32

The value of an MX element in a block with scale code `scale`.
"""
function mx_value(scale::UInt8, element)
    scale == MX_SCALE_NAN && return NaN32
    v = element_value(element)
    isfinite(v) || return v
    return ldexp(v, Int(scale) - MX_SCALE_BIAS)
end

@inline function Base.getindex(mx::MXArray{F, N}, i::Int, I::Vararg{Int, M}) where {F, N, M}
    M == N - 1 || throw(ArgumentError("an MXArray{$F, $N} takes $N subscripts"))
    @boundscheck checkbounds(mx, i, I...)
    bits = code_bits(mx_format(F))
    s, b, run = mx_position(bits, i)
    scale = reinterpret(UInt8, @inbounds mx.data[s, I...])
    return mx_value(scale, from_code_byte(F, mx_code(mx.data, bits, b, run, I...)))
end

"""
    scales(mx::MXArray) -> Array{UInt8}
    elements(mx::MXArray{F}) -> Array{F}

The scale code of every block of `mx`, and its elements.
"""
function scales(mx::MXArray{F, N}) where {F, N}
    bits = code_bits(mx_format(F))
    dims = size(mx)
    out = Array{UInt8, N}(undef, dims[1] ÷ MX_BLOCK, Base.tail(dims)...)
    for I in CartesianIndices(Base.tail(dims)), block in 1:size(out, 1)
        s, _, _ = mx_position(bits, MX_BLOCK * (block - 1) + 1)
        out[block, I] = reinterpret(UInt8, mx.data[s, I])
    end
    return out
end

function elements(mx::MXArray{F, N}) where {F, N}
    bits = code_bits(mx_format(F))
    dims = size(mx)
    out = Array{F, N}(undef, dims)
    for I in CartesianIndices(Base.tail(dims)), i in 1:dims[1]
        _, b, run = mx_position(bits, i)
        out[i, I] = from_code_byte(F, mx_code(mx.data, bits, b, run, Tuple(I)...))
    end
    return out
end

function MXArray(scales::AbstractArray{UInt8, N}, elements::AbstractArray{F, N}) where {F, N}
    dims = size(elements)
    mx = MXArray{F}(undef, dims)
    size(scales) == (dims[1] ÷ MX_BLOCK, Base.tail(dims)...) || error(
        "IRON: $(join(dims, 'x')) MX elements take scales of size \
        $(join((dims[1] ÷ MX_BLOCK, Base.tail(dims)...), 'x')), one per $MX_BLOCK elements \
        along the first dimension, not $(join(size(scales), 'x'))"
    )
    bits = code_bits(mx_format(F))
    for I in CartesianIndices(Base.tail(dims))
        for block in 1:size(scales, 1)
            s, _, _ = mx_position(bits, MX_BLOCK * (block - 1) + 1)
            mx.data[s, I] = reinterpret(MX{F}, scales[block, I])
        end
        for i in 1:dims[1]
            _, b, run = mx_position(bits, i)
            mx_code!(mx.data, code_byte(convert(F, elements[i, I])), bits, b, run, Tuple(I)...)
        end
    end
    return mx
end

function MXArray{F}(values::AbstractArray{<:Real, N}; clamp::Bool = true) where {F, N}
    format = check_mx(F)
    dims = size(values)
    (N >= 1 && dims[1] % (MX_SUPERBLOCK * MX_BLOCK) == 0) || mx_size(F, dims)
    largest = largest_element(F)
    scales = Array{UInt8, N}(undef, dims[1] ÷ MX_BLOCK, Base.tail(dims)...)
    elements = Array{F, N}(undef, dims)
    for I in CartesianIndices(Base.tail(dims)), block in 1:size(scales, 1)
        range = (MX_BLOCK * (block - 1) + 1):(MX_BLOCK * block)
        peak = maximum(i -> abs(Float32(values[i, I])), range)
        isfinite(peak) || error("IRON: MX blocks are built from finite values, got $peak")
        # The largest power of two up to the peak, over the largest one in `F`.
        e = peak == 0 ? -MX_SCALE_BIAS : exponent(peak) - exponent(largest)
        e = Base.clamp(e, -MX_SCALE_BIAS, MX_SCALE_BIAS)
        # The peak is clamped if it rounds past the largest element, with ties to
        # even as an element is rounded, on the spacing of the top binade. The
        # next scale up makes it half as large.
        spacing = top_spacing(format, largest)
        clamped = round(ldexp(peak, -e) / spacing, RoundNearest) * spacing > largest
        (!clamp && clamped && e < MX_SCALE_BIAS) && (e += 1)
        scales[block, I] = UInt8(e + MX_SCALE_BIAS)
        for i in range
            elements[i, I] = nearest_element(F, Base.clamp(ldexp(Float32(values[i, I]), -e), -largest, largest))
        end
    end
    return MXArray(scales, elements)
end

"""
    check_bf16_exact(mx::MXArray)

Throw unless a kernel decodes every value of `mx` exactly: `BFloat16` holds all of
them but the nonzero ones below `2^-126`, which decode to zero.
"""
function check_bf16_exact(mx::MXArray)
    for I in CartesianIndices(mx)
        v = mx[I]
        (v == 0 || !(abs(v) < floatmin(Float32))) && continue
        error(
            "IRON: MX value $v at $(Tuple(I)) is below 2^-126, the smallest a kernel \
            decodes to BFloat16 other than as zero; `NPUArray(parent(mx))` uploads the \
            blocks all the same"
        )
    end
    return nothing
end

function NPUArray(mx::MXArray)
    check_bf16_exact(mx)
    return NPUArray(mx.data)
end
