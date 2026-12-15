# Packed storage for microfloats narrower than a byte: two 4-bit codes to a byte,
# four 6-bit codes to three bytes.
#
# The vector unit shifts left and masks within a 16-bit lane, but its only
# right shift goes through an accumulator and takes signed lanes, and it has no
# cheap way to move bits from one lane to another. The layout is therefore made
# of what a decoder can pick up with those alone. A byte
# holds one code of `B` bits in its upper bits, where the decoder takes it without
# moving it (see `bf16_bits`), which leaves the `8 - B` bits below it spare. The
# spare bits of `U = B / (8 - B)` bytes hold one more code, lowest bits first, so a
# *unit* of `U` bytes holds `U + 1` codes: 2 codes in 1 byte for 4 bits, 4 codes in
# 3 bytes for 6 bits.
#
# A *group* is 32 units side by side: `32 (U + 1)` codes in `U` vectors of 32
# bytes, where lane `j` of the vectors, bytes `j`, `j + 32`, ... of the group, is
# one unit. The first 32 codes of the group are the ones in the spare bits, and
# the 32 codes after them are the ones in the upper bits of the first byte vector,
# and so on. For 4 bits that is code `j` in the low nibble of byte `j` and code
# `j + 32` in the high nibble.

"""
    Packed{F}

One byte of microfloat codes of type `F` in packed storage, the element type of a
packed [`Tile`](@ref) or [`NPUArray`](@ref). `F` is narrower than a byte: a 4-bit
format packs two codes to a byte and a 6-bit one four codes to three bytes.

The dimensions of a packed tile count bytes, so everything that moves or stores it
sees the bytes it occupies. The first dimension holds whole groups: it is a
multiple of 32 bytes (64 codes) for a 4-bit format and of 96 bytes (128 codes) for
a 6-bit one; [`packed_size`](@ref) converts a size in codes. A kernel reads a
packed tile with [`vunpack`](@ref); the host builds one with [`pack`](@ref).

Byte `j + 32m` of a group holds code `j + 32 (m + 1)` of the group in its upper
bits, and in the 2 or 4 bits below that a piece of code `j`, whose lowest bits are
in the byte with `m = 0`. For a 4-bit format, then, byte `j` has code `j` in its
low nibble and code `j + 32` in its high nibble.

A byte-sized `F` is stored one code per byte as a tile of `F` itself.
"""
primitive type Packed{F} 8 end

Base.zero(::Type{Packed{F}}) where {F} = reinterpret(Packed{F}, 0x00)

mlir_eltype(ctx::IR.Context, ::Type{<:Packed}) = mlir_eltype(ctx, Int8)

# Lanes of a byte vector, and so codes in each run that `vunpack` yields.
const UNIT_LANES = 32

code_bits(::MicrofloatFormat{S, E, M}) where {S, E, M} = S + E + M
# The bits of a byte below the code in its upper bits, and the bytes and codes in
# a unit of the packed layout of a `bits`-wide code.
spare_bits(bits::Int) = 8 - bits
bytes_per_unit(bits::Int) = bits ÷ spare_bits(bits)
codes_per_unit(bits::Int) = bytes_per_unit(bits) + 1

# Why `F`, whose format is `f`, has no packed storage, or `nothing` if it has.
function packing_obstacle(::Type{F}, f = microfloat_format(F)) where {F}
    f === nothing && return "$F is not a microfloat"
    why = bf16_obstacle(f)
    why === nothing || return "$f cannot be decoded to BFloat16: $why"
    bits = code_bits(f)
    bits < 8 || return "$F fills its byte; it is stored one code per byte as a tile of $F"
    bits % spare_bits(bits) == 0 || return "a code of $bits bits leaves $(spare_bits(bits)) \
        bits of its byte spare, which do not add up to another code"
    return offset_obstacle(f, spare_bits(bits))
end

function check_packing(::Type{F}) where {F}
    why = packing_obstacle(F)
    why === nothing || error("IRON: no packed storage for $F: $why")
    return microfloat_format(F)
end

"""
    packed_size(F, dims) -> Dims

The size in bytes of the packed storage of an array of `F` whose size in codes is
`dims`. The first dimension has to hold whole groups: a multiple of 64 codes for a
4-bit format, 128 for a 6-bit one.
"""
function packed_size(::Type{F}, dims::Dims) where {F}
    bits = code_bits(check_packing(F))
    group = UNIT_LANES * codes_per_unit(bits)
    isempty(dims) && error("IRON: packed storage needs at least one dimension")
    dims[1] % group == 0 || error(
        "IRON: packed $F is stored in groups of $group codes along the first \
        dimension, which $(dims[1]) is not a multiple of"
    )
    return (dims[1] ÷ group * UNIT_LANES * bytes_per_unit(bits), Base.tail(dims)...)
end
packed_size(::Type{F}, dims::Integer...) where {F} = packed_size(F, map(Int, dims))

# Why `vunpack(V, tile::T, k, ...)` cannot be compiled for a tile of `Packed`
# codes of format `f`, or `nothing` if it can.
function packed_unpack_obstacle(f, @nospecialize(V), @nospecialize(T), k)
    F = eltype(T).parameters[1]
    why = packing_obstacle(F, f)
    why === nothing || return why
    bits = code_bits(f)
    V === Vec{UNIT_LANES, Core.BFloat16} ||
        return "packed codes unpack to Vec{$UNIT_LANES, BFloat16}, not $V"
    group = UNIT_LANES * bytes_per_unit(bits)
    size(T)[1] % group == 0 || return "the first dimension of $T is not a multiple of \
        the $group bytes that a group of $(UNIT_LANES * codes_per_unit(bits)) codes takes"
    (k isa Int && 1 <= k <= codes_per_unit(bits)) || return "a group of packed $F is \
        $(codes_per_unit(bits)) runs of $UNIT_LANES codes, and the run to unpack is \
        named by a literal from 1 to $(codes_per_unit(bits)), not $k"
    return nothing
end

# The `m`-th byte vector (from 0) of the group at `I`, sign-extended to 16-bit lanes.
@inline function unit_bytes(tile::Tile{T}, m, i::Int, I::Int...) where {T}
    bytes = vload(Vec{UNIT_LANES, T}, tile, i + UNIT_LANES * m, I...)
    return vcast(Vec{UNIT_LANES, Int16}, vreinterpret(Vec{UNIT_LANES, Int8}, bytes))
end

@inline raised(x, n) = n == 0 ? x : x << n

# The code in the spare bits of the unit's bytes, in the low bits of each 16-bit
# lane: the spare bits of byte vector `m` are bits `spare * m` and up of it. The
# piece from the last byte keeps what is above it, which is above the code;
# `bf16_bits` ignores that. Written out for the format, so that it is one
# expression whatever the number of bytes.
@generated function spare_code(f::MicrofloatFormat, tile, I::Int...)
    spare = spare_bits(code_bits(f.instance))
    last = bytes_per_unit(code_bits(f.instance)) - 1
    pieces = map(0:last) do m
        x = :(unit_bytes(tile, $m, I...))
        m == last ? :(raised($x, $(spare * m))) :
            :(raised(low_bits($x, $spare), $(spare * m)))
    end
    return Expr(:block, Expr(:meta, :inline), foldl((a, b) -> :($a | $b), pieces))
end
@inline low_bits(x, n) = x & lit(x, (1 << n) - 1)

# The `k`-th run of 32 codes of the group at `I`, decoded: the first run is the
# codes in the spare bits, and run `k` after it the codes in the upper bits of
# byte vector `k - 2`.
@inline unpacked_bits(f::MicrofloatFormat, tile, ::Val{1}, I::Int...) =
    bf16_bits(f, spare_code(f, tile, I...))
@inline unpacked_bits(f::MicrofloatFormat, tile, ::Val{k}, I::Int...) where {k} =
    bf16_bits(f, unit_bytes(tile, k - 2, I...), Val(spare_bits(code_bits(f))), extended_sign(7))
