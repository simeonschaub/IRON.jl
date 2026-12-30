# Vector kernels.
#
# Scalar float arithmetic on a core is a call of a software routine per operation
# (see `emit_core_float!`). Float throughput lives in the vector unit, and
# reaching it needs no knowledge of `aievec` here: aiecc already runs
# `convert-vector-to-aievec` over every AIE2/AIE2p core, and that pipeline "ingests
# arbitrary MLIR Vector code". So a kernel that says `vector<16xbf16>` arrives at
# the same `mac_elem` intrinsic the C++ kernels reach through `aie::mmul`.
#
# `Vec{N,T}` is how a kernel says that. It is IRON's own rather than `SIMD.Vec`,
# which restricts its element type to a fixed list that `BFloat16` is not on --
# and bf16 is not incidental here but the whole point, since the MAC multiplies
# bf16 and accumulates into f32, and an f32 `vector.fma` lowers *only* when both
# operands come from an `arith.extf` on bf16.
#
# Like `Tile`, this is a marker type: it is never constructed and never runs. Its
# operators exist to be inferred, and the kernel compiler rewrites them into the
# `vector` dialect.

"""
    Vec{N,T}

A vector of `N` lanes of `T`, as seen from inside a kernel: `vector<NxT>`.

`N` is the *hardware's* width, not the algorithm's. `convert-vector-to-aievec`
lowers `vector.fma` only for f32 at 16 lanes and bf16 at 16 or 32, matching AIE2's
512-bit vector registers; a `vector<8xf32>` matches no pattern and aiecc stops with
`failed to legalize operation 'vector.fma'`.

Any element type [`mlir_eltype`](@ref) knows is allowed, `BFloat16` and the
microfloat formats included. A vector of microfloats is its codes, one per byte,
and the only thing to do with it is to convert it to `BFloat16`. Lanes of
`Float16` are loaded, stored and moved only: the vector unit computes with
`BFloat16` and `Float32`, and arithmetic or a conversion of `Float16` lanes is a
[`KernelError`](@ref).
"""
struct Vec{N, T}
    # Never read, and no `Vec` is ever built. The field is here so that `Vec` is not
    # a singleton: a type with one inhabitant lets inference replace any value of it
    # with that constant, and every intrinsic below would come back as a folded
    # `Vec{N,T}()` rather than a value the kernel compiler can lower. `Tile` gets
    # away with being empty only because nothing returns one.
    data::NTuple{N, T}
end

Base.eltype(::Type{Vec{N, T}}) where {N, T} = T
Base.length(::Type{Vec{N, T}}) where {N, T} = N
lanes(::Type{Vec{N, T}}) where {N, T} = N

"""
    Mat{R,C,T}

An `R`x`C` matrix of `T` held in vector registers, as seen from inside a kernel.
It is the operand of [`vmatmul`](@ref), the matrix multiply-accumulate of the
vector unit, and like [`Vec`](@ref) it is a marker type that is never constructed.

A `Mat` is column-major like a [`Tile`](@ref): [`vload`](@ref) reads its `R * C`
elements from contiguous tile memory one column after another.
"""
struct Mat{R, C, T}
    # Never read; present for the same reason as `Vec`'s field.
    data::NTuple{C, NTuple{R, T}}
end

Base.eltype(::Type{Mat{R, C, T}}) where {R, C, T} = T
Base.size(::Type{Mat{R, C, T}}) where {R, C, T} = (R, C)
Base.length(::Type{Mat{R, C, T}}) where {R, C, T} = R * C
lanes(::Type{Mat{R, C, T}}) where {R, C, T} = R * C

# The intrinsics. None of them constructs a `Vec` or `Mat`; the declared return
# type is all inference sees of the result.

"""
    vload(Vec{N,T}, tile, I...) -> Vec{N,T}
    vload(Mat{R,C,T}, tile, I...) -> Mat{R,C,T}

Read `N` (or `R * C`) contiguous elements from `tile` starting at `I`, as one
`vector.load`.

The address should be aligned: the element offset of `I` within the tile a multiple
of the number of elements in a 512-bit register (16 for 32-bit elements, 32 for
16-bit, 64 for 8-bit), or of the vector length when that is smaller. The vector unit
has no other loads and stores, so where the compiler of the cores cannot tell from
the subscript that it is aligned, it takes the access apart into smaller ones: the
values are right, and a loop of such accesses was up to 4 times slower. It can tell
from a constant multiple, as `16k - 15` for the vector `k` of 16 elements, and not
from a number that the core reads. A start index that is known when the kernel is
compiled is checked, and one that is not aligned is rejected.
"""
@intrinsic vload(::Type{Vec{N, T}}, tile::Tile, I::Int...)::Vec{N, T} where {N, T}
@intrinsic vload(::Type{Mat{R, C, T}}, tile::Tile, I::Int...)::Mat{R, C, T} where {R, C, T}

"""
    vstore!(v, tile, I...)

Write the lanes of the [`Vec`](@ref) or [`Mat`](@ref) `v` to `tile` starting at
`I`, as one `vector.store`. The address should be aligned as for [`vload`](@ref).
"""
@intrinsic vstore!(v::Union{Vec, Mat}, tile::Tile, I::Int...)::Nothing

"""
    Cursor{T}

A place in the memory of a core that a loop moves along, as seen from inside a kernel: a
pointer to an element of `T`. [`cursor`](@ref) makes one from a tile, [`stepped`](@ref)
one further on, and [`vload`](@ref) and [`vstore!`](@ref) take one in place of a tile and
its subscripts, with the same rules for the address.

A load and a step of its address by a constant are one instruction of a core. The compiler
of the cores finds that in a loop that carries a cursor, and not in one that computes
subscripts, which are integers of 64 bits: a loop over the products of blocks of `Int8`
is 4 cycles for 4 products with cursors, and 11 with subscripts.
"""
struct Cursor{T}
    # Never read; present for the same reason as `Vec`'s field.
    data::T
end

"""
    cursor(tile, offset) -> Cursor

The place of the element of `tile` with `offset` elements before it.
"""
@intrinsic cursor(tile::Tile{T}, offset::Int)::Cursor{T} where {T}

"""
    stepped(c::Cursor, n) -> Cursor

The place `n` elements after `c`.
"""
@intrinsic stepped(c::Cursor{T}, n::Int)::Cursor{T} where {T}

@intrinsic vload(::Type{Vec{N, T}}, c::Cursor{T})::Vec{N, T} where {N, T}
@intrinsic vload(::Type{Mat{R, C, T}}, c::Cursor{T})::Mat{R, C, T} where {R, C, T}
@intrinsic vstore!(v::Union{Vec{N, T}, Mat{N, <:Any, T}}, c::Cursor{T})::Nothing where {N, T}

"""
    vbroadcast(Vec{N,T}, x) -> Vec{N,T}
    vbroadcast(Mat{R,C,T}, x) -> Mat{R,C,T}

Splat scalar `x` across every lane, as one `vector.broadcast`.
"""
@intrinsic vbroadcast(::Type{Vec{N, T}}, x)::Vec{N, T} where {N, T}
@intrinsic vbroadcast(::Type{Mat{R, C, T}}, x)::Mat{R, C, T} where {R, C, T}

"""
    vconvert(Vec{N,T}, v) -> Vec{N,T}

Convert `v` lane-wise to element type `T`, as one `arith.extf`/`truncf` over
vectors, or an integer extension or truncation.

Widening bf16 to f32 is the case that matters: it is what makes an f32
`vector.fma` legal, and the only way to a float multiply on this hardware.

A vector of a microfloat type (see [`microfloat_format`](@ref)) converts to
`BFloat16`, and only to that, by being decoded with integer operations on 16-bit
lanes. Those are vector instructions at 32 lanes only, so the conversion is from
a `Vec{32,T}` to a `Vec{32,BFloat16}`. Nothing converts to a microfloat.
"""
vconvert(::Type{Vec{N, T}}, v::Vec{N, S}) where {N, T, S} =
    convert_lanes(microfloat_format(S), Vec{N, T}, v)

# One conversion op over vectors: what `vconvert` is for all but microfloat lanes.
@intrinsic vcast(::Type{Vec{N, T}}, v::Vec{N, S})::Vec{N, T} where {N, T, S}

"""
    vsrs(Vec{N,T}, v, shift) -> Vec{N,T}

Shift the signed integer lanes of `v` right by `shift` bits, round to nearest
with halves upwards (towards positive infinity), and saturate to the narrower
integer `T`, as one `aievec.srs`: the vector unit's way from an accumulator to a
result. See [`shift_round_saturate`](@ref) for the same on a number.

How the vector unit rounds is a setting of the whole core. In a core with a `vsrs`
whose shift is not a constant zero, vector operations with `BFloat16` results
round halves upwards as well, rather than to the nearest even value as in other
cores. A conversion of integer lanes to a narrower type keeps the low bits in a
core with a `vsrs` as in others.

A product in block floating point (`nt.bfp16`) and one of `Mat{4,8,BFloat16}` by
`Mat{8,4,BFloat16}` ([`vmatmul`](@ref)) need halves rounded to even, so a core with
one of them and such a `vsrs` is an error.
"""
@intrinsic vsrs(::Type{Vec{N, T}}, v::Vec{N, S}, shift::Int32)::Vec{N, T} where {N, T, S}
@intrinsic vsrs(::Type{Mat{R, C, T}}, v::Mat{R, C, S}, shift::Int32)::Mat{R, C, T} where {R, C, T, S}

"""
    vups(Mat{8,8,Int32}, m, Val(shift)) -> Mat{8,8,Int32}

The elements of `m`, a block of `Int8` or `Int16`, times `2^shift`, as one `aievec.ups`: the way
of a result back into an accumulator, which [`vsrs`](@ref) with the same shift undoes.
"""
@intrinsic vups(::Type{Mat{R, C, S}}, m::Mat{R, C, T}, ::Val{Shift})::Mat{R, C, S} where {R, C, S, T, Shift}

"""
    vreduce_add(v) -> T
    vreduce_max(v) -> T

The sum and the largest of the lanes of `v` as a number, each one
`vector.reduction`.
"""
function vreduce_add end
@intrinsic vreduce_add(v::Vec{N, T})::T where {N, T}
@intrinsic vreduce_max(v::Vec{N, T})::T where {N, T}

for op in (:vadd, :vsub, :vmul, :vdiv, :vmax, :vmin)
    @eval @intrinsic $op(a::Vec{N, T}, b::Vec{N, T})::Vec{N, T} where {N, T}
end

"""
    vwindow(a::Vec{N,T}, b::Vec{N,T}, r) -> Vec{N,T}

Lanes `r` to `r + N - 1` (counted from 0) of `a` followed by `b`, as one
concatenate-and-shift instruction. The lanes fill a vector register (512 bits). `r`
is in `0:N`; a computed one is not checked.

This is how a kernel reads `N` elements that do not start on a register boundary,
which [`vload`](@ref) cannot do: load the two aligned vectors that cover them and
take the window.
"""
@intrinsic vwindow(a::Vec{N, T}, b::Vec{N, T}, r::Int)::Vec{N, T} where {N, T}

"""
    SHUFFLE_MODES

The names of the shuffle modes of the vector unit of an NPU2, in the order of
their numbers from 0 on. A mode `t<W>_<R>x<C>` takes pieces of `W` bits that are
an `R x C` matrix row by row and gives its transpose, in every block of that
size of a register. With `_lo` or `_hi` the matrix is of two registers, 128
bytes, and the result is the first or the second half of its transpose. With
`_flip` the pieces of a block come out in reverse order.
"""
const SHUFFLE_MODES = Tuple(
    Symbol.(
        split(
            "t8_64x2_lo t8_64x2_hi t16_32x2_lo t16_32x2_hi t32_16x2_lo t32_16x2_hi t64_8x2_lo t64_8x2_hi \
            t128_4x2_lo t128_4x2_hi t256_2x2_lo t256_2x2_hi t128_2x4_lo t128_2x4_hi t64_2x8_lo t64_2x8_hi \
            t32_2x16_lo t32_2x16_hi t16_2x32_lo t16_2x32_hi t8_2x64_lo t8_2x64_hi t512_1x2_lo t512_1x2_hi \
            t16_16x4_lo t16_16x4_hi t16_4x16_lo t16_4x16_hi t16_8x4 t16_4x8 t32_8x4_lo t32_8x4_hi t32_4x8_lo \
            t32_4x8_hi t32_4x4 t8_8x8 t8_16x4 t8_4x16 t16_1x2_flip t16_4x4 t16_4x2 t16_2x4 t16_8x2 t16_2x8 \
            t16_16x2 t16_2x16 t8_8x4 t8_4x8 t32_8x2 t32_2x8 t64_4x2 t64_2x4 t16_8x8_lo t16_8x8_hi \
            t32_1x16_flip t8_1x4_flip"
        )
    )
)

# What the name of a shuffle mode says: the bits of a piece, the rows and columns of
# a block, whether it takes two vectors, and which half of the result or a reversal.
function shuffle_shape(mode)
    m = mode in SHUFFLE_MODES ? match(r"^t(\d+)_(\d+)x(\d+)(_lo|_hi|_flip)?$", String(mode)) : nothing
    m === nothing && error("IRON: the vector unit has no shuffle mode $(repr(mode)); `IRON.SHUFFLE_MODES` lists them")
    bits, rows, columns = parse.(Int, m.captures[1:3])
    return (; bits, rows, columns, two = m[4] in ("_lo", "_hi"), hi = m[4] == "_hi", flip = m[4] == "_flip")
end

"""
    shuffled_bytes(mode) -> Vector{Int}

Where each of the 64 bytes of [`vshuffled`](@ref) with `mode` comes from: its
place, from 1, in the bytes of the first vector followed by those of the second.
"""
function shuffled_bytes(mode)
    s = shuffle_shape(mode)
    piece, pieces = s.bits ÷ 8, s.rows * s.columns
    block = piece * pieces
    return map(0:63) do out
        at = s.hi ? out + 64 : out
        element = at % block ÷ piece
        from = s.flip ? pieces - 1 - element : (element % s.rows) * s.columns + element ÷ s.rows
        (at ÷ block) * block + from * piece + at % piece + 1
    end
end

"""
    vshuffled(a::Vec{N,T}, [b::Vec{N,T},] Val(mode)) -> Vec{N,T}

The bytes of `a`, or of `a` followed by `b`, in the order of the shuffle `mode`
of the vector unit, one of [`SHUFFLE_MODES`](@ref), as one instruction (see
[`shuffled_bytes`](@ref)). The vectors are of 64 bytes, a mode with `_lo` or
`_hi` takes two of them and any other one, and the lanes are no wider than the
pieces the mode moves, so that they stay whole.
"""
@intrinsic vshuffled(a::Vec{N, T}, b::Vec{N, T}, ::Val{Mode})::Vec{N, T} where {N, T, Mode}
@intrinsic vshuffled(a::Vec{N, T}, ::Val{Mode})::Vec{N, T} where {N, T, Mode}

# vzip(a, b, Val(half)) -> Vec
#
# The pieces of 8 bytes of two vectors of 64 bytes in turn, one of `a` and one
# of `b`: of what that gives, the first (`half = 1`) or the second (`half = 2`)
# 64 bytes.
@inline vzip(a::Vec{N, T}, b::Vec{N, T}, ::Val{1}) where {N, T} = vshuffled(a, b, Val(:t64_2x8_lo))
@inline vzip(a::Vec{N, T}, b::Vec{N, T}, ::Val{2}) where {N, T} = vshuffled(a, b, Val(:t64_2x8_hi))

# vinterleave(a, b, Val(half)) -> Vec
#
# The lanes of two vectors of 16 lanes of 32 bits in turn, one of `a` and one
# of `b`: of the 32 lanes that gives, the first 16 (`half = 1`) or the last 16
# (`half = 2`).
@inline vinterleave(a::Vec{16, T}, b::Vec{16, T}, ::Val{1}) where {T} = vshuffled(a, b, Val(:t32_2x16_lo))
@inline vinterleave(a::Vec{16, T}, b::Vec{16, T}, ::Val{2}) where {T} = vshuffled(a, b, Val(:t32_2x16_hi))

# vjoined(a, b) -> Vec, vhalf(v, Val(half)) -> Vec
#
# The lanes of two vectors one after the other, 16 in all, and the first
# (`half = 1`) or the second (`half = 2`) 8 lanes of a vector of 16. Of lanes
# of 32 bits each is one instruction.
@intrinsic vjoined(a::Vec{8, T}, b::Vec{8, T})::Vec{16, T} where {T}
@intrinsic vhalf(v::Vec{16, T}, ::Val{Half})::Vec{8, T} where {T, Half}
# The same for lanes of 16 and of 8 bits, and two vectors of 64 bytes as one of 128.
@intrinsic vjoined(a::Vec{16, T}, b::Vec{16, T})::Vec{32, T} where {T}
@intrinsic vhalf(v::Vec{32, T}, ::Val{Half})::Vec{16, T} where {T, Half}
@intrinsic vjoined(a::Vec{32, T}, b::Vec{32, T})::Vec{64, T} where {T}
@intrinsic vhalf(v::Vec{64, T}, ::Val{Half})::Vec{32, T} where {T, Half}
# The least that a core stores, 16 bytes, of lanes of 32 bits.
@intrinsic vhalf(v::Vec{8, T}, ::Val{Half})::Vec{4, T} where {T, Half}

# `&`, `|`, `xor`, `<<` and `>>` on integer vectors. The vector unit has them for
# some lane widths and counts only; see `INTEGER_VECTORS`.
for op in (:vand, :vor, :vxor, :vshl, :vshr)
    @eval @intrinsic $op(a::Vec{N, T}, b::Vec{N, T})::Vec{N, T} where {N, T <: Integer}
end

"""
    v >> n

The signed integer lanes of `v` shifted right by `n` bits, keeping their sign,
for a vector that fills a 512-bit register: 64 lanes of 8 bits, 32 of 16 or 16 of
32. Other vectors and unsigned lanes are rejected when the kernel is compiled,
and there is no `>>>`.

The shift is a pair of vector instructions, through an accumulator and the
narrowing of [`vsrs`](@ref). It rounds down however the core rounds, and
leaves that as it is.

Any `n` gives what Julia gives for a single integer: a count of the width of a
lane or more leaves the sign in every bit, and a negative one shifts left, as
`v << -n`. A count that is a constant of the kernel costs nothing for that; one
known only when the core runs is compared before the shift, once for all lanes,
and only with the width if its type is unsigned.
"""
Base.:>>(a::Vec, n::Integer) = n >= zero(n) ? shifted_right(a, unsigned(n)) : shifted_left(a, unsigned(-n))

"""
    v << n

The integer lanes of `v` shifted left by `n` bits. As for a single integer, a
count of the width of a lane or more gives zero, and a negative one shifts right,
as `v >> -n`. There is no `>>` of unsigned lanes, so for those a count known only
when the core runs has to be of an unsigned type (`n % UInt32`).
"""
Base.:<<(a::Vec, n::Integer) = n >= zero(n) ? shifted_left(a, unsigned(n)) : shifted_right(a, unsigned(-n))

Base.:>>(a::Vec, n::Unsigned) = shifted_right(a, n)
Base.:<<(a::Vec, n::Unsigned) = shifted_left(a, n)

# The shifts by a count that is not negative. The vector unit's own leave the
# lanes undefined for a count of their width or more. The count is compared in
# its own type: a core has registers of 32 bits.
shifted_left(a::Vec{N, T}, n::Unsigned) where {N, T} =
    n >= oftype(n, 8 * sizeof(T)) ? zero(a) : vshl(a, Vec{N, T}(n % T))
shifted_right(a::Vec{N, T}, n::Unsigned) where {N, T} =
    vshr(a, Vec{N, T}(min(n, oftype(n, 8 * sizeof(T) - 1)) % T))

"""
    vlt(a, b) -> Vec{N,Bool}
    vle(a, b) -> Vec{N,Bool}
    veq(a, b) -> Vec{N,Bool}
    vne(a, b) -> Vec{N,Bool}

Lane-wise `a < b`, `a <= b`, `a == b` and `a != b`, as a mask for
[`vselect`](@ref). Integer lanes compare at 32 or 64 lanes of 16 bits and 16 of 32
for `vlt` and `vle`, and at 16 to 64 lanes of 16 bits and 16 or 32 lanes of 32 bits
for `veq` and `vne`; there is no comparison of 8-bit lanes, only their `max` and
`min`. 64 lanes of 16 bits are ordered as signed numbers only, by `vlt` and `vle` as
by `max` and `min`.

Of floats, 16 or 32 lanes of `BFloat16` compare, as numbers: negative zero is
equal to zero, and a NaN is neither less than nor equal to anything. There is no
`vne` of them, which the unit would give as false for a NaN.
"""
function vlt end
for op in (:vlt, :veq)
    @eval @intrinsic $op(a::Vec{N, T}, b::Vec{N, T})::Vec{N, Bool} where {N, T}
end

"""
    vselect(mask, a, b) -> Vec

Lane-wise `mask ? a : b`, for integer and `BFloat16` lanes. `Float32` lanes are
selected as their bits (see [`vreinterpret`](@ref)).
"""
@intrinsic vselect(mask::Vec{N, Bool}, a::Vec{N, T}, b::Vec{N, T})::Vec{N, T} where {N, T}

"""
    vreinterpret(Vec{N,T}, v::Vec{M,S}) -> Vec{N,T}

The bits of `v` as `N` lanes of `T`. The two vectors must have the same size in
bits: the same number of lanes of equally wide elements, or, say, 32 lanes of 16
bits for 16 lanes of 32, lane `i` of `v` then being lanes `2i - 1` (its low half)
and `2i` of the result.
"""
@intrinsic vreinterpret(::Type{Vec{N, T}}, v::Vec{M, S})::Vec{N, T} where {N, T, M, S}

"""
    vfma(a, b, c) -> Vec

`a * b + c`. Of `BFloat16` lanes, and of `Float32` lanes whose two factors were both
widened from `BFloat16`, it is one `vector.fma`, the multiply-accumulate the vector
unit is built around. It is three if one factor was or is a number that a `BFloat16` holds,
such as `3.0f0`, and eight if none was, as in a product
(see [`*`](@ref Base.:*(::Vec{N, Float32}, ::Vec{N, Float32}) where {N})).
"""
@intrinsic vfma(a::Vec{N, T}, b::Vec{N, T}, c::Vec{N, T})::Vec{N, T} where {N, T}

"""
    vmatmul(a::Mat{R,K,T}, b::Mat{K,C,T}, acc::Mat{R,C,S}) -> Mat{R,C,S}

`a * b + acc` in one instruction of the vector unit's matrix multiplier, emitted
as a `vector.contract` that aiecc lowers to `aievec.matmul_aie2p`.

The shapes and types are the hardware's. On AIE2P (`npu2`):

| `a`             | `b`             | `acc`           | products |
|:----------------|:----------------|:----------------|---------:|
| `Mat{8,8,Int8}` | `Mat{8,8,Int8}` | `Mat{8,8,Int32}` | 512     |
| `Mat{4,8,BFloat16}` | `Mat{8,4,BFloat16}` | `Mat{4,4,Float32}` | 128 |

Integer accumulation wraps on overflow. A product of two `BFloat16` is exact in
`Float32`, and the sums are rounded to `Float32`.

A first factor `Mat{8,8,BFloat16}` is an error when the kernel is compiled. For
that shape the multiplier rounds both factors to blocks of 8 numbers that share
an exponent, which leaves an error of about 1% in the result.

    vmatmul(a::Mat{8,8,Int8}, b::Mat{8,8,Int8}) -> Mat{8,8,Int32}

`a * b`, which takes no register of zeros to add to.
"""
@intrinsic vmatmul(
    a::Mat{R, K, T}, b::Mat{K, C, T}, acc::Mat{R, C, S}
)::Mat{R, C, S} where {R, K, C, T, S}
@intrinsic vmatmul(a::Mat{8, 8, Int8}, b::Mat{8, 8, Int8})::Mat{8, 8, Int32}

"""
    vtranspose(a::Mat{R,C,T}) -> Mat{C,R,T}
    transpose(a::Mat)

The transpose of `a`, as one shuffle instruction of the vector unit, for the
shapes of 64 bytes that it has a mode of one vector for (see
[`SHUFFLE_MODES`](@ref)), as `Mat{8,8,Int8}`; others are rejected.

A block of a matrix that is stored row by row loads as the transpose of the block,
and this turns it back.
"""
@intrinsic vtranspose(a::Mat{R, C, T})::Mat{C, R, T} where {R, C, T}

# The surface a kernel writes. These inline away, leaving the intrinsics; because
# `Vec` is IRON's own type, they are ordinary methods rather than overlays.
Base.:+(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vadd(a, b)
Base.:-(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vsub(a, b)
Base.:*(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vmul(a, b)
Base.:/(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vdiv(a, b)
Base.max(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vmax(a, b)
Base.:&(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vand(a, b)
Base.:|(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vor(a, b)
Base.xor(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vxor(a, b)
Base.min(a::Vec{N, T}, b::Vec{N, T}) where {N, T} = vmin(a, b)
Base.muladd(a::Vec{N, T}, b::Vec{N, T}, c::Vec{N, T}) where {N, T} = vfma(a, b, c)
Base.fma(a::Vec{N, T}, b::Vec{N, T}, c::Vec{N, T}) where {N, T} = vfma(a, b, c)
Base.sum(v::Vec{N, T}) where {N, T} = vreduce_add(v)
Base.zero(::Type{Vec{N, T}}) where {N, T} = vbroadcast(Vec{N, T}, zero(T))
Base.one(::Type{Vec{N, T}}) where {N, T} = vbroadcast(Vec{N, T}, one(T))
Base.zero(::Vec{N, T}) where {N, T} = zero(Vec{N, T})
Base.one(::Vec{N, T}) where {N, T} = one(Vec{N, T})
Base.zero(::Type{Mat{R, C, T}}) where {R, C, T} = vbroadcast(Mat{R, C, T}, zero(T))
Base.muladd(a::Mat, b::Mat, acc::Mat) = vmatmul(a, b, acc)
Base.transpose(a::Mat) = vtranspose(a)

"""
    Vec{N,T}(x::Number) -> Vec{N,T}

Splat `x` across `N` lanes.
"""
Vec{N, T}(x::Number) where {N, T} = vbroadcast(Vec{N, T}, convert(T, x))

"""
    Vec{N,T}(v::Vec{N,S}) -> Vec{N,T}

Convert `v` lane-wise to `T`.
"""
Vec{N, T}(v::Vec{N, S}) where {N, T, S} = vconvert(Vec{N, T}, v)

# Operands of different element types, or a vector and a number, are brought to
# their common element type first, as scalars are: a number is splatted and a
# narrower vector is widened.
for op in (:+, :-, :*, :/, :max, :min)
    @eval begin
        function Base.$op(a::Vec{N, T}, b::Vec{N, S}) where {N, T, S}
            V = Vec{N, promote_type(T, S)}
            return $op(V(a), V(b))
        end
        function Base.$op(a::Vec{N, T}, b::Number) where {N, T}
            V = Vec{N, promote_type(T, typeof(b))}
            return $op(V(a), V(b))
        end
        function Base.$op(a::Number, b::Vec{N, T}) where {N, T}
            V = Vec{N, promote_type(typeof(a), T)}
            return $op(V(a), V(b))
        end
    end
end

# The vector unit holds `Float32` lanes in its accumulator registers, which can be
# added and subtracted but not compared. Their maximum and minimum are taken on
# the bit patterns instead, with integer `max` and `min`, which is what the unit is
# fast at. Read as an integer, a positive float keeps its order and a negative one
# is negative, so `max(bits, 0)` is the positive part of a float (zero for a
# negative one), and the same of the negated float is the magnitude of its negative
# part. Of two floats, the larger is the larger positive part if there is one, and
# otherwise the smaller negative magnitude, negated: one of the two is zero, so
# their difference, which is exact, is the result. Two departures from IEEE: a NaN
# is treated by its bit pattern like any other value rather than propagated, and
# a subnormal number comes out as zero, as it does from the unit's other
# arithmetic.
function float_parts(x::Vec{N, Float32}) where {N}
    nothing_below = zero(Vec{N, Int32})
    positive = max(vreinterpret(Vec{N, Int32}, x), nothing_below)
    negative = max(vreinterpret(Vec{N, Int32}, zero(x) - x), nothing_below)
    return positive, negative
end
for (op, other) in ((:max, :min), (:min, :max))
    @eval function Base.$op(a::Vec{N, Float32}, b::Vec{N, Float32}) where {N}
        pa, na = float_parts(a)
        pb, nb = float_parts(b)
        return vreinterpret(Vec{N, Float32}, $op(pa, pb)) - vreinterpret(Vec{N, Float32}, $other(na, nb))
    end
end

# --- exp ---------------------------------------------------------------------------
# The vector unit multiplies `BFloat16` lanes into `Float32`, and has no product
# of two `Float32` vectors. A `Float32` factor is therefore taken in `BFloat16`
# limbs, a rounded value and what the rounding left, in turn rounded if that is
# not accurate enough, whose products with the limbs of the other factor add up
# to the product in `Float32`.

# `a * b + acc` for `BFloat16` lanes, in `Float32`.
bf16_muladd(a::Vec{N, BFloat16}, b::Vec{N, BFloat16}, acc::Vec{N, Float32}) where {N} =
    muladd(Vec{N, Float32}(a), Vec{N, Float32}(b), acc)

# The two limbs of `x`.
function bf16_limbs(x::Vec{N, Float32}) where {N}
    high = Vec{N, BFloat16}(x)
    return high, Vec{N, BFloat16}(x - Vec{N, Float32}(high))
end

# The number `c`, which is a `BFloat16`, in as many lanes as `like` has: made from a
# `Float32` vector, so that it is an operand of a multiply like any other.
bf16_constant(like::Vec{N}, c::Float32) where {N} = Vec{N, BFloat16}(zero(Vec{N, Float32}) + c)

# The limits of `exp` on `Float32` lanes, between which its result is finite and
# not subnormal.
const EXP_RANGE = (-87.0f0, 88.0f0)

# One step of Horner's rule: `p * f + c`, with `p` and `f` in two limbs.
function two_limb_step(p::Vec{N, Float32}, fhigh, flow, c::Vec{N, Float32}) where {N}
    phigh, plow = bf16_limbs(p)
    return bf16_muladd(plow, fhigh, bf16_muladd(phigh, flow, bf16_muladd(phigh, fhigh, c)))
end

"""
    exp(x::Vec{N,Float32}) -> Vec{N,Float32}

The exponential of each lane, within a relative 1.2e-5 of its value (2e-6
typically) for `x` in [$(EXP_RANGE[1]), $(EXP_RANGE[2])]. `x` outside that range is taken as the
nearest limit, so the result is finite and never zero, and a NaN gives an
unspecified number.

It is `2^k * p(f)` with `k` the nearest integer to `x * log2(e)` and `p` a
polynomial for `2^f` on `|f| <= 1/2`: the scheme of MLIR-AIE's `exp2_bf16.h`,
with every product made of `BFloat16` limbs. `k` comes from adding
`1.5 * 2^23`, which rounds a `Float32` to an integer and leaves that integer in
its low bits, where a shift moves it onto the exponent of `p(f)`.
"""
Base.exp(x::Vec{N, Float32}) where {N} = limited_exp(min(max(x, EXP_RANGE[1]), EXP_RANGE[2]))

# `exp(x)` for `x` between the limits of `EXP_RANGE`, which the caller has seen
# to: any other `x`, a NaN among them, gives an unspecified number.
function limited_exp(x::Vec{N, Float32}) where {N}
    none = zero(x)
    # x * log2(e), with both in three limbs.
    e = (bf16_constant(x, 1.4453125f0), bf16_constant(x, -0.0026245117f0), bf16_constant(x, 7.033348f-6))
    return exp2_scaled(none, six_product_muladd(bf16_limbs3(x), e, none))
end

# `x * c + acc` for the three limbs of each, without the products of the two smallest
# pairs that `limbs_muladd` has.
function six_product_muladd(x::NTuple{3}, c::NTuple{3}, acc::Vec{N, Float32}) where {N}
    acc = bf16_muladd(x[1], c[3], acc)
    acc = bf16_muladd(x[3], c[1], acc)
    acc = bf16_muladd(x[2], c[2], acc)
    acc = bf16_muladd(x[1], c[2], acc)
    acc = bf16_muladd(x[2], c[1], acc)
    return bf16_muladd(x[1], c[1], acc)
end

# `1.5 * 2^23`: added to a `Float32` it gives a sum whose low bits are the number
# rounded to an integer, and taking it away again leaves that integer.
const ROUNDER = 12582912.0f0

# The polynomial for `2^f` on `|f| <= 1/2`, from its highest coefficient, which is a
# `BFloat16`, down.
const EXP2_POLY = (0.0095825195f0, 0.0559063815f0, 0.240241051f0, 0.693124175f0, 1.0f0)

# `2^y` for `y` between the limits of `EXP2_RANGE`, and `none`, a vector of zeros.
function exp2_scaled(none::Vec{N, Float32}, y::Vec{N, Float32}) where {N}
    rounded = y + ROUNDER
    k = Vec{N, BFloat16}(rounded - ROUNDER)
    fhigh, flow = bf16_limbs(y - Vec{N, Float32}(k))
    p = bf16_muladd(fhigh, bf16_constant(y, EXP2_POLY[1]), none + EXP2_POLY[2])
    p = two_limb_step(p, fhigh, flow, none + EXP2_POLY[3])
    p = two_limb_step(p, fhigh, flow, none + EXP2_POLY[4])
    p = two_limb_step(p, fhigh, flow, none + EXP2_POLY[5])
    bits = vreinterpret(Vec{N, Int32}, p) + (vreinterpret(Vec{N, Int32}, rounded) << 23)
    return vreinterpret(Vec{N, Float32}, bits)
end

# Measured bounds on the relative error of the product and the reciprocal of
# `Float32` lanes.
const FLOAT_PRODUCT_ERROR = 3.0e-7
const FLOAT_INVERSE_ERROR = 3.0e-7

# --- products and quotients of Float32 lanes ----------------------------------------

# The three `BFloat16` limbs of `x`, which add up to it exactly: 8 of its 24
# significant bits each.
function bf16_limbs3(x::Vec{N, Float32}) where {N}
    high, rest = bf16_limb(x)
    middle, rest = bf16_limb(rest)
    return high, middle, Vec{N, BFloat16}(rest)
end

# `x` rounded to a `BFloat16`, and what the rounding left.
function bf16_limb(x::Vec{N, Float32}) where {N}
    limb = Vec{N, BFloat16}(x)
    return limb, x - Vec{N, Float32}(limb)
end

# `a * b + acc` with the factors in three limbs each, the smallest products
# first. The product of the two lowest limbs is below the last bit and left out.
function limbs_muladd(a::NTuple{3}, b::NTuple{3}, acc::Vec{N, Float32}) where {N}
    acc = bf16_muladd(a[1], b[1], acc)
    acc = bf16_muladd(a[1], b[2], acc)
    acc = bf16_muladd(a[2], b[1], acc)
    acc = bf16_muladd(a[2], b[2], acc)
    acc = bf16_muladd(a[1], b[3], acc)
    acc = bf16_muladd(a[3], b[1], acc)
    acc = bf16_muladd(a[2], b[3], acc)
    return bf16_muladd(a[3], b[2], acc)
end

"""
    a * b
    a / b
    inv(a)

for `Float32` lanes. The vector unit has neither a product nor a quotient of
`Float32` vectors, so the product is the sum of the products of the factors'
`BFloat16` limbs, eight multiply-accumulates, or three or one if one or both
factors were widened from `BFloat16` or are numbers that it holds, such as `3.0f0`,
and the reciprocal two steps of
Newton's iteration on an estimate taken from the bits of `a`. A product is within
a relative $(FLOAT_PRODUCT_ERROR) of the exact one, a reciprocal within $(FLOAT_INVERSE_ERROR) and a quotient,
which is `a * inv(b)`, within their sum. This holds while operands and results
are between 1e-30 and 1e30 in magnitude. A product with an infinity or a NaN
is that of Julia if one factor is a number that a `BFloat16` holds or both were widened,
and can be a NaN if not.
The reciprocal of a zero is an infinity
of its sign; that of a number below `floatmin` is one, too, or a NaN if the number is
negative. The reciprocal of a magnitude from 2^126 on, about 8.5e37, and of an
infinity is a zero of its sign, so that `a / Inf` is a zero; that of a NaN is a zero.
"""
Base.:*(a::Vec{N, Float32}, b::Vec{N, Float32}) where {N} = vfma(a, b, zero(a))
Base.:/(a::Vec{N, Float32}, b::Vec{N, Float32}) where {N} = a * inv(b)

# The bit pattern that the bits of a positive `Float32` are subtracted from for
# an estimate of its reciprocal, which is then within 5.3 %.
const INVERSE_ESTIMATE = 0x7ef2fc00 % Int32

function Base.inv(x::Vec{N, Float32}) where {N}
    positive, negative = float_parts(x)
    magnitude = positive + negative
    I = Vec{N, Int32}
    sign = vreinterpret(I, x) - magnitude
    unit = one(x)
    # The iteration is on -|x|, so that `1 - |x| * y` is one accumulation.
    a = bf16_limbs3(zero(x) - vreinterpret(Vec{N, Float32}, magnitude))
    estimate = vreinterpret(Vec{N, Float32}, INVERSE_ESTIMATE - magnitude)
    # A Newton step, y + y * e with e = 1 - |x| * y, squares the error: to 0.3 %.
    y0 = Vec{N, BFloat16}(estimate)
    e = bf16_muladd(a[2], y0, bf16_muladd(a[1], y0, unit))
    y = bf16_muladd(y0, Vec{N, BFloat16}(e), Vec{N, Float32}(y0))
    # The next, y + y * (e + e^2), cubes it. Here e is computed in full; the
    # correction is small and needs less.
    ylimbs = bf16_limbs3(y)
    e = limbs_muladd(a, ylimbs, unit)
    ehigh = Vec{N, BFloat16}(e)
    thigh, tlow = bf16_limbs(bf16_muladd(ehigh, ehigh, e))
    y = bf16_muladd(ylimbs[1], tlow, bf16_muladd(ylimbs[2], thigh, bf16_muladd(ylimbs[1], thigh, y)))
    # The iteration gives a NaN for an infinity and the largest numbers, whose
    # reciprocals are zero or below `floatmin`: `small` has all bits set for a
    # magnitude up to 2^126, where `y` is zero already, and none above. The vector
    # unit has no comparison of 32 lanes of `Int32`, which would say the same.
    small = min(max(magnitude - I(0x7e800001 % Int32), I(-1)), zero(I))
    return vreinterpret(Vec{N, Float32}, (vreinterpret(I, y) & small) + sign)
end

# --- reductions over lanes -------------------------------------------------------------

"""
    reduce_lanes(op, v::Vec...) -> Vec

`op`, which is `+` or `max`, over all lanes of the vectors `v`, in every lane of
the result: the sum or the largest of a column that is held in vectors, where it
can be used with the column's elements without leaving the vector unit.
[`sum`](@ref vreduce_add) and [`maximum`](@ref vreduce_add) of a `Vec` give the
same as a number.

The lanes are combined by rotating the vector by half its length, a quarter and
so on down to one lane. The largest of `Float32` lanes, which the unit cannot
compare, is found among integers that are ordered like them.
"""
reduce_lanes(op, v::Vec, more::Vec...) = spread(op, combine_lanes(op, v, more...))
reduce_lanes(::typeof(max), v::Vec{N, Float32}, more::Vec{N, Float32}...) where {N} =
    ordered_float(spread(max, combine_lanes(max, float_order(v), map(float_order, more)...)))

combine_lanes(op, v::Vec) = v
combine_lanes(op, v::Vec, w::Vec, more::Vec...) = combine_lanes(op, op(v, w), more...)

# `op` over the lanes of `v`, in every lane.
function spread(op, v::Vec{N}) where {N}
    ispow2(N) || return vrejected(typeof(v), spread_message)
    return spread(op, v, Val(N >> 1))
end
spread(op, v::Vec, ::Val{0}) = v
spread(op, v::Vec, ::Val{r}) where {r} = spread(op, op(v, vwindow(v, v, r)), Val(r >> 1))
spread_message(V) = "a reduction over the lanes of a vector needs a power of two of them, got $(lanes(V))"

# An `Int32` for each `Float32` lane, ordered as the floats are, and back (see
# `float_parts`). Both zeros give zero.
function float_order(x::Vec{N, Float32}) where {N}
    positive, negative = float_parts(x)
    return positive - negative
end
function ordered_float(order::Vec{N, Int32}) where {N}
    nothing_below = zero(order)
    return vreinterpret(Vec{N, Float32}, max(order, nothing_below)) -
        vreinterpret(Vec{N, Float32}, max(nothing_below - order, nothing_below))
end

"""
    keep_lanes(op, v::Vec, Val(count)) -> Vec

The first `count` lanes of `v` and, in the other lanes, what does not change a
reduction with `op`: zero for `+`, the smallest value for `max`. The lanes are not
in the order they have in `v`.
"""
function keep_lanes(op, v::Vec{N}, ::Val{C}) where {N, C}
    0 < C <= N || return vrejected(typeof(v), keep_message, Val(C))
    return C == N ? v : vwindow(lane_neutral(op, v), v, C)
end
keep_message(V, count) = "cannot keep $count of $(lanes(V)) lanes"
lane_neutral(::typeof(+), v::Vec) = zero(v)
lane_neutral(::typeof(max), v::Vec{N, T}) where {N, T} = Vec{N, T}(typemin(T))

Base.maximum(v::Vec{N, T}) where {N, T} = vreduce_max(v)
