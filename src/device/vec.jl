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

Any element type [`mlir_eltype`](@ref) knows is allowed, `BFloat16` and the FP8
formats included.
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

The address must be aligned: the element offset of `I` within the tile has to be a
multiple of the number of elements in a 512-bit register (16 for 32-bit elements,
32 for 16-bit, 64 for 8-bit), or of the vector length when that is smaller. The
hardware rounds a misaligned vector address down rather than faulting, so a
misaligned load reads the wrong elements. A start index that is known when the
kernel is compiled is checked and rejected; one computed at run time is the
kernel's responsibility.
"""
@intrinsic vload(::Type{Vec{N, T}}, tile::Tile, I::Int...)::Vec{N, T} where {N, T}
@intrinsic vload(::Type{Mat{R, C, T}}, tile::Tile, I::Int...)::Mat{R, C, T} where {R, C, T}

"""
    vstore!(v, tile, I...)

Write the lanes of the [`Vec`](@ref) or [`Mat`](@ref) `v` to `tile` starting at
`I`, as one `vector.store`. The address must be aligned as for [`vload`](@ref).
"""
@intrinsic vstore!(v::Union{Vec, Mat}, tile::Tile, I::Int...)::Nothing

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
vectors.

Widening bf16 to f32 is the case that matters: it is what makes an f32
`vector.fma` legal, and the only way to a float multiply on this hardware.
"""
@intrinsic vconvert(::Type{Vec{N, T}}, v::Vec{N, S})::Vec{N, T} where {N, T, S}

"""
    vsrs(Vec{N,T}, v, shift) -> Vec{N,T}

Shift the integer lanes of `v` right by `shift` bits, round to nearest with ties
away from zero, and saturate to the narrower integer `T`, as one `aievec.srs`:
the vector unit's way from an accumulator to a result. See
[`shift_round_saturate`](@ref) for the same on a number.
"""
@intrinsic vsrs(::Type{Vec{N, T}}, v::Vec{N, S}, shift::Int32)::Vec{N, T} where {N, T, S}

"""
    saturate!()

Make the narrowing operations of this core's vector unit ([`vsrs`](@ref))
saturate from here on: a core starts with them wrapping around. This sets the
core's saturation control register.
"""
@intrinsic saturate!()::Nothing

"""
    vreduce_add(v) -> T

Sum the lanes of `v`, as one `vector.reduction`.
"""
@intrinsic vreduce_add(v::Vec{N, T})::T where {N, T}

for op in (:vadd, :vsub, :vmul, :vdiv, :vmax, :vmin)
    @eval @intrinsic $op(a::Vec{N, T}, b::Vec{N, T})::Vec{N, T} where {N, T}
end

"""
    vwindow(a::Vec{N,T}, b::Vec{N,T}, r) -> Vec{N,T}

Lanes `r` to `r + N - 1` (counted from 0) of `a` followed by `b`, as one
concatenate-and-shift instruction. `r` must be a literal in `0:N`.

This is how a kernel reads `N` elements that do not start on a register boundary,
which [`vload`](@ref) cannot do: load the two aligned vectors that cover them and
take the window.
"""
@intrinsic vwindow(a::Vec{N, T}, b::Vec{N, T}, r::Int)::Vec{N, T} where {N, T}

for op in (:vand, :vor, :vxor, :vshl, :vlshr)
    @eval @intrinsic $op(a::Vec{N, T}, b::Vec{N, T})::Vec{N, T} where {N, T <: Integer}
end

"""
    vlt(a, b) -> Vec{N,Bool}
    veq(a, b) -> Vec{N,Bool}

Lane-wise `a < b` and `a == b`, as a mask for [`vselect`](@ref).
"""
function vlt end
for op in (:vlt, :veq)
    @eval @intrinsic $op(a::Vec{N, T}, b::Vec{N, T})::Vec{N, Bool} where {N, T}
end

"""
    vselect(mask, a, b) -> Vec

Lane-wise `mask ? a : b`.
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

`a * b + c` as one `vector.fma`, the multiply-accumulate the vector unit is built
around.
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

Integer accumulation wraps on overflow.
"""
@intrinsic vmatmul(
    a::Mat{R, K, T}, b::Mat{K, C, T}, acc::Mat{R, C, S}
)::Mat{R, C, S} where {R, K, C, T, S}

"""
    vtranspose(a::Mat{R,C,T}) -> Mat{C,R,T}
    transpose(a::Mat)

The transpose of `a`, as one shuffle instruction of the vector unit. The hardware
has a shuffle for few shapes; IRON supports `Mat{8,8,Int8}` and rejects the rest.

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
Base.:<<(a::Vec{N, T}, n::Integer) where {N, T} = vshl(a, Vec{N, T}(n))
Base.:>>>(a::Vec{N, T}, n::Integer) where {N, T} = vlshr(a, Vec{N, T}(n))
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
for op in (:+, :-, :max, :min)
    @eval begin
        @inline function Base.$op(a::Vec{N, T}, b::Vec{N, S}) where {N, T, S}
            V = Vec{N, promote_type(T, S)}
            return $op(V(a), V(b))
        end
        @inline function Base.$op(a::Vec{N, T}, b::Number) where {N, T}
            V = Vec{N, promote_type(T, typeof(b))}
            return $op(V(a), V(b))
        end
        @inline function Base.$op(a::Number, b::Vec{N, T}) where {N, T}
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
@inline function float_parts(x::Vec{N, Float32}) where {N}
    nothing_below = zero(Vec{N, Int32})
    positive = max(vreinterpret(Vec{N, Int32}, x), nothing_below)
    negative = max(vreinterpret(Vec{N, Int32}, zero(x) - x), nothing_below)
    return positive, negative
end
for (op, other) in ((:max, :min), (:min, :max))
    @eval @inline function Base.$op(a::Vec{N, Float32}, b::Vec{N, Float32}) where {N}
        pa, na = float_parts(a)
        pb, nb = float_parts(b)
        return vreinterpret(Vec{N, Float32}, $op(pa, pb)) - vreinterpret(Vec{N, Float32}, $other(na, nb))
    end
end

# --- exp ---------------------------------------------------------------------------
# The vector unit multiplies `BFloat16` lanes into `Float32`, and has no product
# of two `Float32` vectors. A `Float32` factor is therefore taken in two
# `BFloat16` limbs, a rounded value and what the rounding left, whose products
# with the limbs of the other factor add up to the product in `Float32`.

# `a * b + acc` for `BFloat16` lanes, in `Float32`.
@inline bf16_muladd(a::Vec{N, Core.BFloat16}, b::Vec{N, Core.BFloat16}, acc::Vec{N, Float32}) where {N} =
    muladd(Vec{N, Float32}(a), Vec{N, Float32}(b), acc)

# The two limbs of `x`.
@inline function bf16_limbs(x::Vec{N, Float32}) where {N}
    high = Vec{N, Core.BFloat16}(x)
    return high, Vec{N, Core.BFloat16}(x - Vec{N, Float32}(high))
end

# The constant with the bits `u` in every lane, made from a `Float32` vector so
# that it is a `BFloat16` operand of a multiply like any other.
@inline bf16_constant(x::Vec{N, Float32}, u::UInt16) where {N} =
    Vec{N, Core.BFloat16}(zero(x) + reinterpret(Float32, UInt32(u) << 16))

# The limits of `exp` on `Float32` lanes, between which its result is finite and
# not subnormal.
const EXP_RANGE = (-87.0f0, 88.0f0)

# One step of Horner's rule: `p * f + c`, with `p` and `f` in limbs.
@inline function exp_step(p::Vec{N, Float32}, fhigh, flow, c::Vec{N, Float32}) where {N}
    phigh, plow = bf16_limbs(p)
    return bf16_muladd(plow, fhigh, bf16_muladd(phigh, flow, bf16_muladd(phigh, fhigh, c)))
end

"""
    exp(x::Vec{N,Float32}) -> Vec{N,Float32}

The exponential of each lane, within a relative 1.1e-5 of its value (2e-6
typically) for `x` in [$(EXP_RANGE[1]), $(EXP_RANGE[2])]. `x` outside that range is taken as the
nearest limit, so the result is finite and never zero, and a NaN gives an
unspecified number.

It is `2^k * p(f)` with `k` the nearest integer to `x * log2(e)` and `p` a
polynomial for `2^f` on `|f| <= 1/2`: the scheme of MLIR-AIE's `exp2_bf16.h`,
with every product made of `BFloat16` limbs. `k` comes from adding
`1.5 * 2^23`, which rounds a `Float32` to an integer and leaves that integer in
its low bits, where a shift moves it onto the exponent of `p(f)`.
"""
@inline function Base.exp(x::Vec{N, Float32}) where {N}
    none = zero(x)
    x = min(max(x, EXP_RANGE[1]), EXP_RANGE[2])
    # x * log2(e), with log2(e) in three limbs.
    high, low = bf16_limbs(x)
    e1, e2, e3 = bf16_constant(x, 0x3fb9), bf16_constant(x, 0xbb2c), bf16_constant(x, 0x36ec)
    y = bf16_muladd(high, e3, none)
    y = bf16_muladd(low, e2, y)
    y = bf16_muladd(high, e2, y)
    y = bf16_muladd(low, e1, y)
    y = bf16_muladd(high, e1, y)
    rounded = y + 12582912.0f0
    k = Vec{N, Core.BFloat16}(rounded - 12582912.0f0)
    fhigh, flow = bf16_limbs(y - Vec{N, Float32}(k))
    # Horner's rule; the leading coefficient is a `BFloat16`.
    p = bf16_muladd(fhigh, bf16_constant(x, 0x3c1d), none + 0.0559063815f0)
    p = exp_step(p, fhigh, flow, none + 0.240241051f0)
    p = exp_step(p, fhigh, flow, none + 0.693124175f0)
    p = exp_step(p, fhigh, flow, none + 1.0f0)
    bits = vreinterpret(Vec{N, Int32}, p) + (vreinterpret(Vec{N, Int32}, rounded) << 23)
    return vreinterpret(Vec{N, Float32}, bits)
end
