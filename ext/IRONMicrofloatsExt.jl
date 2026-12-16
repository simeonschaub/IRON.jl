module IRONMicrofloatsExt

import IRON
import Microfloats

using IRON.MLIR: IR
using Microfloats: Microfloat

# LLVM has no float type under 16 bits, so a tile of microfloats is a tile of bytes
# that the kernel decodes. A format narrower than a byte is still stored one code
# per byte, in the low bits, as Microfloats stores it on the host.
IRON.mlir_eltype(ctx::IR.Context, ::Type{T}) where {T <: Microfloat} = IRON.mlir_eltype(ctx, Int8)

# The code of a microfloat is its low bits whatever the width the type is declared
# with, which `reinterpret` does not see through on every Julia version.
IRON.code_byte(x::Microfloat) = Microfloats.raw_bits(x)
IRON.from_code_byte(::Type{T}, byte::UInt8) where {T <: Microfloat} = Microfloats.from_raw_bits(T, byte)

nonfinite(::Type{Microfloats.IEEE}) = :ieee
nonfinite(::Type{Microfloats.NanOnlyAllOnes}) = :nan_all_ones
nonfinite(::Type{Microfloats.FiniteOnly}) = :none

# Every type `@microfloat` declares is described by its field widths and its
# non-finite encoding; the exponent bias is the IEEE one.
IRON.microfloat_format(::Type{T}) where {T <: Microfloat} = IRON.MicrofloatFormat(;
    sign = Microfloats.sign_bits(T), exponent = Microfloats.exponent_bits(T),
    significand = Microfloats.significand_bits(T),
    nonfinite = nonfinite(Microfloats.non_finite_behavior(T)),
)

# Route the package's software conversions to the intrinsic whose lowering reports
# that a microfloat has no scalar conversion, in place of a failure somewhere inside
# them. The `@eval` has to happen here rather than in a helper inside IRON, which is
# closed for evaluation while this extension precompiles.
for F in IRON.STANDARD_FLOATS
    @eval Base.Experimental.@overlay IRON.IRONMethodTable $F(x::Microfloat) = IRON.convert_float(x, $F)
    @eval Base.Experimental.@overlay IRON.IRONMethodTable (::Type{T})(x::$F) where {T <: Microfloat} =
        IRON.convert_float(x, T)
end

end
