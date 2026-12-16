module IRONDLFP8TypesExt

import IRON

using IRON.MLIR: IR
using DLFP8Types: Float8_E4M3FN, Float8_E5M2, Float8_E4M3FNUZ, Float8_E5M2FNUZ

# The FNUZ formats have no negative zero, whose code is their one NaN, no
# infinities, and an exponent bias one above the IEEE one.
const FORMATS = (
    Float8_E4M3FN => IRON.MicrofloatFormat(; exponent = 4, significand = 3, nonfinite = :nan_all_ones),
    Float8_E5M2 => IRON.MicrofloatFormat(; exponent = 5, significand = 2, nonfinite = :ieee),
    Float8_E4M3FNUZ => IRON.MicrofloatFormat(;
        exponent = 4, significand = 3, bias = 8, nonfinite = :nan_negative_zero,
    ),
    Float8_E5M2FNUZ => IRON.MicrofloatFormat(;
        exponent = 5, significand = 2, bias = 16, nonfinite = :nan_negative_zero,
    ),
)

for (F8, format) in FORMATS
    # LLVM has no 8-bit float, so an FP8 tile is a tile of bytes that the kernel decodes.
    @eval IRON.mlir_eltype(ctx::IR.Context, ::Type{$F8}) = IRON.mlir_eltype(ctx, Int8)
    @eval IRON.microfloat_format(::Type{$F8}) = $format

    # Route the package's software conversions to the intrinsic whose lowering
    # reports that a microfloat has no scalar conversion, in place of a failure
    # somewhere inside them. The `@eval` has to happen here rather than in a helper
    # inside IRON, which is closed for evaluation while this extension precompiles.
    for F in IRON.STANDARD_FLOATS
        @eval Base.Experimental.@overlay IRON.IRONMethodTable $F(x::$F8) = IRON.convert_float(x, $F)
        @eval Base.Experimental.@overlay IRON.IRONMethodTable $F8(x::$F) = IRON.convert_float(x, $F8)
    end
end

end
