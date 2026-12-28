module IRONDLFP8TypesExt

import IRON

using MLIR: IR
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

    # The package's conversions of single numbers go to the intrinsic whose
    # lowering says that a microfloat has none (see `IRON.STANDARD_FLOATS` for why
    # the loop is here). The methods are written for the type of the type:
    # Julia 1.14 takes no type that is put into the code as the name of a function.
    for F in IRON.STANDARD_FLOATS
        @eval Base.Experimental.@overlay IRON.IRONMethodTable (::Type{$F})(x::$F8) = IRON.convert_float(x, $F)
        @eval Base.Experimental.@overlay IRON.IRONMethodTable (::Type{$F8})(x::$F) = IRON.convert_float(x, $F8)
    end
end

end
