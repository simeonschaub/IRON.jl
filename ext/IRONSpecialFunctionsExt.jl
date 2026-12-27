module IRONSpecialFunctionsExt

import IRON
import SpecialFunctions

using BFloat16s: BFloat16

# SpecialFunctions computes `erf` in a C library, in `Float64`. Of the lanes of
# a vector, and of a single number in a kernel, it is IRON's own (see `IRON.erf`).
for f in (:erf, :erfc)
    @eval SpecialFunctions.$f(x::IRON.Vec) = IRON.$f(x)
    for T in (Float32, BFloat16)
        @eval Base.Experimental.@overlay IRON.IRONMethodTable SpecialFunctions.$f(x::$T) = IRON.as_lane(IRON.$f, x)
    end
end

end
