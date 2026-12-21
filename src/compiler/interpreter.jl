# A custom abstract interpreter, so that kernels can be inferred against device
# semantics rather than host ones.
#
# The motivating case is the microfloat formats (FP8 and narrower). Their Julia
# packages implement arithmetic and conversion in software -- unpacking to bits,
# renormalizing, table lookups -- because a CPU has no such type, and none of that
# is something a core should run. An overlay method table replaces just the scalar
# conversions with an intrinsic whose lowering reports that a microfloat converts
# only as a vector. It also simplifies the last-element calculation of integer
# step ranges, and leaves everything else alone.
#
# Nothing is needed for the standard formats: Julia lowers `Float16`, `Float32`,
# `Float64` and `BFloat16` arithmetic to intrinsics already, since LLVM has all
# four natively.

"""
    IRONMethodTable

Methods overlaid onto the kernel's view of Base. Add to it with
`Base.Experimental.@overlay IRONMethodTable ...`.
"""
Base.Experimental.@MethodTable IRONMethodTable

"""
    IRONInterpreter(; world)

An `AbstractInterpreter` that applies [`IRONMethodTable`](@ref). A custom type is
needed because `NativeInterpreter` fixes its method table.
"""
struct IRONInterpreter <: CC.AbstractInterpreter
    world::UInt
    method_table::CC.CachedMethodTable{CC.OverlayMethodTable}
    inf_cache::@static isdefined(CC, :InferenceCache) ? CC.InferenceCache :
        Vector{CC.InferenceResult}
    inf_params::CC.InferenceParams
    opt_params::CC.OptimizationParams
end

function IRONInterpreter(; world::UInt = Base.get_world_counter())
    table = CC.CachedMethodTable(CC.OverlayMethodTable(world, IRONMethodTable))
    inf_cache = @static if isdefined(CC, :InferenceCache)
        CC.InferenceCache()
    else
        Vector{CC.InferenceResult}()
    end
    return IRONInterpreter(
        world, table, inf_cache, CC.InferenceParams(), CC.OptimizationParams(),
    )
end

# A kernel is one function on the device: a call that returns a value has to be
# inlined to be compiled at all. So every function is inlined whatever its size,
# unless it is declared `@noinline`, as the intrinsics are, and the code of each
# is kept for that.
CC.may_discard_trees(::IRONInterpreter) = false
function CC.src_inlining_policy(
        ::IRONInterpreter, @nospecialize(src), @nospecialize(info::CC.CallInfo), stmt_flag::UInt32,
    )
    src isa CC.OptimizationState && (src = src.src)
    src isa CC.MaybeCompressed && return CC.is_stmt_inline(stmt_flag) || !CC.is_declared_noinline(src)
    return src isa CC.IRCode
end

CC.InferenceParams(interp::IRONInterpreter) = interp.inf_params
CC.OptimizationParams(interp::IRONInterpreter) = interp.opt_params
CC.get_inference_cache(interp::IRONInterpreter) = interp.inf_cache
CC.method_table(interp::IRONInterpreter) = interp.method_table
CC.cache_owner(::IRONInterpreter) = IRONCacheToken()

CC.get_inference_world(interp::IRONInterpreter) = interp.world

# Keeps inference results for kernels out of the native cache, which holds results
# inferred without the overlay.
struct IRONCacheToken end

@static if !isdefined(CC, :InferenceCache)
    CC.lock_mi_inference(::IRONInterpreter, ::Core.MethodInstance) = nothing
    CC.unlock_mi_inference(::IRONInterpreter, ::Core.MethodInstance) = nothing
end

# If `stop - start` overflows, Base calls a helper that kernels cannot lower.
# Both magnitudes fit in the corresponding unsigned type, even for a step of
# `typemin(T)`. Interpret their bits as unsigned when taking the remainder.
Base.Experimental.@overlay IRONMethodTable function Base.steprange_last(
        start::T, step::T, stop::T
    ) where {T <: Base.BitInteger}
    z = zero(step)
    step == z && throw(ArgumentError("step cannot be zero"))
    stop == start && return stop
    (step > z) != (stop > start) && return Base.steprange_last_empty(start, step, stop)
    absdiff, absstep = stop > start ? (stop - start, step) : (start - stop, -step)
    remain = Core.Intrinsics.urem_int(absdiff, absstep)
    return stop > start ? stop - remain : stop + remain
end

# LLVM makes the two comparisons of Base's `sign` and `cmp` one `llvm.scmp` or
# `llvm.ucmp`, which Peano cannot compile. It leaves these forms as they are.
Base.Experimental.@overlay IRONMethodTable Base.sign(x::Base.BitSigned) = max(min(x, one(x)), -one(x))
# Base shifts an integer by a count of another type than `Int` and the unsigned
# integers in a way that keeps a branch for a count beyond `Int`, which converts -1
# to the type of an unsigned integer and so throws, though no `Int8`, `Int16` or
# `Int32` count takes it. A loop or a kernel with a call that may throw does not compile.
Base.Experimental.@overlay IRONMethodTable Base.:<<(x::Base.BitUnsigned, c::Union{Int8, Int16, Int32}) = x << (c % Int)
Base.Experimental.@overlay IRONMethodTable Base.:>>(x::Base.BitUnsigned, c::Union{Int8, Int16, Int32}) = x >> (c % Int)
Base.Experimental.@overlay IRONMethodTable Base.cmp(x::Base.BitInteger, y::Base.BitInteger) = 2 * (y < x) + (x == y) - 1
Base.Experimental.@overlay IRONMethodTable Base.cmp(x::T, y::T) where {T <: Base.IEEEFloat} =
    2 * isless(y, x) + isequal(x, y) - 1

# Base's `isequal` is the intrinsic `fpiseq`, which has no operation in MLIR.
Base.Experimental.@overlay IRONMethodTable Base.isequal(x::T, y::T) where {T <: Base.IEEEFloat} =
    (isnan(x) & isnan(y)) | (Base._fpint(x) == Base._fpint(y))

# BFloat16s converts an integer to a `BFloat16` with arithmetic on its bits where
# LLVM is older than 20, as on Julia 1.12, and that arithmetic does not compile on a
# core. With a newer LLVM it calls the intrinsic, which Julia 1.12 would fold for a
# constant through a `Float32`, and so round twice. These methods go through
# `Float32` too, but first round an integer of more bits than that has to odd, so
# that only the conversion to `BFloat16` rounds to the nearest, folded or not.
@static if Base.libllvm_version < v"20"
    # `x`, or where it has more than 24 bits one of its neighbors of at most 24: with
    # the low bits cleared, and the lowest that is left set if any of them was.
    @inline function odd_above(x::T, odd::T, limit, low) where {T}
        limit < 8 * sizeof(T) || return odd
        rest = x & ((one(T) << low) - one(T))
        rounded = (x ⊻ rest) | ifelse(rest != zero(T), one(T) << low, zero(T))
        # Of a signed integer, both signs: from `-2^limit` to `2^limit - 1`.
        wide = T <: Signed ? (x + (one(T) << limit)) % unsigned(T) >= (one(T) << (limit + 1)) % unsigned(T) :
            x >= one(T) << limit
        return ifelse(wide, rounded, odd)
    end
    # Integers of `limit` bits or more, as many as the next limit, lose `low` bits.
    @inline rounded_to_odd(x::Union{Int32, Int64, UInt32, UInt64}) =
        odd_above(x, odd_above(x, odd_above(x, odd_above(x, x, 24, 8), 32, 20), 44, 32), 56, 40)
    Base.Experimental.@overlay IRONMethodTable Core.BFloat16(x::Union{Bool, Int8, UInt8, Int16, UInt16}) =
        Core.BFloat16(Float32(x))
    Base.Experimental.@overlay IRONMethodTable Core.BFloat16(x::Union{Int32, UInt32, Int64, UInt64}) =
        Core.BFloat16(Float32(rounded_to_odd(x)))
end

# Base's `isinf` compares the bits of `abs(x)` with those of an infinity, and so do
# the `isinf` and `isfinite` of BFloat16s; LLVM makes that one `llvm.is.fpclass`,
# and Peano cannot compile that; nor can it read the constant of an infinity that
# `aiecc` writes for it. A subtraction and a comparison of floats are calls of
# compiler-rt on a core.
Base.Experimental.@overlay IRONMethodTable Base.isinf(x::Union{Base.IEEEFloat, Core.BFloat16}) = !isnan(x) & isnan(x - x)
Base.Experimental.@overlay IRONMethodTable Base.isfinite(x::Union{Base.IEEEFloat, Core.BFloat16}) = !isnan(x - x)
