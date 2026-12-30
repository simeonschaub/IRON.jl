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

The interpreter of fused functions (`FusedInterpreter` in `fuse/compile.jl`)
is of this type too, with `fused` set, another method table and a cache of
its own: Julia compiles its inference anew for every type of interpreter, and
again when a package that is loaded later brings an interpreter of its own, so
one type costs a session half of what two do.
"""
struct IRONInterpreter <: CC.AbstractInterpreter
    fused::Bool
    world::UInt
    method_table::CC.CachedMethodTable{CC.OverlayMethodTable}
    # Julia 1.14 has a type for it.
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
        false, world, table, inf_cache, CC.InferenceParams(), CC.OptimizationParams(),
    )
end

# A kernel is one function on the device: a call that returns a value has to be
# inlined to be compiled at all. So every function is inlined whatever its size,
# unless it is declared `@noinline`, as the intrinsics are, and the code of each
# is kept for that. No function that runs on a core needs an `@inline`.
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
CC.cache_owner(interp::IRONInterpreter) = interp.fused ? FusedCacheToken() : IRONCacheToken()

CC.get_inference_world(interp::IRONInterpreter) = interp.world

# Keeps inference results for kernels out of the native cache, which holds results
# inferred without the overlay.
struct IRONCacheToken end
# Keeps what is inferred for fused functions apart from the kernels' and the host's.
struct FusedCacheToken end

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

# Base shifts an integer by a count of another type than `Int` and the unsigned
# integers in a way that keeps a branch for a count beyond `Int`, which converts -1
# to the type of an unsigned integer and so throws, though no `Int8`, `Int16` or
# `Int32` count takes it. A loop or a kernel with a call that may throw does not compile.
Base.Experimental.@overlay IRONMethodTable Base.:<<(x::Base.BitUnsigned, c::Union{Int8, Int16, Int32}) = x << (c % Int)
Base.Experimental.@overlay IRONMethodTable Base.:>>(x::Base.BitUnsigned, c::Union{Int8, Int16, Int32}) = x >> (c % Int)

# Base's `cmp` of floats branches on NaNs; this form has no branches.
Base.Experimental.@overlay IRONMethodTable Base.cmp(x::T, y::T) where {T <: Base.IEEEFloat} =
    2 * isless(y, x) + isequal(x, y) - 1

# Base's `isequal` is the intrinsic `fpiseq`, which has no operation in MLIR.
Base.Experimental.@overlay IRONMethodTable Base.isequal(x::T, y::T) where {T <: Base.IEEEFloat} =
    (isnan(x) & isnan(y)) | (Base._fpint(x) == Base._fpint(y))

# Base's `isinf` compares the bits of `abs(x)` with those of an infinity, and so do the
# `isinf` and `isfinite` of BFloat16s, which LLVM makes a comparison of floats. For narrow
# ones that goes wrong: Peano reads a `Float16` as a `BFloat16`, and makes some comparisons
# of `BFloat16` a call in a hardware loop, which gave wrong numbers. A subtraction and a
# comparison of floats are calls of compiler-rt on a core.
Base.Experimental.@overlay IRONMethodTable Base.isinf(x::Union{Base.IEEEFloat, BFloat16}) = !isnan(x) & isnan(x - x)
Base.Experimental.@overlay IRONMethodTable Base.isfinite(x::Union{Base.IEEEFloat, BFloat16}) = !isnan(x - x)
