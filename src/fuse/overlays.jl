# What the functions that a fused function calls mean in its typed code: the
# overlays of `FusedMethodTable`, which make operations and broadcasts calls of
# `fuse_value` and `fuse_store!` (see `src/fuse/program.jl`).

const PROGRAM_RESULT = Ref{Any}(nothing)

# The new array of `T` and `N` dimensions that the expression `x` computes, and
# the store of `x` into `dest`. Only inference sees these: the pass replaces
# every call of them.
@noinline fuse_value(x, ::Type{T}, ::Val{N}) where {T, N} = PROGRAM_RESULT[]::NPUArray{T, N}
@noinline fuse_store!(dest::NPUArray, x) = (PROGRAM_RESULT[]; dest)

"""
    IRON.Lazy(f, args)

In the typed code of a fused function, the result of `f(args...)` that is not
computed yet: `lazy_call(f, args...)` makes the [`IRON.Operation`](@ref) of it
when a stage is planned, with the checks of its constructor.
"""
struct Lazy{F, A <: Tuple}
    f::F
    args::A
end

"""
    IRON.Keyworded{F}()

In a [`IRON.Lazy`](@ref), the function of type `F` called with keyword
arguments, which are the first of the arguments, as a `NamedTuple`.
"""
struct Keyworded{F} end
@inline keyworded(f::F, keywords::NamedTuple, args::Vararg{Any, N}) where {F, N} = Lazy(Keyworded{Core.Typeof(f)}(), (keywords, args...))

# The function that a `Lazy` of the function type `F` calls.
lazy_function(@nospecialize(F)) = F <: Keyworded ? lazy_function(F.parameters[1]) : F <: Type ? F.parameters[1] : F.instance
# Whether it is a function of an operation that runs in the cores of the
# operation (see `fuses`), and no operation itself.
function fuses_lazily(followed::Vector{Any}, @nospecialize(F))
    f = lazy_function(F)
    follows!(followed, fuses, Tuple{Core.Typeof(f)})
    return fuses(f)
end

# Note in `followed` a call whose method the pass went by, as function and types
# of the arguments: the code it makes is right for as long as those methods
# are what they were (see `still_right`).
function follows!(followed::Vector{Any}, @nospecialize(f), @nospecialize(types::Type{<:Tuple}))
    push!(followed, (f, types))
    return nothing
end

@inline value_of(x::Operation{T, N}) where {T, N} = fuse_value(x, T, Val(N))
@inline value_of(bc::Broadcast.Broadcasted{<:Broadcast.AbstractArrayStyle{N}}) where {N} =
    fuse_value(bc, Broadcast.combine_eltypes(bc.f, bc.args), Val(N))

Base.Experimental.@overlay FusedMethodTable @inline Broadcast.materialize(
    bc::Broadcast.Broadcasted{<:Union{NPUArrayStyle, OperationStyle}},
) = value_of(bc)
Base.Experimental.@overlay FusedMethodTable @inline Broadcast.materialize!(dest::NPUArray, bc::Broadcast.Broadcasted{<:Any}) =
    fuse_store!(dest, bc)
Base.Experimental.@overlay FusedMethodTable @inline Base.copy(op::Operation) = value_of(op)
Base.Experimental.@overlay FusedMethodTable @inline Base.copyto!(dest::NPUArray, op::Operation) = fuse_store!(dest, op)

# The names that `@fastmath` writes are the functions without it, but for those that the vector
# unit approximates (`src/device/fastmath.jl`): an expression is planned the same with it.
for (f, fast) in Base.FastMath.fast_op
    (f in (:tanh, :exp, :exp2) || !isdefined(Base, f)) && continue
    @eval Base.Experimental.@overlay FusedMethodTable @inline Broadcast.broadcasted(::typeof(Base.FastMath.$fast), args...) =
        Broadcast.broadcasted(Base.$f, args...)
end

# The functions of an operation that its cores compute with it (see
# `IRON.computes`), of the array that holds its result or of the operation itself.
const Computed{T, N} = Union{NPUArray{T, N}, Operation{T, N}}
@inline column_value(f::F, x::Computed{T, 2}, dims) where {F, T} =
    dims == 1 ? fuse_value(keyworded(f, (; dims = 1), x), T, Val(2)) : other_dims(f, x)::NPUArray{T, 2}
# A function of whole columns with `dims` that are not the constant 1.
@noinline other_dims(f, x) = PROGRAM_RESULT[]
Base.Experimental.@overlay FusedMethodTable @inline Base.sum(x::Computed{<:Any, 2}; dims = :) = column_value(sum, x, dims)
Base.Experimental.@overlay FusedMethodTable @inline Base.maximum(x::Computed{<:Any, 2}; dims = :) = column_value(maximum, x, dims)
Base.Experimental.@overlay FusedMethodTable @inline Base.FastMath.maximum_fast(x::Computed{<:Any, 2}; dims = :) =
    column_value(maximum, x, dims)
Base.Experimental.@overlay FusedMethodTable @inline layernorm(x::Computed{T, 2}; eps::Real = 1.0f-5) where {T <: AbstractFloat} =
    fuse_value(keyworded(layernorm, (; eps = Float32(eps)), x), T, Val(2))

# What a fused function may not do: read what the NPU computes.
@noinline program_reads(a) = PROGRAM_RESULT[]
Base.Experimental.@overlay FusedMethodTable @inline Base.Array(a::NPUArray{T, N}) where {T, N} = program_reads(a)::Array{T, N}
Base.Experimental.@overlay FusedMethodTable @inline Base.getindex(a::NPUArray{T}, i...) where {T} = program_reads(a)::T
Base.Experimental.@overlay FusedMethodTable @inline Base.collect(a::NPUArray{T, N}) where {T, N} = program_reads(a)::Array{T, N}
# Nor run what was collected or wait for the NPU, which every access from the
# host does first. Without these, inference would go on into the code that
# plans and builds launches.
@noinline program_runs() = PROGRAM_RESULT[]
Base.Experimental.@overlay FusedMethodTable @inline check_host_access() = (program_runs(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline synchronize() = (program_runs(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline synchronize(a) = (program_runs(); a)
Base.Experimental.@overlay FusedMethodTable @inline host_sync!(a; write::Bool = false) = (program_runs(); nothing)
# Nor print its launches or make or enter a shared design: those are for the
# function that calls the fused one, and their code is that of the planner.
@noinline program_plans() = PROGRAM_RESULT[]
Base.Experimental.@overlay FusedMethodTable @inline device_code_npu(f; io::IO = stdout) = (program_plans(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline SharedDesign(f, base::Union{Nothing, SharedDesign} = nothing; compiling = missing) =
    program_plans()::SharedDesign
Base.Experimental.@overlay FusedMethodTable @inline shared(f, design::SharedDesign; strict::Bool = false) = (program_plans(); f())
# Nor launch tile kernels or print them: a launch of `@npu` is one of its own,
# and its code is that of the compiler of tile kernels.
@noinline program_tiles() = PROGRAM_RESULT[]
Base.Experimental.@overlay FusedMethodTable @inline npu_call(f, args::Tuple; grid = nothing, design = nothing) = (program_tiles(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline stage_call(f, args::Tuple; grid = nothing) = (program_tiles(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline report_call(
    f, args::Tuple; io::IO = stdout, grid = nothing, design = nothing, program::Bool = false,
) = (program_tiles(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline structured_call(f, args::Tuple; io::IO = stdout, grid = nothing, design = nothing) =
    (program_tiles(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline mlir_call(f, args::Tuple; io::IO = stdout, grid = nothing, design = nothing) =
    (program_tiles(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline NPUTile.design(programs...) = program_tiles()::CompiledTileDesign
# Nor compute with an array of the host and one of the NPU: without this,
# the product would be the generic one of the host, element by element.
@noinline mixed_arrays(a, b) = PROGRAM_RESULT[]
# The third method is for a product of arrays of the NPU that is no stage, as
# of a matrix and a vector, and keeps the first two from being ambiguous.
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(a::AbstractVecOrMat{<:Number}, b::NPUArray{T, N}) where {T, N} =
    mixed_arrays(a, b)::NPUArray{T, N}
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(a::NPUArray{T, N}, b::AbstractVecOrMat{<:Number}) where {T, N} =
    mixed_arrays(b, a)::NPUArray{T, N}
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(a::NPUArray{T, N}, b::NPUArray) where {T, N} =
    mixed_arrays(a, b)::NPUArray{T, N}
# A product of three factors or more, which Julia multiplies in the order it
# finds cheapest: under `@fuse` a product has two, as what the product in
# between is stored as is for the code to say.
@noinline several_factors(a, b, c) = PROGRAM_RESULT[]
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(
    a::NPUArray{<:Any, 2}, b::NPUArray{<:Any, 2}, c::NPUArray{<:Any, N}, rest::NPUArray...,
) where {N} = several_factors(a, b, c)::NPUArray{Float32, N}
# Another array on the buffer of `a`: nothing is read or computed.
Base.Experimental.@overlay FusedMethodTable @inline Base.reshape(a::NPUArray{T}, dims::Dims{N}) where {T, N} =
    reshaped(a, dims)
@noinline function reshaped(a::NPUArray{T}, dims::Dims{N}) where {T, N}
    data = getfield(a, :data)
    prod(dims) == length(data) || throw(
        DimensionMismatch("an array of size $(size(data)) cannot be reshaped to $dims")
    )
    return NPUArray{T, N}(getfield(a, :shared), reshape(data, dims), getfield(a, :host))
end
# An array made of one of the host, and a new one, are code of the host that
# runs when the list of stages is made: the stages take them as they take
# the arguments.
Base.Experimental.@overlay FusedMethodTable @inline NPUArray(A::Array{T, N}) where {T, N} = uploaded(A)
# What `NPUArray(A)` does, written out: called here, it would be this method again.
@noinline function uploaded(A::Array{T, N}) where {T, N}
    a = fresh_array(SCOPE[], T, size(A))
    copyto!(getfield(a, :data), A)
    host_wrote!(a)
    return a::NPUArray{T, N}
end
Base.Experimental.@overlay FusedMethodTable @inline (::Type{NPUArray{T}})(::UndefInitializer, dims::Dims{N}) where {T, N} = new_array(T, dims)
@noinline new_array(::Type{T}, dims::Dims{N}) where {T, N} = fresh_array(SCOPE[], T, dims)::NPUArray{T, N}

Base.Experimental.@overlay FusedMethodTable @inline Base.size(a::NPUArray) = size(getfield(a, :data))
Base.Experimental.@overlay FusedMethodTable @inline Base.size(a::NPUArray, d::Integer) = size(getfield(a, :data), d)
