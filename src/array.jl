# The host-side array: an NPU-resident XRT buffer wearing the JuliaGPU
# `AbstractGPUArray` interface, so IRON composes with the rest of the ecosystem
# the way CUDA.jl, oneAPI.jl and Metal.jl do -- `Adapt` for converting a launch
# argument to its kernel-side view, and GPUArraysCore's scalar-indexing guard.
#
# This is the host counterpart to `Tile`, the *device*-side view a kernel sees.
# A host `NPUArray{T,N}` adapts to the kernel `Tile{T,Tuple{dims...}}`, exactly as
# a `CuArray` adapts to a `CuDeviceArray`. The buffer stays resident on the NPU
# (an XRT buffer object, allocated in `runtime.jl`); `NPUArray` is the typed Julia
# handle to it, its column-major storage mapped straight into host memory so the
# contents can be synced each way.

"""
    NPUArray{T,N} <: AbstractGPUArray{T,N}

An `N`-dimensional array of `T` living in NPU-resident memory, backed by an XRT
buffer object.

Construct one by copying a host array with `NPUArray(A)`, or allocate a buffer of
a given shape with `NPUArray{T}(undef, dims...)` (or, shaped like a kernel tile,
`NPUArray{T}(undef, Tile{T,Dims})`). As for an `Array`, the contents of an `undef`
buffer are not defined: it is for a launch to write, and `fill!(x, v)` sets every
element where a value is needed, as in `fill!(NPUArray{T}(undef, dims...), 0)`.
Copy the contents back to the host with `Array(x)`.

Pass `NPUArray`s to [`run!`](@ref) as the design's buffers. As a launch argument
each one adapts to the kernel's [`Tile`](@ref) view via `Adapt.adapt`.

Scalar indexing is disallowed by default -- touching one element still crosses to
the device and back to keep the host mapping coherent -- so wrap any deliberate
scalar access in `@allowscalar` (re-exported from GPUArraysCore).

An array that a matrix product was to store into, in a launch that failed or
was not run because the run of statements it was in failed, has no defined
contents: reading it, or running a design on it, is an error until all of it is
stored into again (with `fill!`, `copyto!` from an `Array`, or as the
destination of a product).
That is so of the buffer: an array and its `reshape`s have defined contents
together, whichever of them a launch was to store into and whenever the
`reshape` was made.
"""
mutable struct NPUArray{T, N} <: AbstractGPUArray{T, N}
    bo::Union{XRT.XRTWrap.BO, Nothing}  # XRT buffer object (owned; freed with the array by the GC)
    data::Array{T, N}   # host mapping of the buffer's memory (own = false)
    # Why the contents are not defined, when a launch that was to store into the
    # buffer failed; `nothing` otherwise. The arrays of one buffer share it, and
    # it is read and set as the property `undefined`.
    state::Base.RefValue{Union{Nothing, String}}
    NPUArray{T, N}(bo, data::Array{T, N}, state = Ref{Union{Nothing, String}}(nothing)) where {T, N} =
        new{T, N}(bo, data, state)
end

Base.propertynames(::NPUArray) = (:bo, :data, :undefined)
Base.getproperty(a::NPUArray, name::Symbol) =
    name === :undefined ? getfield(a, :state)[] : getfield(a, name)
function Base.setproperty!(a::NPUArray, name::Symbol, value)
    name === :undefined && return getfield(a, :state)[] = value
    return setfield!(a, name, convert(fieldtype(typeof(a), name), value))
end

# What tells the buffer of `x` from every other: where its memory is, and for an
# array without elements, which has none, the array itself.
buffer_key(x::NPUArray) = isempty(x.data) ? objectid(x) : UInt(pointer(x.data))

# Whether `x` and `y` are arrays of one buffer: the same array, or one a
# `reshape` of the other.
same_buffer(x::NPUArray, y::NPUArray) = x === y || buffer_key(x) == buffer_key(y)

# Fail if `a` has no defined contents (see `NPUArray`).
function check_defined(a::NPUArray)
    a.undefined === nothing && return nothing
    return error(
        "IRON: this $(summary(a)) has no defined contents: $(a.undefined). Store into \
        all of it (`fill!`, `copyto!` from an `Array`, or as the destination of a \
        matrix product) to use it again"
    )
end

function NPUArray(A::AbstractArray{T, N}) where {T, N}
    a = _npu_empty(T, size(A))
    copyto!(a.data, A)
    _bo_sync_to_device(a.bo)
    return a
end

NPUArray{T}(u::UndefInitializer, dims::Integer...) where {T} = NPUArray{T}(u, map(Int, dims))

NPUArray{T}(::UndefInitializer, dims::Dims) where {T} = _npu_empty(T, dims)

# Allocate a buffer shaped like a kernel tile, the common case for a design output.
NPUArray{T}(u::UndefInitializer, ::Type{Tile{T, Dims}}) where {T, Dims} =
    NPUArray{T}(u, size(Tile{T, Dims}))

# --- arrays of the host's memory ------------------------------------------------

# The alignment in bytes of the memory that the driver makes a buffer of: a page
# of the system.
const PAGE_SIZE = 4096

"""
    IRON.aligned_array(T, dims...) -> Array{T}

An `Array{T}` of the size `dims` whose memory starts at a multiple of 4096
bytes, a page of the system, with contents that are not defined: an array that
[`unsafe_wrap(NPUArray, A)`](@ref Base.unsafe_wrap(::Type{NPUArray}, ::Array))
takes. It is an ordinary `Array` in every other way, and the garbage collector
frees its memory. `T` is a type whose values are stored as their bits
(`isbitstype`).

```julia
A = IRON.aligned_array(Float32, 512, 1024)
a = unsafe_wrap(NPUArray, A)
```
"""
aligned_array(::Type{T}, dims::Integer...) where {T} = aligned_array(T, map(Int, dims))

function aligned_array(::Type{T}, dims::Dims) where {T}
    isbitstype(T) || throw(ArgumentError("an aligned array is of an `isbitstype` element type, and `$T` is not one"))
    all(>=(0), dims) || throw(ArgumentError("the dimensions of an array are not negative, and these are $dims"))
    nbytes = reduce(Base.checked_mul, dims; init = sizeof(T))
    memory = Ref{Ptr{Cvoid}}(C_NULL)
    # An allocation of no bytes may give no pointer, so there is always a byte.
    status = @ccall posix_memalign(memory::Ptr{Ptr{Cvoid}}, PAGE_SIZE::Csize_t, max(nbytes, 1)::Csize_t)::Cint
    status == 0 || throw(OutOfMemoryError())
    # `posix_memalign` gives memory for `free`, which is what an array that owns
    # its memory calls.
    return unsafe_wrap(Array, Ptr{T}(memory[]), dims; own = true)
end

"""
    buffer(a::NPUArray) -> XRT.XRTWrap.BO

The underlying XRT buffer object, as passed to the launch. See
[`run!`](@ref).
"""
buffer(a::NPUArray) = a.bo

# --- AbstractArray interface -------------------------------------------------
# `eltype`, `ndims` and `length` come from `AbstractGPUArray{T,N} <: AbstractArray`.

Base.size(a::NPUArray) = size(a.data)
Base.IndexStyle(::Type{<:NPUArray}) = IndexLinear()

# Scalar access keeps the host mapping coherent with the device: a read syncs the
# buffer back first, a write syncs it out after.
function Base.getindex(a::NPUArray, i::Int)
    @boundscheck checkbounds(a, i)
    GPUArraysCore.assertscalar("getindex")
    flush!()
    check_defined(a)
    _bo_sync_from_device(a.bo)
    return @inbounds a.data[i]
end

function Base.setindex!(a::NPUArray{T}, v, i::Int) where {T}
    @boundscheck checkbounds(a, i)
    GPUArraysCore.assertscalar("setindex!")
    flush!()
    check_defined(a)
    @inbounds a.data[i] = convert(T, v)
    _bo_sync_to_device(a.bo)
    return a
end

Base.similar(a::NPUArray{T}) where {T} = NPUArray{T}(undef, size(a))
Base.similar(a::NPUArray, ::Type{S}) where {S} = NPUArray{S}(undef, size(a))
Base.similar(a::NPUArray, ::Type{S}, dims::Dims) where {S} = NPUArray{S}(undef, dims)
Base.similar(::Type{<:NPUArray{T}}, dims::Dims) where {T} = NPUArray{T}(undef, dims)

"""
    reshape(a::NPUArray, dims) -> NPUArray

An `NPUArray` of the same buffer with the dimensions `dims`, as `reshape` of an
`Array` shares its memory: writing either writes both. Nothing is computed or
moved, so a reshape inside a [`@fuse`](@ref) expression does not run what the
expression has collected.
"""
function Base.reshape(a::NPUArray{T}, dims::Dims{N}) where {T, N}
    prod(dims) == length(a) || throw(
        DimensionMismatch("an array of size $(size(a)) cannot be reshaped to $dims")
    )
    return NPUArray{T, N}(a.bo, reshape(a.data, dims), getfield(a, :state))
end

# --- host <-> device transfer ------------------------------------------------

"""
    Array(a::NPUArray) -> Array

Copy an NPU-resident buffer back to a host `Array`.
"""
function Base.Array(a::NPUArray)
    flush!()
    check_defined(a)
    _bo_sync_from_device(a.bo)
    return copy(a.data)
end
Base.collect(a::NPUArray) = Array(a)

# Whole-buffer copies between a host array and an NPU one, with the sync each
# direction needs and no intermediate array.
function Base.copyto!(dst::Array, src::NPUArray)
    flush!()
    check_defined(src)
    _bo_sync_from_device(src.bo)
    copyto!(dst, src.data)
    return dst
end
Base.copyto!(dst::AbstractArray, src::NPUArray) = copyto!(dst, Array(src))

function Base.copyto!(dst::NPUArray, src::Array)
    flush!()
    length(src) == length(dst) || check_defined(dst)
    copyto!(dst.data, src)
    dst.undefined = nothing
    _bo_sync_to_device(dst.bo)
    return dst
end

"""
    IRON.on_host(f, a::NPUArray; read = true, write = true)

Call `f(data)` with the host's `Array` of the memory of `a` and return what it
returns: the way to read or write a part of an array without copying all of it,
such as a row that is appended to a cache. What a [`@fuse`](@ref) expression has
collected runs first. With `read`, the default, `data` has what the NPU last
stored; with `write`, the default, the NPU is given what `f` leaves in it.
Without `read`, `data` holds what the host last had of the array, so that is
for an array that `f` writes whole, or that the NPU does not store into.
`data` is not to be used after `f` returns. For an `Array`, `f` is called with
the array itself, so that code written for either runs on both.
"""
function on_host(f, a::NPUArray; read::Bool = true, write::Bool = true)
    flush!()
    check_defined(a)
    read && _bo_sync_from_device(a.bo)
    result = f(a.data)
    write && _bo_sync_to_device(a.bo)
    return result
end

on_host(f, a::Array; read::Bool = true, write::Bool = true) = f(a)

function Base.fill!(a::NPUArray{T}, v) where {T}
    flush!()
    fill!(a.data, convert(T, v))
    a.undefined = nothing
    _bo_sync_to_device(a.bo)
    return a
end

# Displaying follows the GPUArrays convention: copy to the host once and let Base
# render that, rather than scalar-indexing the device buffer element by element.
# Base's array show reaches the elements through these four entry points; routing
# each through a host `Array` replaces the per-element `getindex` -- which would trip
# the scalar-indexing guard -- with one bulk copy, while still printing the contents.
Base.print_array(io::IO, a::NPUArray) = Base.print_array(io, Array(a))
Base._show_nonempty(io::IO, a::NPUArray, prefix::String) = Base._show_nonempty(io, Array(a), prefix)
Base._show_empty(io::IO, a::NPUArray) = Base._show_empty(io, Array(a))
Base.show_vector(io::IO, a::NPUArray, args...) = Base.show_vector(io, Array(a), args...)

# --- Adapt: launch-argument conversion (NPUArray -> Tile) --------------------
# The IRON analogue of `CUDACore.KernelAdaptor`/`cuTile.KernelAdaptor`: adapting a
# host `NPUArray` yields the kernel-side `Tile` type the compiler infers against.

"""
    KernelAdaptor

`Adapt.jl` adaptor that converts a host launch argument to its kernel-side form: an
`NPUArray{T,N}` becomes the `Tile{T,Tuple{dims...}}` a kernel is compiled against.
"""
struct KernelAdaptor end

Adapt.adapt_storage(::KernelAdaptor, a::NPUArray{T, N}) where {T, N} =
    Tile{T, Tuple{size(a)...}}

"""
    kernelconvert(x)

Convert a launch argument to its kernel-side form via `Adapt.adapt` with
[`KernelAdaptor`](@ref). Mirrors `CUDACore.cudaconvert`.
"""
kernelconvert(x) = adapt(KernelAdaptor(), x)

# Derive a design's argument tiles straight from the host buffers, so a design can
# be described with the arrays it will run on rather than by spelling out each
# `Tile` type. Complements the explicit `Vector{Type}` form in `dataflow.jl`.
Program(device::AIEDevice, rt::Runtime, args::AbstractVector{<:NPUArray}; name::AbstractString = "main") =
    Program(device, rt, Type[kernelconvert(a) for a in args]; name)
