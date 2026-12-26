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

Launches run asynchronously, in the order of the task's stream (see
[`IRON.synchronize`](@ref)): reading an array on the host (`Array`, `copyto!` to
an `Array`, `getindex`, `show`, [`IRON.on_host`](@ref)) waits for the runs that
write it, and writing it (`setindex!`, `fill!`, `copyto!` from an `Array`) for
those that read or write it.

An array that a launch was to store into, in a launch that failed or was not
run because the run of statements it was in failed, has no defined contents:
reading it, or running a design on it, is an error until all of it is stored
into again (with `fill!`, `copyto!` from an `Array`, or as the destination of a
product). A launch is found to have failed when it is waited for.
That is so of the buffer: an array and its `reshape`s have defined contents
together, whichever of them a launch was to store into and whenever the
`reshape` was made.
"""
mutable struct NPUArray{T, N} <: AbstractGPUArray{T, N}
    # XRT buffer object (owned; freed with the array by the GC)
    bo::Union{XRT.XRTWrap.BO, SimulatedBuffer, Nothing}
    data::Array{T, N}   # host mapping of the buffer's memory (own = false)
    # What the arrays of one buffer share (see `BufferState`): why the contents
    # are not defined, read and set as the property `undefined`; which side wrote
    # the buffer last; and the unfinished work that uses it.
    state::BufferState
    # The other buffer of a plan's array that has two, to write one while a run
    # still uses the other (see `rotate!`); `nothing` until it is needed.
    spare::Union{Nothing, NPUArray{T, N}}
    NPUArray{T, N}(bo, data::Array{T, N}, state::BufferState = BufferState()) where {T, N} =
        new{T, N}(bo, data, state, nothing)
end

Base.propertynames(::NPUArray) = (:bo, :data, :undefined)
Base.getproperty(a::NPUArray, name::Symbol) =
    name === :undefined ? getfield(a, :state).undefined : getfield(a, name)
function Base.setproperty!(a::NPUArray, name::Symbol, value)
    name === :undefined && return (undefine!(getfield(a, :state), value); value)
    return setfield!(a, name, convert(fieldtype(typeof(a), name), value))
end

# What tells the buffer of `x` from every other: where its memory is, and for an
# array without elements, which has none, the array itself.
buffer_key(x::NPUArray) = isempty(x.data) ? objectid(x) : UInt(pointer(x.data))

# Whether `x` and `y` are arrays of one buffer: the same array, or one a
# `reshape` of the other.
same_buffer(x::NPUArray, y::NPUArray) = x === y || buffer_key(x) == buffer_key(y)

"""
    same_place(x, y)

Whether the arrays `x` and `y` are the same elements in the same order: one
array, or two of one buffer, element type and size, as an array and its
`reshape` to the size it has. What is stored into one is read from the other,
so a launch takes them as one array.
"""
same_place(x::NPUArray, y::NPUArray) = x === y || (eltype(x) === eltype(y) && size(x) == size(y) && same_buffer(x, y))

"""
    may_overlap(x, y)

Whether the arrays `x` and `y` share elements without being the same place
(see [`IRON.same_place`](@ref)): two arrays of one buffer of different sizes
or element types. A launch does not hold both: what it stores into one is in
the buffer for the other only when the launch has ended.
"""
may_overlap(x::NPUArray, y::NPUArray) = same_buffer(x, y) && !same_place(x, y)

# The error of the launch that left `a` undefined, if that is why, is being thrown.
function report_failed!(a::NPUArray)
    failed = buffer_state(a).failed
    failed === nothing || @lock STATE_LOCK mark_reported!(failed)
    return nothing
end

# Fail if the NPU may still write the buffer of `a`, for a launch that could not be
# waited for (see `LOST`): it cannot be stored into again either.
function check_memory(a::NPUArray)
    buffer_state(a).lost || return nothing
    report_failed!(a)
    return error(
        "IRON: this $(Base.invokelatest(summary, a)::String) cannot be used again, as the NPU may still write its memory: \
        $(a.undefined). Allocate a new array in its place"
    )
end

# Fail if `a` has no defined contents (see `NPUArray`). If that is as a launch
# failed, this is where its error is thrown.
function check_defined(a::NPUArray)
    a.undefined === nothing && return nothing
    check_memory(a)
    report_failed!(a)
    return error(
        "IRON: this $(Base.invokelatest(summary, a)::String) has no defined contents: $(a.undefined). Store into \
        all of it (`fill!`, `copyto!` from an `Array`, or as the destination of a \
        matrix product) to use it again"
    )
end

function NPUArray(A::AbstractArray{T, N}) where {T, N}
    a = _npu_empty(T, size(A))
    copyto!(a.data, A)
    host_wrote!(a)
    return a
end

NPUArray{T}(u::UndefInitializer, dims::Integer...) where {T} = NPUArray{T}(u, map(Int, dims))

NPUArray{T}(::UndefInitializer, dims::Dims) where {T} = _npu_empty(T, dims)

# Allocate a buffer shaped like a kernel tile, the common case for a design output.
NPUArray{T}(u::UndefInitializer, ::Type{Tile{T, Dims}}) where {T, Dims} =
    NPUArray{T}(u, size(Tile{T, Dims}))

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

# Scalar access keeps the host mapping coherent with the device: a read waits for
# the runs that write the buffer and syncs it back, a write waits for those that
# use it, and the device is given it before it next reads it.
function Base.getindex(a::NPUArray, i::Int)
    @boundscheck checkbounds(a, i)
    GPUArraysCore.assertscalar("getindex")
    flush!()
    host_read!(a)
    return @inbounds a.data[i]
end

function Base.setindex!(a::NPUArray{T}, v, i::Int) where {T}
    @boundscheck checkbounds(a, i)
    GPUArraysCore.assertscalar("setindex!")
    flush!()
    host_write!(a)
    check_defined(a)
    @inbounds a.data[i] = convert(T, v)
    host_wrote!(a)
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
    host_read!(a)
    return copy(a.data)
end
Base.collect(a::NPUArray) = Array(a)

# Whole-buffer copies between a host array and an NPU one, with the sync each
# direction needs and no intermediate array.
function Base.copyto!(dst::Array, src::NPUArray)
    flush!()
    host_read!(src)
    copyto!(dst, src.data)
    return dst
end
Base.copyto!(dst::AbstractArray, src::NPUArray) = copyto!(dst, Array(src))

function Base.copyto!(dst::NPUArray, src::Array)
    flush!()
    host_write!(dst)
    length(src) == length(dst) || check_defined(dst)
    copyto!(dst.data, src)
    dst.undefined = nothing
    host_wrote!(dst)
    return dst
end

"""
    IRON.on_host(f, a::NPUArray; read = true, write = true)

Call `f(data)` with the host's `Array` of the memory of `a` and return what it
returns: the way to read or write a part of an array without copying all of it,
such as a row that is appended to a cache. What a [`@fuse`](@ref) expression has
collected runs first, and the runs that write the array (and with `write`, also
those that read it) are waited for. With `read`, the default, `data` has what the
NPU last stored; with `write`, the default, the NPU is given what `f` leaves in it.
Without `read`, `f` is not to use what `data` holds before it writes it.
`data` is not to be used after `f` returns. For an `Array`, `f` is called with
the array itself, so that code written for either runs on both.
"""
function on_host(f, a::NPUArray; read::Bool = true, write::Bool = true)
    flush!()
    host_sync!(a; write)
    check_defined(a)
    try
        return f(a.data)
    finally
        write && host_wrote!(a)
    end
end

on_host(f, a::Array; read::Bool = true, write::Bool = true) = f(a)

function Base.fill!(a::NPUArray{T}, v) where {T}
    flush!()
    host_write!(a)
    fill!(a.data, convert(T, v))
    a.undefined = nothing
    host_wrote!(a)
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

"""
    rotate!(a::NPUArray) -> a

Make `a`, an array of a plan's own that it writes on every launch (a padded
stand-in, the packed weights, a header), a buffer that no unfinished work uses:
if one does, `a` swaps buffers with its spare, which is made the first time as a
copy of `a`. Back-to-back launches of a plan then use the two in turn, and the
host writes one while a run reads the other. The spare holds what `a` held the
last time it was the array's buffer, which is what a plan needs: what it does
not write on every launch, padding, stays the same. That a launch that was to
store into the buffer failed does not matter to the next one, and a buffer that a
lost run may still write is not used again.
"""
function rotate!(a::NPUArray{T, N}) where {T, N}
    st = buffer_state(a)
    if !busy(st) && !st.lost
        undefine!(st, nothing)
        return a
    end
    spare = getfield(a, :spare)
    if spare === nothing || buffer_state(spare).lost
        spare = a.bo === nothing ? NPUArray{T, N}(nothing, similar(a.data)) : _npu_empty(T, size(a.data))
        host_sync!(a)
        copyto!(spare.data, a.data)
        host_wrote!(spare)
    else
        wait_host!(buffer_state(spare), true)
    end
    bo, data = a.bo, a.data
    setfield!(a, :bo, spare.bo)
    setfield!(a, :data, spare.data)
    setfield!(a, :state, buffer_state(spare))
    setfield!(spare, :bo, bo)
    setfield!(spare, :data, data)
    setfield!(spare, :state, st)
    setfield!(a, :spare, spare)
    a.undefined = nothing
    return a
end
