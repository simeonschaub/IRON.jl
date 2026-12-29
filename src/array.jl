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

# What a tile holds past the end of its array. The memory of an `NPUArray` has such a mode, and
# so has each load of a tile kernel (`nt.PaddingMode`, documented in `src/tile/language.jl`).
module PaddingMode
    @enum T Undetermined = 0 Zero = 1 NegZero = 2 Nan = 3 PosInf = 4 NegInf = 5
end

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

An array can have memory for more than its elements, so that a launch whose
tiles reach past its end takes it as it is and not a copy of it:
`NPUArray(A; memory = dims)` and `NPUArray{T}(undef, dims...; memory = dims)` make
an array of the size of `A`, or of `dims`, in memory of the dimensions `memory`,
each at least the array's and the first a whole number of 32-bit words. The
memory past the elements holds what the keyword `padding` says, a member of
`nt.PaddingMode` (`nt.PaddingMode.Zero` by default, and with `Undetermined`
anything). A launch uses the array as it is if that is the `padding_mode` that
its loads name, and else a copy. The host's functions write the elements only, and what a launch
stores past them is overwritten before a launch loads it. Launches work on any
array, and [`IRON.memory_size`](@ref) and
[`IRON.padding`](@ref) say what an array has.

The NPU uses the memory of the system, so an `NPUArray` can also be made of the
memory of a page-aligned `Array` without a copy: see
[`unsafe_wrap(NPUArray, A)`](@ref Base.unsafe_wrap(::Type{NPUArray}, ::Array))
and [`IRON.aligned_array`](@ref).
"""
mutable struct NPUArray{T, N} <: AbstractGPUArray{T, N}
    # The buffer, with what its arrays share. A plan's array that has two swaps
    # them (see `rotate!`).
    shared::SharedBuffer
    # The host's array of the buffer's memory: over the mapping of the buffer
    # (own = false), or over the memory of `host`, which it keeps. It is larger
    # than the array if that has memory for more than its elements, which are
    # then its first ones in every dimension (see `elements`).
    data::Array{T, N}
    # The size of the array.
    const dims::Dims{N}
    # What the memory past the elements holds.
    const padding::PaddingMode.T
    # The `Array` that `unsafe_wrap` was given, also in a `reshape`; `nothing` for a
    # buffer that IRON allocated. If the user resizes it, `data` stays as it is.
    const host::Union{Nothing, Array{T}}
    # The other buffer of a plan's array that has two, to write one while a run
    # still uses the other (see `rotate!`); `nothing` until it is needed.
    spare::Union{Nothing, NPUArray{T, N}}
    NPUArray{T, N}(shared::SharedBuffer, data::Array{T, N}, host = nothing, dims::Dims{N} = size(data), padding::PaddingMode.T = PaddingMode.Zero) where {T, N} =
        new{T, N}(shared, data, dims, padding, host, nothing)
end
NPUArray{T, N}(bo, data::Array{T, N}) where {T, N} = NPUArray{T, N}(SharedBuffer(bo), data)

# Say why the contents of `a` and of every other array of its buffer are not
# defined, or with `nothing`, that they are.
undefine!(a::NPUArray, why) = undefine!(a.shared, why)

# Whether `a` and `b` have memory in common: one is a `reshape` of the other, both
# are of a third, or `unsafe_wrap` was given the same memory for both.
same_buffer(a::NPUArray, b::NPUArray) = a.shared === b.shared || overlap(buffer_key(a), buffer_key(b))

# The memory of `x`, from its first byte up to the one after its last: what tells
# its buffer from every other at one time. A plan's array that has two buffers
# has the other's memory after `rotate!`. Arrays of IRON's own buffers have
# the same memory or none in common; those that `unsafe_wrap` made may overlap
# in part (see `check_apart`). An array without elements has no memory, and a
# key that only the arrays of its buffer have.
buffer_key(x::NPUArray) = isempty(x.data) ? (id = objectid(x.shared); (id, id)) : memory_range(x.data)
memory_range(A::Array) = (first = UInt(pointer(A)); (first, first + UInt(sizeof(A))))

# Fail if the memory of two arrays of one launch or `@fuse` call, with the keys `a` and `b`,
# overlaps in part: they would be neither one buffer nor two to its launches.
check_apart(a::NTuple{2, UInt}, b::NTuple{2, UInt}) = (a != b && overlap(a, b)) ? partly_overlapping() : nothing
@noinline partly_overlapping() = throw(
    ArgumentError(
        "two arrays of this call are of memory that overlaps in part, as `unsafe_wrap` makes them of \
        memory that is wrapped twice: wrap the memory once, and use `reshape` for other shapes"
    )
)

"""
    same_place(x, y)

Whether the arrays `x` and `y` are the same elements in the same order: one
array, or two of one buffer, element type and size, as an array and its
`reshape` to the size it has. What is stored into one is read from the other,
so a launch takes them as one array.
"""
same_place(x::NPUArray, y::NPUArray) = x === y || (
    eltype(x) === eltype(y) && size(x) == size(y) && memory_size(x) == memory_size(y) && buffer_key(x) == buffer_key(y)
)

# The place of the array `a` among `arrays`, the arrays of a launch: that of
# the first of them that is the same place (see `same_place`). It is added if
# there is none.
function array_place!(arrays::Vector{NPUArray}, a::NPUArray)
    i = findfirst(b -> same_place(b, a), arrays)
    return i === nothing ? length(push!(arrays, a)) : i
end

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
    failed = shared_buffer(a).failed
    failed === nothing || @lock STATE_LOCK mark_reported!(failed)
    return nothing
end

# Fail if the NPU may still write the buffer of `a`, for a launch that could not be
# waited for (see `LOST`): it cannot be stored into again either.
function check_memory(a::NPUArray)
    shared_buffer(a).lost || return nothing
    report_failed!(a)
    return error(
        "IRON: this $(Base.invokelatest(summary, a)::String) cannot be used again, as the NPU may still write its memory: \
        $(a.shared.undefined). Allocate a new array in its place"
    )
end

# Fail if `a` has no defined contents (see `NPUArray`). If that is as a launch
# failed, this is where its error is thrown.
function check_defined(a::NPUArray)
    a.shared.undefined === nothing && return nothing
    check_memory(a)
    report_failed!(a)
    return error(
        "IRON: this $(Base.invokelatest(summary, a)::String) has no defined contents: $(a.shared.undefined). Store into \
        all of it (`fill!`, `copyto!` from an `Array`, or as the destination of a \
        matrix product) to use it again"
    )
end

function NPUArray(A::AbstractArray{T, N}; memory = nothing, padding = PaddingMode.Zero) where {T, N}
    a = NPUArray{T}(undef, size(A); memory, padding)
    copyto!(elements(a), A)
    host_wrote!(a)
    return a
end

NPUArray{T}(u::UndefInitializer, dims::Integer...; kwargs...) where {T} = NPUArray{T}(u, map(Int, dims); kwargs...)

function NPUArray{T}(::UndefInitializer, dims::Dims{N}; memory = nothing, padding = PaddingMode.Zero) where {T, N}
    memory === nothing && padding === PaddingMode.Zero && return _npu_empty(T, dims)
    return with_memory(T, dims, memory === nothing ? dims : memory, checked_padding(T, padding))
end

# --- arrays with memory for more than their elements -----------------------------

# The padding mode `mode`, if an array of `T` has it.
function checked_padding(::Type{T}, mode) where {T}
    mode isa PaddingMode.T || throw(
        ArgumentError("`padding` is a member of `nt.PaddingMode`, such as `nt.PaddingMode.Zero`, and not $(repr(mode))")
    )
    padding_value(T, mode) === nothing && throw(ArgumentError("an array of $T has no padding of the mode `$mode`, which is for floats"))
    return mode
end

# An array of the size `dims` in memory of the dimensions `memory`, whose padding
# is filled as `padding` says; its elements are not defined.
function with_memory(::Type{T}, dims::Dims{N}, memory, padding::PaddingMode.T) where {T, N}
    (memory isa Tuple{Vararg{Integer}} && length(memory) == N) || throw(
        ArgumentError("`memory` is the dimensions of the memory, one for each of the array's $N, and not $(repr(memory))")
    )
    memory = map(Int, memory)::Dims{N}
    all(map(>=, memory, dims)) || throw(
        ArgumentError("the memory of an array is at least its size in every dimension, and $memory is not for an array of size $dims")
    )
    (memory == dims || (memory[1] * sizeof(T)) % 4 == 0) || throw(
        ArgumentError(
            "the first dimension of the memory is a whole number of 32-bit words, which the NPU moves, \
            and $(memory[1]) elements of $T are $(memory[1] * sizeof(T)) bytes"
        )
    )
    return first_elements(_npu_empty(T, memory), dims, padding)
end

# The array of the size `dims` in the memory of `whole`, whose padding is filled.
function first_elements(whole::NPUArray{T, N}, dims::Dims{N}, padding::PaddingMode.T) where {T, N}
    a = NPUArray{T, N}(whole.shared, whole.data, nothing, dims, padding)
    if has_padding(a) && padding !== PaddingMode.Undetermined
        # The elements are written before they are read, so this defines nothing.
        fill!(a.data, padding_value(T, padding))
        host_wrote!(a)
    end
    return a
end

# Whether `a` has memory for more than its elements.
has_padding(a::NPUArray) = size(a.data) != a.dims

"""
    IRON.memory_size(a::NPUArray) -> Dims

The dimensions of the memory of `a`: its size, unless it was made with the
keyword `memory` (see [`NPUArray`](@ref)).
"""
memory_size(a::NPUArray) = size(a.data)

"""
    IRON.padding(a::NPUArray)

What the memory of `a` past its elements holds, as a member of `nt.PaddingMode`
(see [`NPUArray`](@ref)).
"""
padding(a::NPUArray) = a.padding

# What tells the memory of `a` from that of an array of the same size: `nothing`, or
# its dimensions and what its padding holds.
memory_layout(a::NPUArray) = has_padding(a) ? (memory_size(a), a.padding) : nothing

# Give the padding of `a` its value again if a launch has stored past the elements:
# what comes before a launch loads it. This waits for that launch.
function fill_padding!(a::NPUArray{T}) where {T}
    st = shared_buffer(a)
    a.padding !== PaddingMode.Undetermined && (@lock STATE_LOCK st.stale_padding) || return nothing
    host_sync!(a; write = true)
    # Another task may have launched on `a` since, or filled it.
    wait_host!(st, true) do
        st.stale_padding || return
        sync_to_host!(st)
        GC.@preserve a fill_past!(a.data, a.dims, padding_value(T, a.padding))
        st.newer, st.stale_padding = HOST_NEWER, false
        return
    end
    return nothing
end

# Store `value` in all of `data` but its first `dims` elements.
function fill_past!(data::Array{T, N}, dims::Dims{N}, value::T) where {T, N}
    for d in 1:N
        # Of dimension `d` what is past the end, of those before it the elements, and
        # of those after it all: every element once.
        ranges = ntuple(e -> e < d ? (1:dims[e]) : e == d ? ((dims[e] + 1):size(data, e)) : (1:size(data, e)), Val(N))
        fill!(view(data, ranges...), value)
    end
    return data
end

# The elements of `a` in the host's array of its memory: that array, or its first
# ones in every dimension.
elements(a::NPUArray) = has_padding(a) ? view(a.data, map(Base.OneTo, a.dims)...) : a.data

# Allocate a buffer shaped like a kernel tile, the common case for a design output.
NPUArray{T}(u::UndefInitializer, ::Type{Tile{T, Dims}}) where {T, Dims} =
    NPUArray{T}(u, size(Tile{T, Dims}))

# --- arrays of the host's memory ------------------------------------------------

# The alignment in bytes of the memory that the driver makes a buffer of: a page
# of the system.
const PAGE_SIZE = 4096
# The bytes of a cache line, the least that a sync writes back or drops.
const LINE_SIZE = 64

"""
    IRON.aligned_array(T, dims...) -> Array{T}

An `Array{T}` of the size `dims` whose memory is whole pages of the system, of
4096 bytes, with contents that are not defined: an array that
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
    # At least one page, as an allocation of no bytes may give no pointer.
    n = cld(max(cld(nbytes, PAGE_SIZE), 1) * PAGE_SIZE, max(sizeof(T), 1))
    memory = Ref{Ptr{Cvoid}}(C_NULL)
    status = @ccall posix_memalign(memory::Ptr{Ptr{Cvoid}}, PAGE_SIZE::Csize_t, (n * max(sizeof(T), 1))::Csize_t)::Cint
    status == 0 || throw(OutOfMemoryError())
    # `posix_memalign` gives memory for `free`, which is what an array that owns
    # its memory calls. The array has the first elements of that memory.
    whole = unsafe_wrap(Array, Ptr{T}(memory[]), n; own = true)
    return reshape(resize!(whole, prod(dims)), dims)
end

"""
    unsafe_wrap(NPUArray, A::Array{T,N}) -> NPUArray{T,N}

An `NPUArray` of the memory of `A`, without a copy: the NPU loads from and
stores into `A` itself. This works because the NPU uses the memory of the
system. As with `unsafe_wrap(CuArray, A)` of CUDA.jl, `A` stays the host's array
of that memory.

`A` has to start at a multiple of 4096 bytes, a page of the system, which an
`Array` that Julia allocates does not in general, and to have at least one
element. It also has to end at a multiple of 64 bytes, a cache line, or to own the
memory up to there: a sync moves whole lines, so what something else keeps in
the last one could undo what the NPU stored there. Anything else is an
`ArgumentError`, and nothing is copied to make it fit.
[`IRON.aligned_array`](@ref) allocates an array that fits, of any size. What an
`Array` owns is the `Memory` it is of (`A.ref.mem`), which can be longer than the
array; an `Array` made of a pointer owns what it was given.

The `NPUArray` holds on to `A`, so the memory is not freed while the
`NPUArray` or a `reshape` of it exists, and `A` remains valid when the
`NPUArray` is dropped. This is `unsafe` for what Julia cannot check: memory
of `A` that Julia does not own (an `Array` that was itself made by
`unsafe_wrap` with `own = false`) has to outlive the `NPUArray`. `A` is not to be
resized: the `NPUArray` keeps the memory and the size that `A` had, and using it is
an error then.

Wrap memory once, and use `reshape` for other shapes. Launches on a second
`NPUArray` of the same memory run in their order with those on the first, but
it does not know if a launch that was to store into the first one failed. One
[`@fuse`](@ref) call refuses two arrays whose memory overlaps in part, and a launch of
tile kernels refuses them if it stores into one of them.
Memory of an `NPUArray` that IRON allocated is not to be wrapped: use that
`NPUArray`.

The host and the NPU see the same memory, but not each other's writes until a
sync: what the host has written and not synced is not what the NPU loads, and
it hides what the NPU stores there. So they take turns, under these rules:

  - What the host writes into `A` is what the next launch loads. Every launch
    (products, `@fuse`, `@npu` and [`run!`](@ref), with `sync = false` too) syncs
    the wrapped arrays it is given to the device before it starts, those it only
    stores into as well.
  - No launch waits because of a wrapped array, as in CUDA.jl: synchronize
    before the host reads or writes `A`, with [`IRON.synchronize`](@ref)`()`,
    `IRON.synchronize(a)` or [`IRON.@sync`](@ref). After that `A` holds what
    the launches stored, and may be written again. An error of a launch is
    thrown there. [`run!`](@ref) without `async = true` waits itself.
  - Before that, `A` holds either what was there or what was stored, and what
    the host writes into it may overwrite what a launch stores.
  - The stages of a function under [`@fuse`](@ref) run when it returns, not
    where a statement is written, so `A` is read and written outside of it.
  - Reading or writing `A` while a launch runs on it, from another task, is
    undefined.
  - The other methods (`Array(a)`, `copyto!`, `fill!`, `on_host`) work as for any
    `NPUArray`: they wait for what they need, and no synchronization is needed
    for them.

A sync of a wrapped array costs what it does for any buffer, about 0.01 ms per
megabyte each way, at every launch that is given the array.

```julia
X = IRON.aligned_array(BFloat16, 784, 1024)
Y = IRON.aligned_array(Float32, 512, 1024)
x, y = unsafe_wrap(NPUArray, X), unsafe_wrap(NPUArray, Y)
X .= 1                       # the host writes
mul!(y, w, x)                # the NPU loads from X and stores into Y
IRON.synchronize()           # wait for it
sum(Y)                       # the host reads
```
"""
function Base.unsafe_wrap(::Type{NPUArray}, A::Array{T, N}) where {T, N}
    isbitstype(T) || throw(ArgumentError("an `NPUArray` is of an `isbitstype` element type, and `$T` is not one"))
    hint = "`IRON.aligned_array(T, dims...)` allocates an `Array` that can be wrapped, and `NPUArray(A)` copies any array"
    sizeof(A) == 0 && throw(ArgumentError("an array of no bytes cannot be wrapped: there is no memory to make a buffer of. $hint"))
    offset = UInt(pointer(A)) % PAGE_SIZE
    offset == 0 || throw(
        ArgumentError(
            "the memory of this $(summary(A)) starts $offset bytes after a multiple of $PAGE_SIZE, and the NPU \
            takes memory that starts at one. $hint"
        )
    )
    line_end = cld(UInt(pointer(A)) + sizeof(A), LINE_SIZE) * LINE_SIZE
    owned = A.ref.mem
    (sizeof(A) % LINE_SIZE == 0 || line_end <= UInt(pointer(owned)) + sizeof(owned)) || throw(
        ArgumentError(
            "this $(summary(A)) has $(sizeof(A)) bytes, not a multiple of $LINE_SIZE, and does not own the rest \
            of its last cache line, where another write could undo what the NPU stores. $hint"
        )
    )
    return _npu_wrap(A)
end

Base.unsafe_wrap(::Type{NPUArray{T}}, A::Array{T}) where {T} = unsafe_wrap(NPUArray, A)
Base.unsafe_wrap(::Type{NPUArray{T, N}}, A::Array{T, N}) where {T, N} = unsafe_wrap(NPUArray, A)

"""
    unsafe_wrap(Array, a::NPUArray{T,N}) -> Array{T,N}

An `Array` of the memory of `a`, without a copy and without a sync: for an array
made by `unsafe_wrap(NPUArray, A)`, that is the memory of `A`. For any other
`NPUArray` nothing keeps the host and the device coherent through it: read it
only after `IRON.on_host(identity, a; write = false)` or `Array(a)` has synced
from the device, and after writing it, sync with `IRON.on_host(identity, a; read
= false)` before a launch. [`IRON.on_host`](@ref) does both around a function
and is the way to prefer; both also wait for the launches that use `a`, which
may still be running. The `Array` is not to be used after `a` and its
`reshape`s are dropped. An array with memory for more than its elements (see
[`NPUArray`](@ref)) is an error: its elements are not next to each other, as
those of an `Array` are.
"""
function Base.unsafe_wrap(::Type{Array}, a::NPUArray)
    has_padding(a) && throw(
        ArgumentError(
            "the elements of this $(Base.invokelatest(summary, a)::String) are not next to each other in its memory, as those \
            of an `Array` are: `IRON.on_host(f, a)` calls `f` with a view of them, and `Array(a)` copies them"
        )
    )
    # Another `Array` of the memory, as resizing `a.data` would be an error of later launches.
    return reshape(a.data, size(a))
end

"""
    buffer(a::NPUArray) -> XRT.XRTWrap.BO

The underlying XRT buffer object, as passed to the launch. It is not to be used
after `a` and its `reshape`s are dropped. It is an error if `a` was made by
`unsafe_wrap(NPUArray, A)` and `A` was resized since. See [`run!`](@ref).
"""
function buffer(a::NPUArray)
    A = a.host
    (A === nothing || (A.ref === a.data.ref && length(A) == length(a))) || error(
        "IRON: the `Array` that this $(Base.invokelatest(summary, a)::String) was made of by `unsafe_wrap` was resized since, \
        and the NPU has the memory it had before. Allocate an array of the new size with \
        `IRON.aligned_array` and wrap that"
    )
    return a.shared.bo
end

# --- AbstractArray interface -------------------------------------------------
# `eltype`, `ndims` and `length` come from `AbstractGPUArray{T,N} <: AbstractArray`.

Base.size(a::NPUArray) = a.dims
Base.IndexStyle(::Type{<:NPUArray}) = IndexLinear()

# Scalar access keeps the host mapping coherent with the device: a read waits for
# the runs that write the buffer and syncs it back, a write waits for those that
# use it, and the device is given it before it next reads it.
function Base.getindex(a::NPUArray, i::Int)
    @boundscheck checkbounds(a, i)
    GPUArraysCore.assertscalar("getindex")
    check_host_access()
    host_read!(a)
    return GC.@preserve a @inbounds elements(a)[i]
end

function Base.setindex!(a::NPUArray{T}, v, i::Int) where {T}
    @boundscheck checkbounds(a, i)
    GPUArraysCore.assertscalar("setindex!")
    check_host_access()
    host_write!(a)
    check_defined(a)
    @inbounds elements(a)[i] = convert(T, v)
    host_wrote!(a)
    return a
end

# Of the same element type and size, an array has the memory and the padding of `a`.
Base.similar(a::NPUArray{T}) where {T} =
    has_padding(a) ? with_memory(T, size(a), memory_size(a), a.padding) : NPUArray{T}(undef, size(a))
Base.similar(a::NPUArray, ::Type{S}) where {S} = S === eltype(a) ? similar(a) : NPUArray{S}(undef, size(a))
Base.similar(a::NPUArray, ::Type{S}, dims::Dims) where {S} = NPUArray{S}(undef, dims)
Base.similar(::Type{<:NPUArray{T}}, dims::Dims) where {T} = NPUArray{T}(undef, dims)

"""
    reshape(a::NPUArray, dims) -> NPUArray

An `NPUArray` of the same buffer with the dimensions `dims`, as `reshape` of an
`Array` shares its memory: writing either writes both. Nothing is computed or
moved, so a function under [`@fuse`](@ref) may reshape its arrays. An array
with memory for more than its elements (see [`NPUArray`](@ref)) keeps its
dimensions up to the last one that has more memory, and those after it are
reshaped: with more memory in the first dimension only, `(R, H, C, N)` becomes
`(R, H * C, N)`.
"""
function Base.reshape(a::NPUArray{T}, dims::Dims{N}) where {T, N}
    prod(dims) == length(a) || throw(
        DimensionMismatch("an array of size $(size(a)) cannot be reshaped to $dims")
    )
    has_padding(a) || return NPUArray{T, N}(a.shared, reshape(a.data, dims), a.host)
    # The elements stay where they are if the dimensions up to the last one with
    # more memory than elements do: those after it are as many elements as
    # before, in the same order.
    memory = memory_size(a)
    n = findlast(d -> memory[d] != size(a, d), 1:ndims(a))::Int
    (N >= n && dims[1:n] == size(a)[1:n]) || throw(
        ArgumentError(
            "this $(Base.invokelatest(summary, a)::String) has memory of the size $(memory_size(a)), in which its \
            elements are not next to each other, so it cannot be reshaped to $dims: copy it with `NPUArray(Array(a))`"
        )
    )
    return NPUArray{T, N}(a.shared, reshape(a.data, (memory[1:n]..., dims[(n + 1):N]...)), a.host, dims, a.padding)
end

# --- host <-> device transfer ------------------------------------------------

"""
    Array(a::NPUArray) -> Array

Copy an NPU-resident buffer back to a host `Array`.
"""
function Base.Array(a::NPUArray)
    check_host_access()
    host_read!(a)
    return GC.@preserve a Array(elements(a))
end
Base.collect(a::NPUArray) = Array(a)

# Whole-buffer copies between a host array and an NPU one, with the sync each
# direction needs and no intermediate array.
function Base.copyto!(dst::Array, src::NPUArray)
    check_host_access()
    host_read!(src)
    GC.@preserve src copyto!(dst, elements(src))
    return dst
end
Base.copyto!(dst::AbstractArray, src::NPUArray) = copyto!(dst, Array(src))

function Base.copyto!(dst::NPUArray, src::Array)
    check_host_access()
    host_write!(dst)
    length(src) == length(dst) || check_defined(dst)
    copyto!(elements(dst), src)
    undefine!(dst, nothing)
    host_wrote!(dst)
    return dst
end

"""
    IRON.on_host(f, a::NPUArray; read = true, write = true)

Call `f(data)` with the host's `Array` of the memory of `a` and return what it
returns: the way to read or write a part of an array without copying all of it,
such as a row that is appended to a cache. The runs that write the array (and
with `write`, also those that read it) are waited for; in a function under
[`@fuse`](@ref), whose stages run when it returns, this is an error. With `read`,
the default, `data` has what the NPU last stored; with `write`, the default, the
NPU is given what `f` leaves in it.
Without `read`, `data` holds what the host last had of the array, and writing a
part of it can undo what the NPU stored next to it, so that is for an array that
`f` writes whole, or that the NPU does not store into; such an array may be one
without defined contents, which it has after `f` with `write`.
`data` is not to be used after `f` returns. Of an array with memory for more
than its elements, `data` is a view of the elements. For an `Array`, `f` is called with
the array itself, so that code written for either runs on both.
"""
function on_host(f, a::NPUArray; read::Bool = true, write::Bool = true)
    check_host_access()
    if read
        host_sync!(a; write)
        check_defined(a)
    else
        wait_host!(shared_buffer(a), write)
        write && check_memory(a)
    end
    # `data` is of the buffer's memory, which `a` frees.
    return GC.@preserve a begin
        result = try
            f(elements(a))
        finally
            write && host_wrote!(a)
        end
        # What `f` wrote without reading is all of the array, as for `fill!`.
        write && !read && undefine!(a, nothing)
        result
    end
end

on_host(f, a::Array; read::Bool = true, write::Bool = true) = f(a)

function Base.fill!(a::NPUArray{T}, v) where {T}
    check_host_access()
    host_write!(a)
    fill!(elements(a), convert(T, v))
    undefine!(a, nothing)
    host_wrote!(a)
    return a
end

function Base.summary(io::IO, a::NPUArray)
    invoke(summary, Tuple{IO, AbstractArray}, io, a)
    has_padding(a) && print(io, " in memory of ", Base.dims2string(memory_size(a)), " (", a.padding, ")")
    return nothing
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
    Tile{T, Tuple{memory_size(a)...}}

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
    st = shared_buffer(a)
    if !busy(st) && !st.lost
        undefine!(st, nothing)
        return a
    end
    spare = a.spare
    if spare === nothing || shared_buffer(spare).lost
        spare = a.shared.bo === nothing ? NPUArray{T, N}(nothing, similar(a.data)) : _npu_empty(T, size(a.data))
        host_sync!(a)
        copyto!(spare.data, a.data)
        shared_buffer(spare).stale_padding = st.stale_padding
        host_wrote!(spare)
    else
        wait_host!(shared_buffer(spare), true)
    end
    a.shared, spare.shared = spare.shared, a.shared
    a.data, spare.data = spare.data, a.data
    a.spare = spare
    undefine!(a, nothing)
    return a
end
