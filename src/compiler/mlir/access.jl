# DMA access patterns.
#
# A buffer descriptor reads or writes its buffer along up to four nested strided
# dimensions. That is the access a strided view of a Julia array describes, so a
# pattern is written as one: a function that takes the buffer as an array and
# returns the view of it to stream, built from `view`, `reshape` and
# `PermutedDimsArray`. The view's elements are streamed in its own column-major
# order. The function is applied to the `LinearIndices` of the buffer, which makes
# every element of the result the position it came from, and the pattern is read
# off those positions.

"""
    AccessPattern

The order in which a DMA walks a buffer: start at element `offset` (0-based) and
run the nested loops `dims`, a list of `(size, stride)` pairs with the outermost
loop first, both in elements.
"""
struct AccessPattern
    offset::Int
    dims::Vector{Tuple{Int, Int}}
end

Base.length(p::AccessPattern) = prod(first, p.dims; init = 1)
Base.:(==)(a::AccessPattern, b::AccessPattern) = a.offset == b.offset && a.dims == b.dims

"""
    is_linear(pattern) -> Bool

Whether `pattern` is one contiguous run, which needs no address generation.
"""
is_linear(p::AccessPattern) = length(p.dims) == 1 && p.dims[1][2] == 1

"""
    positions(pattern) -> Vector{Int}

The 0-based element positions `pattern` visits, in order. The reference semantics
of an [`AccessPattern`](@ref).
"""
function positions(p::AccessPattern)
    # Outermost first: each pass nests the next loop inside the ones before it.
    out = [p.offset]
    for (size, stride) in p.dims
        out = [base + i * stride for base in out for i in 0:(size - 1)]
    end
    return out
end

# Function barrier: `view` has whatever wrapper type the user's function built.
function is_affine(view::AbstractArray, origin::Int, strides::NTuple{N, Int}) where {N}
    for I in CartesianIndices(view)
        expected = origin
        for d in 1:N
            expected += (I[d] - 1) * strides[d]
        end
        view[I] == expected || return false
    end
    return true
end

"""
    access_pattern(f, dims) -> AccessPattern

The pattern that streams `f(A)`, a strided view of a buffer `A` of size `dims`, in
the view's column-major order. `f === nothing` is the whole buffer in storage
order.

    access_pattern(A -> view(A, 1:4, :), (8, 3))                 # rows 1:4 of every column
    access_pattern(A -> PermutedDimsArray(A, (2, 1)), (8, 3))    # row by row

Adjacent dimensions that form one contiguous run are merged, and dimensions of
extent one are dropped, so the result has as few dimensions as the view allows.

`f` can also be an [`AccessPattern`](@ref) itself, which is checked to stay within
the buffer. That is how a pattern is given that no view describes: one that visits
an element more than once, as a transfer does that writes a part of the buffer
again.
"""
function access_pattern(f, dims::Dims)
    f === nothing && return AccessPattern(0, [(prod(dims), 1)])
    if f isa AccessPattern
        (f.offset >= 0 && all(((extent, stride),) -> extent >= 1 && stride >= 1, f.dims)) || error(
            "IRON: an access pattern starts at an element of its buffer and walks every \
            dimension forwards; got $f"
        )
        last = f.offset + sum(((extent, stride),) -> (extent - 1) * stride, f.dims; init = 0)
        last < prod(dims) || error(
            "IRON: an access pattern reaches element $last of a buffer of $(prod(dims))"
        )
        return f
    end
    view = f(LinearIndices(dims))
    (view isa AbstractArray{<:Integer} && !isempty(view)) || error(
        "IRON: an access pattern function must return a non-empty view of the array \
        it is given, got $(typeof(view))"
    )
    origin = Int(first(view))
    N = ndims(view)
    strides = ntuple(N) do d
        size(view, d) > 1 || return 0
        Int(view[ntuple(e -> e == d ? 2 : 1, N)...]) - origin
    end
    is_affine(view, origin, strides) || error(
        "IRON: an access pattern must be a strided view (ranges, reshapes and \
        dimension permutations of the buffer); this one is not"
    )
    # Innermost (fastest) dimension first while merging.
    merged = Tuple{Int, Int}[]
    for d in 1:N
        extent, stride = size(view, d), strides[d]
        extent == 1 && continue
        stride > 0 || error(
            "IRON: an access pattern must walk every dimension forwards; dimension \
            $d has stride $stride"
        )
        if !isempty(merged) && stride == merged[end][1] * merged[end][2]
            merged[end] = (merged[end][1] * extent, merged[end][2])
        else
            push!(merged, (extent, stride))
        end
    end
    isempty(merged) && push!(merged, (1, 1))
    return AccessPattern(origin - 1, reverse!(merged))
end

"""
    DMALimits

What a tile's DMA address generator supports: `ndims` nested dimensions, of which
the inner `length(wraps)` are limited to the given extents (in 32-bit words for
the innermost, in iterations for the others). The outermost dimension's extent
follows from the transfer length and is not limited. No stride may exceed
`max_stride` words.
"""
struct DMALimits
    ndims::Int
    wraps::Vector{Int}
    max_stride::Int
end

# Field widths from the AIE-ML register map: 10-bit wraps on shim and memory tiles,
# 8-bit on compute tiles; three dimensions, four on a memory tile; step sizes of
# 20, 17 and 13 bits.
const SHIM_DMA = DMALimits(3, [1023, 1023], 2^20)
const MEMTILE_DMA = DMALimits(4, [1023, 1023, 1023], 2^17)
const CORE_DMA = DMALimits(3, [255, 255], 2^13)

# The largest divisor of `n` that is at most `limit` and a multiple of `unit`.
function largest_divisor(n::Int, limit::Int, unit::Int)
    for d in max(min(n, limit), 0):-1:1
        n % d == 0 && d % unit == 0 && return d
    end
    return 0
end

"""
    hardware_dims(pattern, T, limits; what) -> Vector{Tuple{Int,Int}}

`pattern` over a buffer of element type `T`, as the `(size, stride)` list a DMA
with `limits` can execute: outermost first, in elements, empty for a contiguous
transfer.

The address generator works in 32-bit words. The innermost run must therefore be
a whole number of words, and every other stride and the offset must be word
multiples; a pattern that is not is an error. A dimension longer than the
generator's wrap counter is split in two when a spare dimension is left for it.
`what` names the transfer in error messages.
"""
function hardware_dims(pattern::AccessPattern, ::Type{T}, limits::DMALimits; what) where {T}
    bytes = sizeof(T)
    (pattern.offset * bytes) % 4 == 0 || error(
        "IRON: $what starts at element $(pattern.offset) of a $T buffer, which is \
        not on a 32-bit word boundary"
    )
    is_linear(pattern) && return Tuple{Int, Int}[]

    # Innermost first, in words; `unit` is the word count of one element where an
    # element spans several words, which a split must not cut.
    unit = max(bytes ÷ 4, 1)
    dims = Tuple{Int, Int}[]
    for (i, (extent, stride)) in enumerate(reverse(pattern.dims))
        if i == 1 && stride == 1
            (extent * bytes) % 4 == 0 || error(
                "IRON: $what moves runs of $extent $T elements, which is not a whole \
                number of 32-bit words"
            )
            push!(dims, (extent * bytes ÷ 4, 1))
        elseif i == 1
            bytes == 4 || error(
                "IRON: $what has an innermost stride of $stride elements; a stride \
                other than 1 there needs 32-bit elements, not $T"
            )
            push!(dims, (extent, stride))
        else
            (stride * bytes) % 4 == 0 || error(
                "IRON: $what has a stride of $stride $T elements, which is not a \
                whole number of 32-bit words"
            )
            push!(dims, (extent, stride * bytes ÷ 4))
        end
    end

    # Split dimensions that exceed their wrap counter, innermost first, while a
    # dimension is spare. `(s, t)` becomes `(a, t)` inside `(s / a, a * t)`.
    i = 1
    while i <= min(length(dims), length(limits.wraps))
        extent, stride = dims[i]
        if extent > limits.wraps[i]
            # The outer half strides over `a` steps of the inner one, which must
            # itself stay within the stride limit.
            a = length(dims) < limits.ndims ? largest_divisor(
                    extent, min(limits.wraps[i], limits.max_stride ÷ stride), i == 1 ? unit : 1,
                ) : 0
            a > 1 || error(
                "IRON: $what needs a dimension of extent $extent at level $i of the \
                address generator, which holds at most $(limits.wraps[i]), and it \
                cannot be split into the $(limits.ndims) dimensions available"
            )
            dims[i] = (a, stride)
            insert!(dims, i + 1, (extent ÷ a, a * stride))
        end
        i += 1
    end
    length(dims) <= limits.ndims || error(
        "IRON: $what needs $(length(dims)) nested dimensions; the DMA has \
        $(limits.ndims)"
    )
    for (_, stride) in dims
        stride <= limits.max_stride || error(
            "IRON: $what has a stride of $stride 32-bit words; the DMA allows at \
            most $(limits.max_stride)"
        )
    end

    # Back to elements, outermost first.
    out = Tuple{Int, Int}[]
    for (i, (extent, stride)) in enumerate(dims)
        if i == 1 && stride == 1
            push!(out, (extent * 4 ÷ bytes, 1))
        elseif i == 1
            push!(out, (extent, stride))
        else
            push!(out, (extent, stride * 4 ÷ bytes))
        end
    end
    return reverse!(out)
end
