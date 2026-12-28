# Convolutions of `NPUArray`s: the convolution that is not yet computed, and how
# the elementwise functions and the pooling around it become the function its
# cores apply. `NNlib.conv` and `NNlib.maxpool` make these of `NPUArray`s, in
# IRON's extension for NNlib.
#
# Arrays are laid out as everywhere in Julia's machine-learning packages: an
# input of `W x H x C x N` (width, height, channels, batch) and weights of
# `KW x KH x C x Cout`. A core holds some images whole, reads their elements one
# at a time and multiplies each with 16 output channels at once, so the layout
# costs nothing: no element has to be next to another.

# The size of the convolution of images of size `x` with kernels of size `w`.
function conv_size(x::Dims{4}, w::Dims{4})
    (x[3] == w[3] && w[1] <= x[1] && w[2] <= x[2]) || throw(
        DimensionMismatch(
            "images of size $x (width, height, channels, batch) cannot be convolved \
            with kernels of size $w (width, height, channels, output channels)"
        )
    )
    return (x[1] - w[1] + 1, x[2] - w[2] + 1, w[4], x[4])
end

# The size of an array of size `dims` pooled with windows of `k x k`.
function pooled_size(dims::Dims{4}, k::Integer)
    (1 <= k <= min(dims[1], dims[2])) || throw(
        ArgumentError("a pooling window of $k x $k does not fit an array of size $dims")
    )
    return (dims[1] ÷ k, dims[2] ÷ k, dims[3], dims[4])
end

# --- the convolution not yet computed ---------------------------------------------

"""
    Conv{S} <: AbstractArray{S,4}

The convolution of two [`NPUArray`](@ref)s of `BFloat16`, not yet computed: the
leaf that a broadcast expression over a convolution is fused around, as
[`MatMul`](@ref) is for a matrix product. With IRON's extension for NNlib loaded,
`NNlib.conv(x, w)` of `NPUArray`s computes one right away, and in a function
under [`@fuse`](@ref) `conv(x, w)` is one, in a broadcast expression or as the
argument of `NNlib.maxpool`:

    using NNlib: conv, maxpool, relu
    @fuse h = BFloat16.(maxpool(relu.(conv(x, w) .+ b), (2, 2)))

is one pass over the array, in which the pooled activations are all that leaves
the cores. The images `x` are `W x H x C x N` (width, height, channels, batch)
and the kernels `w` `KW x KH x C x Cout`; the result, `(W - KW + 1) x
(H - KH + 1) x Cout x N`, is summed in `Float32`. The kernels are flipped, as
`NNlib.conv` does it, unless `flipped = true`. Stride, padding, dilation and
groups are those NNlib calls 1, 0, 1 and 1; `conv` raises an error for others.
`b` has one element per output channel, as an array of `1 x 1 x Cout`, and the
pooling windows are square, side by side (`maxpool`'s `stride` is the window),
without padding. Consecutive convolutions of an `@fuse` expression run as stages
of one launch.

Each core takes a share of the images and computes all channels of their
result: an image, the kernels and the results of a few images have to fit its
memory.

`copy`, `NPUArray` and `Array` compute it, and `similar` allocates an `NPUArray`
of its size without computing anything.
"""
struct Conv{S, TX <: NPUArray, TW <: NPUArray} <: Operation{S, 4}
    x::TX
    w::TW
    flipped::Bool
    function Conv(x::NPUArray{TX, 4}, w::NPUArray{TW, 4}; flipped::Bool = false) where {TX, TW}
        (TX === BFloat16 && TW === BFloat16) || error(
            "IRON: the NPU convolves BFloat16 images with BFloat16 kernels; got \
            $TX and $TW"
        )
        conv_size(size(x), size(w))
        return new{Float32, typeof(x), typeof(w)}(x, w, flipped)
    end
end

Base.size(c::Conv) = conv_size(size(c.x), size(c.w))

"""
    Pooled{T} <: AbstractArray{T,4}

`NNlib.maxpool` of a [`Conv`](@ref) or of a broadcast expression over one, with
square windows side by side, not yet computed.
"""
struct Pooled{T, X <: AbstractArray{T, 4}} <: Operation{T, 4}
    x::X
    window::Int
    function Pooled(x::AbstractArray{T, 4}, window::Integer) where {T}
        pooled_size(size(x), window)
        return new{T, typeof(x)}(x, Int(window))
    end
end

Base.size(p::Pooled) = pooled_size(size(p.x), p.window)

Base.similar(c::Union{Conv{S}, Pooled{S}}) where {S} = NPUArray{S}(undef, size(c))
Base.similar(c::Union{Conv, Pooled}, ::Type{T}) where {T} = NPUArray{T}(undef, size(c))
Base.similar(c::Union{Conv, Pooled}, ::Type{T}, dims::Dims) where {T} = NPUArray{T}(undef, dims)

Base.getindex(::Union{Conv, Pooled}, ::Int...) = error(
    "IRON: a lazy convolution has no elements until it is computed; `copy` it, or \
    broadcast over it"
)
Base.show(io::IO, c::Union{Conv, Pooled}) =
    print(io, nameof(typeof(c)), "{", eltype(c), "} of size ", size(c))
Base.show(io::IO, ::MIME"text/plain", c::Union{Conv, Pooled}) = print(
    io, join(size(c), "×"), " ", nameof(typeof(c)), "{", eltype(c),
    "}: a convolution, computed when it is materialized"
)

"""
    copy(c::Conv) -> NPUArray
    NPUArray(c::Conv) -> NPUArray
    Array(c::Conv) -> Array

Compute the convolution on the NPU. The same of a [`Pooled`](@ref) computes the
pooled convolution.
"""
Base.copy(c::Conv{S}) where {S} = (stage_outside(); store_stage!(fresh_array(S, size(c)), c))
Base.copy(p::Pooled) = copy(Broadcast.broadcasted(identity, p))
NPUArray(c::Union{Conv, Pooled}) = copy(c)
Base.Array(c::Union{Conv, Pooled}) = Array(copy(c))
Base.collect(c::Union{Conv, Pooled}) = Array(c)

"""
    lazy_call(f, args...; kwargs...)

What [`@fuse`](@ref) turns `conv(args...)` into inside a broadcast expression or
as an argument of a function that fuses: with IRON's extension for NNlib, the
[`Conv`](@ref) of two [`NPUArray`](@ref)s if `f` is `NNlib.conv`, and
`f(args...; kwargs...)` for anything else, such as `NNlib.conv` of host arrays.
"""
lazy_call(f, args...; kwargs...) = f(args...; kwargs...)

# --- fusing -----------------------------------------------------------------------

"""
    ConvStyle

The broadcast style of an expression with a [`Conv`](@ref) in it. Materializing
such an expression compiles its function into the design that computes the
convolution.
"""
struct ConvStyle <: Broadcast.AbstractArrayStyle{4} end

function ConvStyle(::Val{N}) where {N}
    N <= 4 || error(
        "IRON: a convolution broadcasts with scalars and with arrays of \
        1 x 1 x channels, not with arrays of $N dimensions"
    )
    return ConvStyle()
end
Broadcast.BroadcastStyle(::Type{<:Union{Conv, Pooled}}) = ConvStyle()
Broadcast.BroadcastStyle(::ConvStyle, ::NPUArrayStyle{N}) where {N} = ConvStyle(Val(N))
unevaluated_value(bc::Broadcast.Broadcasted{ConvStyle}) = Unevaluated(bc)

# A convolution takes the numbers of a function fused into it that are `BFloat16`
# at run time, as it does its arguments (see `runtime_arguments`).
argument_family(::Conv) = Conv
argument_eltype(::Type{Conv}) = BFloat16
runtime_arguments(::Type{Conv}, x::BFloat16) = Any[x]

"""
    fuse_conv(bc::Broadcasted) -> (fused, conv, arguments)

Split a broadcast expression over a [`Conv`](@ref) into the [`Epilogue`](@ref),
the function of its elements (or `nothing` if the expression is the convolution
itself), the convolution, and the function's arguments: arrays of `1 x 1 x Cout`
with a `BFloat16` element per output channel, and `BFloat16` numbers.
"""
function fuse_conv(bc::Broadcast.Broadcasted)
    product = find_producer(bc)
    product isa Conv || error("IRON: this broadcast expression has no convolution in it")
    fused, arguments = recorded(bc, product) do e, v
        fused = epilogue(e, v)
        fused === nothing && return nothing
        length(poolings(fused)) <= 1 || error(
            "IRON: a convolution is pooled once in its cores; this expression has \
            $(length(poolings(fused))) different poolings of it"
        )
        k = pool_window(fused)
        e.shapes[v] == pooled_size(size(product), k) || error(
            "IRON: this expression has the size $(e.shapes[v]), and the cores compute \
            functions of a convolution that have its size, pooled or not: \
            $(pooled_size(size(product), k))"
        )
        fused
    end
    return fused, product, arguments
end

function Base.copy(bc::Broadcast.Broadcasted{ConvStyle})
    O = Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(O) || error(
        "IRON: the element type of this broadcast expression is not concrete ($O); \
        its functions must be type-stable on the element types involved"
    )
    stage_outside()
    return copyto!(fresh_array(O, size(bc)), bc)
end

Base.copyto!(dest::NPUArray, bc::Broadcast.Broadcasted{ConvStyle}) = store_stage!(dest, bc)

function Base.copyto!(dest::AbstractArray, bc::Broadcast.Broadcasted{ConvStyle})
    axes(dest) == axes(bc) || throw(
        DimensionMismatch("destination axes $(axes(dest)) do not match those of the convolution, $(axes(bc))")
    )
    return copyto!(dest, copy(bc))
end

# What a convolution is as the producer of a `Statement`. Whether its kernels
# are `flipped` already is part of its kind.
producer_kind(::Conv) = :conv
producer_name(::Conv) = "convolution"
producer_operands(c::Conv) = (c.x, c.w)
producer_shape(c::Conv) = (size(c.x), size(c.w), c.flipped)

# The `ConvKernel` of the convolution `stage` for `G` images at a time.
function conv_kernel(stage::StageInfo, G::Integer)
    (W, H, Cin, _), (KW, KH, _, C) = stage.size
    F = typeof(hole(stage.fused))
    return ConvKernel{G, (W, H, Cin), (KW, KH), C, F, stage.out}()
end

# The statement that computes `fused` of the convolution `c` and `arguments`
# into `y`. Without a function, a `y` of `BFloat16` is a conversion, which is
# a fused function too.
function conv_statement(y::NPUArray, fused, c::Conv, arguments)
    k = pool_window(fused)
    size(y) == pooled_size(size(c), k) || throw(
        DimensionMismatch("the convolution has dimensions $(pooled_size(size(c), k)) but its destination has $(size(y))")
    )
    eltype(y) in (BFloat16, Float32) || error(
        "IRON: a convolution on the NPU is stored as Float32, or as BFloat16 by a \
        conversion; got a destination of $(eltype(y))"
    )
    (same_buffer(y, c.x) || same_buffer(y, c.w) || any(a -> a isa NPUArray && same_buffer(y, a), arguments)) && error(
        "IRON: the destination of a convolution cannot be one of its operands, or \
        a `reshape` of one"
    )
    fused === nothing && eltype(y) !== Float32 && ((fused, _, arguments) = fuse_conv(as_eltype(eltype(y), c)))
    result_eltype(fused, Float32) === eltype(y) || error(
        "IRON: this expression computes $(result_eltype(fused, Float32)) elements, \
        which are not stored into an array of $(eltype(y))"
    )
    return Statement(fused, y, c, collect(Any, arguments))
end

# The numbers of images a core takes at a time that a design is made for.
const CONV_IMAGES = (1, 2, 4, 8, 16)

"""
    pack_conv_weights!(columns, w, arguments, kernel; flipped = false)

Write the kernels `w` (`KW x KH x Cin x Cout`) and the `arguments`, vectors of
one element per output channel or numbers, into `columns`, a `16 x n` matrix of `BFloat16`,
as a [`ConvKernel`](@ref) reads them: for output channels `16 b + 1` to
`16 b + 16`, a column per element of a kernel in the order the image is read
(`KW` fastest, then `KH`, then the input channels), followed by a column per
argument. The kernels are stored flipped, as the convolution applies them, or as
they are if they are `flipped` already (a cross-correlation). Lanes
past the last channel are zero. Where the kernel holds two positions in a vector
(up to 8 channels pooled 2 x 2), lanes 9 to 16 repeat lanes 1 to 8.
"""
function pack_conv_weights!(
        columns::AbstractMatrix, w::AbstractArray{<:Any, 4}, arguments, kernel::ConvKernel;
        flipped::Bool = false,
    )
    g = conv_geometry(kernel)
    KW, KH, Cin, C = size(w)
    (KW, KH, Cin) == (g.KW, g.KH, g.Cin) && length(arguments) == g.Q || throw(
        DimensionMismatch("kernels of size $(size(w)) and $(length(arguments)) arguments for a convolution of $kernel")
    )
    fill!(columns, zero(eltype(columns)))
    width = g.K + g.Q
    for o in 1:C, half in 0:(g.S - 1)
        b, lane = divrem(o - 1, 16)
        lane += 8 * half
        for ci in 0:(Cin - 1), kh in 0:(KH - 1), kw in 1:KW
            columns[lane + 1, b * width + (ci * KH + kh) * KW + kw] = flipped ? w[kw, kh + 1, ci + 1, o] : w[KW - kw + 1, KH - kh, ci + 1, o]
        end
        for (q, a) in enumerate(arguments)
            columns[lane + 1, b * width + g.K + q] = a isa Number ? a : a[o]
        end
    end
    return columns
end
