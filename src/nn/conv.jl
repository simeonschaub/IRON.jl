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
`NNlib.conv(x, w)` of `NPUArray`s computes one right away, and [`@fuse`](@ref)
puts one where `conv(x, w)` is written inside a broadcast expression or as the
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
struct Conv{S, TX <: NPUArray, TW <: NPUArray} <: AbstractArray{S, 4}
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
struct Pooled{T, X <: AbstractArray{T, 4}} <: AbstractArray{T, 4}
    x::X
    window::Int
    function Pooled(x::AbstractArray{T, 4}, window::Integer) where {T}
        pooled_size(size(x), window)
        return new{T, typeof(x)}(x, Int(window))
    end
end

Base.size(p::Pooled) = pooled_size(size(p.x), p.window)

const LazyImages = Union{Conv, Pooled, Unevaluated{<:Any, 4}}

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

Compute the convolution on the NPU. The same of a [`Pooled`](@ref) computes the
pooled convolution.
"""
Base.copy(c::Conv{S}) where {S} = fused_conv!(_npu_empty(S, size(c)), nothing, c, Any[])
Base.copy(p::Pooled) = copy(Broadcast.broadcasted(identity, p))

"""
    NPUArray(c::Conv) -> NPUArray

The same as [`copy`](@ref Base.copy(::IRON.Conv{S}) where {S}) of `c`, also of a
[`Pooled`](@ref).
"""
NPUArray(c::Union{Conv, Pooled}) = copy(c)

"""
    Array(c::Conv) -> Array

Compute the convolution, or a [`Pooled`](@ref) one, on the NPU, as
[`copy`](@ref Base.copy(::IRON.Conv{S}) where {S}) does, and read it.
"""
Base.Array(c::Union{Conv, Pooled}) = Array(copy(c))
Base.collect(c::Union{Conv, Pooled}) = Array(c)

evaluated(x::LazyImages) = copy(x)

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
    Pool{P,X}

The node of a fused function that is the largest value of the node `X` over a
`P x P` window of a convolution: what `NNlib.maxpool` of a fused expression
becomes. A core computes `X` for the positions of the window, takes the largest
in every lane, and goes on with that.
"""
struct Pool{P, X} end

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

function fuse_node(c::Conv, product::Ref, arguments::Vector{Any})
    same(a) = a.x === c.x && a.w === c.w && a.flipped == c.flipped
    (isassigned(product) && !same(product[])) && error(
        "IRON: an elementwise function can be fused into one convolution, and this \
        expression has two; compute one of them outside the expression"
    )
    product[] = c
    return Product
end
fuse_node(p::Pooled, product::Ref, arguments::Vector{Any}) =
    Pool{p.window, fuse_node(p.x, product, arguments)}

# A convolution takes the numbers of a function fused into it that are `BFloat16`
# at run time, as it does its arguments.
argument_family(::Conv) = BFloat16

# The first convolution in a broadcast expression, or `nothing`.
find_conv(x) = nothing
find_conv(c::Conv) = c
find_conv(p::Pooled) = find_conv(p.x)
find_conv(x::Unevaluated) = find_conv(x.broadcast)
function find_conv(bc::Broadcast.Broadcasted)
    for arg in bc.args
        c = find_conv(arg)
        c === nothing || return c
    end
    return nothing
end

# The `Pool` nodes of `Tree`.
pool_nodes(Tree) = pool_nodes!(Any[], Tree)
pool_nodes!(nodes, ::Type) = nodes
function pool_nodes!(nodes, Tree::Type{Apply{F, A}}) where {F, A}
    foreach(P -> pool_nodes!(nodes, P), A.parameters)
    return nodes
end
function pool_nodes!(nodes, Tree::Type{Pool{P, X}}) where {P, X}
    pool_nodes!(nodes, X)
    Tree in nodes || push!(nodes, Tree)
    return nodes
end

# The window a fused function pools with: 1 if it does not.
pool_window(Tree::Type) = (nodes = pool_nodes(Tree); isempty(nodes) ? 1 : only(nodes).parameters[1])
pool_window(::Fused{Tree}) where {Tree} = pool_window(Tree)
pool_window(::Nothing) = 1

has_elements(::Type{Pool{P, X}}) where {P, X} = has_elements(X)
tree_world(::Type{Pool{P, X}}, S, T) where {P, X} = tree_world(X, S, T)
node_code!(code, Tree::Type{<:Pool}, product, argument, values) = get(values, Tree) do
    error("IRON: `maxpool` is fused into convolutions only")
end
function node_type(::Type{Pool{P, X}}, S, T) where {P, X}
    V = node_type(X, S, T)
    V === Vec{16, Float32} || error(
        "IRON: `maxpool` in a fused expression takes Float32 values, which a \
        convolution of BFloat16 arrays has; here they are $V. Convert around \
        the pooling: `BFloat16.(maxpool(...))`"
    )
    return V
end

"""
    fuse_conv(bc::Broadcasted) -> (fused, conv, arguments)

Split a broadcast expression over a [`Conv`](@ref) into the [`Fused`](@ref)
function of its elements (or `nothing` if the expression is the convolution
itself), the convolution, and the function's arguments: arrays of `1 x 1 x Cout`
with a `BFloat16` element per output channel, and `BFloat16` numbers.
"""
function fuse_conv(bc::Broadcast.Broadcasted)
    product = Ref{Conv}()
    found = find_conv(bc)
    found === nothing && error("IRON: this broadcast expression has no convolution in it")
    product[] = found
    arguments = Any[]
    tree = fuse_node(bc, product, arguments)
    channels = size(product[], 3)
    for x in arguments
        x isa NPUArray || continue
        (eltype(x) === BFloat16 && (size(x) == (1, 1, channels) || size(x) == (1, 1, channels, 1))) || error(
            "IRON: an array broadcast with this convolution needs a BFloat16 element \
            per output channel, as an array of 1 x 1 x $channels; got one of \
            $(eltype(x)) of size $(size(x))"
        )
    end
    tree === Product && return nothing, product[], arguments
    length(pool_nodes(tree)) <= 1 || error(
        "IRON: a convolution is pooled once in its cores; this expression has \
        $(length(pool_nodes(tree))) different poolings of it"
    )
    k = pool_window(tree)
    size(bc) == pooled_size(size(product[]), k) || error(
        "IRON: this expression has the size $(size(bc)), and the cores compute \
        functions of a convolution that have its size, pooled or not: \
        $(pooled_size(size(product[]), k))"
    )
    node_type(tree, Float32, BFloat16) <: Vec || error(
        "IRON: this broadcast expression does not depend on the convolution in it"
    )
    return Fused{tree, length(arguments)}(), product[], arguments
end

function Base.copy(bc::Broadcast.Broadcasted{ConvStyle})
    O = Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(O) || error(
        "IRON: the element type of this broadcast expression is not concrete ($O); \
        its functions must be type-stable on the element types involved"
    )
    return copyto!(_npu_empty(O, size(bc)), bc)
end

function Base.copyto!(dest::NPUArray, bc::Broadcast.Broadcasted{ConvStyle})
    fused, product, arguments = fuse_conv(bc)
    return fused_conv!(dest, fused, product, arguments)
end

function Base.copyto!(dest::AbstractArray, bc::Broadcast.Broadcasted{ConvStyle})
    axes(dest) == axes(bc) || throw(
        DimensionMismatch("destination axes $(axes(dest)) do not match those of the convolution, $(axes(bc))")
    )
    return copyto!(dest, copy(bc))
end
