# Elementwise functions fused into a matrix product: broadcasts of `NPUArray`s,
# expressions that are not computed yet, and the arguments of a function. The
# operations have files of their own in `src/fuse/operations`.
#
# `relu.(A * B .+ bias)` is one pass over the product's elements, and the cores
# that compute the product can make it: each applies the function to a tile of the
# product right before sending it. The product then never leaves the array in its
# own element type, which on this device, where moving data costs more than
# computing on it, is the difference that matters.
#
# The function arrives as Julia's `Broadcasted` tree with the lazy product
# ([`MatMul`](@ref)) as one of its leaves. It is recorded as IR of the `npu`
# dialect (an [`Epilogue`](@ref), see `src/fuse`), which the layout of a launch
# reads and from which the code of the cores is made.

"""
    argument_eltype(T) -> Type

The element type of the vector arguments of a function fused into a product of
matrices of `T`: `T` itself for `BFloat16`, and `Int32`, the type of the product,
for `Int8`.
"""
argument_eltype(::Type{BFloat16}) = BFloat16
argument_eltype(::Type{Int8}) = Int32

"""
    NPUArrayStyle{N}

The broadcast style of [`NPUArray`](@ref)s. Elementwise functions run on the NPU as
part of a matrix product (see [`@fuse`](@ref)); a broadcast over `NPUArray`s without
one is an error rather than a loop on the host.
"""
struct NPUArrayStyle{N} <: Broadcast.AbstractArrayStyle{N} end

NPUArrayStyle{M}(::Val{N}) where {M, N} = NPUArrayStyle{N}()
Broadcast.BroadcastStyle(::Type{<:NPUArray{T, N}}) where {T, N} = NPUArrayStyle{N}()

function unfused_broadcast()
    stage_outside()
    return error(
        "IRON: a broadcast over NPUArrays runs on the NPU only under `@fuse`, as part \
        of the expression around a matrix product, a convolution or another \
        operation. To compute on the host, copy the arrays there with `Array`"
    )
end
Base.copy(bc::Broadcast.Broadcasted{<:NPUArrayStyle}) = unfused_broadcast()
Base.copyto!(::AbstractArray, ::Broadcast.Broadcasted{NPUArrayStyle{0}}) = unfused_broadcast()
function Base.copyto!(dest::AbstractArray, bc::Broadcast.Broadcasted{<:NPUArrayStyle})
    # `dest .= x` is a copy.
    (bc.f === identity && bc.args isa Tuple{AbstractArray}) || return unfused_broadcast()
    axes(dest) == axes(bc.args[1]) || throw(
        DimensionMismatch("cannot copy an array with axes $(axes(bc.args[1])) to one with $(axes(dest))")
    )
    return copyto!(dest, bc.args[1])
end

"""
    Unevaluated{T,N} <: AbstractArray{T,N}

A broadcast expression over a matrix product (`N = 2`) or over a convolution
(`N = 4`), or one over arrays that the kernel of an operation computes (see
[`IRON.takes_inner`](@ref)), not yet computed: what [`@fuse`](@ref) passes to a function that can be
fused with it, such as NNlib's `softmax` (see [`column_softmax`](@ref)) or
`maxpool`, and what such a function returns. `copy` computes it, and so does
storing it with `.=`.
"""
struct Unevaluated{T, N, B <: Broadcast.Broadcasted} <: AbstractArray{T, N}
    broadcast::B
end
function Unevaluated(bc::Broadcast.Broadcasted)
    bc = Broadcast.instantiate(bc)
    T = Broadcast.combine_eltypes(bc.f, bc.args)
    return Unevaluated{T, length(axes(bc)), typeof(bc)}(bc)
end

Base.size(x::Unevaluated) = map(length, axes(x.broadcast))
Base.copy(x::Unevaluated) = copy(x.broadcast)

"""
    fuses(f) -> Bool

Whether `f` has methods for matrix products and expressions over them that are
not computed yet ([`MatMul`](@ref), [`Unevaluated`](@ref)), which
[`@fuse`](@ref) then calls it with.
"""
fuses(f) = false
fuses(::typeof(sum)) = true
fuses(::typeof(maximum)) = true

# Whether `x` runs along the third dimension, the channels of a convolution.
along_channels(x::AbstractArray) =
    ndims(x) in (3, 4) && size(x, 1) == 1 && size(x, 2) == 1 && size(x, 4) == 1
"""
    runtime_arguments(T, x) -> Union{Vector, Nothing}

The arguments that carry the number `x` of a function fused into a product of
matrices of `T` (or into a convolution, for `T = Conv`) to the cores at run
time, or `nothing` if `x` is compiled into the design. A number of the element
type of the vector arguments (see [`argument_eltype`](@ref)) is one argument,
and so is a `Float32` in a product of `BFloat16` matrices, whose bits take the
place of two elements. The function is called with a [`Vec`](@ref) of such a
number in every lane. Other numbers are compiled in, and so is the shift of
[`shift_round_saturate`](@ref): a new value of one of those compiles a new
design.
"""
runtime_arguments(::Type, x::Number) = nothing
runtime_arguments(::Type{BFloat16}, x::Union{BFloat16, Float32}) = Any[x]
runtime_arguments(::Type{Int8}, x::Int32) = Any[x]


# `x`, a product, a convolution or a broadcast expression over one, with its
# elements converted to `T`: what a destination of another element type than
# that of `x` stores, recorded as the conversion that the cores compute.
as_eltype(::Type{T}, x) where {T} = Broadcast.instantiate(Broadcast.broadcasted(T, x))
# `dest .= x` is the broadcast of `identity`, which adds nothing to convert.
as_eltype(::Type{T}, bc::Broadcast.Broadcasted{<:Any, <:Any, typeof(identity), <:Tuple{Any}}) where {T} =
    as_eltype(T, only(bc.args))
