module IRONNNlibExt

import IRON
import NNlib

using BFloat16s: BFloat16
using IRON: MatMul, Unevaluated, NPUArray, Vec, Conv, Pooled, vreinterpret

# The softmax of a matrix product, or of an expression over one, that is not
# computed yet: of its columns in the cores that compute the product (see
# `IRON.column_softmax`), and along other `dims` of the computed array.
NNlib.softmax(x::Union{MatMul, Unevaluated{<:Any, 2}}; dims = 1) =
    dims == 1 ? IRON.column_softmax(x) : NNlib.softmax(copy(x); dims)
# Of a convolution not computed yet, that of the computed array.
NNlib.softmax(x::Union{Conv, Pooled, Unevaluated{<:Any, 4}}; dims = 1) = NNlib.softmax(copy(x); dims)

# Of an array that exists, on the host, as a new `NPUArray`.
NNlib.softmax(x::NPUArray{<:AbstractFloat}; dims = 1) = NPUArray(NNlib.softmax(Array(x); dims))

IRON.fuses(::typeof(NNlib.softmax)) = true

# In the typed code of a fused function (see `IRON.compile_fused`), the array
# that a function of this file computes is a mark for the pass.
Base.Experimental.@overlay IRON.FusedMethodTable @inline NNlib.softmax(x::NPUArray{T, 2}; dims = 1) where {T <: AbstractFloat} =
    dims == 1 ? IRON.fuse_value(IRON.keyworded(NNlib.softmax, (; dims = 1), x), T, Val(2)) : IRON.program_reads(x)::NPUArray{T, 2}
Base.Experimental.@overlay IRON.FusedMethodTable @inline NNlib.conv(x::NPUArray{<:Any, 4}, w::NPUArray{<:Any, 4}; kwargs...) =
    IRON.fuse_value(IRON.keyworded(NNlib.conv, values(kwargs), x, w), Float32, Val(4))
Base.Experimental.@overlay IRON.FusedMethodTable @inline NNlib.conv(
    x::NPUArray{<:Any, 4}, w::NPUArray{<:Any, 4}, cdims::NNlib.ConvDims; kwargs...,
) = IRON.fuse_value(IRON.keyworded(NNlib.conv, values(kwargs), x, w, cdims), Float32, Val(4))
Base.Experimental.@overlay IRON.FusedMethodTable @inline NNlib.maxpool(
    x::NPUArray{T, 4}, k::NTuple{N, Integer}; kwargs...,
) where {T, N} = IRON.fuse_value(IRON.keyworded(NNlib.maxpool, values(kwargs), x, k), T, Val(4))

IRON.keeps_order(::typeof(NNlib.relu)) = true

# --- convolutions ------------------------------------------------------------------

# `NNlib.conv` of `NPUArray`s of `BFloat16` on the NPU (see `IRON.Conv`): right away,
# or under `@fuse` with the functions and the pooling around it.
NNlib.conv(x::NPUArray{<:Any, 4}, w::NPUArray{<:Any, 4}; kwargs...) = copy(conv_node(x, w; kwargs...))
NNlib.conv(x::NPUArray{<:Any, 4}, w::NPUArray{<:Any, 4}, cdims::NNlib.ConvDims; kwargs...) =
    copy(conv_node(x, w, cdims; kwargs...))
IRON.lazy_call(::typeof(NNlib.conv), x::NPUArray{<:Any, 4}, w::NPUArray{<:Any, 4}, args...; kwargs...) =
    conv_node(x, w, args...; kwargs...)

function conv_node(x, w; stride = 1, pad = 0, dilation = 1, flipped::Bool = false, groups = 1)
    check_conv(; stride, pad, dilation, groups)
    return Conv(x, w; flipped)
end

# The form Flux's `Conv` calls, with the sizes and parameters in `cdims`.
function conv_node(x, w, cdims::NNlib.ConvDims; kwargs...)
    isempty(kwargs) || error(
        "IRON: `conv` of NPUArrays with a `$(nameof(typeof(cdims)))` takes no \
        keyword arguments; got $(join(keys(kwargs), ", "))"
    )
    cdims isa NNlib.DenseConvDims || error(
        "IRON: the NPU computes dense convolutions; got a `$(nameof(typeof(cdims)))`"
    )
    (
        NNlib.input_size(cdims) == size(x)[1:2] && NNlib.kernel_size(cdims) == size(w)[1:2] &&
            NNlib.channels_in(cdims) == size(x, 3) && NNlib.channels_out(cdims) == size(w, 4)
    ) || throw(
        DimensionMismatch(
            "images of size $(size(x)) and kernels of size $(size(w)) do not match \
            the sizes of the convolution they are passed with"
        )
    )
    return conv_node(
        x, w; stride = NNlib.stride(cdims), pad = NNlib.padding(cdims),
        dilation = NNlib.dilation(cdims), flipped = NNlib.flipkernel(cdims),
        groups = NNlib.groupcount(cdims),
    )
end

function check_conv(; stride, pad, dilation, groups)
    unsupported = String[]
    all(==(1), stride) || push!(unsupported, "stride = $stride")
    all(==(0), pad) || push!(unsupported, "pad = $pad")
    all(==(1), dilation) || push!(unsupported, "dilation = $dilation")
    groups == 1 || push!(unsupported, "groups = $groups")
    isempty(unsupported) || error(
        "IRON: the NPU convolves with stride 1, no padding, dilation 1 and one \
        group; got $(join(unsupported, ", "))"
    )
    return nothing
end

# `NNlib.maxpool` of a convolution not computed yet: in the cores that compute it.
function NNlib.maxpool(
        x::Union{Conv, Unevaluated{<:Any, 4}}, k::NTuple{N, Integer};
        pad = 0, stride = k, ceil_mode::Bool = false,
    ) where {N}
    unsupported = String[]
    (N == 2 && k[1] == k[2]) || push!(unsupported, "a window of $(join(k, " x "))")
    all(==(0), pad) || push!(unsupported, "pad = $pad")
    all(s -> s == first(k), stride) || push!(unsupported, "stride = $stride")
    ceil_mode && push!(unsupported, "ceil_mode = true")
    isempty(unsupported) || error(
        "IRON: the cores of a convolution pool it with square windows side by \
        side (`stride` the window) and no padding; got $(join(unsupported, ", "))"
    )
    # Windows of one element pool nothing.
    return k[1] == 1 ? x : Pooled(x, k[1])
end
NNlib.maxpool(::Pooled, ::NTuple{N, Integer}; kwargs...) where {N} =
    error("IRON: a convolution is pooled once in its cores")
NNlib.maxpool(::NPUArray{<:Any, 4}, ::NTuple{N, Integer}; kwargs...) where {N} = error(
    "IRON: `maxpool` runs on the NPU as part of the convolution it is applied to: \
    write `maxpool(f.(conv(x, w) .+ b), k)` under `@fuse`. To pool on the host, \
    copy the array there with `Array`"
)

IRON.fuses(::typeof(NNlib.maxpool)) = true

# NNlib's `relu` selects with a comparison, which `Float32` lanes do not have. Of
# the lanes of a vector it is the larger of each and zero, which the vector unit
# takes for all its element types.
NNlib.relu(x::Vec) = max(x, zero(x))
# `max` of `Float32` lanes computes this part of both operands, and more.
NNlib.relu(x::Vec{N, Float32}) where {N} = vreinterpret(Vec{N, Float32}, first(IRON.float_parts(x)))

# NNlib's `sigmoid` takes the exponential of a magnitude it selects with a
# comparison, and its `tanh_fast` is a rational function with a division of
# lanes. Of a `Vec` the first is `IRON.logistic`, and the second `@fastmath tanh`. For
# `BFloat16` lanes it is `tanh`: `@fastmath` has only about four bits there.
NNlib.sigmoid(x::Vec) = IRON.logistic(x)
NNlib.sigmoid_fast(x::Vec) = IRON.logistic(x)
NNlib.tanh_fast(x::Vec) = @fastmath tanh(x)
NNlib.tanh_fast(x::IRON.ShortLanes) = tanh(x)
# Of `BFloat16` lanes these round once, not after each of their operations.
NNlib.swish(x::IRON.ShortLanes) = IRON.swish(x)
NNlib.gelu_tanh(x::IRON.ShortLanes) = IRON.gelu_tanh(x)
NNlib.relu6(x::Vec) = min(NNlib.relu(x), typeof(x)(6))

# NNlib's `softplus` branches on the sign of a number. Of lanes it is the same
# sum without the branch, and `logσ` and `logcosh`, which call it, follow.
NNlib.softplus(x::Vec) = NNlib.relu(x) + log1p(exp(-abs(x)))

# `tanh(softplus(x))` is `n / (n + 2)` with `n = w * (w + 2)` and `w = exp(x)`:
# one exponential and one reciprocal, where the two functions take three. From
# `MISH_LIMIT` on the quotient is one, and `w` is kept from overflowing. Below
# the range of `exp` the quotient no longer gets smaller, so `x` is taken as the
# limit there, where the result is 1.4e-36 in magnitude: `mish(-1f30)` would be
# -1.6e-8 otherwise. A NaN gives an unspecified number.
const MISH_LIMIT = 20.0f0
function NNlib.mish(x::Vec{N, Float32}) where {N}
    low = max(x, IRON.EXP_RANGE[1])
    w = IRON.scaled_exp(min(low, MISH_LIMIT), IRON.LOG2_E)
    n = w * (w + 2.0f0)
    return low * (n * inv(n + 2.0f0))
end
NNlib.mish(x::Vec{N, BFloat16}) where {N} = IRON.as_float32(NNlib.mish, x)

# For single numbers NNlib has code of its own that rounds, takes exponentials
# in software and so on, most of which a core cannot run. In a kernel these
# activations of a number are computed as a lane is (see `IRON.as_lane`); a
# `BFloat16` reaches them through NNlib's own methods, which compute in `Float32`.
for f in (
        :σ, :sigmoid_fast, :tanh_fast, :swish, :softplus, :logσ, :logcosh, :mish, :selu, :lisht, :tanhshrink,
        :gelu_tanh, :gelu_sigmoid, :quick_gelu,
    )
    @eval Base.Experimental.@overlay IRON.IRONMethodTable NNlib.$f(x::Float32) = IRON.as_lane(NNlib.$f, x)
end
for f in (:elu, :celu)
    @eval Base.Experimental.@overlay IRON.IRONMethodTable NNlib.$f(x::Float32, α = 1) =
        IRON.lane_value(NNlib.$f(Vec{16, Float32}(x), α))
end

end
