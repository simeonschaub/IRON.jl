module IRONNNlibExt

import IRON
import NNlib

using IRON: MatMul, Unevaluated, NPUArray, Vec

# The softmax of a matrix product, or of an expression over one, that is not
# computed yet: of its columns in the cores that compute the product (see
# `IRON.column_softmax`), and along other `dims` of the computed array.
NNlib.softmax(x::Union{MatMul, Unevaluated}; dims = 1) =
    dims == 1 ? IRON.column_softmax(x) : NNlib.softmax(copy(x); dims)

# Of an array that exists, on the host, as a new `NPUArray`.
NNlib.softmax(x::NPUArray{<:AbstractFloat}; dims = 1) = NPUArray(NNlib.softmax(Array(x); dims))

IRON.fuses(::typeof(NNlib.softmax)) = true

# NNlib's `relu` selects with a comparison, which `Float32` lanes do not have. Of
# the lanes of a vector it is the larger of each and zero, which the vector unit
# takes for all its element types.
NNlib.relu(x::Vec) = max(x, zero(x))

end
