# Functions of whole columns of a matrix product: the reductions of an
# expression over one, and `softmax` and `layernorm`, which are made of them.

"""
    ColumnReduction{T} <: AbstractMatrix{T}

`sum` or `maximum` with `dims = 1` of a matrix product or of a broadcast
expression over one, not yet computed: one row with a value per column of the
product. Broadcast with elements of the same product it becomes an
`npu.reduce_cols` of the fused function (see [`Epilogue`](@ref)), which is the
only way it is computed.
"""
struct ColumnReduction{T, F, X <: AbstractMatrix{T}} <: AbstractMatrix{T}
    # What a core combines the elements of a column with.
    op::F
    x::X
end

Base.size(r::ColumnReduction) = (1, size(r.x, 2))
Base.copy(r::ColumnReduction) = error(
    "IRON: the sums or maxima of the columns of a matrix product are computed by \
    the cores as part of an expression that has the size of the product, such as \
    `x ./ sum(x; dims = 1)`, and not on their own. To reduce on the host, copy the \
    product there with `Array`"
)

const LazyMatrix = Union{MatMul, Unevaluated{<:Any, 2}, ColumnReduction}
Broadcast.BroadcastStyle(::Type{<:Union{Unevaluated{<:Any, 2}, ColumnReduction}}) = MatMulStyle()
Broadcast.BroadcastStyle(::Type{<:Unevaluated{<:Any, 4}}) = ConvStyle()

Base.getindex(::Union{Unevaluated, ColumnReduction}, ::Int...) = error(
    "IRON: an expression over a matrix product or a convolution has no elements \
    until it is computed; `copy` it, or store it with `.=`"
)
Base.show(io::IO, x::Union{Unevaluated, ColumnReduction}) =
    print(io, nameof(typeof(x)), "{", eltype(x), "} of size ", size(x))
Base.show(io::IO, ::MIME"text/plain", x::Union{Unevaluated, ColumnReduction}) = print(
    io, join(size(x), "×"), " ", nameof(typeof(x)), "{", eltype(x),
    "}: an expression that is computed when it is materialized"
)

"""
    sum(x; dims = 1) -> ColumnReduction
    maximum(x; dims = 1) -> ColumnReduction

The sums or the largest elements of the columns of `x`, a matrix product or a
broadcast expression over one that is not computed yet, to broadcast with `x` in a
fused expression: `x ./ sum(x; dims = 1)` is then computed by the cores, for a
product of `BFloat16` matrices (see [`@fuse`](@ref)). With other `dims`, `:`
included, `x` is computed and read, and reduced on the host: the result is a
number for `dims = :` and an `NPUArray` otherwise.
"""
Base.sum(x::LazyMatrix; dims = :) = dims == 1 ? ColumnReduction(+, x) : host_reduction(sum, x, dims)
Base.maximum(x::LazyMatrix; dims = :) = dims == 1 ? ColumnReduction(max, x) : host_reduction(maximum, x, dims)
# What `@fastmath` calls for it.
Base.FastMath.maximum_fast(x::LazyMatrix; dims = :) = maximum(x; dims)

function host_reduction(f, x::LazyMatrix, dims)
    reduced = f(Array(copy(x)); dims)
    return reduced isa AbstractArray ? NPUArray(reduced) : reduced
end

unevaluated_value(bc::Broadcast.Broadcasted{MatMulStyle}) = Unevaluated(bc)
unevaluated_value(x) = Broadcast.materialize(x)

# The rows of the tallest tile of a product of `BFloat16` matrices, which a
# function of whole columns needs (`layernorm` of 128 rows, a softmax over 128
# keys).
const TALL_ROWS = 128

# The measured bound on the relative error of a probability computed in the
# cores.
const SOFTMAX_ERROR = 2.0e-5

# The least exponent of a softmax computed in the cores: a probability is at
# least `exp(SOFTMAX_FLOOR)` over the sum of its column.
const SOFTMAX_FLOOR = -64.0f0

"""
    column_softmax(x) -> Unevaluated

The softmax of the columns of `x`, a matrix product of `BFloat16` matrices or a
broadcast expression over one that is not computed yet: `exp.(x .- m) ./
sum(exp.(x .- m); dims = 1)` with `m = maximum(x; dims = 1)`, as an expression
that the cores compute with the product. It is NNlib's `softmax(x; dims = 1)` of
such an `x` with IRON's extension for NNlib loaded (`using NNlib`), so that under
[`@fuse`](@ref)

    p = softmax(W * h .+ b; dims = 1)

is computed by the cores as part of the product and `p` is an `NPUArray` of
`Float32`: every probability is within a relative $(SOFTMAX_ERROR) of the exact
softmax of the `Float32` values the cores have for `W * h .+ b`, down to
probabilities of 1e-27; a smaller one comes out as that, never as zero.

A column of up to 64 rows is reduced by the core that holds it as part of the
product. Longer columns go through the array once more in the same launch (see
[`fused_column_pass!`](@ref)), as the softmax kernels of MLIR-AIE's IRON take theirs:
whole columns in the memory of a core, where the largest is found, then the sum
of the exponentials, then the scaled exponentials. The bound on a probability
is the same. A column that the memory of a core has no room for, from 2400 to
3700 rows by the sizes of the product, is an error that says what the core
would need.

With the extension, the softmax along other `dims` of such an `x` is that of the
computed array, and the softmax of an `NPUArray` is computed on the host and
gives a new `NPUArray`.
"""
function column_softmax(x::Union{MatMul, Unevaluated{<:Any, 2}})
    # Limited from below so that the products that follow stay clear of the
    # smallest `Float32`, where the cores' arithmetic loses its accuracy.
    shifted = Broadcast.broadcasted(above_softmax_floor, Broadcast.broadcasted(-, x, maximum(x; dims = 1)))
    powers = Unevaluated(Broadcast.broadcasted(exp, shifted))
    scale = Broadcast.broadcasted(inv, sum(powers; dims = 1))
    return Unevaluated(Broadcast.broadcasted(*, powers, scale))
end

# The measured bound on what the cores are off by in an element of a column
# before `layernorm` divides it by the root, as a multiple of the largest
# element of the column: two roundings of an element of that size, one of the
# mean and one of the difference.
const LAYERNORM_ERROR = 2.5e-7

"""
    layernorm(x; eps = 1.0f-5)

Each column of the matrix `x` with its mean subtracted and divided by
`sqrt(variance + eps)`, where the variance is the mean of the squared
deviations: layer normalization without gain and bias, which are a product and
a sum with vectors along the rows, `layernorm(x) .* g .+ b`.

Of a matrix product of `BFloat16` matrices or a broadcast expression over one
that is not computed yet, under [`@fuse`](@ref), it is an expression that the
cores compute with the product: sums over each column and
[`inverse_sqrt`](@ref). The core that holds a column makes its sums, so a
product stored as `BFloat16` has at most $TALL_ROWS rows; one stored as
`Float32` can have more, and is then normalized in a pass of its own after the
product.

The cores are off by up to $(LAYERNORM_ERROR) times the largest element of a
column in every element of it, before the division by the root: their mean is
the sum times a rounded `1 / rows`, and their `Float32` sums drop the bits of
the smaller addend that are shifted out. The root divides that too, so a column
of nearly equal elements far from zero shows it: of a column of 1000s on 100
rows, whose result is 0, the elements come out as 0.02, where the bound is
`$(LAYERNORM_ERROR) * 1000 / sqrt(eps)`, 0.08. To that comes the relative error
of [`inverse_sqrt`](@ref). Of any other matrix it is
computed on the host, and of an `NPUArray` it gives a new `NPUArray`.

      @fuse h .= BFloat16.(layernorm(W * x .+ b))
"""
function layernorm(x::AbstractMatrix; eps::Real = 1.0f-5)
    centered = x .- sum(x; dims = 1) ./ size(x, 1)
    return centered .* inverse_sqrt.(sum(abs2, centered; dims = 1) ./ size(x, 1) .+ eps)
end
layernorm(x::NPUArray{<:AbstractFloat, 2}; eps::Real = 1.0f-5) = NPUArray(layernorm(Array(x); eps))
function layernorm(x::Union{MatMul, Unevaluated{<:Any, 2}}; eps::Real = 1.0f-5)
    share = 1.0f0 / size(x, 1)
    mean = Broadcast.broadcasted(scaled, sum(x; dims = 1), share)
    centered = Unevaluated(Broadcast.broadcasted(-, x, mean))
    squares = Unevaluated(Broadcast.broadcasted(squared, centered))
    scale = Broadcast.broadcasted(normalizer, sum(squares; dims = 1), share, Float32(eps))
    return Unevaluated(Broadcast.broadcasted(*, centered, scale))
end
fuses(::typeof(layernorm)) = true

# What `layernorm` is made of. The numbers are part of the code of the cores,
# not arguments that they take at run time.
scaled(x, factor) = x * factor
squared(x) = x * x
normalizer(sum, share, eps) = inverse_sqrt(sum * share + eps)
is_compiled(::typeof(scaled), i) = i == 2
is_compiled(::typeof(normalizer), i) = i >= 2

# `x`, or the least exponent of a softmax if that is larger. A function rather
# than `max` with a number, which would be taken at run time, and could not be
# in a pass over long columns.
above_softmax_floor(x) = max(x, SOFTMAX_FLOOR)
