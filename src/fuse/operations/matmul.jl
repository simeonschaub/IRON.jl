# Matrix products of `NPUArray`s in a fused function: the product that is not
# computed yet, the expressions over one, and what a product is as a stage. The
# tiles and the launches are chosen in `src/fuse/choice.jl`
# and `src/fuse/tile_launch.jl`.

"""
    MatMul{S} <: AbstractMatrix{S}

The product of two [`NPUArray`](@ref) matrices, not yet computed: the leaf that a
broadcast expression over a product is fused around. In a function under
[`@fuse`](@ref), `A * B` is one; anywhere else `A * B` computes the product
right away.

The element type `S` is the type the NPU accumulates the product in, which is wider
than the operands': `Float32` for `BFloat16` and `Int32` for `Int8` (see
[`acctype`](@ref)).

A `MatMul` refers to its operands and reads them when it is materialized, by
broadcasting over it or with `copy`, `NPUArray` or `Array`. `similar(p)` and
`similar(p, T)` compute nothing: they allocate an `NPUArray` of the product's
size, for the product or for a function of it with elements of `T`.

The sum of two of them, `p + q` or `p .+ q`, is a `MatMul` again: the cores
accumulate the terms into the same tile, so the sum costs no pass of its own.
It is how a function of a product reads another array of the product's size,
as a product with an identity matrix: the residual `Id * x .+ W * h .+ b`, or
a mask added to the scores of an attention before their `softmax`. The terms
are products of `BFloat16` matrices stored as such, of the same number of rows
and of columns.
"""
struct MatMul{S, T, TA <: MatrixOperand, TB <: MatrixOperand} <: Operation{S, 2}
    a::TA
    b::TB
    # The operands of the products that are added to `a * b`: `more[2i - 1] *
    # more[2i]` for every further term.
    more::Vector{NPUArray}
    function MatMul(p::MatMul{S, T, TA, TB}, more::Vector{NPUArray}) where {S, T, TA, TB}
        return new{S, T, TA, TB}(p.a, p.b, more)
    end
    function MatMul(a::MatrixOperand, b::MatrixOperand)
        T = operand_family(eltype(a))
        operand_family(eltype(b)) === T || error(
            "IRON: the NPU multiplies Int8 matrices with each other, and BFloat16 \
            matrices and what decodes to them with each other; got $(eltype(a)) \
            and $(eltype(b)). Convert one, for example by broadcasting `BFloat16` \
            over the expression that produced it"
        )
        (is_grouped(eltype(a)) && a isa NPUArray || is_grouped(eltype(b)) && b isa NPUArray) && error(
            "IRON: Packed codes and MX blocks are operands of a matrix product as a \
            `QuantizedMatrix`, which stores them the way the cores read them"
        )
        (b isa TurnedMatrix || a isa TurnedMatrix && !(eltype(a) === eltype(b) === Int8 && b isa NPUArray)) && error(
            "IRON: of a matrix product, only the first factor can be the transpose of an `NPUArray`, and only where \
            both hold `Int8`; got $(eltype(a)) and $(eltype(b)). Store the transpose as an array: \
            `NPUArray(permutedims(Array(A)))`"
        )
        size(a, 2) == size(b, 1) || throw(
            DimensionMismatch(
                "A has dimensions $(size(a)) but B has dimensions $(size(b))"
            )
        )
        return new{acctype(T), T, typeof(a), typeof(b)}(a, b, NO_TERMS)
    end
end

const NPUMatrix{T} = NPUArray{T, 2}

# The further terms of a product that has none. It is shared and never changed.
const NO_TERMS = NPUArray[]

Base.size(p::MatMul) = (size(p.a, 1), size(p.b, 2))

# Whether `p` and `q` are the same product: of the same arrays, term by term.
same_product(p::MatMul, q::MatMul) = p.a === q.a && p.b === q.b &&
    length(p.more) == length(q.more) && all(splat(===), zip(p.more, q.more))

function Base.:+(p::MatMul, q::MatMul)
    size(p) == size(q) || throw(
        DimensionMismatch("a product of dimensions $(size(p)) and one of $(size(q)) cannot be added")
    )
    for x in (p.a, p.b, q.a, q.b)
        x isa NPUMatrix{BFloat16} || error(
            "IRON: the cores add products of BFloat16 matrices that are stored as \
            such into one result; got an operand of $(eltype(x))" *
                (x isa NPUArray ? "" : " in a `$(nameof(typeof(x)))`")
        )
    end
    more = copy(p.more)
    push!(more, q.a, q.b)
    append!(more, q.more)
    return MatMul(p, more)
end

# `p .+ q` with whatever else is added in the same call.
Broadcast.broadcasted(::typeof(+), p::MatMul, q::MatMul) = p + q
Broadcast.broadcasted(::typeof(+), p::MatMul, q::MatMul, rest...) = Broadcast.broadcasted(+, p + q, rest...)

# An array for the product or for a function of it: nothing is computed.
Base.similar(p::MatMul{S}) where {S} = NPUArray{S}(undef, size(p))
Base.similar(p::MatMul, ::Type{T}) where {T} = NPUArray{T}(undef, size(p))
Base.similar(p::MatMul, ::Type{T}, dims::Dims) where {T} = NPUArray{T}(undef, dims)

Base.getindex(::MatMul, ::Int...) = error(
    "IRON: a lazy matrix product has no elements until it is computed; `copy` it, \
    or broadcast over it"
)

function Base.show(io::IO, ::MIME"text/plain", p::MatMul{S, T}) where {S, T}
    M, N = size(p)
    return print(
        io, M, "×", N, " MatMul{", S, "}: the product of a ", size(p.a, 1), "×",
        size(p.a, 2), " ", eltype(p.a), " and a ", size(p.b, 1), "×", size(p.b, 2), " ",
        eltype(p.b), " matrix", isempty(p.more) ? "" : " and $(length(p.more) ÷ 2) more added to it",
        ", computed when it is materialized"
    )
end
Base.show(io::IO, p::MatMul{S}) where {S} = print(io, "MatMul{", S, "}(", size(p.a), ", ", size(p.b), ")")

"""
    copy(p::MatMul) -> NPUArray
    NPUArray(p::MatMul) -> NPUArray
    Array(p::MatMul) -> Array

Compute the product on the NPU.
"""
# Before the result is made: see `stage_outside`.
Base.copy(p::MatMul{S}) where {S} = (stage_outside(); store_stage!(fresh_array(S, size(p)), p))
NPUArray(p::MatMul) = copy(p)
Base.Array(p::MatMul) = Array(copy(p))
Base.collect(p::MatMul) = Array(p)

"""
    A * B -> NPUArray

The product of two matrices on the NPU, computed there in `acctype(eltype(A))`.
Two `Int8` [`NPUArray`](@ref)s give `Int32`. Operands that are `BFloat16` or
decode to it give `Float32`, in any combination: an `NPUArray` of `BFloat16` or of
a microfloat stored one code per byte, and a [`QuantizedMatrix`](@ref) of packed
codes or MX blocks. Of two `Int8` matrices, the first may be the transpose of an
`NPUArray`, `A' * B`, which the cores read as `A` is stored.
"""
Base.:*(a::NPUMatrix, b::NPUMatrix) = copy(MatMul(a, b))
Base.:*(a::TurnedMatrix, b::MatrixOperand) = copy(MatMul(a, b))
Base.:*(a::NPUMatrix, b::TurnedMatrix) = copy(MatMul(a, b))
Base.:*(a::QuantizedMatrix, b::MatrixOperand) = copy(MatMul(a, b))
Base.:*(a::NPUMatrix, b::QuantizedMatrix) = copy(MatMul(a, b))

"""
    mul!(C::NPUArray, A::NPUArray, B::NPUArray) -> C

Compute the matrix product `A * B` on the NPU and store it in `C`, whose element
type is `acctype(eltype(A))`. The design is compiled the first time a product of
its kind is computed and reused after that, for most products whatever their
sizes.

The product is submitted to the task's stream, and `mul!` returns before it has
finished; reading `C` on the host waits for it. To time a product, use
[`IRON.@sync`](@ref), which waits for the launches of the calling task.
"""
function LinearAlgebra.mul!(c::NPUMatrix, a::MatrixOperand, b::MatrixOperand)
    return store_stage!(c, MatMul(a, b))
end

"""
    MatMulStyle

The broadcast style of an expression with a [`MatMul`](@ref) in it. Materializing
such an expression compiles its function into the design that computes the product.
"""
struct MatMulStyle <: Broadcast.AbstractArrayStyle{2} end

function MatMulStyle(::Val{N}) where {N}
    N <= 2 || error(
        "IRON: a matrix product broadcasts with scalars and with vectors along its \
        rows, not with arrays of $N dimensions"
    )
    return MatMulStyle()
end
Broadcast.BroadcastStyle(::Type{<:MatMul}) = MatMulStyle()
Broadcast.BroadcastStyle(::MatMulStyle, ::NPUArrayStyle{N}) where {N} = MatMulStyle(Val(N))

# The `T` of `runtime_arguments` for the product a function is fused into.
argument_family(p::MatMul) = operand_family(eltype(p.a))

# Whether argument `i` of `f` in a fused expression is compiled into the design
# when it is a number.
is_compiled(f, i) = false
is_compiled(::typeof(shift_round_saturate), i) = i == 3
"""
    fuse(bc::Broadcasted) -> (fused, product, arguments)

Split a broadcast expression over a [`MatMul`](@ref) into the [`Epilogue`](@ref),
the function of its elements (or `nothing` if the expression is the product itself),
the product, and the function's vector arguments.
"""
function fuse(bc::Broadcast.Broadcasted)
    product = find_producer(bc)
    product isa MatMul || error("IRON: this broadcast expression has no matrix product in it")
    fused, arguments = recorded(bc, product) do e, v
        e.shapes[v] == size(product) || error(
            "IRON: this expression has the size $(e.shapes[v]), and the cores compute \
            functions of a matrix product that have the size of the product, \
            $(size(product)). The sums or maxima of its columns are computed there \
            as part of such a function, as in `x ./ sum(x; dims = 1)`"
        )
        epilogue(e, v)
    end
    return fused, product, arguments
end

function Base.copy(bc::Broadcast.Broadcasted{MatMulStyle})
    O = Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(O) || error(
        "IRON: the element type of this broadcast expression is not concrete ($O); \
        its functions must be type-stable on the element types involved"
    )
    # The launch writes every element, so the buffer need not be cleared.
    stage_outside()
    return copyto!(fresh_array(O, size(bc)), bc)
end

Base.copyto!(dest::NPUArray, bc::Broadcast.Broadcasted{MatMulStyle}) = store_stage!(dest, bc)

function Base.copyto!(dest::AbstractArray, bc::Broadcast.Broadcasted{MatMulStyle})
    axes(dest) == axes(bc) || throw(
        DimensionMismatch("destination axes $(axes(dest)) do not match those of the product, $(axes(bc))")
    )
    return copyto!(dest, copy(bc))
end

# What a matrix product is as the producer of a `Statement`.
producer_kind(::MatMul) = :matmul
producer_name(::MatMul) = "matrix product"
producer_operands(p::MatMul) = (p.a, p.b)
more_operands(p::MatMul) = p.more
# Whether the first factor is the transpose of what is stored.
is_turned(p::MatMul) = p.a isa TurnedMatrix
# The sizes of a product, with those along K of the terms added to it after its
# own.
function producer_shape(p::MatMul)
    M, K, N = size(p.a, 1), size(p.a, 2), size(p.b, 2)
    isempty(p.more) && return (M, K, N)
    return (M, K, N, (size(p.more[i], 2) for i in 1:2:length(p.more))...)
end

# The statement that computes `fused` of the product `p` and `arguments` into
# `c`. Without a function, a `c` of another element type than the product's is
# a conversion, which is a fused function too. The statement computes elements
# of the type that `c` holds.
function matmul_statement(c::NPUArray, fused, p::MatMul{S, T}, arguments) where {S, T}
    size(c) == size(p) || throw(
        DimensionMismatch("the product has dimensions $(size(p)) but its destination has $(size(c))")
    )
    aliases(x) = same_buffer(c, x)
    (
        any(aliases, map(storage, (p.a, p.b))) || any(aliases, p.more) ||
            any(x -> x isa NPUArray && aliases(x), arguments)
    ) && error(
        "IRON: the destination of a matrix product cannot be one of its operands, \
        or a `reshape` of one"
    )
    if T === Int8
        # What the cores apply 16 lanes at a time is the function up to the
        # narrowing of an `Int8` result, and it leaves the product an `Int32`.
        inner = eltype(c) === Int8 ? first(narrowing(fused)) : fused
        result_eltype(inner, S) === S || error(
            "IRON: the function fused into a product of Int8 matrices computes \
            Int32 values from it, which `shift_round_saturate` can then narrow. This one \
            computes $(result_eltype(inner, S)): a number in it is an `Int32`, as in `.+ Int32(7)`"
        )
    elseif fused === nothing && eltype(c) !== S
        fused, _, arguments = fuse(as_eltype(eltype(c), p))
    end
    result_eltype(fused, S) === eltype(c) || error(
        "IRON: this expression computes $(result_eltype(fused, S)) elements, which \
        are not stored into an array of $(eltype(c))"
    )
    return Statement(fused, c, p, collect(Any, arguments))
end

"""
    acctype(T) -> Type

The element type a product of two matrices stored as `T` is accumulated in on the
NPU: `Int32` for `Int8`, and `Float32` for `BFloat16` and for what the cores
decode to it (see [`operand_family`](@ref)). It is the element type of `A * B`.
"""
acctype(::Type{Int8}) = Int32
acctype(::Type{T}) where {T} = (operand_family(T); Float32)
