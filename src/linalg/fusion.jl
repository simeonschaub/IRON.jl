# Elementwise functions fused into a matrix product.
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
    shift_round_saturate(T, x, shift) -> T

`x / 2^shift` rounded to the nearest integer, halves upwards, and limited to the
range of the integer type `T`: how the result of an integer matrix product
becomes an operand again.

Broadcast as the outermost function of a fused expression over a product of
`Int8` matrices, it is what the vector unit does to an accumulator in one
instruction ([`vsrs`](@ref)), with the same rounding, and the result is stored as
`T = Int8`:

    @fuse h = shift_round_saturate.(Int8, relu.(W * x .+ bias), 7)
"""
function shift_round_saturate(::Type{T}, x::Integer, shift::Integer) where {T <: Integer}
    0 <= shift < 8 * sizeof(x) || throw(DomainError(shift, "the shift of a $(typeof(x)) is between 0 and $(8 * sizeof(x) - 1)"))
    wide = widen(x)
    half = shift == 0 ? zero(wide) : one(wide) << (shift - 1)
    return clamp((wide + half) >> shift, T)
end
shift_round_saturate(::Type{T}, v::Vec{N, Int32}, shift::Integer) where {T <: Union{Int8, Int16}, N} =
    vsrs(Vec{N, T}, v, Int32(shift))

"""
    argument_eltype(T) -> Type

The element type of the vector arguments of a function fused into a product of
matrices of `T`: `T` itself for `BFloat16`, and `Int32`, the type of the product,
for `Int8`.
"""
argument_eltype(::Type{BFloat16}) = BFloat16
argument_eltype(::Type{Int8}) = Int32

# Convert the lanes of a vector, or a number, to element type `T`.
@inline convert_elements(::Type{T}, v::Vec{N}) where {T, N} = Vec{N, T}(v)
@inline convert_elements(::Type{T}, x::Number) where {T} = T(x)

# Copy the block of a pass over columns in the FIFO object `tile`, in which the
# values are pairs of `BFloat16`, to `work` (see `reduce_block!`).
@inline function load_block!(
        work::Tile{Float32, Tuple{64, N, 1}}, tile::Tile{BFloat16, Tuple{64, N, 1}},
    ) where {N}
    for j in 1:N
        vstore!(vreinterpret(Vec{16, Float32}, vload(Vec{32, BFloat16}, tile, 1, j, 1)), work, 1, j, 1)
        vstore!(vreinterpret(Vec{16, Float32}, vload(Vec{32, BFloat16}, tile, 33, j, 1)), work, 17, j, 1)
    end
    return nothing
end

# Take the function's arguments for the coming tile of the product: they are the
# first columns of the next object on A's FIFO, and are copied to `ev` so that the
# object can be released for the tiles of A behind it.
#
# Where A is in lower precision its FIFO carries bytes, and the arguments are the
# first bytes of the object: argument `q` is the `2 M` bytes from byte
# `2 M (q - 1)` on, counted down the columns of the object, and 32 of them are 16
# elements.
@generated function load_arguments!(
        f, a::FifoHandle{Name, Port, Tile{TA, Tuple{P, KA, 1}}},
        ev::Tile{T, Tuple{M, QQ, 1}}, ::Val{R},
    ) where {Name, Port, TA, P, KA, T, M, QQ, R}
    Q = nargs(f)
    Q == 0 && return Expr(:block, Expr(:meta, :inline), :(return nothing))
    copies = map([(q, row) for q in 1:Q for row in 1:16:R]) do (q, row)
        TA === T && return :(vstore!(vload(Vec{16, $T}, et, $row, $q, 1), ev, $row, $q, 1))
        byte = sizeof(T) * (M * (q - 1) + row - 1)
        (P % 32 == 0 && byte + 32 <= P * KA) || error(
            "IRON: $Q arguments of $M rows do not fit a $P x $KA tile of $TA"
        )
        bytes = :(vload(Vec{32, $TA}, et, $(byte % P + 1), $(byte ÷ P + 1), 1))
        :(vstore!(vreinterpret(Vec{16, $T}, $bytes), ev, $row, $q, 1))
    end
    body = quote
        et = acquire!(a)
        $(copies...)
        release!(a)
        return nothing
    end
    return Expr(:block, Expr(:meta, :inline), body.args...)
end

# For `Int8` operands the object is a tile of A's in strips of 8 rows, and holds
# for each strip and argument the 16 `Int32` lanes that go with two columns of a
# strip of the product: the strip's 8 values twice, as 64 bytes at the start of
# the strip's 8 columns for that argument.
@generated function load_arguments!(
        f, a::FifoHandle{Name, Port, Tile{Int8, Tuple{8, K, MB}}},
        ev::Tile{Int8, Tuple{64, QQ, MB}}, ::Val{R},
    ) where {Name, Port, K, MB, QQ, R}
    Q = nargs(f)
    Q == 0 && return Expr(:block, Expr(:meta, :inline), :(return nothing))
    copies = [
        :(vstore!(vload(Vec{64, Int8}, et, 1, $(8 * (q - 1) + 1), $bi), ev, 1, $q, $bi))
            for q in 1:Q for bi in 1:MB
    ]
    body = quote
        et = acquire!(a)
        $(copies...)
        release!(a)
        return nothing
    end
    return Expr(:block, Expr(:meta, :inline), body.args...)
end

# --- the lazy product -------------------------------------------------------------

"""
    MatMul{S} <: AbstractMatrix{S}

The product of two [`NPUArray`](@ref) matrices, not yet computed: the leaf that a
broadcast expression over a product is fused around. [`@fuse`](@ref) puts one
where a product is written inside a broadcast expression; `A * B` anywhere else
computes the product right away.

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
and of columns, on a shape-generic design (see [`generic_layout`](@ref)).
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
Base.copy(p::MatMul{S}) where {S} = fused_matmul!(_npu_empty(S, size(p)), nothing, p, NPUArray[])
NPUArray(p::MatMul) = copy(p)
Base.Array(p::MatMul) = Array(copy(p))
Base.collect(p::MatMul) = Array(p)

"""
    A * B -> NPUArray

The product of two matrices on the NPU, computed there in `acctype(eltype(A))`.
Two `Int8` [`NPUArray`](@ref)s give `Int32`. Operands that are `BFloat16` or
decode to it give `Float32`, in any combination: an `NPUArray` of `BFloat16` or of
a microfloat stored one code per byte, and a [`QuantizedMatrix`](@ref) of packed
codes or MX blocks.
"""
Base.:*(a::NPUMatrix, b::NPUMatrix) = copy(MatMul(a, b))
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
    return fused_matmul!(c, nothing, MatMul(a, b), NPUArray[])
end

# --- @fuse ------------------------------------------------------------------------

"""
    lazy_product(a, b)

What [`@fuse`](@ref) turns `a * b` into inside a broadcast expression: the
[`MatMul`](@ref) of two [`NPUArray`](@ref) matrices, and `a * b` for anything else.
"""
lazy_product(a::MatrixOperand, b::MatrixOperand) = MatMul(a, b)
lazy_product(a, b) = a * b

# Whether `head` is a dotted operator (`.+`) or a dotted assignment (`.=`, `.+=`).
function isdotted(head::Symbol)
    name = string(head)
    return length(name) > 1 && name[1] == '.' && name != "..." && name != ".."
end

# Whether `ex` is a broadcast expression (`f.(x)`, `x .+ y`).
is_broadcast(ex) = (Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)) ||
    (Meta.isexpr(ex, :call) && ex.args[1] isa Symbol && isdotted(ex.args[1]))

# Whether `ex` is a product, or a broadcast expression with a product among its
# operands: what a function of whole columns can be fused with.
is_product(ex) = Meta.isexpr(ex, :call, 3) && ex.args[1] === :*
# Whether `ex` is a call of a function named `conv`, of this module or any other.
is_conv(ex) = Meta.isexpr(ex, :call) && (
    ex.args[1] === :conv ||
        (Meta.isexpr(ex.args[1], :., 2) && ex.args[1].args[2] === QuoteNode(:conv))
)
has_product(ex) = is_product(ex) || is_conv(ex) ||
    (is_broadcast(ex) && any(has_product, Meta.isexpr(ex, :.) ? ex.args[2].args : ex.args[2:end]))

# Whether `ex` is a call of a function, not of an operator, with such an argument.
is_fusable_call(ex) = Meta.isexpr(ex, :call) && !is_broadcast(ex) &&
    !(ex.args[1] isa Symbol && Base.isoperator(ex.args[1])) && any(has_product, ex.args[2:end])

# Rewrite the products that are operands of a broadcast in `ex`. `operand` says
# whether `ex` itself is such an operand.
function fuse_products(ex, operand::Bool)
    ex isa Expr || return ex
    ex.head === :quote && return ex
    recurse(into) = arg -> fuse_products(arg, into)
    if operand && is_product(ex)
        return Expr(:call, lazy_product, map(recurse(false), ex.args[2:3])...)
    elseif operand && is_conv(ex)
        parameters = filter(arg -> Meta.isexpr(arg, :parameters), ex.args[2:end])
        args = filter(arg -> !Meta.isexpr(arg, :parameters), ex.args)
        return Expr(:call, lazy_call, map(recurse(false), parameters)..., map(recurse(false), args)...)
    elseif is_fusable_call(ex)
        # f(A * B .+ c): the argument is passed on as it is written if `f` can be
        # fused with it, and what `f` then gives is computed here unless this is
        # an operand of a broadcast itself.
        parameters = filter(arg -> Meta.isexpr(arg, :parameters), ex.args[2:end])
        args = map(filter(arg -> !Meta.isexpr(arg, :parameters), ex.args[2:end])) do arg
            has_product(arg) ? Expr(:., unevaluated, Expr(:tuple, fuse_products(arg, true))) :
                fuse_products(arg, false)
        end
        call = operand ? unevaluated_call : fused_call
        return Expr(:call, call, map(recurse(false), parameters)..., fuse_products(ex.args[1], false), args...)
    elseif ex.head === :do
        # The function of a `do` block is the first argument of its call.
        call = ex.args[1]
        return Expr(:do, Expr(call.head, map(recurse(false), call.args)...), fuse_products(ex.args[2], false))
    elseif Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
        # f.(args...)
        return Expr(:., fuse_products(ex.args[1], false), Expr(:tuple, map(recurse(true), ex.args[2].args)...))
    elseif Meta.isexpr(ex, :call) && ex.args[1] isa Symbol && isdotted(ex.args[1])
        # a .+ b
        return Expr(:call, ex.args[1], map(recurse(true), ex.args[2:end])...)
    elseif length(ex.args) == 2 && isdotted(ex.head)
        # c .= rhs
        return Expr(ex.head, fuse_products(ex.args[1], false), fuse_products(ex.args[2], true))
    end
    return Expr(ex.head, map(recurse(false), ex.args)...)
end

# Whether `ex` defines a function.
function is_definition(ex)
    (Meta.isexpr(ex, :function) || Meta.isexpr(ex, :->)) && return true
    Meta.isexpr(ex, :(=), 2) || return false
    head = ex.args[1]
    while Meta.isexpr(head, :where) || Meta.isexpr(head, :(::))
        head = head.args[1]
    end
    return Meta.isexpr(head, :call)
end

# The heads of what a macro expands to that names no variable: its symbols
# are words of the compiler, as `pop` in `Expr(:inbounds, :pop)`.
const COMPILER_FORMS = (:inbounds, :meta, :boundscheck, :loopinfo, :symbolicgoto, :symboliclabel, :isdefined, :static_parameter, :copyast)

# Whether what `ex` assigns or reads is in a scope of its own, or cannot be seen.
is_opaque(ex) = is_definition(ex) || (
    ex isa Expr && (
        ex.head in (:do, :generator, :comprehension, :typed_comprehension, :macrocall, :quote) || ex.head in COMPILER_FORMS
    )
)

# Whether `ex` is an assignment to variables, plain (`=`) or updating (`+=`), and
# not a broadcast one (`.=`) or a definition.
function is_assignment(ex)
    (ex isa Expr && length(ex.args) == 2 && !is_definition(ex)) || return false
    name = string(ex.head)
    return ex.head === :(=) ||
        (endswith(name, "=") && !isdotted(ex.head) && !(ex.head in (:kw, :(==), :(===), :<=, :>=, :!=, :(!==))))
end

# The variables an assignment to `lhs` assigns: none for `a[i] = x` or `a.f = x`.
assigned_variables(lhs::Symbol) = Symbol[lhs]
function assigned_variables(lhs)
    Meta.isexpr(lhs, :(::), 2) && return assigned_variables(lhs.args[1])
    Meta.isexpr(lhs, :tuple) || return Symbol[]
    return reduce(vcat, map(assigned_variables, lhs.args); init = Symbol[])
end

# What `@fuse` evaluates for `body`.
fused_body(body) = fuse_products(body, false)

# Reject what an expression evaluated in a function of its own would do
# differently from the expression where it stands: return from the enclosing
# function, and assign variables other than `exported` that the code after it
# may be meant to see. A loop, a `let` and a `try` are left alone: what they
# assign is their own, or a variable around the expression that the function
# shares.
function check_expression(ex, exported)
    (ex isa Expr && !is_opaque(ex)) || return nothing
    ex.head === :return && error(
        "@fuse: `return` in a fused expression would not return from the function \
        the expression is in. Apply `@fuse` to the function definition instead"
    )
    if exported !== nothing && is_assignment(ex)
        # A variable that a macro made for itself has a name of its own.
        hidden = filter(v -> !startswith(string(v), '#'), setdiff(assigned_variables(ex.args[1]), exported))
        isempty(hidden) || error(
            "@fuse: the assignment to `$(first(hidden))` is nested in the fused \
            expression, which is evaluated in a function of its own, so the variable \
            would not be assigned after it. Make the assignment a statement of a \
            `begin` block that `@fuse` is applied to, or apply `@fuse` to a function \
            definition"
        )
    end
    if ex.head in (:for, :while, :let, :try)
        # What these assign is their own; a `return` in them is none of the
        # enclosing function all the same.
        foreach(arg -> check_expression(arg, nothing), ex.args)
    elseif ex.head === :tuple && any(arg -> Meta.isexpr(arg, :(=), 2) || Meta.isexpr(arg, :parameters), ex.args)
        # A named tuple: `name = value` in it names a field.
        for arg in ex.args
            check_expression(Meta.isexpr(arg, :(=), 2) ? arg.args[2] : arg, exported)
        end
    else
        foreach(arg -> check_expression(arg, exported), ex.args)
    end
    return nothing
end

# What a variable of a fused block that has no value before the block is passed
# into the block's function as.
struct Unassigned end

# A `begin` block as `@fuse` evaluates it. The variables that its statements
# assign go into the function it is evaluated in as arguments, with the values
# they have, and come out of it next to the block's value.
function fused_block(block, mod::Module, source)
    statements = filter(arg -> !(arg isa LineNumberNode), block.args)
    exported = unique(
        reduce(
            vcat, [assigned_variables(st.args[1]) for st in statements if is_assignment(st)];
            init = Symbol[],
        )
    )
    check_expression(block, exported)
    names = setdiff(free_variables(block, mod), exported)
    value = gensym(:value)
    parameters = Expr(:tuple, names..., exported...)
    result(body) = isempty(exported) ? body : Expr(:block, :($value = $body), Expr(:tuple, value, exported...))
    raw = Expr(:->, parameters, Expr(:block, source, result(unrolled_loops(block, Symbol[names..., exported...]))))
    queued = Expr(:->, parameters, result(fused_body(block)))
    inputs = [
        Expr(:if, Expr(:macrocall, Symbol("@isdefined"), LineNumberNode(0), v), v, Unassigned())
            for v in exported
    ]
    call = :($fused($raw, $queued, $(names...), $(inputs...)))
    isempty(exported) && return call
    # An assignment evaluates to its right-hand side, whose first element is the
    # block's value.
    return :($first($(Expr(:(=), Expr(:tuple, :_, exported...), call))))
end

# The names that the arguments of a definition with the signature `head` give
# the body, those of an argument that the signature takes apart included, or
# `nothing` if the signature is not understood.
function argument_names(head)
    while Meta.isexpr(head, :where) || (Meta.isexpr(head, :(::), 2) && Meta.isexpr(head.args[1], (:call, :where, :tuple)))
        head = head.args[1]
    end
    given = Meta.isexpr(head, :call) ? head.args[2:end] : Meta.isexpr(head, :tuple) ? head.args : Any[head]
    names = Symbol[]
    function name!(arg)
        (Meta.isexpr(arg, :parameters) || Meta.isexpr(arg, :tuple)) && return all(name!, arg.args)
        (Meta.isexpr(arg, :kw) || Meta.isexpr(arg, :...) || Meta.isexpr(arg, :(=))) && return name!(arg.args[1])
        Meta.isexpr(arg, :(::), 1) && return true
        Meta.isexpr(arg, :(::), 2) && return name!(arg.args[1])
        arg isa Symbol || return false
        arg === :_ || push!(names, arg)
        return true
    end
    all(name!, given) || return nothing
    return allunique(names) ? names : nothing
end

# --- loops over tuples --------------------------------------------------------------

"""
    IRON.unrolled(f, state, iterable) -> state

`state = f(state, x)` for every `x` of `iterable`, which is what `@fuse`
makes of a `for` loop in the body of a function for the pass over typed code:
`state` are the variables of the function that the loop uses. For a tuple,
and for `zip` and `enumerate` of tuples, the calls are written out one after
another, so that each has the type of its element and a fused function has a
stage for each; anything else is the loop it was.
"""
@generated function unrolled(f::F, state, iterable) where {F}
    elements = unrolled_elements(iterable, :iterable)
    body = Expr(:block, Expr(:meta, :inline))
    if elements === nothing
        push!(
            body.args, :(
                for x in iterable
                    state = f(state, x)
                end
            )
        )
    else
        for x in elements
            push!(body.args, :(state = f(state, $x)))
        end
    end
    push!(body.args, :(return state))
    return body
end

# An expression for each element of `ex`, a value of the type `T`, if the
# type gives their number.
function unrolled_elements(@nospecialize(T), ex)
    if T <: Tuple
        (T isa DataType && !any(Base.isvarargtype, T.parameters)) || return nothing
        return Any[:($ex[$i]) for i in 1:fieldcount(T)]
    elseif T <: Base.Iterators.Enumerate && T isa DataType
        inner = unrolled_elements(fieldtype(T, :itr), :($ex.itr))
        inner === nothing && return nothing
        return Any[:(($i, $(inner[i]))) for i in eachindex(inner)]
    elseif T <: Base.Iterators.Zip && T isa DataType
        types = fieldtype(T, :is)
        (types isa DataType && fieldcount(types) > 0) || return nothing
        parts = Any[unrolled_elements(fieldtype(types, j), :($ex.is[$j])) for j in 1:fieldcount(types)]
        any(isnothing, parts) && return nothing
        # `zip` ends with the shortest.
        return Any[Expr(:tuple, (part[i] for part in parts)...) for i in 1:minimum(length, parts)]
    end
    return nothing
end

# Whether `ex` leaves a loop or the function, or is a place to jump to.
function leaves_loop(ex)
    ex isa Expr || return false
    ex.head in (:break, :continue, :return, :symbolicgoto, :symboliclabel) && return true
    ex.head in (:->, :function, :macro, :quote, :inert) && return false
    Meta.isexpr(ex, :macrocall) && ex.args[1] in (Symbol("@goto"), Symbol("@label")) && return true
    return any(leaves_loop, ex.args)
end

# The variables that `ex` assigns in the scope it is in: not those of a
# loop, a `let`, a `try` or a function inside it, which are their own unless
# the scope has them already.
function scope_assigned!(found::Vector{Symbol}, ex, inner::Bool)
    (ex isa Expr && !is_opaque(ex)) || return found
    head = ex.head
    head in (:->, :function, :macro, :generator, :comprehension, :typed_comprehension, :do) && return found
    if head in (:for, :while, :let, :try)
        inner && foreach(a -> scope_assigned!(found, a, inner), ex.args)
        return found
    elseif head === :local
        foreach(a -> append!(found, assigned_variables(a isa Expr && a.head === :(=) ? a.args[1] : a)), ex.args)
    elseif head === :tuple && any(a -> Meta.isexpr(a, :(=), 2), ex.args)
        foreach(a -> scope_assigned!(found, Meta.isexpr(a, :(=), 2) ? a.args[2] : a, inner), ex.args)
        return found
    elseif head === :kw
        return scope_assigned!(found, ex.args[2], inner)
    elseif is_assignment(ex)
        append!(found, assigned_variables(ex.args[1]))
    end
    foreach(a -> scope_assigned!(found, a, inner), ex.args)
    return found
end

"""
    unrolled_loops(body, names) -> Expr

`body`, the body of a function with the arguments `names`, with every `for`
loop made a call of [`IRON.unrolled`](@ref): `for x in xs ... end` becomes

    (a, b) = IRON.unrolled((a, b), xs) do (a, b), x
        ...
        (a, b)
    end

with `a` and `b` the variables of the function that the loop uses, of which
those that it assigns are assigned from the result. A loop
stays as it is written if it has a `break`, `continue` or `return`, more than
one variable to iterate (`for i in a, j in b`), or assigns a variable of the
function that has no value before the loop.
"""
function unrolled_loops(body, names::Vector{Symbol})
    locals = unique!(vcat(names, scope_assigned!(Symbol[], body, false)))
    return unrolled_loops!(copy(names), locals, body)
end
# `defined` are the variables that have a value where `ex` stands, `locals`
# all those of the scopes around it.
function unrolled_loops!(defined::Vector{Symbol}, locals::Vector{Symbol}, ex)
    (ex isa Expr && !is_opaque(ex)) || return ex
    head = ex.head
    head in (:->, :function, :macro, :generator, :comprehension, :typed_comprehension, :do) && return ex
    if head === :for && length(ex.args) == 2 && Meta.isexpr(ex.args[1], :(=), 2) && !Meta.isexpr(ex.args[1].args[1], :outer)
        pattern, iterable = ex.args[1].args
        body = ex.args[2]
        own = assigned_variables(pattern)
        # What the loop assigns and a scope around it has: carried from one
        # time round to the next.
        carried = filter(v -> v in locals && !(v in own), unique(scope_assigned!(Symbol[], body, true)))
        inner_locals = unique!(vcat(locals, own, scope_assigned!(Symbol[], body, false)))
        if !leaves_loop(body) && all(in(defined), carried)
            iterable = unrolled_loops!(defined, locals, iterable)
            inside = unrolled_loops!(unique!(vcat(defined, own)), inner_locals, body)
            # All variables that the loop uses are passed to its body, also
            # those it only reads: a function that captured one which is
            # assigned again elsewhere would not know its type.
            read, bound = Symbol[], Symbol[]
            free_variables!(read, bound, body)
            passed = filter(v -> (v in read || v in carried) && !(v in own), unique(defined))
            state, result, names = gensym(:state), gensym(:state), Expr(:tuple, passed...)
            f = Expr(:->, Expr(:tuple, state, pattern), Expr(:block, Expr(:local, passed...), :($names = $state), inside, names))
            isempty(passed) && (f = Expr(:->, Expr(:tuple, state, pattern), Expr(:block, inside, names)))
            out = Expr(:block, :($result = $unrolled($f, $names, $iterable)))
            for v in carried
                push!(out.args, :($v = $result[$(findfirst(==(v), passed))]))
            end
            push!(out.args, nothing)
            return out
        end
        return Expr(:for, ex.args[1], unrolled_loops!(unique!(vcat(defined, own)), inner_locals, body))
    end
    if head in (:for, :while, :let, :try)
        # A scope of its own: what it assigns is not the function's afterwards.
        inner_locals = unique!(vcat(locals, scope_assigned!(Symbol[], ex, true)))
        inner = copy(defined)
        return Expr(head, map(a -> unrolled_loops!(inner, inner_locals, a), ex.args)...)
    end
    out = Expr(head)
    for a in ex.args
        push!(out.args, unrolled_loops!(defined, locals, a))
        # In order: what a statement assigns has a value for those after it.
        append!(defined, scope_assigned!(Symbol[], a, false))
    end
    return out
end

# The body of a definition under `@fuse`: as the macro rewrites it, for the
# queue, and as it is written but for its loops (see `unrolled_loops`), as a
# function of the arguments of the definition, for the pass over typed code
# (see `fused`).
function fused_definition(head, body, source)
    names = argument_names(head)
    # A signature that is not understood: the body takes its variables as a
    # closure does.
    names === nothing && return Expr(:block, source, :($fused(() -> $body, () -> $(fused_body(body)))))
    queued = Expr(:->, Expr(:tuple, names...), fused_body(body))
    # With the line of the definition: the calls in it are found by it.
    return Expr(:block, source, :($fused($(Expr(:->, Expr(:tuple, names...), unrolled_loops(body, names))), $queued, $(names...))))
end

# The variables that the expression `ex` reads and that are not its own, in
# the order it names them: what the function that `@fuse` makes of an
# expression takes as arguments, so that the pass over typed code knows their
# types. Names that are constants of the module `mod` (functions, types,
# modules) are left out, and so is what a function, a macro call or a quote
# inside `ex` names: those the function captures as any closure does. A name
# of a function of the module that `ex` uses as a value, not only to call it,
# is an argument all the same: it may be a variable of the code around the
# macro that has the name of the function, which the macro cannot see, and
# captured, such a variable can be one that Julia keeps in a box.
function free_variables(ex, mod::Module)
    read, bound, values = Symbol[], Symbol[], Symbol[]
    free_variables!(read, bound, ex)
    value_names!(values, ex)
    return filter(unique(read)) do name
        name in bound && return false
        (isdefined(mod, name) && isconst(mod, name)) || return true
        return getglobal(mod, name) isa Function && name in values
    end
end
# The names in `ex` that are not the function of a call or of a broadcast.
function value_names!(values::Vector{Symbol}, ex)
    ex isa Symbol && return push!(values, ex)
    (ex isa Expr && !is_opaque(ex)) || return values
    called = ex.head === :call || (ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple))
    for (i, a) in enumerate(ex.args)
        (called && i == 1 && a isa Symbol) || value_names!(values, a)
    end
    return values
end
function free_variables!(read::Vector{Symbol}, bound::Vector{Symbol}, ex)
    if ex isa Symbol
        # `ccall` is a word of the language, not a function that can be passed.
        (ex in (:_, :end, :begin, :ccall) || Base.isoperator(ex) || isdotted(ex)) || push!(read, ex)
        return nothing
    end
    (ex isa Expr && !is_opaque(ex)) || return nothing
    head, args = ex.head, ex.args
    recurse(x) = free_variables!(read, bound, x)
    if head === :. && length(args) == 2 && args[2] isa QuoteNode
        recurse(args[1])
    elseif head === :kw
        recurse(args[2])
    elseif head === :tuple && any(a -> Meta.isexpr(a, :(=), 2), args)
        # A named tuple: `name = value` in it names a field and binds nothing.
        foreach(a -> recurse(Meta.isexpr(a, :(=), 2) ? a.args[2] : a), args)
    elseif head === :(=) || is_assignment(ex)
        binds!(read, bound, args[1])
        # An updating assignment reads the variable as well.
        head === :(=) || recurse(args[1])
        recurse(args[2])
    elseif head === :local || head === :global
        foreach(a -> binds!(read, bound, a isa Expr && a.head === :(=) ? a.args[1] : a), args)
        foreach(a -> a isa Expr && a.head === :(=) && recurse(a.args[2]), args)
    elseif head === :try
        # try body, the variable of `catch`, its body, and `finally`.
        length(args) >= 2 && args[2] isa Symbol && push!(bound, args[2])
        foreach(i -> i == 2 || recurse(args[i]), eachindex(args))
    else
        foreach(recurse, args)
    end
    return nothing
end
# What the left-hand side `lhs` of an assignment makes a variable of the
# expression, and what it reads.
function binds!(read::Vector{Symbol}, bound::Vector{Symbol}, lhs)
    if lhs isa Symbol
        push!(bound, lhs)
    elseif Meta.isexpr(lhs, :(::), 2)
        binds!(read, bound, lhs.args[1])
        free_variables!(read, bound, lhs.args[2])
    elseif Meta.isexpr(lhs, :tuple) || Meta.isexpr(lhs, :parameters)
        foreach(a -> binds!(read, bound, a), lhs.args)
    else
        # `a[i] = x`, `a.f = x`: nothing is bound.
        free_variables!(read, bound, lhs)
    end
    return nothing
end

# An expression that is not a definition as `@fuse` evaluates it: as the body
# of a function of the variables that it reads, which are passed to it and not
# captured.
function fused_expression(ex, mod::Module, source)
    Meta.isexpr(ex, :block) && return fused_block(ex, mod, source)
    check_expression(ex, Symbol[])
    names = free_variables(ex, mod)
    raw = Expr(:->, Expr(:tuple, names...), Expr(:block, source, ex))
    queued = Expr(:->, Expr(:tuple, names...), fused_body(ex))
    return :($fused($raw, $queued, $(names...)))
end

"""
    @fuse expr

Fuse the elementwise functions in `expr` into the matrix products they are
applied to, and the products into as few launches as possible. `expr` is a
function definition, an assignment, a `begin` block or any other expression, and
means what it means without the macro. Two things change in how it is computed:

- A product `A * B` of [`NPUArray`](@ref) matrices that is an operand of a
  broadcast is not computed on its own. The cores apply the function to each
  tile of the product before they send it.
- The products of the expression (of the body, for a function) are collected and
  run together when it ends, or as soon as the host needs one of their arrays.
  Products that can share a design run as one launch.

      using NNlib: relu, softmax

      @fuse C .= relu.(A * B .+ bias)

      @fuse function mlp(x, W1, b1, W2, b2, W3, b3)
          h1 = BFloat16.(relu.(W1 * x .+ b1))
          h2 = BFloat16.(relu.(W2 * h1 .+ b2))
          return softmax(W3 * h2 .+ b3; dims = 1)
      end

**What fuses.** A function of the product's elements, of numbers, and of
`NPUArray` vectors with one element per row of the product (a bias). The
vectors have the operands' element type for `BFloat16`, and are `Int32` for
`Int8` operands, whose product is `Int32`; there
`shift_round_saturate.(Int8, ..., shift)` around the expression stores it as
`Int8`. The functions are called with [`Vec`](@ref)s. A number of the type such
vectors carry, and a `Float32` with `BFloat16` operands, is passed when the
product is computed, so a new value runs on the same design. Any other number,
and the shift, is part of the design. A `Float64` is taken as the nearest
`Float32`, so `BFloat16.(A * B .* 0.1)` is computed in `Float32` and not, as by
Julia, in `Float64`; a result of `Float64` is an error. A conversion written in the expression
(`BFloat16.(...)`), or assigning into an array of another element type, narrows
the product in the cores.

**Functions of columns.** `softmax` (with NNlib loaded), [`layernorm`](@ref),
and `sum` and `maximum` with `dims = 1` are functions of whole columns of a
product of `BFloat16` matrices, and are computed in the cores too:

      @fuse p .= softmax(W * h .+ b; dims = 1)

What the function does to single elements comes before its reductions, as in
`softmax(W * h .+ b)`.

**Memory** is allocated as the expression says: a result assigned with `=` or
returned is a new `NPUArray` every time, and `.=` and [`mul!`](@ref) store into
an array that exists, made for example with `similar(MatMul(W1, x), BFloat16)`.

**Tasks.** The products are collected by the task that evaluates the
expression. A task that the expression spawns needs an `@fuse` of its own.

**Launches do not wait.** The launches are submitted to the task's stream, and
the expression returns before they have finished. Reading a result on the host
waits for the launch that stores it. To time them, use [`IRON.@sync`](@ref), as
in `@elapsed IRON.@sync @fuse C .= relu.(A * B)`: like
[`IRON.synchronize`](@ref) it waits for the launches of the calling task, and
only for those.

**Assignments.** The expression is evaluated in a function of its own. So:

- `@fuse x = expr` assigns `x` where the macro stands, and `@fuse x .= expr`
  stores into the array `x`.
- `@fuse begin ... end` assigns the variables that the statements of the block
  assign.
- An assignment anywhere else in the expression, such as in a branch of an `if`,
  and a `return` are errors when the macro is expanded. This holds for what a
  macro call in the expression expands to as well, as in `@inbounds x = expr`.
"""
macro fuse(ex)
    # An expression that the macro of another module wrote under `@fuse` with
    # `esc` has the names of the code that called that macro: what `@fuse`
    # makes of it is escaped as often.
    escapes = 1
    while Meta.isexpr(ex, :escape, 1)
        ex = ex.args[1]
        escapes += 1
    end
    # What a macro call in the expression assigns or returns is seen as what
    # it expands to. A definition keeps its body as it is written.
    is_definition(ex) || (ex = macroexpand(__module__, ex))
    made = if is_definition(ex)
        Expr(ex.head, ex.args[1], fused_definition(ex.args[1], ex.args[2], __source__))
    elseif Meta.isexpr(ex, :(=), 2)
        Expr(:(=), ex.args[1], fused_expression(ex.args[2], __module__, __source__))
    elseif is_assignment(ex)
        fused_block(Expr(:block, ex), __module__, __source__)
    else
        fused_expression(ex, __module__, __source__)
    end
    for _ in 1:escapes
        made = Expr(:escape, made)
    end
    return made
end

# --- broadcasting -----------------------------------------------------------------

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

"""
    NPUArrayStyle{N}

The broadcast style of [`NPUArray`](@ref)s. Elementwise functions run on the NPU as
part of a matrix product (see [`@fuse`](@ref)); a broadcast over `NPUArray`s without
one is an error rather than a loop on the host.
"""
struct NPUArrayStyle{N} <: Broadcast.AbstractArrayStyle{N} end

NPUArrayStyle{M}(::Val{N}) where {M, N} = NPUArrayStyle{N}()
Broadcast.BroadcastStyle(::Type{<:NPUArray{T, N}}) where {T, N} = NPUArrayStyle{N}()
Broadcast.BroadcastStyle(::MatMulStyle, ::NPUArrayStyle{N}) where {N} = MatMulStyle(Val(N))

unfused_broadcast() = error(
    "IRON: a broadcast over NPUArrays runs on the NPU only under `@fuse`, as part \
    of the expression around a matrix product, a convolution or another \
    operation. To compute on the host, copy the arrays there with `Array`"
)
Base.copy(bc::Broadcast.Broadcasted{<:NPUArrayStyle}) = plain_broadcast(bc)
Base.copyto!(::AbstractArray, ::Broadcast.Broadcasted{NPUArrayStyle{0}}) = unfused_broadcast()
function Base.copyto!(dest::AbstractArray, bc::Broadcast.Broadcasted{<:NPUArrayStyle})
    # `dest .= x` is a copy.
    (bc.f === identity && bc.args isa Tuple{AbstractArray}) || return plain_broadcast!(dest, bc)
    axes(dest) == axes(bc.args[1]) || throw(
        DimensionMismatch("cannot copy an array with axes $(axes(bc.args[1])) to one with $(axes(dest))")
    )
    return copyto!(dest, bc.args[1])
end

# --- expressions not yet computed -----------------------------------------------------

"""
    Unevaluated{T,N} <: AbstractArray{T,N}

A broadcast expression over a matrix product (`N = 2`) or over a convolution
(`N = 4`), not yet computed: what [`@fuse`](@ref) passes to a function that can be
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

function host_reduction(f, x::LazyMatrix, dims)
    reduced = f(Array(copy(x)); dims)
    return reduced isa AbstractArray ? NPUArray(reduced) : reduced
end

"""
    unevaluated(x)

Broadcast over an expression by [`@fuse`](@ref), `unevaluated.(A * B .+ c)`, this
makes the expression an [`Unevaluated`](@ref) if it is over a product of
[`NPUArray`](@ref)s, and otherwise leaves it what it is.
"""
unevaluated(x) = x

# The broadcast `unevaluated.(x)`, which Julia materializes like any other.
struct Unmaterialized{X}
    x::X
end
Broadcast.broadcasted(::typeof(unevaluated), x) = Unmaterialized(x)
Broadcast.materialize(u::Unmaterialized) = unevaluated_value(u.x)
unevaluated_value(bc::Broadcast.Broadcasted{MatMulStyle}) = Unevaluated(bc)
unevaluated_value(x) = Broadcast.materialize(x)

# The value of `x`, computed if it was not.
evaluated(x::LazyMatrix) = copy(x)
evaluated(x) = x isa Operation ? copy(x) : x

"""
    fuses(f) -> Bool

Whether `f` has methods for matrix products and expressions over them that are
not computed yet ([`MatMul`](@ref), [`Unevaluated`](@ref)), which
[`@fuse`](@ref) then calls it with.
"""
fuses(f) = false
fuses(::typeof(sum)) = true
fuses(::typeof(maximum)) = true

# What `@fuse` turns `f(args...)` into when an argument is an expression over a
# product: `f` of the expression as it is if `f` can be fused with it, and of its
# value otherwise. `fused_call` computes what `f` returns.
unevaluated_call(f, args...; kwargs...) =
    fuses(f) ? f(args...; kwargs...) : f(map(evaluated, args)...; kwargs...)
fused_call(f, args...; kwargs...) = evaluated(unevaluated_call(f, args...; kwargs...))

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
    return copyto!(_npu_empty(O, size(bc)), bc)
end

# `x`, a product, a convolution or a broadcast expression over one, with its
# elements converted to `T`: what a destination of another element type than
# that of `x` stores, recorded as the conversion that the cores compute.
as_eltype(::Type{T}, x) where {T} = Broadcast.instantiate(Broadcast.broadcasted(T, x))
# `dest .= x` is the broadcast of `identity`, which adds nothing to convert.
as_eltype(::Type{T}, bc::Broadcast.Broadcasted{<:Any, <:Any, typeof(identity), <:Tuple{Any}}) where {T} =
    as_eltype(T, only(bc.args))

function Base.copyto!(dest::NPUArray, bc::Broadcast.Broadcasted{MatMulStyle})
    recorded_stage!(dest, bc) && return dest
    fused, product, arguments = fuse(bc)
    # A product of `Int8` matrices is narrowed in its own way: see `fused_matmul!`.
    if argument_family(product) !== Int8 && result_eltype(fused, eltype(product)) !== eltype(dest)
        fused, product, arguments = fuse(as_eltype(eltype(dest), bc))
    end
    return fused_matmul!(dest, fused, product, arguments)
end

function Base.copyto!(dest::AbstractArray, bc::Broadcast.Broadcasted{MatMulStyle})
    axes(dest) == axes(bc) || throw(
        DimensionMismatch("destination axes $(axes(dest)) do not match those of the product, $(axes(bc))")
    )
    return copyto!(dest, copy(bc))
end
