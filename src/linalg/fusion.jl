# Elementwise functions fused into a matrix product.
#
# `relu.(A * B .+ bias)` is one pass over the product's elements, and the cores
# that compute the product can make it: each applies the function to a tile of the
# product right before sending it. The product then never leaves the array in its
# own element type, which on this device, where moving data costs more than
# computing on it, is the difference that matters.
#
# The function arrives as Julia's `Broadcasted` tree with the lazy product
# ([`MatMul`](@ref)) as one of its leaves. It is turned into a type, so that it can
# be handed to a core program the way every compile-time constant is, and the
# kernel compiler then sees the calls of the user's functions on vectors.

"""
    Product

The leaf of a fused function that stands for an element of the matrix product.
"""
struct Product end

"""
    Argument{I}

The leaf of a fused function that stands for an element of its `I`-th vector
argument, which runs along the rows of the product.
"""
struct Argument{I} end

"""
    Literal{V}

The leaf of a fused function that is the number `V`.
"""
struct Literal{V} end

"""
    Apply{F,A}

The node of a fused function that calls the function of type `F` on the nodes in
the tuple type `A`. An `F` that is a `Type{T}` converts to `T`.
"""
struct Apply{F, A <: Tuple} end

"""
    Fused{Tree,Q}()

An elementwise function of a matrix product and `Q` vector arguments, as a core
applies it to a tile of the product: `Tree` is the expression, built from
[`Apply`](@ref) nodes over the leaves [`Product`](@ref), [`Argument`](@ref) and
[`Literal`](@ref). Pass one to [`matmul_program`](@ref) as `fused`.

The functions in the tree are called with [`Vec`](@ref)s of 16 lanes in place of
scalars, so they have to be written generically: `relu(x) = max(x, zero(x))`
works, a method restricted to `Real` does not. What a `Vec` supports is what the
vector unit does: `+`, `-`, `max`, `min`, `exp` and conversion between `Float32`
and `BFloat16`; there is no multiply or divide of `Float32` lanes. For a product of
`Int8` matrices the lanes are `Int32`, with `+`, `-`, `max`, `min` and `<<`, and
[`shift_round_saturate`](@ref) as the outermost function makes the result `Int8`.
"""
struct Fused{Tree, Q} end

"""
    shift_round_saturate(T, x, shift) -> T

`x / 2^shift` rounded to the nearest integer, halves upwards, and limited to the
range of the integer type `T`: how the result of an integer matrix product
becomes an operand again.

Broadcast as the outermost function of a fused expression over a product of
`Int8` matrices, it is what the vector unit does to an accumulator in one
instruction, and the result is stored as `T = Int8`:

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

nargs(::Fused{Tree, Q}) where {Tree, Q} = Q
nargs(::Type{Fused{Tree, Q}}) where {Tree, Q} = Q

# Convert the lanes of a vector, or a number, to element type `T`.
@inline convert_elements(::Type{T}, v::Vec{N}) where {T, N} = Vec{N, T}(v)
@inline convert_elements(::Type{T}, x::Number) where {T} = T(x)

# Append to `code` the statements computing the node `Tree`, and return the
# variable or literal that holds its value. `product` is the variable holding an
# element of the product and `argument(I)` the expression for one of argument `I`.
node_code!(code, ::Type{Product}, product, argument) = product
function node_code!(code, ::Type{Argument{I}}, product, argument) where {I}
    value = gensym(:argument)
    push!(code, :($value = $(argument(I))))
    return value
end
node_code!(code, ::Type{Literal{V}}, product, argument) where {V} = V
function node_code!(code, ::Type{Apply{F, A}}, product, argument) where {F, A}
    args = Any[node_code!(code, P, product, argument) for P in A.parameters]
    value = gensym(:value)
    if F <: Type
        push!(code, :($value = convert_elements($(F.parameters[1]), $(args...))))
    else
        # Inlined at the call: a function left out of line could not return its
        # value. The operands are variables, so that nothing else is inlined.
        push!(code, :($value = @inline $(Expr(:call, F.instance, args...))))
    end
    return value
end

# The type of the node `Tree` in a core, where an element of the product is a
# vector of 16 lanes of `S` and one of an argument 16 lanes of `T`. A function
# that has no method for these, or no inferable result, cannot be fused.
node_type(::Type{Product}, S, T) = Vec{16, S}
node_type(::Type{Argument{I}}, S, T) where {I} = Vec{16, argument_eltype(T)}
node_type(::Type{Literal{V}}, S, T) where {V} = V isa Type ? Type{V} : typeof(V)
function node_type(::Type{Apply{F, A}}, S, T) where {F, A}
    args = Any[node_type(P, S, T) for P in A.parameters]
    f = F <: Type ? F.parameters[1] : F.instance
    R = if F <: Type
        length(args) == 1 || error("IRON: cannot fuse the conversion $f of $(length(args)) values")
        Base.promote_op(convert_elements, F, args...)
    else
        Base.promote_op(f, args...)
    end
    (isconcretetype(R) && R <: Union{Vec{16}, Number}) || error(
        "IRON: `$f` cannot be fused into a matrix product: a core calls it with \
        vectors, here ($(join(args, ", "))), for which it " *
            (R === Union{} ? "has no method or always throws" : "returns a $R") *
            ". Fused functions are generic Julia functions made of what a `Vec` \
        supports: `+`, `-`, `max`, `min`, `exp` and conversions between Float32 and \
        BFloat16"
    )
    return R
end

# Write the first `R` rows of the result tile `out` from the tile `acc` of the
# product, 16 lanes at a time: `f` of each element and of the arguments in `ev`
# (one per column), converted to `O`. `out` may be `acc` itself.
#
# `out` normally has elements of `O`. A `Float32` result can also go out through a
# tile of `BFloat16`, when a design sends results of both types through one FIFO:
# each element then takes the place of two, and the tile arrives in the host's
# `Float32` buffer bit for bit.
@generated function store_tile!(
        f, acc::Tile{S, Tuple{M, N, 1}}, out::Tile{OC, Tuple{M, N, 1}},
        ev::Tile{T, Tuple{M, QQ, 1}}, ::Val{R}, ::Type{O},
    ) where {S, OC, T, M, N, QQ, R, O}
    Tree = f === Nothing ? Product : f.parameters[1]
    # A design whose result tiles have the product's element type accumulates in
    # them, so the product itself is already where it goes.
    (Tree === Product && O === S === OC) &&
        return Expr(:block, Expr(:meta, :inline), :(return nothing))
    (O === OC || (O === Float32 && OC === BFloat16 && 2 * R <= M)) || error(
        "IRON: a result of $O cannot be sent through a tile of $OC with $M rows, of \
        which $R are used"
    )
    code = Any[]
    for row in 1:16:R
        product = gensym(:product)
        push!(code, :($product = vload(Vec{16, $S}, acc, $row, j, 1)))
        value = node_code!(code, Tree, product, q -> :(vload(Vec{16, $T}, ev, $row, $q, 1)))
        if O === OC
            push!(code, :(vstore!(convert_elements($O, $value), out, $row, j, 1)))
        else
            bits = :(vreinterpret(Vec{32, $OC}, convert_elements($O, $value)))
            push!(code, :(vstore!($bits, out, $(2 * row - 1), j, 1)))
        end
    end
    body = quote
        for j in 1:N
            $(code...)
        end
        return nothing
    end
    return Expr(:block, Expr(:meta, :inline), body.args...)
end

# The tree under the outermost `shift_round_saturate` to `O` of `Tree`, and its
# shift: the vector unit narrows 64 lanes at a time, and everything before that is
# computed 16 lanes at a time like any fused function.
narrowing(::Type{Apply{typeof(shift_round_saturate), Tuple{Literal{O}, Inner, Literal{shift}}}}, ::Type{O}) where {O, Inner, shift} =
    (Inner, shift)
narrowing(Tree, O) = error(
    "IRON: a product of Int8 matrices is stored as Int32, or as $O by a fused \
    expression whose outermost function is `shift_round_saturate.($O, ..., shift)` \
    with a literal shift"
)

# The same for the tiles of a design for `Int8` operands, which are strips of 8
# rows: `acc` holds the `Int32` product, a vector of 16 lanes is two columns of a
# strip, and an argument is the 16 values that go with them (see
# `load_arguments!`). The function is applied in place, and a result of `Int8` is
# then narrowed into `out`.
@generated function store_tile!(
        f, acc::Tile{Int32, Tuple{8, N, MB}}, out::Tile{OC, Tuple{8, N, MB}},
        ev::Tile{Int8, Tuple{64, QQ, MB}}, ::Val{R}, ::Type{O},
    ) where {OC, N, MB, QQ, R, O}
    Tree = f === Nothing ? Product : f.parameters[1]
    O === OC || error("IRON: a result of $O cannot be sent through a tile of $OC")
    shift = nothing
    if O !== Int32
        O === Int8 || error("IRON: a product of Int8 matrices is stored as Int32 or Int8, not $O")
        Tree, shift = narrowing(Tree, O)
    end
    body = Expr(:block, Expr(:meta, :inline))
    if Tree !== Product
        code = Any[:(product = vload(Vec{16, Int32}, acc, 1, j, bi))]
        argument(q) = :(vreinterpret(Vec{16, Int32}, vload(Vec{64, Int8}, ev, 1, $q, bi)))
        value = node_code!(code, Tree, :product, argument)
        push!(code, :(vstore!($value, acc, 1, j, bi)))
        push!(
            body.args, :(
                for bi in 1:MB, j in 1:2:N
                    $(code...)
                end
            )
        )
    end
    if shift !== nothing
        push!(
            body.args, :(
                for bi in 1:MB, j in 1:8:N
                    wide = vload(Vec{64, Int32}, acc, 1, j, bi)
                    vstore!(vsrs(Vec{64, Int8}, wide, $(Int32(shift))), out, 1, j, bi)
                end
            )
        )
    end
    push!(body.args, :(return nothing))
    return body
end

# Take the function's arguments for the coming tile of the product: they are the
# first columns of the next object on A's FIFO, and are copied to `ev` so that the
# object can be released for the tiles of A behind it.
@generated function load_arguments!(
        f, a::FifoHandle{Name, Port, Tile{T, Tuple{M, K, 1}}},
        ev::Tile{T, Tuple{M, QQ, 1}}, ::Val{R},
    ) where {Name, Port, T, M, K, QQ, R}
    Q = f === Nothing ? 0 : nargs(f)
    Q == 0 && return Expr(:block, Expr(:meta, :inline), :(return nothing))
    copies = [
        :(vstore!(vload(Vec{16, $T}, et, $row, $q, 1), ev, $row, $q, 1))
            for q in 1:Q for row in 1:16:R
    ]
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
    Q = f === Nothing ? 0 : nargs(f)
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
broadcasting over it or with `copy`, `NPUArray` or `Array`.
"""
struct MatMul{S, T, TA <: NPUArray{T, 2}, TB <: NPUArray{T, 2}} <: AbstractMatrix{S}
    a::TA
    b::TB
    function MatMul(a::NPUArray{T, 2}, b::NPUArray{T, 2}) where {T}
        size(a, 2) == size(b, 1) || throw(
            DimensionMismatch(
                "A has dimensions $(size(a)) but B has dimensions $(size(b))"
            )
        )
        return new{acctype(T), T, typeof(a), typeof(b)}(a, b)
    end
end

const NPUMatrix{T} = NPUArray{T, 2}

MatMul(a::NPUMatrix, b::NPUMatrix) = error(
    "IRON: the NPU multiplies matrices of one element type, Int8 or BFloat16; got \
    $(eltype(a)) and $(eltype(b)). Convert one, for example by broadcasting \
    `BFloat16` over the expression that produced it"
)

Base.size(p::MatMul) = (size(p.a, 1), size(p.b, 2))

Base.getindex(::MatMul, ::Int...) = error(
    "IRON: a lazy matrix product has no elements until it is computed; `copy` it, \
    or broadcast over it"
)

function Base.show(io::IO, ::MIME"text/plain", p::MatMul{S, T}) where {S, T}
    M, N = size(p)
    return print(
        io, M, "×", N, " MatMul{", S, "}: the product of a ", size(p.a, 1), "×",
        size(p.a, 2), " and a ", size(p.b, 1), "×", size(p.b, 2), " NPUArray{", T,
        "}, computed when it is materialized"
    )
end
Base.show(io::IO, p::MatMul{S}) where {S} = print(io, "MatMul{", S, "}(", size(p.a), ", ", size(p.b), ")")

"""
    copy(p::MatMul) -> NPUArray
    NPUArray(p::MatMul) -> NPUArray
    Array(p::MatMul) -> Array

Compute the product on the NPU.
"""
Base.copy(p::MatMul{S}) where {S} = mul!(_npu_empty(S, size(p)), p.a, p.b)
NPUArray(p::MatMul) = copy(p)
Base.Array(p::MatMul) = Array(copy(p))
Base.collect(p::MatMul) = Array(p)

"""
    A * B -> NPUArray

The product of two [`NPUArray`](@ref) matrices of the same element type, `Int8` or
`BFloat16`, computed on the NPU in `acctype(eltype(A))`: `Int32` or `Float32`.
"""
Base.:*(a::NPUMatrix, b::NPUMatrix) = copy(MatMul(a, b))

"""
    mul!(C::NPUArray, A::NPUArray, B::NPUArray) -> C

Compute the matrix product `A * B` on the NPU and store it in `C`, whose element
type is `acctype(eltype(A))`. The design is compiled the first time a product of
these sizes is computed and reused after that.
"""
function LinearAlgebra.mul!(c::NPUMatrix, a::NPUMatrix, b::NPUMatrix)
    return fused_matmul!(c, nothing, MatMul(a, b), NPUArray[])
end

# --- @fuse ------------------------------------------------------------------------

"""
    lazy_product(a, b)

What [`@fuse`](@ref) turns `a * b` into inside a broadcast expression: the
[`MatMul`](@ref) of two [`NPUArray`](@ref) matrices, and `a * b` for anything else.
"""
lazy_product(a::NPUMatrix, b::NPUMatrix) = MatMul(a, b)
lazy_product(a, b) = keep!(a) * keep!(b)

"""
    eager_product(a, b)

What [`@fuse`](@ref) turns `a * b` into outside a broadcast expression when an
operand is an intermediate result of the expression: `a * b`.
"""
eager_product(a::NPUMatrix, b::NPUMatrix) = a * b
eager_product(a, b) = keep!(a) * keep!(b)

"""
    pooled(x)

The identity, which [`@fuse`](@ref) broadcasts over an expression whose result is
an intermediate one: an array that only matrix products of the same `@fuse`
expression use. Such a result is stored in an array that the next `@fuse`
expression to end up with one of the same kind stores its own in.
"""
pooled(x) = x

# Whether `head` is a dotted operator (`.+`) or a dotted assignment (`.=`, `.+=`).
function isdotted(head::Symbol)
    name = string(head)
    return length(name) > 1 && name[1] == '.' && name != "..." && name != ".."
end

# Rewrite the products that are operands of a broadcast in `ex`. `operand` says
# whether `ex` itself is such an operand.
function fuse_products(ex, operand::Bool)
    ex isa Expr || return ex
    ex.head === :quote && return ex
    recurse(into) = arg -> fuse_products(arg, into)
    if operand && Meta.isexpr(ex, :call, 3) && ex.args[1] === :*
        return Expr(:call, lazy_product, map(recurse(false), ex.args[2:3])...)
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

# Whether what `ex` assigns or reads is in a scope of its own, or cannot be seen.
is_opaque(ex) = is_definition(ex) || (
    ex isa Expr &&
        ex.head in (:do, :generator, :comprehension, :typed_comprehension, :macrocall, :quote)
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

# Whether the value of `ex` is a broadcast expression.
is_broadcast(ex) = (Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)) ||
    (Meta.isexpr(ex, :call) && ex.args[1] isa Symbol && isdotted(ex.args[1]))

# Whether `ex` has a 2-argument `*` in it.
has_product(ex) = ex isa Expr &&
    ((Meta.isexpr(ex, :call, 3) && ex.args[1] === :*) || any(has_product, ex.args))

# The variables of `body` that hold intermediate results: assigned a broadcast
# over a product, and read by nothing but matrix products. Such a variable occurs
# only as the left-hand side of plain assignments whose own value is not used, and
# after the first of them as an operand of a 2-argument `*`, and nowhere that this
# cannot be seen.
function intermediates(body)
    candidates = Set{Symbol}()
    assigned = Set{Symbol}()
    spoiled = Set{Symbol}()
    # `unused` says that the value of `ex` itself goes nowhere.
    function visit(ex, opaque, unused)
        if ex isa Symbol
            push!(spoiled, ex)
        elseif ex isa Expr
            opaque = opaque || is_opaque(ex)
            if !opaque && Meta.isexpr(ex, :(=), 2) && ex.args[1] isa Symbol
                name, value = ex.args
                visit(value, opaque, false)
                if !unused
                    push!(spoiled, name)
                elseif is_broadcast(value) && has_product(value)
                    push!(candidates, name)
                end
                push!(assigned, name)
            elseif !opaque && Meta.isexpr(ex, :call, 3) && ex.args[1] === :*
                for arg in ex.args[2:3]
                    arg isa Symbol && arg in assigned || visit(arg, opaque, false)
                end
            elseif !opaque && ex.head === :block
                for (i, arg) in enumerate(ex.args)
                    visit(arg, opaque, unused || i < length(ex.args))
                end
            elseif !opaque && ex.head in (:for, :while)
                visit(ex.args[1], opaque, false)
                visit(ex.args[2], opaque, true)
            else
                foreach(arg -> visit(arg, opaque, false), ex.args)
            end
        end
        return nothing
    end
    visit(body, false, false)
    return sort!(collect(setdiff(candidates, spoiled)))
end

# Mark the intermediate results `names` in `ex`, whose broadcast products have
# been rewritten: their values come from the pool, and a product that is computed
# on its own goes through `eager_product`.
function pool_intermediates(ex, names)
    (ex isa Expr && !is_opaque(ex)) || return ex
    args = Any[pool_intermediates(arg, names) for arg in ex.args]
    if Meta.isexpr(ex, :(=), 2) && ex.args[1] in names && is_broadcast(ex.args[2])
        return Expr(:(=), ex.args[1], Expr(:., pooled, Expr(:tuple, args[2])))
    elseif Meta.isexpr(ex, :call, 3) && ex.args[1] === :* && any(in(names), ex.args[2:3])
        return Expr(:call, eager_product, args[2:3]...)
    end
    return Expr(ex.head, args...)
end

# What `@fuse` evaluates for `body`, of which the variables `kept` are needed
# afterwards. The intermediate results are variables of the function this is
# evaluated in, whatever variables there are around it, so that nothing else can
# reach their arrays.
function fused_body(body, kept = Symbol[])
    names = setdiff(intermediates(body), kept)
    fused = pool_intermediates(fuse_products(body, false), names)
    return isempty(names) ? fused : Expr(:block, Expr(:local, names...), fused)
end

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
    if is_assignment(ex)
        hidden = setdiff(assigned_variables(ex.args[1]), exported)
        isempty(hidden) || error(
            "@fuse: the assignment to `$(first(hidden))` is nested in the fused \
            expression, which is evaluated in a function of its own, so the variable \
            would not be assigned after it. Make the assignment a statement of a \
            `begin` block that `@fuse` is applied to, or apply `@fuse` to a function \
            definition"
        )
    end
    ex.head in (:for, :while, :let, :try) || foreach(arg -> check_expression(arg, exported), ex.args)
    return nothing
end

# What a variable of a fused block that has no value before the block is passed
# into the block's function as.
struct Unassigned end

# A `begin` block as `@fuse` evaluates it. The variables that its statements
# assign go into the function it is evaluated in as arguments, with the values
# they have, and come out of it next to the block's value.
function fused_block(block)
    statements = filter(arg -> !(arg isa LineNumberNode), block.args)
    exported = unique(
        reduce(
            vcat, [assigned_variables(st.args[1]) for st in statements if is_assignment(st)];
            init = Symbol[],
        )
    )
    check_expression(block, exported)
    isempty(exported) && return :($fusing(() -> $(fused_body(block))))
    value = gensym(:value)
    inner = Expr(
        :->, Expr(:tuple, exported...),
        Expr(:block, :($value = $(fused_body(block, exported))), Expr(:tuple, value, exported...)),
    )
    inputs = [
        Expr(:if, Expr(:macrocall, Symbol("@isdefined"), LineNumberNode(0), v), v, Unassigned())
            for v in exported
    ]
    # An assignment evaluates to its right-hand side, whose first element is the
    # block's value.
    return :($first($(Expr(:(=), Expr(:tuple, :_, exported...), :($fusing($inner, $(inputs...)))))))
end

# An expression that is not a definition as `@fuse` evaluates it.
function fused_expression(ex)
    Meta.isexpr(ex, :block) && return fused_block(ex)
    check_expression(ex, Symbol[])
    return :($fusing(() -> $(fused_body(ex))))
end

"""
    @fuse expr

Fuse the elementwise functions in `expr` into the matrix products they are
applied to, and the products into as few launches as possible. `expr` is a
function definition, an assignment, a `begin` block or any other expression, and
means what it means without the macro. Three things change in how it is computed:

- A product `A * B` of [`NPUArray`](@ref) matrices written as an operand of a
  broadcast is not computed on its own: the broadcast and the product become one
  design, in which the cores apply the function to each tile of the product before
  sending it (see [`Fused`](@ref)).
- The products of the expression (of the body, for a function) are collected and
  run together when it ends, or as soon as the host needs one of their arrays.
  Products that can share a design run as one launch, each as a stage of the cores'
  programs (see [`flush!`](@ref)). Loading another design onto the array takes
  about as long as a small product, so this is what makes a sequence of different
  products, such as the layers of a network, cost little more than their sum.
- An intermediate result is stored in an array that is used again. That is a
  variable which is first assigned in the expression, is assigned a broadcast over
  a product, and is used only as an operand of `*` (`h1` and `h2` below). It is a
  variable of the expression alone, so its array cannot be reached once the
  expression has ended, and the next `@fuse` expression with an intermediate
  result of the same type and size stores its own there instead of allocating
  one, which takes as long as a small product. Any other result is a new array
  every time: what the expression returns or assigns to other variables, and
  whatever it passes to a function or uses in any other way.

      relu(x) = max(x, zero(x))

      @fuse function mlp(x, W1, b1, W2, b2, W3, b3)
          h1 = BFloat16.(relu.(W1 * x .+ b1))
          h2 = BFloat16.(relu.(W2 * h1 .+ b2))
          return softmax(W3 * h2 .+ b3; dims = 1)
      end

      @fuse C .= relu.(A * B .+ bias)

What can be fused is a function of the product's elements, of numbers, and of
`NPUArray` vectors with one element per row of the product (a bias), of the
operands' element type for `BFloat16` and of `Int32` for `Int8` operands, whose
product is `Int32`: there `shift_round_saturate.(Int8, ..., shift)` around the
expression stores it as `Int8`, an operand for the next product. The functions are called with [`Vec`](@ref)s, as
described for [`Fused`](@ref). The element type of the result is the one Julia's
broadcasting gives, so a conversion written in the expression (`BFloat16.(...)`)
or assigning into an array of another element type narrows the product in the
cores as well. Operands of a broadcast that are products of other things than
`NPUArray`s are left as they are.

The expression is evaluated in a function of its own, which is what lets its
products be collected whatever happens in it. For a function definition that is
the body. Elsewhere, in a function as at top level, it shows in which variables
are assigned afterwards:

- `@fuse x = expr` assigns `x` where the macro stands, and so does `@fuse x .= expr`
  store into the array `x`.
- `@fuse begin ... end`, and a `begin` block on the right-hand side of an
  assignment, assign the variables that the statements of the block assign
  (`h = ...`, `a, b = ...`, `n += 1`), which have their values from before the
  block in it.
- An assignment anywhere else in the expression, such as in a branch of an `if`,
  and a `return` are errors when the macro is expanded: the variable would not be
  assigned afterwards, and the `return` would not leave the enclosing function.
"""
macro fuse(ex)
    if is_definition(ex)
        return esc(Expr(ex.head, ex.args[1], :($fusing(() -> $(fused_body(ex.args[2]))))))
    elseif Meta.isexpr(ex, :(=), 2)
        return esc(Expr(:(=), ex.args[1], fused_expression(ex.args[2])))
    elseif is_assignment(ex)
        return esc(fused_block(Expr(:block, ex)))
    end
    return esc(fused_expression(ex))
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
    "IRON: elementwise functions of NPUArrays run on the NPU only fused into a \
    matrix product: write the product inside the broadcast expression, under \
    `@fuse`. To compute on the host, copy the arrays there with `Array`"
)
Base.copy(::Broadcast.Broadcasted{<:NPUArrayStyle}) = unfused_broadcast()
Base.copyto!(::AbstractArray, ::Broadcast.Broadcasted{NPUArrayStyle{0}}) = unfused_broadcast()
function Base.copyto!(dest::AbstractArray, bc::Broadcast.Broadcasted{<:NPUArrayStyle})
    # `dest .= x` is a copy.
    (bc.f === identity && bc.args isa Tuple{AbstractArray}) || unfused_broadcast()
    axes(dest) == axes(bc.args[1]) || throw(
        DimensionMismatch("cannot copy an array with axes $(axes(bc.args[1])) to one with $(axes(dest))")
    )
    return copyto!(dest, bc.args[1])
end

# The leaves and nodes of a broadcast expression as the nodes of a `Fused` tree.
# `product` and `arguments` collect the arrays the leaves stand for.
function fuse_node(bc::Broadcast.Broadcasted, product::Ref, arguments::Vector{NPUArray})
    f = bc.f
    args = Any[fuse_node(arg, product, arguments) for arg in bc.args]
    (f === identity || f === pooled) && length(args) == 1 && return only(args)
    f isa Type && return Apply{Type{f}, Tuple{args...}}
    Base.issingletontype(typeof(f)) || error(
        "IRON: $f captures values, which a core program cannot receive; broadcast a \
        named function, and pass what it needs as arguments"
    )
    return Apply{typeof(f), Tuple{args...}}
end
function fuse_node(p::MatMul, product::Ref, arguments::Vector{NPUArray})
    isassigned(product) && error(
        "IRON: an elementwise function can be fused into one matrix product, and \
        this expression has two; compute one of them outside the expression"
    )
    product[] = p
    return Product
end
function fuse_node(x::NPUArray, product::Ref, arguments::Vector{NPUArray})
    (ndims(x) == 1 || (ndims(x) == 2 && size(x, 2) == 1)) || error(
        "IRON: the arrays broadcast with a matrix product are vectors along its rows \
        (one element per row, such as a bias); got an array of size $(size(x))"
    )
    i = findfirst(y -> y === x, arguments)
    i === nothing && (push!(arguments, x); i = length(arguments))
    return Argument{i}
end
fuse_node(x::Type, product::Ref, arguments::Vector{NPUArray}) = Literal{x}
fuse_node(x::Number, product::Ref, arguments::Vector{NPUArray}) =
    isbits(x) ? Literal{x} : error("IRON: cannot fuse the number $x of type $(typeof(x))")
fuse_node(x::Base.RefValue, product::Ref, arguments::Vector{NPUArray}) =
    fuse_node(x[], product, arguments)
fuse_node(x, product::Ref, arguments::Vector{NPUArray}) = error(
    "IRON: cannot fuse a $(typeof(x)) into a matrix product; its operands are the \
    product, NPUArray vectors along its rows, and numbers"
)

"""
    fuse(bc::Broadcasted) -> (fused, product, arguments)

Split a broadcast expression over a [`MatMul`](@ref) into the [`Fused`](@ref)
function of its elements (or `nothing` if the expression is the product itself),
the product, and the function's vector arguments.
"""
function fuse(bc::Broadcast.Broadcasted)
    product = Ref{MatMul}()
    arguments = NPUArray[]
    tree = fuse_node(bc, product, arguments)
    isassigned(product) || error("IRON: this broadcast expression has no matrix product in it")
    M = size(product[], 1)
    T = eltype(product[].a)
    E = argument_eltype(T)
    for x in arguments
        (length(x) == M && eltype(x) === E) || error(
            "IRON: a vector broadcast with this product of $T matrices needs $M \
            elements of $E, one per row of the product; got $(length(x)) of \
            $(eltype(x))"
        )
    end
    tree === Product && return nothing, product[], arguments
    node_type(tree, eltype(product[]), T) <: Vec || error(
        "IRON: this broadcast expression does not depend on the matrix product in it"
    )
    return Fused{tree, length(arguments)}(), product[], arguments
end

function Base.copy(bc::Broadcast.Broadcasted{MatMulStyle})
    O = Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(O) || error(
        "IRON: the element type of this broadcast expression is not concrete ($O); \
        its functions must be type-stable on the element types involved"
    )
    # The launch writes every element, so the buffer need not be cleared, and can
    # be one that held an intermediate result before.
    dest = bc.f === pooled ? temporary(O, size(bc)) : _npu_empty(O, size(bc))
    return copyto!(dest, bc)
end

function Base.copyto!(dest::NPUArray, bc::Broadcast.Broadcasted{MatMulStyle})
    fused, product, arguments = fuse(bc)
    return fused_matmul!(dest, fused, product, arguments)
end

function Base.copyto!(dest::AbstractArray, bc::Broadcast.Broadcasted{MatMulStyle})
    axes(dest) == axes(bc) || throw(
        DimensionMismatch("destination axes $(axes(dest)) do not match those of the product, $(axes(bc))")
    )
    return copyto!(dest, copy(bc))
end
