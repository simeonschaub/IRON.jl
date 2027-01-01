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

The leaf of a fused function that is the number or type `V`, compiled into the
design.
"""
struct Literal{V} end

"""
    Scalar{I,X}

The leaf of a fused function that is a number of type `X` given at run time: the
same value in every row of vector argument `I` (see [`runtime_arguments`](@ref)).
"""
struct Scalar{I, X} end

"""
    Apply{F,A}

The node of a fused function that calls the function of type `F` on the nodes in
the tuple type `A`. An `F` that is a `Type{T}` converts to `T`.
"""
struct Apply{F, A <: Tuple} end

"""
    Columnwise{F,M,X}

The node of a fused function that is `F` (`max` or `+`) over a column of the node
`X`, which has `M` rows: the same value for every element of the column. The core
that holds the column computes it, where the product fits one tile, and
otherwise the cores that the columns are sent to in a [`ColumnPass`](@ref).
"""
struct Columnwise{F, M, X} end

"""
    Fused{Tree,Q}()

An elementwise function of a matrix product and `Q` vector arguments, as a core
applies it to a tile of the product: `Tree` is the expression, built from
[`Apply`](@ref) and [`Columnwise`](@ref) nodes over the leaves [`Product`](@ref),
[`Argument`](@ref) and [`Literal`](@ref). Pass one to [`matmul_program`](@ref) as
`fused`.

The numbers of an expression are leaves too: [`Scalar`](@ref)s, which the cores
take at run time like vector arguments, where they are of the types that those
carry (see [`runtime_arguments`](@ref)), and otherwise [`Literal`](@ref)s, whose
values are part of the design.

The functions in the tree are called with [`Vec`](@ref)s of 16 lanes in place of
scalars, so they have to be written generically: `relu(x) = max(x, zero(x))`
works, a method restricted to `Real` does not. What a `Vec` supports is what the
vector unit does, or what is built from that: `+`, `-`, `max`, `min`, conversion
between `Float32` and `BFloat16`, and for `Float32` lanes `*`, `/`, `inv` and
`exp`, which are made of `BFloat16` multiplies. For a product of `Int8` matrices
the lanes are `Int32`, with `+`, `-`, `max`, `min` and `<<`, and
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

nargs(::Fused{Tree, Q}) where {Tree, Q} = Q
nargs(::Type{Fused{Tree, Q}}) where {Tree, Q} = Q

# Convert the lanes of a vector, or a number, to element type `T`.
convert_elements(::Type{T}, v::Vec{N}) where {T, N} = Vec{N, T}(v)
convert_elements(::Type{T}, x::Number) where {T} = T(x)

# Append to `code` the statements computing the node `Tree`, and return the
# variable or literal that holds its value. `product` is the variable holding an
# element of the product and `argument(I)` the expression for one of argument `I`.
# `values` has the nodes that are computed already, by type: a node that occurs
# twice is computed once, and a `Columnwise` node before the elements it is used
# with (see `column_code!`).
node_code!(code, ::Type{Product}, product, argument, values) = product
function node_code!(code, Tree::Type{Argument{I}}, product, argument, values) where {I}
    haskey(values, Tree) && return values[Tree]
    value = gensym(:argument)
    push!(code, :($value = $(argument(I))))
    return values[Tree] = value
end
node_code!(code, ::Type{Literal{V}}, product, argument, values) where {V} = V
function node_code!(code, Tree::Type{Scalar{I, X}}, product, argument, values) where {I, X}
    haskey(values, Tree) && return values[Tree]
    value = gensym(:scalar)
    push!(code, :($value = $(argument(I))))
    return values[Tree] = value
end
function node_code!(code, Tree::Type{Apply{F, A}}, product, argument, values) where {F, A}
    haskey(values, Tree) && return values[Tree]
    args = Any[node_code!(code, P, product, argument, values) for P in A.parameters]
    value = gensym(:value)
    if F <: Type
        push!(code, :($value = convert_elements($(F.parameters[1]), $(args...))))
    else
        # Inlined at the call: a function left out of line could not return its
        # value. The operands are variables, so that nothing else is inlined.
        push!(code, :($value = @inline $(Expr(:call, F.instance, args...))))
    end
    return values[Tree] = value
end
node_code!(code, Tree::Type{<:Columnwise}, product, argument, values) = get(values, Tree) do
    error("IRON: a function of whole columns is fused into products of BFloat16 matrices only")
end

# Whether the node `Tree` has the same value for all elements of a column.
is_columnwise(::Type) = false
is_columnwise(::Type{<:Literal}) = true
is_columnwise(::Type{<:Scalar}) = true
is_columnwise(::Type{<:Columnwise}) = true
is_columnwise(::Type{Apply{F, A}}) where {F, A} = all(is_columnwise, A.parameters)

# The nodes of `Tree` to compute once for a column, each after the ones it
# needs: its `Columnwise` nodes and the functions of nothing but those.
column_nodes(Tree) = column_nodes!(Any[], Tree)
column_nodes!(nodes, ::Type) = nodes
function column_nodes!(nodes, Tree::Type{Apply{F, A}}) where {F, A}
    foreach(P -> column_nodes!(nodes, P), A.parameters)
    (is_columnwise(Tree) && !(Tree in nodes)) && push!(nodes, Tree)
    return nodes
end
function column_nodes!(nodes, Tree::Type{Columnwise{F, M, X}}) where {F, M, X}
    column_nodes!(nodes, X)
    Tree in nodes || push!(nodes, Tree)
    return nodes
end
# The number of rows of the columns that `Tree`, or a `Fused` function, reduces:
# zero if it reduces none.
column_rows(Tree) = maximum(P -> P <: Columnwise ? P.parameters[2] : 0, column_nodes(Tree); init = 0)
column_rows(::Fused{Tree}) where {Tree} = column_rows(Tree)
column_rows(::Nothing) = 0
reduces_columns(fused) = column_rows(fused) > 0

# The reductions among the `column_nodes` of `Tree`, in the order they are
# computed in.
column_reductions(Tree) = filter(P -> P <: Columnwise, column_nodes(Tree))

# Whether the node `Tree` takes elements of the product or of an argument.
has_elements(::Type) = false
has_elements(::Type{Product}) = true
has_elements(::Type{<:Argument}) = true
has_elements(::Type{Apply{F, A}}) where {F, A} = any(has_elements, A.parameters)
has_elements(::Type{Columnwise{F, M, X}}) where {F, M, X} = has_elements(X)

# The largest nodes of `Tree` that are functions of single elements: of the
# product and the arguments, with no reduction of a column in them.
element_nodes(Tree) = element_nodes!(Any[], Tree)
function element_nodes!(nodes, Tree::Type)
    has_elements(Tree) || return nodes
    if isempty(column_reductions(Tree))
        Tree in nodes || push!(nodes, Tree)
    elseif Tree <: Columnwise
        element_nodes!(nodes, Tree.parameters[3])
    else
        foreach(P -> element_nodes!(nodes, P), Tree.parameters[2].parameters)
    end
    return nodes
end

# `Tree` with its node `X` as the product.
substitute_product(Tree::Type, X) = Tree === X ? Product : Tree
function substitute_product(Tree::Type{Apply{F, A}}, X) where {F, A}
    Tree === X && return Product
    return Apply{F, Tuple{Any[substitute_product(P, X) for P in A.parameters]...}}
end
substitute_product(Tree::Type{Columnwise{F, M, Y}}, X) where {F, M, Y} =
    Columnwise{F, M, substitute_product(Y, X)}

"""
    split_columns(fused) -> (elements, columns)

A [`Fused`](@ref) function that reduces columns as two functions, one after the
other: `elements` of the single elements of the product and the arguments (or
`nothing` if it is the product itself), which the cores that compute the product
apply, and `columns` of the result of that, which has the reductions and takes
no arguments. That is how the function of columns too long for one core is
computed: as a pass of its own over the values of `elements` (see
[`ColumnPass`](@ref)). The function has to be written so: everything it does to
the elements one by one is done before the first reduction.
"""
function split_columns(::Fused{Tree, Q}) where {Tree, Q}
    nodes = element_nodes(Tree)
    length(nodes) == 1 || error(
        "IRON: a function of columns of more rows than a core holds is computed \
        from one matrix of elements, as in `softmax(W * h .+ b)`; this one takes \
        $(length(nodes)) different functions of the product and its arguments. \
        Add vectors and apply elementwise functions inside the reductions"
    )
    X = only(nodes)
    columns = substitute_product(Tree, X)
    has_scalars(columns) && error(
        "IRON: a function of columns of more rows than a core holds is computed in a \
        pass of its own, which takes no arguments, and this one has numbers after its \
        first reduction. Write them into a function of their own, as in \
        `half(x) = x * 0.5f0`"
    )
    return X === Product ? nothing : Fused{X, Q}(), Fused{columns, 0}()
end

# Whether the node `Tree` takes a number at run time.
has_scalars(::Type) = false
has_scalars(::Type{<:Scalar}) = true
has_scalars(::Type{Apply{F, A}}) where {F, A} = any(has_scalars, A.parameters)
has_scalars(::Type{Columnwise{F, M, X}}) where {F, M, X} = has_scalars(X)

# The same as `node_code!` for a node of `column_nodes`, whose value all the
# `chunks` of a column share: the vectors of 16 rows, each with the row it starts
# at, the variable holding its part of the product, and its `values`.
function column_code!(code, ::Type{Columnwise{F, M, X}}, chunks, argument) where {F, M, X}
    parts = Any[]
    for chunk in chunks
        count = min(M - chunk.row + 1, 16)
        count > 0 || continue
        value = node_code!(code, X, chunk.product, argument(chunk.row), chunk.values)
        # The rows past the end of the column are padding.
        push!(parts, :(keep_lanes($(F.instance), $value, Val($count))))
    end
    result = gensym(:column)
    push!(code, :($result = reduce_lanes($(F.instance), $(parts...))))
    return result
end
column_code!(code, Tree::Type{<:Apply}, chunks, argument) =
    node_code!(code, Tree, first(chunks).product, argument(first(chunks).row), first(chunks).values)

# The type of the node `Tree` in a core, where an element of the product is a
# vector of 16 lanes of `S` and one of an argument 16 lanes of `T`. A function
# that has no method for these, or no inferable result, cannot be fused.
node_type(::Type{Product}, S, T) = Vec{16, S}
node_type(::Type{Argument{I}}, S, T) where {I} = Vec{16, argument_eltype(T)}
node_type(::Type{Literal{V}}, S, T) where {V} = V isa Type ? Type{V} : typeof(V)
node_type(::Type{Scalar{I, X}}, S, T) where {I, X} = Vec{16, X}
function node_type(::Type{Columnwise{F, M, X}}, S, T) where {F, M, X}
    V = node_type(X, S, T)
    V === Vec{16, Float32} || error(
        "IRON: `$(F.instance)` over the columns of a fused expression takes Float32 \
        values, which a product of BFloat16 matrices has; here they are $V"
    )
    return V
end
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
        supports: `+`, `-`, `max`, `min`, conversions between Float32 and BFloat16, \
        and `*`, `/`, `inv` and `exp` of Float32"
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
        return Expr(:block, :(return nothing))
    (O === OC || (O === Float32 && OC === BFloat16 && 2 * R <= M)) || error(
        "IRON: a result of $O cannot be sent through a tile of $OC with $M rows, of \
        which $R are used"
    )
    chunks = [(row = row, product = gensym(:product), values = Dict{Any, Any}()) for row in 1:16:R]
    argument(row) = q -> :(vload(Vec{16, $T}, ev, $row, $q, 1))
    load(chunk) = :($(chunk.product) = vload(Vec{16, $S}, acc, $(chunk.row), j, 1))
    code = Any[]
    # What is the same down a column is computed first, from all of the column.
    columns = column_nodes(Tree)
    isempty(columns) || append!(code, map(load, chunks))
    for C in columns
        value = column_code!(code, C, chunks, argument)
        foreach(chunk -> chunk.values[C] = value, chunks)
    end
    for chunk in chunks
        row = chunk.row
        isempty(columns) && push!(code, load(chunk))
        value = node_code!(code, Tree, chunk.product, argument(row), chunk.values)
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
    return Expr(:block, body.args...)
end

# --- functions of columns longer than a tile ----------------------------------------
#
# A column that the cores computing the product do not hold whole is reduced in a
# pass of its own (see `ColumnPass`). A core then works on blocks of `MB` rows of
# `Q` columns of `Float32`, which it keeps in the first 32 rows of a buffer
# `work` of 64: 32 consecutive rows of the block to a column of `work`, so
# `MB ÷ 32` of them to a column of the block. The other rows hold what the
# reductions of each column have come to so far, 16 lanes each: reduction `p` of
# column `j` in rows `16p + 17` on of column `j`.

# Copy the block in the FIFO object `tile`, in which the values are pairs of
# `BFloat16`, to `work`.
function load_block!(
        work::Tile{Float32, Tuple{64, N, 1}}, tile::Tile{BFloat16, Tuple{64, N, 1}},
    ) where {N}
    for j in 1:N
        vstore!(vreinterpret(Vec{16, Float32}, vload(Vec{32, BFloat16}, tile, 1, j, 1)), work, 1, j, 1)
        vstore!(vreinterpret(Vec{16, Float32}, vload(Vec{32, BFloat16}, tile, 33, j, 1)), work, 17, j, 1)
    end
    return nothing
end

# The statements that give a column's nodes of `nodes` their values, which
# `values` then has: a reduction from what is kept of it, any other from those.
function column_values!(code, nodes, reductions, values)
    for node in nodes
        if node <: Columnwise
            p = findfirst(==(node), reductions)
            value = gensym(:column)
            kept = :(vload(Vec{16, Float32}, work, $(16 * p + 17), j, 1))
            push!(code, :($value = reduce_lanes($(node.parameters[1].instance), $kept)))
            values[node] = value
        else
            node_code!(code, node, nothing, no_argument, values)
        end
    end
    return values
end
no_argument(q) = error("IRON: a function of columns computed in a pass of its own takes no arguments")

# Start reduction `P` of the `Q` columns of a block.
@generated function start_reduction!(
        f::Fused{Tree}, work::Tile{Float32, Tuple{64, N, 1}}, ::Val{P}, ::Val{Q},
    ) where {Tree, N, P, Q}
    op = column_reductions(Tree)[P].parameters[1].instance
    body = quote
        neutral = lane_neutral($op, zero(Vec{16, Float32}))
        for j in 1:$Q
            vstore!(neutral, work, $(16 * P + 17), j, 1)
        end
        return nothing
    end
    return Expr(:block, body.args...)
end

# Whether `Tree` takes the elements of the product only as the node `X` and in
# reductions.
only_through(::Type, X) = true
only_through(::Type{Product}, X) = false
only_through(::Type{<:Argument}, X) = false
only_through(Tree::Type{Apply{F, A}}, X) where {F, A} =
    Tree === X || all(P -> only_through(P, X), A.parameters)

# Whether the result of `Tree` can be computed from what its last reduction is
# taken over, in place of the product: a core that holds its columns whole then
# keeps those values, as it computes them once.
function keeps_operand(Tree)
    X = last(column_reductions(Tree)).parameters[3]
    return X !== Product && only_through(Tree, X)
end

# Take the first `V` rows of the block in `work`, of `MB` rows and `Q` columns,
# into reduction `P` of its columns. With `Keep`, what is reduced is left in
# place of the product it is computed from.
@generated function reduce_block!(
        f::Fused{Tree}, work::Tile{Float32, Tuple{64, N, 1}}, ::Val{P}, ::Val{MB},
        ::Val{Q}, ::Val{V}, ::Val{Keep},
    ) where {Tree, N, P, MB, Q, V, Keep}
    nodes = column_nodes(Tree)
    reductions = column_reductions(Tree)
    node = reductions[P]
    op, X = node.parameters[1].instance, node.parameters[3]
    wide = MB ÷ 32
    before = Any[]
    values = column_values!(before, nodes[1:(findfirst(==(node), nodes) - 1)], reductions, Dict{Any, Any}())
    # The rows `row` on of column `column` of `work`, of which `count` are taken.
    function take(row, column, count)
        code = Any[:(product = vload(Vec{16, Float32}, work, $row, $column, 1))]
        value = node_code!(code, X, :product, no_argument, copy(values))
        Keep && push!(code, :(vstore!($value, work, $row, $column, 1)))
        push!(code, :(total = $op(total, keep_lanes($op, $value, Val($count)))))
        return code
    end
    rest = V % 32
    last = :((j - 1) * $wide + $(V ÷ 32 + 1))
    body = quote
        for j in 1:$Q
            $(before...)
            total = vload(Vec{16, Float32}, work, $(16 * P + 17), j, 1)
            for i in 1:$(V ÷ 32)
                $(take(1, :((j - 1) * $wide + i), 16)...)
                $(take(17, :((j - 1) * $wide + i), 16)...)
            end
            $((rest > 0 ? take(1, last, min(rest, 16)) : ())...)
            $((rest > 16 ? take(17, last, rest - 16) : ())...)
            vstore!(total, work, $(16 * P + 17), j, 1)
        end
        return nothing
    end
    return Expr(:block, body.args...)
end

# Write `f` of the block in `work` to the FIFO object `out`, as pairs of
# `BFloat16`, with the reductions of its columns complete. With `Kept`, the
# block holds what the last reduction is taken over (see `reduce_block!`).
@generated function store_block!(
        f::Fused{Tree}, work::Tile{Float32, Tuple{64, N, 1}},
        out::Tile{BFloat16, Tuple{64, N, 1}}, ::Val{MB}, ::Val{Q}, ::Val{Kept},
    ) where {Tree, N, MB, Q, Kept}
    wide = MB ÷ 32
    before = Any[]
    values = column_values!(before, column_nodes(Tree), column_reductions(Tree), Dict{Any, Any}())
    Kept && (values[last(column_reductions(Tree)).parameters[3]] = :product)
    function store(row)
        code = Any[:(product = vload(Vec{16, Float32}, work, $row, column, 1))]
        value = node_code!(code, Tree, :product, no_argument, copy(values))
        bits = :(vreinterpret(Vec{32, BFloat16}, convert_elements(Float32, $value)))
        push!(code, :(vstore!($bits, out, $(2 * row - 1), column, 1)))
        return code
    end
    body = quote
        for j in 1:$Q
            $(before...)
            for i in 1:$wide
                column = (j - 1) * $wide + i
                $(store(1)...)
                $(store(17)...)
            end
        end
        return nothing
    end
    return Expr(:block, body.args...)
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
    body = Expr(:block)
    if Tree !== Product
        code = Any[:(product = vload(Vec{16, Int32}, acc, 1, j, bi))]
        argument(q) = :(vreinterpret(Vec{16, Int32}, vload(Vec{64, Int8}, ev, 1, $q, bi)))
        value = node_code!(code, Tree, :product, argument, Dict{Any, Any}())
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
#
# Where A is in lower precision its FIFO carries bytes, and the arguments are the
# first bytes of the object: argument `q` is the `2 M` bytes from byte
# `2 M (q - 1)` on, counted down the columns of the object, and 32 of them are 16
# elements.
@generated function load_arguments!(
        f, a::FifoHandle{Name, Port, Tile{TA, Tuple{P, KA, 1}}},
        ev::Tile{T, Tuple{M, QQ, 1}}, ::Val{R},
    ) where {Name, Port, TA, P, KA, T, M, QQ, R}
    Q = f === Nothing ? 0 : nargs(f)
    Q == 0 && return Expr(:block, :(return nothing))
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
    return Expr(:block, body.args...)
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
    Q == 0 && return Expr(:block, :(return nothing))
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
    return Expr(:block, body.args...)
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
"""
struct MatMul{S, T, TA <: MatrixOperand, TB <: MatrixOperand} <: AbstractMatrix{S}
    a::TA
    b::TB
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
        return new{acctype(T), T, typeof(a), typeof(b)}(a, b)
    end
end

const NPUMatrix{T} = NPUArray{T, 2}

Base.size(p::MatMul) = (size(p.a, 1), size(p.b, 2))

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
        eltype(p.b), " matrix, computed when it is materialized"
    )
end
Base.show(io::IO, p::MatMul{S}) where {S} = print(io, "MatMul{", S, "}(", size(p.a), ", ", size(p.b), ")")

"""
    copy(p::MatMul) -> NPUArray

Compute the product on the NPU.
"""
Base.copy(p::MatMul{S}) where {S} = mul!(_npu_empty(S, size(p)), p.a, p.b)

"""
    NPUArray(p::MatMul) -> NPUArray

The same as [`copy`](@ref Base.copy(::MatMul{S}) where {S}) of `p`.
"""
NPUArray(p::MatMul) = copy(p)

"""
    Array(p::MatMul) -> Array

Compute the product on the NPU, as [`copy`](@ref Base.copy(::MatMul{S}) where {S})
does, and read it.
"""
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
these sizes is computed and reused after that.

The product is submitted to the task's stream, and `mul!` returns before it has
finished. Reading `C` on the host waits for it. To time a product, use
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
        Expr(:block, :($value = $(fused_body(block))), Expr(:tuple, value, exported...)),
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
means what it means without the macro. Two things change in how it is computed:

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

Memory is allocated as the expression says, too: a result assigned with `=` or
returned is a new [`NPUArray`](@ref) every time, and `.=` and [`mul!`](@ref) store
into an array that exists. Allocating takes about as long as launching for the
megabyte it moves, so a function that is called again and again is better given
its arrays, made once with `similar`. The array that a product or a convolution
stores into may not be one of its operands or of the `NPUArray`s fused into it,
nor an array of the same buffer as one, such as a `reshape`. That is an error, as
a launch reads its operands while it stores.

      using NNlib: relu, softmax

      h1 = similar(MatMul(W1, x), BFloat16)     # the size of W1 * x
      @fuse h1 .= BFloat16.(relu.(W1 * x .+ b1))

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
expression stores it as `Int8`, an operand for the next product. A number of the
type such vectors carry is passed when the product is computed, so a new value
runs the same design; any other number, a `Float32` included,
and the shift, is part of the design, and a new value compiles another (see
[`runtime_arguments`](@ref)). The functions
are called with [`Vec`](@ref)s, as described for [`Fused`](@ref). The element
type of the result is the one Julia's broadcasting gives, so a conversion written
in the expression (`BFloat16.(...)`) or assigning into an array of another
element type narrows the product in the cores as well. Operands of a broadcast
that are products of other things than `NPUArray`s are left as they are.

A function that is called with a product or a broadcast expression over one,
`f(A * B .+ bias)`, gets the expression before it is computed if it has a method
for that ([`fuses`](@ref)), and its value like any function otherwise. Three do:
NNlib's `softmax` with IRON's extension for NNlib loaded (`using NNlib`, see
[`column_softmax`](@ref)), and `sum` and `maximum` with `dims = 1`, whose result
is broadcast with the expression again. They are functions of whole columns of a
product of `BFloat16` matrices:

      @fuse p .= softmax(W * h .+ b; dims = 1)
      @fuse q = exp.(W * h) ./ sum(exp.(W * h); dims = 1)

The core that holds a column computes them, which takes a product of at most 64
rows. A taller one goes through the array a second time in the same launch,
whole columns to a core where a tile holds them and in blocks otherwise (see
[`ColumnPass`](@ref)); the result is then `Float32`, and what the function does
to single elements comes before its reductions, as in `softmax(W * h .+ b)`.

The launches are submitted to the task's stream, and the expression returns
before they have finished. Reading a result on the host waits for the launch that
stores it. To time them, use [`IRON.@sync`](@ref), as in
`@elapsed IRON.@sync @fuse C .= relu.(A * B)`.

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
product. Broadcast with elements of the same product it becomes a
[`Columnwise`](@ref) node of the fused function, which is the only way it is
computed.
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

The sums of the columns of `x`, a matrix product or a broadcast expression over one
that is not computed yet, to broadcast with `x` in a fused expression:
`x ./ sum(x; dims = 1)` is then computed by the cores, for a product of `BFloat16`
matrices (see [`@fuse`](@ref)). With other `dims`, `:`
included, `x` is computed and read, and reduced on the host: the result is a
number for `dims = :` and an `NPUArray` otherwise.
"""
Base.sum(x::LazyMatrix; dims = :) = dims == 1 ? ColumnReduction(+, x) : host_reduction(sum, x, dims)

"""
    maximum(x; dims = 1) -> ColumnReduction

The largest elements of the columns of `x`, for the same `x` and `dims` as
[`sum`](@ref Base.sum(::Union{IRON.ColumnReduction, MatMul, IRON.Unevaluated{<:Any, 2}})).
"""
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
evaluated(x) = x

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

# The leaves and nodes of a broadcast expression as the nodes of a `Fused` tree.
# `product` and `arguments` collect the arrays the leaves stand for.
function fuse_node(bc::Broadcast.Broadcasted, product::Ref, arguments::Vector{Any})
    f = bc.f
    args = Any[
        (arg isa Number && is_compiled(f, i)) ? Literal{arg} : fuse_node(arg, product, arguments)
            for (i, arg) in enumerate(bc.args)
    ]
    f === identity && length(args) == 1 && return only(args)
    f isa Type && return Apply{Type{f}, Tuple{args...}}
    Base.issingletontype(typeof(f)) || error(
        "IRON: $f captures values, which a core program cannot receive; broadcast a \
        named function, and pass what it needs as arguments"
    )
    return Apply{typeof(f), Tuple{args...}}
end
function fuse_node(p::MatMul, product::Ref, arguments::Vector{Any})
    (isassigned(product) && !(product[].a === p.a && product[].b === p.b)) && error(
        "IRON: an elementwise function can be fused into one matrix product, and \
        this expression has two; compute one of them outside the expression"
    )
    product[] = p
    return Product
end
fuse_node(x::Unevaluated, product::Ref, arguments::Vector{Any}) =
    fuse_node(x.broadcast, product, arguments)
function fuse_node(r::ColumnReduction, product::Ref, arguments::Vector{Any})
    node = fuse_node(r.x, product, arguments)
    return Columnwise{typeof(r.op), size(r.x, 1), node}
end
function fuse_node(x::NPUArray, product::Ref, arguments::Vector{Any})
    (ndims(x) == 1 || (ndims(x) == 2 && size(x, 2) == 1) || along_channels(x)) || error(
        "IRON: the arrays broadcast with a matrix product are vectors along its rows \
        (one element per row, such as a bias), and those broadcast with a \
        convolution have an element per channel, as 1 x 1 x channels; got an \
        array of size $(size(x))"
    )
    i = findfirst(y -> y === x, arguments)
    i === nothing && (push!(arguments, x); i = length(arguments))
    return Argument{i}
end
# Whether `x` runs along the third dimension, the channels of a convolution.
along_channels(x::AbstractArray) =
    ndims(x) in (3, 4) && size(x, 1) == 1 && size(x, 2) == 1 && size(x, 4) == 1
fuse_node(x::Type, product::Ref, arguments::Vector{Any}) = Literal{x}
function fuse_node(x::Number, product::Ref, arguments::Vector{Any})
    isbits(x) || error("IRON: cannot fuse the number $x of type $(typeof(x))")
    values = runtime_arguments(argument_family(product[]), x)
    values === nothing && return Literal{x}
    i = length(arguments) + 1
    append!(arguments, values)
    return Scalar{i, typeof(x)}
end

"""
    runtime_arguments(T, x) -> Union{Vector, Nothing}

The values of the vector arguments that carry the number `x` of a function fused
into a product of matrices of `T`, each the same in every row, or `nothing` if
`x` is compiled into the design. A number of the element type of the arguments
(see [`argument_eltype`](@ref)) is one argument. Other numbers are compiled in,
and so is the shift of [`shift_round_saturate`](@ref): a new value of one of
those compiles a new design. A `Float32` is compiled in, as the cores would have
to take it as three `BFloat16` arguments and rebuild it, at the cost of code and
stack in every core; a softmax of a product scaled by one no longer fits a core
that way.
"""
runtime_arguments(::Type, x::Number) = nothing
runtime_arguments(::Type{BFloat16}, x::BFloat16) = Any[x]
runtime_arguments(::Type{Int8}, x::Int32) = Any[x]

# The `T` of `runtime_arguments` for the product a function is fused into.
argument_family(p::MatMul) = operand_family(eltype(p.a))

# Whether argument `i` of `f` in a fused expression is compiled into the design
# when it is a number.
is_compiled(f, i) = false
is_compiled(::typeof(shift_round_saturate), i) = i == 3
fuse_node(x::Base.RefValue, product::Ref, arguments::Vector{Any}) =
    fuse_node(x[], product, arguments)
fuse_node(x, product::Ref, arguments::Vector{Any}) = error(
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
    found = find_product(bc)
    found === nothing && error("IRON: this broadcast expression has no matrix product in it")
    product[] = found
    arguments = Any[]
    tree = fuse_node(bc, product, arguments)
    M = size(product[], 1)
    T = operand_family(eltype(product[].a))
    E = argument_eltype(T)
    for x in arguments
        x isa NPUArray || continue
        (length(x) == M && eltype(x) === E) || error(
            "IRON: a vector broadcast with this product of $T matrices needs $M \
            elements of $E, one per row of the product; got $(length(x)) of \
            $(eltype(x))"
        )
    end
    tree === Product && return nothing, product[], arguments
    axes(bc) == axes(product[]) || error(
        "IRON: this expression has the size $(size(bc)), and the cores compute \
        functions of a matrix product that have the size of the product, \
        $(size(product[])). The sums or maxima of its columns are computed there \
        as part of such a function, as in `x ./ sum(x; dims = 1)`"
    )
    node_type(tree, eltype(product[]), T) <: Vec || error(
        "IRON: this broadcast expression does not depend on the matrix product in it"
    )
    return Fused{tree, length(arguments)}(), product[], arguments
end

# The first matrix product in a broadcast expression, or `nothing`.
find_product(x) = nothing
find_product(p::MatMul) = p
find_product(x::Unevaluated) = find_product(x.broadcast)
find_product(r::ColumnReduction) = find_product(r.x)
find_product(x::Base.RefValue) = find_product(x[])
function find_product(bc::Broadcast.Broadcasted)
    for arg in bc.args
        p = find_product(arg)
        p === nothing || return p
    end
    return nothing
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
