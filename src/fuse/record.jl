# Recording: the lazy objects of an expression (`MatMul`, `Conv`, `Unevaluated`,
# `ColumnReduction`, `Pooled` and Julia's `Broadcasted`) as the operations of the
# `npu` dialect that compute it from its matrix product or convolution.

# The type of the value that reads `x`.
input_type(x::NPUArray{T, N}) where {T, N} = Arr{T, N}
input_type(x::Number) = typeof(x)

# The index of the `npu.input` value `v`.
input_index(ir::RegionIR.IR, v::RegionIR.Value) = RegionIR.attributes(ir, RegionIR.defining_op(ir, v)).index

"""
    Expression

One expression over a matrix product or a convolution as it is recorded: the IR
of the function that the expression is of its product, whose `npu.input` 1 is
the product and whose other inputs are the vectors and run-time numbers the
expression takes, and what the IR does not say: those arrays and numbers
themselves, and the sizes of the array values.
"""
struct Expression
    ir::RegionIR.IR
    builder::RegionIR.Builder
    # The `MatMul` or `Conv` of the expression, and its value.
    lazy::Union{MatMul, Conv}
    product::RegionIR.Value
    # The size of every array value.
    shapes::Dict{RegionIR.Value, Dims}
    # The values of the lazy objects recorded already, each recorded once.
    memo::IdDict{Any, RegionIR.Value}
    # The vectors and run-time numbers the expression takes, in the order it
    # first uses them: argument `q` is input `q + 1`.
    arguments::Vector{Any}
    argument_values::Vector{RegionIR.Value}
    # The maps recorded so far, as what they were built from, and their values:
    # the same function of the same values is one map.
    maps::Vector{Any}
end

function Expression(lazy::Union{MatMul, Conv})
    ir = RegionIR.IR(Any[Nothing])
    RegionIR.setlayer!(ir, NPUTypes())
    builder = RegionIR.Builder(ir)
    product = RegionIR.value!(
        builder, k"npu.input"; type = Arr{eltype(lazy), ndims(lazy)}, attributes = (; index = 1),
    )
    return Expression(
        ir, builder, lazy, product, Dict{RegionIR.Value, Dims}(product => size(lazy)),
        IdDict{Any, RegionIR.Value}(), Any[], RegionIR.Value[], Any[],
    )
end

# The value of argument `x` of the expression: a vector along the rows of a
# product, an array along the channels of a convolution, or a number the cores
# take at run time.
function argument!(e::Expression, @nospecialize(x))
    push!(e.arguments, x)
    v = RegionIR.value!(
        e.builder, k"npu.input"; type = input_type(x), attributes = (; index = length(e.arguments) + 1),
    )
    x isa Number || (e.shapes[v] = size(x))
    push!(e.argument_values, v)
    return v
end

eltype_of(e::Expression, v::RegionIR.Value) = array_eltype(RegionIR.type(e.ir, v))

# How the value `v` of an expression is broadcast with its product.
function broadcast_kind(ir::RegionIR.IR, v::RegionIR.Value)
    op = RegionIR.defining_op(ir, v)
    k = RegionIR.kind(ir, op)
    k == k"npu.reduce_cols" && return :col
    k == k"npu.map" || return :elem
    bcast = RegionIR.attributes(ir, op).bcast
    (:elem in bcast || (:row in bcast && :col in bcast) || :channel in bcast) && return :elem
    return :col in bcast ? :col : :row
end

function record_value!(e::Expression, p::MatMul)
    (e.lazy isa MatMul && same_product(e.lazy, p)) || error(
        "IRON: an elementwise function can be fused into one matrix product, and \
        this expression has two; compute one of them outside the expression"
    )
    return e.product
end

function record_value!(e::Expression, c::Conv)
    (e.lazy isa Conv && e.lazy.x === c.x && e.lazy.w === c.w && e.lazy.flipped == c.flipped) || error(
        "IRON: an elementwise function can be fused into one convolution, and this \
        expression has two; compute one of them outside the expression"
    )
    return e.product
end

record_value!(e::Expression, x::Unevaluated) = get!(() -> record_value!(e, x.broadcast), e.memo, x)

function record_value!(e::Expression, r::ColumnReduction)
    return get!(e.memo, r) do
        x = record_value!(e, r.x)
        V = lanes(eltype_of(e, x))
        V === lanes(Float32) || error(
            "IRON: `$(r.op)` over the columns of a fused expression takes Float32 \
            values, which a product of BFloat16 matrices has; here they are $V"
        )
        v = unique_value!(e, k"npu.reduce_cols", x, (; op = r.op), Arr{Float32, 2})
        e.shapes[v] = (1, e.shapes[x][2])
        v
    end
end

"""
    keeps_order(f) -> Bool

Whether the function `f` of one number never gives a smaller one for a larger one, so that
it can be applied before or after the largest of some numbers are taken: conversions,
and `relu` with IRON's extension for NNlib.
"""
keeps_order(@nospecialize(f)) = (f isa Type && f <: Real) || f === convert_elements

# The pooling of `f.(x)` as `f` of the pooling of `x`, where the two are the same: there
# are fewer of the largest than of all. `nothing` where they are not.
function after_pooling(p::Pooled)
    p.x isa Unevaluated || return nothing
    bc = p.x.broadcast
    (keeps_order(bc.f) && length(bc.args) == 1) || return nothing
    x = only(bc.args)
    x isa Broadcast.Broadcasted && (x = Unevaluated(x))
    (x isa Union{Conv, Unevaluated} && eltype(x) === Float32) || return nothing
    return Unevaluated(Broadcast.broadcasted(bc.f, Pooled(x, p.window)))
end

function record_value!(e::Expression, p::Pooled)
    moved = after_pooling(p)
    moved === nothing || return record_value!(e, moved)
    return get!(e.memo, p) do
        x = record_value!(e, p.x)
        V = lanes(eltype_of(e, x))
        V === lanes(Float32) || error(
            "IRON: `maxpool` in a fused expression takes Float32 values, which a \
            convolution of BFloat16 arrays has; here they are $V. Convert around \
            the pooling: `BFloat16.(maxpool(...))`"
        )
        v = unique_value!(e, k"npu.pool", x, (; window = p.window), Arr{Float32, 4})
        e.shapes[v] = pooled_size(e.shapes[x], p.window)
        v
    end
end

# The value of the operation of kind `k` on `x` with `attributes`: the one that
# is recorded already if there is one.
function unique_value!(e::Expression, k::RegionIR.Kind, x::RegionIR.Value, attributes::NamedTuple, @nospecialize(T))
    ir = e.ir
    for op in RegionIR.ops(ir, RegionIR.ROOT)
        (RegionIR.kind(ir, op) == k && RegionIR.operand(ir, op, :x) == x && RegionIR.attributes(ir, op) === attributes) &&
            return RegionIR.result(ir, op)
    end
    return RegionIR.value!(e.builder, k, x; type = T, attributes)
end

# The operands of a map that is being recorded, how each is broadcast, and what
# its body takes for each.
struct MapOperands
    values::Vector{RegionIR.Value}
    bcast::Vector{Symbol}
    types::Vector{Type}
end
MapOperands() = MapOperands(RegionIR.Value[], Symbol[], Type[])

function body_argument!(operands::MapOperands, v::RegionIR.Value, how::Symbol, @nospecialize(T))
    i = findfirst(==(v), operands.values)
    if i === nothing
        push!(operands.values, v)
        push!(operands.bcast, how)
        push!(operands.types, lanes(T))
        i = length(operands.values)
    end
    return BodyArgument(i)
end

function body_leaf!(e::Expression, operands::MapOperands, x::Union{MatMul, Conv, Unevaluated, ColumnReduction, Pooled})
    v = record_value!(e, x)
    return body_argument!(operands, v, broadcast_kind(e.ir, v), eltype_of(e, v))
end

function body_leaf!(e::Expression, operands::MapOperands, x::NPUArray)
    (ndims(x) == 1 || (ndims(x) == 2 && size(x, 2) == 1) || along_channels(x)) || error(
        "IRON: the arrays broadcast with a matrix product are vectors along its rows \
        (one element per row, such as a bias), and those broadcast with a \
        convolution have an element per channel, as 1 x 1 x channels; got an \
        array of size $(size(x))"
    )
    check_argument(e.lazy, x)
    q = findfirst(y -> y === x, e.arguments)
    v = q === nothing ? argument!(e, x) : e.argument_values[q]
    return body_argument!(operands, v, e.lazy isa Conv ? :channel : :row, argument_eltype(argument_family(e.lazy)))
end

function check_argument(p::MatMul, x::NPUArray)
    M = size(p, 1)
    T = operand_family(eltype(p.a))
    E = argument_eltype(T)
    (length(x) == M && eltype(x) === E) || error(
        "IRON: a vector broadcast with this product of $(latest_string(T)) matrices needs $M \
        elements of $(latest_string(E)), one per row of the product; got $(length(x)) of \
        $(latest_string(eltype(x)))"
    )
    return nothing
end

function check_argument(c::Conv, x::NPUArray)
    channels = size(c, 3)
    (eltype(x) === BFloat16 && (size(x) == (1, 1, channels) || size(x) == (1, 1, channels, 1))) || error(
        "IRON: an array broadcast with this convolution needs a BFloat16 element \
        per output channel, as an array of 1 x 1 x $channels; got one of \
        $(latest_string(eltype(x))) of size $(latest_string(size(x)))"
    )
    return nothing
end

body_leaf!(e::Expression, operands::MapOperands, x::Type) = BodyLiteral(x)

function body_leaf!(e::Expression, operands::MapOperands, x::Number)
    isbits(x) || error("IRON: cannot fuse the number $x of type $(typeof(x))")
    values = runtime_arguments(argument_family(e.lazy), x)
    values === nothing && return BodyLiteral(x)
    v = argument!(e, only(values))
    return body_argument!(operands, v, :scalar, typeof(x))
end

# The cores have no `Float64`, which a number written with a point is: it is
# taken as the `Float32` next to it, as one in a broadcast of a tile kernel is.
body_leaf!(e::Expression, operands::MapOperands, x::Float64) = body_leaf!(e, operands, single(x))

# The `Float32` next to `x`, which has to have one: a number that is too large would
# be infinite.
function single(x::Float64)
    y = Float32(x)
    isfinite(x) && !isfinite(y) && error("IRON: the number $x is too large for a `Float32`, which the cores compute with")
    return y
end

body_leaf!(e::Expression, operands::MapOperands, x::Base.RefValue) = body_leaf!(e, operands, x[])
body_leaf!(e::Expression, operands::MapOperands, x) = error(
    "IRON: cannot fuse a $(typeof(x)) into a matrix product; its operands are the \
    product, NPUArray vectors along its rows, and numbers"
)

function body_leaf!(e::Expression, operands::MapOperands, bc::Broadcast.Broadcasted)
    f = bc.f
    args = Any[
        (arg isa Number && is_compiled(f, i)) ? BodyLiteral(arg) : body_leaf!(e, operands, arg)
            for (i, arg) in enumerate(bc.args)
    ]
    f === identity && length(args) == 1 && return only(args)
    (f isa Type || Base.issingletontype(typeof(f))) || error(
        "IRON: $f captures values, which a core program cannot receive; broadcast a \
        named function, and pass what it needs as arguments"
    )
    # The types are those of the finished tree: see `typed_body`.
    return BodyCall(f, args, Any)
end

# What a core has for the node `node` of a map's body.
body_type(node::BodyArgument, operands::MapOperands) = operands.types[node.index]
body_type(node::BodyLiteral, operands::MapOperands) = node.value isa Type ? Type{node.value} : typeof(node.value)
body_type(node::BodyCall, operands::MapOperands) = node.type

# The type that `f` returns for arguments of `types`.
inferred_type(@nospecialize(f), types::Vector{Any}) = Base.promote_op(f, types...)

# The tree `node` with the types of its calls: a function that has no method for
# the vectors a core calls it with, or no inferable result, cannot be fused.
typed_body(node, operands::MapOperands) = node
function typed_body(node::BodyCall, operands::MapOperands)
    args = Any[typed_body(arg, operands) for arg in node.args]
    types = Any[body_type(arg, operands) for arg in args]
    f = node.f
    T = if f isa Type
        length(args) == 1 || error("IRON: cannot fuse the conversion $(latest_string(f)) of $(length(args)) values")
        inferred_type(convert_elements, Any[Type{f}, types...])
    else
        inferred_type(f, types)
    end
    (isconcretetype(T) && T <: Union{Vec{MAP_LANES}, Number}) || error(
        "IRON: `$(latest_string(f))` cannot be fused into a matrix product: a core calls it with \
        vectors, here ($(join(map(latest_string, types), ", "))), for which it " *
            (T === Union{} ? "has no method or always throws" : "returns a $(latest_string(T))") *
            ". Fused functions are generic Julia functions made of what a `Vec` \
        supports: `+`, `-`, `*`, powers, `abs`, `max`, `min`, `clamp`, comparisons \
        with `ifelse`, conversions, and of Float32 also `/`, `inv`, `sqrt`, `exp`, \
        `tanh` and rounding"
    )
    # A conversion is a call like any other in the body.
    f isa Type && return BodyCall(convert_elements, Any[BodyLiteral(f), args...], T)
    return BodyCall(f, args, T)
end

# The shape of the broadcast of `operands`.
function broadcast_shape(e::Expression, operands::MapOperands)
    shapes = Dims[]
    for (v, how) in zip(operands.values, operands.bcast)
        how === :scalar && continue
        shape = e.shapes[v]
        how === :row && (shape = (prod(shape), 1))
        how === :channel && (shape = (1, 1, shape[3], 1))
        push!(shapes, shape)
    end
    return map(length, Broadcast.broadcast_shape(map(s -> map(Base.OneTo, s), shapes)...))
end

# Whether the tree `node` of a map's body takes elements of a value of the
# expression, and whether it takes a value that a column shares.
function takes(node, operands::MapOperands)
    node isa BodyArgument && return (operands.bcast[node.index] === :elem, operands.bcast[node.index] === :col)
    node isa BodyCall || return (false, false)
    elements, columns = false, false
    for arg in node.args
        e, c = takes(arg, operands)
        elements |= e
        columns |= c
    end
    return elements, columns
end

same_body(a, b) = false
same_body(a::BodyArgument, b::BodyArgument) = a.index == b.index
same_body(a::BodyLiteral, b::BodyLiteral) = a.value === b.value
same_body(a::BodyCall, b::BodyCall) = a.f === b.f && a.type === b.type &&
    length(a.args) == length(b.args) && all(splat(same_body), zip(a.args, b.args))

# `node` with only the operands it uses.
function own_operands(node, operands::MapOperands)
    own = MapOperands()
    renumber(x) = x
    function renumber(x::BodyArgument)
        v = operands.values[x.index]
        i = findfirst(==(v), own.values)
        if i === nothing
            push!(own.values, v)
            push!(own.bcast, operands.bcast[x.index])
            push!(own.types, operands.types[x.index])
            i = length(own.values)
        end
        return BodyArgument(i)
    end
    renumber(x::BodyCall) = BodyCall(x.f, Any[renumber(arg) for arg in x.args], x.type)
    return renumber(node), own
end

# `node` of a map that takes both single elements and values that a column
# shares, with every part of it that takes only one of the two as a map of its
# own: what a column shares is then computed once for it, and what is computed of
# the elements before the first reduction can be told from what comes after.
function separate!(e::Expression, node, operands::MapOperands)
    node isa BodyCall || return node
    elements, columns = takes(node, operands)
    if elements != columns
        body, own = own_operands(node, operands)
        v = map_value!(e, body, own)
        return body_argument!(operands, v, columns ? :col : :elem, eltype(node.type))
    end
    return BodyCall(node.f, Any[separate!(e, arg, operands) for arg in node.args], node.type)
end

# The value of the map with the body `body` of `operands`.
function map_value!(e::Expression, body, operands::MapOperands)
    # The expression itself, where the broadcast does nothing to it.
    (body isa BodyArgument && operands.bcast[body.index] in (:elem, :col)) &&
        return operands.values[body.index]
    T = body_type(body, operands)
    T <: Vec || error(
        "IRON: this broadcast expression does not depend on the " *
            (e.lazy isa Conv ? "convolution" : "matrix product") * " in it"
    )
    if body isa BodyCall && body.f === shift_round_saturate && is_narrowing(e, body)
        # The narrowing of a product of `Int8` matrices is an operation of its own.
        inner, own = own_operands(body.args[2], operands)
        x = map_value!(e, inner, own)
        v = RegionIR.value!(e.builder, k"npu.narrow", x, RegionIR.Literal(body.args[3].value); type = Arr{Int8, 2})
        e.shapes[v] = e.shapes[x]
        return v
    end
    if all(takes(body, operands))
        body = BodyCall(body.f, Any[separate!(e, arg, operands) for arg in body.args], body.type)
        body, operands = own_operands(body, operands)
    end
    for (other, values, v) in e.maps
        (values == operands.values && same_body(other, body)) && return v
    end
    shape = broadcast_shape(e, operands)
    v = build_map!(
        e.builder, body, operands.values, operands.bcast, operands.types,
        Arr{eltype(T), length(shape)},
    )
    e.shapes[v] = shape
    push!(e.maps, (body, operands.values, v))
    return v
end

# Whether the call `body` of `shift_round_saturate` is the narrowing of the
# `Int32` values of a product of `Int8` matrices to `Int8` by a literal shift.
is_narrowing(e::Expression, body::BodyCall) = argument_family(e.lazy) === Int8 && length(body.args) == 3 &&
    body.args[1] isa BodyLiteral && body.args[1].value === Int8 &&
    body.args[3] isa BodyLiteral && body.args[3].value isa Integer && body.type === lanes(Int8)

function record_value!(e::Expression, bc::Broadcast.Broadcasted)
    operands = MapOperands()
    body = typed_body(body_leaf!(e, operands, bc), operands)
    return map_value!(e, body, operands)
end

# The first matrix product or convolution in an expression, or `nothing`.
find_producer(x) = nothing
find_producer(p::Union{MatMul, Conv}) = p
find_producer(x::Unevaluated) = find_producer(x.broadcast)
find_producer(r::ColumnReduction) = find_producer(r.x)
find_producer(p::Pooled) = find_producer(p.x)
find_producer(x::Base.RefValue) = find_producer(x[])
function find_producer(bc::Broadcast.Broadcasted)
    for arg in bc.args
        p = find_producer(arg)
        p === nothing || return p
    end
    return nothing
end

"""
    record_expression(x) -> (expression, value)

Record the lazy expression `x` over a matrix product or a convolution: the maps,
reductions and poolings of its product, checked as they are recorded. `value` is
the value of `x`.
"""
function record_expression(x)
    e = Expression(find_producer(x))
    return e, record_value!(e, x)
end

# The function that the value `v` of `e` is of its product, or `nothing` if `v`
# is the product.
function epilogue(e::Expression, v::RegionIR.Value)
    v == e.product && return nothing
    RegionIR.return!(e.builder, v)
    return intern(e.ir, v, e.product, length(e.arguments), size(e.lazy, 1))
end

# --- one recording per kind of expression -------------------------------------------

# What tells expressions of one type apart that are recorded as different IR,
# in the order an expression is recorded in: the sizes of its arrays and which
# of them are the same array, the numbers that are compiled in, and the lazy
# objects that occur again. `arguments` are the arguments of its function.
struct Trace
    producer::Union{MatMul, Conv}
    tokens::Vector{Any}
    arguments::Vector{Any}
    # The arrays and lazy objects met so far, each of which is recorded once.
    seen::Vector{Any}
end

# The position of `x` among the arrays and lazy objects of the trace, and
# whether this is where it first occurs.
function seen!(t::Trace, @nospecialize(x))
    i = findfirst(y -> y === x, t.seen)
    i === nothing || return i, false
    push!(t.seen, x)
    return length(t.seen), true
end

# Types, and what recording refuses.
trace!(t::Trace, @nospecialize(x)) = push!(t.tokens, x)
trace!(t::Trace, x::Base.RefValue) = trace!(t, x[])
trace!(t::Trace, p::MatMul) = push!(t.tokens, (same_product(p, t.producer), size(p)))
trace!(t::Trace, c::Conv) = push!(t.tokens, (c.x === t.producer.x && c.w === t.producer.w, c.flipped, size(c)))

function trace!(t::Trace, x::Number)
    if isbits(x) && runtime_arguments(argument_family(t.producer), x) !== nothing
        push!(t.arguments, x)
    else
        push!(t.tokens, x)
    end
    return nothing
end

trace!(t::Trace, x::Float64) = trace!(t, single(x)) # as `body_leaf!` takes it

function trace!(t::Trace, x::NPUArray)
    i, first = seen!(t, x)
    first && push!(t.arguments, x)
    return push!(t.tokens, (i, size(x)))
end

function trace!(t::Trace, x::Union{Unevaluated, ColumnReduction, Pooled})
    i, first = seen!(t, x)
    first || return push!(t.tokens, i)
    x isa Pooled && push!(t.tokens, x.window)
    return trace!(t, x isa Unevaluated ? x.broadcast : x.x)
end

function trace!(t::Trace, bc::Broadcast.Broadcasted)
    for (i, arg) in enumerate(bc.args)
        (arg isa Number && is_compiled(bc.f, i)) ? push!(t.tokens, arg) : trace!(t, arg)
    end
    return nothing
end

# The functions of the expressions that were recorded, by the type and the
# tokens of each: an expression is evaluated at every launch, and recorded once.
const RECORDED = session_cache(Any, Union{Nothing, Epilogue}; by_world = true)

"""
    recorded(finish, x, producer) -> (fused, arguments)

The [`Epilogue`](@ref) of the lazy expression `x` over `producer` (`nothing` if
`x` is the producer itself) and the arguments of that function. An expression
is recorded the first time one of its kind is met, where `finish(expression,
value)` checks what was recorded and gives the function. Its kind is its type,
which holds the functions and the element types, and what `Trace` adds;
the numbers the cores take at run time are not part of it. A new method
anywhere has every expression recorded again, as it may change what one calls.
"""
function recorded(finish, x, producer::Union{MatMul, Conv})
    t = Trace(producer, Any[], Any[], Any[])
    trace!(t, x)
    fused = get!(RECORDED, (typeof(x), t.tokens)) do
        e, v = record_expression(x)
        fused = finish(e, v)
        (length(e.arguments) == length(t.arguments) && all(splat(===), zip(e.arguments, t.arguments))) || error(
            "IRON: the arguments of a fused expression were recorded in another order \
            than it is traced in; this is a bug in IRON"
        )
        fused
    end
    return fused, t.arguments
end
