# The `npu` dialect of RegionIR: what `@fuse` records of an expression, and what
# the passes in `passes.jl` turn into launches.
#
# The operations compute with whole arrays as values. An array's type says its
# element type and its number of dimensions, and its size is kept next to the IR
# (see `Recording`), so that the same computation on arrays of other sizes is the
# same IR. Memory appears in two places only: `npu.input` reads an array of the
# host, and `npu.store` writes one.
#
#     %1 = npu.input {index = 1} :: Arr{BFloat16, 2}            # W
#     %2 = npu.input {index = 2} :: Arr{BFloat16, 2}            # x
#     %3 = npu.input {index = 3} :: Arr{BFloat16, 1}            # b
#     %4 = npu.input {index = 4} :: Arr{BFloat16, 2}            # h
#     %5 = npu.matmul %1, %2 :: Arr{Float32, 2}
#     #2: %6 = npu.map %5, %3 {bcast = (:elem, :row)} :: Arr{BFloat16, 2} {
#       ^2(%7::Vec{16, Float32}, %8::Vec{16, BFloat16}):
#         %9 = julia.call +, %7, %8 :: Vec{16, Float32}
#         %10 = julia.call relu, %9 :: Vec{16, Float32}
#         %11 = julia.call convert_elements, BFloat16, %10 :: Vec{16, BFloat16}
#         core.yield %11
#     }
#     npu.store %4, %6
#
# is `h .= BFloat16.(relu.(W * x .+ b))`.

"""
    Arr{T,N}

The type of an array value of the `npu` dialect: `N` dimensions of elements of
`T`. The size is not part of the type.
"""
struct Arr{T, N} end

"""
    Chunked{T}

The type of a matrix value of the `npu` dialect that is stored in chunks of
[`Packed`](@ref) codes or [`MX`](@ref) blocks `T`, as a
[`QuantizedMatrix`](@ref) holds them.
"""
struct Chunked{T} end

array_eltype(::Type{Arr{T, N}}) where {T, N} = T
array_eltype(::Type{Chunked{T}}) where {T} = T
array_ndims(::Type{Arr{T, N}}) where {T, N} = N
array_ndims(::Type{<:Chunked}) = 2

# The lanes of the vectors a core applies a fused function to.
const MAP_LANES = 16

# What a core has for an element of an array of `T`, or for a number of type `T`,
# in the body of an `npu.map`.
lanes(::Type{T}) where {T} = Vec{MAP_LANES, T}

const PURE = (; removable = true, speculatable = true, repeatable = true, memory = :none)

# How the operand of an `npu.map` is broadcast: an element of an array of the
# result's size, of a vector along its rows (a bias), of a row with a value per
# column (a reduction), of an array of `1 x 1 x channels`, or a number.
const BROADCASTS = (:elem, :row, :col, :channel, :scalar)

function check_map(ir::RegionIR.IR, op::RegionIR.Op)
    problems = String[]
    n = length(RegionIR.operands(ir, op, :args))
    body = RegionIR.region(ir, op, :body)
    length(RegionIR.arguments(ir, body)) == n ||
        push!(problems, "the body of a map takes one argument per operand")
    bcast = RegionIR.attributes(ir, op).bcast
    (length(bcast) == n && all(in(BROADCASTS), bcast)) ||
        push!(problems, "a map says how each operand is broadcast, as one of $BROADCASTS")
    yields = RegionIR.terminator(ir, body)
    (yields !== nothing && length(RegionIR.operands(ir, yields)) == 1) ||
        push!(problems, "the body of a map yields one value")
    return problems
end

function check_reduction(ir::RegionIR.IR, op::RegionIR.Op)
    f = RegionIR.attributes(ir, op).op
    return (f === max || f === +) ? String[] : ["columns are reduced with `max` or `+`, not `$f`"]
end

function check_pool(ir::RegionIR.IR, op::RegionIR.Op)
    return RegionIR.attributes(ir, op).window >= 1 ? String[] : ["a pooling window has at least one element"]
end

function check_narrow(ir::RegionIR.IR, op::RegionIR.Op)
    shift = RegionIR.operand(ir, op, :shift)
    return (shift isa RegionIR.Literal && shift.value isa Integer && 0 <= shift.value < 32) ? String[] :
        ["the shift of a narrowing is a literal integer from 0 to 31"]
end

function check_stage(ir::RegionIR.IR, op::RegionIR.Op)
    RegionIR.attributes(ir, op).producer in (:matmul, :conv, :columns) ||
        return ["a stage is of a matrix product, a convolution or a pass over columns"]
    producers = count(RegionIR.ops(ir, RegionIR.region(ir, op, :body))) do inner
        RegionIR.kind(ir, inner) in (k"npu.matmul", k"npu.conv")
    end
    expected = RegionIR.attributes(ir, op).producer === :columns ? 0 : 1
    return producers == expected ? String[] : ["a stage of a $(RegionIR.attributes(ir, op).producer) has $expected products or convolutions, not $producers"]
end

function check_launch_body(ir::RegionIR.IR, op::RegionIR.Op)
    for inner in RegionIR.ops(ir, RegionIR.region(ir, op, :body))
        k = RegionIR.kind(ir, inner)
        (k == k"npu.stage" || k == k"npu.store" || RegionIR.isterminator(k)) ||
            return ["a launch holds stages and stores, not a `$k`"]
    end
    return String[]
end

# The body of an `npu.map` is entered once for every vector of elements, with
# the vectors as its arguments, and what it yields is that part of the result.
const MAP_OWNER = RegionIR.RegionOwner(;
    entry_successors = (ir, op) -> (RegionIR.entry(only(RegionIR.regions(ir, op))),),
    produced = (ir, op, t) -> RegionIR.isentry(t) ? (1:length(RegionIR.arguments(ir, RegionIR.entry_region(t)))) : (),
    region_successors = (ir, op, r) -> (applied_target(op),),
)

# A stage and a launch run their body once, and what it yields are the results.
const SCOPE_OWNER = RegionIR.RegionOwner(;
    entry_successors = (ir, op) -> (RegionIR.entry(only(RegionIR.regions(ir, op))),),
    region_successors = (ir, op, r) -> (RegionIR.completion(op),),
)

"""
    register_npu_dialect!()

Register the kinds of the `npu` dialect with RegionIR. The module does so when it
is loaded.

| Kind | Operands | Attributes | Result |
|---|---|---|---|
| `npu.input` | | `index` | array or number `index` of the recording |
| `npu.matmul` | `a`, `b` | | the product, in the type it is accumulated in |
| `npu.conv` | `x`, `w` | `flipped` | the convolution, `Float32` |
| `npu.map` | `args...` | `bcast` | the body applied to the elements of the operands |
| `npu.reduce_cols` | `x` | `op` | `max` or `+` over each column: one row |
| `npu.softmax` | `x` | `dims` | the softmax along `dims` |
| `npu.pool` | `x` | `window` | the largest of each `window x window` elements |
| `npu.convert` | `x` | | the elements converted to the result's element type |
| `npu.narrow` | `x`, `shift` | | `Int32` shifted, rounded and saturated to `Int8` |
| `npu.store` | `dest`, `value` | | none: writes the array `dest` |
| `npu.stage` | | `producer` | what one product or convolution and the functions of it give |
| `npu.launch` | | | none: the stages that run as one launch, and their stores |
"""
function register_npu_dialect!()
    scope = (; removable = true, speculatable = false, repeatable = false, memory = :none)
    RegionIR.register_kind!(:npu, :input; results = 1, attributes = [:index => Int], summary = PURE)
    RegionIR.register_kind!(:npu, :matmul; operands = [:a, :b], results = 1, summary = PURE)
    RegionIR.register_kind!(
        :npu, :conv; operands = [:x, :w], results = 1, attributes = [:flipped => Bool], summary = PURE,
    )
    RegionIR.register_kind!(
        :npu, :map; operands = [Symbol("args...")], results = 1, attributes = [:bcast => Tuple],
        regions = [:body], owner = MAP_OWNER, summary = PURE, check = check_map,
    )
    RegionIR.register_kind!(
        :npu, :reduce_cols; operands = [:x], results = 1, attributes = [:op => Function],
        summary = PURE, check = check_reduction,
    )
    RegionIR.register_kind!(
        :npu, :softmax; operands = [:x], results = 1, attributes = [:dims => Int], summary = PURE,
    )
    RegionIR.register_kind!(
        :npu, :pool; operands = [:x], results = 1, attributes = [:window => Int],
        summary = PURE, check = check_pool,
    )
    RegionIR.register_kind!(:npu, :convert; operands = [:x], results = 1, summary = PURE)
    RegionIR.register_kind!(
        :npu, :narrow; operands = [:x, :shift], results = 1, summary = PURE, check = check_narrow,
    )
    RegionIR.register_kind!(:npu, :store; operands = [:dest, :value])
    RegionIR.register_kind!(
        :npu, :stage; results = -1, attributes = [:producer => Symbol], regions = [:body],
        owner = SCOPE_OWNER, summary = scope, check = check_stage,
    )
    RegionIR.register_kind!(
        :npu, :launch; regions = [:body], owner = SCOPE_OWNER, check = check_launch_body,
    )
    return nothing
end

"""
    NPUTypes()

The rules for the types of the `npu` dialect, which `RegionIR.verify` applies to
an IR that has them as its layer: what the operands of each operation have to be
for the result it claims. Sizes are not types, and are checked where an
expression is recorded.
"""
struct NPUTypes end

# The element type that a product of operands stored as `T` is of, or `nothing`.
function product_eltype(@nospecialize(TA), @nospecialize(TB))
    (TA <: Union{Arr{<:Any, 2}, Chunked} && TB <: Union{Arr{<:Any, 2}, Chunked}) || return nothing
    A, B = array_eltype(TA), array_eltype(TB)
    (hasmethod(operand_family, Tuple{Type{A}}) && hasmethod(operand_family, Tuple{Type{B}})) || return nothing
    operand_family(A) === operand_family(B) || return nothing
    (is_grouped(A) != (TA <: Chunked) || is_grouped(B) != (TB <: Chunked)) && return nothing
    return acctype(operand_family(A))
end

function type_problem(ir::RegionIR.IR, op::RegionIR.Op)
    k = RegionIR.kind(ir, op)
    type(v) = RegionIR.type(ir, v)
    operand(name) = type(RegionIR.operand(ir, op, name))
    result() = type(RegionIR.result(ir, op))
    if k == k"npu.matmul"
        S = product_eltype(operand(:a), operand(:b))
        S === nothing && return "$(operand(:a)) and $(operand(:b)) are not operands of one matrix product"
        result() === Arr{S, 2} || return "this product is an $(Arr{S, 2}), not a $(result())"
    elseif k == k"npu.conv"
        (operand(:x) === Arr{BFloat16, 4} && operand(:w) === Arr{BFloat16, 4} && result() === Arr{Float32, 4}) ||
            return "a convolution is of two $(Arr{BFloat16, 4}) and an $(Arr{Float32, 4})"
    elseif k == k"npu.reduce_cols" || k == k"npu.softmax"
        (operand(:x) === Arr{Float32, 2} && result() === Arr{Float32, 2}) ||
            return "the columns of an $(Arr{Float32, 2}) are reduced, not of a $(operand(:x))"
    elseif k == k"npu.pool"
        (operand(:x) === Arr{Float32, 4} && result() === Arr{Float32, 4}) ||
            return "an $(Arr{Float32, 4}) is pooled, not a $(operand(:x))"
    elseif k == k"npu.convert"
        (operand(:x) <: Arr && result() <: Arr && array_ndims(operand(:x)) == array_ndims(result())) ||
            return "a conversion changes the element type of an array"
    elseif k == k"npu.narrow"
        (operand(:x) === Arr{Int32, 2} && result() === Arr{Int8, 2}) ||
            return "an $(Arr{Int32, 2}) is narrowed to an $(Arr{Int8, 2})"
    elseif k == k"npu.store"
        operand(:dest) === operand(:value) ||
            return "a $(operand(:value)) cannot be stored into a $(operand(:dest))"
    elseif k == k"npu.map"
        body = RegionIR.region(ir, op, :body)
        bcast = RegionIR.attributes(ir, op).bcast
        for (x, how, a) in zip(RegionIR.operands(ir, op, :args), bcast, RegionIR.arguments(ir, body))
            T = how === :scalar ? type(x) : type(x) <: Arr ? array_eltype(type(x)) : nothing
            type(a) === lanes(T) || return "the body of this map takes a $(type(a)) for an operand of $(type(x)) broadcast as $how"
        end
        yielded = only(RegionIR.operands(ir, RegionIR.terminator(ir, body)))
        Y = yielded isa RegionIR.Value ? type(yielded) : Nothing
        (result() <: Arr && Y === lanes(array_eltype(result()))) ||
            return "a map whose body yields a $Y is not a $(result())"
    end
    return nothing
end

function RegionIR.layer_problems(::NPUTypes, ir::RegionIR.IR)
    problems = Pair{RegionIR.Op, String}[]
    RegionIR.walk(ir) do op
        problem = type_problem(ir, op)
        problem === nothing || push!(problems, op => problem)
    end
    return problems
end

# --- building ---------------------------------------------------------------------

# A node of the body of an `npu.map` before it is IR: argument `i` of the body, a
# number or type that is part of the code, or a call of `f`, which gives a `T`.
struct BodyArgument
    index::Int
end
struct BodyLiteral
    value::Any
end
struct BodyCall
    f::Any
    args::Vector{Any}
    type::Type
end

function emit_body!(builder::RegionIR.Builder, node, arguments)
    node isa BodyArgument && return arguments[node.index]
    node isa BodyLiteral && return RegionIR.Literal(node.value)
    args = Any[emit_body!(builder, arg, arguments) for arg in node.args]
    return RegionIR.value!(builder, k"julia.call", RegionIR.Literal(node.f), args...; type = node.type)
end

"""
    build_map!(builder, body, operands, bcast, types, T) -> RegionIR.Value

Insert an `npu.map` of `operands`, broadcast as `bcast`, that is an array of type
`T`: `body` is the tree of calls its body is made of, and `types` what the body
takes for each operand.
"""
function build_map!(builder::RegionIR.Builder, body, operands, bcast, types, ::Type{T}) where {T}
    ir = builder.ir
    op = RegionIR.build!(
        builder, k"npu.map", operands...; types = (T,), attributes = (; bcast = Tuple(bcast)),
        regions = 1, region_args = (Tuple(types),),
    ) do op
        inner = only(RegionIR.region_builders(builder, op))
        RegionIR.yield!(inner, emit_body!(inner, body, RegionIR.arguments(ir, RegionIR.region(ir, op, :body))))
    end
    return RegionIR.result(ir, op)
end
