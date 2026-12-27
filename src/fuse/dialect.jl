# The `npu` dialect of RegionIR: what `@fuse` records of an expression over a
# matrix product or a convolution, and what the code of the cores is made from
# (see `record.jl`, `epilogue.jl` and `lower.jl`).
#
# The operations compute with whole arrays as values. An array's type says its
# element type and its number of dimensions, and its size is kept next to the IR
# (see `Expression`), so that the same computation on arrays of other sizes is
# the same IR. `npu.input` 1 is the product or the convolution, and the other
# inputs are the vectors and numbers that the expression takes.
#
#     %2 = npu.input {index = 1} :: Arr{Float32, 2}             # W * x
#     %3 = npu.input {index = 2} :: Arr{BFloat16, 1}            # b
#     #2: %4 = npu.map %2, %3 {bcast = (:elem, :row)} :: Arr{BFloat16, 2} {
#       ^2(%5::Vec{16, Float32}, %6::Vec{16, BFloat16}):
#         %7 = julia.call +, %5, %6 :: Vec{16, Float32}
#         %8 = julia.call relu, %7 :: Vec{16, Float32}
#         %9 = julia.call convert_elements, BFloat16, %8 :: Vec{16, BFloat16}
#         core.yield %9
#     }
#     core.return %4
#
# is `BFloat16.(relu.(W * x .+ b))`.

"""
    Arr{T,N}

The type of an array value of the `npu` dialect: `N` dimensions of elements of
`T`. The size is not part of the type.
"""
struct Arr{T, N} end

array_eltype(::Type{Arr{T, N}}) where {T, N} = T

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

# A sum of products has two more operands and one more size, along K, for every
# term that is added.
function check_matmul(ir::RegionIR.IR, op::RegionIR.Op)
    more = length(RegionIR.operands(ir, op, :more))
    shape = RegionIR.attributes(ir, op).size
    return (iseven(more) && length(shape) == 3 + more ÷ 2) ? String[] :
        ["a product has the sizes (M, K, N) and, for every term added to it, two operands and its size along K"]
end

function check_narrow(ir::RegionIR.IR, op::RegionIR.Op)
    shift = RegionIR.operand(ir, op, :shift)
    return (shift isa RegionIR.Literal && shift.value isa Integer && 0 <= shift.value < 32) ? String[] :
        ["the shift of a narrowing is a literal integer from 0 to 31"]
end

# The body of an `npu.map` is entered once for every vector of elements, with
# the vectors as its arguments, and what it yields is that part of the result:
# the map applies its body, and makes its result itself.
const MAP_OWNER = RegionIR.RegionOwner(;
    entry_successors = (ir, op) -> (RegionIR.entry(only(RegionIR.regions(ir, op))), RegionIR.completion(op)),
    produced = (ir, op, t) -> 1:length(RegionIR.signature(ir, t)),
    applied = (ir, op) -> RegionIR.regions(ir, op),
)

# The body of an `npu.stage` takes the operands of the stage as its arguments, so
# that a stage is the same IR wherever it stands, and yields the array it stores.
const STAGE_OWNER = RegionIR.RegionOwner(;
    entry_successors = (ir, op) -> (RegionIR.entry(only(RegionIR.regions(ir, op))),),
    entry_operands = (ir, op, t) -> 1:length(RegionIR.operands(ir, op)),
    region_successors = (ir, op, r) -> (RegionIR.completion(op),),
)

# The body of an `npu.launch` is its stages in order. It yields the arrays that
# are read after the launch.
const LAUNCH_OWNER = RegionIR.RegionOwner(;
    entry_successors = (ir, op) -> (RegionIR.entry(only(RegionIR.regions(ir, op))),),
    region_successors = (ir, op, r) -> (RegionIR.completion(op),),
)

# Whether `op` is a matrix product or a convolution.
is_producer(ir::RegionIR.IR, op::RegionIR.Op) = RegionIR.kind(ir, op) in (k"npu.matmul", k"npu.conv")

function check_stage(ir::RegionIR.IR, op::RegionIR.Op)
    body = RegionIR.region(ir, op, :body)
    problems = String[]
    producers = count(x -> is_producer(ir, x), RegionIR.ops(ir, body))
    producers == 1 || push!(problems, "a stage has one matrix product or convolution, not $producers")
    stores = RegionIR.Op[x for x in RegionIR.ops(ir, body) if RegionIR.kind(ir, x) == k"npu.store"]
    yields = RegionIR.terminator(ir, body)
    (
        length(stores) == 1 && yields !== nothing &&
            collect(RegionIR.operands(ir, yields)) == Any[RegionIR.result(ir, only(stores))]
    ) || push!(problems, "a stage stores one array, which is what it yields")
    return problems
end

function check_launch_body(ir::RegionIR.IR, op::RegionIR.Op)
    body = RegionIR.region(ir, op, :body)
    stages = RegionIR.Op[x for x in RegionIR.ops(ir, body) if !RegionIR.isterminator(RegionIR.kind(ir, x))]
    # Calls of tile kernels are checked as those. What the host packs for
    # them before the launch is none of what the launch stores.
    if !isempty(stages) && all(x -> RegionIR.kind(ir, x) in (k"nputile.stage", k"npu.conv_weights"), stages)
        stored = Set{Any}()
        for x in stages
            if RegionIR.kind(ir, x) == k"npu.conv_weights"
                any(in(stored), RegionIR.operands(ir, x)) &&
                    return ["the weights of a convolution are packed before its launch, from what no stage of it stores"]
            else
                union!(stored, RegionIR.results(ir, x))
            end
        end
        return String[]
    end
    (!isempty(stages) && all(x -> RegionIR.kind(ir, x) == k"npu.stage", stages)) ||
        return ["a launch is made of stages"]
    allequal(RegionIR.attributes(ir, x).producer for x in stages) ||
        return ["the stages of a launch are all matrix products or all convolutions"]
    # The arguments of the functions are gathered before the launch.
    stored = Set{Any}(RegionIR.result(ir, x) for x in stages)
    for stage in stages
        inner = RegionIR.region(ir, stage, :body)
        given = Dict{Any, Any}(zip(RegionIR.arguments(ir, inner), RegionIR.operands(ir, stage)))
        for x in RegionIR.ops(ir, inner)
            RegionIR.kind(ir, x) == k"npu.argument" || continue
            get(given, RegionIR.operand(ir, x, :x), nothing) in stored &&
                return ["a function takes as an argument what an earlier stage of its launch stores"]
        end
    end
    return String[]
end

"""
    register_npu_dialect!()

Register the kinds of the `npu` dialect with RegionIR. The module does so when it
is loaded.

| Kind | Operands | Attributes | Result |
|---|---|---|---|
| `npu.input` | | `index` | array or number `index` of the expression |
| `npu.map` | `args...` | `bcast` | the body applied to the elements of the operands |
| `npu.reduce_cols` | `x` | `op` | `max` or `+` over each column: one row |
| `npu.pool` | `x` | `window` | the largest of each `window x window` elements |
| `npu.narrow` | `x`, `shift` | | `Int32` shifted, rounded and saturated to `Int8` |

and of a run of statements, in which the arrays are the arguments
of the IR (see `launch.jl`):

| Kind | Operands | Attributes | Result |
|---|---|---|---|
| `npu.matmul` | `a`, `b`, `more...` | `size`: `(M, K, N)`, then `K` of each added term, and whether the transpose of `a` is the factor, `turned` | the product, with the products of the pairs in `more` added, of the accumulation type |
| `npu.conv` | `x`, `w` | `size`: those of `x` and `w`, and `flipped` | the convolution, of `Float32` |
| `npu.argument` | `x` | `index` | `x` as input `index` of the function of its stage |
| `npu.conv_weights` | `w`, `arguments...` | `kernel`, `flipped` | the kernels `w` and the arguments of the function of a convolution as the host packs them for the cores of `kernel`, a matrix of `BFloat16` |
| `npu.store` | `value`, `dest` | | the array `dest` once it holds `value` |
| `npu.stage` | `inputs...` | `producer`, `fused` | what its body stores: a product or convolution, a function of it, and the store |
| `npu.launch` | | | the arrays its stages store that are read after it |
"""
function register_npu_dialect!()
    RegionIR.register_kind!(:npu, :input; results = 1, attributes = [:index => Int], summary = PURE)
    RegionIR.register_kind!(
        :npu, :map; operands = [Symbol("args...")], results = 1, attributes = [:bcast => Tuple],
        regions = [:body], owner = MAP_OWNER, summary = PURE, check = check_map,
    )
    RegionIR.register_kind!(
        :npu, :reduce_cols; operands = [:x], results = 1, attributes = [:op => Function],
        summary = PURE, check = check_reduction,
    )
    RegionIR.register_kind!(
        :npu, :pool; operands = [:x], results = 1, attributes = [:window => Int],
        summary = PURE, check = check_pool,
    )
    RegionIR.register_kind!(
        :npu, :narrow; operands = [:x, :shift], results = 1, summary = PURE, check = check_narrow,
    )
    RegionIR.register_kind!(
        :npu, :matmul; operands = [:a, :b, Symbol("more...")], results = 1,
        attributes = [:size => Tuple, :turned => Bool], summary = PURE, check = check_matmul,
    )
    RegionIR.register_kind!(:npu, :conv; operands = [:x, :w], results = 1, attributes = [:size => Tuple], summary = PURE)
    RegionIR.register_kind!(:npu, :argument; operands = [:x], results = 1, attributes = [:index => Int], summary = PURE)
    RegionIR.register_kind!(
        :npu, :conv_weights; operands = [:w, Symbol("arguments...")], results = 1,
        attributes = [:kernel => Any, :flipped => Bool], summary = PURE,
    )
    # It writes, which is the default of a kind.
    RegionIR.register_kind!(:npu, :store; operands = [:value, :dest], results = 1)
    RegionIR.register_kind!(
        :npu, :stage; operands = [Symbol("inputs...")], results = 1,
        attributes = [:producer => Symbol, :fused => Any], regions = [:body], owner = STAGE_OWNER, check = check_stage,
    )
    RegionIR.register_kind!(
        :npu, :launch; results = -1, regions = [:body], owner = LAUNCH_OWNER,
        check = check_launch_body,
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

function type_problem(ir::RegionIR.IR, op::RegionIR.Op)
    k = RegionIR.kind(ir, op)
    type(v) = RegionIR.type(ir, v)
    operand(name) = type(RegionIR.operand(ir, op, name))
    result() = type(RegionIR.result(ir, op))
    if k == k"npu.matmul"
        A, B = operand(:a), operand(:b)
        (A <: Arr{<:Any, 2} && B <: Arr{<:Any, 2}) || return "a matrix product is of two matrices, not of a $A and a $B"
        T = operand_family(array_eltype(A))
        operand_family(array_eltype(B)) === T ||
            return "the matrices of a product are multiplied as one element type; got $(array_eltype(A)) and $(array_eltype(B))"
        result() === Arr{acctype(T), 2} || return "a product of $T matrices is an $(Arr{acctype(T), 2}), not a $(result())"
        for (i, x) in enumerate(RegionIR.operands(ir, op, :more))
            type(x) === (isodd(i) ? A : B) ||
                return "the terms of a sum of products have operands of the same types, $A and $B; got a $(type(x))"
        end
    elseif k == k"npu.conv"
        (operand(:x) === operand(:w) === Arr{BFloat16, 4} && result() === Arr{Float32, 4}) ||
            return "a convolution of two $(Arr{BFloat16, 4}) is an $(Arr{Float32, 4})"
    elseif k == k"npu.argument"
        operand(:x) === result() || return "an argument of a function is the $(operand(:x)) it is given as"
    elseif k == k"npu.conv_weights"
        (operand(:w) === Arr{BFloat16, 4} && result() === Arr{BFloat16, 2}) ||
            return "the kernels of a convolution, an $(Arr{BFloat16, 4}), are packed into an $(Arr{BFloat16, 2})"
    elseif k == k"npu.store"
        (operand(:value) === operand(:dest) === result()) ||
            return "a $(operand(:value)) is not stored into a $(operand(:dest))"
    elseif k == k"npu.reduce_cols"
        (operand(:x) === Arr{Float32, 2} && result() === Arr{Float32, 2}) ||
            return "the columns of an $(Arr{Float32, 2}) are reduced, not of a $(operand(:x))"
    elseif k == k"npu.pool"
        (operand(:x) === Arr{Float32, 4} && result() === Arr{Float32, 4}) ||
            return "an $(Arr{Float32, 4}) is pooled, not a $(operand(:x))"
    elseif k == k"npu.narrow"
        (operand(:x) === Arr{Int32, 2} && result() === Arr{Int8, 2}) ||
            return "an $(Arr{Int32, 2}) is narrowed to an $(Arr{Int8, 2})"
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

# Operations of the dialect are copied from one IR of it to another as they are:
# what a copy takes for the values outside it is for the caller to choose.
RegionIR.check_clone(::NPUTypes, ::NPUTypes, dst, src, ops, map) = nothing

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
