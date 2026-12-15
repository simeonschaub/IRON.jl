# The products and convolutions that a `@fuse` expression queues, as IR of the
# `npu` dialect: a run of them is recorded once for its kind, with the arrays as
# the arguments of the IR, and passes make stages and launches of it.
#
#     (%1, %2::Arr{BFloat16, 2}, %3::Arr{BFloat16, 2}, %4::Arr{BFloat16, 1}, %5::Arr{BFloat16, 2})
#     #2: %6 = npu.launch {layout = ...} {
#       #3: %7 = npu.stage %2, %3, %4, %5 {producer = :matmul, fused = 0x53a1...} {
#         ^3(%8, %9, %10, %11):
#           %12 = npu.matmul %8, %9 {size = (512, 784, 1024)} :: Arr{Float32, 2}
#           %13 = npu.argument %10 {index = 2} :: Arr{BFloat16, 1}
#           #4: %14 = npu.map %12, %13 {bcast = (:elem, :row)} :: Arr{BFloat16, 2} { ... }
#           %15 = npu.store %14, %11 :: Arr{BFloat16, 2}
#           core.yield %15
#       }
#       core.yield
#     }
#
# is `h .= BFloat16.(relu.(W * x .+ b))` after `fuse!` and `partition!`.

# The matrices of the product `op`, or the images and kernels of the convolution.
producer_operands(op::MatMulOp) = (op.a, op.b)
producer_operands(op::ConvOp) = (op.x, op.w)

# The value of the product or convolution of `op` of the values `a` and `b`.
producer_value!(b::RegionIR.Builder, op::MatMulOp, x, y) = RegionIR.value!(
    b, k"npu.matmul", x, y; type = Arr{acctype(operand_type(op)), 2}, attributes = (; size = size(op)),
)
producer_value!(b::RegionIR.Builder, op::ConvOp, x, w) = RegionIR.value!(
    b, k"npu.conv", x, w; type = Arr{Float32, 4}, attributes = (; size = (size(op.x), size(op.w))),
)

"""
    record_run(ops) -> (ir, arrays, numbers)

The IR of the run of products and convolutions `ops`, as they are queued: for
each its `npu.matmul` or `npu.conv`, the operations of its function, and the
`npu.store` into its destination. The arguments of the IR after the first are
the distinct `arrays` of the run in the order they are first used, then the
`numbers` that the cores take at run time. An operation that reads an array
after one of the run stored into it takes the value of that `npu.store`.
"""
function record_run(ops::AbstractVector)
    arrays, types, numbers = Any[], Any[], Any[]
    function array!(x, identity = x)
        length(arrays) < (i = position!(arrays, identity)) && push!(types, Arr{eltype(x), ndims(x)})
        return i
    end
    slots = map(ops) do op
        (
            operands = Int[array!(x, storage(x)) for x in producer_operands(op)],
            # A number is counted from the end of the arrays.
            arguments = Int[a isa NPUArray ? array!(a) : -length(push!(numbers, a)) for a in op.arguments],
            destination = array!(destination(op)),
        )
    end
    ir = RegionIR.IR(Any[Nothing, types..., map(typeof, numbers)...])
    RegionIR.setlayer!(ir, NPUTypes())
    b = RegionIR.Builder(ir)
    given = collect(Any, RegionIR.arguments(ir, RegionIR.ROOT))[2:end]
    # What each array is at this point of the run.
    current = given[1:length(arrays)]
    for (op, s) in zip(ops, slots)
        product = producer_value!(b, op, current[s.operands]...)
        inputs = Any[q > 0 ? current[q] : given[length(arrays) - q] for q in s.arguments]
        value = op.fused === nothing ? product : copy_function!(b, op.fused, product, inputs)
        current[s.destination] = RegionIR.value!(
            b, k"npu.store", value, current[s.destination]; type = RegionIR.type(ir, value),
        )
    end
    RegionIR.return!(b, RegionIR.Literal(nothing))
    return ir, arrays, numbers
end

# Copy the operation `op` of `src`, which is not an `npu.map`, to where `b`
# builds, with `operand` giving what stands for each of its operands.
function copy_op!(b::RegionIR.Builder, src::RegionIR.IR, op::RegionIR.Op, operand)
    return RegionIR.value!(
        b, RegionIR.kind(src, op), map(operand, RegionIR.operands(src, op))...;
        type = RegionIR.type(src, RegionIR.result(src, op)), attributes = RegionIR.attributes(src, op),
    )
end

# The same for an `npu.map`, body included.
function copy_map!(b::RegionIR.Builder, src::RegionIR.IR, op::RegionIR.Op, operand)
    dst = b.ir
    body = RegionIR.region(src, op, :body)
    parameters = RegionIR.arguments(src, body)
    copy = RegionIR.build!(
        b, k"npu.map", map(operand, RegionIR.operands(src, op, :args))...;
        types = (RegionIR.type(src, RegionIR.result(src, op)),), attributes = RegionIR.attributes(src, op),
        regions = 1, region_args = (Tuple(RegionIR.type(src, a) for a in parameters),),
    ) do copy
        inner = only(RegionIR.region_builders(b, copy))
        values = Dict{Any, Any}(zip(parameters, RegionIR.arguments(dst, RegionIR.region(dst, copy, :body))))
        inside(x) = x isa RegionIR.Value ? values[x] : x
        for call in RegionIR.ops(src, body)
            if RegionIR.isterminator(RegionIR.kind(src, call))
                RegionIR.yield!(inner, map(inside, RegionIR.operands(src, call))...)
            else
                values[RegionIR.result(src, call)] = copy_op!(inner, src, call, inside)
            end
        end
    end
    return RegionIR.result(dst, copy)
end

# Copy the operations `ops` of `src`, in order, to where `b` builds. `values`
# has what stands for the values they take from outside, and gets what stands
# for their results; `leaf(op)` gives what stands for the result of an operation
# that is not copied, or `nothing`.
function copy_ops!(leaf, b::RegionIR.Builder, src::RegionIR.IR, ops, values::Dict{Any, Any})
    operand(x) = x isa RegionIR.Value ? values[x] : x
    for op in ops
        given = leaf(op)
        values[RegionIR.result(src, op)] = given !== nothing ? given :
            RegionIR.kind(src, op) == k"npu.map" ? copy_map!(b, src, op, operand) : copy_op!(b, src, op, operand)
    end
    return values
end

# The value of the function `f` of `product` and of `inputs`, its arguments,
# from the operations of `f` copied to where `b` builds: every `npu.input` of
# an argument becomes the `npu.argument` of that index.
function copy_function!(b::RegionIR.Builder, f::Epilogue, product, inputs)
    src = f.ir
    values = Dict{Any, Any}(f.product => product)
    copied = [op for op in RegionIR.ops(src, RegionIR.ROOT) if !RegionIR.isterminator(RegionIR.kind(src, op)) && RegionIR.result(src, op) != f.product]
    copy_ops!(b, src, copied, values) do op
        RegionIR.kind(src, op) == k"npu.input" || return nothing
        v = RegionIR.result(src, op)
        index = input_index(src, v)
        RegionIR.value!(b, k"npu.argument", inputs[index - 1]; type = RegionIR.type(src, v), attributes = (; index))
    end
    return values[f.result]
end

# --- stages -----------------------------------------------------------------------

# The operations of the stage of the product or convolution `producer` in the
# root of `ir`: those from it to the store of what is computed of it.
function stage_ops(ir::RegionIR.IR, producer::RegionIR.Op)
    group = RegionIR.Op[producer]
    inside = Set{Any}(RegionIR.results(ir, producer))
    started = false
    for op in RegionIR.ops(ir, RegionIR.ROOT)
        started || (started = op == producer; continue)
        k = RegionIR.kind(ir, op)
        push!(group, op)
        if k == k"npu.store"
            RegionIR.operand(ir, op, :value) in inside && return group
            break
        elseif k != k"npu.argument"
            string(k) in ("npu.map", "npu.reduce_cols", "npu.pool", "npu.narrow") || error(
                "IRON: a `$k` cannot follow a matrix product or a convolution in a stage"
            )
            # What a function is of comes into its stage as an argument.
            all(x -> !(x isa RegionIR.Value) || x in inside, RegionIR.operands(ir, op)) || error(
                "IRON: a function fused into a matrix product or a convolution is of \
                that one and of its arguments; this `$k` takes another value"
            )
        end
        union!(inside, RegionIR.results(ir, op))
    end
    error("IRON: what is computed of a matrix product or a convolution is stored into an array")
end

# The function of the stage made of the operations `group` of `ir`, a producer
# first and a store last, as an `Epilogue`: `nothing` if the product itself is
# stored. It is the operations between the two with an `npu.input` for the
# product and for every `npu.argument`.
function stage_function(ir::RegionIR.IR, group::Vector{RegionIR.Op})
    product = RegionIR.result(ir, first(group))
    stored = RegionIR.operand(ir, last(group), :value)
    stored == product && return nothing
    f = RegionIR.IR(Any[Nothing])
    RegionIR.setlayer!(f, NPUTypes())
    b = RegionIR.Builder(f)
    input!(x, index) = RegionIR.value!(b, k"npu.input"; type = RegionIR.type(ir, x), attributes = (; index))
    values = Dict{Any, Any}(product => input!(product, 1))
    arguments = 0
    copy_ops!(b, ir, group[2:(end - 1)], values) do op
        RegionIR.kind(ir, op) == k"npu.argument" || return nothing
        arguments += 1
        input!(RegionIR.result(ir, op), RegionIR.attributes(ir, op).index)
    end
    RegionIR.return!(b, values[stored])
    # The rows of the columns that a function of a product may reduce.
    rows = RegionIR.kind(ir, first(group)) == k"npu.matmul" ? first(RegionIR.attributes(ir, first(group)).size) : 0
    return intern(f, values[stored], values[product], arguments, rows)
end

"""
    fuse!(ir) -> Int

Make an `npu.stage` of every matrix product or convolution in the root of `ir`
with the operations of its function and the store of the result, and return how
many there are. A stage takes what its operations read as operands, which are
the arguments of its body, and its result is the array it stores. Its `fused`
attribute is the key of the [`Epilogue`](@ref) of its function (see
[`stage_epilogue`](@ref)).
"""
function fuse!(ir::RegionIR.IR)
    producers = [op for op in RegionIR.ops(ir, RegionIR.ROOT) if is_producer(ir, op)]
    for producer in producers
        group = stage_ops(ir, producer)
        members = Set(group)
        inputs = unique!(
            Any[
                x for op in group for x in RegionIR.operands(ir, op)
                    if x isa RegionIR.Value && RegionIR.defining_op(ir, x) ∉ members
            ]
        )
        stored = RegionIR.result(ir, last(group))
        stage = RegionIR.add!(
            RegionIR.Builder(ir, RegionIR.before(producer)), k"npu.stage", inputs...;
            types = (RegionIR.type(ir, stored),),
            attributes = (;
                producer = RegionIR.kind(ir, producer) == k"npu.conv" ? :conv : :matmul,
                fused = fused_key(stage_function(ir, group)),
            ),
            regions = 1, region_args = (Tuple(RegionIR.type(ir, x) for x in inputs),),
        )
        body = RegionIR.region(ir, stage, :body)
        RegionIR.batch!(ir) do
            RegionIR.replace_uses!(ir, stored => RegionIR.result(ir, stage))
            foreach(op -> RegionIR.move!(ir, op, RegionIR.at_end(body)), group)
            for (x, a) in zip(inputs, RegionIR.arguments(ir, body)), use in collect(RegionIR.uses(ir, x))
                use.op in members && RegionIR.setoperand!(ir, use, a)
            end
            RegionIR.insert!(ir, RegionIR.at_end(body), k"core.yield", stored)
        end
    end
    return length(producers)
end

"""
    stage_epilogue(ir, stage) -> Union{Nothing, Epilogue}

The function of the `npu.stage` `stage` of `ir`, or `nothing` if it stores its
product or convolution as it is.
"""
function stage_epilogue(ir::RegionIR.IR, stage::RegionIR.Op)
    key = RegionIR.attributes(ir, stage).fused
    return key === nothing ? nothing : @lock EPILOGUES_LOCK EPILOGUES[key]
end

# The stages of `region` of `ir`, in order.
stages(ir::RegionIR.IR, region::RegionIR.Region = RegionIR.ROOT) =
    RegionIR.Op[op for op in RegionIR.ops(ir, region) if RegionIR.kind(ir, op) == k"npu.stage"]

"""
    array_position(ir, v) -> Int

Which array of the run the value `v` of `ir` is: the position among the arrays
of the argument that `v` is, or that the store that `v` comes from writes.
"""
function array_position(ir::RegionIR.IR, v::RegionIR.Value)
    op = RegionIR.defining_op(ir, v)
    if op === nothing
        region = RegionIR.def_region(ir, v)
        i = something(findfirst(==(v), collect(RegionIR.arguments(ir, region))))
        region == RegionIR.ROOT && return i - 1
        # An argument of the body of a stage is the operand of the stage.
        return array_position(ir, RegionIR.operands(ir, RegionIR.owner(ir, region))[i])
    end
    k = RegionIR.kind(ir, op)
    k == k"npu.store" && return array_position(ir, RegionIR.operand(ir, op, :dest))
    # A stage or a launch: what its body yields for this result.
    i = something(findfirst(==(v), collect(RegionIR.results(ir, op))))
    yielded = RegionIR.operands(ir, RegionIR.terminator(ir, RegionIR.region(ir, op, :body)))
    return array_position(ir, yielded[i])
end

"""
    StageInfo

What the layout of a launch reads of an `npu.stage` (see [`stage_info`](@ref)):
whether it is a `:matmul` or a `:conv`, its function, the element types its two
operands are stored as and that of its destination, its `size` (that of the
`npu.matmul` or `npu.conv`), and which arrays of the run its operands, its
destination and the arguments of its function are. An argument that is a number
is counted among the numbers of the run, as a negative position.
"""
struct StageInfo
    producer::Symbol
    fused::Union{Nothing, Epilogue}
    operands::NTuple{2, Type}
    out::Type
    size::Tuple
    arrays::NTuple{3, Int}
    arguments::Vector{Int}
end

"""
    stage_info(ir, stage) -> StageInfo

Read the [`StageInfo`](@ref) of the `npu.stage` `stage` of `ir`.
"""
function stage_info(ir::RegionIR.IR, stage::RegionIR.Op)
    body = RegionIR.region(ir, stage, :body)
    ops = collect(RegionIR.ops(ir, body))
    producer, store = ops[1], ops[end - 1]
    arrays = count(a -> RegionIR.type(ir, a) <: Arr, RegionIR.arguments(ir, RegionIR.ROOT))
    position(v) = (i = array_position(ir, v); i > arrays ? arrays - i : i)
    arguments = sort!(
        [RegionIR.attributes(ir, op).index => position(RegionIR.operand(ir, op, :x)) for op in ops if RegionIR.kind(ir, op) == k"npu.argument"]
    )
    x, y = RegionIR.operands(ir, producer)
    dest = RegionIR.operand(ir, store, :dest)
    return StageInfo(
        RegionIR.attributes(ir, stage).producer, stage_epilogue(ir, stage),
        (array_eltype(RegionIR.type(ir, x)), array_eltype(RegionIR.type(ir, y))), array_eltype(RegionIR.type(ir, dest)),
        RegionIR.attributes(ir, producer).size, (position(x), position(y), position(dest)), last.(arguments),
    )
end

# --- launches ---------------------------------------------------------------------

"""
    partition!(layout, ir) -> Vector{RegionIR.Op}

Make `npu.launch`es of the stages in the root of `ir`: each of consecutive
stages, as many as can share a launch, which is what `layout(ir, stages)` says
by giving their layout rather than `nothing`. The layout is the attribute of
the launch, and the arrays its stages store that are read after it are its
results.
"""
function partition!(layout, ir::RegionIR.IR)
    pending = stages(ir)
    launches = RegionIR.Op[]
    while !isempty(pending)
        n, found = 1, layout(ir, pending[1:1])
        found === nothing && error("IRON: this $(RegionIR.attributes(ir, pending[1]).producer) has no layout of its own")
        while n < length(pending)
            next = layout(ir, pending[1:(n + 1)])
            next === nothing && break
            n, found = n + 1, next
        end
        push!(launches, launch!(ir, splice!(pending, 1:n), found))
    end
    return launches
end

# Make an `npu.launch` with `layout` of the consecutive stages `members` of the
# root of `ir`.
function launch!(ir::RegionIR.IR, members::Vector{RegionIR.Op}, layout)
    inside = Set(members)
    results = Any[
        RegionIR.result(ir, stage) for stage in members
            if any(user -> user ∉ inside, RegionIR.users(ir, RegionIR.result(ir, stage)))
    ]
    launch = RegionIR.add!(
        RegionIR.Builder(ir, RegionIR.before(first(members))), k"npu.launch";
        types = Tuple(RegionIR.type(ir, v) for v in results), attributes = (; layout), regions = 1,
    )
    body = RegionIR.region(ir, launch, :body)
    RegionIR.batch!(ir) do
        for (v, r) in zip(results, RegionIR.results(ir, launch)), use in collect(RegionIR.uses(ir, v))
            use.op in inside || RegionIR.setoperand!(ir, use, r)
        end
        foreach(stage -> RegionIR.move!(ir, stage, RegionIR.at_end(body)), members)
        RegionIR.insert!(ir, RegionIR.at_end(body), k"core.yield", results...)
    end
    return launch
end
