# The products and convolutions that a `@fuse` expression queues, as IR of the
# `npu` dialect: a run of them is recorded once for its kind, with the arrays as
# the arguments of the IR, and passes make stages and launches of it.
#
#     (%1, %2::Arr{BFloat16, 2}, %3::Arr{BFloat16, 2}, %4::Arr{BFloat16, 1}, %5::Arr{BFloat16, 2})
#     #2: npu.launch {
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

"""
    Statement

One product or convolution to compute, as a [`@fuse`](@ref) expression queues
it: `dest = fused(producer, arguments...)`, or `dest = producer` when `fused` is
`nothing`. The `producer` is a [`MatMul`](@ref) or a [`Conv`](@ref). An argument
is an `NPUArray`, or a number that the cores take at run time (see
[`runtime_arguments`](@ref)).

What a kind of producer defines for its statements to be recorded, laid out and
run: `producer_kind` (`:matmul` or `:conv`), `producer_operands` (its two
arrays), `producer_shape` (the `size` attribute of its operation) and
`producer_name`, and for its kind `fits_launch`, `make_plan` and `launch!`.
"""
struct Statement
    fused::Union{Nothing, Epilogue}
    dest::NPUArray
    producer::AbstractArray
    arguments::Vector{Any}
    # The arrays that hold the operands of the producer.
    operands::NTuple{2, NPUArray}
    # The operands of the terms that are added to a matrix product (see `MatMul`).
    more::Vector{NPUArray}
    # What identifies the statement but for its arrays: the code of its
    # function, the element types and the sizes.
    kind::Any
    function Statement(fused::Union{Nothing, Epilogue}, dest::NPUArray, producer, arguments::Vector{Any})
        x, y = producer_operands(producer)
        kind = (
            producer_kind(producer), fused_key(fused), fused_world(fused),
            (eltype(x), eltype(y)), eltype(dest), producer_shape(producer),
        )
        return new(fused, dest, producer, arguments, (storage(x), storage(y)), more_operands(producer), kind)
    end
end

# The operands of the terms added to a producer: none, but for a sum of products.
more_operands(producer) = NO_TERMS

# The position of `x` among the distinct `arrays`, which it is added to if it is
# not one of them.
function position!(arrays::Vector, x)
    i = findfirst(y -> y === x, arrays)
    i === nothing || return i
    push!(arrays, x)
    return length(arrays)
end

# The position of `x` among the distinct `arrays` of a run, whose buffers are
# told apart by `keys` (see `buffer_key`): it is added if it is not one of them.
# An array of the same buffer, elements, and size as one of them is that one,
# as a `reshape` to the size that an array has is.
function position!(arrays::Vector{Any}, keys::Vector{UInt}, x)
    i = findfirst(y -> y === x, arrays)
    i === nothing || return i
    key = buffer_key(x)::UInt
    for (i, k) in enumerate(keys)
        k == key && typeof(arrays[i]) === typeof(x) && size(arrays[i]) == size(x) && return i
    end
    push!(keys, key)
    push!(arrays, x)
    return length(arrays)
end

# The distinct arrays of the run of `statements` in the order they are first
# used, the numbers that the cores take at run time, which of them each
# statement takes (a number is counted among the numbers, as a negative
# position), and the buffer of every array: the position of the first array of
# the run on it, which is another array if one is a `reshape` of the other to
# another size.
function run_slots(statements::Vector{Statement})
    # One typed key an array: this is on the way of every run.
    arrays, numbers, keys = Any[], Any[], UInt[]
    slots = map(statements) do s
        (
            operands = (position!(arrays, keys, s.operands[1]), position!(arrays, keys, s.operands[2])),
            more = Int[position!(arrays, keys, x) for x in s.more],
            arguments = Int[a isa NPUArray ? position!(arrays, keys, a) : -length(push!(numbers, a)) for a in s.arguments],
            destination = position!(arrays, keys, s.dest),
        )
    end
    buffers = Int[findfirst(==(key), keys) for key in keys]
    return arrays, numbers, slots, buffers
end

"""
    record_run(statements) -> (ir, arrays, numbers)

The IR of the run of `statements` (see [`Statement`](@ref)), as they are
queued: for each its `npu.matmul` or `npu.conv`, the operations of its function,
and the `npu.store` into its destination. The arguments of the IR after the
first are the distinct `arrays` of the run in the order they are first used,
then the `numbers` that the cores take at run time. An operation that reads an
array after one of the run stored into it takes the value of that `npu.store`.
"""
function record_run(statements::Vector{Statement})
    arrays, numbers, slots = run_slots(statements)
    types = Vector{Any}(undef, length(arrays))
    for (s, slot) in zip(statements, slots)
        # An operand is recorded as what it is stored as.
        for (x, i) in zip(producer_operands(s.producer), slot.operands)
            types[i] = Arr{eltype(x), ndims(x)}
        end
        for (x, i) in zip(s.more, slot.more)
            types[i] = Arr{eltype(x), ndims(x)}
        end
        for (a, i) in zip(s.arguments, slot.arguments)
            i > 0 && (types[i] = Arr{eltype(a), ndims(a)})
        end
        types[slot.destination] = Arr{eltype(s.dest), ndims(s.dest)}
    end
    ir = RegionIR.IR(Any[Nothing, types..., map(typeof, numbers)...])
    RegionIR.setlayer!(ir, NPUTypes())
    b = RegionIR.Builder(ir)
    given = collect(Any, RegionIR.arguments(ir, RegionIR.ROOT))[2:end]
    # What each array is at this point of the run.
    current = given[1:length(arrays)]
    for (s, slot) in zip(statements, slots)
        p = s.producer
        product = RegionIR.value!(
            b, producer_kind(p) === :conv ? k"npu.conv" : k"npu.matmul", current[collect(slot.operands)]...,
            current[slot.more]...;
            type = Arr{eltype(p), ndims(p)}, attributes = (; size = producer_shape(p)),
        )
        inputs = Any[q > 0 ? current[q] : given[length(arrays) - q] for q in slot.arguments]
        value = s.fused === nothing ? product : copy_function!(b, s.fused, product, inputs)
        current[slot.destination] = RegionIR.value!(
            b, k"npu.store", value, current[slot.destination]; type = RegionIR.type(ir, current[slot.destination]),
        )
    end
    RegionIR.return!(b, RegionIR.Literal(nothing))
    return ir, arrays, numbers
end

# Copy the operations `ops` of `src`, in order, to where `b` builds. `values`
# has what stands for the values they take from outside, and gets what stands
# for their results; `leaf(op)` gives what stands for the result of an operation
# that is not copied, or `nothing`.
function copy_ops!(leaf, b::RegionIR.Builder, src::RegionIR.IR, ops, values::Dict{RegionIR.Value, Any})
    for op in ops
        given = leaf(op)
        if given === nothing
            RegionIR.clone!(b, src, op; map = values)
        else
            values[RegionIR.result(src, op)] = given
        end
    end
    return values
end

# The value of the function `f` of `product` and of `inputs`, its arguments,
# from the operations of `f` copied to where `b` builds: every `npu.input` of
# an argument becomes the `npu.argument` of that index.
function copy_function!(b::RegionIR.Builder, f::Epilogue, product, inputs)
    src = f.ir
    values = Dict{RegionIR.Value, Any}(f.product => product)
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
    values = Dict{RegionIR.Value, Any}(product => input!(product, 1))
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
    i = something(findfirst(==(v), collect(RegionIR.results(ir, op))))
    # A call of a tile kernel: the array it stores.
    k == k"nputile.stage" && return array_position(ir, RegionIR.operands(ir, op)[RegionIR.attributes(ir, op).stores[i]])
    # A stage or a launch: what its body yields for this result.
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

`buffers` and `argument_buffers` say which buffer each of those arrays is on:
the position of the first array on it, which is another array where one is a
`reshape` of the other (see [`reads_stale`](@ref)).
"""
struct StageInfo
    producer::Symbol
    fused::Union{Nothing, Epilogue}
    operands::NTuple{2, Type}
    out::Type
    size::Tuple
    arrays::NTuple{3, Int}
    arguments::Vector{Int}
    buffers::NTuple{3, Int}
    argument_buffers::Vector{Int}
    # Of the terms added to a matrix product: which arrays their operands are,
    # two for each term, their sizes along K, and the buffers of the operands.
    more::Vector{Int}
    terms::Vector{Int}
    more_buffers::Vector{Int}
end
# A stage that is not a sum of products.
StageInfo(producer, fused, operands, out, size, arrays, arguments, buffers, argument_buffers) =
    StageInfo(producer, fused, operands, out, size, arrays, arguments, buffers, argument_buffers, Int[], Int[], Int[])

# A stage whose arrays are each on a buffer of their own.
StageInfo(producer, fused, operands, out, size, arrays, arguments) =
    StageInfo(producer, fused, operands, out, size, arrays, arguments, arrays, arguments)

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
    x, y, more... = RegionIR.operands(ir, producer)
    dest = RegionIR.operand(ir, store, :dest)
    shape = RegionIR.attributes(ir, producer).size
    # The sizes of a sum of products: its own, then those along K of the terms.
    summed = !isempty(more)
    placed = (position(x), position(y), position(dest))
    terms = Int[position(v) for v in more]
    return StageInfo(
        RegionIR.attributes(ir, stage).producer, stage_epilogue(ir, stage),
        (array_eltype(RegionIR.type(ir, x)), array_eltype(RegionIR.type(ir, y))), array_eltype(RegionIR.type(ir, dest)),
        summed ? shape[1:3] : shape, placed, last.(arguments), placed, last.(arguments),
        terms, summed ? collect(Int, shape[4:end]) : Int[], terms,
    )
end

# --- launches ---------------------------------------------------------------------

"""
    partition!(shares, ir) -> Vector{RegionIR.Op}

Make `npu.launch`es of the stages in the root of `ir`: each of consecutive
stages, as many as `shares(ir, stages)` says can share a launch. A stage that
shares with none is a launch of its own. The arrays that the stages of a launch
store and that are read after it are its results.
"""
function partition!(shares, ir::RegionIR.IR)
    pending = stages(ir)
    launches = RegionIR.Op[]
    while !isempty(pending)
        n = 1
        while n < length(pending) && shares(ir, pending[1:(n + 1)])
            n += 1
        end
        push!(launches, wrap_launch!(ir, splice!(pending, 1:n)))
    end
    return launches
end

# Make an `npu.launch` of the consecutive stages `members` of the root of `ir`.
function wrap_launch!(ir::RegionIR.IR, members::Vector{RegionIR.Op})
    inside = Set(members)
    results = Any[
        RegionIR.result(ir, stage) for stage in members
            if any(user -> user ∉ inside, RegionIR.users(ir, RegionIR.result(ir, stage)))
    ]
    launch = RegionIR.add!(
        RegionIR.Builder(ir, RegionIR.before(first(members))), k"npu.launch";
        types = Tuple(RegionIR.type(ir, v) for v in results), regions = 1,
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

# --- the launches of a run ----------------------------------------------------------

# The stages `infos` of one launch with their arrays and numbers counted among
# those of the launch, and which of the run's those are. The arrays that are
# buffers of the launch's design come first, in the order they are first used:
# the operands and the result of a product, the images and the result of a
# convolution. `buffers` has the buffer of every array of the run (see
# `run_slots`); without it, each array is taken to have its own.
function localize(infos::AbstractVector{StageInfo}, buffers::Union{Nothing, Vector{Int}} = nothing)
    arrays, numbers = Int[], Int[]
    for s in infos
        for i in (s.producer === :conv ? (1, 3) : (1, 2, 3))
            position!(arrays, s.arrays[i])
        end
        foreach(q -> position!(arrays, q), s.more)
    end
    here(q) = q > 0 ? position!(arrays, q) : -position!(numbers, -q)
    placed = [(map(here, s.arrays), map(here, s.arguments), map(here, s.more)) for s in infos]
    # The buffer of an array of the launch: the first of its arrays on it.
    shared(i) = buffers === nothing ? i : findfirst(q -> buffers[q] == buffers[arrays[i]], arrays)
    buffer(q) = q > 0 ? shared(q) : q
    stages = [
        StageInfo(
            s.producer, s.fused, s.operands, s.out, s.size, mine, arguments, map(buffer, mine), map(buffer, arguments),
            more, s.terms, map(buffer, more),
        ) for (s, (mine, arguments, more)) in zip(infos, placed)
    ]
    return stages, arrays, numbers
end

# What identifies a stage of a launch, and so with the others its plan. Which
# arrays share a buffer is not part of it: that decides whether stages share a
# launch (see `reads_stale`), and the plan of those that do is the same.
stage_kind(s::StageInfo) = (
    s.producer, fused_key(s.fused), fused_world(s.fused), s.operands, s.out, s.size, s.arrays, s.arguments,
    s.more, s.terms,
)

"""
    reads_stale(stages, prepared, late) -> Bool

Whether a stage of the launch of `stages` would read, or leave, contents that
are not those of the run in order. A launch runs its stages one after another
on the buffers themselves, so a stage reads what the ones before it stored,
whichever array of the buffer it reads it through. What the host does around
the launch is outside of that order:

- what a stage reads from a copy that the host makes before the launch must not
  be on a buffer that an earlier stage stores. Those are the arguments of its
  function, and of its arrays the positions `prepared[i]`;
- with `late[i]`, the result of stage `i` is on its buffer only after the
  launch, when the host copies it there. No later stage may read that buffer,
  or store into it, through another array. (Through the same array, the kind's
  layout says what holds: the stand-in may serve both.)

The layout of every kind of launch asks this of the stages it would lay out,
and has none for them if it holds: they are then scheduled as launches of their
own, which run in order.
"""
function reads_stale(stages::AbstractVector{StageInfo}, prepared, late)
    # The array through which each buffer was last stored, and whether late.
    stored = Dict{Int, Tuple{Int, Bool}}()
    behind(q, b) = (found = get(stored, b, nothing); found !== nothing && found[2] && found[1] != q)
    for (s, copied, after) in zip(stages, prepared, late)
        for (q, b) in zip(s.arguments, s.argument_buffers)
            q > 0 && haskey(stored, b) && return true
        end
        for i in 1:2
            q, b = s.arrays[i], s.buffers[i]
            (q in copied ? haskey(stored, b) : behind(q, b)) && return true
        end
        # The operands of the terms of a sum are read where they are.
        any(behind(q, b) for (q, b) in zip(s.more, s.more_buffers)) && return true
        behind(s.arrays[3], s.buffers[3]) && return true
        stored[s.buffers[3]] = (s.arrays[3], after)
    end
    return false
end

# Whether the stages `members` of `ir` can run as one launch: all are products
# or all convolutions, and their kind has a layout for them together, which it
# has not if one would read stale contents (see `reads_stale`). `buffers` has
# the buffer of every array of the run, and `found` keeps what is found out on the
# way, which is most of the work: whether tile kernels run a stage, and the
# launch of some.
function shares_launch(
        ir::RegionIR.IR, members::Vector{RegionIR.Op}, buffers::Union{Nothing, Vector{Int}} = nothing,
        found::Dict{Vector{RegionIR.Op}, Any} = Dict{Vector{RegionIR.Op}, Any}(),
    )
    infos = first(localize([stage_info(ir, s) for s in members], buffers))
    # Stages that tile kernels run share a launch with each other only.
    fused = [get!(() -> fused_stages(ir, s) !== nothing, found, [s]) for s in members]
    if all(fused)
        before = length(members) > 2 ? get(found, members[1:(end - 1)], nothing) : nothing
        return get!(() -> fused_launch(ir, members, infos; before), found, copy(members)) !== nothing
    end
    any(fused) && return false
    kind = first(infos).producer
    all(s -> s.producer === kind, infos) || return false
    return fits_launch(Val(kind), infos)
end

"""
    PlanSlot

Where a [`Launch`](@ref) keeps its plan, once it has one: `slot[]` is the plan,
`isassigned(slot)` whether there is one, and `slot[] = plan` assigns it. The
tasks that run the launch read it without a lock while another may assign it,
so it is an atomic field.
"""
mutable struct PlanSlot
    @atomic plan::Any
    PlanSlot() = new(nothing)
end

Base.isassigned(slot::PlanSlot) = (@atomic :acquire slot.plan) !== nothing
function Base.getindex(slot::PlanSlot)
    plan = @atomic :acquire slot.plan
    plan === nothing && throw(UndefRefError())
    return plan
end
Base.setindex!(slot::PlanSlot, plan) = @atomic :release slot.plan = plan

"""
    Launch

One launch of the schedule of a run: the `statements` of the run it computes,
their `stages` (see [`StageInfo`](@ref)) with arrays and numbers counted among
those of the launch, which `arrays` and `numbers` of the run those are, and the
plan, once the launch has run. `cols` is the number of columns of cores of the
design it is planned on if the launches of the run decide that together (see
[`design_class`](@ref)), and 0 if it is the launch's own matter.
"""
struct Launch
    statements::UnitRange{Int}
    stages::Vector{StageInfo}
    arrays::Vector{Int}
    numbers::Vector{Int}
    cols::Int
    plan::PlanSlot
    # The stages as calls of tile kernels (a `TileRun`, of the tile layer that
    # is defined after this), if the launch is one of those.
    tiles::Any
end

"""
    design_class(::Val{producer}, stages) -> Union{Nothing, Tuple{Any, Int}}

What the design of the launch of `stages` is compiled for but for its number of
columns of cores, and that number, if a design of the class on more columns
runs the launch as well; `nothing` otherwise.

The launches of a run that are of one class are planned on the columns of the
widest of them, and so on one design: the array is configured again whenever a
launch runs on another design than the one before it, which takes longer than
the launch on the narrower design saves.
"""
design_class(::Val, stages::Vector{StageInfo}) = nothing

# The columns of cores each of the launches of `stages` is planned on (see
# `design_class`).
function shared_columns(stages::Vector{Vector{StageInfo}})
    classes = [design_class(Val(first(s).producer), s) for s in stages]
    return map(classes) do class
        class === nothing && return 0
        maximum(last(c) for c in classes if c !== nothing && isequal(first(c), first(class)))
    end
end

# The launches of every kind of run met so far, and the plans of their launches
# by the kinds of their stages. `PLANS_LOCK` is held while one of them, or
# `GENERIC_DESIGNS` or `CONV_DESIGNS`, is looked at or changed, and while a
# schedule is worked out, which takes no build. It is not held while a plan or
# a design is made (see `once!`).
const SCHEDULES = Dict{Any, Vector{Launch}}()
const PLANS = Dict{Any, Any}()
const PLANS_LOCK = ReentrantLock()

# The lock that the task making an entry holds, and how many tasks make or
# wait for it.
mutable struct Making
    const lock::ReentrantLock
    tasks::Int
end

# What is being made for `PLANS`, `GENERIC_DESIGNS` and `CONV_DESIGNS`, by table
# and key. An entry is there for as long as a task makes or waits for it.
const MAKING = Dict{Any, Making}()

"""
    once!(make, table, key; keep = Returns(true))

The entry of `table` (`PLANS`, `GENERIC_DESIGNS` or `CONV_DESIGNS`) for `key`,
which `make()` makes if there is none and which is then stored if `keep` says so
of it.

Making a plan or a design can take `aiecc` a whole build, so `PLANS_LOCK` is
held only to look at the table and to store into it. Tasks that ask for the
same key while it is made wait for the one making it and get its entry, so a
design is built once; tasks that ask for anything else, or run launches that
have their plans, do not wait. If `make` throws, or what it makes is not kept,
the tasks that wait, and those that ask before the last of them is done, try one
after another: no two tasks make the entry of a key at the same time.
"""
function once!(make, table::AbstractDict, key; keep = Returns(true))
    mine = (objectid(table), key)
    making = @lock PLANS_LOCK begin
        found = get(table, key, missing)
        found === missing || return found
        making = get!(() -> Making(ReentrantLock(), 0), MAKING, mine)
        making.tasks += 1
        making
    end
    try
        return @lock making.lock begin
            found = @lock PLANS_LOCK get(table, key, missing)
            found === missing || return found
            value = make()
            keep(value) && @lock PLANS_LOCK (table[key] = value)
            value
        end
    finally
        @lock PLANS_LOCK ((making.tasks -= 1) == 0 && delete!(MAKING, mine))
    end
end

"""
    run_ir(statements) -> (ir, launches)

The IR of the run of `statements` with its stages in `launches`, its
`npu.launch`es: what [`record_run`](@ref), [`fuse!`](@ref) and
[`partition!`](@ref) make of it, with the stages of the launches that tile
kernels run as calls of those (`nputile.stage`).
"""
run_ir(statements::Vector{Statement}) = (run = lowered_run(statements); (run.ir, run.launches))

# The IR of `run_ir` with, for each of its launches, the stages as the layout
# of a launch reads them, the arrays and the numbers of the run that are the
# launch's (see `localize`), and what tile kernels run of it (a `TileRun`, or
# `nothing`).
function lowered_run(statements::Vector{Statement})
    ir, = record_run(statements)
    fuse!(ir)
    buffers = last(run_slots(statements))
    found = Dict{Vector{RegionIR.Op}, Any}()
    launches = partition!((ir, members) -> shares_launch(ir, members, buffers, found), ir)
    members = [stages(ir, RegionIR.region(ir, launch, :body)) for launch in launches]
    localized = [localize([stage_info(ir, s) for s in group], buffers) for group in members]
    # The launch that `shares_launch` found for more than one stage.
    calls = Any[
        length(group) > 1 && haskey(found, group) ? found[group] : fused_launch(ir, group, first(parts))
            for (group, parts) in zip(members, localized)
    ]
    narrow = narrow_launches(ir, members, map(first, localized), calls)
    tiles = Any[
        Base.ScopedValues.@with TILE_COLUMNS => (few === nothing ? tile_columns() : NARROW_COLUMNS) lower_launch!(ir, group, something(few, Some(wide)), parts...)
            for (group, parts, wide, few) in zip(members, localized, calls, narrow)
    ]
    RegionIR.verify(ir)
    return (; ir, launches, localized, tiles)
end

# Why tile kernels do not run the stages `group` of `ir`, whose localized
# `infos` are given, as one launch: the reason of the first stage that they do
# not compute alone, or else that of the launch.
function launch_refusal(ir::RegionIR.IR, group::Vector{RegionIR.Op}, infos::Vector{StageInfo})
    reasons = String[]
    Base.ScopedValues.with(REFUSALS => reasons) do
        all(s -> fused_stages(ir, s) !== nothing, group) && fused_launch(ir, group, infos)
    end
    return isempty(reasons) ? "they have no kernels for it" : last(reasons)
end

# For each launch of a run, of the stages `members` whose calls of tile kernels are
# `calls`, those of a launch on fewer columns of the array, or `nothing` where it stays
# (see `narrow_launch`): of the launches whose design is loaded in every run, as
# those before and after them, the first after the last one, are on others.
function narrow_launches(ir::RegionIR.IR, members, infos, calls)
    designs = [c === nothing ? nothing : sort!(unique(call.kernel.id for stage in c for call in stage)) for c in calls]
    n = length(calls)
    return Any[
        calls[i] === nothing || designs[i] in (designs[mod1(i - 1, n)], designs[mod1(i + 1, n)]) ? nothing :
            narrow_launch(ir, members[i], infos[i], calls[i]) for i in 1:n
    ]
end

# What identifies a run: the kind of every statement, which it was given when
# it was queued, with `slots` how the arrays connect them, and with `buffers`
# which of the arrays share a buffer.
function run_key(statements::Vector{Statement}, (_, _, slots, buffers) = run_slots(statements))
    return Tuple{Any, eltype(slots)}[(s.kind, slot) for (s, slot) in zip(statements, slots)], buffers
end

# The stages of the run of `statements` taken as one launch, as its layout
# reads them.
function launch_stages(statements::Vector{Statement})
    ir, = record_run(statements)
    fuse!(ir)
    return first(localize([stage_info(ir, s) for s in stages(ir)], last(run_slots(statements))))
end

"""
    schedule(statements) -> (arrays, numbers, launches)

The arrays and numbers of the run of `statements` and its launches (see
[`Launch`](@ref)): as few as the statements can share, each of consecutive
ones. The launches are worked out once for a kind of run, from its IR (see
[`run_ir`](@ref)): what identifies it is the kind of every statement and how
the arrays connect them, not the arrays themselves.
"""
function schedule(statements::Vector{Statement}, generic::Bool = shape_generic())
    slots = run_slots(statements)
    arrays, numbers = slots
    mode = shared_mode()
    # Two keys of concrete types, so that the lookup outside `IRON.shared`
    # costs what it does without shared designs.
    # Outside, tile kernels run what they have kernels for, but for a dry run.
    launches = mode === nothing ? scheduled!(statements, generic, (generic, tile_switches(), run_key(statements, slots))) :
        scheduled!(statements, generic, (generic, (mode, tile_switches()), run_key(statements, slots)))
    return arrays, numbers, launches
end

# What of the scope the launches of tile kernels depend on besides the shared
# design: the columns and rows of the array they may take, and a form that
# is set for their products. `nothing` where tile kernels run nothing.
tile_switches() = on_tiles() ? (TILE_COLUMNS[], TILE_ROWS[], DENSE_FORM[]) : nothing

# The launches of the run of `statements`, kept under `key`.
function scheduled!(statements::Vector{Statement}, generic::Bool, key)
    return lock(PLANS_LOCK) do
        found = get(SCHEDULES, key, nothing)
        found === nothing || return found
        SCHEDULES[key] = Base.ScopedValues.@with RUN_SHAPE_GENERIC => generic launches_of(statements)
    end
end

# The launches of the run of `statements`, from its IR.
function launches_of(statements::Vector{Statement})
    run = lowered_run(statements)
    # Tile kernels take the columns of their stages, also of products that no other design takes.
    others = findall(isnothing, run.tiles)
    cols = zeros(Int, length(run.tiles))
    cols[others] = shared_columns(map(first, run.localized[others]))
    done = 0
    return map(run.localized, cols, run.tiles) do parts, cols, tiles
        first = done + 1
        done += length(parts[1])
        Launch(first:done, parts..., cols, PlanSlot(), tiles)
    end
end

# Make the calls `fused` of tile kernels of the stages `group` of a launch of `ir`, and
# return them as the stages of the launch, whose arrays are `arrays` of the run;
# `nothing` if the launch is not one of tile kernels, and `fused` is `nothing`.
function lower_launch!(ir::RegionIR.IR, group::Vector{RegionIR.Op}, fused, infos::Vector{StageInfo}, arrays::Vector{Int}, numbers::Vector{Int})
    fused === nothing && return nothing
    lowered = RegionIR.Op[op for (s, calls) in zip(group, fused) for op in lower_stage!(ir, s, calls)]
    return read_launch(ir, lowered, arrays, numbers, stand_ins(infos, fused))
end

# The plan of `launch`, which is compiled the first time one of its kind is
# asked for in a session. `nothing` if making it showed that the stages cannot
# share a launch after all (see `make_plan`): what `fits_launch` says of them
# has changed, so the schedules are forgotten, and the run is scheduled again.
#
# A launch that has its plan takes no lock for it: the plan is assigned once
# (see `PlanSlot`).
function plan!(launch::Launch, generic::Bool = shape_generic())
    planned = @atomic :acquire launch.plan.plan
    planned === nothing || return planned
    kind = first(launch.stages).producer
    plan = Base.ScopedValues.@with RUN_SHAPE_GENERIC => generic begin
        # A plan on a shared design is one for the compiled form it runs on.
        form = scope_form_key(Val(kind), launch.stages)
        key = (generic, form, Any[stage_kind(s) for s in launch.stages], launch.cols)
        # A launch that was to run on a form that turned out not to fit its
        # cores has a plan as outside the scope, which is kept as that one is.
        once!(PLANS, key; keep = plan -> keeps_plan(form, plan)) do
            make_plan(Val(kind), launch.stages; launch.cols)
        end
    end
    if plan === nothing
        @lock PLANS_LOCK empty!(SCHEDULES)
        return nothing
    end
    return launch.plan[] = plan
end

# Fail if one of `stages` reads one of the `arrays` of their launch without
# defined contents, where each reads what the ones before it store, and mark
# their results defined: each stores all of its own.
function define_results!(stages::Vector{StageInfo}, arrays::Vector{Any})
    for s in stages
        check_defined(arrays[s.arrays[1]])
        check_defined(arrays[s.arrays[2]])
        foreach(q -> check_defined(arrays[q]), s.more)
        foreach(q -> q > 0 && check_defined(arrays[q]), s.arguments)
        arrays[s.arrays[3]].undefined = nothing
    end
    return nothing
end

# Which of the first `n` arrays of a launch of `stages` the launch stores into,
# and which it reads: those that a stage computes on before one has stored into
# their buffer, all of it.
function launch_uses(stages::AbstractVector{StageInfo}, n::Integer)
    writes, reads = fill(false, n), fill(false, n)
    stored = Set{Int}()
    for s in stages
        for (q, b) in ((s.arrays[1], s.buffers[1]), (s.arrays[2], s.buffers[2]), zip(s.more, s.more_buffers)...)
            q <= n && !(b in stored) && (reads[q] = true)
        end
        writes[s.arrays[3]] = true
        push!(stored, s.buffers[3])
    end
    return writes, reads
end

# Run `launch` on the `arrays` and `numbers` of its run, and return whether it
# ran: it did not if it has no plan (see `plan!`).
function run_launch!(
        launch::Launch, arrays::Vector{Any}, numbers::Vector{Any}, generic::Bool = shape_generic(),
    )
    launch.tiles === nothing || return run_tiles!(launch, launch.tiles, arrays, numbers)
    design = SHARED[]
    (design !== nothing && SHARED_STRICT[]) && check_shared_launch(launch, design, generic)
    plan = plan!(launch, generic)
    plan === nothing && return false
    # The form of the design may have turned out not to fit its cores.
    (design !== nothing && SHARED_STRICT[]) && check_shared_launch(launch, design, generic)
    mine, values = arrays[launch.arrays], numbers[launch.numbers]
    @lock plan.lock begin
        define_results!(launch.stages, mine)
        launch!(plan, launch.stages, mine, values)
    end
    (design === nothing || on_shared(plan)) || count_fallback!()
    return true
end

# Run `launch`, one of tile kernels, on the `arrays` of its run.
# The plan of `launch`, which tile kernels run, on its arrays `given`: see
# `plan!`, which this is for such a launch.
function tile_plan!(launch::Launch, given::Vector{NPUArray})
    planned = @atomic :acquire launch.plan.plan
    planned === nothing || return planned
    plan = tile_plan(launch.tiles, given)
    if plan === nothing
        @lock PLANS_LOCK empty!(SCHEDULES)
        return nothing
    end
    return launch.plan[] = plan
end

function run_tiles!(launch::Launch, tiles, arrays::Vector{Any}, numbers::Vector{Any})
    mine = arrays[launch.arrays]
    given = NPUArray[a for a in mine]
    plan = tile_plan!(launch, given)
    plan === nothing && return false
    mine_numbers = numbers[launch.numbers]
    floats = Float32[q == 0 ? 0.0f0 : sent_number(mine_numbers[q]) for q in tiles.floats]
    @lock plan.lock begin
        pack_weights!(plan.packed, tiles, given, mine_numbers)
        define_results!(launch.stages, mine)
        run_launch(plan.launch, NPUArray[given; plan.packed], floats; whole_stores = true)
    end
    return true
end

# Whether `plan`, made for a launch that was to run on the compiled form
# `form` of a shared design, or on none with `nothing`, is kept as the plan of
# such launches: not if the launch has no plan, and not a plan on a design of
# the launch's own that was made because the form did not fit its cores. That
# one is kept as the launch's plan outside the scope, and after
# `IRON.empty_plans!` the form is asked for again.
keeps_plan(form, plan) = plan !== nothing && (form === nothing || on_shared(plan))

# Whether `plan` runs on a compiled form of a shared design.
on_shared(plan) = false

# What the compiled form of the scope's shared design that the launch of
# `stages` runs on is compiled for, or `nothing` if it runs on none.
scope_form_key(::Val, stages::Vector{StageInfo}) = nothing

# Fail if `launch` does not run on the shared design `design` of its scope,
# before anything is compiled for it.
function check_shared_launch(launch::Launch, design, generic::Bool)
    planned = @atomic :acquire launch.plan.plan
    kind = Val(first(launch.stages).producer)
    takes = planned !== nothing ? on_shared(planned) :
        Base.ScopedValues.@with(RUN_SHAPE_GENERIC => generic, scope_form_key(kind, launch.stages)) !== nothing
    takes || error(
        "IRON: in `IRON.shared` with `strict`, a launch of $(length(launch.stages)) \
        $(length(launch.stages) == 1 ? "product" : "products") does not run on the shared design: \
        $(Base.ScopedValues.@with(RUN_SHAPE_GENERIC => generic, shared_refusal(launch.stages, design)))"
    )
    return nothing
end

# What `stage` takes as the arguments of its function, of the `arrays` and
# `numbers` of its launch.
stage_arguments(stage::StageInfo, arrays, numbers) = Any[q > 0 ? arrays[q] : numbers[-q] for q in stage.arguments]

# Run the `statements` in order, as the launches of their `schedule`. A launch
# that turns out to have no plan has the statements from it on scheduled again,
# into other launches. If a launch cannot be submitted, what the statements from it
# on were to store is marked undefined, and so is everything the run was to store if
# it cannot be laid out, which is known before any of it runs.
# `SHAPE_GENERIC[]` is read once, for all of the run: where the schedule and
# the plans are worked out, which is the first time only, it is what
# `shape_generic` gives (see `schedule` and `plan!`).
function run_statements!(statements::Vector{Statement})
    dry = DRY_RUN[]
    dry === nothing || return record_dry!(dry, statements)
    done = 0
    generic = shape_generic()
    try
        while done < length(statements)
            ran = done
            arrays, numbers, launches = schedule(statements[(ran + 1):end], generic)
            # The launches of tile kernels have their plans before any runs:
            # if the code of one does not fit its cores, all of the run is
            # scheduled again, as a later session schedules it.
            all(l -> l.tiles === nothing || tile_plan!(l, NPUArray[a for a in arrays[l.arrays]]) !== nothing, launches) || continue
            for launch in launches
                run_launch!(launch, arrays, numbers, generic) || break
                done = ran + last(launch.statements)
            end
        end
    catch err
        why = Base.first(split(sprint(showerror, err), '\n'))
        for s in statements[(done + 1):end]
            s.dest.undefined = "the $(producer_name(s.producer)) that was to store into it \
                did not complete, as the run of statements it is in failed with: $why"
        end
        rethrow()
    end
    return nothing
end

# The statements of the `@fuse` expression being evaluated by this task, which
# run when the expression ends or the host needs one of their arrays.
const PENDING_KEY = :IRON_pending_products

pending() = get(task_local_storage(), PENDING_KEY, nothing)::Union{Nothing, Vector{Statement}}

"""
    flush!()

Run the matrix products and convolutions that the current [`@fuse`](@ref)
expression has collected so far. Everything that reads or writes an
[`NPUArray`](@ref) on the host calls this first, so they are only ever late, never
out of order.

Consecutive products run as one launch where they can share a design: products
with the same number of columns, of which none takes a padded copy of another's
result. Consecutive convolutions of batches of one size run as one launch of
their own. Others run as launches of their own, in order.

The statements are those of the current task: every task has a queue of its
own, and a task does not run what another has queued.

The launches are submitted to the task's stream, and not waited for. One that
fails on the NPU leaves the destinations of its products and convolutions, and of
later ones that read those, without defined contents, and using them is an error
(see [`NPUArray`](@ref)); [`IRON.synchronize`](@ref) throws the error itself. If a
launch cannot be submitted, as one that cannot be compiled, that is so of the
destinations of all the statements from it on, and the error is rethrown.
"""
function flush!()
    RECORDING[] == 0 || host_access()
    queue = pending()
    (queue === nothing || isempty(queue)) && return nothing
    # Emptied first: running a launch reads arrays, which flushes.
    statements = copy(queue)
    empty!(queue)
    run_statements!(statements)
    return nothing
end

# Run `statement` with the others of the `@fuse` expression being evaluated, or
# now if there is none.
function enqueue!(statement::Statement)
    queue = pending()
    queue === nothing ? run_statements!([statement]) : push!(queue, statement)
    return nothing
end

"""
    fusing(f, args...)

Call `f(args...)` with the matrix products it computes collected into as few
launches as possible; this is what [`@fuse`](@ref) wraps its expression in. The
launches have been submitted to the task's stream when `fusing` returns, and run
in its order: reading a result on the host waits for them (see
[`IRON.synchronize`](@ref)).

If `f` throws, the products and convolutions it had collected and that have
not run are not run: their destinations are left without defined contents, as
those of a launch that fails are (see [`NPUArray`](@ref)), and the error is
rethrown. That holds for an `@fuse` inside another as well, whose products are
collected with the outer one's: what the inner expression had collected when
it threw is not run, whether or not the outer one catches the error, and what
the outer one had collected before stays queued.
"""
function fusing(f, args...)
    outer = pending()
    if outer !== nothing
        # Statements are added at the end of the queue, and a flush takes all
        # of them: what the outer expression had queued is still there if its
        # last statement is where it was.
        before = length(outer)
        last = before > 0 ? outer[before] : nothing
        return try
            f(args...)
        catch
            kept = (before > 0 && length(outer) >= before && outer[before] === last) ? before : 0
            abandon!(splice!(outer, (kept + 1):length(outer)))
            rethrow()
        end
    end
    storage = task_local_storage()
    queue = storage[PENDING_KEY] = Statement[]
    try
        result = f(args...)
        flush!()
        return result
    catch
        abandon!(queue)
        rethrow()
    finally
        delete!(storage, PENDING_KEY)
    end
end

"""
    @device_code_npu [io = stdout] ex

Print the IR of the launches that the expression `ex` queues, an `@fuse`
expression or a call of a function with them, without running them: its
`npu.launch`es with their `npu.stage`s, and with the stages that tile kernels
run as `nputile.stage`s (see [`IRON.run_ir`](@ref)). What `ex` stores is left
without defined contents, as nothing computed it. Reading an `NPUArray` on the
host runs what is queued before, as it always does, so `ex` shows only what it
queues after its last read.

    julia> IRON.@device_code_npu @fuse y .= relu.(W * x .+ b)
"""
macro device_code_npu(arguments...)
    isempty(arguments) && throw(ArgumentError("`@device_code_npu` takes an expression, `@device_code_npu [io = stdout] ex`"))
    options = Expr[]
    for option in arguments[1:(end - 1)]
        (option isa Expr && option.head === :(=) && option.args[1] === :io) ||
            throw(ArgumentError("`@device_code_npu` takes the option `io = ...`, got `$option`"))
        push!(options, Expr(:kw, :io, esc(option.args[2])))
    end
    return :(device_code_npu(() -> $(esc(last(arguments))); $(options...)))
end

function device_code_npu(f; io::IO = stdout)
    pending() === nothing || throw(
        ArgumentError("`@device_code_npu` is in an `@fuse` expression, whose launches it would take apart: use it outside")
    )
    storage = task_local_storage()
    queue = storage[PENDING_KEY] = Statement[]
    statements = try
        f()
        copy(queue)
    catch
        abandon!(queue)
        rethrow()
    finally
        delete!(storage, PENDING_KEY)
    end
    if isempty(statements)
        println(io, "`@device_code_npu`: the expression queues no matrix products or convolutions")
        return nothing
    end
    ir = @lock PLANS_LOCK lowered_run(statements).ir
    for s in statements
        dry_run() || (s.dest.undefined = "the $(producer_name(s.producer)) that was to store into it was not run: \
            `@device_code_npu` printed it instead")
    end
    show(io, MIME"text/plain"(), ir)
    println(io)
    return nothing
end

# Mark what `statements` were to store as without defined contents: the
# `@fuse` expression that queued them threw an error before they ran.
function abandon!(statements::Vector{Statement})
    # In a dry run nothing was to be computed, and the arrays keep what they
    # hold.
    dry_run() && return nothing
    for s in statements
        s.dest.undefined = "the $(producer_name(s.producer)) that was to store into it \
            was not run, as the `@fuse` expression it is in threw an error first"
    end
    return nothing
end

"""
    IRON.empty_plans!()

Forget the plans of the matrix products and convolutions of this session: close
their designs on the device, with their instruction buffers, and let the arrays
they pad operands and results in be freed. A plan is kept for every kind of
launch, and a program that computes products of many kinds, of many sizes for
example, can call this to release what they hold. The next launch of each kind
makes its plan again, from the design kept on disk if there is one.

The designs of tile kernels and the launches made on them go as well, and are
made again in the same way.

What the session remembers of the expressions it fused goes too, where it grows
with the sizes they were used with: which function an expression of given sizes
has, and the code of the functions in them. One small record stays for every
distinct fused expression of the program, whatever the sizes (`EPILOGUES`):
statements that other tasks have queued refer to them.
"""
function empty_plans!()
    lock(PLANS_LOCK) do
        for plan in values(PLANS)
            # The designs of tile kernels are released below, each once.
            plan isa TilePlan || @lock plan.lock close_design!(design(plan))
        end
        empty!(PLANS)
        empty!(SCHEDULES)
        empty!(GENERIC_DESIGNS)
        empty!(CONV_DESIGNS)
        empty_tile_plans!()
        @lock TILE_KERNELS_LOCK foreach(empty!, (PROGRAM_OVERFLOWS, STACK_SHORTFALLS, KERNELS_FIT, PLANNED_DESIGNS))
        @lock FUSED_WORLDS_LOCK empty!(FUSED_WORLDS)
        @lock RECORDED_LOCK empty!(RECORDED)
        @lock STRUCTURED_LOCK empty!(STRUCTURED)
        # The lists of launches of compiled fused functions (`fuse/transform.jl`).
        forget_lists!()
    end
    return nothing
end
