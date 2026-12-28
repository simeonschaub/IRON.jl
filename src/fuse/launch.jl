# The products and convolutions of a list of stages as statements, and the
# launches of a run of statements (`planned_run`).

"""
    Statement

One product or convolution to compute, as the planner of products has it for
a stage: `dest = fused(producer, arguments...)`, or `dest = producer` when `fused` is
`nothing`. The `producer` is a [`MatMul`](@ref) or a [`Conv`](@ref). An argument
is an `NPUArray`, or a number that the cores take at run time (see
[`runtime_arguments`](@ref)).

What a kind of producer defines for its statements to be recorded, laid out and
run: `producer_kind` (`:matmul` or `:conv`), `producer_operands` (its two
arrays), `producer_shape` (the `size` attribute of its operation) and
`producer_name`.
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
    function Statement(fused::Union{Nothing, Epilogue}, dest::NPUArray, producer, arguments::Vector{Any})
        x, y = producer_operands(producer)
        return new(fused, dest, producer, arguments, (storage(x), storage(y)), more_operands(producer))
    end
end

# The operands of the terms added to a producer: none, but for a sum of products.
more_operands(producer) = NO_TERMS
# Whether the first operand of a producer is the transpose of the array that holds it.
is_turned(producer) = false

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

# What each of the `count` arrays of the run of `statements` is, as an `Arr`:
# `slots` are those of `run_slots`.
function run_types(statements::Vector{Statement}, slots, count::Int)
    types = Vector{Any}(undef, count)
    for (s, slot) in zip(statements, slots)
        # An operand is what it is stored as.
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
    return types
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

"""
    StageInfo

What the layout of a launch reads of a stage (see [`stage_reads`](@ref)):
whether it is a `:matmul` or a `:conv`, its function, the element types its two
operands are stored as and that of its destination, its `size` (see
`producer_shape`), and which arrays of the run its operands, its
destination and the arguments of its function are. An argument that is a number
is counted among the numbers of the run, as a negative position.

`buffers` and `argument_buffers` say which buffer each of those arrays is on:
the position of the first array on it, which is another array where one is a
`reshape` of the other.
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
    # Whether the first operand of a matrix product is the transpose of its array.
    turned::Bool
end
# A stage that is not a sum of products.
StageInfo(producer, fused, operands, out, size, arrays, arguments, buffers, argument_buffers) =
    StageInfo(producer, fused, operands, out, size, arrays, arguments, buffers, argument_buffers, Int[], Int[], Int[], false)

# --- launches ---------------------------------------------------------------------

"""
    StageRead

A stage of a run as the choice of its tile kernels reads it (see
[`stage_reads`](@ref)): its `info` ([`StageInfo`](@ref)), and of a product the
`types` of its arrays and of the arguments of its function, an `Arr` or the
type of a number each: `a`, `b`, `dest`, and the vectors `arguments` and
`more`. [`fused_stages`](@ref) and [`fused_launch`](@ref) try many tiles for
the stages of a launch from these.
"""
struct StageRead
    info::StageInfo
    types::Union{Nothing, @NamedTuple{a::Any, b::Any, dest::Any, arguments::Vector{Any}, more::Vector{Any}}}
end

# The function `f` of a stage as the `Epilogue` of all stages with that
# function: with the `npu.input` of the product first, which is of the type
# `product`, the arguments that it reads counted, and `rows` for the rows of
# the columns that it may reduce. `nothing` if it is the product itself.
function stage_function(f::Epilogue, product::Type, rows::Int)
    src = f.ir
    f.result == f.product && return nothing
    ir = RegionIR.IR(Any[Nothing])
    RegionIR.setlayer!(ir, NPUTypes())
    b = RegionIR.Builder(ir)
    input!(type, index) = RegionIR.value!(b, k"npu.input"; type, attributes = (; index))
    values = Dict{RegionIR.Value, Any}(f.product => input!(product, 1))
    arguments = 0
    copied = [op for op in RegionIR.ops(src, RegionIR.ROOT) if !RegionIR.isterminator(RegionIR.kind(src, op)) && RegionIR.result(src, op) != f.product]
    copy_ops!(b, src, copied, values) do op
        RegionIR.kind(src, op) == k"npu.input" || return nothing
        arguments += 1
        v = RegionIR.result(src, op)
        input!(RegionIR.type(src, v), input_index(src, v))
    end
    RegionIR.return!(b, values[f.result])
    return intern(ir, values[f.result], values[f.product], arguments, rows)
end

"""
    stage_reads(statements) -> (reads, arrays, numbers, buffers)

The stages of the run of `statements`, a [`StageRead`](@ref) each, with the
`arrays` and `numbers` of the run and the buffer of every array (see
`run_slots`). The arrays and numbers of a stage are counted among those of the
run, a number as a negative position.
"""
function stage_reads(statements::Vector{Statement})
    arrays, numbers, slots, buffers = run_slots(statements)
    types = run_types(statements, slots, length(arrays))
    type(q::Int) = q > 0 ? types[q] : typeof(numbers[-q])
    reads = map(statements, slots) do s, slot
        p = s.producer
        conv = producer_kind(p) === :conv
        shape = producer_shape(p)
        fused = s.fused === nothing ? nothing : stage_function(s.fused, Arr{eltype(p), ndims(p)}, conv ? 0 : first(shape))
        # The arguments that the function reads, in their order.
        taken = s.fused === nothing ? Int[] : sort!(
            Int[
                input_index(s.fused.ir, RegionIR.result(s.fused.ir, op)) for op in RegionIR.ops(s.fused.ir, RegionIR.ROOT)
                    if RegionIR.kind(s.fused.ir, op) == k"npu.input" && RegionIR.result(s.fused.ir, op) != s.fused.product
            ]
        )
        arguments = Int[slot.arguments[index - 1] for index in taken]
        # The sizes of a sum of products: its own, then those along K of the terms.
        summed = !isempty(slot.more)
        placed = (slot.operands..., slot.destination)
        info = StageInfo(
            conv ? :conv : :matmul, fused, (array_eltype(types[placed[1]]), array_eltype(types[placed[2]])), array_eltype(types[placed[3]]),
            summed ? shape[1:3] : shape, placed, arguments, placed, arguments,
            slot.more, summed ? collect(Int, shape[4:end]) : Int[], slot.more, conv ? false : is_turned(p),
        )
        conv && return StageRead(info, nothing)
        outer = (;
            a = types[placed[1]], b = types[placed[2]], dest = types[placed[3]],
            arguments = Any[type(q) for q in arguments], more = Any[types[q] for q in slot.more],
        )
        return StageRead(info, outer)
    end
    return reads, arrays, numbers, buffers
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
            more, s.terms, map(buffer, more), s.turned,
        ) for (s, (mine, arguments, more)) in zip(infos, placed)
    ]
    return stages, arrays, numbers
end

# Whether the stages `range` of `reads` can run as one launch: tile kernels
# compute each, and all in one launch (see `fused_launch`). `buffers` has the
# buffer of every array of the run, and `found` keeps what is found out on the
# way, which is most of the work: whether tile kernels run a stage, and the
# launch of some.
function shares_launch(reads::Vector{StageRead}, range::UnitRange{Int}, buffers::Union{Nothing, Vector{Int}}, found::Dict{UnitRange{Int}, Any})
    infos = first(localize(StageInfo[read.info for read in reads[range]], buffers))
    all(i -> get!(() -> fused_stages(reads[i]) !== nothing, found, i:i), range) || return false
    before = length(range) > 2 ? get(found, first(range):(last(range) - 1), nothing) : nothing
    return get!(() -> fused_launch(reads[range], infos; before), found, range) !== nothing
end

# What is worked out of the run of `statements`: its stages (`reads`), which
# of them are the launches (`groups`: as many consecutive ones as share one),
# and for each launch its stages, arrays and numbers (`localized`, see
# `localize`), the `calls` of tile kernels of its stages, whether the shared
# design of the scope does not compute it (`fallback`), whether it is one
# stage whose pass over columns is a launch after that of its product
# (`passed`, see `apart_pass`), and its calls on fewer columns of the array
# where it is such a launch (`narrow`, see `narrow_launch`). It is an error,
# with the reason, if tile kernels do not compute one of the stages.
function planned_run(statements::Vector{Statement})
    reads, _, _, buffers = stage_reads(statements)
    found = Dict{UnitRange{Int}, Any}()
    groups = UnitRange{Int}[]
    while sum(length, groups; init = 0) < length(reads)
        start = sum(length, groups; init = 0) + 1
        stop = start
        while stop < length(reads) && shares_launch(reads, start:(stop + 1), buffers, found)
            stop += 1
        end
        push!(groups, start:stop)
    end
    localized = [localize(StageInfo[read.info for read in reads[group]], buffers) for group in groups]
    # The launch that `shares_launch` found for more than one stage.
    calls = Any[
        length(group) > 1 && haskey(found, group) ? found[group] : fused_launch(reads[group], first(parts))
            for (group, parts) in zip(groups, localized)
    ]
    # What the kernels of a shared design do not compute runs as outside of its scope.
    fallback = [call === nothing && shared_tiles() !== nothing for call in calls]
    outside(f) = Base.ScopedValues.with(f, SHARED => nothing)
    for (i, (group, parts)) in enumerate(zip(groups, localized))
        fallback[i] && (calls[i] = outside(() -> fused_launch(reads[group], first(parts))))
        calls[i] === nothing && error(
            "IRON: the NPU does not compute ", stage_text(first(parts)), ": ",
            fallback[i] ? outside(() -> launch_refusal(reads[group], first(parts))) : launch_refusal(reads[group], first(parts)),
        )
    end
    scoped(f, i) = fallback[i] ? outside(f) : f()
    passed = Bool[scoped(() -> length(group) == 1 && apart_pass(reads[only(group)]), i) for (i, group) in enumerate(groups)]
    narrow = narrow_launches(Vector{StageRead}[reads[group] for group in groups], map(first, localized), calls)
    return (; reads, groups, localized, calls, fallback, passed, narrow)
end

# The calls of tile kernels that the launch `i` of the planned `run` is made
# of, and the columns of the array of its design.
function launch_calls(run, i::Int)
    few = run.passed[i] ? nothing : run.narrow[i]
    return few === nothing ? (run.calls[i], tile_columns()) : (few, NARROW_COLUMNS)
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

One launch of a run (see `launches_of`): the `statements` of the run it computes,
their `stages` (see [`StageInfo`](@ref)) with arrays and numbers counted among
those of the launch, which `arrays` and `numbers` of the run those are, and the
plan, once the launch has run. `tiles` are the stages as calls of tile kernels.
A stage whose pass over columns is a launch of its own (see `apart_pass`) is two
of these: that of its product, with the stage and no statement, as the
statement is not computed when it has run, and that of the pass, with the
statement and no stage.
In [`IRON.shared`](@ref), `fallback` says that the kernels of the shared design
do not compute the stages, and that the launch runs as outside of the scope.
"""
struct Launch
    statements::UnitRange{Int}
    stages::Vector{StageInfo}
    arrays::Vector{Int}
    numbers::Vector{Int}
    plan::PlanSlot
    # A `TileRun`, of the tile layer that is defined after this.
    tiles::Any
    fallback::Bool
end

# The plans of the launches of this session (see `plan_key`). `PLANS_LOCK` is
# held while one of them is looked at or changed, and while the launches of a
# run are worked out, which takes no build. It is not held while a plan or a
# design is made (see `once!`).
#
# The order of the locks, each taken only with those before it held: the lock
# of the lists of a fused function (`FusedProgram`), the lock of a launch of a
# list (`EntryLaunch`) or of a plan, `PLANS_LOCK`, the locks of single tables
# (`TILE_KERNELS_LOCK`, `PASSES_APART_LOCK`, `FUSED_WORLDS_LOCK`,
# `RECORDED_LOCK`, `STRUCTURED_LOCK`, `EPILOGUES_LOCK`), and then those of the runtime:
# `DEVICE_LOCK`, the lock of a work, `STATE_LOCK` (see `stream.jl`).
const PLANS = Dict{Any, Any}()
const PLANS_LOCK = ReentrantLock()

# The lock that the task making an entry holds, and how many tasks make or
# wait for it.
mutable struct Making
    const lock::ReentrantLock
    tasks::Int
end

# What is being made for `PLANS`, by table and key. An entry is there for as long as a task makes or waits for it.
const MAKING = Dict{Any, Making}()

"""
    once!(make, table, key; keep = Returns(true))

The entry of `table` (`PLANS`) for `key`, which `make()` makes if there is none and which is then stored if `keep` says so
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

function stage_text(infos::Vector{StageInfo})
    length(infos) == 1 || return "these $(length(infos)) stages in one launch"
    info = only(infos)
    function_text = info.fused === nothing ? "" : " with its function"
    info.producer === :conv && return "this convolution of images of $(join(info.size[1], " x "))$function_text"
    what = isempty(info.terms) ? "matrix product" : "sum of $(length(info.terms) + 1) matrix products"
    return "this $(join(info.size[1:3], " x ")) $what of `$(info.operands[1])` and `$(info.operands[2])`$function_text"
end

# Why tile kernels do not run the stages `members`, whose localized `infos`
# are given, as one launch: the reason of the first stage that they do not
# compute alone, or else that of the launch.
function launch_refusal(members::Vector{StageRead}, infos::Vector{StageInfo})
    reasons = String[]
    Base.ScopedValues.with(REFUSALS => reasons) do
        all(read -> fused_stages(read) !== nothing, members) && fused_launch(members, infos)
    end
    return isempty(reasons) ? "they have no kernels for it" : last(reasons)
end

# For each launch of a run, of the stages `members` whose calls of tile kernels are
# `calls`, those of a launch on fewer columns of the array, or `nothing` where it stays
# (see `narrow_launch`): of the launches whose design is loaded in every run, as
# those before and after them, the first after the last one, are on others.
function narrow_launches(members::Vector{Vector{StageRead}}, infos, calls)
    designs = [sort!(unique(call.kernel.id for stage in c for call in stage)) for c in calls]
    n = length(calls)
    return Any[
        designs[i] in (designs[mod1(i - 1, n)], designs[mod1(i + 1, n)]) ? nothing :
            narrow_launch(members[i], infos[i], calls[i]) for i in 1:n
    ]
end

# What of the scope the launches of tile kernels depend on besides the shared
# design: the columns and rows of the array they may take, a form that is set
# for their products, whether memory tiles keep what they send again, and
# whether a pass over columns is a launch of its own.
tile_switches() = (TILE_COLUMNS[], TILE_ROWS[], DENSE_FORM[], KEEP_SHARED[], PASS_APART[])

# The launches of the run of `statements`. A stage whose pass over columns
# is a launch of its own is two: that of its product, after which no statement
# is done, and that of the pass, which stores the array that both store. Each
# of the two is on all columns of the array: the estimate of both in one
# launch says nothing of them.
function launches_of(statements::Vector{Statement})
    run = planned_run(statements)
    launches = Launch[]
    done = 0
    for (i, (infos, arrays, numbers)) in enumerate(run.localized)
        calls, cols = launch_calls(run, i)
        ins = stand_ins(infos, calls)
        launch(statements, infos, arrays, numbers, stages) = Launch(
            statements, infos, arrays, numbers, PlanSlot(), tile_run(stages, length(arrays), ins, cols), run.fallback[i],
        )
        if run.passed[i]
            info = only(infos)
            product, pass = only(calls)
            push!(launches, launch((done + 1):done, infos, arrays, numbers, [(stage_places(info), FusedStage[product])]))
            done += 1
            stored = arrays[info.arrays[3]]
            push!(launches, launch(done:done, StageInfo[], Int[stored], Int[], [((; dest = 1), FusedStage[pass])]))
        else
            push!(launches, launch((done + 1):(done + length(infos)), infos, arrays, numbers, [(stage_places(info), stage) for (info, stage) in zip(infos, calls)]))
            done += length(infos)
        end
    end
    return launches
end

# Where the arrays and numbers of the localized stage `info` are among those
# of its launch, by the roles of a `FusedStage`, with what a packed array of
# a convolution is made of.
stage_places(info::StageInfo) = (;
    a = info.arrays[1], b = info.arrays[2], dest = info.arrays[3], arguments = info.arguments, more = info.more,
    flipped = info.producer === :conv && info.size[3],
)

# The plan of `launch` on its arrays `given`, which is compiled the first time
# one of its kind is asked for in a session. `nothing` if making it showed that
# the kernels do not fit a core after all (see `tile_plan`): what `kernels_fit`
# says of them has changed, and the launches of the run are worked out again
# (see `ready_launches`).
#
# A launch that has its plan takes no lock for it: the plan is assigned once
# (see `PlanSlot`).
function tile_plan!(launch::Launch, given::Vector{NPUArray})
    planned = @atomic :acquire launch.plan.plan
    planned === nothing || return planned
    plan = tile_plan(launch.tiles, given)
    plan === nothing && return nothing
    return launch.plan[] = plan
end

"""
    flush!()

What everything that reads or writes an [`NPUArray`](@ref) on the host calls
first. In a fused function that is running, a use of an array by the host is
an error (see `host_access`): the stages of the function run when it returns.
"""
flush!() = (RECORDING[] == 0 || host_access(); nothing)

"""
    @device_code_npu [io = stdout] ex

Print the plan of the expression `ex`, an `@fuse` expression or a call of a
function with them, without running it: for every list of stages its
launches, and for every stage of a launch its expression, the sizes and
element types of its arrays, and its calls of tile kernels with their grids
(see [`IRON.plan_text`](@ref)). No design is built for it. What `ex` stores is
left without defined contents, as nothing computed it, so `ex` cannot read it
on the host.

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

# The plans of the lists that `@device_code_npu` collects in place of running them.
const DEVICE_CODE = Base.ScopedValues.ScopedValue{Union{Nothing, Vector{String}}}(nothing)
const DEVICE_CODE_LOCK = ReentrantLock()

function device_code_npu(f; io::IO = stdout)
    collected = String[]
    Base.ScopedValues.with(f, DEVICE_CODE => collected)
    isempty(collected) && println(io, "`@device_code_npu`: the expression has no stages on the NPU")
    foreach(text -> print(io, text), collected)
    return nothing
end

"""
    IRON.empty_plans!()

Forget the plans of the matrix products and convolutions of this session: close
their designs on the device, with their instruction buffers, and let the arrays
that the host packs weights into be freed. A plan is kept for every kind of
launch, and a program that computes products of many kinds, of many sizes for
example, can call this to release what they hold. The next launch of each kind
makes its plan again, from the design kept on disk if there is one. The
designs of programs of tile kernels and the launches made on them go as well.
So does what was worked out for the tile kernels of the session
(`forget_kernels!`). The analyzed kernels themselves stay, one for every
kernel and size of tiles that was used: designs that are open name them.

What the session remembers of the expressions it fused goes too, where it grows
with the sizes they were used with: which function an expression of given sizes
has, and the code of the functions in them. One small record stays for every
distinct fused expression of the program, whatever the sizes (`EPILOGUES`):
statements that other tasks hold refer to them.
"""
function empty_plans!()
    lock(PLANS_LOCK) do
        empty!(PLANS)
        PLANNED[] === nothing || empty!(PLANNED[])
        # The designs of the plans are released here, each once.
        empty_tile_plans!()
        forget_kernels!()
        @lock PASSES_APART_LOCK empty!(PASSES_APART)
        @lock FUSED_WORLDS_LOCK empty!(FUSED_WORLDS)
        @lock RECORDED_LOCK empty!(RECORDED)
        @lock STRUCTURED_LOCK empty!(STRUCTURED)
        # The lists of launches of compiled fused functions are old from
        # here on (`fuse/transform.jl`): one that is being made now, with
        # plans of before, is not kept.
        Threads.atomic_add!(FORGOTTEN, 1)
    end
    # They are emptied without `PLANS_LOCK`: a task that makes a list holds
    # the lock of the list and takes `PLANS_LOCK` for its launches.
    forget_lists!()
    return nothing
end
