# The choices of a stage: what an operation offers the planner of a launch.
# An operation gives its kernels and tiles as `StageChoice`s, with an estimate
# of its own; the planner chooses among them and never asks how a choice came
# about. The default is one choice from `IRON.kernel` and the tiles that the
# kernel has by default, which is all that a user's operation needs.
#
# Lists without products are planned from choices here. Products,
# convolutions and poolings still have a planner of their own
# (`src/fuse/products.jl`), until their choices are made here too.

# What the streams of one column of the array move in a second in one
# direction, in bytes, and the seconds of a launch that do not depend on its
# size: fitted to launches of a kernel that copies its tiles, `BFloat16` arrays
# of 64 x 256 to 1024 x 4096 in tiles of 64 x 16 on all 8 columns of an NPU2
# (Strix), which took 0.06 to 0.61 ms (`dev/fuse_transform/stream_time.jl`,
# December 2026). The estimates of products have constants of their own
# (`STREAM_RATE`, `LAUNCH_TIME`), fitted to launches of dense stages.
const COLUMN_BYTE_RATE = 1.9e9
const STAGE_FIXED_TIME = 4.5e-5

"""
    IRON.stream_time(bytes_in, bytes_out, columns = 8) -> Float64

The seconds that a launch takes whose cores do little but move data: a fixed
part, and the bytes that the host sends or those that it receives, whichever
are more, over the streams of the `columns` of the array that the launch
uses. The two directions run at the same time, and the arrays of one
direction share the streams of a column.

This is the default estimate of a stage, and a base for the estimate of an
operation of one's own, in the planner's units: the estimates of all stages
of a list are compared with each other. It has no part for what the cores
compute, which is not known before the kernel is compiled for a core: twelve
multiplications and additions for an element took 2.5 times this estimate.
A kernel that computes that much gives a time of its own in the
[`IRON.StageChoice`](@ref)s of its operation (see [`IRON.choices`](@ref)).
"""
stream_time(bytes_in::Integer, bytes_out::Integer, columns::Integer = CORE_COLUMNS) =
    STAGE_FIXED_TIME + max(bytes_in, bytes_out) / (COLUMN_BYTE_RATE * clamp(columns, 1, CORE_COLUMNS))

"""
    IRON.Placement(host, core, transfers, tile)

Where an array argument of a kernel is while a launch runs: the bytes of an
object of its stream on the `host`'s side and on the `core`'s side, which may
differ, the `transfers` of a round, and the `tile` that holds it (`:core` or
`:memory`).
"""
struct Placement
    host::Int
    core::Int
    transfers::Int
    tile::Symbol
end

"""
    IRON.StageChoice(calls, between = NPUArray[]; placement, seconds, prepare, packed, more)

One way to run a stage: the `calls` of tile kernels in the order they run, and
the arrays `between` them, which every run makes anew. `seconds` is the
operation's own estimate, a number or a function `seconds(design)` of the
[`IRON.LaunchDesign`](@ref) of the launch that the planner tries: by default
[`IRON.stream_time`](@ref) of the arrays of the calls. `placement` has an
[`IRON.Placement`](@ref) for every array argument, or is `nothing` where the
kernel's own layout says it. `prepare(arrays, numbers)` is a step on the host
before every run, with the arrays `packed` that it fills. `more` is whatever
else the operation needs to know of its choice; the planner does not read it.
"""
struct StageChoice
    calls::Vector{TileCall}
    between::Vector{NPUArray}
    placement::Any
    seconds::Any
    prepare::Any
    packed::Vector{NPUArray}
    more::Any
end
function StageChoice(
        calls::Vector{TileCall}, between::Vector{NPUArray} = NPUArray[];
        placement = nothing, seconds = default_seconds(calls), prepare = nothing, packed::Vector{NPUArray} = NPUArray[], more = nothing,
    )
    return StageChoice(calls, between, placement, seconds, prepare, packed, more)
end

# The estimate of calls of which nothing else is known.
function default_seconds(calls::Vector{TileCall})
    bytes(a::NPUArray) = sizeof(eltype(a)) * length(a)
    total = 0.0
    for call in calls
        arrays = array_arguments(call)
        isempty(arrays) && continue
        total += stream_time(sum(bytes, arrays[2:end]; init = 0), bytes(arrays[1]), prod(call.grid))
    end
    return total
end

"""
    IRON.Asked(; bytes, common, alone, shared)

What the planner asks of every stage of a launch that it tries: tiles of at
most `bytes` on a core's own stream, a value `common` that the stages of one
operation are to have in common (an entry of [`IRON.common`](@ref), or
`nothing`), whether the stage is `alone` in its launch, and the tiles of a
`shared` design. An operation may ignore any of it; the planner checks what
it gets.
"""
Base.@kwdef struct Asked
    bytes::Int = typemax(Int)
    common::Any = nothing
    alone::Bool = true
    shared::Any = nothing
end
function Base.show(io::IO, asked::Asked)
    print(io, asked.bytes == typemax(Int) ? "tiles of any size" : "tiles of at most $(asked.bytes) bytes")
    asked.common === nothing || print(io, ", in common: ", asked.common)
    print(io, asked.alone ? ", alone in its launch" : ", with other stages")
    asked.shared === nothing || print(io, ", on a shared design")
    return nothing
end

"""
    IRON.LaunchDesign(choices)

What the planner knows of a launch that it tries when it asks for the time of
a stage: the choices of all its stages.
"""
struct LaunchDesign
    choices::Vector{StageChoice}
end

"""
    IRON.seconds(choice, design) -> Float64

The estimate of `choice` as a stage of the launch `design`.
"""
seconds(choice::StageChoice, design::LaunchDesign) =
    Float64(choice.seconds isa Number ? choice.seconds : choice.seconds(design))

"""
    IRON.common(O, stages, calls) -> Vector

What the stages of operations of the type `O` in one launch could have in
common, each entry a value that the planner hands back to them as
`asked.common` and costs: `stages` are all of them, `(destination, operation,
function)` each, and `calls` their choices so far. Empty by default.
"""
common(@nospecialize(O::Type), stages, calls) = Any[]

"""
    IRON.choices(op, dest, f, asked) -> Vector{StageChoice}

The ways to run the stage `dest = f(op)`, in the order that the operation
prefers them: `f` is the function of the stage ([`IRON.StageFunction`](@ref)),
and `asked` what the planner asks ([`IRON.Asked`](@ref)). An empty vector says
that the operation has no kernel for this stage, which is an error.

The default is one choice: the kernel of [`IRON.kernel`](@ref) with the tiles
and the grid that it has by default (`nt.default_tiles`, `nt.default_grid`),
followed by a stage over the elements if the kernel takes no function (see
[`IRON.applies_function`](@ref)).
"""
function choices(op::Operation, dest::NPUArray, f::StageFunction, asked::Asked)
    given = operands(op)
    applies_function(op) && return StageChoice[StageChoice(TileCall[tile_call(kernel(op), (dest, given..., f))])]
    f isa StageFunction{Result} && return StageChoice[StageChoice(TileCall[tile_call(kernel(op), (dest, given...))])]
    ndims(dest) == 2 || error("IRON: the expression around an operation whose kernel takes no function is one over matrices")
    result = _npu_empty(eltype(op), size(op))
    calls = TileCall[tile_call(kernel(op), (result, given...)), tile_call(elementwise!, (dest, result, f))]
    return StageChoice[StageChoice(calls, NPUArray[result])]
end
# A broadcast without an operation, over the array `first` of the size of its result.
function choices(first::NPUArray, dest::NPUArray, f::StageFunction, asked::Asked)
    ndims(dest) == 2 || error("IRON: a broadcast over `NPUArray`s without an operation is one over matrices")
    return StageChoice[StageChoice(TileCall[tile_call(elementwise!, (dest, first, f))])]
end

# What a stage is for a message.
stage_name(op::Operation) = "`$(nameof(typeof(op)))`"
stage_name(::NPUArray) = "a broadcast without an operation"

"""
    stage_choices(dest, x, asked) -> Vector{StageChoice}

The choices of the stage `dest = x` (see [`IRON.choices`](@ref)), of which
there is one at least.
"""
function stage_choices(dest::NPUArray, @nospecialize(x), asked::Asked = Asked())
    op = operation_of(x)
    R = runtime_numbers(op)
    (op === nothing || size(dest) == size(op)) || throw(
        DimensionMismatch("the operation has the size $(size(op)) and its destination $(size(dest))")
    )
    leaves = StageLeaves(op, op === nothing, Float32[], NPUArray[])
    tree = call_tree!(leaves, x, false, R, size(dest))
    O = x isa Broadcast.Broadcasted ? Broadcast.combine_eltypes(x.f, x.args) : eltype(x)
    O === eltype(dest) || (tree = Call{Type{eltype(dest)}, Tuple{tree}})
    f = StageFunction{tree}(Tuple(leaves.numbers), Tuple(leaves.arrays))
    of = op === nothing ? leaves.result : op
    of isa Union{NPUArray, Operation} || error("IRON: this broadcast has no `NPUArray` of the size of its result, $(join(size(dest), " x "))")
    given = of isa NPUArray ? Any[of] : Any[operands(of)...]
    in_place(dest, of, leaves) === :spare && throw(ReadsDestination())
    found = choices(of, dest, f, asked)::Vector{StageChoice}
    isempty(found) && error("IRON: $(stage_name(of)) has no kernel for this stage (asked for $asked)")
    return found
end

# The stage reads the buffer that it stores into, and not each element for
# itself alone: `plan_list` gives it another array to store into.
struct ReadsDestination <: Exception end
Base.showerror(io::IO, ::ReadsDestination) = print(
    io, "IRON: the destination of this stage is one of the arrays that it reads, and its kernel cannot store where it reads",
)

# How the stage `dest = f(of)` with the arrays of `leaves` stores into `dest`:
# `:apart` from all that it reads, `:same` for a broadcast without an operation
# that reads `dest` itself, where every element needs only its own place, or
# by way of a `:spare` array: an operation reads it, whose kernel may read an
# element after its place was stored, or it is read as an array of another
# size on the buffer.
function in_place(dest::NPUArray, of, leaves::StageLeaves)
    given = of isa NPUArray ? NPUArray[of] : NPUArray[a for a in operands(of) if a isa NPUArray]
    read = NPUArray[a for a in NPUArray[given; leaves.arrays] if same_buffer(a, dest)]
    isempty(read) && return :apart
    return (of isa NPUArray && all(a -> same_place(a, dest), read)) ? :same : :spare
end

# The stage `dest = x` as the stages of a launch: itself, or, if it reads what
# it stores into in another order (see `in_place`), a stage into an array
# `spare` that every run makes anew and one that copies that into `dest`.
function stage_steps(dest::NPUArray, @nospecialize(x), alone::Bool)
    try
        return Any[(dest, x, first(stage_choices(dest, x, Asked(; alone))))], nothing
    catch e
        e isa ReadsDestination || rethrow()
    end
    spare = getfield(dest, :shared).bo === nothing ? typeof(dest)(nothing, similar(getfield(dest, :data))) : _npu_empty(eltype(dest), size(dest))
    copy = Broadcast.instantiate(Broadcast.broadcasted(identity, spare))
    asked = Asked(; alone = false)
    return Any[(spare, x, first(stage_choices(spare, x, asked))), (dest, copy, first(stage_choices(dest, copy, asked)))], spare
end

"""
    plan_list(stages, before) -> Vector{PlannedLaunch}

The launches of `stages`, each a `(destination, expression)` without a planner
of its own: for every stage the first of its choices. `before` numbers of
the list precede those of `stages`. They are one launch, unless an array of a
stage overlaps one of the stages before it (see [`IRON.may_overlap`](@ref)):
that stage begins another launch. Arrays that are the same place are one
array of a launch (see [`IRON.same_place`](@ref)).
"""
function plan_list(stages, before::Int)
    planned = PlannedLaunch[]
    arrays, fresh, tile_stages, floats = NPUArray[], Int[], TileStage[], Int[]
    checks = Tuple{Vector{Int}, Int}[]
    for (dest, x) in stages
        steps, spare = stage_steps(dest, x, length(stages) == 1)
        mine = NPUArray[a for (_, _, choice) in steps for call in choice.calls for a in array_arguments(call)]
        if any(a -> any(b -> may_overlap(a, b), arrays), mine)
            # An array of this stage overlaps one of the launch: what the
            # launch stores is in the buffer when it has ended.
            push!(planned, PlannedLaunch(tile_stages, arrays, fresh, floats, checks, false, nothing))
            arrays, fresh, tile_stages, floats = NPUArray[], Int[], TileStage[], Int[]
            checks = Tuple{Vector{Int}, Int}[]
        end
        any(a -> any(b -> may_overlap(a, b), mine), mine) && error(
            "IRON: this stage takes two arrays of one buffer that have different sizes or element types, \
            $(join(unique!(String[string(eltype(a), " ", join(size(a), " x ")) for a in mine if any(b -> may_overlap(a, b), mine)]), " and ")): \
            a launch cannot hold both. Store into an array of another buffer"
        )
        position(a) = array_place!(arrays, a)
        reads, between, stored = Int[], Int[], 0
        spare === nothing || push!(between, position(spare))
        for (_, part, choice) in steps
            taken = before
            for call in choice.calls
                places = Int[position(a) for a in array_arguments(call)]
                push!(tile_stages, TileStage(analyzed(call), call.grid, integer_values(call), places))
                append!(reads, places[2:end])
                stored = places[1]
                numbers = float_values(TileCall[call])
                append!(floats, before .+ eachindex(numbers))
                before += length(numbers)
            end
            before - taken == length(stage_numbers(part)) || error(
                "IRON: the kernel of this stage takes $(before - taken) `Float32` numbers and its expression has \
                $(length(stage_numbers(part))): a `Float32` field of an operation is not passed to a kernel yet"
            )
            append!(between, Int[position(a) for a in choice.between])
        end
        append!(fresh, between)
        push!(checks, (setdiff(reads, between), stored))
    end
    push!(planned, PlannedLaunch(tile_stages, arrays, fresh, floats, checks, false, nothing))
    return planned
end

"""
    unmade_launch(e::KernelError, stages) -> KernelError

The error of a launch of `stages` that could not be made for the reason `e`:
it names what was tried, the kernel and the grid of every stage. Each stage
had one choice, with the tiles that its kernel has by default.
"""
function unmade_launch(e::KernelError, stages::Vector{TileStage})
    tried = join(("`$(written_kernel(s.kernel.f))` on a grid of $(join(s.grid, " x "))" for s in stages), ", then ")
    return KernelError(string(e.msg, "\nTried as one launch, with the tiles that each kernel has by default: ", tried), e.at)
end
