# The list that the stages of `@fuse` are written to, and what is kept for a
# list.
#
# A stage is one store of an expression over an operation: `dest = f(op)`. What
# a stage is, is the type of its expression and of its destination. A store
# writes the stage's type, the sizes of its arrays and its compiled numbers to
# a list (`Recorder`), and nothing else: no `Statement`, no trace, no table
# lookup for each. When the function ends, or the host reads an array, the list
# is compared with that of the call before, and the launches that were made
# for it run. A list that was not seen before makes its launches:
# `ready_launches` of the stages, which `src/fuse/stages.jl` makes of the list
# in the same way for any list.
#
#     make_entry(recorder)              once per list
#     record_stage!, run_entry!         every call
#
# The pass over typed code (`src/fuse/program.jl`, `IRON.FUSE_PASS`) writes the
# stages of a fused function to the list: its code holds the stores and
# nothing of the lazy objects. An operation that is stored outside of a fused
# function is a list of one stage (`store_stage!`).

"""
    IRON.LISTS_ONLY

For tests without a device: with a vector here, the stages of a fused function
or of a store are written to their list and the list is added to the vector
as its stages, `(destination, expression)` each, where its launches would be
made and run. New arrays are then arrays of the host.
"""
const LISTS_ONLY = Ref{Union{Nothing, Vector{Any}}}(nothing)

# A new array for the result of a stage.
@inline fresh_array(::Type{T}, dims::Dims{N}) where {T, N} =
    LISTS_ONLY[] === nothing ? _npu_empty(T, dims)::NPUArray{T, N} : NPUArray{T, N}(nothing, Array{T}(undef, dims))

# --- the stores of stages -------------------------------------------------------------------

struct OperationStyle{N} <: Broadcast.AbstractArrayStyle{N} end
OperationStyle{M}(::Val{N}) where {M, N} = OperationStyle{N}()
Broadcast.BroadcastStyle(::Type{<:Operation{T, N}}) where {T, N} = OperationStyle{N}()
Broadcast.BroadcastStyle(::OperationStyle{N}, ::NPUArrayStyle{M}) where {N, M} = OperationStyle{max(N, M)}()

const OperationBroadcast = Broadcast.Broadcasted{<:OperationStyle}

function Base.copy(bc::OperationBroadcast)
    O = Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(O) || error("IRON: the element type of this broadcast expression is not concrete ($O)")
    return store_stage!(fresh_array(O, map(length, axes(bc))), bc)
end
Base.copyto!(dest::NPUArray, bc::OperationBroadcast) = store_stage!(dest, bc)
Base.copy(op::Operation{T}) where {T} = store_stage!(fresh_array(T, size(op)), op)

# A broadcast over `NPUArray`s without an operation: a stage of the function it
# is in, and an error outside of one, as it is on the queue.
function plain_broadcast(bc::Broadcast.Broadcasted)
    r = recorder()
    r === nothing && unfused_broadcast()
    O = Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(O) || error("IRON: the element type of this broadcast expression is not concrete ($O)")
    return record_stage!(r, fresh_array(O, map(length, axes(bc))), bc)
end
plain_broadcast!(dest, bc::Broadcast.Broadcasted) = (dest isa NPUArray && recorded_stage!(dest, bc)) ? dest : unfused_broadcast()

# --- what a call writes --------------------------------------------------------------------

mutable struct Recorder
    # How many `@fuse` functions on this path are being run by the task.
    depth::Int
    # Set while the launches of a list are made or run: stores are not recorded then.
    busy::Bool
    # For every stage, `Tuple{typeof(dest), typeof(expression), R}`, with `R` the
    # type of its run-time numbers (see `IRON.runtime_numbers`).
    const kinds::Vector{Any}
    # The line of the fused function that each stage is on, or an empty name.
    const lines::Vector{Symbol}
    # The sizes of the arrays and the compiled numbers, stage by stage.
    const ints::Vector{Int}
    n::Int
    # The arrays in the order the stages name them, and the run-time numbers.
    const arrays::Vector{NPUArray}
    const floats::Vector{Float32}
    const buffers::Vector{UInt}
    # The expressions of whole arrays (`Unevaluated`) of the stage that is
    # being written: one that occurs again is written as its number.
    const shared::Vector{Any}
    program::Any
    # The arrays that the fused functions of the task keep between calls, by
    # function, and those of the one that runs (see `src/fuse/program.jl`).
    const keeps::IdDict{Any, Any}
    kept::Any
    # Which part of the function's stages this is: the host reads between parts.
    segment::Int
    # The kept arrays of the fused functions that were called for the list
    # that is open (see `run_nested`).
    const nested::Vector{Any}
end
Recorder() = Recorder(0, false, Any[], Symbol[], Vector{Int}(undef, 256), 0, NPUArray[], Float32[], UInt[], Any[], nothing, IdDict{Any, Any}(), nothing, 0, Any[])

const RECORDER_KEY = :IRON_fuse_recorder
# The number of tasks that run a function on this path. While it is 0, the
# hooks in the stores and in `flush!` cost one load.
const RECORDING = Threads.Atomic{Int}(0)

@inline function recorder()
    RECORDING[] == 0 && return nothing
    r = get(task_local_storage(), RECORDER_KEY, nothing)::Union{Nothing, Recorder}
    (r === nothing || r.depth == 0 || r.busy) && return nothing
    return r
end

@inline function record_int!(r::Recorder, x::Int)
    n = r.n + 1
    n <= length(r.ints) || resize!(r.ints, 2 * length(r.ints))
    @inbounds r.ints[n] = x
    r.n = n
    return nothing
end
@inline record_dims!(r::Recorder, ::Tuple{}) = nothing
@inline record_dims!(r::Recorder, d::Tuple) = (record_int!(r, d[1]); record_dims!(r, Base.tail(d)))

@inline function record_array!(r::Recorder, a::NPUArray)
    push!(r.arrays, a)
    return record_dims!(r, size(a.data))
end

@inline number_bits(x::Union{Int64, UInt64, Float64}) = reinterpret(Int, x)
@inline number_bits(x::Union{Int32, UInt32, Float32}) = Int(reinterpret(Int32, x))
@inline number_bits(x::Union{Int16, UInt16, BFloat16}) = Int(reinterpret(Int16, x))
@inline number_bits(x::Union{Int8, UInt8, Bool}) = Int(x)
number_bits(x) = error("IRON: a $(typeof(x)) cannot be a number in the expression of a stage")
number_from(::Type{T}, bits::Int) where {T <: Union{Int64, UInt64, Float64}} = reinterpret(T, bits)
number_from(::Type{T}, bits::Int) where {T <: Union{Int32, UInt32, Float32}} = reinterpret(T, Int32(bits))
number_from(::Type{T}, bits::Int) where {T <: Union{Int16, UInt16, BFloat16}} = reinterpret(T, Int16(bits))
number_from(::Type{T}, bits::Int) where {T <: Union{Int8, UInt8, Bool}} = T(bits)

# Write the leaves of the expression `x`: arrays, their sizes, and numbers.
# The numbers that a launch passes when it runs are those of `stage_numbers!`,
# in its order; every other number is part of the key of the list.
@inline record_tree!(r::Recorder, x::NPUArray, compiled::Bool, ::Type{R}) where {R} = record_array!(r, x)
@inline function record_tree!(r::Recorder, x::Vector{<:NPUArray}, compiled::Bool, ::Type{R}) where {R}
    record_int!(r, length(x))
    for a in x
        record_array!(r, a)
    end
    return nothing
end
@inline record_tree!(r::Recorder, x::Type, compiled::Bool, ::Type{R}) where {R} = nothing
@inline record_tree!(r::Recorder, x::Base.RefValue, compiled::Bool, ::Type{R}) where {R} = record_tree!(r, x[], compiled, R)
@inline function record_tree!(r::Recorder, x::Number, compiled::Bool, ::Type{R}) where {R}
    (!compiled && x isa R) ? push!(r.floats, launch_number(r, x)) : record_int!(r, number_bits(x))
    return nothing
end
# The number `x` of a stage as a launch passes it (see `sent_number`): an
# `Int32` by its bits. Another integer that no `Float32` equals would reach
# the cores as another number.
@inline launch_number(r::Recorder, x) = sent_number(x)
@inline launch_number(r::Recorder, x::Int32) = sent_number(x)
@inline function launch_number(r::Recorder, x::Integer)
    y = Float32(x)
    y == x || inexact_number(x, isempty(r.lines) ? Symbol("") : last(r.lines))
    return y
end
@noinline inexact_number(x, line::Symbol) = throw(
    ArgumentError(
        "IRON: the number $x of the stage$(line === Symbol("") ? "" : " at $line") is passed to the cores when the stage \
        runs, as a `Float32`, and no `Float32` equals it: such an integer is one of up to 2^24, an `Int32`, or a constant \
        of the code"
    )
)
@inline function record_tree!(r::Recorder, bc::Broadcast.Broadcasted, compiled::Bool, ::Type{R}) where {R}
    record_tree!(r, bc.f, true, R)
    return record_arguments!(r, bc.f, 1, R, bc.args...)
end
@inline record_arguments!(r::Recorder, f, i::Int, ::Type{R}) where {R} = nothing
@inline function record_arguments!(r::Recorder, f::F, i::Int, ::Type{R}, x, rest::Vararg{Any, N}) where {F, R, N}
    record_tree!(r, x, is_compiled(f, i), R)
    return record_arguments!(r, f, i + 1, R, rest...)
end
# An expression of a whole array, such as the argument of a `softmax`, occurs
# in what the function of columns makes of it as often as that uses it. It is
# one value, computed once and with its numbers passed once: where it occurs
# again, only which one it is is written, which is part of the key of the list.
@inline function record_tree!(r::Recorder, x::Unevaluated, compiled::Bool, ::Type{R}) where {R}
    k = findfirst(y -> y === x, r.shared)
    k === nothing || return record_int!(r, k)
    record_int!(r, 0)
    push!(r.shared, x)
    return record_tree!(r, x.broadcast, true, R)
end
# An operation, and any other struct: its fields.
@inline function record_tree!(r::Recorder, x::T, compiled::Bool, ::Type{R}) where {T, R}
    (isstructtype(T) && !ismutabletype(T)) || error("IRON: a $T cannot be part of the expression of a stage")
    return record_fields!(r, x, R, Val(fieldcount(T)))
end
@inline record_fields!(r::Recorder, x, ::Type{R}, ::Val{N}) where {R, N} =
    (ntuple(i -> record_tree!(r, getfield(x, i), true, R), Val(N)); nothing)

# The stage `dest = x`, where `x` is an operation or an expression (see `src/fuse/stages.jl`).
@inline function record_stage!(r::Recorder, dest::NPUArray, x, line::Symbol = Symbol(""))
    R = runtime_numbers(operation_of(x))
    push!(r.kinds, Tuple{typeof(dest), typeof(x), R})
    push!(r.lines, line)
    empty!(r.shared)
    record_tree!(r, x, false, R)
    record_array!(r, dest)
    # Until the list is launched, only this task finds in the buffer what
    # the stage stores (see `check_pending`).
    buffer_state(dest).pending = r
    return dest
end

# The array `a` is used while the list `pending` holds a stage that is to
# store into its buffer.
@noinline function pending_use(a, pending)
    r = get(task_local_storage(), RECORDER_KEY, nothing)
    if r === pending
        # The task's own list: launched now, unless that is what uses the array.
        (r::Recorder).busy || flush_recorded!(r)
        return nothing
    end
    return error(
        "IRON: this $(summary(a)) is used by a task while a fused function that another task runs has \
        collected a stage that is to store into it and has not run yet. A function under `@fuse` runs \
        what it collected when it returns or when its own task reads an array on the host, so a task \
        that it starts, or hands the array to, would find the old contents. Call `IRON.synchronize()` \
        in the function before the other task uses the array, or start the task outside of it"
    )
end

# The hook in the stores of products: whether the stage was recorded.
@inline function recorded_stage!(dest::NPUArray, x)
    r = recorder()
    r === nothing && return false
    record_stage!(r, dest, x)
    return true
end

function store_stage!(dest::NPUArray, x)
    r = recorder()
    # Outside a function on this path, the stage is a launch of its own, after
    # what the queue holds.
    if r === nothing
        flush!()
        return lone_stage(store_stage!, dest, x)
    end
    return record_stage!(r, dest, x)
end

# --- reading a list back -------------------------------------------------------------------

mutable struct Cursor
    const r::Recorder
    int::Int
    array::Int
    float::Int
    # The expressions of whole arrays of the stage that is being read.
    const shared::Vector{Any}
end
next_int!(c::Cursor) = c.r.ints[c.int += 1]
next_float!(c::Cursor) = c.r.floats[c.float += 1]
function next_array!(c::Cursor, ::Type{A}) where {A <: NPUArray}
    a = c.r.arrays[c.array += 1]::A
    c.int += ndims(a)
    return a
end

# The object of type `T` that `record_tree!` wrote the leaves of.
rebuilt(::Type{A}, c::Cursor, compiled::Bool, @nospecialize(R)) where {A <: NPUArray} = next_array!(c, A)
rebuilt(::Type{Vector{A}}, c::Cursor, compiled::Bool, @nospecialize(R)) where {A <: NPUArray} = A[next_array!(c, A) for _ in 1:next_int!(c)]
rebuilt(::Type{Type{T}}, c::Cursor, compiled::Bool, @nospecialize(R)) where {T} = T
rebuilt(::Type{Base.RefValue{T}}, c::Cursor, compiled::Bool, @nospecialize(R)) where {T} = Ref{T}(rebuilt(T, c, compiled, R))
rebuilt(::Type{T}, c::Cursor, compiled::Bool, @nospecialize(R)) where {T <: Tuple} =
    Tuple(Any[rebuilt(P, c, true, R) for P in T.parameters])::T
function rebuilt(::Type{T}, c::Cursor, compiled::Bool, @nospecialize(R)) where {T <: Number}
    (!compiled && T <: R) || return number_from(T, next_int!(c))
    return received_number(T, next_float!(c))
end
# The number of type `T` that a launch passes as `x` (see `sent_number`).
received_number(::Type{Int32}, x::Float32) = reinterpret(Int32, x)
received_number(::Type{T}, x::Float32) where {T <: Number} = T <: Integer ? unsafe_trunc(T, x) : T(x)
function rebuilt(::Type{Broadcast.Broadcasted{Style, Axes, F, Args}}, c::Cursor, compiled::Bool, @nospecialize(R)) where {Style, Axes, F, Args}
    f = rebuilt(F, c, true, R)
    args = Tuple(Any[rebuilt(A, c, is_compiled(f, i), R) for (i, A) in enumerate(Args.parameters)])
    bc = Broadcast.Broadcasted{Style}(f, args)
    return Axes === Nothing ? bc : Broadcast.instantiate(bc)
end
# The same object where the expression occurred again: the planner of products
# knows an expression that it has seen by the object.
function rebuilt(::Type{U}, c::Cursor, compiled::Bool, @nospecialize(R)) where {B, U <: Unevaluated{<:Any, <:Any, B}}
    k = next_int!(c)
    k == 0 || return c.shared[k]::U
    # Numbered as they were written: before what they are made of.
    i = length(push!(c.shared, nothing))
    return c.shared[i] = U(rebuilt(B, c, true, R))
end
function rebuilt(::Type{T}, c::Cursor, compiled::Bool, @nospecialize(R)) where {T}
    Base.issingletontype(T) && return T.instance
    (isconcretetype(T) && isstructtype(T) && !ismutabletype(T)) || error("IRON: a $T cannot be part of the expression of a stage")
    fields = Any[rebuilt(fieldtype(T, i), c, true, R) for i in 1:fieldcount(T)]
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, fields, length(fields))::T
end

# --- the launches of a list ----------------------------------------------------------------

# One launch of a list: what runs (see `IRON.ReadyLaunch`), and which of the
# recorder's arrays and numbers it takes. An array of `given` is the recorder's
# at its position, or with 0 the launch's own, or with -1 a new one every run.
struct EntryLaunch
    launch::TileLaunch
    lock::ReentrantLock
    positions::Vector{Int}
    float_positions::Vector{Int}
    given::Vector{NPUArray}
    floats::Vector{Float32}
    checks::Vector{Tuple{Vector{Int}, Int}}
    prepare::Any
end
function EntryLaunch(l::ReadyLaunch, r::Recorder)
    positions = Int[something(findfirst(b -> b === a, r.arrays), 0) for a in l.arrays]
    positions[l.fresh] .= -1
    return EntryLaunch(
        l.launch, l.lock, positions, l.floats, copy(l.arrays), Vector{Float32}(undef, length(l.floats)), l.checks, l.prepare,
    )
end

# How often the plans of the session were forgotten (see `empty_plans!`): the
# lists of launches made before are then made again.
const FORGOTTEN = Threads.Atomic{Int}(0)
forget_lists!() = (Threads.atomic_add!(FORGOTTEN, 1); nothing)

struct Entry
    world::UInt
    forgotten::Int
    kinds::Vector{Any}
    ints::Vector{Int}
    # `nothing` if the stages do not run on this path: the queue runs them.
    launches::Union{Nothing, Vector{EntryLaunch}}
end

mutable struct FusedProgram
    const lock::ReentrantLock
    # The entry of the call before, for every part of the function.
    const last::Vector{Entry}
    const entries::Dict{UInt, Vector{Entry}}
end
FusedProgram() = FusedProgram(ReentrantLock(), Entry[], Dict{UInt, Vector{Entry}}())

# The lists of the stages that are stored outside of a fused function, one each.
const LONE_STAGES = FusedProgram()

function is_entry_of(e::Entry, r::Recorder, world::UInt)
    (e.world == world && e.forgotten == FORGOTTEN[] && length(e.ints) == r.n && length(e.kinds) == length(r.kinds)) || return false
    @inbounds for i in eachindex(e.kinds)
        e.kinds[i] === r.kinds[i] || return false
    end
    @inbounds for i in 1:r.n
        e.ints[i] == r.ints[i] || return false
    end
    return true
end

function list_hash(r::Recorder)
    h = hash(length(r.kinds))
    @inbounds for i in 1:r.n
        h = hash(r.ints[i], h)
    end
    return h
end

# Add to the list which arrays are the same, and which share a buffer.
function record_arrays!(r::Recorder)
    arrays, keys = r.arrays, empty!(r.buffers)
    for a in arrays
        push!(keys, buffer_key(a))
    end
    @inbounds for j in eachindex(arrays)
        same, buffer = j, j
        for i in 1:(j - 1)
            if arrays[i] === arrays[j]
                same = buffer = i
                break
            elseif buffer == j && keys[i] == keys[j]
                buffer = i
            end
        end
        record_int!(r, same)
        record_int!(r, buffer)
    end
    return nothing
end

function reset!(r::Recorder)
    # No stage of the list is pending any more: launched, failed or dropped.
    for a in r.arrays
        st = buffer_state(a)
        st.pending === r && (st.pending = nothing)
    end
    empty!(r.kinds)
    empty!(r.lines)
    empty!(r.arrays)
    empty!(r.floats)
    r.n = 0
    return nothing
end

# What the calls of this path passed to `run_launch`, if a vector is set: for checks.
const TRANSFORM_LOG = Ref{Union{Nothing, Vector{Any}}}(nothing)

"""
    flush_recorded!(r)

Run the stages that `r` holds: the launches of their list.
"""
function flush_recorded!(r::Recorder)
    isempty(r.kinds) && return nothing
    program = r.program::FusedProgram
    segment = (r.segment += 1)
    record_arrays!(r)
    world = Base.get_world_counter()
    r.busy = true
    try
        # None of the arrays waits for a stage of another task's list.
        for a in r.arrays
            pending = buffer_state(a).pending
            (pending === nothing || pending === r) || pending_use(a, pending)
        end
        entry = @lock program.lock begin
            found = segment <= length(program.last) ? program.last[segment] : nothing
            if found === nothing || !is_entry_of(found, r, world)
                known = get!(() -> Entry[], program.entries, list_hash(r))
                # A method defined since makes the launches again, and so do
                # plans that were forgotten.
                filter!(e -> e.world == world && e.forgotten == FORGOTTEN[], known)
                index = findfirst(e -> is_entry_of(e, r, world), known)
                found = index === nothing ? nothing : known[index]
                if found === nothing
                    found = make_entry(r, world)
                    push!(known, found)
                end
                segment <= length(program.last) ? (program.last[segment] = found) : push!(program.last, found)
            end
            found
        end
        entry.launches === nothing ? run_queued!(r) : run_entry!(entry, r)
    catch err
        # As a run of statements that fails: what it was to store has no
        # defined contents.
        failed = try
            recorded_stages(r)
        catch
            ()
        end
        for (dest, _) in failed
            dest.undefined === nothing && (
                dest.undefined = "the stage that was to store into it did not complete, as the run of stages it is in \
                    failed with: " * sprint(showerror, err)
            )
        end
        rethrow()
    finally
        reset!(r)
        r.busy = false
        release_kept!(r)
    end
    return nothing
end

function run_entry!(entry::Entry, r::Recorder)
    only = LISTS_ONLY[]
    if only !== nothing
        stages = recorded_stages(r)
        foreach(((dest, _),) -> dest.undefined = nothing, stages)
        push!(only, stages)
        return nothing
    end
    log = TRANSFORM_LOG[]
    for l in entry.launches::Vector{EntryLaunch}
        @lock l.lock begin
            given, floats = l.given, l.floats
            @inbounds for (i, q) in enumerate(l.positions)
                q > 0 ? (given[i] = r.arrays[q]) : q < 0 && (given[i] = fresh_array(eltype(given[i]), size(given[i])))
            end
            @inbounds for (i, q) in enumerate(l.float_positions)
                floats[i] = r.floats[q]
            end
            l.prepare === nothing || l.prepare(given, r.floats)
            for (reads, dest) in l.checks
                for q in reads
                    check_defined(given[q])
                end
                given[dest].undefined = nothing
            end
            log === nothing || push!(log, (l.launch, copy(given), copy(floats), copy(l.checks)))
            run_launch(l.launch, given, floats; whole_stores = true)
        end
    end
    return nothing
end

# The stages of `r` as their objects: `(dest, expression)` each.
function recorded_stages(r::Recorder)
    c = Cursor(r, 0, 0, 0, Any[])
    return map(r.kinds) do kind
        D, X, R = kind.parameters
        empty!(c.shared)
        x = rebuilt(X, c, false, R)
        (next_array!(c, D), x)
    end
end

# Run the stages of `r` that have no launches here.
run_queued!(r::Recorder) = run_unplanned!(recorded_stages(r))

# The launches of the list that `r` holds.
function make_entry(r::Recorder, world::UInt)
    # Read first: plans that are forgotten while these are made make them old.
    forgotten = FORGOTTEN[]
    LISTS_ONLY[] === nothing || return Entry(world, forgotten, copy(r.kinds), r.ints[1:r.n], EntryLaunch[])
    launches = try
        ready_launches(recorded_stages(r))
    catch e
        rethrow(at_lines(e, r.lines))
    end
    launches === nothing && (Threads.atomic_add!(FALLBACKS, 1))
    return Entry(world, forgotten, copy(r.kinds), r.ints[1:r.n], launches === nothing ? nothing : EntryLaunch[EntryLaunch(l, r) for l in launches])
end

# The error `e` of planning the stages of the lines `lines` with those lines
# in its message, for the kinds of errors that planning throws.
function at_lines(e, lines::Vector{Symbol})
    named = unique!(String[string(l) for l in lines if l !== Symbol("")])
    (isempty(named) || !(e isa Union{ErrorException, KernelError, ProgramError, DimensionMismatch, ArgumentError})) && return e
    where = length(named) == 1 ? "the stage at $(only(named))" : "the stages at $(join(named, ", "))"
    return typeof(e)(string(e.msg, "\nThis is an error of planning $where of a fused function"))
end

# How many lists had no launches of tile kernels and ran as their planners run them otherwise.
const FALLBACKS = Threads.Atomic{Int}(0)

# --- a call --------------------------------------------------------------------------------

# Run `f(args...)`, a store of one stage outside of a fused function, with the
# stage written to the task's list, which runs when `f` returns.
function lone_stage(f::F, args::Vararg{Any, N}) where {F, N}
    storage = task_local_storage()
    r = get!(Recorder, storage, RECORDER_KEY)::Recorder
    r.depth > 0 && return f(args...)
    r.program, r.segment, r.depth = LONE_STAGES, 0, 1
    Threads.atomic_add!(RECORDING, 1)
    try
        result = f(args...)
        flush_recorded!(r)
        return result
    catch
        abandon_recorded!(r)
        rethrow()
    finally
        r.depth = 0
        reset!(r)
        Threads.atomic_sub!(RECORDING, 1)
    end
end

# Mark what the stages that `r` holds were to store as without defined contents.
function abandon_recorded!(r::Recorder)
    r.busy && return nothing
    stages = try
        recorded_stages(r)
    catch
        return nothing
    end
    for (dest, _) in stages
        dest.undefined = "the stage that was to store into it was not run, as the `@fuse` \
            function it is in threw an error first"
    end
    return nothing
end

# The hook in `flush!`: the host is about to read or write an array.
@inline function flush_compiled!()
    r = recorder()
    r === nothing || flush_recorded!(r)
    return nothing
end
