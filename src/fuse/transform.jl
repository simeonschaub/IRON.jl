# The list that the stages of `@fuse` are written to, and what is kept for a
# list.
#
# A stage is one store of an expression over an operation: `dest = f(op)`. What
# a stage is, is the type of its expression and of its destination. A store
# writes the stage's type, the sizes of its arrays and its compiled numbers to
# a list (`Recorder`), and nothing else: no `Statement`, no trace, no table
# lookup for each. When the function ends, the list
# is compared with that of the call before, and the launches that were made
# for it run. A list that was not seen before makes its launches:
# `ready_launches` of the stages, which `src/fuse/stages.jl` makes of the list
# in the same way for any list.
#
#     make_entry(recorder)              once per list
#     record_stage!, run_entry!         every call
#
# The pass over typed code (`src/fuse/pass.jl`) writes the
# stages of a fused function to the list: its code holds the stores and
# nothing of the lazy objects. An operation that is stored outside of a fused
# function is a list of one stage (`store_stage!`).

"""
    IRON.stage_lists(f, args...) -> Vector{Any}

Call `f(args...)` without launching anything, and return the lists that its fused
functions and stores make, each as its stages, `(destination, expression)`. It
needs no device: new arrays are arrays of the host. Nothing is stored into any
array, and one that could not be read before cannot be read after.

In the dry run of an [`IRON.SharedDesign`](@ref) the lists are those of the dry run,
which records them for the design, and the result is empty.
"""
function stage_lists(f, args...)
    lists = StageLists()
    scope = SCOPE[].instead isa DryRun ? SCOPE[] : LaunchScope(SCOPE[]; instead = lists)
    Base.ScopedValues.with(() -> f(args...), SCOPE => scope)
    return lists.lists
end

"""
    IRON.statements_of(f, args...) -> Vector{Statement}

The [`Statement`](@ref)s of the products and convolutions that `f(args...)`
computes, which is called as by [`stage_lists`](@ref): nothing is launched, and
no device is needed.
"""
statements_of(f, args...) = Statement[
    stage_statement(dest, x) for stages in stage_lists(f, args...) for (dest, x) in stages if stage_planner(x) isa ProductPlanner
]

# Whether stages that store into `dests` and compute with `arrays`, those
# included, compute nothing: all of `dests` are without elements, and the
# stages are then no launch, as Julia computes nothing for them. An array
# without elements among stages that store elements is an error: a product of
# matrices without columns to multiply is all zeros in Julia, and the cores
# have no kernel for that.
function computes_nothing(dests, arrays)
    any(isempty, arrays) || return false
    all(isempty, dests) && return true
    empty = first(Iterators.filter(isempty, arrays))
    error(
        "IRON: an array of size $(join(size(empty), " x ")) has no elements, in stages that store into arrays which \
        have elements: the NPU computes with arrays that have elements. A product of matrices without columns to \
        multiply is all zeros: fill its result on the host, and compute the other stages without it"
    )
end

# `computes_nothing` for the list `stages`, `(destination, expression)` each,
# of a fused function that computes with `arrays`. A destination without
# elements still has to be of the size of what it is to store.
function stores_nothing(stages, arrays)
    computes_nothing(NPUArray[dest for (dest, _) in stages], arrays) || return false
    for (dest, x) in stages
        size(dest) == stage_size(x) || throw(
            DimensionMismatch("the result of a stage has dimensions $(stage_size(x)) but its destination has $(size(dest))")
        )
    end
    return true
end
stage_size(x::Broadcast.Broadcasted) = Broadcast.broadcast_shape(map(stage_size, x.args)...)
stage_size(x::Union{Type, Function, Val}) = ()
stage_size(x::Tuple) = (length(x),)
stage_size(x) = size(x)

# What `@device_code_npu` prints for `count` stages that compute nothing.
nothing_stored(count::Int) =
    "`@device_code_npu`: $count $(count == 1 ? "stage stores" : "stages store") into arrays without elements, which is no launch"

# An array that no launch can use, for what only looks at sizes and types.
array_without_device(::Type{T}, dims::Dims{N}) where {T, N} = NPUArray{T, N}(nothing, Array{T}(undef, dims))

# A new array for the result of a stage in `scope`: one of the host where lists
# are only collected.
@inline fresh_array(scope::LaunchScope, ::Type{T}, dims::Dims{N}) where {T, N} =
    scope.instead isa StageLists ? array_without_device(T, dims) : _npu_empty(T, dims)::NPUArray{T, N}

# --- the stores of stages -------------------------------------------------------------------

struct OperationStyle{N} <: Broadcast.AbstractArrayStyle{N} end
OperationStyle{M}(::Val{N}) where {M, N} = OperationStyle{N}()
Broadcast.BroadcastStyle(::Type{<:Operation{T, N}}) where {T, N} = OperationStyle{N}()
Broadcast.BroadcastStyle(::OperationStyle{N}, ::NPUArrayStyle{M}) where {N, M} = OperationStyle{max(N, M)}()

const StageBroadcast = Broadcast.Broadcasted{<:Union{OperationStyle, MatMulStyle, ConvStyle}}

# A result is made after `stage_outside`. The launch writes every element, so
# its buffer is not cleared.
function Base.copy(bc::StageBroadcast)
    O = Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(O) || error(
        "IRON: the element type of this broadcast expression is not concrete ($O); \
        its functions must be type-stable on the element types involved"
    )
    stage_outside()
    return store_stage!(fresh_array(SCOPE[], O, map(length, axes(bc))), bc)
end
Base.copy(op::Operation{T}) where {T} = (stage_outside(); store_stage!(fresh_array(SCOPE[], T, size(op)), op))
Base.copyto!(dest::NPUArray, bc::StageBroadcast) = store_stage!(dest, bc)
function Base.copyto!(dest::AbstractArray, bc::StageBroadcast)
    axes(dest) == axes(bc) || throw(
        DimensionMismatch("destination axes $(axes(dest)) do not match those of the expression, $(axes(bc))")
    )
    return copyto!(dest, copy(bc))
end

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
    const buffers::Vector{NTuple{2, UInt}}
    # The expressions of whole arrays (`Unevaluated`) of the stage that is
    # being written: one that occurs again is written as its number.
    const shared::Vector{Any}
    program::Any
    # The scope of the call, which is read once, before its first stage.
    scope::LaunchScope
    # The arrays that the fused functions of the task keep between calls, by
    # function, and those of the one that runs (see `src/fuse/program.jl`).
    const keeps::IdDict{Any, Any}
    kept::Any
    # The function under `@fuse` without a stage in its typed code that the
    # task runs as it is written (see `run_untyped`), or `nothing`.
    untyped::Any
end
Recorder() = Recorder(0, false, Any[], Symbol[], Vector{Int}(undef, 256), 0, NPUArray[], Float32[], NTuple{2, UInt}[], Any[], nothing, USUAL_SCOPE, IdDict{Any, Any}(), nothing, nothing)

const RECORDER_KEY = :IRON_fuse_recorder
# The number of tasks that run a function on this path. While it is 0, the
# hooks in the stores and in `check_host_access` cost one load.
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
    record_dims!(r, size(a))
    # What `memory_layout` says, in numbers.
    has_padding(a) || return record_int!(r, 0)
    record_int!(r, 1 + Int(a.padding))
    return record_dims!(r, memory_size(a))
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
    (isstructtype(T) && !ismutabletype(T)) || error("IRON: a $(latest_string(T)) cannot be part of the expression of a stage")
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
    return dest
end

function store_stage!(dest::NPUArray, x)
    r = recorder()
    # Outside a fused function the stage is a launch of its own.
    r === nothing && return lone_stage(store_stage!, dest, x)
    return record_stage!(r, dest, x)
end

# --- reading a list back -------------------------------------------------------------------

mutable struct ListReader
    const r::Recorder
    int::Int
    array::Int
    float::Int
    # The expressions of whole arrays of the stage that is being read.
    const shared::Vector{Any}
end
next_int!(c::ListReader) = c.r.ints[c.int += 1]
next_float!(c::ListReader) = c.r.floats[c.float += 1]
function next_array!(c::ListReader, ::Type{A}) where {A <: NPUArray}
    a = c.r.arrays[c.array += 1]::A
    c.int += ndims(a)
    next_int!(c) == 0 || (c.int += ndims(a))
    return a
end

# The object of type `T` that `record_tree!` wrote the leaves of.
rebuilt(::Type{A}, c::ListReader, compiled::Bool, @nospecialize(R)) where {A <: NPUArray} = next_array!(c, A)
rebuilt(::Type{Vector{A}}, c::ListReader, compiled::Bool, @nospecialize(R)) where {A <: NPUArray} = A[next_array!(c, A) for _ in 1:next_int!(c)]
# A type as a field: `Type{T}`, or `Core.TypeEgal{T}` as Julia 1.14 names the type of `T`.
rebuilt(::Type{<:Type{T}}, c::ListReader, compiled::Bool, @nospecialize(R)) where {T} = T
rebuilt(::Type{Base.RefValue{T}}, c::ListReader, compiled::Bool, @nospecialize(R)) where {T} = Ref{T}(rebuilt(T, c, compiled, R))
rebuilt(::Type{T}, c::ListReader, compiled::Bool, @nospecialize(R)) where {T <: Tuple} =
    Tuple(Any[rebuilt(P, c, true, R) for P in T.parameters])::T
function rebuilt(::Type{T}, c::ListReader, compiled::Bool, @nospecialize(R)) where {T <: Number}
    (!compiled && T <: R) || return number_from(T, next_int!(c))
    return received_number(T, next_float!(c))
end
# The number of type `T` that a launch passes as `x` (see `sent_number`).
received_number(::Type{Int32}, x::Float32) = reinterpret(Int32, x)
received_number(::Type{T}, x::Float32) where {T <: Number} = T <: Integer ? unsafe_trunc(T, x) : T(x)
function rebuilt(::Type{Broadcast.Broadcasted{Style, Axes, F, Args}}, c::ListReader, compiled::Bool, @nospecialize(R)) where {Style, Axes, F, Args}
    f = rebuilt(F, c, true, R)
    args = Tuple(Any[rebuilt(A, c, is_compiled(f, i), R) for (i, A) in enumerate(Args.parameters)])
    bc = Broadcast.Broadcasted{Style}(f, args)
    return Axes === Nothing ? bc : Broadcast.instantiate(bc)
end
# The same object where the expression occurred again: the planner of products
# knows an expression that it has seen by the object.
function rebuilt(::Type{U}, c::ListReader, compiled::Bool, @nospecialize(R)) where {B, U <: Unevaluated{<:Any, <:Any, B}}
    k = next_int!(c)
    k == 0 || return c.shared[k]::U
    # Numbered as they were written: before what they are made of.
    i = length(push!(c.shared, nothing))
    return c.shared[i] = U(rebuilt(B, c, true, R))
end
function rebuilt(::Type{T}, c::ListReader, compiled::Bool, @nospecialize(R)) where {T}
    Base.issingletontype(T) && return T.instance
    (isconcretetype(T) && isstructtype(T) && !ismutabletype(T)) || error("IRON: a $(latest_string(T)) cannot be part of the expression of a stage")
    fields = Any[rebuilt(fieldtype(T, i), c, true, R) for i in 1:fieldcount(T)]
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, fields, length(fields))::T
end

# --- the launches of a list ----------------------------------------------------------------

# One launch of a list: what runs (see `IRON.ReadyLaunch`), and which of the
# recorder's arrays and numbers it takes. An array of `given` is the recorder's
# at its position, or with 0 the launch's own, or with -1 a new one every run,
# of the element type and size in `fresh`. Between runs `given` holds the
# launch's own arrays only, and `blank` in the other places: the list does not
# keep the arrays of a call alive.
struct EntryLaunch
    # Its calls of tile kernels: nothing that runs reads them.
    stages::Vector{TileStage}
    launch::TileLaunch
    lock::ReentrantLock
    positions::Vector{Int}
    float_positions::Vector{Int}
    given::Vector{NPUArray}
    fresh::Vector{Any}
    blank::NPUArray{UInt8, 1}
    floats::Vector{Float32}
    checks::Vector{Tuple{Vector{Int}, Int}}
    prepare::Any
end
function EntryLaunch(l::ReadyLaunch, r::Recorder)
    positions = Int[something(findfirst(b -> b === a, r.arrays), 0) for a in l.arrays]
    positions[l.fresh] .= -1
    blank = NPUArray{UInt8, 1}(nothing, UInt8[])
    fresh = Any[q < 0 ? (eltype(a), size(a)) : nothing for (q, a) in zip(positions, l.arrays)]
    given = NPUArray[q == 0 ? a : blank for (q, a) in zip(positions, l.arrays)]
    return EntryLaunch(
        l.stages, l.launch, l.lock, positions, l.floats, given, fresh, blank, Vector{Float32}(undef, length(l.floats)), l.checks, l.prepare,
    )
end

# How often the plans of the session were forgotten (see `empty_plans!`): the
# lists of launches made before are then made again.
const FORGOTTEN = Threads.Atomic{Int}(0)

# What the launches of a list depend on: the world age and how often plans were
# forgotten, the scope (see `list_mode`), and the list itself, whose numbers
# are the first `n` of `ints`. `kinds` and `ints` are those of the recorder in
# a key that is only looked up, and copies in one that is kept (`copy`).
struct ListKey
    world::UInt
    forgotten::Int
    mode::Any
    kinds::Vector{Any}
    ints::Vector{Int}
    n::Int
end
ListKey(r::Recorder, @nospecialize(mode)) = ListKey(Base.get_world_counter(), FORGOTTEN[], mode, r.kinds, r.ints, r.n)
Base.copy(k::ListKey) = ListKey(k.world, k.forgotten, k.mode, copy(k.kinds), k.ints[1:k.n], k.n)

function Base.isequal(a::ListKey, b::ListKey)
    (a.world == b.world && a.forgotten == b.forgotten && a.n == b.n && length(a.kinds) == length(b.kinds)) || return false
    isequal(a.mode, b.mode) || return false
    @inbounds for i in eachindex(a.kinds)
        a.kinds[i] === b.kinds[i] || return false
    end
    @inbounds for i in 1:a.n
        a.ints[i] == b.ints[i] || return false
    end
    return true
end
# The numbers tell most lists apart; the rest is compared.
function Base.hash(k::ListKey, h::UInt)
    h = hash(length(k.kinds), h)
    @inbounds for i in 1:k.n
        h = hash(k.ints[i], h)
    end
    return h
end

mutable struct Entry
    const key::ListKey
    const launches::Vector{EntryLaunch}
    # Whether the launches are on designs of their own in the scope of a
    # shared design, which does not take the stages.
    const fallback::Bool
end

# The entries of the lists that a function makes. Those of an older world age
# are dropped when a list is looked up.
mutable struct FusedProgram
    # The entry of the call before, which is found without a lock.
    @atomic last::Union{Nothing, Entry}
    const entries::SessionCache{ListKey, Entry}
end
FusedProgram() = FusedProgram(nothing, SessionCache{ListKey, Entry}(; by_world = true))
forget!(p::FusedProgram) = (@atomic p.last = nothing; empty!(p.entries); nothing)

# The lists of the stages that are stored outside of a fused function, one each.
const LONE_STAGES = FusedProgram()

# What of the scope the launches of a list depend on: the shared design as it is
# now and whether the list has to run on it, and the options.
list_mode(scope::LaunchScope) = (shared_mode(scope), scope.strict, scope.options)

# The entry of the list that `r` holds, whose launches are made if it has none.
# That can take a build, during which other tasks find and make the entries of
# other lists (see `once!`).
function list_entry(program::FusedProgram, r::Recorder, scope::LaunchScope)
    key = ListKey(r, list_mode(scope))
    last = @atomic program.last
    (last !== nothing && isequal(last.key, key)) && return last
    entry = get(program.entries, key, nothing)
    if entry === nothing
        kept = copy(key)
        entry = once!(() -> make_entry(r, kept, scope), program.entries, kept)
    end
    @atomic program.last = entry
    # Plans that were forgotten meanwhile are not kept by this list.
    key.forgotten == FORGOTTEN[] || forget!(program)
    return entry::Entry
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
            elseif keys[i] == keys[j]
                buffer == j && (buffer = i)
            else
                check_apart(keys[i], keys[j])
            end
        end
        record_int!(r, same)
        record_int!(r, buffer)
    end
    return nothing
end

function reset!(r::Recorder)
    empty!(r.kinds)
    empty!(r.lines)
    empty!(r.arrays)
    empty!(r.floats)
    r.n = 0
    # Nothing of the scope of a call is held after it.
    r.scope = USUAL_SCOPE
    return nothing
end

"""
    flush_recorded!(r)

Run the stages that `r` holds: the launches of their list.
"""
function flush_recorded!(r::Recorder)
    isempty(r.kinds) && return nothing
    program = r.program::FusedProgram
    record_arrays!(r)
    r.busy = true
    try
        r.scope.instead === nothing || return take_list!(r.scope.instead, r)
        run_entry!(list_entry(program, r, r.scope), r)
    catch err
        r.scope.instead isa StageLists && rethrow()
        # What the list was to store has no defined contents.
        failed = try
            recorded_stages(r)
        catch
            ()
        end
        for (dest, _) in failed
            dest.shared.undefined === nothing && undefine!(
                dest, "the stage that was to store into it did not complete, as the run of stages it is in \
                    failed with: " * sprint(showerror, err)
            )
        end
        rethrow()
    finally
        reset!(r)
        r.busy = false
    end
    return nothing
end

function run_entry!(entry::Entry, r::Recorder)
    # A list of stages that store into arrays without elements has no
    # launches either (see `computes_nothing`).
    isempty(entry.launches) && foreach(((dest, _),) -> undefine!(dest, nothing), recorded_stages(r))
    for l in entry.launches
        entry.fallback && count_fallback!()
        @lock l.lock try
            given, floats = l.given, l.floats
            @inbounds for (i, q) in enumerate(l.positions)
                q > 0 ? (given[i] = r.arrays[q]) : q < 0 && (given[i] = _npu_empty(l.fresh[i]...)::NPUArray)
            end
            @inbounds for (i, q) in enumerate(l.float_positions)
                floats[i] = q == 0 ? 0.0f0 : r.floats[q]
            end
            l.prepare === nothing || l.prepare(given, r.floats)
            for (reads, dest) in l.checks
                for q in reads
                    check_defined(given[q])
                end
                undefine!(given[dest], nothing)
            end
            run_launch(l.launch, given, floats; whole_stores = true)
        finally
            # A run that is under way has its arrays itself.
            @inbounds for (i, q) in enumerate(l.positions)
                q == 0 || (l.given[i] = l.blank)
            end
        end
    end
    return nothing
end

# The stages of a list, `(dest, expression)` each. It is one type whatever the
# expressions are: a list is planned once, by code that is compiled with the
# package (`src/precompile.jl`) and not again for the expressions of each.
const StageList = Vector{Tuple{NPUArray, Any}}

# The stages of `r` as their objects.
function recorded_stages(r::Recorder)
    c = ListReader(r, 0, 0, 0, Any[])
    stages = StageList()
    for kind in r.kinds
        D, X, R = kind.parameters
        empty!(c.shared)
        x = rebuilt(X, c, false, R)
        push!(stages, (next_array!(c, D), x))
    end
    return stages
end

# The launches of the list that `r` holds, in `scope`.
function make_entry(r::Recorder, key::ListKey, scope::LaunchScope)
    launches, fallback = try
        stages = recorded_stages(r)
        stores_nothing(stages, r.arrays) && return Entry(key, EntryLaunch[], false)
        ready_launches(Planning(scope), stages)
    catch e
        rethrow(at_lines(e, r.lines))
    end
    return Entry(key, EntryLaunch[EntryLaunch(l, r) for l in launches], fallback)
end

"""
    take_list!(instead, r)

What a scope does with the list that `r` holds in place of launching it (see
`instead` of [`LaunchScope`](@ref)).
"""
take_list!(lists::StageLists, r::Recorder) = @lock lists.lock begin
    push!(lists.lists, recorded_stages(r))
    push!(lists.keys, copy(ListKey(r, list_mode(r.scope))))
    nothing
end
function take_list!(dry::DryRun{Vector{Statement}}, r::Recorder)
    stages = recorded_stages(r)
    # Stages that compute nothing are no launch there either.
    stores_nothing(stages, r.arrays) || return record_dry_list!(dry, stages)
    foreach(((dest, _),) -> undefine!(dest, nothing), stages)
    return nothing
end
# The launches are made, and recorded in place of running.
function take_list!(dry::DryRun{MemoryNeed}, r::Recorder)
    entry = list_entry(r.program, r, r.scope)
    isempty(entry.launches) && foreach(((dest, _),) -> undefine!(dest, nothing), recorded_stages(r))
    for l in entry.launches
        # The arrays of the list only: those of a launch's own, such as packed weights, hold whole tiles.
        arrays = NPUArray[q > 0 ? r.arrays[q] : l.blank for q in l.positions]
        record_needs!(dry, l.launch, arrays, findall(>(0), l.positions))
    end
    return nothing
end
function take_list!(plans::PlanTexts, r::Recorder)
    stages = recorded_stages(r)
    stores_nothing(stages, r.arrays) || return collect_list!(Planning(r.scope), plans, stages, r.lines)
    foreach(((dest, _),) -> undefine!(dest, nothing), stages)
    @lock plans.lock push!(plans.texts, string(nothing_stored(length(stages)), "\n"))
    return nothing
end

# Record the list `stages` of a fused function for the dry run `dry` in place
# of launching it: the statements of its products and convolutions, which a
# shared design is made of. Nothing of the list is computed, so what any of its
# stages was to store cannot be read until the dry run is over.
function record_dry_list!(dry::DryRun{Vector{Statement}}, stages)
    statements = Statement[]
    others = NPUArray[]
    for (p, range) in stage_runs(stages)
        if p isa ProductPlanner
            append!(statements, stage_statements(stages[range]))
        else
            append!(others, NPUArray[dest for (dest, _) in stages[range]])
        end
    end
    return record_dry!(dry, statements, others)
end

# Keep the plan of the list `stages` of a fused function for
# `@device_code_npu` in place of launching it. `lines` are where its stages
# were written.
function collect_list!(planning, plans::PlanTexts, stages, lines::Vector{Symbol})
    text = try
        plan_text(planning, stages, lines)
    catch e
        rethrow(at_lines(e, lines))
    end
    for (dest, _) in stages
        undefine!(dest, "the stage that was to store into it was not run: `@device_code_npu` printed its plan instead")
    end
    @lock plans.lock push!(plans.texts, text)
    return nothing
end

# The error `e` of planning the stages of the lines `lines` with those lines
# in its message, for the kinds of errors that planning throws.
function at_lines(e, lines::Vector{Symbol})
    named = unique!(String[string(l) for l in lines if l !== Symbol("")])
    (isempty(named) || !(e isa Union{ErrorException, KernelError, ProgramError, DimensionMismatch, ArgumentError})) && return e
    where = length(named) == 1 ? "the stage at $(only(named))" : "the stages at $(join(named, ", "))"
    return typeof(e)(string(e.msg, "\nThis is an error of planning $where of a fused function"))
end

# --- a call --------------------------------------------------------------------------------

# What a stage outside of a fused function calls before it runs: an error if
# the task runs a function under `@fuse` as it is written, in which every
# such stage would be a launch of its own (see `stage_in_host_code`).
@inline function stage_outside()
    RECORDING[] == 0 && return nothing
    r = get(task_local_storage(), RECORDER_KEY, nothing)::Union{Nothing, Recorder}
    (r === nothing || r.untyped === nothing) || stage_in_host_code(r)
    return nothing
end

# Run `f(args...)`, a store of one stage outside of a fused function, with the
# stage written to the task's list, which runs when `f` returns.
function lone_stage(f::F, args::Vararg{Any, N}) where {F, N}
    storage = task_local_storage()
    r = get!(Recorder, storage, RECORDER_KEY)::Recorder
    # `recorder` gives none while the launches of a list are made and run:
    # that code stores no stages.
    r.depth > 0 && error("IRON: a stage is stored while the launches of a fused function are made, which is an error in IRON")
    r.untyped === nothing || stage_in_host_code(r)
    r.program, r.scope, r.depth = LONE_STAGES, SCOPE[], 1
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
    # A dry run and `stage_lists` compute nothing, so the arrays hold what they held.
    (records_dry(r.scope) || r.scope.instead isa StageLists) && return nothing
    stages = try
        recorded_stages(r)
    catch
        return nothing
    end
    for (dest, _) in stages
        undefine!(
            dest, "the stage that was to store into it was not run, as the `@fuse` \
                function it is in threw an error first"
        )
    end
    return nothing
end

# The hook in `check_host_access`: the host is about to read or write an array. While a
# fused function runs, its stages have not run, and those after this point
# are not known: code that the pass did not see reads an array, as a function
# does that is called on the way to an error.
@inline function host_access()
    r = recorder()
    r === nothing || host_access_error()
    return nothing
end
@noinline host_access_error() = error(
    "IRON: the host reads or writes an array of the NPU, or waits for the NPU, while a fused function runs: its \
    stages run together when it returns, so their results are not there yet. Read the array before or after \
    the fused function, in the function that calls it"
)

# --- the plan of a list as text --------------------------------------------------------------

# The expression `x` of a stage as text. `name` gives the name of an array,
# and `inner` says that `x` is an operand, which is put in parentheses if it
# is written with an operator.
expression_text(name, a::NPUArray, inner::Bool = false) = name(a)
expression_text(name, t::TurnedMatrix, inner::Bool = false) = string(name(parent(t)), "'")
expression_text(name, q::QuantizedMatrix, inner::Bool = false) = name(storage(q))
expression_text(name, u::Unevaluated, inner::Bool = false) = expression_text(name, u.broadcast, inner)
expression_text(name, f::Union{Function, Type}, inner::Bool = false) = string(nameof(f))
expression_text(name, r::Base.RefValue, inner::Bool = false) = expression_text(name, r[], inner)
expression_text(name, list::Union{Tuple, AbstractVector}, inner::Bool = false) =
    string("(", join((expression_text(name, x) for x in list), ", "), ")")
expression_text(name, @nospecialize(x), inner::Bool = false) = repr(x)
expression_text(name, r::ColumnReduction, inner::Bool = false) =
    string(r.op === max ? "maximum" : "sum", "(", expression_text(name, r.x), "; dims = 1)")
function expression_text(name, bc::Broadcast.Broadcasted, inner::Bool = false)
    (bc.f === identity && length(bc.args) == 1) && return expression_text(name, only(bc.args), inner)
    whole = columns_text(name, bc)
    whole === nothing || return whole
    f = expression_text(name, bc.f)
    if length(bc.args) == 2 && Base.isbinaryoperator(Symbol(f))
        text = string(expression_text(name, bc.args[1], true), " .", f, " ", expression_text(name, bc.args[2], true))
        return inner ? "($text)" : text
    end
    return string(f, ".(", join((expression_text(name, x) for x in bc.args), ", "), ")")
end
function expression_text(name, p::MatMul, inner::Bool = false)
    factors = Any[p.a, p.b, p.more...]
    text = join((string(expression_text(name, factors[i], true), " * ", expression_text(name, factors[i + 1], true)) for i in 1:2:length(factors)), " + ")
    return inner ? "($text)" : text
end
expression_text(name, op::Operation, inner::Bool = false) =
    string(nameof(typeof(op)), "(", join((expression_text(name, x) for x in operands(op)), ", "), ")")

# The text of `bc` if it is what `softmax` or `layernorm` make of a product or
# of an expression over one (see `column_softmax`), as the call that was written.
function columns_text(name, bc::Broadcast.Broadcasted)
    (bc.f === (*) && length(bc.args) == 2 && bc.args[1] isa Unevaluated && bc.args[2] isa Broadcast.Broadcasted) || return nothing
    first, scale = bc.args[1].broadcast, bc.args[2]
    if first.f === exp && only(first.args) isa Broadcast.Broadcasted && only(first.args).f === above_softmax_floor
        return string("softmax(", expression_text(name, only(only(first.args).args).args[1]), "; dims = 1)")
    elseif scale.f === normalizer
        return string("layernorm(", expression_text(name, first.args[1]), "; eps = ", scale.args[3], ")")
    end
    return nothing
end

# The kernel of the call `s` as text: the function it was written as, the
# tiles it was made for if it is one of a template, and its grid.
function kernel_text(s::TileStage)
    constant = findfirst(q -> q isa Type && q <: Constant, collect(s.kernel.argtypes.parameters))
    tiles = constant === nothing ? "" : " for tiles $(s.kernel.argtypes.parameters[constant].parameters[2])"
    return "`$(nameof(written_kernel(s.kernel.f)))`$tiles on a grid of $(join(s.grid, " x "))"
end

"""
    plan_text(planning, stages, lines = Symbol[]) -> String

The launches of the list `stages`, each a `(destination, expression)`, as
[`@device_code_npu`](@ref) prints them, without a design being built. For
every launch, its number and whether its kernels are those of the launch
before: other kernels are another design, which the NPU loads before the
launch. For every stage of a launch, its number in the list, where it was
written if `lines` says so, and its expression, with the arrays named `a1`,
`a2`, ... in the order they are first read or stored in the list; then the
sizes and element types of what it reads and stores, an array that an earlier
stage of the launch stores being marked; then its calls of tile kernels (see
`kernel_text`); and last the arrays that the launch copies every time, and why
(see `launch_copies`). A stage whose calls are in two launches is written out in the
first.
"""
function plan_text(planning, stages, lines::Vector{Symbol} = Symbol[])
    io = IOBuffer()
    planned, preceding, fallback = planned_launches(planning, stages)
    fallback && println(io, "The kernels of the shared design do not compute these stages: they run as outside of `IRON.shared`.")
    # The text of every stage, and the arrays it reads and the one it stores.
    names = NPUArray[]
    written = map(stages) do (dest, x)
        read = Int[]
        text = expression_text(a -> (push!(read, array_place!(names, a)); "a$(last(read))"), x)
        stored = array_place!(names, dest)
        (; text = "a$stored = $text", read = unique!(read), stored)
    end
    described(q) = "a$q $(join(size(names[q]), " x ")) $(eltype(names[q]))"
    before, shown = nothing, Set{Int}()
    for (n, l) in enumerate(planned)
        kernels = unique!(UInt[kernel_identity(s.kernel) for s in l.stages])
        print(io, "launch $n")
        before === nothing || print(io, kernels == before ? ", with the kernels of launch $(n - 1)" : ", with other kernels than launch $(n - 1): another design")
        println(io, ":")
        before = kernels
        stored, of = Dict{Int, Int}(), preceding[n] .+ l.of
        for i in unique(of)
            stage = written[i]
            if i in shown
                println(io, "  stage $i, the rest of it:")
            else
                at = get(lines, i, Symbol(""))
                println(io, "  stage $i", at === Symbol("") ? "" : " at $at", ": ", stage.text)
                read = String[string(described(q), haskey(stored, q) ? " (of stage $(stored[q]))" : "") for q in stage.read]
                println(io, "    ", join(read, ", "), " -> ", described(stage.stored))
                push!(shown, i)
            end
            for s in l.stages[of .== i]
                println(io, "    ", kernel_text(s))
            end
            stored[stage.stored] = i
        end
        # What is packed has memory for its tiles.
        all_arrays = NPUArray[l.arrays; map(p -> array_without_device(packed_shape(p)...), l.packed)]
        for (b, reason) in launch_copies(launch_memory(l.stages, all_arrays, stages_borders(l.stages, all_arrays, planning.options.tiles)), all_arrays)
            q = findfirst(a -> same_place(a, all_arrays[b]), names)
            println(io, "  copies ", q === nothing ? "an array of its own" : "a$q", " every time: ", reason)
        end
    end
    if length(stage_runs(stages)) > 1 && length(planned) > 1 && !any(l -> l.apart, planned)
        println(io, "These launches are one if their kernels fit the cores of one design, which is known when it is built.")
    end
    return String(take!(io))
end
