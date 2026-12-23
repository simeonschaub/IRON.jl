# `@fuse` without the queue of lazy statements: a prototype, off by default
# (`IRON.FUSE_TRANSFORM`). See `/workspace/.worktrees/fuse-transform-DESIGN.md`.
#
# A stage is one store of an expression over an operation: `dest = f(op)`. What
# a stage is, is the type of its expression and of its destination, which
# typed code has for every place a function stores one (`fused_sites`). A call
# runs the function as Julia compiles it. A store writes the stage's type, the
# sizes of its arrays and its compiled numbers to a list (`Recorder`), and
# nothing else: no `Statement`, no trace, no table lookup for each. When the
# function ends, or the host reads an array, the list is compared with that of
# the call before, and the launches that were made for it run. A list that was
# not seen before makes its launches: `ready_launches` of the stages, which
# `src/fuse/stages.jl` makes of the list in the same way for any list.
#
#     fused_sites(F)                    once per function, from typed code
#     make_entry(recorder)              once per list
#     record_stage!, run_entry!         every call

"""
    IRON.FUSE_TRANSFORM

Whether [`@fuse`](@ref) runs on the prototype of the compiled path. It does for
functions whose launches tile kernels run (`IRON.ON_TILES`), outside
`IRON.shared` and dry runs.
"""
const FUSE_TRANSFORM = Base.ScopedValues.ScopedValue(false)

# With `true`, a function whose typed code has problems (see `fused_sites`) is
# an error at its first call, which names the lines.
const FUSE_STRICT = Base.ScopedValues.ScopedValue(false)

# --- the stores of stages -------------------------------------------------------------------

struct OperationStyle{N} <: Broadcast.AbstractArrayStyle{N} end
OperationStyle{M}(::Val{N}) where {M, N} = OperationStyle{N}()
Broadcast.BroadcastStyle(::Type{<:Operation{T, N}}) where {T, N} = OperationStyle{N}()
Broadcast.BroadcastStyle(::OperationStyle{N}, ::NPUArrayStyle{M}) where {N, M} = OperationStyle{max(N, M)}()

const OperationBroadcast = Broadcast.Broadcasted{<:OperationStyle}

function Base.copy(bc::OperationBroadcast)
    O = Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(O) || error("IRON: the element type of this broadcast expression is not concrete ($O)")
    return store_stage!(_npu_empty(O, map(length, axes(bc))), bc)
end
Base.copyto!(dest::NPUArray, bc::OperationBroadcast) = store_stage!(dest, bc)
Base.copy(op::Operation{T}) where {T} = store_stage!(_npu_empty(T, size(op)), op)

# A broadcast over `NPUArray`s without an operation: a stage of the function it
# is in, and an error outside of one, as it is on the queue.
function plain_broadcast(bc::Broadcast.Broadcasted)
    r = recorder()
    r === nothing && unfused_broadcast()
    O = Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(O) || error("IRON: the element type of this broadcast expression is not concrete ($O)")
    return record_stage!(r, _npu_empty(O, map(length, axes(bc))), bc)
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
    # The sizes of the arrays and the compiled numbers, stage by stage.
    const ints::Vector{Int}
    n::Int
    # The arrays in the order the stages name them, and the run-time numbers.
    const arrays::Vector{NPUArray}
    const floats::Vector{Float32}
    const buffers::Vector{UInt}
    program::Any
    # Which part of the function's stages this is: the host reads between parts.
    segment::Int
end
Recorder() = Recorder(0, false, Any[], Vector{Int}(undef, 256), 0, NPUArray[], Float32[], UInt[], nothing, 0)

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
number_bits(x) = error("IRON: the prototype of the compiled `@fuse` has no key for a $(typeof(x)) in an expression")
number_from(::Type{T}, bits::Int) where {T <: Union{Int64, UInt64, Float64}} = reinterpret(T, bits)
number_from(::Type{T}, bits::Int) where {T <: Union{Int32, UInt32, Float32}} = reinterpret(T, Int32(bits))
number_from(::Type{T}, bits::Int) where {T <: Union{Int16, UInt16, BFloat16}} = reinterpret(T, Int16(bits))
number_from(::Type{T}, bits::Int) where {T <: Union{Int8, UInt8, Bool}} = T(bits)

# Write the leaves of the expression `x`: arrays, their sizes, and numbers.
# The numbers that a launch passes when it runs are those of `stage_numbers!`,
# in its order; every other number is part of the key of the list.
@inline record_tree!(r::Recorder, x::NPUArray, compiled::Bool, ::Type{R}) where {R} = record_array!(r, x)
@inline function record_tree!(r::Recorder, x::Vector{NPUArray}, compiled::Bool, ::Type{R}) where {R}
    record_int!(r, length(x))
    for a in x
        record_array!(r, a)
    end
    return nothing
end
@inline record_tree!(r::Recorder, x::Type, compiled::Bool, ::Type{R}) where {R} = nothing
@inline record_tree!(r::Recorder, x::Base.RefValue, compiled::Bool, ::Type{R}) where {R} = record_tree!(r, x[], compiled, R)
@inline function record_tree!(r::Recorder, x::Number, compiled::Bool, ::Type{R}) where {R}
    (!compiled && x isa R) ? push!(r.floats, Float32(x)) : record_int!(r, number_bits(x))
    return nothing
end
@inline function record_tree!(r::Recorder, bc::Broadcast.Broadcasted, compiled::Bool, ::Type{R}) where {R}
    record_tree!(r, bc.f, true, R)
    return record_arguments!(r, bc.f, 1, R, bc.args...)
end
@inline record_arguments!(r::Recorder, f, i::Int, ::Type{R}) where {R} = nothing
@inline function record_arguments!(r::Recorder, f::F, i::Int, ::Type{R}, x, rest::Vararg{Any, N}) where {F, R, N}
    record_tree!(r, x, is_compiled(f, i), R)
    return record_arguments!(r, f, i + 1, R, rest...)
end
# An operation, and any other struct: its fields.
@inline function record_tree!(r::Recorder, x::T, compiled::Bool, ::Type{R}) where {T, R}
    (isstructtype(T) && !ismutabletype(T)) || error("IRON: a $T cannot be part of the expression of a stage")
    return record_fields!(r, x, R, Val(fieldcount(T)))
end
@inline record_fields!(r::Recorder, x, ::Type{R}, ::Val{N}) where {R, N} =
    (ntuple(i -> record_tree!(r, getfield(x, i), true, R), Val(N)); nothing)

# The stage `dest = x`, where `x` is an operation or an expression (see `src/fuse/stages.jl`).
@inline function record_stage!(r::Recorder, dest::NPUArray, x)
    R = runtime_numbers(operation_of(x))
    push!(r.kinds, Tuple{typeof(dest), typeof(x), R})
    record_tree!(r, x, false, R)
    record_array!(r, dest)
    return dest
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
        return compiled_fusing(store_stage!, dest, x)
    end
    return record_stage!(r, dest, x)
end

# --- reading a list back -------------------------------------------------------------------

mutable struct Cursor
    const r::Recorder
    int::Int
    array::Int
    float::Int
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
rebuilt(::Type{Vector{NPUArray}}, c::Cursor, compiled::Bool, @nospecialize(R)) = NPUArray[next_array!(c, NPUArray) for _ in 1:next_int!(c)]
rebuilt(::Type{Type{T}}, c::Cursor, compiled::Bool, @nospecialize(R)) where {T} = T
rebuilt(::Type{Base.RefValue{T}}, c::Cursor, compiled::Bool, @nospecialize(R)) where {T} = Ref{T}(rebuilt(T, c, compiled, R))
rebuilt(::Type{T}, c::Cursor, compiled::Bool, @nospecialize(R)) where {T <: Tuple} =
    Tuple(Any[rebuilt(P, c, true, R) for P in T.parameters])::T
function rebuilt(::Type{T}, c::Cursor, compiled::Bool, @nospecialize(R)) where {T <: Number}
    (!compiled && T <: R) || return number_from(T, next_int!(c))
    x = next_float!(c)
    return T <: Integer ? unsafe_trunc(T, x) : T(x)
end
function rebuilt(::Type{Broadcast.Broadcasted{Style, Axes, F, Args}}, c::Cursor, compiled::Bool, @nospecialize(R)) where {Style, Axes, F, Args}
    f = rebuilt(F, c, true, R)
    args = Tuple(Any[rebuilt(A, c, is_compiled(f, i), R) for (i, A) in enumerate(Args.parameters)])
    bc = Broadcast.Broadcasted{Style}(f, args)
    return Axes === Nothing ? bc : Broadcast.instantiate(bc)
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

struct Entry
    world::UInt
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
    # What typed code says of the function (see `fused_sites`), once it was asked.
    sites::Any
end
FusedProgram() = FusedProgram(ReentrantLock(), Entry[], Dict{UInt, Vector{Entry}}(), nothing)

@generated program_slot(::Type{F}) where {F} = FusedProgram()

function is_entry_of(e::Entry, r::Recorder, world::UInt)
    (e.world == world && length(e.ints) == r.n && length(e.kinds) == length(r.kinds)) || return false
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
    empty!(r.kinds)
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
        entry = @lock program.lock begin
            found = segment <= length(program.last) ? program.last[segment] : nothing
            if found === nothing || !is_entry_of(found, r, world)
                known = get!(() -> Entry[], program.entries, list_hash(r))
                # A method defined since makes the launches again.
                filter!(e -> e.world == world, known)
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
    finally
        reset!(r)
        r.busy = false
    end
    return nothing
end

function run_entry!(entry::Entry, r::Recorder)
    log = TRANSFORM_LOG[]
    for l in entry.launches::Vector{EntryLaunch}
        @lock l.lock begin
            given, floats = l.given, l.floats
            @inbounds for (i, q) in enumerate(l.positions)
                q > 0 ? (given[i] = r.arrays[q]) : q < 0 && (given[i] = _npu_empty(eltype(given[i]), size(given[i])))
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
    c = Cursor(r, 0, 0, 0)
    return map(r.kinds) do kind
        D, X, R = kind.parameters
        x = rebuilt(X, c, false, R)
        (next_array!(c, D), x)
    end
end

# Run the stages of `r` that have no launches here.
run_queued!(r::Recorder) = run_unplanned!(recorded_stages(r))

# The launches of the list that `r` holds.
function make_entry(r::Recorder, world::UInt)
    launches = ready_launches(recorded_stages(r))
    launches === nothing && (Threads.atomic_add!(FALLBACKS, 1))
    return Entry(world, copy(r.kinds), r.ints[1:r.n], launches === nothing ? nothing : EntryLaunch[EntryLaunch(l, r) for l in launches])
end

# How many lists had no launches of tile kernels and ran as their planners run them otherwise.
const FALLBACKS = Threads.Atomic{Int}(0)

# --- a call --------------------------------------------------------------------------------

# Whether `fusing` takes this path.
compiles_fused() = FUSE_TRANSFORM[] && on_tiles() && SHARED[] === nothing

"""
    compiled_fusing(f, args...)

What [`fusing`](@ref) is on the compiled path: `f(args...)` with its stages
written to the task's list, which runs when `f` returns or the host reads.
"""
function compiled_fusing(f::F, args::Vararg{Any, N}) where {F, N}
    storage = task_local_storage()
    r = get!(Recorder, storage, RECORDER_KEY)::Recorder
    r.depth > 0 && return f(args...)
    program = program_slot(F)
    program.sites === nothing && (program.sites = checked_sites(F, Tuple{map(Core.Typeof, args)...}))
    r.program, r.segment, r.depth = program, 0, 1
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

# --- what typed code says of a function ------------------------------------------------------

"""
    FusedSite

A place in the typed code of a function where a stage is stored: its `kind`
(`Tuple{destination, expression}`, with `Nothing` for a destination that the
store allocates), and the file and line.
"""
struct FusedSite
    kind::Any
    file::Symbol
    line::Int
end


# Whether a value of type `T` may be or hold an array of the NPU, as far as its type says.
function holds_arrays(@nospecialize(T), depth::Int = 0)
    T = Base.unwrap_unionall(T)
    T isa Union && return holds_arrays(T.a, depth) || holds_arrays(T.b, depth)
    T isa DataType || return true
    (T <: NPUArray || is_stage_type(T)) && return true
    (T <: Number || T <: AbstractString || T <: Symbol || T <: Type || T <: Function && fieldcount(T) == 0) && return false
    isconcretetype(T) || return !(T <: Union{Number, AbstractString, Symbol, AbstractRange})
    T <: Array && return holds_arrays(eltype(T), depth + 1)
    depth > 4 && return false
    return any(i -> holds_arrays(fieldtype(T, i), depth + 1), 1:fieldcount(T))
end

function site_line(ir::CC.IRCode, i::Int)
    stack = Base.IRShow.buildLineInfoNode(ir.debuginfo, nothing, i)
    isempty(stack) && return :unknown, 0
    # The line of the user's code: not that of the macro that wrapped it.
    own = findfirst(node -> !endswith(String(node.file), joinpath("linalg", "fusion.jl")), stack)
    node = stack[something(own, length(stack))]
    return Symbol(node.file), Int(node.line)
end

"""
    fused_sites(F, argtypes) -> (sites, problems)

The stages of the function of type `F` called with `argtypes`, from its typed
code before anything is inlined: every call that stores a product, an
operation or an expression over one, in the function and in the functions it
calls with arrays of the NPU. `problems` are the calls whose stages typed code
cannot give, each with its line: those of a function or with an argument
whose type is not concrete where it may be an array of the NPU.
"""
function fused_sites(@nospecialize(F), @nospecialize(argtypes = Tuple{}))
    sites, problems = FusedSite[], String[]
    fused_sites!(sites, problems, Set{Any}(), Tuple{F, argtypes.parameters...}, 0)
    return sites, problems
end

const STORES = (Broadcast.materialize, Broadcast.materialize!, Base.copy, Base.copyto!, LinearAlgebra.mul!, evaluated)

function fused_sites!(sites, problems, seen::Set{Any}, @nospecialize(signature), depth::Int)
    (signature in seen || depth > 12) && return nothing
    push!(seen, signature)
    found = try
        Base.code_ircode_by_type(signature; optimize_until = "CC: SLOT2REG")
    catch
        return nothing
    end
    for (ir, _) in found
        for i in 1:length(ir.stmts)
            stmt = ir.stmts[i][:stmt]
            Meta.isexpr(stmt, :call) || continue
            types = Any[CC.widenconst(CC.argextype(a, ir)) for a in stmt.args]
            callee = CC.argextype(stmt.args[1], ir)
            f = callee isa Core.Const ? callee.val : CC.singleton_type(callee)
            file, line = site_line(ir, i)
            at = "$file:$line"
            if f === nothing && !isconcretetype(types[1])
                any(holds_arrays, types[2:end]) &&
                    push!(problems, "the call at $at is of a function that the types do not give ($(types[1]))")
                continue
            end
            if f === Core._apply_iterate
                # `g(args...)`: the call of `g` with the elements of the tuples.
                spread = Any[]
                for T in types[4:end]
                    (T <: Tuple && isconcretetype(T)) || (T <: NamedTuple && isconcretetype(T)) || (spread = nothing; break)
                    append!(spread, fieldtypes(T))
                end
                if spread === nothing
                    any(holds_arrays, types[4:end]) &&
                        push!(problems, "the call at $at passes on arguments whose number or types are not known")
                    continue
                end
                callee = CC.argextype(stmt.args[3], ir)
                f = callee isa Core.Const ? callee.val : CC.singleton_type(callee)
                types = Any[types[3], spread...]
            end
            f isa Core.Builtin && continue
            given = types[2:end]
            if any(T -> !isconcretetype(T) && !(T <: Type) && holds_arrays(T), given)
                unknown = join((string(T) for T in given if !isconcretetype(T) && !(T <: Type) && holds_arrays(T)), ", ")
                push!(problems, "the call of `$f` at $at has an argument of type $unknown, which may be an array of the NPU: its stages are not known before it runs")
                continue
            end
            if f in STORES && any(is_stage_type, given)
                lazy = given[findlast(is_stage_type, given)]
                dest = f in (Broadcast.materialize!, Base.copyto!, LinearAlgebra.mul!) ? given[1] : Nothing
                push!(sites, FusedSite(Tuple{dest, lazy}, file, line))
                continue
            end
            # A function of the user's that is given arrays: its stages are the caller's.
            mod = f === nothing ? parentmodule(types[1]) : parentmodule(f)
            inner = f === fusing || f === compiled_fusing
            (inner || !(mod in (Base, Core, Base.Broadcast, LinearAlgebra, CC))) || f === Core.kwcall || continue
            any(holds_arrays, types) || continue
            fused_sites!(sites, problems, seen, inner ? Tuple{given...} : Tuple{types...}, depth + 1)
        end
    end
    return nothing
end

# The sites of a function at its first call: an error with `FUSE_STRICT` if
# typed code does not give all of them.
function checked_sites(@nospecialize(F), @nospecialize(argtypes))
    sites, problems = fused_sites(F, argtypes)
    (FUSE_STRICT[] && !isempty(problems)) && error(
        "IRON: the stages of this `@fuse` function are not known when it is compiled:\n" *
            join(("  - " * p for p in unique(problems)), "\n")
    )
    return (; sites, problems)
end
