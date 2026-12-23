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
# not seen before makes its launches: from the lazy objects through
# `schedule` for products, and from the kernel of the operation otherwise.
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

# --- operations ----------------------------------------------------------------------------

"""
    IRON.Operation{T, N} <: AbstractArray{T, N}

The result of an operation on `NPUArray`s that a tile kernel computes, not yet
computed. A package defines one as an immutable struct whose fields are the
arrays of the operation, in the order its kernel takes them, with

- `Base.size(op)`, and `T`, the element type of what the kernel computes;
- `IRON.kernel(op)`, a tile kernel `kernel!(dest, arrays..., f, tiles)` that
  stores `f(result)`, where `result` is a tile of `T` and `f` the function of
  the expression around the operation, with the numbers it takes at run time
  (see [`IRON.TreeFunction`](@ref));
- for that kernel `nt.default_tiles` and `nt.default_grid`, as for any kernel
  that `@npu` launches without them.

`copy(op)`, `dest .= op` and a broadcast over `op` are then stages of the
launch of the `@fuse` function they are in.
"""
abstract type Operation{T, N} <: AbstractArray{T, N} end

"""
    IRON.kernel(op::Operation)

The tile kernel that computes `op`: see [`IRON.Operation`](@ref).
"""
function kernel end

Base.getindex(::Operation, ::Int...) = error(
    "IRON: an operation has no elements until it is computed; `copy` it, or store it with `.=`"
)
Base.show(io::IO, op::Operation) = print(io, nameof(typeof(op)), "{", eltype(op), "} of size ", size(op))
Base.show(io::IO, ::MIME"text/plain", op::Operation) = show(io, op)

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

# --- the function of a stage ---------------------------------------------------------------

# The expression around an operation as a type: the result of the operation,
# a number that is compiled in, the run-time number `I`, the array `I` that
# has an element for every row of the result, and a call.
struct Result end
struct Lit{V} end
struct Num{I} end
struct Row{I} end
struct Call{F, A <: Tuple} end

"""
    TreeFunction{T}(numbers, arrays)

The function of a stage as a kernel takes it, an ordinary argument: `f(result)`
is the broadcast expression `T` over the tile `result` of an operation. The
numbers that the expression takes at run time and its arrays (a bias) are
fields of `f`: a launch takes them apart and the kernel has them together
again, as any struct that a tile kernel takes.

An expression with arrays is called as `f(result, index)`, with the index that
`result` is stored at: the tile of an array along the rows is loaded at
`index[1]`.
"""
struct TreeFunction{T, N, A <: Tuple} <: Function
    numbers::NTuple{N, Float32}
    arrays::A
    TreeFunction{T}(numbers::NTuple{N, Float32}, arrays::A) where {T, N, A <: Tuple} = new{T, N, A}(numbers, arrays)
end
Adapt.adapt_structure(to, f::TreeFunction{T}) where {T} = TreeFunction{T}(f.numbers, map(a -> adapt(to, a), f.arrays))

# The tile of the rows of `result`, stored at `index`, of an array along the rows.
@inline row_tile(a::TileArray{T, 1}, ::Tile{S, Tuple{tm, tn}}, index::Tuple) where {T, S, tm, tn} =
    as_result(S, nt.load(a, (index[1],), (tm,)))
@inline row_tile(a::TileArray{T, 2}, ::Tile{S, Tuple{tm, tn}}, index::Tuple) where {T, S, tm, tn} =
    as_result(S, nt.load(a, (index[1], 1), (tm, 1)))
@inline as_result(::Type{S}, t::Tile{S}) where {S} = t
@inline as_result(::Type{S}, t::Tile) where {S} = S.(t)

function tree_code(@nospecialize(T))
    T === Result && return :result
    T <: Lit && return QuoteNode(T.parameters[1])
    T <: Num && return :(f.numbers[$(T.parameters[1])])
    T <: Row && return :(row_tile(f.arrays[$(T.parameters[1])], result, index))
    F, A = T.parameters
    g = F <: Type ? F.parameters[1] : F.instance
    return :(Base.Broadcast.broadcasted($g, $(map(tree_code, A.parameters)...)))
end
@generated (f::TreeFunction{T})(result, index::Tuple) where {T} = :(Base.Broadcast.materialize($(tree_code(T))))
@inline (f::TreeFunction{T, N, Tuple{}})(result) where {T, N} = f(result, ())
(f::TreeFunction)(result) = throw(
    KernelError(
        "the expression of this stage takes an array along the rows of the result, so the kernel has to say which \
        tile the result is: call `f(result, index)` with the index it is stored at"
    )
)

# What an expression takes besides its operation, as it is recorded.
struct TreeLeaves
    found::Base.RefValue{Any}
    numbers::Vector{Float32}
    arrays::Vector{NPUArray}
end
TreeLeaves() = TreeLeaves(Ref{Any}(nothing), Float32[], NPUArray[])

# The tree of the expression `x` around an operation.
function tree_of!(leaves::TreeLeaves, @nospecialize(x), compiled::Bool)
    if x isa Operation
        (leaves.found[] === nothing || leaves.found[] === x) || error(
            "IRON: an expression is fused into one operation, and this one has two"
        )
        leaves.found[] = x
        return Result
    elseif x isa Broadcast.Broadcasted
        F = Core.Typeof(x.f)
        (x.f isa Type || Base.issingletontype(F)) || error("IRON: $(x.f) captures values, which a core cannot receive")
        return Call{F, Tuple{Any[tree_of!(leaves, a, is_compiled(x.f, i)) for (i, a) in enumerate(x.args)]...}}
    elseif x isa Base.RefValue
        return tree_of!(leaves, x[], compiled)
    elseif x isa Type
        return Lit{x}
    elseif x isa Number
        runtime_number(x, compiled) || return Lit{x}
        return Num{length(push!(leaves.numbers, Float32(x)))}
    elseif x isa NPUArray
        (ndims(x) == 1 || (ndims(x) == 2 && size(x, 2) == 1)) || error(
            "IRON: an array broadcast with an operation is a vector along the rows of its result; got one of size $(size(x))"
        )
        i = findfirst(a -> a === x, leaves.arrays)
        return Row{something(i, length(push!(leaves.arrays, x)))}
    end
    return error("IRON: cannot fuse a $(typeof(x)) into an operation")
end

# Whether the number `x` of an expression is one the cores take at run time.
# The prototype knows the rule of products of `BFloat16` matrices only.
@inline runtime_number(x, compiled::Bool) = !compiled && x isa Union{BFloat16, Float32}

# --- what a call writes --------------------------------------------------------------------

mutable struct Recorder
    # How many `@fuse` functions on this path are being run by the task.
    depth::Int
    # Set while the launches of a list are made or run: stores are not recorded then.
    busy::Bool
    # For every stage, `Tuple{typeof(dest), typeof(expression)}`.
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
@inline record_tree!(r::Recorder, x::NPUArray, compiled::Bool) = record_array!(r, x)
@inline record_tree!(r::Recorder, x::Type, compiled::Bool) = nothing
@inline record_tree!(r::Recorder, x::Base.RefValue, compiled::Bool) = record_tree!(r, x[], compiled)
@inline record_tree!(r::Recorder, x::Unevaluated, compiled::Bool) = record_tree!(r, x.broadcast, compiled)
@inline record_tree!(r::Recorder, x::ColumnReduction, compiled::Bool) = record_tree!(r, x.x, compiled)
@inline function record_tree!(r::Recorder, x::Number, compiled::Bool)
    runtime_number(x, compiled) ? push!(r.floats, Float32(x)) : record_int!(r, number_bits(x))
    return nothing
end
@inline function record_tree!(r::Recorder, p::MatMul, compiled::Bool)
    record_array!(r, p.a::NPUArray)
    record_array!(r, p.b::NPUArray)
    record_int!(r, length(p.more))
    for x in p.more
        record_array!(r, x)
    end
    return nothing
end
@inline record_tree!(r::Recorder, bc::Broadcast.Broadcasted, compiled::Bool) = record_arguments!(r, bc.f, 1, bc.args...)
@inline record_arguments!(r::Recorder, f, i::Int) = nothing
@inline function record_arguments!(r::Recorder, f::F, i::Int, x, rest::Vararg{Any, N}) where {F, N}
    record_tree!(r, x, is_compiled(f, i))
    return record_arguments!(r, f, i + 1, rest...)
end
# An operation: its fields, which are its arrays.
@inline record_tree!(r::Recorder, op::Operation, compiled::Bool) = record_fields!(r, op, Val(fieldcount(typeof(op))))
@inline record_fields!(r::Recorder, op, ::Val{N}) where {N} =
    (ntuple(i -> record_tree!(r, getfield(op, i), true), Val(N)); nothing)

# The stage `dest = x`, where `x` is a product, an operation or an expression over one.
@inline function record_stage!(r::Recorder, dest::NPUArray, x)
    push!(r.kinds, Tuple{typeof(dest), typeof(x)})
    record_tree!(r, x, false)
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
    # Outside a function on this path, the stage is a launch of its own.
    r === nothing && return compiled_fusing(store_stage!, dest, x)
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
rebuilt(::Type{A}, c::Cursor, compiled::Bool) where {A <: NPUArray} = next_array!(c, A)
rebuilt(::Type{Type{T}}, c::Cursor, compiled::Bool) where {T} = T
rebuilt(::Type{Base.RefValue{T}}, c::Cursor, compiled::Bool) where {T} = Ref{T}(rebuilt(T, c, compiled))
rebuilt(::Type{Unevaluated{T, N, B}}, c::Cursor, compiled::Bool) where {T, N, B} = Unevaluated{T, N, B}(rebuilt(B, c, compiled))
rebuilt(::Type{ColumnReduction{T, F, X}}, c::Cursor, compiled::Bool) where {T, F, X} =
    ColumnReduction{T, F, X}(F.instance, rebuilt(X, c, compiled))
function rebuilt(::Type{T}, c::Cursor, compiled::Bool) where {T <: Number}
    (!compiled && T <: Union{BFloat16, Float32}) && return T(next_float!(c))
    return number_from(T, next_int!(c))
end
function rebuilt(::Type{MatMul{S, T, TA, TB}}, c::Cursor, compiled::Bool) where {S, T, TA, TB}
    p = MatMul(next_array!(c, TA), next_array!(c, TB))
    T === BFloat16 || error("IRON: the prototype of the compiled `@fuse` takes products of BFloat16 matrices")
    for _ in 1:(next_int!(c) ÷ 2)
        p = p + MatMul(next_array!(c, NPUArray), next_array!(c, NPUArray))
    end
    return p
end
function rebuilt(::Type{Broadcast.Broadcasted{Style, Axes, F, Args}}, c::Cursor, compiled::Bool) where {Style, Axes, F, Args}
    f = F <: Type ? F.parameters[1] : F.instance
    args = Tuple(Any[rebuilt(A, c, is_compiled(f, i)) for (i, A) in enumerate(Args.parameters)])
    bc = Broadcast.Broadcasted{Style}(f, args)
    return Axes === Nothing ? bc : Broadcast.instantiate(bc)
end
function rebuilt(::Type{T}, c::Cursor, compiled::Bool) where {T <: Operation}
    return T(Any[rebuilt(fieldtype(T, i), c, true) for i in 1:fieldcount(T)]...)
end

# --- the launches of a list ----------------------------------------------------------------

# One launch of a list: what runs, and which of the recorder's arrays and
# numbers it takes. `checks` has, for every stage, the arrays it reads and the
# one it stores, as places among those of the launch.
struct EntryLaunch
    launch::TileLaunch
    lock::ReentrantLock
    positions::Vector{Int}
    float_positions::Vector{Int}
    given::Vector{NPUArray}
    floats::Vector{Float32}
    checks::Vector{Tuple{Vector{Int}, Int}}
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
                given[i] = r.arrays[q]
            end
            @inbounds for (i, q) in enumerate(l.float_positions)
                floats[i] = r.floats[q]
            end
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
        D, X = kind.parameters
        x = rebuilt(X, c, false)
        (next_array!(c, D), x)
    end
end

is_operation_stage(@nospecialize(x)) = x isa Operation || x isa OperationBroadcast

# The statements that the queue has for the stages `group` of products.
function queued_statements(group)
    storage = task_local_storage()
    outer = get(storage, PENDING_KEY, nothing)
    statements = storage[PENDING_KEY] = Statement[]
    try
        for (dest, x) in group
            x isa MatMul ? fused_matmul!(dest, nothing, x, NPUArray[]) : copyto!(dest, x)
        end
    finally
        outer === nothing ? delete!(storage, PENDING_KEY) : (storage[PENDING_KEY] = outer)
    end
    return statements
end

# Run the stages of `r` as the queue does: those of a list that has no launches here.
function run_queued!(r::Recorder)
    stages = recorded_stages(r)
    any(((_, x),) -> is_operation_stage(x), stages) && error(
        "IRON: the prototype of the compiled `@fuse` has no launch for these stages, and the queue runs products only"
    )
    run_statements!(queued_statements(stages))
    return nothing
end

place(arrays::Vector{NPUArray}, a) = findfirst(b -> b === a, arrays)::Int

"""
    make_entry(r, world) -> Entry

The launches of the list that `r` holds. Stages that follow each other and are
of products are launches as `schedule` makes them, the planner of products;
those of other operations are one launch of their kernels.
"""
function make_entry(r::Recorder, world::UInt)
    stages = recorded_stages(r)
    if !allequal(((_, x),) -> is_operation_stage(x), stages)
        joint = joint_launch(r, stages)
        joint === nothing || return Entry(world, copy(r.kinds), r.ints[1:r.n], EntryLaunch[joint])
    end
    launches = EntryLaunch[]
    floats = 0
    first = 1
    while first <= length(stages)
        operation = is_operation_stage(stages[first][2])
        last = first
        while last < length(stages) && is_operation_stage(stages[last + 1][2]) == operation
            last += 1
        end
        made, taken = operation ? operation_launches(r, stages[first:last], floats) :
            product_launches(r, stages[first:last], floats)
        made === nothing && return Entry(world, copy(r.kinds), r.ints[1:r.n], nothing)
        append!(launches, made)
        floats += taken
        first = last + 1
    end
    return Entry(world, copy(r.kinds), r.ints[1:r.n], launches)
end

# The groups of `stages` that follow each other and are all of products, or all
# of other operations: `(operation, range)` each.
function stage_groups(stages)
    groups = Tuple{Bool, UnitRange{Int}}[]
    first = 1
    while first <= length(stages)
        operation = is_operation_stage(stages[first][2])
        last = first
        while last < length(stages) && is_operation_stage(stages[last + 1][2]) == operation
            last += 1
        end
        push!(groups, (operation, first:last))
        first = last + 1
    end
    return groups
end

"""
    joint_launch(r, stages) -> Union{Nothing, EntryLaunch}

One launch of all of `stages`, products and other operations: the calls of
tile kernels that the planner of products makes of its stages, and the calls of
the kernels of the operations, in the order of the stages, on one design of
all their kernels. `nothing` if they are not one launch: a stage of products
that tile kernels do not run, or kernels that do not fit one design.
"""
function joint_launch(r::Recorder, stages)
    arrays, tile_stages, float_positions = NPUArray[], TileStage[], Int[]
    checks = Tuple{Vector{Int}, Int}[]
    position(a) = (i = findfirst(b -> b === a, arrays); i === nothing ? length(push!(arrays, a)) : i)
    floats = 0
    for (operation, range) in stage_groups(stages)
        if operation
            calls = TileCall[operation_call(dest, x) for (dest, x) in stages[range]]
            for call in calls
                mine = Int[position(a) for a in array_arguments(call)]
                push!(tile_stages, TileStage(analyzed(call), call.grid, integer_values(call), mine))
                push!(checks, (mine[2:end], mine[1]))
                numbers = float_values(TileCall[call])
                append!(float_positions, floats .+ eachindex(numbers))
                floats += length(numbers)
            end
        else
            statements = queued_statements(stages[range])
            run_arrays, numbers, launches = schedule(statements)
            for launch in launches
                launch.tiles === nothing && return nothing
                isempty(launch.tiles.packed) || return nothing
                given = Int[position(a) for a in run_arrays[launch.arrays]]
                for s in launch.tiles.stages
                    push!(tile_stages, TileStage(s.kernel, s.grid, s.integers, given[s.arrays]))
                end
                for s in launch.stages
                    push!(checks, (given[Int[s.arrays[1], s.arrays[2], s.more..., filter(>(0), s.arguments)...]], given[s.arrays[3]]))
                end
                append!(float_positions, Int[floats + launch.numbers[q] for q in launch.tiles.floats])
            end
            floats += length(numbers)
        end
    end
    launch = try
        new_launch(tile_stages, arrays, nothing; whole_stores = true)
    catch e
        e isa Union{KernelError, ProgramOverflow, StackShortfall} || rethrow()
        @debug "IRON: these stages are not one launch" exception = e
        return nothing
    end
    return EntryLaunch(
        launch, launch.lock, Int[place(r.arrays, a) for a in arrays], float_positions, copy(arrays),
        Vector{Float32}(undef, length(float_positions)), checks,
    )
end

# The launches of the stages `group` of products, whose run-time numbers
# follow the first `before` of the recorder, and how many those are; `nothing`
# for the launches if tile kernels do not run all of them.
function product_launches(r::Recorder, group, before::Int)
    statements = queued_statements(group)
    arrays, numbers, launches = schedule(statements)
    made = EntryLaunch[]
    for launch in launches
        launch.tiles === nothing && return nothing, 0
        given = NPUArray[a for a in arrays[launch.arrays]]
        plan = tile_plan!(launch, given)
        (plan === nothing || !isempty(plan.packed)) && return nothing, 0
        float_positions = Int[before + launch.numbers[q] for q in launch.tiles.floats]
        all(q -> Float32(numbers[q - before]) == r.floats[q], float_positions) || error(
            "IRON: the run-time numbers of a launch are not in the order they were recorded in; this is a bug in IRON"
        )
        checks = map(launch.stages) do s
            (Int[s.arrays[1], s.arrays[2], s.more..., filter(>(0), s.arguments)...], s.arrays[3])
        end
        push!(
            made, EntryLaunch(
                plan.launch, plan.lock, Int[place(r.arrays, a) for a in given], float_positions,
                given, Vector{Float32}(undef, length(float_positions)), checks,
            )
        )
    end
    return made, length(numbers)
end

# The call of the kernel of the stage `dest = x` over an operation.
function operation_call(dest::NPUArray, @nospecialize(x))
    leaves = TreeLeaves()
    tree = tree_of!(leaves, x, false)
    op = leaves.found[]::Operation
    size(dest) == size(op) || throw(DimensionMismatch("the operation has the size $(size(op)) and its destination $(size(dest))"))
    O = x isa Operation ? eltype(op) : Broadcast.combine_eltypes(x.f, x.args)
    O === eltype(dest) || (tree = Call{Type{eltype(dest)}, Tuple{tree}})
    f = tree === Result ? identity : TreeFunction{tree}(Tuple(leaves.numbers), Tuple(leaves.arrays))
    operands = Any[getfield(op, i) for i in 1:fieldcount(typeof(op))]
    any(a -> a isa NPUArray && same_buffer(a, dest), Any[operands; leaves.arrays]) && error(
        "IRON: the destination of an operation cannot be one of its arrays"
    )
    for a in leaves.arrays
        length(a) == size(op, 1) || error(
            "IRON: a vector broadcast with this operation needs $(size(op, 1)) elements, one per row; got $(length(a))"
        )
    end
    return tile_call(kernel(op), (dest, operands..., f))
end

# The launch of the stages `group` of operations: see `product_launches`.
function operation_launches(r::Recorder, group, before::Int)
    calls = TileCall[operation_call(dest, x) for (dest, x) in group]
    arrays = NPUArray[]
    for call in calls, a in array_arguments(call)
        any(b -> b === a, arrays) || push!(arrays, a)
    end
    kernels = TileKernel[analyzed(call) for call in calls]
    stages = TileStage[TileStage(k, c, arrays) for (k, c) in zip(kernels, calls)]
    launch = new_launch(stages, arrays, nothing; whole_stores = true)
    numbers = float_values(calls)
    checks = map(calls) do call
        mine = Int[place(arrays, a) for a in array_arguments(call)]
        (mine[2:end], mine[1])
    end
    made = EntryLaunch(
        launch, launch.lock, Int[place(r.arrays, a) for a in arrays], collect(before .+ eachindex(numbers)),
        copy(arrays), copy(numbers), checks,
    )
    return EntryLaunch[made], length(numbers)
end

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

const LAZY_TYPES = Union{MatMul, Unevaluated, ColumnReduction, Operation, Broadcast.Broadcasted{MatMulStyle}, OperationBroadcast}

# Whether a value of type `T` may be or hold an array of the NPU, as far as its type says.
function holds_arrays(@nospecialize(T), depth::Int = 0)
    T = Base.unwrap_unionall(T)
    T isa Union && return holds_arrays(T.a, depth) || holds_arrays(T.b, depth)
    T isa DataType || return true
    (T <: NPUArray || T <: LAZY_TYPES) && return true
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
            if f in STORES && any(T -> T <: LAZY_TYPES, given)
                lazy = given[findlast(T -> T <: LAZY_TYPES, given)]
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
