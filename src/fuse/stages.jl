# The launches of a list of stages. A stage is `(destination, expression)`: the
# expression is an `IRON.Operation`, a broadcast over one, or a broadcast over
# `NPUArray`s without one. Nothing here depends on how the list was made:
# the code that the pass over typed code makes of a fused function writes one
# while it runs (`src/fuse/program.jl`, `src/fuse/transform.jl`).

# --- what an expression is made of ----------------------------------------------------------

# The operation of the expression `x`, or `nothing` if it has none.
@inline operation_of(x::Operation) = x
@inline operation_of(x::Unevaluated) = operation_of(x.broadcast)
@inline operation_of(x::ColumnReduction) = operation_of(x.x)
@inline operation_of(bc::Broadcast.Broadcasted) = first_operation(bc.args...)
@inline operation_of(x) = nothing
@inline first_operation() = nothing
@inline function first_operation(x, rest::Vararg{Any, N}) where {N}
    op = operation_of(x)
    return op === nothing ? first_operation(rest...) : op
end

# The type of `operation_of` for an expression of type `X`, or `Nothing`.
operation_type(::Type{X}) where {X <: Operation} = X
operation_type(::Type{Unevaluated{T, N, B}}) where {T, N, B} = operation_type(B)
operation_type(::Type{ColumnReduction{T, F, X}}) where {T, F, X} = operation_type(X)
function operation_type(::Type{B}) where {B <: Broadcast.Broadcasted}
    B isa DataType || return Nothing
    for A in B.parameters[4].parameters
        T = operation_type(A)
        T === Nothing || return T
    end
    return Nothing
end
operation_type(@nospecialize(T)) = Nothing

# Whether a value of type `T` is an expression that is stored as a stage.
function is_stage_type(@nospecialize(T))
    T isa DataType || return false
    (T <: Operation || T <: Unevaluated || T <: ColumnReduction) && return true
    return T <: Broadcast.Broadcasted && (T <: Broadcast.Broadcasted{<:NPUArrayStyle} || operation_type(T) !== Nothing)
end

"""
    stage_numbers!(out, x, compiled, R) -> out

Add to `out` the numbers of the expression `x` that a launch passes when it
runs, as `Float32`, in the order that every list of stages has them in: that
of the expression, an argument of a broadcast after the one before it. Such a
number is of the type `R` (see [`IRON.runtime_numbers`](@ref)) and an argument
of a broadcast function that does not compile it in (`is_compiled`). A number
that is a field of an operation, or of any other struct, is part of the kernel.
"""
function stage_numbers!(out::Vector{Float32}, @nospecialize(x), compiled::Bool, @nospecialize(R))
    if x isa Number
        (!compiled && x isa R) && push!(out, Float32(x))
    elseif x isa Broadcast.Broadcasted
        for (i, a) in enumerate(x.args)
            stage_numbers!(out, a, is_compiled(x.f, i), R)
        end
    elseif x isa Base.RefValue
        stage_numbers!(out, x[], compiled, R)
    elseif x isa NPUArray || x isa Array || x isa Type || x isa Function
    elseif isstructtype(typeof(x)) && !ismutabletype(typeof(x))
        for i in 1:fieldcount(typeof(x))
            stage_numbers!(out, getfield(x, i), true, R)
        end
    end
    return out
end
stage_numbers(@nospecialize(x)) = stage_numbers!(Float32[], x, false, runtime_numbers(operation_of(x)))

# --- the function of a stage ---------------------------------------------------------------

# The expression around an operation as a type: the result of the operation,
# a number that is compiled in, the run-time number `I` of type `T`, the array
# `I` that has an element for every row of the result, the array `I` of the
# size of the result, and a call.
struct Result end
struct Lit{V} end
struct Num{I, T} end
struct Row{I} end
struct Full{I} end
struct Call{F, A <: Tuple} end

"""
    IRON.StageFunction{T}(numbers, arrays)

The function of a stage as a kernel takes it, an ordinary argument:
`f(result, index)` is the broadcast expression `T` over the tile `result` of
an operation that the kernel stores at `index`. The numbers that the
expression takes at run time and its arrays are fields of `f`: a launch takes
them apart and the kernel has them together again, as any struct that a tile
kernel takes. An array has an element for every row of the result (a bias), or
is of its size, and `f` loads its tile at `index`: so the kernel computes
tiles that it stores at the indices of [`nt.store`](@ref) with the default
`edge`, and passes `f` the one of each.

`f(result)` is the same for an expression without arrays.
"""
struct StageFunction{T, N, A <: Tuple} <: Function
    numbers::NTuple{N, Float32}
    arrays::A
    StageFunction{T}(numbers::NTuple{N, Float32}, arrays::A) where {T, N, A <: Tuple} = new{T, N, A}(numbers, arrays)
end
Adapt.adapt_structure(to, f::StageFunction{T}) where {T} = StageFunction{T}(f.numbers, map(a -> adapt(to, a), f.arrays))

# The tile of the rows of `result`, stored at `index`, of an array along the rows.
@inline row_tile(a::TileArray{T, 1}, ::Tile{S, Tuple{tm, tn}}, index::Tuple) where {T, S, tm, tn} =
    as_result(S, nt.load(a, (index[1],), (tm,)))
@inline row_tile(a::TileArray{T, 2}, ::Tile{S, Tuple{tm, tn}}, index::Tuple) where {T, S, tm, tn} =
    as_result(S, nt.load(a, (index[1], 1), (tm, 1)))
# The tile of an array of the size of the result.
@inline full_tile(a::TileArray{T, 2}, ::Tile{S, Tuple{tm, tn}}, index::Tuple) where {T, S, tm, tn} =
    as_result(S, nt.load(a, index, (tm, tn)))
# A tile of `BFloat16` next to sums in `Float32` is added as `Float32`.
@inline as_result(::Type{Float32}, t::Tile{BFloat16}) = Float32.(t)
@inline as_result(::Type, t::Tile) = t

function tree_code(@nospecialize(T))
    T === Result && return :result
    T <: Lit && return QuoteNode(T.parameters[1])
    if T <: Num
        I, N = T.parameters
        return N === Float32 ? :(f.numbers[$I]) : :($N(f.numbers[$I]))
    end
    T <: Row && return :(row_tile(f.arrays[$(T.parameters[1])], result, index))
    T <: Full && return :(full_tile(f.arrays[$(T.parameters[1])], result, index))
    F, A = T.parameters
    g = F <: Type ? F.parameters[1] : F.instance
    return :(Base.Broadcast.broadcasted($g, $(map(tree_code, A.parameters)...)))
end
@generated (f::StageFunction{T})(result, index::Tuple) where {T} = :(Base.Broadcast.materialize($(tree_code(T))))
@inline (f::StageFunction{T, N, Tuple{}})(result) where {T, N} = f(result, ())
(f::StageFunction)(result) = throw(
    KernelError(
        "the expression of this stage takes an array, so the kernel has to say which tile the result is: call \
        `f(result, index)` with the index it is stored at"
    )
)

# What an expression takes besides its operation.
mutable struct StageLeaves
    # The operation, or the first array of the size of the result for an
    # expression without one: what the kernel passes the function a tile of.
    result::Any
    const plain::Bool
    const numbers::Vector{Float32}
    const arrays::Vector{NPUArray}
end

# The tree of the expression `x` of a stage whose result has the size `dims`.
function call_tree!(leaves::StageLeaves, @nospecialize(x), compiled::Bool, @nospecialize(R), dims::Dims)
    if x isa Operation
        leaves.result === x || error("IRON: an expression is fused into one operation, and this one has two")
        return Result
    elseif x isa Broadcast.Broadcasted
        F = Core.Typeof(x.f)
        (x.f isa Type || Base.issingletontype(F)) || error("IRON: $(x.f) captures values, which a core cannot receive")
        return Call{F, Tuple{Any[call_tree!(leaves, a, is_compiled(x.f, i), R, dims) for (i, a) in enumerate(x.args)]...}}
    elseif x isa Base.RefValue
        return call_tree!(leaves, x[], compiled, R, dims)
    elseif x isa Type
        return Lit{x}
    elseif x isa Number
        (!compiled && x isa R) || return Lit{x}
        return Num{length(push!(leaves.numbers, Float32(x))), typeof(x)}
    elseif x isa NPUArray
        if size(x) == dims
            (leaves.plain && leaves.result === nothing) && (leaves.result = x)
            leaves.result === x && return Result
            return Full{leaf!(leaves, x)}
        end
        ((ndims(x) == 1 || (ndims(x) == 2 && size(x, 2) == 1)) && size(x, 1) == dims[1]) || error(
            "IRON: an array of an expression is of the size of the result, $(join(dims, " x ")), or a vector along its \
            rows; got one of size $(join(size(x), " x "))"
        )
        return Row{leaf!(leaves, x)}
    end
    return error("IRON: a $(typeof(x)) cannot be part of the expression of a stage that tile kernels run")
end
function leaf!(leaves::StageLeaves, x::NPUArray)
    i = findfirst(a -> a === x, leaves.arrays)
    return i === nothing ? length(push!(leaves.arrays, x)) : i
end

# --- the general stage: a function of every element ------------------------------------------

"""
    elementwise!(y, x, f, tiles)

The stage `y = f(x)` as a tile kernel, with `f` a function of a tile of `x`
and its index (see [`IRON.StageFunction`](@ref)): a broadcast over `NPUArray`s
without an operation, and the expression around an operation whose kernel
takes no function (see [`IRON.applies_function`](@ref)). A grid point is `tn`
columns, `tiles` is `(tm, tn)`.
"""
function elementwise!(y, x, f::F, tiles) where {F}
    tm, tn = tiles
    j = nt.bid(1)
    for i in 1:nt.num_tiles(x, 1, (tm, tn))
        nt.store(y, (i, j), f(nt.load(x, (i, j), (tm, tn)), (i, j)))
    end
    return nothing
end
const ELEMENTWISE_COLUMNS = 16
const ELEMENTWISE_ROWS = 64
# A broadcast over tiles computes 16 rows at a time, so a tile has a multiple
# of 16 rows: all rows if a tile holds them, or else as many as divide them,
# so that no array is copied to be padded where that can be avoided.
function elementwise_rows(M::Int)
    M <= ELEMENTWISE_ROWS && return cld(M, 16) * 16
    return something(findlast(tm -> M % tm == 0, 16:16:ELEMENTWISE_ROWS), div(ELEMENTWISE_ROWS, 16)) * 16
end
NPUTile.default_tiles(::typeof(elementwise!), y, x, f) = (elementwise_rows(size(x, 1)), min(ELEMENTWISE_COLUMNS, size(x, 2)))
NPUTile.default_grid(::typeof(elementwise!), y, x, f, tiles) = (cld(size(x, 2), tiles[][2]),)

# --- the calls of a stage --------------------------------------------------------------------

"""
    stage_calls(dest, x) -> (calls, results)

The stage `dest = x` as calls of tile kernels, for [`IRON.KernelPlanner`](@ref):
one call of the kernel of the operation of `x` with the function of `x`, or of
[`elementwise!`](@ref) for an expression without an operation. An operation
whose kernel takes no function is two calls, with its result between them in
an array of `results`.
"""
function stage_calls(dest::NPUArray, @nospecialize(x))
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
    given = op === nothing ? Any[leaves.result] : Any[operands(op)...]
    any(a -> a isa NPUArray && same_buffer(a, dest), Any[given; leaves.arrays]) && error(
        "IRON: the destination of a stage cannot be one of its arrays"
    )
    if op === nothing
        first = leaves.result
        first isa NPUArray || error("IRON: this broadcast has no `NPUArray` of the size of its result, $(join(size(dest), " x "))")
        ndims(dest) == 2 || error("IRON: a broadcast over `NPUArray`s without an operation is one over matrices")
        return TileCall[tile_call(elementwise!, (dest, first, f))], NPUArray[]
    elseif applies_function(op)
        return TileCall[tile_call(kernel(op), (dest, given..., f))], NPUArray[]
    elseif tree === Result
        return TileCall[tile_call(kernel(op), (dest, given...))], NPUArray[]
    end
    ndims(dest) == 2 || error("IRON: the expression around an operation whose kernel takes no function is one over matrices")
    result = _npu_empty(eltype(op), size(op))
    return TileCall[tile_call(kernel(op), (result, given...)), tile_call(elementwise!, (dest, result, f))], NPUArray[result]
end

# --- launches --------------------------------------------------------------------------------

"""
    IRON.PlannedLaunch

A launch as a planner makes it of stages: the calls `stages` of tile kernels
on `arrays`, the arrays of the stages by identity. `fresh` are the places of
arrays that every run of the launch makes anew (results between its calls),
`floats` the numbers of the list of stages that the `Float32` arguments of the
calls are, in order, and `checks` for every stage of the list the places of
the arrays it reads and of the one it stores.

`own` is `nothing` for a launch on a design of its kernels. A planner that
has a design of its own, or a step on the host before every run, gives a
function without arguments that returns the [`IRON.ReadyLaunch`](@ref), or
`nothing` if tile kernels do not run the launch after all; `host` says whether
there is such a step, and such a launch is not joined with others.
"""
struct PlannedLaunch
    stages::Vector{TileStage}
    arrays::Vector{NPUArray}
    fresh::Vector{Int}
    floats::Vector{Int}
    checks::Vector{Tuple{Vector{Int}, Int}}
    host::Bool
    own::Any
end

"""
    IRON.ReadyLaunch

A launch that can run: `launch` under `lock`, on `arrays`, which are those of
the stages by identity, and after them arrays that the launch has of its own.
`fresh`, `floats` and `checks` are those of [`IRON.PlannedLaunch`](@ref), and
`prepare(arrays, numbers)`, if it is not `nothing`, is called with the arrays
and all numbers of the list before every run.
"""
struct ReadyLaunch
    launch::TileLaunch
    lock::ReentrantLock
    arrays::Vector{NPUArray}
    fresh::Vector{Int}
    floats::Vector{Int}
    checks::Vector{Tuple{Vector{Int}, Int}}
    prepare::Any
end

# The place of `x` in `list`, which it is added to if it is not in it.
function place!(list::Vector, @nospecialize(x))
    i = findfirst(y -> y === x, list)
    return i === nothing ? length(push!(list, x)) : i
end

# The planner of the stage `dest = x`.
stage_planner(@nospecialize(x)) = planner(operation_of(x))::StagePlanner

# `plan_stages(planner, stages, before)`: `before` numbers of the list precede
# those of `stages`.
function plan_stages(::KernelPlanner, stages, before::Int)
    arrays, fresh, tile_stages, floats = NPUArray[], Int[], TileStage[], Int[]
    checks = Tuple{Vector{Int}, Int}[]
    position(a) = place!(arrays, a)
    for (dest, x) in stages
        calls, results = stage_calls(dest, x)
        reads, stored, taken = Int[], 0, before
        for call in calls
            mine = Int[position(a) for a in array_arguments(call)]
            push!(tile_stages, TileStage(analyzed(call), call.grid, integer_values(call), mine))
            append!(reads, mine[2:end])
            stored = mine[1]
            numbers = float_values(TileCall[call])
            append!(floats, before .+ eachindex(numbers))
            before += length(numbers)
        end
        before - taken == length(stage_numbers(x)) || error(
            "IRON: the kernel of this stage takes $(before - taken) `Float32` numbers and its expression has \
            $(length(stage_numbers(x))): a `Float32` field of an operation is not passed to a kernel yet"
        )
        between = Int[position(a) for a in results]
        append!(fresh, between)
        push!(checks, (setdiff(reads, between), stored))
    end
    return PlannedLaunch[PlannedLaunch(tile_stages, arrays, fresh, floats, checks, false, nothing)]
end

# One launch of all of `planned`, or `nothing` if they are not one: a step on
# the host, or kernels that do not fit one design.
function joined(planned::Vector{PlannedLaunch})
    any(l -> l.host, planned) && return nothing
    arrays, fresh, tile_stages, floats = NPUArray[], Int[], TileStage[], Int[]
    checks = Tuple{Vector{Int}, Int}[]
    for l in planned
        places = Int[place!(arrays, a) for a in l.arrays]
        for s in l.stages
            push!(tile_stages, TileStage(s.kernel, s.grid, s.integers, places[s.arrays]))
        end
        append!(fresh, places[l.fresh])
        append!(floats, l.floats)
        for (reads, stored) in l.checks
            push!(checks, (places[reads], places[stored]))
        end
    end
    launch = try
        new_launch(tile_stages, arrays, nothing; whole_stores = true)
    catch e
        e isa Union{KernelError, ProgramOverflow, StackShortfall} || rethrow()
        @debug "IRON: these stages are not one launch" exception = e
        return nothing
    end
    return ReadyLaunch(launch, launch.lock, arrays, fresh, floats, checks, nothing)
end

function ready(l::PlannedLaunch)
    l.own === nothing || return l.own()::Union{Nothing, ReadyLaunch}
    launch = new_launch(l.stages, l.arrays, nothing; whole_stores = true)
    return ReadyLaunch(launch, launch.lock, l.arrays, l.fresh, l.floats, l.checks, nothing)
end

# The ranges of `stages` that follow each other and have the same planner.
function stage_runs(stages)
    runs = Tuple{StagePlanner, UnitRange{Int}}[]
    first = 1
    while first <= length(stages)
        p = stage_planner(stages[first][2])
        last = first
        while last < length(stages) && stage_planner(stages[last + 1][2]) === p
            last += 1
        end
        push!(runs, (p, first:last))
        first = last + 1
    end
    return runs
end

"""
    ready_launches(stages) -> Union{Nothing, Vector{ReadyLaunch}}

The launches of the list `stages`, each a `(destination, expression)`, in the
order they run in. Stages that follow each other and have the same planner
are planned together (see [`IRON.plan_stages`](@ref)); stages of more than one
planner are one launch on a design of all their kernels if that is possible.
`nothing` if tile kernels do not run all of them (see `run_unplanned!`).
"""
function ready_launches(stages)
    planned = PlannedLaunch[]
    runs = stage_runs(stages)
    before = 0
    for (p, range) in runs
        made = plan_stages(p, stages[range], before)
        made === nothing && return nothing
        append!(planned, made)
        before += sum(((_, x),) -> length(stage_numbers(x)), stages[range]; init = 0)
    end
    if length(runs) > 1
        joint = joined(planned)
        joint === nothing || return ReadyLaunch[joint]
    end
    launches = ReadyLaunch[]
    for l in planned
        made = ready(l)
        made === nothing && return nothing
        push!(launches, made)
    end
    return launches
end

"""
    run_unplanned!(stages)

Run `stages` that have no launches of tile kernels (see
[`ready_launches`](@ref)) in the way their planners have for that, if they
have one: `unplanned!(planner, stages)`.
"""
function run_unplanned!(stages)
    for (p, range) in stage_runs(stages)
        unplanned!(p, stages[range])
    end
    return nothing
end
unplanned!(p::StagePlanner, stages) = error("IRON: tile kernels do not run these stages, and nothing else does: $(typeof(p))")
