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

"""
    stage_numbers!(out, x, compiled, R) -> out

Add to `out` the numbers of the expression `x` that a launch passes when it
runs, as `Float32`, in the order that every list of stages has them in: that
of the expression, an argument of a broadcast after the one before it. Such a
number is of the type `R` (see [`IRON.runtime_numbers`](@ref)) and an argument
of a broadcast function that does not compile it in (`is_compiled`). A number
that is a field of an operation, or of any other struct, is part of the kernel.
An expression of a whole array (`Unevaluated`) that occurs again, in `seen`,
has its numbers once.
"""
function stage_numbers!(out::Vector{Float32}, @nospecialize(x), compiled::Bool, @nospecialize(R), seen::Vector{Any} = Any[])
    if x isa Number
        (!compiled && x isa R) && push!(out, sent_number(x))
    elseif x isa Broadcast.Broadcasted
        for (i, a) in enumerate(x.args)
            stage_numbers!(out, a, is_compiled(x.f, i), R, seen)
        end
    elseif x isa Base.RefValue
        stage_numbers!(out, x[], compiled, R, seen)
    elseif x isa NPUArray || x isa Array || x isa Type || x isa Function
    elseif x isa Unevaluated
        any(y -> y === x, seen) && return out
        push!(seen, x)
        stage_numbers!(out, x.broadcast, true, R, seen)
    elseif isstructtype(typeof(x)) && !ismutabletype(typeof(x))
        for i in 1:fieldcount(typeof(x))
            stage_numbers!(out, getfield(x, i), true, R, seen)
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
    # How many of the numbers are written before the first place of the operation.
    before::Int
end
StageLeaves(result, plain::Bool) = StageLeaves(result, plain, Float32[], NPUArray[], typemax(Int))

# The tree of the expression `x` of a stage whose result has the size `dims`.
function call_tree!(leaves::StageLeaves, @nospecialize(x), compiled::Bool, @nospecialize(R), dims::Dims)
    if x isa Operation
        leaves.result === x || error("IRON: an expression is fused into one operation, and this one has two")
        leaves.before = min(leaves.before, length(leaves.numbers))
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
        return Num{length(push!(leaves.numbers, sent_number(x))), typeof(x)}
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

# The expression `x` in place of an array of `op`, as the kernel takes it (see `takes_inner`): the array
# of its size that the kernel loads, and the function of the tiles of that.
function inner_function(op::Operation, x::Unevaluated)
    leaves = StageLeaves(nothing, true)
    tree = call_tree!(leaves, x.broadcast, false, runtime_numbers(op), size(x))
    return leaves.result::NPUArray, StageFunction{tree}(Tuple(leaves.numbers), Tuple(leaves.arrays))
end
kernel_argtype(::Unevaluated) = throw(
    KernelError(
        "an operation with `IRON.takes_inner` has an expression in place of its first array: a method of `IRON.choices` passes \
        the kernel `IRON.kernel_arguments(op, dest, f)...`, which have the array and the function of it, and not the fields"
    )
)

"""
    IRON.kernel_arguments(op::Operation, dest, f...) -> Tuple

The arguments of the kernel of `op` before its tiles: `dest`, the arrays and
integers of [`IRON.operands`](@ref), the function of the expression in the
operation if its kernel takes one (see [`IRON.takes_inner`](@ref)), and `f`. A
method of [`IRON.choices`](@ref) makes its calls with them.
"""
function kernel_arguments(op::Operation, dest, f...)
    given = operands(op)
    takes_inner(typeof(op)) || return (dest, given..., f...)
    i = findfirst(x -> x isa Unevaluated, given)
    i === nothing && return (dest, given..., StageFunction{Result}((), ()), f...)
    array, inner = inner_function(op, given[i])
    return (dest, Base.setindex(given, array, i)..., inner, f...)
end

# The arrays that the kernel of `op` reads.
read_arrays(op::Operation) = NPUArray[
    a for x in kernel_arguments(op, nothing) for a in (x isa StageFunction ? x.arrays : (x,)) if a isa NPUArray
]

# The places in `stage_numbers(x)` of the numbers that the calls of the stage take, in their order:
# those inside the operation first, then those around it. The result has the size `dims`.
function number_order(@nospecialize(x), dims::Dims)
    op, count = operation_of(x), length(stage_numbers(x))
    leaves = StageLeaves(op, op === nothing)
    call_tree!(leaves, x, false, runtime_numbers(op), dims)
    before, inner = min(leaves.before, count), count - length(leaves.numbers)
    return Int[(before + 1):(before + inner); 1:before; (before + inner + 1):count]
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
# An element of the result is computed from those at its place.
needed_padding(::typeof(elementwise!), ::TileKernel, ::Int) = ()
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

# --- launches --------------------------------------------------------------------------------

"""
    IRON.PlannedLaunch

A launch as a planner makes it of stages: the calls `stages` of tile kernels
on `arrays`, the arrays of the stages by identity. `fresh` are the places of
arrays that every run of the launch makes anew (results between its calls),
`floats` the numbers of the list of stages that the `Float32` arguments of the
calls are, in order, 0 for one that is sent as zero, and `checks` for every
stage of the list the places of the arrays it reads and of the one it stores.
`of` says for every call which stage it is of, counted among the stages that the
planner was given.

`own` is `nothing` for a launch on a design of its kernels. A planner that
has a design of its own gives a function without arguments that returns the [`IRON.ReadyLaunch`](@ref), or
`nothing` if tile kernels do not run the launch after all. `apart` says that
the launch is not joined with others. The launch has arrays of its own after
`arrays`, one for each that is `unused` (see [`UnusedArgument`](@ref)).
"""
struct PlannedLaunch
    stages::Vector{TileStage}
    arrays::Vector{NPUArray}
    fresh::Vector{Int}
    floats::Vector{Int}
    checks::Vector{Tuple{Vector{Int}, Int}}
    apart::Bool
    own::Any
    of::Vector{Int}
    unused::Vector{Any}
end
PlannedLaunch(stages, arrays, fresh, floats, checks, apart, own, of) =
    PlannedLaunch(stages, arrays, fresh, floats, checks, apart, own, of, Any[])

"""
    IRON.ReadyLaunch

A launch of the calls `stages` that can run: `launch` under `lock`, on `arrays`, which are those of
the stages by identity, and after them arrays that the launch has of its own.
`fresh`, `floats` and `checks` are those of [`IRON.PlannedLaunch`](@ref).
"""
struct ReadyLaunch
    stages::Vector{TileStage}
    launch::TileLaunch
    lock::ReentrantLock
    arrays::Vector{NPUArray}
    fresh::Vector{Int}
    floats::Vector{Int}
    checks::Vector{Tuple{Vector{Int}, Int}}
end

# The planner of the stage `dest = x`.
stage_planner(@nospecialize(x)) = planner(operation_of(x))::StagePlanner

plan_stages(::KernelPlanner, planning, stages, before::Int) = plan_list(planning, stages, before)

# One launch of all of `planned`, or `nothing` if they are not one: one that
# stays apart, kernels that do not fit one design, or arrays of two of them
# that overlap (see `may_overlap`).
function joined(planning, planned::Vector{PlannedLaunch})
    any(l -> l.apart, planned) && return nothing
    arrays, fresh, tile_stages, floats = NPUArray[], Int[], TileStage[], Int[]
    checks = Tuple{Vector{Int}, Int}[]
    for l in planned
        # Not one launch, if an array of this one overlaps one of those before.
        any(a -> any(b -> may_overlap(a, b), arrays), l.arrays) && return nothing
        places = Int[array_place!(arrays, a) for a in l.arrays]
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
        new_launch(tile_stages, arrays, nothing; options = planning.options.tiles, whole_stores = true)
    catch e
        e isa Union{KernelError, ProgramOverflow, StackShortfall} || rethrow()
        @debug "IRON: these stages are not one launch" exception = e
        return nothing
    end
    return ReadyLaunch(tile_stages, launch, launch.lock, arrays, fresh, floats, checks)
end

function ready(planning, l::PlannedLaunch)
    l.own === nothing || return l.own()::Union{Nothing, ReadyLaunch}
    length(l.arrays) < TILE_BUFFERS || throw(
        KernelError(
            length(l.stages) == 1 ?
                "a stage computes with $(length(l.arrays)) arrays, its result included, and a launch takes \
                $(TILE_BUFFERS - 1): write the expression as two statements under `@fuse`, each with fewer arrays, \
                the second with the result of the first" :
                "$(length(l.stages)) stages that are one launch compute with $(length(l.arrays)) arrays, and a launch \
                takes $(TILE_BUFFERS - 1): put them into two functions under `@fuse`"
        )
    )
    launch = try
        new_launch(l.stages, l.arrays, nothing; options = planning.options.tiles, whole_stores = true)
    catch e
        e isa KernelError || rethrow()
        rethrow(unmade_launch(e, l.stages))
    end
    return ReadyLaunch(l.stages, launch, launch.lock, l.arrays, l.fresh, l.floats, l.checks)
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

# How often the launches of a list are made again because the kernels of one
# turned out not to fit a core (see `ready_launches`). Each time, the planner
# knows of one more set of kernels that does not fit.
const PLAN_ATTEMPTS = 16

"""
    planned_launches(planning, stages, runs = stage_runs(stages)) -> (planned, preceding, fallback)

The launches that the planners of the `runs` of `stages` make of them, in
order, and for each how many stages of the list precede those its planner was
given. In [`IRON.shared`](@ref) they are launches on the shared design if its
kernels compute all stages of the list. Otherwise all of the list runs as
outside of the scope, on designs of its own, which `fallback` says and
[`IRON.run_counts`](@ref) counts; with `strict` that is an error which says
why, before anything is compiled.
"""
function planned_launches(planning, stages, runs = stage_runs(stages))
    fallback = planning.shared !== nothing
    if fallback
        # A shared design has the kernels of products and convolutions.
        others = findfirst(((p, _),) -> !(p isa ProductPlanner), runs)
        made = others === nothing ? plan_runs(planning, stages, runs) : nothing
        made === nothing || return (made..., false)
        if planning.strict
            why = "the dry run recorded no launch whose tile kernels compute its stages"
            if others !== nothing
                op = operation_of(last(stages[first(last(runs[others]))]))
                why = "it has $(op === nothing ? "a broadcast without an operation" : stage_name(op)), and a shared design \
                    computes matrix products and convolutions with their functions"
            end
            error("IRON: in `IRON.shared` with `strict`, a fused function does not run on the shared design: $why")
        end
        planning = Planning(planning; shared = nothing)
    end
    return (plan_runs(planning, stages, runs)::Tuple..., fallback)
end
# The same for one `planning`: `nothing` if one of the planners has no launches on its shared design.
function plan_runs(planning, stages, runs)
    planned, preceding = PlannedLaunch[], Int[]
    before = 0
    for (p, range) in runs
        made = plan_stages(p, planning, stages[range], before)
        made === nothing && return nothing
        append!(planned, made)
        append!(preceding, fill(first(range) - 1, length(made)))
        before += sum(((_, x),) -> length(stage_numbers(x)), stages[range]; init = 0)
    end
    return planned, preceding
end

"""
    ready_launches(planning, stages) -> (launches, fallback)

The launches of the list `stages`, each a `(destination, expression)`, in the
order they run in, and whether they are not on the shared design of `planning`
(see [`IRON.planned_launches`](@ref)). Stages that follow each other and have the same planner
are planned together (see [`IRON.plan_stages`](@ref)); stages of more than one
planner are one launch on a design of all their kernels if that is possible.

Where the kernels of a launch turn out not to fit a core when its design is
made (see `tile_plan`), the planner knows from then on, and the launches of
the list are made again.
"""
function ready_launches(planning, stages)
    runs = stage_runs(stages)
    local unfit::PlannedLaunch
    for _ in 1:PLAN_ATTEMPTS
        planned, _, fallback = planned_launches(planning, stages, runs)
        if length(runs) > 1
            joint = joined(planning, planned)
            joint === nothing || return ReadyLaunch[joint], fallback
        end
        launches = ReadyLaunch[]
        for l in planned
            made = ready(planning, l)
            made === nothing && (unfit = l; break)
            push!(launches, made)
        end
        length(launches) == length(planned) && return launches, fallback
    end
    kernels = join(("`$(written_kernel(s.kernel.f))` on a grid of $(join(s.grid, " x "))" for s in unfit.stages), ", ")
    return error(
        "IRON: the launches of these stages were made $PLAN_ATTEMPTS times, and each time the kernels of one did not fit \
        the cores when its design was built. The last one: $kernels"
    )
end
