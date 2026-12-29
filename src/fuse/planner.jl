# The choices of a stage: what an operation offers the planner of a launch.
# An operation gives its kernels and tiles as `StageChoice`s; the planner
# never asks how a choice came about. The default is one choice from
# `IRON.kernel` and the tiles that the kernel has by default, which is all
# that a user's operation needs.
#
# Lists without products are planned from choices here, the first choice of
# every stage. Products, convolutions and poolings have a planner of their
# own (`src/fuse/products.jl`), which estimates and compares its forms.

"""
    IRON.StageChoice(calls, between = NPUArray[])

One way to run a stage: the `calls` of tile kernels in the order they run, and
the arrays `between` them, which every run makes anew.
"""
struct StageChoice
    calls::Vector{TileCall}
    between::Vector{NPUArray}
end
StageChoice(calls::Vector{TileCall}) = StageChoice(calls, NPUArray[])

"""
    IRON.Asked(; alone)

What the planner asks of a stage of a launch that it tries: whether the stage
is `alone` in its launch. An operation may ignore it; the planner checks what
it gets.
"""
Base.@kwdef struct Asked
    alone::Bool = true
end
Base.show(io::IO, asked::Asked) = print(io, asked.alone ? "alone in its launch" : "with other stages")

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
    result = array_like(dest, eltype(op), size(op))
    calls = TileCall[tile_call(kernel(op), (result, given...)), tile_call(elementwise!, (dest, result, f))]
    return StageChoice[StageChoice(calls, NPUArray[result])]
end
# A broadcast without an operation, over the array `first` of the size of its result.
function choices(first::NPUArray, dest::NPUArray, f::StageFunction, asked::Asked)
    ndims(dest) == 2 || error("IRON: a broadcast over `NPUArray`s without an operation is one over matrices")
    return StageChoice[StageChoice(TileCall[tile_call(elementwise!, (dest, first, f))])]
end

# An array between the calls of a stage that stores into `dest`: one without a
# buffer on the device if `dest` has none.
array_like(dest::NPUArray, ::Type{T}, dims::Dims{N}) where {T, N} =
    getfield(dest, :shared).bo === nothing ? NPUArray{T, N}(nothing, Array{T}(undef, dims)) : _npu_empty(T, dims)

# What a stage is for a message.
stage_name(op::Operation) = "`$(nameof(typeof(op)))`"
stage_name(::NPUArray) = "a broadcast without an operation"

"""
    stage_choices(dest, x, asked) -> Union{Nothing, Vector{StageChoice}}

The choices of the stage `dest = x` (see [`IRON.choices`](@ref)), of which
there is one at least, or `nothing` if a kernel of the operation would store
where it reads (`:spare` of `in_place`).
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
    in_place(dest, of, leaves) === :spare && return nothing
    found = choices(of, dest, f, asked)::Vector{StageChoice}
    isempty(found) && error("IRON: $(stage_name(of)) has no kernel for this stage (asked for $asked)")
    return found
end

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
    found = stage_choices(dest, x, Asked(; alone))
    found === nothing || return Any[(dest, x, first(found))], nothing
    spare = array_like(dest, eltype(dest), size(dest))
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
function plan_list(stages, before::Int, options::TileOptions = TileOptions())
    planned = PlannedLaunch[]
    arrays, fresh, tile_stages, floats = NPUArray[], Int[], TileStage[], Int[]
    checks, of = Tuple{Vector{Int}, Int}[], Int[]
    for (i, (dest, x)) in enumerate(stages)
        steps, spare = stage_steps(dest, x, length(stages) == 1)
        mine = NPUArray[a for (_, _, choice) in steps for call in choice.calls for a in array_arguments(call)]
        if any(a -> any(b -> may_overlap(a, b), arrays), mine) || reloads_padding(tile_stages, arrays, steps, options)
            # An array of this stage overlaps one of the launch: what the
            # launch stores is in the buffer when it has ended. Or the stage
            # loads padding that the launch stores into, which the host fills
            # when it has ended.
            push!(planned, PlannedLaunch(tile_stages, arrays, fresh, floats, checks, false, nothing, of))
            arrays, fresh, tile_stages, floats = NPUArray[], Int[], TileStage[], Int[]
            checks, of = Tuple{Vector{Int}, Int}[], Int[]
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
                push!(of, i)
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
    push!(planned, PlannedLaunch(tile_stages, arrays, fresh, floats, checks, false, nothing, of))
    return planned
end

# Whether the calls of the `steps` of a stage load padding that `stages` on `arrays` store into.
function reloads_padding(stages::Vector{TileStage}, arrays::Vector{NPUArray}, steps, options::TileOptions)
    isempty(stages) && return false
    all_stages, all_arrays = copy(stages), copy(arrays)
    for (_, _, choice) in steps, call in choice.calls
        places = Int[array_place!(all_arrays, a) for a in array_arguments(call)]
        push!(all_stages, TileStage(analyzed(call), call.grid, integer_values(call), places))
    end
    return try
        length(launch_ranges(all_stages, all_arrays, stages_borders(all_stages, all_arrays, options))) > 1
    catch e
        # Loads of one array with two padding modes, or a stage that no launch has.
        e isa KernelError || rethrow()
        true
    end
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
