# The ways to run a stage, and the order in which they are tried. Every kind of stage lists its
# choices, those of an operation from outside IRON too, and one of the two functions that pick
# takes the first that can run: `picked_calls` for products, convolutions and sums, and
# `picked_choice` for an operation with a kernel of its own.

"""
    IRON.StageChoice(calls, between = NPUArray[]; seconds = nothing)

One way to run a stage: the `calls` of tile kernels in the order they run, and
the arrays `between` them, which every run makes anew. `seconds` is an estimate of
what it takes, which is compared with those of the other choices of the stage.

The planner of products has a function without arguments for `calls`: it makes them when it
is their turn, as [`FusedStage`](@ref)s, or gives `nothing` where no kernel compiles or a core
has no room for it. So of many choices only those are compiled that are tried.
"""
struct StageChoice
    calls::Any
    between::Vector{NPUArray}
    seconds::Union{Nothing, Float64}
end
StageChoice(calls, between::Vector{NPUArray} = NPUArray[]; seconds::Union{Nothing, Real} = nothing) =
    StageChoice(calls, between, seconds === nothing ? nothing : Float64(seconds))

"""
    in_order(choices, what) -> Vector{StageChoice}

The `choices` of the stage `what` in the order they are tried: by their `seconds`, and of
those that take as long the first given first; or as they are given if none has an
estimate. Some with and some without are an error, as nothing says which goes first.
"""
function in_order(choices::Vector{StageChoice}, what)
    without = count(choice -> choice.seconds === nothing, choices)
    without == length(choices) && return choices
    without == 0 || error(
        "IRON: $without of the $(length(choices)) choices of $what have no `seconds`, and the others do: \
        give an estimate for each, or for none to have them tried in the order they are listed"
    )
    any(choice -> isnan(choice.seconds), choices) && error("IRON: the `seconds` of a choice of $what are `NaN`")
    return sort(choices; by = choice -> choice.seconds, alg = MergeSort)
end

# `nothing`, for a stage or a launch that tile kernels do not compute, with the
# reason `why` noted where `planning` asks for them (see `launch_refusal`). The search for the tiles of a launch
# meets many of these, so the text is only made then.
macro refused(planning, why)
    return quote
        reasons = $(esc(planning)).reasons
        reasons === nothing || push!(reasons, $(esc(why)))
        nothing
    end
end

# How many reasons `planning` has, and what a message adds for the first of those given after `tried` of them: that
# of the choice that was tried first, which is the one to prefer.
reasons_given(planning) = planning.reasons === nothing ? 0 : length(planning.reasons)
first_reason(planning, tried::Int) = length(planning.reasons) > tried ? ". The one to prefer: $(planning.reasons[tried + 1])" : ""

# The choices of a stage of one call: `call(form)` for each of `forms`, in their order or by the estimates `seconds(form)`.
one_call_choices(call, forms; seconds = form -> nothing) = StageChoice[
    StageChoice(() -> (made = call(form); made === nothing ? nothing : FusedStage[made]); seconds = seconds(form)) for form in forms
]

# The calls of the first of `choices`, in their order, that has some. Of several calls, a product and
# its pass over columns, the first whose rounds take no more transfers than the interface has
# descriptors for is preferred, unless they are launches of their own (`apart`). `nothing` if no
# choice has kernels that a core has room for.
function picked_calls(planning, choices::Vector{StageChoice}; apart::Bool = false)
    spare = nothing
    for choice in in_order(choices, "a stage")
        calls = choice.calls()::Union{Nothing, Vector{FusedStage}}
        calls === nothing && continue
        (apart || length(calls) == 1 || launch_transfers(planning, [calls]).most <= SHIM_DESCRIPTORS) && return calls
        spare === nothing && (spare = calls)
    end
    return spare
end

# The first of `choices` of the stage `what`, in their order, whose kernels are tile kernels that a core
# has room for. The error where there is none is that of the choice tried first. A stage of one choice
# has nothing to pick: its launch says what is wrong with it.
function picked_choice(planning, choices::Vector{StageChoice}, what)
    length(choices) == 1 && return only(choices)
    problem = nothing
    for choice in in_order(choices, what)
        try
            check_fit(planning, TileKernel[analyzed(call) for call in choice.calls])
            return choice
        catch e
            e isa KernelError || rethrow()
            problem === nothing && (problem = e)
        end
    end
    throw(KernelError("none of the $(length(choices)) choices of $what can run. The one to prefer: $(problem.msg)", problem.at))
end
