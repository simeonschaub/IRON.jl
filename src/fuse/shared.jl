# Shared designs: the dry run that finds the tile kernels of a program, and the
# scope whose launches run on the design of those.

# The number of shared designs made in this session, which tells them apart.
const SHARED_DESIGNS = Threads.Atomic{Int}(0)

"""
    IRON.SharedDesign(f)
    IRON.SharedDesign(f, design)

A design that the launches of a program share, so that the NPU does not load
another design between them, which takes longer than most launches do (see
[`IRON.run_counts`](@ref)):

    design = IRON.SharedDesign(() -> forward!(y, x, weights))   # nothing is computed
    IRON.shared(design) do
        for batch in batches
            copyto!(x, batch)
            forward!(y, x, weights)       # functions under `@fuse`
            use(Array(y))
        end
    end

`f()` is a dry run of the program: its matrix products and convolutions are
recorded and not computed, and the design has the tile kernels of the launches
that they would run as. The kernel of a stage is made for its function, the
element types and the tiles of the stage, so the design computes the recorded
launches at the recorded sizes, and stages that differ from a recorded one only
in what the kernel takes when the launch runs. With a `design`, the result has
its kernels as well.

In the dry run the arrays keep what they held, and reading one that a recorded
stage would have stored into is an error. Nothing of a fused function is
computed in the dry run, also not its stages without a product, of which the
design has nothing. A program that reads results between its launches asks
[`IRON.dry_run`](@ref) whether to. Everything else that `f` does it does for
real: what the host computes, and a design written by hand that it runs with
[`run!`](@ref). Tasks that `f` starts are part of the dry run, and `f` has to
wait for them.

The design is compiled when it is made, and kept on disk as other designs
are. The code of all kernels has to fit the program memory of a core, 16 KiB,
and their tiles its data memory: the tiles are made smaller until they do,
and if the code does not fit, making the design is an error that names the
kernels. Then record fewer of them: leave the launches with the largest
functions (those of whole columns, such as `softmax` and `layernorm`, or with
`exp`) out of `f`, or make a second design for them.

Every launch in [`IRON.shared`](@ref) that the kernels of the design do not
compute runs as it does outside it. So do a broadcast without a product, and
designs written by hand that are run with [`run!`](@ref).
"""
struct SharedDesign
    # What tells the design from every other of the session.
    id::Int
    # Its tile kernels.
    tiles::SharedTiles
end

Base.show(io::IO, d::SharedDesign) = print(io, "IRON.SharedDesign of ", length(d.tiles.kernels), " tile kernels")

# What one launch needs of the memory of `array` to use it as it is: a size of at least
# `size`, and if it loads from it, the padding `mode`.
struct MemoryNeed
    array::NPUArray
    size::Dims
    mode::Symbol
end

# What a dry run has `found`, and the arrays it has marked as having no contents,
# with what they were marked as before. The dry run of a shared design finds the
# runs of statements (`Vector{Statement}`), and that of `IRON.prepare` what the
# launches need of the memory of their arrays (`MemoryNeed`). Tasks started in the
# dry run record too, under `lock`, until it is `closed`.
mutable struct DryRun{T}
    const found::Vector{T}
    const marked::Vector{Tuple{NPUArray, Any}}
    const lock::ReentrantLock
    @atomic closed::Bool
end
DryRun{T}() where {T} = DryRun{T}(T[], Tuple{NPUArray, Any}[], ReentrantLock(), false)

# The lists that `stage_lists` collects, with what the launches of each depend on
# (`ListKey`), and the plans that `@device_code_npu` does, also of tasks that are
# started there.
struct StageLists
    lists::Vector{Any}
    keys::Vector{Any}
    lock::ReentrantLock
end
StageLists() = StageLists(Any[], Any[], ReentrantLock())
struct PlanTexts
    texts::Vector{String}
    lock::ReentrantLock
end
# What `fused_code` finds out by a call of `f`, a fused function: the function that
# is compiled and its arguments. Nothing else of the function runs.
struct CodeQuery
    f::Any
    asked::Base.RefValue{Any}
end
CodeQuery(f) = CodeQuery(f, Ref{Any}(nothing))

"""
    LaunchScope(; design = nothing, strict = false, options = PlanOptions(), instead = nothing)
    LaunchScope(scope; ...)

What the launches of a scope are planned with, or `scope` with some of it changed:
the shared `design` that they run on, if any, whether every launch has to
(`strict`), and the [`PlanOptions`](@ref). `instead` is what takes the lists of
stages in place of launching them, or `nothing` where they are launched (see
[`take_list!`](@ref)): a dry run (`DryRun`), `@device_code_npu`, [`IRON.stage_lists`](@ref)
or [`IRON.fused_code`](@ref).
"""
Base.@kwdef struct LaunchScope
    design::Union{Nothing, SharedDesign} = nothing
    strict::Bool = false
    options::PlanOptions = PlanOptions()
    instead::Union{Nothing, DryRun, StageLists, PlanTexts, CodeQuery} = nothing
end
LaunchScope(s::LaunchScope; design = s.design, strict = s.strict, options = s.options, instead = s.instead) =
    LaunchScope(design, strict, options, instead)
# The one scoped value of `@fuse`: code of the user is between a scope and its launches.
const USUAL_SCOPE = LaunchScope()
const SCOPE = Base.ScopedValues.ScopedValue(USUAL_SCOPE)

# With the functions that the tile kernels of the design apply as they are defined now.
function Planning(scope::LaunchScope)
    shared = scope.design === nothing ? nothing : scope.design.tiles
    shared === nothing || kernels_now!(shared)
    return Planning(; scope.options, shared, scope.strict)
end

"""
    with_options(f; form, apart, tiles)

Call `f()` with its launches planned with the [`PlanOptions`](@ref) given. An
option that is not given is that of the scope around; `tiles` is one option, so that
all of its fields are those given. Only launches of `@fuse` and of `mul!` are planned:
`@npu`, `nt.design`, `nt.report` and `@device_code_mlir` do not read the options, and
[`launch_tiles`](@ref) takes [`TileOptions`](@ref) as an argument. Internal: for tests,
and for measuring one choice against another.
"""
function with_options(f; options...)
    return Base.ScopedValues.with(f, SCOPE => LaunchScope(SCOPE[]; options = PlanOptions(SCOPE[].options; options...)))
end

"""
    IRON.shared(f, design::SharedDesign; strict = false)

Call `f()` with the launches of its matrix products running on `design`, where
it computes them (see [`IRON.SharedDesign`](@ref)), and return what `f`
returns. Any other launch of products or convolutions runs as it does outside
`IRON.shared`, on a design of its own, and [`IRON.run_counts`](@ref) counts
those as `fallbacks`. With `strict`, such a launch is an error that says why
the design does not take it; in a scope with `strict`, an `IRON.shared` inside
it is strict too unless it says otherwise.

What is no such launch is neither counted nor refused: a broadcast without a
product, which the host computes, and a design written by hand that
[`run!`](@ref) runs.

A fused function is one list of stages, and it runs on `design` if the kernels
of the design compute all of them. Otherwise all of it runs as outside of `IRON.shared`, which is counted
for each of its launches, and with `strict` is an error that names the line.
"""
shared(f, design::SharedDesign; strict::Bool = SCOPE[].strict) =
    Base.ScopedValues.with(f, SCOPE => LaunchScope(SCOPE[]; design, strict))

const DRY_RUN_MARK = "a dry run for an `IRON.SharedDesign` or of `IRON.prepare` records the launch \
    that was to store into it and does not run it; read results when the launches run"

"""
    IRON.dry_run() -> Bool

Whether this code runs in the dry run that an [`IRON.SharedDesign`](@ref) is
made from, or in that of [`IRON.prepare`](@ref), where matrix products are
recorded and not computed. A program that reads results between its launches
leaves that out there:

    hidden!(h, x)
    IRON.dry_run() || record!(statistics, Array(h))
    classify!(y, h)

It is `false` again once the dry run has ended, also in a task that the dry
run started and did not wait for.
"""
dry_run() = records_dry(SCOPE[])
records_dry(scope::LaunchScope) = scope.instead isa DryRun && !(@atomic scope.instead.closed)

const DRY_RUN_LATE = "a task started in a dry run for an `IRON.SharedDesign` or of `IRON.prepare` reached the \
    matrix product or convolution that was to store into it after the dry run had \
    ended, so it was not computed"

# Record `statements` for the dry run `dry` instead of running them. `others`
# are destinations of stages that are not computed either and of which the
# design has nothing.
function record_dry!(dry::DryRun{Vector{Statement}}, statements::Vector{Statement}, others::Vector{NPUArray} = NPUArray[])
    @lock dry.lock begin
        mark_dry!(dry, NPUArray[NPUArray[s.dest for s in statements]; others])
        isempty(statements) || push!(dry.found, copy(statements))
    end
    return nothing
end

# Mark `dests`, which `dry` does not compute, as without contents until it ends.
function mark_dry!(dry::DryRun, dests::Vector{NPUArray})
    if @atomic dry.closed
        # Nobody may look at the error of such a task: what it was to
        # store is not left to be read as if it had.
        foreach(dest -> undefine!(dest, DRY_RUN_LATE), dests)
        error(
            "IRON: a task started in the dry run for an `IRON.SharedDesign` or of `IRON.prepare` reached a \
            matrix product, a convolution or a tile kernel after the dry run had ended, so it is not \
            computed. Wait for the tasks of a dry run before it ends"
        )
    end
    for dest in dests
        dest.shared.undefined === DRY_RUN_MARK && continue
        push!(dry.marked, (dest, dest.shared.undefined))
        undefine!(dest, DRY_RUN_MARK)
    end
    return nothing
end

# End `dry`: the arrays are what they were, but for those the host has stored into.
function end_dry_run!(dry::DryRun)
    return @lock dry.lock begin
        @atomic dry.closed = true
        for (array, before) in Iterators.reverse(dry.marked)
            array.shared.undefined === DRY_RUN_MARK && undefine!(array, before)
        end
    end
end

# With `nothing` for `compiling` the design is not compiled here, but when the
# first launch needs it; a function is called in place of the build.
function SharedDesign(f, base::Union{Nothing, SharedDesign} = nothing; compiling = missing)
    SCOPE[].instead isa DryRun && error("IRON: a dry run for an `IRON.SharedDesign` is in another's or in that of `IRON.prepare`")
    check_host_access()
    dry, options = DryRun{Vector{Statement}}(), SCOPE[].options
    try
        Base.ScopedValues.with(f, SCOPE => LaunchScope(; options, instead = dry))
    finally
        end_dry_run!(dry)
    end
    runs = @lock dry.lock copy(dry.found)
    # The design of tile kernels has the kernels of each recorded run as the
    # launches of that run choose them in `IRON.shared`: the kernels of a
    # launch are chosen for the stages that are in it.
    return shared_tile_design(runs, base; options, compiling)
end

"""
    shared_mode(scope)

What tells the launches of `scope` from those of another:
`nothing` outside [`IRON.shared`](@ref), and in it the shared design with the
code that the functions of its tile kernels have now, which it is compiled of.
"""
function shared_mode(scope::LaunchScope)
    design = scope.design
    design === nothing && return nothing
    return (design.id, kernels_now!(design.tiles))
end
