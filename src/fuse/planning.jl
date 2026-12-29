# What the launches of a list are planned with. The functions of the planner take
# it as their first argument, `planning`; user code between a scope and a launch does
# not see it, so the scope of `IRON.shared` is read once, where a launch starts.

"""
    PlanOptions(; form = nothing, apart = nothing, tiles = TileOptions())
    PlanOptions(options; ...)

What is set in place of what the planner chooses, or `options` with some of it changed, for
measuring one choice against another and for tests: the `form` that every matrix product
takes (a [`DenseForm`](@ref)), and whether a pass over the columns of a product is a launch
of its own (`apart`, see [`apart_pass`](@ref)). `nothing` leaves the choice to the planner.
`tiles` are the [`TileOptions`](@ref) of the launches: the planner sets them too, as the
columns of a launch on fewer of them. What is kept by what launches depend on has all of the
options in its key.
"""
Base.@kwdef struct PlanOptions
    form::Union{Nothing, DenseForm} = nothing
    apart::Union{Nothing, Bool} = nothing
    tiles::TileOptions = TileOptions()
end
PlanOptions(o::PlanOptions; form = o.form, apart = o.apart, tiles = o.tiles) = PlanOptions(form, apart, tiles)

"""
    Planning(; options = PlanOptions(), shared = nothing, strict = false, draft = nothing, sources = nothing, reasons = nothing)
    Planning(planning; ...)

What launches are planned with, or `planning` with some of it changed:

- `options`: the [`PlanOptions`](@ref);
- `shared`: the [`SharedTiles`](@ref) of the design that the launches run on, or
  `nothing` for designs of their own;
- `strict`: whether launches that `shared` does not take are an error;
- `draft`: set while the stages of a dry run are made the kernels of a shared
  design, to the first of `OWN_TILE_LIMITS` that their tiles are made for. Such
  kernels have tiles of a few columns (see `DRAFT_COLUMNS`), of which a launch of
  more columns has more: on a larger grid, or over bands of the weights as more
  tiles for each core;
- `sources`: where `fused_kernel` adds what it makes kernels of, by kernel, for a
  shared design;
- `reasons`: where the reasons are added for which tile kernels compute no stage
  or launch (see `launch_refusal`).
"""
struct Planning
    options::PlanOptions
    shared::Union{Nothing, SharedTiles}
    strict::Bool
    draft::Union{Nothing, Int}
    sources::Union{Nothing, Dict{UInt, Vector{KernelSource}}}
    reasons::Union{Nothing, Vector{String}}
end
Planning(; options = PlanOptions(), shared = nothing, strict = false, draft = nothing, sources = nothing, reasons = nothing) =
    Planning(options, shared, strict, draft, sources, reasons)
Planning(p::Planning; options = p.options, shared = p.shared, strict = p.strict, draft = p.draft, sources = p.sources, reasons = p.reasons) =
    Planning(options, shared, strict, draft, sources, reasons)

# The columns of the array that the launches being planned take, and `planning` with
# some of the `TileOptions` changed.
tile_columns(planning::Planning) = planning.options.tiles.columns
with_tiles(planning::Planning; options...) =
    Planning(planning; options = PlanOptions(planning.options; tiles = TileOptions(planning.options.tiles; options...)))
