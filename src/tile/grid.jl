# The grid of a launch that names none: what follows from the indices of the
# kernel's stores, or else of its loads, and the sizes of the arrays.
#
#     grid_clues(kernel)                    -> GridClues   once per kernel
#     infer_grid(kernel; sizes, integers)   -> Dims        per launch: integer arithmetic
#
# A store whose index along a dimension is `c * nt.bid(k) + rest` covers its
# array when axis `k` has as many points as the array has tiles along that
# dimension, less what `rest` skips, in steps of `c`. The stores decide: the
# grid is what a launch computes, and a load may read a part of a larger
# array. The loads are asked only where no store says anything about an axis.

"""
    GridClue

What one access says about a grid axis: along `dimension` of its array, its
tile index is a positive multiple of `nt.bid(axis)` plus what does not depend
on the grid. `conditions` are the conditions of the kernel around the access,
each with the value it is made under.
"""
struct GridClue
    access::TileAccess
    dimension::Int
    axis::Int
    conditions::Vector{Tuple{Any, Bool}}
end

"""
    GridClues

The [`GridClue`](@ref)s of the stores and of the loads of a kernel, and for
every access that names a grid axis and says nothing about its extent, the
axis and why: see [`grid_clues`](@ref).
"""
struct GridClues
    stores::Vector{GridClue}
    loads::Vector{GridClue}
    obstacles::Vector{Tuple{Int, String}}
end

# Whether `o`, a value that a launch knows, is computed from an extent of the grid.
function names_grid(ir::RegionIR.IR, o, memo::Dict{RegionIR.Value, Bool})
    o isa RegionIR.Value || return false
    haskey(memo, o) && return memo[o]
    return memo[o] = names_grid_value(ir, o, memo)
end

function names_grid_value(ir::RegionIR.IR, v::RegionIR.Value, memo::Dict{RegionIR.Value, Bool})
    RegionIR.known_constant(ir, v) === nothing || return false
    d = RegionIR.def(ir, v)
    d isa RegionIR.ArgumentOf && return false
    op = d.op
    k = RegionIR.kind(ir, op)
    k == k"nputile.num_blocks" && return true
    if k == k"core.if"
        names_grid(ir, RegionIR.operand(ir, op, :cond), memo) && return true
        return any(region -> names_grid(ir, yielded(ir, region)[d.k], memo), RegionIR.regions(ir, op))
    end
    return any(o -> names_grid(ir, o, memo), RegionIR.operands(ir, op))
end

function access_clues!(clues::GridClues, kernel::TileKernel, a::TileAccess, conditions, memo)
    ir = kernel.ir
    for (d, index) in enumerate(a.index)
        axes = sort!(Int[v.axis for v in keys(index.terms) if v isa GridAxis])
        isempty(axes) && continue
        around = any(((c, _),) -> names_grid(ir, c, memo), conditions) || any(a.loops) do l
            loop = kernel.loops[l].op
            names_grid(ir, RegionIR.operand(ir, loop, :lower), memo) || names_grid(ir, RegionIR.operand(ir, loop, :upper), memo)
        end
        obstacle = if length(axes) > 1
            "has an index along dimension $d with $(join(("`nt.bid($x)`" for x in axes), " and "))"
        elseif coefficient(index, GridAxis(only(axes))) < 0
            "has an index along dimension $d that falls as `nt.bid($(only(axes)))` grows"
        elseif any(v -> v isa LaunchValue && names_grid(ir, v.value, memo), keys(index.terms))
            "has an index along dimension $d that is computed from `nt.num_blocks`"
        elseif around
            "is in a loop or under a condition that is computed from `nt.num_blocks`"
        end
        if obstacle === nothing
            push!(a.kind === :store ? clues.stores : clues.loads, GridClue(a, d, only(axes), copy(conditions)))
        else
            foreach(axis -> push!(clues.obstacles, (axis, "the $(a.kind) at $(a.line) $obstacle")), axes)
        end
    end
    return nothing
end

function grid_clues!(clues::GridClues, kernel::TileKernel, nodes, conditions, memo)
    for node in nodes
        if node isa AccessNode
            access_clues!(clues, kernel, kernel.accesses[node.access], conditions, memo)
        elseif node isa LoopNode
            grid_clues!(clues, kernel, node.body, conditions, memo)
        else
            grid_clues!(clues, kernel, node.yes, [conditions; (node.condition, true)], memo)
            grid_clues!(clues, kernel, node.no, [conditions; (node.condition, false)], memo)
        end
    end
    return clues
end

# The clues of the analyzed kernels, by their `id`.
const GRID_CLUES = Dict{UInt, GridClues}()
const GRID_CLUES_LOCK = ReentrantLock()

"""
    grid_clues(kernel) -> GridClues

What the loads and stores of the analyzed `kernel` say about the extents of
the grid, whatever the sizes of the arrays are: read once for a kernel.
"""
function grid_clues(kernel::TileKernel)
    return @lock GRID_CLUES_LOCK get!(GRID_CLUES, kernel.id) do
        clues = GridClues(GridClue[], GridClue[], Tuple{Int, String}[])
        grid_clues!(clues, kernel, kernel.order, Tuple{Any, Bool}[], Dict{RegionIR.Value, Bool}())
    end
end

# Whether a launch with the values `env` makes the access of `clue`.
function clue_applies(clue::GridClue, env::LaunchValues)
    all(((c, wanted),) -> launch_value(env, c)::Bool == wanted, clue.conditions) || return false
    return all(l -> loop_trips(env, env.kernel.loops[l]) > 0, clue.access.loops)
end

# The points of its axis for which the tiles of the access of `clue` start
# within its array: with index `c * nt.bid(axis) + rest` along the dimension,
# the last tile of the array is reached by the largest `rest` at that point.
function clue_extent(clue::GridClue, env::LaunchValues)
    a, d = clue.access, clue.dimension
    index = a.index[d]
    rest, c = index.constant, 0
    for (v, k) in index.terms
        if v isa GridAxis
            c = k
        elseif v isa LoopCounter
            k > 0 && (rest += k * (loop_trips(env, env.kernel.loops[v.loop]) - 1))
        else
            rest += k * Int(launch_value(env, v.value))
        end
    end
    tiles = max(1, cld(env.sizes[a.arg][d] - a.shape[d], a.step[d]) + 1)
    return cld(tiles - rest, c)
end

# The values of a launch without a grid: no clue is computed from one.
clue_values(kernel::TileKernel, sizes, integers) = LaunchValues(
    kernel, Dict{Int, Dims}(arg => Dims(dims) for (arg, dims) in zip(kernel.arrays, sizes)), (),
    Dict{Int, Int}(arg => Int(v) for (arg, v) in zip(kernel.integers, integers)), Dict{RegionIR.Value, Any}(),
)

function describe_clue(clue::GridClue, extent::Int, env::LaunchValues)
    a, d = clue.access, clue.dimension
    apart = a.step[d] == a.shape[d] ? "" : ", $(a.step[d]) apart"
    return "the $(a.kind) at $(a.line) gives $extent, for the $(env.sizes[a.arg][d]) elements along dimension $d of \
    its array in tiles of $(a.shape[d])$apart"
end

"""
    infer_grid(kernel; sizes, integers = ()) -> Dims

The grid that a launch of the analyzed `kernel` has where none is given, for
arrays of `sizes` (one for every array argument, in order) and the values
`integers` of its integer arguments: along every axis `k` that the kernel
names, as many points as the stores indexed by `nt.bid(k)` have tiles in their
arrays, `cld(size, shape)` for a tile index that is `nt.bid(k)` itself. Where
no store says anything about an axis, the loads indexed by it do.

The first axis of a grid of two axes has a point for each core of a column:
where the arrays have fewer tiles along it, the other cores compute in the
padding of the arrays, as for a grid of one axis of fewer points than that.

It is an error if two stores give an axis different extents, or two loads
where the loads are asked; if nothing gives an axis one; and if the grid has
two axes and the first has more points than a column has cores.
"""
function infer_grid(kernel::TileKernel; sizes, integers = ())
    name = kernel.f
    length(sizes) == length(kernel.arrays) ||
        throw(KernelError("the tile kernel `$name` has $(length(kernel.arrays)) arrays, and $(length(sizes)) sizes are given"))
    length(integers) == length(kernel.integers) ||
        throw(KernelError("the tile kernel `$name` has $(length(kernel.integers)) integer arguments, and $(length(integers)) are given"))
    clues = grid_clues(kernel)
    env = clue_values(kernel, sizes, integers)
    given = "launch it with `grid = (...)`, the number of grid points along each axis"
    grid = Int[]
    for axis in 1:kernel.axes
        found = Tuple{GridClue, Int}[]
        for asked in (clues.stores, clues.loads)
            found = Tuple{GridClue, Int}[(c, clue_extent(c, env)) for c in asked if c.axis == axis && clue_applies(c, env)]
            isempty(found) || break
        end
        if isempty(found)
            why = String[o for (x, o) in clues.obstacles if x == axis]
            throw(
                KernelError(
                    "the grid of the tile kernel `$name` does not follow from its loads and stores: none has an index \
                    that says how many points axis $axis has, a multiple of `nt.bid($axis)` plus what does not depend \
                    on the grid" * (isempty(why) ? "" : " (" * join(why, "; ") * ")") * ". $(uppercasefirst(given))"
                )
            )
        end
        extents = unique!(Int[extent for (_, extent) in found])
        if length(extents) > 1
            differing = [first(c for c in found if c[2] == extent) for extent in extents]
            throw(
                KernelError(
                    "the grid of the tile kernel `$name` does not follow from its loads and stores: they give axis \
                    $axis different numbers of points. " *
                        uppercasefirst(join((describe_clue(c, extent, env) for (c, extent) in differing), "; ")) *
                        ". $(uppercasefirst(given))"
                )
            )
        end
        clue, extent = first(found)
        extent >= 1 || throw(
            KernelError(
                "the grid of the tile kernel `$name` does not follow from its loads and stores: the \
                $(clue.access.kind) at $(clue.access.line) starts past the end of its array at every point of axis \
                $axis. $(uppercasefirst(given))"
            )
        )
        push!(grid, extent)
    end
    isempty(grid) && push!(grid, 1)
    if length(grid) == 2
        grid[1] <= CORE_ROWS || throw(
            KernelError(
                "the loads and stores of the tile kernel `$name` give the grid $(Tuple(grid)), and the first axis of \
                a grid of two axes has $CORE_ROWS points, one for each core of a column"
            )
        )
        # The cores of a column that have no tile along the first axis
        # compute in the padding of the arrays.
        grid[1] = CORE_ROWS
    end
    check_grid(Dims(grid))
    return Dims(grid)
end

"""
    ignored_loads(kernel; sizes, integers = ()) -> Vector{String}

For a launch of the analyzed `kernel` on arrays of `sizes` with the values
`integers` of its integer arguments: a line for every load whose index would
give an axis another number of points than the stores give it. The stores
decide the grid (see [`infer_grid`](@ref)), so such a load reads a part of its
array, or past its end.
"""
function ignored_loads(kernel::TileKernel; sizes, integers = ())
    clues = grid_clues(kernel)
    env = clue_values(kernel, sizes, integers)
    lines = String[]
    for axis in 1:kernel.axes
        stored = unique!(Int[clue_extent(c, env) for c in clues.stores if c.axis == axis && clue_applies(c, env)])
        length(stored) == 1 || continue
        for c in clues.loads
            (c.axis == axis && clue_applies(c, env)) || continue
            extent = clue_extent(c, env)
            extent == only(stored) && continue
            what = extent > only(stored) ? "reads a part of its array" : "reads tiles past the end of its array"
            push!(
                lines, "$(describe_clue(c, extent, env)), and is ignored for the grid: the stores give axis $axis \
                $(only(stored)) points, and the load $what"
            )
        end
    end
    return lines
end

# The type that the kernel of a call is analyzed for with argument `a`, where
# only its grid is asked for: the sizes are all that is read of an array.
grid_argtype(::AbstractArray{T, N}) where {T, N} = TileArray{T, N}
grid_argtype(a) = kernel_argtype(a)

# The grids that were inferred, by the `id` of the kernel, the sizes of its
# arrays and its integers.
const INFERRED_GRIDS = Dict{Tuple{UInt, Vector{Dims}, Vector{Int}}, Dims}()
const INFERRED_GRIDS_LOCK = ReentrantLock()

"""
    inferred_grid(f, args) -> Dims

The grid of the call `f(args...)` of a tile kernel that names none: see
[`infer_grid`](@ref). It is inferred once for a kernel, the sizes of its
arrays and its integers.
"""
function inferred_grid(f, args::Tuple)
    kernel = cached_tile_kernel(f, Tuple{map(grid_argtype, args)...})
    sizes, integers = Dims[size(a) for a in args if a isa AbstractArray], Int[Int(a) for a in args if a isa Integer]
    key = (kernel.id, sizes, integers)
    known = @lock INFERRED_GRIDS_LOCK get(INFERRED_GRIDS, key, nothing)
    known === nothing || return known
    grid = infer_grid(kernel; sizes, integers)
    return @lock INFERRED_GRIDS_LOCK INFERRED_GRIDS[key] = grid
end
