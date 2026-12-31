# Stores of two grid points into the same element.
#
# The cores compute the points of a grid in no order, so an element that two of
# them store has the value of either. A launch knows the index of every tile
# exactly, and finds out whether there is such an element before it starts. One
# point may store an element more than once: its tiles leave its core one after
# the other, and the last one stays.

# A sum of the `unknowns`, `coefficients` times each, that is from `low` to `high`.
struct Bound
    coefficients::Vector{Int}
    low::Int
    high::Int
end

"""
    PairOfTiles

The tiles that two stores into one array have for two grid points, `p` and `q`, as unknown
integers from `low` to `high`: the coordinates of the points and the counters of the loops around
the stores. Where both indices have a variable with the same coefficients, one unknown is the
difference of its two values, or else each value is one. `unknowns` has the variable of each, and
what it is of: `:p`, `:q` or `:difference`. The tiles share an element if all `bounds` hold.
"""
struct PairOfTiles
    unknowns::Vector{Tuple{IndexVariable, Symbol}}
    low::Vector{Int}
    high::Vector{Int}
    bounds::Vector{Bound}
end

# `points` are the grid points of `p` and those of `q` along every axis. With `inside`, a shared
# element has to be one of the array, and not of the padding past its end.
function PairOfTiles(p::TileMapping, q::TileMapping, points::NTuple{2, Vector{UnitRange{Int}}}, trips::Dict{Int, Int}; inside::Bool = false)
    unknowns, low, high = Tuple{IndexVariable, Symbol}[], Int[], Int[]
    apart(m, v) = Int[coefficient(i, v) * s for (i, s) in zip(m.access.index, m.access.step)]
    # For each unknown, how far one more of it moves the tile of `p` and that of `q` along every dimension.
    moves_p, moves_q = Vector{Int}[], Vector{Int}[]
    function unknown(v, of, range, move_p, move_q)
        push!(unknowns, (v, of))
        push!(low, first(range))
        push!(high, last(range))
        push!(moves_p, move_p)
        push!(moves_q, move_q)
        return nothing
    end
    function variable(v, range_p, range_q)
        if !inside && range_p == range_q && apart(p, v) == apart(q, v)
            n = length(range_p) - 1
            unknown(v, :difference, -n:n, apart(p, v), zero(apart(q, v)))
        else
            isempty(range_p) || unknown(v, :p, range_p, apart(p, v), zero(apart(q, v)))
            isempty(range_q) || unknown(v, :q, range_q, zero(apart(p, v)), apart(q, v))
        end
        return nothing
    end
    foreach(axis -> variable(GridAxis(axis), points[1][axis], points[2][axis]), eachindex(points[1]))
    counted(m, l) = l in m.access.loops ? (0:(trips[l] - 1)) : (0:-1)
    foreach(l -> variable(LoopCounter(l), counted(p, l), counted(q, l)), union(p.access.loops, q.access.loops))
    zero_of(m) = merge(m.values, Dict{IndexVariable, Int}(v => 0 for i in m.access.index for v in keys(i.terms) if !(v isa LaunchValue)))
    start_p, start_q = tile_corner(p, zero_of(p)), tile_corner(q, zero_of(q))
    bounds = Bound[]
    for d in eachindex(start_p)
        move_p, move_q = getindex.(moves_p, d), getindex.(moves_q, d)
        # The tile of `p` ends after that of `q` starts, and starts before it ends.
        start = start_p[d] - start_q[d]
        push!(bounds, Bound(move_p .- move_q, 1 - p.access.shape[d] - start, q.access.shape[d] - 1 - start))
        inside || continue
        push!(bounds, Bound(move_p, -start_p[d], p.dims[d] - 1 - start_p[d]))
        push!(bounds, Bound(move_q, -start_q[d], q.dims[d] - 1 - start_q[d]))
    end
    return PairOfTiles(unknowns, low, high, bounds)
end

# The element of its array, from 0 along every dimension, at which the tile of `m` starts for `values`
# of its variables. A tile with `edge = :overlap` past the end is moved back, and stores elements that
# another tile stores too: the kernel computes the same for them in both (see `nt.store`).
tile_corner(m::TileMapping, values) = Int[tile_start(m, d, values) for d in eachindex(m.access.index)]

# Take from the ranges of the unknowns what the bounds rule out, and say whether anything is left.
function tighten!(low::Vector{Int}, high::Vector{Int}, bounds::Vector{Bound})
    changed = true
    while changed
        changed = false
        for b in bounds
            least = sum(min(c * l, c * h) for (c, l, h) in zip(b.coefficients, low, high))
            most = sum(max(c * l, c * h) for (c, l, h) in zip(b.coefficients, low, high))
            (least <= b.high && most >= b.low) || return false
            for (i, c) in enumerate(b.coefficients)
                c == 0 && continue
                # What `c` times this unknown is at least and at most, whatever the others are.
                from, to = b.low - (most - max(c * low[i], c * high[i])), b.high - (least - min(c * low[i], c * high[i]))
                c < 0 && ((from, to) = (to, from))
                l, h = max(low[i], cld(from, c)), min(high[i], fld(to, c))
                l <= h || return false
                (l, h) == (low[i], high[i]) && continue
                low[i], high[i], changed = l, h, true
                least = sum(min(c * l, c * h) for (c, l, h) in zip(b.coefficients, low, high))
                most = sum(max(c * l, c * h) for (c, l, h) in zip(b.coefficients, low, high))
            end
        end
    end
    return true
end

# Values of the unknowns of `t` within `low` and `high` for which its tiles share an element and its
# points are two and for which `runs` is true, or `nothing` if there are none. The bounds leave few values to
# try for most kernels.
shared_element(t::PairOfTiles, low::Vector{Int}, high::Vector{Int}) = shared_element(Returns(true), t, low, high)
function shared_element(runs, t::PairOfTiles, low::Vector{Int}, high::Vector{Int})
    tighten!(low, high, t.bounds) || return nothing
    same_point(t, low, high) && return nothing
    open = findall(low .< high)
    isempty(open) && return runs(low) ? low : nothing
    i = argmin(i -> high[i] - low[i], open)
    for x in low[i]:high[i]
        found = shared_element(runs, t, setindex!(copy(low), x, i), setindex!(copy(high), x, i))
        found === nothing || return found
    end
    return nothing
end

# Whether `p` and `q` have the same coordinates for all values from `low` to `high`.
function same_point(t::PairOfTiles, low::Vector{Int}, high::Vector{Int})
    return all(enumerate(t.unknowns)) do (i, (v, of))
        v isa GridAxis || return true
        of === :difference && return low[i] == high[i] == 0
        # The unknown of the same axis for `q` follows that for `p`.
        of === :q || return low[i] == high[i] == low[i + 1] == high[i + 1]
        return true
    end
end

"""
    check_overlaps(env, mappings, grid, reach, trips)

Fail if two points of `grid` store the same element of an array: which of the values stays is not
defined. `trips` are the most iterations of the loops of the kernel. The cores also compute the points of
`reach` past the end of a small grid (see `grid_reach`), which fail if they store an element of the
array that a point of the grid does, unless that is the same for all of them.
A message names the points of `env.grid`: `grid` may have more axes (see
[`split_points`](@ref)). Points of `grid` may, where both stores have `overlap = true` (see [`nt.store`](@ref)).
"""
function check_overlaps(env::LaunchValues, mappings::Vector{TileMapping}, grid::Dims, reach::Dims, trips::Dict{Int, Int})
    stores = filter(m -> m.access.kind === :store, mappings)
    points = UnitRange{Int}[1:n for n in grid]
    past = UnitRange{Int}[(grid[1] + 1):reach[1], points[2:end]...]
    # Nothing tells the points apart along the first axis if no index depends on it.
    alike = !any(m -> 1 in m.axes, mappings)
    for (n, p) in enumerate(stores), q in stores[n:end]
        p.access.arg == q.access.arg || continue
        # Most kernels share no element at all, which is quick to find: only then is what they share looked for in the array.
        if !(p.access.overlap && q.access.overlap) && shares_element(PairOfTiles(p, q, (points, points), trips))
            check_pair(env, trips, p, q, PairOfTiles(p, q, (points, points), trips; inside = true), grid, reach)
        end
        (alike || isempty(past[1])) && continue
        check_pair(env, trips, p, q, PairOfTiles(p, q, (points, past), trips; inside = true), grid, reach)
        p === q || check_pair(env, trips, q, p, PairOfTiles(q, p, (points, past), trips; inside = true), grid, reach)
    end
    return nothing
end

shares_element(t::PairOfTiles) = shared_element(t, copy(t.low), copy(t.high)) !== nothing

function check_pair(env::LaunchValues, trips::Dict{Int, Int}, p::TileMapping, q::TileMapping, t::PairOfTiles, grid::Dims, reach::Dims)
    found = shared_element(t, copy(t.low), copy(t.high)) do unknowns
        # In some iterations of the others a loop runs less often than its most, or a store is not made.
        all(zip((p, q), pair_values(p, q, t, unknowns))) do (m, at)
            all(l -> at[LoopCounter(l)] < trips_at(env, trips, l, at), m.access.loops) &&
                all(((c, yes),) -> holds(env, c, at) == yes, m.access.under)
        end
    end
    return found === nothing ? nothing : throw(KernelError(overlap_problem(p, q, pair_values(p, q, t, found), grid, reach, env.grid)))
end

# The values of the variables of the tiles of `p` and `q` for those `found` of the unknowns of `t`.
function pair_values(p::TileMapping, q::TileMapping, t::PairOfTiles, found::Vector{Int})
    at = (copy(p.values), copy(q.values))
    for ((v, of), x) in zip(t.unknowns, found)
        first = v isa GridAxis ? 1 : 0
        of === :q || (at[1][v] = of === :p ? x : first + max(x, 0))
        of === :p || (at[2][v] = of === :q ? x : first + max(-x, 0))
    end
    return at
end

function overlap_problem(p::TileMapping, q::TileMapping, at, grid::Dims, reach::Dims, own::Dims)
    element = Tuple(max.(tile_corner(p, at[1]), tile_corner(q, at[2])) .+ 1)
    function describe(m, values)
        row, dealt... = (values[GridAxis(axis)] for axis in eachindex(grid))
        point = (row, Tuple(CartesianIndices(Base.tail(own))[LinearIndices(Base.tail(grid))[dealt...]])...)
        loops = [values[LoopCounter(l)] + 1 for l in m.access.loops]
        return "for grid point $point" * (isempty(loops) ? "" : length(loops) == 1 ? " in iteration $(only(loops)) of its loop" : " in iterations $(Tuple(loops)) of its loops")
    end
    lines = unique([p.access.line, q.access.line])
    stores = p === q ? "the store at $(only(lines)) writes" : "two stores at $(join(lines, " and ")) write"
    past = at[2][GridAxis(1)] > grid[1]
    why = past ? "The grid has $(grid[1]) points along its first axis, and the four cores of a column always compute four at a time: \
        those past its end, up to $(reach[1]), compute and store too, which is only right past the end of the array. Give the store an \
        index that grows with `nt.bid(1)` and is past the end for them, such as `nt.bid(1)` itself, or launch on a grid of \
        $(reach[1]) points, each with tiles of its own" : "The cores compute the points of a grid in no order, so the value that stays is not defined: give every point \
        tiles of its own, or store with `overlap = true` if both store the same values"
    return "$stores element $element of an array both $(describe(p, at[1])) and $(describe(q, at[2])). $why"
end
