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

function PairOfTiles(p::TileMapping, q::TileMapping, grid::Dims, trips::Dict{Int, Int})
    unknowns, low, high = Tuple{IndexVariable, Symbol}[], Int[], Int[]
    apart(m, v) = Int[coefficient(i, v) * s for (i, s) in zip(m.access.index, m.access.step)]
    columns = Vector{Int}[]     # for each unknown, how far apart along every dimension one more of it moves the tiles
    unknown(v, of, first, last, column) = (push!(unknowns, (v, of)); push!(low, first); push!(high, last); push!(columns, column))
    function variable(v, first, last, of_p, of_q)
        if of_p && of_q && apart(p, v) == apart(q, v)
            unknown(v, :difference, first - last, last - first, apart(p, v))
        else
            of_p && unknown(v, :p, first, last, apart(p, v))
            of_q && unknown(v, :q, first, last, -apart(q, v))
        end
        return nothing
    end
    foreach(axis -> variable(GridAxis(axis), 1, grid[axis], true, true), eachindex(grid))
    foreach(l -> variable(LoopCounter(l), 0, trips[l] - 1, l in p.access.loops, l in q.access.loops), union(p.access.loops, q.access.loops))
    zero_of(m) = merge(m.values, Dict{IndexVariable, Int}(v => 0 for i in m.access.index for v in keys(i.terms) if !(v isa LaunchValue)))
    start = tile_corner(p, zero_of(p)) .- tile_corner(q, zero_of(q))
    bounds = map(eachindex(start)) do d
        # The tile of `p` ends after that of `q` starts, and starts before it ends.
        Bound(getindex.(columns, d), 1 - p.access.shape[d] - start[d], q.access.shape[d] - 1 - start[d])
    end
    return PairOfTiles(unknowns, low, high, bounds)
end

# The element of its array, from 0 along every dimension, at which the tile of `m` starts for `values` of its variables.
tile_corner(m::TileMapping, values) = [(evaluate_affine(i, values) - 1) * s for (i, s) in zip(m.access.index, m.access.step)]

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
# points are two, or `nothing` if there are none. The bounds leave few values to try for most kernels.
function shared_element(t::PairOfTiles, low::Vector{Int}, high::Vector{Int})
    tighten!(low, high, t.bounds) || return nothing
    same_point(t, low, high) && return nothing
    open = findall(low .< high)
    isempty(open) && return low
    i = argmin(i -> high[i] - low[i], open)
    for x in low[i]:high[i]
        found = shared_element(t, setindex!(copy(low), x, i), setindex!(copy(high), x, i))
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
    check_overlaps(mappings, grid, trips)

Fail if two points of `grid` store the same element of an array: which of the values stays is not
defined. Two stores with `overlap = true` may (see [`nt.store`](@ref)). `trips` are the iterations of
the loops of the kernel.
"""
function check_overlaps(mappings::Vector{TileMapping}, grid::Dims, trips::Dict{Int, Int})
    stores = filter(m -> m.access.kind === :store, mappings)
    for (n, p) in enumerate(stores), q in stores[n:end]
        p.access.arg == q.access.arg && !(p.access.overlap && q.access.overlap) || continue
        t = PairOfTiles(p, q, grid, trips)
        found = shared_element(t, copy(t.low), copy(t.high))
        found === nothing || throw(KernelError(overlap_problem(p, q, t, found, grid)))
    end
    return nothing
end

function overlap_problem(p::TileMapping, q::TileMapping, t::PairOfTiles, found::Vector{Int}, grid::Dims)
    at = (copy(p.values), copy(q.values))
    for ((v, of), x) in zip(t.unknowns, found)
        first = v isa GridAxis ? 1 : 0
        of === :q || (at[1][v] = of === :p ? x : first + max(x, 0))
        of === :p || (at[2][v] = of === :q ? x : first + max(-x, 0))
    end
    element = Tuple(max.(tile_corner(p, at[1]), tile_corner(q, at[2])) .+ 1)
    function describe(m, values)
        point = Tuple(values[GridAxis(axis)] for axis in eachindex(grid))
        loops = [values[LoopCounter(l)] + 1 for l in m.access.loops]
        return "for grid point $point" * (isempty(loops) ? "" : length(loops) == 1 ? " in iteration $(only(loops)) of its loop" : " in iterations $(Tuple(loops)) of its loops")
    end
    lines = unique([p.access.line, q.access.line])
    stores = p === q ? "the store at $(only(lines)) writes" : "two stores at $(join(lines, " and ")) write"
    return "$stores element $element of an array both $(describe(p, at[1])) and $(describe(q, at[2])). The cores compute \
        the points of a grid in no order, so the value that stays is not defined: give every point tiles of its own, or \
        store with `overlap = true` if both store the same values"
end
