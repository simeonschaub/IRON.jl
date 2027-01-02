# Elements that a stage stores and that it stores or loads once more.
#
# The cores compute the points of a grid in no order, so an element that two of
# them store has the value of either, and one that a point loads and another stores
# is loaded before or after that. A launch knows the index of every tile exactly, and
# finds out whether there is such an element before it starts. One point may store an
# element more than once: its tiles leave its core one after the other, and the last
# one stays. It may load an element before it stores it, but not after: the host
# sends tiles ahead of the cores that wait for them.

# A sum of the `unknowns`, `coefficients` times each, that is from `low` to `high`.
struct Bound
    coefficients::Vector{Int}
    low::Int
    high::Int
end

"""
    PairOfTiles

The tiles that a store has for the grid point `p`, and a store or a load of the same memory for the grid
point `q`, as unknown integers from `low` to `high`: the coordinates of the points and the counters of
the loops around the two. Where both indices have a variable with the same coefficients, one unknown is the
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

# Values of the unknowns of `t` within `low` and `high` for which its tiles share an element, and which
# `allowed(low, high)` does not say are all right, or `nothing` if there are none. The bounds leave few
# values to try for most kernels.
function shared_element(allowed, t::PairOfTiles, low::Vector{Int}, high::Vector{Int})
    tighten!(low, high, t.bounds) || return nothing
    allowed(low, high) && return nothing
    open = findall(low .< high)
    isempty(open) && return low
    i = argmin(i -> high[i] - low[i], open)
    for x in low[i]:high[i]
        found = shared_element(allowed, t, setindex!(copy(low), x, i), setindex!(copy(high), x, i))
        found === nothing || return found
    end
    return nothing
end

# The least and the most that `v` is larger for `p` than for `q`, for all values from `low` to `high`.
function difference(t::PairOfTiles, v::IndexVariable, low::Vector{Int}, high::Vector{Int})
    i = findfirst(u -> first(u) == v, t.unknowns)
    # The unknown for `q` follows that for `p`.
    return last(t.unknowns[i]) === :difference ? (low[i], high[i]) : (low[i] - high[i + 1], high[i] - low[i + 1])
end

# Whether `p` and `q` have the same coordinates for all values from `low` to `high`.
same_point(t::PairOfTiles, grid::Dims, low::Vector{Int}, high::Vector{Int}) =
    all(axis -> difference(t, GridAxis(axis), low, high) == (0, 0), eachindex(grid))

# Whether the kernel makes the access of `q` before that of `p` for all values from `low` to `high`. `loops` are
# those around both, and `first` says whether `q` is the first of the two in an iteration.
function made_before(t::PairOfTiles, loops::Vector{Int}, first::Bool, low::Vector{Int}, high::Vector{Int})
    for l in loops
        least, most = difference(t, LoopCounter(l), low, high)
        least == most == 0 || return least > 0
    end
    return first
end

"""
    check_overlaps(mappings, grid, trips, memory)

Fail if two points of `grid` store the same element, of which either value may stay, or if a point
loads an element that another one stores, or that it has stored itself. Two stores with `overlap =
true` may have the same elements (see [`nt.store`](@ref)). `mappings` are in the order of the
kernel, `trips` are the iterations of its loops, and `memory` has a number for each of its array arguments,
the same one for arrays that share their memory.
"""
function check_overlaps(mappings::Vector{TileMapping}, grid::Dims, trips::Dict{Int, Int}, memory::Dict{Int, Int})
    if length(grid) == 1 && grid[1] % CORE_ROWS != 0
        # Two columns compute a point of such a grid (see `column_rounds`), and one could load what the other has stored.
        stored = Set(memory[m.access.arg] for m in mappings if m.access.kind === :store)
        i = findfirst(m -> m.access.kind === :load && memory[m.access.arg] in stored, mappings)
        i === nothing || kernel_error(
            "the load at $(mappings[i].access.line) is from the memory that the kernel stores into, so its grid has a multiple of \
            $CORE_ROWS points; got $(grid[1])"
        )
    end
    for (i, p) in enumerate(mappings), (j, q) in enumerate(mappings)
        load = q.access.kind === :load
        p.access.kind === :store && (load || i <= j) && memory[p.access.arg] == memory[q.access.arg] || continue
        p.access.overlap && q.access.overlap && continue
        p.dims == q.dims || kernel_error(
            "the store at $(p.access.line) and the $(q.access.kind) at $(q.access.line) are of arrays that share their memory \
            and have other sizes, $(join(p.dims, " x ")) and $(join(q.dims, " x ")): give the kernel the same array for both"
        )
        t, loops = PairOfTiles(p, q, grid, trips), intersect(p.access.loops, q.access.loops)
        found = shared_element(t, copy(t.low), copy(t.high)) do low, high
            same_point(t, grid, low, high) && (!load || made_before(t, loops, j < i, low, high))
        end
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
    q.access.kind === :load && return "the load at $(q.access.line) reads element $element of an array $(describe(q, at[2])), and the \
        store at $(p.access.line) writes it $(describe(p, at[1])). The cores compute the points of a grid in no order, and a \
        tile is sent to them before they store others, so the value that is loaded is not defined: use the tile that was \
        stored, store into another array, or load it in a later stage"
    lines = unique([p.access.line, q.access.line])
    stores = p === q ? "the store at $(only(lines)) writes" : "two stores at $(join(lines, " and ")) write"
    return "$stores element $element of an array both $(describe(p, at[1])) and $(describe(q, at[2])). The cores compute \
        the points of a grid in no order, so the value that stays is not defined: give every point tiles of its own, or \
        store with `overlap = true` if both store the same values"
end
