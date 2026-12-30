# Fills that nothing reads. A kernel makes a tile and puts its parts into it:
#
#     patches = zeros(BFloat16, P, K)
#     for k in 1:K
#         patches = nt.insert(patches, (1, k), column(k))
#     end
#
# Every element of the zeros is replaced before anything reads the tile, so a core need not
# write them. `drop_fills!` goes through the kernel as a core would, without computing: it
# follows each filled tile through the loops, whose ranges are constants, and notes which
# elements were replaced. A fill stays if an element may be read before that, or if this is
# not known: for a range, a condition or an index that is no constant, or in a kernel of
# more than `MOST_PASSES` steps.

const MOST_PASSES = 20_000

# A tile on its way through a kernel: which elements were replaced, and the fills it is from.
struct FilledTile
    replaced::BitArray
    fills::Vector{RegionIR.Op}
end

mutable struct FillWalk
    const ir::RegionIR.IR
    const visited::Set{RegionIR.Op}         # what is done to filled tiles, and what is around it
    const met::Set{RegionIR.Op}             # the fills
    const read::Set{RegionIR.Op}            # those of which an element may be read
    left::Int
end

# The operands that the results of `op` are, as far as a tile is passed on by it: pairs of values.
function passes_on(ir::RegionIR.IR, op::RegionIR.Op)
    k, results = RegionIR.kind(ir, op), RegionIR.results(ir, op)
    k == k"nputile.insert" && return Any[RegionIR.operand(ir, op, :tile) => only(results)]
    k in (k"nputile.copy", k"julia.pi", k"julia.value") && return Any[first(RegionIR.operands(ir, op)) => only(results)]
    yields = Any[y => r for region in RegionIR.regions(ir, op) for (y, r) in zip(yielded(ir, region), results)]
    k == k"core.if" && return yields
    k == k"scf.for" || return Any[]
    carried, inside = collect(Any, RegionIR.operands(ir, op))[4:end], RegionIR.arguments(ir, RegionIR.region(ir, op, :body))[2:end]
    return Any[yields; [c => a for (c, a) in zip(carried, inside)]; [c => r for (c, r) in zip(carried, results)]]
end

"""
    drop_fills!(ir) -> Int

Make the filled tiles of the kernel `ir` (`nputile.tile`) whose first elements nothing
reads tiles without a fill, and return how many there were.
"""
function drop_fills!(ir::RegionIR.IR)
    ops, parent = RegionIR.Op[], Dict{RegionIR.Op, RegionIR.Op}()
    RegionIR.walk(ir) do op
        push!(ops, op)
        for region in RegionIR.regions(ir, op), inner in RegionIR.ops(ir, region)
            parent[inner] = op
        end
    end
    fills = filter(op -> RegionIR.kind(ir, op) == k"nputile.tile" && !isempty(RegionIR.operands(ir, op, :fill)), ops)
    links = Any[link for op in ops for link in passes_on(ir, op)]
    visited = Set{RegionIR.Op}()
    for fill in fills
        # The values that the tile is, with parts replaced, and what uses them.
        values, count = Set{Any}((RegionIR.result(ir, fill),)), 0
        while length(values) != count
            count = length(values)
            foreach(((from, to),) -> from in values && push!(values, to), links)
        end
        uses = filter(op -> any(in(values), RegionIR.operands(ir, op)), ops)
        any(op -> RegionIR.kind(ir, op) == k"nputile.insert" && RegionIR.operand(ir, op, :tile) in values, uses) || continue
        for op in push!(uses, fill)
            while op !== nothing && !(op in visited)
                push!(visited, op)
                op = get(parent, op, nothing)
            end
        end
    end
    isempty(visited) && return 0
    walk = FillWalk(ir, visited, Set{RegionIR.Op}(), Set{RegionIR.Op}(), MOST_PASSES)
    walk_fills!(walk, RegionIR.ROOT, Dict{Any, Any}())
    walk.left > 0 || return 0
    unread = filter(op -> op in walk.met && !(op in walk.read), fills)
    foreach(op -> RegionIR.replace!(ir, op, k"nputile.tile"), unread)
    return length(unread)
end

# The elements `part` of the tile `v` are read.
function read_fill!(w::FillWalk, known, v, part = (:,))
    t = get(known, v, nothing)
    t isa FilledTile && !all(view(t.replaced, part...)) && union!(w.read, t.fills)
    return nothing
end

# The integer or the condition that `o` is in this pass, or `nothing`.
function known_number(ir::RegionIR.IR, known, o)
    c = constant_operand(ir, o)
    c === nothing || return c
    haskey(known, o) && return known[o]
    d = RegionIR.def(ir, o)
    f = d isa RegionIR.ResultOf ? called(ir, d.op) : nothing
    f isa Core.IntrinsicFunction || f in HOST_FUNCTIONS || return nothing
    args = map(a -> known_number(ir, known, a), collect(Any, RegionIR.operands(ir, d.op, :args)))
    all(a -> a isa Union{Integer, DataType}, args) || return nothing
    return try
        f(args...)
    catch
        nothing     # a division by zero
    end
end

# One pass through `region`, with what is `known` of its values: the counters of loops and
# the filled tiles.
function walk_fills!(w::FillWalk, region::RegionIR.Region, known)
    ir = w.ir
    for op in RegionIR.ops(ir, region)
        op in w.visited && w.left > 0 || continue
        w.left -= 1
        k, results = RegionIR.kind(ir, op), RegionIR.results(ir, op)
        if k == k"nputile.tile"
            push!(w.met, op)
            known[only(results)] = FilledTile(falses(size(RegionIR.type(ir, only(results)))), [op])
        elseif k == k"nputile.insert" || k == k"nputile.extract"
            tile, inserted = RegionIR.operand(ir, op, :tile), k == k"nputile.insert" ? RegionIR.operand(ir, op, :value) : nothing
            shape = part_size(RegionIR.type(ir, something(inserted, only(results))), RegionIR.type(ir, tile))
            index = map(o -> known_number(ir, known, o), RegionIR.operands(ir, op, :index))
            part = all(i -> i isa Integer, index) ? Tuple(((i - 1) * n + 1):(i * n) for (i, n) in zip(index, shape)) : nothing
            whole = size(RegionIR.type(ir, tile))
            found = part !== nothing && checkbounds(Bool, CartesianIndices(whole), part...)
            inserted === nothing && (read_fill!(w, known, tile, found ? part : (:,)); continue)
            read_fill!(w, known, inserted)
            pass_tiles!(known, (tile,), results)
            t = get(known, tile, nothing)
            (t === nothing || !found) && continue
            replaced = copy(t.replaced)
            replaced[part...] .= true
            known[only(results)] = FilledTile(replaced, t.fills)
        elseif k == k"core.if" && known_number(ir, known, RegionIR.operand(ir, op, :cond)) isa Bool
            arm = collect(RegionIR.regions(ir, op))[known_number(ir, known, RegionIR.operand(ir, op, :cond)) ? 1 : 2]
            walk_fills!(w, arm, known)
            pass_tiles!(known, yielded(ir, arm), results)
        elseif k == k"scf.for" && all(b -> known_number(ir, known, b) isa Integer, first(RegionIR.operands(ir, op), 3))
            body, carried = RegionIR.region(ir, op, :body), collect(Any, RegionIR.operands(ir, op))[4:end]
            lower, upper, step = map(b -> known_number(ir, known, b), first(RegionIR.operands(ir, op), 3))
            for counter in lower:step:(RegionIR.attributes(ir, op).inclusive ? upper : upper - 1)
                w.left > 0 || return nothing
                known[RegionIR.arguments(ir, body)[1]] = counter
                pass_tiles!(known, carried, RegionIR.arguments(ir, body)[2:end])
                walk_fills!(w, body, known)
                carried = yielded(ir, body)
            end
            pass_tiles!(known, carried, results)
        elseif isempty(RegionIR.regions(ir, op)) && !isempty(passes_on(ir, op))
            pass_tiles!(known, map(first, passes_on(ir, op)), results)
        elseif !RegionIR.isterminator(k)
            # Any other use reads the tile, and what is in a loop or a branch that is not known
            # to run may run or not: its own fills stay.
            foreach(o -> read_fill!(w, known, o), RegionIR.operands(ir, op))
            for inside in RegionIR.regions(ir, op)
                RegionIR.walk(ir, inside) do inner
                    foreach(o -> read_fill!(w, known, o), RegionIR.operands(ir, inner))
                    RegionIR.kind(ir, inner) == k"nputile.tile" && push!(w.read, inner)
                end
            end
        end
    end
    return nothing
end

# The values `to` are what `from` are, all at once.
function pass_tiles!(known, from, to)
    tiles = Any[get(known, v, nothing) for v in from]
    foreach((v, t) -> t isa FilledTile ? (known[v] = t) : delete!(known, v), to, tiles)
    return nothing
end

"""
    read_fills!(ir)

Have the kernel `ir` read the `Bool` itself where it reads a tile filled with one that is
only read, as `fill(true, M, N)` in `mask .& (a .< b)`.
"""
function read_fills!(ir::RegionIR.IR)
    # Of `Bool` only, as each load of a mask takes a comparison. For other types it would work
    # too, but change the code of the kernels that have such fills, with no gain measured.
    fills = RegionIR.Op[]
    RegionIR.walk(ir) do op
        RegionIR.kind(ir, op) == k"nputile.tile" && eltype(RegionIR.type(ir, RegionIR.result(ir, op))) === Bool &&
            !isempty(RegionIR.operands(ir, op, :fill)) && push!(fills, op)
    end
    foreach(op -> read_number!(ir, op), fills)
    return ir
end

function read_number!(ir::RegionIR.IR, fill::RegionIR.Op)
    tile, x = RegionIR.result(ir, fill), only(RegionIR.operands(ir, fill, :fill))
    values, moves = stored_values(ir, tile)
    loads = RegionIR.Op[]
    for v in values, use in RegionIR.uses(ir, v)
        f = called(ir, use.op)
        if f === vload || f === Base.getindex
            push!(loads, use.op)
        else
            # A broadcast may be kept in its memory (`nputile.move`), which does not read it.
            f === tile_view || (RegionIR.kind(ir, use.op) == k"nputile.move" && use.index >= 2) || return false
        end
    end
    (isempty(moves) && !isempty(loads)) || return false
    for op in loads
        V = RegionIR.type(ir, RegionIR.result(ir, op))
        at = RegionIR.Builder(ir, RegionIR.before(op); loc = RegionIR.location(ir, op))
        RegionIR.replace!(ir, op => (V <: Vec ? call!(at, vbroadcast, V, literal(V), x) : x,))
    end
    return drop_unread!(ir, tile, RegionIR.Op[])
end
