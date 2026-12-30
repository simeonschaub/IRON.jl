# One loop for broadcasts that follow each other.
#
# A dotted expression over tiles is a loop over the vectors of its result
# (`copyto!` of a broadcast, in `language.jl`), and a kernel that is written as
# a sequence of them,
#
#     t = x .+ s .* w
#     u = t .* x .- w
#
# is a sequence of loops, each of which stores its tile for the next to load.
# `fuse_broadcasts!` makes one loop of such neighbors: the second computes from
# the vectors that the first has computed, and a tile that nothing else reads
# is not made at all. A core then has the work of several expressions in one
# loop body, which fills its vector unit better than a short body does, and
# what the expressions share, as the limbs of a `Float32` factor, is computed
# once.
#
# Two loops are made one where that changes nothing but the order in which
# the elements are computed:
#
# - both run over the same vectors, and are nothing but loads, stores and
#   functions of vectors (`lane_loop`);
# - the second loads what the first stores only at the place the first stores
#   it in the same iteration;
# - the second stores into no tile that the first uses;
# - between them, there is only what can be computed before the first (new
#   tiles, parts and views, numbers), the tiles that the first has made
#   (`nputile.move`), which are then made after the loop, and what puts tiles
#   together (`nputile.insert`) or is a part of a result, which the second
#   does not read and which then follows the loop.
#
# In an iteration of the loop, all loads come before all stores. A core may
# keep a result in the memory of an operand of its type (`nputile.move`), and
# then an element is read before it is replaced. An operand of another shape,
# as the column that a broadcast repeats or a part at a step, is read in other
# iterations too: the loops are made one only if it is a tile of its own,
# which a result is never kept in (`own_tile`), or a part of a tile
# (`whole_tile`) that no operand of the result's shape is a part of.

# The bounds of the loop `op` if it is an `scf.for` over constants that carries
# nothing, or `nothing`.
function constant_loop(ir::RegionIR.IR, op::RegionIR.Op)
    RegionIR.kind(ir, op) == k"scf.for" || return nothing
    operands = RegionIR.operands(ir, op)
    (length(operands) == 3 && isempty(RegionIR.results(ir, op))) || return nothing
    bounds = map(o -> constant_operand(ir, o), operands)
    all(b -> b isa Int, bounds) || return nothing
    return (bounds..., RegionIR.attributes(ir, op).inclusive)
end

# Have loops that count the vectors of a column count its rows: `for i in 1:n`, of whose counter only
# `(i - 1) * L + 1` is used, with constants `n` and `L`, becomes `for row in 1:L:(n * L)`. The loops of broadcasts
# are written so, and what reads loops knows them (see `is_straight`).
function count_rows!(ir::RegionIR.IR)
    loops = RegionIR.Op[]
    RegionIR.walk(op -> constant_loop(ir, op) === nothing || push!(loops, op), ir)
    for loop in loops
        lower, upper, step, inclusive = constant_loop(ir, loop)
        counter = only(RegionIR.arguments(ir, only(RegionIR.regions(ir, loop))))
        before, vectors = only_used_in(ir, Core.Intrinsics.sub_int, [counter])
        L, starts = only_used_in(ir, Core.Intrinsics.mul_int, vectors)
        after, rows = only_used_in(ir, Core.Intrinsics.add_int, starts)
        lower == step == before == after == 1 && L > 1 || continue
        foreach(row -> RegionIR.replace_uses!(ir, row => counter), rows)
        RegionIR.setoperand!(ir, RegionIR.Use(loop, 2), RegionIR.Literal((upper - !inclusive) * L + !inclusive))
        RegionIR.setoperand!(ir, RegionIR.Use(loop, 3), RegionIR.Literal(L))
        RegionIR.redefined!(ir, counter)
    end
    RegionIR.dce!(ir)
    return ir
end

# The constant `c` and the results of all that `values` are used in, if that is only `f(value, c)`; otherwise 0 and none.
function only_used_in(ir::RegionIR.IR, f, values::Vector{RegionIR.Value})
    ops = unique(use.op for v in values for use in RegionIR.uses(ir, v))
    constants = unique(called(ir, op) === f ? constant_operand(ir, RegionIR.operands(ir, op, :args)[2]) : nothing for op in ops)
    length(constants) == 1 && only(constants) isa Int || return 0, RegionIR.Value[]
    return only(constants), RegionIR.Value[RegionIR.result(ir, op) for op in ops]
end

is_tile_value(ir::RegionIR.IR, o) = o isa RegionIR.Value && (T = RegionIR.type(ir, o); T isa DataType && T <: Tile)

# What a loop of a broadcast is made of.
struct LaneLoop
    loops::Vector{RegionIR.Op}      # the nest, from the outermost
    bounds::Vector{Any}
    loads::Vector{RegionIR.Op}      # `vload`s and reads of elements, anywhere in the nest
    stores::Vector{RegionIR.Op}     # `vstore!`s, in the innermost loop
end

"""
    lane_loop(ir, op) -> Union{LaneLoop, Nothing}

The loop `op` as the loop of a broadcast: a nest of loops over constants, one
in the other, with nothing else in them than loads from tiles, functions of
what was loaded, and, in the innermost one, stores of vectors; or `nothing`.
"""
function lane_loop(ir::RegionIR.IR, op::RegionIR.Op)
    found = LaneLoop(RegionIR.Op[], Any[], RegionIR.Op[], RegionIR.Op[])
    while true
        bounds = constant_loop(ir, op)
        bounds === nothing && return nothing
        push!(found.loops, op)
        push!(found.bounds, bounds)
        body = only(RegionIR.regions(ir, op))
        inner = nothing
        last = RegionIR.terminator(ir, body)
        for o in RegionIR.ops(ir, body)
            o == last && continue
            if RegionIR.kind(ir, o) == k"scf.for"
                (inner === nothing && isempty(found.stores)) || return nothing
                inner = o
                continue
            end
            f = called(ir, o)
            f === nothing && return nothing
            args = RegionIR.operands(ir, o, :args)
            if f === vload || (f === Base.getindex && is_tile_value(ir, args[1]))
                push!(found.loads, o)
            elseif f === vstore!
                inner === nothing || return nothing
                push!(found.stores, o)
            else
                # A function of vectors and numbers.
                any(a -> is_tile_value(ir, a), args) && return nothing
                results = RegionIR.results(ir, o)
                (length(results) == 1 && RegionIR.type(ir, only(results)) <: Union{Vec, Number}) || return nothing
            end
        end
        if inner === nothing
            isempty(found.stores) && return nothing
            return found
        end
        # Loads next to an inner loop are of what a broadcast repeats; stores are in the innermost.
        isempty(found.stores) || return nothing
        op = inner
    end
    return
end

# The tile that the store or load `op` of a loop is of, and its index.
function accessed(ir::RegionIR.IR, op::RegionIR.Op)
    args = RegionIR.operands(ir, op, :args)
    f = called(ir, op)
    f === vstore! && return args[2], args[3:end]
    f === vload && return args[2], args[3:end]
    return args[1], args[2:end]
end

# The tile that `v` is a view of the whole of (`tile_view` from its start), or `v`.
function viewed_tile(ir::RegionIR.IR, v)
    while v isa RegionIR.Value
        d = RegionIR.def(ir, v)
        d isa RegionIR.ResultOf || break
        called(ir, d.op) === tile_view || break
        args = RegionIR.operands(ir, d.op, :args)
        constant_operand(ir, args[3]) === 0 || break
        v = args[2]
    end
    return v
end

# The tile that `v` is a part or a view of: what `tile_view` and
# `nputile.extract` are given, however often.
function whole_tile(ir::RegionIR.IR, v)
    while v isa RegionIR.Value
        d = RegionIR.def(ir, v)
        d isa RegionIR.ResultOf || break
        if called(ir, d.op) === tile_view
            v = RegionIR.operands(ir, d.op, :args)[2]
        elseif RegionIR.kind(ir, d.op) == k"nputile.extract"
            v = RegionIR.operand(ir, d.op, :tile)
        else
            break
        end
    end
    return v
end

"""
    own_tile(ir, v) -> Bool

Whether the tile `v` is memory that no tile of another shape shares: a loaded
tile, a new one, or the result of a broadcast over such tiles.
"""
function own_tile(ir::RegionIR.IR, v, depth::Int = 0)
    (v isa RegionIR.Value && depth < 16) || return false
    d = RegionIR.def(ir, v)
    d isa RegionIR.ResultOf || return false
    k = RegionIR.kind(ir, d.op)
    k == k"nputile.load" && return true
    k == k"nputile.tile" && return true
    k == k"nputile.move" && return all(o -> own_tile(ir, o, depth + 1), RegionIR.operands(ir, d.op))
    return false
end

# The values that are the tile a loop stores into: the tile, its views, of the
# whole and of parts, and the results of broadcasts that it is
# (`nputile.move`), with the moves.
function stored_values(ir::RegionIR.IR, tile::RegionIR.Value)
    values, moves = RegionIR.Value[tile], RegionIR.Op[]
    i = 0
    while i < length(values)
        v = values[i += 1]
        for use in RegionIR.uses(ir, v)
            u = use.op
            if RegionIR.kind(ir, u) == k"nputile.move" && use.index == 1
                push!(moves, u)
                push!(values, RegionIR.result(ir, u))
            elseif called(ir, u) === tile_view
                r = RegionIR.result(ir, u)
                r in values || push!(values, r)
            end
        end
    end
    return values, moves
end

same_operand(a, b) = a == b || (a isa RegionIR.Literal && b isa RegionIR.Literal && isequal(a, b))

"""
    fusion_plan(ir, head, second, between) -> Union{NamedTuple, Nothing}

How the loops `head` and `second` of broadcasts (`LaneLoop`s) with the
operations `between` them become one loop, or `nothing` if they do not (see
the head of this file): the operations to move before the first loop
(`hoisted`) and after the second (`sunk`), and the loads of the second that are
of what the first stores, each with the stored vector (`forwarded`).
"""
function fusion_plan(ir::RegionIR.IR, head::LaneLoop, second::LaneLoop, between::Vector{RegionIR.Op})
    head.bounds == second.bounds || return nothing
    constant(o) = (c = constant_operand(ir, o); c === nothing ? o : c)
    counters(l) = RegionIR.Value[RegionIR.arguments(ir, only(RegionIR.regions(ir, o)))[1] for o in l.loops]
    renamed = Dict{Any, Any}(zip(counters(second), counters(head)))
    index(op, l) = Any[(i = constant(o); l === second ? get(renamed, i, i) : i) for o in accessed(ir, op)[2]]

    # What the first loop stores, by tile.
    stored = Dict{RegionIR.Value, RegionIR.Op}()
    moves = RegionIR.Op[]
    tiles = RegionIR.Value[]
    for s in head.stores
        tile = viewed_tile(ir, accessed(ir, s)[1])
        tile isa RegionIR.Value || return nothing
        push!(tiles, tile)
        values, ms = stored_values(ir, tile)
        append!(moves, ms)
        for v in values
            haskey(stored, v) && return nothing
            stored[v] = s
        end
    end

    # Between the loops: what can run before the first, and the tiles it made.
    hoisted, sunk = RegionIR.Op[], RegionIR.Op[]
    late = Set{RegionIR.Value}()        # values that are there only after the first loop
    apart = Set{RegionIR.Value}()       # those of them that the second loop may not read
    for o in between
        k = RegionIR.kind(ir, o)
        operands = RegionIR.operands(ir, o)
        if k == k"nputile.move" && o in moves
            # The other operands of a move are what the result may be kept in:
            # they are not read by it.
            push!(sunk, o)
            push!(late, RegionIR.result(ir, o))
            continue
        end
        f = called(ir, o)
        if k == k"nputile.insert" || (any(x -> x in late || haskey(stored, x), operands) && (k == k"nputile.extract" || f === tile_view))
            # What puts results together, or is a part or a view of them,
            # runs after both loops: the second reads nothing of it.
            push!(sunk, o)
            for r in RegionIR.results(ir, o)
                push!(late, r)
                push!(apart, r)
            end
            continue
        end
        any(x -> x in late || haskey(stored, x), operands) && return nothing
        pure = if k == k"nputile.tile"
            # A new tile, filled or not.
            !any(x -> is_tile_value(ir, x), operands)
        elseif f === tile_view || k == k"nputile.extract"
            true
        elseif f !== nothing && f !== vload && f !== vstore!
            results = RegionIR.results(ir, o)
            !any(a -> is_tile_value(ir, a), RegionIR.operands(ir, o, :args)) &&
                length(results) == 1 && RegionIR.type(ir, only(results)) <: Number
        else
            false
        end
        pure || return nothing
        push!(hoisted, o)
    end

    for loop in second.loops, o in RegionIR.ops(ir, only(RegionIR.regions(ir, loop)))
        any(x -> x in apart, RegionIR.operands(ir, o)) && return nothing
    end
    # The second loop reads what the first stored only where it was stored.
    forwarded = Pair{RegionIR.Op, Any}[]
    for l in second.loads
        tile, _ = accessed(ir, l)
        s = get(stored, viewed_tile(ir, tile), get(stored, tile, nothing))
        s === nothing && continue
        (called(ir, l) === vload && index(l, second) == index(s, head)) || return nothing
        V = RegionIR.type(ir, RegionIR.result(ir, l))
        value = RegionIR.operands(ir, s, :args)[1]
        (value isa RegionIR.Value && RegionIR.type(ir, value) === V) || return nothing
        push!(forwarded, l => value)
    end
    # Nothing else in the second loop uses what the first stored, and it
    # stores into nothing that the first uses.
    forwarded_loads = Set(first(p) for p in forwarded)
    inside_second = Set{RegionIR.Op}()
    for loop in second.loops, o in RegionIR.ops(ir, only(RegionIR.regions(ir, loop)))
        push!(inside_second, o)
    end
    for (v, _) in stored, use in RegionIR.uses(ir, v)
        (use.op in inside_second && !(use.op in forwarded_loads)) && return nothing
    end
    used_by_first = Set{Any}()
    for loop in head.loops, o in RegionIR.ops(ir, only(RegionIR.regions(ir, loop))), x in RegionIR.operands(ir, o)
        is_tile_value(ir, x) && push!(used_by_first, viewed_tile(ir, x))
    end
    for s in second.stores
        tile = viewed_tile(ir, accessed(ir, s)[1])
        tile isa RegionIR.Value || return nothing
        values, _ = stored_values(ir, tile)
        any(v -> v in used_by_first || haskey(stored, v), values) && return nothing
    end
    # An operand of another shape is a tile of its own, or a part of a tile
    # that no operand of the result's shape is a part of.
    shape = size(RegionIR.type(ir, accessed(ir, head.stores[1])[1]))
    kept_in = Set{Any}()
    for l in (head, second)
        for o in l.loads
            tile, _ = accessed(ir, o)
            size(RegionIR.type(ir, tile)) == shape && push!(kept_in, whole_tile(ir, tile))
        end
        # What a result may be kept in, as its `nputile.move` says.
        for st in l.stores
            _, ms = stored_values(ir, viewed_tile(ir, accessed(ir, st)[1]))
            for m in ms, x in RegionIR.operands(ir, m)[2:end]
                push!(kept_in, whole_tile(ir, x))
            end
        end
    end
    for l in (head, second), o in l.loads
        tile, _ = accessed(ir, o)
        haskey(stored, tile) && continue
        size(RegionIR.type(ir, tile)) == shape || own_tile(ir, tile) || !(whole_tile(ir, tile) in kept_in) || return nothing
    end
    for l in (head, second), s in l.stores
        size(RegionIR.type(ir, accessed(ir, s)[1])) == shape || return nothing
    end
    return (; hoisted, sunk, forwarded)
end

# Make the nest of `head` part of that of `second`, loop by loop.
function merge_loops!(ir::RegionIR.IR, head::LaneLoop, second::LaneLoop)
    for (a, b) in zip(reverse(head.loops), reverse(second.loops))
        from, to = only(RegionIR.regions(ir, a)), only(RegionIR.regions(ir, b))
        RegionIR.move_body!(ir, from, RegionIR.at_start(to))
        RegionIR.replace_uses!(ir, RegionIR.arguments(ir, from)[1] => RegionIR.arguments(ir, to)[1])
    end
    # The loops of `head` are now empty, the inner ones moved into `second`.
    for loop in head.loops
        RegionIR.erase!(ir, loop)
    end
    return nothing
end

# Remove the tile of the store `s` if nothing reads it: the store, the tile,
# its views and what it is as the result of a broadcast. The tiles that the
# result might have been kept in are what a broadcast computed from it may be
# kept in instead.
function drop_unread!(ir::RegionIR.IR, s::RegionIR.Op)
    tile = viewed_tile(ir, accessed(ir, s)[1])
    d = RegionIR.def(ir, tile)
    (d isa RegionIR.ResultOf && RegionIR.kind(ir, d.op) == k"nputile.tile") || return false
    values, moves = stored_values(ir, tile)
    hints = Tuple{RegionIR.Op, RegionIR.Value}[]
    for v in values, use in RegionIR.uses(ir, v)
        u = use.op
        u == s && continue
        u in moves && use.index == 1 && continue
        (called(ir, u) === tile_view && RegionIR.result(ir, u) in values) && continue
        if RegionIR.kind(ir, u) == k"nputile.move" && use.index >= 2 && !(u in moves)
            push!(hints, (u, v))
            continue
        end
        return false
    end
    into = Any[]
    for m in moves, o in RegionIR.operands(ir, m)[2:end]
        (o in values || o in into) || push!(into, o)
    end
    for (u, _) in unique(first, hints)
        operands = collect(Any, RegionIR.operands(ir, u))
        kept = Any[o for o in operands[2:end] if !(o in values)]
        for o in into
            (o in kept || o == operands[1] || RegionIR.type(ir, o) !== RegionIR.type(ir, RegionIR.result(ir, u))) && continue
            push!(kept, o)
        end
        if isempty(kept)
            RegionIR.replace!(ir, u => (operands[1],))
        else
            RegionIR.replace!(ir, u, k"nputile.move", operands[1], kept...)
        end
    end
    views = RegionIR.Op[]
    for v in values
        v == tile && continue
        d = RegionIR.def(ir, v)
        d isa RegionIR.ResultOf && called(ir, d.op) === tile_view && push!(views, d.op)
    end
    RegionIR.erase!(ir, RegionIR.Op[s; views; moves; RegionIR.def(ir, tile).op])
    return true
end

# Whether the loops of broadcasts that follow each other are made one: a switch
# for measurements and tests.
const FUSE_BROADCASTS = Ref(true)

"""
    fuse_broadcasts!(ir) -> Int

Make one loop of the loops of broadcasts in the kernel `ir` that follow each
other where that only changes the order in which elements are computed (see
the head of this file), and return how many loops that removed.
"""
function fuse_broadcasts!(ir::RegionIR.IR, region::RegionIR.Region = RegionIR.ROOT)
    FUSE_BROADCASTS[] || return 0
    fused = fuse_region!(ir, region)
    for op in collect(RegionIR.ops(ir, region)), inner in collect(RegionIR.regions(ir, op))
        fused += fuse_broadcasts!(ir, inner)
    end
    return fused
end

function fuse_region!(ir::RegionIR.IR, region::RegionIR.Region)
    fused = 0
    again = true
    while again
        again = false
        ops = collect(RegionIR.ops(ir, region))
        i = 1
        while i <= length(ops)
            head = lane_loop(ir, ops[i])
            if head === nothing
                i += 1
                continue
            end
            j = i + 1
            while j <= length(ops) && RegionIR.kind(ir, ops[j]) != k"scf.for"
                j += 1
            end
            second = j <= length(ops) ? lane_loop(ir, ops[j]) : nothing
            plan = second === nothing ? nothing : fusion_plan(ir, head, second, ops[(i + 1):(j - 1)])
            if plan === nothing
                i = j
                continue
            end
            fuse_pair!(ir, head, second, plan)
            fused += 1
            again = true
            break
        end
    end
    return fused
end

function fuse_pair!(ir::RegionIR.IR, head::LaneLoop, second::LaneLoop, plan)
    for o in plan.hoisted
        RegionIR.move!(ir, o, RegionIR.before(head.loops[1]))
    end
    at = second.loops[1]
    for o in plan.sunk
        RegionIR.move!(ir, o, RegionIR.after(at))
        at = o
    end
    stores = RegionIR.Op[head.stores; second.stores]
    merge_loops!(ir, head, second)
    for (load, value) in plan.forwarded
        RegionIR.replace!(ir, load => (value,))
    end
    # All stores after all loads.
    body = only(RegionIR.regions(ir, second.loops[end]))
    for s in stores
        RegionIR.move!(ir, s, RegionIR.before(RegionIR.terminator(ir, body)))
    end
    for s in head.stores
        drop_unread!(ir, s)
    end
    return nothing
end

# --- a broadcast that is inserted into a tile ---------------------------------------------
#
#     out = nt.insert(out, (1, c), f.(nt.extract(x, (1, c), (M, 1))))
#
# The broadcast computes a new tile, which the insert then copies into its
# part of `out`. `insert_in_place!` has the broadcast start from that part
# instead, as `muladd` starts from its third argument: a copy of the part
# (`nputile.copy` of an `nputile.extract`), all of which the loop replaces. A
# core keeps that copy where the part is if nothing else uses `out` meanwhile,
# and then neither it nor the insert copies anything.

# Whether `v` is there before `op`, which is in `region`: made outside it, or earlier in it.
function made_before(ir::RegionIR.IR, v, op::RegionIR.Op, order::Dict{RegionIR.Op, Int})
    v isa RegionIR.Value || return true
    d = RegionIR.def(ir, v)
    d isa RegionIR.ResultOf || return true
    haskey(order, d.op) || return true
    return order[d.op] < order[op]
end

# Whether an operation in `ops`, or in what they hold, uses the tile `tile` or a part or view of it.
function uses_tile(ir::RegionIR.IR, ops, tile::RegionIR.Value)
    base(v) = begin
        while v isa RegionIR.Value
            d = RegionIR.def(ir, v)
            d isa RegionIR.ResultOf || break
            if called(ir, d.op) === tile_view
                v = RegionIR.operands(ir, d.op, :args)[2]
            elseif RegionIR.kind(ir, d.op) == k"nputile.extract"
                v = RegionIR.operand(ir, d.op, :tile)
            else
                break
            end
        end
        v
    end
    target = base(tile)
    found = false
    visit(o) = begin
        found && return
        any(x -> is_tile_value(ir, x) && base(x) == target, RegionIR.operands(ir, o)) && (found = true)
        for r in RegionIR.regions(ir, o), inner in RegionIR.ops(ir, r)
            visit(inner)
        end
    end
    foreach(visit, ops)
    return found
end

"""
    insert_in_place!(ir; computed = false) -> Int

Have every broadcast of the kernel `ir` whose result is only inserted into a
tile compute it from a copy of the part it is inserted into (see above), and
return how many there were. With `computed`, only those inserted at an index
that is not a constant: that is the pass before `fuse_broadcasts!`, after which
the inserts of joined loops follow the loop and only `store_into_parts!` reaches
them, which takes one insert into a tile at such an index.
"""
function insert_in_place!(ir::RegionIR.IR, region::RegionIR.Region = RegionIR.ROOT; computed::Bool = false)
    FUSE_BROADCASTS[] || return 0
    # First the loops that fill several parts of a tile: taking one of their parts here would
    # leave the others behind an insert, which is after the loop.
    changed = computed ? 0 : store_into_parts!(ir, region; joined = true)
    for insert in collect(RegionIR.ops(ir, region))
        RegionIR.kind(ir, insert) == k"nputile.insert" || continue
        # Before the loops are joined, only where `store_into_parts!` could do nothing after it.
        computed && all(o -> constant_operand(ir, o) isa Int, RegionIR.operands(ir, insert, :index)) && continue
        # Anew for every insert: the one before may have replaced operations.
        ops = collect(RegionIR.ops(ir, region))
        order = Dict{RegionIR.Op, Int}(o => i for (i, o) in enumerate(ops))
        whole, value = RegionIR.operand(ir, insert, :tile), RegionIR.operand(ir, insert, :value)
        index = collect(Any, RegionIR.operands(ir, insert, :index))
        (whole isa RegionIR.Value && value isa RegionIR.Value) || continue
        V, W = RegionIR.type(ir, value), RegionIR.type(ir, whole)
        contiguous(size(V), size(W)) || continue
        d = RegionIR.def(ir, value)
        d isa RegionIR.ResultOf || continue
        move = RegionIR.kind(ir, d.op) == k"nputile.move" ? d.op : nothing
        made = move === nothing ? value : RegionIR.operand(ir, move, :tile)
        made isa RegionIR.Value || continue
        m = RegionIR.def(ir, made)
        (m isa RegionIR.ResultOf && RegionIR.kind(ir, m.op) == k"nputile.tile" && isempty(RegionIR.operands(ir, m.op))) || continue
        haskey(order, m.op) || continue
        # The new tile is only what a loop fills, as it is or as a view of it, and the insert takes.
        count(use -> called(ir, use.op) !== tile_view, RegionIR.uses(ir, value)) == 1 || continue
        values, moves = stored_values(ir, made)
        (move === nothing ? isempty(moves) : moves == [move]) || continue
        all(x -> made_before(ir, x, m.op, order), Any[whole; index]) || continue
        uses_tile(ir, ops[(order[m.op] + 1):(order[insert] - 1)], whole) && continue
        part = RegionIR.insert!(ir, RegionIR.before(m.op), k"nputile.extract", whole, index...; types = (V,), loc = RegionIR.location(ir, insert))
        copy = RegionIR.insert!(ir, RegionIR.before(m.op), k"nputile.copy", RegionIR.result(ir, part); types = (V,), loc = RegionIR.location(ir, insert))
        move === nothing || RegionIR.replace!(ir, move => (made,))
        RegionIR.replace!(ir, m.op => (RegionIR.result(ir, copy),))
        changed += 1
    end
    computed || (changed += store_into_parts!(ir, region))
    for op in collect(RegionIR.ops(ir, region)), inner in collect(RegionIR.regions(ir, op))
        changed += insert_in_place!(ir, inner; computed)
    end
    return changed
end

# --- a broadcast that is inserted as a part that is not contiguous --------------------------
#
#     both = nt.insert(nt.insert(zeros(Float32, 32, 16), (1, 1), a .+ b), (2, 1), a .- b)
#
# The upper rows of every column are no tile that a broadcast could compute
# in: a tile is contiguous memory. `store_into_parts!` has the loop of the
# broadcast store its vectors into the tile itself instead, each at the
# element of the part's column it belongs to, so that neither the new tile
# nor the insert is left. The tile that is inserted into is a copy
# (`nputile.copy`) if anything else uses it, which a core keeps in place
# where it can. The same serves a contiguous part that `insert_in_place!` has
# left, as the second of two results of one loop that are put together.

# Whether an operation in `ops`, or in what they hold, reads the tile `tile`
# or a part or view of it: uses it other than as what a vector is stored into.
function reads_tile(ir::RegionIR.IR, ops, tile::RegionIR.Value)
    target = whole_tile(ir, tile)
    found = false
    visit(o) = begin
        found && return
        # A view reads nothing by itself, and a store only its vector.
        if called(ir, o) !== tile_view
            stores = called(ir, o) === vstore!
            for (n, x) in enumerate(is_call(ir, o) ? RegionIR.operands(ir, o, :args) : RegionIR.operands(ir, o))
                (stores && n == 2) && continue
                is_tile_value(ir, x) && whole_tile(ir, x) == target && (found = true)
            end
        end
        for r in RegionIR.regions(ir, o), inner in RegionIR.ops(ir, r)
            visit(inner)
        end
    end
    foreach(visit, ops)
    return found
end

# The operation of `ops` that `op` is, or is in.
function holder(ir::RegionIR.IR, ops::Vector{RegionIR.Op}, op::RegionIR.Op)
    inside(o) = o == op || any(r -> any(inside, RegionIR.ops(ir, r)), RegionIR.regions(ir, o))
    i = findfirst(inside, ops)
    return i === nothing ? nothing : ops[i]
end

# Whether the integer `x` is a sum of constant multiples of `nt.bid`s, loop counters and arguments
# of the kernel: a launch can check a view that starts there. `affine` finds the same sums once a kernel
# is read, and has to find every one that this does.
function is_counted(ir::RegionIR.IR, @nospecialize(x))
    (x isa Int || constant_operand(ir, x) isa Int) && return true
    x isa RegionIR.Value || return false
    d = RegionIR.def(ir, x)
    if d isa RegionIR.ArgumentOf
        d.region == RegionIR.ROOT && return true
        loop = defined_by(ir, x)
        return loop !== nothing && RegionIR.kind(ir, loop) == k"scf.for" && Int(d.k) == 1
    end
    RegionIR.kind(ir, d.op) == k"nputile.bid" && return true
    f = called(ir, d.op)
    some = f in (Core.Intrinsics.add_int, Core.Intrinsics.sub_int, Core.Intrinsics.mul_int) ? RegionIR.operands(ir, d.op, :args) : ()
    isempty(some) && return false
    return all(o -> is_counted(ir, o), some) && (f !== Core.Intrinsics.mul_int || any(o -> constant_operand(ir, o) isa Int, some))
end

"""
    store_into_parts!(ir, region; joined = false) -> Int

Have every broadcast in `region` of the kernel `ir` whose result is only
inserted into a tile, and that `insert_in_place!` has left, store its vectors
into that tile (see above), and return how many there were. The index is made of
constants and counters (see `is_counted`). With `joined`, only those of loops that
store more than one result.
"""
function store_into_parts!(ir::RegionIR.IR, region::RegionIR.Region; joined::Bool = false)
    changed = 0
    # The parts that loops store into already, by the tile.
    parts = Dict{RegionIR.Value, Vector{Any}}()
    add = GlobalRef(Core.Intrinsics, :add_int)
    mul = GlobalRef(Core.Intrinsics, :mul_int)
    for insert in collect(RegionIR.ops(ir, region))
        RegionIR.kind(ir, insert) == k"nputile.insert" || continue
        ops = collect(RegionIR.ops(ir, region))
        order = Dict{RegionIR.Op, Int}(o => i for (i, o) in enumerate(ops))
        whole, value = RegionIR.operand(ir, insert, :tile), RegionIR.operand(ir, insert, :value)
        (whole isa RegionIR.Value && value isa RegionIR.Value) || continue
        V, W = RegionIR.type(ir, value), RegionIR.type(ir, whole)
        (ndims(V) >= 2 && ndims(W) >= 2 && eltype(V) === eltype(W)) || continue
        index = Any[something(constant_operand(ir, o), o) for o in RegionIR.operands(ir, insert, :index)]
        fixed = all(i -> i isa Int, index)
        all(i -> is_counted(ir, i), index) || continue
        # The value is a new tile that one loop fills and only the insert takes.
        d = RegionIR.def(ir, value)
        d isa RegionIR.ResultOf || continue
        move = RegionIR.kind(ir, d.op) == k"nputile.move" ? d.op : nothing
        made = move === nothing ? value : RegionIR.operand(ir, move, :tile)
        made isa RegionIR.Value || continue
        m = RegionIR.def(ir, made)
        (m isa RegionIR.ResultOf && RegionIR.kind(ir, m.op) == k"nputile.tile" && isempty(RegionIR.operands(ir, m.op))) || continue
        count(use -> called(ir, use.op) !== tile_view, RegionIR.uses(ir, value)) == 1 || continue
        values, moves = stored_values(ir, made)
        (move === nothing ? isempty(moves) : moves == [move]) || continue
        stores, views, plain = RegionIR.Op[], RegionIR.Op[], true
        # The loop stores into a matrix of the rows and columns that it counts.
        looped = nothing
        for v in values, use in RegionIR.uses(ir, v)
            u = use.op
            if u == insert || u == move
            elseif called(ir, u) === tile_view && RegionIR.result(ir, u) in values
                push!(views, u)
            elseif called(ir, u) === vstore! && use.index == 3 && length(RegionIR.operands(ir, u, :args)) == 4 &&
                    size(RegionIR.type(ir, v)) == something(looped, size(RegionIR.type(ir, v)))
                looped = size(RegionIR.type(ir, v))
                push!(stores, u)
            else
                plain = false
            end
        end
        (plain && !isempty(stores)) || continue
        part = part_matrix(V, W, first(looped))
        (part !== nothing && part.size == looped) || continue
        loops = unique(RegionIR.Op[something(holder(ir, ops, st), insert) for st in stores])
        (length(loops) == 1 && only(loops) != insert && lane_loop(ir, only(loops)) !== nothing) || continue
        loop = only(loops)
        joined && length(lane_loop(ir, loop).stores) < 2 && continue
        haskey(order, m.op) && order[m.op] < order[loop] < order[insert] || continue
        # The tile is there before the loop, and nothing reads it from the loop to the insert.
        all(x -> made_before(ir, x, loop, order), Any[whole; index]) || continue
        reads_tile(ir, ops[order[loop]:(order[insert] - 1)], whole) && continue
        # Parts that loops already store into are others of the same shape.
        taken = get(parts, whole, nothing)
        taken === nothing || (fixed && all(p -> p[1] == size(V) && p[2] != index && all(i -> i isa Int, p[2]), taken)) || continue

        loc = RegionIR.location(ir, insert)
        into = if taken !== nothing || RegionIR.nuses(ir, whole) == 1
            whole
        else
            RegionIR.result(ir, RegionIR.insert!(ir, RegionIR.before(loop), k"nputile.copy", whole; types = (W,), loc))
        end
        call(before, f, T, args...) = RegionIR.result(
            ir, RegionIR.insert!(ir, RegionIR.before(before), k"julia.call", f, args...; types = (T,), loc = RegionIR.location(ir, before)),
        )
        # The part from its first element to its last, as a view, which a launch checks.
        shape, strides = part_size(V, W), cumprod([1; collect(Int, size(W))[1:(end - 1)]])
        steps = shape .* strides
        start = RegionIR.Literal(sum(i isa Int ? (i - 1) * n : -n for (i, n) in zip(index, steps)))
        for (i, n) in zip(index, steps)
            i isa Int || (start = call(loop, add, Int, call(loop, mul, Int, i, RegionIR.Literal(n)), start))
        end
        Part = Tile{eltype(W), Tuple{sum((shape .- 1) .* strides) + 1}}
        view = call(loop, GlobalRef(NPUTile, :tile_view), Part, RegionIR.Literal(Part), into, start)
        # Element (i, j) of the part is element `i + (j - 1) * M` of the view.
        M = part.stride
        for st in stores
            vector, _, i, j = RegionIR.operands(ir, st, :args)
            at = call(st, add, Int, call(st, add, Int, call(st, mul, Int, j, RegionIR.Literal(M)), i), RegionIR.Literal(-M))
            call(st, GlobalRef(IRON, :vstore!), RegionIR.type(ir, RegionIR.result(ir, st)), vector, view, at)
        end
        RegionIR.replace!(ir, insert => (into,))
        RegionIR.erase!(ir, RegionIR.Op[stores; views; moves; m.op])
        push!(get!(() -> Any[], parts, into), (size(V), index))
        changed += 1
    end
    return changed
end

"""
    emit_in_one_loop!(kc, block, op) -> Bool

Emit the loop `op` over the columns of whole tiles, with one over the vectors of a column in it, as one loop
over all vectors of the tiles, if it is such a loop of a broadcast that computes lane by lane (see `is_straight`),
and return whether it was emitted. A core starts a loop anew for every column otherwise, which for two tiles of
64 x 16 `BFloat16` takes most of the time of their sum. The kernel IR keeps the two loops, which all that reads it knows.
"""
function emit_in_one_loop!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    em, ir = emitted_plan(kc), kc.ir
    nest = em === nothing ? nothing : lane_loop(ir, op)
    (nest !== nothing && length(nest.loops) == 2) || return false
    accesses = [nest.loads; nest.stores]
    # Tiles in strips that are not read straight through have no column after the other.
    any(o -> o in em.plan.strips && !(o in em.plan.straight), accesses) && return false
    is_straight(ir, nest, accesses, Returns(true)) || return false
    columns, rows = (RegionIR.region(ir, loop, :body) for loop in nest.loops)
    tile, (row, _) = accessed(ir, first(accesses))
    row == only(RegionIR.arguments(ir, rows)) || return false
    # The vectors of all columns are rows of the first one.
    k = copy(kc)
    k.values[only(RegionIR.arguments(ir, columns))] = read_operand!(kc, block, literal(1))
    for o in RegionIR.ops(ir, columns)
        o == RegionIR.terminator(ir, columns) || o in nest.loops || emit_op!(k, block, o)
    end
    body, inner = build_body!(k, rows)
    emit_yield!(inner, body, rows, RegionIR.results(ir, last(nest.loops)))
    bound(n) = read_operand!(kc, block, literal(n))
    push!(
        block, scf.for_(
            bound(1), bound(length(RegionIR.type(ir, tile)) + 1), bound(last(nest.bounds)[3]), IR.Value[];
            region = region(body), results = IR.Type[], location = loc(kc.ctx),
        )
    )
    return true
end
