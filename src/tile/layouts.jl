# The layouts of the tiles of a core: how the elements of a tile are in its
# memory. A tile is in columns, as a matrix of Julia is, or in blocks of 8x8:
# every 8 columns are blocks of 8 rows one below the other, each block one
# column after another. The vector unit multiplies `Int8` in blocks and adds
# the product to sums of `Int32` in blocks, so the sums of such products are
# kept in blocks for as long as only products use them, and put in columns
# where anything else does (`in_blocks!`, `in_columns!`). A tile of zeros is
# the same in both.
#
# The layout is a property of the memory of a tile, not of its type: the IR is
# not changed for it. `tile_layouts` gives the plan of a core the conversions
# that the code needs, each in place before an operation, and `check_layouts`
# checks that every use of a tile sees the layout it needs with them.

# The layouts, and what a tile of zeros is in: either.
const IN_COLUMNS = :columns
const IN_BLOCKS = :blocks
const IN_EITHER = :either

# Whether the product `op` (`nputile.mac`) is of `Int8`, whose sums are in blocks.
function blocked_product(ir::RegionIR.IR, op::RegionIR.Op)
    eltype(RegionIR.type(ir, RegionIR.operand(ir, op, :a))) === Int8 || return false
    return eltype(RegionIR.type(ir, RegionIR.operand(ir, op, :c))) === Int32
end

# The layout that the operation `op` needs its tile operand `i` in, or
# `nothing` if it takes either: the operations that pass a tile on, a view of
# one, operations of regions and the terminators of regions. A tile with a
# part replaced (`nputile.insert`) takes either where the part is computed in
# it (`class` gives the classes of memory), and copies a part in columns
# otherwise.
function needed_layout(ir::RegionIR.IR, op::RegionIR.Op, i::Int, class)
    k = RegionIR.kind(ir, op)
    (k == k"nputile.copy" || k == k"nputile.move" || k == k"nputile.carry" || k == k"nputile.extract") && return nothing
    k == k"nputile.insert" &&
        return class(RegionIR.operand(ir, op, :value)) == class(RegionIR.operand(ir, op, :tile)) ? nothing : IN_COLUMNS
    (RegionIR.isterminator(k) || !isempty(RegionIR.regions(ir, op))) && return nothing
    (k == k"julia.call" || k == k"julia.invoke") && called(ir, op) === tile_view && return nothing
    k == k"nputile.mac" && return (i == 3 && blocked_product(ir, op)) ? IN_BLOCKS : IN_COLUMNS
    return IN_COLUMNS
end

# The tile operands of `op`, with their positions.
tile_operands(ir::RegionIR.IR, op::RegionIR.Op) = [
    (i, o) for (i, o) in enumerate(RegionIR.operands(ir, op)) if o isa RegionIR.Value && is_tile_type(RegionIR.type(ir, o))
]

# The layout that the tile `op` makes is in, if it makes one: a new tile in
# columns, one of zeros in either, a load in columns, the result of a product
# as its sums are, and a copy or a result kept in other memory as what it is
# of. A new tile in the memory of another (`aliases`) is what that one is in,
# until the code writes it.
function made_layout(ir::RegionIR.IR, op::RegionIR.Op, state::Dict, class, aliases)
    k = RegionIR.kind(ir, op)
    if k == k"nputile.tile"
        fill = RegionIR.operands(ir, op, :fill)
        if isempty(fill)
            return haskey(aliases, op) ? nothing : IN_COLUMNS
        end
        value = constant_operand(ir, only(fill))
        return (value !== nothing && iszero(value) && !signbit(value)) ? IN_EITHER : IN_COLUMNS
    elseif k == k"nputile.load"
        return IN_COLUMNS
    elseif k == k"nputile.mac"
        return blocked_product(ir, op) ? IN_BLOCKS : IN_COLUMNS
    elseif k == k"nputile.copy" || k == k"nputile.move" || k == k"nputile.carry"
        return get(state, class(RegionIR.operand(ir, op, :tile)), IN_COLUMNS)
    elseif k == k"nputile.insert"
        tile = RegionIR.operand(ir, op, :tile)
        return class(RegionIR.result(ir, op)) == class(tile) ? nothing : get(state, class(tile), IN_COLUMNS)
    end
    return nothing
end

# What a use that needs `want` makes of a tile in `have`: `nothing` if it is
# in that layout already, or the layout to convert it to first.
conversion(have::Symbol, want::Symbol) = (have === want || have === IN_EITHER) ? nothing : want

# What a walk over the code knows at a point: the layout of every class of
# tiles, and a tile of each class that the code there can name.
struct LayoutState
    layout::Dict{Any, Symbol}
    seen::Dict{Any, RegionIR.Value}
end
LayoutState() = LayoutState(Dict{Any, Symbol}(), Dict{Any, RegionIR.Value}())
Base.copy(s::LayoutState) = LayoutState(copy(s.layout), copy(s.seen))
layout_of(s::LayoutState, c) = get(s.layout, c, IN_COLUMNS)

# Record that the code can name the tile `v` of class `c`: a conversion is
# made of the largest matrix that it can name, all of the memory where it can,
# not of a part of it.
function see!(s::LayoutState, ir::RegionIR.IR, c, v::RegionIR.Value)
    old = get(s.seen, c, nothing)
    if old === nothing
        s.seen[c] = v
    else
        T, S = RegionIR.type(ir, v), RegionIR.type(ir, old)
        (length(T) > length(S) || (length(T) == length(S) && ndims(T) == 2 && ndims(S) != 2)) && (s.seen[c] = v)
    end
    return nothing
end

struct LayoutWalk
    ir::RegionIR.IR
    class::Any
    skipped::Any
    aliases::Any
    # The conversions: before which operation, the tile, and its new layout.
    placed::Vector{Tuple{RegionIR.Op, RegionIR.Value, Symbol}}
end

"""
    tile_layouts(ir, class, skipped, aliases) -> Dict{RegionIR.Op, Vector{Pair{RegionIR.Value, Symbol}}}

The conversions of the layout of tiles that the code of a core needs: for
every operation that one is made before, the tiles to put in a layout there.
`class` gives the class of memory of a tile (see `TileClasses`), and
`aliases` the new tiles made in the memory of another. A use that needs
another layout than its tile is in has a conversion before it. A loop starts
with its tiles in the layouts its body leaves them in, so that they are
converted once before it rather than in every iteration, and a branch whose
arm leaves a tile otherwise than the other converts it at the end of that arm.
Zeros take the layout of their first use.
"""
function tile_layouts(ir::RegionIR.IR, class, skipped, aliases)
    w = LayoutWalk(ir, class, skipped, aliases, Tuple{RegionIR.Op, RegionIR.Value, Symbol}[])
    walk_layouts!(w, RegionIR.ROOT, LayoutState())
    conversions = Dict{RegionIR.Op, Vector{Pair{RegionIR.Value, Symbol}}}()
    for (op, v, to) in w.placed
        list = get!(() -> Pair{RegionIR.Value, Symbol}[], conversions, op)
        # One conversion of a class before an operation: the last one placed.
        filter!(p -> class(first(p)) != class(v), list)
        push!(list, v => to)
    end
    return conversions
end

function walk_layouts!(w::LayoutWalk, region, s::LayoutState)
    for op in RegionIR.ops(w.ir, region)
        op in w.skipped && continue
        layout_op!(w, op, s)
    end
    return s
end

# Record the tiles of `values` as seen, in the layout `made` if it is not `nothing`.
function made!(w::LayoutWalk, s::LayoutState, values, made)
    for v in values
        is_tile_type(RegionIR.type(w.ir, v)) || continue
        c = w.class(v)
        see!(s, w.ir, c, v)
        made === nothing || (s.layout[c] = made)
    end
    return nothing
end

# The tiles that `op` uses, converted where they have to be, and the layout of
# what it makes.
function layout_op!(w::LayoutWalk, op, s::LayoutState)
    ir = w.ir
    for (i, o) in tile_operands(ir, op)
        c = w.class(o)
        see!(s, ir, c, o)
        want = needed_layout(ir, op, i, w.class)
        want === nothing && continue
        to = conversion(layout_of(s, c), want)
        to === nothing || push!(w.placed, (op, o, to))
        s.layout[c] = want
    end
    regions = collect(RegionIR.regions(ir, op))
    if isempty(regions)
        made!(w, s, RegionIR.results(ir, op), made_layout(ir, op, s.layout, w.class, w.aliases))
    elseif RegionIR.kind(ir, op) == k"core.if"
        layout_branches!(w, op, regions, s)
    else
        layout_loop!(w, op, regions, s)
    end
    return nothing
end

# A loop, or another operation whose regions may run again: its body starts
# with the tiles in the layouts it leaves them in.
function layout_loop!(w::LayoutWalk, op, regions, s::LayoutState)
    before = length(w.placed)
    function body(head)
        out = copy(head)
        foreach(region -> walk_layouts!(w, region, out), regions)
        return out
    end
    # Zeros are what the body wants for free, and a tile in the other layout
    # is converted once, before the loop.
    head = copy(s)
    for _ in 1:3
        out = body(head)
        resize!(w.placed, before)
        changed = false
        for (c, have) in head.layout
            left = layout_of(out, c)
            (left === have || left === IN_EITHER) && continue
            head.layout[c] = left
            changed = true
        end
        changed || break
    end
    for (c, have) in head.layout
        to = conversion(layout_of(s, c), have)
        to === nothing || push!(w.placed, (op, s.seen[c], to))
    end
    # Where the body still leaves a tile otherwise, it converts it at its end.
    out = body(head)
    terminator = RegionIR.terminator(w.ir, last(regions))
    for (c, have) in head.layout
        to = conversion(layout_of(out, c), have)
        to === nothing || push!(w.placed, (terminator, out.seen[c], to))
    end
    # After the loop, a tile is as an iteration starts with it, and one that
    # the loop makes as its last iteration leaves it.
    for (c, have) in out.layout
        s.layout[c] = get(head.layout, c, have)
    end
    made!(w, s, RegionIR.results(w.ir, op), nothing)
    return nothing
end

# A branch: both arms from the same layouts, and where they leave a tile
# otherwise, the arm that leaves it in blocks puts it in columns at its end.
function layout_branches!(w::LayoutWalk, op, regions, s::LayoutState)
    outs = [walk_layouts!(w, region, copy(s)) for region in regions]
    for c in union((keys(out.layout) for out in outs)...)
        have = [layout_of(out, c) for out in outs]
        # Columns where the arms differ: what most uses need.
        want = IN_COLUMNS in have ? IN_COLUMNS : IN_BLOCKS in have ? IN_BLOCKS : IN_EITHER
        for (region, out, h) in zip(regions, outs, have)
            to = conversion(h, want)
            to === nothing || push!(w.placed, (RegionIR.terminator(w.ir, region), out.seen[c], to))
        end
        s.layout[c] = want
    end
    made!(w, s, RegionIR.results(w.ir, op), nothing)
    return nothing
end

"""
    check_layouts(ir, class, skipped, aliases, conversions)

Check that every use of a tile in the code of a core sees it in the layout it
needs, with the `conversions` of `tile_layouts` made where they are, and
throw an error that names the operation otherwise. A loop's body has to leave
its tiles as it starts with them, and the arms of a branch as each other. It
is a check of `tile_layouts`, made apart from it, so that a missing
conversion is an error rather than wrong numbers.
"""
function check_layouts(ir::RegionIR.IR, class, skipped, aliases, conversions)
    function fail(op, what)
        throw(KernelError("the layouts of the tiles of a core are wrong at $(kernel_line(ir, op)) (`$(RegionIR.kind(ir, op))`): $what"))
    end
    function walk!(region, state)
        for op in RegionIR.ops(ir, region)
            op in skipped && continue
            for (v, to) in get(conversions, op, ())
                state[class(v)] = to
            end
            if RegionIR.kind(ir, op) == k"nputile.mac" && blocked_product(ir, op)
                parts_of(ir, class, RegionIR.operand(ir, op, :c)) do view
                    whole_blocks(ir, view) || fail(
                        op, "a product of `Int8` adds to sums in blocks of 8x8, and to a part of them that is whole \
                        blocks: columns from a multiple of 8 on, a multiple of 8 of them"
                    )
                end
            end
            for (i, o) in tile_operands(ir, op)
                want = needed_layout(ir, op, i, class)
                want === nothing && continue
                have = get(state, class(o), IN_COLUMNS)
                (have === want || have === IN_EITHER) || fail(op, "operand $i is in $have, and is used in $want")
                state[class(o)] = want
            end
            regions = collect(RegionIR.regions(ir, op))
            if isempty(regions)
                made = made_layout(ir, op, state, class, aliases)
                made === nothing && continue
                for v in RegionIR.results(ir, op)
                    is_tile_type(RegionIR.type(ir, v)) && (state[class(v)] = made)
                end
            elseif RegionIR.kind(ir, op) == k"core.if"
                outs = [walk!(region, copy(state)) for region in regions]
                for c in union(keys.(outs)...)
                    have = unique!(filter(!=(IN_EITHER), [get(out, c, IN_COLUMNS) for out in outs]))
                    length(have) <= 1 || fail(op, "its arms leave a tile in different layouts")
                    state[c] = isempty(have) ? IN_EITHER : only(have)
                end
            else
                # Two iterations: the second starts as the first leaves it.
                head = copy(state)
                for turn in 1:2
                    out = copy(head)
                    foreach(region -> walk!(region, out), regions)
                    for (c, have) in head
                        left = get(out, c, IN_COLUMNS)
                        (left === have || have === IN_EITHER) ||
                            fail(op, "an iteration starts with a tile in $have and leaves it in $left")
                        head[c] = left
                    end
                    turn == 2 && merge!(state, out, head)
                end
            end
        end
        return state
    end
    walk!(RegionIR.ROOT, Dict{Any, Symbol}())
    return nothing
end

# Call `f` with every view (a call of `tile_view` or an `nputile.extract`)
# that the tile `v` is a part of a tile through, as copies that are the memory
# of their operand pass it on.
function parts_of(f, ir::RegionIR.IR, class, v)
    while v isa RegionIR.Value && RegionIR.def(ir, v) isa RegionIR.ResultOf
        op = RegionIR.def(ir, v).op
        if called(ir, op) === tile_view
            f(op)
            v = collect(Any, RegionIR.operands(ir, op, :args))[2]
        elseif RegionIR.kind(ir, op) == k"nputile.extract"
            f(op)
            v = RegionIR.operand(ir, op, :tile)
        elseif RegionIR.kind(ir, op) == k"nputile.copy" && class(RegionIR.operand(ir, op, :tile)) == class(v)
            v = RegionIR.operand(ir, op, :tile)
        else
            break
        end
    end
    return nothing
end

# Whether the view `op` (a call of `tile_view`, or an `nputile.extract`) of a
# matrix is whole blocks of 8x8 of it, as a part of a tile in blocks has to
# be: columns of the same rows, from a multiple of 8 on, a multiple of 8 of
# them. A part at an index is from a multiple of its columns on.
function whole_blocks(ir::RegionIR.IR, op::RegionIR.Op)
    if RegionIR.kind(ir, op) == k"nputile.extract"
        T, S = RegionIR.type(ir, RegionIR.result(ir, op)), RegionIR.type(ir, RegionIR.operand(ir, op, :tile))
        return ndims(T) == 2 && ndims(S) == 2 && size(T)[1] == size(S)[1] && size(T)[2] % 8 == 0
    end
    args = collect(Any, RegionIR.operands(ir, op, :args))
    T, S = RegionIR.type(ir, RegionIR.result(ir, op)), RegionIR.type(ir, args[2])
    (ndims(T) == 2 && ndims(S) == 2 && size(T)[1] == size(S)[1] && size(T)[2] % 8 == 0) || return false
    offset = constant_operand(ir, args[3])
    offset === nothing && return false
    return offset % (8 * size(S)[1]) == 0
end

# Put the tiles that the plan converts before `op` in their layouts.
function emit_tile_conversions!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    em = emitted_plan(kc)
    em === nothing && return nothing
    plan = em.plan
    for (tile, to) in get(plan.conversions, op, ())
        work = Pair[plan.scratch[n] => em.scratch[n] for n in plan.work[(op, tile)]]
        emit_helper!(kc, block, to === IN_BLOCKS ? in_blocks! : in_columns!, RegionIR.type(kc.ir, tile) => lookup!(kc, block, tile), work...)
    end
    return nothing
end
