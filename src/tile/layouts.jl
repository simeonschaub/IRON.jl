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
#
# Where every use allows it, the tiles of such products are in strips of 8 rows
# instead, and then nothing is converted on a core at all (`strip_streams`).

# The layouts, and what a tile of zeros is in: either.
const IN_COLUMNS = :columns
const IN_BLOCKS = :blocks
const IN_EITHER = :either

# Whether `coded` of a product says that its sums are rounded.
is_rounded(@nospecialize(coded)) = coded isa Type && coded <: NPUTile.RoundedSums

# Whether the sums of the product `op` (`nputile.mac`) are in blocks: those of
# `Int8`, and those of tiles in block floating point.
function blocked_product(ir::RegionIR.IR, op::RegionIR.Op)
    is_bfp16_product(ir, op) && return true
    eltype(RegionIR.type(ir, RegionIR.operand(ir, op, :a))) === Int8 || return false
    return eltype(RegionIR.type(ir, RegionIR.operand(ir, op, :c))) === Int32 || is_rounded(RegionIR.attributes(ir, op).coded)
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
tile_operands(ir::RegionIR.IR, op::RegionIR.Op) = Tuple{Int, RegionIR.Value}[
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
    # The regions around all of the code that has a class of tiles, from the outside in (see `tile_scopes`).
    scopes::Dict{Any, Vector{RegionIR.Region}}
    # The conversions: before which operation, the tile, and its new layout.
    placed::Vector{Tuple{RegionIR.Op, RegionIR.Value, Symbol}}
end

# For every class of tiles, the regions that all code which has a tile of it is in.
function tile_scopes(ir::RegionIR.IR, class)
    scopes = Dict{Any, Vector{RegionIR.Region}}()
    function walk!(region, path)
        for op in RegionIR.ops(ir, region)
            for v in Any[last.(tile_operands(ir, op)); collect(Any, RegionIR.results(ir, op))]
                is_tile_type(RegionIR.type(ir, v)) || continue
                old = get(scopes, class(v), path)
                same = something(findfirst(i -> i > length(path) || old[i] != path[i], eachindex(old)), length(old) + 1) - 1
                scopes[class(v)] = old[1:same]
            end
            foreach(inner -> walk!(inner, [path; inner]), RegionIR.regions(ir, op))
        end
        return
    end
    walk!(RegionIR.ROOT, RegionIR.Region[])
    return scopes
end
# Whether the tiles of class `c` are gone after an operation with these regions, which made them for itself.
is_gone(scopes, c, regions) = any(in(regions), get(scopes, c, ()))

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
    w = LayoutWalk(ir, class, skipped, aliases, tile_scopes(ir, class), Tuple{RegionIR.Op, RegionIR.Value, Symbol}[])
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
        is_gone(w.scopes, c, regions) && continue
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
        is_gone(w.scopes, c, regions) && continue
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
    scopes = tile_scopes(ir, class)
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
                        op, "a product of `Int8` or in block floating point adds to sums in blocks of 8x8, and to a part of them \
                        that is whole blocks: columns from a multiple of 8 on, a multiple of 8 of them"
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
                    is_gone(scopes, c, regions) && continue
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
                    turn == 2 && merge!(state, filter(p -> !is_gone(scopes, first(p), regions), out), head)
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

# --- tiles in strips ----------------------------------------------------------------------

# Whether the `Int` value `v` of a core is one more than a multiple of 8, as
# the first row of a strip is.
starts_strip(ir::RegionIR.IR, v) = strip_residue(ir, v) == 1

# What the `Int` value `v` is modulo 8, or `nothing` if that is not known: a
# constant, sums and products, and the counter of a loop over whole strips.
function strip_residue(ir::RegionIR.IR, v)
    c = constant_operand(ir, v)
    c isa Integer && return mod(c, 8)
    v isa RegionIR.Value || return nothing
    d = RegionIR.def(ir, v)
    if !(d isa RegionIR.ResultOf)
        loop = defined_by(ir, v)
        (loop !== nothing && RegionIR.kind(ir, loop) == k"scf.for" && v == RegionIR.arguments(ir, RegionIR.region(ir, loop, :body))[1]) || return nothing
        step = constant_operand(ir, RegionIR.operand(ir, loop, :step))
        return step isa Integer && step % 8 == 0 ? strip_residue(ir, RegionIR.operand(ir, loop, :lower)) : nothing
    end
    k = RegionIR.kind(ir, d.op)
    (k == k"julia.value" || k == k"julia.pi") && return strip_residue(ir, RegionIR.operand(ir, d.op, :value))
    f = called(ir, d.op)
    (f === Core.Intrinsics.add_int || f === Core.Intrinsics.sub_int || f === Core.Intrinsics.mul_int) || return nothing
    a, b = (strip_residue(ir, o) for o in RegionIR.operands(ir, d.op, :args))
    f === Core.Intrinsics.mul_int && (a == 0 || b == 0) && return 0
    (a === nothing || b === nothing) && return nothing
    return mod(f === Core.Intrinsics.add_int ? a + b : f === Core.Intrinsics.sub_int ? a - b : a * b, 8)
end

# Whether the call `op` loads or stores rows of a column of the matrix `T` as
# a vector, of which a tile in strips has 8 in each strip: 16 of elements of
# 32 bits, so that each half is a vector of its own, or with `narrow` 16, 32
# or 64 of fewer bits that fill no more than a register, whose pieces take
# shuffles.
function strip_access(ir::RegionIR.IR, op::RegionIR.Op, @nospecialize(T); narrow::Bool = false)
    f = called(ir, op)
    args = collect(Any, RegionIR.operands(ir, op, :args))
    f === vload || f === vstore! || return false
    V = f === vload ? RegionIR.type(ir, RegionIR.result(ir, op)) : RegionIR.type(ir, args[1])
    (V isa Type && V <: Vec && isconcretetype(V) && eltype(V) === eltype(T)) || return false
    L, bytes = lanes(V), sizeof(eltype(T))
    fits = bytes == 4 ? L == 16 : narrow && L in (16, 32, 64) && L * bytes <= 64
    return fits && length(args) == 4 && starts_strip(ir, args[3])
end

# Whether a core can round (`round_elements!`) with the operands `strips` in strips: both, or
# the sums alone, to a tile that it makes for it.
function rounds_strips(ir::RegionIR.IR, op::RegionIR.Op, strips)
    out, x, _ = RegionIR.operands(ir, op, :args)
    return x in strips && (out in strips || defined_by(ir, out) !== nothing)
end

# The functions of vectors whose lane `i` comes from the lanes `i` of what they are given. A function
# that is missing here only makes the loops it is in slower.
const LANE_FUNCTIONS = (
    vbroadcast, vcast, vsrs, vselect, vfma, vadd, vsub, vmul, vmax, vmin, vand, vor, vxor, vshl, vshr, vlt, veq, vle, vne, vneg,
)

# Whether lane `i` of the result of `op` comes from the lanes `i` of its operands. The bits of a vector read as
# another type do if the lanes are as many.
function by_lanes(ir::RegionIR.IR, op::RegionIR.Op)
    called(ir, op) === vreinterpret || return called(ir, op) in LANE_FUNCTIONS
    x = last(RegionIR.operands(ir, op, :args))
    return x isa RegionIR.Value && lanes(RegionIR.type(ir, x)) == lanes(RegionIR.type(ir, RegionIR.result(ir, op)))
end

"""
    straight_accesses(ir, ops, whole) -> Set{RegionIR.Op}

The loads and stores of those broadcasts among `ops` that may take the elements of their
tiles in any order, as long as it is the same for all: loops over whole tiles of one shape,
where every lane that is stored is computed from the same lane of what is loaded. Where all tiles
are in strips, for which `whole` tells, they are read and written straight through, in place of 8
rows of each strip at a time that shuffles put together: `max.(x, Int8(0))` of 32 x 64 takes
one load and one store for 32 elements so.
"""
function straight_accesses(ir::RegionIR.IR, ops::Vector{RegionIR.Op}, whole)
    found = Set{RegionIR.Op}()
    for op in ops
        nest = RegionIR.kind(ir, op) == k"scf.for" ? lane_loop(ir, op) : nothing
        nest === nothing && continue
        accesses = [nest.loads; nest.stores]
        is_straight(ir, nest) && all(o -> whole(first(accessed(ir, o))), accesses) && union!(found, accesses)
    end
    return found
end

# Whether `nest` is a loop over whole matrices of one shape that computes every lane from the same lane of each.
function is_straight(ir::RegionIR.IR, nest::LaneLoop)
    accesses = [nest.loads; nest.stores]
    # Not elements, nor what a `Cursor` is at, which has no rows and columns.
    all(op -> called(ir, op) !== Base.getindex && length(last(accessed(ir, op))) == 2, accesses) || return false
    tiles = [RegionIR.type(ir, first(accessed(ir, op))) for op in accesses]
    (allequal(size, tiles) && length(size(first(tiles))) == 2) || return false
    M, N = size(first(tiles))
    counters = RegionIR.Value[only(RegionIR.arguments(ir, only(RegionIR.regions(ir, loop)))) for loop in nest.loops]
    vector(op) = RegionIR.type(ir, called(ir, op) === vload ? RegionIR.result(ir, op) : first(RegionIR.operands(ir, op, :args)))
    L = lanes(vector(first(accesses)))
    M % L == 0 && all(op -> lanes(vector(op)) == L, accesses) || return false
    # Whether `index` is a counter of a loop from 1 to `n` by `step`, or 1 where that is one iteration.
    function counts(index, n, step)
        constant_operand(ir, index) == 1 && return n == step
        i = findfirst(==(index), counters)
        i === nothing && return false
        lower, upper, by, inclusive = nest.bounds[i]
        return lower == 1 && by == step && upper + inclusive - 1 in (n - step + 1):n
    end
    row, column = last(accessed(ir, first(accesses)))
    (counts(row, M, L) && counts(column, N, 1) && all(in((row, column)), counters)) || return false
    all(op -> all(splat(same_operand), zip(last(accessed(ir, op)), (row, column))), accesses) || return false
    # Nothing else is computed from the counters, and all of it lane by lane, from vectors of the same iteration.
    inside = Set(op for loop in nest.loops for op in RegionIR.ops(ir, only(RegionIR.regions(ir, loop))))
    of_iteration(x) = x isa RegionIR.Value ? !(RegionIR.type(ir, x) <: Vec) || defined_by(ir, x) in inside : !(x isa Vec)
    all(op -> called(ir, op) === vload || of_iteration(first(RegionIR.operands(ir, op, :args))), accesses) || return false
    return all(nest.loops) do loop
        body = only(RegionIR.regions(ir, loop))
        all(RegionIR.ops(ir, body)) do op
            (op == RegionIR.terminator(ir, body) || op in nest.loops || op in accesses) && return true
            return by_lanes(ir, op) && all(x -> !(x in counters) && of_iteration(x), RegionIR.operands(ir, op, :args))
        end
    end
end

"""
    strip_uses(ir, class, skipped, streams, access_of, loads) -> (; uses, straight) or nothing

The operations of the code of a core that use tiles in strips of 8 rows, for
`streams` with objects in strips; `nothing` if the code does not take them so.
The tiles in strips are the factors and the sums of every product of `Int8`,
and what shares memory with them or is copied from or to them. Each is in
strips from where it is made until its last use, so every use has to be one
that takes strips: such a product, a load or a store on a stream in strips, a
vector of 16 rows of a column of `Int32` or `Float32` from the start of a strip
on, zeros, or a copy. A tile of anything else on a stream in strips is one of
32-bit elements that a core copies out of its object.

It is one choice for all of a kernel, and nothing is converted: a tile that is
also used in another way leaves the kernel as it is without strips.

`straight` has the accesses of broadcasts that take the elements as they are in memory (see
`straight_accesses`).
"""
function strip_uses(ir::RegionIR.IR, class, skipped, streams::CoreStreams, access_of, loads)
    ops = RegionIR.Op[]
    function refused(op)
        @debug "a use that a tile in strips does not allow" line = kernel_line(ir, op) operation = RegionIR.kind(ir, op) called = called(ir, op)
        return nothing
    end
    RegionIR.walk(op -> op in skipped || push!(ops, op), ir)
    found = Set{Any}(class(o) for op in ops if RegionIR.kind(ir, op) == k"nputile.mac" && blocked_product(ir, op) for o in RegionIR.operands(ir, op))
    # What the elements of a tile are copied to is in the same order.
    # So is what it is rounded to, but for results that leave the core in columns.
    rounding(op) = called(ir, op) === round_elements!
    narrow = has_rounded_product(ir)
    copying(k) = k == k"nputile.copy" || k == k"nputile.move" || k == k"nputile.carry"
    copied = [Any[class(v) for v in (RegionIR.results(ir, op)..., (o for (_, o) in tile_operands(ir, op))...)] for op in ops if copying(RegionIR.kind(ir, op)) || (rounding(op) && streams.strips[OUT_STREAM] != NO_STRIPS)]
    while true
        before = length(found)
        foreach(classes -> any(in(found), classes) && union!(found, classes), copied)
        length(found) == before && break
    end
    shapes = Dict{Any, Type}()
    # Every name of a tile in strips is of the whole of it, as one matrix.
    function whole(v)
        T = RegionIR.type(ir, v)
        return ndims(T) == 2 && all(n -> n % 8 == 0, size(T)) && get!(shapes, class(v), T) === T
    end
    uses = Set{RegionIR.Op}()
    straight = straight_accesses(ir, ops, v -> class(v) in found && whole(v))
    for op in ops
        k = RegionIR.kind(ir, op)
        tiles = RegionIR.Value[o for (_, o) in tile_operands(ir, op)]
        append!(tiles, (v for v in RegionIR.results(ir, op) if is_tile_type(RegionIR.type(ir, v))))
        for region in RegionIR.regions(ir, op)
            append!(tiles, (v for v in RegionIR.arguments(ir, region) if is_tile_type(RegionIR.type(ir, v))))
        end
        strips = filter(v -> class(v) in found, tiles)
        if k == k"nputile.load" || k == k"nputile.store"
            slot = access_slot(access_of[op])
            object = streams.strips[slot]
            if isempty(strips)
                object == NO_STRIPS && continue
                # Copied out of the object, a word at a time.
                (k == k"nputile.load" && loads[op].hold > 0 && loads[op].chunks == 1 && sizeof(access_of[op].eltype) == 4) || return refused(op)
                continue
            end
            T = RegionIR.type(ir, only(strips))
            (size(T) == object && eltype(T) === streams.eltypes[slot] && length(T) == streams.chunks[slot]) || return refused(op)
        end
        isempty(strips) && continue
        all(whole, strips) || return refused(op)
        push!(uses, op)
        f = called(ir, op)
        takes = k in (k"nputile.load", k"nputile.store", k"nputile.tile", k"julia.pi", k"julia.value") || copying(k) ||
            RegionIR.isterminator(k) || !isempty(RegionIR.regions(ir, op)) || (k == k"nputile.mac" && blocked_product(ir, op)) ||
            f === clear_rows! || op in straight || (rounding(op) && rounds_strips(ir, op, strips)) || (f === tile_view && constant_operand(ir, collect(Any, RegionIR.operands(ir, op, :args))[3]) == 0) ||
            (f !== nothing && length(strips) == 1 && strip_access(ir, op, RegionIR.type(ir, only(strips)); narrow))
        takes || return refused(op)
    end
    return (; uses, straight)
end

"""
    strip_streams(kernels, streams) -> CoreStreams or nothing

`streams` with the objects in strips that the products of `Int8` of `kernels`
would take so: on a stream of operands the matrices of `Int8`, all of one size,
and on that of results the matrices that are stored, each a whole object.
`nothing` if there are none, or if a DMA cannot put them in that order. Whether
the code of the kernels takes them is up to `strip_uses`.
"""
function strip_streams(kernels::Vector{TileKernel}, streams::CoreStreams; results::Bool)
    any(kernel -> has_blocked_product(kernel.ir), kernels) || return nothing
    strips = map((OWN_STREAM, SHARED_STREAM, OUT_STREAM)) do slot
        slot == OUT_STREAM && !results && return NO_STRIPS
        shapes = unique!(
            [
                Tuple(a.shape) for kernel in kernels for a in kernel.accesses
                    if access_slot(a) == slot && (slot == OUT_STREAM || a.eltype === Int8)
            ]
        )
        length(shapes) == 1 && length(only(shapes)) == 2 && prod(only(shapes)) == streams.chunks[slot] || return NO_STRIPS
        shape = only(shapes)
        all(n -> n % 8 == 0, shape) || return NO_STRIPS
        return strips_walk(shape, streams.eltypes[slot], slot) ? shape : NO_STRIPS
    end
    return all(==(NO_STRIPS), strips) ? nothing : CoreStreams(streams.eltypes, streams.chunks, strips)
end

# Whether the DMA of the stream `slot` puts tiles of `shape` of `T` in strips,
# or back in columns: that of a core walks at most 255 columns.
strips_walk(shape::Dims{2}, ::Type{T}, slot::Int) where {T} =
    walks(access_pattern(strip_view(shape, slot), (prod(shape),)), T, slot == OUT_STREAM ? CORE_DMA : MEMTILE_DMA)

# Whether a kernel has a product of `nt.muladd_rounded`.
function has_rounded_product(ir::RegionIR.IR)
    found = false
    RegionIR.walk(op -> RegionIR.kind(ir, op) == k"nputile.mac" && is_rounded(RegionIR.attributes(ir, op).coded) && (found = true), ir)
    return found
end
function has_blocked_product(ir::RegionIR.IR)
    found = false
    RegionIR.walk(op -> RegionIR.kind(ir, op) == k"nputile.mac" && blocked_product(ir, op) && (found = true), ir)
    return found
end

# How a DMA reads an object that is a matrix of `shape`: from columns into
# strips for the operands of a core, and back for its results.
function strip_view((rows, columns)::Tuple{Int, Int}, slot::Int)
    slot == OUT_STREAM && return x -> PermutedDimsArray(reshape(x, 8, columns, rows ÷ 8), (1, 3, 2))
    return x -> PermutedDimsArray(reshape(x, 8, rows ÷ 8, columns), (1, 3, 2))
end

# Emit the vector load or store `op` of a tile in strips, or its rows of zeros;
# false if `op` is any other call, or its tile is in columns.
function emit_strip_access!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    em = emitted_plan(kc)
    em === nothing && return false
    ir, f = kc.ir, called(kc.ir, op)
    strips = op in em.plan.strips && !(op in em.plan.straight)
    (f === clear_rows! || f === round_elements! || (strips && (f === vload || f === vstore!))) || return false
    args = collect(Any, RegionIR.operands(ir, op, :args))
    function given(o)
        c = constant_operand(ir, o)
        return c === nothing ? RegionIR.type(ir, o) => lookup!(kc, block, o) : c
    end
    if f === round_elements!
        made = defined_by(ir, first(args))
        helper = strips && made !== nothing && !(made in em.plan.strips) ? round_strips! : round_lanes!
        emit_helper!(kc, block, helper, map(given, args)...)
    elseif f === clear_rows!
        emit_helper!(kc, block, strips ? clear_strip_rows! : clear_column_rows!, map(given, args)...)
    elseif f === vload
        v = RegionIR.result(ir, op)
        kc.values[v] = emit_helper!(kc, block, strip_load, RegionIR.type(ir, v), map(given, args[2:end])...)
    else
        emit_helper!(kc, block, strip_store!, map(given, args)...)
    end
    return true
end
