# Loads that are moved out of loops.
#
# A load in a loop whose counter its index does not use is of the same tile in
# every iteration, and a launch sends that tile once for each. `move_loads!`
# moves such a load before its loop where that is right and a core needs no
# more memory for it. It moves one load at a time, reads the kernel again
# (`read_kernel`) and plans a core for it (`planned_bytes`), so that the
# streams, the buffers and the transfers of a launch follow from where the
# loads are, and puts back a load whose move makes the core larger.
#
# What makes a move right is the summary of `nputile.load` (`load_summary`). A
# load reads its array as it is when the launch starts, unless the kernel
# stores into that array, so a load of an array that is only loaded from has
# no place among the other operations. Its tile is a new one each time, which
# stands for those of all iterations only if nothing changes it (`tile_changer`).
#
# Two arguments of a kernel may be one array, which only a launch knows. A
# kernel is analyzed as if they were not, and says which arrays a moved load
# takes to be different (`TileKernel.apart`). For a call that gives it the
# same buffer for two of those, the kernel is analyzed again with the loads
# left in their places (`analyzed`).

const BOUND_LOAD = (; removable = false, speculatable = false, repeatable = false, memory = :write)

# The layer of a tile kernel's code, or `nothing` for other code.
function tile_layer(ir::RegionIR.IR)
    layer = ir.ext isa RegionIR.JuliaInfo ? ir.ext.rules : ir.ext
    return layer isa TileKernelLayer ? layer : nothing
end

"""
    load_bound(ir, op) -> Union{String, Nothing}

Why the load `op` keeps its place among the stores of its kernel, or `nothing`
if it reads what its array holds when the launch starts, wherever it is.
"""
function load_bound(ir::RegionIR.IR, op::RegionIR.Op)
    layer = tile_layer(ir)
    layer === nothing && return "its code is not that of a tile kernel"
    layer.distinct || return "two arrays of the call may share a buffer, one that the kernel stores into"
    array = root_argument(ir, RegionIR.operand(ir, op, :array))
    array === nothing && return "its array is not an argument of the kernel"
    stored = false
    RegionIR.walk(ir) do other
        stored |= RegionIR.kind(ir, other) == k"nputile.store" && root_argument(ir, RegionIR.operand(ir, other, :array)) == array
    end
    return stored ? "the kernel stores into its array" : nothing
end

"""
    tile_changer(ir, op, classes = TileClasses(ir)) -> Union{RegionIR.Op, Nothing}

The operation because of which every iteration of a loop needs a tile of its
own from the load `op`, or `nothing` if the tile is only read. Such an
operation changes the tile, or a view or a part of it, in place (see
`changed_tile`), or may come to share its memory: a copy of it, which is that
memory where nothing reads the tile afterwards, a tile with a part replaced,
the result of a broadcast that is kept in it, and what a loop carries. A tile
that a branch chooses among several is one of those too.
"""
function tile_changer(ir::RegionIR.IR, load::RegionIR.Op, classes::TileClasses = TileClasses(ir))
    c = class_of!(classes, RegionIR.result(ir, load))
    same(o) = o isa RegionIR.Value && is_tile_type(RegionIR.type(ir, o)) && class_of!(classes, o) == c
    found = Ref{Union{RegionIR.Op, Nothing}}(nothing)
    RegionIR.walk(ir) do op
        found[] === nothing || return
        k = RegionIR.kind(ir, op)
        hit = if k == k"nputile.copy" || k == k"nputile.insert"
            same(RegionIR.operand(ir, op, :tile))
        elseif k == k"nputile.carry"
            any(same, RegionIR.operands(ir, op))
        elseif k == k"nputile.move"
            # Kept in the memory of an operand that a loop or a branch has made one tile with it.
            same(RegionIR.result(ir, op)) && any(same, RegionIR.operands(ir, op, :into))
        elseif k == k"nputile.load" || k == k"nputile.tile"
            op != load && same(RegionIR.result(ir, op))
        elseif is_loop(ir, op)
            any(region -> any(same, RegionIR.arguments(ir, region)), RegionIR.regions(ir, op))
        else
            same(changed_tile(ir, op))
        end
        hit && (found[] = op)
    end
    return found[]
end

# The effects of a load (see `RegionIR.effects`).
function load_summary(ir::RegionIR.IR, op::RegionIR.Op)
    load_bound(ir, op) === nothing || return BOUND_LOAD
    removable = !any(o -> RegionIR.evaluated(ir, o), RegionIR.operands(ir, op))
    return (; removable, speculatable = true, repeatable = tile_changer(ir, op) === nothing, memory = :none)
end

"""
    planned_bytes(f, argtypes, ir, reader, order) -> Union{NamedTuple, Nothing}

The memory that a core of a design of this kernel alone needs for the kernel
as `reader` read it from `ir`: its streams, the tiles it keeps and its header
(see `core_bytes`). `full` is with two objects of results, and `design` with
the one object that a design has where two do not fit (see `TileDesign`).
`nothing` for a kernel that cannot be planned as it is.
"""
function planned_bytes(@nospecialize(f), @nospecialize(argtypes), ir::RegionIR.IR, reader::KernelReader, order::Vector{Any})
    kernel = TileKernel(
        UInt(0), f, argtypes, ir, reader.accesses, reader.loops, order, Int[], Int[], Int[], reader.axes, TileView[],
        Dict{RegionIR.Op, Vector{Int}}(), Dict{RegionIR.Op, String}(), Tuple{Int, Int}[],
    )
    return try
        streams = design_streams(TileKernel[kernel])
        core = core_plan(kernel, streams)
        shared = any(a -> access_slot(a) == SHARED_STREAM, kernel.accesses)
        # The plan is of this reading only.
        @lock CORE_PLANS_LOCK delete!(CORE_PLANS, core.key)
        needed(results) = core_bytes(streams, core_pool([core]), HEADER_FIXED + length(core.fields); shared, results).total
        full = needed(2)
        (; full, design = full + TILE_STACK + TILE_CORE_DATA <= CORE_MEMORY ? full : needed(1))
    catch e
        e isa KernelError || rethrow()
        nothing
    end
end

# The operations that have to move before `loop` for the load `op` to be
# there, in their order, with the load last: what its index is computed from
# in the loop, if only indices are computed from that (`indices`) and it may
# run before the loop; `nothing` if the load cannot be there.
function moves_with(ir::RegionIR.IR, layout::CodeLayout, indices::Set{RegionIR.Op}, op::RegionIR.Op, loop::RegionIR.Op)
    found = RegionIR.Op[]
    function visit(o)
        o in found && return true
        layout.parent[o] == loop || return false
        effects = RegionIR.effects(ir, o)
        (effects.speculatable && effects.repeatable && effects.memory === :none) || return false
        for x in RegionIR.operands(ir, o)
            x isa RegionIR.Value || continue
            d = RegionIR.def(ir, x)
            maker = defined_by(ir, x)
            (maker === nothing || !(maker == loop || inside(layout, maker, loop))) && continue
            (d isa RegionIR.ResultOf && maker in indices && visit(maker)) || return false
        end
        push!(found, o)
        return true
    end
    return visit(op) ? found : nothing
end

"""
    move_loads!(f, argtypes, ir, reader, order) -> (reader, order, moved, stays)

Move the loads of the tile kernel `ir` out of the loops that their tiles do
not depend on, where a core then needs no more memory than before. `reader`
and `order` are what `read_kernel` gave for `ir`, and those returned are for
`ir` as it is left.

A load is moved before the innermost loop around it, alone, and the kernel is
read and planned again. Its tile is in use for the whole loop from there: in a
buffer of its own where it shared one before, or in an object of its stream
that another load of the loop then has to leave for a buffer. If the core is
larger for it (`planned_bytes`), the load is put back. One that stays moved is
tried on the next loop. The kernel is planned once for every loop that a load
is tried on, and not at all if it has no such load.

`moved` has, for every load that was moved, the numbers of the loops it left,
the innermost first. `stays` says of the other loads whose tile does not depend
on the loop they are in why they are still in it.
"""
function move_loads!(@nospecialize(f), @nospecialize(argtypes), ir::RegionIR.IR, reader::KernelReader, order::Vector{Any})
    moved, stays = Dict{RegionIR.Op, Vector{Int}}(), Dict{RegionIR.Op, String}()
    stuck(a) = a.kind === :load && !isempty(a.loops) && !depends_on(a, LoopCounter(last(a.loops)))
    any(stuck, reader.accesses) || return reader, order, moved, stays
    # What only indices are computed from is the host's: it may move with a load.
    indices = index_only_ops(ir)
    bytes = planned_bytes(f, argtypes, ir, reader, order)
    priced = Dict{RegionIR.Op, String}()
    tried = Set{Tuple{RegionIR.Op, Int}}()
    while bytes !== nothing
        a = findfirst(a -> stuck(a) && !((a.op, last(a.loops)) in tried), reader.accesses)
        a === nothing && break
        a = reader.accesses[a]
        push!(tried, (a.op, last(a.loops)))
        loop = reader.loops[last(a.loops)].op
        layout = CodeLayout(ir)
        together = moves_with(ir, layout, indices, a.op, loop)
        together === nothing && continue
        # Where each was: before the operation that followed it.
        places = map(together) do op
            siblings = collect(RegionIR.ops(ir, layout.region[op]))
            siblings[findfirst(==(op), siblings) + 1]
        end
        RegionIR.batch!(() -> foreach(op -> RegionIR.move!(ir, op, RegionIR.before(loop)), together), ir)
        there, order_there = read_kernel(ir)
        needed = planned_bytes(f, argtypes, ir, there, order_there)
        if needed !== nothing && needed.full <= bytes.full
            reader, order, bytes = there, order_there, needed
            push!(get!(() -> Int[], moved, a.op), last(a.loops))
        else
            RegionIR.batch!(ir) do
                for (op, next) in Iterators.reverse(collect(zip(together, places)))
                    RegionIR.move!(ir, op, RegionIR.before(next))
                end
            end
            priced[a.op] = needed === nothing ? "the kernel cannot be planned with it before that loop" :
                "before that loop its tile is in use for all of the loop, and a core would need $(needed.design) bytes \
                of memory for $(bytes.design) now"
        end
    end
    layout = CodeLayout(ir)
    classes = TileClasses(ir)
    for a in reader.accesses
        stuck(a) || continue
        changer = tile_changer(ir, a.op, classes)
        stays[a.op] = if (bound = load_bound(ir, a.op)) !== nothing
            bound
        elseif changer !== nothing
            "an iteration needs a tile of its own, because of what is done with it at $(kernel_line(ir, changer))"
        elseif bytes === nothing
            "the kernel cannot be planned for a design of its own, so no move was tried"
        elseif haskey(priced, a.op)
            priced[a.op]
        elseif layout.parent[a.op] != reader.loops[last(a.loops)].op
            "it is under a condition in that loop, and would be loaded where the condition does not hold"
        else
            "its index is computed in that loop"
        end
    end
    return reader, order, moved, stays
end
