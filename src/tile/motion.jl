# Loads that are moved out of loops.
#
# A load in a loop whose counter its index does not use is of the same tile in
# every iteration, and a launch sends that tile once for each. `move_loads!`
# moves such a load before its loop (`RegionIR.licm!`), where that is right and
# costs a core no memory. It runs between two readings of the kernel
# (`read_kernel`): the first says which stream every load is on, and the
# second reads the loads where they are afterwards, so that the streams, the
# buffers and the transfers of a launch follow from the new places.
#
# What makes it right is the summary of `nputile.load` (`load_summary`). A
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
    move_loads!(ir, accesses, loops) -> (moved, stays)

Move the loads of the tile kernel `ir` out of the loops that their tiles do
not depend on, where that costs a core no memory: no other load in the loop is
on the stream of the load, so that its tile can stay where it arrives for all
of the loop. `accesses` and `loops` are those read from `ir` before.

`moved` has, for every load that was moved, the numbers of the loops it left,
the innermost first. `stays` says of the other loads whose tile does not depend
on the loop they are in why they are still in it.
"""
function move_loads!(ir::RegionIR.IR, accesses::Vector{TileAccess}, loops::Vector{KernelLoop})
    moved, stays = Dict{RegionIR.Op, Vector{Int}}(), Dict{RegionIR.Op, String}()
    any(a -> a.kind === :load && !isempty(a.loops) && !depends_on(a, LoopCounter(last(a.loops))), accesses) || return moved, stays
    access_of = Dict{RegionIR.Op, TileAccess}(a.op => a for a in accesses)
    number = Dict{RegionIR.Op, Int}(loop.op => loop.number for loop in loops)
    # What only indices are computed from is the host's: it may move with a load.
    indices = index_only_ops(ir)
    priced = Dict{RegionIR.Op, String}()
    function free(op, loop)
        RegionIR.kind(ir, op) == k"nputile.load" || return op in indices
        a = get(access_of, op, nothing)
        l = get(number, loop, nothing)
        (a === nothing || l === nothing) && return false
        slot = access_slot(a)
        other = findfirst(b -> b.kind === :load && b.op != op && l in b.loops && access_slot(b) == slot, accesses)
        other === nothing && return true
        priced[op] = "the load at $(accesses[other].line) is on its stream in that loop, so it could be moved at the price of \
            a buffer of $(tile_bytes(a)) bytes"
        return false
    end
    RegionIR.licm!(ir; filter = free)
    layout = CodeLayout(ir)
    classes = TileClasses(ir)
    for a in accesses
        (a.kind === :load && !isempty(a.loops)) || continue
        around = Int[l for l in a.loops if inside(layout, a.op, loops[l].op)]
        length(around) < length(a.loops) && (moved[a.op] = reverse(setdiff(a.loops, around)))
        (isempty(around) || depends_on(a, LoopCounter(last(around)))) && continue
        changer = tile_changer(ir, a.op, classes)
        stays[a.op] = if (bound = load_bound(ir, a.op)) !== nothing
            bound
        elseif changer !== nothing
            "an iteration needs a tile of its own, because of what is done with it at $(kernel_line(ir, changer))"
        elseif haskey(priced, a.op)
            priced[a.op]
        elseif layout.parent[a.op] != loops[last(around)].op
            "it is under a condition in that loop, and would be loaded where the condition does not hold"
        else
            "its index is computed in that loop"
        end
    end
    return moved, stays
end
