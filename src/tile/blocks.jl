# What the compiler does with tiles in block floating point (see `blockfloat.jl`):
# `nt.bfp16` is a new tile and `convert_blocks!`, which writes it.

# Whether the product `op` (`nputile.mac`) is one of tiles in blocks.
function is_block_product(ir::RegionIR.IR, op::RegionIR.Op)
    coded = RegionIR.attributes(ir, op).coded
    return coded isa DataType && coded <: BlockFloat
end

"""
    join_conversions!(ir) -> ir

Give a product the tile of `BFloat16` that its factor in blocks is converted from,
where nothing else uses the blocks: it then converts the factor itself, the first
one a part at a time, and a core has no tile for all of it. The product is where the
conversion is, not in a loop or under a condition after it, and nothing changes the
tile of `BFloat16` in between.
"""
function join_conversions!(ir::RegionIR.IR)
    conversions = RegionIR.Op[]
    RegionIR.walk(op -> called(ir, op) === convert_blocks! && push!(conversions, op), ir)
    isempty(conversions) && return ir
    classes, layout = TileClasses(ir), CodeLayout(ir)
    position = layout.position
    # What changes a tile, and the memory of that tile.
    changes = Pair{Int, RegionIR.Value}[]
    RegionIR.walk(ir) do op
        t = changed_tile(ir, op)
        t isa RegionIR.Value && push!(changes, position[op] => class_of!(classes, t))
    end
    for op in conversions
        blocks, tile = collect(Any, RegionIR.operands(ir, op, :args))
        uses = [use for use in RegionIR.uses(ir, blocks) if use.op != op]
        length(uses) == 1 || continue
        use = only(uses)
        mac = use.op
        (RegionIR.kind(ir, mac) == k"nputile.mac" && use.index in (1, 2) && layout.region[mac] == layout.region[op]) || continue
        c = class_of!(classes, tile)
        any(((at, changed),) -> position[op] < at < position[mac] && changed == c, changes) && continue
        maker = defined_by(ir, blocks)
        RegionIR.setoperand!(ir, use, tile)
        RegionIR.erase!(ir, op)
        RegionIR.erase!(ir, maker)
    end
    return ir
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(convert_blocks!), ops)
    blocks, tile = ops
    emit_helper!(kc, block, converted_blocks!, (value_type(kc, o) => lookup!(kc, block, o) for o in (blocks, tile))...)
    return nothing
end
