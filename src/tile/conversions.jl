# What the compiler does with tiles that are converted: into block floating point
# (see `bfp16.jl`), where `nt.bfp16` is a new tile and `convert_bfp16!`, which writes
# it, and from `BFloat16` to `Float32`.

# Whether the product `op` (`nputile.mac`) is one of tiles in blocks.
function is_bfp16_product(ir::RegionIR.IR, op::RegionIR.Op)
    coded = RegionIR.attributes(ir, op).coded
    return coded isa DataType && coded <: BFP16Factors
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
    RegionIR.walk(op -> called(ir, op) === convert_bfp16! && push!(conversions, op), ir)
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

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(convert_bfp16!), ops)
    blocks, tile = ops
    emit_helper!(kc, block, converted_bfp16!, (value_type(kc, o) => lookup!(kc, block, o) for o in (blocks, tile))...)
    return nothing
end

# --- tiles of `BFloat16` that are widened -------------------------------------------------
#
# `x = Float32.(t)` of a tile `t` of `BFloat16` is a loop that loads lanes of `t`, widens them
# and stores them into a tile `x`, which takes twice the memory of `t`. What loads lanes of `x`
# later does not know that they were `BFloat16`: a product takes eight multiply-accumulates
# where three are enough, or one if the other factor was `BFloat16` too. So it loads them from
# `t` and widens them itself, unless `t` is changed before, and a core has a tile `x` only if
# something else reads it. In that case it keeps both tiles until their last use.

"""
    widen_at_use!(ir) -> ir

Move conversions of whole tiles from `BFloat16` to `Float32` to the loads of the result.
"""
function widen_at_use!(ir::RegionIR.IR)
    stores = RegionIR.Op[]
    RegionIR.walk(op -> widened_from(ir, op) === nothing || push!(stores, op), ir)
    isempty(stores) && return ir
    classes, layout = TileClasses(ir), CodeLayout(ir)
    changes = Dict{RegionIR.Value, Vector{RegionIR.Op}}()
    RegionIR.walk(ir) do op
        t = changed_tile(ir, op)
        t isa RegionIR.Value && push!(get!(Vector{RegionIR.Op}, changes, class_of!(classes, t)), op)
    end
    changes_of(tile) = get(changes, class_of!(classes, tile), RegionIR.Op[])
    for store in stores
        narrow, wide = widened_from(ir, store), viewed_tile(ir, accessed(ir, store)[1])
        # `nothing` for an argument of the kernel, which is an error later if it is a tile.
        source, maker = defined_by(ir, narrow), defined_by(ir, wide)
        (source === nothing || maker === nothing) && continue
        RegionIR.kind(ir, maker) == k"nputile.tile" && changes_of(wide) == [store] || continue
        # The whole broadcast: the outermost loop around the store that does not make the tile.
        loop, outer = store, layout.parent[store]
        while outer !== nothing && constant_loop(ir, outer) !== nothing && !inside(layout, maker, outer)
            loop, outer = outer, layout.parent[outer]
        end
        inside(layout, source, loop) && continue
        for v in first(stored_values(ir, wide)), use in collect(RegionIR.uses(ir, v))
            load = use.op
            # Of all of the tile, not of a part, and as many lanes as the unit widens at a time.
            called(ir, load) === vload && length(RegionIR.type(ir, v)) == length(RegionIR.type(ir, wide)) || continue
            RegionIR.type(ir, RegionIR.result(ir, load)) in (Vec{16, Float32}, Vec{32, Float32}) || continue
            user = top_in(layout, load, layout.region[loop])
            user !== nothing && layout.position[user] > layout.last[loop] || continue
            any(op -> layout.position[loop] < layout.position[op] <= layout.last[user], changes_of(narrow)) && continue
            widen_load!(ir, load, narrow)
        end
        drop_unread!(ir, store)
    end
    return ir
end

# The tile of `BFloat16` whose lanes `store` keeps, widened to `Float32`, each at its place in
# a tile of the same size, or `nothing`.
function widened_from(ir::RegionIR.IR, store::RegionIR.Op)
    called(ir, store) === vstore! || return nothing
    value, tile, index... = RegionIR.operands(ir, store, :args)
    cast = defined_by(ir, value)
    cast !== nothing && called(ir, cast) === vcast || return nothing
    lanes = last(RegionIR.operands(ir, cast, :args))
    RegionIR.type(ir, value) <: Vec{<:Any, Float32} && RegionIR.type(ir, lanes) <: Vec{<:Any, BFloat16} || return nothing
    load = defined_by(ir, lanes)
    load !== nothing && called(ir, load) === vload || return nothing
    _, narrow, place... = RegionIR.operands(ir, load, :args)
    size(RegionIR.type(ir, narrow)) == size(RegionIR.type(ir, tile)) && length(index) == length(place) || return nothing
    return all(splat(same_operand), zip(index, place)) ? narrow : nothing
end

# Load the lanes of `load` from the tile `narrow` of `BFloat16`, in the shape `load` reads, and widen them.
function widen_load!(ir::RegionIR.IR, load::RegionIR.Op, narrow::RegionIR.Value)
    _, tile, index... = RegionIR.operands(ir, load, :args)
    V, T = RegionIR.type(ir, RegionIR.result(ir, load)), Tile{BFloat16, Tuple{size(RegionIR.type(ir, tile))...}}
    b = RegionIR.Builder(ir, RegionIR.before(load); loc = RegionIR.location(ir, load))
    RegionIR.type(ir, narrow) === T || (narrow = call!(b, tile_view, T, literal(T), narrow, literal(0)))
    lanes = load!(b, Vec{length(V), BFloat16}, narrow, index...)
    RegionIR.replace!(ir, load => (call!(b, vcast, V, literal(V), lanes),))
    return nothing
end
