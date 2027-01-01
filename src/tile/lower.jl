# The code of a tile kernel in a core.
#
# A core of a tile design has three streams: the tiles of its own grid points
# (`OWN_STREAM`), the tiles that all cores of its column are sent
# (`SHARED_STREAM`), and the tiles it stores (`OUT_STREAM`). Each is a FIFO of
# flat objects of a fixed number of elements, a chunk. A tile is a whole number
# of chunks, or the first elements of one (`CoreStreams`).
#
# `core_plan` makes the code of a core from the analyzed kernel: the values
# that are known when a launch starts become fields of the header a core is
# sent, and every tile is given its place. A loaded tile is the object of its
# FIFO, used in place, if it is one chunk and the kernel is done with it before
# it loads the next tile of that stream; otherwise it is copied to a buffer of
# the core. A tile the kernel makes and then stores is the object of the output
# FIFO if nothing else is stored in between; otherwise it is a buffer of the
# core that the store copies. A copy of a tile (`nputile.copy`, what `muladd`
# computes its sum in) is the memory of its operand where nothing that shares
# that memory is used afterwards (`copy_blocker`). A part of a tile
# (`nputile.extract`) is where it is in the memory of the tile, and a tile with
# a part replaced (`nputile.insert`) is in that of its operand where nothing
# uses the operand afterwards, as the result of a broadcast is. The core
# compiler then emits the `nputile` operations from that plan
# (`emit_tile_op!`), among the Julia code around them.

# --- views of tiles ---------------------------------------------------------------------

# The memref type of a tile of type `T` that starts `offset` elements into a
# buffer: contiguous where it starts with it, and strided, with the strides of
# its own dimensions, from an offset that is not zero. `offset` is `nothing`
# where it is known at run time only.
function view_type(ctx::IR.Context, @nospecialize(T::Type{<:Tile}), offset::Union{Int, Nothing})
    offset === 0 && return memref_type(ctx, T)
    dims = reverse(Int[size(T)...])
    strides = reverse(cumprod(Int[1; collect(Int, size(T))[1:(end - 1)]]))
    return parse(
        IR.Type,
        "memref<$(join(dims, "x"))x$(mlir_eltype(ctx, eltype(T))), \
        strided<[$(join(strides, ", "))], offset: $(something(offset, "?"))>>";
        context = ctx,
    )
end

"""
    emit_view!(kc, block, T, source, offset) -> IR.Value

The MLIR value of the tile of type `T` that starts `offset` elements, an `Int`
or an MLIR value of type `index`, into the tile `source`. It is made from the
buffer `source` is in, with the offsets added up (see `CoreContext`).
"""
function emit_view!(kc::KernelContext, block::IR.Block, @nospecialize(T::Type{<:Tile}), source::IR.Value, offset)
    ctx = kc.ctx
    in_core(kc) || throw(KernelError("a view of a tile is compiled in the core of a design only"))
    base, before = view_base(kc, source)
    total = if before isa Int && offset isa Int
        before + offset
    elseif before === 0
        offset
    elseif offset === 0
        before
    else
        a = before isa Int ? lookup!(kc, block, before) : before
        b = offset isa Int ? lookup!(kc, block, offset) : offset
        push_result!(block, arith.addi(a, b; result = IR.type(a), location = loc(ctx)))
    end
    dims = reverse(Int[size(T)...])
    strides = reverse(cumprod(Int[1; collect(Int, size(T))[1:(end - 1)]]))
    i64s(v) = IR.Attribute(API.mlirDenseI64ArrayGet(ctx, length(v), collect(Int64, v)))
    i32s(v) = IR.Attribute(API.mlirDenseI32ArrayGet(ctx, length(v), collect(Int32, v)))
    static = total isa Int
    op = create_op(
        "memref.reinterpret_cast", loc(ctx);
        operands = static ? IR.Value[base] : IR.Value[base, total],
        results = IR.Type[view_type(ctx, T, static ? total : nothing)],
        properties = [
            # An offset that is an operand is marked by the smallest `Int64`.
            "static_offsets" => i64s([static ? total : typemin(Int64)]),
            "static_sizes" => i64s(dims), "static_strides" => i64s(strides),
            "operandSegmentSizes" => i32s([1, static ? 0 : 1, 0, 0]),
        ],
    )
    push!(block, op)
    view = IR.result(op, 1)
    kc.core.views[view] = (base, total)
    return view
end

"""
    emit_part_offset!(kc, block, op) -> Union{Int, IR.Value}

The element (0-based, in storage order) of its tile that the part of
`op`, an `nputile.extract` or an `nputile.insert`, starts at: an `Int`, or an
MLIR value of type `index` where the index is computed.
"""
function emit_part_offset!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    ir, ctx = kc.ir, kc.ctx
    S = RegionIR.type(ir, RegionIR.operand(ir, op, :tile))
    T = RegionIR.type(ir, RegionIR.kind(ir, op) == k"nputile.insert" ? RegionIR.operand(ir, op, :value) : RegionIR.result(ir, op))
    shape = part_size(T, S)
    fixed, computed = 0, nothing
    stride = 1
    op_of(f, a, b) = push_result!(block, f(a, b; result = IR.type(a), location = loc(ctx)))
    for (d, o) in enumerate(RegionIR.operands(ir, op, :index))
        step = shape[d] * stride
        i = constant_operand(ir, o)
        if i !== nothing
            fixed += (i - 1) * step
        else
            term = op_of(arith.subi, read_operand!(kc, block, o), lookup!(kc, block, 1))
            term = op_of(arith.muli, term, lookup!(kc, block, shape[d]))
            stride == 1 || (term = op_of(arith.muli, term, lookup!(kc, block, stride)))
            computed = computed === nothing ? term : op_of(arith.addi, computed, term)
        end
        stride *= size(S)[d]
    end
    computed === nothing && return fixed
    return fixed == 0 ? computed : op_of(arith.addi, computed, lookup!(kc, block, fixed))
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(constant_shift), ops)
    shift = ops[1] isa Integer ? ops[1] : nothing
    check_shift(shift, "the `shift` of a `shift_round_saturate` of tiles", 31)
    return lookup!(kc, block, Int32(shift))
end

emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(part_start), ops) = lookup!(kc, block, ops[1])

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(tile_view), ops)
    S = value_type(kc, ops[2])
    (T isa DataType && S isa DataType && S <: Tile) ||
        throw(KernelError("a view of a $S as a $T: both are tiles of constant sizes"))
    eltype(T) === eltype(S) ||
        throw(KernelError("a view of a tile of $(eltype(S)) has elements of that type, not of $(eltype(T))"))
    source = lookup!(kc, block, ops[2])
    offset = ops[3]
    if offset isa Integer
        0 <= offset && offset + length(T) <= length(S) || throw(
            KernelError("a view of $(length(T)) elements from element $offset on does not lie within a tile of $(length(S))")
        )
        return emit_view!(kc, block, T, source, Int(offset))
    end
    return emit_view!(kc, block, T, source, lookup!(kc, block, offset))
end

# --- the streams of a core --------------------------------------------------------------

# The endpoints of the worker of a core, in order.
const OWN_STREAM, SHARED_STREAM, OUT_STREAM = 1, 2, 3
const STREAM_NAMES = ("of its own grid points", "shared by the cores of a column", "of results")

"""
    CoreStreams(eltypes, chunks, strips = no strips)

The three streams of a core of a tile design, in the order `OWN_STREAM`, `SHARED_STREAM`,
`OUT_STREAM`: the element type of each, and the elements of one of its objects.
`strips` has the rows and the columns of the matrix that an object is, where a
core has it in strips of 8 rows and a DMA puts it in that order, or back in
columns: `NO_STRIPS` for a stream whose objects are as the host has them.
"""
struct CoreStreams
    eltypes::NTuple{3, Type}
    chunks::NTuple{3, Int}
    strips::NTuple{3, Tuple{Int, Int}}
end
const NO_STRIPS = (0, 0)
CoreStreams(eltypes, chunks) = CoreStreams(eltypes, chunks, (NO_STRIPS, NO_STRIPS, NO_STRIPS))
in_strips(s::CoreStreams, slot::Int) = s.strips[slot] != NO_STRIPS

stream_tile(s::CoreStreams, slot::Int) = Tile{s.eltypes[slot], Tuple{s.chunks[slot]}}

# The stream of a core that the tiles of `access` are on. The cores of a column
# have the points along the first axis of the grid, so what does not depend on
# it is the same for them.
function access_slot(a::TileAccess)
    a.kind === :store && return OUT_STREAM
    return depends_on(a, GridAxis(1)) ? OWN_STREAM : SHARED_STREAM
end

# Whether the index of `access` depends on `variable`.
depends_on(a::TileAccess, v::IndexVariable) = any(i -> coefficient(i, v) != 0, a.index)

# --- the plan of a core -------------------------------------------------------------------

struct LoadPlan
    slot::Int
    chunks::Int
    hold::Int                   # the buffer of the core it is copied to, or 0: used in place
end

struct StorePlan
    chunks::Int
    bound::Bool                 # the tile is the object of the output stream already
end

"""
    CorePlan

How the code of a tile kernel is compiled for a core with given streams.
`fields` are the values of the kernel that are known when a launch starts and
that the core is sent in the header of a stage, and `skipped` the operations
that are not compiled: the host's arithmetic for those values, and what only
the indices of loads and stores are computed from. `loads`, `tiles` and
`stores` say where every tile is, `releases` after which operations the object
of a stream that is used in place is given back, and `scratch` lists the
tiles of its own that the core needs. Tiles that are never in use at once
share memory: `buffer` says which of `buffers` (flat tiles) each of `scratch`
is in. `tiles` has the new tiles and the
copies that are tiles of their own; a copy that is the memory of its operand
is not in it. `kept` says of each copy that is a tile of its own which
operation uses its operand afterwards. `moved` has the results of broadcasts
(`nputile.move`) that are the memory of an operand, with whether the elements
are copied there, and `aliases` the new tiles that are computed in that
memory, so that nothing is copied. `readers` says of a result that is copied
which operation uses that memory after the new tile is made. `conversions`
says before which operations which tiles are put in another layout (see
`tile_layouts`), and `work` which of `scratch` the code of a product
(`nputile.mac`), or of a conversion before an operation, works in. `inserted`
says of each tile with a part replaced (`nputile.insert`) whether the part's
elements are copied there: not where they are computed in it. `strips` has the
operations on tiles that are in strips of 8 rows (see `strip_uses`), `straight` those
of them that take the elements as they are in memory (see `straight_accesses`), and `fresh`
for each product that starts its sums at zero the tile of zeros that is
not written for it (see `fresh_sums`).
"""
struct CorePlan
    key::UInt
    kernel::TileKernel
    streams::CoreStreams
    fields::Vector{RegionIR.Value}
    skipped::Set{RegionIR.Op}
    loads::Dict{RegionIR.Op, LoadPlan}
    tiles::Dict{RegionIR.Op, Int}
    stores::Dict{RegionIR.Op, StorePlan}
    releases::Dict{RegionIR.Op, Vector{Int}}
    scratch::Vector{Type}
    buffer::Vector{Int}
    buffers::Vector{Type}
    kept::Dict{RegionIR.Op, RegionIR.Op}
    moved::Dict{RegionIR.Op, Pair{RegionIR.Value, Bool}}
    aliases::Dict{RegionIR.Op, RegionIR.Value}
    readers::Dict{RegionIR.Op, RegionIR.Op}
    conversions::Dict{RegionIR.Op, Vector{Pair{RegionIR.Value, Symbol}}}
    work::Dict{Any, Vector{Int}}
    inserted::Dict{RegionIR.Op, Bool}
    strips::Set{RegionIR.Op}
    straight::Set{RegionIR.Op}
    fresh::Dict{RegionIR.Op, RegionIR.Op}
end

is_tile_type(@nospecialize(T)) = T isa DataType && T <: Tile

# Whether use `u` is an index of a load or a store: a core does not compute
# where a tile is in its array.
function is_index_use(ir::RegionIR.IR, u::RegionIR.Use)
    k = RegionIR.kind(ir, u.op)
    return (k == k"nputile.load" && u.index >= 2) || (k == k"nputile.store" && u.index >= 3)
end

# The operations of `ir` whose results only the indices of loads and stores
# are computed from.
function index_only_ops(ir::RegionIR.IR)
    dead = Set{RegionIR.Op}()
    candidates = RegionIR.Op[]
    RegionIR.walk(ir) do op
        k = RegionIR.kind(ir, op)
        pure = k == k"nputile.bid" || k == k"julia.pi" || k == k"julia.value" ||
            (is_call(ir, op) && (f = called(ir, op); f isa Core.IntrinsicFunction || f isa Core.Builtin))
        pure && length(RegionIR.results(ir, op)) == 1 && isempty(RegionIR.regions(ir, op)) && push!(candidates, op)
    end
    changed = true
    while changed
        changed = false
        for op in candidates
            op in dead && continue
            uses = RegionIR.uses(ir, RegionIR.result(ir, op))
            if !isempty(uses) && all(u -> u.op in dead || is_index_use(ir, u), uses)
                push!(dead, op)
                changed = true
            end
        end
    end
    return dead
end

# The values of `ir` that are known when a launch starts and that the code of a
# core uses, and the operations that compute them, which are the host's.
function launch_values(ir::RegionIR.IR, dead::Set{RegionIR.Op})
    reader = KernelReader(ir)
    known(v) = launch_known(reader, v) && constant_operand(ir, v) === nothing
    host = Set{RegionIR.Op}()
    # Whether `op` is arithmetic that the host does: its results are known at
    # launch, and so is everything inside it.
    function host_op(op)
        k = RegionIR.kind(ir, op)
        RegionIR.isterminator(k) && return true
        results = RegionIR.results(ir, op)
        (!isempty(results) && all(known, results)) || return false
        (is_call(ir, op) || k in (k"julia.pi", k"julia.value", k"core.if", k"nputile.size", k"nputile.overlap", k"nputile.num_blocks")) || return false
        return all(region -> all(host_op, RegionIR.ops(ir, region)), RegionIR.regions(ir, op))
    end
    needed = RegionIR.Value[]
    function scan(region)
        for op in RegionIR.ops(ir, region)
            op in dead && continue
            if !RegionIR.isterminator(RegionIR.kind(ir, op)) && host_op(op)
                push!(host, op)
                continue
            end
            for (i, o) in enumerate(RegionIR.operands(ir, op))
                (o isa RegionIR.Value && known(o) && !is_index_use(ir, RegionIR.Use(op, i))) || continue
                o in needed || push!(needed, o)
            end
            foreach(scan, RegionIR.regions(ir, op))
        end
        return nothing
    end
    scan(RegionIR.ROOT)
    return needed, host
end

# Where the operations of an IR are: `position` numbers them in the order they
# run, `last` is the position of the last operation inside each, and `parent`
# the operation whose region each is in.
struct CodeLayout
    position::Dict{RegionIR.Op, Int}
    last::Dict{RegionIR.Op, Int}
    parent::Dict{RegionIR.Op, Union{RegionIR.Op, Nothing}}
    region::Dict{RegionIR.Op, RegionIR.Region}
end

function CodeLayout(ir::RegionIR.IR)
    layout = CodeLayout(
        Dict{RegionIR.Op, Int}(), Dict{RegionIR.Op, Int}(),
        Dict{RegionIR.Op, Union{RegionIR.Op, Nothing}}(), Dict{RegionIR.Op, RegionIR.Region}(),
    )
    counter = Ref(0)
    function number(region, parent)
        for op in RegionIR.ops(ir, region)
            layout.position[op] = (counter[] += 1)
            layout.parent[op] = parent
            layout.region[op] = region
            for sub in RegionIR.regions(ir, op)
                number(sub, op)
            end
            layout.last[op] = counter[]
        end
        return nothing
    end
    number(RegionIR.ROOT, nothing)
    return layout
end

# The operation of `region` that `op` is, or is inside of.
function top_in(layout::CodeLayout, op::RegionIR.Op, region::RegionIR.Region)
    while layout.region[op] != region
        op = layout.parent[op]
        op === nothing && return nothing
    end
    return op
end

is_loop(ir::RegionIR.IR, op::RegionIR.Op) = RegionIR.kind(ir, op) in (k"scf.for", k"scf.while", k"core.loop")

function inside(layout::CodeLayout, op::RegionIR.Op, owner::RegionIR.Op)
    while true
        op = layout.parent[op]
        op === nothing && return false
        op == owner && return true
    end
    return
end

# The tiles of an IR that may be one tile: what a call returns and the tiles it is
# given, and what a loop or a branch passes on.
struct TileClasses
    parent::Dict{RegionIR.Value, RegionIR.Value}
end

function class_of!(c::TileClasses, v::RegionIR.Value)
    p = get!(c.parent, v, v)
    p == v && return v
    return c.parent[v] = class_of!(c, p)
end
merge_classes!(c::TileClasses, a::RegionIR.Value, b::RegionIR.Value) = (c.parent[class_of!(c, a)] = class_of!(c, b); nothing)

function TileClasses(ir::RegionIR.IR)
    classes = TileClasses(Dict{RegionIR.Value, RegionIR.Value}())
    tile(o) = o isa RegionIR.Value && is_tile_type(RegionIR.type(ir, o))
    function join!(values)
        tiles = RegionIR.Value[v for v in values if tile(v)]
        foreach(v -> merge_classes!(classes, first(tiles), v), tiles)
        return nothing
    end
    RegionIR.walk(ir) do op
        k = RegionIR.kind(ir, op)
        regions = collect(RegionIR.regions(ir, op))
        if k == k"julia.pi" || k == k"julia.value"
            join!(Any[RegionIR.result(ir, op), RegionIR.operand(ir, op, :value)])
        elseif is_call(ir, op)
            # A tile that a call returns may be any that it is given: a view is, and so is what
            # `ifelse` picks.
            v = RegionIR.result(ir, op)
            tile(v) && join!(Any[v; collect(Any, RegionIR.operands(ir, op, :args))])
        elseif k == k"nputile.mac"
            # A product is added to its sums where they are.
            join!(Any[RegionIR.result(ir, op), RegionIR.operand(ir, op, :c)])
        elseif k == k"nputile.extract"
            join!(Any[RegionIR.result(ir, op), RegionIR.operand(ir, op, :tile)])
        elseif k == k"scf.for"
            carried = collect(Any, RegionIR.operands(ir, op))[4:end]
            body = only(regions)
            arguments = RegionIR.arguments(ir, body)[2:end]
            left = yielded(ir, body)
            results = RegionIR.results(ir, op)
            for i in eachindex(carried)
                join!(Any[carried[i], get(arguments, i, nothing), get(left, i, nothing), get(results, i, nothing)])
            end
        elseif k == k"core.if"
            results = RegionIR.results(ir, op)
            for (i, result) in enumerate(results)
                join!(Any[result; Any[get(yielded(ir, region), i, nothing) for region in regions]])
            end
        elseif !isempty(regions)
            # Any other operation with regions may pass on any tile it is given.
            values = Any[collect(Any, RegionIR.operands(ir, op)); collect(Any, RegionIR.results(ir, op))]
            for region in regions
                append!(values, RegionIR.arguments(ir, region))
                append!(values, yielded(ir, region))
            end
            join!(values)
        end
    end
    return classes
end

# Whether `a` and `b` are in different branches of one `core.if`: one of them
# runs, not both.
function in_other_branch(ir::RegionIR.IR, layout::CodeLayout, a::RegionIR.Op, b::RegionIR.Op)
    branch = Dict{RegionIR.Op, RegionIR.Region}()
    o = a
    while (parent = layout.parent[o]) !== nothing
        branch[parent] = layout.region[o]
        o = parent
    end
    o = b
    while (parent = layout.parent[o]) !== nothing
        region = get(branch, parent, nothing)
        region === nothing || return region != layout.region[o] && RegionIR.kind(ir, parent) == k"core.if"
        o = parent
    end
    return false
end

# The operation that `v` is a result of, or that has the region `v` is an
# argument of.
function defined_by(ir::RegionIR.IR, v::RegionIR.Value)
    d = RegionIR.def(ir, v)
    return d isa RegionIR.ResultOf ? d.op : RegionIR.owner(ir, d.region)
end

"""
    copy_blocker(ir, layout, classes, members, op) -> Union{RegionIR.Op, Nothing}

Why the copy `op` (`nputile.copy`) cannot be the memory of its operand: an
operation that uses, after the copy, a tile that shares that memory and was
made before it; or `nothing`, if there is none, and the copy is that memory.
`members` are the tiles of each class of `classes`. The same holds of the
result of a broadcast (`nputile.move`) and the operand `source` it may be
written into.

A use is a read or a write, through a view too: the code after the copy
changes it, and what is written into its operand afterwards is not to be in
it. A use in the other branch of a condition around the copy does not follow
it. A tile that a loop around the copy was started with is used in the next
iteration, by the copy itself. The results of the loops and branches around
the copy are made after it, from it or from what follows it.

A copy of a part of a tile (`nputile.extract`), or what is computed from one
in its memory, is not kept from that memory by an `nputile.insert` into the
same part that is computed in the memory of its tile (`insert_back`): it
replaces all that the copy changes.
"""
function copy_blocker(
        ir::RegionIR.IR, layout::CodeLayout, classes::TileClasses,
        members::Dict{RegionIR.Value, Vector{RegionIR.Value}}, op::RegionIR.Op,
        source::RegionIR.Value = RegionIR.operand(ir, op, :tile); back::Bool = true,
    )
    position = layout.position
    # The result of a broadcast uses an operand only if it is kept in its
    # memory, which a loop or a branch decides. What an iteration of a loop
    # leaves in the tile that is carried is the value of that tile from then on.
    unused(use) = use.index >= 2 && (
        RegionIR.kind(ir, use.op) == k"nputile.carry" || (
            RegionIR.kind(ir, use.op) == k"nputile.move" &&
                class_of!(classes, RegionIR.result(ir, use.op)) != class_of!(classes, source)
        )
    )
    around(o) = o == op || inside(layout, op, o)
    loops = RegionIR.Op[]
    o = layout.parent[op]
    while o !== nothing
        is_loop(ir, o) && push!(loops, o)
        o = layout.parent[o]
    end
    for u in members[class_of!(classes, source)]
        d = RegionIR.def(ir, u)
        maker = defined_by(ir, u)
        # A function's own arguments are no tiles; a tile is made by an operation.
        maker === nothing && continue
        if d isa RegionIR.ResultOf
            (around(maker) || position[maker] > position[op]) && continue
        else
            around(maker) || position[maker] < position[op] || continue
        end
        users = RegionIR.Op[use.op for use in RegionIR.uses(ir, u) if !unused(use)]
        for user in users
            position[user] > position[op] && !in_other_branch(ir, layout, user, op) &&
                !(back && insert_back(ir, layout, classes, members, source, user)) && return user
        end
        for loop in loops
            # Made before the loop, or by it for all of its iterations.
            before = d isa RegionIR.ResultOf ? !inside(layout, maker, loop) : !(maker == loop || inside(layout, maker, loop))
            before || continue
            for user in users
                (user == op || inside(layout, user, loop)) && return user
            end
        end
    end
    return nothing
end

# The rows of the second factor of the product `op` (`nputile.mac`) that it
# multiplies: all of them, or those of the part of a tile that it is.
function mac_rows(ir::RegionIR.IR, op::RegionIR.Op)
    b = RegionIR.operand(ir, op, :b)
    T = RegionIR.type(ir, b)
    part = strided_part(ir, b)
    if part !== nothing
        index = map(o -> constant_operand(ir, o), collect(RegionIR.operands(ir, part, :index)))
        all(isequal(1), index) || throw(
            KernelError(
                "the part of a tile at $(kernel_line(ir, part)) that is a factor of a product and not contiguous is \
                its first rows, at `(1, 1)`: other parts are not read where they are"
            )
        )
    end
    return first(size(T))
end

# The part of a tile (`nputile.extract`) that is not contiguous that `v` is,
# or `nothing`.
function strided_part(ir::RegionIR.IR, v)
    part = v isa RegionIR.Value ? defined_by(ir, v) : nothing
    (part !== nothing && RegionIR.kind(ir, part) == k"nputile.extract" && !contiguous_part(ir, part)) || return nothing
    return part
end

# Whether the part of a tile `op` (`nputile.extract`) is contiguous in its memory.
contiguous_part(ir::RegionIR.IR, op::RegionIR.Op) =
    contiguous(size(RegionIR.type(ir, RegionIR.result(ir, op))), size(RegionIR.type(ir, RegionIR.operand(ir, op, :tile))))

# Whether the operations `a` and `b`, an `nputile.extract` or an
# `nputile.insert` each, are of the same part of tiles of one class.
function same_part(ir::RegionIR.IR, class, a::RegionIR.Op, b::RegionIR.Op)
    part(op) = RegionIR.type(ir, RegionIR.kind(ir, op) == k"nputile.insert" ? RegionIR.operand(ir, op, :value) : RegionIR.result(ir, op))
    class(RegionIR.operand(ir, a, :tile)) == class(RegionIR.operand(ir, b, :tile)) && part(a) === part(b) || return false
    same(x, y) = x == y || (c = constant_operand(ir, x); c !== nothing && c == constant_operand(ir, y))
    return all(splat(same), zip(RegionIR.operands(ir, a, :index), RegionIR.operands(ir, b, :index)))
end

# The part of a tile (`nputile.extract`) that `v` is computed in the memory
# of: the part itself, the sums of products added to it, and copies of it and
# results of broadcasts kept in it, as far as `kept` and `moved` have them in
# that memory; or `nothing`.
function part_memory(ir::RegionIR.IR, v, kept = nothing, moved = nothing)
    while v isa RegionIR.Value && RegionIR.def(ir, v) isa RegionIR.ResultOf
        op = RegionIR.def(ir, v).op
        k = RegionIR.kind(ir, op)
        if k == k"nputile.extract"
            return op
        elseif k == k"nputile.mac"
            v = RegionIR.operand(ir, op, :c)
        elseif k == k"nputile.copy" && (kept === nothing || !haskey(kept, op))
            v = RegionIR.operand(ir, op, :tile)
        elseif (k == k"nputile.move" || k == k"nputile.carry") && moved !== nothing && haskey(moved, op)
            v = first(moved[op])
        elseif k == k"julia.pi" || k == k"julia.value"
            v = RegionIR.operand(ir, op, :value)
        else
            return nothing
        end
    end
    return nothing
end

"""
    insert_back(ir, layout, classes, members, source, user) -> Bool

Whether `user` is an `nputile.insert` of a part of a tile that `source` is
computed in the memory of (`part_memory`), into that part, and in the memory
of its tile: nothing uses that tile afterwards. What is written into the part
from `source` on is then replaced by the insert, and nothing else reads it.
"""
function insert_back(ir::RegionIR.IR, layout::CodeLayout, classes::TileClasses, members, source::RegionIR.Value, user::RegionIR.Op)
    RegionIR.kind(ir, user) == k"nputile.insert" || return false
    part = part_memory(ir, source)
    part === nothing && return false
    class(v) = class_of!(classes, v)
    same_part(ir, class, part, user) || return false
    return copy_blocker(ir, layout, classes, members, user; back = false) === nothing
end

# The tile that the operation `op` changes in place, if it changes one: a
# store of an element or of a vector into a tile, or the product `mul!` adds
# to the tile it is given.
function changed_tile(ir::RegionIR.IR, op::RegionIR.Op)
    RegionIR.kind(ir, op) == k"nputile.mac" && return RegionIR.operand(ir, op, :c)
    f = called(ir, op)
    f === nothing && return nothing
    args = collect(Any, RegionIR.operands(ir, op, :args))
    f === Base.setindex! && return args[1]
    f === vstore! && return args[2]
    (f === clear_rows! || f === round_elements! || f === convert_bfp16!) && return args[1]
    return nothing
end

# The tile that `v` is, or is a view of (`tile_view`, as `reshape` gives).
function viewed(ir::RegionIR.IR, v)
    while v isa RegionIR.Value && RegionIR.def(ir, v) isa RegionIR.ResultOf
        op = RegionIR.def(ir, v).op
        k = RegionIR.kind(ir, op)
        if called(ir, op) === tile_view
            v = collect(Any, RegionIR.operands(ir, op, :args))[2]
        elseif k == k"julia.pi" || k == k"julia.value"
            v = RegionIR.operand(ir, op, :value)
        else
            break
        end
    end
    return v
end

"""
    check_part_writes(ir, layout, classes)

Throw an error where a kernel changes a part of a tile (`nputile.extract`) in
place, or changes the tile while the part is still read: a part is a tile of
its own, which a core keeps in the memory of its tile, so the one would change
the other. A copy of a part, as a product computes its sums in, is planned by
`core_plan` and may be changed. A product (`nputile.mac`) changes its sums
only, which `muladd` copies.
"""
function check_part_writes(ir::RegionIR.IR, layout::CodeLayout, classes::TileClasses)
    writes = Pair{RegionIR.Op, RegionIR.Value}[]
    parts = RegionIR.Op[]
    RegionIR.walk(ir) do op
        RegionIR.kind(ir, op) == k"nputile.extract" && push!(parts, op)
        t = changed_tile(ir, op)
        t isa RegionIR.Value || return
        # The sums of `muladd` are a copy, which the plan decides about.
        RegionIR.kind(ir, op) == k"nputile.mac" && (d = defined_by(ir, t); d !== nothing && RegionIR.kind(ir, d) == k"nputile.copy") && return
        push!(writes, op => t)
    end
    (isempty(parts) || isempty(writes)) && return nothing
    position = layout.position
    for part in parts
        result = RegionIR.result(ir, part)
        # What reads the part: its uses, and those of views of it.
        readers = RegionIR.Op[]
        pending = RegionIR.Value[result]
        while !isempty(pending)
            v = pop!(pending)
            for use in RegionIR.uses(ir, v)
                u = use.op
                if called(ir, u) === tile_view || RegionIR.kind(ir, u) in (k"julia.pi", k"julia.value")
                    append!(pending, RegionIR.results(ir, u))
                else
                    push!(readers, u)
                end
            end
        end
        tile = class_of!(classes, RegionIR.operand(ir, part, :tile))
        for (op, t) in writes
            if viewed(ir, t) == result
                throw(
                    KernelError(
                        "the part of a tile made at $(kernel_line(ir, part)) is changed in place at $(kernel_line(ir, op)): \
                        a part is a tile of its own, which a core keeps where it is in its tile. Change a copy of it, \
                        `copyto!(zeros(T, dims...), part)`, or make a new tile with `nt.insert`"
                    )
                )
            end
            class_of!(classes, t) == tile || continue
            position[op] > position[part] || continue
            # Read after the change, or again in a loop around it.
            stale = any(readers) do r
                position[r] > position[op] && return true
                o = layout.parent[op]
                while o !== nothing
                    is_loop(ir, o) && inside(layout, r, o) && !inside(layout, part, o) && return true
                    o = layout.parent[o]
                end
                return false
            end
            stale && throw(
                KernelError(
                    "the tile that the part made at $(kernel_line(ir, part)) is of is changed in place at \
                    $(kernel_line(ir, op)), while the part is still read: a part is a tile of its own, which a \
                    core keeps where it is in its tile. Make a new tile with `nt.insert`, or copy the part first"
                )
            )
        end
    end
    return nothing
end

core_plan_key(kernel::TileKernel, streams::CoreStreams) =
    hash((kernel.id, kernel.options, streams.eltypes, streams.chunks, streams.strips))

# Why `streams` do not carry the tiles of `kernel`, or `nothing`.
function stream_problem(kernel::TileKernel, streams::CoreStreams)
    for a in kernel.accesses
        slot = access_slot(a)
        T = streams.eltypes[slot]
        bytes, object = tile_bytes(a), streams.chunks[slot] * sizeof(T)
        # A tile of another element type moves as its bits, in whole vectors.
        cast = stored_type(a.eltype) !== T && sizeof(a.eltype) % sizeof(T) == 0 && bytes % 64 == 0 &&
            (bytes <= object || (a.kind === :load && object % 64 == 0))
        (stored_type(a.eltype) === T || cast) ||
            return "the $(a.kind) at $(a.line) moves tiles of $(a.eltype) of $bytes bytes on the stream \
            $(STREAM_NAMES[slot]) of a core, which carries $T in objects of $object bytes in this design: \
            a tile of another element type moves as its bits, in whole vectors of 64 bytes, and one \
            that is stored in one object"
        (bytes % object == 0 || bytes < object) ||
            return "the $(a.kind) at $(a.line) moves tiles of $bytes bytes on a stream whose objects have \
            $object: a tile is a whole number of objects, or a part of one"
    end
    return nothing
end

# The tiles of a kernel while the code of a core for it is planned: `layout` says where the operations are,
# `classes` which tiles are in the same memory, and `skipped` has the operations that are not compiled.
struct KernelTiles
    kernel::TileKernel
    layout::CodeLayout
    classes::TileClasses
    skipped::Set{RegionIR.Op}
end

class_of!(t::KernelTiles, v::RegionIR.Value) = class_of!(t.classes, v)

"""
    SharedMemory

Which copies, tiles with a part replaced and results of broadcasts are in the memory of what they are
made from. For `kept`, `moved`, `aliases`, `readers` and `inserted` see [`CorePlan`](@ref). The others say why one is
not: `refused` has for the new tile of a broadcast what uses the operand's memory afterwards, `uncarried`
the new tiles that are not in the tile that a loop carries, and `exchanged` for each loop
what reads the tile that one of these would be in.
"""
struct SharedMemory
    kept::Dict{RegionIR.Op, RegionIR.Op}
    moved::Dict{RegionIR.Op, Pair{RegionIR.Value, Bool}}
    aliases::Dict{RegionIR.Op, RegionIR.Value}
    readers::Dict{RegionIR.Op, RegionIR.Op}
    inserted::Dict{RegionIR.Op, Bool}
    refused::Dict{RegionIR.Op, RegionIR.Op}
    uncarried::Set{RegionIR.Op}
    exchanged::Dict{RegionIR.Op, Vector{RegionIR.Op}}
end
SharedMemory() = SharedMemory((T() for T in fieldtypes(SharedMemory))...)

"""
    core_plan(kernel, streams) -> CorePlan or nothing

The code of the analyzed `kernel` for a core whose streams are `streams`, and
where each of its tiles is. `nothing` if the streams have objects in strips
that the kernel does not take in strips (see `strip_uses`).
"""
function core_plan(kernel::TileKernel, streams::CoreStreams)
    problem = stream_problem(kernel, streams)
    problem === nothing || kernel_error(problem)
    ir = kernel.ir
    fields, skipped = launch_fields(kernel)
    layout = CodeLayout(ir)
    t = KernelTiles(kernel, layout, TileClasses(ir), skipped)
    check_part_writes(ir, layout, t.classes)
    shared = share_memory!(t)
    by_class = class_uses(t, shared)
    # The tiles that the core has memory of its own for, and the positions in the code where each is in use.
    scratch, spans = Type[], UnitRange{Int}[]
    loads, releases = plan_loads!(scratch, spans, t, streams, by_class)
    tiles, stores = plan_tiles!(scratch, spans, t, streams, shared, by_class)
    class(v) = class_of!(t, v)
    taken = any(!=(NO_STRIPS), streams.strips) ?
        strip_uses(ir, class, skipped, streams, Dict{RegionIR.Op, TileAccess}(a.op => a for a in kernel.accesses), loads) :
        (; uses = Set{RegionIR.Op}(), straight = Set{RegionIR.Op}())
    taken === nothing && return nothing
    strips = taken.uses
    # Tiles in strips are only used where they are taken in strips.
    conversions = isempty(strips) ? tile_layouts(ir, class, skipped, shared.aliases) : Dict{RegionIR.Op, Vector{Pair{RegionIR.Value, Symbol}}}()
    work = plan_work!(scratch, spans, t, strips, conversions)
    buffer, buffers = shared_buffers(scratch, spans)
    isempty(strips) && check_layouts(ir, class, skipped, shared.aliases, conversions)
    plan = CorePlan(
        core_plan_key(kernel, streams), kernel, streams, fields, skipped, loads, tiles, stores, releases, scratch,
        buffer, buffers, shared.kept, shared.moved, shared.aliases, shared.readers, conversions, work, shared.inserted, strips,
        taken.straight, fresh_sums(ir, layout, shared.kept, skipped, strips),
    )
    CORE_PLANS[plan.key] = plan
    return plan
end

# The values of `kernel` that a core is sent when a launch starts, and the operations that are not compiled.
function launch_fields(kernel::TileKernel)
    ir = kernel.ir
    dead = index_only_ops(ir)
    fields, host = launch_values(ir, dead)
    for v in fields
        T = RegionIR.type(ir, v)
        (T === Bool || T === Float32 || (T isa DataType && T <: Integer && sizeof(T) <= 8)) && continue
        d = RegionIR.def(ir, v)
        line = d isa RegionIR.ArgumentOf ? "" : " at $(kernel_line(ir, d.op))"
        throw(
            KernelError(
                "the tile kernel `$(kernel.f)` computes a $T when a launch starts$line: a core is sent \
                integers and `Float32` numbers, so convert what it is computed from, as in `1 / Float32(n)`"
            )
        )
    end
    return fields, union(dead, host)
end

# Decide which copies and results are in the memory of what they are made from, in the order they are
# made: one that is the memory of an operand is one tile with it from then on, for those after it too.
function share_memory!(t::KernelTiles)
    ir, layout = t.kernel.ir, t.layout
    copies = RegionIR.Op[]
    values = RegionIR.Value[]
    RegionIR.walk(ir) do op
        op in t.skipped && return
        RegionIR.kind(ir, op) in (k"nputile.copy", k"nputile.move", k"nputile.carry", k"nputile.insert") && push!(copies, op)
        append!(values, (v for v in RegionIR.results(ir, op) if is_tile_type(RegionIR.type(ir, v))))
        for region in RegionIR.regions(ir, op)
            append!(values, (v for v in RegionIR.arguments(ir, region) if is_tile_type(RegionIR.type(ir, v))))
        end
    end
    shared = SharedMemory()
    for op in sort!(copies; by = op -> layout.position[op])
        # The tiles of each class.
        members = Dict{RegionIR.Value, Vector{RegionIR.Value}}()
        foreach(v -> push!(get!(() -> RegionIR.Value[], members, class_of!(t, v)), v), values)
        k = RegionIR.kind(ir, op)
        if k == k"nputile.copy"
            share_operand!(t, shared, members, op)
        elseif k == k"nputile.insert"
            share_insert!(t, shared, members, op)
        else
            share_result!(t, shared, members, op)
        end
    end
    check_exchanged(t, shared)
    return shared
end

# Make the result of `op`, a copy or an `nputile.insert`, one tile with its operand, and return
# whether that is possible. `options` are those of `copy_blocker`.
function share_operand!(t::KernelTiles, shared::SharedMemory, members, op::RegionIR.Op; options...)
    blocker = copy_blocker(t.kernel.ir, t.layout, t.classes, members, op; options...)
    if blocker === nothing
        merge_classes!(t.classes, RegionIR.result(t.kernel.ir, op), RegionIR.operand(t.kernel.ir, op, :tile))
        return true
    end
    shared.kept[op] = blocker
    return false
end

# An `nputile.insert` is in the memory of its tile, or of a copy of it. The part is copied there unless
# it is computed where it is.
function share_insert!(t::KernelTiles, shared::SharedMemory, members, op::RegionIR.Op)
    ir = t.kernel.ir
    class(v) = class_of!(t, v)
    in_place = share_operand!(t, shared, members, op; back = false)
    value = RegionIR.operand(ir, op, :value)
    part = in_place ? part_memory(ir, value, shared.kept, shared.moved) : nothing
    shared.inserted[op] = !(part !== nothing && same_part(ir, class, part, op) && class(value) == class(RegionIR.operand(ir, op, :tile)))
    return nothing
end

# The result of a broadcast is the new tile it was computed in, but where a loop or a branch has made it
# one tile with an operand: it is then in the memory of that operand, which nothing may use afterwards.
function share_result!(t::KernelTiles, shared::SharedMemory, members, op::RegionIR.Op)
    ir = t.kernel.ir
    (; layout, classes) = t
    (; aliases, refused) = shared
    class(v) = class_of!(t, v)
    result, new = RegionIR.result(ir, op), RegionIR.operand(ir, op, :tile)
    carry = RegionIR.kind(ir, op) == k"nputile.carry"
    # Computed in the tile that the loop carries.
    carry && class(new) == class(result) && return nothing
    maker = defined_by(ir, new)
    choice, blocker = result_memory(t, shared, members, op)
    if choice === nothing
        merge_classes!(classes, result, new)
        (blocker === nothing || maker === nothing) || (refused[maker] = blocker)
        carry && maker !== nothing && push!(shared.uncarried, maker)
        carry && blocker !== nothing && push!(get!(() -> RegionIR.Op[], shared.exchanged, layout.parent[op]), blocker)
        return nothing
    end
    # A new tile is computed in the operand's memory if nothing of that
    # memory is used from where the tile is made to here, and copied there
    # otherwise. A broadcast may read the operand itself: it reads an
    # element before it writes that element.
    position = layout.position
    in_place = maker !== nothing && RegionIR.kind(ir, maker) == k"nputile.tile" && !haskey(aliases, maker) &&
        all(members[class(choice)]) do u
        (!carry && u == choice) || !any(use -> position[maker] < position[use.op] < position[op], RegionIR.uses(ir, u))
    end
    # The result of a broadcast that could not be computed in this memory
    # is a tile of its own: what kept it from there is what reads the
    # memory after the tile is made.
    if !in_place && maker !== nothing && RegionIR.kind(ir, maker) == k"nputile.move"
        made = defined_by(ir, RegionIR.operand(ir, maker, :tile))
        haskey(refused, made) && (shared.readers[op] = refused[made])
    end
    if in_place
        merge_classes!(classes, new, choice)
        aliases[maker] = choice
    end
    merge_classes!(classes, result, choice)
    shared.moved[op] = choice => !in_place
    return nothing
end

# The operand whose memory the result of the broadcast `op` is kept in, or `nothing`, and then
# what uses that memory afterwards, if there is such an operand.
function result_memory(t::KernelTiles, shared::SharedMemory, members, op::RegionIR.Op)
    ir = t.kernel.ir
    class(v) = class_of!(t, v)
    result = RegionIR.result(ir, op)
    # The tiles that the loops around the broadcast keep its result in.
    kept_in = Set{RegionIR.Value}(
        class(RegionIR.operand(ir, use.op, :into)) for use in RegionIR.uses(ir, result)
            if RegionIR.kind(ir, use.op) == k"nputile.carry" && use.index == 1
    )
    # The parts of tiles that it is inserted into, which it may be
    # computed in where an operand is that part (`insert_back`).
    inserts = RegionIR.Op[
        use.op for use in RegionIR.uses(ir, result) if RegionIR.kind(ir, use.op) == k"nputile.insert" && use.index == 2
    ]
    function inserted_there(o)
        isempty(inserts) && return false
        part = part_memory(ir, o, shared.kept, shared.moved)
        return part !== nothing && any(u -> same_part(ir, class, part, u), inserts)
    end
    blocker = nothing
    for o in (RegionIR.kind(ir, op) == k"nputile.carry" ? Any[RegionIR.operand(ir, op, :into)] : RegionIR.operands(ir, op, :into))
        (o isa RegionIR.Value && (class(o) == class(result) || class(o) in kept_in || inserted_there(o))) || continue
        blocker = copy_blocker(ir, t.layout, t.classes, members, op, o)
        blocker === nothing && return o, nothing
    end
    return nothing, blocker
end

# A loop that hands a tile of one variable to another, as `a, b = b, a`
# does, carries the tiles themselves and copies nothing. It cannot also
# write what it keeps of another variable into one of those tiles.
function check_exchanged(t::KernelTiles, shared::SharedMemory)
    ir = t.kernel.ir
    for (loop, blockers) in shared.exchanged
        any(op -> RegionIR.kind(ir, op) == k"nputile.carry" && t.layout.parent[op] == loop, keys(shared.moved)) || continue
        throw(
            KernelError(
                "the loop at $(kernel_line(ir, loop)) carries tiles that it computes from each other: what it keeps \
                of one is written into its tile at the end of an iteration, where the tile is still read for \
                another, at $(kernel_line(ir, first(blockers))). Make one of them a tile of its own in the loop, as \
                `copyto!(zeros(T, dims...), tile)` does"
            )
        )
    end
    return nothing
end

# Whether `op` makes a tile, a new one or a copy, that is not in the memory of another.
makes_tile(t::KernelTiles, shared::SharedMemory, op::RegionIR.Op) =
    (RegionIR.kind(t.kernel.ir, op) == k"nputile.tile" && !haskey(shared.aliases, op)) || haskey(shared.kept, op)

# What every class of tiles has: the loads and new tiles in it (`roots`), the
# operations that use it (`users`), and the loops that carry it around (`carriers`).
function class_uses(t::KernelTiles, shared::SharedMemory)
    ir = t.kernel.ir
    (; moved) = shared
    roots = Dict{RegionIR.Value, Vector{RegionIR.Op}}()
    users = Dict{RegionIR.Value, Vector{RegionIR.Op}}()
    carriers = Dict{RegionIR.Value, Vector{RegionIR.Op}}()
    note!(list, v, op) = push!(get!(() -> RegionIR.Op[], list, class_of!(t, v)), op)
    RegionIR.walk(ir) do op
        op in t.skipped && return
        k = RegionIR.kind(ir, op)
        (k == k"nputile.load" || makes_tile(t, shared, op)) && note!(roots, RegionIR.result(ir, op), op)
        for (i, o) in enumerate(RegionIR.operands(ir, op))
            (o isa RegionIR.Value && is_tile_type(RegionIR.type(ir, o))) || continue
            # The result of a broadcast uses the operand it is written into only.
            ((k == k"nputile.move" || k == k"nputile.carry") && i >= 2 && (!haskey(moved, op) || first(moved[op]) != o)) && continue
            note!(users, o, op)
        end
        if is_loop(ir, op)
            for region in RegionIR.regions(ir, op), a in RegionIR.arguments(ir, region)
                is_tile_type(RegionIR.type(ir, a)) && note!(carriers, a, op)
            end
        end
    end
    return (; roots, users, carriers)
end

# The accesses of kind `kind` (`:load` or `:store`) on stream `slot`, in the order of the code.
stream_ops(t::KernelTiles, kind::Symbol, slot::Int) = sort!(
    RegionIR.Op[a.op for a in t.kernel.accesses if a.kind === kind && access_slot(a) == slot];
    by = op -> t.layout.position[op],
)

# Give the tile that `op` makes memory of its own, and return its number in `scratch`.
function own_tile!(scratch::Vector{Type}, spans::Vector{UnitRange{Int}}, t::KernelTiles, by_class, op::RegionIR.Op)
    v = RegionIR.result(t.kernel.ir, op)
    push!(scratch, RegionIR.type(t.kernel.ir, v))
    push!(spans, tile_span(t.layout, op, class_of!(t, v), by_class.roots, by_class.users, by_class.carriers))
    return length(scratch)
end

# Where each tile that is loaded is: in the object of its stream if that is not needed for the next
# load before the last use of the tile, and copied out of it otherwise. Also after which operations
# the objects that are used in place are given back.
function plan_loads!(scratch::Vector{Type}, spans::Vector{UnitRange{Int}}, t::KernelTiles, streams::CoreStreams, by_class)
    ir, layout = t.kernel.ir, t.layout
    loads = Dict{RegionIR.Op, LoadPlan}()
    releases = Dict{RegionIR.Op, Vector{Int}}()
    for a in t.kernel.accesses
        a.kind === :load || continue
        op, slot = a.op, access_slot(a)
        c = class_of!(t, RegionIR.result(ir, op))
        chunks = cld(tile_bytes(a), streams.chunks[slot] * sizeof(streams.eltypes[slot]))
        region = layout.region[op]
        # The operations of the load's region that the tile is used in, or in
        # something inside of: a loop that uses it does so until it ends.
        tops = Any[top_in(layout, u, region) for u in get(by_class.users, c, RegionIR.Op[])]
        escapes = any(isnothing, tops)
        after = (isempty(tops) || escapes) ? op : argmax(top -> layout.last[top], tops)
        until = max(layout.last[after], layout.position[op])
        in_place = chunks == 1 && stored_type(a.eltype) === streams.eltypes[slot] && length(by_class.roots[c]) == 1 && !escapes &&
            !any(loop -> inside(layout, op, loop), get(by_class.carriers, c, RegionIR.Op[])) &&
            !RegionIR.isterminator(RegionIR.kind(ir, after)) &&
            !any(other -> layout.position[op] < layout.position[other] <= until, stream_ops(t, :load, slot))
        in_place && push!(get!(() -> Int[], releases, after), slot)
        loads[op] = LoadPlan(slot, chunks, in_place ? 0 : own_tile!(scratch, spans, t, by_class, op))
    end
    return loads, releases
end

# Where each tile that the kernel makes is: 0 for the object of the output stream that it is
# stored in, or its number in `scratch`. Also how each store moves its tile.
function plan_tiles!(scratch::Vector{Type}, spans::Vector{UnitRange{Int}}, t::KernelTiles, streams::CoreStreams, shared::SharedMemory, by_class)
    ir = t.kernel.ir
    tiles = Dict{RegionIR.Op, Int}()
    out_stores = stream_ops(t, :store, OUT_STREAM)
    bound = Set{RegionIR.Op}()
    RegionIR.walk(ir) do op
        (!(op in t.skipped) && makes_tile(t, shared, op)) || return
        check_carried(t, shared, by_class, op)
        store = direct_store(t, streams, by_class, out_stores, op)
        store === nothing || push!(bound, store)
        tiles[op] = store === nothing ? own_tile!(scratch, spans, t, by_class, op) : 0
    end
    object = streams.chunks[OUT_STREAM] * sizeof(streams.eltypes[OUT_STREAM])
    stores = Dict{RegionIR.Op, StorePlan}(
        a.op => StorePlan(cld(tile_bytes(a), object), a.op in bound) for a in t.kernel.accesses
            if a.kind === :store && access_slot(a) == OUT_STREAM
    )
    return tiles, stores
end

# Throw an error if a loop carries the tile that `op` makes inside of it.
function check_carried(t::KernelTiles, shared::SharedMemory, by_class, op::RegionIR.Op)
    ir = t.kernel.ir
    c = class_of!(t, RegionIR.result(ir, op))
    loops = RegionIR.Op[loop for loop in get(by_class.carriers, c, RegionIR.Op[]) if inside(t.layout, op, loop)]
    isempty(loops) && return nothing
    throw(
        KernelError(
            "the tile made at $(kernel_line(ir, op)) is kept for the next iteration of the loop at \
            $(kernel_line(ir, first(loops))): a tile that a loop carries is made before the loop" *
                (
                haskey(shared.kept, op) ? ". It is a copy, because what it is computed from is still used at \
                $(kernel_line(ir, shared.kept[op])): a function without `!`, such as `muladd`, leaves its arguments as they are" :
                    op in shared.uncarried ? ". It cannot be copied to the tile that the loop carries at the end of an \
                iteration, because that tile is still used then, at $(kernel_line(ir, shared.refused[op])): what a loop \
                carries in two variables is one of them computed from the other. Copy one of them in the loop" :
                    haskey(shared.refused, op) ? ". It is the result of a broadcast, a new tile, because what it is computed \
                from is still used at $(kernel_line(ir, shared.refused[op]))" : ""
            )
        )
    )
end

# The store whose object of the output stream the tile made by `op` can be made in, or `nothing`: the tile has
# this one store, and no other store and no use of the tile comes between the two or after the store.
function direct_store(t::KernelTiles, streams::CoreStreams, by_class, out_stores::Vector{RegionIR.Op}, op::RegionIR.Op)
    ir, layout = t.kernel.ir, t.layout
    position = layout.position
    T = RegionIR.type(ir, RegionIR.result(ir, op))
    c = class_of!(t, RegionIR.result(ir, op))
    using_stores = RegionIR.Op[
        s for s in out_stores if (v = RegionIR.operand(ir, s, :tile); v isa RegionIR.Value && class_of!(t, v) == c)
    ]
    (length(using_stores) == 1 && length(by_class.roots[c]) == 1) || return nothing
    s = only(using_stores)
    S = RegionIR.type(ir, RegionIR.operand(ir, s, :tile))
    region = layout.region[op]
    direct = layout.region[s] == region && length(T) == length(S) <= streams.chunks[OUT_STREAM] &&
        stored_type(eltype(T)) === streams.eltypes[OUT_STREAM] &&
        !any(other -> other != s && position[op] < position[other] < position[s], out_stores) &&
        all(by_class.users[c]) do u
        top = top_in(layout, u, region)
        top !== nothing && position[top] <= position[s]
    end
    return direct ? s : nothing
end

# The tiles that the code of products and of conversions works in, by their numbers in `scratch`. They are in
# use while it runs.
function plan_work!(scratch::Vector{Type}, spans::Vector{UnitRange{Int}}, t::KernelTiles, strips, conversions)
    ir = t.kernel.ir
    work = Dict{Any, Vector{Int}}()
    function work!(key, op, types)
        at = t.layout.position[op]
        work[key] = collect(Int, length(scratch) .+ eachindex(types))
        append!(scratch, types)
        append!(spans, (at:at for _ in types))
        return
    end
    RegionIR.walk(ir) do op
        (!(op in t.skipped) && !(op in strips) && RegionIR.kind(ir, op) == k"nputile.mac") || return
        operand_type(name) = RegionIR.type(ir, RegionIR.operand(ir, op, name))
        work!(op, op, mac_work(operand_type(:c), operand_type(:a), operand_type(:b), Val(RegionIR.attributes(ir, op).coded), Val(mac_rows(ir, op))))
    end
    for (op, list) in conversions, (tile, _) in list
        work!((op, tile), op, layout_work(RegionIR.type(ir, tile)))
    end
    return work
end

"""
    fresh_sums(ir, layout, kept, skipped, strips) -> Dict{RegionIR.Op, RegionIR.Op}

The products (`nputile.mac`) that are added to a new tile of zeros which nothing
else uses, as `muladd(a, b, zeros(Float32, M, N))` is, each with that tile. Such a
product starts its sums at zero in registers, so the core neither writes the zeros
nor loads them. The sums are in the memory of the tile (`kept` has the copies that
are not), and it is made where the product is, not outside a loop around it.
"""
function fresh_sums(ir::RegionIR.IR, layout::CodeLayout, kept, skipped, strips)
    fresh = Dict{RegionIR.Op, RegionIR.Op}()
    RegionIR.walk(ir) do op
        (RegionIR.kind(ir, op) == k"nputile.mac" && !(op in skipped) && starts_at_zero(ir, op, strips)) || return
        v = RegionIR.operand(ir, op, :c)
        while v isa RegionIR.Value && length(RegionIR.uses(ir, v)) == 1 && RegionIR.def(ir, v) isa RegionIR.ResultOf
            made = RegionIR.def(ir, v).op
            layout.region[made] == layout.region[op] || return
            k = RegionIR.kind(ir, made)
            if k == k"nputile.tile"
                fill = RegionIR.operands(ir, made, :fill)
                value = isempty(fill) ? nothing : constant_operand(ir, only(fill))
                (value === nothing || !iszero(value) || signbit(value)) || (fresh[op] = made)
                return
            elseif k == k"nputile.copy" && !haskey(kept, made)
                v = RegionIR.operand(ir, made, :tile)
            elseif k == k"julia.pi" || k == k"julia.value"
                v = RegionIR.operand(ir, made, :value)
            else
                return
            end
        end
    end
    return fresh
end

# Whether the code of the product `op` can start its sums at zero: in strips, and of plain tiles of `BFloat16`.
starts_at_zero(ir::RegionIR.IR, op::RegionIR.Op, strips) = op in strips ||
    (eltype(RegionIR.type(ir, RegionIR.operand(ir, op, :a))) === BFloat16 && RegionIR.attributes(ir, op).coded === nothing)

# The positions in the code from which to which the memory of the tile made at
# `op`, of the class `c`, is in use: from where it or another tile of its class
# is made until the last use, a use in a loop that the tile is made outside of
# until the loop ends, and all of a loop that carries it.
function tile_span(layout::CodeLayout, op::RegionIR.Op, c, roots, users, carriers)
    first, last = layout.position[op], layout.last[op]
    function reach!(u)
        first = min(first, layout.position[u])
        last = max(last, layout.last[u])
        outer = layout.parent[u]
        while outer !== nothing
            # The use is made again in every iteration of a loop the tile is made before.
            if !inside(layout, op, outer) && outer != op
                first, last = min(first, layout.position[outer]), max(last, layout.last[outer])
            end
            outer = layout.parent[outer]
        end
        return nothing
    end
    foreach(reach!, get(roots, c, RegionIR.Op[]))
    foreach(reach!, get(users, c, RegionIR.Op[]))
    for loop in get(carriers, c, RegionIR.Op[])
        first, last = min(first, layout.position[loop]), max(last, layout.last[loop])
    end
    return first:last
end

# The buffers of the tiles `scratch`, whose memory is in use over `spans`:
# the largest tiles first, each in the first buffer of its element type whose
# tiles are not in use when it is, or in one of its own. Which buffer each is
# in, and the buffers as flat tiles.
function shared_buffers(scratch::Vector{Type}, spans::Vector{UnitRange{Int}})
    buffer = zeros(Int, length(scratch))
    members = Vector{Int}[]
    sizes, types = Int[], Type[]
    for n in sort!(collect(eachindex(scratch)); by = n -> -length(scratch[n]), alg = MergeSort)
        T = eltype(scratch[n])
        b = findfirst(eachindex(members)) do b
            types[b] === T && all(m -> isempty(intersect(spans[m], spans[n])), members[b])
        end
        if b === nothing
            push!(members, Int[]); push!(sizes, 0); push!(types, T)
            b = length(members)
        end
        push!(members[b], n)
        sizes[b] = max(sizes[b], length(scratch[n]))
        buffer[n] = b
    end
    return buffer, Type[Tile{T, Tuple{n}} for (T, n) in zip(types, sizes)]
end

# The plans of the cores, by key: the program of a core is made of singletons,
# and names the kernels it runs by their keys.
const CORE_PLANS = session_cache(UInt, CorePlan; identities = true)

planned_core(key::UInt) = CORE_PLANS[key]

# --- the program of a core ---------------------------------------------------------------

# The words of a header that every stage has, ahead of its fields: the position
# of its kernel among those of the design, the rounds of the core, and for the
# first axis of a grid, and for the others together, the index of the core's grid
# point in its first round and what it grows by in a round.
const HEADER_FIXED = 6

"""
    header_word(object, i) -> Int32

Word `i` of an object of a stream as 32 bits, the low elements first.
"""
@inline function header_word(h::Tile{T, Tuple{X}}, i::Int) where {T, X}
    if sizeof(T) == 4
        return reinterpret(Int32, h[i])
    elseif sizeof(T) == 2
        low, high = reinterpret(UInt16, h[2 * i - 1]), reinterpret(UInt16, h[2 * i])
        return reinterpret(Int32, UInt32(low) + UInt32(high) * 0x00010000)
    else
        b(k) = UInt32(reinterpret(UInt8, h[4 * i - 4 + k]))
        return reinterpret(Int32, b(1) + b(2) * 0x00000100 + b(3) * 0x00010000 + b(4) * 0x01000000)
    end
end

# The objects of a stream of `T` in chunks of `X` that a header of `words` words
# takes, where the host sends `held` of them at a time (see `launch_held`).
header_objects(::Type{T}, X::Int, words::Int, held::Int = 1) where {T} = cld(cld(4 * words, X * sizeof(T)), held) * held

# The rows of the tiles of a stream that the host has and those that a core has, in words. The memory
# tile sends zeros for the others of a load, and leaves out those of a store.
struct Border
    host::Int
    core::Int
end
const NO_BORDER = Border(0, 0)
const NO_BORDERS = (NO_BORDER, NO_BORDER, NO_BORDER)

# Read the header of a stage, which is the next objects of `own`, into `words`. With a `border` (see
# `launch_borders`) the columns of the objects have zeros behind the words that the host sent.
@inline function read_header!(words::Tile{Int32, Tuple{W}}, own::FifoHandle{P, Port, Tile{T, Tuple{X}}}, ::Val{Held}, ::Val{border}) where {W, P, Port, T, X, Held, border}
    object = X * sizeof(T) ÷ 4
    host, core = border == NO_BORDER ? (object, object) : (border.host, border.core)
    columns = object ÷ core
    per = columns * host                        # the words of the host's in an object
    objects = cld(W, per)
    for o in 0:(objects - 1)
        h = acquire!(own)
        for c in 0:(min(columns, cld(W - o * per, host)) - 1), w in 1:min(host, W - o * per - c * host)
            words[o * per + c * host + w] = header_word(h, c * core + w)
        end
        release!(own)
    end
    # What the host sends with them.
    drain!(own, cld(objects, Held) * Held - objects)
    return nothing
end

# Over rows, read the rounds of the column from the next object of `shared`
# into `words` (see `column_part`), and give the objects of the stream of the
# row that the core takes after its rounds.
@inline function read_rounds!(words::Tile{Int32}, shared::FifoHandle)
    h = acquire!(shared)
    words[2] = header_word(h, 1)
    words[5], words[6] = header_word(h, 2), header_word(h, 3)
    left = Int(header_word(h, 4))
    release!(shared)
    return left
end

# Take `n` objects of `own` that the core has no use for.
@inline function drain!(own::FifoHandle, n::Int)
    for _ in 1:n
        acquire!(own)
        release!(own)
    end
    return nothing
end

# A value of the tile kernel `f` that is known at launch is one 32-bit word of the
# header: the host writes it with `header_word(T, x, f)`, and the core reads word
# `index` as a `T` with `header_field`. A float is sent as its bits, and an integer
# as its value.
header_word(::Type{Float32}, x::Float32, f) = reinterpret(Int32, x)
header_word(::Type{UInt32}, x::UInt32, f) = x % Int32
function header_word(::Type{T}, x::T, f) where {T <: Integer}
    typemin(Int32) <= x <= typemax(Int32) ||
        throw(KernelError("a value of the tile kernel `$f` that is known at launch is $x: a core is sent 32-bit integers"))
    return Int32(x)
end

@inline header_field(::Type{Float32}, words::Tile{Int32}, index::Int) = reinterpret(Float32, words[index])
@inline header_field(::Type{Bool}, words::Tile{Int32}, index::Int) = words[index] != Int32(0)
@inline header_field(::Type{T}, words::Tile{Int32}, index::Int) where {T <: Integer} = words[index] % T

# Copy the next `N` objects of `fifo` to `dest`: a tile of as many elements, or
# of the first elements of one object.
@inline function receive!(dest::Tile{T}, fifo::FifoHandle{P, Port, Tile{T, Tuple{X}}}, ::Val{N}) where {T, P, Port, X, N}
    L = length(dest)
    flat = tile_view(Tile{T, Tuple{L}}, dest, 0)
    per = min(X, L)
    for q in 0:(N - 1)
        copy_elements!(flat, q * X, acquire!(fifo), 0, per)
        release!(fifo)
    end
    return nothing
end

# Copy the next `N` objects of `fifo` to `dest`, a tile of another element
# type than the objects, as its bits: in vectors of 64 bytes.
@inline function receive!(dest::Tile{S}, fifo::FifoHandle{P, Port, Tile{T, Tuple{X}}}, ::Val{N}) where {S, T, P, Port, X, N}
    L = length(dest)
    flat = tile_view(Tile{S, Tuple{L}}, dest, 0)
    to, from = 64 ÷ sizeof(S), 64 ÷ sizeof(T)
    per = min(X ÷ from, L ÷ to)
    for q in 0:(N - 1)
        object = acquire!(fifo)
        for i in 0:(per - 1)
            vstore!(vreinterpret(Vec{to, S}, vload(Vec{from, T}, object, i * from + 1)), flat, (q * per + i) * to + 1)
        end
        release!(fifo)
    end
    return nothing
end

# Copy the next object of `fifo` to `dest`, a tile of elements of 32 bits that
# the DMA has put in the order of a tile of `rows` rows and `columns` columns in
# strips.
@inline function receive_strips!(dest::Tile{S}, fifo::FifoHandle, ::Val{Shape}) where {S, Shape}
    L = length(dest)
    flat = tile_view(Tile{S, Tuple{L}}, dest, 0)
    object = acquire!(fifo)
    for w in 1:L
        flat[w] = reinterpret(S, header_word(object, strip_word(Shape..., w)))
    end
    release!(fifo)
    return nothing
end

# Send `src` as `N` objects of `fifo`, as `receive!` takes a tile.
@inline send!(fifo::FifoHandle{P, Port, Tile{T, Tuple{X}}}, src::Tile{T}, ::Val{N}) where {T, P, Port, X, N} = send_objects!(fifo, src, Val(N))
# One object of the element type of the tile is sent the same way, not as bits.
@inline send!(fifo::FifoHandle{P, Port, Tile{T, Tuple{X}}}, src::Tile{T}, ::Val{1}) where {T, P, Port, X} = send_objects!(fifo, src, Val(1))
@inline function send_objects!(fifo::FifoHandle{P, Port, Tile{T, Tuple{X}}}, src::Tile{T}, ::Val{N}) where {T, P, Port, X, N}
    L = length(src)
    flat = tile_view(Tile{T, Tuple{L}}, src, 0)
    per = min(X, L)
    for q in 0:(N - 1)
        copy_elements!(acquire!(fifo), 0, flat, q * X, per)
        release!(fifo)
    end
    return nothing
end

# Send `src`, a tile of another element type than the objects of `fifo`, as
# its bits, in one object.
@inline function send!(fifo::FifoHandle{P, Port, Tile{T, Tuple{X}}}, src::Tile{S}, ::Val{1}) where {T, S, P, Port, X}
    L = length(src)
    flat = tile_view(Tile{S, Tuple{L}}, src, 0)
    from, to = 64 ÷ sizeof(S), 64 ÷ sizeof(T)
    L % from == 0 || return kernel_problem(
        "a tile of another element type than the smallest that the kernel stores is stored in vectors of 64 bytes, \
        and this one has no whole number of them: store tiles of one element type, or of a multiple of 64 bytes"
    )
    object = acquire!(fifo)
    for i in 0:(L ÷ from - 1)
        vstore!(vreinterpret(Vec{to, T}, vload(Vec{from, S}, flat, i * from + 1)), object, i * to + 1)
    end
    release!(fifo)
    return nothing
end

"""
    kernel_body!(Val(key), bid1, bid2, words, own, shared, out, pool...)

The code of the tile kernel whose [`CorePlan`](@ref) has `key`, for the grid
point with index `bid1` along the first axis and number `bid2` among the points of
all others (`nt.bid(2)` in a kernel with two axes), in the program of a core: `words` holds the header of the stage,
the handles are those of the core's streams, and `pool` the buffers of the core.
"""
@intrinsic kernel_body!(key::Val, bid1::Int, bid2::Int, words::Tile, own::FifoHandle, shared::FifoHandle, out::FifoHandle, pool::Tile...)::Nothing

# One stage of a launch on a core: the rounds of its kernel.
@inline function run_stage!(key::Val, words::Tile{Int32}, own, shared, out, pool::Vararg{Tile, P}) where {P}
    rounds = Int(words[2])
    first1, step1 = Int(words[3]), Int(words[4])
    first2, step2 = Int(words[5]), Int(words[6])
    for round in 0:(rounds - 1)
        kernel_body!(key, first1 + round * step1, first2 + round * step2, words, own, shared, out, pool...)
    end
    return nothing
end

"""
    tile_core(own, shared, out, words, pool..., Val(keys))

The program of a core of a tile design: read the header of a stage, and run the
rounds of the kernel it names, one of those whose plans have `keys`.
"""
function tile_core end

# The most buffers of its own that a core of a tile design has.
const TILE_POOL = 24

# The body of `tile_core` for kernels with `keys` and the buffers `pool`.
function tile_core_body(keys, pool)
    # A design over rows (see `row_kernel`) sends the rounds on the shared
    # stream, and its keys start with how many tiles a memory tile holds.
    # The border of the core's own stream comes first (see `launch_borders`).
    border, keys = first(keys), Base.tail(keys)
    rows = first(keys) isa Int
    held = rows ? first(keys) : 1
    rows && (keys = Base.tail(keys))
    body = Expr(:block, :(read_header!(words, own, Val($held), Val($border))))
    rows && push!(body.args, :(left = read_rounds!(words, shared)))
    push!(body.args, :(kind = words[1]))
    for (i, key) in enumerate(keys)
        stage = :(run_stage!(Val($key), words, own, shared, out, $(pool...)))
        push!(body.args, :(kind == $(Int32(i)) && $stage))
    end
    rows && push!(body.args, :(drain!(own, left)))
    push!(body.args, :(return nothing))
    return body
end

# Before the generated methods that call it: while IRON itself is precompiled,
# their code is made in the world of their definition.
unval(::Type{Val{X}}) where {X} = X

# The program takes its buffers one by one: a core's program has no tuples.
# A core of a design none of whose kernels loads a shared tile has no stream
# for them.
for n in 0:TILE_POOL
    pool = [Symbol(:pool, i) for i in 1:n]
    @eval @generated function tile_core(
            own::FifoHandle, out::FifoHandle, words::Tile{Int32}, $((:($p::Tile) for p in pool)...), keys::Val,
        )
        return :(tile_core(own, own, out, words, $($(QuoteNode(pool))...), keys))
    end
    @eval @generated function tile_core(
            own::FifoHandle, shared::FifoHandle, out::FifoHandle, words::Tile{Int32},
            $((:($p::Tile) for p in pool)...), keys::Val,
        )
        return tile_core_body(only(keys.parameters), $(QuoteNode(pool)))
    end
end

# --- emitting the operations ------------------------------------------------------------

# What the `nputile` operations of the kernel being emitted are made from.
struct TileEmission
    plan::CorePlan
    bids::NTuple{2, IR.Value}   # the index along the first axis, and the number among the points of the others
    words::IR.Value
    words_type::Type
    handles::NTuple{3, Any}
    scratch::Vector{IR.Value}   # the buffer of every scratch tile of the plan
end

"""
    pool_slots(buffers, pool) -> Vector{Int}

Which buffer of `pool` (flat tile types) each of the buffers `scratch` of a
plan is given: the largest of an element type the largest of the pool of that
type, and so on.
"""
function pool_slots(scratch::Vector{Type}, pool::Vector{Type})
    slots = zeros(Int, length(scratch))
    for T in unique(eltype.(scratch))
        wanted = sort!(Int[i for i in eachindex(scratch) if eltype(scratch[i]) === T]; by = i -> -length(scratch[i]), alg = MergeSort)
        buffers = sort!(Int[i for i in eachindex(pool) if eltype(pool[i]) === T]; by = i -> -length(pool[i]), alg = MergeSort)
        for (rank, i) in enumerate(wanted)
            (rank <= length(buffers) && length(pool[buffers[rank]]) >= length(scratch[i])) ||
                error("IRON: the buffers of a core of this tile design do not hold the tiles of one of its kernels")
            slots[i] = buffers[rank]
        end
    end
    return slots
end

"""
    core_pool(plans) -> Vector{Type}

The buffers, flat tiles, that a core needs for the tiles of every one of
`plans`, of which it runs one at a time.
"""
function core_pool(plans)
    pool = Type[]
    for T in unique(Type[eltype(S) for p in plans for S in p.buffers])
        sizes = Int[]
        for p in plans
            wanted = sort!(Int[length(S) for S in p.buffers if eltype(S) === T]; rev = true)
            for (rank, n) in enumerate(wanted)
                rank > length(sizes) ? push!(sizes, n) : (sizes[rank] = max(sizes[rank], n))
            end
        end
        append!(pool, Type[Tile{T, Tuple{n}} for n in sizes])
    end
    return pool
end

# The tile `T` and a part `V` of it that is not contiguous as matrices with the columns of the part.
function inserted_matrices(@nospecialize(V), @nospecialize(T))
    part, E = part_matrix(V, T), eltype(T)
    return Tile{E, Tuple{part.stride, length(T) ÷ part.stride}}, Tile{E, Tuple{part.size...}}
end

# The lanes of the vectors that the matrix `V` is copied with to a part of the matrix `T`: all columns of
# the part start at a multiple of that, as the part starts at a multiple of its own rows in a column.
# The core loads and stores 16 bytes and more at a time; with fewer it copies single elements, or puts
# them into the whole registers that the columns of `T` are if the part is known to start `at_top` of them (0).
function part_lanes(@nospecialize(T), @nospecialize(V); at_top::Bool = false)
    rows = gcd(first(size(T)), first(size(V)))
    L = min(rows & -rows, NPUTile.copy_lanes(eltype(T)))
    L * sizeof(eltype(T)) >= 16 && return L
    return at_top && first(size(T)) % NPUTile.register_lanes(eltype(T)) == 0 && sizeof(V) % 16 == 0 ? 0 : 1
end

# Whether the part that `op`, an `nputile.insert`, replaces starts at the first row of the matrix of
# `inserted_matrices`, whatever its index.
function starts_at_top(ir::RegionIR.IR, op::RegionIR.Op)
    dims, index = size(RegionIR.type(ir, RegionIR.result(ir, op))), RegionIR.operands(ir, op, :index)
    rows = part_matrix(RegionIR.type(ir, RegionIR.operand(ir, op, :value)), RegionIR.type(ir, RegionIR.result(ir, op))).stride
    return all(d -> prod(dims[1:(d - 1)]) >= rows || constant_operand(ir, index[d]) == 1, eachindex(index))
end

# Emit `f(arguments...)` into `block`, where an argument is a constant, or a
# pair of the type and the MLIR value of one that is not. Returns the MLIR value
# of the result, if it has one.
function emit_helper!(kc::KernelContext, block::IR.Block, @nospecialize(f), arguments...)
    given = Any[a for a in arguments if a isa Pair]
    ir = RegionIR.IR(RegionIR.JuliaInfo, Any[Nothing; Any[first(a) for a in given]])
    b = RegionIR.Builder(ir)
    parameters = RegionIR.arguments(ir, RegionIR.ROOT)[2:end]
    next = Ref(0)
    operands = Any[a isa Pair ? parameters[next[] += 1] : literal(a) for a in arguments]
    result = apply!(b, f, operands...)
    RegionIR.return!(b, literal(nothing))
    inner = KernelContext(kc, ir)
    for (parameter, a) in zip(parameters, given)
        inner.values[parameter] = last(a)
    end
    emit_block!(inner, block, RegionIR.ROOT)
    return result isa RegionIR.Value ? get(inner.values, result, nothing) : nothing
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(kernel_body!), ops)
    plan = planned_core(unval(value_type(kc, ops[1])))
    handle(o) = value_type(kc, o).instance
    pool = IR.Value[lookup!(kc, block, o) for o in ops[8:end]]
    pool_types = Type[value_type(kc, o) for o in ops[8:end]]
    slots = pool_slots(plan.buffers, pool_types)
    scratch = IR.Value[
        emit_view!(kc, block, S, pool[slots[b]], 0) for (S, b) in zip(plan.scratch, plan.buffer)
    ]
    emission = TileEmission(
        plan, (lookup!(kc, block, ops[2]), lookup!(kc, block, ops[3])), lookup!(kc, block, ops[4]), value_type(kc, ops[4]),
        (handle(ops[5]), handle(ops[6]), handle(ops[7])), scratch,
    )
    ir = plan.kernel.ir
    inner = KernelContext(kc, ir; tiles = emission)
    for (i, v) in enumerate(plan.fields)
        inner.values[v] = emit_helper!(
            kc, block, header_field, RegionIR.type(ir, v), emission.words_type => emission.words, HEADER_FIXED + i,
        )
    end
    emit_block!(inner, block, RegionIR.ROOT)
    return nothing
end

# What the operations of the tile kernel whose code `kc` is emitting are made from, or
# `nothing` for other code.
emitted_plan(kc::KernelContext) = kc.tiles::Union{Nothing, TileEmission}

# Whether `op` is not compiled for a core: see [`CorePlan`](@ref).
function tile_skipped(kc::KernelContext, op::RegionIR.Op)
    em = emitted_plan(kc)
    return em !== nothing && op in em.plan.skipped
end

# Give back the objects that are used in place until `op`.
function emit_tile_releases!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    em = emitted_plan(kc)
    em === nothing && return nothing
    for slot in get(em.plan.releases, op, ())
        emit_intrinsic!(kc, block, Nothing, release!, Any[em.handles[slot]])
    end
    return nothing
end

# Fill the new tile `op` (`nputile.tile`), whose memory is `tile`, with the
# element it is made of, if it is made of one.
function fill_tile!(kc::KernelContext, block::IR.Block, op::RegionIR.Op, tile::Pair)
    ir = kc.ir
    fill = RegionIR.operands(ir, op, :fill)
    # A product that starts its sums at zero writes all of the tile.
    (isempty(fill) || op in values(emitted_plan(kc).plan.fresh)) && return nothing
    x = only(fill)
    value = constant_operand(ir, x)
    emit_helper!(kc, block, fill!, tile, value === nothing ? RegionIR.type(ir, x) => lookup!(kc, block, x) : value)
    return nothing
end

# The index along an axis of the point with number `n` of all axes past the first. `before` is the number
# of points of the axes between the first and this one: 1 for the second axis, which then needs no division.
# `points` is the extent of this axis, or 0 for the last axis, which needs no remainder. A core divides by a function, which is shorter for 32 bits without signs than for an `Int`.
@inline function dealt_point(n::Int, before::Int, points::Int)
    along = before == 1 ? n - 1 : whole_times(n - 1, before)
    return points == 0 ? along + 1 : along - whole_times(along, points) * points + 1
end
@inline whole_times(n::Int, d::Int) = Core.Intrinsics.udiv_int(n % UInt32, d % UInt32) % Int

function emit_tile_op!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    em = emitted_plan(kc)
    em === nothing && throw(KernelError("an operation of a tile kernel outside the program of a core of a tile design"))
    ir, plan = kc.ir, em.plan
    k = RegionIR.kind(ir, op)
    acquire(slot) = emit_intrinsic!(kc, block, stream_tile(plan.streams, slot), acquire!, Any[em.handles[slot]])
    release(slot) = emit_intrinsic!(kc, block, Nothing, release!, Any[em.handles[slot]])
    if k == k"nputile.bid"
        axis = constant_operand(ir, RegionIR.operand(ir, op, :axis))
        # Without `before` and `points`, a kernel has two axes at most (see `split_dealt_axes!`).
        parts = Any[(c = constant_operand(ir, o); c === nothing ? Int => lookup!(kc, block, o) : c) for o in RegionIR.operands(ir, op, :points)]
        kc.values[RegionIR.result(ir, op)] = isempty(parts) ? em.bids[axis == 1 ? 1 : 2] :
            emit_helper!(kc, block, dealt_point, Int => em.bids[2], parts...)
    elseif k == k"nputile.load"
        how = plan.loads[op]
        v = RegionIR.result(ir, op)
        T = RegionIR.type(ir, v)
        if how.hold == 0
            kc.values[v] = emit_view!(kc, block, T, acquire(how.slot), 0)
        else
            buffer = em.scratch[how.hold]
            if in_strips(plan.streams, how.slot) && !(op in plan.strips)
                emit_helper!(kc, block, receive_strips!, T => buffer, em.handles[how.slot], Val(plan.streams.strips[how.slot]))
            else
                emit_helper!(kc, block, receive!, stored_tile(T) => buffer, em.handles[how.slot], Val(how.chunks))
            end
            kc.values[v] = buffer
        end
    elseif k == k"nputile.mac"
        v = RegionIR.result(ir, op)
        a, b, c = (RegionIR.operand(ir, op, name) for name in (:a, :b, :c))
        into = lookup!(kc, block, c)
        if op in plan.strips
            coded = RegionIR.attributes(ir, op).coded
            shift, coded = is_rounded(coded) ? coded.parameters : (nothing, coded)
            emit_helper!(
                kc, block, mac_strips!, (RegionIR.type(ir, o) => lookup!(kc, block, o) for o in (c, a, b))...,
                Val(coded === NPUTile.TransposedTile), Val(shift), Val(haskey(plan.fresh, op)),
            )
            kc.values[v] = into
            return nothing
        end
        # A part of a tile that is not contiguous is read where it is.
        part = strided_part(ir, b)
        B = part === nothing ? b : RegionIR.operand(ir, part, :tile)
        work = Pair[plan.scratch[n] => em.scratch[n] for n in plan.work[op]]
        emit_helper!(
            kc, block, mac_code!, RegionIR.type(ir, c) => into, RegionIR.type(ir, a) => lookup!(kc, block, a),
            RegionIR.type(ir, B) => lookup!(kc, block, B), work...,
            Val(RegionIR.attributes(ir, op).coded), Val(mac_rows(ir, op)), (haskey(plan.fresh, op) ? (Val(true),) : ())...,
        )
        kc.values[v] = into
    elseif k == k"nputile.extract"
        v = RegionIR.result(ir, op)
        tile = lookup!(kc, block, RegionIR.operand(ir, op, :tile))
        # One that is not contiguous is read where it is, by the product it
        # is a factor of.
        kc.values[v] = contiguous_part(ir, op) ? emit_view!(kc, block, RegionIR.type(ir, v), tile, emit_part_offset!(kc, block, op)) : tile
    elseif k == k"nputile.insert"
        v = RegionIR.result(ir, op)
        T = RegionIR.type(ir, v)
        source = lookup!(kc, block, RegionIR.operand(ir, op, :tile))
        number = get(plan.tiles, op, nothing)
        into = if number === nothing
            source
        else
            buffer = number == 0 ? emit_view!(kc, block, T, acquire(OUT_STREAM), 0) : em.scratch[number]
            emit_helper!(kc, block, copyto!, T => buffer, T => source)
            buffer
        end
        if plan.inserted[op]
            value = RegionIR.operand(ir, op, :value)
            V = RegionIR.type(ir, value)
            offset = emit_part_offset!(kc, block, op)
            if contiguous(size(V), size(T))
                emit_helper!(kc, block, copyto!, V => emit_view!(kc, block, V, into, offset), V => lookup!(kc, block, value))
            else
                # Both as matrices with the columns of the part.
                TM, VM = inserted_matrices(V, T)
                as(M, D, x) = M === D ? x : emit_view!(kc, block, M, x, 0)
                emit_helper!(
                    kc, block, copy_part!, TM => as(TM, T, into), VM => as(VM, V, lookup!(kc, block, value)),
                    offset isa Int ? offset : Int => offset, Val(part_lanes(TM, VM; at_top = starts_at_top(ir, op))),
                )
            end
        end
        kc.values[v] = into
    elseif k == k"nputile.tile" && haskey(plan.aliases, op)
        # The memory of the operand that the result is kept in.
        v = RegionIR.result(ir, op)
        kc.values[v] = lookup!(kc, block, plan.aliases[op])
        fill_tile!(kc, block, op, RegionIR.type(ir, v) => kc.values[v])
    elseif k == k"nputile.tile"
        v = RegionIR.result(ir, op)
        T = RegionIR.type(ir, v)
        number = plan.tiles[op]
        kc.values[v] = number == 0 ? emit_view!(kc, block, T, acquire(OUT_STREAM), 0) : em.scratch[number]
        fill_tile!(kc, block, op, T => kc.values[v])
    elseif k == k"nputile.move" || k == k"nputile.carry"
        v = RegionIR.result(ir, op)
        T = RegionIR.type(ir, v)
        new = lookup!(kc, block, RegionIR.operand(ir, op, :tile))
        how = get(plan.moved, op, nothing)
        if how === nothing
            kc.values[v] = new
        else
            into = lookup!(kc, block, first(how))
            last(how) && emit_helper!(kc, block, copyto!, T => into, T => new)
            kc.values[v] = into
        end
    elseif k == k"nputile.copy"
        v = RegionIR.result(ir, op)
        T = RegionIR.type(ir, v)
        source = lookup!(kc, block, RegionIR.operand(ir, op, :tile))
        number = get(plan.tiles, op, nothing)
        if number === nothing
            # The memory of its operand.
            kc.values[v] = source
        else
            buffer = number == 0 ? emit_view!(kc, block, T, acquire(OUT_STREAM), 0) : em.scratch[number]
            emit_helper!(kc, block, copyto!, T => buffer, T => source)
            kc.values[v] = buffer
        end
    elseif k == k"nputile.store"
        how = plan.stores[op]
        if how.bound
            release(OUT_STREAM)
        else
            tile = RegionIR.operand(ir, op, :tile)
            emit_helper!(kc, block, send!, em.handles[OUT_STREAM], stored_tile(value_type(kc, tile)) => lookup!(kc, block, tile), Val(how.chunks))
        end
    else
        throw(KernelError("`$k` is known when a launch starts, and is a field of the header in the code of a core"))
    end
    return nothing
end
