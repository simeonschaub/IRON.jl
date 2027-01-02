# The code of a tile kernel in a core.
#
# The core has three streams: the tiles of its own grid points (`OWN_STREAM`),
# the tiles that all cores of its column are sent (`SHARED_STREAM`), and the
# tiles it stores (`OUT_STREAM`). Each is a FIFO of flat objects of a fixed
# number of elements, a chunk. A tile is a whole number of chunks, or the first
# elements of one (`CoreStreams`).
#
# `core_plan` makes the code of a core from the analyzed kernel: the values
# that are known when a launch starts become fields of the header a core is
# sent, and every tile is given its place. A loaded tile is the object of its
# FIFO, used in place, if it is one chunk and the kernel is done with it before
# it loads the next tile of that stream; otherwise it is copied to a buffer of
# the core. A tile the kernel makes and then stores is the object of the output
# FIFO if nothing else is stored in between; otherwise it is a buffer of the
# core that the store copies. The core compiler then emits the `nputile`
# operations from that plan (`emit_tile_op!`), among the Julia code around them.
#
# A launch is a sequence of stages. A stage is one kernel for a number of rounds, and
# in a round each core computes one grid point. A core program has one or more kernels,
# and the header of a stage says which of them it runs.

# --- the streams of a core --------------------------------------------------------------

# The endpoints of the worker of a core, in order.
const OWN_STREAM, SHARED_STREAM, OUT_STREAM = 1, 2, 3
const STREAM_NAMES = ("of its own grid points", "shared by the cores of a column", "of results")

"""
    CoreStreams(eltypes, chunks)

The three streams of a core, in the order `OWN_STREAM`, `SHARED_STREAM`,
`OUT_STREAM`: the element type of each, and the elements of one of its objects.
"""
struct CoreStreams
    eltypes::NTuple{3, Type}
    chunks::NTuple{3, Int}
end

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
    objects::Int                # of the stream, that the tile takes
    hold::Int                   # the tile of `scratch` it is copied to, or 0: used in place
end

struct StorePlan
    objects::Int                # of the output stream, that the tile takes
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
is in.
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
end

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

# Whether the host computes `op`: it is arithmetic whose results are `known` when a launch
# starts, and so is everything inside it. A launch for which it throws is an error.
function host_op(ir::RegionIR.IR, op::RegionIR.Op, known)
    k = RegionIR.kind(ir, op)
    results = RegionIR.results(ir, op)
    (!isempty(results) && all(known, results)) || return false
    (is_call(ir, op) || k in (k"julia.pi", k"julia.value", k"core.if", k"nputile.size", k"nputile.num_blocks")) || return false
    return all(RegionIR.regions(ir, op)) do region
        RegionIR.kind(ir, RegionIR.terminator(ir, region)) == k"core.unreachable" && return true
        all(inner -> RegionIR.isterminator(RegionIR.kind(ir, inner)) || host_op(ir, inner, known), RegionIR.ops(ir, region))
    end
end

# The values of `ir` that are known when a launch starts and that the code of a
# core uses, and the operations that compute them, which are the host's.
function launch_values(ir::RegionIR.IR, dead::Set{RegionIR.Op})
    reader = KernelReader(ir)
    known(v) = launch_known(reader, v) && constant_operand(ir, v) === nothing
    needed, host = RegionIR.Value[], Set{RegionIR.Op}()
    function scan(region)
        for op in RegionIR.ops(ir, region)
            op in dead && continue
            if host_op(ir, op, known)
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

# Where an operation of an IR is: `position` is its number in the order they run,
# `last` the number of the last operation inside it, and `parent` the operation
# whose `region` it is in.
struct CodePlace
    position::Int
    last::Int
    parent::Union{RegionIR.Op, Nothing}
    region::RegionIR.Region
end

# The places of all operations of an IR.
struct CodeLayout
    places::Dict{RegionIR.Op, CodePlace}
end
Base.getindex(layout::CodeLayout, op::RegionIR.Op) = layout.places[op]
position_of(layout::CodeLayout, op::RegionIR.Op) = layout[op].position

function CodeLayout(ir::RegionIR.IR)
    places = Dict{RegionIR.Op, CodePlace}()
    counter = Ref(0)
    function number(region, parent)
        for op in RegionIR.ops(ir, region)
            position = (counter[] += 1)
            foreach(sub -> number(sub, op), RegionIR.regions(ir, op))
            places[op] = CodePlace(position, counter[], parent, region)
        end
        return nothing
    end
    number(RegionIR.ROOT, nothing)
    return CodeLayout(places)
end

# The operation of `region` that `op` is, or is inside of.
function top_in(layout::CodeLayout, op::RegionIR.Op, region::RegionIR.Region)
    while layout[op].region != region
        op = layout[op].parent
        op === nothing && return nothing
    end
    return op
end

is_loop(ir::RegionIR.IR, op::RegionIR.Op) = RegionIR.kind(ir, op) in (k"scf.for", k"scf.while", k"core.loop")

function inside(layout::CodeLayout, op::RegionIR.Op, owner::RegionIR.Op)
    while true
        op = layout[op].parent
        op === nothing && return false
        op == owner && return true
    end
    return
end

# The last operation of the region of `op` that one of `users` is or is inside of, or `op` if
# there are none. `nothing` if one of them is outside of that region.
function last_use(layout::CodeLayout, op::RegionIR.Op, users)
    tops = [top_in(layout, u, layout[op].region) for u in users]
    any(isnothing, tops) && return nothing
    return argmax(top -> position_of(layout, top), [op; tops])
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
        results = RegionIR.results(ir, op)
        regions = collect(RegionIR.regions(ir, op))
        if is_call(ir, op) || k == k"julia.pi" || k == k"julia.value"
            # What it returns may be any tile that it is given: a view is, and so is what `ifelse` picks.
            any(tile, results) && join!(Any[RegionIR.operands(ir, op)...; results...])
        elseif k == k"scf.for"
            body = only(regions)
            # By position, as a tile that only the loop assigns has no value before it.
            foreach(
                (values...) -> join!(values),
                RegionIR.operands(ir, op, :init), results, Iterators.drop(RegionIR.arguments(ir, body), 1), yielded(ir, body),
            )
        elseif k == k"core.if"
            # A branch that throws passes on nothing.
            foreach(region -> foreach((values...) -> join!(values), results, yielded(ir, region)), regions)
        elseif !isempty(regions)
            # Any other operation with regions may pass on any tile it is given.
            values = Any[RegionIR.operands(ir, op)...; results...]
            for region in regions
                append!(values, RegionIR.arguments(ir, region))
                append!(values, yielded(ir, region))
            end
            join!(values)
        end
    end
    return classes
end

core_plan_key(kernel::TileKernel, streams::CoreStreams) =
    hash((kernel.id, streams.eltypes, streams.chunks))

# Why `streams` do not carry the tiles of `kernel`, or `nothing`.
function stream_problem(kernel::TileKernel, streams::CoreStreams)
    kernel.axes <= 2 || return "a core computes the points of a grid of one or two axes, and the tile kernel uses axis $(kernel.axes)"
    words = streams.chunks[OWN_STREAM] * sizeof(streams.eltypes[OWN_STREAM]) / 4
    isinteger(words) || return "the header of a stage is 32-bit words, and an object of the stream $(STREAM_NAMES[OWN_STREAM]) of a core has $words of them"
    for a in kernel.accesses
        slot = access_slot(a)
        T = streams.eltypes[slot]
        bytes, object = tile_bytes(a), streams.chunks[slot] * sizeof(T)
        a.eltype === T || (bytes % 64 == 0 && bytes <= object) ||
            return "the $(a.kind) at $(a.line) moves tiles of $(a.eltype) on the stream $(STREAM_NAMES[slot]) of a core, \
            which carries $T in objects of $object bytes: a tile of another element type moves as its bits, in one \
            object and in vectors of 64 bytes, and this one has $bytes bytes"
        (bytes % object == 0 || bytes < object) ||
            return "the $(a.kind) at $(a.line) moves tiles of $bytes bytes on a stream whose objects have \
            $object: a tile is a whole number of objects, or a part of one"
    end
    return nothing
end

# The tiles of a kernel while the code of a core for it is planned: `layout` says where the
# operations are, `classes` which tiles may be one, and `skipped` has the operations that
# are not compiled.
struct KernelTiles
    kernel::TileKernel
    layout::CodeLayout
    classes::TileClasses
    skipped::Set{RegionIR.Op}
end

class_of!(t::KernelTiles, v::RegionIR.Value) = class_of!(t.classes, v)

"""
    core_plan(kernel, streams) -> CorePlan

The code of the analyzed `kernel` for a core whose streams are `streams`, and
where each of its tiles is.
"""
function core_plan(kernel::TileKernel, streams::CoreStreams)
    problem = stream_problem(kernel, streams)
    problem === nothing || kernel_error(problem)
    fields, skipped = launch_fields(kernel)
    t = KernelTiles(kernel, CodeLayout(kernel.ir), TileClasses(kernel.ir), skipped)
    by_class = class_uses(t)
    # The tiles that the core has memory of its own for, and where in the code each is in use.
    scratch, spans = Type[], UnitRange{Int}[]
    loads, releases = plan_loads!(scratch, spans, t, streams, by_class)
    tiles, stores = plan_tiles!(scratch, spans, t, streams, by_class)
    buffer, buffers = shared_buffers(scratch, spans)
    key = core_plan_key(kernel, streams)
    plan = CorePlan(key, kernel, streams, fields, skipped, loads, tiles, stores, releases, scratch, buffer, buffers)
    CORE_PLANS[plan.key] = plan
    return plan
end

# The values of `kernel` that a core is sent when a launch starts, and the operations that are
# not compiled.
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

# Whether `op` makes a tile of the core's own.
makes_tile(t::KernelTiles, op::RegionIR.Op) = RegionIR.kind(t.kernel.ir, op) == k"nputile.tile"

# What every class of tiles has: the loads and new tiles in it (`roots`), the
# operations that use it (`users`), and the loops that carry it around (`carriers`).
function class_uses(t::KernelTiles)
    ir = t.kernel.ir
    roots = Dict{RegionIR.Value, Vector{RegionIR.Op}}()
    users = Dict{RegionIR.Value, Vector{RegionIR.Op}}()
    carriers = Dict{RegionIR.Value, Vector{RegionIR.Op}}()
    note!(list, v, op) = push!(get!(() -> RegionIR.Op[], list, class_of!(t, v)), op)
    RegionIR.walk(ir) do op
        op in t.skipped && return
        k = RegionIR.kind(ir, op)
        (k == k"nputile.load" || makes_tile(t, op)) && note!(roots, RegionIR.result(ir, op), op)
        for o in RegionIR.operands(ir, op)
            (o isa RegionIR.Value && is_tile_type(RegionIR.type(ir, o))) && note!(users, o, op)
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
    by = op -> position_of(t.layout, op),
)

# Give the tile that `op` makes memory of its own, and return its number in `scratch`.
function own_tile!(scratch::Vector{Type}, spans::Vector{UnitRange{Int}}, t::KernelTiles, by_class, op::RegionIR.Op)
    v = RegionIR.result(t.kernel.ir, op)
    push!(scratch, RegionIR.type(t.kernel.ir, v))
    push!(spans, tile_span(t.layout, op, class_of!(t, v), by_class.roots, by_class.users, by_class.carriers))
    return length(scratch)
end

# Where each tile that is loaded is: in the object of its stream if that is not needed for the
# next load before the last use of the tile, and copied out of it otherwise. Also after which
# operations the objects that are used in place are given back.
function plan_loads!(scratch::Vector{Type}, spans::Vector{UnitRange{Int}}, t::KernelTiles, streams::CoreStreams, by_class)
    ir, layout = t.kernel.ir, t.layout
    stream_loads = [stream_ops(t, :load, slot) for slot in (OWN_STREAM, SHARED_STREAM)]
    loads = Dict{RegionIR.Op, LoadPlan}()
    releases = Dict{RegionIR.Op, Vector{Int}}()
    for a in t.kernel.accesses
        a.kind === :load || continue
        op, slot = a.op, access_slot(a)
        check_carried(t, by_class, op)
        c = class_of!(t, RegionIR.result(ir, op))
        objects = cld(tile_bytes(a), streams.chunks[slot] * sizeof(a.eltype))
        # A loop that uses the tile does so until it ends.
        after = last_use(layout, op, get(by_class.users, c, RegionIR.Op[]))
        # It is given back after that operation, so not if that ends the region.
        given_back = after !== nothing && !RegionIR.isterminator(RegionIR.kind(ir, after))
        next_load_first = given_back &&
            any(other -> position_of(layout, op) < position_of(layout, other) <= layout[after].last, stream_loads[slot])
        only_root = length(by_class.roots[c]) == 1
        # A tile of another element type than its stream's is copied as its bits.
        in_place = objects == 1 && a.eltype === streams.eltypes[slot] && only_root && given_back && !next_load_first
        in_place && push!(get!(() -> Int[], releases, after), slot)
        loads[op] = LoadPlan(slot, objects, in_place ? 0 : own_tile!(scratch, spans, t, by_class, op))
    end
    return loads, releases
end

# Where each tile that the kernel makes is: 0 for the object of the output stream that it is
# stored in, or its number in `scratch`. Also how each store moves its tile.
function plan_tiles!(scratch::Vector{Type}, spans::Vector{UnitRange{Int}}, t::KernelTiles, streams::CoreStreams, by_class)
    ir = t.kernel.ir
    tiles = Dict{RegionIR.Op, Int}()
    out_stores = stream_ops(t, :store, OUT_STREAM)
    bound = Set{RegionIR.Op}()
    RegionIR.walk(ir) do op
        (!(op in t.skipped) && makes_tile(t, op)) || return
        check_carried(t, by_class, op)
        store = direct_store(t, streams, by_class, out_stores, op)
        store === nothing || push!(bound, store)
        tiles[op] = store === nothing ? own_tile!(scratch, spans, t, by_class, op) : 0
    end
    object = streams.chunks[OUT_STREAM] * sizeof(streams.eltypes[OUT_STREAM])
    stores = Dict{RegionIR.Op, StorePlan}(
        a.op => StorePlan(cld(tile_bytes(a), object), a.op in bound) for a in t.kernel.accesses
            if a.kind === :store
    )
    return tiles, stores
end

# Throw an error if a loop passes on the tile that `op` loads or makes inside of it: the next
# iteration would load or make another in the same memory while this one may be in use.
function check_carried(t::KernelTiles, by_class, op::RegionIR.Op)
    ir = t.kernel.ir
    c = class_of!(t, RegionIR.result(ir, op))
    loops = RegionIR.Op[loop for loop in get(by_class.carriers, c, RegionIR.Op[]) if inside(t.layout, op, loop)]
    isempty(loops) && return nothing
    throw(
        KernelError(
            "the tile $(makes_tile(t, op) ? "made" : "loaded") at $(kernel_line(ir, op)) is kept for the next \
            iteration of the loop at $(kernel_line(ir, first(loops))) or for what follows it. Load or make \
            the tile that the loop keeps before it, and change that in the loop, with `kept .= t` for a new tile `t`"
        )
    )
end

# The store whose object of the output stream the tile made by `op` can be made in, or
# `nothing`.
function direct_store(t::KernelTiles, streams::CoreStreams, by_class, out_stores::Vector{RegionIR.Op}, op::RegionIR.Op)
    ir, layout = t.kernel.ir, t.layout
    c = class_of!(t, RegionIR.result(ir, op))
    stored(s) = (v = RegionIR.operand(ir, s, :tile); v isa RegionIR.Value && class_of!(t, v) == c)
    stores = filter(stored, out_stores)
    # The tile has one store and no other tile may be in its place.
    (length(stores) == 1 && length(by_class.roots[c]) == 1) || return nothing
    s = only(stores)
    # The store runs as often as the tile is made, and comes after all other uses.
    last_use(layout, op, by_class.users[c]) == s || return nothing
    # No other store takes an object in between.
    any(other -> position_of(layout, op) < position_of(layout, other) < position_of(layout, s), out_stores) && return nothing
    # One object of the stream holds the tile, all of which is stored.
    T, S = RegionIR.type(ir, RegionIR.result(ir, op)), RegionIR.type(ir, RegionIR.operand(ir, s, :tile))
    fits = eltype(T) === streams.eltypes[OUT_STREAM] && length(T) == length(S) <= streams.chunks[OUT_STREAM]
    return fits ? s : nothing
end

# The positions in the code from which to which the memory of the tile made at
# `op`, of the class `c`, is in use: from where it or another tile of its class
# is made until the last use, a use in a loop that the tile is made outside of
# until the loop ends, and all of a loop that carries it.
function tile_span(layout::CodeLayout, op::RegionIR.Op, c, roots, users, carriers)
    first, last = position_of(layout, op), layout[op].last
    function reach!(u)
        first = min(first, position_of(layout, u))
        last = max(last, layout[u].last)
        outer = layout[u].parent
        while outer !== nothing
            # The use is made again in every iteration of a loop the tile is made before.
            if !inside(layout, op, outer) && outer != op
                first, last = min(first, position_of(layout, outer)), max(last, layout[outer].last)
            end
            outer = layout[outer].parent
        end
        return nothing
    end
    foreach(reach!, get(roots, c, RegionIR.Op[]))
    foreach(reach!, get(users, c, RegionIR.Op[]))
    for loop in get(carriers, c, RegionIR.Op[])
        first, last = min(first, position_of(layout, loop)), max(last, layout[loop].last)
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

# The plans of the cores, by key. The program of a core is compiled for the types of its
# arguments, so it names the kernels it runs by keys, `Val(keys)`, and the compiler finds
# their plans here.
const CORE_PLANS = SessionCache{UInt, CorePlan}()

planned_core(key::UInt) = CORE_PLANS[key]

# --- the program of a core ---------------------------------------------------------------

# The words of a header that every stage has, ahead of its fields: the position
# of its kernel among those of the core program, the rounds of the core, and for the
# first axis of a grid, and for the others together, the index of the core's grid
# point in its first round and what it grows by in a round.
const HEADER_FIXED = 6

"""
    read_word(object, i) -> Int32

Word `i` of an object of a stream as 32 bits, the low elements first.
"""
@inline function read_word(h::Tile{T, Tuple{X}}, i::Int) where {T, X}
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

# The objects of a stream of `T` in chunks of `X` that a header of `words` words takes.
header_objects(::Type{T}, X::Int, words::Int) where {T} = cld(4 * words, X * sizeof(T))

# Read the header of a stage, which is the next objects of `own`, into `words`.
@inline function read_header!(words::Tile{Int32, Tuple{W}}, own::FifoHandle{P, Port, Tile{T, Tuple{X}}}) where {W, P, Port, T, X}
    per = X * sizeof(T) ÷ 4                     # the words in an object
    for o in 0:(header_objects(T, X, W) - 1)
        h = acquire!(own)
        for w in 1:min(per, W - o * per)
            words[o * per + w] = read_word(h, w)
        end
        release!(own)
    end
    return nothing
end

# A value of the tile kernel `f` that is known at launch is one 32-bit word of the
# header: the host writes it with `field_word(T, x, f)`, and the core reads word
# `index` as a `T` with `header_field`. A float is sent as its bits, and an integer
# as its value.
field_word(::Type{Float32}, x::Float32, f) = reinterpret(Int32, x)
field_word(::Type{UInt32}, x::UInt32, f) = x % Int32
function field_word(::Type{T}, x::T, f) where {T <: Integer}
    typemin(Int32) <= x <= typemax(Int32) ||
        throw(KernelError("a value of the tile kernel `$f` that is known at launch is $x: a core is sent 32-bit integers"))
    return Int32(x)
end

@inline header_field(::Type{Float32}, words::Tile{Int32}, index::Int) = reinterpret(Float32, words[index])
@inline header_field(::Type{Bool}, words::Tile{Int32}, index::Int) = words[index] != Int32(0)
@inline header_field(::Type{T}, words::Tile{Int32}, index::Int) where {T <: Integer} = words[index] % T

# Copy `bytes` bytes, a multiple of 64, between flat tiles of two element types.
@inline function copy_bits!(dest::Tile{T}, src::Tile{S}, bytes::Int) where {T, S}
    to, from = 64 ÷ sizeof(T), 64 ÷ sizeof(S)
    for i in 0:(bytes ÷ 64 - 1)
        vstore!(vreinterpret(Vec{to, T}, vload(Vec{from, S}, src, i * from + 1)), dest, i * to + 1)
    end
    return nothing
end

# Copy the next `N` objects of `fifo` to `dest`: a tile of as many elements, or
# of the first elements of one object.
@inline function receive!(dest::Tile{T}, fifo::FifoHandle{P, Port, Tile{T, Tuple{X}}}, ::Val{N}) where {T, P, Port, X, N}
    L = length(dest)
    flat = tile_view(dest, 0, (L,))
    per = min(X, L)
    for q in 0:(N - 1)
        copy_elements!(flat, q * X, acquire!(fifo), 0, per)
        release!(fifo)
    end
    return nothing
end

# A tile of another element type than that of `fifo` is one object.
@inline function receive!(dest::Tile{S}, fifo::FifoHandle{P, Port, Tile{T, Tuple{X}}}, ::Val) where {S, T, P, Port, X}
    copy_bits!(tile_view(dest, 0, (length(dest),)), acquire!(fifo), length(dest) * sizeof(S))
    release!(fifo)
    return nothing
end

# Send `src` as `N` objects of `fifo`, as `receive!` takes a tile.
@inline function send!(fifo::FifoHandle{P, Port, Tile{T, Tuple{X}}}, src::Tile{T}, ::Val{N}) where {T, P, Port, X, N}
    L = length(src)
    flat = tile_view(src, 0, (L,))
    per = min(X, L)
    for q in 0:(N - 1)
        copy_elements!(acquire!(fifo), 0, flat, q * X, per)
        release!(fifo)
    end
    return nothing
end

# A tile of another element type than that of `fifo` is one object.
@inline function send!(fifo::FifoHandle{P, Port, Tile{T, Tuple{X}}}, src::Tile{S}, ::Val) where {T, S, P, Port, X}
    copy_bits!(acquire!(fifo), tile_view(src, 0, (length(src),)), length(src) * sizeof(S))
    release!(fifo)
    return nothing
end

"""
    kernel_body!(Val(key), bid1, bid2, words, own, shared, out, pool...)

The code of the tile kernel whose [`CorePlan`](@ref) has `key`, for the grid
point with index `bid1` along the first axis and number `bid2` among the points of
all others ([`nt.bid`](@ref)`(2)` in a kernel with two axes), in the program of a core:
`words` holds the header of the stage, the handles are those of the core's streams, and `pool`
the buffers of the core.
"""
@intrinsic kernel_body!(key::Val, bid1::Int32, bid2::Int32, words::Tile, own::FifoHandle, shared::FifoHandle, out::FifoHandle, pool::Tile...)::Nothing

# One stage of a launch on a core: the rounds of its kernel.
@inline function run_stage!(key::Val, words::Tile{Int32}, own, shared, out, pool::Vararg{Tile, P}) where {P}
    rounds = Int(words[2])
    first1, step1 = words[3], words[4]
    first2, step2 = words[5], words[6]
    for round in 0:(rounds - 1)
        n = round % Int32
        kernel_body!(key, first1 + n * step1, first2 + n * step2, words, own, shared, out, pool...)
    end
    return nothing
end

"""
    tile_core(own, shared, out, words, pool..., Val(keys))

The program of a core: read the header of a stage, and run the
rounds of the kernel it names, one of those whose plans have `keys`.
"""
function tile_core end

# The most buffers of its own that a core has.
const TILE_POOL = 24

# The body of `tile_core` for kernels with `keys` and the buffers `pool`.
function tile_core_body(keys, pool)
    body = Expr(:block, :(read_header!(words, own)), :(kind = words[1]))
    for (i, key) in enumerate(keys)
        stage = :(run_stage!(Val($key), words, own, shared, out, $(pool...)))
        push!(body.args, :(kind == $(Int32(i)) && $stage))
    end
    push!(body.args, :(return nothing))
    return body
end

# The program takes its buffers one by one: a core's program has no tuples.
# A core none of whose kernels loads a shared tile has no stream for them.
for n in 0:TILE_POOL
    pool = [Symbol(:pool, i) for i in 1:n]
    @eval @inline tile_core(own::FifoHandle, out::FifoHandle, words::Tile{Int32}, $((:($p::Tile) for p in pool)...), keys::Val) =
        tile_core(own, own, out, words, $(pool...), keys)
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

Which buffer of `pool` (flat tile types) each of the `buffers` of a plan is
given: the largest of an element type the largest of the pool of that type, and
so on.
"""
function pool_slots(buffers::Vector{Type}, pool::Vector{Type})
    slots = zeros(Int, length(buffers))
    largest_first(types, T) =
        sort!(Int[i for i in eachindex(types) if eltype(types[i]) === T]; by = i -> -length(types[i]), alg = MergeSort)
    for T in unique(eltype.(buffers))
        given = largest_first(pool, T)
        for (rank, i) in enumerate(largest_first(buffers, T))
            (rank <= length(given) && length(pool[given[rank]]) >= length(buffers[i])) ||
                error("IRON: the buffers of this core program do not hold the tiles of one of its kernels")
            slots[i] = given[rank]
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
    plan = planned_core(unval(value_type(kc, ops[1]).instance))
    own, shared, out = (value_type(kc, o).instance for o in ops[5:7])
    pool = IR.Value[lookup!(kc, block, o) for o in ops[8:end]]
    pool_types = Type[value_type(kc, o) for o in ops[8:end]]
    shared_load = any(l -> l.slot == SHARED_STREAM, values(plan.loads))
    (shared_load && shared === own) &&
        error("IRON: a kernel of this core program loads a tile that the cores of a column share, and the core has no stream for it")
    slots = pool_slots(plan.buffers, pool_types)
    scratch = IR.Value[
        emit_view!(kc, block, S, pool[slots[b]], 0) for (S, b) in zip(plan.scratch, plan.buffer)
    ]
    emission = TileEmission(
        plan, (lookup!(kc, block, ops[2]), lookup!(kc, block, ops[3])), lookup!(kc, block, ops[4]), value_type(kc, ops[4]),
        (own, shared, out), scratch,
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
    isempty(fill) && return nothing
    x = only(fill)
    value = constant_operand(ir, x)
    emit_helper!(kc, block, fill!, tile, value === nothing ? RegionIR.type(ir, x) => lookup!(kc, block, x) : value)
    return nothing
end

# The next object of the stream `slot` of the core. One that a tile is loaded in is given back
# after the last use of the tile (`releases` of [`CorePlan`](@ref)), and one that a tile is made
# in at the store of the tile.
emit_acquire!(kc::KernelContext, block::IR.Block, em::TileEmission, slot::Int) =
    emit_intrinsic!(kc, block, stream_tile(em.plan.streams, slot), acquire!, Any[em.handles[slot]])

# The memory that the plan gives the tile that `op` makes: the object of the output stream
# that it is stored in, or a buffer of the core.
function emit_tile_memory!(kc::KernelContext, block::IR.Block, em::TileEmission, op::RegionIR.Op)
    number = em.plan.tiles[op]
    number == 0 || return em.scratch[number]
    return emit_view!(kc, block, RegionIR.type(kc.ir, RegionIR.result(kc.ir, op)), emit_acquire!(kc, block, em, OUT_STREAM), 0)
end

"""
    emit_tile_op!(kc, block, op)

Emit `op`, one of the operations of a tile kernel, into `block`. Its tiles are
where the [`CorePlan`](@ref) of the kernel has them.
"""
function emit_tile_op!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    em = emitted_plan(kc)
    em === nothing && throw(KernelError("an operation of a tile kernel outside the program of a core"))
    k = RegionIR.kind(kc.ir, op)
    if k == k"nputile.bid"
        emit_bid!(kc, block, em, op)
    elseif k == k"nputile.load"
        emit_load!(kc, block, em, op)
    elseif k == k"nputile.store"
        emit_store!(kc, block, em, op)
    elseif k == k"nputile.tile"
        emit_new_tile!(kc, block, em, op)
    else
        error("IRON: the host computes a `$k`, and the plan of this core does not say so")
    end
    return nothing
end

function emit_bid!(kc::KernelContext, block::IR.Block, em::TileEmission, op::RegionIR.Op)
    axis = constant_operand(kc.ir, RegionIR.operand(kc.ir, op, :axis))
    kc.values[RegionIR.result(kc.ir, op)] = em.bids[axis]
    return nothing
end

function emit_load!(kc::KernelContext, block::IR.Block, em::TileEmission, op::RegionIR.Op)
    how = em.plan.loads[op]
    v = RegionIR.result(kc.ir, op)
    T = RegionIR.type(kc.ir, v)
    if how.hold == 0
        kc.values[v] = emit_view!(kc, block, T, emit_acquire!(kc, block, em, how.slot), 0)
        return nothing
    end
    kc.values[v] = em.scratch[how.hold]
    emit_helper!(kc, block, receive!, T => kc.values[v], em.handles[how.slot], Val(how.objects))
    return nothing
end

function emit_store!(kc::KernelContext, block::IR.Block, em::TileEmission, op::RegionIR.Op)
    how, out = em.plan.stores[op], em.handles[OUT_STREAM]
    if how.bound
        emit_intrinsic!(kc, block, Nothing, release!, Any[out])
    else
        tile = RegionIR.operand(kc.ir, op, :tile)
        emit_helper!(kc, block, send!, out, value_type(kc, tile) => lookup!(kc, block, tile), Val(how.objects))
    end
    return nothing
end

function emit_new_tile!(kc::KernelContext, block::IR.Block, em::TileEmission, op::RegionIR.Op)
    v = RegionIR.result(kc.ir, op)
    kc.values[v] = emit_tile_memory!(kc, block, em, op)
    fill_tile!(kc, block, op, RegionIR.type(kc.ir, v) => kc.values[v])
    return nothing
end
