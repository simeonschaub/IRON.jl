# The design that runs tile kernels on all cores of an NPU2, and the transfers of a launch on it.
#
# Each column of the array has three streams, which pass its memory tile. The host sends the
# tiles of the cores' own grid points in objects of four chunks, which the memory tile deals to
# the four cores. It sends the tiles that do not depend on the core once, and the memory tile
# passes them to all four. The results of the cores are joined into objects of four chunks.
#
# One design runs its kernels on grids and arrays of any size. A launch sends each core a header,
# on the stream of its own tiles, which says what the core computes, and has a runtime sequence
# of its own, which comes from the indices of the kernel's loads and stores.

# --- the memory of a core ---------------------------------------------------------------

# The least stack of a core, and the bytes that are left for the constants in its compiled code.
const TILE_STACK = 2048
const TILE_CORE_DATA = 256

"""
    design_streams(kernels) -> CoreStreams

The streams of the cores of a design that runs `kernels`. An object of a stream has the size of
the largest tile on it. Its elements are those of the narrowest tiles, and a tile of another
element type moves as its bits.
"""
function design_streams(kernels::Vector{TileKernel})
    accesses = TileAccess[a for kernel in kernels for a in kernel.accesses]
    # Without a tile a stream still has objects, as the header of a stage is on a core's own.
    streams = map((OWN_STREAM, SHARED_STREAM, OUT_STREAM)) do slot
        moved = filter(a -> access_slot(a) == slot, accesses)
        isempty(moved) && return Int32, 16
        T = argmin(sizeof, map(a -> a.eltype, moved))
        return T, cld(maximum(tile_bytes, moved), sizeof(T))
    end
    return CoreStreams(map(first, streams), map(last, streams))
end

"""
    TileDesign(kernels)

The design that runs the analyzed `kernels`. The position of a kernel in `plans` is its kind, which
a header names. A core has headers of `words` words, the buffers `pool`, and up to `most_stack`
bytes of stack. It has `results` objects on its stream of results: two, so that it
computes the next tile while one is sent, or one where its memory has no room for two.
"""
struct TileDesign
    plans::Vector{CorePlan}
    streams::CoreStreams
    shared::Bool                # whether a kernel loads tiles that the cores of a column share
    words::Int
    pool::Vector{Type}
    most_stack::Int
    results::Int
end

# The bytes of an object of the stream `slot` on a core.
chunk_bytes(s::CoreStreams, slot::Int) = s.chunks[slot] * sizeof(s.eltypes[slot])

function TileDesign(kernels::Vector{TileKernel})
    isempty(kernels) && error("IRON: a tile design runs at least one kernel")
    streams = design_streams(kernels)
    for slot in 1:3
        chunk_bytes(streams, slot) % 4 == 0 || kernel_error(
            "the largest tile on the stream $(STREAM_NAMES[slot]) of a core has $(streams.chunks[slot]) elements \
            of $(latest_string(streams.eltypes[slot])), which is not a whole number of 32-bit words"
        )
    end
    plans = CorePlan[core_plan(kernel, streams) for kernel in kernels]
    pool = core_pool(plans)
    length(pool) <= TILE_POOL ||
        kernel_error("the kernels of this design keep $(length(pool)) tiles at once in a core, which has at most $TILE_POOL")
    shared = any(k -> any(a -> access_slot(a) == SHARED_STREAM, k.accesses), kernels)
    words = HEADER_FIXED + maximum(p -> length(p.fields), plans)
    # Every buffer starts at a multiple of 64 bytes.
    aligned(bytes) = cld(bytes, 64) * 64
    object(slot) = aligned(chunk_bytes(streams, slot))
    operands = 2 * object(OWN_STREAM) + (shared ? 2 * object(SHARED_STREAM) : 0)
    kept = sum(T -> aligned(sizeof(eltype(T)) * length(T)), pool; init = 0)
    least = operands + object(OUT_STREAM) + kept + aligned(4 * words) + TILE_STACK + TILE_CORE_DATA
    least <= CORE_MEMORY || kernel_error(
        "a core of this design needs $least bytes of its $CORE_MEMORY: $operands for two objects on each stream \
        of tiles that it loads, $(object(OUT_STREAM)) for one of results, $kept for the tiles that its kernels \
        keep, and the rest for a header, constants and $TILE_STACK bytes of stack. Use smaller tiles"
    )
    results = least + object(OUT_STREAM) <= CORE_MEMORY ? 2 : 1
    used = least + (results - 1) * object(OUT_STREAM)
    return TileDesign(plans, streams, shared, words, pool, TILE_STACK + (CORE_MEMORY - used) ÷ 64 * 64, results)
end

# The stack that the cores of `design` are built with first: one of the four banks of a core's
# memory. A core loads twice in one cycle only from different banks, and a larger stack leaves
# fewer banks for the tiles.
bank_stack(design::TileDesign) = min(design.most_stack, CORE_MEMORY ÷ 4)

# --- the program ------------------------------------------------------------------------

# The host buffer of a launch that has the headers, and what fills up a tile to an object. The
# arrays of the launch are those before it.
const TILE_HEADER_BUFFER = HOST_BUFFERS

# The workers and links of `design`, whose cores have `stack` bytes of stack, in a new runtime.
# Also the FIFOs of the host, one of each kind for a column. With shared tiles they take all DMA channels
# of a memory tile.
function tile_runtime(design::TileDesign, stack::Int)
    s, rt = design.streams, Runtime()
    column(slot, n) = Tile{s.eltypes[slot], Tuple{n * s.chunks[slot]}}
    fifos(slot, name, n = 1) = [ObjectFifo{column(slot, n)}("$name$c") for c in 1:CORE_COLUMNS]
    own_in = fifos(OWN_STREAM, "own_in", CORE_ROWS)
    shared_in, shared = fifos(SHARED_STREAM, "shared_in"), fifos(SHARED_STREAM, "shared")
    out_out = fifos(OUT_STREAM, "out_out", CORE_ROWS)
    keys = Val(Tuple(p.key for p in design.plans))
    for c in 1:CORE_COLUMNS
        own = [ObjectFifo{column(OWN_STREAM, 1)}("own$(r)_$c") for r in 1:CORE_ROWS]
        out = [ObjectFifo{column(OUT_STREAM, 1)}("out$(r)_$c"; depth = design.results) for r in 1:CORE_ROWS]
        for r in 1:CORE_ROWS
            loads = design.shared ? [consumer(own[r]), consumer(shared[c])] : [consumer(own[r])]
            worker = Worker(
                tile_core, [loads; producer(out[r])], keys; manual = true, tile = (c - 1, r + 1),
                scratch = (Tile{Int32, Tuple{design.words}}, design.pool...), stack_size = stack,
            )
            start!(rt, worker)
        end
        link!(rt, own_in[c] => own; col = c - 1)
        design.shared && link!(rt, shared_in[c] => shared[c]; col = c - 1)
        link!(rt, out => out_out[c]; col = c - 1)
    end
    return rt, (own_in, shared_in, out_out)
end

"""
    canonical_program(design; stack = bank_stack(design)) -> Program

The program that `design` is compiled from. Its runtime sequence has one transfer on every FIFO of
the host and is never run: a launch has its own (see [`launch_program`](@ref)).
"""
function canonical_program(design::TileDesign; stack::Int = bank_stack(design))
    rt, (own_in, shared_in, out_out) = tile_runtime(design, stack)
    for c in 1:CORE_COLUMNS
        fill!(rt, producer(own_in[c]), OWN_STREAM; wait = true)
        design.shared && fill!(rt, producer(shared_in[c]), SHARED_STREAM; wait = true)
        drain!(rt, consumer(out_out[c]), OUT_STREAM)
    end
    argtypes = fill!(Vector{Type}(undef, HOST_BUFFERS), tiletype(own_in[1]))
    argtypes[SHARED_STREAM], argtypes[OUT_STREAM] = tiletype(shared_in[1]), tiletype(out_out[1])
    return Program(npu2, rt, argtypes)
end

# --- how a grid is dealt to the columns -------------------------------------------------

"""
    ColumnRounds

The part of a grid that the cores of `column` compute, in `count` rounds of a point for each.
In round `t`, from 0, core `r` has point `base + r + 4t` of a grid with one axis, and point
`(r, base + 1 + t)` of a grid with two.
"""
struct ColumnRounds
    column::Int
    base::Int
    count::Int
end

"""
    column_rounds(grid) -> Vector{ColumnRounds}

How the points of `grid` are dealt to the columns: neighboring rounds to each, as evenly as
possible. Where the points of a single axis are not a multiple of four, the last
column starts at a point that the one before it has too. Both store the same there.
"""
function column_rounds(grid::Dims)
    length(grid) == 1 || first(grid) == CORE_ROWS || kernel_error(
        "the first axis of a grid of two axes has $CORE_ROWS points, one for each core of a column; the grid $grid has $(first(grid))"
    )
    first(grid) >= CORE_ROWS || kernel_error("the first axis of a grid has at least $CORE_ROWS points; the grid $grid has $(first(grid))")
    total = length(grid) == 1 ? cld(grid[1], CORE_ROWS) : grid[2]
    columns, dealt = min(CORE_COLUMNS, total), ColumnRounds[]
    given = 0
    for c in 1:columns
        n = total ÷ columns + (c <= total % columns)
        base = length(grid) == 1 ? min(CORE_ROWS * given, grid[1] - CORE_ROWS * n) : given
        push!(dealt, ColumnRounds(c, base, n))
        given += n
    end
    return dealt
end

# The grid point of core `r` in round `t` of a column with `rounds`.
function round_point(grid::Dims, rounds::ColumnRounds, r::Int, t::Int)
    length(grid) == 1 && return Dict{IndexVariable, Int}(GridAxis(1) => rounds.base + r + CORE_ROWS * t)
    return Dict{IndexVariable, Int}(GridAxis(1) => r, GridAxis(2) => rounds.base + 1 + t)
end

# --- the tiles on a stream --------------------------------------------------------------

"""
    StageLaunch(kind, plan, buffers, offsets)

One stage of a launch: the kernel of kind `kind` of a design, and the `plan` of what it moves.
`buffers` gives the host buffer that each array argument is in, and `offsets` the element of
the buffer that it starts at.
"""
struct StageLaunch
    kind::Int
    plan::LaunchPlan
    buffers::Dict{Int, Int}
    offsets::Dict{Int, Int}
end

# What the transfers of a column for one stage are made from. `lengths` has the elements of each host
# buffer, those after the array that is in it too: they may fill up the last tiles of the array. What
# else fills up a tile starts at element `filler` of the header buffer.
struct ColumnContext
    design::TileDesign
    stage::StageLaunch
    rounds::ColumnRounds
    lengths::Vector{Int}
    filler::Int
end

# The loads or stores of `nodes` on the stream `slot` that a launch makes, without the branches and
# loops that it does not run.
function stream_nodes(plan::LaunchPlan, slot::Int, nodes)
    found = Any[]
    for node in nodes
        if node isa TileAccess
            access_slot(node) == slot && push!(found, node)
        elseif node isa BranchNode
            append!(found, stream_nodes(plan, slot, launch_value(plan.values, node.condition) ? node.yes : node.no))
        elseif plan.trips[node.loop] > 0
            body = stream_nodes(plan, slot, node.body)
            isempty(body) || push!(found, LoopNode(node.loop, body))
        end
    end
    return found
end

# The rounds of a column, as a loop around the kernel.
const ROUND = 0

# How often `loop` runs for a column.
iterations(ctx::ColumnContext, loop::Int) = loop == ROUND ? ctx.rounds.count : ctx.stage.plan.trips[loop]

# How many elements the tile of `m` is further on in the next iteration of `loop`.
function loop_stride(ctx::ColumnContext, m::TileMapping, loop::Int)
    loop == ROUND || return tile_stride(m, LoopCounter(loop))
    return length(ctx.stage.plan.grid) == 1 ? CORE_ROWS * tile_stride(m, GridAxis(1)) : tile_stride(m, GridAxis(2))
end

# Merge the dimensions of a pattern, the outermost first, where one continues the next one inside it.
function merged_dims(dims::Vector{Tuple{Int, Int}})
    merged = Tuple{Int, Int}[]
    for (extent, stride) in Iterators.reverse(dims)
        extent == 1 && continue
        if !isempty(merged) && stride == merged[end][1] * merged[end][2]
            merged[end] = (merged[end][1] * extent, merged[end][2])
        else
            push!(merged, (extent, stride))
        end
    end
    isempty(merged) && push!(merged, (1, 1))
    return reverse!(merged)
end

"""
    access_parts(ctx, slot, access, values, loops = Int[]) -> Union{Vector, Nothing}

The parts of a transfer on the stream `slot`, each a host buffer and an [`AccessPattern`](@ref), that move the
tiles of `access` for the cores of a column: in all iterations of the `loops` around it, the
outermost first, with the grid point of the first core and the other loop counters
at `values`. `nothing` if one pattern does not move the tiles of all those iterations.
"""
function access_parts(ctx::ColumnContext, slot::Int, a::TileAccess, values::Dict{IndexVariable, Int}, loops::Vector{Int} = Int[])
    m = only(m for m in ctx.stage.plan.mappings if m.access === a)
    T, len, buffer = a.eltype, prod(a.shape), ctx.stage.buffers[a.arg]
    # The elements of the array in an object.
    X = chunk_bytes(ctx.design.streams, slot) ÷ sizeof(T)
    outer = Tuple{Int, Int}[(iterations(ctx, l), loop_stride(ctx, m, l)) for l in loops if iterations(ctx, l) > 1]
    all(((_, stride),) -> stride >= 1, outer) || return nothing
    origin = ctx.stage.offsets[a.arg] + tile_origin(m, merge(values, Dict{IndexVariable, Int}(LoopCounter(l) => 0 for l in loops)))
    strides = cumprod([1; m.padded[1:(end - 1)]...])
    tile = Tuple{Int, Int}[(a.shape[d], strides[d]) for d in length(a.shape):-1:1]
    # Where the tile of each core starts after that of the first. A pattern has no steps back.
    cores, shift = slot == SHARED_STREAM ? 1 : CORE_ROWS, tile_stride(m, GridAxis(1))
    part(offset, dims) = buffer => AccessPattern(offset, merged_dims(dims))
    fits_shim(p) = walks(p.second, T, SHIM_DMA)
    if cores == 1 || shift >= 1
        core_dims = Tuple{Int, Int}[(cores, shift)]
        object = if len == X
            tile
        elseif a.kind === :load && merged_dims(tile) == [(len, 1)]
            # A tile that is one run of its array is filled up with the elements after it.
            Tuple{Int, Int}[(X, 1)]
        else
            nothing
        end
        if object !== nothing
            p = part(origin, [outer; core_dims; object])
            last_element(p.second) < ctx.lengths[buffer] && fits_shim(p) && return Pair{Int, Any}[p]
        end
    end
    isempty(loops) || return nothing
    parts = Pair{Int, Any}[]
    for r in 1:cores
        p = part(origin + (r - 1) * shift, tile)
        fits_shim(p) || kernel_error(
            "the $(a.kind) at $(a.line) moves a tile of $(join(a.shape, " x ")) of an array of $(join(m.dims, " x ")), which one \
            transfer does not: it has $(SHIM_DMA.ndims) nested dimensions, and starts and moves whole 32-bit words"
        )
        push!(parts, p)
        len == X || push!(parts, TILE_HEADER_BUFFER => filler_pattern(ctx, a, (X - len) * sizeof(T)))
    end
    return parts
end

# The last element of its buffer that `p` moves, from 0.
last_element(p::AccessPattern) = p.offset + sum(((extent, stride),) -> (extent - 1) * stride, p.dims; init = 0)

# The `bytes` bytes of the header buffer that fill up a tile of `a` to an object.
function filler_pattern(ctx::ColumnContext, a::TileAccess, bytes::Int)
    (bytes % 4 == 0 && tile_bytes(a) % 4 == 0) ||
        kernel_error("the $(a.kind) at $(a.line) moves a tile of $(tile_bytes(a)) bytes, which is not a whole number of 32-bit words")
    return AccessPattern(ctx.filler, [(bytes ÷ sizeof(ctx.design.streams.eltypes[OWN_STREAM]), 1)])
end

# The parts that move the tiles of `nodes` on the stream `slot`, in the order of the kernel.
function stream_parts!(parts::Vector{Pair{Int, Any}}, ctx::ColumnContext, slot::Int, nodes, values::Dict{IndexVariable, Int})
    for node in nodes
        loops, inner = Int[], node
        while inner isa LoopNode
            push!(loops, inner.loop)
            inner = length(inner.body) == 1 ? only(inner.body) : nothing
        end
        # Loops around a single load or store are dimensions of its pattern, if it has enough of them.
        whole = inner isa TileAccess ? access_parts(ctx, slot, inner, values, loops) : nothing
        if whole !== nothing
            append!(parts, whole)
            continue
        end
        # Each iteration of the outermost loop by itself. A node is a loop here: a single load or store has parts.
        for i in 0:(iterations(ctx, node.loop) - 1)
            at = node.loop == ROUND ? round_point(ctx.stage.plan.grid, ctx.rounds, 1, i) : Dict{IndexVariable, Int}(LoopCounter(node.loop) => i)
            stream_parts!(parts, ctx, slot, node.body, merge(values, at))
        end
    end
    return parts
end

"""
    stream_parts(ctx, slot) -> (parts, times)

The parts of the transfer of a column on the stream `slot` for a stage, and how often it runs: once
for each round where the tiles are the same in every round, and once otherwise.
"""
function stream_parts(ctx::ColumnContext, slot::Int)
    plan, parts = ctx.stage.plan, Pair{Int, Any}[]
    nodes, values = stream_nodes(plan, slot, plan.kernel.order), round_point(plan.grid, ctx.rounds, 1, 0)
    isempty(nodes) && return parts, 1
    same = slot == SHARED_STREAM && all(m -> access_slot(m.access) != slot || isempty(m.axes), plan.mappings)
    stream_parts!(parts, ctx, slot, same ? nodes : Any[LoopNode(ROUND, nodes)], values)
    return parts, same ? ctx.rounds.count : 1
end

# --- the header buffer ------------------------------------------------------------------

# The elements of the header buffer that the headers of a column's cores take for a stage.
function header_elements(design::TileDesign)
    T, X = design.streams.eltypes[OWN_STREAM], design.streams.chunks[OWN_STREAM]
    return CORE_ROWS * header_objects(T, X, design.words) * X
end

# The element that the headers of column `c` for stage `index` start at.
header_start(design::TileDesign, index::Int, c::Int) = ((index - 1) * CORE_COLUMNS + c - 1) * header_elements(design)

# The elements of the header buffer of a launch with `stages` stages, and where what fills up tiles
# starts in it: after all headers, as many bytes as the largest object has.
function header_layout(design::TileDesign, stages::Int)
    filler = header_start(design, stages + 1, 1)
    longest = maximum(slot -> chunk_bytes(design.streams, slot), 1:3)
    return (; filler, length = filler + cld(longest, sizeof(design.streams.eltypes[OWN_STREAM])))
end

"""
    header_words(design, stages) -> (words, floats)

The header buffer of a launch of `stages`, as 32-bit words. The `Float32` arguments of the kernels
are left zero, as they may differ from one run to the next: `floats` has for each stage the places of
each of these in the buffer.
"""
function header_words(design::TileDesign, stages::Vector{StageLaunch})
    bytes = sizeof(design.streams.eltypes[OWN_STREAM])
    words = zeros(Int32, cld(header_layout(design, length(stages)).length * bytes, 4))
    # The words of an object. The objects of the four cores take turns.
    per = chunk_bytes(design.streams, OWN_STREAM) ÷ 4
    floats = map(enumerate(stages)) do (index, stage)
        plan, kernel = stage.plan, stage.plan.kernel
        design.plans[stage.kind].kernel.id == kernel.id || error("IRON: a stage runs another kernel of the design than `$(kernel.f)`")
        fields = design.plans[stage.kind].fields
        arguments = [root_argument(kernel.ir, v) for v in fields]
        places = Dict{Int, Vector{Int}}(i => Int[] for (i, T) in enumerate(kernel.argtypes.parameters) if T === Float32)
        sent = Int32[
            haskey(places, arg) ? 0 : field_word(RegionIR.type(kernel.ir, v), launch_value(plan.values, v), kernel.f)
                for (v, arg) in zip(fields, arguments)
        ]
        for rounds in column_rounds(plan.grid), r in 1:CORE_ROWS
            here, next = round_point(plan.grid, rounds, r, 0), round_point(plan.grid, rounds, r, 1)
            points = [(at = get(here, axis, 1); (at, get(next, axis, 1) - at)) for axis in (GridAxis(1), GridAxis(2))]
            start = header_start(design, index, rounds.column) * bytes ÷ 4
            for (w, word) in enumerate(Int32[stage.kind; rounds.count; points[1]...; points[2]...; sent])
                o, k = divrem(w - 1, per)
                at = start + (o * CORE_ROWS + r - 1) * per + k + 1
                words[at] = word
                arg = w > HEADER_FIXED ? arguments[w - HEADER_FIXED] : nothing
                haskey(places, arg) && push!(places[arg], at)
            end
        end
        return last.(sort!(collect(places); by = first))
    end
    return words, floats
end

# --- the runtime sequence of a launch ---------------------------------------------------

# Errors for what a launch cannot do on a tile design.
function check_stage(stage::StageLaunch)
    plan, name = stage.plan, stage.plan.kernel.f
    for m in plan.mappings
        m.padded == m.dims || kernel_error(
            "the $(m.access.kind) at $(m.access.line) has tiles past the end of its array, which is $(join(m.dims, " x ")) \
            and would have to be $(join(m.padded, " x ")). Use arrays that the tiles divide"
        )
    end
    used(kind) = Set(stage.buffers[m.access.arg] for m in plan.mappings if m.access.kind === kind)
    # A point that two columns compute could load what the other one has stored.
    length(plan.grid) == 1 && plan.grid[1] % CORE_ROWS != 0 && !isdisjoint(used(:load), used(:store)) && kernel_error(
        "the tile kernel `$name` loads from a host buffer that it stores into, so its grid has a multiple of $CORE_ROWS points; got $(plan.grid[1])"
    )
    return nothing
end

"""
    launch_program(design, stages, lengths, eltypes; stack) -> Program

The program whose runtime sequence runs `stages` on `design`, one after another: a stage has stored
all its tiles before the next one starts. `lengths` and `eltypes` are those of the host buffers, the
header buffer last, and `stack` is the stack that the cores of the design were built with.
"""
function launch_program(design::TileDesign, stages::Vector{StageLaunch}, lengths::Vector{Int}, eltypes::Vector{Type}; stack::Int)
    rt, fifos = tile_runtime(design, stack)
    layout = header_layout(design, length(stages))
    lengths[TILE_HEADER_BUFFER] == layout.length || error("IRON: the header buffer of this launch has $(layout.length) elements")
    for (index, stage) in enumerate(stages)
        check_stage(stage)
        # The results first, so that the last waits are short. A kernel may load after its last store, so its
        # tiles may still be on their way when the results are there: the next stage has the same buffer
        # descriptors, and after the launch the host may write to its arrays.
        results, fills = Transfer[], Transfer[]
        for rounds in column_rounds(stage.plan.grid)
            start_column!(results, fills, rt, fifos, index, ColumnContext(design, stage, rounds, lengths, layout.filler))
        end
        foreach(t -> await!(rt, t), [results; fills])
    end
    return Program(npu2, rt, Type[Tile{T, Tuple{n}} for (T, n) in zip(eltypes, lengths)])
end

# Start all transfers of a column for stage `index`: of its `results`, and the `fills` of what its cores load.
# `aiecc` puts the FIFOs of a column on the shim tile of that column, so they have all of its buffer descriptors.
function start_column!(results::Vector{Transfer}, fills::Vector{Transfer}, rt::Runtime, (own_in, shared_in, out_out), index::Int, ctx::ColumnContext)
    design, (; column, count) = ctx.design, ctx.rounds
    own, _ = stream_parts(ctx, OWN_STREAM)
    shared, times = stream_parts(ctx, SHARED_STREAM)
    out, _ = stream_parts(ctx, OUT_STREAM)
    launch = "a launch of the tile kernel `$(ctx.stage.plan.kernel.f)` on the grid $(ctx.stage.plan.grid)"
    # A DMA channel of a shim tile has the same limits as one of a memory tile.
    (; task_runs, queued_tasks) = NPU2_MEMORY_TILE
    runs = isempty(shared) ? UnitRange{Int}[] : collect(Iterators.partition(1:times, task_runs))
    length(runs) <= queued_tasks || kernel_error(
        "$launch has $times rounds for a column, and at most $(queued_tasks * task_runs) are possible where the cores share tiles"
    )
    header = TILE_HEADER_BUFFER => AccessPattern(header_start(design, index, column), [(header_elements(design), 1)])
    own = Pair{Int, Any}[header; own]
    pieces = length(own) + length(runs) * length(shared) + length(out)
    pieces <= SHIM_DESCRIPTORS || kernel_error(
        "$launch moves $pieces pieces of host memory for the cores of one column, which compute $count points each, and \
        at most $SHIM_DESCRIPTORS are possible. Use $(fewer_pieces(ctx))"
    )
    inside(parts) = within_buffers(parts, ctx.lengths)
    push!(fills, fill!(rt, producer(own_in[column]), inside(own); wait = true))
    for run in runs
        push!(fills, fill!(rt, producer(shared_in[column]), inside(shared); repeat = length(run), wait = true))
    end
    isempty(out) || push!(results, drain!(rt, consumer(out_out[column]), inside(out)))
    return nothing
end

# What gives the transfers of a column fewer pieces, for an error.
function fewer_pieces(ctx::ColumnContext)
    slots = [access_slot(m.access) for m in ctx.stage.plan.mappings]
    ways = String[]
    ctx.rounds.count > 1 && push!(ways, "a smaller grid")
    allunique(slots) || push!(ways, "one larger tile instead of several that take turns")
    return isempty(ways) ? "larger tiles" : join(ways, ", or ")
end

# `parts`, if all of them are within their host buffers: after the memory of an array there may be
# that of another one.
function within_buffers(parts::Vector{Pair{Int, Any}}, lengths::Vector{Int})
    for (b, p) in parts
        0 <= p.offset && last_element(p) < lengths[b] || error(
            "IRON: a transfer of this launch moves elements $(p.offset) to $(last_element(p)) of host buffer $b, which has $(lengths[b])"
        )
    end
    return parts
end
