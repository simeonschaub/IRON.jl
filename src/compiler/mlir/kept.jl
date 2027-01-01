# Links whose memory tile keeps what it is sent and sends it again (`link!(...; kept)`).
#
# An ordinary link is a ring of objects that the memory tile's DMAs go through by
# themselves. The sequence of a launch programs these ones instead: how much the host
# sends, and how often the memory tile sends that on, can be other numbers for every
# launch of a design. The memory tile has one buffer for it, in two halves:
#
# - What the host sends with one transfer is a piece. It takes a half of the buffer, or all
#   of it, and is received by one task and sent by one or two.
# - `space` counts the free halves. A piece waits for as many as it takes, and the last time
#   that it is sent frees them. `full` counts how often what has arrived is still to be sent.
#   The pieces take the halves in turns, so they are freed in the order they are taken.
# - The task that sends a piece for the last time also sends the next ones that are sent
#   once, as headers and biases are, so that these take no place in the queue of its channel.
# - A piece is sent at most `KEPT_REPEATS` times. What the cores take more often is two pieces.
# - A transfer that does not fit, or that is taken more often than two pieces are sent, goes
#   through the two halves in chunks, and is repeated by the host.

is_kept(l::Link) = l.kept > 0

# The name of the endpoint of the core of the worker `worker` of `fifo`, which a memory
# tile's program feeds.
kept_endpoint(fifo::ObjectFifo, worker::Int) = "$(fifo.name)_core$worker"

# The most times that a memory tile sends a piece: `full` counts those of the piece that is sent,
# of which the first has begun, and of the next one, which can have arrived (see `count_full!`).
const KEPT_REPEATS = (NPU2_MEMORY_TILE.lock_count + 1) ÷ 2
# The most 32-bit words of a run that a memory tile's DMA sends out of a matrix.
const KEPT_WORDS = first(NPU2_MEMORY_TILE.dma.wraps)

# Whether a memory tile can send tiles of `columns` in strips of `strip` rows out of a longer
# matrix, of which each strip of a tile is a run of `bytes` bytes.
kept_walks(bytes::Int) = bytes % 4 == 0 && bytes ÷ 4 <= KEPT_WORDS

# The elements of a half of the buffer of `l`, and those of the whole objects that fit
# `halves` halves of it.
kept_half(l::Link) = l.kept ÷ (2 * sizeof(eltype(tiletype(only(l.outputs)))))
kept_room(l::Link, halves::Int) = (object = length(tiletype(only(l.outputs))); halves * kept_half(l) ÷ object * object)
kept_fits(l::Link, elements::Int) = elements <= kept_room(l, 2) && elements % length(tiletype(only(l.outputs))) == 0

# The type of the buffer of `l`.
kept_buffer_type(ctx, l::Link) = memref_type(ctx, Tile{eltype(tiletype(only(l.outputs))), Tuple{2 * kept_half(l)}})

# The rows of a strip and the rows and columns of an object that is sent in strips
# (`to_stream`), or `nothing` where it is sent as it is.
function kept_order(l::Link)
    fifo = only(l.outputs)
    fifo.to_stream === nothing && return nothing
    T = tiletype(fifo)
    pattern = access_pattern(fifo.to_stream, size(T))
    is_linear(pattern) && return nothing
    strips = pattern.dims
    ok = length(strips) == 3 && let ((many, down), (columns, rows), (strip, one)) = strips
        (one, down, many * strip, rows * columns) == (1, strip, rows, length(T))
    end
    ok || error("IRON: a memory tile that keeps the objects of \"$(fifo.name)\" sends them as they are or in strips of rows")
    (columns, rows), (strip, _) = strips[2], strips[3]
    strip * sizeof(eltype(T)) % 4 == 0 ||
        error("IRON: a memory tile that keeps the objects of \"$(fifo.name)\" cannot send strips of $strip rows, which are not whole 32-bit words")
    kept_walks(strip * columns * sizeof(eltype(T))) ||
        error("IRON: a memory tile that keeps the objects of \"$(fifo.name)\" cannot send strips of $columns columns, more than $KEPT_WORDS words")
    return strip, rows, columns
end

# What the tasks of a link use of the design: its buffer, its two locks, and the channels that
# receive and send, which have only names before the design is placed.
struct KeptParts
    buffer::IR.Value
    space::IR.Value
    full::IR.Value
    recv::Union{String, PlacedChannel}
    send::Union{String, PlacedChannel}
end

# The names that the links which keep what they are sent give to parts of the design. A FIFO of
# one of these names would be taken for that part.
function check_kept_names(p::Program)
    links = filter(is_kept, p.runtime.links)
    hidden = [only(l.outputs).name for l in links] # no part of the design has their names
    names = setdiff([f.name for f in fifos(p)], hidden)
    for l in links
        parts = ["$(only(l.inputs).name)_$part" for part in ("kept", "space", "full", "recv", "send")]
        for worker in eachindex(p.runtime.workers), part in ("", "_pool", "_dma")
            push!(parts, kept_endpoint(only(l.outputs), worker) * part)
        end
        for name in intersect(names, parts)
            error("IRON: the link of \"$(only(l.inputs).name)\", which keeps what it is sent, has a part named \"$name\": rename the FIFO of this name")
        end
    end
    return nothing
end

# Put the buffer, the locks and the flows of `l` into the design `body`, and a pool for each of
# `cores`, a worker and its tile.
function kept_design!(body::IR.Block, ctx, l::Link, memory_tile::IR.Value, shim_tile::IR.Value, cores::Vector{Pair{Int, IR.Value}})
    from, to = only(l.inputs), only(l.outputs)
    name = from.name
    buffer = push!(body, buffer_op(ctx, memory_tile, "$(name)_kept", kept_buffer_type(ctx, l)))
    space = push!(body, lock_op(ctx, memory_tile, "$(name)_space", 2))
    full = push!(body, lock_op(ctx, memory_tile, "$(name)_full", 0))
    push!(body, route_endpoint_op(ctx, memory_tile, "$(name)_recv"))
    push!(body, route_endpoint_op(ctx, memory_tile, "$(name)_send"))
    push!(body, route_endpoint_op(ctx, shim_tile, name; host = true))
    push!(body, route_op(ctx, name, ["$(name)_recv"]))
    for (worker, tile) in cores
        core = kept_endpoint(to, worker)
        push!(body, objectfifo_pool_op(ctx, tile, "$(core)_pool", to.consumer, to.consumer_depth))
        push!(body, dma_fills_op(ctx, tile, "$(core)_dma", "$(core)_pool"))
        push!(body, core_drains_op(ctx, tile, core, "$(core)_pool"))
    end
    push!(body, route_op(ctx, "$(name)_send", ["$(kept_endpoint(to, worker))_dma" for (worker, _) in cores]))
    return KeptParts(IR.result(buffer, 1), IR.result(space, 1), IR.result(full, 1), "$(name)_recv", "$(name)_send")
end

# The same of a placed design, whose buffers and locks are in `named` and whose runtime sequence is
# `sequence`. Several links can be on one tile, so the channels are those of the tasks that use
# the buffer.
function placed_parts(named::Dict{String, IR.Operation}, sequence::IR.Operation, name::String)
    value(part) = haskey(named, part) ? IR.result(named[part], 1) :
        error("IRON: the runtime sequence uses \"$part\" of a memory tile, which the checkpointed design does not have")
    buffer = value("$(name)_kept")
    uses_buffer(op) = IR.name(op) == "aie.dma_bd" && IR.operand(op, 1) == buffer
    tasks = [
        op for op in only(only(sequence))
            if IR.name(op) == "aiex.dma_configure_task" && any(block -> any(uses_buffer, block), only(op))
    ]
    channels = map((0, 1)) do direction # receive, send
        i = findfirst(task -> Int(IR.getattr(task, "direction")) == direction, tasks)
        i === nothing && error("IRON: the checkpointed design has no channel for the memory tile of \"$name\"")
        PlacedChannel(IR.operand(tasks[i], 1), IR.getattr(tasks[i], "channel"), IR.getattr(tasks[i], "direction"))
    end
    return KeptParts(buffer, value("$(name)_space"), value("$(name)_full"), channels...)
end

# What a sequence has started on the memory tile of a link: the half that the next piece
# starts at, and its tasks, which are configured once and started as often as they recur.
mutable struct KeptProgram
    const ctx::IR.Context
    # The sequence, which the tasks go into.
    const body::IR.Block
    const link::Link
    const parts::KeptParts
    # The tasks by what they do (see `start_task!`), in the order they are configured.
    const tasks::Vector{Pair{Any, IR.Value}}
    half::Int
    # How often the piece before is sent.
    times::Int
    # How many of the next pieces a task that has been started sends already.
    chained::Int
    # The tasks that send and that no result has been waited for since.
    queued::Int
    # The buffer descriptors of its tasks.
    descriptors::Int
end
KeptProgram(ctx, body::IR.Block, l::Link, parts::KeptParts) =
    KeptProgram(ctx, body, l, parts, Pair{Any, IR.Value}[], 0, 0, 0, 0, 0)

# Note that the next piece is sent `times` times, which `full` has to count besides those that are
# left of the piece before once that is being sent. No piece after it arrives before that is over.
# Nothing makes the next piece wait until the one before is being sent, but both start when the
# same half is freed, and it takes longer to arrive than a DMA takes to begin.
function count_full!(p::KeptProgram, times::Int)
    most = max(p.times - 1, 0) + times
    lock_count = NPU2_MEMORY_TILE.lock_count
    most <= lock_count || error("IRON: the memory tile of \"$(only(p.link.inputs).name)\" would send two pieces $(p.times) and $times times, and its lock counts to $lock_count")
    p.times = times
    return nothing
end

# In how many pieces the host sends what is taken `repeat` times: all are sent `KEPT_REPEATS` times
# but the last.
kept_pieces(repeat::Int) = cld(repeat, KEPT_REPEATS)
kept_times(repeat::Int, piece::Int) = min(KEPT_REPEATS, repeat - KEPT_REPEATS * (piece - 1))
# The most pieces of a transfer. Each is one or two tasks of the channel that sends them.
const KEPT_PIECES = NPU2_MEMORY_TILE.queued_tasks ÷ 2

# Whether the memory tile of `l` keeps `elements` that the cores take `repeat` times.
kept_again(l::Link, elements::Int, repeat::Int) = kept_fits(l, elements) && kept_pieces(repeat) <= KEPT_PIECES

# How often the host sends `elements` that the cores take `repeat` times.
kept_host_repeat(l::Link, elements::Int, repeat::Int) = kept_again(l, elements, repeat) ? kept_pieces(repeat) : repeat

# The most pieces that are sent once in the task of the piece before.
const KEPT_CHAIN = 3

# Whether what the host sends in a transfer of `elements`, taken `repeat` times, can be sent in
# the task of the piece before: it is sent once and takes a half of the buffer.
kept_once(l::Link, elements::Int, repeat::Int) = repeat == 1 && kept_fits(l, elements) && elements <= kept_room(l, 1)

# For planning a sequence: how many tasks to the cores the memory tile of `l` starts for one
# transfer of the host's of `elements`, which they take `repeat` times (see `kept_transfer!`).
function kept_sends(l::Link, elements::Int, repeat::Int)
    kept_again(l, elements, repeat) && return sum(piece -> kept_times(repeat, piece) > 1 ? 2 : 1, 1:kept_pieces(repeat))
    return ring_sends(elements * repeat, ring_chunk(l, elements * repeat))
end

# What is not kept goes through both halves in turns, a chunk of whole objects through each: how
# many tasks `total` elements take that way, and the chunk. It is as much as a half has room
# for, or the largest of more than half of that which leaves nothing over, where that takes fewer
# tasks: what is left over needs a task and buffer descriptors of its own.
function ring_sends(total::Int, chunk::Int)
    rounds, left = divrem(total, 2 * chunk)
    return cld(rounds, NPU2_MEMORY_TILE.task_runs) + cld(left, chunk)
end
function ring_chunk(l::Link, total::Int)
    room, object = kept_room(l, 1), length(tiletype(only(l.outputs)))
    even = findfirst(chunk -> total % (2 * chunk) == 0, room:-object:(room ÷ 2 + 1))
    even === nothing && return room
    chunk = room - (even - 1) * object
    return ring_sends(total, chunk) < ring_sends(total, room) ? chunk : room
end

# Start the transfers of a memory tile for one of the host's of `elements`, which the cores take
# `repeat` times. `next` are those after it on the same link, each `(elements, repeat)`.
function kept_transfer!(p::KeptProgram, elements::Int, repeat::Int, next = Tuple{Int, Int}[])
    l = p.link
    half, room = kept_half(l), kept_room(l, 1)
    if kept_again(l, elements, repeat)
        host = kept_pieces(repeat)
        halves = elements <= room ? 1 : 2
        for piece in 1:host
            # A piece in both halves waits for all before it, and starts at the first.
            slot = halves == 2 ? 0 : p.half
            times = kept_times(repeat, piece)
            count_full!(p, times)
            pieces = [(slot * half, elements, halves)]
            start_task!(p, :recv, pieces, 1, times)
            p.half = halves == 2 ? 0 : 1 - slot
            if p.chained > 0
                p.chained -= 1
                continue
            end
            times > 1 && start_task!(p, :again, pieces, times - 1)
            if piece == host
                pieces = copy(pieces)
                for (i, (n, times)) in enumerate(Iterators.take(next, KEPT_CHAIN))
                    kept_once(l, n, times) || break
                    push!(pieces, ((isodd(i) ? p.half : 1 - p.half) * half, n, 1))
                end
                p.chained = length(pieces) - 1
            end
            start_task!(p, :last, pieces, 1)
        end
        return nothing
    end
    # Both halves in turns, as often as that is, and what is left.
    total = elements * repeat
    chunk = ring_chunk(l, total)
    rounds, left = divrem(total, 2 * chunk)
    both = [(p.half * half, chunk, 1), ((1 - p.half) * half, chunk, 1)]
    while rounds > 0
        n = min(rounds, NPU2_MEMORY_TILE.task_runs)
        count_full!(p, 1)
        start_task!(p, :recv, both, n, 1)
        start_task!(p, :last, both, n)
        rounds -= n
    end
    while left > 0
        n = min(left, chunk)
        kept_transfer!(p, n, 1)
        left -= n
    end
    return nothing
end

# Start a task that receives (`way` is `:recv`) or sends `pieces`, each `(offset, elements,
# halves)` of the buffer, one after another, `runs` times. Received pieces wait for the halves
# that they take, and are to be sent `times` times. The last time that they are sent (`:last`,
# not `:again`) frees the halves.
function start_task!(p::KeptProgram, way::Symbol, pieces::Vector{NTuple{3, Int}}, runs::Int, times::Int = 0)
    name = only(p.link.inputs).name
    # The sequence does not wait for a place in the queue of the channel, and a task that has
    # none is lost.
    at_once = NPU2_MEMORY_TILE.queued_tasks + 1
    if way !== :recv && (p.queued += 1) > at_once
        error(
            "IRON: the sequence starts more than $at_once transfers of the memory tile of \"$name\" to the cores, \
            which its channel takes at once, without waiting for a result: wait for a `drain!` between them, \
            and make several of a `fill!` that is too much by itself"
        )
    end
    key = (way, pieces, runs, times)
    known = findfirst(task -> first(task) == key, p.tasks)
    if known === nothing
        task = push!(p.body, kept_task(p, key...))
        push!(p.tasks, key => IR.result(task, 1))
        known = length(p.tasks)
    end
    push!(p.body, dma_start_task_op(p.ctx, last(p.tasks[known])))
    return nothing
end

# The task of `start_task!`: a chain of buffer descriptors, one for each piece, each with the
# lock that it acquires and the one that it releases.
function kept_task(p::KeptProgram, way::Symbol, pieces::Vector{NTuple{3, Int}}, runs::Int, times::Int)
    (; ctx, link) = p
    (; buffer, space, full, recv, send) = p.parts
    p.descriptors += length(pieces)
    blocks = map(pieces) do (offset, elements, halves)
        block = IR.Block(IR.Type[], IR.Location[])
        number(n) = IR.result(push!(block, constant_op(ctx, n)), 1)
        (from, taken), (to, given) = way === :recv ? ((space, halves), (full, times)) :
            ((full, 1), way === :last ? (space, halves) : (full, 0))
        push!(block, acquire_lock_op(ctx, from, number(taken)))
        push!(block, dma_bd_op(ctx, buffer, kept_dims(link, way, elements), elements; offset))
        push!(block, release_lock_op(ctx, to, number(given)))
        return block
    end
    return dma_configure_task_op(ctx, way === :recv ? recv : send, descriptor_chain(ctx, blocks); repeat = runs)
end

# The `(size, stride)` dimensions of the descriptor that receives or sends `elements`, the
# outermost first. A matrix that is sent in strips arrives in columns of its rows, and is
# kept in strips through all of its columns, of which an object is a part of each: a DMA that
# a sequence programs has three dimensions, too few for the whole of the order at one end.
# The outermost has no counter, so only the others are limited (`DMALimits`).
function kept_dims(l::Link, way::Symbol, elements::Int)
    order = kept_order(l)
    order === nothing && return Tuple{Int, Int}[]
    strip, rows, columns = order
    all_columns = elements ÷ rows
    down = (rows ÷ strip, strip * all_columns)
    way === :recv && return [(all_columns, strip), down, (strip, 1)]
    return [(all_columns ÷ columns, strip * columns), down, (strip * columns, 1)]
end

# Note that the sequence has waited for a result: the cores have taken all that was sent for it.
# A task that sends the next pieces too goes on (see `chained`).
note_result!(p::KeptProgram) = (p.queued = min(p.chained, 1); nothing)
