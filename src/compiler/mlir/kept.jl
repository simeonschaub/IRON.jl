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
# - Tiles whose columns are parts of longer ones, sent one after the other, arrive in those longer
#   columns instead, which the host reads faster (see `kept_whole`).

is_kept(l::Link) = l.kept > 0

# The name of the endpoint of the core of the worker `worker` of `fifo`, which a memory
# tile's program feeds.
kept_endpoint(fifo::ObjectFifo, worker::Int) = "$(fifo.name)_core$worker"

# The most times that a memory tile sends a piece: `full` counts those of the piece that is sent,
# of which the first has begun, and of the next one, which can have arrived (see `count_full!`).
const KEPT_REPEATS = (NPU2_MEMORY_TILE.lock_count + 1) ÷ 2
# The most steps of a counter of a memory tile's DMA, of which the innermost counts 32-bit words.
const KEPT_COUNT = minimum(NPU2_MEMORY_TILE.dma.wraps)

# Whether a memory tile can send tiles of `columns` in strips of `strip` rows out of a longer
# matrix, of which each strip of a tile is a run of `bytes` bytes.
kept_walks(bytes::Int) = bytes % 4 == 0 && bytes ÷ 4 <= KEPT_COUNT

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
    kept_walks(strip * columns * sizeof(eltype(T))) ||
        error("IRON: a memory tile that keeps the objects of \"$(fifo.name)\" cannot send strips of $columns columns, more than $KEPT_COUNT words")
    return strip, rows, columns
end

# What the tasks of a link use of the design: its buffer, its locks, and the channels that
# receive and send, which have only names before the design is placed.
struct KeptParts
    buffer::IR.Value
    space::IR.Value
    full::IR.Value
    # Always 0. To acquire 0 of a lock waits until it is 0.
    zero::IR.Value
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
        parts = ["$(only(l.inputs).name)_$part" for part in ("kept", "space", "full", "zero", "recv", "send")]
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
    zero = push!(body, lock_op(ctx, memory_tile, "$(name)_zero", 0))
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
    return KeptParts(IR.result.((buffer, space, full, zero), 1)..., "$(name)_recv", "$(name)_send")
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
    return KeptParts(buffer, value("$(name)_space"), value("$(name)_full"), value("$(name)_zero"), channels...)
end

# The one pattern of `patterns`, of `elements` of `T` that the cores take `repeat` times and the memory tile of
# `l` keeps, in the columns that its tiles are parts of, or `nothing` if they are to be sent as they are. The
# host takes longer to read runs of 64 or 128 bytes: 2048x2048x512 of `Int8` with the first factor turned took 262 us on NPU2
# (Strix) with weights in runs of 128.
function kept_whole(l::Link, patterns, ::Type{T}, elements::Int, repeat::Int) where {T}
    order = kept_order(l)
    (order !== nothing && repeat > 1 && length(patterns) == 1 && kept_again(l, elements, repeat)) || return nothing
    (; offset, dims), (strip, rows, columns) = only(patterns), order
    length(dims) == 3 || return nothing
    (tiles, down), (many, apart), (run, one) = dims
    (down, many, run, one) == (rows, columns, rows, 1) && tiles * rows ÷ strip <= KEPT_COUNT || return nothing
    whole = AccessPattern(offset, merged_dims([(many, apart), (tiles * rows, 1)]))
    return shim_walks(whole, T) ? whole : nothing
end

# One buffer descriptor of a task: the elements that it moves, its `(size, stride)` dimensions, and
# the lock that it acquires before and the one that it releases after, with how much, or neither.
struct KeptDescriptor
    offset::Int
    elements::Int
    dims::Vector{Tuple{Int, Int}}
    acquire::Union{Nothing, Tuple{Symbol, Int}}
    release::Union{Nothing, Tuple{Symbol, Int}}
end

# A task of a memory tile, which receives (`way` is `:recv`) or sends (`:send`) by a chain of
# buffer descriptors, `runs` times.
struct KeptTask
    way::Symbol
    runs::Int
    descriptors::Vector{KeptDescriptor}
end

# What a sequence has started on the memory tile of a link: the half that the next piece
# starts at, and its tasks, which are configured once and started as often as they recur.
mutable struct KeptProgram
    const link::Link
    # The tasks by what they do (see `start_task!`), in the order they are configured.
    const tasks::Vector{Pair{Any, KeptTask}}
    half::Int
    # How often the piece before is sent.
    times::Int
    # How many of the next pieces a task that has been started sends already.
    chained::Int
    # The tasks that send and that no result has been waited for since.
    queued::Int
end
KeptProgram(l::Link) = KeptProgram(l, Pair{Any, KeptTask}[], 0, 0, 0, 0)

# How many descriptors the tasks of `p` take that receive and that send. They are in use until the
# sequence ends.
function descriptors_used(p::KeptProgram)
    used(way) = sum(((_, task),) -> task.way === way ? length(task.descriptors) : 0, p.tasks; init = 0)
    return (received = used(:recv), sent = used(:send))
end

# The same for `transfers`, each `(elements, repeat)`, which a sequence makes one after the other on `l`.
function kept_descriptors_used(l::Link, transfers::Vector{Tuple{Int, Int}})
    p = KeptProgram(l)
    for i in eachindex(transfers)
        # When the sequence waits is not part of the plan.
        note_result!(p)
        kept_transfer!(p, transfers[i]..., @view(transfers[(i + 1):end]))
    end
    return descriptors_used(p)
end

# Note that the next piece is sent `times` times, which `full` has to count besides those that are
# left of the piece before once that is being sent. No piece after it arrives before that is over.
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

# The same for `transfers`, each `(elements, repeat)`, that recur one round after the other: some
# of those that are sent once are in the tasks of others, if all are kept.
function kept_sends(l::Link, transfers::Vector{Tuple{Int, Int}})
    sends = sum(x -> kept_sends(l, x...), transfers; init = 0)
    once = count(x -> kept_once(l, x...), transfers)
    return once < length(transfers) && all(x -> kept_again(l, x...), transfers) ? sends - min(once, KEPT_CHAIN - 1) : sends
end

# Start the transfers of a memory tile for one of the host's of `elements`, which the cores take
# `repeat` times, and return which of `p.tasks` these are. `next` are those after it on the same
# link, each `(elements, repeat)`. `whole` says that it arrives in the columns of all its tiles
# (see `kept_whole`).
function kept_transfer!(p::KeptProgram, elements::Int, repeat::Int, next = Tuple{Int, Int}[]; whole::Bool = false)
    l = p.link
    half, room, object = kept_half(l), kept_room(l, 1), length(tiletype(only(l.outputs)))
    started = Int[]
    if kept_again(l, elements, repeat)
        host = kept_pieces(repeat)
        halves = elements <= room ? 1 : 2
        for piece in 1:host
            # A piece in both halves waits for all before it, and starts at the first.
            slot = halves == 2 ? 0 : p.half
            times = kept_times(repeat, piece)
            count_full!(p, times)
            pieces = [(slot * half, elements, halves, whole)]
            push!(started, start_task!(p, :recv, pieces, 1, times))
            p.half = halves == 2 ? 0 : 1 - slot
            if p.chained > 0
                p.chained -= 1
                continue
            end
            times > 1 && push!(started, start_task!(p, :again, pieces, times - 1))
            if piece == host
                pieces = copy(pieces)
                for (i, (n, times)) in enumerate(Iterators.take(next, KEPT_CHAIN))
                    kept_once(l, n, times) || break
                    push!(pieces, ((isodd(i) ? p.half : 1 - p.half) * half, n, 1, false))
                end
                p.chained = length(pieces) - 1
            end
            push!(started, start_task!(p, :last, pieces, 1))
        end
        return started
    end
    # Both halves in turns, as often as that is, and what is left.
    total = elements * repeat
    total % object == 0 || error("IRON: a transfer on \"$(only(l.inputs).name)\" is not a whole number of its objects")
    chunk = ring_chunk(l, total)
    rounds, left = divrem(total, 2 * chunk)
    both = [(p.half * half, chunk, 1, false), ((1 - p.half) * half, chunk, 1, false)]
    while rounds > 0
        n = min(rounds, NPU2_MEMORY_TILE.task_runs)
        count_full!(p, 1)
        push!(started, start_task!(p, :recv, both, n, 1), start_task!(p, :last, both, n))
        rounds -= n
    end
    while left > 0
        n = min(left, chunk)
        append!(started, kept_transfer!(p, n, 1))
        left -= n
    end
    return started
end

# Start a task that receives (`way` is `:recv`) or sends `pieces`, each `(offset, elements,
# halves, whole)` of the buffer, one after another, `runs` times, and return which of `p.tasks` it
# is. Received pieces wait for the halves that they take, and are to be sent `times` times. The last
# time that they are sent (`:last`, not `:again`) frees the halves.
function start_task!(p::KeptProgram, way::Symbol, pieces::Vector{Tuple{Int, Int, Int, Bool}}, runs::Int, times::Int = 0)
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
    known === nothing || return known
    push!(p.tasks, key => kept_task(p.link, key...))
    return length(p.tasks)
end

# The task of `start_task!`: a chain of buffer descriptors, one or more for each piece, of which the
# first acquires a lock for the piece and the last releases one.
function kept_task(l::Link, way::Symbol, pieces::Vector{Tuple{Int, Int, Int, Bool}}, runs::Int, times::Int)
    chain = KeptDescriptor[]
    for (offset, elements, halves, whole) in pieces
        taken, given = way === :recv ? ((:space, halves), (:full, times)) :
            ((:full, 1), way === :last ? (:space, halves) : (:zero, 0))
        parts = kept_descriptors(l, way, offset, elements; whole)
        for (i, part) in enumerate(parts)
            begins, ends = i == 1, i == length(parts)
            acquire = begins ? taken : ends ? (:zero, 0) : nothing
            release = ends ? given : begins ? (:zero, 0) : nothing
            push!(chain, KeptDescriptor(part..., acquire, release))
        end
    end
    return KeptTask(way === :recv ? :recv : :send, runs, chain)
end

# The operation of `task` on a memory tile that has `parts` for its link.
function kept_task_op(ctx, parts::KeptParts, task::KeptTask)
    blocks = map(task.descriptors) do descriptor
        (; offset, elements, dims, acquire, release) = descriptor
        block = IR.Block(IR.Type[], IR.Location[])
        number(n) = IR.result(push!(block, constant_op(ctx, n)), 1)
        use_lock!(op, (lock, n)) = push!(block, op(ctx, getfield(parts, lock), number(n)))
        acquire === nothing || use_lock!(acquire_lock_op, acquire)
        push!(block, dma_bd_op(ctx, parts.buffer, dims, elements; offset))
        release === nothing || use_lock!(release_lock_op, release)
        return block
    end
    return dma_configure_task_op(ctx, getfield(parts, task.way), descriptor_chain(ctx, blocks); repeat = task.runs)
end

# The offset, length and `(size, stride)` dimensions of the descriptors that receive or send
# `elements` at `offset`. A matrix that is sent in strips arrives in columns of its rows, and is
# kept in strips through all of its columns, of which an object is a part of each: a DMA that
# a sequence programs has three dimensions, too few for the whole of the order at one end.
# What arrives in the columns of all its tiles (`whole`) is kept as it is sent.
function kept_descriptors(l::Link, way::Symbol, offset::Int, elements::Int; whole::Bool = false)
    order = kept_order(l)
    order === nothing && return [(offset, elements, Tuple{Int, Int}[])]
    strip, rows, columns = order
    whole && return [(offset, elements, way === :recv ? [(columns, strip), (elements ÷ columns ÷ strip, strip * columns), (strip, 1)] : Tuple{Int, Int}[])]
    all_columns = elements ÷ rows
    if way === :recv
        most = KEPT_COUNT - KEPT_COUNT % strip
        return map(0:most:(all_columns - 1)) do from
            n = min(most, all_columns - from)
            (offset + strip * from, rows * n, [(n, strip), (rows ÷ strip, strip * all_columns), (strip, 1)])
        end
    end
    return [(offset, elements, [(all_columns ÷ columns, strip * columns), (rows ÷ strip, strip * all_columns), (strip * columns, 1)])]
end

# Note that the sequence has waited for a result: the cores have taken all that was sent for it.
# A task that sends the next pieces too goes on (see `chained`).
note_result!(p::KeptProgram) = (p.queued = min(p.chained, 1); nothing)
