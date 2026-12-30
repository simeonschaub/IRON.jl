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
#
# The context that the IR is built in does not have the dialects of the memory tiles'
# programs, so these are text, which stands in an operation of its own until the module
# is printed.

const TEXT_OP = "iron.text"

# The operation that becomes `text`, in which `{1}` is the first of `operands`.
text_op(ctx::IR.Context, text::AbstractString, operands::Vector{IR.Value} = IR.Value[]) = create_op(
    TEXT_OP, loc(ctx); operands,
    attributes = [IR.NamedAttribute("text", IR.Attribute(String(text); context = ctx))],
)

# `mlir` with the text of its `text_op`s in their places.
function expand_text(mlir::AbstractString)
    occursin(TEXT_OP, mlir) || return String(mlir)
    # An escape is two hexadecimal digits, or a backslash.
    unescape(s) = replace(s, r"\\(\\|[0-9A-Fa-f]{2})" => e -> e == "\\\\" ? "\\" : string(Char(parse(UInt8, e[2:3]; base = 16))))
    op = Regex("^\\h*\"" * replace(TEXT_OP, "." => "\\.") * "\"\\(([^)]*)\\).*?text = \"((?:[^\"\\\\]|\\\\.)*)\".*\$", "m")
    return replace(
        mlir, op => function (line)
            operands, text = match(op, line)
            text = unescape(text)
            for (i, value) in enumerate(split(operands, ", "; keepempty = false))
                text = replace(text, "{$i}" => value)
            end
            return text
        end
    )
end

is_kept(l::Link) = l.kept > 0

# The name of the endpoint of the core of the worker `worker` of `fifo`, which a memory
# tile's program feeds.
kept_endpoint(fifo::ObjectFifo, worker::Int) = "$(fifo.name)_core$worker"

# The most that a lock of a memory tile counts to. More hangs the launch.
const LOCK_MOST = 63
# The most times that a memory tile sends a piece: `full` counts those of the piece that is sent,
# of which the first has begun, and of the next one, which can have arrived (see `count_full!`).
const KEPT_REPEATS = (LOCK_MOST + 1) ÷ 2
# The most times that a task runs.
const TASK_RUNS = 256
# The most steps of a counter of a memory tile's DMA, of which the innermost counts 32-bit words.
const KEPT_COUNT = 1023

# Whether a memory tile can send tiles of `columns` in strips of `strip` rows out of a longer
# matrix, of which each strip of a tile is a run of `bytes` bytes.
kept_walks(bytes::Int) = bytes % 4 == 0 && bytes ÷ 4 <= KEPT_COUNT

# The elements of a half of the buffer of `l`, and those of the whole objects that fit
# `halves` halves of it.
kept_half(l::Link) = l.kept ÷ (2 * sizeof(eltype(tiletype(only(l.outputs)))))
kept_room(l::Link, halves::Int) = (object = length(tiletype(only(l.outputs))); halves * kept_half(l) ÷ object * object)
kept_fits(l::Link, elements::Int) = elements <= kept_room(l, 2) && elements % length(tiletype(only(l.outputs))) == 0

# The type of the buffer of `l`, as text.
kept_buffer_type(l::Link) = string(memref_type(context(), Tile{eltype(tiletype(only(l.outputs))), Tuple{2 * kept_half(l)}}))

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

# The buffer, the locks and the flows of `l`, and the pools of the cores that consume it, whose
# tiles are the operands after those of the memory tile and the shim tile.
function kept_design(l::Link, workers::Vector{Int})
    from, to = only(l.inputs), only(l.outputs)
    name, T = from.name, to.consumer
    lines = String[
        "%$(name)_kept = aie.buffer({1}) {sym_name = \"$(name)_kept\"} : $(kept_buffer_type(l))",
        "%$(name)_space = aie.lock({1}) {init = 2 : i32, sym_name = \"$(name)_space\"}",
        "%$(name)_full = aie.lock({1}) {init = 0 : i32, sym_name = \"$(name)_full\"}",
        # Always 0. To acquire 0 of a lock waits until it is 0.
        "%$(name)_zero = aie.lock({1}) {init = 0 : i32, sym_name = \"$(name)_zero\"}",
        "aie.route_endpoint @$(name)_recv({1}) DMA",
        "aie.route_endpoint @$(name)_send({1}) DMA",
        "aie.route_endpoint @$name({2}) DMA {fifoName = \"$name\"}",
        "aie.route from @$name to [@$(name)_recv]",
    ]
    fed = String[]
    for (i, w) in enumerate(workers)
        core, tile = kept_endpoint(to, w), "{$(i + 2)}"
        append!(
            lines, [
                "aie.objectfifo.pool @$(core)_pool($tile) {depth = $(to.consumer_depth) : i32} : $(string(memref_type(context(), T))) {",
                "  aie.objectfifo.segment @whole {offset = 0 : i32, size = $(length(T)) : i32}",
                "}",
                "aie.objectfifo.dma_endpoint @$(core)_dma($tile) fills @$(core)_pool",
                "aie.objectfifo.core_endpoint @$core($tile) drains @$(core)_pool",
            ]
        )
        push!(fed, "@$(core)_dma")
    end
    push!(lines, "aie.route from @$(name)_send to [$(join(fed, ", "))]")
    return join(lines, '\n')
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

# What a sequence has started on the memory tile of a link: the half that the next piece
# starts at, and its tasks, which are configured once and started as often as they recur.
mutable struct KeptProgram
    const link::Link
    const tasks::Dict{Any, String}
    half::Int
    # How often the piece before is sent.
    times::Int
    # How many of the next pieces a task that has been started sends already.
    chained::Int
    # The tasks that send and that no result has been waited for since.
    queued::Int
    # The buffer descriptors of its tasks that receive and of those that send.
    received::Int
    sent::Int
    # Whether the text of the tasks is wanted, not their number alone.
    const written::Bool
end
KeptProgram(l::Link; written::Bool = true) = KeptProgram(l, Dict{Any, String}(), 0, 0, 0, 0, 0, 0, written)

# The buffer descriptors that a channel of a memory tile can have, with every other channel. Those
# of the rings that the design runs by itself are among them.
const MEMORY_CHANNEL_DESCRIPTORS = 24

# How many descriptors the tasks take that receive and that send `transfers`, each `(elements,
# repeat)`, which a sequence makes one after the other on `l`. They are in use until it ends.
function kept_descriptors_used(l::Link, transfers::Vector{Tuple{Int, Int}})
    p = KeptProgram(l; written = false)
    for i in eachindex(transfers)
        # When the sequence waits is not part of the plan.
        note_result!(p)
        kept_transfer!(p, transfers[i]..., @view(transfers[(i + 1):end]))
    end
    return (; p.received, p.sent)
end

# Note that the next piece is sent `times` times, which `full` has to count besides those that are
# left of the piece before once that is being sent. No piece after it arrives before that is over.
function count_full!(p::KeptProgram, times::Int)
    most = max(p.times - 1, 0) + times
    most <= LOCK_MOST || error("IRON: the memory tile of \"$(only(p.link.inputs).name)\" would send two pieces $(p.times) and $times times, and its lock counts to $LOCK_MOST")
    p.times = times
    return nothing
end

# The most transfers that a DMA channel queues besides the one that it runs. The sequence does
# not wait for a place in the queue, and one that has none is lost.
const CHANNEL_QUEUE = 4

# In how many pieces the host sends what is taken `repeat` times: all are sent `KEPT_REPEATS` times
# but the last.
kept_pieces(repeat::Int) = cld(repeat, KEPT_REPEATS)
kept_times(repeat::Int, piece::Int) = min(KEPT_REPEATS, repeat - KEPT_REPEATS * (piece - 1))
# The most pieces of a transfer. Each is one or two tasks of the channel that sends them.
const KEPT_PIECES = CHANNEL_QUEUE ÷ 2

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
    return cld(rounds, TASK_RUNS) + cld(left, chunk)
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

# The text that starts the transfers of a memory tile for one of the host's of `elements`,
# which the cores take `repeat` times. `next` are those after it on the same link, each
# `(elements, repeat)`. `whole` says that it arrives in the columns of all its tiles (see `kept_whole`).
function kept_transfer!(p::KeptProgram, elements::Int, repeat::Int, next = Tuple{Int, Int}[]; whole::Bool = false)
    l = p.link
    half, chunk, object = kept_half(l), kept_room(l, 1), length(tiletype(only(l.outputs)))
    out = String[]
    if kept_again(l, elements, repeat)
        host = kept_pieces(repeat)
        halves = elements <= chunk ? 1 : 2
        for piece in 1:host
            # A piece in both halves waits for all before it, and starts at the first.
            slot = halves == 2 ? 0 : p.half
            times = kept_times(repeat, piece)
            count_full!(p, times)
            start_receive!(out, p, slot * half, elements, times, halves; whole)
            p.half = halves == 2 ? 0 : 1 - slot
            if p.chained > 0
                p.chained -= 1
                continue
            end
            times > 1 && start_send!(out, p, :again, [(slot * half, elements, halves, whole)], times - 1)
            pieces = [(slot * half, elements, halves, whole)]
            if piece == host
                for (i, (n, times)) in enumerate(Iterators.take(next, KEPT_CHAIN))
                    kept_once(l, n, times) || break
                    push!(pieces, ((isodd(i) ? p.half : 1 - p.half) * half, n, 1, false))
                end
                p.chained = length(pieces) - 1
            end
            start_send!(out, p, :last, pieces, 1)
        end
        return out
    end
    # Both halves in turns, as often as that is, and what is left.
    total = elements * repeat
    total % object == 0 || error("IRON: a transfer on \"$(only(l.inputs).name)\" is not a whole number of its objects")
    chunk = ring_chunk(l, total)
    rounds, left = divrem(total, 2 * chunk)
    while rounds > 0
        n = min(rounds, TASK_RUNS)
        count_full!(p, 1)
        foreach(way -> start_ring!(out, p, way, chunk, n), (:recv, :last))
        rounds -= n
    end
    while left > 0
        n = min(left, chunk)
        append!(out, kept_transfer!(p, n, 1))
        left -= n
    end
    return out
end

# Start the task of `key`, whose text is `make(name)`. `sends` says that it sends to the cores.
function start!(out::Vector{String}, p::KeptProgram, key, make, sends::Bool)
    name = only(p.link.inputs).name
    if sends && (p.queued += 1) > CHANNEL_QUEUE + 1
        error(
            "IRON: the sequence starts more than $(CHANNEL_QUEUE + 1) transfers of the memory tile of \"$name\" to the cores, \
            which its channel takes at once, without waiting for a result: wait for a `drain!` between them, \
            and make several of a `fill!` that is too much by itself"
        )
    end
    task = get!(p.tasks, key) do
        task = "%$(name)_task$(length(p.tasks))"
        append!(out, make(task))
        return task
    end
    return push!(out, "aiex.dma_start_task($task)")
end

# Note that the sequence has waited for a result: the cores have taken all that was sent for it.
# A task that sends the next pieces too goes on (see `chained`).
note_result!(p::KeptProgram) = (p.queued = min(p.chained, 1); nothing)

# Start receiving `elements` at `offset` of the buffer, in `halves` halves of it, to be sent
# `times` times.
function start_receive!(out, p::KeptProgram, offset::Int, elements::Int, times::Int, halves::Int; whole::Bool = false)
    return start!(
        out, p, (:recv, offset, elements, times, halves, whole), function (task)
            bds = kept_descriptors(p.link, :recv, offset, elements; whole)
            return kept_task(
                task, "$(only(p.link.inputs).name)_recv", 1, [
                    (bd, i == 1 ? ("space", halves) : i == length(bds) ? ("zero", 0) : nothing, i == length(bds) ? ("full", times) : i == 1 ? ("zero", 0) : nothing)
                        for (i, bd) in enumerate(bds)
                ], p
            )
        end, false
    )
end

# Start sending `pieces`, each `(offset, elements, halves, whole)`, `times` times: the last time (`:last`,
# not `:again`) frees the halves of the buffer that they take.
function start_send!(out, p::KeptProgram, way::Symbol, pieces::Vector{Tuple{Int, Int, Int, Bool}}, times::Int)
    return start!(
        out, p, (way, pieces, times), function (task)
            bds = map(pieces) do (offset, elements, halves, whole)
                (only(kept_descriptors(p.link, :send, offset, elements; whole)), ("full", 1), way === :last ? ("space", halves) : ("zero", 0))
            end
            return kept_task(task, "$(only(p.link.inputs).name)_send", times, bds, p)
        end, true
    )
end

# Start `rounds` rounds of `chunk` elements through each half.
function start_ring!(out, p::KeptProgram, way::Symbol, chunk::Int, rounds::Int)
    name, half = only(p.link.inputs).name, kept_half(p.link)
    return start!(
        out, p, (:ring, way, p.half, chunk, rounds), function (task)
            bds = map((p.half, 1 - p.half)) do slot
                descriptors = kept_descriptors(p.link, way, slot * half, chunk)
                map(enumerate(descriptors)) do (i, bd)
                    first_one, last_one = i == 1, i == length(descriptors)
                    way === :recv || return (bd, ("full", 1), ("space", 1))
                    (bd, first_one ? ("space", 1) : last_one ? ("zero", 0) : nothing, last_one ? ("full", 1) : first_one ? ("zero", 0) : nothing)
                end
            end
            return kept_task(task, "$(name)_$(way === :recv ? "recv" : "send")", rounds, reduce(vcat, bds), p)
        end, way !== :recv
    )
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

# The text of `task`, which runs a chain of descriptors on `endpoint` `times` times. Each has the
# lock that it acquires and the one that it releases, with how much, or neither.
function kept_task(task::String, endpoint::String, times::Int, bds, p::KeptProgram)
    if endswith(endpoint, "_recv")
        p.received += length(bds)
    else
        p.sent += length(bds)
    end
    p.written || return String[]
    name, T = only(p.link.inputs).name, kept_buffer_type(p.link)
    out = ["$task = aiex.dma_configure_task_for @$endpoint {"]
    for (i, ((offset, len, dims), acquire, release)) in enumerate(bds)
        i > 1 && push!(out, "^bb$(i - 1):")
        lock(kind, n, action) = push!(out, "%$(action[1])$i = arith.constant $n : i32", "aie.use_lock(%$(name)_$kind, $(action[2]), %$(action[1])$i)")
        acquire === nothing || lock(acquire..., ("a", "AcquireGreaterEqual"))
        order = isempty(dims) ? "" : " sizes = [$(join(map(first, dims), ", "))] strides = [$(join(map(last, dims), ", "))]"
        push!(out, "aie.dma_bd(%$(name)_kept : $T offset = $offset len = $len$order)")
        release === nothing || lock(release..., ("r", "Release"))
        push!(out, i < length(bds) ? "aie.next_bd ^bb$i" : "aie.end")
    end
    push!(out, times > 1 ? "} {repeat_count = $(times - 1) : i32}" : "}")
    return out
end
