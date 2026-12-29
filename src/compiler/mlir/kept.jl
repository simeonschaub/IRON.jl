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
    strip * sizeof(eltype(T)) % 4 == 0 ||
        error("IRON: a memory tile that keeps the objects of \"$(fifo.name)\" cannot send strips of $strip rows, which are not whole 32-bit words")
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
    # The buffer descriptors of its tasks.
    descriptors::Int
end
KeptProgram(l::Link) = KeptProgram(l, Dict{Any, String}(), 0, 0, 0, 0, 0)

# The buffer descriptors that a channel of a memory tile can have, with every other channel of
# both directions: `aiecc` gives both ways of a link the same ones. Those of the rings that the
# design runs by itself are among them.
const MEMORY_CHANNEL_DESCRIPTORS = 24

# Note that the next piece is sent `times` times, which `full` has to count besides those that are
# left of the piece before once that is being sent. No piece after it arrives before that is over.
# Nothing makes the next piece wait until the one before is being sent, but both start when the
# same half is freed, and it takes longer to arrive than a DMA takes to begin.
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

# The text that starts the transfers of a memory tile for one of the host's of `elements`,
# which the cores take `repeat` times. `next` are those after it on the same link, each
# `(elements, repeat)`.
function kept_transfer!(p::KeptProgram, elements::Int, repeat::Int, next = Tuple{Int, Int}[])
    l = p.link
    half, room = kept_half(l), kept_room(l, 1)
    out = String[]
    if kept_again(l, elements, repeat)
        host = kept_pieces(repeat)
        halves = elements <= room ? 1 : 2
        for piece in 1:host
            # A piece in both halves waits for all before it, and starts at the first.
            slot = halves == 2 ? 0 : p.half
            times = kept_times(repeat, piece)
            count_full!(p, times)
            pieces = [(slot * half, elements, halves)]
            start_task!(out, p, :recv, pieces, 1, times)
            p.half = halves == 2 ? 0 : 1 - slot
            if p.chained > 0
                p.chained -= 1
                continue
            end
            times > 1 && start_task!(out, p, :again, pieces, times - 1)
            if piece == host
                pieces = copy(pieces)
                for (i, (n, times)) in enumerate(Iterators.take(next, KEPT_CHAIN))
                    kept_once(l, n, times) || break
                    push!(pieces, ((isodd(i) ? p.half : 1 - p.half) * half, n, 1))
                end
                p.chained = length(pieces) - 1
            end
            start_task!(out, p, :last, pieces, 1)
        end
        return out
    end
    # Both halves in turns, as often as that is, and what is left.
    total = elements * repeat
    chunk = ring_chunk(l, total)
    rounds, left = divrem(total, 2 * chunk)
    both = [(p.half * half, chunk, 1), ((1 - p.half) * half, chunk, 1)]
    while rounds > 0
        n = min(rounds, TASK_RUNS)
        count_full!(p, 1)
        start_task!(out, p, :recv, both, n, 1)
        start_task!(out, p, :last, both, n)
        rounds -= n
    end
    while left > 0
        n = min(left, chunk)
        append!(out, kept_transfer!(p, n, 1))
        left -= n
    end
    return out
end

# Start a task that receives (`way` is `:recv`) or sends `pieces`, each `(offset, elements,
# halves)` of the buffer, one after another, `runs` times. Received pieces wait for the halves
# that they take, and are to be sent `times` times. The last time that they are sent (`:last`,
# not `:again`) frees the halves.
function start_task!(out::Vector{String}, p::KeptProgram, way::Symbol, pieces::Vector{NTuple{3, Int}}, runs::Int, times::Int = 0)
    name = only(p.link.inputs).name
    if way !== :recv && (p.queued += 1) > CHANNEL_QUEUE + 1
        error(
            "IRON: the sequence starts more than $(CHANNEL_QUEUE + 1) transfers of the memory tile of \"$name\" to the cores, \
            which its channel takes at once, without waiting for a result: wait for a `drain!` between them, \
            and make several of a `fill!` that is too much by itself"
        )
    end
    task = get!(p.tasks, (way, pieces, runs, times)) do
        task = "%$(name)_task$(length(p.tasks))"
        append!(out, kept_task(p, task, way, pieces, runs, times))
        return task
    end
    return push!(out, "aiex.dma_start_task($task)")
end

# The text of `task` of `start_task!`: a chain of buffer descriptors, one for each piece, each
# with the lock that it acquires and the one that it releases.
function kept_task(p::KeptProgram, task::String, way::Symbol, pieces::Vector{NTuple{3, Int}}, runs::Int, times::Int)
    name, T = only(p.link.inputs).name, kept_buffer_type(p.link)
    p.descriptors += length(pieces)
    out = ["$task = aiex.dma_configure_task_for @$(name)_$(way === :recv ? "recv" : "send") {"]
    for (i, (offset, elements, halves)) in enumerate(pieces)
        (from, taken), (to, given) = way === :recv ? (("space", halves), ("full", times)) :
            (("full", 1), way === :last ? ("space", halves) : ("full", 0))
        dims = kept_dims(p.link, way, elements)
        order = isempty(dims) ? "" : " sizes = [$(join(map(first, dims), ", "))] strides = [$(join(map(last, dims), ", "))]"
        i > 1 && push!(out, "^bb$(i - 1):")
        push!(
            out,
            "%a$i = arith.constant $taken : i32", "aie.use_lock(%$(name)_$from, AcquireGreaterEqual, %a$i)",
            "aie.dma_bd(%$(name)_kept : $T offset = $offset len = $elements$order)",
            "%r$i = arith.constant $given : i32", "aie.use_lock(%$(name)_$to, Release, %r$i)",
            i < length(pieces) ? "aie.next_bd ^bb$i" : "aie.end",
        )
    end
    return push!(out, runs > 1 ? "} {repeat_count = $(runs - 1) : i32}" : "}")
end

# The `(size, stride)` dimensions of the descriptor that receives or sends `elements`, the
# outermost first. A matrix that is sent in strips arrives in columns of its rows, and is
# kept in strips through all of its columns, of which an object is a part of each: a DMA that
# a sequence programs has three dimensions, too few for the whole of the order at one end.
# The outermost has no counter, so only the others are limited (`KEPT_COUNT`).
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
