# The dataflow frontend: object FIFOs, workers, links and a runtime sequence,
# assembled into an `aie.device` module. Mirrors the structure of the Python IRON
# API.

# Whether a memory tile can send `runs` runs of `words.first` words as `words.second` each: the
# counters of its DMA have a limit too.
resizes(words::Pair{Int, Int}, runs::Int) =
    runs <= KEPT_COUNT && minimum(words) <= KEPT_COUNT && last(words) - first(words) <= NPU2_MEMORY_TILE.pad_words

"""
    ObjectFifo{T<:Tile}(name; depth=2, to_stream=nothing, from_stream=nothing,
                       consumer=T, consumer_depth=depth, repeat=1,
                       resize=nothing)

A circular buffer of `depth` objects carrying tiles of type `T` from one producer
to its consumers. Obtain its ends with [`producer`](@ref) and [`consumer`](@ref)
and hand them to a [`Worker`](@ref), to [`link!`](@ref), or to the host through
[`fill!`](@ref) and [`drain!`](@ref).

A FIFO has exactly one producer. It may have several consuming workers, in which
case every one of them receives every object (a broadcast).

`to_stream` and `from_stream` are data-layout transformations, carried out by the
DMA that sends each object and by the DMAs that receive it. Each is a function
from the object, as an array of the tile's shape, to the strided view of it to
stream in column-major order, as for [`fill!`](@ref):

    # Send an (m, k) object one 8-row strip after another.
    ObjectFifo{Tile{Int8, Tuple{8, k, m ÷ 8}}}("a";
        to_stream = x -> PermutedDimsArray(reshape(x, 8, m ÷ 8, k), (1, 3, 2)))

`to_stream` describes the order in which the producer's buffer is read, and
`from_stream` the order in which each consumer's buffer is written. The view must
cover the whole object. A transformation needs a DMA on that end, so the FIFO is
then never implemented as memory shared between neighboring tiles, and it is
limited by the address generator of the tile it runs on (see
[`hardware_dims`](@ref)).

`consumer` is the tile type the consumers receive, when it is not `T`: a smaller
tile of the same element type that divides `T`. The producer then sends objects of
type `T`, and each arrives as `length(T) ÷ length(consumer)` consecutive objects of
the consumer type, in stream order. This is how a memory tile hands a large object,
which the host can fill in long contiguous runs, to cores a piece at a time:

    # 1024 rows of a matrix at a time from the host, 128 rows at a time to the cores.
    ObjectFifo{Tile{Int8, Tuple{1024, m}}}("a";
        to_stream = x -> PermutedDimsArray(reshape(x, 8, 128, m), (1, 3, 2)),
        consumer = Tile{Int8, Tuple{8, m, 16}})

Such a FIFO goes through DMAs, its consumers are workers, and `from_stream`
describes an object of the consumer type. `consumer_depth` is the number of
objects each consumer buffers, when it is not `depth`.

`repeat` makes a memory tile send every object that many times before it takes
the next, so data that many passes need is sent by the host once. The FIFO must be
the output of a [`link!`](@ref).

`resize = from => to` makes a memory tile send every run of `from` elements of an
object as `to` elements: with zeros behind it if `to` is larger, and without its
last elements if it is smaller. `T` has runs of the larger number. The FIFO must
be the output of a [`link!`](@ref) and has no order of its own (`to_stream`). A run is a
whole number of 32-bit words before and after, with at most $(NPU2_MEMORY_TILE.pad_words) words of zeros:

    # Columns of 28 elements from the host, columns of 64 at the core.
    ObjectFifo{Tile{Float32, Tuple{64, 8}}}("a"; resize = 28 => 64)
"""
struct ObjectFifo{T <: Tile}
    name::String
    depth::Int
    to_stream::Any
    from_stream::Any
    consumer::Type
    consumer_depth::Int
    repeat::Int
    resize::Union{Nothing, Pair{Int, Int}}
end

function ObjectFifo{T}(
        name::AbstractString;
        depth::Integer = 2, to_stream = nothing, from_stream = nothing,
        consumer::Type = T, consumer_depth::Integer = depth, repeat::Integer = 1,
        resize::Union{Nothing, Pair{Int, Int}} = nothing,
    ) where {T <: Tile}
    (depth >= 1 && consumer_depth >= 1) || error(
        "IRON: object FIFO \"$name\" needs depths of at least 1, got $(latest_string(depth)) and \
        $(latest_string(consumer_depth))"
    )
    (consumer <: Tile && isconcretetype(consumer)) ||
        error("IRON: the consumer type of object FIFO \"$name\" must be a tile type, got $(latest_string(consumer))")
    (eltype(consumer) === eltype(T) && length(T) % length(consumer) == 0) || error(
        "IRON: object FIFO \"$name\" carries $(latest_string(T)), which is not a whole number of its \
        consumer type $(latest_string(consumer))"
    )
    repeat >= 1 || error("IRON: object FIFO \"$name\" needs repeat >= 1, got $(latest_string(repeat))")
    if resize !== nothing
        (to_stream === nothing && consumer === T && repeat == 1) ||
            error("IRON: object FIFO \"$name\" has `resize`, which takes no `to_stream`, `consumer` or `repeat`")
        all(n -> n > 0 && n * sizeof(eltype(T)) % 4 == 0, resize) || error(
            "IRON: object FIFO \"$name\" has runs of $(first(resize)) and $(last(resize)) elements, which are not whole 32-bit words"
        )
        length(T) % max(resize...) == 0 ||
            error("IRON: object FIFO \"$name\" carries $(latest_string(T)), which is not a whole number of runs of $(max(resize...)) elements")
    end
    return ObjectFifo{T}(
        String(name), Int(depth), to_stream, from_stream, consumer, Int(consumer_depth),
        Int(repeat), resize,
    )
end

tiletype(::ObjectFifo{T}) where {T} = T

# The elements that a memory tile takes for an object of `f`, and those that it sends (see `resize`).
taken_length(f::ObjectFifo) = f.resize === nothing ? length(tiletype(f)) : length(tiletype(f)) ÷ max(f.resize...) * first(f.resize)
sent_length(f::ObjectFifo) = f.resize === nothing ? length(tiletype(f)) : length(tiletype(f)) ÷ max(f.resize...) * last(f.resize)

"""
    Endpoint

One end of an [`ObjectFifo`](@ref), as passed to a [`Worker`](@ref) or a runtime
DMA. `port` records which end it is.
"""
struct Endpoint{T <: Tile}
    fifo::ObjectFifo
    port::ObjectFifoPort
end

"""
    producer(fifo) -> Endpoint

The producing end of `fifo`: whoever holds it writes tiles into the FIFO.
"""
producer(fifo::ObjectFifo{T}) where {T} = Endpoint{T}(fifo, Produce)

"""
    consumer(fifo) -> Endpoint

The consuming end of `fifo`: whoever holds it reads tiles out of the FIFO, of the
FIFO's consumer type.
"""
consumer(fifo::ObjectFifo) = Endpoint{fifo.consumer}(fifo, Consume)

tiletype(::Endpoint{T}) where {T} = T

"""
    Worker(kernel, endpoints; stack_size = 1024, tile = nothing)
    Worker(program, endpoints, args...; manual = true, scratch = (), stack_size = 1024, tile = nothing)

A program for one compute tile, compiled from a Julia function.

In the first form the worker acquires one tile from each endpoint, calls `kernel`
with them, and releases them, forever. `kernel` takes one [`Tile`](@ref) per
endpoint, in order.

With `manual = true` the function is the core's loop body and manages the FIFOs
itself: `program` receives one FIFO handle per endpoint, in order, followed by
`args`, and calls [`acquire!`](@ref) and [`release!`](@ref) on the handles. This is
how an object is held across several objects of another FIFO:

    function accumulate(a, c, ::Val{N}) where {N}
        out = acquire!(c)
        for _ in 1:N
            kernel!(acquire!(a), out)
            release!(a)
        end
        release!(c)
        return nothing
    end
    Worker(accumulate, [consumer(of_a), producer(of_c)], Val(8); manual = true)

`program` is run repeatedly for the lifetime of the design, and must leave every
FIFO released when it returns. `args` are compile-time constants and must be
singletons such as `Val(8)`.

`scratch` is a tuple of [`Tile`](@ref) types for buffers of the worker's own, in
its tile's memory next to the FIFO buffers. `program` receives them as tiles
between the handles and `args`, and their contents persist from one run of
`program` to the next.

Either function returns `nothing` and is compiled to MLIR and inlined into the
core, along with the Julia functions it calls.

`stack_size` is the core's stack, in bytes; the default matches Python IRON's. The
stack shares the tile's memory with the object FIFO buffers, so a kernel that
spills more than it reserves corrupts them rather than failing outright.

`tile = (col, row)` fixes the compute tile the worker runs on; either coordinate
may be `nothing` to constrain only the other. Unconstrained workers, and the
memory and shim tiles of the design, are placed by `aiecc`.
"""
struct Worker{F}
    kernel::F
    endpoints::Vector{Endpoint}
    args::Tuple
    manual::Bool
    scratch::Vector{Type}
    stack_size::Int
    tile::Tuple{Union{Nothing, Int}, Union{Nothing, Int}}
end

function Worker(
        kernel, endpoints::AbstractVector, args...;
        manual::Bool = false, scratch = (), stack_size::Integer = 1024, tile = nothing,
    )
    manual || (isempty(args) && isempty(scratch)) || error(
        "IRON: extra worker arguments and scratch tiles are passed to a core \
        program, which needs `manual = true`"
    )
    for T in scratch
        (T isa Type && T <: Tile) ||
            error("IRON: a worker's scratch buffers are given as tile types, got $(latest_string(T))")
    end
    for arg in args
        Base.issingletontype(typeof(arg)) || error(
            "IRON: worker argument $(latest_string(arg)) is not a compile-time constant; pass \
            a singleton such as `Val($(latest_string(arg)))`"
        )
    end
    col, row = tile === nothing ? (nothing, nothing) : tile
    return Worker(
        kernel, Vector{Endpoint}(endpoints), args, manual, collect(Type, scratch),
        Int(stack_size),
        (col === nothing ? nothing : Int(col), row === nothing ? nothing : Int(row)),
    )
end

# The handle a manual worker's program receives for `ep`, its endpoint number
# `position`.
handle_type(ep::Endpoint, position::Int) = FifoHandle{position, ep.port, tiletype(ep)}

"""
    Link

Object FIFOs relayed through a memory tile; see [`link!`](@ref).
"""
struct Link
    inputs::Vector{ObjectFifo}
    outputs::Vector{ObjectFifo}
    src_offsets::Vector{Int}
    dst_offsets::Vector{Int}
    col::Union{Nothing, Int}
    # The bytes of the memory tile for what is sent again, or 0 (see `kept.jl`).
    kept::Int
end
Link(inputs, outputs, src_offsets, dst_offsets, col) = Link(inputs, outputs, src_offsets, dst_offsets, col, 0)

# A DMA between host buffers and a FIFO endpoint. Each part is a host buffer
# (identified by its index among the sequence arguments) and its access-pattern
# function, or `nothing` for the whole buffer in storage order. The parts are moved
# one after another, as a chain of buffer descriptors, and the task runs the chain
# `repeat` times, each time with the buffer of a part `steps` elements further than
# the time before. `wait` makes the task issue a completion token, so the sequence
# can block on it. Mutable so that each transfer has its own identity: two
# transfers with equal fields are still two tasks.
mutable struct Transfer
    const endpoint::Endpoint
    const parts::Vector{Pair{Int, Any}}
    const repeat::Int
    const wait::Bool
    const steps::Vector{Int}
end
Transfer(endpoint, parts, repeat, wait) = Transfer(endpoint, parts, repeat, wait, zeros(Int, length(parts)))

# Sequence steps that block on, or release, an earlier transfer.
struct Await
    transfer::Transfer
end

struct Free
    transfer::Transfer
end

"""
    Runtime()

A design under construction: its workers ([`start!`](@ref)), its memory-tile links
([`link!`](@ref)) and the host-side DMA program, which is the ordered list of
steps added by [`fill!`](@ref), [`drain!`](@ref), [`await!`](@ref) and
[`free!`](@ref). Hand it to a [`Program`](@ref).
"""
struct Runtime
    workers::Vector{Worker}
    links::Vector{Link}
    sequence::Vector{Union{Transfer, Await, Free}}
end

Runtime() = Runtime(Worker[], Link[], Union{Transfer, Await, Free}[])

transfers(rt::Runtime) = Transfer[s for s in rt.sequence if s isa Transfer]

"""
    start!(rt, worker)

Register `worker` to run on the device for the lifetime of the sequence.
"""
start!(rt::Runtime, w::Worker) = (push!(rt.workers, w); rt)

"""
    link!(rt, input => output; col, kept = 0)
    link!(rt, input => outputs; offsets, col)
    link!(rt, inputs => output; offsets, col)

Relay object FIFOs through a memory tile, which buffers each object between a FIFO
that ends there and one that starts there. The memory tile holds far more than a
compute tile and its DMAs generate four-dimensional addresses, so this is where a
stream from the host is staged, fanned out and re-laid-out on its way to the cores.

- One input and one output forward every object. The two tile types must have the
  same size in bytes. When `output` has several consuming workers the object is
  broadcast to all of them.
- Several `outputs` split each input object: output `i` carries the elements
  starting at `offsets[i]` (0-based, in elements of the input object).
- Several `inputs` are joined into each output object: input `i` supplies the
  elements starting at `offsets[i]` of the output object.

`offsets` defaults to the parts laid end to end in the order given.

`col` is the column of the memory tile to use. Without it `aiecc` chooses, by DMA
channels alone; give it when the objects of several links would not fit in one
memory tile's 512 KiB together.

With `kept`, for one input that the host fills and one output, the memory tile has a
buffer of that many bytes instead of the objects of the two FIFOs. It keeps what a
[`fill!`](@ref) with `repeat` sends, if it fits, and sends it to the cores that many
times. The host sends it once, twice for more than 32 times, and every time for more
than 64 or if it does not fit. How much that is and how often is not part of the
design, so it can differ between its sequences (see [`instructions`](@ref)). While one
half of the buffer is sent, the next transfer is received into the other, if each fits
a half. `output` sends its objects as they are or in strips of rows (`to_stream`).

A memory tile takes only so many transfers from a sequence:

  - A channel queues four besides the one that it runs. A `fill!` is one of them, two
    if it is sent again, and up to four for more than 32 times or if it does not fit.
    What is sent once goes with the `fill!` before it. A sequence that starts more
    without an [`await!`](@ref) of a [`drain!`](@ref) between them is an error. The drain
    has to take the results of all that was sent before: with less, the launch can hang.
  - Transfers that differ in size, `repeat` or half of the buffer have buffer
    descriptors of their own. A sequence can use 24 in each direction, less those of
    other links, and more is an error.
"""
function link!(rt::Runtime, p::Pair; offsets = nothing, col::Union{Nothing, Integer} = nothing, kept::Integer = 0)
    inputs = p.first isa ObjectFifo ? ObjectFifo[p.first] : collect(ObjectFifo, p.first)
    outputs = p.second isa ObjectFifo ? ObjectFifo[p.second] : collect(ObjectFifo, p.second)
    (isempty(inputs) || isempty(outputs)) && error("IRON: a link needs an input and an output")
    (length(inputs) > 1 && length(outputs) > 1) && error(
        "IRON: a link joins several inputs into one output or splits one input into \
        several outputs, not both"
    )
    whole, parts = length(inputs) > 1 ? (outputs[1], inputs) : (inputs[1], outputs)
    nbytes(f) = taken_length(f) * sizeof(eltype(tiletype(f)))
    if length(parts) == 1
        offsets === nothing ||
            error("IRON: a link from one FIFO to one FIFO takes no offsets")
        nbytes(whole) == nbytes(parts[1]) || error(
            "IRON: cannot link \"$(inputs[1].name)\" ($(nbytes(inputs[1])) bytes per \
            object) to \"$(outputs[1].name)\" ($(nbytes(outputs[1])) bytes per object)"
        )
        link = Link(inputs, outputs, Int[], Int[], col, kept)
        if is_kept(link)
            outputs[1].resize === nothing || error("IRON: a memory tile that keeps the objects of \"$(outputs[1].name)\" cannot `resize` them")
            for f in (inputs[1], outputs[1])
                f.repeat == 1 && f.from_stream === nothing || error("IRON: \"$(f.name)\" has `repeat` or `from_stream`, which a memory tile with `kept` does not follow")
            end
            kept_order(link)
            kept_room(link, 1) > 0 || error("IRON: the $kept bytes that a memory tile keeps for \"$(inputs[1].name)\" are less than two objects")
        end
        push!(rt.links, link)
        return rt
    end
    kept == 0 || error("IRON: a memory tile keeps what one FIFO sends to one other, and this link has $(length(parts)) at one end")
    T = eltype(tiletype(whole))
    for f in parts
        eltype(tiletype(f)) === T || error(
            "IRON: \"$(f.name)\" carries $(latest_string(eltype(tiletype(f)))) but is split from or \
            joined into \"$(whole.name)\", which carries $(latest_string(T))"
        )
    end
    if offsets === nothing
        offsets = cumsum(Int[0; Int[taken_length(f) for f in parts[1:(end - 1)]]])
    end
    offsets = collect(Int, offsets)
    length(offsets) == length(parts) || error(
        "IRON: a link of $(length(parts)) FIFOs needs as many offsets, got \
        $(length(offsets))"
    )
    for (f, offset) in zip(parts, offsets)
        0 <= offset && offset + taken_length(f) <= length(tiletype(whole)) || error(
            "IRON: \"$(f.name)\" at offset $offset does not fit in an object of \
            \"$(whole.name)\" ($(length(tiletype(whole))) elements)"
        )
    end
    link = length(inputs) > 1 ? Link(inputs, outputs, offsets, Int[], col) :
        Link(inputs, outputs, Int[], offsets, col)
    push!(rt.links, link)
    return rt
end

# How many times a transfer with `steps` can run: the counter of a buffer descriptor.
const MOST_STEPS = 64

function transfer!(rt::Runtime, ep::Endpoint, parts, repeat::Integer, wait::Bool, steps = zeros(Int, length(parts)))
    1 <= repeat <= 256 ||
        error("IRON: a transfer can run between 1 and 256 times, got repeat = $(latest_string(repeat))")
    isempty(parts) && error("IRON: a transfer on \"$(ep.fifo.name)\" needs at least one part")
    length(steps) == length(parts) || error("IRON: a transfer has a step for each of its $(length(parts)) parts, got $(length(steps))")
    all(iszero, steps) || repeat <= MOST_STEPS ||
        error("IRON: a transfer whose parts step can run at most $MOST_STEPS times, got repeat = $(latest_string(repeat))")
    t = Transfer(ep, Pair{Int, Any}[Int(arg) => pattern for (arg, pattern) in parts], Int(repeat), wait, collect(Int, steps))
    push!(rt.sequence, t)
    return t
end

"""
    fill!([pattern,] rt, endpoint, arg; repeat = 1, wait = false) -> transfer
    fill!(rt, endpoint, [arg => pattern, ...]; repeat = 1, wait = false, steps = [0, ...]) -> transfer

Start streaming host buffer `arg` (a 1-based index into the sequence arguments)
into `endpoint`. Without `pattern` the whole buffer is sent in storage order.

`pattern` selects and orders what is sent. It is a function, usually a `do` block,
from the host buffer to a strided view of it, which is streamed in the view's
column-major order:

    # Rows 1:64 of every column of buffer 1, twice over.
    fill!(rt, producer(of_a), 1; repeat = 2) do A
        view(A, 1:64, :)
    end

The view may be built from `view` with ranges, `reshape` and `PermutedDimsArray`.
It never touches data: it is applied once to an array of positions when the design
is generated. One transfer may span many FIFO objects; its length must be a whole
number of them. `repeat` sends the same pattern that many times.

The second form sends several parts one after another as a single transfer, each a
host buffer and its pattern (or `nothing` for the whole buffer), and `repeat`
repeats the whole succession. Together the parts are a whole number of FIFO
objects, and each is a whole number of 32-bit words; an object may start in one
part and end in the next. This is how objects from different buffers alternate
on one FIFO, and how an object is put together from pieces of several buffers.
With `steps`, one for each part, a part is that many elements further in its host
buffer every time that the succession is repeated, at most $MOST_STEPS times.

The shim DMA generates three nested dimensions, so the pattern is limited to
that after contiguous dimensions are merged (see [`hardware_dims`](@ref)).

The sequence does not block on a transfer unless told to. `wait = true` makes the
transfer issue a completion token so that [`await!`](@ref) can block on it. A
transfer still outstanding at the end of the sequence is awaited there if it has
`wait = true` and released if not. A DMA channel queues at most four transfers and
a shim tile has 16 buffer descriptors, so a long sequence has to `await!` and
[`free!`](@ref) earlier transfers as it goes.
"""
Base.fill!(pattern, rt::Runtime, ep::Endpoint, arg::Integer; repeat::Integer = 1, wait::Bool = false) =
    transfer!(rt, ep, (arg => pattern,), repeat, wait)
Base.fill!(rt::Runtime, ep::Endpoint, parts::AbstractVector{<:Pair}; repeat::Integer = 1, wait::Bool = false, steps = zeros(Int, length(parts))) =
    transfer!(rt, ep, parts, repeat, wait, steps)
Base.fill!(rt::Runtime, ep::Endpoint, arg::Integer; kwargs...) = fill!(nothing, rt, ep, arg; kwargs...)

"""
    drain!([pattern,] rt, endpoint, arg; repeat = 1, wait = true) -> transfer
    drain!(rt, endpoint, [arg => pattern, ...]; repeat = 1, wait = true, steps = [0, ...]) -> transfer

Start streaming `endpoint` out to host buffer `arg` (a 1-based index into the
sequence arguments). `pattern` selects where the stream is written, as for
[`fill!`](@ref).

Every drain is awaited: the launch completes when its sequence does, and only an
awaited drain is known to have written its buffer by then. The transfer can be
blocked on with [`await!`](@ref), and is awaited at the end of the sequence if it
has not been. It cannot be released with [`free!`](@ref), and `wait = false` is
an error.
"""
function drain!(pattern, rt::Runtime, ep::Endpoint, arg::Integer; repeat::Integer = 1, wait::Bool = true)
    check_drain_awaited(ep, wait)
    return transfer!(rt, ep, (arg => pattern,), repeat, wait)
end
function drain!(rt::Runtime, ep::Endpoint, parts::AbstractVector{<:Pair}; repeat::Integer = 1, wait::Bool = true, steps = zeros(Int, length(parts)))
    check_drain_awaited(ep, wait)
    return transfer!(rt, ep, parts, repeat, wait, steps)
end
check_drain_awaited(ep::Endpoint, wait::Bool) = wait || error(
    "IRON: a drain from \"$(ep.fifo.name)\" must be awaited, or the launch can \
    complete before its data reaches the host; `wait = false` is not supported"
)
drain!(rt::Runtime, ep::Endpoint, arg::Integer; kwargs...) = drain!(nothing, rt, ep, arg; kwargs...)

"""
    await!(rt, transfer)

Block the sequence until `transfer`, started with `wait = true`, has completed.
Its buffer descriptor is released for later transfers.
"""
function await!(rt::Runtime, t::Transfer)
    t.wait || error("IRON: only a transfer started with `wait = true` can be awaited")
    push!(rt.sequence, Await(t))
    return rt
end

"""
    free!(rt, transfer)

Release the buffer descriptor of `transfer` for later transfers without blocking on
it. The sequence must already know the transfer has completed, for example because
it awaited an output that depends on it. Only a [`fill!`](@ref) can be freed; a
[`drain!`](@ref) is awaited.
"""
function free!(rt::Runtime, t::Transfer)
    t.endpoint.port === Consume && error(
        "IRON: a drain from \"$(t.endpoint.fifo.name)\" is awaited, not freed: \
        nothing else tells the sequence that its data has reached the host"
    )
    push!(rt.sequence, Free(t))
    return rt
end

"""
    Program(device, runtime, argtypes; name = "main")

A complete design. `argtypes` gives the [`Tile`](@ref) type of each host buffer
passed to the runtime sequence. Call [`generate_mlir`](@ref) to emit it.
"""
struct Program
    device::AIEDevice
    runtime::Runtime
    argtypes::Vector{Type}
    name::String
end

Program(device::AIEDevice, rt::Runtime, argtypes::AbstractVector; name::AbstractString = "main") =
    Program(device, rt, Vector{Type}(argtypes), String(name))

# Collect every FIFO the design mentions, ordered by name for deterministic output.
function fifos(p::Program)
    found = Dict{String, ObjectFifo}()
    note(@nospecialize(f::ObjectFifo)) = (get!(found, f.name, f) === f) || error(
        "IRON: two different object FIFOs are both named \"$(f.name)\""
    )
    for w in p.runtime.workers, ep in w.endpoints
        note(ep.fifo)
    end
    for l in p.runtime.links, f in Iterators.flatten((l.inputs, l.outputs))
        note(f)
    end
    for t in transfers(p.runtime)
        note(t.endpoint.fifo)
    end
    return [found[k] for k in sort!(collect(keys(found)))]
end

"""
    Holder

What holds one end of an object FIFO: a worker (a compute tile), a link (its
memory tile), or the host (a shim tile). `index` is the worker's or link's position
in the [`Runtime`](@ref), and unused for the host.
"""
struct Holder
    kind::Symbol    # :worker, :link or :host
    index::Int
end

# Who produces into and who consumes from the FIFO named `name`.
function holders(p::Program, name::String)
    producers, consumers = Holder[], Holder[]
    for (i, w) in enumerate(p.runtime.workers), ep in w.endpoints
        ep.fifo.name == name || continue
        push!(ep.port === Produce ? producers : consumers, Holder(:worker, i))
    end
    for (i, l) in enumerate(p.runtime.links)
        any(f -> f.name == name, l.outputs) && push!(producers, Holder(:link, i))
        any(f -> f.name == name, l.inputs) && push!(consumers, Holder(:link, i))
    end
    ports = unique(t.endpoint.port for t in transfers(p.runtime) if t.endpoint.fifo.name == name)
    Produce in ports && push!(producers, Holder(:host, 0))
    Consume in ports && push!(consumers, Holder(:host, 0))
    return producers, consumers
end

dma_limits(h::Holder) =
    h.kind === :worker ? CORE_DMA : h.kind === :link ? MEMTILE_DMA : SHIM_DMA

# The stream dimensions of `fifo` for the DMA of `holder`, in elements of the
# FIFO's tile; empty when `f` is `nothing`.
function stream_dims(@nospecialize(fifo::ObjectFifo), f, holder::Holder, side::AbstractString)
    f === nothing && return Tuple{Int, Int}[]
    T = side == "from_stream" ? fifo.consumer : tiletype(fifo)
    what = "`$side` of object FIFO \"$(fifo.name)\""
    pattern = access_pattern(f, size(T))
    (pattern.offset == 0 && length(pattern) == length(T)) || error(
        "IRON: $what must cover the whole $(length(T))-element object; it covers \
        $(length(pattern)) elements starting at $(pattern.offset)"
    )
    return hardware_dims(pattern, eltype(T), dma_limits(holder); what)
end

# The dimensions of an object that the memory tile of `fifo` walks for the stream, and what it pads
# before and after each of them, the outermost first: `nothing` for a FIFO that needs none.
function sent_dims(p::Program, @nospecialize(fifo::ObjectFifo), holder::Holder)
    fifo.resize === nothing && return stream_dims(fifo, fifo.to_stream, holder, "to_stream"), nothing
    holder.kind === :link || error("IRON: object FIFO \"$(fifo.name)\" has `resize`, so it must be the output of a link")
    from, to = fifo.resize
    # The parts that several inputs of a link have in an object are sent one by one.
    runs = length(tiletype(fifo)) ÷ length(p.runtime.links[holder.index].inputs) ÷ max(from, to)
    words(n) = n * sizeof(eltype(tiletype(fifo))) ÷ 4
    resizes(words(from) => words(to), runs) ||
        error("IRON: a memory tile cannot send $runs runs of $from elements of \"$(fifo.name)\" as $to")
    # Padding of nothing where rows are left out: it is what has `aiecc` count the elements that are
    # sent, and not those of the object.
    return [(runs, from), (min(from, to), 1)], [(0, 0), (0, max(to - from, 0))]
end

"""
    check_supported(program)

Reject a design IRON cannot emit correctly, with an error that names the problem,
before any MLIR is generated. The checks are structural: every FIFO has exactly one
producer and something consuming it, FIFO ends are only shared in the one way the
hardware supports (several workers consuming a broadcast), and every step of the
runtime sequence refers to a buffer and a transfer that exist. Resource limits that
depend on placement and routing, such as DMA channels per tile, are left to
`aiecc`.
"""
function check_supported(p::Program)
    rt = p.runtime
    for w in rt.workers
        names = [ep.fifo.name for ep in w.endpoints]
        allunique(names) || error(
            "IRON: a worker holds object FIFO \"$(first(n for n in names if count(==(n), names) > 1))\" \
            more than once"
        )
    end
    linked_in, linked_out = String[], String[]
    for l in rt.links
        append!(linked_in, (f.name for f in l.inputs))
        append!(linked_out, (f.name for f in l.outputs))
    end
    for names in (linked_in, linked_out)
        allunique(names) || error(
            "IRON: object FIFO \"$(first(n for n in names if count(==(n), names) > 1))\" \
            is on the same side of more than one link"
        )
    end

    for fifo in fifos(p)
        producers, consumers = holders(p, fifo.name)
        length(producers) == 1 || error(
            "IRON: object FIFO \"$(fifo.name)\" has $(length(producers)) producers, \
            expected exactly one (a worker, a link output, or a host `fill!`)"
        )
        isempty(consumers) && error(
            "IRON: object FIFO \"$(fifo.name)\" has no consumer (a worker, a link \
            input, or a host `drain!`)"
        )
        # Several consumers are a broadcast, which the stream switches implement
        # for compute tiles only.
        length(consumers) == 1 || all(h -> h.kind === :worker, consumers) || error(
            "IRON: object FIFO \"$(fifo.name)\" has $(length(consumers)) consumers \
            that are not all workers; only workers can share a FIFO, as a broadcast"
        )
        (fifo.consumer === tiletype(fifo) || all(h -> h.kind === :worker, consumers)) || error(
            "IRON: object FIFO \"$(fifo.name)\" has a consumer type of its own, so only \
            workers can consume it"
        )
        (fifo.repeat == 1 || producers[1].kind === :link) || error(
            "IRON: object FIFO \"$(fifo.name)\" repeats its objects, which only a \
            memory tile can do: it must be the output of a link"
        )
        (producers[1].kind === :host && consumers[1].kind === :host) && error(
            "IRON: object FIFO \"$(fifo.name)\" is both filled and drained by the \
            host, so no part of the design would process it"
        )
        # The host end of a FIFO is laid out by its transfers' own patterns.
        (producers[1].kind === :host && fifo.to_stream !== nothing) && error(
            "IRON: object FIFO \"$(fifo.name)\" is filled by the host, so its layout \
            on that side is the `fill!` pattern, not `to_stream`"
        )
        (consumers[1].kind === :host && fifo.from_stream !== nothing) && error(
            "IRON: object FIFO \"$(fifo.name)\" is drained by the host, so its layout \
            on that side is the `drain!` pattern, not `from_stream`"
        )
    end

    check_sequence(p)
    return nothing
end

# The checks of `check_supported` on the runtime sequence alone: every step refers
# to a host buffer and a transfer that exist.
function check_sequence(p::Program)
    rt = p.runtime
    started = Set{Transfer}()
    retired = Set{Transfer}()
    for step in rt.sequence
        if step isa Transfer
            for (arg, _) in step.parts
                1 <= arg <= length(p.argtypes) || error(
                    "IRON: a transfer on \"$(step.endpoint.fifo.name)\" uses host buffer \
                    $arg, but the program has $(length(p.argtypes))"
                )
            end
            push!(started, step)
        else
            t = step.transfer
            t in started || error(
                "IRON: the sequence awaits or frees a transfer on \
                \"$(t.endpoint.fifo.name)\" before it is started in this runtime"
            )
            t in retired && error(
                "IRON: a transfer on \"$(t.endpoint.fifo.name)\" is awaited or freed twice"
            )
            push!(retired, t)
        end
    end
    check_kept_names(p)
    return nothing
end

"""
    DesignContext()

What the cores of one design share while `generate_mlir` compiles them.
"""
struct DesignContext
    # The functions that the cores call by name, mapped to their MLIR function types,
    # which `generate_mlir` declares in the device.
    externals::Dict{String, String}
    # The structured IR of the kernels compiled so far, by signature: the `Tuple` of the
    # types of the function and its arguments. The cores mostly run the same few kernels,
    # and lowering a kernel only reads its IR.
    structured::Dict{Type, RegionIR.IR}
end
DesignContext() = DesignContext(Dict{String, String}(), Dict{Type, RegionIR.IR}())

"""
    CoreContext(design, endpoints = Dict())

What the kernels of one core of a design share while they are compiled.
"""
mutable struct CoreContext
    const design::DesignContext
    # How the operations of the core need the vector unit to round halves, which is one
    # setting of a core: `:up`, `:even`, or `nothing` if either will do (see `round_halves!`).
    halves::Union{Nothing, Symbol}
    # The names of the core's endpoints that have others than their FIFOs, by the
    # FIFO's: those that a memory tile's program feeds (see `kept_endpoint`).
    const endpoints::Dict{String, String}
    # The views of tiles that the code of the core has made (see `tile_view`): for the MLIR
    # value of each, the buffer it is a view of and the offset of its first element
    # in that buffer, an `Int` or an MLIR value. A `memref.reinterpret_cast` places its
    # result from the start of a buffer, not from the start of the memref it is
    # given, so a view of a view is made from the buffer.
    const views::Dict{IR.Value, Tuple{IR.Value, Any}}
end
CoreContext(design::DesignContext, endpoints = Dict{String, String}()) =
    CoreContext(design, nothing, endpoints, Dict{IR.Value, Tuple{IR.Value, Any}}())

# The core body of a worker: an unbounded scf.for, so the core loops forever and is
# paced by FIFO backpressure. Each iteration either acquires one tile per endpoint,
# runs the kernel and releases them, or runs the worker's own program, which does
# its acquiring and releasing itself.
function emit_core_body!(ctx::IR.Context, core::CoreContext, @nospecialize(w::Worker), scratch::Vector{IR.Value})
    body = IR.Block(IR.Type[], IR.Location[])

    lower = arith.constant(;
        value = IR.Attribute(0, IR.IndexType(; context = ctx)), location = loc(ctx)
    )
    upper = arith.constant(;
        value = IR.Attribute(typemax(Int), IR.IndexType(; context = ctx)), location = loc(ctx)
    )
    step = arith.constant(;
        value = IR.Attribute(1, IR.IndexType(; context = ctx)), location = loc(ctx)
    )
    push!(body, lower)
    push!(body, upper)
    push!(body, step)

    loop_body = IR.Block([IR.IndexType(; context = ctx)], [loc(ctx)])
    emit_loop_body!(ctx, core, loop_body, w, scratch)
    push!(loop_body, scf.yield(IR.Value[]; location = loc(ctx)))
    push!(
        body, scf.for_(
            IR.result(lower, 1), IR.result(upper, 1), IR.result(step, 1), IR.Value[];
            region = region(loop_body), results = IR.Type[], location = loc(ctx),
        )
    )
    push!(body, end_op(ctx))
    carry_pointers!(ctx, core, body)

    return region(body)
end

# The code of one turn of the worker `w` of the core `core`, into `loop_body`.
function emit_loop_body!(ctx::IR.Context, core::CoreContext, loop_body::IR.Block, @nospecialize(w::Worker), scratch::Vector{IR.Value})
    if w.manual
        handles = Any[handle_type(ep, i) for (i, ep) in enumerate(w.endpoints)]
        argtypes = Tuple{handles..., w.scratch..., map(typeof, w.args)...}
        fifos = String[ep.fifo.name for ep in w.endpoints]
        compile_kernel!(ctx, loop_body, w.kernel, argtypes, scratch; fifos, core)
    else
        tiles = IR.Value[]
        for ep in w.endpoints
            T = tiletype(ep)
            acquire = objectfifo_acquire_op(ctx, core, ep.fifo.name, ep.port, memref_type(ctx, T))
            push!(loop_body, acquire)
            push!(tiles, IR.result(acquire, 1))
        end

        argtypes = Tuple{map(tiletype, w.endpoints)...}
        compile_kernel!(ctx, loop_body, w.kernel, argtypes, tiles; core)

        for ep in w.endpoints
            push!(loop_body, objectfifo_release_op(ctx, core, ep.fifo.name, ep.port, 1))
        end
    end
    return nothing
end

# The buffer descriptor of one part of a host transfer: offset, length and the four
# `(size, stride)` dimensions the shim DMA takes, outermost first, in elements of
# the host buffer.
function transfer_bd(p::Program, t::Transfer, (arg, pattern)::Pair, step::Int)
    A = p.argtypes[arg]
    T = eltype(A)
    name = t.endpoint.fifo.name
    what = "the transfer between host buffer $arg and \"$name\""
    pattern = access_pattern(pattern, size(A))
    (length(pattern) * sizeof(T)) % 4 == 0 || error(
        "IRON: $what moves $(length(pattern) * sizeof(T)) bytes, which is not a whole \
        number of 32-bit words"
    )
    dims = hardware_dims(pattern, T, SHIM_DMA; what)
    # A contiguous transfer is one run; the three outer dimensions are degenerate.
    isempty(dims) && (dims = [(length(pattern), 1)])
    while length(dims) < 4
        pushfirst!(dims, (1, 0))
    end
    if step != 0
        # The outermost dimension goes on by one each time that the task runs the descriptor.
        (step > 0 && step * sizeof(T) % 4 == 0 && step * sizeof(T) ÷ 4 <= SHIM_DMA.max_stride) || error(
            "IRON: $what steps by $step elements, which is not a positive whole number of 32-bit words up to $(SHIM_DMA.max_stride)"
        )
        # The first run is within the buffer (`access_pattern`), and the runs go upwards.
        last = pattern.offset + sum(((n, stride),) -> (n - 1) * stride, pattern.dims; init = 0) + (t.repeat - 1) * step
        last < prod(size(A)) || error(
            "IRON: $what steps by $step elements $(t.repeat) times, up to element $(last + 1) of the buffer, which has $(prod(size(A)))"
        )
        dims[1] = (t.repeat, step)
    end
    return pattern.offset, length(pattern), dims
end

# The runtime sequence of `p`. `kept` has the parts of the design for its links that keep what they
# are sent (see `kept_design!`), and `allocation` tells by which name the design has a FIFO of the
# host's.
function emit_runtime_sequence!(ctx::IR.Context, p::Program, kept::AbstractDict; allocation = identity)
    arg_types = IR.Type[memref_type(ctx, T) for T in p.argtypes]
    body = IR.Block(arg_types, [loc(ctx) for _ in arg_types])

    programs = Dict{String, KeptProgram}(only(l.inputs).name => KeptProgram(l) for l in p.runtime.links if is_kept(l))
    # The tasks of these programs that are configured, in their order there.
    kept_tasks = Dict(name => IR.Value[] for name in keys(programs))
    tasks = Dict{Transfer, IR.Value}()
    outstanding = Transfer[]
    retire!(t) = filter!(!=(t), outstanding)
    # The bytes that the transfers of each endpoint move. One object may take
    # several of them, but they end with a whole one.
    moved = Dict{Any, Int}()
    part_bytes((arg, pattern)) = length(access_pattern(pattern, size(p.argtypes[arg]))) * sizeof(eltype(p.argtypes[arg]))
    # What is sent on the links whose memory tile keeps it, `(elements, repeat)`, and was not started yet.
    coming = Dict{String, Vector{Tuple{Int, Int}}}(name => Tuple{Int, Int}[] for name in keys(programs))
    for step in p.runtime.sequence
        step isa Transfer && haskey(coming, step.endpoint.fifo.name) || continue
        push!(coming[step.endpoint.fifo.name], (sum(part_bytes, step.parts) ÷ sizeof(eltype(tiletype(step.endpoint))), step.repeat))
    end
    for step in p.runtime.sequence
        if step isa Transfer
            # One block per part, each handing over to the next.
            blocks = [IR.Block(IR.Type[], IR.Location[]) for _ in step.parts]
            bytes = sum(part_bytes, step.parts)
            moved[step.endpoint] = get(moved, step.endpoint, 0) + bytes * step.repeat
            repeat = step.repeat
            name = step.endpoint.fifo.name
            program, whole = get(programs, name, nothing), nothing
            if program !== nothing
                all(iszero, step.steps) || error(
                    "IRON: the parts of a transfer on \"$name\" step, but its memory tile keeps \
                    what it is sent, and sends the same again: use a transfer for each run"
                )
                next = coming[name]
                elements, _ = popfirst!(next)
                repeat = kept_host_repeat(program.link, elements, repeat)
                patterns = [access_pattern(pattern, size(p.argtypes[arg])) for (arg, pattern) in step.parts]
                whole = kept_whole(program.link, patterns, eltype(p.argtypes[first(first(step.parts))]), elements, step.repeat)
                configured = kept_tasks[name]
                for i in kept_transfer!(program, elements, step.repeat, next; whole = whole !== nothing)
                    if i > length(configured)
                        task = push!(body, kept_task_op(ctx, kept[name], last(program.tasks[i])))
                        push!(configured, IR.result(task, 1))
                    end
                    push!(body, dma_start_task_op(ctx, configured[i]))
                end
            end
            for (i, part) in enumerate(whole === nothing ? step.parts : [first(only(step.parts)) => whole])
                offset, len, dims = transfer_bd(p, step, part, step.steps[i])
                push!(blocks[i], dma_bd_op(ctx, IR.argument(body, part.first), dims, len; offset))
            end
            # A task only needs a completion token when the sequence may wait on it.
            task = dma_configure_task_op(
                ctx, allocation(name), descriptor_chain(ctx, blocks);
                issue_token = step.wait, repeat,
            )
            push!(body, task)
            push!(body, dma_start_task_op(ctx, IR.result(task, 1)))
            tasks[step] = IR.result(task, 1)
            push!(outstanding, step)
        elseif step isa Await
            push!(body, dma_await_task_op(ctx, tasks[step.transfer]))
            retire!(step.transfer)
            step.transfer.endpoint.port === Consume && foreach(note_result!, values(programs))
        else
            push!(body, dma_free_task_op(ctx, tasks[step.transfer]))
            retire!(step.transfer)
        end
    end

    for (endpoint, bytes) in moved
        object_bytes = sent_length(endpoint.fifo) * sizeof(eltype(tiletype(endpoint)))
        bytes % object_bytes == 0 || error(
            "IRON: the transfers on \"$(endpoint.fifo.name)\" move $bytes bytes, \
            which is not a whole number of the FIFO's $object_bytes-byte objects"
        )
    end

    # Those of the rings that the design runs by itself are among the descriptors of a channel.
    (; channel_descriptors) = NPU2_MEMORY_TILE
    for (name, program) in programs
        most = maximum(descriptors_used(program))
        most <= channel_descriptors || error(
            "IRON: the transfers of the memory tile of \"$name\" in one direction take $most buffer descriptors, \
            and a channel has $channel_descriptors"
        )
    end

    # Await the outstanding tasks that asked for it, every drain among them, then
    # release the ones that did not: awaiting a task also frees it, so freeing it
    # again would be a double free.
    for t in outstanding
        t.wait && push!(body, dma_await_task_op(ctx, tasks[t]))
    end
    for t in outstanding
        t.wait || push!(body, dma_free_task_op(ctx, tasks[t]))
    end
    for name in sort!(collect(keys(programs))), task in kept_tasks[name]
        push!(body, dma_free_task_op(ctx, task))
    end

    return runtime_sequence_op(ctx, "sequence", region(body))
end

"""
    generate_sequence(program; ctx = IRON.context()) -> String

The runtime sequence of `program` alone, as the text of its
`aie.runtime_sequence` op: the host's DMA program, without compiling a core. This
is what changes between programs that differ only in their host transfers and the
sizes of their buffers (see [`instructions`](@ref)).
"""
function generate_sequence(p::Program; ctx::IR.Context = context())
    check_sequence(p)
    # The sequence uses parts of the memory tiles, which are in a device around it.
    device = IR.Block(IR.Type[], IR.Location[])
    tile(type) = IR.result(push!(device, logical_tile_op(ctx, type)), 1)
    kept = Dict{String, KeptParts}(
        only(l.inputs).name => kept_design!(device, ctx, l, tile(MemTile), tile(ShimNOCTile), Pair{Int, IR.Value}[])
            for l in p.runtime.links if is_kept(l)
    )
    op = push!(device, emit_runtime_sequence!(ctx, p, kept))
    device_op(ctx, p.device, p.name, region(device))
    IR.verify(op) || error("IRON: generated an invalid runtime sequence (see the diagnostics above)")
    return string(op)
end

"""
    generate_mlir(program; canonicalize = true, ctx = IRON.context()) -> String

Compile `program` -- including its Julia kernels -- to MLIR and return the module
as text, ready for `aie-opt`/`aiecc`.

`canonicalize` folds constants and merges repeated values in the emitted kernels;
see [`canonicalize!`](@ref). Pass `false` to see exactly what the kernel compiler
emitted.

The upstream ops print with their custom assembly, while the `aie` ops print in
generic form because this context does not have the dialect registered. `aie-opt`,
which does, accepts either.
"""
function generate_mlir(p::Program; canonicalize::Bool = true, ctx::IR.Context = context())
    check_supported(p)
    rt = p.runtime
    device_body = IR.Block(IR.Type[], IR.Location[])
    logical_tile!(type; kwargs...) = (
        op = logical_tile_op(ctx, type; kwargs...); push!(device_body, op); IR.result(op, 1)
    )

    # One compute tile per worker, one memory tile per link and one shim tile per
    # FIFO the host fills or drains. They are logical tiles: `aiecc` assigns the
    # coordinates a worker does not fix, and merges memory and shim tiles onto
    # physical ones as DMA channels allow.
    core_tiles = IR.Value[
        logical_tile!(CoreTile; col = w.tile[1], row = w.tile[2]) for w in rt.workers
    ]
    link_tiles = IR.Value[logical_tile!(MemTile; col = l.col) for l in rt.links]
    all_fifos = fifos(p)
    shim_tiles = Dict{String, IR.Value}()
    for fifo in all_fifos
        producers, consumers = holders(p, fifo.name)
        if producers[1].kind === :host || consumers[1].kind === :host
            shim_tiles[fifo.name] = logical_tile!(ShimNOCTile)
        end
    end
    tile_of(h::Holder, name) =
        h.kind === :worker ? core_tiles[h.index] :
        h.kind === :link ? link_tiles[h.index] : shim_tiles[name]

    kept = Set(f.name for l in rt.links if is_kept(l) for f in (only(l.inputs), only(l.outputs)))
    for fifo in all_fifos
        fifo.name in kept && continue
        producers, consumers = holders(p, fifo.name)
        dims_to_stream, pads = sent_dims(p, fifo, producers[1])
        push!(
            device_body, objectfifo_op(
                ctx, fifo.name, tile_of(producers[1], fifo.name),
                IR.Value[tile_of(h, fifo.name) for h in consumers],
                objectfifo_type(ctx, tiletype(fifo)), fifo.depth;
                consumer_type = fifo.consumer === tiletype(fifo) ? nothing :
                    objectfifo_type(ctx, fifo.consumer),
                consumer_depth = fifo.consumer_depth, repeat = fifo.repeat,
                dims_to_stream, pads,
                dims_from_stream = stream_dims(fifo, fifo.from_stream, consumers[1], "from_stream"),
            )
        )
    end

    kept_parts = Dict{String, KeptParts}()
    for (l, tile) in zip(rt.links, link_tiles)
        if is_kept(l)
            from, to = only(l.inputs).name, only(l.outputs).name
            haskey(shim_tiles, from) || error("IRON: a memory tile keeps what the host sends, and \"$from\" has another producer")
            workers = Int[h.index for h in last(holders(p, to)) if h.kind === :worker]
            kept_parts[from] = kept_design!(device_body, ctx, l, tile, shim_tiles[from], [w => core_tiles[w] for w in workers])
            continue
        end
        push!(
            device_body, objectfifo_link_op(
                ctx, String[f.name for f in l.inputs], String[f.name for f in l.outputs],
                l.src_offsets, l.dst_offsets,
            )
        )
    end

    design = DesignContext()
    for (i, (w, tile)) in enumerate(zip(rt.workers, core_tiles))
        # A worker's scratch tiles are buffers of its tile, named after its position
        # among the workers.
        scratch = map(enumerate(w.scratch)) do (j, T)
            op = buffer_op(ctx, tile, "scratch$(i)_$j", memref_type(ctx, T))
            push!(device_body, op)
            IR.result(op, 1)
        end
        endpoints = Dict{String, String}(ep.fifo.name => kept_endpoint(ep.fifo, i) for ep in w.endpoints if ep.fifo.name in kept)
        body = emit_core_body!(ctx, CoreContext(design, endpoints), w, collect(IR.Value, scratch))
        push!(device_body, core_op(ctx, tile, body; stack_size = w.stack_size))
    end
    # The functions the cores call by name, declared without a body.
    for name in sort!(collect(keys(design.externals)))
        # A quotient that is the same in all iterations of a loop is moved out of it, as a division is.
        pure = name in values(LONG_QUOTIENTS) ? ("llvm.readnone", "llvm.no_unwind", "llvm.will_return") : ()
        push!(
            device_body, create_op(
                "func.func", loc(ctx);
                regions = [IR.Region()],
                attributes = IR.NamedAttribute[IR.NamedAttribute(a, IR.Attribute(API.mlirUnitAttrGet(ctx))) for a in pure],
                properties = [
                    "sym_name" => IR.Attribute(name; context = ctx),
                    "function_type" => parse(IR.Attribute, design.externals[name]; context = ctx),
                    "sym_visibility" => IR.Attribute("private"; context = ctx),
                ],
            )
        )
    end

    push!(device_body, emit_runtime_sequence!(ctx, p, kept_parts))
    push!(device_body, end_op(ctx))

    mod = IR.Module(loc(ctx))
    push!(IR.body(mod), device_op(ctx, p.device, p.name, region(device_body)))

    # Verification only covers the upstream ops -- the aie ops are unregistered here
    # and carry no verifier -- but that is enough to catch a malformed kernel before
    # it reaches aiecc, where the same mistake surfaces far less legibly.
    IR.verify(IR.Operation(mod)) || error(
        "IRON: generated an invalid MLIR module (see the diagnostics above)"
    )
    canonicalize && canonicalize!(mod, ctx)

    # The MLIR of this process and the newer one of `aiecc` write the alignment of an
    # `llvm.load` or `llvm.store` in two ways. Both read the generic form of the operation.
    return replace(
        string(IR.Operation(mod)), "\"$EXTERNAL_CALL\"" => "\"func.call\"",
        r"llvm\.load (%\S+) \{(alignment = \d+ : i64)\} : (\S+) -> (.*)" =>
            s"\"llvm.load\"(\1) <{\2, ordering = 0 : i64}> : (\3) -> \4",
        r"llvm\.store (%\S+), (%\S+) \{(alignment = \d+ : i64)\} : (.*)" =>
            s"\"llvm.store\"(\1, \2) <{\3, ordering = 0 : i64}> : (\4) -> ()",
    )
end
