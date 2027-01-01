# The design that runs tile kernels on the whole NPU2 array, and the transfers
# of a launch on it.
#
# A column of the array takes a range of the grid, and each of its four cores
# has
#
#   * a stream of its own, which the host sends through the column's memory
#     tile in objects of four chunks, one for each core, and the memory tile
#     splits: the header of a stage, and the tiles that depend on the grid point,
#   * a stream that the memory tile broadcasts to the column's cores: the tiles
#     that do not depend on the grid point, and
#   * a stream of results, which the memory tile joins with those of the other
#     cores into the column's stream to the host.
#
# One design runs every kernel it was made for, on grids and arrays of any
# size: a core is told by a header which kernel a stage runs and for which grid
# points, and the runtime sequence of a launch is what differs. The sequence is
# derived from the indices of the kernel's loads and stores (`analysis.jl`).

# The least stack a core of a tile design is given; it can have what its buffers
# leave of its memory (see `bank_stack`), but for `TILE_CORE_DATA` bytes, which are left for the
# constants that the compiled code of a kernel keeps in memory.
const TILE_STACK = 2048
const TILE_CORE_DATA = 256

# The stack that the cores of `design` are built with first: one of the four banks of a core's memory. Two
# loads, or a load and a store, take one cycle only from different banks, and `aiecc` deals the buffers of a core
# to the banks that its stack leaves: with a larger stack, more of them share a bank.
bank_stack(design) = min(design.most_stack, CORE_MEMORY ÷ 4)

"""
    TileDesign

The cores of a design for tile kernels: `plans` are the kernels a core runs,
the position of each being its kind in a header, `streams` the streams of a
core, `words` the words of a header, and `pool` the buffers of a core.
`results` is how many objects a core has on its stream of results: two, so that
it computes the next while one is sent, or one where its memory has no room for
two, and then it waits for each to be sent. `held` is how many tiles of a core's
own an object of the host's has, which a memory tile holds: 1, or more in a
design over rows (see [`most_held`](@ref)). `kept` is how many bytes of the memory tile of a
column keep what its cores share, to send it again (see [`launch_kept`](@ref)), or 0.
"""
struct TileDesign
    plans::Vector{CorePlan}
    streams::CoreStreams
    shared::Bool                # whether a kernel loads tiles that the cores of a column share
    rows::Bool                  # whether a core's own stream is that of its row (see `row_kernel`)
    words::Int
    pool::Vector{Type}
    most_stack::Int             # what the buffers of a core leave for its stack (see `bank_stack`)
    results::Int
    held::Int
    kept::Int
    cols::Int                   # the columns of the array that it takes up, from the first on
    borders::NTuple{3, Border}  # the rows of the tiles of each stream that memory tiles pad or cut (see `launch_borders`)
end

# --- rows that memory tiles pad and cut ---

has_border(design::TileDesign, slot::Int) = design.borders[slot] != NO_BORDER

# The elements that the host sends or takes for an object of the stream `slot` of a core.
function host_chunk(design::TileDesign, slot::Int)
    chunk, border = design.streams.chunks[slot], design.borders[slot]
    return border == NO_BORDER ? chunk : chunk ÷ border.core * border.host
end

# The runs of the FIFO on `slot` between a memory tile and cores or the host (`resize` of an
# `ObjectFifo`), in elements.
function border_runs(design::TileDesign, slot::Int)
    has_border(design, slot) || return nothing
    host, core = map(words -> words * 4 ÷ sizeof(design.streams.eltypes[slot]), (design.borders[slot].host, design.borders[slot].core))
    return slot == OUT_STREAM ? core => host : host => core
end

aligned_bytes(bytes::Integer) = cld(bytes, 64) * 64
chunk_bytes(s::CoreStreams, slot::Int) = s.chunks[slot] * sizeof(s.eltypes[slot])

"""
    CoreRoom

The memory that a core of a tile design needs, in bytes: two objects on each of
its two streams of operands and `results` on that of results (`fifos`), its
buffers (`buffers`) and the words of a header (`header`). Every buffer starts at
a multiple of 64 bytes. [`fits`](@ref) says whether a core has it.
"""
struct CoreRoom
    results::Int
    fifos::Int
    buffers::Int
    header::Int
end

# The bytes of a core that a design takes up: all but the stack and the
# constants, and with the least that is left for those.
used_bytes(room::CoreRoom) = room.fifos + room.buffers + room.header
needed_bytes(room::CoreRoom) = used_bytes(room) + TILE_STACK + TILE_CORE_DATA

"""
    fits(room::CoreRoom) -> Bool

Whether a core has the memory that `room` says a design needs.
"""
fits(room::CoreRoom) = needed_bytes(room) <= CORE_MEMORY

"""
    core_room(streams, pool, words; shared) -> CoreRoom

What a core with `streams`, the buffers `pool` and headers of `words` words
needs, with a stream of what the cores of a column share if `shared`: with two
objects of results if it has room for them, or else with one.
"""
function core_room(streams::CoreStreams, pool::Vector{Type}, words::Int; shared::Bool)
    two = core_room(streams, pool, words, 2; shared)
    return fits(two) ? two : core_room(streams, pool, words, 1; shared)
end
function core_room(streams::CoreStreams, pool::Vector{Type}, words::Int, results::Int; shared::Bool)
    fifos = sum((slot == OUT_STREAM ? results : 2) * aligned_bytes(chunk_bytes(streams, slot)) for slot in 1:3 if shared || slot != SHARED_STREAM)
    buffers = sum(aligned_bytes(length(T) * sizeof(eltype(T))) for T in pool; init = 0)
    return CoreRoom(results, fifos, buffers, aligned_bytes(4 * words))
end

"""
    Unfit

That kernels are not one design, and `why`. `room` is what a core lacks memory
for, or `nothing` if it lacks something else. The planner compares and reads
these; where a design has to be made, it is a `KernelError` (see `or_throw`).
"""
struct Unfit
    why::String
    room::Union{Nothing, CoreRoom}
end
Unfit(why::AbstractString) = Unfit(why, nothing)
KernelError(unfit::Unfit) = KernelError(unfit.room === nothing ? unfit.why : "$(unfit.why). Use smaller tiles")

# The design or the plans that were made, or the error that says why there are none.
or_throw(x) = x
or_throw(unfit::Unfit) = throw(KernelError(unfit))

# The design whose cores run `plans`; an error if it is none.
TileDesign(plans::Vector{CorePlan}; options...) = or_throw(fitted_design(plans; options...))

"""
    fitted_design(plans; rows = false, held = 1, kept = false, cols = CORE_COLUMNS, borders = NO_BORDERS) -> Union{TileDesign, Unfit}
    fitted_design(kernels; options, held = 1, kept = false, borders = NO_BORDERS)

The [`TileDesign`](@ref) whose cores run `plans`, on `cols` columns of the array, or the
plans of `kernels`, or why it does not fit a core.
"""
function fitted_design(
        plans::Vector{CorePlan}; rows::Bool = false, held::Int = 1, kept::Bool = false, cols::Int = CORE_COLUMNS, borders = NO_BORDERS,
    )
    isempty(plans) && error("IRON: a tile design runs at least one kernel")
    streams = first(plans).streams
    all(p -> p.streams == streams, plans) || error("IRON: the kernels of a tile design are planned for the same streams")
    for slot in 1:3
        chunk_bytes(streams, slot) % 4 == 0 || return Unfit(
            "an object of the stream $(STREAM_NAMES[slot]) of a core has $(streams.chunks[slot]) \
            elements of $(latest_string(streams.eltypes[slot])), which is not a whole number of 32-bit words"
        )
    end
    words = HEADER_FIXED + maximum(p -> length(p.fields), plans)
    pool = core_pool(plans)
    length(pool) <= TILE_POOL ||
        return Unfit("the kernels of this tile design keep $(length(pool)) tiles at once in a core, which has at most $TILE_POOL")
    shared = any(p -> any(a -> access_slot(a) == SHARED_STREAM, p.kernel.accesses), plans)
    (rows && !(shared && all(p -> row_kernel(p.kernel), plans))) &&
        error("IRON: the kernels of a tile design over rows load tiles of the cores of a row and of a column (see `row_kernel`)")
    rows && cols < CORE_ROWS && return Unfit(
        "a tile design over rows sends the tiles of each of the $CORE_ROWS rows of cores through a column of the array \
        of its own, so it takes at least $CORE_ROWS columns, and is given $cols"
    )
    room = core_room(streams, pool, words; shared)
    fits(room) || return Unfit(
        "a core of this tile design needs $(needed_bytes(room)) bytes of its $CORE_MEMORY: \
        $(room.fifos) for two objects on each of its streams of operands and one on that of results \
        ($(join((string(chunk_bytes(streams, slot)) for slot in 1:3 if shared || slot != SHARED_STREAM), ", ")) bytes an object), \
        $(room.buffers) for the tiles its kernels keep \
        ($(join((string(nameof(p.kernel.f), ": ", sum(sizeof, p.buffers; init = 0)) for p in plans), ", "))), \
        $(room.header) for a header, $TILE_STACK of stack and $TILE_CORE_DATA for constants",
        room,
    )
    most_stack = TILE_STACK + (CORE_MEMORY - needed_bytes(room)) ÷ 64 * 64
    held == 1 || rows || error("IRON: only a design over rows has several tiles in an object of the host's")
    kept && !rows && error("IRON: only a design over rows keeps what the cores of a column share in memory tiles")
    return TileDesign(plans, streams, shared, rows, words, pool, most_stack, room.results, held, kept ? kept_bytes(streams, held) : 0, cols, borders)
end

# The memory of a memory tile, in bytes.
const MEMORY_TILE_BYTES = 512 * 1024
# What the halves of a buffer that keeps what a column shares are whole numbers of.
const KEPT_BLOCK = 1024

# The bytes that a memory tile needs which has the stream of a row, in objects of
# `row` bytes, besides those of its column: two objects of each, of `shared` bytes
# and of `out` bytes from every core.
memory_tile_bytes(row::Int, shared::Int, out::Int) = 2 * (row + shared + CORE_ROWS * out)
memory_tile_bytes(s::CoreStreams, held::Int) =
    memory_tile_bytes(held * chunk_bytes(s, OWN_STREAM), chunk_bytes(s, SHARED_STREAM), chunk_bytes(s, OUT_STREAM))

# The bytes that a memory tile has for what the cores of a column share, beside the stream of
# a row and the results: two halves, since one is written while the other is read, or 0 if there
# is no room for them or a half does not have an object. Halves of whole banks of the memory are
# not faster, and leave less room: the weights of 4608x4224x4224 in tiles of (64, 88, 128) with
# results of `Int32` only fit without, and the product took 5.4 ms with them kept on NPU2 (Strix), and
# 8.7 with them sent for every group.
kept_bytes(s::CoreStreams, held::Int) =
    kept_bytes(held * chunk_bytes(s, OWN_STREAM), chunk_bytes(s, SHARED_STREAM), chunk_bytes(s, OUT_STREAM))
function kept_bytes(row::Int, shared::Int, out::Int)
    half = max(MEMORY_TILE_BYTES - memory_tile_bytes(row, 0, out), 0) ÷ (2 * KEPT_BLOCK) * KEPT_BLOCK
    return half < shared ? 0 : 2 * half
end

# How a memory tile puts an object of `held` tiles of a core's own, each a
# matrix of `rows x columns`, whose columns are those of all tiles, in the order
# of the tiles.
held_view((rows, columns)::Tuple{Int, Int}, held::Int) =
    x -> PermutedDimsArray(reshape(x, rows, held, columns), (1, 3, 2))

"""
    most_held(kernels, streams) -> Int

How many tiles of a core's own an object of the host's can have in a design over
rows for `kernels` with `streams`, which a memory tile then holds and sends one
after the other: as many as the `hold` of the loads on that stream has (see
[`nt.load`](@ref)), or 1 if the design cannot. All those loads have to have
the same tiles, each an object of the stream with columns of whole 32-bit
words, and the same `hold`, and each is alone in the innermost loop around it, which goes over the tiles of rows
from the first; and the memory tile needs room for two such objects. Whether
the sizes of a launch allow it is up to [`launch_held`](@ref).
"""
function most_held(kernels::Vector{TileKernel}, streams::CoreStreams)
    found = Set{Tuple{Int, Vector{Int}, Type}}()
    for kernel in kernels
        own = filter(a -> access_slot(a) == OWN_STREAM, kernel.accesses)
        for a in own
            (a.hold > 0 && !isempty(a.loops) && tile_bytes(a) == chunk_bytes(streams, OWN_STREAM)) || return 1
            loop = last(a.loops)
            steps(i) = coefficient(i, LoopCounter(loop))
            (a.index[1] == Affine(1, Dict{IndexVariable, Int}(LoopCounter(loop) => 1)) && steps(a.index[2]) == 0) || return 1
            any(b -> b.number != a.number && loop in b.loops, own) && return 1
            # As many tiles in every iteration of the loops around it.
            (isempty(kernel.loops[loop].along) && all(((c, _),) -> isempty(c.along), a.under)) || return 1
            push!(found, (a.hold, a.shape, a.eltype))
        end
    end
    length(found) == 1 || return 1
    hold, shape, T = only(found)
    first(shape) * sizeof(T) % 4 == 0 || return 1
    held = hold ÷ first(shape)
    memory_tile_bytes(streams, held) <= MEMORY_TILE_BYTES || return 1
    order = in_strips(streams, OWN_STREAM) ? strip_view((hold, shape[2]), OWN_STREAM) : held_view(Tuple(shape), held)
    return memory_tile_walks(order, held * prod(shape), T) ? held : 1
end

# Whether the DMA of a memory tile reads an object of `len` elements of `T` as `order` has it.
memory_tile_walks(order, len::Int, ::Type{T}) where {T} = walks(access_pattern(order, (len,)), T, MEMTILE_DMA)

"""
    holds_whole(plan, held) -> Bool

Whether the tiles that a core loads of its own in the launch `plan` are whole
objects of `held` tiles, none of which reaches past its array.
"""
holds_whole(plan::LaunchPlan, held::Int) = all(plan.mappings) do m
    a = m.access
    access_slot(a) == OWN_STREAM || return true
    return last(m.trips) % held == 0 && last(m.trips) * a.shape[1] <= m.dims[1]
end

"""
    TileOptions(; columns = CORE_COLUMNS, rows = true, keep = nothing)
    TileOptions(options; ...)

What a launch of tile kernels may take, or `options` with some of it changed:

- `columns`: the columns of the array. A design keeps those that it was made for (see
  [`TileDesign`](@ref));
- `rows`: whether designs are made over rows where their kernels can run on one (see
  [`row_kernel`](@ref)) and `columns` is at least 4. `false` is for measuring one against the other;
- `keep`: whether memory tiles keep what a column shares and send it again: where that
  pays (`nothing`), wherever they can, or not at all.

What is kept by what launches depend on has all of them in its key.
"""
Base.@kwdef struct TileOptions
    columns::Int = CORE_COLUMNS
    rows::Bool = true
    keep::Union{Nothing, Bool} = nothing
end
TileOptions(o::TileOptions; columns = o.columns, rows = o.rows, keep = o.keep) =
    TileOptions(columns, rows, keep)

# Whether memory tiles may pad for `kernels`. Those of a design over rows cannot: they put the tiles in order.
asks_borders(kernels::Vector{TileKernel}, options::TileOptions) =
    all(k -> NPUTile.memory_tile_padding(k.f), kernels) && !over_rows(kernels, options)

"""
    launch_borders(kernels, plans, buffers, arrays, options) -> NTuple{3, Border}

The rows that memory tiles pad and cut on each stream of a design for `kernels`, all of which ask
for it ([`nt.memory_tile_padding`](@ref)), and their launches `plans`. A stream has a border if all of
its tiles start at the first row and have the same number of rows, more than their arrays, which
have the same number of rows too. `buffers` says which of `arrays` each argument of each plan is.
For anything else the host pads: an array with memory for more rows has its padding there, and
any other is copied.
"""
function launch_borders(kernels::Vector{TileKernel}, plans, buffers, arrays, options::TileOptions)
    asks_borders(kernels, options) || return NO_BORDERS
    streams = first(core_plans(kernels)).streams
    found = ntuple(_ -> Set{Border}(), 3)
    for (plan, of) in zip(plans, buffers), m in plan.mappings
        a = arrays[of[m.access.arg]]
        push!(found[access_slot(m.access)], first(memory_size(a)) == size(a, 1) ? mapping_border(streams, m) : NO_BORDER)
    end
    borders = map(some -> length(some) == 1 ? only(some) : NO_BORDER, found)
    # An array has one size for the host, so all of its tiles have the border or none.
    on, memory = Dict{Int, Bool}(), memory_of(arrays)
    for (plan, of) in zip(plans, buffers), m in plan.mappings
        bordered = borders[access_slot(m.access)] != NO_BORDER
        get!(on, memory[of[m.access.arg]], bordered) == bordered || return NO_BORDERS
    end
    return borders
end

# The border of the tiles of `m`, or `NO_BORDER` where a memory tile cannot make it.
mapping_border(streams::CoreStreams, m::TileMapping) = border_problem(streams, m) === nothing ? rows_border(m) : NO_BORDER
rows_border(m::TileMapping) = Border((rows * sizeof(m.access.eltype) ÷ 4 for rows in (m.dims[1], m.access.shape[1]))...)

# Why a memory tile cannot pad or cut the rows of the tiles of `m`, or `nothing`: it counts words,
# adds zeros at the end of a run only, and cannot do so while it puts tiles in strips.
function border_problem(streams::CoreStreams, m::TileMapping)
    a, slot = m.access, access_slot(m.access)
    host, core = m.dims[1] * sizeof(a.eltype), a.shape[1] * sizeof(a.eltype)
    object = chunk_bytes(streams, slot)
    at_start = a.index[1] == Affine(1, Dict{IndexVariable, Int}())
    (at_start && host < core) || return "not all of its tiles start at the first row and have more rows than the array"
    a.edge[1] === :pad || return "its `edge` along the rows is `:$(a.edge[1])`"
    a.padding in (:Undetermined, :Zero) || return "a memory tile adds only zeros"
    in_strips(streams, slot) && return "a memory tile puts its tiles in strips"
    host % 4 == 0 || return "$(m.dims[1]) rows are not whole words of 32 bits"
    core % 4 == 0 || return "the $(a.shape[1]) rows of a tile are not whole words of 32 bits"
    # Whole columns in every object, and whole objects in a tile.
    (object % core == 0 && tile_bytes(a) % object == 0) || return "the objects of its stream are not whole columns of it"
    (; host, core) = rows_border(m)
    resizes(slot == OUT_STREAM ? core => host : host => core, object ÷ (4 * core)) ||
        return "a memory tile adds up to $(NPU2_MEMORY_TILE.pad_words) words of 32 bits to a column, and takes columns of up to $KEPT_COUNT words"
    return nothing
end

# `plan` as the host sees it on a design with `borders`: tiles of the rows that its arrays have.
function bordered_plan(plan::LaunchPlan, borders)
    borders == NO_BORDERS && return plan
    mappings = map(plan.mappings) do m
        borders[access_slot(m.access)] == NO_BORDER && return m
        access = with_fields(m.access; shape = [m.dims[1]; m.access.shape[2:end]])
        return with_fields(m; access, padded = (m.dims[1], m.padded[2:end]...))
    end
    return with_fields(plan; mappings)
end

# `x` with other values for some of its fields.
with_fields(x::T; fields...) where {T} = T((get(fields, f, getfield(x, f)) for f in fieldnames(T))...)

"""
    launch_held(kernels, plans, options) -> Int

How many tiles of a row the memory tiles hold in the design over rows of
`kernels` for the launches `plans`: as many as the design can (see
[`most_held`](@ref)), or 1 if one of them does not have whole objects of them.
"""
function launch_held(kernels::Vector{TileKernel}, plans, options::TileOptions)
    (over_rows(kernels, options) && any(kernel -> any(a -> a.hold > 0, kernel.accesses), kernels)) || return 1
    held = most_held(kernels, first(core_plans(kernels)).streams)
    return held > 1 && all(plan -> holds_whole(plan, held), plans) ? held : 1
end

# The seconds that a launch takes longer for each stage whose sequence programs the memory tiles, and
# what sending again what they could keep takes: the seconds for each run of elements next
# to each other in host memory, of up to so many bytes. A band of more than half of what a
# memory tile has for it arrives before any of it is sent, so many bytes in a second.
# Of 222 pairs of launches of one product of `Int8` on NPU2 (Strix), with and without, the faster
# one is chosen but for nine, which lose 2 to 7%. Runs of 64 and 128 bytes were measured, no longer ones.
const KEPT_TIME = 2.4e-5
const KEPT_RUN_TIME = 1.0e-9
const KEPT_RUN_BYTES = 128
const KEPT_BAND_RATE = 1.1e11
# The buffer descriptors that the rings of a design over rows leave to the sequence of a launch.
# In a column whose memory tile also has the tiles of a row, receiving and sending are on channels
# with descriptors of their own, of which the rings of the results take 12 and 8. In the others
# they share those of one kind of channel, of which the rings take 4.
const KEPT_RECEIVE_DESCRIPTORS = NPU2_MEMORY_TILE.channel_descriptors - 12
const KEPT_SEND_DESCRIPTORS = NPU2_MEMORY_TILE.channel_descriptors - 8
const KEPT_SHARED_DESCRIPTORS = NPU2_MEMORY_TILE.channel_descriptors - 4
descriptors_fit((; received, sent)) =
    received <= KEPT_RECEIVE_DESCRIPTORS && sent <= KEPT_SEND_DESCRIPTORS && received + sent <= KEPT_SHARED_DESCRIPTORS
# The seconds that every round takes longer in which a column is sent something else before its
# band, as a bias, which takes a half of the buffer: the band of the next round arrives later.
const KEPT_BESIDE_TIME = 1.4e-5

# The column whose shim and memory tile carry the stream of row `r` of a
# design over rows on `cols` columns: one of the last four, which `launch_shares` gives the
# fewest rounds, and so the fewest transfers.
row_column(r::Int, cols::Int) = cols - CORE_ROWS + r

"""
    row_kernel(kernel) -> Bool

Whether `kernel` can run on a tile design over rows: its grid has two axes or three,
and each tile that it loads on a core's own stream depends on the first only,
the core's row. Such a design sends those tiles once to each row of the array
(the memory tile of column `r` broadcasts them to the cores of row `r`),
instead of once to each column: in every round of every column, the cores of
a row are sent the same tiles. The header of a stage is then the same for
the cores of a row, and the rounds of each column arrive on the stream of the
column (see `column_part`).
"""
function row_kernel(kernel::TileKernel)
    kernel.axes >= 2 || return false
    # Whether some points take or store more before this than others. The columns then get to the tiles of a row at
    # different times, and the sequence would wait for those before it has sent what the last column takes first.
    uneven = false
    function fits(node)
        # Twice, as what an iteration takes comes before the next.
        node isa LoopNode && return all(fits, node.body) && all(fits, node.body)
        node isa AccessNode || return all(fits, node.yes) && all(fits, node.no)
        a = kernel.accesses[node.access]
        by_point = differs_by_point(kernel, a)
        if access_slot(a) != OWN_STREAM
            uneven |= by_point
            return true
        end
        return !uneven && !by_point && !any(v -> (v isa GridAxis || v isa PointValue) && v.axis >= 2, Iterators.flatten(keys(i.terms) for i in a.index))
    end
    return all(fits, kernel.order)
end

# Whether the design of `kernels` is one over rows: all of them can run on one,
# and some load tiles that the cores of a column share. Each row's stream has a column of its own
# (see `row_column`), so it takes as many columns as there are rows.
over_rows(kernels, options::TileOptions) = options.rows && options.columns >= CORE_ROWS && all(row_kernel, kernels) &&
    any(k -> any(a -> access_slot(a) == SHARED_STREAM, k.accesses), kernels)

# Whether a design over rows pays for a launch of stages of `grids`: if each takes up more
# than half of the `cols` columns of the array that it may take. A row's tiles reach the
# cores of all columns, and with fewer what the objects of the rows take is more than they
# save: on NPU2 (Strix), products of `BFloat16` over 1 and 2 columns took up to a fifth
# longer over rows, and those of `Int8` over 5 columns a fifth less. Where only some do, it
# pays if a column waits for enough fewer bytes in those. Of the arrays of `bytes` that the
# cores of each stage load on their own streams, a column is sent all in every round, and in
# a design over rows the part of one core. It waits for the longer of that and what its
# cores share, which is `shared` times as much as the tiles of one core.
function rows_pay(grids, bytes, shared::Real, cols::Int)
    cols >= CORE_ROWS && all(grid -> length(grid) >= 2, grids) || return false
    wide(grid) = 2 * column_points(grid) > cols
    all(wide, grids) && return true
    saved = 1 - min(max(1, shared), CORE_ROWS) / CORE_ROWS
    return saved * sum((cld(column_points(grid), cols) * n for (grid, n) in zip(grids, bytes) if wide(grid)); init = 0) > ROWS_BYTES
end

# The bytes that a stream moves in the time that a design over rows costs a
# launch with stages of few columns: 13 to 23 us for networks of 2 to 4 layers on
# NPU2 (Strix).
const ROWS_BYTES = 100_000

# How many times as large as an object of a core's own stream one of the shared
# stream is (see `rows_pay`).
shared_weight(streams::CoreStreams) = chunk_bytes(streams, SHARED_STREAM) / chunk_bytes(streams, OWN_STREAM)

# The bytes of the arrays of `sizes`, in the order of `kernel.arrays`, that the
# cores load on their own streams (see `rows_pay`).
function own_bytes(kernel::TileKernel, sizes)
    own(arg) = any(a -> a.arg == arg && access_slot(a) == OWN_STREAM, kernel.accesses)
    return sum((prod(size) * sizeof(eltype(kernel.argtypes.parameters[arg])) for (arg, size) in zip(kernel.arrays, sizes) if own(arg)); init = 0)
end

# The host buffers of a tile design: the arrays of a launch, and the last one,
# which holds the headers and what pads a tile to an object.
const TILE_BUFFERS = HOST_BUFFERS
const TILE_HEADER_BUFFER = HOST_BUFFERS

# The FIFOs of a tile design.
function tile_fifos(design::TileDesign)
    s = design.streams
    wide(slot) = Tile{s.eltypes[slot], Tuple{CORE_ROWS * s.chunks[slot]}}
    cols, rows = 1:design.cols, 1:CORE_ROWS
    # Tiles in strips are columns for the host: the DMA that a core's stream
    # starts at, of a memory tile or for results of the core, reorders them.
    order(slot) = in_strips(s, slot) ? strip_view(s.strips[slot], slot) : nothing
    own, shared, out = map(order, (OWN_STREAM, SHARED_STREAM, OUT_STREAM))
    # What the host sends for the tiles of `n` cores.
    sent(slot, n) = Tile{s.eltypes[slot], Tuple{n * host_chunk(design, slot)}}
    # What the host sends a row at a time.
    row = Tile{s.eltypes[OWN_STREAM], Tuple{design.held * s.chunks[OWN_STREAM]}}
    if design.held > 1
        tile = own_shape(design)
        own = in_strips(s, OWN_STREAM) ? strip_view((design.held * tile[1], tile[2]), OWN_STREAM) : held_view(tile, design.held)
    end
    return (;
        own_in = design.rows ? ObjectFifo[ObjectFifo{row}("row_in$r") for r in rows] :
            ObjectFifo[ObjectFifo{sent(OWN_STREAM, CORE_ROWS)}("own_in$c") for c in cols],
        own = design.rows ? ObjectFifo[ObjectFifo{row}("row$r"; consumer = stream_tile(s, OWN_STREAM), to_stream = own) for r in rows] :
            ObjectFifo[ObjectFifo{stream_tile(s, OWN_STREAM)}("own$(r)_$c"; to_stream = own, resize = border_runs(design, OWN_STREAM)) for r in rows, c in cols],
        shared_in = ObjectFifo[ObjectFifo{sent(SHARED_STREAM, 1)}("shared_in$c") for c in cols if design.shared],
        shared = ObjectFifo[ObjectFifo{stream_tile(s, SHARED_STREAM)}("shared$c"; to_stream = shared, resize = border_runs(design, SHARED_STREAM)) for c in cols if design.shared],
        out = ObjectFifo[ObjectFifo{stream_tile(s, OUT_STREAM)}("out$(r)_$c"; depth = design.results, to_stream = out) for r in rows, c in cols],
        out_out = ObjectFifo[ObjectFifo{wide(OUT_STREAM)}("out_out$c"; resize = border_runs(design, OUT_STREAM)) for c in cols],
    )
end

# The rows and columns of the tiles of a core's own in a design whose memory
# tiles hold several of them, which are all the same.
own_shape(design::TileDesign) =
    Tuple{Int, Int}(first(a for p in design.plans for a in p.kernel.accesses if access_slot(a) == OWN_STREAM).shape)

# The workers and links of a tile design, whose cores have `stack` bytes of stack, in a new runtime.
function tile_runtime(design::TileDesign, stack::Int)
    f = tile_fifos(design)
    rt = Runtime()
    keys = Tuple(p.key for p in design.plans)
    # A core of a design over rows reads the rounds of its column from the shared stream.
    design.rows && (keys = (design.held, keys...))
    keys = (design.borders[OWN_STREAM], keys...)
    for c in 1:design.cols, r in 1:CORE_ROWS
        own = design.rows ? f.own[r] : f.own[r, c]
        endpoints = design.shared ? [consumer(own), consumer(f.shared[c]), producer(f.out[r, c])] :
            [consumer(own), producer(f.out[r, c])]
        worker = Worker(
            tile_core, endpoints, Val(keys);
            manual = true, tile = (c - 1, r + 1),
            scratch = (Tile{Int32, Tuple{design.words}}, design.pool...), stack_size = stack,
        )
        start!(rt, worker)
    end
    for r in 1:CORE_ROWS
        design.rows && link!(rt, f.own_in[r] => f.own[r]; col = row_column(r, design.cols) - 1)
    end
    for c in 1:design.cols
        design.rows || link!(rt, f.own_in[c] => f.own[:, c]; col = c - 1)
        design.shared && link!(rt, f.shared_in[c] => f.shared[c]; col = c - 1, design.kept)
        link!(rt, f.out[:, c] => f.out_out[c]; col = c - 1)
    end
    return rt, f
end

"""
    canonical_program(design; stack = bank_stack(design)) -> Program

The program a tile design is compiled from: its runtime sequence has one
transfer on every FIFO of the host's and is never run. The sequence of a launch
is given to [`instructions`](@ref).
"""
function canonical_program(design::TileDesign; stack::Int = bank_stack(design))
    rt, f = tile_runtime(design, stack)
    if design.rows
        foreach(r -> fill!(rt, producer(f.own_in[r]), 1; wait = true), 1:CORE_ROWS)
    end
    for c in 1:design.cols
        design.rows || fill!(rt, producer(f.own_in[c]), 1; wait = true)
        drain!(rt, consumer(f.out_out[c]), 2)
        design.shared && fill!(rt, producer(f.shared_in[c]), 3; wait = true)
    end
    argtypes = fill!(Vector{Type}(undef, TILE_BUFFERS), tiletype(f.own_in[1]))
    argtypes[2] = Tile{design.streams.eltypes[OUT_STREAM], Tuple{CORE_ROWS * host_chunk(design, OUT_STREAM)}}
    design.shared && (argtypes[3] = tiletype(f.shared_in[1]))
    return Program(npu2, rt, argtypes)
end

# --- how a grid is dealt out ----------------------------------------------------------------

# The part of a grid that a column of the array computes.
const TileShare = @NamedTuple{column::Int, base::Int, rounds::Int, step::Int}

# The share whose first round is the first of the grid.
const FIRST_ROUND = TileShare((1, 0, 1, 1))

"""
    tile_shares(points, most) -> Vector{NamedTuple}

How the `points` of a grid axis are dealt out to the columns of a tile design, `most` at most:
for every column that has any, `(column, base, rounds, step)`. Core `r` of the
column computes point `base + r + 4 step t` in round `t` (from 0), so that a
round of the column is four neighboring points. `step` is 1 here.

The rounds that cover the axis are dealt out evenly, the first columns taking
one more where they do not divide. The last column's range ends with the axis,
so it overlaps the one before it where the points are not whole rounds: those
points are computed twice, and stored twice with the same values. An axis of
fewer than four points is computed as one of four (see `grid_reach`).
"""
function tile_shares(points::Integer, most::Int)
    points = max(points, CORE_ROWS)
    rounds = cld(points, CORE_ROWS)
    cols = min(most, rounds)
    shares = TileShare[]
    given = 0
    for c in 1:cols
        r = rounds ÷ cols + (c <= rounds % cols)
        push!(shares, (column = c, base = min(CORE_ROWS * given, points - CORE_ROWS * r), rounds = r, step = 1))
        given += r
    end
    return shares
end

"""
    launch_shares(grid; most, in_turn = false) -> Vector{NamedTuple}
    launch_shares(plan::LaunchPlan; most) -> Vector{NamedTuple}

How the points of `grid` are dealt out to the columns of a tile design, `most` at most, as
[`tile_shares`](@ref) gives it. The four cores of a column have points that
differ along the first axis. With one axis, those are four neighboring points
of a round. With more, the first axis has four points, one for each core, and a
round is a point of the others, which are counted with the earlier axes fastest:
core `r` of a column computes point `(r, base + 1 + step t)` in round `t`. The rounds of a column are neighbors,
or, `in_turn`, the columns take the points one after the other, so that those
that they compute at the same time are neighbors. For a launch, see
[`deals_in_turn`](@ref).
"""
function launch_shares(grid::Dims; most::Int, in_turn::Bool = false)
    length(grid) == 1 && return tile_shares(first(grid), most)
    check_grid(grid)
    points = column_points(grid)
    cols = min(most, points)
    given = 0
    return map(1:cols) do c
        rounds = points ÷ cols + (c <= points % cols)
        share = TileShare((c, in_turn ? c - 1 : given, rounds, in_turn ? cols : 1))
        given += rounds
        share
    end
end
launch_shares(plan::LaunchPlan; most::Int) = launch_shares(plan.reach; in_turn = deals_in_turn(plan, most), most)

# The bytes from which on the columns of a matrix are long, and one in how many
# of the bytes that a launch moves have to be in such columns for its points to
# be dealt out in turn. Measured on NPU2 (Strix): of 42 sizes of products, those
# with fewer took up to 14% longer in turn, and the others up to 53% less.
const LONG_COLUMN_BYTES = 4096
const LONG_COLUMN_SHARE = 4

"""
    deals_in_turn(plan, cols) -> Bool

Whether the `cols` columns of a design take the points after the first grid axis of
the launch in turn (see [`launch_shares`](@ref)). Where those go down
the columns of a matrix, a shim tile that moves a tile of rows takes a short
run of bytes from every column of the matrix. In turn, the runs that the shim
tiles take at the same time are neighbors in host memory. As neighboring
rounds, they are as far apart as all the rounds of a column of the array.
Where the matrix has long columns, every run of a shim tile is in another page
of memory, and it is faster to have all shim tiles in the same pages. Where
its columns are short, a page has several runs of each shim tile, and
neighboring rounds are as fast or faster.
"""
function deals_in_turn(plan::LaunchPlan, cols::Int)
    length(plan.reach) >= 2 && column_points(plan.reach) > cols || return false
    dealt = filter(axis -> plan.reach[axis] > 1, 2:length(plan.reach))
    long, all = 0, 0
    for m in plan.mappings
        a = m.access
        any(in(m.axes), dealt) || continue
        # More than are moved, where the iterations of a loop differ in number: this chooses between two orders that are both right.
        bytes = tile_bytes(a) * prod(m.trips; init = 1) * (1 in m.axes ? CORE_ROWS : 1)
        all += bytes
        down = any(axis -> coefficient(a.index[1], GridAxis(axis)) != 0, dealt)
        down && m.padded[1] * sizeof(a.eltype) >= LONG_COLUMN_BYTES && (long += bytes)
    end
    return LONG_COLUMN_SHARE * long >= all > 0
end

function check_grid(grid::Dims)
    (length(grid) == 1 || grid[1] == CORE_ROWS) || throw(
        KernelError(
            "the first axis of a grid of several axes has $CORE_ROWS points, one for each core of a column; \
            the grid $grid has $(grid[1])"
        )
    )
    return nothing
end

# The grid point of core `r` of a column in round `t` (from 0), as the values
# of the grid axes.
function share_point(grid::Dims, share, r::Int, t::Int)
    length(grid) == 1 && return Dict{IndexVariable, Int}(GridAxis(1) => share.base + r + CORE_ROWS * share.step * t)
    values = Dict{IndexVariable, Int}(GridAxis(1) => r)
    n = share.base + share.step * t
    for axis in 2:(length(grid) - 1)
        n, index = divrem(n, grid[axis])
        values[GridAxis(axis)] = index + 1
    end
    values[GridAxis(length(grid))] = n + 1
    return values
end

# The points of `grid` that are dealt out to the columns: those after the first axis.
column_points(grid::Dims) = prod(Base.tail(grid))

# The axis of `grid` that a column with `share` goes along from one round to the next, and by how many
# points: the last one that it takes whole points of, so that it stays where it is along those before.
function round_axis(grid::Dims, share)
    axis, step = 2, share.step
    while axis < length(grid) && step % grid[axis] == 0
        step ÷= grid[axis]
        axis += 1
    end
    return axis, step
end

# How much something grows by from one round of a column with `share` to the next, while it grows evenly
# (see `even_rounds`), if it grows by `along(axis)` from one point along an axis of the grid to the next.
function round_step(along, grid::Dims, share)
    length(grid) == 1 && return CORE_ROWS * share.step * along(GridAxis(1))
    axis, step = round_axis(grid, share)
    return step * along(GridAxis(axis))
end

# For how many rounds of a column with `share`, from its first, the index of `a` grows by `round_step`: the
# rounds before the next point of the axis after the one that they go along. Where the index counts the
# points of both in a row, as `(nt.bid(3) - 1) * grid[2] + nt.bid(2)` does, they are one axis for it.
function even_rounds(grid::Dims, share, a::TileAccess)
    length(grid) == 1 && return share.rounds
    axis, step = round_axis(grid, share)
    points, next = grid[axis], axis + 1
    while next <= length(grid) && all(i -> coefficient(i, GridAxis(next)) == points * coefficient(i, GridAxis(axis)), a.index)
        points *= grid[next]
        next += 1
    end
    next > length(grid) && return share.rounds
    here = share.base ÷ prod(grid[2:(axis - 1)]) % points
    return (points - 1 - here) ÷ step + 1
end

"""
    grid_reach(grid, in_place = false) -> Dims

The points along every axis of `grid` that the cores compute tiles for: the
four cores of a column compute four points along the first axis, so a grid
with fewer has points past its end, whose tiles are in the padding of the
arrays, or the last tile where tiles overlap.

A stage that is computed `in_place`, in an array that it loads from and stores
into, must compute no point twice, as [`tile_shares`](@ref) deals out points
that are not whole rounds: a core could load what another has stored for the
same point. Its first axis reaches to whole rounds, past the end of the grid.
"""
grid_reach(grid::Dims, in_place::Bool = false) =
    (in_place ? cld(first(grid), CORE_ROWS) * CORE_ROWS : max(first(grid), CORE_ROWS), Base.tail(grid)...)

# Whether `kernel` loads from an array that it stores into, for the host
# buffers `buffers` of its array arguments.
in_place(kernel::TileKernel, buffers::Dict{Int, Int}) = any(kernel.accesses) do a
    a.kind === :store && any(b -> b.kind === :load && buffers[b.arg] == buffers[a.arg], kernel.accesses)
end
in_place(kernel::TileKernel) = in_place(kernel, Dict{Int, Int}(arg => arg for arg in kernel.arrays))

# --- the stages of a launch ------------------------------------------------------------------

"""
    StageLaunch

One stage of a launch on a tile design: the kernel of kind `kind` with the
plan `plan` of what it moves. `buffers` gives, for every array argument of the
kernel, the host buffer it is in, and `offsets` the element of that buffer its
first element is.
"""
struct StageLaunch
    kind::Int
    plan::LaunchPlan
    buffers::Dict{Int, Int}
    offsets::Dict{Int, Int}
end

# The loads or stores of `nodes` on stream `slot` that a launch runs, as nodes.
function stream_nodes(stage::StageLaunch, slot::Int, nodes)
    kernel, env = stage.plan.kernel, stage.plan.values
    found = Any[]
    for node in nodes
        if node isa AccessNode
            access_slot(kernel.accesses[node.access]) == slot && push!(found, node)
        elseif node isa LoopNode
            get(stage.plan.trips, node.loop, 0) > 0 || continue
            body = stream_nodes(stage, slot, node.body)
            isempty(body) || push!(found, LoopNode(node.loop, body))
        elseif isempty(node.condition.along)
            append!(found, stream_nodes(stage, slot, holds(env, node.condition) ? node.yes : node.no))
        else
            yes, no = stream_nodes(stage, slot, node.yes), stream_nodes(stage, slot, node.no)
            isempty(yes) && isempty(no) || push!(found, BranchNode(node.condition, yes, no))
        end
    end
    return found
end

# The loops around the one access of `node`, the outermost first, and the
# access, if `node` is a nest of loops around one access, none of which runs more
# or less often from one iteration of another to the next; `nothing` otherwise.
function loop_chain(kernel::TileKernel, node)
    loops = Int[]
    while node isa LoopNode
        node.loop == ROUND || !any(v -> (v isa GridAxis ? ROUND : v.loop) in loops, kernel.loops[node.loop].along) || return nothing
        push!(loops, node.loop)
        length(node.body) == 1 || return nothing
        node = only(node.body)
    end
    return node isa AccessNode ? (loops, node.access) : nothing
end

# What the transfers of one column of a stage on one stream are made from.
struct StreamContext
    design::TileDesign
    stage::StageLaunch
    slot::Int
    share::Any
    lengths::Vector{Int}        # the elements of the host buffers
    filler::Int                 # the element of the header buffer that the padding starts at
    core::Int                   # over rows, the row of a core's own stream (0: the cores of a column; -1: none)
    filled::Bool                # whether filler follows a tile that is a part of an object, even where the array goes on
end
StreamContext(design, stage, slot, share, lengths, filler, core = 0; filled = false) = StreamContext(design, stage, slot, share, lengths, filler, core, filled)

# The round of a column, as a loop around the kernel.
const ROUND = 0

stream_eltype(ctx::StreamContext) = ctx.design.streams.eltypes[ctx.slot]
# The elements that an object of the host's has for a core.
stream_chunk(ctx::StreamContext) = host_chunk(ctx.design, ctx.slot) * tiles_held(ctx)
# The tiles of a core's own that a memory tile holds, on the stream of `ctx`.
tiles_held(ctx::StreamContext) = ctx.slot == OWN_STREAM ? ctx.design.held : 1
per_core(ctx::StreamContext) = ctx.slot != SHARED_STREAM

function mapping_of(ctx::StreamContext, access::Int)
    for m in ctx.stage.plan.mappings
        m.access.number == access && return tiles_held(ctx) == 1 ? m : held_mapping(m, tiles_held(ctx))
    end
    error("IRON: a launch has no mapping for an access it makes")
end

# `m`, a load of tiles of a matrix one after another, as one of tiles of as many
# rows as `held` of them have.
function held_mapping(m::TileMapping, held::Int)
    a = m.access
    taller(dims) = [held * dims[1]; dims[2:end]]
    access = with_fields(a; shape = taller(a.shape), step = taller(a.step))
    # They are whole (see `holds_whole`).
    return with_fields(m; access, last = [typemax(Int); m.last[2:end]])
end

# Merge the dimensions of a pattern, the outermost first: one that steps over
# exactly what the next one inside it covers is one run with it.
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

# Whether the shim DMA walks `pattern` over elements of `T`.
shim_walks(pattern::AccessPattern, ::Type{T}) where {T} =
    all(((extent, stride),) -> stride >= 1, pattern.dims) && walks(pattern, T, SHIM_DMA)

# The cores whose tiles are on the stream of `ctx`.
cores_of(ctx::StreamContext) = per_core(ctx) && ctx.core == 0 ? CORE_ROWS : 1
# The cores whose tiles an object of the stream of `ctx` has, by their row.
core_rows(ctx::StreamContext) = ctx.core > 0 ? (ctx.core:ctx.core) : (1:cores_of(ctx))
# The iterations of loop `l` of a column, for `values` of the counters of the loops around it.
iterations(ctx::StreamContext, l::Int, values::Dict{IndexVariable, Int}) =
    l == ROUND ? ctx.share.rounds : loop_trips(ctx.stage.plan.values, l, values) ÷ (goes_over_held(ctx, l) ? tiles_held(ctx) : 1)
# Whether loop `l` goes over the tiles that a memory tile holds on the stream of `ctx`.
goes_over_held(ctx::StreamContext, l::Int) =
    tiles_held(ctx) > 1 && any(a -> access_slot(a) == OWN_STREAM && last(a.loops) == l, ctx.stage.plan.kernel.accesses)

# `values` for core `r` of the column, where those of the grid are of its first.
function core_values(values::Dict{IndexVariable, Int}, r::Int)
    r == 1 && return values
    return merge(values, Dict{IndexVariable, Int}(GridAxis(1) => values[GridAxis(1)] + r - 1))
end

# How much the index `a` grows by from one iteration of loop `l` to the next.
function index_step(ctx::StreamContext, a::Affine, l::Int)
    l == ROUND || return coefficient(a, LoopCounter(l))
    return round_step(axis -> coefficient(a, axis), ctx.stage.plan.reach, ctx.share)
end

# Whether the tiles of `m` step evenly along the loops `free`, `extents` times
# each, with the other variables of its index at `values`: a tile that is
# moved back to end with its array (`edge = :overlap`) does not, nor do rounds
# that take the index from one run of tiles to another (see `even_rounds`).
function steps_evenly(ctx::StreamContext, m::TileMapping, values::Dict{IndexVariable, Int}, free::Vector{Int}, extents::Vector{Int})
    a, values = m.access, merge(m.values, values)
    all(((l, n),) -> l != ROUND || n <= even_rounds(ctx.stage.plan.reach, ctx.share, a), zip(free, extents)) || return false
    return all(eachindex(a.shape)) do d
        m.last[d] == typemax(Int) && return true
        steps = [(n - 1) * index_step(ctx, a.index[d], l) * a.step[d] for (l, n) in zip(free, extents)]
        all(==(0), steps) && return true
        farthest = sum(s -> max(s, 0), steps)
        return all(r -> tile_start(m, d, core_values(values, r)) + farthest <= m.last[d], core_rows(ctx))
    end
end

# The padding of an object of `ctx`'s stream, which holds `X` elements of `T`,
# that has `elements` of a tile: a part of the header buffer of as many bytes
# as are missing.
function filler_part(ctx::StreamContext, ::Type{T}, X::Int, elements::Int) where {T}
    H = ctx.design.streams.eltypes[OWN_STREAM]
    bytes = (X - elements) * sizeof(T)
    (bytes % 4 == 0 && elements * sizeof(T) % 4 == 0) || throw(
        KernelError("a tile of $elements elements of $(latest_string(T)) is not a whole number of 32-bit words")
    )
    return TILE_HEADER_BUFFER => AccessPattern(ctx.filler, [(bytes ÷ sizeof(H), 1)])
end

"""
    access_parts(ctx, mapping, values, free, extents) -> Union{Vector, Nothing}

The parts of a transfer, each a host buffer and an `AccessPattern`, that move
the tiles of `mapping` for a column: for the loops `free` around the access
(their numbers, the outermost first, `ROUND` being the rounds of the column) as
dimensions of the patterns, `extents` iterations of each, and `values` of the
grid axis and of the other loop counters. `nothing` if no pattern of a shim DMA
walks the tiles that way, or if they do not step evenly (see `steps_evenly`):
the caller then gives the loops values, one iteration at a time.

The objects of the stream of a core's own, and of its results, pass the memory
tile four at a time, one for each core of the column.
"""
function access_parts(
        ctx::StreamContext, m::TileMapping, values::Dict{IndexVariable, Int}, free::Vector{Int} = Int[],
        extents::Vector{Int} = Int[iterations(ctx, l, values) for l in free],
    )
    a, stage = m.access, ctx.stage
    # An object in elements of the array, which a tile that is stored as its
    # bits does not share with the stream.
    T, len = a.eltype, prod(a.shape)
    X::Int = stream_chunk(ctx) * sizeof(stream_eltype(ctx)) ÷ sizeof(T)
    buffer, base = stage.buffers[a.arg], stage.offsets[a.arg]
    outer = Tuple{Int, Int}[]
    for (l, extent) in zip(free, extents)
        stride = l == ROUND ? round_step(axis -> tile_stride(m, axis), stage.plan.reach, ctx.share) : tile_stride(m, LoopCounter(l))
        extent == 1 && continue
        stride >= 1 || return nothing
        push!(outer, (extent, stride))
    end
    at = copy(values)
    for l in free
        l == ROUND || (at[LoopCounter(l)] = 0)
    end
    steps_evenly(ctx, m, at, free, extents) || return nothing
    # Where the tile of each core starts, and how far from that of the first.
    cores = cores_of(ctx)
    origins = Int[base + tile_origin(m, core_values(at, r)) for r in core_rows(ctx)]
    origin, shifts = first(origins), origins .- first(origins)
    # The dimensions of the tile, the outermost first, and of the part of it
    # that one object holds.
    strides = cumprod(Int[1; collect(Int, m.padded)[1:(end - 1)]])
    tile = Tuple{Int, Int}[(a.shape[d], strides[d]) for d in length(a.shape):-1:1]
    contiguous = length(merged_dims(tile)) == 1 && merged_dims(tile)[1][2] == 1
    pattern(offset, dims) = AccessPattern(offset, merged_dims(dims))
    part(offset, dims) = buffer => pattern(offset, dims)
    # The cores of a column as a dimension of a pattern, where their tiles are
    # a positive step apart; otherwise every core's object is a part of its own.
    stepped = cores > 1 && shifts[2] >= 1 && all(r -> shifts[r] == (r - 1) * shifts[2], 1:cores)
    core_dims = stepped ? Tuple{Int, Int}[(cores, shifts[2])] : Tuple{Int, Int}[]
    together = stepped || cores == 1

    if len >= X
        # Whole objects: `X` elements are `c` whole steps of dimension `d` of
        # the tile, with the dimensions below it whole.
        d = findfirst(eachindex(a.shape)) do e
            below = prod(a.shape[1:(e - 1)]; init = 1)
            X % below == 0 && X ÷ below <= a.shape[e] && a.shape[e] % (X ÷ below) == 0
        end
        d === nothing && throw(
            KernelError(
                "the $(a.kind) at $(a.line) moves a tile of $(join(a.shape, " x ")) in objects of $X elements, \
                which are not whole steps of one of its dimensions"
            )
        )
        c = X ÷ prod(a.shape[1:(d - 1)]; init = 1)
        above = Tuple{Int, Int}[(a.shape[e], strides[e]) for e in length(a.shape):-1:(d + 1)]
        objects = Tuple{Int, Int}[(a.shape[d] ÷ c, c * strides[d])]
        inner = Tuple{Int, Int}[(c, strides[d]); Tuple{Int, Int}[(a.shape[e], strides[e]) for e in (d - 1):-1:1]]
        if together
            p = part(origin, [outer; above; objects; core_dims; inner])
            shim_walks(p.second, T) && return Pair{Int, Any}[p]
        end
        isempty(free) || return nothing
        # One part for every object, or for every core's.
        parts = Pair{Int, Any}[]
        n = len ÷ X
        for q in 0:(n - 1)
            # The origin of object `q`: the dimensions above `d` and the steps of `d`.
            offset, rest = 0, q
            rest, k = divrem(rest, a.shape[d] ÷ c)
            offset += k * c * strides[d]
            for e in (d + 1):length(a.shape)
                rest, k = divrem(rest, a.shape[e])
                offset += k * strides[e]
            end
            if together && shim_walks(pattern(origin + offset, [core_dims; inner]), T)
                push!(parts, part(origin + offset, [core_dims; inner]))
            else
                for shift in shifts
                    p = part(origin + offset + shift, inner)
                    shim_walks(p.second, T) || throw(
                        KernelError(
                            "the $(a.kind) at $(a.line) moves a tile of $(join(a.shape, " x ")) of an array of \
                            $(join(m.padded, " x ")), which a transfer of the host does not walk: it has \
                            $(SHIM_DMA.ndims) nested dimensions, each a whole number of 32-bit words"
                        )
                    )
                    push!(parts, p)
                end
            end
        end
        return parts
    end

    # A tile that is a part of an object. A load whose tile is one run of its
    # array takes the elements after it for the rest of the object, where the
    # buffer has them.
    reach = origin + sum(((extent, stride),) -> (extent - 1) * stride, [outer; core_dims]; init = 0) + X
    if a.kind === :load && contiguous && together && reach <= ctx.lengths[buffer] && !ctx.filled
        p = part(origin, [outer; core_dims; Tuple{Int, Int}[(X, 1)]])
        shim_walks(p.second, T) && return Pair{Int, Any}[p]
    end
    isempty(free) || return nothing
    parts = Pair{Int, Any}[]
    for shift in shifts
        p = part(origin + shift, tile)
        shim_walks(p.second, T) || throw(
            KernelError("the $(a.kind) at $(a.line) moves a tile of $(join(a.shape, " x ")) that a transfer of the host does not walk")
        )
        push!(parts, p)
        push!(parts, filler_part(ctx, T, X, len))
    end
    return parts
end

# The parts that move the tiles of `nodes` on the stream of `ctx`, for `values`
# of the loop counters around them.
function stream_parts!(parts::Vector{Pair{Int, Any}}, ctx::StreamContext, nodes, values::Dict{IndexVariable, Int})
    for node in nodes
        if node isa AccessNode
            append!(parts, access_parts(ctx, mapping_of(ctx, node.access), values)::Vector)
            continue
        elseif node isa BranchNode
            stream_parts!(parts, ctx, holds(ctx.stage.plan.values, node.condition, values) ? node.yes : node.no, values)
            continue
        end
        trips, started = iterations(ctx, node.loop, values), 0
        chain = trips == 0 ? nothing : loop_chain(ctx.stage.plan.kernel, node)
        if chain !== nothing
            loops, access = chain
            m, extents = mapping_of(ctx, access), Int[iterations(ctx, l, values) for l in loops]
            at = merge(values, Dict{IndexVariable, Int}(LoopCounter(l) => 0 for l in loops if l != ROUND))
            # The iterations before the one with a tile that is moved back.
            even = something(findlast(n -> steps_evenly(ctx, m, at, loops, [n; extents[2:end]]), 1:trips), 0)
            whole = even > 0 ? access_parts(ctx, m, values, loops, [even; extents[2:end]]) : nothing
            if whole !== nothing
                append!(parts, whole)
                started = even
            end
        end
        for iteration in started:(trips - 1)
            inner = copy(values)
            if node.loop == ROUND
                merge!(inner, share_point(ctx.stage.plan.reach, ctx.share, 1, iteration))
            else
                inner[LoopCounter(node.loop)] = iteration
            end
            stream_parts!(parts, ctx, node.body, inner)
        end
    end
    return parts
end

"""
    stream_parts(ctx; round = nothing, iteration = nothing) -> Vector{Pair{Int, Any}}

The parts of the transfer of a column on the stream of `ctx` for a stage: for
all rounds of the column, or for round `round` (from 0) alone. Where every
round of the stream is the same (see `same_rounds`), the parts are those of
one round. With `iteration` (from 0), of a kernel that is one loop, they are
those of that iteration of it.
"""
function stream_parts(ctx::StreamContext; round::Union{Nothing, Int} = nothing, iteration::Union{Nothing, Int} = nothing)
    ctx.core < 0 && return Pair{Int, Any}[]
    nodes = stream_nodes(ctx.stage, ctx.slot, ctx.stage.plan.kernel.order)
    values = share_point(ctx.stage.plan.reach, ctx.share, 1, something(round, 0))
    parts = Pair{Int, Any}[]
    isempty(nodes) && return parts
    if iteration !== nothing
        loop = only(nodes)::LoopNode
        nodes, values = loop.body, merge(values, Dict{IndexVariable, Int}(LoopCounter(loop.loop) => iteration))
    end
    if round === nothing && !same_rounds(ctx.stage, ctx.slot)
        stream_parts!(parts, ctx, Any[LoopNode(ROUND, nodes)], values)
    else
        stream_parts!(parts, ctx, nodes, values)
    end
    return joined_parts(parts, ctx)
end

# The one pattern that walks what `p` and then `q` walk, or `nothing`: `q` goes
# on along the outermost dimension of `p`, or is a step from it.
function joined(p::AccessPattern, q::AccessPattern)
    ((n, stride), inner), ((more, step), rest) = (first(p.dims), p.dims[2:end]), (first(q.dims), q.dims[2:end])
    apart = q.offset - p.offset
    inner == rest && stride == step && apart == n * stride && return AccessPattern(p.offset, merged_dims([(n + more, stride); inner]))
    p.dims == q.dims && apart >= 1 && return AccessPattern(p.offset, merged_dims([(2, apart); p.dims]))
    inner == q.dims && apart == n * stride && return AccessPattern(p.offset, merged_dims([(n + 1, stride); inner]))
    return nothing
end

"""
    joined_parts(parts, ctx) -> Vector{Pair{Int, Any}}

`parts` with those that follow each other in one, where a shim DMA walks them
as one pattern. A kernel that loads the last part of its weights after a loop
over the others has them in one part of a transfer for that, as one that loads
all of them in the loop has. The fewer parts a stage has, the more often all of
it fits the buffer descriptors of the shim tiles at once.
"""
function joined_parts(parts::Vector{Pair{Int, Any}}, ctx::StreamContext)
    eltypes = Dict{Int, Type}(ctx.stage.buffers[m.access.arg] => m.access.eltype for m in ctx.stage.plan.mappings)
    # Each pass joins what the one before it made: the tiles of a round, then rounds.
    count = 0
    while length(parts) != count
        count, out = length(parts), Pair{Int, Any}[]
        for part in parts
            if !isempty(out) && first(out[end]) == first(part) && haskey(eltypes, first(part))
                whole = joined(out[end].second, part.second)
                if whole !== nothing && shim_walks(whole, eltypes[first(part)])
                    out[end] = first(part) => whole
                    continue
                end
            end
            push!(out, part)
        end
        parts = out
    end
    return parts
end

"""
    repeated_parts(parts, again = 1) -> Vector{Tuple{Vector{Pair{Int, Any}}, Int}}

The transfers that move `parts` `again` times over: each the parts of one and
how many times it runs. Parts that recur one after the other, as those of the
weights do for every group of columns, take their buffer descriptors only
once. A DMA channel queues few transfers (see `QUEUED_ROUNDS`): where these
would be more, they are one of all parts.
"""
function repeated_parts(parts::Vector{Pair{Int, Any}}, again::Int = 1)
    runs, i, n = Tuple{Vector{Pair{Int, Any}}, Int}[], 1, length(parts)
    # Equal parts have the same number, and `next` is where each occurs again.
    numbers = Dict{Tuple{Int, Int, Vector{Tuple{Int, Int}}}, Int}()
    ids = Int[get!(numbers, (b, p.offset, p.dims), length(numbers) + 1) for (b, p) in parts]
    next, seen = zeros(Int, n), zeros(Int, length(numbers))
    for k in n:-1:1
        next[k], seen[ids[k]] = seen[ids[k]], k
    end
    # More runs than this are one transfer of all parts.
    most = again == 1 ? QUEUED_ROUNDS : 1
    while i <= n
        width, times = 1, 1
        # Only where the first part occurs again can the parts from it on recur.
        at = next[i]
        while at != 0 && 2 * (at - i) <= n - i + 1
            w = at - i
            # The parts from `i` on that are the same as those `w` further.
            same = something(findfirst(k -> ids[k] != ids[k + w], i:(n - w)), n - w - i + 2) - 1
            t = 1 + same ÷ w
            w * (t - 1) > width * (times - 1) && ((width, times) = (w, t))
            at = next[at]
        end
        some = parts[i:(i + width - 1)]
        if times == 1 && !isempty(runs) && last(last(runs)) == 1
            append!(first(last(runs)), some)
        else
            push!(runs, (some, times))
            length(runs) > most && return [(parts, again)]
        end
        i += width * times
    end
    isempty(runs) && return runs
    return length(runs) == 1 ? [(first(only(runs)), last(only(runs)) * again)] : runs
end

"""
    rounds_together(design, column, round; all_checked = true) -> Union{Nothing, NamedTuple}

The transfers of as many rounds of a column, from `round` (from 0) on, as one transfer
on each stream moves, in the form of [`round_script`](@ref): the parts of `round`, run
again for each of the `rounds` and `steps` elements further each time. A launch
with thousands of tiles whose rounds are not contiguous in the host's arrays, as those
of a tile that is stored in pieces, then has as many transfers as one with few.
`nothing` if the next round does not have the same parts, each a step further. Without
`all_checked`, for an estimate, the rounds after that one are taken to go on so.
"""
function rounds_together(design::TileDesign, column, round::Int; all_checked::Bool = true)
    most = min(column.share.rounds - round, MOST_STEPS)
    most > 1 || return nothing
    contexts = [column.context(slot) for slot in 1:3]
    parts_of(t) = [stream_parts(context; round = t) for context in contexts]
    parts = parts_of(round)
    sum(length, parts) <= WHOLE_STAGE_PARTS || return nothing
    count, steps = steady_rounds(k -> steps_between(parts, parts_of(round + k)), most, longest_step(first(contexts).stage); all_checked)
    count == 1 && return nothing
    return (; ordered = false, transfers = Any[(slot, parts[slot], false, steps[slot]) for slot in 1:3 if !isempty(parts[slot])], repeat = count, rounds = count)
end

# Whether one transfer on each stream of a design over rows can move many rounds, if these are alike: every
# transfer of the columns runs once in a round, as `runs` says, as one that steps runs its parts once each time. What
# a row is sent in a round is at most one transfer: several `row_pieces` would follow each other in the wrong
# order. Memory tiles that keep what they are sent (`kept`) count the transfers of a round.
joins_rounds(kept::Bool, row_pieces::Int, runs) = !kept && row_pieces <= 1 && all(==(1), runs)

# How far each part of the transfers `next` is from that of `parts`, or `nothing` if they differ in more than that.
function steps_between(parts, next)
    shape(some) = [(b, p.dims) for (b, p) in some]
    map(shape, parts) == map(shape, next) || return nothing
    return [Int[q.offset - p.offset for ((_, p), (_, q)) in zip(some, others)] for (some, others) in zip(parts, next)]
end

# The most elements that a part of a transfer of `stage` can go on by each time: a shim DMA counts 32-bit words.
longest_step(stage::StageLaunch) = 4 * SHIM_DMA.max_stride ÷ maximum(m -> sizeof(m.access.eltype), stage.plan.mappings)

# How many rounds, of `most`, one transfer on each stream can move, and how much further its parts are each
# time, at most `longest` elements. `steps_to(k)` are the steps from the first of them to the one `k` after it
# (see `steps_between`).
function steady_rounds(steps_to, most::Int, longest::Int; all_checked::Bool = true)
    steps = most > 1 ? steps_to(1) : nothing
    (steps !== nothing && all(some -> all(s -> 0 <= s <= longest, some), steps)) || return 1, nothing
    count = all_checked ? 2 : most
    while count < most && steps_to(count) == count .* steps
        count += 1
    end
    return count, steps
end

"""
    round_script(design, stage, column, round, eltypes) -> (; ordered, transfers, repeat, rounds)

The transfers of round `round` (from 0) of a column of `stage`, each a
stream, its parts, whether the sequence may wait for it as soon as it is
started, and how many elements further each part is when it runs again. They cover
`rounds` rounds, and the shim tile runs each of them `repeat` times: once here, and
once for every round in [`rounds_together`](@ref). The stream with the most parts is
started last, a few parts at a time: the sequence can wait for those, since what the
cores need on the other streams is started. Where a second stream has many parts, the transfers are
`ordered` instead, and the sequence can wait for any of them once it is
started: an iteration of the kernel's outermost loop after the other, if that
is few parts on every stream (see `iteration_parts`), and else as the kernel
loads and stores (see `ordered_parts`).
"""
function round_script(design::TileDesign, stage::StageLaunch, column, round::Int, eltypes::Vector{Type})
    parts = [stream_parts(column.context(slot); round) for slot in 1:3]
    long = argmax(map(length, parts))
    if any(slot -> slot != long && length(parts[slot]) > ROUND_PARTS, 1:3)
        ordered = @something iteration_parts(column.context, stage, column.share, round) ordered_parts(column.context, stage, column.share, round)
        return (; ordered = true, transfers = Any[(slot, some, true, zeros(Int, length(some))) for (slot, some) in ordered], repeat = 1, rounds = 1)
    end
    # The next rounds are started with this one while their parts on the streams but `long` go on where the last ones end.
    # Those are started before all parts on the long stream, as for one round, and nothing waits for them before.
    function joined_rounds(long)
        whole, rounds, others = copy.(parts), 1, filter(!=(long), 1:3)
        while round + rounds < column.share.rounds
            next = [stream_parts(column.context(slot); round = round + rounds) for slot in 1:3]
            joined = [joined_parts([whole[slot]; next[slot]], column.context(slot)) for slot in others]
            all(length.(joined) .<= length.(parts[others])) || break
            whole[others] = joined
            append!(whole[long], next[long])
            rounds += 1
        end
        return long, whole, rounds
    end
    # Of streams with equally many parts, `long` is the one with which the most rounds are joined.
    long, whole, rounds = argmax(last, map(joined_rounds, filter(slot -> length(parts[slot]) == length(parts[long]), 1:3)))
    transfers = Any[(slot, whole[slot], false, zeros(Int, length(whole[slot]))) for slot in 1:3 if slot != long && !isempty(whole[slot])]
    bytes = host_chunk(design, long) * sizeof(design.streams.eltypes[long]) * (long == SHARED_STREAM ? 1 : CORE_ROWS)
    for some in whole_objects(whole[long], bytes, eltypes)
        push!(transfers, (long, some, true, zeros(Int, length(some))))
    end
    return (; ordered = false, transfers, repeat = 1, rounds)
end

# The iterations of a kernel's outermost loop whose parts are one transfer on each stream
# (see `iteration_parts`). The sequence waits once for a transfer, however many parts it has:
# a wait takes about 0.85 us on NPU2 (Strix) and the start of a part 0.2 us, and the cores of a
# column wait with the sequence. With 3 a launch that moves 64 x 64 tiles of `Int16` takes 9.9 us
# for each iteration of 8 columns rather than 21.0, and with 4 or more it takes longer again:
# the cores then wait for parts that the sequence has not started.
const ITERATION_BATCH = 3

"""
    iteration_parts(context, stage, share, round) -> Union{Nothing, Vector{Pair{Int, Vector}}}

The parts of round `round` (from 0) of the column of `share`, of a kernel that is a loop around all of its loads
and stores, in the order of the loop's iterations: for a few iterations at a time
(`ITERATION_BATCH`, or fewer where those are too many parts) a transfer on every stream,
of all that these iterations move there, that of the results first. The sequence may
wait for the transfers of such a batch once all of them are started, so they fit the
descriptors of a shim tile together. `nothing` for another kernel, or for more parts.

A transfer that is started while its channel has four waiting is lost, and the launch
with it. The sequence cannot get there: `aiecc` lowers it with a poll of the channel's
queue before every start that could find it full (`enforce-queue-depth`), which the
decoded sequence of 96 iterations a core shows before each start after the fourth.
"""
function iteration_parts(context, stage::StageLaunch, share, round::Int)
    nodes = filter!(!isempty, [stream_nodes(stage, slot, stage.plan.kernel.order) for slot in 1:3])
    all(some -> length(some) == 1 && only(some) isa LoopNode, nodes) || return nothing
    loops = unique(only(some).loop for some in nodes)
    length(loops) == 1 || return nothing
    moved = [
        filter!(
            !isempty ∘ last, [slot => stream_parts(context(slot); round, iteration) for slot in (OUT_STREAM, OWN_STREAM, SHARED_STREAM)],
        ) for iteration in 0:(loop_trips(stage.plan.values, only(loops), share_point(stage.plan.reach, share, 1, round)) - 1)
    ]
    for batch in ITERATION_BATCH:-1:1
        transfers = batched_iterations(moved, batch)
        transfers === nothing || return transfers
    end
    return nothing
end

# The transfers of `iteration_parts` for `batch` iterations at a time, of which `moved` has the
# parts on each stream, or `nothing` if those of a batch do not fit the descriptors of a shim
# tile or are more than a transfer has.
function batched_iterations(moved::Vector, batch::Int)
    transfers = Pair{Int, Vector{Pair{Int, Any}}}[]
    for some in Iterators.partition(moved, batch)
        joined = Pair{Int, Vector{Pair{Int, Any}}}[]
        for iteration in some, (slot, parts) in iteration
            at = findfirst(p -> first(p) == slot, joined)
            at === nothing ? push!(joined, slot => collect(Pair{Int, Any}, parts)) : append!(last(joined[at]), parts)
        end
        (all(p -> length(last(p)) <= ROUND_PARTS, joined) && sum(length ∘ last, joined; init = 0) <= WHOLE_STAGE_PARTS) || return nothing
        append!(transfers, joined)
    end
    return transfers
end

"""
    ordered_parts(context, stage, share, round) -> Vector{Pair{Int, Vector}}

The parts that the cores of the column of `share` load and store in round
`round` (from 0) of `stage`, in the order the kernel does: a stream and the
parts of a transfer on it, for every load and store, with those that follow
each other on one stream as one transfer of at most `ROUND_PARTS` parts. A
load or store of many more is several transfers (see `cut_parts`).
`context` gives the `StreamContext` of a stream.
"""
function ordered_parts(context, stage::StageLaunch, share, round::Int)
    transfers, kernel = Pair{Int, Vector{Pair{Int, Any}}}[], stage.plan.kernel
    each_access(stage, kernel.order, share_point(stage.plan.reach, share, 1, round)) do access, values
        slot = access_slot(kernel.accesses[access])
        ctx = context(slot)
        ctx.core < 0 && return
        parts = access_parts(ctx, mapping_of(ctx, access), values)::Vector
        if !isempty(transfers) && first(last(transfers)) == slot && length(last(last(transfers))) + length(parts) <= ROUND_PARTS
            append!(last(last(transfers)), parts)
        else
            append!(transfers, [slot => some for some in cut_parts(Pair{Int, Any}[parts...])])
        end
    end
    return transfers
end

# Whether a column is sent the same tiles on stream `slot` in every round of
# `stage`: those that its cores share, where neither they nor how many they are depend on a grid axis.
same_rounds(stage::StageLaunch, slot::Int) = slot == SHARED_STREAM &&
    !any(m -> access_slot(m.access) == slot && (!isempty(m.axes) || differs_by_point(stage.plan.kernel, m.access)), stage.plan.mappings)

# How many times a column is sent its parts of `stage` on the shared stream:
# once for all its rounds, or for every round where they are the same.
sent_again(stage::StageLaunch, share) = same_rounds(stage, SHARED_STREAM) ? share.rounds : 1

# --- the header buffer ----------------------------------------------------------------------

# The elements of the header buffer that the headers of one column of one stage
# take: the objects of a header for each of its four cores.
function header_elements(design::TileDesign)
    T, X = design.streams.eltypes[OWN_STREAM], host_chunk(design, OWN_STREAM)
    return CORE_ROWS * header_objects(T, X, design.words, design.held) * X
end

# The elements of the header buffer that the words of the rounds of one column
# of a design over rows take: an object of the shared stream (see `column_part`).
column_elements(design::TileDesign) = chunk_bytes(design.streams, SHARED_STREAM) ÷ sizeof(design.streams.eltypes[OWN_STREAM])

# The elements of the header buffer that one stage takes: the headers of its
# columns, or over rows those of its rows (as many elements) and the rounds of
# its columns.
stage_header_elements(design::TileDesign) =
    design.rows ? header_elements(design) + design.cols * column_elements(design) : design.cols * header_elements(design)

# Where the header of column `c` (or, over rows, row `c`) of stage `index`
# starts in the header buffer, and how many elements it has.
function header_part(design::TileDesign, index::Int, c::Int)
    base = (index - 1) * stage_header_elements(design)
    design.rows || return base + (c - 1) * header_elements(design), header_elements(design)
    per = header_elements(design) ÷ CORE_ROWS
    return base + (c - 1) * per, per
end

# Where the rounds of column `c` of stage `index` of a design over rows start
# in the header buffer. They are four words, which the cores of the column read
# from the shared stream after the header of a stage: the rounds, the band of
# the first round and the step to the next, and the objects of the stream of
# the row that they take after their rounds, which the columns with more rounds
# use.
column_part(design::TileDesign, index::Int, c::Int) =
    (index - 1) * stage_header_elements(design) + header_elements(design) + (c - 1) * column_elements(design)

# The objects that a core takes from the stream of its row in one round of `stage`.
function row_objects(design::TileDesign, stage::StageLaunch)
    X = chunk_bytes(design.streams, OWN_STREAM)
    kernel = stage.plan.kernel
    count = 0
    each_access(stage, stream_nodes(stage, OWN_STREAM, kernel.order), Dict{IndexVariable, Int}()) do access, _
        count += max(1, cld(tile_bytes(kernel.accesses[access]), X))
    end
    return count
end

# The elements of the header buffer of a launch of `stages` stages, and where
# its padding starts: the headers of every column of every stage, then as many
# bytes as the largest object of a stream has.
function header_layout(design::TileDesign, stages::Int)
    T = design.streams.eltypes[OWN_STREAM]
    filler = stages * stage_header_elements(design)
    padding = cld(maximum(slot -> chunk_bytes(design.streams, slot), 1:3), sizeof(T))
    return (; filler, length = filler + padding)
end

"""
    header_words(design, stages) -> (words, floats)

What the header buffer of a launch of `stages` (a vector of
[`StageLaunch`](@ref)) holds, as 32-bit words: for every stage, column and core
the kind of the stage's kernel, the rounds of the core, for the first axis
of the grid the index of its first round and the step to the next, the same for the
number of the point among those of the other axes, and the values of the kernel
that are known when the launch starts.

The `Float32` arguments of the kernels are not among those: they are given
when the launch runs, and may differ from one run to the next. `floats` has,
for every stage, the words that hold each of its `Float32` arguments, in the
order of the arguments.

A header goes through the DMA that puts the objects of its stream in strips,
where there is one, so its words are where that DMA takes them from.
"""
function header_words(design::TileDesign, stages::Vector{StageLaunch})
    T, X = design.streams.eltypes[OWN_STREAM], host_chunk(design, OWN_STREAM)
    layout = header_layout(design, length(stages))
    words = zeros(Int32, cld(layout.length * sizeof(T), 4))
    per = X * sizeof(T) ÷ 4
    objects = header_objects(T, X, design.words)
    # Where the host puts word `w` of an object of the stream `slot`.
    placed(slot, w) = in_strips(design.streams, slot) ? column_word(design.streams.strips[slot]..., w) : w
    # The same of the headers of a row, whose objects may have several tiles.
    row_word(w) = w
    if design.held > 1
        rows, columns = own_shape(design)
        row_word = in_strips(design.streams, OWN_STREAM) ? w -> column_word(design.held * rows, columns, w) :
            w -> held_word(rows * sizeof(T) ÷ 4, columns, design.held, w)
    elseif design.rows
        row_word = w -> placed(OWN_STREAM, w)
    end
    floats = Vector{Vector{Int}}[]
    for (index, stage) in enumerate(stages)
        plan = design.plans[stage.kind]
        # The stage may be on another kernel with the same program (see `SAME_PROGRAM`).
        kernel = stage.plan.kernel
        ir = kernel.ir
        values = kernel.ir === plan.kernel.ir ? plan.fields : first(launch_values(ir, index_only_ops(ir)))
        map(v -> RegionIR.type(ir, v), values) == map(v -> RegionIR.type(plan.kernel.ir, v), plan.fields) ||
            throw(KernelError("the tile kernel `$(kernel.f)` is not the program that its design has for it"))
        # The field that each `Float32` argument of the kernel is, if the cores use it.
        float_fields = Int[something(findfirst(v -> root_argument(ir, v) == arg + 2, values), 0) for arg in kernel.floats]
        places = [Int[] for _ in float_fields]
        push!(floats, places)
        fields = map(enumerate(values)) do (i, v)
            i in float_fields && return Int32(0)
            header_word(RegionIR.type(ir, v), launch_value(stage.plan.values, v), kernel.f)
        end
        grid = stage.plan.reach
        if design.rows
            shares = launch_shares(stage.plan; most = design.cols)
            most = maximum(share -> share.rounds, shares)
            per_round = row_objects(design, stage)
            for r in 1:CORE_ROWS
                # The rounds are those of the column (see `column_part`).
                header = Int32[stage.kind, 0, r, 0, 0, 0, fields...]
                start = first(header_part(design, index, r)) * sizeof(T) ÷ 4
                sent = design.held * per
                place(w) = ((o, k) = divrem(w - 1, sent); start + o * sent + row_word(k + 1))
                for (w, word) in enumerate(header)
                    words[place(w)] = word
                end
                for (field, found) in zip(float_fields, places)
                    field == 0 || push!(found, place(HEADER_FIXED + field))
                end
            end
            for c in 1:design.cols
                at = findfirst(share -> share.column == c, shares)
                share = at === nothing ? TileShare((c, 0, 0, 1)) : shares[at]
                start = column_part(design, index, c) * sizeof(T) ÷ 4
                for (w, word) in enumerate(Int32[share.rounds, share.base + 1, share.step, (most - share.rounds) * per_round])
                    words[start + placed(SHARED_STREAM, w)] = word
                end
            end
            continue
        end
        # A core counts the points of all axes past the first as those of one (see `dealt_point`).
        dealt = length(grid) == 1 ? grid : (first(grid), column_points(grid))
        for share in launch_shares(stage.plan; most = design.cols), r in 1:CORE_ROWS
            here, next = share_point(dealt, share, r, 0), share_point(dealt, share, r, 1)
            point(axis) = get(here, GridAxis(axis), 1)
            step(axis) = get(next, GridAxis(axis), 1) - point(axis)
            header = Int32[stage.kind, share.rounds, point(1), step(1), point(2), step(2), fields...]
            start = first(header_part(design, index, share.column)) * sizeof(T) ÷ 4
            place(w) = ((o, k) = divrem(w - 1, per); start + (o * CORE_ROWS + (r - 1)) * per + placed(OWN_STREAM, k + 1))
            for (w, word) in enumerate(header)
                words[place(w)] = word
            end
            for (field, found) in zip(float_fields, places)
                field == 0 || push!(found, place(HEADER_FIXED + field))
            end
        end
    end
    return words, floats
end

# --- the runtime sequence of a launch -----------------------------------------------------

"""
    StageSequence

One stage of a launch while its part of the launch's runtime sequence is put together: the
sequence `rt`, the FIFOs of the design and the buffer `descriptors` in use, which all stages of the
launch have in common, then the stage, its place `index` among them and the `shares` that the
columns have of it. The host buffers have `lengths` elements of `eltypes`, and `filler` is the
element of the header buffer that the padding starts at. `issued` are the transfers that the
sequence waits for, or frees, at the end of the stage.
"""
struct StageSequence
    rt::Runtime
    fifos::NamedTuple
    descriptors::Descriptors
    design::TileDesign
    stage::StageLaunch
    index::Int
    shares::Vector{TileShare}
    lengths::Vector{Int}
    eltypes::Vector{Type}
    filler::Int
    issued::Vector{Transfer}
end

StreamContext(s::StageSequence, slot::Int, share, core::Int = 0) = StreamContext(s.design, s.stage, slot, share, s.lengths, s.filler, core)

# Start a transfer of the stage, which stays within its host buffers. Where parts step, `transfer_bd` checks the last run too.
issue!(s::StageSequence, ep::Endpoint, parts; options...) = issue!(s.descriptors, s.rt, ep, within_buffers(parts, s.lengths); options...)

# The word that a memory tile sends as word `w` of an object of `held` tiles, each
# with `columns` columns of `rows` words (see `held_view`).
function held_word(rows::Int, columns::Int, held::Int, w::Int)
    tile, rest = divrem(w - 1, rows * columns)
    c, r = divrem(rest, rows)
    return c * rows * held + tile * rows + r + 1
end

# The most parts of the transfers of one column of a stage that are started
# together: a shim tile has `SHIM_DESCRIPTORS` buffer descriptors.
const WHOLE_STAGE_PARTS = SHIM_DESCRIPTORS - 2

# The transfers of a column that a sequence leaves outstanding per stream while
# it starts the next: a DMA channel queues four. A shim tile may have no
# descriptors for as many, and the sequence then waits for the oldest sooner
# (see `issue!`).
const QUEUED_ROUNDS = 3

# The most often that one transfer runs: a task of a DMA channel.
const MOST_REPEATS = 256

# The descriptors of the transfers of `repeated`, parts with how often they are sent (see `repeated_parts`).
repeated_descriptors(repeated) = sum(((parts, times),) -> length(parts) * cld(times, MOST_REPEATS), repeated; init = 0)

# The most parts of one transfer of a round.
const ROUND_PARTS = 4

# The rounds of a column of a design over rows whose tiles of the column and
# results are started at a time, and the most parts that those of a round may
# have for that: they leave the buffer descriptors of two transfers of the
# tiles of a row, one that runs and one that follows it.
const COLUMN_ROUNDS = 2
const COLUMN_ROUND_PARTS = (SHIM_DESCRIPTORS - 2 * ROUND_PARTS) ÷ COLUMN_ROUNDS

# The most parts of a round of a column that is started alone: those that also leave
# the descriptors of the headers of the column and of its row.
const COLUMN_ALONE_PARTS = SHIM_DESCRIPTORS - 2 * ROUND_PARTS - 2

# `parts` as those of transfers that a shim tile has the descriptors for beside
# the transfers of its other streams: all of them, or `ROUND_PARTS` at a time.
# The tiles of all cores of a column can be far more parts than that where each
# is moved with padding. Such a transfer need not move whole objects.
cut_parts(parts::Vector{Pair{Int, Any}}) = length(parts) < 2 * ROUND_PARTS ? [parts] :
    [Pair{Int, Any}[some...] for some in Iterators.partition(parts, ROUND_PARTS)]

# Cut `parts` into runs of at least `ROUND_PARTS` parts, where there are as
# many, that each move a whole number of objects of `bytes` bytes, unless one
# object is too many parts (see `cut_parts`).
function whole_objects(parts::Vector{Pair{Int, Any}}, bytes::Int, eltypes::Vector{Type})
    runs, run, moved = Vector{Pair{Int, Any}}[], Pair{Int, Any}[], 0
    for part in parts
        push!(run, part)
        moved += prod(first, part.second.dims) * sizeof(eltypes[part.first])
        if moved % bytes == 0 && length(run) >= ROUND_PARTS
            append!(runs, cut_parts(run))
            run, moved = Pair{Int, Any}[], 0
        end
    end
    isempty(run) || append!(runs, cut_parts(run))
    return runs
end

# The accesses of the stage of `ctx` in the order of its kernel in a round,
# with the values of the loop counters for each: `f(access, values)`.
function each_access(f, stage::StageLaunch, nodes, values::Dict{IndexVariable, Int})
    for node in nodes
        if node isa AccessNode
            f(node.access, values)
        elseif node isa LoopNode
            for iteration in 0:(loop_trips(stage.plan.values, node.loop, values) - 1)
                inner = copy(values)
                inner[LoopCounter(node.loop)] = iteration
                each_access(f, stage, node.body, inner)
            end
        else
            each_access(f, stage, holds(stage.plan.values, node.condition, values) ? node.yes : node.no, values)
        end
    end
    return nothing
end

"""
    rows_by_round!(s::StageSequence)

Start the transfers of the rounds of a stage of a design over rows a round at
a time, where those of all of it do not fit the shim tiles. The cores of a
column take the tiles of their rows only as fast as those of every other
column do, so a transfer can complete only once every row and column has the
transfers of what the kernel takes before its end. Where the transfers of a
round fit the shim tiles, they are started at once, and the sequence may wait
for them once all are started. Otherwise those of every row and column, of at
most `ROUND_PARTS` parts each, are started in the order of the kernel, and
the sequence may wait for each once all that the kernel takes up to its end
is started: of each stream, only the last that was started is one it may not
wait for yet.

Where the columns have few parts in a round, as those of a product do, whose
weights are sent again for every group of columns, no round waits for the one
before it (see [`rows_ahead!`](@ref)).
"""
function rows_by_round!(s::StageSequence)
    rows_ahead!(s) && return nothing
    (; fifos, descriptors, design, stage, shares) = s
    design.kept == 0 || throw(KernelError("the memory tiles of the design of this launch keep what a column shares, and the transfers of this launch are more than they queue"))
    kernel = stage.plan.kernel
    # The shim tile of an endpoint, as far as the descriptors know.
    shim_of(ep) = descriptors.shims === nothing ? 0 : descriptors.shims[ep.fifo.name]
    for t in 0:(maximum(share -> share.rounds, shares) - 1)
        # For every row and active column: its endpoint for each stream, how
        # to reach the parts of an access, and its transfers, each with the
        # first and last access of the round that it moves.
        streams = Any[]
        for r in 1:CORE_ROWS
            ctx = StreamContext(s, OWN_STREAM, FIRST_ROUND, r)
            values = share_point(stage.plan.reach, FIRST_ROUND, 1, 0)
            push!(streams, (; slots = (OWN_STREAM,), endpoint = slot -> producer(fifos.own_in[r]), context = slot -> ctx, values))
        end
        for share in shares
            t < share.rounds || continue
            c = share.column
            contexts = Dict(slot => StreamContext(s, slot, share) for slot in (SHARED_STREAM, OUT_STREAM))
            ends = Dict(SHARED_STREAM => producer(fifos.shared_in[c]), OUT_STREAM => consumer(fifos.out_out[c]))
            values = share_point(stage.plan.reach, share, 1, t)
            push!(streams, (; slots = (SHARED_STREAM, OUT_STREAM), endpoint = slot -> ends[slot], context = slot -> contexts[slot], values))
        end
        # Each stream's transfers of the round at once, where they fit the
        # shim tiles, and the sequence waits for none of them before all are
        # started.
        whole = [[stream_parts(stream.context(slot); round = n <= CORE_ROWS ? 0 : t) for slot in stream.slots] for (n, stream) in enumerate(streams)]
        used = Dict{Int, Int}()
        for (stream, parts) in zip(streams, whole), (slot, some) in zip(stream.slots, parts)
            tile = shim_of(stream.endpoint(slot))
            used[tile] = get(used, tile, 0) + length(some)
        end
        if all(<=(WHOLE_STAGE_PARTS), values(used))
            started = Transfer[]
            for (stream, parts) in zip(streams, whole), (slot, some) in zip(stream.slots, parts)
                isempty(some) || push!(started, issue!(s, stream.endpoint(slot), some))
            end
            ready!(descriptors, started)
            append!(s.issued, started)
            continue
        end
        pieces = Any[]
        for (number, stream) in enumerate(streams)
            index = 0
            # The piece of each stream that the next parts may join.
            open = Dict{Int, Int}()
            each_access(stage, kernel.order, stream.values) do access, values
                index += 1
                slot = access_slot(kernel.accesses[access])
                slot in stream.slots || return
                ctx = stream.context(slot)
                at = get(open, slot, 0)
                held = tiles_held(ctx)
                if held > 1
                    # The first of the tiles of an object is the one it is started for.
                    counter = LoopCounter(last(kernel.accesses[access].loops))
                    object, tile = divrem(values[counter], held)
                    tile == 0 || (pieces[at] = merge(pieces[at], (; last = index)); return)
                    values = merge(values, Dict{IndexVariable, Int}(counter => object))
                end
                parts = access_parts(ctx, mapping_of(ctx, access), values)::Vector
                if at > 0 && length(pieces[at].parts) + length(parts) <= ROUND_PARTS
                    append!(pieces[at].parts, parts)
                    pieces[at] = merge(pieces[at], (; last = index))
                else
                    # Of the transfers of one tile, all but the last are over
                    # when what the kernel takes before the tile is started.
                    cuts = cut_parts(Pair{Int, Any}[parts...])
                    for (n, cut) in enumerate(cuts)
                        push!(pieces, (; stream = number, slot, parts = cut, first = index, last = n < length(cuts) ? index - 1 : index))
                    end
                    open[slot] = length(pieces)
                end
            end
        end
        sort!(pieces; by = piece -> piece.first, alg = Base.Sort.DEFAULT_STABLE)
        started = Any[]
        for (i, piece) in enumerate(pieces)
            stream = streams[piece.stream]
            push!(started, (piece, issue!(s, stream.endpoint(piece.slot), piece.parts)))
            # All that the kernel takes before the next piece is started.
            upto = i == length(pieces) ? typemax(Int) : pieces[i + 1].first - 1
            ready!(descriptors, Transfer[x for (p, x) in started if p.last <= upto])
        end
        append!(s.issued, (x for (_, x) in started))
    end
    return nothing
end

# For every round of `stage`, the transfers of the active columns: the parts that the cores of
# a column share, each with how often they run, and those of the results.
function round_transfers(design::TileDesign, stage::StageLaunch, shares, lengths::Vector{Int}, filler::Int; filled::Bool = false)
    return map(0:(maximum(share -> share.rounds, shares) - 1)) do t
        map(filter(share -> t < share.rounds, shares)) do share
            shared, out = (stream_parts(StreamContext(design, stage, slot, share, lengths, filler; filled); round = t) for slot in (SHARED_STREAM, OUT_STREAM))
            (; share.column, shared = repeated_parts(shared), out)
        end
    end
end

# The parts of the transfers of every row in a round of `stage`, or `nothing` if those of the rows
# are not alike.
function row_transfers(design::TileDesign, stage::StageLaunch, lengths::Vector{Int}, filler::Int)
    rows = map(1:CORE_ROWS) do r
        parts = stream_parts(StreamContext(design, stage, OWN_STREAM, FIRST_ROUND, lengths, filler, r); round = 0)
        collect(Iterators.partition(parts, ROUND_PARTS))
    end
    return allequal(map(row -> map(length, row), rows)) ? rows : nothing
end

# How many rounds of `columns` (see `round_transfers`) can be queued at once, or 0 if a shim tile
# does not have the descriptors for one.
function rounds_ahead(columns)
    parts_of(c) = sum(length ∘ first, c.shared; init = 0) + length(c.out)
    widest = maximum(round -> maximum(parts_of, round; init = 0), columns)
    (widest <= COLUMN_ALONE_PARTS && all(round -> all(c -> all(x -> x[2] <= MOST_REPEATS, c.shared), round), columns)) || return 0
    return widest <= COLUMN_ROUND_PARTS ? COLUMN_ROUNDS : 1
end

# A link of the stream that a column shares.
function shared_link(design::TileDesign)
    (; shared_in, shared) = tile_fifos(design)
    return Link([first(shared_in)], [first(shared)], Int[], Int[], nothing, design.kept)
end

# How many elements of that stream the `parts` of a transfer of `stage` are, of arrays that can have
# others: a bias of `Int32` is on the stream of weights of `Int8`.
function shared_elements(design::TileDesign, stage::StageLaunch, parts)
    types = Dict{Int, Type}(stage.buffers[m.access.arg] => m.access.eltype for m in stage.plan.mappings)
    types[TILE_HEADER_BUFFER] = design.streams.eltypes[OWN_STREAM]
    return sum(((b, p),) -> prod(first, p.dims) * sizeof(types[b]), parts) ÷ sizeof(design.streams.eltypes[SHARED_STREAM])
end

# How many runs of elements next to each other in host memory a part with `dims`, innermost
# last, is, where a run is at most `longest` elements.
function part_runs(dims, longest::Int = typemax(Int))
    run = 1
    for (n, step) in reverse(dims)
        (n == 1 || step == run) || break
        run *= n
    end
    return prod(first, dims) ÷ run * cld(run, longest)
end

"""
    kept_schedule(design, stage, columns) -> Int

How many rounds of `stage`, `columns` (see `round_transfers`), can be queued at once in a design whose
memory tiles keep what a column shares, or 0 if one is too much: each transfer of the host's is
one or more of the memory tile's (see `kept_sends`), whose channel queues `queued_tasks`
besides the one that it runs, which is that of the header at first. What the cores store in a
round tells that the memory tile has sent all of it, so 0 also if a round stores nothing.
"""
function kept_schedule(design::TileDesign, stage::StageLaunch, columns)
    all(round -> all(c -> isempty(c.shared) || !isempty(c.out), round), columns) || return 0
    link = shared_link(design)
    sends(c) = kept_sends(link, Tuple{Int, Int}[(shared_elements(design, stage, parts), times) for (parts, times) in c.shared])
    widest = maximum(round -> maximum(sends, round; init = 0), columns)
    return min(rounds_ahead(columns), widest == 0 ? COLUMN_ROUNDS : NPU2_MEMORY_TILE.queued_tasks ÷ widest)
end

# Whether a design of `kernels` can have memory tiles that keep what a column shares.
keeps_shared(kernels::Vector{TileKernel}, options::TileOptions) = options.keep !== false && over_rows(kernels, options)

"""
    launch_kept(kernels, stages, lengths, held, options) -> Bool

Whether the memory tiles should keep what the cores of a column share in a launch of `stages`,
on arrays of `lengths` elements, of a design over rows of `kernels`, and send it again: the
weights of a product for every group of columns, which the host then sends once. They can where
the transfers of every stage go by [`kept_schedule`](@ref) and take no more
buffer descriptors than there are (`descriptors_fit`), and it pays where what the host does
not send, `KEPT_RUN_TIME` for each run, would take it longer than `KEPT_TIME` for each stage,
`KEPT_BESIDE_TIME` for each round with a bias and the wait for bands that are more than half of
what the memory tile has for them.
"""
function launch_kept(kernels::Vector{TileKernel}, stages::Vector{StageLaunch}, lengths::Vector{Int}, held::Int, options::TileOptions)
    keeps_shared(kernels, options) || return false
    design = TileDesign(core_plans(kernels); rows = true, held, cols = options.columns)
    streams = design.streams
    # A strip of a tile is one run in what is kept.
    (kept_bytes(streams, held) > 0 && (!in_strips(streams, SHARED_STREAM) || kept_walks(chunk_bytes(streams, SHARED_STREAM) * 8 ÷ first(streams.strips[SHARED_STREAM])))) || return false
    design = TileDesign(core_plans(kernels); rows = true, held, kept = true, cols = options.columns)
    layout = header_layout(design, length(stages))
    lengths = [lengths; fill(layout.length, TILE_BUFFERS - length(lengths))]
    link, saved, repeats = shared_link(design), 0.0, false
    # What each column is sent: the header of a stage, and its rounds.
    sent = [Tuple{Int, Int}[] for _ in 1:design.cols]
    for stage in stages
        columns = round_transfers(design, stage, launch_shares(stage.plan; most = design.cols), lengths, layout.filler)
        kept_schedule(design, stage, columns) > 0 || return false
        row_transfers(design, stage, lengths, layout.filler) === nothing && return false
        foreach(some -> push!(some, (design.streams.chunks[SHARED_STREAM], 1)), sent)
        for round in columns, c in round, (parts, times) in c.shared
            push!(sent[c.column], (shared_elements(design, stage, parts), times))
        end
        saved -= count(round -> any(c -> length(c.shared) > 1, round), columns) * KEPT_BESIDE_TIME
        for round in columns, c in round, (parts, times) in c.shared
            elements = shared_elements(design, stage, parts)
            host, T = kept_host_repeat(link, elements, times), design.streams.eltypes[SHARED_STREAM]
            times > host || continue
            repeats, bytes = true, sizeof(T)
            # Whole columns, which are sent only where they are kept, are hardly any runs, and the
            # rows of tiles that they replace count in lines of a cache.
            less, run = kept_whole(link, map(last, parts), T, elements, times) === nothing ? (times - host, KEPT_RUN_BYTES) : (times, LINE_SIZE)
            saved += less * sum(((_, p),) -> part_runs(p.dims, run ÷ bytes), parts) * KEPT_RUN_TIME
            elements <= kept_half(link) || (saved -= elements * bytes / KEPT_BAND_RATE)
        end
    end
    (options.keep === true ? repeats : saved > length(stages) * KEPT_TIME) || return false
    return all(some -> descriptors_fit(kept_descriptors_used(link, some)), sent)
end

"""
    rows_ahead!(s::StageSequence) -> Bool

Start the transfers of the rounds of a stage of a design over rows with those
of the next round queued before a round is over, and return whether that is
done: it is not where a column has more than `COLUMN_ALONE_PARTS` parts in a
round, and where it has more than `COLUMN_ROUND_PARTS` the next round waits for the one
before, as with results whose last tiles overlap others. All that a column is sent and stores in a round is started first, with
parts that recur as one transfer that runs as often, and then the tiles of the
rows, `ROUND_PARTS` parts at a time. The cores take those as soon as every row
has them, so the sequence waits for the oldest where the next needs its buffer
descriptors. Rounds with the same parts, each moved on by the same number of
elements, are one transfer on each stream, up to `MOST_STEPS` of them, as the
sequence takes longer to start the transfers of a round than the cores take for
a small tile. They are not joined where a column is sent a part more than once in
a round, where the tiles of a row are several transfers, or where the memory
tiles keep what a column shares (see `joins_rounds`).
"""
function rows_ahead!(s::StageSequence)
    (; rt, fifos, descriptors, design, stage, shares, lengths, filler, issued) = s
    columns = round_transfers(design, stage, shares, lengths, filler)
    # A tile that is less than an object is sent with what follows it in the array, and near the end of that with filler. With
    # filler everywhere the rounds are alike, and one transfer can move many of them.
    if design.kept == 0 && !allequal(c -> map(length ∘ first, c.shared), Iterators.flatten(columns))
        filled = round_transfers(design, stage, shares, lengths, filler; filled = true)
        rounds_ahead(filled) == COLUMN_ROUNDS && (columns = filled)
    end
    ahead = rounds_ahead(columns)
    design.kept > 0 && (ahead = min(ahead, kept_schedule(design, stage, columns)))
    ahead > 0 || return false
    rows = row_transfers(design, stage, lengths, filler)
    rows === nothing && return false
    # A channel gives descriptors back in the order in which its transfers were
    # started, so the headers that were started before are awaited first.
    headers(fifo) = filter(x -> x.endpoint.fifo === fifo, issued)
    running = Vector{Transfer}[]
    queued = [headers(fifos.own_in[r]) for r in 1:CORE_ROWS]
    before = reduce(vcat, map(headers, fifos.shared_in))
    # What the columns start in every round: an endpoint, its parts and how often they run.
    rounds = map(columns) do round
        sent = [(; endpoint = producer(fifos.shared_in[c.column]), parts, times) for c in round for (parts, times) in c.shared]
        return [sent; [(; endpoint = consumer(fifos.out_out[c.column]), parts = c.out, times = 1) for c in round if !isempty(c.out)]]
    end
    joins = joins_rounds(design.kept > 0, length(first(rows)), (x.times for round in rounds for x in round))
    # How far the parts of round `u` are from those of round `t`, or `nothing` if they are not of the same columns.
    steps(t, u) = map(x -> x.endpoint, rounds[u]) == map(x -> x.endpoint, rounds[t]) ?
        steps_between(map(x -> x.parts, rounds[t]), map(x -> x.parts, rounds[u])) : nothing
    t = 1
    while t <= length(rounds)
        most = joins ? min(length(rounds) - t + 1, MOST_STEPS) : 1
        count, apart = steady_rounds(k -> steps(t, t + k), most, longest_step(stage))
        length(running) >= ahead && foreach(x -> retire!(descriptors, rt, x), popfirst!(running))
        started = map(enumerate(rounds[t])) do (n, x)
            issue!(s, x.endpoint, x.parts; repeat = x.times * count, steps = count == 1 ? zeros(Int, length(x.parts)) : apart[n])
        end
        isempty(running) && prepend!(started, before)
        for piece in eachindex(first(rows))
            for (r, row) in enumerate(rows)
                length(queued[r]) >= QUEUED_ROUNDS && retire!(descriptors, rt, popfirst!(queued[r]))
                push!(queued[r], issue!(s, producer(fifos.own_in[r]), Pair{Int, Any}[row[piece]...]; repeat = count))
            end
            ready!(descriptors, Transfer[last(q) for q in queued])
            append!(issued, (last(q) for q in queued))
        end
        # The cores have all that they take in the round.
        ready!(descriptors, started)
        push!(running, started)
        append!(issued, filter(x -> !(x in before), started))
        t += count
    end
    return true
end

"""
    within_buffers(parts, lengths) -> parts

`parts`, each a host buffer and an `AccessPattern`, after checking that each
moves only elements of its buffer, which has `lengths[b]` elements. A buffer
of a launch may be the memory of a user's array with other memory right after
it, so no transfer reads or writes past the end of a buffer. A tile that is
padded past an array is moved to or from a stand-in that holds it whole.
"""
function within_buffers(parts::AbstractVector{<:Pair}, lengths::Vector{Int})
    for (b, p) in parts
        low = p.offset + sum(((n, s),) -> (n - 1) * min(s, 0), p.dims; init = 0)
        high = p.offset + sum(((n, s),) -> (n - 1) * max(s, 0), p.dims; init = 0)
        (low >= 0 && high < lengths[b]) || error(
            "IRON: a transfer of this launch moves elements $low to $high of host buffer $b, which has \
            $(lengths[b]): the sequence would move memory outside the buffer"
        )
    end
    return parts
end

"""
    launch_program(design, stages, lengths, eltypes; stack, shims = nothing) -> Program

The program whose runtime sequence runs `stages` (a vector of
[`StageLaunch`](@ref)) on the tile design `design`, one after another: every
stage is complete in its host buffers before the next starts, so a stage can
load what an earlier one stores. `lengths` are the elements of the host buffers
of the launch and `eltypes` their element types, the header buffer last. `stack` is
the bytes of stack that the cores of the design were built with, and `shims` gives the columns of the shim
tiles of the design's FIFOs (see [`shim_columns`](@ref)).
"""
function launch_program(
        design::TileDesign, stages::Vector{StageLaunch}, lengths::Vector{Int}, eltypes::Vector{Type};
        stack::Int, shims = nothing,
    )
    rt, fifos = tile_runtime(design, stack)
    descriptors = Descriptors(shims)
    layout = header_layout(design, length(stages))
    lengths[TILE_HEADER_BUFFER] == layout.length || error("IRON: the header buffer of this launch has $(layout.length) elements")
    for (index, stage) in enumerate(stages)
        check_grid(stage.plan.grid)
        shares = launch_shares(stage.plan; most = design.cols)
        stage_sequence!(StageSequence(rt, fifos, descriptors, design, stage, index, shares, lengths, eltypes, layout.filler, Transfer[]))
    end
    argtypes = Type[Tile{T, Tuple{n}} for (T, n) in zip(eltypes, lengths)]
    return Program(npu2, rt, argtypes)
end

# Start all transfers of the stage and wait for them: those of a column at once where they fit its
# shim tile, and a round at a time otherwise. Over rows, all columns go the same way.
function stage_sequence!(s::StageSequence)
    design = s.design
    at_once = true
    if design.rows
        # The tiles of a round of each row, which every round of every column has.
        row_parts = [stream_parts(StreamContext(s, OWN_STREAM, FIRST_ROUND, r); round = 0) for r in 1:CORE_ROWS]
        at_once = rows_at_once(s, row_parts)
        start_rows!(s, row_parts, at_once)
    end
    # The columns whose transfers are made a round at a time: their share, the context and endpoint of each
    # stream, the transfer of their header (`head`), those of their last `rounds`, and the round that is `next`.
    by_round = Any[]
    for share in s.shares
        column = column_transfers(s, share)
        if design.rows ? at_once : column.at_once
            start_column!(s, column)
        elseif design.rows
            push!(s.issued, issue!(s, column.header_endpoint, column.header))
        else
            head = issue!(s, column.header_endpoint, column.header; early = true)
            push!(by_round, (; share, column.context, column.endpoints, head, rounds = Vector{Transfer}[], next = Ref(0)))
        end
    end
    if !at_once
        # The cores take their headers whatever else is sent.
        ready!(s.descriptors, s.issued)
        rows_by_round!(s)
    end
    columns_by_round!(s, by_round)
    # Those that the sequence waits for first: the others are freed.
    foreach(t -> retire!(s.descriptors, s.rt, t), filter(t -> t.wait, s.issued))
    foreach(t -> retire!(s.descriptors, s.rt, t), filter(t -> !t.wait, s.issued))
    return nothing
end

# Whether the transfers of the whole stage fit the shim tile of every column of a design over rows,
# with those of the row that it shares the tile with. A column may have no rounds.
function rows_at_once(s::StageSequence, row_parts)
    design = s.design
    # Memory tiles that keep what they are sent have a round at a time to queue.
    design.kept == 0 || return false
    most = maximum(share -> share.rounds, s.shares)
    return all(1:design.cols) do c
        parts = held = 0      # `held` are their descriptors: one for every 256 times that a part is sent
        for share in s.shares
            share.column == c || continue
            shared, out = map(slot -> stream_parts(StreamContext(s, slot, share)), (SHARED_STREAM, OUT_STREAM))
            repeated = repeated_parts(shared, sent_again(s.stage, share))
            parts += sum(length ∘ first, repeated; init = 0) + length(out)
            held += repeated_descriptors(repeated) + length(out)
        end
        r = findfirst(r -> row_column(r, design.cols) == c, 1:CORE_ROWS)
        row = r === nothing ? 0 : 1 + repeated_descriptors([(row_parts[r], most)])
        return 1 + parts <= WHOLE_STAGE_PARTS && 1 + held + row <= SHIM_DESCRIPTORS
    end
end

# The parts of a transfer of `len` elements of the header buffer from `start` on.
header_parts(start::Int, len::Int) = Pair{Int, Any}[TILE_HEADER_BUFFER => AccessPattern(start, [(len, 1)])]

# Start the header of each row, and if `at_once` its tiles of a round as often as the most rounds of a
# column. Otherwise `rows_by_round!` starts those with the tiles of the columns.
function start_rows!(s::StageSequence, row_parts, at_once::Bool)
    (; design, fifos) = s
    most = maximum(share -> share.rounds, s.shares)
    for r in 1:CORE_ROWS
        push!(s.issued, issue!(s, producer(fifos.own_in[r]), header_parts(header_part(design, s.index, r)...); wait = !at_once))
        (at_once && !isempty(row_parts[r])) || continue
        for rounds in Iterators.partition(1:most, MOST_REPEATS)
            push!(s.issued, issue!(s, producer(fifos.own_in[r]), row_parts[r]; repeat = length(rounds), wait = false))
        end
    end
    # A column with no rounds takes the header and what its row is sent.
    for c in 1:design.cols
        any(share -> share.column == c, s.shares) && continue
        push!(s.issued, issue!(s, producer(fifos.shared_in[c]), header_parts(column_part(design, s.index, c), column_elements(design))))
    end
    return nothing
end

# The transfers of the column of `share` for all of its rounds: the `header` and the endpoint that it goes to
# first, `own` and `shared` with how often each runs, and `out`. `at_once` is whether its shim tile has the
# descriptors for them; over rows `rows_at_once` decides that for all columns. `context(slot)` and
# `endpoints[slot]` are those of each stream.
function column_transfers(s::StageSequence, share::TileShare)
    (; design, fifos) = s
    c = share.column
    context(slot) = StreamContext(s, slot, share, design.rows && slot == OWN_STREAM ? -1 : 0)
    endpoints = (design.rows ? nothing : producer(fifos.own_in[c]), design.shared ? producer(fifos.shared_in[c]) : nothing, consumer(fifos.out_out[c]))
    # Over rows, the header of a column is its rounds, on the shared stream.
    header, header_endpoint = design.rows ? (header_parts(column_part(design, s.index, c), column_elements(design)), endpoints[SHARED_STREAM]) :
        (header_parts(header_part(design, s.index, c)...), endpoints[OWN_STREAM])
    whole = [stream_parts(context(slot)) for slot in 1:3]
    out = whole[OUT_STREAM]
    # The same tiles in every round are sent again, not listed again.
    shared = repeated_parts(whole[SHARED_STREAM], sent_again(s.stage, share))
    # So are those of a core's own where the stage takes too many descriptors otherwise.
    others = length(out) + sum(length ∘ first, shared; init = 0)
    own, limit = [(whole[OWN_STREAM], 1)], WHOLE_STAGE_PARTS
    if !isempty(whole[OWN_STREAM]) && 1 + length(whole[OWN_STREAM]) + others > WHOLE_STAGE_PARTS
        again = repeated_parts(whole[OWN_STREAM])
        sum(((_, times),) -> cld(times, MOST_REPEATS), again; init = 1) <= QUEUED_ROUNDS && ((own, limit) = (again, SHIM_DESCRIPTORS))
    end
    at_once = 1 + others + sum(length ∘ first, own; init = 0) <= limit &&
        1 + length(out) + repeated_descriptors(shared) + repeated_descriptors(own) <= SHIM_DESCRIPTORS
    return (; context, endpoints, header, header_endpoint, own, shared, out, at_once)
end

# Start all transfers of `column` (see `column_transfers`). Its results are complete only after its cores
# took all that they are sent, so the sequence waits for the results alone and frees the others after them.
function start_column!(s::StageSequence, column)
    (; header, header_endpoint, endpoints, out) = column
    started = Transfer[]
    wait = isempty(out)
    # Over rows a column has no tiles of its cores' own: `own` is one run without parts, and the header goes alone.
    for (n, (parts, times)) in enumerate(column.own)
        # The header comes first, with the parts after it if those are sent once.
        alone = n == 1 && times > 1
        alone && push!(started, issue!(s, header_endpoint, header; wait))
        parts = n == 1 && !alone ? [header; parts] : parts
        for rounds in Iterators.partition(1:times, MOST_REPEATS)
            push!(started, issue!(s, header_endpoint, parts; repeat = length(rounds), wait))
        end
    end
    isempty(out) || push!(started, issue!(s, endpoints[OUT_STREAM], out))
    for (parts, times) in column.shared, rounds in Iterators.partition(1:times, MOST_REPEATS)
        push!(started, issue!(s, endpoints[SHARED_STREAM], parts; repeat = length(rounds), wait))
    end
    ready!(s.descriptors, filter(t -> t.wait, started))
    append!(s.issued, started)
    return nothing
end

# Start the rounds of `columns`, whose headers are started. Each turn starts one round of a column, or up to
# `MOST_STEPS` as one transfer on each stream. It waits for the turn `QUEUED_ROUNDS` before it. The
# columns take turns, so that none waits for another's transfers.
function columns_by_round!(s::StageSequence, columns)
    (; rt, descriptors, design) = s
    while any(column -> column.next[] < column.share.rounds, columns)
        active = filter(column -> column.next[] < column.share.rounds, columns)
        scripts = map(active) do column
            length(column.rounds) >= QUEUED_ROUNDS && foreach(x -> retire!(descriptors, rt, x), popfirst!(column.rounds))
            @something rounds_together(design, column, column.next[]) round_script(design, s.stage, column, column.next[], s.eltypes)
        end
        # The header is the first that the cores take, and the first that
        # the sequence waits for on its stream: a channel reports its
        # transfers in the order in which they were started.
        started = [column.next[] == 0 ? Transfer[column.head] : Transfer[] for column in active]
        # A round in the order of the kernel awaits what is left of the
        # rounds before it first, for the same reason.
        waiting = map(active, scripts) do column, script
            script.ordered || return Tuple{Transfer, Int}[]
            earlier = reduce(vcat, column.rounds; init = Transfer[])
            Tuple{Transfer, Int}[(h.transfer, h.count) for h in descriptors.held if any(x -> x === h.transfer, earlier)]
        end
        for (column, script, held) in zip(active, scripts, waiting)
            column.next[] == 0 || continue
            ready!(descriptors, (column.head,))
            script.ordered && push!(held, (column.head, 1))
        end
        for step in 1:maximum(script -> length(script.transfers), scripts; init = 0)
            for (column, script, begun, held) in zip(active, scripts, started, waiting)
                step <= length(script.transfers) || continue
                slot, some, wait, steps = script.transfers[step]
                # In the order of the kernel, the oldest are awaited where
                # the next would leave the shim tile fewer than two descriptors.
                while script.ordered && !isempty(held) && sum(last, held) + length(some) > WHOLE_STAGE_PARTS
                    retire!(descriptors, rt, first(popfirst!(held)))
                end
                # Where descriptors run out, wait for what is sent before the results: the cores have taken a round
                # before they have stored it. A channel is all `early` or not at all, so its transfers are still
                # awaited in the order they started.
                piece = issue!(s, column.endpoints[slot], some; repeat = script.repeat, steps, early = slot != OUT_STREAM)
                wait && ready!(descriptors, (piece,))
                push!(begun, piece)
                script.ordered && push!(held, (piece, length(some)))
            end
        end
        for (column, script, begun) in zip(active, scripts, started)
            column.next[] += script.rounds
            ready!(descriptors, begun)
            push!(column.rounds, begun)
            append!(s.issued, begun)
        end
    end
    return nothing
end
