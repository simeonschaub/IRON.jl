# A matrix product on the whole NPU2 array as a design written by hand,
# `matmul_transposed_program`: `C = A * B` for `Int8` matrices far larger than a
# compute tile holds, on 32 cores, from the transpose of A (A stored row by row).
#
#   * Both operands are read down their columns, along K, in long runs. The
#     memory tiles take them `run` rows at a time and hand them to the cores `k`
#     rows at a time (a FIFO with a `consumer` tile type).
#   * A band of `m` rows of A goes to a row of the array (8 cores) and a band of
#     `n` columns of B to a column (4 cores). The band of B stays in the column's
#     memory tile, which replays it for every band of A (`repeat`), so the host
#     sends B once.
#   * The vector unit multiplies small matrices of `Int8` whole: an 8x8 by 8x8
#     product accumulated into 8x8 `Int32` is one instruction. A core therefore
#     wants its tiles as stacks of such blocks, and the memory tiles re-lay them
#     on the way in and out (`to_stream` below). A block of A' loads as the
#     transpose of the block the multiplier wants, and one shuffle instruction
#     (`transpose`) turns it back.
#   * Each column drains its C through both of its shim channels.
#
# The host cuts the matrices up with DMA access patterns alone: the buffers are
# the plain column-major matrices, and nothing is copied or rearranged on the CPU.
#
# The products of arrays and of `@fuse` are computed by tile kernels (`src/tile`,
# `src/fuse/tiles.jl`). They share with this file the memory of a core and the
# count of the buffer descriptors of a shim tile.

# The memory of a compute tile, which its FIFO buffers, its own buffers and its
# stack share.
const CORE_MEMORY = 64 * 1024

# --- buffer descriptors -----------------------------------------------------------

# The buffer descriptors of a shim tile, which all of its channels share.
const SHIM_DESCRIPTORS = 16

# A transfer whose buffer descriptors are taken: `count` of them on shim tile
# `tile`. It is `ready` once the sequence may wait for it, which is when
# everything it needs to complete has been started, and `early` if it is then
# known to complete well before the transfers started with it.
mutable struct HeldTransfer
    const transfer::Transfer
    const tile::Int
    const count::Int
    const early::Bool
    ready::Bool
end

"""
    Descriptors(shims)

The buffer descriptors that the transfers of a runtime sequence hold while it is
put together, by shim tile: `shims` gives the column of the shim tile of every
FIFO of the host's, by name, or is `nothing` if that is not known. A transfer
takes one descriptor per part from when it is started ([`issue!`](@ref)) until the
sequence awaits or frees it ([`retire!`](@ref)), and a shim tile has
$SHIM_DESCRIPTORS for all its channels.

A sequence awaits its transfers as late as it can, so that the host has the next
ones queued before the cores are done with these. Where a transfer would take
more descriptors than its tile has left, the oldest transfers on the tile that
the sequence may wait for (see [`ready!`](@ref)) are awaited first, those that
complete early before the others. With `shims` unknown nothing is counted, and
`aiecc` rejects a sequence that takes too many.
"""
struct Descriptors
    shims::Union{Nothing, Dict{String, Int}}
    used::Dict{Int, Int}
    held::Vector{HeldTransfer}
end
Descriptors(shims) = Descriptors(shims, Dict{Int, Int}(), HeldTransfer[])

# Await or free `held`, which gives its descriptors back.
function release!(d::Descriptors, rt::Runtime, index::Integer)
    held = d.held[index]
    held.transfer.wait ? await!(rt, held.transfer) : free!(rt, held.transfer)
    d.used[held.tile] -= held.count
    deleteat!(d.held, index)
    return nothing
end

"""
    issue!(descriptors, rt, endpoint, parts; repeat=1, wait=true, early=false) -> transfer

Start the transfer of `parts` on `endpoint` in the sequence of `rt`, as
[`fill!`](@ref) or [`drain!`](@ref) does, once its shim tile has a buffer
descriptor for every part: transfers on the tile that are ready are awaited
first if need be (see [`Descriptors`](@ref)). It is an error if those do not
free enough.
"""
function issue!(
        d::Descriptors, rt::Runtime, ep::Endpoint, parts::AbstractVector{<:Pair};
        repeat::Integer = 1, wait::Bool = true, early::Bool = false,
    )
    name = ep.fifo.name
    tile = 0
    if d.shims !== nothing
        tile = get(d.shims, name) do
            error("IRON: the placed design has no shim tile for FIFO \"$name\"")
        end
        while get(d.used, tile, 0) + length(parts) > SHIM_DESCRIPTORS
            on_tile(h) = h.tile == tile && h.ready
            index = findfirst(h -> on_tile(h) && h.early, d.held)
            index === nothing && (index = findfirst(on_tile, d.held))
            index === nothing && error(
                "IRON: the transfer on \"$name\" needs $(length(parts)) of the \
                $SHIM_DESCRIPTORS buffer descriptors of shim tile $tile, of which \
                $(d.used[tile]) are held by transfers that the sequence cannot wait for yet"
            )
            release!(d, rt, index)
        end
    end
    t = ep.port === Produce ? fill!(rt, ep, parts; repeat, wait) : drain!(rt, ep, parts; repeat, wait)
    push!(d.held, HeldTransfer(t, tile, length(parts), early, false))
    d.used[tile] = get(d.used, tile, 0) + length(parts)
    return t
end

"""
    ready!(descriptors, transfers)

Note that the sequence may wait for `transfers` from here on without stalling:
what they need to complete has been started.
"""
function ready!(d::Descriptors, transfers)
    for h in d.held
        any(t -> t === h.transfer, transfers) && (h.ready = true)
    end
    return nothing
end

"""
    retire!(descriptors, rt, transfer)

Await `transfer` in the sequence of `rt`, or free it if it issues no token, unless
that was done already to make room for another.
"""
function retire!(d::Descriptors, rt::Runtime, t::Transfer)
    index = findfirst(h -> h.transfer === t, d.held)
    index === nothing || release!(d, rt, index)
    return nothing
end

"""
    shim_columns(design) -> Dict{String, Int}

The column of the shim tile that each FIFO between the host and the placed
`design` (MLIR text, see [`Checkpoint`](@ref)) was given, by the FIFO's name.
"""
function shim_columns(design::AbstractString)
    found = Dict{String, Int}()
    allocation = r"aie\.shim_dma_allocation @([\w$.-]+?)(?:__shim_alloc)?\(%shim_noc_tile_(\d+)_0,"
    for m in eachmatch(allocation, design)
        found[m.captures[1]] = parse(Int, m.captures[2])
    end
    count("aie.shim_dma_allocation", design) == length(found) || error(
        "IRON: the placed design allocates shim channels in a form that is not understood"
    )
    return found
end

"""
    matmul_transposed_program(M, K, N; m=64, k=128, n=64, run=1024, rows=4, cols=8, window=3)

The design computing the `M x N` `Int32` product of an `M x K` and a `K x N`
matrix of `Int8` from the transpose of the first: its three buffers are A'
(`K x M`), B and C.

A core's tiles are `m x k`, `k x n` and `m x n`, and the memory tiles take the
operands from the host `run` rows at a time. `M` must be a multiple of `rows * m`,
`N` of `cols * n` and `K` of `run`, itself a multiple of `k`. A column's memory
tile holds a whole `K x n` band of B, two `run x m` pieces of A' and the C tiles
of its cores, which bounds `K`: 4096 with the default tiles.
"""
function matmul_transposed_program(
        M::Integer, K::Integer, N::Integer;
        m::Integer = 64, k::Integer = 128, n::Integer = 64, run::Integer = 1024,
        rows::Integer = 4, cols::Integer = 8, window::Integer = 3,
    )
    T, S = Int8, Int32
    (m % 8 == 0 && k % 8 == 0 && n % (8 * BLOCKS) == 0 && run % k == 0) || error(
        "IRON: a core's tiles must be whole blocks: m and k multiples of 8, n of \
        $(8 * BLOCKS), and run a multiple of k; got $m x $k x $n and run = $run"
    )
    (M % (rows * m) == 0 && N % (cols * n) == 0 && K % run == 0 && iseven(rows)) || error(
        "IRON: the matrices must be whole tiles: M a multiple of $(rows * m), N of \
        $(cols * n), K of $run; got $M x $K x $N"
    )
    K * n + 2 * run * m + sizeof(S) * rows * m * n <= 512 * 1024 || error(
        "IRON: a $K x $n band of B does not fit in a memory tile next to the tiles of \
        A and C; K can be at most $((512 * 1024 - 2 * run * m - sizeof(S) * rows * m * n) ÷ n)"
    )
    bands, groups, KT = M ÷ (rows * m), N ÷ (cols * n), K ÷ k

    # A `p x q` matrix as the multiplier's blocks: strips of 8 rows.
    strips(x, p, q) = PermutedDimsArray(reshape(x, 8, p ÷ 8, q), (1, 3, 2))
    # A' and B reach a memory tile as `run x m` and `K x n` matrices and leave it
    # as strips; the cores receive `k` rows of that at a time.
    a_in = ObjectFifo[ObjectFifo{Tile{T, Tuple{run, m}}}("a_in$r") for r in 1:rows]
    a = ObjectFifo[
        ObjectFifo{Tile{T, Tuple{run, m}}}(
            "a$r"; to_stream = x -> strips(x, run, m),
            consumer = Tile{T, Tuple{8, m, k ÷ 8}},
        ) for r in 1:rows
    ]
    b_in = ObjectFifo[ObjectFifo{Tile{T, Tuple{K, n}}}("b_in$c"; depth = 1) for c in 1:cols]
    b = ObjectFifo[
        ObjectFifo{Tile{T, Tuple{K, n}}}(
            "b$c"; depth = 1, consumer_depth = 2, repeat = bands,
            to_stream = x -> strips(x, K, n), consumer = Tile{T, Tuple{8, n, k ÷ 8}},
        ) for c in 1:cols
    ]
    c_core = ObjectFifo[
        ObjectFifo{Tile{S, Tuple{8, n, m ÷ 8}}}(
            "c$(r)_$c"; depth = 1, to_stream = x -> PermutedDimsArray(x, (1, 3, 2)),
        ) for r in 1:rows, c in 1:cols
    ]
    # A column's C tiles leave in two blocks, of its odd and of its even core rows,
    # one through each of the shim's channels.
    c_out = ObjectFifo[
        ObjectFifo{Tile{S, Tuple{m, n, rows ÷ 2}}}("c_out$(c)_$h"; depth = 1)
            for c in 1:cols, h in 1:2
    ]

    rt = Runtime()
    for c in 1:cols, r in 1:rows
        start!(
            rt, Worker(
                matmul_transposed_core,
                [consumer(a[r]), consumer(b[c]), producer(c_core[r, c])],
                Val(KT); manual = true, tile = (c - 1, r + 1),
            )
        )
    end
    # Each link is pinned to a column: a band of B takes half a memory tile, so
    # two of them must not land on the same one.
    for r in 1:rows
        link!(rt, a_in[r] => a[r]; col = r - 1)
    end
    for c in 1:cols
        link!(rt, b_in[c] => b[c]; col = c - 1)
        for h in 1:2
            link!(rt, c_core[h:2:rows, c] => c_out[c, h]; col = c - 1)
        end
    end

    # The host side. For each set of `cols` bands of B, every column loads its band
    # once and drains its `n` columns of C in two transfers, while the rows step
    # through all of A', `rows` bands per pass.
    for group in 1:groups
        sent_b, sent_c = [], []
        for c in 1:cols
            j = ((group - 1) * cols + c - 1) * n .+ (1:n)
            push!(sent_b, fill!(B -> view(B, :, j), rt, producer(b_in[c]), 2; wait = true))
            for h in 1:2
                # Rows of C by (row within a tile, odd or even core row, the rest):
                # block `h` of every pass, one `m x n` tile after another.
                t = drain!(rt, consumer(c_out[c, h]), 3) do C
                    x = reshape(view(C, :, j), m, 2, M ÷ (2 * m), n)
                    PermutedDimsArray(view(x, :, h, :, :), (1, 3, 2))
                end
                push!(sent_c, t)
            end
        end
        # A DMA channel queues at most four transfers, so each row waits for an
        # earlier band of A' to finish before queueing the next.
        queued = [[] for _ in 1:rows]
        for band in 1:bands, r in 1:rows
            i = ((band - 1) * rows + r - 1) * m .+ (1:m)
            length(queued[r]) >= window && await!(rt, popfirst!(queued[r]))
            # `run` rows at a time: the order is (piece, column), not the
            # matrix's own (column, piece).
            t = fill!(rt, producer(a_in[r]), 1; wait = true) do At
                PermutedDimsArray(reshape(view(At, :, i), run, K ÷ run, m), (1, 3, 2))
            end
            push!(queued[r], t)
        end
        foreach(q -> foreach(t -> await!(rt, t), q), queued)
        foreach(t -> await!(rt, t), sent_c)
        # The bands of B have been read by now, but a buffer descriptor is only
        # free for the next group once the sequence has awaited its transfer.
        foreach(t -> await!(rt, t), sent_b)
    end

    return Program(
        npu2, rt, [Tile{T, Tuple{K, M}}, Tile{T, Tuple{K, N}}, Tile{S, Tuple{M, N}}]
    )
end
