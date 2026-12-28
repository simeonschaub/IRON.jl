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
# `src/fuse/templates.jl`).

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
