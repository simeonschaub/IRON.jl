# Matrix multiplication on the whole NPU2 array: `C = A * B` for matrices far larger
# than a compute tile holds, on all 32 cores, with the vector unit's matrix
# multiply-accumulate.
#
# The array is 8 columns of 4 compute tiles. Core (r, c) computes an `m x n` tile of
# C at a time:
#
#   * A is cut into bands of `m` rows. Column `c` of the array takes one band at a
#     time and streams it `k` columns at a time through its memory tile, which
#     broadcasts each `m x k` tile to the 4 cores of the column.
#   * B is cut into bands of `n` columns. Row `r` of the array takes one band at a
#     time, `k` rows at a time, and its memory tile broadcasts each `k x n` tile to
#     the 8 cores of the row.
#   * A core holds its C tile while `K / k` pairs of A and B tiles go by, adding
#     each product into it. The memory tile of column `c` joins the 4 C tiles of
#     its cores into one `m x 4n` block and sends it to the host.
#
# So every A tile is used by 4 cores and every B tile by 8, and one pass over the
# 32 cores yields an `8m x 4n` block of C. The host cuts the matrices up with DMA
# access patterns alone: the three buffers are the plain column-major matrices, and
# nothing is copied or rearranged on the CPU.
#
# For `Int8` the vector unit multiplies small matrices whole: an 8x8 by 8x8 product
# accumulated into 8x8 `Int32` is one instruction. A core therefore wants its tiles
# as stacks of such blocks, and the memory tiles re-lay them on the way in and out
# (`to_stream` below): an `m x k` tile of A arrives as `m / 8` strips of 8 rows.
# For `BFloat16` the fastest form is 16 lanes multiplied into a `Float32`
# accumulator, which works down the columns of plain matrices.
#
# That design is limited by how fast the host's DMAs read A, in runs of only `m`
# bytes. A second `Int8` design, `matmul_transposed_program`, takes the transpose
# of A instead (A stored row by row) and is about twice as fast:
#
#   * Both operands are then read down their columns, along K, in long runs. The
#     memory tiles take them `run` rows at a time and hand them to the cores `k`
#     rows at a time (a FIFO with a `consumer` tile type).
#   * A band of `m` rows of A goes to a row of the array (8 cores) and a band of
#     `n` columns of B to a column (4 cores). The band of B stays in the column's
#     memory tile, which replays it for every band of A (`repeat`), so the host
#     sends B once.
#   * A block of A' loads as the transpose of the block the multiplier wants, and
#     one shuffle instruction (`transpose`) turns it back.
#   * Each column drains its C through both of its shim channels.
#
#     julia --project=examples examples/matmul_whole_array.jl            # print the design
#     IRON_RUN=1 julia --project=examples examples/matmul_whole_array.jl # run and time it

using IRON
using BFloat16s: BFloat16
using Random, Printf

acctype(::Type{Int8}) = Int32
acctype(::Type{BFloat16}) = Float32

# How a core wants its tiles: an `m x k` tile of A as strips of `R` rows and a
# `k x n` tile of B as strips of `Q` rows, so that a block of the vector unit's
# product is contiguous in memory. The `BFloat16` kernel works on whole columns,
# which a plain matrix already has contiguous.
striprows(::Type{Int8}, m, k) = (8, 8)
striprows(::Type{BFloat16}, m, k) = (m, k)

# The default number of rows in a core's tile of A and C. A compute tile has
# 64 KiB for two tiles of A, two of B, one of C and the stack; with 64-square
# tiles of B that leaves room for 128 rows of `Int8` but only 64 of `BFloat16`.
# Taller tiles halve how often B is resent and double the length of the
# contiguous runs the host's DMA reads from A.
tilerows(::Type{Int8}) = 128
tilerows(::Type{BFloat16}) = 64

# --- kernels --------------------------------------------------------------------

# Int8: `c += a * b` for one tile of each, with the 8x8 by 8x8 block product. `a`
# is `MB` strips of 8 rows, `b` is `KB` strips of 8 rows, and `c` is laid out like
# `a`.
function matmul_tile!(
        a::Tile{Int8, Tuple{8, K, MB}}, b::Tile{Int8, Tuple{8, N, KB}},
        c::Tile{Int32, Tuple{8, N, MB}},
    ) where {K, N, MB, KB}
    for bi in 1:MB, j in 1:(8 * BLOCKS):N
        mac_blocks!(a, b, c, bi, j)
    end
    return nothing
end

# The number of 8x8 blocks of C worked on at once. Their accumulators are
# independent, and interleaving their multiplies keeps the vector unit busy while
# each one's result is still in the pipeline.
const BLOCKS = 4

# `BLOCKS` neighboring blocks of strip `bi` of C, starting at column `j`: load
# them, add the products of the `KB` block pairs that contribute, store them. The
# loop over `KB` is written out because a multiply is a single instruction and a
# loop branch costs several. With `transposed`, `a` holds blocks of A' (block `kk`
# of strip `bi` at column `8 * (bi - 1) + 1` of page `kk`) and each is transposed
# after loading.
function mac_blocks_body(KB, transposed)
    acc = [Symbol(:acc, u) for u in 1:BLOCKS]
    col = [:(j + $(8 * (u - 1))) for u in 1:BLOCKS]
    body = Expr(:block, Expr(:meta, :inline))
    for u in 1:BLOCKS
        push!(body.args, :($(acc[u]) = vload(Mat{8, 8, Int32}, c, 1, $(col[u]), bi)))
    end
    for kk in 1:KB
        if transposed
            push!(body.args, :(av = transpose(vload(Mat{8, 8, Int8}, a, 1, 8 * (bi - 1) + 1, $kk))))
        else
            push!(body.args, :(av = vload(Mat{8, 8, Int8}, a, 1, $(8 * (kk - 1) + 1), bi)))
        end
        for u in 1:BLOCKS
            bv = :(vload(Mat{8, 8, Int8}, b, 1, $(col[u]), $kk))
            push!(body.args, :($(acc[u]) = vmatmul(av, $bv, $(acc[u]))))
        end
    end
    for u in 1:BLOCKS
        push!(body.args, :(vstore!($(acc[u]), c, 1, $(col[u]), bi)))
    end
    push!(body.args, :(return nothing))
    return body
end

@generated mac_blocks!(
    a::Tile{Int8, Tuple{8, K, MB}}, b::Tile{Int8, Tuple{8, N, KB}},
    c::Tile{Int32, Tuple{8, N, MB}}, bi, j,
) where {K, N, MB, KB} = mac_blocks_body(KB, false)

@generated mac_blocks_transposed!(
    a::Tile{Int8, Tuple{8, M, KB}}, b::Tile{Int8, Tuple{8, N, KB}},
    c::Tile{Int32, Tuple{8, N, MB}}, bi, j,
) where {M, N, MB, KB} = mac_blocks_body(KB, true)

# Int8 with A transposed: `c += a' * b`, where `a` is the `k x m` tile of A' as
# `KB` strips of 8 rows, like `b`.
function matmul_transposed_tile!(
        a::Tile{Int8, Tuple{8, M, KB}}, b::Tile{Int8, Tuple{8, N, KB}},
        c::Tile{Int32, Tuple{8, N, MB}},
    ) where {M, N, MB, KB}
    for bi in 1:MB, j in 1:(8 * BLOCKS):N
        mac_blocks_transposed!(a, b, c, bi, j)
    end
    return nothing
end

# BFloat16: `c += a * b` for one tile of each, all plain matrices. The vector unit
# multiplies 16 `BFloat16` lanes into a `Float32` accumulator, so a column of C is
# `M / 16` accumulators, each taking a column of `a` times one element of `b` per
# step. (The unit also has a 4x8 by 8x4 `BFloat16` block product, reachable with
# `vmatmul`, but it is expanded into eight such multiplies plus shuffles and is
# several times slower than this.)
# The number of steps along K written out in the `BFloat16` kernel's inner loop,
# which amortizes the loop branch.
const STEPS = 4

matmul_tile!(
    a::Tile{BFloat16, Tuple{M, K, 1}}, b::Tile{BFloat16, Tuple{K, N, 1}},
    c::Tile{Float32, Tuple{M, N, 1}},
) where {M, K, N} = mac_columns!(a, b, c)

@generated function mac_columns!(
        a::Tile{BFloat16, Tuple{M, K, 1}}, b::Tile{BFloat16, Tuple{K, N, 1}},
        c::Tile{Float32, Tuple{M, N, 1}},
    ) where {M, K, N}
    U = M ÷ 16
    acc = [Symbol(:acc, u) for u in 1:U]
    row = [16 * (u - 1) + 1 for u in 1:U]
    load = [:($(acc[u]) = vload(Vec{16, Float32}, c, $(row[u]), j, 1)) for u in 1:U]
    steps = map(0:(STEPS - 1)) do d
        mac = map(1:U) do u
            av = :(Vec{16, Float32}(vload(Vec{16, BFloat16}, a, $(row[u]), kk + $d, 1)))
            :($(acc[u]) = muladd($av, bv, $(acc[u])))
        end
        quote
            bv = Vec{16, Float32}(Vec{16, BFloat16}(b[kk + $d, j, 1]))
            $(mac...)
        end
    end
    store = [:(vstore!($(acc[u]), c, $(row[u]), j, 1)) for u in 1:U]
    body = quote
        for j in 1:N
            $(load...)
            for kk in 1:$STEPS:K
                $(steps...)
            end
            $(store...)
        end
        return nothing
    end
    return Expr(:block, Expr(:meta, :inline), body.args...)
end

function zero_tile!(c::Tile{S, Tuple{R, N, MB}}) where {S, R, N, MB}
    z = zero(Vec{16, S})
    if R >= 16
        for bi in 1:MB, j in 1:N, i in 1:16:R
            vstore!(z, c, i, j, bi)
        end
    else
        for bi in 1:MB, j in 1:(16 ÷ R):N
            vstore!(z, c, 1, j, bi)
        end
    end
    return nothing
end

# What one core runs: hold a C tile across the `KT` tile pairs that add into it.
function matmul_core(a, b, c, ::Val{KT}) where {KT}
    ct = acquire!(c)
    zero_tile!(ct)
    for _ in 1:KT
        matmul_tile!(acquire!(a), acquire!(b), ct)
        release!(a)
        release!(b)
    end
    release!(c)
    return nothing
end

function matmul_transposed_core(a, b, c, ::Val{KT}) where {KT}
    ct = acquire!(c)
    zero_tile!(ct)
    for _ in 1:KT
        matmul_transposed_tile!(acquire!(a), acquire!(b), ct)
        release!(a)
        release!(b)
    end
    release!(c)
    return nothing
end

# --- design ---------------------------------------------------------------------

"""
    matmul_program(T, M, K, N; m=tilerows(T), k=64, n=64, rows=4, cols=8, window=2)

The design computing the `M x N` product of an `M x K` and a `K x N` matrix of
`T` (`Int8` or `BFloat16`), in `acctype(T)`, on `rows x cols` cores with tiles of
`m x k`, `k x n` and `m x n`. Its three buffers are A, B and C.

The tile sizes are bounded by the memory of a compute tile (see `tilerows`). `M`
must be a multiple of `cols * m`, `N` of `rows * n` and `K` of `k`; pad the
matrices with zeros otherwise.
"""
function matmul_program(
        ::Type{T}, M::Integer, K::Integer, N::Integer;
        m::Integer = tilerows(T), k::Integer = 64, n::Integer = 64,
        rows::Integer = 4, cols::Integer = 8,
        window::Integer = 2,
    ) where {T}
    S = acctype(T)
    R, Q = striprows(T, m, k)
    (m % 16 == 0 && k % max(8, STEPS) == 0 && n % (8 * BLOCKS) == 0) || error(
        "a core's tiles must be whole vectors and blocks: m a multiple of 16, k of 8, \
        n of $(8 * BLOCKS); got $m x $k x $n"
    )
    (M % (cols * m) == 0 && N % (rows * n) == 0 && K % k == 0) || error(
        "the matrices must be whole tiles: M a multiple of $(cols * m), N of \
        $(rows * n), K of $k; got $M x $K x $N"
    )
    bands, groups, KT = M ÷ (cols * m), N ÷ (rows * n), K ÷ k

    # Tiles as the host and the memory tiles hold them (plain matrices), and as the
    # cores do (strips of blocks). A memory tile sends the `p x q` matrix in its
    # buffer one strip of `r` rows after another; `to_stream` is handed the buffer
    # in the shape of the FIFO's own tile, hence the `reshape`.
    strips(x, r, p, q) = PermutedDimsArray(reshape(x, r, p ÷ r, q), (1, 3, 2))
    a_in = [ObjectFifo{Tile{T, Tuple{m, k}}}("a_in$c") for c in 1:cols]
    b_in = [ObjectFifo{Tile{T, Tuple{k, n}}}("b_in$r") for r in 1:rows]
    a = [
        ObjectFifo{Tile{T, Tuple{R, k, m ÷ R}}}("a$c"; to_stream = x -> strips(x, R, m, k))
            for c in 1:cols
    ]
    b = [
        ObjectFifo{Tile{T, Tuple{Q, n, k ÷ Q}}}("b$r"; to_stream = x -> strips(x, Q, k, n))
            for r in 1:rows
    ]
    # A core sends its C tile as a plain `m x n` matrix, undoing the strips.
    c_core = [
        ObjectFifo{Tile{S, Tuple{R, n, m ÷ R}}}(
            "c$(r)_$c"; depth = 1, to_stream = x -> PermutedDimsArray(x, (1, 3, 2)),
        ) for r in 1:rows, c in 1:cols
    ]
    c_out = [ObjectFifo{Tile{S, Tuple{m, n, rows}}}("c_out$c"; depth = 1) for c in 1:cols]

    rt = Runtime()
    for c in 1:cols, r in 1:rows
        start!(
            rt, Worker(
                matmul_core, [consumer(a[c]), consumer(b[r]), producer(c_core[r, c])],
                Val(KT); manual = true, tile = (c - 1, r + 1),
            )
        )
    end
    for c in 1:cols
        link!(rt, a_in[c] => a[c])
        link!(rt, c_core[:, c] => c_out[c])
    end
    for r in 1:rows
        link!(rt, b_in[r] => b[r])
    end

    # The host side. A pass over the array combines one band of A per column with
    # one band of B per row. For each set of `cols` bands of A, the columns keep
    # resending their band while the rows step through all of B, `rows` bands per
    # pass, so column `c` receives its `m` rows of C from left to right.
    done_a, done_c = [], []
    for band in 1:bands
        sent_a, sent_c = [], []
        for c in 1:cols
            i = ((band - 1) * cols + c - 1) * m .+ (1:m)
            push!(sent_c, drain!(C -> view(C, i, :), rt, consumer(c_out[c]), 3))
            push!(sent_a, fill!(A -> view(A, i, :), rt, producer(a_in[c]), 1; repeat = groups))
        end
        # A DMA channel queues at most four transfers, so each row waits for an
        # earlier band of B to finish before queueing the next.
        queued = [[] for _ in 1:rows]
        for group in 1:groups, r in 1:rows
            j = ((group - 1) * rows + r - 1) * n .+ (1:n)
            length(queued[r]) >= window && await!(rt, popfirst!(queued[r]))
            # `k` rows at a time: the tile order is (row tile, column), not B's own
            # (column, row tile).
            t = fill!(rt, producer(b_in[r]), 2; wait = true) do B
                PermutedDimsArray(reshape(view(B, :, j), k, KT, n), (1, 3, 2))
            end
            push!(queued[r], t)
        end
        foreach(q -> foreach(t -> await!(rt, t), q), queued)
        # All of B has gone through for this set of bands, so the previous set is
        # complete: collect its results and release its buffer descriptors.
        foreach(t -> await!(rt, t), done_c)
        foreach(t -> free!(rt, t), done_a)
        done_a, done_c = sent_a, sent_c
    end

    return Program(
        npu2, rt, [Tile{T, Tuple{M, K}}, Tile{T, Tuple{K, N}}, Tile{S, Tuple{M, N}}]
    )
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
        "a core's tiles must be whole blocks: m and k multiples of 8, n of \
        $(8 * BLOCKS), and run a multiple of k; got $m x $k x $n and run = $run"
    )
    (M % (rows * m) == 0 && N % (cols * n) == 0 && K % run == 0 && iseven(rows)) || error(
        "the matrices must be whole tiles: M a multiple of $(rows * m), N of \
        $(cols * n), K of $run; got $M x $K x $N"
    )
    K * n + 2 * run * m + sizeof(S) * rows * m * n <= 512 * 1024 || error(
        "a $K x $n band of B does not fit in a memory tile next to the tiles of A \
        and C; K can be at most $((512 * 1024 - 2 * run * m - sizeof(S) * rows * m * n) ÷ n)"
    )
    bands, groups, KT = M ÷ (rows * m), N ÷ (cols * n), K ÷ k

    # A `p x q` matrix as the multiplier's blocks: strips of 8 rows.
    strips(x, p, q) = PermutedDimsArray(reshape(x, 8, p ÷ 8, q), (1, 3, 2))
    # A' and B reach a memory tile as `run x m` and `K x n` matrices and leave it
    # as strips; the cores receive `k` rows of that at a time.
    a_in = [ObjectFifo{Tile{T, Tuple{run, m}}}("a_in$r") for r in 1:rows]
    a = [
        ObjectFifo{Tile{T, Tuple{run, m}}}(
            "a$r"; to_stream = x -> strips(x, run, m),
            consumer = Tile{T, Tuple{8, m, k ÷ 8}},
        ) for r in 1:rows
    ]
    b_in = [ObjectFifo{Tile{T, Tuple{K, n}}}("b_in$c"; depth = 1) for c in 1:cols]
    b = [
        ObjectFifo{Tile{T, Tuple{K, n}}}(
            "b$c"; depth = 1, consumer_depth = 2, repeat = bands,
            to_stream = x -> strips(x, K, n), consumer = Tile{T, Tuple{8, n, k ÷ 8}},
        ) for c in 1:cols
    ]
    c_core = [
        ObjectFifo{Tile{S, Tuple{8, n, m ÷ 8}}}(
            "c$(r)_$c"; depth = 1, to_stream = x -> PermutedDimsArray(x, (1, 3, 2)),
        ) for r in 1:rows, c in 1:cols
    ]
    # A column's C tiles leave in two blocks, of its odd and of its even core rows,
    # one through each of the shim's channels.
    c_out = [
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

# --- running it -----------------------------------------------------------------

# Test operands and the exact product. `Int8` sums of up to 2^12 products stay
# below 2^26, so they are exact in `Int32` on the NPU and in `Float64` here, which
# lets BLAS compute the reference. The `BFloat16` operands are small integers, so
# every product and partial sum is an integer below 2^24 and exact in `Float32`
# whatever the order of summation: the comparison is for equality there too.
function operands(::Type{Int8}, M, K, N)
    K <= 2^16 || error("Int8 products of K = $K terms can overflow Int32")
    return rand(Int8, M, K), rand(Int8, K, N)
end
function operands(::Type{BFloat16}, M, K, N)
    64 * K < 2^24 || error("these BFloat16 test operands are exact only up to K = 2^18")
    return BFloat16.(rand(-8:8, M, K)), BFloat16.(rand(-8:8, K, N))
end
reference(A, B) = acctype(eltype(A)).(Float64.(A) * Float64.(B))

# With `transposed` the design takes A' and the host array uploaded is A'; forming
# it from A is not timed.
function run_case(::Type{T}, M, K, N; launches = 20, transposed = false, kwargs...) where {T}
    program = transposed ? matmul_transposed_program(M, K, N; kwargs...) :
        matmul_program(T, M, K, N; kwargs...)
    compiled = IRON.compile(program)

    A, B = operands(T, M, K, N)
    expected = reference(A, B)
    transposed && (A = permutedims(A))
    a, b = NPUArray(A), NPUArray(B)
    c = NPUArray{acctype(T)}(undef, M, N)
    IRON.run!(compiled, a, b, c)
    Array(c) == expected || error(
        "$T $(M)x$(K)x$(N): the NPU result differs from the host's in \
        $(count(Array(c) .!= expected)) of $(length(expected)) entries"
    )

    # The launch alone, then with the operands uploaded from host arrays and the
    # result downloaded into one.
    launch = minimum(@elapsed(IRON.run!(compiled, a, b, c; sync = false)) for _ in 1:launches)
    result = similar(expected)
    total = minimum(1:launches) do _
        @elapsed begin
            copyto!(a, A)
            copyto!(b, B)
            IRON.run!(compiled, a, b, c; sync = false)
            copyto!(result, c)
        end
    end
    result == expected || error("$T $(M)x$(K)x$(N): the result changed between launches")
    ops = 2.0 * M * K * N
    @printf(
        "%-13s %5d x %5d x %5d   exact   launch %8.3f ms (%7.1f GOP/s)   with transfers %8.3f ms (%7.1f GOP/s)\n",
        transposed ? "$T from A'" : "$T", M, K, N, 1.0e3 * launch, 1.0e-9 * ops / launch, 1.0e3 * total, 1.0e-9 * ops / total,
    )
    return nothing
end

if get(ENV, "IRON_RUN", "0") == "1"
    Random.seed!(1)
    run_case(Int8, 512, 512, 512; m = 64)
    for s in (1024, 2048, 4096)
        run_case(Int8, s, s, s)
    end
    for s in (1024, 2048, 4096)
        run_case(Int8, s, s, s; transposed = true)
    end
    for s in (512, 1024, 2048, 4096)
        run_case(BFloat16, s, s, s)
    end
else
    mlir = generate_mlir(matmul_program(Int8, 1024, 1024, 1024))
    println(count("aie.core", mlir), " cores, ", count("aie.objectfifo.link", mlir), " links, ")
    for line in split(mlir, '\n')
        occursin(r"aie\.objectfifo(\.link)?\"", line) && println(first(strip(line), 200))
    end
end
