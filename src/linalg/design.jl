# Matrix multiplication on the whole NPU2 array: `C = A * B` for matrices far larger
# than a compute tile holds, on up to 32 cores, with the vector unit's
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
# access patterns alone: the buffers are the plain column-major matrices, and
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

# The memory of a compute tile, which its FIFO buffers, its own buffers and its
# stack share.
const CORE_MEMORY = 64 * 1024

# The stack of a core of the staged design. A fused function keeps more vector
# registers live than the multiply alone, and they are spilled there; `aiecc`
# measures what a core needs and rejects a design that has less.
const FUSED_STACK = 4096

# The same where a function of whole columns is fused, which has all vectors of a
# column live at once.
const COLUMN_STACK = 6144

"""
    core_bytes(TA, TB, OC, m, k, n, Q, stack=FUSED_STACK) -> Int

The memory a core of the staged design needs for tiles of `m x k` of `TA`, `k x n`
of `TB` and `m x n` of `OC`, and a fused function with `Q` vector arguments: two
tiles of each operand on its FIFOs, one of the result, `stack` bytes of stack, the
arguments, a `Float32` tile to accumulate in where the result is sent narrower,
and a `BFloat16` tile for every operand that is decoded. Every buffer starts at a
multiple of 64 bytes.
"""
function core_bytes(TA, TB, OC, m, k, n, Q, stack = FUSED_STACK)
    T = operand_family(TA)
    S = acctype(T)
    aligned(bytes) = cld(bytes, 64) * 64
    tile(X, rows, cols) = aligned(sizeof(X) * chunk_rows(X, rows) * (cols ÷ chunk_columns(X, rows)))
    arguments = arguments_tile(T, m, Q)
    return 2 * (tile(TA, m, k) + tile(TB, k, n)) + aligned(sizeof(OC) * m * n) + stack +
        aligned(sizeof(eltype(arguments)) * prod(size(arguments))) +
        (OC === S ? 0 : aligned(sizeof(S) * m * n)) +
        (is_decoded(TA) ? aligned(sizeof(T) * m * k) : 0) +
        (is_decoded(TB) ? aligned(sizeof(T) * k * n) : 0)
end

# The buffer a core keeps the `Q` vector arguments of a fused function in, for
# tiles of `m` rows: a column each, or for `Int8` the `Int32` values of a strip of
# 8 rows twice, as 64 bytes.
arguments_tile(::Type{T}, m, Q) where {T} = Tile{T, Tuple{m, max(Q, 1), 1}}
arguments_tile(::Type{Int8}, m, Q) = Tile{Int8, Tuple{64, max(Q, 1), m ÷ 8}}

"""
    ColumnPass(; fused, rows, block, columns, cols, out)

What follows a product of a staged design whose function reduces columns of more
rows than a core holds (see [`matmul_program`](@ref)): the result of the product,
a matrix of `Float32`, goes through the array once more, and the cores compute
`fused`, an [`Epilogue`](@ref) of its columns without arguments, into buffer
`out`, a matrix of `Float32` of the same size. Of each column, the first `rows`
rows count.

The matrix is cut into blocks of `block` rows of `columns` columns, as many
values as a tile of B holds of them, and `cols` columns of the array share the
work: each core is sent the blocks of `columns` columns at a time, through the
FIFO of B of its row of the array, and returns as many blocks of the result.
Where `block` is all rows of the matrix, a core has its columns whole, and the
matrix goes through once. Otherwise the blocks of a core's columns are sent once
for every reduction in `fused`, which the core carries from block to block, and
once more for the result; such blocks have at most 1023 rows, which is what the
host's DMA sends of several columns in one transfer.
"""
Base.@kwdef struct ColumnPass
    fused::Epilogue
    rows::Int
    block::Int
    columns::Int
    cols::Int
    out::Int
end

"""
    MatMulStage(; M, bands, cols, tilerows, K, N, fused=nothing, out, a, b, c,
                arguments=0, columns=nothing)

One product of a staged design (see [`matmul_program`](@ref)), as the array sees
it. A has `M` rows, which `bands * cols` blocks of `m` rows cover, `m` being the
height of the design's tiles; block `(i - 1) * cols + c` goes to column `c` of the
array in pass `i`. A block starts `m` rows after the one before or, if that would
take it past the end of A, `m` rows before the end: the last blocks then overlap
the ones before, and their rows are computed twice. Of each block, the first
`tilerows` rows are computed with. `K` and `N` are the sizes the operands share
and the number of columns of B. `fused` is the [`Epilogue`](@ref) the cores
apply to the product and `out` the element type they store it in.

`a`, `b`, `c` and `arguments` are the positions of the product's buffers among
the design's: A, `M x K`; B, `K x N`; the result, a matrix of `out` with `N`
columns laid out in blocks like A, in which a block takes as many rows as make up
a tile of the design's result FIFO; and, for a function with vector arguments,
the matrix that holds argument `q` in its column `q`, with the rows of A and as
many columns as a tile of A. `columns` is the [`ColumnPass`](@ref) that the
result then goes through, if any.

`more` lists the terms that are added to the product, each as the positions of
its A and B and its size along `K`, a multiple of the tiles' as `K` then is: a
core accumulates the tiles of all terms into the same tile of the result, those
of the product first. A shape-generic design computes such a sum (see
[`GenericLayout`](@ref)).
"""
Base.@kwdef struct MatMulStage
    M::Int
    bands::Int
    cols::Int
    tilerows::Int
    K::Int
    N::Int
    fused::Union{Nothing, Epilogue} = nothing
    out::Type
    a::Int
    b::Int
    c::Int
    arguments::Int = 0
    columns::Union{Nothing, ColumnPass} = nothing
    more::Tuple{Vararg{NTuple{3, Int}}} = ()
end

# The most vector arguments a fused function of a staged design with tiles of
# `m x k` of an A stored as `TA` takes: an argument takes a column of a tile of A,
# or 8 of them as `Int32` in strips, or its bytes at the start of a tile of A that
# is bytes.
function max_arguments(::Type{TA}, m::Integer, k::Integer) where {TA}
    T = operand_family(TA)
    T === Int8 && return k ÷ 8
    return sizeof(TA) * chunk_rows(TA, m) * (k ÷ chunk_columns(TA, m)) ÷ (sizeof(T) * m)
end

# The stack of a core of the staged design of `stages` with tiles of `m x k` of
# `TA`, `k x n` of `TB` and `m x n`, and the bytes of its memory that its tiles,
# arguments and stack take (see `core_bytes`).
function staged_core(
        ::Type{TA}, ::Type{TB}, stages::AbstractVector{MatMulStage}; m::Integer, k::Integer, n::Integer,
    ) where {TA, TB}
    T = operand_family(TA)
    OC = any(s -> s.out === T || s.columns !== nothing, stages) ? T : acctype(T)
    Q = maximum(s -> nargs(s.fused), stages)
    stack = any(s -> reduces_columns(s.fused) || s.columns !== nothing, stages) ? COLUMN_STACK : FUSED_STACK
    return (; stack, used = core_bytes(TA, TB, OC, m, k, n, Q, stack))
end

"""
    GenericLayout(; cols, header, shims=nothing, canonical=false, kinds=nothing, remainder=true)

What makes a staged design (see [`matmul_program`](@ref)) shape-generic: its cores
read the sizes of each product at run time, from a header that the host sends
every column of the array ahead of the product (see [`GenericStage`](@ref)), so
that one design computes products of any sizes its checks allow with the same
cores, and only the host's transfers differ from one size to another. The design
has `cols` columns of cores whatever a product uses of them. `header` is the
position of the buffer the headers are sent from, which holds a tile of A for
every column and product, the columns' in order for each product (see
[`generic_headers`](@ref)), and for `Int8` a tile of zeros after them.

`shims` gives the column of the shim tile of every FIFO between the host and the
design, by the FIFO's name, as the placed design has them (see
[`shim_columns`](@ref)). With it, the sequence awaits a transfer earlier than
it otherwise would where the buffer descriptors of a shim tile would run out
(see [`Descriptors`](@ref)). Without, it leaves that to `aiecc` to reject.

With `canonical`, the program is the one the design is compiled from: its cores
are those of the products, which depend on their kinds and not on their sizes,
and its runtime sequence is not that of the products but one transfer of one
object on every FIFO between the host and the design, from the first three of
as many host buffers as the products have, `header` in all. That sequence does
not compute anything and is not run. It makes the design the same whatever the
sizes are, so that the design kept on disk serves all of them, and every other
sequence is given to [`instructions`](@ref).

The products of such a design need not be whole tiles along any dimension:

- Blocks of rows and the last tile along `K` overlap the ones before, as in
  any staged design.
- `N` is at least `rows * n`. The last `rows` tiles of the columns are the last
  `rows * n` columns. The tiles before them start `columns` columns apart, as
  many as share the other columns evenly, and a core computes only the first
  `columns` columns of each (see [`generic_columns`](@ref)). Such a tile is
  written to the result whole, in order, so that the columns it holds no result
  for are written again by the tiles after it.

For `Int8` operands, whose cores multiply whole blocks:

- `K` need not be a multiple of `k`. The last tile of A is then as many columns
  of zeros, from the tile of zeros in the buffer of headers, as it takes to
  fill it up, followed by the columns that A has left; the last tile of B is
  its last `k` rows, of which the zeros meet those that the tile before had.
- The cores compute every tile whole. The tiles are placed and written as
  above, so that what one computes of the next is written again with the same
  values.
- `M` is at least `m` and, like `K`, a multiple of 4, so that every block of
  rows and tile starts on a 32-bit word.

With `kinds`, the design is a shared one (see [`SharedDesign`](@ref)): its cores
run one program whatever the products are, a [`SharedStage`](@ref) of these
kinds (see [`shared_kind`](@ref)), and the header of a product says which of
them it is. The products are then of `BFloat16` matrices stored as such, and
of these kinds. A header is a tile of B, which every
row of the array is sent ahead of the product's own, and the buffer of headers
holds one for each product. It is the last of the design's buffers, and those
that the products do not use are given the same array. Without `remainder`,
the cores have no code for a size along `K` that is not whole tiles, and the
products have none.
"""
Base.@kwdef struct GenericLayout
    cols::Int
    header::Int
    shims::Union{Nothing, Dict{String, Int}} = nothing
    canonical::Bool = false
    kinds::Union{Nothing, Vector{DataType}} = nothing
    remainder::Bool = true
end

"""
    shared_kind(s::MatMulStage) -> Type

What tells the code that a core of a shared design runs for the product `s`
from that of another: `Tuple{F,O,R}` of the type of its function's
[`Hole`](@ref) (`Nothing` without a function), the element type it is stored as
and the rows of a tile it uses.
"""
shared_kind(s::MatMulStage) = Tuple{typeof(hole(s.fused)), s.out, s.tilerows}

# The parts of a kind (see `shared_kind`).
kind_function(::Type{Tuple{F, O, R}}) where {F, O, R} = F
kind_rows(::Type{Tuple{F, O, R}}) where {F, O, R} = R

# A kind in words, for a message.
function describe_kind(::Type{Tuple{F, O, R}}) where {F, O, R}
    f = F === Nothing ? "no function" : "the function $(epilogue(F))"
    return "a product with $f, stored as $O, of which a core computes $R rows at a time"
end

# What a shared design takes: products of the design's kinds, of BFloat16
# matrices stored as such.
function check_shared(stages, kinds; a, b, k, remainder)
    (a === BFloat16 && b === BFloat16) || error(
        "IRON: a shared design computes products of BFloat16 matrices stored as such; got $a and $b"
    )
    for s in stages
        shared_kind(s) in kinds || error(
            "IRON: a shared design of $(length(kinds)) kinds of products was given one of another, $(describe_kind(shared_kind(s)))"
        )
        (remainder || s.K % k == 0) || error(
            "IRON: this shared design computes products whose K is whole tiles of $k; got $(s.K)"
        )
    end
    return nothing
end

"""
    matmul_program(T, stages; m=64, k=64, n=64, rows=4, window=2, a=T, b=T)

The design that computes the products `stages` (a vector of [`MatMulStage`](@ref))
one after another in one launch, on tiles of `m x k`, `k x n` and `m x n` and
`rows` rows of the array. A later product can take the result of an earlier one as
an operand: the launch waits for each product to be complete in its host buffer
before it starts the next.

All products share the design's FIFOs, tiles and routing, and each core runs the
products in turn as stages of one program ([`CoreStage`](@ref)). What varies from
one product to the next:

- the sizes. `N` is a multiple of `rows * n`. `K` is at least `k`; where it is not
  a multiple, the last tiles of A and B overlap the ones before, and the cores skip
  what they have already added.
- the number of rows, how much of the array is used for them and how much of a
  tile: a product with few rows takes fewer columns of the array, or the first
  `tilerows` rows of each tile. Blocks of rows overlap where `M` is not a
  multiple of `m`.
- the fused function and the element type of the result. The result FIFOs carry
  `BFloat16` if any product stores that, and a `Float32` result then travels as
  pairs of them, which takes `tilerows <= m ÷ 2`.
- whether the result goes through a [`ColumnPass`](@ref), for a function of
  columns that do not fit a tile. The design's result FIFOs then carry
  `BFloat16`, and its tiles have 64 rows.

For `Int8` operands the cores hold their tiles as strips of 8 rows and multiply
them in 8 x 8 blocks, so the products are made of whole tiles, unless the design
is shape-generic (see [`GenericLayout`](@ref)): `M` a multiple of
`m`, itself a multiple of 16, `K` of `k`, a multiple of 8, and `n` a multiple of
$(8 * BLOCKS). The results of a design are all `Int32` or all `Int8`, the latter
by [`shift_round_saturate`](@ref). The vector arguments of a fused function are
`Int32`, and their buffer holds them as described for `pack_arguments!`.

`a` and `b` are the element types the operands A and B of every product are stored
in: `T`, or for `BFloat16` a type in lower precision that the cores decode to it,
each tile into a buffer of the core's own before it is multiplied. That is a
microfloat stored one code per byte, [`Packed`](@ref) codes or [`MX`](@ref)
blocks. The buffers of such operands, and of the arguments of a function fused
into a product whose A is one, are bytes:

- A matrix of microfloats is the plain matrix, and the sizes are as for `BFloat16`.
- Packed codes and MX blocks are stored in chunks of bands of `m` (for A) or `k`
  (for B) rows, as [`QuantizedMatrix`](@ref) lays them out for 64: a band for
  every block of rows of A, with `K` and `k` multiples of the columns of a chunk
  of A, or a band for every tile along `K` of B, with `N` and `n` multiples of
  the columns of a chunk of B. Where the rows are not whole bands, the last
  band holds the last `m` (or `k`) rows.
- The arguments take the first bytes of a tile of A: the buffer has a tile for
  every block of rows, and in it argument `q` is the `2 m` bytes from byte
  `2 m (q - 1)` on.
"""
function matmul_program(
        ::Type{T}, stages::AbstractVector{MatMulStage};
        m::Integer = 64, k::Integer = 64, n::Integer = 64, rows::Integer = 4,
        window::Integer = 2, a::Type = T, b::Type = T,
        generic::Union{Nothing, GenericLayout} = nothing,
    ) where {T}
    # With `generic.kinds` the design is a shared one (see `GenericLayout`).
    # What that changes below, each where `kinds` is asked for: the result
    # FIFOs carry `T` and the fused arguments and the stack are those of the
    # kinds, not of `stages`; a core runs one `SharedStage` and not a stage for
    # each product; and the headers are tiles of B, one for each product, in
    # the last buffer, which the unused buffers are given too.
    S = acctype(T)
    strips = T === Int8
    TA, TB = a, b
    (operand_family(TA) === T && operand_family(TB) === T) ||
        error("IRON: this design multiplies operands that are or decode to $T, not $TA and $TB")
    # A and B and their tiles as they are stored, in chunks: a tile of A is `ka`
    # chunks of `ma` elements of `TA`, and a tile of B is `nb` chunks of `kb`.
    ca, cb = chunk_columns(TA, m), chunk_columns(TB, k)
    ma, kb = chunk_rows(TA, m), chunk_rows(TB, k)
    (k % ca == 0 && n % cb == 0) || error(
        "IRON: a core's tiles must be whole chunks: k a multiple of $ca for $TA and \
        n of $cb for $TB; got $m x $k x $n"
    )
    ka, nb = k ÷ ca, n ÷ cb
    ((!is_decoded(TA) || m % UNIT_LANES == 0) && (!is_decoded(TB) || k % UNIT_LANES == 0)) || error(
        "IRON: a tile that is decoded is whole runs of $UNIT_LANES codes down its \
        columns: m a multiple of $UNIT_LANES for $TA and k for $TB; got $m x $k x $n"
    )
    isempty(stages) && error("IRON: a design needs at least one product")
    (m % 16 == 0 && k % 2 == 0) || error(
        "IRON: a core's $T tiles must be whole vectors and words: m a multiple of \
        16 and k even; got $m x $k x $n"
    )
    (!strips || (k % 8 == 0 && n % (8 * BLOCKS) == 0)) || error(
        "IRON: a core's Int8 tiles must be whole blocks: k a multiple of 8 and n \
        of $(8 * BLOCKS); got $m x $k x $n"
    )
    1 <= rows <= 4 || error("IRON: the array has 4 rows of cores; got $rows")
    cols = generic === nothing ? maximum(s -> s.cols, stages) : generic.cols
    1 <= minimum(s -> s.cols, stages) && maximum(s -> s.cols, stages) <= cols <= 8 ||
        error("IRON: the array has 8 columns of cores; a product uses between 1 and 8")
    generic === nothing || check_generic(T, stages, generic; a, b, m, k, n, rows)
    kinds = generic === nothing ? nothing : generic.kinds
    kinds === nothing || check_shared(stages, kinds; a, b, k, generic.remainder)
    # What the result FIFOs carry, and whether a tile is accumulated in place.
    # A shared design is the same for all products of its kinds.
    OC = (kinds !== nothing || any(s -> s.out === T || s.columns !== nothing, stages)) ? T : S
    inplace = OC === S
    Q = kinds === nothing ? maximum(s -> nargs(s.fused), stages) : maximum(nargs ∘ kind_function, kinds)
    for s in stages
        (s.out === T || s.out === S) ||
            error("IRON: a product of $T is stored as $T or $S, not as $(s.out)")
        (!strips || (s.out === OC && (generic !== nothing || (s.M == s.bands * s.cols * m && s.K % k == 0)))) || error(
            "IRON: products of Int8 in one design are stored in one element type \
            and made of whole tiles; got one of $(s.M) x $(s.K) stored as $(s.out) \
            in a design with tiles of $m x $k and results of $OC"
        )
        (s.tilerows % 16 == 0 && 16 <= s.tilerows <= (s.out === OC ? m : m ÷ 2)) || error(
            "IRON: a product stored as $(s.out) in a design with $m-row tiles of $OC \
            uses a multiple of 16 rows of them, at most $(s.out === OC ? m : m ÷ 2); \
            got $(s.tilerows)"
        )
        mc = m * sizeof(OC) ÷ sizeof(s.out)
        (m <= s.M <= s.bands * s.cols * m && iseven(s.M - m) && (is_grouped(TA) || (s.M - m) * sizeof(TA) % 4 == 0)) || error(
            "IRON: a product's $(s.bands * s.cols) blocks of $m rows must cover its \
            rows, at least $m, and start at even rows and on 32-bit words of A; \
            got M = $(s.M)"
        )
        (s.K % ca == 0 && s.N % cb == 0) || error(
            "IRON: operands of $TA and $TB need K a multiple of $ca and N of $cb; \
            got K = $(s.K), N = $(s.N)"
        )
        (mc == m || (s.M == s.bands * s.cols * m && m % 32 == 0)) || error(
            "IRON: a product stored as $(s.out) in a design with tiles of $OC is \
            made of whole blocks of $m rows, a multiple of 32; got M = $(s.M)"
        )
        ((generic === nothing ? s.N % (rows * n) == 0 : s.N >= rows * n) && s.K >= k && s.bands >= 1) || error(
            "IRON: a product needs N a multiple of $(rows * n) and K of at least $k; \
            got K = $(s.K), N = $(s.N)"
        )
        cld(s.N, rows * n) <= 256 || error(
            "IRON: a band of A is resent once per $(rows * n) columns of B, at most \
            256 times; N = $(s.N) needs $(s.N ÷ (rows * n)). Multiply in several parts"
        )
        (column_rows(s.fused) <= s.tilerows && (!reduces_columns(s.fused) || s.bands * s.cols == 1)) || error(
            "IRON: a function of whole columns is computed by a core, of the \
            $(s.tilerows) rows of its tile; this one is of columns of \
            $(column_rows(s.fused)) rows in a product of $(s.bands * s.cols) tiles"
        )
        (nargs(s.fused) == 0) == (s.arguments == 0) || error(
            "IRON: a product has a buffer of arguments exactly if its fused function \
            takes any"
        )
        s.columns === nothing || check_columns(T, s, s.columns; m, k, n, rows)
        if !isempty(s.more)
            (generic !== nothing && TA === TB === BFloat16 && all(K -> K >= k && K % k == 0, (s.K, last.(s.more)...))) || error(
                "IRON: a sum of products is computed by a shape-generic design for \
                BFloat16 matrices, in whole tiles of $k along K; got terms of \
                $(join((s.K, last.(s.more)...), ", ")) in a design for $TA and $TB"
            )
        end
    end
    Q <= max_arguments(TA, m, k) || error(
        "IRON: a fused function takes at most $(max_arguments(TA, m, k)) vector \
        arguments in a design with tiles of $m x $k of $TA, got $Q"
    )
    arguments = arguments_tile(T, m, Q)
    (; stack, used) = if kinds === nothing
        staged_core(TA, TB, stages; m, k, n)
    else
        columns = any(F -> reduces_columns(epilogue(kind_function(F))), kinds)
        stack = columns ? COLUMN_STACK : FUSED_STACK
        (; stack, used = core_bytes(TA, TB, OC, m, k, n, Q, stack))
    end
    buffers = CoreBuffers{!inplace, is_decoded(TA), is_decoded(TB)}()
    used <= CORE_MEMORY || error(
        "IRON: tiles of $m x $k of $TA, $k x $n of $TB and $m x $n need $used bytes \
        of a core's $CORE_MEMORY"
    )
    # A core that decodes an operand keeps more vectors on its stack, the more the
    # taller its tiles are, and a tile in chunks is a whole band. Its stack is
    # what the tiles leave of the memory; `aiecc` rejects a design that needs more.
    (is_decoded(TA) || is_decoded(TB)) && (stack += (CORE_MEMORY - used) ÷ 64 * 64)

    a_in = ObjectFifo[ObjectFifo{Tile{TA, Tuple{ma, ka}}}("a_in$c") for c in 1:cols]
    b_in = ObjectFifo[ObjectFifo{Tile{TB, Tuple{kb, nb}}}("b_in$r") for r in 1:rows]
    # A core's tiles: plain matrices, the chunks of an operand that is decoded,
    # or for `Int8` strips of 8 rows, which the memory tiles make of the matrices
    # they hold and undo for the result.
    R, RB = strips ? (8, 8) : (m, k)
    as_strips(r, p, q) = strips ?
        (; to_stream = x -> PermutedDimsArray(reshape(x, r, p ÷ r, q), (1, 3, 2))) : (;)
    as_matrix = strips ? (; to_stream = x -> PermutedDimsArray(x, (1, 3, 2))) : (;)
    a = ObjectFifo[
        ObjectFifo{strips ? Tile{T, Tuple{R, k, m ÷ R}} : Tile{TA, Tuple{ma, ka, 1}}}("a$c"; as_strips(R, m, k)...)
            for c in 1:cols
    ]
    b = ObjectFifo[
        ObjectFifo{strips ? Tile{T, Tuple{RB, n, k ÷ RB}} : Tile{TB, Tuple{kb, nb, 1}}}("b$r"; as_strips(RB, k, n)...)
            for r in 1:rows
    ]
    c_core = ObjectFifo[
        ObjectFifo{Tile{OC, Tuple{R, n, m ÷ R}}}("c$(r)_$c"; depth = 1, as_matrix...)
            for r in 1:rows, c in 1:cols
    ]
    c_out = ObjectFifo[ObjectFifo{Tile{OC, Tuple{m, n, rows}}}("c_out$c"; depth = 1) for c in 1:cols]

    # The pairs of operand tiles in a product: whole ones, and a last one that
    # starts `k` before the end of K.
    full(s) = s.K ÷ k
    partial(s) = s.K % k != 0
    rt = Runtime()
    for c in 1:cols, r in 1:rows
        core_stages = Any[]
        kinds === nothing || push!(core_stages, SharedStage{m, Tuple{kinds...}, c, generic.remainder}())
        for s in stages
            kinds === nothing || break
            groups = s.N ÷ (rows * n)
            F = typeof(hole(s.fused))
            if generic !== nothing
                push!(core_stages, GenericStage{s.tilerows, F, s.out}())
                continue
            end
            push!(
                core_stages, c <= s.cols ?
                    CoreStage{true, s.bands * groups, full(s), partial(s) ? k - s.K % k + 1 : 1, s.tilerows, F, s.out}() :
                    CoreStage{false, s.bands * groups * (full(s) + partial(s)), 0, 1, s.tilerows, F, s.out}()
            )
            pass = s.columns
            pass === nothing && continue
            Mc = s.M * sizeof(OC) ÷ sizeof(s.out)
            push!(
                core_stages, ColumnStage{
                    c <= pass.cols ? c : 0, pass.cols, s.N ÷ (pass.columns * rows * pass.cols),
                    Mc ÷ pass.block, pass.block, pass.columns, pass.rows, typeof(hole(pass.fused)),
                }()
            )
        end
        endpoints = Endpoint[consumer(a[c]), consumer(b[r]), producer(c_core[r, c])]
        tile = (c - 1, r + 1)
        worker = Worker(
            staged_core, endpoints, buffers, Tuple(core_stages); manual = true, tile,
            scratch = core_scratch(buffers, Tile{S, Tuple{R, n, m ÷ R}}, arguments, m, k, n),
            stack_size = stack,
        )
        start!(rt, worker)
    end
    for c in 1:cols
        link!(rt, a_in[c] => a[c])
        link!(rt, c_core[:, c] => c_out[c])
    end
    for r in 1:rows
        link!(rt, b_in[r] => b[r])
    end

    # The host side, one product after another. A pass over the array combines one
    # band of A per column with one band of B per row. For each set of bands of A,
    # the columns keep resending their band while the rows step through all of B,
    # `rows` bands per pass, so column `c` receives its rows of C from left to
    # right. A fused function's arguments for the band go ahead of it each time, as
    # one more tile. A block of the result takes `mc` rows of its buffer. Rows and
    # columns of A and B are counted in what their buffers hold: `m` rows of A are
    # `ma` of its buffer and `k` columns are `ka`, and likewise for B.
    if generic !== nothing && generic.canonical
        generic.header >= 3 || error("IRON: a design's products have at least three buffers")
        for c in 1:cols
            fill!(rt, producer(a_in[c]), 1; wait = true)
            drain!(rt, consumer(c_out[c]), 3; wait = true)
        end
        for r in 1:rows
            fill!(rt, producer(b_in[r]), 2; wait = true)
        end
        return Program(
            npu2, rt, Type[
                tiletype(a_in[1]), tiletype(b_in[1]), tiletype(c_out[1]),
                fill(tiletype(a_in[1]), generic.header - 3)...,
            ],
        )
    end
    held = Dict{Int, Type}()
    buffer!(i, tile) = get!(held, i, tile) === tile || error(
        "IRON: buffer $i of the design is used as a $(held[i]) and as a $tile"
    )
    if kinds !== nothing
        buffer!(generic.header, Tile{TB, Tuple{k, n * length(stages)}})
    elseif generic !== nothing
        buffer!(generic.header, Tile{TA, Tuple{ma, ka * header_tiles(T, cols, length(stages))}})
    end
    descriptors = Descriptors(generic === nothing ? nothing : generic.shims)
    for (index, s) in enumerate(stages)
        groups = s.N ÷ (rows * n)
        mc = m * sizeof(OC) ÷ sizeof(s.out)
        Mc = s.M * mc ÷ m
        blocks = s.bands * s.cols
        buffer!(s.a, Tile{TA, Tuple{stored_rows(TA, s.M, m), s.K ÷ ca}})
        buffer!(s.b, Tile{TB, Tuple{stored_rows(TB, s.K, k), s.N ÷ cb}})
        buffer!(s.c, Tile{s.out, Tuple{Mc, s.N}})
        # Arguments in a buffer of `BFloat16` are laid out like A. In a buffer of
        # bytes every block of rows has a tile of its own.
        s.arguments == 0 || buffer!(
            s.arguments, TA === BFloat16 ? Tile{T, Tuple{s.M, k}} : Tile{TA, Tuple{blocks * ma, ka}},
        )
        for (ta, tb, Kt) in s.more
            buffer!(ta, Tile{TA, Tuple{s.M, Kt}})
            buffer!(tb, Tile{TB, Tuple{Kt, s.N}})
        end
        if generic !== nothing
            generic_sequence!(
                rt, descriptors, s, generic, index;
                a_in, b_in, c_out, T, TA, TB, OC, m, k, n, rows, cols, window,
                products = length(stages),
            )
            continue
        end
        whole = 1:(ka * full(s))
        last = (s.K ÷ ca - ka + 1):(s.K ÷ ca)
        whole_b = 1:(kb * full(s))
        last_b = block_rows(TB, cld(s.K, k) - 1, s.K, k)
        done_a, done_c = [], []
        for band in 1:s.bands
            sent_a, sent_c = [], []
            for c in 1:s.cols
                block = (band - 1) * s.cols + c - 1
                i = block_rows(TA, block, s.M, m)
                ie = TA === BFloat16 ? i : block * ma .+ (1:ma)
                ic = min(block * mc, Mc - mc) .+ (1:mc)
                push!(sent_c, drain!(C -> view(C, ic, :), rt, consumer(c_out[c]), s.c))
                parts = Pair{Int, Any}[]
                s.arguments == 0 || push!(parts, s.arguments => (E -> view(E, ie, :)))
                isempty(whole) || push!(parts, s.a => (A -> view(A, i, whole)))
                partial(s) && push!(parts, s.a => (A -> view(A, i, last)))
                push!(sent_a, fill!(rt, producer(a_in[c]), parts; repeat = groups, wait = true))
            end
            # A DMA channel queues at most four transfers, so each row waits for an
            # earlier band of B to finish before queueing the next.
            queued = [[] for _ in 1:rows]
            for group in 1:groups, r in 1:rows
                j = ((group - 1) * rows + r - 1) * nb .+ (1:nb)
                length(queued[r]) >= window && await!(rt, popfirst!(queued[r]))
                # `k` rows at a time: the tile order is (row tile, column), not B's
                # own (column, row tile).
                parts = Pair{Int, Any}[]
                isempty(whole_b) || push!(
                    parts, s.b => (B -> PermutedDimsArray(reshape(view(B, whole_b, j), kb, full(s), nb), (1, 3, 2)))
                )
                partial(s) && push!(parts, s.b => (B -> view(B, last_b, j)))
                push!(queued[r], fill!(rt, producer(b_in[r]), parts; wait = true))
            end
            foreach(q -> foreach(t -> await!(rt, t), q), queued)
            # All of B has gone through for this set of bands, so the previous set
            # is complete: collect its results, and the tokens of the transfers of
            # A, which releases their buffer descriptors.
            foreach(t -> await!(rt, t), done_c)
            foreach(t -> await!(rt, t), done_a)
            done_a, done_c = sent_a, sent_c
        end
        # The product is complete before the next one, which may read it, starts.
        foreach(t -> await!(rt, t), done_c)
        foreach(t -> await!(rt, t), done_a)
        pass = s.columns
        pass === nothing && continue
        # The pass over the columns of the result. Core `(r, c)` works on `q`
        # columns at a time, in round `i` on those from column
        # `(((i - 1) * pass.cols + c - 1) * rows + r - 1) * q` on: a column of the
        # array then returns `rows * q` adjacent columns, and a row of the array
        # is sent every `rows`-th set of `q`.
        buffer!(pass.out, Tile{Float32, Tuple{Mc, s.N}})
        q, mb = pass.columns, pass.block
        blocks = Mc ÷ mb
        rounds = s.N ÷ (q * rows * pass.cols)
        if blocks == 1
            sent = [
                drain!(P -> view(reshape(P, Mc, rows * q, pass.cols, rounds), :, :, c, :), rt, consumer(c_out[c]), pass.out)
                    for c in 1:pass.cols
            ]
            for r in 1:rows
                t = fill!(rt, producer(b_in[r]), s.c; wait = true) do X
                    view(reshape(X, Mc, q, rows, pass.cols * rounds), :, :, r, :)
                end
                push!(sent, t)
            end
            foreach(t -> await!(rt, t), sent)
            continue
        end
        # One block of rows after the other, each for all cores of a row of the
        # array, and all of them once per reduction and once for the result, of
        # which a column of the array returns all blocks in one transfer.
        steps = length(reductions(pass.fused)) + 1
        for round in 1:rounds
            sent = [
                drain!(rt, consumer(c_out[c]), pass.out) do P
                    PermutedDimsArray(view(reshape(P, mb, blocks, rows * q, pass.cols, rounds), :, :, :, c, round), (1, 3, 2))
                end for c in 1:pass.cols
            ]
            queued = [[] for _ in 1:rows]
            for _ in 1:steps, block in 1:blocks, r in 1:rows
                length(queued[r]) >= window && await!(rt, popfirst!(queued[r]))
                t = fill!(rt, producer(b_in[r]), s.c; wait = true) do X
                    view(reshape(X, mb, blocks, q, rows, pass.cols, rounds), :, block, :, r, :, round)
                end
                push!(queued[r], t)
            end
            foreach(ts -> foreach(t -> await!(rt, t), ts), queued)
            foreach(t -> await!(rt, t), sent)
        end
    end
    # A shared design has its buffers whatever the products use of them.
    kinds === nothing || foreach(i -> get!(held, i, held[generic.header]), 1:generic.header)
    all(i -> haskey(held, i), 1:maximum(keys(held))) ||
        error("IRON: the products' buffers must be numbered from 1 without gaps")
    return Program(npu2, rt, Type[held[i] for i in 1:length(held)])
end


# The rows that a buffer of `T` has for `rows` rows of a matrix cut into blocks of
# `m`, and those of them that hold block `block` (from 0). A plain matrix has its
# rows, and a block that would pass its end starts `m` rows before it. A matrix
# in chunks has a band for every block, the last of which holds the last rows if
# they are not a whole band (see `end_aligned`).
stored_rows(::Type{T}, rows::Integer, m::Integer) where {T} =
    is_grouped(T) ? cld(rows, m) * chunk_rows(T, m) : rows
function block_rows(::Type{T}, block::Integer, rows::Integer, m::Integer) where {T}
    is_grouped(T) && return block * chunk_rows(T, m) .+ (1:chunk_rows(T, m))
    return min(block * m, rows - m) .+ (1:m)
end

# The tiles of A that the buffer of headers of a shape-generic design holds: one
# for every column of the array and product, and for `Int8` one of zeros after
# them, which fills up the last tile along `K`.
header_tiles(::Type{T}, cols::Integer, products::Integer) where {T} = cols * products + (T === Int8)

# --- shape-generic designs --------------------------------------------------------

# What a shape-generic design takes: products of BFloat16 operands stored as such,
# without a pass over the columns of the result, with or without a function fused
# in.
function check_generic(::Type{T}, stages, g::GenericLayout; a, b, m, k, n, rows) where {T}
    is_grouped(b) && error(
        "IRON: a shape-generic design takes a B that is not stored in chunks; got $b"
    )
    for s in stages
        s.columns === nothing || error(
            "IRON: a shape-generic design has no pass over the columns of a product"
        )
    end
    return nothing
end

"""
    generic_columns(N, n, rows) -> (; groups, columns)

How a shape-generic design with tiles of `n` columns on `rows` rows of the array
computes the `N` columns of a product, at least `rows * n`: in `groups` sets of
`rows` tiles, one for each row of the array. The last set is the last `rows * n`
columns. The tiles before it start `columns` columns apart, and the cores compute
the first `columns` columns of each: the fewest that take these tiles up to where
the last set starts, so that every core computes about `N / rows` columns
whatever `N` is. A tile is `n` columns of B wherever it starts, which stay
within B: only the columns a core does not compute overlap the next tiles.
"""
function generic_columns(N::Integer, n::Integer, rows::Integer)
    N >= rows * n || error(
        "IRON: a shape-generic design with tiles of $n columns on $rows rows of the \
        array computes at least $(rows * n) columns, got $N"
    )
    groups = cld(N, rows * n)
    groups == 1 && return (; groups, columns = Int(n))
    columns = cld(N - rows * n, rows * (groups - 1))
    ((groups - 1) * rows - 1) * columns + n <= N || error(
        "IRON: tiles of $n columns that start $columns apart do not fit $N columns"
    )
    return (; groups, columns)
end

# What the header of the product `s` tells its sizes with, whatever the cores
# that read it: the values of `HEADER_FIELDS` but for `active`.
function header_sizes(s::MatMulStage; k::Integer, n::Integer, rows::Integer, strips::Bool = false)
    full, partial = s.K ÷ k, s.K % k != 0
    (; groups, columns) = generic_columns(s.N, n, rows)
    # The tiles of the terms added to the product follow its own.
    full += sum(t -> t[3] ÷ k, s.more; init = 0)
    # The last tile of `Int8` operands is whole: the host fills it up.
    return (;
        s.bands, groups, columns, last = n, full = full + (strips && partial),
        k0 = (partial && !strips) ? k - s.K % k + 1 : 1,
    )
end

"""
    generic_headers(stages; k, n, rows, cols, kinds=nothing) -> Matrix{Int}

The headers of the products `stages` of a shape-generic design with tiles of `k`
columns of A and `n` of B on `rows x cols` cores: column `(i - 1) * cols + c`
holds the values for column `c` of the array in product `i`, in the order of
`HEADER_FIELDS`, as [`GenericStage`](@ref) reads them. For a shared design of
the kinds `kinds`, a product has one header, column `i`, with the values of
`SHARED_FIELDS` (see [`SharedStage`](@ref)).
"""
function generic_headers(
        stages::AbstractVector{MatMulStage}; k::Integer, n::Integer, rows::Integer, cols::Integer,
        strips::Bool = false, kinds::Union{Nothing, Vector{DataType}} = nothing,
    )
    shared = kinds !== nothing
    fields = shared ? SHARED_FIELDS : HEADER_FIELDS
    headers = zeros(Int, length(fields), (shared ? 1 : cols) * length(stages))
    for (i, s) in enumerate(stages)
        sizes = header_sizes(s; k, n, rows, strips)
        if shared
            values = (; sizes..., s.cols, kind = something(findfirst(==(shared_kind(s)), kinds)))
            headers[:, i] = [values[name] for name in fields]
        else
            for c in 1:cols
                values = (; sizes..., active = Int(c <= s.cols))
                headers[:, (i - 1) * cols + c] = [values[name] for name in fields]
            end
        end
    end
    return headers
end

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

# The host's transfers for product `index` of a shape-generic design, `s`: as for
# any staged design, with a header ahead of the first block of rows of every
# column of the array, and the columns laid out as `generic_columns` says.
# `final` says that it is the last product of the launch.
function generic_sequence!(
        rt::Runtime, d::Descriptors, s::MatMulStage, generic::GenericLayout, index::Integer;
        a_in, b_in, c_out, T, TA, TB, OC, m, k, n, rows, cols, window, products::Integer = index,
    )
    final = index == products
    strips = T === Int8
    ca, cb = chunk_columns(TA, m), chunk_columns(TB, k)
    ma, kb = chunk_rows(TA, m), chunk_rows(TB, k)
    ka, nb = k ÷ ca, n ÷ cb
    (; groups, columns) = generic_columns(s.N, n, rows)
    full, partial = s.K ÷ k, s.K % k != 0
    mc = m * sizeof(OC) ÷ sizeof(s.out)
    Mc = s.M * mc ÷ m
    whole = 1:(ka * full)
    tail = (s.K ÷ ca - ka + 1):(s.K ÷ ca)
    whole_b = 1:(kb * full)
    tail_b = block_rows(TB, cld(s.K, k) - 1, s.K, k)
    header(c) = generic.header => (H -> view(H, :, ((index - 1) * cols + c - 1) * ka .+ (1:ka)))
    # The header of a shared design is a tile of B, for all columns of the array.
    shared = generic.kinds !== nothing
    shared_header = generic.header => (H -> view(H, :, (index - 1) * n .+ (1:n)))
    # The cores of a column that the product does not use only read its header.
    # The sequence waits for such a transfer only if another product follows,
    # whose transfers take the same buffer descriptors.
    idle = shared ? Transfer[] : [
            issue!(d, rt, producer(a_in[c]), [header(c)]; wait = !final) for c in (s.cols + 1):cols
        ]
    ready!(d, idle)
    # The tiles of the sets before the last, `before` of them, are written to the
    # result `columns` columns apart, each over the columns that the one before
    # it holds no result for; then the last set, which is all results.
    before = (groups - 1) * rows
    function result_parts(ic)
        parts = Pair{Int, Any}[]
        if before > 0 && columns == n
            push!(parts, s.c => (C -> view(C, ic, 1:(before * n))))
        elseif before > 0
            push!(parts, s.c => AccessPattern(first(ic) - 1, [(before, columns * Mc), (n, Mc), (mc, 1)]))
        end
        push!(parts, s.c => (C -> view(C, ic, (s.N - rows * n + 1):s.N)))
        return parts
    end
    done = Transfer[]
    for band in 1:s.bands
        sent = Transfer[]
        for c in 1:s.cols
            block = (band - 1) * s.cols + c - 1
            i = block_rows(TA, block, s.M, m)
            ie = TA === BFloat16 ? i : block * ma .+ (1:ma)
            ic = min(block * mc, Mc - mc) .+ (1:mc)
            push!(sent, issue!(d, rt, consumer(c_out[c]), result_parts(ic)))
            parts = Pair{Int, Any}[]
            s.arguments == 0 || push!(parts, s.arguments => (E -> view(E, ie, :)))
            isempty(whole) || push!(parts, s.a => (A -> view(A, i, whole)))
            if partial && strips
                # The last tile is zeros and then the columns that are left, which
                # meet the last rows of B's last tile.
                rest = s.K % k
                push!(parts, generic.header => (H -> view(H, :, cols * products * ka .+ (1:(k - rest)))))
                push!(parts, s.a => (A -> view(A, i, (s.K - rest + 1):s.K)))
            elseif partial
                push!(parts, s.a => (A -> view(A, i, tail)))
            end
            for (ta, _, Kt) in s.more
                push!(parts, ta => (A -> view(A, i, 1:Kt)))
            end
            repeat = groups
            if shared
                # Nothing goes ahead of the blocks on A's FIFO.
            elseif band == 1 && groups > 1 && 2 * length(parts) + 1 > SHIM_DESCRIPTORS ÷ 2
                # A block of this many parts is sent in one transfer for all
                # its sets, and the header in one of its own: two columns of
                # the array share the descriptors of a shim tile.
                push!(sent, issue!(d, rt, producer(a_in[c]), [header(c)]; early = true))
            elseif band == 1
                # The header goes ahead of the block for the first set of tiles,
                # in the same transfer, which is over well before the block's
                # other sets are.
                push!(sent, issue!(d, rt, producer(a_in[c]), [header(c); parts]; early = groups > 1))
                repeat -= 1
            end
            repeat > 0 && push!(sent, issue!(d, rt, producer(a_in[c]), parts; repeat))
        end
        # A DMA channel queues at most four transfers, so each row waits for an
        # earlier band of B to finish before queueing the next.
        queued = [Transfer[] for _ in 1:rows]
        for group in 1:groups
            for r in 1:rows
                start = group < groups ? ((group - 1) * rows + r - 1) * columns : s.N - (rows - r + 1) * n
                start % cb == 0 ||
                    error("IRON: a tile of B stored as $TB starts on a chunk of $cb columns, not at column $start")
                j = start ÷ cb .+ (1:nb)
                length(queued[r]) >= window && retire!(d, rt, popfirst!(queued[r]))
                parts = Pair{Int, Any}[]
                (shared && band == 1 && group == 1) && push!(parts, shared_header)
                isempty(whole_b) || push!(
                    parts, s.b => (B -> PermutedDimsArray(reshape(view(B, whole_b, j), kb, full, nb), (1, 3, 2)))
                )
                partial && push!(parts, s.b => (B -> view(B, tail_b, j)))
                for (_, tb, Kt) in s.more
                    push!(parts, tb => (B -> PermutedDimsArray(reshape(view(B, 1:Kt, j), k, Kt ÷ k, n), (1, 3, 2))))
                end
                push!(queued[r], issue!(d, rt, producer(b_in[r]), parts; early = true))
            end
            # Every row has its tiles of this set, so the cores can take them.
            ready!(d, [q[end] for q in queued])
        end
        ready!(d, sent)
        foreach(q -> foreach(t -> retire!(d, rt, t), q), queued)
        # All of B has gone through for this set of bands, so the previous set is
        # complete.
        foreach(t -> retire!(d, rt, t), done)
        done = sent
    end
    # The product is complete before the next one, which may read it, starts.
    foreach(t -> retire!(d, rt, t), done)
    foreach(t -> retire!(d, rt, t), idle)
    return nothing
end

# What a design with tiles of `m x k`, `k x n` and `m x n` on `rows` rows of the
# array needs of the pass `pass` over the result of its product `s`.
function check_columns(::Type{T}, s::MatMulStage, pass::ColumnPass; m, k, n, rows) where {T}
    (T === BFloat16 && s.out === Float32 && m == 64 && k == 64) || error(
        "IRON: a pass over columns takes the Float32 result of a product of \
        BFloat16 matrices in a design with tiles of 64 rows; got a product of $T \
        stored as $(s.out) and tiles of $m x $k"
    )
    Mc = s.M ÷ 2
    q, mb = pass.columns, pass.block
    (s.tilerows == 32 && pass.rows <= Mc) || error(
        "IRON: a pass over columns takes a result made of whole blocks of 32 rows \
        that has the $(pass.rows) rows of the columns; got blocks of $(s.tilerows) \
        rows and $Mc rows"
    )
    (mb % 32 == 0 && Mc % mb == 0 && mb * q == 32 * n) || error(
        "IRON: the blocks of a pass over columns are $(32 * n) values, a tile of B, \
        in a multiple of 32 rows that the $Mc rows of the result are whole blocks \
        of; got blocks of $mb x $q"
    )
    # A longer run of words takes two of the three dimensions of the host's DMA.
    (mb == Mc || mb <= 1023) || error(
        "IRON: the blocks of a pass over columns that are not whole columns have \
        at most 1023 rows; got $mb of $Mc"
    )
    (1 <= pass.cols <= s.cols && s.N % (q * rows * pass.cols) == 0) || error(
        "IRON: a pass over columns uses columns of the array that its product \
        does, here up to $(s.cols), and each of its $(rows * pass.cols) cores takes \
        $q columns at a time, which the $(s.N) columns must be a multiple of"
    )
    (nargs(pass.fused) == 0 && 1 <= length(reductions(pass.fused)) <= 2) || error(
        "IRON: a function of columns computed in a pass of its own takes no \
        arguments and has one or two reductions; this one has \
        $(nargs(pass.fused)) and $(length(reductions(pass.fused)))"
    )
    return nothing
end

"""
    matmul_program(T, M, K, N; m=tilerows(T), k=64, n=64, rows=4, cols=8, window=2,
                   fused=nothing, out=acctype(T), a=T, b=T)

The design computing the `M x N` product of an `M x K` and a `K x N` matrix of
`T` (`Int8` or `BFloat16`), in `acctype(T)`, on `rows x cols` cores with tiles of
`m x k`, `k x n` and `m x n`. Its three buffers are A, B and C.

The tile sizes are bounded by the memory of a compute tile (see `tilerows`). `M`
must be a multiple of `cols * m` and `N` of `rows * n`. For `Int8`, `K` must be a
multiple of `k`; pad the matrices with zeros otherwise.

For `BFloat16` this is the staged design with one product (see the method for
[`MatMulStage`](@ref)s): `fused` is an [`Epilogue`](@ref), an elementwise function of the
product, which the cores apply to each tile of it before they send it, and C then
holds the function's values, of element type `out`. A function with vector
arguments takes them from a fourth buffer, an `M x k` matrix of `T` whose column
`q` is argument `q`. `a` and `b` are the element types A and B are stored in, as
for the staged design.
"""
function matmul_program(
        ::Type{BFloat16}, M::Integer, K::Integer, N::Integer;
        m::Integer = tilerows(BFloat16), k::Integer = 64, n::Integer = 64,
        rows::Integer = 4, cols::Integer = 8, window::Integer = 2,
        fused::Union{Nothing, Epilogue} = nothing, out::Type = acctype(BFloat16),
        a::Type = BFloat16, b::Type = BFloat16,
    )
    M % (cols * m) == 0 || error(
        "IRON: the matrices must be whole tiles: M a multiple of $(cols * m); got $M"
    )
    stage = MatMulStage(;
        M, bands = M ÷ (cols * m), cols, tilerows = m, K, N, fused, out, a = 1, b = 2, c = 3,
        arguments = (fused === nothing || nargs(fused) == 0) ? 0 : 4,
    )
    return matmul_program(BFloat16, [stage]; m, k, n, rows, window, a, b)
end

function matmul_program(
        ::Type{Int8}, M::Integer, K::Integer, N::Integer;
        m::Integer = tilerows(Int8), k::Integer = 64, n::Integer = 64,
        rows::Integer = 4, cols::Integer = 8, window::Integer = 2,
    )
    T, S = Int8, Int32
    R, Q = striprows(T, m, k)
    (m % 16 == 0 && k % 8 == 0 && n % (8 * BLOCKS) == 0) || error(
        "IRON: a core's Int8 tiles must be whole vectors and blocks: m a multiple \
        of 16, k of 8, n of $(8 * BLOCKS); got $m x $k x $n"
    )
    (M % (cols * m) == 0 && N % (rows * n) == 0 && K % k == 0) || error(
        "IRON: the matrices must be whole tiles: M a multiple of $(cols * m), N of \
        $(rows * n), K of $k; got $M x $K x $N"
    )
    (1 <= rows <= 4 && 1 <= cols <= 8) ||
        error("IRON: the array has 4 rows and 8 columns of cores; got $rows x $cols")
    bands, groups, KT = M ÷ (cols * m), N ÷ (rows * n), K ÷ k
    groups <= 256 || error(
        "IRON: a band of A is resent once per $(rows * n) columns of B, at most 256 \
        times; N = $N needs $groups. Multiply in several parts"
    )
    used = sizeof(T) * 2 * (m * k + k * n) + sizeof(S) * m * n + 1024
    used <= CORE_MEMORY || error(
        "IRON: tiles of $m x $k, $k x $n and $m x $n need $used bytes of a core's \
        $CORE_MEMORY"
    )

    # Tiles as the host and the memory tiles hold them (plain matrices), and as the
    # cores do (strips of blocks). A memory tile sends the `p x q` matrix in its
    # buffer one strip of `r` rows after another; `to_stream` is handed the buffer
    # in the shape of the FIFO's own tile, hence the `reshape`.
    strips(x, r, p, q) = PermutedDimsArray(reshape(x, r, p ÷ r, q), (1, 3, 2))
    a_in = ObjectFifo[ObjectFifo{Tile{T, Tuple{m, k}}}("a_in$c") for c in 1:cols]
    b_in = ObjectFifo[ObjectFifo{Tile{T, Tuple{k, n}}}("b_in$r") for r in 1:rows]
    a = ObjectFifo[
        ObjectFifo{Tile{T, Tuple{R, k, m ÷ R}}}("a$c"; to_stream = x -> strips(x, R, m, k))
            for c in 1:cols
    ]
    b = ObjectFifo[
        ObjectFifo{Tile{T, Tuple{Q, n, k ÷ Q}}}("b$r"; to_stream = x -> strips(x, Q, k, n))
            for r in 1:rows
    ]
    # A core sends its C tile as a plain `m x n` matrix, undoing the strips.
    c_core = ObjectFifo[
        ObjectFifo{Tile{S, Tuple{R, n, m ÷ R}}}(
            "c$(r)_$c"; depth = 1, to_stream = x -> PermutedDimsArray(x, (1, 3, 2)),
        ) for r in 1:rows, c in 1:cols
    ]
    c_out = ObjectFifo[ObjectFifo{Tile{S, Tuple{m, n, rows}}}("c_out$c"; depth = 1) for c in 1:cols]

    rt = Runtime()
    # The multiply of tiles of 32 columns spills more than a core's default stack
    # holds (`aiecc` measures 1344 bytes).
    stack_size = n < 64 ? 2048 : 1024
    for c in 1:cols, r in 1:rows
        start!(
            rt, Worker(
                matmul_core, [consumer(a[c]), consumer(b[r]), producer(c_core[r, c])],
                Val(KT); manual = true, tile = (c - 1, r + 1), stack_size,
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

    # The host side, as for the staged design above.
    done_a, done_c = [], []
    for band in 1:bands
        sent_a, sent_c = [], []
        for c in 1:cols
            i = ((band - 1) * cols + c - 1) * m .+ (1:m)
            push!(sent_c, drain!(C -> view(C, i, :), rt, consumer(c_out[c]), 3))
            push!(sent_a, fill!(A -> view(A, i, :), rt, producer(a_in[c]), 1; repeat = groups))
        end
        queued = [[] for _ in 1:rows]
        for group in 1:groups, r in 1:rows
            j = ((group - 1) * rows + r - 1) * n .+ (1:n)
            length(queued[r]) >= window && await!(rt, popfirst!(queued[r]))
            t = fill!(rt, producer(b_in[r]), 2; wait = true) do B
                PermutedDimsArray(reshape(view(B, :, j), k, KT, n), (1, 3, 2))
            end
            push!(queued[r], t)
        end
        foreach(q -> foreach(t -> await!(rt, t), q), queued)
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
