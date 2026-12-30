# What the launch of a product takes, by its form: the measured rates and times
# of an NPU2, and the estimates made of them.

# What a stream moves in a second, in elements of `BFloat16`, what a core
# multiplies and adds in a second with `Int8`, and the seconds that a round takes to
# start: as launches of shared and spread stages were measured, whose streams
# carry small tiles.
const STREAM_RATE = 2.0e9
# The seconds that a shim tile takes for a run of rows of a part of `x` whose
# columns are at least so many bytes apart, a page of host memory: 4096x4096 by
# 4096x1024 over columns, with 524288 runs, took 88 ms on NPU2 (Strix).
const FAR_RUN_TIME = 1.7e-7
const FAR_COLUMN_BYTES = 4096
# What a stream moves of `x` in a second for a stage whose groups of columns are on
# all cores ([`fused_spread_columns!`](@ref)), as 7 products of 10 to 64 rows took on
# NPU2 (Strix) over rows, in parts of 64 and of 128 rows alike.
const SPREAD_RATE = 8.0e8
# As layers of 512x512 by 512x1024 were measured in tiles of 8 to 64 columns.
const DECODE_TIME = 4.9e-10
const CHUNK_DECODE_TIME = 9.2e-10
const INT8_RATE = 2.0e11
const ROUND_TIME = 2.5e-6

# For weights that a core multiplies as `BFloat16` (see `dense_time`), fitted to 266 forms
# of 36 products on NPU2 (Strix) in launches in a row. In this order: the bytes in a
# second of the weights of a column of the array, and of its `x`; the seconds for each
# run of bytes that `x` is read in where it is sent in parts; the bytes in a second that all
# columns move from and to host memory; the seconds that each round of each column takes to
# start; and the exponent of the norm that adds up what goes on at once. Of the forms
# measured, the one that comes first was on average 1.2% slower than the fastest, and at
# most 8% (200x784x16).
const DENSE_WEIGHT_RATE = 7.7e9
const DENSE_X_RATE = 1.14e10
const DENSE_RUN_TIME = 1.16e-8
const DENSE_HOST_RATE = 6.2e10
const DENSE_START_TIME = 1.2e-6
const DENSE_NORM = 12

# The cycles of a core in a second, and those that it takes for a product of tiles of
# `BFloat16` (see `product_time`): for each column of the weights with four sums under
# way, of 32 lanes and of 16, and with fewer sums; to load and store these sums, those of 64
# rows and more and those of fewer; and for each product of tiles besides.
const CORE_CLOCK = 1.81e9
const FOUR_SUMS_CYCLES = 4
const FOUR_SHORT_SUMS_CYCLES = 6
const FEW_SUMS_CYCLES = 3
const SUMS_CYCLES = 22
const SHORT_SUMS_CYCLES = 70
const PRODUCT_CYCLES = 800

# For `Int8` (see `int8_time`), as 131 forms of 44 products took on NPU2 (Strix)
# in launches in a row, with the host idle: the bytes a stream of a column of
# the array moves in a second of the weights, as many as it can carry, and of
# `x` in parts; the seconds for each run of bytes that a shim tile reads the
# weights in, a column of a tile of them; the seconds that the host takes for each
# part of a transfer of a column (a buffer descriptor), for each transfer of every
# column, and for a launch; and those that a core takes for each product of tiles besides
# its sums, to load and store them, and for each byte of its factors and sums that
# it puts in blocks or back in columns.
const WEIGHT_BYTE_RATE = 7.2e9
const X_BYTE_RATE = 3.5e9
const INT8_RUN_TIME = 8.0e-9
const PART_TIME = 3.5e-7
const TRANSFER_TIME = 5.0e-7
const LAUNCH_TIME = 1.5e-5
const INT8_PRODUCT_TIME = 2.5e-7
const INT8_BLOCK_BYTE_TIME = 1.0e-10

# The bytes that all columns of the array together move from and to host memory
# in a second for a product of `Int8`: its weights and `x`, as often as they are
# sent, and its results. Each column could move more on its own. 1536x1024 by
# 1024x192 in tiles of 64 rows takes 105 us, as long without the multiplications,
# and 77 without the weights. With any rate from 36 to 49 GB in a second the
# estimate chooses the same forms for 66 sizes, and with more it misses those
# that send less in all.
const HOST_BYTE_RATE = 4.4e10

# The rows of `x` that a memory tile may hold at a time. Longer runs save ever less, and the
# header of a stage is one object of as many rows, which the cores wait for:
# 1024x1024x1024 took 187 us with 256 rows on NPU2 (Strix), 179 with 512 and 182 with 1024,
# and 200 without. Where the memory tiles keep the weights too, `x` is most of what the host
# sends, and it took 173 us with 512 rows and 160 with 1024.
const HELD_ROWS = (1024, 512, 256)

# The bytes in a second of the header of a stage that is as large as what a memory
# tile holds, which the cores wait for. Of 17 products that were timed with 256 and 512
# rows on NPU2 (Strix), 16 were as fast or faster with 512, and the one with tiles
# of 128 columns 7% slower: at this rate the estimate has 512 for the former alone
# where it saves more than `HOLD_GAIN`.
const HEADER_BYTE_RATE = 1.44e10

# How much less a product has to take by the estimate for a memory tile to hold
# tiles of `x`: a design of its own is built for that, which takes most of a
# minute, and the one without it runs `x` of any number of rows.
const HOLD_GAIN = 0.02

# How many times as long the streams and the cores take for a round of a column
# that has more parts of transfers than a shim tile has buffer descriptors, as
# the streams then wait for the ones before. 512x512 by 512x4096 on 4 columns of
# the array, with 16 groups of columns, takes 1406 us on NPU2 (Strix), and 290
# for half the columns.
const STALL = 2.5

# For an array that the host copies to one of whole tiles before a launch, or
# from one after it (see `run_launch`), as products of `Int8` took on NPU2
# (Strix): the seconds of the copy besides its bytes, and the bytes it copies
# in a second.
const PAD_TIME = 2.0e-6
const PAD_BYTE_RATE = 4.0e10

# The rows of weights whose sums a core of `Int8` adds at once: 4 blocks of 8
# (see `mac_blocked!`). With fewer it waits for the sums in between.
const INT8_SUM_ROWS = 32

# For products of `Int8` over bands (see `groups_time`), on NPU2 (Strix). In this order: what a
# core adds in strips in a second, and the seconds besides for each product of tiles, for each
# of its sums, and for each result that is not a sum as it is; the seconds that a column takes
# for each run of bytes that it reads from host memory where weights are sent, and for one of `x`
# where the memory tiles keep them; the bytes in a second from a memory tile to a core, and from and
# to host memory where the memory tiles keep the weights and where they are sent for every group;
# the seconds for each run of rows of `x`, and for each run of bytes of the weights, in host
# memory; the seconds besides `LAUNCH_TIME` for a launch that keeps the weights, and for each
# round after the first; how many tiles of results the last ones take to leave; and the exponent of
# the norm that adds up what goes on at once. The first six are fitted to times of 40 sizes,
# together with `RESULT_PAGE_TIME`, and the others to those of a part of the sizes before.
const GROUPS_CORE_RATE = 1.4e12
const GROUPS_PRODUCT_TIME = 2.5e-7
const GROUPS_SUM_TIME = 9.4e-11
const GROUPS_ROUNDING_TIME = 5.0e-10
const COLUMN_RUN_TIME = 1.2e-8
const KEPT_X_RUN_TIME = 4.0e-9
const GROUPS_STREAM_RATE = 1.3e10
const KEPT_HOST_RATE = 8.0e10
const SENT_HOST_RATE = 9.5e10
const GROUPS_RUN_TIME = 1.1e-9
const GROUPS_COLUMN_TIME = 9.0e-10
const KEPT_LAUNCH_TIME = 3.0e-5
const GROUPS_ROUND_TIME = 5.4e-6
const GROUPS_RESULT_TILES = 4.6
const GROUPS_NORM = 10
# The seconds that each line of a cache takes besides of weights that are stored turned and sent in the
# rows of a tile. Fitted to 42 times of 15 sizes, and the same to 0.1 ns whichever size is left out.
const TURNED_LINE_TIME = 4.0e-10

# The seconds that the columns of the array together wait where the next run of bytes of the
# results is in another page of host memory than the one before it, as for `Int8` on NPU2
# (Strix) with arrays whose pages were known: 84 times of 12 products. Those of the factors
# cost nothing that these times show. The same tiles with the columns of the result further apart in
# memory take longer in small pages alone: 1024x1024x1024 in tiles of 64 rows 214 us, and
# 287 with columns that are 4 times as far apart, but 161 and 166 in large pages.
const RESULT_PAGE_TIME = 4.0e-9

# The seconds that the results of a product of `M x N` take for the changes of pages: each column of a
# tile of `tm` rows is a run of bytes of its own.
page_time(tm::Int, M::Int, N::Int, out::Int) = cld(M, tm) * N * min(1, out * M / array_page(out * M * N)) * RESULT_PAGE_TIME

# The bytes of the pages that an array of `nbytes` is taken to be in: IRON asks for large ones from
# `LARGE_PAGE` bytes on (see `map_large_pages`), which it mostly gets.
array_page(nbytes::Int) = nbytes < LARGE_PAGE ? SMALL_PAGE : LARGE_PAGE

# Sort `forms` of a product by the estimate `seconds(form)`; of those that take as long the first stays first.
sort_forms!(forms::Vector{DenseForm}, seconds) = sort!(forms; by = seconds, alg = MergeSort)

"""
    dense_time(planning, form, M, K, N, TA, TB; rows, out, sums, strips, beside, turned) -> Float64

An estimate of the seconds that the cores take for the product of `M x K` and
`K x N` as `form`, for comparing forms: the longest of what a column of the
array is sent of the weights, of what it is sent of `x`, of what a core computes, and
of what all columns move from and to host memory, and what the host takes to start
the transfers of every round of every column. Over the tiles of columns
([`fused_columns!`](@ref)) a column is sent all weights in every round, and
over bands of the weights ([`fused_bands!`](@ref)) one band and all of `x`.
How fast a core multiplies depends on the tile (`product_time`). The weights
are of `TA` and `x` is of `TB`, which say what an element takes on a stream.
For `Int8` the estimate is [`int8_time`](@ref) over the tiles of columns and [`groups_time`](@ref) over bands
(over a single band of 16 rows `int8_time` too).
`rows` is whether the design is one over rows, by default as if the stage is the
only one of its design. Of the result, `out` is the bytes of an element and
`sums` whether it is the sums as they are, and `strips` is whether the streams
have tiles in strips where the form takes them so, which the estimate for `Int8`
counts. So does it whether the weights are stored `turned`, as those of `A' * B` are.
For `Int8` the results are in the pages that an array of their size is taken to be in (see
`array_page`, `page_time`).
"""
function dense_time(planning, form::DenseForm, M::Int, K::Int, N::Int, TA = BFloat16, TB = BFloat16; rows::Bool = alone_over_rows(planning, form, M, N), out::Int = 4, sums::Bool = true, strips::Bool = true, beside::Bool = false, turned::Bool = false)
    cols = tile_columns(planning)
    shares = launch_shares(dense_grid(form, M, N, cols); most = cols)
    rounds = maximum(share -> share.rounds, shares)
    form.kind === :spread && return spread_time(planning, form, M, K, N, TA, TB)
    bands = form.kind !== :columns
    elements = bands ? form.tm * K : M * K
    form.kind === :groups && (elements *= cld(N, CORE_ROWS * form.tn))
    # Over bands a core has all the tiles of columns that are its own, which
    # the cores of a row share (see `row_kernel`), in groups whole ones.
    columns = !bands ? form.tn : form.kind === :groups ? form.tn * cld(N, CORE_ROWS * form.tn) : cld(N, CORE_ROWS)
    if TA === Int8
        strips = strips && takes_strips(form, K, sums)
        # `groups_time` is not fitted to a single band of 16 rows, whose cores take longer for many narrow tiles
        # than it says: with it 10x784x256 as `A' * B` took 44 us on NPU2 (Strix) instead of 38, and 8x64x2000
        # 35 instead of 32. These have the forms that `int8_time` alone gives them, as if no weights were turned.
        bands && M > 16 && return groups_time(planning, form, M, K, N, out; rows, beside, strips, turned)
        return int8_time(form, M, K, N, length(shares), rounds, out, strips, turned && M > 16)
    end
    # Parts that overlap are sent whole.
    covered = form.step < form.Kp < K ? dense_parts(form, K) * form.Kp / K : 1.0
    weights = rounds * covered * elements * operand_bytes(TA) * sizeof(BFloat16)
    x = rounds * covered * x_streams(form, rows) * K * columns
    bytes = operand_bytes(TB) * sizeof(BFloat16)
    read = x * bytes / DENSE_X_RATE + (form.Kp < K ? x / form.Kp * DENSE_RUN_TIME : 0.0)
    # The runs of rows of `x` that a column reads, where they are far apart.
    far = bands && !rows && form.Kp < K && K * bytes >= FAR_COLUMN_BYTES
    far && (read = max(read, rounds * dense_parts(form, K) * N * FAR_RUN_TIME))
    # In a design over rows all columns have the `x` of the 4 rows.
    host = length(shares) * weights + (rows && bands ? CORE_ROWS : length(shares)) * x * bytes + M * N * out
    products = rounds * (bands ? form.tm : M) * K * columns
    computed = products / core_rate(form) + rounds * elements * decode_time(TA)
    times = (weights / covered / DENSE_WEIGHT_RATE, read, host / DENSE_HOST_RATE, computed)
    moved = maximum(times) * sum(t -> (t / maximum(times))^DENSE_NORM, times)^(1 / DENSE_NORM)
    # What parts that overlap have in common is sent while the core waits, whatever else takes long:
    # 9 parts of 128 columns, 82 apart, take 6 to 9 us more than 14 parts of 56 for 512x784x64.
    moved += weights * (1 - 1 / covered) / DENSE_WEIGHT_RATE
    # More transfers than a shim tile has buffer descriptors, as in `int8_time`.
    form.kind === :groups && !rows && cld(N, CORE_ROWS * form.tn) + 3 > WHOLE_STAGE_PARTS && (moved *= STALL)
    return moved + sum(share -> share.rounds, shares) * DENSE_START_TIME
end

# The seconds that a core takes for a product of tiles of `BFloat16` of `tm` rows, `K` columns
# of weights and `tn` columns of `x`: it has up to four sums of 32 lanes under way, of one
# to four columns, and of 16 lanes for rows that are not a multiple of 32 (see `mac_part!`).
function product_time(tm::Int, tn::Int, K::Int)
    lanes, cycles = tm % 32 == 0 ? (32, FOUR_SUMS_CYCLES) : (16, FOUR_SHORT_SUMS_CYCLES)
    ends = lanes == 32 && tm >= 64 ? SUMS_CYCLES : SHORT_SUMS_CYCLES
    fours, fewer = divrem(cld(tm, lanes) * tn, 4)
    return (fours * (cycles * K + ends) + (fewer > 0) * (FEW_SUMS_CYCLES * K + ends) + PRODUCT_CYCLES) / CORE_CLOCK
end

# What a core multiplies and adds in a second with the tiles of `form`. Of parts of the weights
# that overlap it multiplies the columns that they are apart.
function core_rate(form::DenseForm)
    columns = min(form.step, form.Kp)
    return form.tm * form.tn * columns / product_time(form.tm, form.tn, columns)
end

# The seconds that a core takes to decode an element of weights of type `T`: in
# chunks, whose elements share an exponent, or each on its own.
decode_time(::Type{T}) where {T} = !is_decoded(T) ? 0.0 : is_grouped(T) ? CHUNK_DECODE_TIME : DECODE_TIME

function spread_time(planning, form::DenseForm, M::Int, K::Int, N::Int, TA, TB)
    groups = cld(N, CORE_ROWS * tile_columns(planning) * form.tn)
    weights, x = groups * form.tm * K * operand_bytes(TA), K * cld(N, CORE_ROWS) * operand_bytes(TB)
    computed = groups * form.tm * K * form.tn
    return max(weights / STREAM_RATE, x / SPREAD_RATE, computed / core_rate(form) + groups * form.tm * K * decode_time(TA)) + ROUND_TIME
end

# The streams of a column that carry the columns of `x` of the cores of the
# column as `form`: those of its 4 cores, or in a design over `rows` the
# stream of a row, whose cores the 8 columns share (see `row_kernel`).
x_streams(form::DenseForm, rows::Bool) = form.kind !== :columns && rows ? 1 : CORE_ROWS

# Whether the design of a product as `form` alone is one over rows.
alone_over_rows(planning, form::DenseForm, M::Int, N::Int) = form.kind !== :columns && planning.options.tiles.rows &&
    rows_pay((dense_grid(form, M, N, tile_columns(planning)),), (1,), 1, tile_columns(planning))

# Whether a memory tile puts the operands of `Int8` of a product as `form` in
# strips (see `strip_uses`): not where the sums of several tiles of rows are
# parts of one tile, as in `fused_columns_parts!`, nor where a core stores the
# `sums` as they are in tiles that its DMA does not put back in columns.
takes_strips(form::DenseForm, K::Int, sums::Bool) = (form.kind !== :columns || dense_parts(form, K) == 1) &&
    (!sums || strips_walk((form.tm, form.tn), Int32, OUT_STREAM))

"""
    int8_time(form, M, K, N, cols, rounds, out, strips, turned) -> Float64

The estimate of [`dense_time`](@ref) for `Int8` over the tiles of columns
([`fused_columns!`](@ref), [`fused_columns_parts!`](@ref)), and over bands for weights of
one band of at most 16 rows, in `rounds` of each of `cols`
columns of the array: the longest of what a
column is sent of the weights, of what it is sent of `x`, and of what a core
computes, and what the host takes for the transfers of a column. Of the latter,
a column has a transfer for each stream and one for every 4 parts of the weights, the
parts that a tile of rows of weights that ends with them is one more of.
Every column of a tile of the weights takes
`INT8_RUN_TIME` besides its bytes, as it is a run of bytes of its own in host
memory, so of two forms that move as much the one of taller tiles is chosen. Of
weights that are stored `turned` it is every row of a tile, so wide tiles have fewer.
All columns
together move the factors, as often as they are sent, and the results of `out`
bytes an element at `HOST_BYTE_RATE`. A core takes
`INT8_PRODUCT_TIME` for every product of tiles, one for each part of the weights
and tile of rows, and `INT8_BLOCK_BYTE_TIME` for each byte
of the factors and the sums of it where they are not in `strips` of 8 rows (see
`takes_strips`), and with
tiles of fewer than `INT8_SUM_ROWS` rows it adds as
many fewer in a second. Where the parts of the weights do not divide `K`, the last ends with
them (see `parts_edge`), so a column is sent and a core adds the rows of every
part. The host takes `PAD_TIME` and `PAD_BYTE_RATE` for each array that it
copies to one of whole tiles (see [`padded_bytes`](@ref)).
"""
function int8_time(form::DenseForm, M::Int, K::Int, N::Int, cols::Int, rounds::Int, out::Int, strips::Bool, turned::Bool)
    parts = dense_parts(form, K)
    if form.kind === :columns
        # Every part of every tile of rows, with one more for an edge.
        held = parts == 1 ? 1 : parts * (M % form.tm == 0 ? 1 : 2)
        descriptors, transfers = rounds * (held + 3), rounds * ((held <= 8 ? 1 : cld(held, 4)) + 2)
        turns, tiles, rows, columns = 1, cld(M, form.tm), M, form.tn
    else
        # One band, which is sent for every group of columns, or over whole bands once.
        tiles = cld(cld(N, CORE_ROWS), form.tn)
        turns, rows, columns = form.kind === :groups ? tiles : 1, form.tm, tiles * form.tn
        descriptors, transfers = form.kind === :groups ? tiles + 3 : 2 * tiles + 2, 3
    end
    products = rounds * parts * tiles
    runs = turns * (turned ? parts * M : K * cld(M, form.tm))
    covered = (parts == 1 ? K : parts * form.Kp) / K
    # Whole columns of `x` are one run of bytes, which a stream moves at its rate.
    x_rate = parts == 1 ? WEIGHT_BYTE_RATE : X_BYTE_RATE
    x_sent = CORE_ROWS * K * columns / x_rate
    sent = rounds * covered * max(turns * rows * K / WEIGHT_BYTE_RATE + runs * INT8_RUN_TIME, x_sent)
    slower = INT8_SUM_ROWS / min(form.tm, INT8_SUM_ROWS)
    computed = rounds * rows * columns * K * covered * slower
    blocked = strips ? 0 : form.tm * form.Kp + form.Kp * form.tn + sizeof(Int32) * form.tm * form.tn
    shared = (covered * (cols * turns * M * K + K * N) + out * M * N) / HOST_BYTE_RATE + page_time(form.tm, M, N, out)
    moved = max(sent, shared, computed / INT8_RATE + products * (INT8_PRODUCT_TIME + blocked * INT8_BLOCK_BYTE_TIME))
    padded = padded_bytes(form, M, K, N)
    copied = length(padded) * PAD_TIME + sum(padded; init = 0) / PAD_BYTE_RATE
    return moved + descriptors * PART_TIME + cols * transfers * TRANSFER_TIME + LAUNCH_TIME + copied
end

"""
    groups_time(planning, form, M, K, N, out; rows, kept, beside, strips, turned) -> Float64

The estimate of [`dense_time`](@ref) for `Int8` of tiles over bands of the
weights ([`fused_bands!`](@ref), [`fused_bands_groups!`](@ref)) with results of `out` bytes an
element: close to the longest of what a core is sent of the weights and of `x`, of what all columns
of the array together move, and of what a core computes, all in the constants from
`GROUPS_CORE_RATE` on. The memory tiles keep the weights (`kept`), or the host sends them
for every group of columns. In a design over `rows` a column of the array is sent the `x` of
one row of cores, and else, as with few columns, that of all four.

- The weights are read in the columns of a tile, or in its rows where they are stored `turned` (in all
  of the band's where the memory tiles keep it), and `x` in runs of as many rows as a memory tile
  holds. A column of a tile of results may be in another page than the one before it (`page_time`).
- A core that has no room for two tiles of results (`two_results`) waits until each is sent. Tiles
  of fewer than `INT8_SUM_ROWS` rows take it longer, and those that are not in `strips` too (see
  `takes_strips`).
- A band of the weights that needs more than half of what the memory tile has for them arrives
  before any of it is sent, and one with an array besides (`beside`), as a bias, later. The last
  results are sent on once the memory tile has those of the four cores.
- Where a design that is not over `rows` has more groups than a shim tile has buffer descriptors, a
  round waits for the one before it and takes `STALL` times as long; one over rows queues them
  (see [`rows_ahead!`](@ref)).
"""
function groups_time(
        planning, form::DenseForm, M::Int, K::Int, N::Int, out::Int; rows::Bool = true, beside::Bool = false, turned::Bool = false,
        kept::Bool = int8_kept(planning, form, M, K, N, rows, out, beside; turned), strips::Bool = true,
    )
    most = tile_columns(planning)
    shares = launch_shares(dense_grid(form, M, N, most); most)
    cols, rounds = length(shares), maximum(share -> share.rounds, shares)
    parts, groups = dense_parts(form, K), cld(cld(N, CORE_ROWS), form.tn)
    covered, columns = parts * form.Kp, x_streams(form, rows) * groups * form.tn
    held = form.hold > 0 ? form.hold : form.Kp
    # A band of the weights goes to the cores for every group of columns, or over whole bands once.
    turns = form.kind === :groups ? groups : 1
    band, sent = form.tm * covered, kept ? 1 : turns
    # The runs of bytes in host memory that a band of the weights is read in.
    whole = kept && sends_whole(form, K)
    runs = !turned ? covered : whole ? form.tm : parts * form.tm
    lines = turned && !whole ? cld(form.Kp, LINE_SIZE) : 0
    # A run is read in whole lines of a cache.
    weights = rounds * turns * (kept ? band / GROUPS_STREAM_RATE : runs * max(band ÷ runs, LINE_SIZE) / WEIGHT_BYTE_RATE)
    x = rounds * columns * (covered / WEIGHT_BYTE_RATE + (kept ? covered / held * KEPT_X_RUN_TIME : 0.0))
    # The columns of the array that read `x`: over rows one for each row of cores.
    readers = rows ? CORE_ROWS : cols
    moved = (sent * cols * rounds * band + rounds * readers * columns * covered + out * M * N) / (kept ? KEPT_HOST_RATE : SENT_HOST_RATE) +
        rounds * readers * columns * covered / held * GROUPS_RUN_TIME + sent * cols * rounds * runs * (GROUPS_COLUMN_TIME + lines * TURNED_LINE_TIME) +
        page_time(form.tm, M, N, out)
    sums, slower = form.tm * form.tn, INT8_SUM_ROWS / min(form.tm, INT8_SUM_ROWS)
    blocked = strips ? 0 : form.tm * form.Kp + form.Kp * form.tn + sizeof(Int32) * sums
    product = sums * form.Kp * slower / GROUPS_CORE_RATE + GROUPS_PRODUCT_TIME + sums * GROUPS_SUM_TIME + blocked * INT8_BLOCK_BYTE_TIME
    result = (out < sizeof(Int32) ? sums * GROUPS_ROUNDING_TIME : 0.0) + (two_results(form, out) ? 0.0 : out * sums / WEIGHT_BYTE_RATE)
    computed = rounds * groups * (parts * product + result)
    # The host starts one column after the other, while those that run have host memory to themselves.
    started = kept ? 0.0 : 4 * cols * TRANSFER_TIME
    # The two streams of a column that read take turns for their runs of bytes, and those of a
    # column that is alone have host memory to themselves.
    read = kept ? 0.0 : rounds * (turns * runs + columns * covered / held) * COLUMN_RUN_TIME * min(1, cols / 2)
    times = (weights + started, x + started, read + started, moved, computed + started)
    longest = maximum(times)
    taken = longest * sum(t -> (t / longest)^GROUPS_NORM, times)^(1 / GROUPS_NORM)
    # Parts that are not evenly apart are two transfers for every group.
    form.kind === :groups && K > form.Kp && (K - form.Kp) % form.step != 0 && 2 * groups + 2 > WHOLE_STAGE_PARTS && (taken *= STALL)
    form.kind === :groups && !rows && groups + 3 > WHOLE_STAGE_PARTS && (taken *= STALL)
    waited = kept ? (2 * band > int8_kept_bytes(form, out) ? rounds : 1) * cols * band / KEPT_BAND_RATE : 0.0
    waited += kept && beside ? rounds * KEPT_BESIDE_TIME : 0.0
    launched = LAUNCH_TIME + (kept ? KEPT_LAUNCH_TIME : 0.0) + (rounds - 1) * GROUPS_ROUND_TIME
    padded = padded_bytes(form, M, K, N)
    return taken + waited + launched + held * form.tn / HEADER_BYTE_RATE + GROUPS_RESULT_TILES * out * sums / WEIGHT_BYTE_RATE +
        length(padded) * PAD_TIME + sum(padded; init = 0) / PAD_BYTE_RATE
end

# What a core needs for a product of `Int8` as `form` with `results` tiles of results of `out` bytes an
# element (see `core_room`): two tiles of each factor, the sums of results of fewer bytes and a header.
function product_room(form::DenseForm, out::Int, results::Int)
    streams = 2 * (aligned_bytes(form.tm * form.Kp) + aligned_bytes(form.Kp * form.tn)) + results * aligned_bytes(out * form.tm * form.tn)
    sums = out < sizeof(Int32) ? aligned_bytes(sizeof(Int32) * form.tm * form.tn) : 0
    return CoreRoom(results, streams, sums, 64)
end
two_results(form::DenseForm, out::Int) = fits(product_room(form, out, 2))

"""
    padded_bytes(form, M, K, N) -> Vector{Int}

The bytes of the arrays of whole tiles that the host copies the weights, `x`
and the sums of a product of `Int8` as `form` to or from, for a launch: the
weights and `x` where one part of the weights reaches past `K` (more parts end
with it, see `parts_edge`) or the last of more would start at other than a
whole 32-bit word, the weights and the sums where the tiles of rows reach past
`M` or overlap at other than a whole 32-bit word, and `x` and the sums where
those of columns of the cores of a column reach past their columns, or over
bands do not divide them. Dimensions of as many elements in tiles of as many
are padded together (see `last_origins`).

An array with memory for whole tiles is not copied, but counts all the same: the
tiles are then those that [`IRON.prepare`](@ref) found the memory for.
"""
function padded_bytes(form::DenseForm, M::Int, K::Int, N::Int)
    inner = K < form.Kp || (K - form.Kp) * sizeof(Int8) % sizeof(UInt32) != 0
    rows = M < form.tm || M * sizeof(Int8) % sizeof(UInt32) != 0
    own = cld(N, CORE_ROWS)
    columns = own < form.tn || (form.kind === :bands && own % form.tn != 0)
    # The tiles of rows overlap, as do those of the parts where there is more
    # than one, and of the columns unless whole groups are moved back.
    parts, moved = K > form.Kp, form.kind === :groups && N >= CORE_ROWS * form.tn
    for _ in 1:2
        alike = (parts && M == K && form.tm == form.Kp, !moved && M == N && form.tm == form.tn, parts && !moved && K == N && form.Kp == form.tn)
        rows, inner, columns = rows || (alike[1] && inner) || (alike[2] && columns), inner || (alike[1] && rows) || (alike[3] && columns),
            columns || (alike[2] && rows) || (alike[3] && inner)
    end
    Mp = rows ? cld(M, form.tm) * form.tm : M
    Kp = inner ? cld(K, form.Kp) * form.Kp : K
    Np = columns ? cld(own, form.tn) * form.tn * CORE_ROWS : N
    bytes = Int[]
    (inner || rows) && push!(bytes, Mp * Kp * sizeof(Int8))
    (inner || columns) && push!(bytes, Kp * Np * sizeof(Int8))
    (rows || columns) && push!(bytes, Mp * Np * sizeof(Int32))
    return bytes
end
