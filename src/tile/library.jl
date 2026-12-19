# Tile kernels for the layers of a network, and what they are made of.
#
# Each is an ordinary tile kernel: a user's kernel is written the same way, and
# these are the examples to start from. Their last argument is the tile sizes,
# an `IRON.Constant`, which `@npu` and `@tile` append (see `default_tiles`).

# --- functions of tiles ---------------------------------------------------------------------

"""
    IRON.reduce_rows(op, tile) -> Tile

`op`, which is `+`, `max` or `min`, over each row of a tile of `Float32` whose
rows are a multiple of 16: a tile of one dimension, which a broadcast takes as
a value per row. Over each column it is `sum(tile; dims = 1)`,
`maximum(tile; dims = 1)` and `minimum(tile; dims = 1)`.
"""
@inline function reduce_rows(op::F, t::Tile{Float32, Tuple{M, N}}) where {F, M, N}
    M % TILE_LANES == 0 || throw(KernelError("a reduction over the rows of a tile takes $TILE_LANES rows at a time: the tile has $M"))
    out = Tile{Float32}(undef, M)
    for i in 1:TILE_LANES:M
        v = vload(Vec{TILE_LANES, Float32}, t, i, 1)
        for j in 2:N
            v = op(v, vload(Vec{TILE_LANES, Float32}, t, i, j))
        end
        vstore!(v, out, i)
    end
    return out
end

# transpose!(dest, src) -> dest
#
# Store the transpose of the tile `src`, `M x N`, in `dest`, `N x M`, an element
# at a time.
@inline function LinearAlgebra.transpose!(dest::Tile{T, Tuple{N, M}}, src::Tile{T, Tuple{M, N}}) where {T, M, N}
    for j in 1:N, i in 1:M
        dest[j, i] = src[i, j]
    end
    return dest
end

# `layernorm` of a tile: each column with its mean subtracted and divided by
# `sqrt(variance + eps)`, in a new tile of `Float32`. The tile holds whole
# columns, and its rows are a multiple of 16.
@inline function layernorm(x::Tile{T, Tuple{M, N}}; eps::Real = 1.0f-5) where {T <: AbstractFloat, M, N}
    share = 1.0f0 / M
    wide = Float32.(x)
    wide .= wide .- sum(wide; dims = 1) .* share
    squares = sum_squares(wide)
    wide .= wide .* inverse_sqrt.(squares .* share .+ Float32(eps))
    return wide
end

# The sum of the squares of each column of `t`, as a tile of one row.
@inline function sum_squares(t::Tile{Float32, Tuple{M, N}}) where {M, N}
    out = Tile{Float32}(undef, 1, N)
    for j in 1:N
        v = zero(Vec{TILE_LANES, Float32})
        for i in 1:TILE_LANES:M
            w = vload(Vec{TILE_LANES, Float32}, t, i, j)
            v = v + w * w
        end
        out[1, j] = sum(v)
    end
    return out
end

"""
    IRON.normalized(tile) -> Tile{BFloat16}

[`layernorm`](@ref) of a tile, rounded to `BFloat16`: what a dense kernel takes
as the function of its input for a layer that normalizes it first.
"""
@inline normalized(x::Tile) = BFloat16.(layernorm(x))

"""
    IRON.Biased(g)

What a dense kernel does with a tile of its sums `acc` and the tile `bias` of
its rows: `BFloat16.(g.(acc .+ bias))`. `g` is a function of a number, such as
`identity` or a `relu`.
"""
struct Biased{G} <: Function
    g::G
end
@inline (f::Biased)(acc::Tile, bias::Tile) = BFloat16.(f.g.(acc .+ Float32.(bias)))

"""
    IRON.BiasedResidual(g)

As [`IRON.Biased`](@ref), with a third tile `residual` of the shape of the
sums: `BFloat16.(g.(acc .+ bias) .+ residual)`.
"""
struct BiasedResidual{G} <: Function
    g::G
end
@inline (f::BiasedResidual)(acc::Tile, bias::Tile, residual::Tile) =
    BFloat16.(f.g.(acc .+ Float32.(bias)) .+ Float32.(residual))

# --- dense layers ---------------------------------------------------------------------------

"""
    IRON.pack_dense(W, b; rows = IRON.dense_rows(W)) -> Matrix{BFloat16}

The weights `W`, `M x K`, and the bias `b` of a dense layer as the dense
kernels load them: column `i` holds rows `(i - 1) * rows + 1` to `i * rows` of
`W`, a tile of `rows x K`, and after it those elements of `b`. One load then
brings a core all it needs for a tile of the result. `M` is padded with zeros
to a multiple of `rows`.
"""
function pack_dense(W::AbstractMatrix, b::AbstractVector; rows::Integer = dense_rows(W))
    M, K = size(W)
    length(b) == M || throw(DimensionMismatch("the bias has $(length(b)) elements for $M rows of weights"))
    tiles = cld(M, rows)
    packed = zeros(BFloat16, rows * K + rows, tiles)
    for i in 1:tiles
        range = ((i - 1) * rows + 1):min(i * rows, M)
        w = zeros(BFloat16, rows, K)
        w[1:length(range), :] = view(W, range, :)
        packed[1:(rows * K), i] = vec(w)
        packed[(rows * K) .+ (1:length(range)), i] = view(b, range)
    end
    return packed
end

# The most elements of a packed tile of weights: two of them are on a core's
# stream at a time.
const DENSE_TILE_ELEMENTS = 4224

"""
    IRON.dense_rows(W) -> Int

The rows of a tile of the weights `W` that [`IRON.pack_dense`](@ref) makes by
default: the most of 128, 64, 32 and 16 that keep a tile with its bias within
$DENSE_TILE_ELEMENTS elements.
"""
function dense_rows(W::AbstractMatrix)
    K = size(W, 2)
    for rows in (128, 64, 32, 16)
        rows * (K + 1) <= DENSE_TILE_ELEMENTS && return rows
    end
    throw(KernelError("weights of $K columns do not fit a core 16 rows at a time; multiply in parts"))
end

# The tile of weights and the tile of the bias that the packed tile `p` holds.
@inline function unpack_dense(p::Tile{T}, ::Val{tm}, ::Val{K}) where {T, tm, K}
    flat = reshape(p, tm * K + tm)
    return reshape(subtile(flat, (1,), (tm * K,)), tm, K), subtile(flat, (tm * K + 1,), (tm,))
end

"""
    IRON.dense_columns!(y, wb, x, pre, f, tiles)

A dense layer, `y = f(W * pre(x), b)`, as a tile kernel over the columns of
`x`: a grid point is `tn` columns, for which a core holds the tile of `x` and
is sent the weights a tile at a time. `wb` is [`IRON.pack_dense`](@ref) of the
weights and the bias, `pre` a function of the tile of `x` (`identity`, or
[`IRON.normalized`](@ref)), and `f` a function of the tile of sums and the
tile of the bias, such as an [`IRON.Biased`](@ref). `tiles` is `(tm, tn, K)`.
The layer for many columns; see [`IRON.dense!`](@ref) for few.

    wb = NPUArray(IRON.pack_dense(W, b))
    @npu IRON.dense_columns!(y, wb, x, identity, IRON.Biased(relu))
"""
function dense_columns!(y, wb, x, pre::P, f::F, tiles) where {P, F}
    tm, tn, K = tiles
    j = bid(1)
    xs = pre(load(x, (1, j), (K, tn)))
    for i in 1:size(wb, 2)
        w, bias = unpack_dense(load(wb, (1, i), (tm * K + tm, 1)), Val(tm), Val(K))
        store(y, (i, j), f(muladd(w, xs, zeros(Tile{Float32}, tm, tn)), bias))
    end
    return nothing
end

"""
    IRON.dense!(y, wb, x, pre, f, tiles)

The layer of [`IRON.dense_columns!`](@ref) as a tile kernel over the rows of
the weights: a grid point is a tile of `tm` rows, which a core holds while it
is sent `x`, `tn` columns at a time. The layer for few columns, as a token at
a time is.
"""
function dense!(y, wb, x, pre::P, f::F, tiles) where {P, F}
    tm, tn, K = tiles
    i = bid(1)
    w, bias = unpack_dense(load(wb, (1, i), (tm * K + tm, 1)), Val(tm), Val(K))
    for j in 1:num_tiles(x, 2, (K, tn))
        xs = pre(load(x, (1, j), (K, tn)))
        store(y, (i, j), f(muladd(w, xs, zeros(Tile{Float32}, tm, tn)), bias))
    end
    return nothing
end

"""
    IRON.layernorm!(y, x, tiles)

`y = layernorm(x)` as a tile kernel: a grid point is `tn` columns. `tiles` is
`(M, tn)`, with `M` the rows of `x`.
"""
function layernorm!(y, x, tiles)
    M, tn = tiles
    j = bid(1)
    store(y, (1, j), BFloat16.(layernorm(load(x, (1, j), (M, tn)))))
    return nothing
end

# --- attention ------------------------------------------------------------------------------

"""
    IRON.attention_block(d, kb) -> Int

The elements of one block of `kb` keys of `d` rows with their values, as
[`IRON.attention!`](@ref) loads it: see [`IRON.remember!`](@ref).
"""
attention_block(d::Integer, kb::Integer) = 2 * d * kb + kb

"""
    IRON.attention_cache(d, context; kb = 16, heads = 1) -> Matrix{BFloat16}

An empty cache of keys and values for [`IRON.attention!`](@ref): a column for
every block of `kb` keys, none of which is visible yet.
"""
function attention_cache(d::Integer, context::Integer; kb::Integer = 16, heads::Integer = 1)
    cache = zeros(BFloat16, attention_block(d, kb), cld(context, kb))
    cache[(2 * d * kb + 1):end, :] .= BFloat16(ATTENTION_HIDDEN)
    return cache
end

# What is added to the score of a key that is not to be seen.
const ATTENTION_HIDDEN = -1.0f30

"""
    IRON.remember!(cache, position, key, value; kb = 16, heads = 1)

Store `key` and `value`, vectors of `d` rows, as key `position` of `cache` (see
[`IRON.attention_cache`](@ref)), and make it visible. A block of the cache
holds, for each head `h` with its `d / heads` rows: the keys as columns; then
for each head the values as rows; then for each key what is added to its
scores, 0 once it is stored.
"""
function remember!(cache::AbstractMatrix, position::Integer, key::AbstractVector, value::AbstractVector; kb::Integer = 16, heads::Integer = 1)
    d = length(key)
    dh = d ÷ heads
    block, slot = fldmod1(position, kb)
    for h in 1:heads
        rows = ((h - 1) * dh + 1):(h * dh)
        cache[(h - 1) * dh * kb + (slot - 1) * dh .+ (1:dh), block] = view(key, rows)
        cache[d * kb + (h - 1) * kb * dh + slot .+ kb .* (0:(dh - 1)), block] = view(value, rows)
    end
    cache[2 * d * kb + slot, block] = zero(eltype(cache))
    return cache
end

# One block of keys in the online softmax of one head. `queries` holds a query
# in each row, `keys` a key in each column and `values` a value in each row;
# `hidden` is added to the scores of each key. `largest` and `total` are the
# largest score and the sum of the weights of each query so far, and
# `weighted` the weighted values so far, divided by that sum.
@inline function attend_block!(
        weighted::Tile{Float32, Tuple{TN, DH}}, largest::Tile{Float32}, total::Tile{Float32},
        queries::Tile{BFloat16, Tuple{TN, DH}}, keys::Tile{BFloat16, Tuple{DH, KB}},
        values::Tile{BFloat16, Tuple{KB, DH}}, hidden::Tile{BFloat16, Tuple{1, KB}}, sharpness::Float32,
    ) where {TN, DH, KB}
    scores = muladd(queries, keys, zeros(Tile{Float32}, TN, KB))
    scores .= scores .* sharpness .+ Float32.(hidden)
    # What was summed for a smaller maximum shrinks.
    now = reduce_rows(max, scores)
    shrink = exp.(largest .- max.(largest, now))
    largest .= max.(largest, now)
    scores .= exp.(scores .- largest)
    before = total .* shrink
    total .= before .+ reduce_rows(+, scores)
    share = inv.(total)
    weighted .= weighted .* (before .* share)
    muladd(BFloat16.(scores .* share), values, weighted)
    return nothing
end

"""
    IRON.attention!(y, q, kv, x, bo, last, tiles)

Attention with a cache of keys and values as a tile kernel, `y = x + V *
softmax(K' * q / sqrt(d / heads)) + bo` for each head: a grid point is `tn`
columns of the queries `q`, for which a core is sent the cache `kv` (see
[`IRON.attention_cache`](@ref)) a block of `kb` keys at a time, up to key
`last`. The softmax is computed as the blocks arrive: a core keeps the largest
score and the sum so far for every query and head, so the weights never leave
it and a text can have any number of keys. `tiles` is `(d, tn, kb, heads)`, and
`tn` is 16.
"""
function attention!(y, q, kv, x, bo, last::Int, tiles)
    d, tn, kb, heads = tiles
    dh = d ÷ heads
    j = bid(1)
    # The queries as rows, so that a value per query is a vector.
    qt = reshape(LinearAlgebra.transpose!(Tile{BFloat16}(undef, tn, d), load(q, (1, j), (d, tn))), tn * d)
    residual = load(x, (1, j), (d, tn))
    bias = load(bo, 1, (d,))
    acc = zeros(Tile{Float32}, tn, d)
    top = fill!(Tile{Float32}(undef, tn, heads), ATTENTION_HIDDEN)
    total = zeros(Tile{Float32}, tn, heads)
    sharpness = inv(sqrt(Float32(dh)))
    for k in 1:cld(last, kb)
        block = reshape(load(kv, (1, k), (2 * d * kb + kb, 1)), 2 * d * kb + kb)
        hidden = reshape(subtile(block, (2 * d * kb + 1,), (kb,)), 1, kb)
        for h in 1:heads
            keys = reshape(subtile(block, ((h - 1) * dh * kb + 1,), (dh * kb,)), dh, kb)
            values = reshape(subtile(block, (d * kb + (h - 1) * kb * dh + 1,), (kb * dh,)), kb, dh)
            queries = reshape(subtile(qt, ((h - 1) * dh * tn + 1,), (tn * dh,)), tn, dh)
            largest = subtile(top, (1, h), (tn, 1))
            sum_so_far = subtile(total, (1, h), (tn, 1))
            weighted = subtile(acc, (1, (h - 1) * dh + 1), (tn, dh))
            attend_block!(weighted, largest, sum_so_far, queries, keys, values, hidden, sharpness)
        end
    end
    attended = LinearAlgebra.transpose!(Tile{Float32}(undef, d, tn), acc)
    store(y, (1, j), BFloat16.((attended .+ Float32.(residual)) .+ Float32.(bias)))
    return nothing
end

"""
    IRON.attention_heads!(y, q, kv, x, bo, last, tiles)

[`IRON.attention!`](@ref) with a grid point for every head and `tn` columns
of the queries: the grid is `(heads, columns / tn)`, and the four cores of a
column of the array compute the four heads. The kernel for few queries, as a
token at a time is, where `attention!` would have four cores compute the same.
`heads` is 4.
"""
function attention_heads!(y, q, kv, x, bo, last::Int, tiles)
    d, tn, kb, heads = tiles
    dh = d ÷ heads
    h, j = bid(1), bid(2)
    queries = LinearAlgebra.transpose!(Tile{BFloat16}(undef, tn, dh), load(q, (h, j), (dh, tn)))
    bias = load(bo, h, (dh,))
    residual = load(x, (h, j), (dh, tn))
    weighted = zeros(Tile{Float32}, tn, dh)
    largest = fill!(Tile{Float32}(undef, tn), ATTENTION_HIDDEN)
    total = zeros(Tile{Float32}, tn)
    sharpness = inv(sqrt(Float32(dh)))
    for k in 1:cld(last, kb)
        block = reshape(load(kv, (1, k), (2 * d * kb + kb, 1)), 2 * d * kb + kb)
        hidden = reshape(subtile(block, (2 * d * kb + 1,), (kb,)), 1, kb)
        keys = reshape(subtile(block, ((h - 1) * dh * kb + 1,), (dh * kb,)), dh, kb)
        values = reshape(subtile(block, (d * kb + (h - 1) * kb * dh + 1,), (kb * dh,)), kb, dh)
        attend_block!(weighted, largest, total, queries, keys, values, hidden, sharpness)
    end
    attended = LinearAlgebra.transpose!(Tile{Float32}(undef, dh, tn), weighted)
    store(y, (h, j), BFloat16.((attended .+ Float32.(residual)) .+ Float32.(bias)))
    return nothing
end

# --- convolution ----------------------------------------------------------------------------

# The elements of an image, of its result, the columns of the weights and the
# images of a tile of the convolution `kernel`, as constants of a kernel.
@generated function conv_tile_sizes(kernel::ConvKernel{G, D, KS, C, F, O}) where {G, D, KS, C, F, O}
    g = conv_geometry(D, KS, C, F)
    return :(($(g.input), $(g.output), $(g.blocks * (g.K + g.Q)), $G))
end

"""
    IRON.conv!(y, w, x, kernel)

The convolution `kernel`, a [`ConvKernel`](@ref) passed as an
[`IRON.Constant`](@ref), as a tile kernel: a grid point is the `G` images of
the kernel, which a core convolves with the weights, applies the kernel's
function to and pools. `x` holds an image in each column and `y` a result in
each column, as `reshape` gives them from arrays of `W x H x C x N`; `w` is
the weights as [`pack_conv_weights!`](@ref) writes them.

    kernel = IRON.ConvKernel{1, (28, 28, 1), (5, 5), 6, Nothing, BFloat16}()
    @npu IRON.conv!(reshape(y, :, n), w, reshape(x, :, n), IRON.Constant(kernel))
"""
function conv!(y, w, x, kernel)
    input, output, columns, G = conv_tile_sizes(kernel)
    j = bid(1)
    images = load(x, (1, j), (input, G))
    weights = load(w, (1, 1), (16, columns))
    results = Tile{kernel_output(kernel)}(undef, output, G)
    conv_images!(
        reshape(images, input * G), weights, reshape(results, output * G),
        Tile{kernel_output(kernel)}(undef, 16), Tile{BFloat16}(undef, 16, input), kernel,
    )
    store(y, (1, j), results)
    return nothing
end

default_grid(::typeof(conv!), y, w, x, kernel::Constant) = (cld(size(x, 2), kernel_images(kernel[])),)

# --- the tiles and the grid a library kernel takes by default -----------------------------

const DenseKernel = Union{typeof(dense_columns!), typeof(dense!)}

function default_tiles(::DenseKernel, y, wb, x, pre, f)
    K = size(x, 1)
    tm, extra = divrem(size(wb, 1), K + 1)
    (extra == 0 && tm % TILE_LANES == 0) || throw(
        KernelError(
            "the packed weights have $(size(wb, 1)) rows, which is not `rows * (K + 1)` for the $K rows of the \
            input and tiles of a multiple of $TILE_LANES rows: see `IRON.pack_dense`"
        )
    )
    return (tm, TILE_LANES, K)
end
default_grid(::typeof(dense_columns!), y, wb, x, pre, f, tiles) = (cld(size(x, 2), tiles[][2]),)
default_grid(::typeof(dense!), y, wb, x, pre, f, tiles) = (size(wb, 2),)

# The columns of a tile of `M` rows that a core normalizes at a time.
norm_columns(M::Integer) = clamp(prevpow(2, max(1, 2048 ÷ M)), 1, TILE_LANES)
default_tiles(::typeof(layernorm!), y, x) = (size(x, 1), norm_columns(size(x, 1)))
default_grid(::typeof(layernorm!), y, x, tiles) = (cld(size(x, 2), tiles[][2]),)

default_grid(::typeof(attention!), y, q, kv, x, bo, last, tiles) = (cld(size(q, 2), tiles[][2]),)
default_grid(::typeof(attention_heads!), y, q, kv, x, bo, last, tiles) = (tiles[][4], cld(size(q, 2), tiles[][2]))

# --- the tile sizes a library kernel can take -----------------------------------------------

function candidate_tiles(f::DenseKernel, y, wb, x, pre, g)
    tm, tn, K = default_tiles(f, y, wb, x, pre, g)
    return [(tm, columns, K) for columns in (tn, 2tn, 4tn, tn ÷ 2, tn ÷ 4)]
end

function candidate_tiles(::typeof(layernorm!), y, x)
    M = size(x, 1)
    widest = norm_columns(M)
    return unique!([(M, columns) for columns in (widest, max(1, widest ÷ 2), max(1, widest ÷ 4), 2 * widest)])
end
