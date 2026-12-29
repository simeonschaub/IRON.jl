# The tile kernels of a convolution, and what the choice of one asks of them: the
# forms that a stage can have (`conv_forms`), what each takes (`conv_time`) and its
# call (`conv_call`). A convolution is one product of tiles here: a row for each
# position of the result, with the elements of the image that a kernel meets there.

# --- templates ------------------------------------------------------------------------

"""
    image_patches(image, (G, width, rows), (KW, KH, Cin), first_row, flipped)

The element of the tile `image` that each element of a kernel meets at each of the
`width x rows` positions from row `first_row` on: a row for each position, and a column
for each element of a kernel. For one of them that is a part of the image. The last
element of a kernel is the first of the image unless the kernels are `flipped` already.
Of `G > 1` images, which are the first dimension of `image`, each has a row for a position.
"""
@inline function image_patches(image, (G, width, rows), (KW, KH, Cin), first_row, flipped)
    patches = zeros(BFloat16, (G == 1 ? () : (G,))..., width, rows, KW, KH, Cin)
    for ci in 1:Cin, kh in 1:KH, kw in 1:KW
        column, line = flipped ? kw : KW - kw + 1, (flipped ? kh : KH - kh + 1) + first_row - 1
        if G == 1
            part = nt.extract(image, (column, line, ci), (width, rows, 1); step = (1, 1, 1))
            patches = nt.insert(patches, (1, 1, kw, kh, ci), part)
        else
            for row in 1:rows
                part = nt.extract(image, (1, column, line + row - 1, ci), (G, width, 1, 1); step = (1, 1, 1, 1))
                patches = nt.insert(patches, (1, 1, row, kw, kh, ci), part)
            end
        end
    end
    return reshape(patches, G * width * rows, :)
end

# The transpose of `x`, whose rows and columns are multiples of 16, in parts of 16 x 16, which
# registers transpose.
@inline function transposed(x::Tile{T, Tuple{M, N}}) where {T, M, N}
    y = zeros(T, N, M)
    for q in 1:(N ÷ 16), p in 1:(M ÷ 16)
        y = nt.insert(y, (q, p), permutedims(nt.extract(x, (p, q), (16, 16); step = (16, 16))))
    end
    return y
end

# The `G` images that are the columns of `x` as the rows of a tile, and the other way round.
@inline images_first(x::Tile{T, Tuple{M, G}}) where {T, M, G} = nt.extract(transposed(whole_vectors(x)), (1, 1), (G, M))
@inline function images_last(x::Tile{T, Tuple{G, M}}) where {T, G, M}
    M % 16 == 0 && return transposed(x)
    return first_rows(transposed(nt.insert(zeros(T, G, 16 * cld(M, 16)), (1, 1), x)), M)
end

"""
    kernel_columns(w, at, (KW, KH, Cp, Co), read)

The tile of the weights `w` at `at` as a column for each of `Co` channels of the result.
It is loaded with `read` channels, one more than `Co` where it would not be whole words.
"""
@inline function kernel_columns(w, at, (KW, KH, Cp, Co), read)
    weights = reshape(nt.load(w, at, (KW, KH, Cp, read)), :, read)
    return read == Co ? weights : nt.extract(weights, (1, 1), (KW * KH * Cp, Co))
end

# The elements of the array `a` of `1 x 1 x C` that are for the `Co` channels of a tile at `c`,
# and one more where these are not whole words.
@inline channel_tile(a::TileArray{T, 3}, c, ::Val{Co}) where {T, Co} = reshape(nt.load(a, (1, 1, c), (1, 1, Co + isodd(Co))), :)
@inline channel_tile(a::TileArray{T, 4}, c, ::Val{Co}) where {T, Co} = reshape(nt.load(a, (1, 1, c, 1), (1, 1, Co + isodd(Co), 1)), :)
@inline channel_tile(a::Float32, c, ::Val) = a
@inline channel_value(a::Tile, c) = Float32(a[c])
@inline channel_value(a::Float32, c) = a

"""
    channel_results(sums, (G, width, rows), (window, apart), O, L, arguments)

The function of a stage of the `sums` of a convolution, a row for each of `width x rows`
positions of `G` images and a column for each channel, as a tile of `O`. With a pooling
these are the function before it, the largest of every `window x window` positions, held as
`L`, and the function after it, of each channel `apart` if it has arguments of its own.
"""
@inline function channel_results(sums::Tile{Float32, Tuple{M, C}}, (G, width, rows), (window, apart), ::Type{O}, ::Type{L}, arguments) where {M, C, O, L}
    PW, PH = width ÷ window, rows ÷ window
    R = G * PW * PH
    if window == 1
        results = channel_columns(sums, O, arguments)
    else
        values = Tile{L}(undef, M, C)
        for c in 1:C
            pooled_column!(sums, values, c, 0, map(a -> channel_value(a, c), arguments)...)
        end
        largest = G == 1 ? maximum(reshape(values, window, PW, window, PH, C); dims = (1, 3)) :
            maximum(reshape(values, G, window, PW, window, PH, C); dims = (2, 4))
        computed = channel_columns(whole_vectors(reshape(largest, apart ? R : R * C, :)), O, arguments)
        results = first_rows(computed, apart ? R : R * C)
    end
    G == 1 && return reshape(results, PW, PH, C, 1)
    return reshape(images_last(reshape(results, G, PW * PH * C)), PW, PH, C, G)
end

# The function of a stage after its pooling, or all of it without one, of each column.
@inline function channel_columns(x::Tile{<:Any, Tuple{M, C}}, ::Type{O}, arguments) where {M, C, O}
    results = Tile{O}(undef, M, C)
    for c in 1:C
        stage_column!(x, results, c, 0, map(a -> channel_value(a, c), arguments)...)
    end
    return results
end

# `x` with zeros behind its rows up to whole vectors, and the first `M` rows of `x`.
@inline function whole_vectors(x::Tile{T, Tuple{M, C}}) where {T, M, C}
    M % 16 == 0 && return x
    return nt.insert(zeros(T, 16 * cld(M, 16), C), (1, 1), x)
end
@inline first_rows(x::Tile{T, Tuple{R, C}}, M) where {T, R, C} = M == R ? x : copy(nt.extract(x, (1, 1), (M, C); step = (1, 1)))

# Part `part` of `Cp` channels of the images of a grid point, with zeros behind their rows and columns
# where they are loaded as `loaded` and not as the tile has them. `G > 1` of them are the first
# dimension of the tile.
@inline function conv_images(x, part, n, (padded, columns, G), Cp, loaded)
    images = nt.load(x, (1, 1, part, n), (loaded..., Cp, G); edge = (:pad, :pad, :pad, G == 1 ? :pad : :overlap))
    G == 1 || return reshape(images_first(reshape(images, padded * columns * Cp, G)), G, padded, columns, Cp)
    loaded == (padded, columns) && return images
    tile = zeros(BFloat16, padded, columns, Cp, 1)
    for c in 1:Cp
        tile = nt.insert(tile, (1, 1, c), nt.extract(images, (1, 1, c), (loaded..., 1)))
    end
    return tile
end

# The first rows and columns of `results`, as they are `stored`.
@inline function cut_results(results::Tile{T, Tuple{PW, PH, C, G}}, (w, h)) where {T, PW, PH, C, G}
    return (w, h) == (PW, PH) ? results : copy(nt.extract(results, (1, 1, 1, 1), (w, h, C, 1); step = (1, 1, 1, 1)))
end

"""
    fused_conv_rows!(y, w, x, tiles, O, L, arguments...)

The template of a convolution of images that a core holds whole: a grid point is `G`
images of `x`, or some channels of their results, and the core computes some rows of them
at a time, as the patches of all would not fit its memory. `tiles` is `(image, kernel,
read, positions, blocks, all, pooling, flipped, loaded, stored)`: the size of an image with zeros behind
its rows and `G`, that of the kernels, the channels that they are loaded with, the
positions of a block, how many blocks there are, whether the kernels are all, so that the
grid has the images alone, the `(window, apart)` of [`channel_results`](@ref), whether the
kernels are flipped, and the rows and columns of an image as it is loaded and of a result as
it is stored. Where these are those of the tiles, a memory tile adds and cuts rows, and else
the core.

Several images are for small ones: the images are the first dimension of the patches then,
so that the rows of a part are whole vectors, however few positions there are.
"""
function fused_conv_rows!(y, w, x, tiles, ::Type{O}, ::Type{L}, arguments...) where {O, L}
    (padded, columns, G), (KW, KH, Cin, Co), read, (width, rows), blocks, all, pooling, flipped, loaded, stored = tiles
    c, n = all ? (1, nt.bid(1)) : (nt.bid(1), nt.bid(2))
    image = conv_images(x, 1, n, (padded, columns, G), Cin, loaded)
    weights = kernel_columns(w, (1, 1, 1, c), (KW, KH, Cin, Co), read)
    given = map(a -> channel_tile(a, c, Val(Co)), arguments)
    for block in 1:blocks
        patches = image_patches(image, (G, width, rows), (KW, KH, Cin), (block - 1) * rows + 1, flipped)
        sums = muladd(patches, weights, zeros(Float32, G * width * rows, Co))
        results = cut_results(channel_results(sums, (G, width, rows), pooling, O, L, given), stored)
        nt.store(y, (1, block, c, n), results; edge = (:pad, :pad, :pad, G == 1 ? :pad : :overlap))
    end
    return nothing
end
nt.memory_tile_padding(::typeof(fused_conv_rows!)) = true

"""
    fused_conv_channels!(y, w, x, tiles, O, L, arguments...)

The template of a convolution of images of more channels than a core holds: it adds up the
products of `parts` parts of them, for all positions at once. `tiles` is `(image, kernel,
read, positions, parts, all, pooling, flipped, loaded, stored)`, as for [`fused_conv_rows!`](@ref) with
the channels of a part in `kernel`.
"""
function fused_conv_channels!(y, w, x, tiles, ::Type{O}, ::Type{L}, arguments...) where {O, L}
    (padded, columns, G), (KW, KH, Cp, Co), read, (width, rows), parts, all, pooling, flipped, loaded, stored = tiles
    c, n = all ? (1, nt.bid(1)) : (nt.bid(1), nt.bid(2))
    given = map(a -> channel_tile(a, c, Val(Co)), arguments)
    sums = zeros(Float32, G * width * rows, Co)
    for part in 1:parts
        image = conv_images(x, part, n, (padded, columns, G), Cp, loaded)
        weights = kernel_columns(w, (1, 1, part, c), (KW, KH, Cp, Co), read)
        sums = muladd(image_patches(image, (G, width, rows), (KW, KH, Cp), 1, flipped), weights, sums)
    end
    results = cut_results(channel_results(sums, (G, width, rows), pooling, O, L, given), stored)
    nt.store(y, (1, 1, c, n), results; edge = (:pad, :pad, :pad, G == 1 ? :pad : :overlap))
    return nothing
end
nt.memory_tile_padding(::typeof(fused_conv_channels!)) = true

# --- forms ------------------------------------------------------------------------------

# How a core computes a convolution: the `template`, its `tiles`, and its `grid`.
struct ConvForm
    template::Any
    tiles::Tuple
    grid::Dims
end

# The type that a core holds the values of a pooling in: that of the result where the
# function after it keeps the order of numbers, as rounding first gives the same then.
pooled_eltype(f, ::Type{O}) where {O} = O === BFloat16 && pool_window(f) > 1 && keeps_order(last(pool_sides(f))) ? BFloat16 : Float32

"""
    conv_forms(info, limit) -> Vector{ConvForm}

The forms that the convolution `info` can have, whose tiles on a core's streams have at
most `limit` bytes and which may fit its memory: of an image a grid point, whole and in
blocks of rows of the result or with parts of its channels in tiles of all positions, and
of `G` small images. The rows of a product are a multiple of 16. Where the positions of one
image are not, a tile has more of them than the result, and a launch leaves these out.
"""
function conv_forms(info::StageInfo, limit::Int)
    (W, H, Cin, N), (KW, KH, _, C), flipped = info.size
    window = pool_window(info.fused)
    # The positions that the result needs, and those in whole vectors.
    width, height = (W - KW + 1) ÷ window * window, (H - KH + 1) ÷ window * window
    unit = lcm(window, 16)
    # A function of arguments after the pooling is applied to each channel on its own.
    apart = window > 1 && has_arguments(last(pool_sides(info.fused)))
    forms = ConvForm[]
    function add!((padded, columns, G), wide, rows, blocks, Cp, Co, on_core)
        M, K = G * wide * rows, KW * KH * Cp
        M % 16 == 0 || return nothing
        # What the core itself pads and cuts, as far as a transfer moves that: words of two elements.
        # The rows of each of several blocks are stored as they are.
        loaded, stored = (padded, columns), (wide, rows) .÷ window
        cut = (width ÷ window, blocks == 1 ? height ÷ window : last(stored))
        if on_core
            iseven(W * H * Cp) && (loaded = (W, H))
            iseven(prod(cut) * (blocks == 1 ? Co : 1)) && (stored = cut)
            (loaded, stored) == ((padded, columns), (wide, rows) .÷ window) && return nothing
        end
        # Of what is in one piece in memory, the last word may have a zero behind it.
        whole = Cp == Cin && Co == C
        (Co == C || iseven(Co) || isempty(info.arguments)) || return nothing
        (whole || iseven(K) || (Cp == Cin && iseven(Cin * Co))) || return nothing
        iseven(prod(stored)) || (blocks == 1 && (iseven(Co) || (Co == C && iseven(G)))) || return nothing
        read = whole && isodd(K * C) ? C + 1 : Co
        image, weights, result = prod(loaded) * Cp * G * 2, K * read * 2, G * prod(stored) * Co * sizeof(info.out)
        max(image, weights, result) <= limit || return nothing
        # Two objects of what comes in, one of the results, the patches and their sums, and
        # the images and the results of a core that pads and cuts them, or has several in the other order.
        kept = (G > 1 || loaded != (padded, columns)) * padded * columns * Cp * G * 2 +
            (G > 1 || stored != (wide, rows) .÷ window) * M ÷ window^2 * Co * sizeof(info.out)
        2 * (image + weights) + result + M * (K * 2 + Co * 4) + kept <= CORE_MEMORY || return nothing
        template, count = Cp == Cin ? (fused_conv_rows!, blocks) : (fused_conv_channels!, Cin ÷ Cp)
        tiles = ((padded, columns, G), (KW, KH, Cp, Co), read, (wide, rows), count, Co == C, (window, apart), flipped, loaded, stored)
        push!(forms, ConvForm(template, tiles, Co == C ? (cld(N, G),) : (C ÷ Co, cld(N, G))))
        return nothing
    end
    # The channels of the result are those of a core, or the share of each in a column.
    for Co in (C, C ÷ CORE_ROWS)
        (Co == C || C % CORE_ROWS == 0) || continue
        for wide in unique((width, unit * cld(width, unit))), on_core in (false, true)
            image(rows) = (32 * cld(wide + KW - 1, 32), rows + KH - 1, 1)
            for rows in window:window:(unit * cld(height, unit))
                blocks = cld(height, rows)
                add!(image(rows * blocks), wide, rows, blocks, Cin, Co, on_core)
            end
            rows = wide * height % 16 == 0 ? height : unit * cld(height, unit)
            foreach(Cp -> Cin % Cp == 0 && add!(image(rows), wide, rows, 1, Cp, Co, on_core), 1:(Cin - 1))
        end
        for G in (16, 32), Cp in 1:Cin, blocks in 1:(Cp == Cin ? height ÷ window : 1)
            rows = height ÷ blocks
            N >= G && Cin % Cp == 0 && rows * blocks == height && rows % window == 0 && add!((W, H, G), width, rows, blocks, Cp, Co, false)
        end
    end
    return forms
end

"""
    conv_time(planning, info, form; alone = true) -> Float64

An estimate of the seconds that a launch takes for the convolution `info` as `form`, for
comparing forms. A tile takes the copies of parts of the image, the product and the
function, or what the streams of a core move, if that takes longer. The host reads the
results in runs of what is in one piece, and copies the arrays that it has to pad: all
with more rows in a tile where the stage is not `alone` in its launch, as memory tiles add
and cut the same rows for all stages.
"""
function conv_time(planning, info::StageInfo, form::ConvForm; alone::Bool = true)
    (padded, columns, G), (KW, KH, Cp, Co), _, (width, rows), tiles, _, _, _, loaded, stored = form.tiles
    (W, H, Cin, N), _, _ = info.size
    window, bytes = pool_window(info.fused), sizeof(info.out)
    w, h, C, _ = pooled_size(conv_size(info.size[1], info.size[2]), window)
    M, K, split = G * width * rows, KW * KH * Cp, length(form.grid) > 1
    # What a core computes in a tile.
    column = width % 8 == 0 ? CONV_COLUMN_CYCLES * cld(width, 32) :
        width % 4 == 0 ? CONV_SHORT_COLUMN_CYCLES * cld(width, 32) : CONV_ELEMENT_CYCLES * width
    copied = K * rows * (G > 1 ? CONV_VECTOR_CYCLES * width * cld(G, 16) : column)
    blocks, parts = form.template === fused_conv_rows! ? (tiles, 1) : (1, tiles)
    cycles = tiles * copied + blocks * M * Co * (window > 1 ? CONV_POOLED_CYCLES : CONV_RESULT_CYCLES)
    G > 1 && (cycles += (G * padded * columns * Cp * parts + blocks * M * Co ÷ window^2) * CONV_TRANSPOSED_CYCLES)
    loaded == (padded, columns) || (cycles += parts * Cp * (columns + H) * CONV_MOVED_CYCLES)
    if stored != (width, rows) .÷ window
        # Rows of which many make up whole registers are copied an element at a time (see `gather!`).
        cycles += blocks * Co * last(stored) * (NPUTile.gathers(info.out, first(stored), 32) ? CONV_MOVED_CYCLES : CONV_ELEMENT_CYCLES * first(stored))
    end
    computed = cycles / CORE_CLOCK + tiles * product_time(M, Co, K)
    moved = parts * max(prod(loaded) * Cp * G, K * Co * (parts > 1 || split)) / STREAM_RATE
    rounds = cld(prod(form.grid), CORE_ROWS * tile_columns(planning))
    # The arrays that the host copies: a memory tile adds and cuts whole words of rows, and no columns.
    pads_images = last(loaded) > H || (first(loaded) > W && !(alone && iseven(W)))
    pads_results = blocks * last(stored) > h || (first(stored) > w && !(alone && w * bytes % 4 == 0))
    copies = (pads_images + pads_results) * PAD_TIME +
        (pads_images * W * H * Cin * sizeof(BFloat16) + pads_results * w * h * C * bytes) * N / CONV_PAD_BYTE_RATE
    # The runs of results that a shim tile writes: columns where the cores of a column share the
    # channels, with all channels of a core in one where the images have one position, or the rows
    # of a block in each channel.
    runs = (split ? (w * h == 1 ? CORE_ROWS : h * C) : blocks > 1 ? blocks * C : 0) * N / tile_columns(planning)
    slow = G > 1 || (split && !pads_results && first(stored) > w)
    read = runs * (slow ? CONV_SLOW_RUN_TIME : CONV_RUN_TIME)
    return max(rounds * max(computed, moved), read) + copies
end
# Fitted to 160 launches of 19 layers on NPU2 (Strix) at 1810 MHz. Cycles of a column of a part
# of whole registers and of others of 8 bytes, of a vector of one in tiles of several images, of an
# element of a part that is copied on its own, of a result with a pooling and without one, of an
# element that is transposed, and of a column that the core pads or cuts.
const CONV_COLUMN_CYCLES = 5
const CONV_SHORT_COLUMN_CYCLES = 9
const CONV_VECTOR_CYCLES = 2
const CONV_ELEMENT_CYCLES = 10
const CONV_POOLED_CYCLES = 0.5
const CONV_RESULT_CYCLES = 1.4
const CONV_TRANSPOSED_CYCLES = 1.5
const CONV_MOVED_CYCLES = 5
# The bytes that the host copies in a second, and the seconds of a run of results, also where
# it is of several images or cut by a memory tile that joins channels.
const CONV_PAD_BYTE_RATE = 8.5e9
const CONV_RUN_TIME = 2.0e-8
const CONV_SLOW_RUN_TIME = 5.0e-8

# The call of the kernel of the convolution `info` as `form`, whose arguments are arrays of
# the ranks `ranks`, or numbers for `nothing`: `nothing` where no kernel compiles or the
# launch has no room for it.
function conv_call(planning, info::StageInfo, form::ConvForm, types; alone::Bool = true)
    f, O = info.fused, info.out
    arguments = Any[tile_type(v) for v in types.arguments]
    argtypes = Tuple{
        TileArray{O, 4}, TileArray{BFloat16, 4}, TileArray{BFloat16, 4}, typeof(Constant(form.tiles)),
        Type{O}, Type{pooled_eltype(f, O)}, arguments...,
    }
    kernel = fused_kernel(planning, form.template, argtypes, f)
    (kernel !== nothing && launch_takes(planning, kernel)) || return nothing
    (_, _, _, N), w, _ = info.size
    window = pool_window(f)
    size = pooled_size(conv_size(info.size[1], w), window)
    sizes = Dict{Any, Dims}(:dest => size, :b => w, :a => info.size[1])
    for (q, v) in enumerate(types.arguments)
        v <: Arr && (sizes[q] = v <: Arr{<:Any, 3} ? (1, 1, w[4]) : (1, 1, w[4], 1))
    end
    seconds = conv_time(planning, info, form; alone)
    return FusedStage(kernel, form.grid, Any[:dest, :b, :a, eachindex(types.arguments)...], sizes; seconds = (seconds, seconds))
end
