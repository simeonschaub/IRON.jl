# The tile kernels of a convolution, and what the choice of one asks of them: the
# forms that a stage can have (`conv_forms`), what each takes (`conv_time`) and its
# call (`conv_call`). A convolution is one product of tiles here: a row for each
# position of the result, with the elements of the image that a kernel meets there.

# --- the template ---------------------------------------------------------------------

"""
    image_patches(image, (G, width, rows), (KW, KH, Cp), first_row, flipped)

The element of the tile `image` that each element of a kernel meets at each of the
`width x rows` positions from row `first_row` on: a row for each position, and a column
for each element of a kernel. For one of them that is a part of the image. The last
element of a kernel is the first of the image unless the kernels are `flipped` already.
Of `G > 1` images, which are the first dimension of `image`, each has a row for a position.
"""
@inline function image_patches(image, (G, width, rows), (KW, KH, Cp), first_row, flipped)
    patches = zeros(BFloat16, (G == 1 ? () : (G,))..., width, rows, KW, KH, Cp)
    for ci in 1:Cp, kh in 1:KH, kw in 1:KW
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
# and one more where these are not whole words, as a row: one for each column of the sums.
@inline channel_tile(a::TileArray{T, 3}, c, ::Val{Co}) where {T, Co} = reshape(nt.load(a, (1, 1, c), (1, 1, Co + isodd(Co))), 1, :)
@inline channel_tile(a::TileArray{T, 4}, c, ::Val{Co}) where {T, Co} = reshape(nt.load(a, (1, 1, c, 1), (1, 1, Co + isodd(Co), 1)), 1, :)
@inline channel_tile(a::Float32, c, ::Val) = a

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
        results = stage_columns(sums, O, 0, arguments...)
    else
        values = pooled_columns(sums, L, 0, arguments...)
        largest = G == 1 ? maximum(reshape(values, window, PW, window, PH, C); dims = (1, 3)) :
            maximum(reshape(values, G, window, PW, window, PH, C); dims = (2, 4))
        computed = stage_columns(whole_vectors(reshape(largest, apart ? R : R * C, :)), O, 0, arguments...)
        results = first_rows(computed, apart ? R : R * C)
    end
    G == 1 && return reshape(results, PW, PH, C, 1)
    return reshape(images_last(reshape(results, G, PW * PH * C)), PW, PH, C, G)
end

# Part `part` of `Cp` channels of the images of grid point `n` in tiles of `padded x columns`, of
# which `w` rows and `h` columns are loaded: strip `strip` of an image, each `step` columns after
# the one before. `G > 1` images are the first dimension. What is past the end of an image does
# not matter: only positions of a tile that are none of the result, or that a pooling leaves out,
# are computed from it. So a launch need not fill it with zeros, and a convolution whose result a
# tile reaches past is in one launch with the next.
@inline function conv_images(x, (strip, step), part, n, (padded, columns), Cp, G, (w, h))
    strips = nt.eachtile(
        x, (w, h, Cp, G); step = (w, step, Cp, G),
        edge = (:pad, :pad, :pad, G == 1 ? :pad : :overlap), padding_mode = nt.PaddingMode.Undetermined,
    )
    images = nt.load(strips, (1, strip, part, n))
    G == 1 || return reshape(images_first(reshape(images, w * h * Cp, G)), G, w, h, Cp)
    rows = with_rows(reshape(images, w, h * Cp), padded)
    return reshape(with_rows(reshape(rows, padded * h, Cp), padded * columns), padded, columns, Cp)
end

# The first `w` rows and `h` columns of `results`, of each channel and image.
@inline function cut_results(results::Tile{T, Tuple{PW, PH, C, G}}, (w, h)) where {T, PW, PH, C, G}
    rows = first_rows(reshape(results, PW, PH * C * G), w)
    return reshape(first_rows(reshape(rows, w * PH, C * G), w * h), w, h, C, G)
end

"""
    fused_conv_tiles!(y, w, x, tiles, O, L, arguments...)

The template of a convolution. A grid point is `G` images of `x`, or a share of the channels
of their results, which the core stores as `O`. `tiles` has the names

- `image`, the rows and columns of an image in a tile, with zeros behind its own, and
  `loaded`, those that it is loaded with: where they differ the core adds the zeros, and
  else a memory tile or the host does;
- `G`, how many images are a tile. Several are for small ones: they are the first dimension
  of the patches then, so that the rows of a part are whole vectors, however few positions
  there are;
- `kernel`, the size `(KW, KH, Cp, Co)` of the kernels in a tile, and `read`, the channels
  of the result that these are loaded with (see [`kernel_columns`](@ref));
- `positions`, the rows and columns of the result that are computed at a time, before the
  pooling, and `stored`, those of the result as it is stored, which the core cuts if they
  are fewer: of each block, or of all `together` where the rows of one are no whole words;
- `blocks` and `parts`: a core that has all channels of an image computes `blocks` of such
  positions, as the patches of all would not fit its memory, and one that has not adds up
  the products of `parts` parts of the channels;
- `strips`, whether `image` has the columns alone that one block needs, as not even an image
  fits, and the core loads such a strip for each. The last `KH - 1` columns of a strip are the
  first of the next one too;
- `all`, whether the kernels in a tile are all, so that the grid has the images alone;
- `pooling`, the `(window, apart)` of [`channel_results`](@ref), whose `L` this is given too;
- `flipped`, whether the kernels are flipped already.
"""
function fused_conv_tiles!(y, w, x, tiles, ::Type{O}, ::Type{L}, arguments...) where {O, L}
    (; image, loaded, strips, G, kernel, read, positions, stored, together, blocks, parts, all, pooling, flipped) = tiles
    KW, KH, Cp, Co = kernel
    c, n = all ? (1, nt.bid(1)) : (nt.bid(1), nt.bid(2))
    rows = last(positions)
    step = strips ? rows : last(loaded)
    images_of(part, strip) = conv_images(x, (strip, step), part, n, image, Cp, G, loaded)
    weights_of(part) = kernel_columns(w, (1, 1, part, c), kernel, read)
    # The arguments first: with the weights before them, launches of 26 layers took up to 47% longer.
    given = map(a -> channel_tile(a, c, Val(Co)), arguments)
    # What all blocks and parts have in common is loaded once.
    one_image = parts == 1 && !strips ? images_of(1, 1) : nothing
    all_weights = parts == 1 ? weights_of(1) : nothing
    width, height = positions .÷ first(pooling)
    all_results = together ? zeros(O, width, blocks * height, Co, 1) : nothing
    for block in 1:blocks
        sums = zeros(Float32, G * prod(positions), Co)
        for part in 1:parts
            images = one_image === nothing ? images_of(part, strips ? block : 1) : one_image
            weights = all_weights === nothing ? weights_of(part) : all_weights
            patches = image_patches(images, (G, positions...), (KW, KH, Cp), strips ? 1 : (block - 1) * rows + 1, flipped)
            sums = muladd(patches, weights, sums)
        end
        results = channel_results(sums, (G, positions...), pooling, O, L, given)
        if together
            all_results = nt.insert(all_results, (1, block, 1, 1), results)
        else
            nt.store(y, (1, block, c, n), cut_results(results, stored); edge = (:pad, :pad, :pad, G == 1 ? :pad : :overlap))
        end
    end
    together && nt.store(y, (1, 1, c, n), cut_results(all_results, stored); edge = :pad)
    return nothing
end
nt.memory_tile_padding(::typeof(fused_conv_tiles!)) = true

# The same with several vectors in an iteration of the loops, for the forms of `copies_in_short_loops`.
function fused_conv_short_copies!(y, w, x, tiles, ::Type{O}, ::Type{L}, arguments...) where {O, L}
    nt.@compiler_options unroll = true
    @inline fused_conv_tiles!(y, w, x, tiles, O, L, arguments...)
    return nothing
end
nt.memory_tile_padding(::typeof(fused_conv_short_copies!)) = true

# --- forms ------------------------------------------------------------------------------

# How a core computes a convolution: the `tiles` and the `grid` of `fused_conv_tiles!`, the sizes of
# the `images` and `results` that a launch moves, padded to whole tiles, and about how many `bytes`
# of a core's memory it takes.
struct ConvForm
    tiles::NamedTuple
    grid::Dims
    images::Dims{4}
    results::Dims{4}
    bytes::Int
end

# Whether the innermost loop of the copies of `image_patches` as `form` is short. A copy goes over the columns
# of a part, and over the vectors of a column where that has several. A loop of few iterations is hardly
# overlapped by the core, and starts anew for each element of a kernel. Counted are the columns, or the registers
# of 32 elements in a column of several. Some widths are copied in vectors of 16, but the limit of four was measured
# with this count: of 50 layers on NPU2 (Strix) 3 take over 5% longer than with the other template.
function copies_in_short_loops(form::ConvForm)
    (; G, positions) = form.tiles
    rows, columns = G > 1 ? (G, first(positions)) : positions
    registers = cld(rows, 32)
    return (registers > 1 ? registers : columns) <= 4
end

# The template that computes a convolution as `form`.
conv_template(form::ConvForm) = copies_in_short_loops(form) ? fused_conv_short_copies! : fused_conv_tiles!

# Whether a transfer can move tiles of `part` elements of `T` of an array of the size `array`,
# which has whole tiles: it moves words of 4 bytes. The elements that are in one piece in memory
# are whole words, and so are the steps from one piece to the next. Dimensions that the tile has
# whole are in one piece with the next one.
function whole_words(::Type{T}, part::NTuple{N, Int}, array::NTuple{N, Int}) where {T, N}
    words(dims) = prod(dims; init = 1) * sizeof(T) % 4 == 0
    piece = something(findfirst(d -> part[d] < array[d], 1:N), N)
    return words(part[1:piece]) && all(d -> array[d] == 1 || words(array[1:(d - 1)]), (piece + 1):N)
end

# The type that a core holds the values of a pooling in: that of the result where the
# function after it keeps the order of numbers, as rounding first gives the same then.
pooled_eltype(f, ::Type{O}) where {O} = O === BFloat16 && pool_window(f) > 1 && keeps_order(last(pool_sides(f))) ? BFloat16 : Float32

"""
    conv_forms(info, limit; strips = false) -> Vector{ConvForm}

The forms that the convolution `info` can have, whose tiles on a core's streams have at
most `limit` bytes and which may fit its memory: of an image a grid point, whole and in
blocks of rows of the result or with parts of its channels in tiles of all positions, and
of `G` small images. The rows of a product are a multiple of 16. Where the positions of one
image are not, a tile has more of them than the result, and a launch leaves these out.

With `strips` they are those that load the image in strips instead, as [`fused_conv_tiles!`](@ref) says: what
these need of a core's memory depends on the rows of an image and not on its columns.
"""
function conv_forms(info::StageInfo, limit::Int; strips::Bool = false)
    (W, H, Cin, N), (KW, KH, _, C), flipped = info.size
    window = pool_window(info.fused)
    # The positions that the result needs, and those in whole vectors.
    width, height = (W - KW + 1) ÷ window * window, (H - KH + 1) ÷ window * window
    unit = lcm(window, 16)
    # A function of arguments after the pooling is applied to each channel on its own.
    apart = window > 1 && has_arguments(last(pool_sides(info.fused)))
    forms = ConvForm[]
    function add!(; image, G = 1, positions, blocks = 1, Cp = Cin, Co, pads = false, cuts = false)
        M, K = G * prod(positions), KW * KH * Cp
        M % 16 == 0 || return nothing
        # The core adds zeros and cuts results as far as a transfer moves what is left. The columns of an
        # image that the result needs none of are not loaded, and each of several blocks has its rows whole,
        # or all blocks are stored together.
        needed, computed = (W, min(H, last(image))), positions .÷ window
        cut, whole_cut = (width ÷ window, min(height ÷ window, last(computed))), (width, height) .÷ window
        # The arrays, padded to whole tiles.
        images(loaded) = (max(W, loaded[1]), max(H, strips ? blocks * last(positions) + KH - 1 : loaded[2]), Cin, max(N, G))
        results(stored) = (max(width ÷ window, stored[1]), max(height ÷ window, cld(height ÷ window, stored[2]) * stored[2]), C, max(N, G))
        # The step from one strip to the next is that of the rows of a block.
        loads_images(loaded) = whole_words(BFloat16, (loaded..., Cp, G), images(loaded)) &&
            (!strips || iseven(first(images(loaded)) * last(positions)))
        stores(stored) = whole_words(info.out, (stored..., Co, G), results(stored))
        loaded = pads && loads_images(needed) ? needed : image
        together = cuts && blocks > 1 && !stores(cut) && stores(whole_cut)
        stored = together ? whole_cut : cuts && stores(cut) ? cut : computed
        (pads, cuts) == (loaded != image, stored != computed) || return nothing
        # All kernels in one tile are loaded with a word more, and so are the arguments of all channels.
        whole = Cp == Cin && Co == C
        read = whole && isodd(K * C) ? C + 1 : Co
        loads = loads_images(loaded) && (whole || whole_words(BFloat16, (KW, KH, Cp, Co), info.size[2])) &&
            (Co == C || iseven(Co) || isempty(info.arguments))
        image_bytes, weights, result = prod(loaded) * Cp * G * 2, K * read * 2, G * prod(stored) * Co * sizeof(info.out)
        # Two objects of what comes in and one of the results, and the patches and their sums.
        bytes = 2 * (image_bytes + weights) + result + M * (K * 2 + Co * 4)
        # The images with their zeros, or in the other order, and the results that are cut, or in the other order.
        (G > 1 || loaded != image) && (bytes += prod(image) * Cp * G * 2)
        (G > 1 || cuts) && (bytes += (together ? 1 + blocks : 1) * M ÷ window^2 * Co * sizeof(info.out))
        transfers_move = loads && stores(stored)
        streams_take = max(image_bytes, weights, result) <= limit
        core_holds = bytes <= CORE_MEMORY
        transfers_move && streams_take && core_holds || return nothing
        tiles = (;
            image, loaded, strips, G, kernel = (KW, KH, Cp, Co), read, positions, stored, together, blocks, parts = Cin ÷ Cp, all = Co == C,
            pooling = (window, apart), flipped,
        )
        push!(forms, ConvForm(tiles, Co == C ? (cld(N, G),) : (C ÷ Co, cld(N, G)), images(loaded), results(stored), bytes))
        return nothing
    end
    # The channels of the result are those of a core, or the share of each in a column.
    for Co in (C, C ÷ CORE_ROWS)
        (Co == C || C % CORE_ROWS == 0) || continue
        for wide in unique((width, unit * cld(width, unit))), pads in (false, true), cuts in (false, true)
            # A pooling can leave out the last row of an image. A tile has it too where the core pads what is
            # loaded, and where the image has an odd number of rows, which no transfer cuts.
            image(rows) = (32 * cld(max(wide + KW - 1, pads || isodd(W) ? W : 0), 32), rows + KH - 1)
            for rows in window:window:(unit * cld(height, unit))
                blocks = cld(height, rows)
                strips && blocks == 1 && continue
                for Cp in (strips ? 1 : Cin):Cin
                    Cin % Cp == 0 && add!(; image = image(strips ? rows : rows * blocks), positions = (wide, rows), blocks, Cp, Co, pads, cuts)
                end
            end
            strips && continue
            rows = wide * height % 16 == 0 ? height : unit * cld(height, unit)
            foreach(Cp -> Cin % Cp == 0 && add!(; image = image(rows), positions = (wide, rows), Cp, Co, pads, cuts), 1:(Cin - 1))
        end
        strips && continue
        for G in (16, 32), Cp in 1:Cin, blocks in 1:(Cp == Cin ? height ÷ window : 1)
            rows = height ÷ blocks
            N >= G && Cin % Cp == 0 && rows * blocks == height && rows % window == 0 &&
                add!(; image = (W, H), G, positions = (width, rows), blocks, Cp, Co)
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
and cut the same rows for all stages, and where the cores of a column share the channels, whose
design has no memory tiles that pad.
"""
function conv_time(planning, info::StageInfo, form::ConvForm; alone::Bool = true)
    (; image, loaded, strips, G, kernel, positions, stored, together, blocks, parts) = form.tiles
    (KW, KH, Cp, Co), (width, rows) = kernel, positions
    (W, H, Cin, N), _, _ = info.size
    window, bytes = pool_window(info.fused), sizeof(info.out)
    loads = strips ? blocks * parts : parts     # of images, and of the weights for several parts
    w, h, C, _ = pooled_size(conv_size(info.size[1], info.size[2]), window)
    M, K, split = G * width * rows, KW * KH * Cp, length(form.grid) > 1
    # What a core computes in a tile.
    column = width % 8 == 0 ? CONV_COLUMN_CYCLES * cld(width, 32) :
        width % 4 == 0 ? CONV_SHORT_COLUMN_CYCLES * cld(width, 32) : CONV_ELEMENT_CYCLES * width
    copied = K * rows * (G > 1 ? CONV_VECTOR_CYCLES * width * cld(G, 16) : column)
    cycles = blocks * parts * copied + blocks * M * Co * (window > 1 ? CONV_POOLED_CYCLES : CONV_RESULT_CYCLES)
    G > 1 && (cycles += (G * prod(image) * Cp * parts + blocks * M * Co ÷ window^2) * CONV_TRANSPOSED_CYCLES)
    loaded == image || (cycles += loads * Cp * (last(image) + last(loaded)) * CONV_MOVED_CYCLES)
    # The results of all blocks are copied once more. A register at a time is where they are whole
    # vectors, and an element else (see `gather!`).
    stores = together ? 1 : blocks
    if stored != (width, rows) .÷ window
        cycles += (stores + together) * Co * last(stored) * (prod(stored) * Co * bytes % 16 == 0 ? CONV_MOVED_CYCLES : CONV_ELEMENT_CYCLES * first(stored))
    end
    computed = cycles / CORE_CLOCK + blocks * parts * product_time(M, Co, K)
    results = stores * G * prod(stored) * Co * bytes ÷ sizeof(BFloat16)
    # The weights of a core that has them all stay there from one image to the next.
    weights = parts > 1 ? loads * K * Co : split ? K * Co : 0
    moved = max(loads * prod(loaded) * Cp * G, weights, results) / STREAM_RATE
    rounds = cld(prod(form.grid), CORE_ROWS * tile_columns(planning))
    # The arrays that the host copies: a memory tile adds and cuts whole words of rows, and no columns,
    # and nothing where the cores of a column share the channels, with the default options (see `asks_borders`).
    resizes = alone && !split
    pads_images = form.images[2] > H || (form.images[1] > W && !(resizes && iseven(W)))
    pads_results = form.results[2] > h || (form.results[1] > w && !(resizes && w * bytes % 4 == 0))
    copies = (pads_images + pads_results) * PAD_TIME +
        (pads_images * W * H * Cin * sizeof(BFloat16) + pads_results * w * h * C * bytes) * N / CONV_PAD_BYTE_RATE
    # The runs of results that a shim tile writes: columns where the cores of a column share the
    # channels, with all channels of a core in one where the images have one position (4x4x16 to 120
    # with 4x4), or the rows of a block in each channel. Those of several images are slower.
    runs = (split ? (w * h == 1 ? CORE_ROWS : h * C) : stores > 1 ? stores * C : 0) * N / tile_columns(planning)
    read = runs * (G > 1 ? CONV_SLOW_RUN_TIME : CONV_RUN_TIME)
    return max(rounds * max(computed, moved), read) + copies
end
# Fitted to 160 launches of 19 layers on NPU2 (Strix) at 1810 MHz. Cycles of a column of a part
# of whole registers and of others of 8 bytes, of a vector of one in tiles of several images, of an
# element of a part that is copied on its own, of a result with a pooling and without one, of an
# element that is transposed, and of a column that the core pads or cuts. The layers had images
# of 1x1 to 28x28 with 1 to 64 channels, 1 to 120 kernels of 1x1 to 5x5, most of them poolings of
# 2x2, and batches of 512 and 2048: the form that comes first was within 6% of the fastest of each.
const CONV_COLUMN_CYCLES = 5
const CONV_SHORT_COLUMN_CYCLES = 9
const CONV_VECTOR_CYCLES = 2
const CONV_ELEMENT_CYCLES = 10
const CONV_POOLED_CYCLES = 0.5
const CONV_RESULT_CYCLES = 1.4
const CONV_TRANSPOSED_CYCLES = 1.5
const CONV_MOVED_CYCLES = 5
# The bytes that the host copies in a second, which are fewer than those of a matrix
# (`PAD_BYTE_RATE`), as the rows of an image are short, and the seconds of a run of results, of one
# image (`CONV_RUN_TIME`) and of several (`CONV_SLOW_RUN_TIME`). Few launches wait for their runs: 67 forms
# of 18 layers on NPU2 (Strix) at 1810 MHz fit any time of a run of one image up to 12.5 ns equally well.
const CONV_PAD_BYTE_RATE = 8.5e9
const CONV_RUN_TIME = 1.0e-8
const CONV_SLOW_RUN_TIME = 5.0e-8

# The types of the arguments of `fused_conv_tiles!` for the convolution `info` as `form`, where the
# function of the stage has arguments of `types`.
conv_argtypes(info::StageInfo, form::ConvForm, types) = Tuple{
    TileArray{info.out, 4}, TileArray{BFloat16, 4}, TileArray{BFloat16, 4}, typeof(Constant(form.tiles)),
    Type{info.out}, Type{pooled_eltype(info.fused, info.out)}, map(tile_type, types.arguments)...,
}

# The call of the kernel of the convolution `info` as `form`: `nothing` where it does not
# compile or the launch has no room for it.
function conv_call(planning, info::StageInfo, form::ConvForm, types; alone::Bool = true)
    f, w = info.fused, info.size[2]
    kernel = fused_kernel(planning, conv_template(form), conv_argtypes(info, form, types), f)
    (kernel !== nothing && launch_takes(planning, kernel)) || return nothing
    window = pool_window(f)
    size = pooled_size(conv_size(info.size[1], w), window)
    sizes = Dict{Any, Dims}(:dest => size, :b => w, :a => info.size[1])
    for (q, v) in enumerate(types.arguments)
        v <: Arr && (sizes[q] = v <: Arr{<:Any, 3} ? (1, 1, w[4]) : (1, 1, w[4], 1))
    end
    seconds = conv_time(planning, info, form; alone)
    return FusedStage(kernel, form.grid, Any[:dest, :b, :a, eachindex(types.arguments)...], sizes; seconds = (seconds, seconds))
end

# Why the convolution `info` has no such call for any of its `forms`: what is wrong with the one that takes the least memory.
function conv_problem(planning, info::StageInfo, forms::Vector{ConvForm}, types)
    (W, H, Cin, _), (KW, KH, _, C) = info.size
    layer = "images of $W x $H x $Cin and weights of $KW x $KH x $Cin x $C"
    isempty(forms) && return "a core holds as much of an image as some rows of the result need, two times on its way in, with two times \
        the weights for it, these results on their way out and the parts of the image that its kernel multiplies. \
        For $layer no such parts fit the $CORE_MEMORY bytes of a core"
    smallest = argmin(form -> form.bytes, forms)
    tried = length(forms) == 1 ? "" : ", in $(length(forms)) sizes of its tiles"
    kernel = try
        tile_kernel(conv_template(smallest), conv_argtypes(info, smallest, types); splice = ir -> splice_stage!(ir, info.fused), distinct = false)
    catch e
        e isa KernelError || rethrow()
        return "no tile kernel for $layer with its function compiles$tried: $(sprint(showerror, e))"
    end
    problem = planning.shared === nothing ? fit_problem(planning, kernel) : nothing
    return "a core has no room for the tile kernel of $layer with its function$tried$(problem === nothing ? "" : ". The smallest: $(problem.why)")"
end
