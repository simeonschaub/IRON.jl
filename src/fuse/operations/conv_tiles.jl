# The tile kernels of a convolution, and what the choice of one asks of them: the
# forms that a stage can have (`conv_forms`), what each takes (`conv_time`) and its
# call (`conv_call`). A convolution is one product of tiles here: a row for each
# position of the result, with the elements of the image that a kernel meets there.

# --- templates ------------------------------------------------------------------------

"""
    image_patches(image, (width, rows), (KW, KH, Cin), first_row, flipped)

The element of the tile `image` that each element of a kernel meets at each of the
`width x rows` positions from row `first_row` on: a row for each position, and a column
for each element of a kernel. For one of them that is a part of the image. The last
element of a kernel is the first of the image unless the kernels are `flipped` already.
"""
@inline function image_patches(image, (width, rows), (KW, KH, Cin), first_row, flipped)
    patches = zeros(BFloat16, width, rows, KW, KH, Cin)
    for ci in 1:Cin, kh in 1:KH, kw in 1:KW
        from = flipped ? (kw, kh + first_row - 1) : (KW - kw + 1, KH - kh + first_row)
        patches = nt.insert(patches, (1, 1, kw, kh, ci), nt.extract(image, (from..., ci), (width, rows, 1); step = (1, 1, 1)))
    end
    return reshape(patches, width * rows, :)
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

# The elements of the array `a` of `1 x 1 x C` that are for the `Co` channels of a tile at `c`.
@inline channel_tile(a::TileArray{T, 3}, c, ::Val{Co}) where {T, Co} = reshape(nt.load(a, (1, 1, c), (1, 1, Co)), Co)
@inline channel_tile(a::TileArray{T, 4}, c, ::Val{Co}) where {T, Co} = reshape(nt.load(a, (1, 1, c, 1), (1, 1, Co, 1)), Co)
@inline channel_tile(a::Float32, c, ::Val) = a
@inline channel_value(a::Tile, c) = Float32(a[c])
@inline channel_value(a::Float32, c) = a

"""
    channel_results(sums, (width, rows), (window, apart), O, L, arguments)

The function of a stage of the `sums` of a convolution, a row for each of `width x rows`
positions and a column for each channel, as a tile of `O`. With a pooling these are the
function before it, the largest of every `window x window` positions, held as `L`, and the
function after it, of each channel `apart` if it has arguments of its own.
"""
@inline function channel_results(sums::Tile{Float32, Tuple{M, C}}, (width, rows), (window, apart), ::Type{O}, ::Type{L}, arguments) where {M, C, O, L}
    window == 1 && return reshape(channel_columns(sums, O, arguments), width, rows, C, 1)
    values = Tile{L}(undef, M, C)
    for c in 1:C
        pooled_column!(sums, values, c, 0, map(a -> channel_value(a, c), arguments)...)
    end
    PW, PH = width ÷ window, rows ÷ window
    largest = maximum(reshape(values, window, PW, window, PH, C); dims = (1, 3))
    results = apart ? channel_columns(whole_vectors(reshape(largest, PW * PH, C)), O, arguments) :
        channel_columns(whole_vectors(reshape(largest, PW * PH * C, 1)), O, arguments)
    return reshape(first_rows(results, apart ? PW * PH : PW * PH * C), PW, PH, C, 1)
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
@inline first_rows(x::Tile{T, Tuple{R, C}}, M) where {T, R, C} = M == R ? x : nt.extract(x, (1, 1), (M, C))

"""
    fused_conv_rows!(y, w, x, tiles, O, L, arguments...)

The template of a convolution of images that a core holds whole: a grid point is an
image of `x`, or some channels of its result, and the core computes some rows of them at a
time, as the patches of all would not fit its memory. `tiles` is `(image, kernel, read,
positions, blocks, all, pooling, flipped)`: the size of an image with zeros behind its
rows, that of the kernels, the channels that they are loaded with, the positions of a
block, how many blocks there are, whether the kernels are all, so that the grid has the
images alone, and the `(window, apart)` of [`channel_results`](@ref).
"""
function fused_conv_rows!(y, w, x, tiles, ::Type{O}, ::Type{L}, arguments...) where {O, L}
    (padded, columns), (KW, KH, Cin, Co), read, (width, rows), blocks, all, pooling, flipped = tiles
    c, n = all ? (1, nt.bid(1)) : (nt.bid(1), nt.bid(2))
    image = nt.load(x, (1, 1, 1, n), (padded, columns, Cin, 1))
    weights = kernel_columns(w, (1, 1, 1, c), (KW, KH, Cin, Co), read)
    given = map(a -> channel_tile(a, c, Val(Co)), arguments)
    for block in 1:blocks
        patches = image_patches(image, (width, rows), (KW, KH, Cin), (block - 1) * rows + 1, flipped)
        sums = muladd(patches, weights, zeros(Float32, width * rows, Co))
        nt.store(y, (1, block, c, n), channel_results(sums, (width, rows), pooling, O, L, given))
    end
    return nothing
end
nt.memory_tile_padding(::typeof(fused_conv_rows!)) = true

"""
    fused_conv_channels!(y, w, x, tiles, O, L, arguments...)

The template of a convolution of images of more channels than a core holds: it adds up the
products of `parts` parts of them, for all positions at once. `tiles` is `(image, kernel,
read, positions, parts, all, pooling, flipped)`, as for [`fused_conv_rows!`](@ref) with
the channels of a part in `kernel`.
"""
function fused_conv_channels!(y, w, x, tiles, ::Type{O}, ::Type{L}, arguments...) where {O, L}
    (padded, columns), (KW, KH, Cp, Co), read, (width, rows), parts, all, pooling, flipped = tiles
    c, n = all ? (1, nt.bid(1)) : (nt.bid(1), nt.bid(2))
    given = map(a -> channel_tile(a, c, Val(Co)), arguments)
    sums = zeros(Float32, width * rows, Co)
    for part in 1:parts
        image = nt.load(x, (1, 1, part, n), (padded, columns, Cp, 1))
        weights = kernel_columns(w, (1, 1, part, c), (KW, KH, Cp, Co), read)
        sums = muladd(image_patches(image, (width, rows), (KW, KH, Cp), 1, flipped), weights, sums)
    end
    nt.store(y, (1, 1, c, n), channel_results(sums, (width, rows), pooling, O, L, given))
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
most `limit` bytes and which may fit its memory: with the kernels and the image whole, in blocks
of rows of the result, and with parts of the channels, in tiles of all its positions. The
positions of a tile are a multiple of 16. Where that is more than the result has, a
launch leaves the others out.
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
    function add!(wide, rows, blocks, Cp, Co)
        M, results = wide * rows, (wide ÷ window) * (rows ÷ window)
        M % 16 == 0 || return nothing
        # A transfer moves words of two elements: of what is in one piece in memory, the last
        # may have a zero behind it.
        whole = Cp == Cin && Co == C
        (whole || iseven(KW * KH * Cp) || (Cp == Cin && iseven(Cin * Co))) || return nothing
        read = whole && isodd(KW * KH * Cin * C) ? C + 1 : Co
        padded, columns = 32 * cld(wide + KW - 1, 32), rows * blocks + KH - 1
        image, weights, stored = padded * columns * Cp * 2, KW * KH * Cp * read * 2, results * Co * sizeof(info.out)
        max(image, weights, stored) <= limit || return nothing
        # Two objects of what comes in, one of the results, the patches and their sums.
        2 * (image + weights) + stored + M * (KW * KH * Cp * 2 + Co * 4) <= CORE_MEMORY || return nothing
        template, count = Cp == Cin ? (fused_conv_rows!, blocks) : (fused_conv_channels!, Cin ÷ Cp)
        tiles = ((padded, columns), (KW, KH, Cp, Co), read, (wide, rows), count, Co == C, (window, apart), flipped)
        push!(forms, ConvForm(template, tiles, Co == C ? (N,) : (C ÷ Co, N)))
        return nothing
    end
    # The channels of the result are those of a core, or the share of each in a column.
    for wide in unique((width, unit * cld(width, unit))), Co in (C, C ÷ CORE_ROWS)
        (Co == C || C % CORE_ROWS == 0) || continue
        foreach(rows -> add!(wide, rows, cld(height, rows), Cin, Co), window:window:(unit * cld(height, unit)))
        rows = wide * height % 16 == 0 ? height : unit * cld(height, unit)
        foreach(Cp -> Cin % Cp == 0 && add!(wide, rows, 1, Cp, Co), 1:(Cin - 1))
    end
    return forms
end

"""
    conv_time(planning, info, form) -> Float64

An estimate of the seconds that the cores take for the convolution `info` as `form`, for
comparing forms: for each tile the copies of parts of the image, the product and the
function, or what the streams of a core move, if that takes longer.
"""
function conv_time(planning, info::StageInfo, form::ConvForm)
    (padded, columns), (KW, KH, Cp, Co), _, (width, rows), tiles = form.tiles
    M, K = width * rows, KW * KH * Cp
    # A part whose rows are not whole registers of 16 bytes is copied an element at a time.
    copied = K * rows * (width % 8 == 0 ? CONV_COLUMN_CYCLES * cld(width, 32) : CONV_ELEMENT_CYCLES * width)
    functions = form.template === fused_conv_rows! ? tiles : 1
    computed = tiles * (copied / CORE_CLOCK + product_time(M, Co, K)) + functions * M * Co * CONV_RESULT_CYCLES / CORE_CLOCK
    parts = form.template === fused_conv_rows! ? 1 : tiles
    moved = parts * max(padded * columns * Cp, K * Co * (length(form.grid) > 1)) / STREAM_RATE
    return cld(prod(form.grid), CORE_ROWS * tile_columns(planning)) * (max(computed, moved) + CONV_START_TIME)
end
const CONV_COLUMN_CYCLES = 5
const CONV_ELEMENT_CYCLES = 10
const CONV_RESULT_CYCLES = 0.5
const CONV_START_TIME = 1.0e-7

# The call of the kernel of the convolution `info` as `form`, whose arguments are arrays of
# the ranks `ranks`, or numbers for `nothing`: `nothing` where no kernel compiles or the
# launch has no room for it.
function conv_call(planning, info::StageInfo, form::ConvForm, types)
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
    seconds = conv_time(planning, info, form)
    return FusedStage(kernel, form.grid, Any[:dest, :b, :a, eachindex(types.arguments)...], sizes; seconds = (seconds, seconds))
end
