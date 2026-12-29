# The forms of a matrix product: the sizes of the tiles that the kernels of a
# stage can have, and the grids.

"""
    DenseForm

How a stage that is a product is a tile kernel: with tiles of `tm` rows and
`tn` columns, and with the `K` columns of the weights in parts of `Kp`,
`step` columns apart (see [`fused_columns_parts!`](@ref)). `kind` is what the
grid is:

- `:columns`: the grid is the tiles of columns ([`fused_columns!`](@ref),
  [`fused_columns_parts!`](@ref));
- `:bands`: the grid is the bands of `tm` rows of the weights, for each of
  which the four cores of a column of the array have a tile of columns each
  ([`fused_bands!`](@ref), [`fused_bands_parts!`](@ref));
- `:groups`: as `:bands` with several tiles of columns for each core and the
  weights in parts ([`fused_bands_groups!`](@ref)).

`hold` is the rows of `x` that a memory tile holds of the tiles of a row of
cores, a multiple of `Kp` that divides `K` (see [`nt.load`](@ref)), or 0. Only
`:groups` have it.
"""
struct DenseForm
    tm::Int
    tn::Int
    Kp::Int
    kind::Symbol
    step::Int
    hold::Int
end
DenseForm(tm::Int, tn::Int, Kp::Int, kind::Symbol = :columns, step::Int = Kp) = DenseForm(tm, tn, Kp, kind, step, 0)

# The parts that weights of `K` columns are loaded in as `form`.
dense_parts(form::DenseForm, K::Int) = form.Kp >= K ? 1 : cld(K - form.Kp, form.step) + 1

function dense_template(form::DenseForm, K::Int)
    form.kind === :groups && return fused_bands_groups!
    form.kind === :spread && return fused_spread_columns!
    form.kind === :bands && return dense_parts(form, K) == 1 ? fused_bands! : fused_bands_parts!
    return dense_parts(form, K) == 1 ? fused_columns! : fused_columns_parts!
end
dense_grid(form::DenseForm, M::Int, N::Int, cols::Int) = form.kind === :spread ? (CORE_ROWS, cols) : form.kind !== :columns ? (CORE_ROWS, cld(M, form.tm)) : (cld(N, form.tn),)

# The most elements of a tile of weights: two of them are on a core's stream
# at a time.
const WEIGHT_TILE_ELEMENTS = 8256

# The most elements of a tile of the weights and of `x` in products of `Int8`, for
# parts that divide `K`: a core adds the sums of every part to those before, so larger
# parts are faster. Parts that need columns of padding were measured to lose by it.
const INT8_TILE_ELEMENTS = 10240

# The columns of a part of weights of `K` columns in tiles of `tm` rows: all
# of them if a core holds such a tile, or the largest even divisor of `K` that it
# holds; `nothing` if that is less than a vector of columns. A column of a part of `x`
# has an even number of elements, which are whole 32-bit words.
function part_columns(tm::Int, K::Int)
    most = WEIGHT_TILE_ELEMENTS ÷ tm
    K <= most && return K
    Kp = maximum(d for d in 2:2:most if K % d == 0; init = 0)
    return Kp >= 16 ? Kp : nothing
end

"""
    dense_forms(planning, M, K, N, f, limit, common = nothing; alone = true) -> Vector{DenseForm}

The forms the product of `M x K` and `K x N` with the function `f` can take as
a tile kernel, the one to prefer first: the first whose kernel compiles and
fits a core is taken (see [`fused_stages`](@ref)). A tile of `x` has at most
`limit` bytes. Tiles in groups of columns are only for a stage that is `alone`
in its launch: next to larger tiles of other stages each would be sent with
padding, of which a launch then has several times as many parts.

With `common`, a tuple `(Kp, tn, tm, low, bands)`, the forms are those whose
tiles of `x` are `Kp x tn` and whose tiles of weights are `tm x Kp`, or of
fewer columns for an `x` of fewer rows: the tiles of the stages of a launch
that all have such a form are as large as the objects of the streams of its
design, which a host sends without padding (see [`fused_launch`](@ref)). If
`bands`, they are only those over bands of the weights.
Weights of more columns are in parts that overlap where `Kp` does not divide
them. Weights of at most `low` rows are in tiles of `low` rows, which is what
a result of them of another element type may need to be as many bytes as the
other results. A function of columns of more rows keeps the height its
columns need.
"""
function dense_forms(planning, M::Int, K::Int, N::Int, f, limit::Int, common = nothing; alone::Bool = true)
    override = planning.options.form
    override === nothing || return DenseForm[override]
    shared = planning.shared
    shared === nothing || return shared_forms(planning, shared, M, K, N)
    draft = planning.draft !== nothing
    forms = DenseForm[]
    # A function of whole columns has them in one tile.
    heights = has_reductions(f) ? (cld(column_rows(f), 16) * 16,) : filter(tm -> tm == 16 || tm < M + 16, (64, 32, 16))
    if common !== nothing
        Kp, tn, tm, low, bands = common
        wanted = M <= low ? low : tm
        # A function of whole columns needs them in one tile.
        (has_reductions(f) && wanted < first(heights)) || (heights = (wanted,))
        step = K <= Kp ? K : part_step(K, Kp)
        (step !== nothing && iseven(min(K, Kp)) && min(K, Kp) * tn * sizeof(BFloat16) <= limit) || return forms
        # Over bands a core has the tiles of its columns, one or several: the
        # latter in whole parts of the weights.
        over = cld(N, CORE_ROWS) == tn ? :bands : (N > CORE_ROWS * tn && min(K, Kp) * tn <= GROUP_COLUMN_ELEMENTS) ? :groups : nothing
        spread = !draft && has_reductions(f) && M <= tm && cld(N, tn) >= CORE_ROWS * tile_columns(planning)
        kinds = spread ? (:columns, :spread) : (draft || has_reductions(f) || over === nothing) ? (:columns,) : (:columns, over)
        for kind in kinds, tm in heights
            bands && kind === :columns && continue
            tm * min(K, Kp) <= WEIGHT_TILE_ELEMENTS && push!(forms, DenseForm(tm, tn, min(K, Kp), kind, step))
        end
        return sort!(forms; by = form -> dense_time(planning, form, M, K, N), alg = MergeSort)
    end
    # Weights of a number of columns that has no such divisor for a height
    # are padded in tiles of that height.
    padded(tm) = (WEIGHT_TILE_ELEMENTS ÷ tm) ÷ 16 * 16
    parts = Tuple{Int, Int}[(tm, something(part_columns(tm, K), padded(tm))) for tm in heights]
    for (tm, Kp) in parts
        # A grid point is a tile of columns: as many columns as leave one for
        # each core, and fewer where a core has no room for them.
        # In a draft tiles of more than a band of rows, whose parts of the weights
        # are of fewer columns, have more columns, so that their tiles of `x` are
        # as large as those of a band: smaller ones are sent with filler.
        tn = draft ? min(DRAFT_COLUMNS * cld(tm, BAND_ROWS), prevpow(2, N)) : most_columns(planning, N)
        # Columns of `x` of an even number of elements, as those of parts have to be.
        iseven(Kp) || continue
        while tn >= 1
            Kp * tn * sizeof(BFloat16) <= limit && push!(forms, DenseForm(tm, tn, Kp))
            tn ÷= 2
        end
    end
    has_reductions(f) || append!(forms, band_forms(planning, M, K, N, limit), alone ? group_forms(planning, M, K, N, limit) : DenseForm[])
    # The one that is done first, and of those the first listed.
    return sort!(forms; by = form -> dense_time(planning, form, M, K, N), alg = MergeSort)
end

# The forms of the kernels of `shared` that the product of `M x K` and `K x N`
# can take, the one to prefer first. Tiles of operands of other types
# than `BFloat16` may have more columns than those.
function shared_forms(planning, shared::SharedTiles, M::Int, K::Int, N::Int, TA = BFloat16, TB = BFloat16)
    forms = DenseForm[]
    decoded = !(TA === TB === BFloat16)
    for kernel in shared.kernels
        template = written_kernel(kernel.f)
        if template === fused_columns!
            tm, tn, Kp, Mp = kernel_tiles(kernel)
            ((Kp == K || (decoded && Kp > K)) && Mp in (0, cld(M, tm) * tm)) && push!(forms, DenseForm(tm, tn, Kp))
        elseif template === fused_bands!
            tm, tn, Kp, Mp = kernel_tiles(kernel)
            (Kp == K || (decoded && Kp > K)) && push!(forms, DenseForm(tm, tn, Kp, :bands))
        elseif template === fused_columns_parts!
            tm, tn, Kp, Mp, step = kernel_tiles(kernel)
            (Kp < K && ((K - Kp) % step == 0 || (decoded && step == Kp)) && Mp == cld(M, tm) * tm) && push!(forms, DenseForm(tm, tn, Kp, :columns, step))
        end
    end
    return sort!(unique!(forms); by = form -> dense_time(planning, form, M, K, N, TA, TB), alg = MergeSort)
end

# The array that stores an operand of `dims` whose elements are `T`.
function operand_size(::Type{T}, dims::Dims{2}) where {T}
    is_grouped(T) || return dims
    rows, columns = stored_size(T, dims)
    return (rows ÷ BAND_ROWS * chunk_rows(T, BAND_ROWS), columns ÷ chunk_columns(T, BAND_ROWS))
end

# What an element of an operand of `T` is on a stream, as a share of a `BFloat16`.
operand_bytes(::Type{T}) where {T} =
    is_grouped(T) ? chunk_rows(T, BAND_ROWS) / (2 * BAND_ROWS * chunk_columns(T, BAND_ROWS)) : sizeof(T) / 2

"""
    typed_forms(planning, TA, TB, M, K, N, f, limit, common = nothing; out = 4, beside = false, turned = false) -> Vector{DenseForm}

The forms of [`dense_forms`](@ref) for weights of `TA` and an `x` of `TB` that
are not both `BFloat16`: in low precision, of which a tile is whole runs of
$UNIT_LANES codes, or whole chunks (see [`nt.QuantizedTileArray`](@ref)), or
`Int8`, of which a tile is whole blocks of 8x8. The parts of the weights do not
overlap. An element of the result takes `out` bytes, and the weights may be stored
`turned`, as those of `A' * B` are.
"""
function typed_forms(planning, ::Type{TA}, ::Type{TB}, M::Int, K::Int, N::Int, f, limit::Int, common = nothing; out::Int = 4, beside::Bool = false, turned::Bool = false) where {TA, TB}
    override = planning.options.form
    override === nothing || return DenseForm[override]
    forms = DenseForm[]
    # The last band of `x` starts anywhere in the columns of the weights, which
    # have to be stored without padding then.
    ends = is_grouped(TB) && end_aligned(TB, K)
    (ends && is_grouped(TA) && last(stored_size(TA, (M, K))) != K) && return forms
    shared = planning.shared
    shared === nothing || return shared_forms(planning, shared, M, K, N, TA, TB)
    draft = planning.draft !== nothing
    # The most elements of a tile of `x` and of one of the sums over bands.
    most_x, most_sums = TB === Int8 ? (INT8_TILE_ELEMENTS, 8 * BAND_COLUMN_ELEMENTS) :
        (max(BAND_COLUMN_ELEMENTS, BAND_ROWS * column_unit(TB)), 4 * BAND_COLUMN_ELEMENTS)
    function add!(tm, tn, Kp, kind)
        whole_groups(kind, tn, Kp, TB) || return nothing
        whole_runs(TB, Kp * tn) && Kp * tn * sizeof(TB === Int8 ? Int8 : BFloat16) <= limit && push!(forms, DenseForm(tm, tn, Kp, kind))
        return nothing
    end
    if common !== nothing
        # The tiles of the stages of a launch are the objects of its streams.
        Kp, tn, tm, low, bands = common
        heights = typed_heights(TA, M, f)
        wanted = is_grouped(TA) || has_reductions(f) ? first(heights) : M <= low ? low : tm
        unit = max(parts_unit(TA, TB), 16)
        whole = min(cld(K, unit) * unit, Kp)
        (wanted <= tm && wanted % (is_decoded(TA) ? UNIT_LANES : 16) == 0 && Kp % parts_unit(TA, TB) == 0 && tn % column_unit(TB) == 0) || return forms
        (is_grouped(TB) && !(whole in typed_parts(TA, TB, K, wanted))) && return forms
        bands || add!(wanted, tn, whole, :columns)
        # Over bands, any number of parts of `Int8` end with the weights (see `parts_edge`).
        most = TB === Int8 ? most_x : is_decoded(TA) && whole < K ? LOADS_OF_GROUP * GROUP_COLUMN_ELEMENTS : GROUP_COLUMN_ELEMENTS
        if (TA === TB === Int8 || !is_grouped(TB)) && !has_reductions(f) && !draft && whole * tn <= most && wanted * tn <= most_sums
            step = TB === Int8 && whole < K ? block_step(K, whole) : whole
            step < whole ? push!(forms, DenseForm(wanted, tn, whole, :groups, step)) : add!(wanted, tn, whole, whole >= K ? :bands : :groups)
        end
        if !is_grouped(TB) && has_reductions(f) && !draft && M <= wanted && cld(N, tn) >= CORE_ROWS * tile_columns(planning)
            add!(wanted, tn, whole, :spread)
        end
        return sort!(forms; by = form -> dense_time(planning, form, M, K, N, TA, TB; out, sums = f === nothing, turned), alg = MergeSort)
    end
    for tm in typed_heights(TA, M, f)
        parts = typed_parts(TA, TB, K, tm)
        # Of forms that take as long, the one with the fewest parts.
        for Kp in reverse(parts)
            widths = typed_widths(planning, TB, N)
            Kp == maximum(parts) && foreach(tn -> add!(tm, tn, Kp, :columns), widths)
            (has_reductions(f) || draft) && continue
            quarter = cld(cld(N, CORE_ROWS), column_unit(TB)) * column_unit(TB)
            # Weights in low precision are decoded for every group: wide ones, whose
            # columns of `x` are several tiles (see `loaded_columns`), are fewer.
            several = is_decoded(TA) && !is_grouped(TB) && TB !== Int8
            for width in unique!([quarter; TB === Int8 || several ? [64, 32] : Int[]; several ? [16, group_width(N)] : Int[]; widths])
                most = several && iseven(width) && Kp < K && N > CORE_ROWS * width ? LOADS_OF_GROUP * GROUP_COLUMN_ELEMENTS : most_x
                (Kp * width <= most && tm * width <= most_sums) || continue
                add!(tm, width, Kp, Kp >= K ? :bands : :groups)
            end
        end
    end
    seconds(form) = dense_time(planning, form, M, K, N, TA, TB; out, sums = f === nothing, beside, turned)
    # Ordered as if every launch sent its weights.
    sending = with_tiles(planning; keep = false)
    seconds_sent(form) = dense_time(sending, form, M, K, N, TA, TB; out, sums = f === nothing, beside, turned)
    sort!(forms; by = seconds_sent, alg = MergeSort)
    (isempty(forms) || !(TA === TB === Int8)) && return forms
    # A form with a memory tile that holds tiles of `x` goes right before the one
    # without: the estimate says what that saves, not how forms with other tiles
    # compare that send in as many runs of bytes.
    sent = DenseForm[choice for form in forms for choice in (held_forms(form, seconds_sent, K, out)..., form)]
    # The forms whose memory tiles keep the weights, held tiles of `x` or not, come first
    # where the best of them pays.
    kept = filter!(
        form -> int8_kept(planning, form, M, K, N, alone_over_rows(planning, form, M, N), out, beside),
        DenseForm[choice for form in forms for choice in (held_choices(form, KEPT_HELD_ROWS, K, out)..., form)],
    )
    isempty(kept) && return sent
    sort!(kept; by = seconds, alg = MergeSort)
    # Where the form that comes first if every launch sends its weights is one of them, keeping
    # them is a gain on that. Else the best of each are compared by the same estimate.
    best = first(sent)
    over_rows_time(form, keeps) = groups_time(planning, form, M, K, N, out; kept = keeps, beside, turned)
    pays = best in kept || !alone_over_rows(planning, best, M, N) || best.kind !== :groups ||
        over_rows_time(first(kept), true) * (1 + HOLD_GAIN) < over_rows_time(best, false)
    return pays ? DenseForm[kept; filter(!in(kept), sent)] : sent
end

# `form` with a memory tile that holds tiles of an `x` of `K` rows, for each number
# of `HELD_ROWS` that is whole tiles, divides `K`, leaves the memory tile room for
# results of `out` bytes an element and pays by the estimate `seconds`, in the
# order of those.
held_forms(form::DenseForm, seconds, K::Int, out::Int) =
    filter(choice -> seconds(choice) * (1 + HOLD_GAIN) < seconds(form), held_choices(form, HELD_ROWS, K, out))
function held_choices(form::DenseForm, rows, K::Int, out::Int)
    (form.kind === :groups && form.step == form.Kp) || return DenseForm[]
    return DenseForm[
        DenseForm(form.tm, form.tn, form.Kp, form.kind, form.step, hold) for hold in rows
            if hold > form.Kp && hold % form.Kp == 0 && K % hold == 0 &&
            memory_tile_bytes(hold * form.tn, form.tm * form.Kp, form.tm * form.tn * out) <= MEMORY_TILE_BYTES
    ]
end

# The bytes that the memory tile of a column has to keep weights for a product of `Int8` as `form`
# with results of `out` bytes an element, and whether it does in the design over rows of the product
# alone (see `launch_kept`).
int8_kept_bytes(form::DenseForm, out::Int) = kept_bytes(max(form.hold, form.Kp) * form.tn, form.tm * form.Kp, form.tm * form.tn * out)
function int8_kept(planning, form::DenseForm, M::Int, K::Int, N::Int, over::Bool, out::Int, beside::Bool = false)
    (over && form.kind === :groups && planning.options.tiles.keep !== false && planning.shared === nothing) || return false
    kept_walks(8 * form.Kp) || return false
    cols = tile_columns(planning)
    # With columns of the array that have no band, the others wait for those.
    cld(M, form.tm) >= cols || return false
    groups, band, room = cld(cld(N, CORE_ROWS), form.tn), form.tm * dense_parts(form, K) * form.Kp, int8_kept_bytes(form, out)
    (band <= room && kept_pieces(groups) <= KEPT_PIECES) || return false
    bands = cld(M, form.tm)
    descriptors_fit(int8_kept_descriptors(form, M, K, N, room, beside, cols)) || return false
    waited = (2 * band > room ? bands * band / KEPT_BAND_RATE : 0.0) + (beside ? cld(bands, cols) * KEPT_BESIDE_TIME : 0.0)
    return (groups - 1) * bands * K * cld(form.tm, KEPT_RUN_BYTES) * KEPT_RUN_TIME > KEPT_TIME + waited
end

# The descriptors that the memory tile's tasks take in a launch of such a product (see
# `kept_descriptors_used`) on `cols` columns, whose weights have `room` bytes in it.
function int8_kept_descriptors(form::DenseForm, M::Int, K::Int, N::Int, room::Int, beside::Bool, cols::Int)
    tile = Tile{Int8, Tuple{form.tm * form.Kp}}
    strips = x -> PermutedDimsArray(reshape(x, 8, form.tm ÷ 8, form.Kp), (1, 3, 2))
    link = Link([ObjectFifo{tile}("in")], [ObjectFifo{Tile{Int8, Tuple{form.tm, form.Kp}}}("out"; to_stream = strips)], Int[], Int[], nothing, room)
    piece = (form.tm * form.Kp, 1)
    round = [fill(piece, beside); (form.tm * dense_parts(form, K) * form.Kp, cld(cld(N, CORE_ROWS), form.tn))]
    return kept_descriptors_used(link, [piece; repeat(round, cld(cld(M, form.tm), cols))])
end

# The columns that a tile of an `x` of `TB` has a multiple of, whether one of
# `n` elements is whole runs of codes, and the numbers of columns to try for a
# stage of `N`.
column_unit(::Type{TB}) where {TB} = is_grouped(TB) ? chunk_columns(TB, BAND_ROWS) : TB === Int8 ? 8 : 1
whole_runs(::Type{TB}, n::Int) where {TB} = is_grouped(TB) || !is_decoded(TB) || n % UNIT_LANES == 0
typed_widths(planning, ::Type{TB}, N::Int) where {TB} =
    unique!([cld(tn, column_unit(TB)) * column_unit(TB) for tn in (most_columns(planning, N) .>> (0:6)) if tn >= 1])

# The rows that a tile of weights of `TA` can have, of which there are `M`: see
# `dense_forms`. Those of `Int8` can have 128: the taller they are, the fewer
# times a column is sent `x`, and the longer the runs of bytes that it reads
# the weights and writes the result in.
function typed_heights(::Type{TA}, M::Int, f) where {TA}
    is_grouped(TA) && return (BAND_ROWS,)
    lanes = is_decoded(TA) ? UNIT_LANES : 16
    has_reductions(f) && return (cld(column_rows(f), lanes) * lanes,)
    return filter(tm -> tm == lanes || tm < M + 16, TA === Int8 ? (128, 64, 32, 16) : lanes == 16 ? (64, 32, 16) : (64, 32))
end

# The columns that a part of weights of `TA` has a multiple of, for an `x` of `TB`.
parts_unit(::Type{TA}, ::Type{TB}) where {TA, TB} =
    lcm(is_grouped(TA) ? chunk_columns(TA, BAND_ROWS) : 1, is_grouped(TB) ? BAND_ROWS : TB === Int8 ? 8 : sizeof(TB) == 1 ? 4 : 2)

# The columns that the parts of weights of `TA` of `K` columns can have in tiles
# of `tm` rows, for an `x` of `TB`: divisors of `K`, or else padded ones, which
# are all the columns if a core holds them, and else as many as it does. A tile
# of an `x` in chunks of several columns has the rows of a band, and so has one
# whose last band is its last rows.
function typed_parts(::Type{TA}, ::Type{TB}, K::Int, tm::Int) where {TA, TB}
    is_grouped(TB) && (end_aligned(TB, K) || chunk_columns(TB, BAND_ROWS) > 1) && return [BAND_ROWS]
    inner = parts_unit(TA, TB)
    most = WEIGHT_TILE_ELEMENTS ÷ tm ÷ inner * inner
    largest = TA === TB === Int8 ? INT8_TILE_ELEMENTS ÷ tm : most
    parts = [d for d in inner:inner:min(largest, K) if K % d == 0 && (d >= 16 || d == K)]
    isempty(parts) || return parts
    whole = cld(K, max(inner, 16)) * max(inner, 16)
    return [whole <= most ? whole : max(most ÷ 16 * 16, inner)]
end

# The types that a template has its operand of `T` and size `dims` as, and the
# roles of what the launch gives it for that: the array `role`, and with chunks
# its size in values (see `RebuiltArguments`).
function operand_argument(::Type{T}, dims::Dims{2}, role; turned::Bool = false) where {T}
    turned && return nt.TransposedArray{TileArray{T, 2}}, Any[role]
    is_grouped(T) || return TileArray{T, 2}, Any[role]
    return QuantizedTileArray{T, band_chunk(T), quantized_state(T, dims), 2}, Any[role, map(RegionIR.Literal, dims)...]
end

# The call of `template` with arguments of `types`, as its function and the
# types of the arguments of that: see `flat_arguments`.
function flat_template(template, types::Vector{Any})
    any(T -> T <: Union{QuantizedTileArray, nt.TransposedArray}, types) || return template, Tuple{types...}
    leaves = Any[]
    for T in types
        T <: QuantizedTileArray ? append!(leaves, Any[fieldtype(T, :codes), fill(Int, ndims(T))...]) :
            push!(leaves, T <: nt.TransposedArray ? fieldtype(T, :parent) : T)
    end
    return RebuiltArguments{typeof(template), Tuple{types...}}(template), Tuple{leaves...}
end

# How far apart the parts of `Kp` columns of weights of `K > Kp` columns are
# that end with the weights: the most columns, an even number of them, that
# is at least half of `Kp`; `nothing` if there is no such number.
function part_step(K::Int, Kp::Int)
    steps = [s for s in (Kp ÷ 2):Kp if iseven(s) && (K - Kp) % s == 0]
    return isempty(steps) ? nothing : maximum(steps)
end

# `part_step` for `Int8`, whose tiles are blocks of 8 rows: `Kp` where the parts
# are evenly apart with none, or cannot be.
function block_step(K::Int, Kp::Int)
    K % Kp == 0 && return Kp
    steps = [s for s in (cld(Kp, 16) * 8):8:Kp if (K - Kp) % s == 0]
    return isempty(steps) ? Kp : maximum(steps)
end

# The most elements of a tile of `x` of a kernel over bands of the weights:
# with larger ones a launch was measured to take longer.
const BAND_COLUMN_ELEMENTS = 1024

# The columns of a part of weights that a tile over bands has at least where they
# divide the weights, with as many elements of `x` as a tile of a group: narrower parts
# take a core longer (see `dense_time`). 1000x1024 by 1024x100 takes 192 us in parts
# of 64 columns on NPU2 (Strix) and 212 in parts of 32.
const LEAST_BAND_PART = 64

# The forms of `dense_forms` that are over bands of the weights: each core of
# a column has a quarter of the columns, and `x` is in the largest parts that
# divide it of which a tile is small enough.
function band_forms(planning, M::Int, K::Int, N::Int, limit::Int)
    forms = DenseForm[]
    draft = planning.draft !== nothing
    tn = draft ? min(draft_columns(N), cld(N, CORE_ROWS)) : cld(N, CORE_ROWS)
    most = min(BAND_COLUMN_ELEMENTS, limit ÷ sizeof(BFloat16)) ÷ tn
    for tm in filter(tm -> tm == 16 || tm < M + 16, (64, 32, 16))
        # The sums of a band are a tile of the core's.
        tm * tn <= 4 * BAND_COLUMN_ELEMENTS || continue
        wide = most < LEAST_BAND_PART && !draft && K % LEAST_BAND_PART == 0 && LEAST_BAND_PART * tn <= min(GROUP_COLUMN_ELEMENTS, limit ÷ sizeof(BFloat16))
        parts = [d for d in 16:2:min(wide ? LEAST_BAND_PART : most, WEIGHT_TILE_ELEMENTS ÷ tm, K) if K % d == 0]
        # A kernel of a shared design has a core load several tiles of `x`
        # for a band, which it has with weights that are not in parts.
        (isempty(parts) || (draft && maximum(parts) < K)) || push!(forms, DenseForm(tm, tn, maximum(parts), :bands))
    end
    return forms
end

# The most elements of a tile of `x` of a kernel over bands of the weights and
# groups of columns.
const GROUP_COLUMN_ELEMENTS = 2048

# The most tiles that a core loads the columns of `x` of a group in where it decodes
# weights (see `loaded_columns`), the most columns of a group, and what the columns
# of one are a multiple of.
const LOADS_OF_GROUP = 4
const WIDEST_GROUP = 64
const GROUP_UNIT = 8

# The columns of a group with which the cores of a column have `N` columns in the
# fewest groups, and no more columns than they need.
group_width(N::Int) = GROUP_UNIT * cld(N, CORE_ROWS * GROUP_UNIT * cld(N, CORE_ROWS * WIDEST_GROUP))

# The forms of `dense_forms` over bands of the weights whose cores have several
# tiles of columns each ([`fused_bands_groups!`](@ref)): for every width that
# divides the columns of a core, the largest parts of the weights of which a
# tile of `x` is small enough. With shorter parts a core waits for its streams.
function group_forms(planning, M::Int, K::Int, N::Int, limit::Int)
    forms = DenseForm[]
    planning.draft === nothing || return forms
    for tm in filter(tm -> tm == 16 || tm < M + 16, (64, 32, 16)), tn in (32, 16, 8)
        (N % (CORE_ROWS * tn) == 0 && N > CORE_ROWS * tn) || continue
        most = min(min(GROUP_COLUMN_ELEMENTS, limit ÷ sizeof(BFloat16)) ÷ tn, WEIGHT_TILE_ELEMENTS ÷ tm, K)
        parts = [d for d in 16:2:most if K % d == 0]
        isempty(parts) || push!(forms, DenseForm(tm, tn, maximum(parts), :groups))
    end
    return forms
end
