# The launches of stages on tile kernels: which stages are one launch, on which
# tiles, and the plan of a launch, which has its design.

"""
    PackedWeights

The weights and the arguments of a convolution of a launch as the host packs
them before it runs (see [`pack_conv_weights!`](@ref)): for `kernel`, from the
array `w` of the launch and the `arguments`, arrays of the launch or, negated,
numbers of it.
"""
struct PackedWeights
    kernel::ConvKernel
    flipped::Bool
    w::Int
    arguments::Vector{Int}
end

"""
    TileRun

A launch of `@fuse` that tile kernels run: its `stages`, which of the stages
it was made of each is `of`, the numbers of the launch that their `Float32`
arguments are, stage by stage in order, and what the host packs for it. The arrays of the stages are those of the launch, and
after them the arrays of what is `packed`, or has no use (see [`UnusedArgument`](@ref)).
"""
struct TileRun
    stages::Vector{TileStage}
    of::Vector{Int}
    floats::Vector{Int}
    packed::Vector{Union{PackedWeights, UnusedArgument}}
    cols::Int                   # the columns of the array of its design
end

"""
    tile_run(stages, count, stand_ins, cols) -> TileRun

The calls of tile kernels of the `stages` of a launch as a [`TileRun`](@ref)
on a design on `cols` columns of the array. A stage is where its arrays and
numbers are among those of the launch (see `stage_places`) with its calls.
The launch has `count` arrays, and `stand_ins` are those of the function of
that name.
"""
function tile_run(stages, count::Int, stand_ins::Dict{UnusedArgument, Int}, cols::Int)
    run = TileRun(TileStage[], Int[], Int[], Union{PackedWeights, UnusedArgument}[], cols)
    function place(unused::UnusedArgument)
        haskey(stand_ins, unused) && return stand_ins[unused]
        at = findfirst(==(unused), run.packed)
        return count + something(at, length(at === nothing ? push!(run.packed, unused) : run.packed))
    end
    for (i, (places, calls)) in enumerate(stages), call in calls
        integers, placed, floats = Int[], Int[], Int[]
        for role in call.roles
            if role isa RegionIR.Literal
                role.value isa Int && push!(integers, role.value)
                # A number that the function of the stage does not take is the one at 0.
                role.value isa Float32 && push!(floats, 0)
            elseif role isa UnusedArgument
                push!(placed, place(role))
            elseif role === :weights
                # What the host packs before the launch is an array of its own.
                push!(run.packed, PackedWeights(call.packed, places.flipped, places.b, places.arguments))
                push!(placed, count + length(run.packed))
            else
                q = role_place(places, role)::Int
                q > 0 ? push!(placed, q) : push!(floats, -q)
            end
        end
        push!(run.stages, TileStage(call.kernel, call.grid, integers, placed))
        push!(run.of, i)
        append!(run.floats, floats)
    end
    return run
end

# Where what has `role` in a stage is among the arrays of its launch, or,
# negated, among its numbers (see `stage_places`).
role_place(places, role::Symbol) = getproperty(places, role)
role_place(places, role::Int) = places.arguments[role]
role_place(places, role::Pair{Symbol, Int}) = places.more[role.second]

# --- the launches of tile kernels --------------------------------------------------------------

# The most bytes of the tiles on a core's own stream that the stages of a
# launch are made for, from the first choice on.
const OWN_TILE_LIMITS = (typemax(Int), 4096, 2048, 1024, 512)

# The seconds that the NPU takes to load another design than the one of the run
# before, for each of its cores: two launches in turns on NPU2 (Strix) took 2.5 ms
# with designs on 32 cores and 1.3 ms with designs on 16, whatever their code.
const CORE_LOAD_TIME = 7.8e-5
load_time(cols::Int) = CORE_ROWS * cols * CORE_LOAD_TIME

# The columns of the array of the designs that a launch between those on other designs
# is tried on besides all of them (see `narrow_launch`).
const NARROW_COLUMNS = 4

# The most stages of a launch for which every choice of the stages that are
# made with smaller tiles is tried.
const MIXED_STAGES = 4

"""
    fused_launch(planning, members, infos; rows = nothing, before = nothing) -> Union{Nothing, Vector{Vector{FusedStage}}}

The stages `members` (each a [`StageRead`](@ref)), whose localized `infos` are
given, as the calls of tile kernels of one launch, stage by stage; `nothing` if they are not one
launch of tile kernels. They are if each is calls of tile kernels (see
[`fused_stages`](@ref)), a launch has a host buffer for each of their arrays
(see `arrays_share`), and the cores of one design have room for the kernels:
where they have not, the stages are made with smaller tiles: all of them,
or only some where they are convolutions (see `MIXED_STAGES`).

The streams of a design carry objects of one size, so of the tiles of
several stages some are less than an object, and the host sends each of those
with its padding, one part of a transfer after the other. The stages are
therefore also made with common tiles (see `common_tiles`), and the launch is
the one with the shortest estimate, which counts those parts (see
`launch_time`). Where even that has so many of them that the NPU loads a
design for every stage in less time, the stages are launches of their own.

With `rows` only launches on a design over rows are considered, or with `false`
only those over columns: `nothing` if there is none of that kind. `before` is the
launch of all of `members` but the last, if that is known: its tiles are tried first,
as they are often the best ones here, which then leaves out most of the others.
"""
function fused_launch(planning, members::Vector{StageRead}, infos::Vector{StageInfo}; rows::Union{Nothing, Bool} = nothing, before = nothing)
    # Whether memory tiles keep the weights is up to all stages of a launch (see `launch_kept`), so
    # the estimates of several do not count on it.
    (length(members) > 1 && planning.options.tiles.keep !== false) &&
        return fused_launch(with_tiles(planning; keep = false), members, infos; rows, before)
    # A core that narrows `Int8` rounds all its results as that does.
    allequal(info -> info.producer === :matmul && info.operands[1] === Int8, infos) ||
        return @refused planning "products of `Int8` share no launch with other stages"
    apart = any(s -> apart_pass(planning, s), members)
    (apart && length(members) > 1) &&
        return @refused planning "a product with a pass over its columns, which is a launch of its own, shares no launch with other stages"
    options, cols = planning.options.tiles, tile_columns(planning)
    kernels_of(calls) = TileKernel[call.kernel for stage in calls for call in stage]
    function launch_calls(limit, common)
        calls = [fused_stages(planning, s, limit, common; alone = length(members) == 1) for s in members]
        any(isnothing, calls) && return nothing
        calls = Vector{FusedStage}[calls...]
        return arrays_share(planning, infos, calls) ? calls : nothing
    end
    # On a shared design the kernels are those of the design, whatever their tiles.
    planning.shared === nothing || return launch_calls(typemax(Int), nothing)
    for (index, limit) in enumerate(OWN_TILE_LIMITS)
        index < something(planning.draft, 1) && continue
        calls = launch_calls(limit, nothing)
        calls === nothing && return nothing
        # A pass that is a launch of its own has a design of its own.
        fit = apart ? all(kernel -> kernels_fit(planning, kernel), kernels_of(calls)) : kernels_fit(planning, kernels_of(calls)...)
        # Whether the design of `calls` is one of those asked for.
        asked(calls) = rows === nothing || over_rows(kernels_of(calls), options) == rows
        (fit && length(members) == 1) && return asked(calls) ? calls : nothing
        function cost(calls, most = typemax(Int))
            transfers = launch_transfers(planning, calls, most)
            return (max(0, transfers.piece - SHIM_DESCRIPTORS), launch_time(planning, calls, transfers.parts, transfers.waits))
        end
        best, least = fit && asked(calls) ? (calls, cost(calls)) : (nothing, nothing)
        # One stage over the tiles of columns makes the design one over columns
        # (see `rows_pay`), so where the stages differ in that they are tried
        # with all over bands as well.
        mixed_axes(calls) = !allequal(call -> length(call.grid), Iterators.flatten(calls))
        differ = false
        # Tiles of `x` wider than a stage has alone save the launch weights, over
        # columns only if there is one for every core: with fewer the wide tiles of
        # `BFloat16` leave cores without work.
        own_widths = [product_tiles(call)[2] for stage in calls for call in stage if product_tiles(call) !== nothing]
        plain = all(info -> info.operands === (BFloat16, BFloat16), infos)
        busy(tn) = all(info -> info.producer !== :matmul || cld(last(info.size), tn) >= CORE_ROWS * cols, infos)
        # The tiles whose stages take the least by the estimate first: a launch takes
        # longer than its stages, so those after the best one found need no kernels.
        tried = length(members) == 1 ? () : common_tiles(calls, infos)
        stage_forms_of(tiles, bands) = map(info -> stage_forms(planning, info, limit, (tiles..., bands)), infos)
        bound_of(forms) = sum(map((info, forms) -> stage_bound(planning, info, forms), infos, forms))
        bounds = Dict(tiles => bound_of(stage_forms_of(tiles, false)) for tiles in tried)
        # Low-precision weights have parts of the widths of all stages: of two that are
        # close, only the wider one is tried if its bound is not larger.
        near(a, b) = a[2:end] == b[2:end] && first(a) < first(b) <= CLOSE_WIDTHS * first(a) && bounds[b] <= bounds[a]
        low_precision = all(info -> info.producer === :matmul && is_grouped(first(info.operands)), infos)
        low_precision && (tried = filter(a -> !any(b -> near(a, b), tried), tried))
        # Whether a launch that takes `seconds` at least is longer than the best one.
        longer(seconds) = best !== nothing && first(least) == 0 && seconds >= last(least)
        seen = Set{Any}()
        first_tiles = before === nothing ? () : [(Kp, tn, tm) for (tm, tn, Kp) in (product_tiles(call) for stage in before for call in stage if product_tiles(call) !== nothing)]
        for tiles in sort!(collect(tried); by = tiles -> (!(tiles[1:3] in first_tiles), bounds[tiles]), alg = MergeSort), bands in (false, true)
            # What the tiles before these found says nothing of them.
            bands || (differ = false)
            bands && !differ && rows !== true && continue
            (!bands && (isinf(bounds[tiles]) || longer(bounds[tiles]))) && continue
            # Tiles that leave every stage the same forms are the same launch.
            forms = stage_forms_of(tiles, bands)
            (forms, bands) in seen && continue
            push!(seen, (forms, bands))
            bound = bound_of(forms)
            (isinf(bound) || longer(bound)) && continue
            others = launch_calls(limit, (tiles..., bands))
            bands || (differ = others !== nothing && mixed_axes(others))
            (others !== nothing && kernels_fit(planning, kernels_of(others)...)) || continue
            asked(others) || continue
            (!plain || tiles[2] in own_widths || busy(tiles[2]) || over_rows(kernels_of(others), options)) || continue
            alone = launch_time(planning, others, 0)
            longer(alone) && continue
            # More parts than these make the launch longer than the best one.
            most = best === nothing || first(least) > 0 ? typemax(Int) : ceil(Int, (last(least) - alone) / PART_TIME)
            taken = cost(others, most)
            (best === nothing || taken < least) && ((best, least) = (others, taken))
        end
        # Stages whose tiles differ too much for the streams are launches of their own.
        best === nothing || (first(least) == 0 && !switches_pay(planning, best) || length(members) == 1) && return best
        best === nothing || return @refused planning "the tiles of the stages differ too much for the streams of one design"
        # Smaller tiles make room for tiles, not for code.
        code_overflows(kernels_of(calls)...) && return @refused planning "the code of the kernels does not fit the program memory of a core"
        # Some of the stages with the tiles of the next limit, or all of
        # them: the launch with the fewest grid points, of which a call has
        # one for every core at least, and of those the one with more stages
        # of smaller tiles. For convolutions: the tiles of products are
        # chosen for what they have in common, above.
        (1 < length(members) <= MIXED_STAGES && index < length(OWN_TILE_LIMITS)) || continue
        all(info -> info.producer === :conv, infos) || continue
        smaller = launch_calls(OWN_TILE_LIMITS[index + 1], nothing)
        smaller === nothing && continue
        points(calls) = sum(call -> max(prod(call.grid), CORE_ROWS * cols), Iterators.flatten(calls))
        mixed = Vector{Vector{FusedStage}}[]
        for choice in (2^length(members) - 1):-1:1
            all_smaller = choice == 2^length(members) - 1
            some = all_smaller ? smaller :
                Vector{FusedStage}[(choice >> (m - 1)) & 1 == 1 ? smaller[m] : calls[m] for m in eachindex(members)]
            (arrays_share(planning, infos, some) && kernels_fit(planning, kernels_of(some)...)) || continue
            launch_transfers(planning, some).most <= SHIM_DESCRIPTORS && push!(mixed, some)
        end
        isempty(mixed) && continue
        least = argmin(points, mixed)
        # All with smaller tiles are the launch of the next limit.
        least === smaller || return least
    end
    return @refused planning "the kernels do not fit the cores of one design, with tiles of $(last(OWN_TILE_LIMITS)) bytes either"
end

# Whether the function of the stage `info` is one of columns of more rows than a
# tile of its product holds: a pass over the columns of the product computes it.
has_pass(info::StageInfo) =
    info.producer === :matmul && isempty(info.more) && column_rows(info.fused) > (is_grouped(first(info.operands)) ? BAND_ROWS : TALL_ROWS)

# The function that the kernel of the product of the stage `info` applies to whole
# columns or elements: that of a function of longer columns has none of whole ones.
product_function(info::StageInfo) = column_rows(info.fused) > (is_grouped(first(info.operands)) ? BAND_ROWS : TALL_ROWS) ? nothing : info.fused

# What `apart_pass` found for a stage of a kind: its operands, result, sizes and
# function, with the options. Nothing is computed while its
# lock is held.
const PASSES_APART = session_cache(Any, Bool)

"""
    apart_pass(planning, read) -> Bool

Whether the stage `read` is two launches: its product, and then
the pass over the columns of the result (see [`fused_column_pass!`](@ref)), each
on a design of its own.

The streams of a design carry objects of one size, and its memory tiles deal
them out over rows or over columns for all its kernels. A product and a pass
seldom agree on either, and the sequence of their launch then waits for many
more transfers than those of each alone: for a 2048 x 512 x 4096 product with
`softmax`, 25640 instead of 236, and the launch took 44.5 ms on NPU2 (Strix)
where the product takes 3.0 ms and the pass 2.2 ms. Apart, each kernel has the
cores to itself: the product has the tiles it has without a function of
columns, and a column may be as long as the pass alone has room for. But the
NPU loads a design for each, about 2.5 ms (see `load_time`): the same launch
of 256 columns took 2.4 ms as one and 5.1 ms as two.

So the two are apart where a core has no room for both kernels, and where one
launch takes longer by the estimate (see `launch_time`, with `PASS_WAITS` of
its waits) than the two and loading their designs. The options set it
(see [`PlanOptions`](@ref)). A shared design has the kernels of all its launches, so there the two
stay one launch.
"""
function apart_pass(planning, read::StageRead)
    info = read.info
    (has_pass(info) && planning.shared === nothing && planning.draft === nothing) || return false
    set = planning.options.apart
    set === nothing || return set
    key = (
        info.operands, info.out, info.size, info.fused, info.turned,
        read.types.arguments, planning.options,
    )
    found = get(PASSES_APART, key, nothing)
    found === nothing || return found
    infos = first(localize([info]))
    launch(apart) = fused_launch(Planning(planning; options = PlanOptions(planning.options; apart), reasons = nothing), [read], infos)
    one, two = launch(false), launch(true)
    # Without one launch of both, the two are apart, or the reason why not is that of the pass alone.
    apart = if one === nothing || two === nothing
        one === nothing
    else
        transfers = launch_transfers(planning, one)
        together = launch_time(planning, one, transfers.parts, PASS_WAITS * transfers.waits)
        together > sum(call -> launch_seconds(planning, [FusedStage[call]]), only(two)) + 2 * load_time(tile_columns(planning))
    end
    PASSES_APART[key] = apart
    return apart
end

# The part of the waits of `launch_transfers` that one launch of a product and
# its pass took on NPU2 (Strix): 41 ms where the estimate has 160 (2048 x 512 x 4096
# with `softmax`), 10 for 40 (1024 columns), 4.6 for 20 (512) and 1.8 for 6.4 (16).
# `ORDERED_TIME` is measured on launches of 16 to 64 such transfers; the sequence
# itself waits about 1 us for one.
const PASS_WAITS = 0.26

# The forms that the stage `info` of a launch can have with the tiles `common` of the
# launch, from its sizes alone; `nothing` for a stage that is not one product.
function stage_forms(planning, info::StageInfo, limit::Int, common)
    (info.producer === :matmul && isempty(info.more)) || return nothing
    TA, TB = info.operands
    M, K, N = info.size
    f = product_function(info)
    TA === TB === BFloat16 && return dense_forms(planning, M, K + isodd(K), N, f, limit, common; alone = false, out = sizeof(info.out))
    return typed_forms(planning, TA, TB, M, K, N, f, limit, common; out = sizeof(info.out), info.turned)
end

# The seconds that the launch of `calls` takes by the estimate.
function launch_seconds(planning, calls::Vector{Vector{FusedStage}})
    transfers = launch_transfers(planning, calls)
    return launch_time(planning, calls, transfers.parts, transfers.waits)
end

"""
    narrow_launch(planning, members, infos, calls) -> Union{Nothing, Vector{Vector{FusedStage}}}

The stages `members` of products of a launch that [`fused_launch`](@ref) gives as
`calls`, as those of a launch on `NARROW_COLUMNS` columns of the array, if that
takes less by the estimate with the time to load its design: the NPU loads a design
of fewer cores in less time. `nothing` otherwise.
"""
function narrow_launch(planning, members::Vector{StageRead}, infos::Vector{StageInfo}, calls::Vector{Vector{FusedStage}})
    (all(info -> info.producer === :matmul, infos) && planning.shared === nothing && planning.draft === nothing) || return nothing
    # The estimate is of one launch, which a product and a pass apart are not.
    any(s -> apart_pass(planning, s), members) && return nothing
    most = launch_seconds(planning, calls) + load_time(tile_columns(planning)) - load_time(NARROW_COLUMNS)
    few = with_tiles(planning; columns = NARROW_COLUMNS)
    narrow = fused_launch(few, members, infos)
    return narrow === nothing || launch_seconds(few, narrow) >= most ? nothing : narrow
end


# The least that the stage `info` takes by the estimate (see `dense_time`) in one of
# `forms`, in seconds: `Inf` if there is none, and 0 if it is not one product.
stage_bound(planning, ::StageInfo, ::Nothing) = 0.0
function stage_bound(planning, info::StageInfo, forms::Vector{DenseForm})
    TA, TB = info.operands
    M, K, N = info.size
    TA === TB === BFloat16 && (K += isodd(K))
    return minimum(((form, rows) for form in forms for rows in (false, true)); init = Inf) do (form, rows)
        dense_time(planning, form, M, K, N, TA, TB; rows, out = sizeof(info.out), sums = product_function(info) === nothing, info.turned)
    end
end

# The `tiles` of `call`, if it is a call of a kernel of a product.
function product_tiles(call::FusedStage)
    written_kernel(call.kernel.f) in (fused_columns!, fused_columns_parts!, fused_bands!, fused_bands_parts!, fused_bands_groups!, fused_spread_columns!) || return nothing
    return only(q for q in call.kernel.argtypes.parameters if q <: Constant).parameters[2]
end

# How many times as fast as a stream moves them a core copies the bytes of a
# tile that is several objects of its stream.
const COPY_RATE = 8
# The columns of a tile from which on the copies count in full: a core with
# fewer waits for its streams, and copies meanwhile. In networks of `BFloat16`
# on NPU2 (Strix), stages over columns with tiles of several objects took about
# as long as others or less with tiles of 1 and 2 columns, and made a launch 13%
# slower with 25. The value is one between those.
const COPY_COLUMNS = 8

# The seconds that a launch of `calls` takes whose transfers have `parts` parts
# in all: those of the products, those of the host for the parts, and those of
# the cores that copy tiles of weights, because they are several objects of the
# shared stream in the design of the kernels.
function launch_time(planning, calls::Vector{Vector{FusedStage}}, parts::Int, waits::Float64 = 0.0)
    stages = FusedStage[call for stage in calls for call in stage]
    streams = planned_design(planning, TileKernel[call.kernel for call in stages]).streams
    object = chunk_bytes(streams, SHARED_STREAM)
    rows = over_rows(TileKernel[call.kernel for call in stages], planning.options.tiles) &&
        rows_pay(map(call -> call.grid, stages), map(call -> call.own, stages), shared_weight(streams), tile_columns(planning))
    # The tiles of a stream are in strips where those of all stages are equal.
    strips = in_strips(streams, OWN_STREAM) && in_strips(streams, SHARED_STREAM)
    computed = sum(stages; init = 0.0) do call
        tiles = product_tiles(call)
        seconds = (strips ? call.seconds : call.apart)[rows ? 2 : 1]
        tiles === nothing && return seconds
        T = eltype(call.kernel.argtypes.parameters[call.kernel.arrays[2]])
        tile = tiles[1] * tiles[3] * operand_bytes(T) * sizeof(BFloat16)
        tile > object || return seconds
        return seconds * (1 + min(tiles[2], COPY_COLUMNS) / COPY_COLUMNS / COPY_RATE)
    end
    return computed + parts * PART_TIME + waits
end

# Whether the launch of `calls` has so many more parts of transfers than the
# stages have as launches of their own, for tiles that are padded to the
# objects of its streams, that the NPU loads a design for each in less time.
function switches_pay(planning, calls::Vector{Vector{FusedStage}})
    length(calls) > 1 || return false
    parts, cols = launch_transfers(planning, calls).parts, tile_columns(planning)
    switches_pay(parts, 0, length(calls), cols) || return false
    return switches_pay(parts, sum(stage -> launch_transfers(planning, [stage]).parts, calls), length(calls), cols)
end
switches_pay(parts::Int, alone::Int, stages::Int, cols::Int) = (parts - alone) * PART_TIME > stages * load_time(cols)

# The fewest columns of a common part of weights that are tried, and for how
# many widths of a part a launch is made: those that the weights of all stages
# are the fewest columns in, with `PART_COLUMNS` more for every part, which is
# what a core takes for one besides its columns (see `dense_time`).
const LEAST_COMMON_COLUMNS = 32
const COMMON_WIDTHS = 2
const PART_COLUMNS = 8

# Up to how many times as wide as another a part of low-precision weights is close to
# it (see `fused_launch`): in 24 networks the narrower of two such parts was never the
# better one, but one of half the width often is.
const CLOSE_WIDTHS = 1.25

# The tiles that the stages `infos` of a launch, whose calls are `calls`, are
# tried with in common, as the first of the `common` of `dense_forms`: `(Kp, tn, tm, low)`
# for the `tm` and `tn` of each call of a product, for `BFloat16` also with a `tm`
# of `BAND_ROWS`, and as `low` every height of a tile that a stage has no more
# rows than, and `tm`. `Kp` is what the call has, or the widths of a part that suit
# all of the stages best: `Kp` columns of weights, or parts of them that end with the
# weights, `part_step` apart for `BFloat16`.
function common_tiles(calls::Vector{Vector{FusedStage}}, infos::Vector{StageInfo})
    found = Tuple{Int, Int, Int, Int}[]
    products = all(info -> info.producer === :matmul && info.operands in ((BFloat16, BFloat16), (Int8, Int8)), infos)
    function add!(Kp, tn, tm)
        # A `low` that no stage has fewer rows than is the same launch as `tm`.
        for low in (16, 32, 64)
            low < tm && !any(info -> info.producer === :matmul && info.size[1] <= low, infos) && continue
            low <= tm && !((Kp, tn, tm, low) in found) && push!(found, (Kp, tn, tm, low))
        end
        return nothing
    end
    for stage in calls, call in stage
        tiles = product_tiles(call)
        tiles === nothing && continue
        tm, tn, Kp = tiles
        call_in_parts = !(written_kernel(call.kernel.f) in (fused_columns!, fused_bands!))
        # Alone, a stage of few columns is fastest in low tiles, of which more
        # cores have one. In a launch of `BFloat16`, tall ones are often faster,
        # as fewer columns of the array are sent `x`.
        for tall in (products && first(infos).operands[1] === BFloat16 && tm < BAND_ROWS ? (tm, BAND_ROWS) : (tm,))
            call_in_parts && Kp * tall <= WEIGHT_TILE_ELEMENTS && add!(Kp, tn, tall)
            products && foreach(width -> add!(width, tn, tall), common_widths(infos, WEIGHT_TILE_ELEMENTS ÷ tall))
            # Tiles for several groups of columns, as wide as a core has them.
            if !products && all(info -> info.producer === :matmul, infos)
                most = (is_decoded(first(infos).operands[1]) ? LOADS_OF_GROUP : 1) * GROUP_COLUMN_ELEMENTS
                for wide in unique((group_width(first(infos).size[3]), 32, 16, 8)), width in (Kp, Kp ÷ 2)
                    all(info -> info.size[3] > CORE_ROWS * wide, infos) && width * wide <= most && add!(width, wide, tall)
                end
            end
            if products && first(infos).operands[1] === BFloat16
                for wide in (32, 16, 8)
                    all(info -> info.size[3] > CORE_ROWS * wide, infos) || continue
                    foreach(width -> add!(width, wide, tall), common_widths(infos, min(WEIGHT_TILE_ELEMENTS ÷ tall, GROUP_COLUMN_ELEMENTS ÷ wide)))
                end
            end
        end
    end
    return found
end

# The `COMMON_WIDTHS` best widths of a part, of at most `most` columns, for
# products of the sizes and operands of `infos` (see `common_tiles`), and those
# that all weights of one of them are: with these the stages have equal tiles,
# which the streams need for strips (see `strip_streams`), and no core copies
# a tile from several objects.
function common_widths(infos::Vector{StageInfo}, most::Int)
    unit = first(infos).operands[1] === Int8 ? parts_unit(Int8, Int8) : 2
    # The columns that the weights of a stage are sent as, and those of its parts.
    function columns(info, Kp)
        M, K = info.size
        K += isodd(K)
        K <= Kp && return M * (K + PART_COLUMNS)
        step = unit == 2 ? part_step(K, Kp) : block_step(K, Kp)
        return step === nothing ? nothing : M * (cld(K - Kp, step) + 1) * (Kp + PART_COLUMNS)
    end
    widths = Tuple{Int, Int}[]
    for Kp in (cld(LEAST_COMMON_COLUMNS, unit) * unit):unit:most
        taken = map(info -> columns(info, Kp), infos)
        any(isnothing, taken) || push!(widths, (sum(taken), Kp))
    end
    whole = Int[cld(info.size[2], unit) * unit for info in infos]
    tried = map(last, widths)
    return union!(map(last, first(sort!(widths), COMMON_WIDTHS)), filter!(in(tried), whole))
end

# The seconds that a launch over columns takes longer for each transfer that the
# sequence starts in the order of the kernel (see `round_script`): it waits for
# the ones before, and the cores with it. 16 to 64 of them took 50 to 53 us each
# on NPU2 (Strix). As many as the queues of the two channels of a shim tile that
# send take, four each, are started without waiting.
const ORDERED_TIME = 5.0e-5
const QUEUED_TRANSFERS = 8
# The same for a stage whose groups of columns are on all cores
# ([`fused_spread_columns!`](@ref)): 32 to 784 transfers took 13 to 14 us each. A sum of
# products takes no more: with 50 us each, launches of 128 columns were on 8 columns of the
# array, where 4 took 10.5 ms rather than 16.7 with the time to load their designs.
const SPREAD_ORDERED_TIME = 1.33e-5

"""
    launch_transfers(planning, calls, enough = typemax(Int)) -> (; most, parts, piece, waits)

The parts of the transfers of a launch of `calls` on the three streams of the
design of their kernels: `most` is the most that the first round of a column
of the array takes for one of the calls, each of which takes a buffer
descriptor of a shim tile, and `parts` how many there are in all, with every
round and column taken to be as the first, and rounds that one transfer moves counted once
(see [`rounds_together`](@ref)). A tile that is less than an object
of its stream is a part with another for its padding, and the tiles of a loop
that are whole objects are one part together, and so are those of parts that
recur in a round (see [`repeated_parts`](@ref)). `piece` is the most parts that
the sequence starts as one transfer, which are at most `SHIM_DESCRIPTORS` in a
launch that runs. `waits` is the seconds that the sequence of a launch over
columns waits for transfers. Of a launch with more than `enough` parts the rest is not
counted: it takes too long whatever that is.
"""
function launch_transfers(planning, calls::Vector{Vector{FusedStage}}, enough::Int = typemax(Int))
    stages = FusedStage[call for stage in calls for call in stage]
    design = planned_design(planning, TileKernel[call.kernel for call in stages])
    layout = header_layout(design, length(stages))
    most, parts, piece = 0, 0, 0
    waits = 0.0
    rows = over_rows(TileKernel[call.kernel for call in stages], planning.options.tiles) &&
        rows_pay(map(call -> call.grid, stages), map(call -> call.own, stages), shared_weight(design.streams), tile_columns(planning))
    for call in stages
        # Every array of the call as a host buffer of its own, as large as its tiles need.
        arrays = call.kernel.arrays
        lengths = fill(layout.length, TILE_BUFFERS)
        for (b, arg) in enumerate(arrays)
            lengths[b] = maximum(prod(m.padded) for m in call.plan.mappings if m.access.arg == arg)
        end
        stage = StageLaunch(1, call.plan, Dict{Int, Int}(arg => b for (b, arg) in enumerate(arrays)), Dict{Int, Int}(arg => 0 for arg in arrays))
        shares = launch_shares(call.plan.reach; most = tile_columns(planning))
        share = first(shares)
        taken, own = 0, 0
        for slot in 1:3
            context = StreamContext(design, stage, slot, share, lengths, layout.filler)
            taken += try
                listed = stream_parts(context; round = 0)
                # What recurs in a round is listed once.
                slot == OWN_STREAM && (own = length(listed))
                slot == SHARED_STREAM ? sum(length ∘ first, repeated_parts(listed); init = 0) : length(listed)
            catch e
                # Tiles that no transfer moves this way: of no launch.
                e isa KernelError || rethrow()
                return (; most = typemax(Int), parts = typemax(Int) ÷ 2, piece = typemax(Int), waits = Inf)
            end
        end
        most = max(most, taken)
        # Where the rounds of a column are started one after the other, many of them are one transfer.
        turns = share.rounds
        if !rows && turns > 1 && taken <= WHOLE_STAGE_PARTS < 1 + taken * turns
            merged = rounds_together(design, (; share, context = slot -> StreamContext(design, stage, slot, share, lengths, layout.filler)), 0; all_checked = false)
            merged === nothing || (turns = cld(turns, merged.count))
        end
        # Over rows, each row is sent its tiles once for all columns. Those of a stage
        # on all cores took no longer for being more parts.
        spread = written_kernel(call.kernel.f) === fused_spread_columns!
        counted = rows ? (taken - own) * share.rounds * length(shares) + (spread ? 0 : own * CORE_ROWS * share.rounds) : taken * turns * length(shares)
        parts += counted
        parts > enough && break
        if taken >= WHOLE_STAGE_PARTS && turns == share.rounds
            eltypes = Type[b <= length(arrays) ? eltype(call.kernel.argtypes.parameters[arrays[b]]) : design.streams.eltypes[OWN_STREAM] for b in 1:TILE_BUFFERS]
            column = (; share, context = slot -> StreamContext(design, stage, slot, share, lengths, layout.filler))
            script = round_script(design, stage, column, 0, eltypes)
            piece = max(piece, maximum(t -> length(t[2]), script.transfers; init = 0))
            started = share.rounds * length(script.transfers)
            if script.ordered && !rows && started > QUEUED_TRANSFERS
                quick = spread || written_kernel(call.kernel.f) === fused_sum_columns!
                waits += (quick ? SPREAD_ORDERED_TIME : ORDERED_TIME) * started
                # This time of a stage on all cores has that of its parts in it.
                spread && (parts -= counted)
            end
        end
    end
    return (; most, parts, piece, waits)
end

# The arrays of the launch of `calls`, whose localized stages are `infos`, that have the
# type and the size of what a stage does not have (see [`UnusedArgument`](@ref)): arguments of
# others that no stage stores. A launch has few arrays, and the cores do not use this one.
function stand_ins(infos::Vector{StageInfo}, calls::Vector{Vector{FusedStage}})
    found = Dict{UnusedArgument, Int}()
    any(role -> role isa UnusedArgument, (role for stage in calls for call in stage for role in call.roles)) || return found
    stored = Set{Int}(s.buffers[3] for s in infos)
    for (s, stage) in zip(infos, calls), call in stage
        types = source_types(call.kernel.f, call.kernel.argtypes)
        for (q, T) in zip(Iterators.reverse(call.roles), Iterators.reverse(types))
            # The arguments of the function come last.
            (q isa Int && T <: TileArray && !(s.argument_buffers[q] in stored)) || continue
            element, rank = T.parameters
            get!(found, UnusedArgument(element, ntuple(d -> d == 1 ? first(s.size) : 1, rank)), s.arguments[q])
        end
    end
    return found
end

# Whether what is in one piece of a tile of `m` is whole words, where its array has the size `needed`.
function has_whole_words(m::TileMapping, needed::Dims)
    shape = m.access.shape
    apart = something(findfirst(d -> shape[d] != needed[d], eachindex(shape)), length(shape))
    return prod(shape[1:apart]) * sizeof(m.access.eltype) % 4 == 0
end

# Whether the arrays of the stages `infos`, which are localized and whose calls
# of tile kernels are `calls`, can be those of one launch: it has a host buffer
# for each, none that the launch pads is on a buffer with another array, and
# none that the host packs before the launch is stored by a stage before.
# The stages run one after the other on the buffers themselves, so a stage
# reads what the ones before it stored, through whichever array of the buffer.
# An array that does not hold whole tiles is read and written as a copy that
# does, which the other arrays of its buffer are not.
function arrays_share(planning, infos::Vector{StageInfo}, calls::Vector{Vector{FusedStage}})
    on_buffer = Dict{Int, Set{Int}}()
    padded = Set{Int}()
    stored = Set{Int}()
    # The plans of the calls, and the array of each of their arguments that has one.
    plans, places = LaunchPlan[], Dict{Int, Int}[]
    for (s, stage) in zip(infos, calls)
        array(role::Symbol) = s.arrays[findfirst(==(role), (:a, :b, :dest))]
        array(role::Int) = s.arguments[role]
        array(role::Pair{Symbol, Int}) = s.more[role.second]
        for (q, b) in zip((s.arrays..., s.arguments..., s.more...), (s.buffers..., s.argument_buffers..., s.more_buffers...))
            q > 0 && push!(get!(() -> Set{Int}(), on_buffer, b), q)
        end
        foreach(call -> union!(padded, Int[array(role) for role in call.padded if !(role isa UnusedArgument)]), stage)
        for call in stage
            push!(plans, call.plan)
            of_launch(role) = !(role isa UnusedArgument || role === :weights)
            roles = Iterators.filter(role -> !(role isa RegionIR.Literal) && !(of_launch(role) && array(role) < 0), call.roles)
            push!(places, Dict{Int, Int}(arg => array(role) for (arg, role) in zip(call.kernel.arrays, roles) if of_launch(role)))
        end
        # Tiles that overlap are not stored into a buffer that they are computed from.
        if any(call -> any(m -> m.access.kind === :store && has_overlap(m), call.plan.mappings), stage)
            s.buffers[3] in (s.buffers[1:2]..., s.argument_buffers..., s.more_buffers...) &&
                return (@refused planning "a stage stores into the array that it computes from, and its tiles overlap: store into another array"; false)
        end
        # What the host packs before the launch is none of what the launch stores.
        if any(call -> call.packed !== nothing, stage)
            packed = Int[b for (q, b) in zip((s.arrays[2], s.arguments...), (s.buffers[2], s.argument_buffers...)) if q > 0]
            isdisjoint(packed, stored) ||
                return (@refused planning "the weights of a convolution are packed on the host before the launch, and an earlier stage of it stores them"; false)
        end
        push!(stored, s.buffers[3])
    end
    packs = count(call -> call.packed !== nothing, Iterators.flatten(calls)) +
        length(setdiff(Any[role for call in Iterators.flatten(calls) for role in call.roles if role isa UnusedArgument], keys(stand_ins(infos, calls))))
    sum(length, values(on_buffer); init = 0) + packs < TILE_BUFFERS ||
        return (@refused planning "a launch takes at most $(TILE_BUFFERS - 1) arrays"; false)
    all(arrays -> length(arrays) == 1 || isdisjoint(arrays, padded), values(on_buffer)) ||
        return (@refused planning "an array that is loaded with padding shares its memory with another array of the launch, such as a `reshape` of it"; false)
    # An array has room for the whole tiles of all stages, so those of one may be apart that are
    # one run in an array of its own.
    needed = Dict{Int, Dims}()
    moved = [(m, of[m.access.arg]) for (plan, of) in zip(plans, places) for m in plan.mappings if haskey(of, m.access.arg)]
    foreach(((m, q),) -> needed[q] = max.(get(needed, q, m.padded), m.padded), moved)
    all(((m, q),) -> has_whole_words(m, needed[q]) || !has_whole_words(m, m.padded), moved) ||
        return (@refused planning "a stage pads an array of which another one reads or writes tiles of an odd number of rows"; false)
    reloads = padding_reloads(plans, places, 1:TILE_BUFFERS)
    isempty(reloads) || return (@refused planning "the host pads an array between two launches: $(reload_reason(plans, first(reloads)))"; false)
    return true
end

"""
    TilePlan

The plan of a launch of tile kernels: the `TileLaunch` it runs, the
arrays that the host packs weights into before it does (see
[`PackedWeights`](@ref)), and the lock that the task that runs it holds.
"""
struct TilePlan
    lock::ReentrantLock
    launch::TileLaunch
    packed::Vector{NPUArray}
end

# The bytes of stack that a core is to have on a shared design, whose code of several functions
# keeps more there than that of one launch: 4032 for the example with weights in low precision.
const SHARED_STACK = 4608

"""
    shared_tile_design(runs, base; options, compiling) -> SharedDesign

The [`IRON.SharedDesign`](@ref) of tile kernels for the statements `runs` that
a dry run recorded, with the kernels of `base` first: one design of the
kernels of all their launches that tile kernels run (see `draft` of [`Planning`](@ref)). The
tiles are made smaller until the cores have room for those of all kernels and the stack. It
is compiled here unless `compiling` is `nothing`; code that is too much for a
core is an error.
"""
function shared_tile_design(runs::Vector{Vector{Statement}}, base::Union{Nothing, SharedDesign}; options::PlanOptions, compiling)
    kept = base === nothing ? Pair{TileKernel, Vector{KernelSource}}[] : base.tiles.sources
    tried = UInt[]
    for index in eachindex(OWN_TILE_LIMITS)
        kernels = TileKernel[]
        sources = Dict{UInt, Vector{KernelSource}}()
        planning = Planning(; options, draft = index, sources)
        for statements in runs, launch in (@lock PLANS_LOCK launches_of(planning, statements))
            append!(kernels, TileKernel[s.kernel for s in launch.tiles.stages])
        end
        isempty(kernels) && isempty(kept) && error("IRON: the dry run recorded no matrix product and no convolution")
        # Two functions with the same code are one kernel until one of them changes.
        found = copy(kept)
        for kernel in unique!(kernel_identity, kernels)
            made = get(() -> KernelSource[], sources, kernel_identity(kernel))
            known = findfirst(((other, _),) -> kernel_identity(other) == kernel_identity(kernel), found)
            known === nothing ? push!(found, kernel => made) : (found[known] = kernel => unique(source_key, [last(found[known]); made]))
        end
        shared = SharedTiles(found)
        last_choice = index == length(OWN_TILE_LIMITS)
        # The same kernels as those of the choice before, which did not fit.
        ids = map(kernel_identity, shared.design)
        (ids == tried && !last_choice) && continue
        tried = ids
        design = fitted_design(shared.design; options = options.tiles)
        last_choice && or_throw(design)
        (design isa Unfit || (design.most_stack < SHARED_STACK && !last_choice)) && continue
        try
            # A function in place of the build is for tests of what a build throws.
            compiling === nothing || (compiling isa Function ? compiling(shared.design) : built_tile_design(shared.design; options = options.tiles, small = true))
        catch e
            e isa ProgramOverflow && throw(unfit_error(shared.design, e))
            e isa StackShortfall || rethrow()
            last_choice && throw(unfit_error(shared.design, e))
            continue
        end
        id = Threads.atomic_add!(SHARED_DESIGNS, 1) + 1
        return SharedDesign(id, shared)
    end
    return error("unreachable")
end

# What a plan of the launch `run` on `arrays` is kept under: a plan is one
# launch of a design (see `stages_key`), so what tells two launches of a
# design apart tells their plans apart. The options are in it as a whole, so that
# none is forgotten, with the columns that `run` is made for.
function plan_key(planning, run::TileRun, arrays::Vector{NPUArray})
    shared = planning.shared
    return (
        :tiles, map(s -> kernel_identity(s.kernel), run.stages), stages_key(run.stages, arrays),
        map(p -> p isa PackedWeights ? p.kernel : p, run.packed), with_tiles(planning; columns = run.cols).options,
        shared === nothing ? nothing : map(kernel_identity, shared.design),
    )
end

# The plan of the launch `run` on `arrays`, or `nothing` if its kernels
# turned out not to fit a core, by their code or by the stack it needs: the
# stages are not this launch after all, which `kernels_fit` says from then on.
function tile_plan(planning, run::TileRun, arrays::Vector{NPUArray})
    stages = run.stages
    shared = planning.shared
    planning = with_tiles(planning; columns = run.cols)
    options = planning.options.tiles
    return once!(PLANS, plan_key(planning, run, arrays); keep = !isnothing) do
        kernels = unique(kernel_identity, TileKernel[s.kernel for s in stages])
        design = try
            if shared === nothing
                rows = over_rows(kernels, options) &&
                    rows_pay(
                    map(s -> s.grid, stages), map(s -> own_bytes(s.kernel, map(b -> size(arrays[b]), s.arrays)), stages),
                    shared_weight(design_streams(kernels)), options.columns,
                )
                built_tile_design(
                    kernels; options, rows,
                    (rows || asks_borders(kernels, options) ? stages_memory(kernels, stages, arrays, options) : (;))...,
                )
            else
                compiled_tile_design(shared.design; options)
            end
        catch e
            # The stages are made again: of kernels that are too much code
            # together, in launches of fewer, and of one, with other tiles.
            # On a shared design, the code of a function that was defined again is
            # too much for it, which other tiles of this launch do not change.
            (shared === nothing && (e isa ProgramOverflow || e isa StackShortfall)) || rethrow()
            @debug "IRON: these tile kernels do not fit a core, so their stages are made again" exception = e
            UNFIT_BUILDS[sort!(map(kernel_identity, kernels))] = e isa ProgramOverflow ? :code : :stack
            # What was found with the kernels as they seemed to fit.
            empty!(PASSES_APART)
            return nothing
        end
        packed = NPUArray[packed_array(p) for p in run.packed]
        TilePlan(ReentrantLock(), new_launch(stages, NPUArray[arrays; packed], design; options, whole_stores = true), packed)
    end
end

# The array of a launch's own for what is packed, or for no use.
function packed_array(p::Union{PackedWeights, UnusedArgument})
    T, dims = packed_shape(p)
    return fill!(NPUArray{T}(undef, dims...), zero(T))
end
packed_shape(p::PackedWeights) = (BFloat16, (16, weight_columns(p.kernel)))
packed_shape(p::UnusedArgument) = (p.type, p.size)

# Pack the weights of the launch `run` into the arrays `packed` of its plan,
# from the `arrays` and the `numbers` of the launch.
function pack_weights!(packed::Vector{NPUArray}, run::TileRun, arrays::Vector{NPUArray}, numbers::Vector{Any})
    for (p, columns) in zip(run.packed, packed)
        p isa PackedWeights || continue
        w = arrays[p.w]
        host_read!(w)
        values = map(p.arguments) do q
            q < 0 && return numbers[-q]
            host_read!(arrays[q])
            elements(arrays[q])
        end
        # The plan's buffer, swapped for its spare if a launch still reads it.
        rotate!(columns)
        host_write!(columns)
        pack_conv_weights!(columns.data, elements(w), values, p.kernel; p.flipped)
        host_wrote!(columns)
    end
    return nothing
end
