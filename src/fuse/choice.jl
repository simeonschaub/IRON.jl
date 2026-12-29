# The choice of the kernels of a stage: of the forms that fit a core, the one
# that takes the least time, for products, sums of products, convolutions and
# passes over columns.

# Whether the cores of one design have room for `kernels`: for their tiles,
# and for their code and stack as far as a build has shown.
function kernels_fit(planning, kernels::TileKernel...)
    ids = sort!(unique!(UInt[kernel.id for kernel in kernels]))
    (code_overflows(kernels...) || get(UNFIT_BUILDS, ids, nothing) === :stack) && return false
    return planned_fit(planning, TileKernel[kernels...]) isa TileDesign
end

# The design of `kernels` as the estimates of a launch read it, in any order of
# the kernels, or why it does not fit a core: a launch that is tried has it
# looked at several times.
function planned_fit(planning, kernels::Vector{TileKernel})
    ids = sort!(unique!(UInt[kernel.id for kernel in kernels]))
    options = planning.options.tiles
    return get!(() -> fitted_design(unique(kernel_identity, kernels); options), PLANNED_DESIGNS, (ids, over_rows(kernels, options), options.columns))
end
planned_design(planning, kernels::Vector{TileKernel}) = or_throw(planned_fit(planning, kernels))::TileDesign
const PLANNED_DESIGNS = session_cache(Tuple{Vector{UInt}, Bool, Int}, Union{TileDesign, Unfit}; lock = TILE_KERNELS_LOCK)

# The kernels, by `id`, that a build found not to fit a core together, and what
# they lack: `:code`, too much of it for the program memory of a core, or
# `:stack`, more than their tiles leave, which smaller tiles may. That is known
# only once `aiecc` has linked the cores; the on-disk cache keeps it (see
# `compile`), so a later session finds it out without a build, at the same launch.
const UNFIT_BUILDS = session_cache(Vector{UInt}, Symbol; lock = TILE_KERNELS_LOCK)

# Whether a build found the code of `kernels`, or of some of them, to be too
# much for a core.
function code_overflows(kernels::TileKernel...)
    ids = UInt[kernel.id for kernel in kernels]
    return @lock UNFIT_BUILDS any(((known, lacks),) -> lacks === :code && issubset(known, ids), UNFIT_BUILDS.entries)
end

# Whether elements of `T` are more bits than the cores compute with.
wide_result(@nospecialize(T)) = T isa DataType && isbitstype(T) && sizeof(T) > 4

# An error if the cores of one design have no room for `kernels`.
function check_fit(planning, kernels::Vector{TileKernel})
    kernels_fit(planning, kernels...) && return nothing
    planned_design(planning, kernels)
    throw(KernelError("a build found that a core has no room for the code or the stack of the kernels"))
end

# What a core lacks to hold `kernels` in one design, or `nothing` if it has
# room for them.
function fit_problem(planning, kernels::TileKernel...)
    fit = planned_fit(planning, TileKernel[kernels...])
    return fit isa Unfit ? fit : nothing
end

# Of the `problems` of several designs, that of the one that needs the fewest bytes.
least_problem(problems::Vector{Unfit}) =
    isempty(problems) ? nothing : argmin(p -> p.room === nothing ? typemax(Int) : needed_bytes(p.room), problems)

# Why tile kernels do not compute a product of `M` rows whose function is one
# of whole columns that take a pass of their own: a core holds whole columns
# of the result for the pass, in two objects of a stream and in a tile, next
# to what the kernel of the product needs. `problem` is what the design that
# came closest lacks.
function long_columns(M::Int, problem::Union{Nothing, Unfit})
    return "its function is one of whole columns of $M rows, which a pass over the columns of the product computes, \
        and a core has no room for $(problem === nothing ? "the kernels of the product and of that pass" : "them: $(problem.why)"). \
        Compute the product with `@fuse`, and the function of its columns on the host; \
        a product of fewer rows, and in some cases one of fewer terms, leaves room for the pass"
end

"""
    fused_stages(planning, read, limit = typemax(Int), common = nothing; alone = true) -> Union{Nothing, Vector{FusedStage}}

The stage `read` (a [`StageRead`](@ref)) as calls of tile kernels, one after the other,
or `nothing` if there are no tile kernels for it. Most stages are one call; a
function of columns of more rows than a tile of the product holds is a second
one, over the columns of what the first stores (see
[`fused_column_pass!`](@ref)). The tiles that a core loads on its own stream
have at most `limit` bytes: the smaller they are, the more kernels a design
has room for (see [`fused_launch`](@ref)). `common` and `alone` are those of
[`dense_forms`](@ref).
"""
function fused_stages(planning, read::StageRead, limit::Int = typemax(Int), common = nothing; alone::Bool = true)
    info = read.info
    wide_result(info.out) && error(
        "IRON: a stage stores elements of `$(latest_string(info.out))`, and the cores compute with at most 32 bits. \
        A number written as `0.1` is a `Float64` and makes the result one: write `0.1f0`, or convert in \
        the expression, as in `Float32.(...)`"
    )
    info.producer === :conv && return fused_convolution(planning, info, read.types, limit; alone)
    info.producer === :matmul || return @refused planning "it is no matrix product and no convolution"
    TA, TB = info.operands
    types = read.types
    all(v -> v <: Arr{<:Any, 2}, (types.a, types.b, types.dest)) ||
        return @refused planning "the factors and the result of a product are matrices, and here one is a vector"
    A = TA === Int8 ? Int32 : BFloat16
    numbers = TA === Int8 ? Int32 : Union{BFloat16, Float32}
    all(v -> v <: Union{Arr{A, 1}, Arr{A, 2}, numbers}, types.arguments) || return @refused(
        planning,
        "its function takes $(join(("`$(latest_string(v <: Arr ? Array{array_eltype(v), v.parameters[2]} : v))`" for v in types.arguments if !(v <: Union{Arr{A, 1}, Arr{A, 2}, numbers})), ", ")), \
        and next to a product of `$TA` the function takes vectors of `$A` along the rows and numbers of `$(TA === Int8 ? "Int32" : "BFloat16` or `Float32")`"
    )
    f = info.fused
    template_applies(f) || return @refused planning "its function does more than compute elements and reduce whole columns"
    if planning.draft !== nothing || planning.shared !== nothing
        shared = fused_shared(planning, info, types, limit)
        shared === nothing || return shared
    end
    isempty(info.more) || return fused_sum(planning, info, types, limit, common)
    M, K, N = info.size
    check_column_bytes(info.out, M, "rows")
    is_grouped(TA) || check_column_bytes(TA, M, "rows")
    is_grouped(TB) || check_column_bytes(TB, K, "columns of its first factor")
    passes = Any[nothing]
    apart = apart_pass(planning, read)
    if column_rows(f) > (is_grouped(TA) ? BAND_ROWS : TALL_ROWS)
        # The columns are too long for a tile of the product: the cores that
        # compute it apply what the function does to single elements, and the
        # rest is a pass over the columns of that.
        info.out === Float32 || return @refused(
            planning,
            "its function is one of whole columns of $(column_rows(f)) rows, more than a tile of the product holds \
            ($(is_grouped(TA) ? BAND_ROWS : TALL_ROWS)), and such a result is stored as `Float32`, not as `$(info.out)`: \
            store it into an array of `Float32`, and convert that in a stage of its own"
        )
        split = split_columns(f)
        split isa String &&
            return @refused planning "its function of whole columns of $(column_rows(f)) rows is not one that a pass over the columns computes: $split"
        f, columns = split
        if apart
            # A launch of its own: the pass with the most columns in a tile that
            # still has a grid point for every core.
            passes = column_passes(planning, columns, M, N, typemax(Int))
            isempty(passes) && return @refused planning longest_columns(planning, columns, M)
            passes = Any[passes[something(findfirst(pass -> prod(pass.grid) >= CORE_ROWS * tile_columns(planning), passes), length(passes))]]
        else
            passes = common !== nothing && last(common) === true ? spread_passes(planning, columns, M, N, limit) : column_passes(planning, columns, M, N, limit)
            isempty(passes) && return @refused planning long_columns(M, pass_problem(planning, columns, M))
        end
    end
    product = product_stage(info, types, f)
    K = product.size[2]
    forms = product_forms(planning, product, limit, common; alone)
    # Where reasons are asked for: what the cores lack for a product with its pass.
    problems = Unfit[]
    choices = StageChoice[
        StageChoice(() -> product_calls(planning, product, form, pass, apart, problems); seconds = choice_time(planning, product, form, apart ? nothing : pass))
            for pass in passes for form in forms
    ]
    tried = reasons_given(planning)
    calls = picked_calls(planning, choices; apart)
    calls === nothing || return calls
    return @refused planning first(passes) === nothing ?
        "no kernel for the $M x $K x $N product of `$TA` and `$TB` compiles and fits a core$(first_reason(planning, tried))" :
        long_columns(M, least_problem(problems))
end

"""
    ProductStage

What a stage of one product is to the choice of its kernel, taken from its
[`StageRead`](@ref) once (see [`product_stage`](@ref)): the element types of the factors
(`operands`) and of the result (`out`), the `size` as `(M, K, N)` with the `K`
that is transferred, the function `f` of the kernel, whether the first factor
is stored `turned`, the types of the `arrays` and of the `arguments` of the
function as a kernel takes them, the `roles` of the arrays, the `sizes` of all
of them, and whether arrays of the function are `beside` the weights on their
stream. The forms that compute it ([`product_forms`](@ref)) and the call of a
kernel for one of them ([`product_call`](@ref)) need nothing else, so all the
forms of a stage can be compared by what they give.
"""
struct ProductStage
    operands::Tuple{Any, Any}
    out::Any
    size::NTuple{3, Int}
    f::Any
    turned::Bool
    arrays::Vector{Any}
    arguments::Vector{Any}
    roles::Vector{Any}
    sizes::Dict{Any, Dims}
    beside::Bool
end

# The type of an argument of a kernel: an array is loaded in tiles, and a number is
# sent as a `Float32` (see `sent_number`).
tile_type(v) = v <: Arr ? TileArray{array_eltype(v), v.parameters[2]} : Float32

# Add to `sizes` those of the arrays among the `arguments` of a function of `M` rows.
function argument_sizes!(sizes::Dict{Any, Dims}, arguments, M::Int)
    for (q, v) in enumerate(arguments)
        v <: Arr && (sizes[q] = v <: Arr{<:Any, 1} ? (M,) : (M, 1))
    end
    return sizes
end

# Add the factors of the terms of the stage `info` as a kernel takes them: their
# types to `operands`, their `roles` and their `sizes`. After each term
# `term_added()` adds what the kernel takes between them.
function term_operands!(term_added, operands::Vector{Any}, roles::Vector{Any}, sizes::Dict{Any, Dims}, info::StageInfo)
    M, K, N = info.size[1:3]
    TA, TB = info.operands
    for (t, Kt) in enumerate((K, info.terms...))
        for (T, dims, role) in ((TA, (M, Kt), t == 1 ? :a : :more => 2 * t - 3), (TB, (Kt, N), t == 1 ? :b : :more => 2 * t - 2))
            sizes[role] = operand_size(T, dims)
            argument, given = operand_argument(T, dims, role)
            push!(operands, argument)
            append!(roles, given)
        end
        term_added()
    end
    return nothing
end

"""
    product_stage(info, types, f) -> ProductStage

The stage of one product with the `info` and the `types` of a
[`StageRead`](@ref), for the function `f` that its kernel applies: `info.fused`,
or what that does to single elements where a pass over the columns does the
rest.
"""
function product_stage(info::StageInfo, types, f)
    TA, TB = info.operands
    M, K, N = info.size
    weights, weight_roles = operand_argument(TA, (M, K), :a; info.turned)
    columns, column_roles = operand_argument(TB, (K, N), :b)
    arrays = Any[tile_type(types.dest), weights, columns]
    arguments = Any[tile_type(v) for v in types.arguments]
    sizes = Dict{Any, Dims}(:dest => (M, N), :a => info.turned ? (K, M) : operand_size(TA, (M, K)), :b => operand_size(TB, (K, N)))
    argument_sizes!(sizes, types.arguments, M)
    # Arrays of a row or a number for every row are on the stream of the weights.
    beside = any(v -> v <: Arr, types.arguments)
    # A transfer of the host moves whole 32-bit words, columns of `x` of an even
    # number of elements: an odd number of them is padded.
    TA === TB === BFloat16 && (K += isodd(K))
    return ProductStage((TA, TB), info.out, (M, K, N), f, info.turned, arrays, arguments, Any[:dest, weight_roles..., column_roles...], sizes, beside)
end

"""
    product_forms(planning, product, limit, common = nothing; alone = true) -> Vector

The forms of tile kernels for `product`, in the order in which they are tried
(see [`dense_forms`](@ref) and [`typed_forms`](@ref), whose arguments `limit`,
`common` and `alone` are).
"""
function product_forms(planning, product::ProductStage, limit::Int, common = nothing; alone::Bool = true)
    (TA, TB), (M, K, N), f = product.operands, product.size, product.f
    forms = TA === TB === BFloat16 ? dense_forms(planning, M, K, N, f, limit, common; alone, out = sizeof(product.out)) :
        typed_forms(planning, TA, TB, M, K, N, f, limit, common; out = sizeof(product.out), product.beside, product.turned)
    # The results of a shared design's kernels are whole objects of their
    # stream (see `out_object_bytes`): a tile of results of `Float32` has no
    # more bytes than one of the `BFloat16` results of the tallest bands, with
    # fewer rows or, of weights in groups of rows, fewer columns.
    if planning.draft !== nothing && sizeof(product.out) > sizeof(BFloat16) && !has_reductions(f)
        filter!(form -> form.tm * form.tn * sizeof(product.out) <= 64 * draft_columns(N) * sizeof(BFloat16), forms)
    end
    forced = findfirst(form -> !whole_groups(form, TB), forms)
    forced === nothing || throw(
        KernelError("the groups of `$(forms[forced])` have $(forms[forced].tn) columns, which are not whole tiles of the columns that a core loads at a time")
    )
    return forms
end

# The calls of the kernels that compute `product` in the `form` and then the `pass` over its columns,
# if there is one, in one launch or `apart`: `nothing` where a core has no room for them. What it lacks
# for the two is added to the `problems`.
function product_calls(planning, product::ProductStage, form, pass, apart::Bool, problems::Vector{Unfit})
    call = product_call(planning, product, form)
    call === nothing && return nothing
    pass === nothing && return FusedStage[call]
    (apart || launch_takes(planning, call.kernel, pass.kernel)) && return FusedStage[call, pass]
    if planning.reasons !== nothing && planning.shared === nothing
        problem = fit_problem(planning, call.kernel, pass.kernel)
        problem === nothing || push!(problems, problem)
    end
    return nothing
end

# The estimate that a `form` of `product` is chosen by, with a `pass` over its columns in the same launch if
# there is one.
function choice_time(planning, product::ProductStage, form, pass)
    (TA, TB), (M, K, N) = product.operands, product.size
    pass === nothing || return padded_time(planning, product, pass, form)
    return dense_time(planning, form, M, K, N, TA, TB; out = sizeof(product.out), sums = product.f === nothing, product.beside, product.turned)
end

# That estimate where `pass` shares the launch. The product and the pass store tiles of `Float32` on one stream, in
# objects of the larger of the two: the smaller tiles are padded to it, which
# the stream moves like the tiles.
function padded_time(planning, product::ProductStage, pass, form)
    (TA, TB), (M, K, N), f = product.operands, product.size, product.f
    stored = form.tm * form.tn * sizeof(Float32)
    passed = prod(only(q for q in pass.kernel.argtypes.parameters if q <: Constant).parameters[2]) * sizeof(Float32)
    object = max(stored, passed)
    padding = cld(M, form.tm) * cld(N, form.tn) * (object - stored) + prod(pass.grid) * (object - passed)
    if length(pass.grid) == 2
        # Over rows, the pass loads its columns on the stream of `x`.
        xs = form.Kp * loaded_columns(form.tn, form.Kp) * sizeof(BFloat16)
        padding += cld(M, form.tm) * dense_parts(form, K) * cld(N * form.Kp * sizeof(BFloat16), xs) * max(0, passed - xs)
    end
    return dense_time(planning, form, M, K, N, TA, TB; out = sizeof(product.out), sums = f === nothing, product.beside, product.turned) + padding / (STREAM_RATE * sizeof(BFloat16))
end

"""
    product_call(planning, product, form) -> Union{Nothing, FusedStage}

The call of the tile kernel that computes `product` in the `form`, with its
estimates, or `nothing` where the form does not take the product, no kernel
compiles for it, or a core has no room for the kernel.
"""
function product_call(planning, product::ProductStage, form)
    (TA, TB), (M, K, N), f = product.operands, product.size, product.f
    parts = dense_parts(form, K)
    # Parts of `Int8` that overlap have the same rows in common everywhere,
    # which the kernel takes from its tiles.
    TB === Int8 && form.step != form.Kp && (K - form.Kp) % form.step != 0 && return nothing
    # These templates multiply a part of such a tile, which is contiguous only as it is stored.
    product.turned && form.step != form.Kp && form.kind in (:columns, :bands) && return nothing
    # The numbers of the launch that the kernel takes: the parts of its
    # weights, or over bands the tiles of columns of a core, or both.
    groups = cld(N, CORE_ROWS * form.tn)
    counts = form.kind === :spread ? [parts, cld(N, CORE_ROWS * tile_columns(planning) * form.tn)] : form.kind === :groups ? [parts, groups] : parts > 1 ? [parts] : form.kind !== :columns ? [groups] : Int[]
    # A kernel over bands is one for results of any number of rows, and
    # so is the one over tiles of columns of a function without arrays
    # (see `fused_columns!`): their `M` is 0.
    whole = form.kind === :columns && (parts > 1 || product.beside)
    Mp = whole ? cld(M, form.tm) * form.tm : form.kind in (:groups, :spread) && form.step != form.Kp ? form.step : 0
    steps = (parts > 1 && form.kind in (:columns, :bands)) ? (form.step,) : form.hold > 0 ? (form.hold,) : form.kind === :spread ? spread_tail(tile_columns(planning)) : ()
    tiles = typeof(Constant((form.tm, form.tn, form.Kp, Mp, steps...)))
    results = results_type(dense_template(form, K), TA, product.out, f)
    types = Any[product.arrays..., map(_ -> Int, counts)..., tiles, Type{results}, product.arguments...]
    kernel = launch_kernel(planning, flat_template(dense_template(form, K), types)..., f)
    kernel === nothing && return nothing
    roles = Any[product.roles..., map(RegionIR.Literal, counts)...]
    seconds(strips) = map(rows -> dense_time(planning, form, M, K, N, TA, TB; rows, out = sizeof(product.out), sums = f === nothing, strips, product.beside, product.turned), (false, true))
    return FusedStage(
        kernel, dense_grid(form, M, N, tile_columns(planning)), append!(roles, eachindex(product.arguments)), product.sizes;
        seconds = seconds(true), apart = seconds(false),
    )
end

# Throws where the columns of a matrix of `n` rows of `T` are further apart
# than a transfer of the host steps from one to the next: a product with such a
# factor or result has too many `what`.
function check_column_bytes(::Type{T}, n::Int, what::String) where {T}
    most = 4 * SHIM_DMA.max_stride ÷ sizeof(T)
    n <= most || error("IRON: a product with a matrix of `$T` can have at most $most $what, got $n; multiply in several parts")
    return nothing
end

# The most tiles of columns that a core holds the sums of for a stage of a shared design.
const HELD_COLUMN_TILES = 8

# The parts of `K` columns of weights of `TA` in tiles of `Kp`, for an `x` of `TB`, or `nothing`
# if the parts have to be whole and are not.
shared_parts(::Type{TA}, ::Type{TB}, K::Int, Kp::Int) where {TA, TB} =
    K % Kp == 0 ? K ÷ Kp : TA === TB === BFloat16 ? nothing : cld(K, Kp)

# The stage `info` of a product or a sum of products, with the types `outer` of its
# arrays (see `StageRead`), as a call of [`fused_shared!`](@ref): the kernel of a shared
# design for it, or one that a shared design is to have. `nothing` where that template
# does not take it. The first of the tiles of `shared_tiles` whose call passes is taken.
function fused_shared(planning, info::StageInfo, outer, limit::Int)
    (has_reductions(info.fused) || info.turned) && return nothing
    # Bands of groups of rows are stored whole only if the rows are whole bands.
    (is_grouped(info.operands[1]) && info.size[1] % BAND_ROWS != 0) && return nothing
    shared = shared_stage(info, outer)
    return picked_calls(planning, one_call_choices(tiles -> shared_call(planning, shared, tiles), shared_tiles(planning, shared, limit)))
end

# What the choice of a kernel of [`fused_shared!`](@ref) needs of the stage `info`
# with the types `outer`: the columns `Ks` of the weights of its terms, the types of the
# `operands` and of the `arguments` as the kernel takes them, the `roles` of what it
# takes, with `nothing` where a call puts a number (at 2, 3 and `counted`), and the
# `sizes` of its arrays.
function shared_stage(info::StageInfo, outer)
    M, K, N = info.size[1:3]
    TA, TB = info.operands
    plain = TA === TB === BFloat16
    # Columns of `x` of an odd number of elements are padded (see `fused_stages`).
    Ks = map(Kt -> plain ? Kt + isodd(Kt) : Kt, (K, info.terms...))
    operands, roles = Any[], Any[:dest, nothing, nothing]
    sizes = Dict{Any, Dims}(:dest => (M, N))
    counted = Int[]
    term_operands!(operands, roles, sizes, info) do
        push!(operands, Int)
        push!(counted, length(push!(roles, nothing)))
    end
    argument_sizes!(sizes, outer.arguments, M)
    return (; info, Ks, operands, roles, sizes, counted, dest = tile_type(outer.dest), arguments = Any[tile_type(v) for v in outer.arguments])
end

# The tiles that a kernel of [`fused_shared!`](@ref) is tried with for the stage
# `shared` (see `shared_stage`), in the order they are tried: those of the kernels of
# the shared design of the scope, or else what a design is drafted with.
function shared_tiles(planning, shared, limit::Int)
    design = planning.shared
    design === nothing || return Any[kernel_tiles(kernel) for kernel in design.kernels if written_kernel(kernel.f) === fused_shared!]
    info = shared.info
    return draft_tiles(info.operands..., info.size[1], shared.Ks, info.size[3], info.fused, info.out, limit)
end

# The call of the kernel of [`fused_shared!`](@ref) with `tiles` for the stage `shared`
# (see `shared_stage`): `nothing` where these tiles do not take the stage, no kernel
# compiles, or the launch has no room for it.
function shared_call(planning, shared, tiles)
    info = shared.info
    M, N = info.size[1], info.size[3]
    TA, TB = info.operands
    tm, tn, held, forms, _ = tiles
    length(forms) == length(shared.Ks) || return nothing
    parts = map((Kt, Kp) -> shared_parts(TA, TB, Kt, Kp), shared.Ks, forms)
    (any(isnothing, parts) || !(tm == 16 || tm < M + 16)) && return nothing
    types = Any[shared.dest, Int, Int, typeof(Constant(tiles)), Type{info.out}, shared.operands..., shared.arguments...]
    kernel = launch_kernel(planning, flat_template(fused_shared!, types)..., info.fused)
    kernel === nothing && return nothing
    design = planning.shared
    stage = design === nothing ? nothing : design.stages[kernel_identity(kernel)]
    over_bands, wide = design === nothing ? (true, 1) :
        shared_place(tiles, M, sum(parts .* forms), N; bands_only = over_rows(design.design, planning.options.tiles), cols = tile_columns(planning))
    placed = stage === nothing ? kernel : placed_kernel(stage.source, (over_bands, CORE_ROWS * wide))
    placed === nothing && return nothing
    rows, groups = cld(M, tm), cld(N, CORE_ROWS * tn * wide)
    roles, sizes = copy(shared.roles), copy(shared.sizes)
    roles[2:3] = Any[RegionIR.Literal(n) for n in (over_bands ? groups : rows, wide)]
    roles[shared.counted] = Any[RegionIR.Literal(n) for n in parts]
    append!(roles, function_roles!(sizes, stage, length(shared.arguments), M))
    return FusedStage(placed, (CORE_ROWS, over_bands ? rows : groups), roles, sizes)
end

# Where the tiles of `fused_shared!` are for `M` rows, `K` columns of weights in all terms and `N`
# columns, as its `(over_bands, wide)`: the place that takes the least time for the products and
# for what is sent to a column of the array, the weights of a band on one stream and `x` for each
# core on the other. A design over rows sends the cores of a row the same `x`, so that its
# stages are over bands only.
function shared_place((tm, tn, held, _, _), M::Int, K::Int, N::Int; bands_only::Bool, cols::Int)
    rows = cld(M, tm)
    places = Tuple{Float64, Tuple{Bool, Int}}[]
    # The most tiles for a core first: of places that take as long, that is the fewest transfers.
    for wide in Iterators.reverse(filter(ispow2, 1:held))
        groups = cld(N, CORE_ROWS * tn * wide)
        # A core has several tiles only where that computes no more columns past the last one.
        wide == 1 || groups * wide == cld(N, CORE_ROWS * tn) || continue
        sent = max(tm, CORE_ROWS * tn * wide) / STREAM_RATE
        time = max(sent * K, product_time(tm, tn * wide, K)) + ROUND_TIME
        push!(places, (cld(rows, cols) * groups * time, (true, wide)))
        bands_only || push!(places, (rows * cld(groups, cols) * time, (false, wide)))
    end
    return last(argmin(first, places))
end

# The tiles of `fused_shared!` to try for a stage whose terms have `Ks` columns of weights:
# those that stages of most sizes have in common. Parts are whole tiles for 64 rows.
function draft_tiles(::Type{TA}, ::Type{TB}, M::Int, Ks::Tuple, N::Int, f, ::Type{O}, limit::Int) where {TA, TB, O}
    tried = Any[]
    plain = TA === TB === BFloat16
    unit = column_unit(TB)
    tn = cld(draft_columns(N), unit) * unit
    heights = plain ? filter(tm -> tm == 16 || tm < M + 16, (64, 32, 16)) : typed_heights(TA, M, f)
    held = clamp(limit ÷ 512, 1, HELD_COLUMN_TILES)
    for tm in heights
        # Results of `Float32` have no more bytes a tile than those of `BFloat16` (see `fused_stages`).
        wide = tm * tn * sizeof(O) > BAND_ROWS * tn * sizeof(BFloat16) && O === Float32
        columns = !wide ? tn : is_grouped(TA) ? max(tn ÷ 2, 1) : continue
        columns % unit == 0 || continue
        forms = map(Ks) do K
            most = min(WEIGHT_TILE_ELEMENTS ÷ BAND_ROWS, limit ÷ (sizeof(TB === Int8 ? Int8 : BFloat16) * columns))
            parts = plain ? [d for d in 2:2:min(most, K) if K % d == 0 && (d >= 16 || d == K)] :
                [d for d in typed_parts(TA, TB, K, tm) if d <= most && whole_runs(TB, d * columns)]
            isempty(parts) ? nothing : maximum(parts)
        end
        any(isnothing, forms) || push!(tried, (tm, columns, held, forms, (true, CORE_ROWS)))
    end
    return tried
end

# The columns of the parts of the weights of a sum whose terms have `Ks`
# columns of weights, all even, in tiles of `tm` rows, and how far apart the
# parts of each term are (see `part_step`); `nothing` if there are none. The
# parts are those of the widest term alone (see `part_columns`), or, where a
# narrower term has no step for these, of the most columns that a core holds
# for which every term has one: along 784 and 512, parts of 392 columns leave
# the second without one, and parts of 512 are two of the first.
function sum_parts(tm::Int, Ks)
    most = WEIGHT_TILE_ELEMENTS ÷ tm
    widest = part_columns(tm, maximum(Ks))
    for Kp in Iterators.flatten((widest === nothing ? () : (widest,), (most - isodd(most)):-2:16))
        steps = [Kt <= Kp ? Kt : part_step(Kt, Kp) for Kt in Ks]
        all(!isnothing, steps) && return Kp, steps
    end
    return nothing
end

# The stage `info` that is a sum of products, with the types `outer` of its
# arrays (see `StageRead`), as a call of [`fused_sum_columns!`](@ref): see
# `fused_stages`. The first of the tiles of `sum_forms` whose call passes is
# taken.
function fused_sum(planning, info::StageInfo, outer, limit::Int, common)
    f = info.fused
    # Tiles in common with other stages, and a pass over long columns, are
    # those of single products.
    common === nothing || return @refused planning "a sum of products has no tiles in common with other stages"
    column_rows(f) <= TALL_ROWS || return @refused(
        planning,
        "the function of a sum of products is one of whole columns of $(column_rows(f)) rows, and a tile holds at most $TALL_ROWS"
    )
    all(v -> v <: Arr{<:Any, 2}, outer.more) || return @refused planning "the factors of a sum of products are matrices, and here one is a vector"
    TA = first(info.operands)
    (is_grouped(TA) && column_rows(f) > BAND_ROWS) && return @refused(
        planning,
        "the function of a sum of products of `$TA` is one of whole columns of $(column_rows(f)) rows, and a tile of those holds at most $BAND_ROWS"
    )
    summed = sum_stage(info, outer)
    tried = reasons_given(planning)
    calls = picked_calls(planning, one_call_choices(tiles -> sum_call(planning, summed, tiles), sum_forms(planning, summed, limit)))
    calls === nothing || return calls
    M, Ks = info.size[1], (info.size[2], info.terms...)
    return @refused planning "no kernel for the sum of $(length(Ks)) products of $M rows and $(join(Ks, ", ")) terms compiles and fits a core$(first_reason(planning, tried))"
end

# What the choice of a kernel of [`fused_sum_columns!`](@ref) needs of the
# stage `info` with the types `outer`: the columns `Ks` of the weights of its
# terms, the types of the `operands` and of the `arguments` as the kernel takes
# them, the `roles` of what it takes, and the `sizes` of its arrays.
function sum_stage(info::StageInfo, outer)
    M, K, N = info.size[1:3]
    operands, roles = Any[], Any[:dest]
    sizes = Dict{Any, Dims}(:dest => (M, N))
    term_operands!(() -> nothing, operands, roles, sizes, info)
    append!(roles, eachindex(outer.arguments))
    argument_sizes!(sizes, outer.arguments, M)
    return (; info, Ks = (K, info.terms...), operands, roles, sizes, dest = tile_type(outer.dest), arguments = Any[tile_type(v) for v in outer.arguments])
end

# The tiles that a kernel of [`fused_sum_columns!`](@ref) is tried with for
# the stage `summed` (see `sum_stage`), `(tm, tn, forms)` each, in the order
# they are tried: those of the kernels of the shared design of the scope, or
# else what a core may hold. The tiles of weights of all terms have the rows
# that the function needs and the most columns that a core holds of the widest
# weights, or all their own if those are fewer.
function sum_forms(planning, summed, limit::Int)
    info, Ks = summed.info, summed.Ks
    M, N = info.size[1], info.size[3]
    TA, TB = info.operands
    f = info.fused
    tried = Tuple{Int, Int, Any}[]
    shared = planning.shared
    if shared !== nothing
        for kernel in shared.kernels
            written_kernel(kernel.f) === fused_sum_columns! || continue
            tm, tn, Mp, forms = kernel_tiles(kernel)
            (Mp == cld(M, tm) * tm && length(forms) == length(Ks)) && push!(tried, (tm, tn, forms))
        end
        return tried
    end
    if TA === TB === BFloat16
        # Columns of `x` of an odd number of elements are padded (see `fused_stages`).
        wide = map(Kt -> Kt + isodd(Kt), Ks)
        heights = has_reductions(f) ? (cld(column_rows(f), 16) * 16,) : filter(tm -> tm == 16 || tm < M + 16, (64, 32, 16))
        for tm in heights
            found = sum_parts(tm, wide)
            found === nothing && continue
            Kp, steps = found
            forms = Tuple((min(Kt, Kp), step, Kt <= Kp ? 1 : (Kt - Kp) ÷ step + 1) for (Kt, step) in zip(wide, steps))
            tn = most_columns(planning, N)
            while tn >= 1
                min(maximum(wide), Kp) * tn * sizeof(BFloat16) <= limit && push!(tried, (tm, tn, forms))
                tn ÷= 2
            end
        end
    else
        for tm in typed_heights(TA, M, f)
            forms = Tuple((Kp, Kp, cld(Kt, Kp)) for Kt in Ks for Kp in (maximum(typed_parts(TA, TB, Kt, tm)),))
            for tn in typed_widths(planning, TB, N)
                all(form -> whole_runs(TB, form[1] * tn), forms) || continue
                maximum(first, forms) * tn * sizeof(BFloat16) <= limit && push!(tried, (tm, tn, forms))
            end
        end
    end
    return tried
end

# The call of the kernel of [`fused_sum_columns!`](@ref) with the tiles
# `(tm, tn, forms)` for the stage `summed` (see `sum_stage`): `nothing` where
# no kernel compiles or the launch has no room for it.
function sum_call(planning, summed, (tm, tn, forms))
    info = summed.info
    M, N = info.size[1], info.size[3]
    tiles = typeof(Constant((tm, tn, cld(M, tm) * tm, forms)))
    types = Any[summed.dest, tiles, Type{info.out}, summed.operands..., summed.arguments...]
    kernel = launch_kernel(planning, flat_template(fused_sum_columns!, types)..., info.fused)
    kernel === nothing && return nothing
    return FusedStage(kernel, (cld(N, tn),), copy(summed.roles), summed.sizes)
end

# The stage `info` that is a convolution as a call of a tile kernel: see
# `fused_stages`. Of the forms of `conv_forms` whose call passes, the one that takes the
# least by the estimate.
const CONV_IN_TILES = Ref(true)
function fused_convolution(planning, info::StageInfo, types, limit::Int; alone::Bool = true)
    if CONV_IN_TILES[]
        seconds(form) = conv_time(planning, info, form; alone)
        forms = conv_forms(info, limit)
        calls = picked_calls(planning, one_call_choices(form -> conv_call(planning, info, form, types; alone), forms; seconds))
        calls === nothing || return calls
        return @refused planning begin
            (W, H, Cin, _), (KW, KH, _, C) = info.size
            "a core holds whole images of some of their channels, two of them on their way in, with two times the \
            weights for these, a result on its way out and the parts of the images that its kernel multiplies. \
            For images of $W x $H x $Cin and weights of $KW x $KH x $Cin x $C no such parts fit the $CORE_MEMORY \
            bytes of a core and tiles of $(limit == typemax(Int) ? "any size" : "$limit bytes") on its streams"
        end
    end
    calls = picked_calls(planning, one_call_choices(G -> convolution_call(planning, info, G), convolution_forms(planning, info, limit)))
    calls === nothing || return calls
    return @refused planning begin
        g = conv_geometry(conv_kernel(info, 1))
        "an image of $(join(info.size[1][1:3], " x ")) ($(g.input * sizeof(BFloat16)) bytes), its result \
        ($(g.output * sizeof(info.out)) bytes of `$(info.out)`) and the weights as a core reads them \
        ($(16 * weight_columns(conv_kernel(info, 1)) * sizeof(BFloat16)) bytes) do not fit the $CORE_MEMORY bytes \
        of a core, which holds two objects of the images and of the weights on their way in, one of the results \
        on its way out, and the tiles its kernel computes in"
    end
end

# The numbers of images that a core takes at a time for the convolution
# `info`, in the order they are tried, of those whose tiles have at most
# `limit` bytes. Of the numbers that compute as many images, whole tiles and
# four grid points, the most images a grid point that leave one for each core.
function convolution_forms(planning, info::StageInfo, limit::Int)
    N = info.size[1][4]
    batch(G) = max(cld(N, G), 4) * G
    idle(G) = cld(N, G) < CORE_ROWS * tile_columns(planning)
    return filter!(sort!(collect(CONV_IMAGES); by = G -> (batch(G), idle(G), -G))) do G
        g = conv_geometry(conv_kernel(info, G))
        max(G * g.input * sizeof(BFloat16), G * g.output * sizeof(info.out)) <= limit
    end
end

# The call of the kernel of the convolution `info` for `G` images at a time:
# `nothing` where no kernel compiles or the launch has no room for it.
function convolution_call(planning, info::StageInfo, G::Int)
    N, C = info.size[1][4], info.size[2][4]
    packed = conv_kernel(info, G)
    g = conv_geometry(packed)
    argtypes = Tuple{TileArray{info.out, 4}, TileArray{BFloat16, 2}, TileArray{BFloat16, 4}, typeof(Constant(packed))}
    kernel = launch_kernel(planning, fused_conv!, argtypes, info.fused)
    kernel === nothing && return nothing
    sizes = Dict{Any, Dims}(:dest => (g.PW, g.PH, C, N), :weights => (16, weight_columns(packed)), :a => info.size[1])
    return FusedStage(kernel, (cld(N, G),), Any[:dest, :weights, :a], sizes, packed)
end

# The calls of the kernels that compute the function `f` of the columns of a
# matrix of `M x N` of `Float32` in place, of ever fewer columns at a grid
# point: those with a core that holds such columns, in tiles of at most `limit`
# bytes.
function column_passes(planning, f::Epilogue, M::Int, N::Int, limit::Int)
    Mp = cld(M, 16) * 16
    passes = Any[]
    # On a shared design the columns of a tile are those of a kernel of it.
    tn = planning.shared === nothing ? most_columns(planning, N) : NPUTile.TILE_LANES
    while tn >= 1
        kernel = fused_kernel(planning, fused_column_pass!, Tuple{TileArray{Float32, 2}, typeof(Constant((Mp, tn)))}, f)
        if Mp * tn * sizeof(Float32) <= limit && kernel !== nothing && launch_takes(planning, kernel)
            push!(passes, FusedStage(kernel, (cld(N, tn),), Any[:dest], Dict{Any, Dims}(:dest => (M, N))))
        end
        tn ÷= 2
    end
    return passes
end

# Why tile kernels do not compute a product of `M` rows whose function `f` of
# whole columns takes a pass in a launch of its own: a core has no room for a
# column, of which it holds two on the stream it loads them from and one on
# that of the results. With the most rows that it has room for, where the
# kernel keeps no tile besides: its other bytes are then the same for any rows.
function longest_columns(planning, f::Epilogue, M::Int)
    problem = pass_problem(planning, f, M)
    room = problem === nothing ? nothing : problem.room
    most = if room === nothing || room.buffers > 0
        ""
    else
        column = cld(M, NPUTile.TILE_LANES) * NPUTile.TILE_LANES * sizeof(Float32)
        ", and a core has room for columns of at most $(fld(CORE_MEMORY - (needed_bytes(room) - 3 * column), 3 * NPUTile.TILE_LANES * sizeof(Float32)) * NPUTile.TILE_LANES) rows"
    end
    return "its function is one of whole columns of $M rows, which a pass over the columns of the product computes in a \
        launch of its own$most$(problem === nothing ? "" : ": $(problem.why)"). \
        Compute the product with `@fuse`, and the function of its columns on the host"
end

# What a core lacks for the pass of `f` over single columns of `M` rows alone.
function pass_problem(planning, f::Epilogue, M::Int)
    kernel = fused_kernel(planning, fused_column_pass!, Tuple{TileArray{Float32, 2}, typeof(Constant((cld(M, 16) * 16, 1)))}, f)
    return kernel === nothing || planning.shared !== nothing ? nothing : fit_problem(planning, kernel)
end

function spread_passes(planning, f::Epilogue, M::Int, N::Int, limit::Int)
    Mp = cld(M, 16) * 16
    passes = Any[]
    for tn in (8, 4, 2, 1)
        Mp * tn * sizeof(Float32) <= limit || continue
        kernel = fused_kernel(planning, fused_spread_pass!, Tuple{TileArray{Float32, 2}, Int, typeof(Constant((Mp, tn, spread_tail(tile_columns(planning))...)))}, f)
        (kernel !== nothing && launch_takes(planning, kernel)) || continue
        push!(passes, FusedStage(kernel, (CORE_ROWS, tile_columns(planning)), Any[:dest, RegionIR.Literal(cld(N, CORE_ROWS * tile_columns(planning) * tn))], Dict{Any, Dims}(:dest => (M, N))))
    end
    return passes
end
