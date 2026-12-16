# Matrix products of `NPUArray`s of any size: choosing the tiles and the part of
# the array for each product, padding what does not fit them, running the products
# of one `@fuse` expression as one launch, and keeping the compiled design for the
# next launch of the same kind.

# What a matrix product is as the producer of a `Statement`.
producer_kind(::MatMul) = :matmul
producer_name(::MatMul) = "matrix product"
producer_operands(p::MatMul) = (p.a, p.b)
more_operands(p::MatMul) = p.more
# The sizes of a product, with those along K of the terms added to it after its
# own.
function producer_shape(p::MatMul)
    M, K, N = size(p.a, 1), size(p.a, 2), size(p.b, 2)
    isempty(p.more) && return (M, K, N)
    return (M, K, N, (size(p.more[i], 2) for i in 1:2:length(p.more))...)
end

# The element type the product of `stage` is multiplied in.
operand_type(stage::StageInfo) = operand_family(stage.operands[1])

# --- layout -----------------------------------------------------------------------

# The tile sizes a core can work with: `m` in whole vectors, `k` and `n` in what
# the kernel's blocks and the DMA's 32-bit words allow, all within a core's memory.
tile_choices(::Type{BFloat16}) = (m = 16:16:64, k = 64:64, n = 1:64)
tile_choices(::Type{Int8}) = (m = 16:16:128, k = 8:8:64, n = 32:32:64)
tile_choices(::Type{T}) where {T} = (acctype(T); error("IRON: no tile sizes for $T"))

# The rows of the tallest tile of `BFloat16` matrices, which a shape-generic
# design has where a function of whole columns needs it (`layernorm` of 128
# rows, a softmax over 128 keys), and the widest tiles of B that then fit a
# core's memory next to it.
const TALL_ROWS = 128
const TALL_WIDTH = 16

# How the rows of a product are spread over the array: `bands` passes over `cols`
# columns of cores, each taking `tilerows` rows. The time a product takes goes with
# the rows the busiest core computes, `bands * tilerows`; the choice makes that
# smallest, then pads least, then uses the tallest tile.
function row_layout(M::Integer, tilerows)
    (_, (m, cols)) = minimum(
        begin
            padded = cld(M, cols * m) * cols * m
            (padded ÷ cols, padded, -m) => (m, cols)
        end for m in tilerows, cols in 1:8
    )
    return (bands = cld(M, cols * m), cols = cols, tilerows = m)
end

# The same for the columns: `rows` rows of cores each take `n` columns at a time.
# A band of A is resent for every `rows * n` columns of B, at most 256 times. With
# `whole`, the columns cannot be padded: a B that is stored in chunks is used as
# it is.
function column_layout(N::Integer, choices; whole::Bool = false)
    candidates = [
        begin
            padded = cld(N, rows * n) * rows * n
            (padded ÷ rows, padded, -n) => (n, rows, padded)
        end for n in choices, rows in 1:4 if cld(N, rows * n) <= 256
    ]
    whole && filter!(((cost, (n, rows, padded)),) -> padded == N, candidates)
    isempty(candidates) && error(
        whole ? "IRON: no tiles of whole chunks divide the $N columns this product's B is stored with" :
            "IRON: a product can have at most $(256 * 4 * last(choices)) columns, got $N; \
            multiply in several parts"
    )
    # Columns that need no padding are worth more than the last row of cores: a
    # padded matrix is copied on every launch.
    exact = filter(((cost, (n, rows, padded)),) -> padded == N && rows >= 2, candidates)
    (_, (n, rows, padded)) = minimum(isempty(exact) ? candidates : exact)
    return (n = n, rows = rows, N = padded)
end

# The length along K the design is given: for `BFloat16` at least one tile and
# even, as the DMAs move whole 32-bit words; for `Int8` whole tiles, of the largest
# size that pads least.
inner_layout(::Type{BFloat16}, K::Integer) = (k = 64, K = max(K + isodd(K), 64))
function inner_layout(::Type{Int8}, K::Integer)
    (_, (k, padded)) = minimum((cld(K, k) * k, -k) => (k, cld(K, k) * k) for k in tile_choices(Int8).k)
    return (k = k, K = padded)
end

# The same for the products of one launch, whose tiles are the same size: the
# `k` that pads least in all, from 16, below which a tile is too little work for
# what handing it to a core costs.
inner_layouts(::Type{BFloat16}, Ks) = [inner_layout(BFloat16, K) for K in Ks]
function inner_layouts(::Type{Int8}, Ks)
    (_, k) = minimum((sum(K -> cld(K, k) * k - K, Ks), -k) => k for k in tile_choices(Int8).k if k >= 16)
    return [(k = k, K = cld(K, k) * k) for K in Ks]
end

# Whether the launch of `products` is a staged design: always for `BFloat16`, and for
# `Int8` unless it is one plain product of two distinct matrices, which has a
# design of its own with taller tiles and a buffer for each.
function is_staged(products::AbstractVector{StageInfo})
    T = operand_type(first(products))
    product = first(products)
    return T !== Int8 || length(products) > 1 || product.fused !== nothing || product.out !== acctype(T) ||
        product.arrays[1] == product.arrays[2]
end

"""
    MatMulLayout

How the products of one launch are laid out on the array: the tiles `m x k`,
`k x n` and `m x n` and the `rows` rows of cores they share, the [`MatMulStage`](@ref)
of each product, and for each product the sizes its buffers are padded to.
"""
struct MatMulLayout
    m::Int
    k::Int
    n::Int
    rows::Int
    stages::Vector{MatMulStage}
    # The element types the operands A and B are stored in.
    a::Type
    b::Type
end

# The number of host buffers of the products laid out as `layout`: their arrays,
# then a buffer of arguments for every product whose function takes any, then
# the products kept for a pass over their columns.
buffers(layout::MatMulLayout) = maximum(layout.stages) do s
    max(s.a, s.b, s.c, s.arguments, s.columns === nothing ? 0 : s.columns.out, maximum(t -> max(t[1], t[2]), s.more; init = 0))
end

# The most host buffers a design has: `aiecc` builds no design with more (its
# `kMaxHostBOs`), and the buffer of headers of a shape-generic design is one of
# them.
const HOST_BUFFERS = 16

# An array of the launch that the design does not read or write where it is: the
# plan keeps a `padded` stand-in, in which block `i` of `blockrows` rows of the
# array sits at row `(i - 1) * stride + 1`.
struct Staged
    index::Int
    padded::NPUArray
    blockrows::Int
    stride::Int
end

"""
    MatMulPlan

A compiled launch of one or more matrix products, each with an elementwise function
fused in or not, for operands and results of given sizes and element types: the
callable that `*`, [`mul!`](@ref) and [`@fuse`](@ref) end up in. Plans are kept for
the launches of a kind (see [`schedule`](@ref)).

    launch!(plan, products, arrays, numbers)

runs the launch on `arrays` and `numbers`, those of the stages `products` that
the plan was made for (see [`Launch`](@ref)).

A plan of products that a shape-generic design computes (see
[`generic_layout`](@ref)) runs on that design, which it shares with the plans of
all other sizes of the same kind of launch; any other has a design of its own.

A matrix that the layout can use where it is, is. Any other is copied to or from a
zero-padded buffer of the plan's own on every call, as the vector arguments of
fused functions, and the numbers the cores take at run time, always are. Calls of a plan from several tasks run one after
another, each with the plan's buffers to itself; what the tasks do with the arrays
they pass is theirs to coordinate.
"""
struct MatMulPlan
    layout::MatMulLayout
    # What a call runs: the design compiled for these sizes, or the runtime
    # sequence for these sizes on a shape-generic design.
    compiled::Union{CompiledProgram, Sequence}
    # Stand-ins for operands, by position among the launch's arrays (the A, B and C
    # of the products in order of first appearance).
    inputs::Vector{Staged}
    # The products that go through a pass over their columns on the way to their
    # destinations, which stay in the launch.
    intermediates::Vector{NPUArray}
    # The vector arguments of product `i`'s function are gathered in `arguments[i]`,
    # argument `q` in column `q`.
    arguments::Vector{Union{Nothing, Staged}}
    outputs::Vector{Staged}
    # The headers that tell the cores of a shape-generic design the sizes, its
    # last buffer; `nothing` for a design compiled for the sizes.
    header::Union{Nothing, NPUArray}
    # Held for a call: the stand-ins are the plan's.
    lock::ReentrantLock
end

# The layout of a launch of `products` and how each array is used in it, or `nothing`
# if the products cannot share a launch. `stage` is what is needed to make the plan:
# for every product, the sizes of padded stand-ins for A, B and C (`nothing` where the
# array is used directly). With `generic` the layout is that of a shape-generic
# design, which takes the columns as they are (see `generic_width`).
function launch_layout(products::AbstractVector{StageInfo}; generic::Bool = false)
    T = operand_type(first(products))
    all(product -> operand_type(product) === T, products) || return nothing
    # The products of a launch share its FIFOs, and so what their operands are
    # stored as.
    TA, TB = first(products).operands
    all(product -> product.operands === (TA, TB), products) || return nothing
    # The products of a launch have the same number of columns. Those of a
    # shape-generic design for `BFloat16` need not: its tiles are as wide as the
    # product of the fewest columns takes, and every product has its own number
    # of them.
    N = minimum(product -> product.size[3], products)
    (all(product -> product.size[3] == N, products) || (generic && T === BFloat16)) || return nothing
    staged = generic || is_staged(products)
    choices = tile_choices(T)
    # The staged design keeps a tile of the product next to the one it sends.
    (T === Int8 && staged) && (choices = (m = 16:16:64, k = choices.k, n = choices.n))
    S = acctype(T)
    # A function of columns of more rows than an ordinary tile has is computed in
    # a tall one, with narrower tiles of B to fit the core's memory.
    deep = generic && TA === TB === BFloat16 &&
        any(product -> reduces_columns(product.fused) && last(choices.m) < product.size[1] <= TALL_ROWS, products)
    deep && (choices = (m = 16:16:TALL_ROWS, k = choices.k, n = choices.n))
    # A B in chunks is used as it is stored: its tiles are whole chunks, and what
    # it is padded to are the columns of the product.
    columns = if generic
        tiles = generic_tiles(T, N)
        (; n = deep ? min(tiles.n, TALL_WIDTH) : tiles.n, tiles.rows, N)
    elseif is_grouped(TB)
        stored = stored_size(TB, first(products).size[2:3])[2]
        all(product -> stored_size(TB, product.size[2:3])[2] == stored, products) || return nothing
        column_layout(stored, filter(n -> n % chunk_columns(TB, BAND_ROWS) == 0, choices.n); whole = true)
    else
        column_layout(N, choices.n)
    end
    # A function of columns that do not fit a tile is computed in a pass of its
    # own, which sends its blocks in the operands' element type.
    tall(product) = reduces_columns(product.fused) && product.size[1] > last(choices.m)
    OC = any(product -> product.out === T || tall(product), products) ? T : S
    # Results of `Int8` products go through the result FIFOs in one element type.
    (T === Int8 && !all(product -> product.out === first(products).out, products)) && return nothing
    # A tile that is decoded is whole runs of 32 codes down its columns.
    heights = is_decoded(TA) ? filter(m -> m % UNIT_LANES == 0, choices.m) : choices.m
    # A result of the accumulation type that shares the FIFOs with narrower ones
    # takes two of their elements each, so half as many rows fit a tile.
    limits = map(products) do product
        O = product.out
        (O === OC || O === S) || error(
            "IRON: a product of $T matrices is stored as $S, or as $T by a fused \
            conversion; got a destination of $O"
        )
        O === OC ? last(choices.m) : last(choices.m) ÷ 2
    end
    # A function of columns that fit a tile is computed by the core that holds
    # the column, so the product is one tile high, which may take a launch of
    # its own.
    for (product, limit) in zip(products, limits)
        (reduces_columns(product.fused) && !tall(product) && product.size[1] > limit) || continue
        length(products) > 1 && return nothing
        error(
            "IRON: a function of the columns of a matrix product stored as \
            $(product.out) next to results of $OC is computed in a tile of at most \
            $limit rows; this product has $(product.size[1])"
        )
    end
    rowlayouts = map(products, limits) do product, limit
        M = product.size[1]
        # The rows of a product that goes on to a pass over its columns are whole
        # blocks, one after the other.
        tall(product) && return row_layout(M, limit:limit)
        reduces_columns(product.fused) && return (bands = 1, cols = 1, tilerows = cld(M, 16) * 16)
        is_grouped(TA) || return row_layout(M, filter(<=(limit), heights))
        # An A in chunks is bands of `BAND_ROWS` rows, one per block. A single band
        # is computed as far as it has rows.
        bands = cld(M, BAND_ROWS)
        passes = cld(bands, 8)
        used = bands == 1 ? cld(M, 16) * 16 : BAND_ROWS
        used <= limit || return nothing
        (bands = passes, cols = cld(bands, passes), tilerows = used)
    end
    any(isnothing, rowlayouts) && return nothing
    m = maximum(zip(products, rowlayouts)) do (product, l)
        l.tilerows * sizeof(product.out) ÷ sizeof(OC)
    end
    # Such a result is stored two elements of the tile at a time, in vectors of
    # 32, which a column of the tile must be a whole number of.
    (any(product -> product.out !== OC, products) || is_decoded(TA)) && (m = cld(m, 32) * 32)
    is_grouped(TA) && (m = BAND_ROWS)
    Ks = [product.size[2] for product in products]
    plain = (generic && T === Int8) ? generic_inner(Ks) : staged ? inner_layouts(T, Ks) :
        [inner_layout(T, K) for K in Ks]
    # The length along K the design is given. Operands in chunks are used as they
    # are stored, and the other one is padded to that; a run of bytes starts on a
    # 32-bit word.
    inner = map(products, plain) do product, i
        # The bands of a B in chunks run along K: with its last band stored
        # as the last rows, that is the last tile, which overlaps the one before.
        if is_grouped(TB)
            K = product.size[2]
            return (k = BAND_ROWS, K = (end_aligned(TB, K) && !is_grouped(TA)) ? K : stored_size(TB, product.size[2:3])[1])
        end
        is_grouped(TA) && return (k = BAND_ROWS, K = stored_size(TA, product.size[1:2])[2])
        (is_decoded(TA) || is_decoded(TB)) ? (k = i.k, K = cld(i.K, 4) * 4) : i
    end
    k = first(inner).k
    all(i -> i.k == k, inner) || return nothing
    for (product, i) in zip(products, inner)
        (is_grouped(TA) && is_grouped(TB) && stored_size(TA, product.size[1:2])[2] != i.K) && error(
            "IRON: a product of two matrices in chunks needs the size they share to \
            be a multiple of $BAND_ROWS; got $(product.size[2])"
        )
    end

    uses = [product.arrays for product in products]
    stages = MatMulStage[]
    padded = []
    # The buffers after the arrays: the arguments of the functions, then the
    # products kept for a pass over their columns.
    extra = maximum(product -> max(maximum(product.arrays), maximum(product.more; init = 0)), products)
    kept = extra + count(product -> !isempty(product.arguments), products)
    # A B in chunks is used as it is stored, whatever the sizes.
    padded_b(K, N) = (is_grouped(TB) || (K.K == K.given && columns.N == N)) ? nothing : (K.K, columns.N)
    # Where a block of rows may start in A's buffer: on a 32-bit word.
    aligned(rows) = rows % (4 ÷ gcd(4, sizeof(TA))) == 0
    for (product, l, i, (ia, ib, ic)) in zip(products, rowlayouts, inner, uses)
        M, K, _ = product.size
        O = product.out
        # The columns the design is given: the product's own, or what the
        # columns of the launch are padded to.
        width = generic ? product.size[3] : columns.N
        mc = m * sizeof(OC) ÷ sizeof(O)
        if is_grouped(TA)
            # The bands are the blocks of rows: with the last one stored as the
            # last rows they overlap, and the result has the rows of the product.
            rows = end_aligned(TA, M) ? M : stored_size(TA, product.size[1:2])[1]
            direct_c = columns.N == N && mc == m && rows == M
            push!(
                padded, (
                    a = nothing, b = padded_b((K = i.K, given = K), N),
                    c = direct_c ? nothing : (rows * mc ÷ m, columns.N),
                    intermediate = nothing, blockrows = M, mc = mc,
                )
            )
        else
            # Whole tiles of the design, in blocks that may overlap, let A and the
            # result be used where they are, on fewer columns of the array if need
            # be.
            inplace = (T === BFloat16 || generic) && mc == m && M >= m && aligned(M - m)
            if inplace
                blocks = cld(M, m)
                bands = cld(blocks, 8)
                l = (bands = bands, cols = cld(blocks, bands), tilerows = m)
            end
            blocks = l.bands * l.cols
            inplace = inplace || (blocks * m == M && l.tilerows == m)
            rows = inplace ? M : blocks * m
            direct_a = i.K == K && inplace
            direct_c = columns.N == N && (mc == m ? inplace : blocks * mc == M && l.tilerows == mc)
            push!(
                padded, (
                    a = direct_a ? nothing : (rows, i.K), b = padded_b((K = i.K, given = K), N),
                    c = direct_c ? nothing : (rows * mc ÷ m, width),
                    # Where the product is kept for a pass over its columns.
                    intermediate = tall(product) ? (rows * mc ÷ m, columns.N) : nothing,
                    # How the rows of a padded A or result are laid out: in blocks of
                    # `blockrows` rows of the array, `m` (or `mc`) rows apart.
                    blockrows = inplace ? M : l.tilerows, mc = mc,
                )
            )
        end
        fused, pass, c = product.fused, nothing, ic
        if tall(product)
            # Products that a shape-generic design would take together, which
            # did not fit its cores, are launches of their own.
            (T === BFloat16 && O === S) || length(products) == 1 || return nothing
            (T === BFloat16 && O === S) || error(
                "IRON: a function of the columns of a matrix product (`softmax`, or \
                `sum` and `maximum` with `dims = 1`) with more than \
                $(last(choices.m)) rows is computed for products of BFloat16 \
                matrices and stored as $S; this one is a product of $T stored as $O"
            )
            # The pass sends the product through B's FIFO, and its result leaves
            # a tile half as high as a band of an A in chunks.
            (!is_grouped(TA) && TB === T) || error(
                "IRON: a function of columns of more than $(last(choices.m)) rows is \
                computed for a B stored as $T and an A stored as $T or a microfloat \
                per byte: its pass uses B's FIFO, and its result takes tiles of \
                $(last(choices.m) ÷ 2) rows, half a band of an A in chunks; these \
                operands are $TA and $TB"
            )
            fused, reducing = split_columns(product.fused)
            pass = column_pass(reducing, M, rows * mc ÷ m, columns, l.cols; out = ic)
            c = (kept += 1)
        end
        # The terms added to a product are used where they are, as the product's
        # own operands then are, in whole tiles along K.
        more = Tuple((product.more[2 * t - 1], product.more[2 * t], Kt) for (t, Kt) in enumerate(product.terms))
        if !isempty(more)
            whole = all(Kt -> Kt % k == 0, (K, product.terms...))
            if !(generic && whole && last(padded).a === nothing && last(padded).b === nothing)
                length(products) > 1 && return nothing
                error(
                    "IRON: a sum of matrix products is computed on a shape-generic \
                    design, of matrices that it uses where they are: at least \
                    $(generic_minimum(T)) columns, at least a tile of rows, an even \
                    number of them, and every term a multiple of $k along the \
                    size its operands share; got terms of \
                    $(join((K, product.terms...), ", ")) there in a product of $M x $(product.size[3])"
                )
            end
        end
        push!(
            stages, MatMulStage(;
                M = rows, l.bands, l.cols, l.tilerows, i.K, N = width, fused, out = O,
                a = ia, b = ib, c, arguments = isempty(product.arguments) ? 0 : (extra += 1), columns = pass,
                more,
            )
        )
    end
    # A stand-in is filled before the launch and read after it, and has the
    # padding of one use. So an array with one is used once in the launch.
    used = Int[]
    replaced = Int[]
    for (product, p, (ia, ib, ic)) in zip(products, padded, uses)
        append!(used, (ia, ib, ic))
        append!(used, product.more)
        p.a === nothing || push!(replaced, ia)
        p.b === nothing || push!(replaced, ib)
        p.c === nothing || push!(replaced, ic)
    end
    shared = any(i -> count(==(i), used) > 1, replaced)
    if shared
        length(products) == 1 && error(
            "IRON: a matrix that is both operands of a product must be whole tiles, \
            and this $(first(products).size[1:2]) one needs padding; multiply a copy of it"
        )
        return nothing
    end
    # Nor does a product read a stand-in of what one before it stores, which
    # would hold what the array had before the launch, or what is still in one.
    reads_stale(
        products, [Int[u[i] for i in 1:2 if (p.a, p.b)[i] !== nothing] for (p, u) in zip(padded, uses)],
        [p.c !== nothing for p in padded],
    ) && return nothing
    # Products that share a design share its tiles, of which a core has to hold
    # what the largest needs, and the arguments of the function that takes the
    # most. One product that does not fit is an error when its design is made.
    if staged && length(products) > 1
        Q = maximum(product -> length(product.arguments), products)
        Q <= max_arguments(TA, m, k) || return nothing
        staged_core(TA, TB, stages; m, k, columns.n).used <= CORE_MEMORY || return nothing
    end
    layout = MatMulLayout(m, k, columns.n, columns.rows, stages, TA, TB)
    # A design has a limited number of host buffers: a launch that takes more is
    # several.
    if buffers(layout) + generic > HOST_BUFFERS
        length(products) > 1 && return nothing
        error(
            "IRON: this product takes $(buffers(layout) + generic) host buffers, and \
            a design has at most $HOST_BUFFERS; add fewer terms in one product"
        )
    end
    return layout, padded
end

# The pass that computes `fused` of the columns of a product of `M` rows, stored
# in `Mc` rows, in a design with the columns laid out as `columns`: whole columns
# to a block if a tile of B holds a whole number of them, and otherwise the
# tallest blocks of at most 1023 rows that the columns are made of; and as many
# of the `cols` columns of the array that the product uses as the blocks can be
# dealt out to evenly.
function column_pass(fused::Epilogue, M::Integer, Mc::Integer, columns, cols::Integer; out::Integer)
    whole = columns.n % (Mc ÷ 32) == 0
    d = whole ? Mc ÷ 32 : maximum(d for d in 1:31 if columns.n % d == 0 && (Mc ÷ 32) % d == 0)
    q = columns.n ÷ d
    sets = columns.N ÷ (q * columns.rows)
    cols = maximum(c for c in 1:cols if sets % c == 0)
    return ColumnPass(; fused, rows = M, block = 32 * d, columns = q, cols, out)
end

# The world age since which the code of `f` for arguments of `types`, with
# everything it calls, is what it is now as a core compiles it: Julia's own record
# of it, in the code instance that inference with `IRONInterpreter` keeps for the
# call, which a redefinition of a method it calls, overlays of
# `IRONMethodTable` included, replaces. Without one, the current world age.
function code_world(@nospecialize(f), @nospecialize(types::Type{<:Tuple}))
    interp = IRONInterpreter()
    Base.return_types(f, types; interp)
    world = Base.get_world_counter()
    instance = Base.method_instance(f, types; world)
    (instance === nothing || !isdefined(instance, :cache)) && return world
    owner = CC.cache_owner(interp)
    code = instance.cache
    while !(code.owner === owner && code.min_world <= world <= code.max_world)
        isdefined(code, :next) || return world
        code = code.next
    end
    return max(code.min_world, instance.def.primary_world)
end

# Whether `products` can run in one launch: on a shape-generic design, or on
# one made for their sizes, as `make_plan` then lays them out. A shape-generic
# design that is known not to fit its cores (see `generic_design`) is none.
# Called with `PLANS_LOCK` held.
function fits_launch(::Val{:matmul}, products::Vector{StageInfo})
    found = generic_layout(products)
    if found !== nothing
        layout = first(found)
        kind = generic_kind(layout; cols = generic_cols(layout.stages), header = buffers(layout) + 1)
        get(GENERIC_DESIGNS, kind, missing) === nothing || return true
    end
    return launch_layout(products) !== nothing
end

# The design a plan runs on.
design(plan::MatMulPlan) = plan.compiled isa Sequence ? plan.compiled.design : plan.compiled

# The class of the shape-generic design of the launch of `products`, and the
# columns of cores the launch needs: a design of more columns runs it too, with
# the cores of the columns it has no blocks of rows for idle.
function design_class(::Val{:matmul}, products::Vector{StageInfo})
    found = generic_layout(products)
    found === nothing && return nothing
    layout = first(found)
    return generic_kind(layout; cols = 0, header = buffers(layout) + 1), generic_cols(layout.stages)
end

# The plan of the launch of `products`, on a shape-generic design of `cols`
# columns of cores if that is more than the launch needs (see `design_class`).
function make_plan(::Val{:matmul}, products::Vector{StageInfo}; cols::Int = 0)
    found = generic_layout(products)
    overflowed = false
    if found !== nothing
        own = generic_cols(first(found).stages)
        plan = matmul_plan(products, found...; generic = true, cols = max(cols, own))
        # A wider design that does not fit the cores leaves the launch's own.
        plan === nothing && cols > own && (plan = matmul_plan(products, found...; generic = true, cols = own))
        plan === nothing || return plan
        overflowed = true
    end
    found = launch_layout(products)
    # Products that were to share a shape-generic design that turned out not to
    # fit its cores, and that no design made for their sizes takes together,
    # have no plan: `fits_launch` now says so, and they are scheduled again.
    found === nothing && overflowed && length(products) > 1 && return nothing
    found === nothing && error("IRON: these $(length(products)) products cannot share a launch")
    return matmul_plan(products, found...; generic = false)
end

# The plan of the launch of `products` laid out as `layout`, with stand-ins of
# the sizes `padded`, on a shape-generic design or on one made for the sizes:
# `nothing` if the shape-generic one does not fit the cores (see
# `generic_design`).
function matmul_plan(
        products::Vector{StageInfo}, layout::MatMulLayout, padded;
        generic::Bool, cols::Int = generic_cols(layout.stages),
    )
    T = operand_type(first(products))
    TA, TB = layout.a, layout.b
    stages = layout.stages
    # Whatever `aiecc` says of a design that does not fit a core, the stack is
    # what the functions fused into the launch need more of.
    compiling(build) = in_workdir() do workdir
        try
            build(workdir)
        catch
            short = stack_shortfall(joinpath(workdir, "aiecc.log"))
            short === nothing && rethrow()
            error(
                "IRON: the cores need $(short.needed) bytes of stack for the functions \
                fused into this launch, and its tiles of $(layout.m) x $(layout.k) of $TA, \
                $(layout.k) x $(layout.n) of $TB and $(layout.m) x $(layout.n) leave \
                $(short.given) of a core's $CORE_MEMORY bytes"
            )
        end
    end
    # The design comes before the launch's buffers, which a launch whose design
    # does not fit the cores has no use for. The headers are the buffer after
    # all others.
    header = buffers(layout) + 1
    shared = generic ? generic_design(layout; cols, header, compiling) : nothing
    generic && shared === nothing && return nothing
    uses = [product.arrays for product in products]
    # The launch's buffers: the arrays used directly keep their positions, and
    # every stand-in takes the place of its array or is added at the end.
    inputs, outputs = Staged[], Staged[]
    arguments = Union{Nothing, Staged}[]
    intermediates = NPUArray[]
    # A stand-in for an operand is zero where the operand has no element.
    zeroed(X, dims) = fill!(NPUArray{X}(undef, dims), zero(X))
    for (product, stage, p, (ia, ib, ic)) in zip(products, layout.stages, padded, uses)
        if p.a !== nothing
            push!(inputs, Staged(ia, zeroed(TA, p.a), p.blockrows, layout.m))
        end
        if p.b !== nothing
            push!(inputs, Staged(ib, zeroed(TB, p.b), product.size[2], product.size[2]))
        end
        if p.c !== nothing
            push!(outputs, Staged(ic, NPUArray{product.out}(undef, p.c), p.blockrows, p.mc))
        end
        if isempty(product.arguments)
            push!(arguments, nothing)
        else
            # Laid out like a padded A, whether A itself is padded or not. Where A
            # is bytes, so are they: a tile of A for every block of rows.
            gathered = TA !== BFloat16 ? zeroed(
                    TA, (
                        stage.bands * stage.cols * chunk_rows(TA, layout.m),
                        layout.k ÷ chunk_columns(TA, layout.m),
                    ),
                ) : zeroed(T, (stage.M, layout.k))
            push!(arguments, Staged(0, gathered, p.blockrows, layout.m))
        end
        p.intermediate === nothing || push!(intermediates, NPUArray{stage.out}(undef, p.intermediate))
    end
    if generic
        sequence = instructions(shared.compiled, generic_program(layout; cols, header, shared.shims))
        return MatMulPlan(
            layout, sequence, inputs, intermediates, arguments, outputs,
            header_array(layout; cols), ReentrantLock(),
        )
    end
    program = if is_staged(products)
        matmul_program(T, stages; layout.m, layout.k, layout.n, layout.rows, a = TA, b = TB)
    else
        s = only(stages)
        matmul_program(
            T, s.M, s.K, s.N;
            layout.m, layout.k, layout.n, layout.rows, s.cols,
        )
    end
    compiled = compiling(workdir -> compile(program; workdir))
    return MatMulPlan(layout, compiled, inputs, intermediates, arguments, outputs, nothing, ReentrantLock())
end

# What `aiecc` wrote to `log` about a core whose stack is too small: the stack it
# was given and the one it needs, or `nothing`.
function stack_shortfall(log::AbstractString)
    isfile(log) || return nothing
    for line in eachline(log)
        found = match(r"stack_size = (\d+) is insufficient: this core needs (\d+) bytes", line)
        found === nothing && continue
        return (given = parse(Int, found.captures[1]), needed = parse(Int, found.captures[2]))
    end
    return nothing
end

# --- shape-generic products -------------------------------------------------------

"""
    IRON.SHAPE_GENERIC[]

Whether the launches that a shape-generic design can compute (see
[`generic_layout`](@ref)) are computed with one: `true` by default. With `false`,
every size of launch has a design of its own, as every other launch does. A run
of statements reads it once, when it starts (see `shape_generic`): changing it
takes effect with the next run.
"""
const SHAPE_GENERIC = Ref(true)

# What `SHAPE_GENERIC[]` was when the run of statements started whose schedule
# or plans this task is working out (see `run_statements!`), or `nothing`
# where it does neither.
const RUN_SHAPE_GENERIC = Base.ScopedValues.ScopedValue{Union{Nothing, Bool}}(nothing)

# Whether launches are computed with shape-generic designs: the same answer
# throughout a run, whose schedule, plans and layouts all depend on it.
shape_generic() = something(RUN_SHAPE_GENERIC[], SHAPE_GENERIC[])

# The widths of the tiles of B and of the result that the shape-generic designs
# come in, and the rows of the array they use.
const GENERIC_WIDTHS = (4, 8, 16, 32, 64)
const GENERIC_ROWS = 4

"""
    generic_width(N) -> Int

The width of the tiles of B and of the result in the shape-generic design of
products of `N` columns, at least $(GENERIC_ROWS * first(GENERIC_WIDTHS)): the
widest of $(join(GENERIC_WIDTHS, ", ", " and ")) of which `N` has at least one for every row of the
array. With more columns than that, the cores compute a part of every tile but
the last (see [`generic_columns`](@ref)), so that each computes about a quarter
of the columns whatever `N` is.
"""
function generic_width(N::Integer)
    N >= GENERIC_ROWS * first(GENERIC_WIDTHS) || error(
        "IRON: a shape-generic design computes products of at least \
        $(GENERIC_ROWS * first(GENERIC_WIDTHS)) columns, got $N"
    )
    return maximum(n for n in GENERIC_WIDTHS if GENERIC_ROWS * n <= N)
end

# The fewest columns of a product that a shape-generic design computes, and the
# tiles of B and the rows of the array for a product of `N` columns. The cores
# compute `Int8` products in blocks of $(8 * BLOCKS) columns, so that their tiles are that
# wide or twice that, and products of fewer than $GENERIC_ROWS tiles take fewer rows of the
# array.
generic_minimum(::Type{BFloat16}) = GENERIC_ROWS * first(GENERIC_WIDTHS)
generic_minimum(::Type{Int8}) = 8 * BLOCKS
generic_tiles(::Type{BFloat16}, N::Integer) = (n = generic_width(N), rows = GENERIC_ROWS)
function generic_tiles(::Type{Int8}, N::Integer)
    n = N >= 2 * GENERIC_ROWS * 8 * BLOCKS ? 2 * 8 * BLOCKS : 8 * BLOCKS
    return (n = n, rows = min(GENERIC_ROWS, N ÷ n))
end

# The tiles along K of the `Int8` products of a shape-generic launch, of sizes
# `Ks`: the widest that the smallest product has one of, and every `K` in whole
# 32-bit words. A last tile that is not whole is filled up with zeros by the
# host's DMA.
function generic_inner(Ks)
    k = clamp(8 * (minimum(Ks) ÷ 8), 8, 64)
    return [(k = k, K = max(cld(K, 4) * 4, k)) for K in Ks]
end

# The columns of cores in the shape-generic design of `stages`: 1, 2, 4 or 8, the
# fewest that the product on the most columns has one for.
generic_cols(stages::AbstractVector{MatMulStage}) = nextpow(2, maximum(s -> s.cols, stages))

"""
    generic_layout(products) -> Union{Nothing, Tuple{MatMulLayout, Vector}}

The layout of the launch of `products` on a shape-generic design, a
[`MatMulLayout`](@ref) and for every product the sizes of the padded stand-ins
its matrices need, or `nothing` if the launch has a design made
for its sizes: with `IRON.SHAPE_GENERIC[]` off, and for what the shape-generic
designs do not compute.

They compute products of `BFloat16` matrices and of what the cores decode to
them (a microfloat per byte, and an A of packed codes or MX blocks), of at
least $(GENERIC_ROWS * first(GENERIC_WIDTHS)) columns, each with or without a fused function, vector
arguments and a function of columns that a tile holds whole; and products of
`Int8` matrices of at least $(8 * BLOCKS) columns, with or without a fused function and
its arguments. Several products make a launch, each reading what the ones before
it stored. Not a function of columns longer than a tile, which takes a pass of
its own, and not a B stored in chunks.

The layout is that of a design made for the sizes but for the columns, which
are used as they are (see [`generic_width`](@ref)): the tiles have the rows that
`row_layout` gives the largest product, and a matrix whose rows or `K` the cores
cannot use where it is has a padded stand-in. `Int8` matrices need not be whole
tiles here: blocks of rows overlap as those of `BFloat16` do, and the last tile
along `K` is filled up with zeros (see [`GenericLayout`](@ref)).

What the design is compiled for is the kind of the launch and not its sizes:
the fused functions, the element types and what the operands are stored as, the
tiles and how much of them each product uses, and the number of columns (and
for `Int8` of rows) of the array. The number of blocks of
rows, `K` and the columns reach the cores in a header (see
[`GenericStage`](@ref)).
"""
function generic_layout(products::AbstractVector{StageInfo})
    shape_generic() || return nothing
    T = operand_type(first(products))
    # A B in chunks has a design made for its sizes.
    any(product -> is_grouped(product.operands[2]), products) && return nothing
    all(product -> product.size[3] >= generic_minimum(T), products) || return nothing
    # One plain product of `Int8` matrices that its own design takes where they
    # are runs on that design, whose taller tiles make it faster.
    if !is_staged(products)
        plain = launch_layout(products)
        plain !== nothing && all(p -> p.a === p.b === p.c === nothing, plain[2]) && return nothing
    end
    limit = first(products).operands === (BFloat16, BFloat16) ? TALL_ROWS : last(tile_choices(T).m)
    any(product -> reduces_columns(product.fused) && product.size[1] > limit, products) && return nothing
    found = launch_layout(products; generic = true)
    found === nothing && return nothing
    layout, _ = found
    OC = any(s -> s.out === T, layout.stages) ? T : acctype(T)
    for s in layout.stages
        (; groups, columns) = generic_columns(s.N, layout.n, layout.rows)
        # A band of A is resent for every set of tiles of B, and the tiles of the
        # result are written a stride of 32-bit words apart that the host's DMA
        # has the bits for.
        groups <= 256 || return nothing
        s.M * sizeof(OC) ÷ 4 * max(columns, layout.n) <= SHIM_DMA.max_stride || return nothing
    end
    return found
end

# The program of the launch laid out as `layout` on a shape-generic design with
# `cols` columns of cores, whose shim tiles are in the columns `shims` if that is
# known; buffer `header` holds the headers. With `canonical`, the program the
# design is compiled from (see `GenericLayout`).
generic_program(layout::MatMulLayout; cols, header, shims = nothing, canonical = false) = matmul_program(
    operand_family(layout.a), layout.stages; layout.m, layout.k, layout.n, layout.rows, layout.a, layout.b,
    generic = GenericLayout(; cols, header, shims, canonical),
)

"""
    GenericDesign

The shape-generic design of a kind of launch, compiled once and shared by the
plans of every size: its compiled program, from which the instructions for other
sizes are made, and the columns of the shim tiles its FIFOs were placed on (see
[`shim_columns`](@ref)).
"""
struct GenericDesign
    compiled::CompiledProgram
    shims::Dict{String, Int}
end

# The shape-generic designs of this session, by kind of launch.
const GENERIC_DESIGNS = Dict{Any, Union{Nothing, GenericDesign}}()

# What a shape-generic design is compiled for, of a launch laid out as `layout`:
# the tiles, the columns of cores, the number of buffers, and of every product
# how much of a tile it uses, its function with the code that has now, and what
# it is stored as.
function generic_kind(layout::MatMulLayout; cols::Integer, header::Integer)
    return (
        layout.a, layout.b, layout.m, layout.k, layout.n, layout.rows, Int(cols), Int(header),
        [(s.tilerows, fused_key(s.fused), fused_world(s.fused), s.out) for s in layout.stages],
    )
end

"""
    generic_design(layout; cols, header, compiling) -> Union{Nothing, GenericDesign}

The shape-generic design of launches of the kind that is laid out as `layout`
(see [`generic_layout`](@ref)) on `cols` columns of cores with `header` host
buffers: compiled the first time it is asked for in a session, or taken from the
on-disk cache, which holds one design for every kind whatever the sizes (see
[`GenericLayout`](@ref)). `compiling(build)` calls `build(workdir)`, which runs
`aiecc` in `workdir`. Tasks that ask for the same kind while it is built wait
for it (see [`once!`](@ref)).

`nothing` if the code of a core does not fit its program memory (a
[`ProgramOverflow`](@ref)), which only the build tells: a shape-generic core is
larger than one made for the sizes, and a launch of several products with large
functions can be too much for it. The launches of the kind then have designs
made for their sizes. The session remembers that, and so does the on-disk cache
(see [`compile`](@ref)), so that the build is tried once and not in every
session. A message at the debug level says so, once a session for each kind.
"""
function generic_design(
        layout::MatMulLayout; cols::Integer, header::Integer, compiling = in_workdir,
    )
    return once!(GENERIC_DESIGNS, generic_kind(layout; cols, header)) do
        program = generic_program(layout; cols, header, canonical = true)
        try
            compiled = compiling(workdir -> compile(program; workdir, checkpoint = true))
            GenericDesign(compiled, shim_columns(compiled.checkpoint.design))
        catch err
            err isa ProgramOverflow || rethrow()
            @debug(
                "IRON: the shape-generic design of this kind of launch does not fit \
                a core, so its launches run on designs made for their sizes",
                exception = err, operands = (layout.a, layout.b),
                tiles = (layout.m, layout.k, layout.n), cols, products = length(layout.stages),
            )
            nothing
        end
    end
end

"""
    IRON.precompile_classes(sizes = nothing) -> Int

Compile shape-generic designs of plain products of `BFloat16` matrices before a
product needs them, and return how many there are. They go to the on-disk cache
that every session takes its designs from (see [`compile`](@ref)), so this is
something to run once, when a program is installed or built: a design takes
`aiecc` several seconds, which the first product on it otherwise waits for. It
needs the toolchain and no NPU. Designs that the cache already has are not
compiled again.

`sizes` lists products as `(M, N)` or `(M, K, N)`, their rows and columns, and
the designs are those that such products run on. With `nothing` they are all 80
of them: tiles of 16, 32, 48 and 64 rows and of 4, 8, 16, 32 and 64 columns, on
1, 2, 4 and 8 columns of the array.

Launches with fused functions have designs by their functions too (see
[`generic_layout`](@ref)), which are compiled when a launch first runs and then
kept the same way: running a network once on a machine with an NPU is what
compiles its designs ahead of time.
"""
function precompile_classes(sizes = nothing)
    T = BFloat16
    k = inner_layout(T, 64).k
    classes = if sizes === nothing
        vec([(m, n, cols) for m in tile_choices(T).m, n in GENERIC_WIDTHS, cols in (1, 2, 4, 8)])
    else
        array(X, dims...) = NPUArray{X, 2}(nothing, Matrix{X}(undef, dims...))
        unique!(
            map(sizes) do size
                M, N = first(size), last(size)
                length(size) in (2, 3) || error("IRON: a product is given as (M, N) or (M, K, N), got $size")
                found = generic_layout([StageInfo(:matmul, nothing, (T, T), Float32, (M, k, N), (1, 2, 3), Int[])])
                found === nothing && error(
                    "IRON: a product of $M rows and $N columns does not run on a \
                    shape-generic design" * (shape_generic() ? "" : ": `IRON.SHAPE_GENERIC[]` is off")
                )
                layout = first(found)
                (layout.m, layout.n, generic_cols(layout.stages))
            end
        )
    end
    for (m, n, cols) in classes
        stage = MatMulStage(;
            M = cols * m, bands = 1, cols, tilerows = m, K = k, N = GENERIC_ROWS * n, out = acctype(T),
            a = 1, b = 2, c = 3,
        )
        layout = MatMulLayout(m, k, n, GENERIC_ROWS, [stage], T, T)
        generic_design(layout; cols, header = 4)
    end
    return length(classes)
end

# The buffer of headers of the launch laid out as `layout` on a shape-generic
# design with `cols` columns of cores: a tile of A for every column and product.
function header_array(layout::MatMulLayout; cols::Integer)
    (; m, k, n, rows, stages) = layout
    TA = layout.a
    T = operand_family(TA)
    headers = generic_headers(stages; k, n, rows, cols, strips = T === Int8)
    ma, ka = chunk_rows(TA, m), k ÷ chunk_columns(TA, m)
    data = zeros(TA, ma, ka * header_tiles(T, cols, length(stages)))
    for column in axes(headers, 2)
        write_header!(view(data, :, (column - 1) * ka .+ (1:ka)), view(headers, :, column))
    end
    return NPUArray(data)
end

# Copy the rows of `x` to (or, with `back`, from) `padded`, where block `i` of
# `s.blockrows` rows of `x` sits at row `(i - 1) * s.stride + 1`. The padding in
# between stays as it is: zero.
function copy_blocks!(padded::AbstractArray, x::AbstractArray, s::Staged, back::Bool)
    rows = size(x, 1)
    columns = axes(x)[2:end]
    for (i, first) in enumerate(1:s.blockrows:rows)
        block = first:min(first + s.blockrows - 1, rows)
        there = view(padded, (i - 1) * s.stride .+ (1:length(block)), columns...)
        here = view(x, block, columns...)
        back ? copyto!(here, there) : copyto!(there, here)
    end
    return nothing
end

# Put argument `q` of a fused function, the vector `x`, where the cores take it
# from: column `q` of the stand-in, in rows laid out like those of A.
gather!(gathered::Staged, q::Integer, x::AbstractVector) =
    copy_blocks!(view(gathered.padded.data, :, q), x, gathered, false)

# A `Float32` number is its bits down all of the column, the low half in the odd
# rows: a core's tile starts on an odd row, as a transfer starts on a 32-bit
# word, and the core reads the first two rows of its tile.
gather!(gathered::Staged, q::Integer, x::Float32) = float32_bits!(view(gathered.padded.data, :, q), x)

function float32_bits!(column::AbstractVector{BFloat16}, x::Float32)
    bits = reinterpret(UInt32, x)
    column[1:2:end] .= reinterpret(BFloat16, bits % UInt16)
    column[2:2:end] .= reinterpret(BFloat16, (bits >> 16) % UInt16)
    return nothing
end

# The `Int32` arguments of a function fused into a product of `Int8` matrices
# travel in a tile of A's, as bytes. A core holds that tile as strips of 8 rows,
# and applies the function to two columns of a strip of the product at a time: 16
# lanes, which are the strip's 8 rows twice. So for each strip the 8 values of
# argument `q` are stored twice in a row as 64 bytes, which run down the 8 rows
# of the strip and then along the 8 columns from `8 * (q - 1) + 1`.
function gather!(gathered::Staged, q::Integer, x::AbstractVector{Int32})
    bytes = gathered.padded.data
    rows = zeros(Int32, size(bytes, 1))
    m, M = gathered.stride, length(x)
    if gathered.blockrows == M >= m
        # Blocks of whole tiles that may overlap: each has its rows of `x`.
        for block in 0:(length(rows) ÷ m - 1)
            rows[block * m .+ (1:m)] = view(x, min(block * m, M - m) .+ (1:m))
        end
    else
        copy_blocks!(rows, x, gathered, false)
    end
    pack_arguments!(view(bytes, :, (8 * (q - 1) + 1):(8 * q)), rows)
    return nothing
end

function pack_arguments!(bytes::AbstractMatrix{Int8}, rows::AbstractVector{Int32})
    (size(bytes) == (length(rows), 8) && length(rows) % 8 == 0) || throw(
        DimensionMismatch("$(length(rows)) values go into as many rows, a multiple of 8, of 8 columns; got $(size(bytes))")
    )
    for strip in 0:8:(length(rows) - 8), p in 0:63
        value = rows[strip + (p ÷ 4) % 8 + 1]
        bytes[strip + p % 8 + 1, p ÷ 8 + 1] = (value >> (8 * (p % 4))) % Int8
    end
    return bytes
end

# Write the vector arguments in `values`, one per column and laid out like A, into
# `bytes`, the buffer of a design whose A is stored in bytes: every block of `m`
# rows has a tile of `extent` rows there, and in it argument `q` is the `2 m` bytes
# from byte `2 m (q - 1)` on, counted down the tile's columns.
function write_arguments!(
        bytes::Matrix{TA}, values::Matrix{T}, m::Integer, extent::Integer,
    ) where {TA, T}
    M, Q = size(values)
    for block in 0:(size(bytes, 1) ÷ extent - 1)
        first = min(block * m, M - m)
        for q in 1:Q, r in 1:m
            bits = reinterpret(UInt16, values[first + r, q])
            at = sizeof(T) * (m * (q - 1) + r - 1)
            for half in 0:1
                byte = (bits >> (8 * half)) % UInt8
                bytes[block * extent + (at + half) % extent + 1, (at + half) ÷ extent + 1] = reinterpret(TA, byte)
            end
        end
    end
    return nothing
end

# Gather the vector arguments of the function of `product`, each a vector, a matrix of
# one column or a number for every row, into `gathered`, for the product `stage`
# of a design laid out as `layout`. Where A is decoded, they go into its tiles as
# bytes (see `write_arguments!`).
function gather_arguments!(gathered::Staged, arguments::Vector{Any}, product::StageInfo, layout::MatMulLayout, stage::MatMulStage)
    decoded = is_decoded(layout.a)
    values = decoded ? zeros(operand_type(product), stage.M, length(arguments)) : nothing
    for (q, x) in enumerate(arguments)
        if x isa Float32
            decoded ? float32_bits!(view(values, :, q), x) : gather!(gathered, q, x)
            continue
        end
        column = if x isa Number
            fill(x, product.size[1])
        else
            _bo_sync_from_device(x.bo)
            vec(x.data)
        end
        decoded ? copy_blocks!(view(values, :, q), column, gathered, false) :
            gather!(gathered, q, column)
    end
    decoded && write_arguments!(gathered.padded.data, values, layout.m, chunk_rows(layout.a, layout.m))
    _bo_sync_to_device(gathered.padded.bo)
    return nothing
end

function stage_in!(s::Staged, x::NPUArray)
    _bo_sync_from_device(x.bo)
    copy_blocks!(s.padded.data, x.data, s, false)
    _bo_sync_to_device(s.padded.bo)
    return nothing
end

function stage_out!(x::NPUArray, s::Staged)
    _bo_sync_from_device(s.padded.bo)
    copy_blocks!(s.padded.data, x.data, s, true)
    _bo_sync_to_device(x.bo)
    return nothing
end

function launch!(plan::MatMulPlan, products::Vector{StageInfo}, arrays::Vector{Any}, numbers::Vector{Any})
    buffers = Vector{NPUArray}(
        arrays[1:maximum(product -> max(maximum(product.arrays), maximum(product.more; init = 0)), products)]
    )
    for s in plan.inputs
        stage_in!(s, arrays[s.index])
        buffers[s.index] = s.padded
    end
    for s in plan.outputs
        buffers[s.index] = s.padded
    end
    for (product, stage, gathered) in zip(products, plan.layout.stages, plan.arguments)
        gathered === nothing && continue
        gather_arguments!(gathered, stage_arguments(product, arrays, numbers), product, plan.layout, stage)
        push!(buffers, gathered.padded)
    end
    append!(buffers, plan.intermediates)
    plan.header === nothing || push!(buffers, plan.header)
    run!(plan.compiled, buffers...; sync = false)
    for s in plan.outputs
        stage_out!(arrays[s.index], s)
    end
    return nothing
end

# Compute `fused` of the product `p` and `arguments` into `c`: now, or with the
# other products of the `@fuse` expression being evaluated. Without a function, a
# `c` of another element type than the product's is a conversion, which is a fused
# function too. What is queued computes elements of the type that `c` holds.
function fused_matmul!(c::NPUArray, fused, p::MatMul{S, T}, arguments) where {S, T}
    size(c) == size(p) || throw(
        DimensionMismatch("the product has dimensions $(size(p)) but its destination has $(size(c))")
    )
    aliases(x) = same_buffer(c, x)
    (
        any(aliases, map(storage, (p.a, p.b))) || any(aliases, p.more) ||
            any(x -> x isa NPUArray && aliases(x), arguments)
    ) && error(
        "IRON: the destination of a matrix product cannot be one of its operands, \
        or a `reshape` of one"
    )
    if T === Int8
        # What the cores apply 16 lanes at a time is the function up to the
        # narrowing of an `Int8` result, and it leaves the product an `Int32`.
        inner = eltype(c) === Int8 ? first(narrowing(fused)) : fused
        result_eltype(inner, S) === S || error(
            "IRON: the function fused into a product of Int8 matrices computes \
            Int32 values from it, which `shift_round_saturate` can then narrow"
        )
    elseif fused === nothing && eltype(c) !== S
        fused, _, arguments = fuse(as_eltype(eltype(c), p))
    end
    result_eltype(fused, S) === eltype(c) || error(
        "IRON: this expression computes $(result_eltype(fused, S)) elements, which \
        are not stored into an array of $(eltype(c))"
    )
    enqueue!(Statement(fused, c, p, collect(Any, arguments)))
    return c
end

# The measured bound on the relative error of a probability computed in the
# cores.
const SOFTMAX_ERROR = 2.0e-5

# The least exponent of a softmax computed in the cores: a probability is at
# least `exp(SOFTMAX_FLOOR)` over the sum of its column.
const SOFTMAX_FLOOR = -64.0f0

"""
    column_softmax(x) -> Unevaluated

The softmax of the columns of `x`, a matrix product of `BFloat16` matrices or a
broadcast expression over one that is not computed yet: `exp.(x .- m) ./
sum(exp.(x .- m); dims = 1)` with `m = maximum(x; dims = 1)`, as an expression
that the cores compute with the product. It is NNlib's `softmax(x; dims = 1)` of
such an `x` with IRON's extension for NNlib loaded (`using NNlib`), so that under
[`@fuse`](@ref)

    p = softmax(W * h .+ b; dims = 1)

is computed by the cores as part of the product and `p` is an `NPUArray` of
`Float32`: every probability is within a relative $(SOFTMAX_ERROR) of the exact
softmax of the `Float32` values the cores have for `W * h .+ b`, down to
probabilities of 1e-27; a smaller one comes out as that, never as zero.

A column of up to 64 rows is reduced by the core that holds it as part of the
product. Longer columns go through the array once more in the same launch (see
[`ColumnPass`](@ref)), as the softmax kernels of MLIR-AIE's IRON take theirs:
whole columns in a core's buffer, where the largest is found, then the sum of
the exponentials, then the scaled exponentials; and for columns that are longer
than the buffer, the same three steps with the column going by in blocks once
for each. The bound on a probability is the same; a column of 4096 rows was seen
to add up to one within 5e-6.

With the extension, the softmax along other `dims` of such an `x` is that of the
computed array, and the softmax of an `NPUArray` is computed on the host and
gives a new `NPUArray`.
"""
function column_softmax(x::Union{MatMul, Unevaluated{<:Any, 2}})
    # Limited from below so that the products that follow stay clear of the
    # smallest `Float32`, where the cores' arithmetic loses its accuracy.
    shifted = Broadcast.broadcasted(above_softmax_floor, Broadcast.broadcasted(-, x, maximum(x; dims = 1)))
    powers = Unevaluated(Broadcast.broadcasted(exp, shifted))
    scale = Broadcast.broadcasted(inv, sum(powers; dims = 1))
    return Unevaluated(Broadcast.broadcasted(*, powers, scale))
end

# The measured bound on what the cores are off by in an element of a column
# before `layernorm` divides it by the root, as a multiple of the largest
# element of the column: two roundings of an element of that size, one of the
# mean and one of the difference.
const LAYERNORM_ERROR = 2.5e-7

"""
    layernorm(x; eps = 1.0f-5)

Each column of the matrix `x` with its mean subtracted and divided by
`sqrt(variance + eps)`, where the variance is the mean of the squared
deviations: layer normalization without gain and bias, which are a product and
a sum with vectors along the rows, `layernorm(x) .* g .+ b`.

Of a matrix product of `BFloat16` matrices or a broadcast expression over one
that is not computed yet, under [`@fuse`](@ref), it is an expression that the
cores compute with the product: sums over each column and
[`inverse_sqrt`](@ref). The core that holds a column makes its sums, so a
product stored as `BFloat16` has at most $TALL_ROWS rows; one stored as
`Float32` can have more, and is then normalized in a pass of its own after the
product.

The cores are off by up to $(LAYERNORM_ERROR) times the largest element of a
column in every element of it, before the division by the root: their mean is
the sum times a rounded `1 / rows`, and their `Float32` sums drop the bits of
the smaller addend that are shifted out. The root divides that too, so a column
of nearly equal elements far from zero shows it: of a column of 1000s on 100
rows, whose result is 0, the elements come out as 0.02, where the bound is
`$(LAYERNORM_ERROR) * 1000 / sqrt(eps)`, 0.08. To that comes the relative error
of [`inverse_sqrt`](@ref). Of any other matrix it is
computed on the host, and of an `NPUArray` it gives a new `NPUArray`.

      @fuse h .= BFloat16.(layernorm(W * x .+ b))
"""
function layernorm(x::AbstractMatrix; eps::Real = 1.0f-5)
    centered = x .- sum(x; dims = 1) ./ size(x, 1)
    return centered .* inverse_sqrt.(sum(abs2, centered; dims = 1) ./ size(x, 1) .+ eps)
end
layernorm(x::NPUArray{<:AbstractFloat, 2}; eps::Real = 1.0f-5) = NPUArray(layernorm(Array(x); eps))
function layernorm(x::Union{MatMul, Unevaluated{<:Any, 2}}; eps::Real = 1.0f-5)
    share = 1.0f0 / size(x, 1)
    mean = Broadcast.broadcasted(scaled, sum(x; dims = 1), share)
    centered = Unevaluated(Broadcast.broadcasted(-, x, mean))
    squares = Unevaluated(Broadcast.broadcasted(squared, centered))
    scale = Broadcast.broadcasted(normalizer, sum(squares; dims = 1), share, Float32(eps))
    return Unevaluated(Broadcast.broadcasted(*, centered, scale))
end
fuses(::typeof(layernorm)) = true

# What `layernorm` is made of. The numbers are part of the code of the cores,
# not arguments that they take at run time.
scaled(x, factor) = x * factor
squared(x) = x * x
normalizer(sum, share, eps) = inverse_sqrt(sum * share + eps)
is_compiled(::typeof(scaled), i) = i == 2
is_compiled(::typeof(normalizer), i) = i >= 2

# `x`, or the least exponent of a softmax if that is larger. A function rather
# than `max` with a number, which would be taken at run time, and could not be
# in a pass over long columns.
above_softmax_floor(x) = max(x, SOFTMAX_FLOOR)
