# Matrix products of `NPUArray`s of any size: choosing the tiles and the part of
# the array for each product, padding what does not fit them, running the products
# of one `@fuse` expression as one launch, and keeping the compiled design for the
# next launch of the same kind.

"""
    MatMulOp

One product to compute: `c = fused(a * b, arguments...)`, or `c = a * b` when
`fused` is `nothing`. An argument is an `NPUArray` vector, or a number that is the
same in every row (see [`runtime_arguments`](@ref)).
"""
struct MatMulOp
    fused::Union{Nothing, Epilogue}
    c::NPUArray
    a::MatrixOperand
    b::MatrixOperand
    arguments::Vector{Any}
end

Base.size(op::MatMulOp) = (size(op.a, 1), size(op.a, 2), size(op.b, 2))
# The element type the product is multiplied in.
operand_type(op::MatMulOp) = operand_family(eltype(op.a))

# --- layout -----------------------------------------------------------------------

# The tile sizes a core can work with: `m` in whole vectors, `k` and `n` in what
# the kernel's blocks and the DMA's 32-bit words allow, all within a core's memory.
tile_choices(::Type{BFloat16}) = (m = 16:16:64, k = 64:64, n = 1:64)
tile_choices(::Type{Int8}) = (m = 16:16:128, k = 8:8:64, n = 32:32:64)
tile_choices(::Type{T}) where {T} = (acctype(T); error("IRON: no tile sizes for $T"))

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

# Whether the launch of `ops` is a staged design: always for `BFloat16`, and for
# `Int8` unless it is one plain product of two distinct matrices, which has a
# design of its own with taller tiles and a buffer for each.
function is_staged(ops::AbstractVector{MatMulOp})
    T = operand_type(first(ops))
    op = first(ops)
    return T !== Int8 || length(ops) > 1 || op.fused !== nothing || eltype(op.c) !== acctype(T) ||
        op.a === op.b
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
    max(s.a, s.b, s.c, s.arguments, s.columns === nothing ? 0 : s.columns.out)
end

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
callable that `*`, [`mul!`](@ref) and [`@fuse`](@ref) end up in. Plans are made by
[`matmul_plan`](@ref), which keeps them.

    plan(ops)

runs the launch on the arrays of `ops`, a vector of [`MatMulOp`](@ref) of the kind
the plan was made for.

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
    # of the ops in order of first appearance).
    inputs::Vector{Staged}
    # The products that go through a pass over their columns on the way to their
    # destinations, which stay in the launch.
    intermediates::Vector{NPUArray}
    # The vector arguments of op `i`'s function are gathered in `arguments[i]`,
    # argument `q` in column `q`.
    arguments::Vector{Union{Nothing, Staged}}
    outputs::Vector{Staged}
    # The headers that tell the cores of a shape-generic design the sizes, its
    # last buffer; `nothing` for a design compiled for the sizes.
    header::Union{Nothing, NPUArray}
    # Held for a call: the stand-ins are the plan's.
    lock::ReentrantLock
end

# The position of `x` among the distinct `arrays`, which it is added to if it is
# not one of them.
function position!(arrays::Vector, x)
    i = findfirst(y -> y === x, arrays)
    i === nothing || return i
    push!(arrays, x)
    return length(arrays)
end

# The distinct operands and results of `ops` in order of first appearance, and for
# each op the positions of its A, B and C among them.
function launch_arrays(ops::AbstractVector{MatMulOp})
    arrays = NPUArray[]
    uses = [(position!(arrays, storage(op.a)), position!(arrays, storage(op.b)), position!(arrays, op.c)) for op in ops]
    return arrays, uses
end

# The layout of a launch of `ops` and how each array is used in it, or `nothing`
# if the ops cannot share a launch. `stage` is what is needed to make the plan:
# for every op, the sizes of padded stand-ins for A, B and C (`nothing` where the
# array is used directly). With `generic` the layout is that of a shape-generic
# design, which takes the columns as they are (see `generic_width`).
function launch_layout(ops::AbstractVector{MatMulOp}; generic::Bool = false)
    T = operand_type(first(ops))
    all(op -> operand_type(op) === T, ops) || return nothing
    # The products of a launch share its FIFOs, and so what their operands are
    # stored as.
    TA, TB = eltype(first(ops).a), eltype(first(ops).b)
    all(op -> eltype(op.a) === TA && eltype(op.b) === TB, ops) || return nothing
    N = size(first(ops))[3]
    all(op -> size(op)[3] == N, ops) || return nothing
    staged = generic || is_staged(ops)
    choices = tile_choices(T)
    # The staged design keeps a tile of the product next to the one it sends.
    (T === Int8 && staged) && (choices = (m = 16:16:64, k = choices.k, n = choices.n))
    S = acctype(T)
    # A B in chunks is used as it is stored: its tiles are whole chunks, and what
    # it is padded to are the columns of the product.
    columns = if generic
        (; generic_tiles(T, N)..., N)
    elseif is_grouped(TB)
        stored = stored_size(TB, size(first(ops).b))[2]
        all(op -> stored_size(TB, size(op.b))[2] == stored, ops) || return nothing
        column_layout(stored, filter(n -> n % chunk_columns(TB, BAND_ROWS) == 0, choices.n); whole = true)
    else
        column_layout(N, choices.n)
    end
    # A function of columns that do not fit a tile is computed in a pass of its
    # own, which sends its blocks in the operands' element type.
    tall(op) = reduces_columns(op.fused) && size(op)[1] > last(choices.m)
    OC = any(op -> eltype(op.c) === T || tall(op), ops) ? T : S
    # Results of `Int8` products go through the result FIFOs in one element type.
    (T === Int8 && !all(op -> eltype(op.c) === eltype(first(ops).c), ops)) && return nothing
    # A tile that is decoded is whole runs of 32 codes down its columns.
    heights = is_decoded(TA) ? filter(m -> m % UNIT_LANES == 0, choices.m) : choices.m
    # A result of the accumulation type that shares the FIFOs with narrower ones
    # takes two of their elements each, so half as many rows fit a tile.
    limits = map(ops) do op
        O = eltype(op.c)
        (O === OC || O === S) || error(
            "IRON: a product of $T matrices is stored as $S, or as $T by a fused \
            conversion; got a destination of $O"
        )
        O === OC ? last(choices.m) : last(choices.m) ÷ 2
    end
    # A function of columns that fit a tile is computed by the core that holds
    # the column, so the product is one tile high, which may take a launch of
    # its own.
    for (op, limit) in zip(ops, limits)
        (reduces_columns(op.fused) && !tall(op) && size(op)[1] > limit) || continue
        length(ops) > 1 && return nothing
        error(
            "IRON: a function of the columns of a matrix product stored as \
            $(eltype(op.c)) next to results of $OC is computed in a tile of at most \
            $limit rows; this product has $(size(op)[1])"
        )
    end
    rowlayouts = map(ops, limits) do op, limit
        M = size(op)[1]
        # The rows of a product that goes on to a pass over its columns are whole
        # blocks, one after the other.
        tall(op) && return row_layout(M, limit:limit)
        reduces_columns(op.fused) && return (bands = 1, cols = 1, tilerows = cld(M, 16) * 16)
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
    m = maximum(zip(ops, rowlayouts)) do (op, l)
        l.tilerows * sizeof(eltype(op.c)) ÷ sizeof(OC)
    end
    # Such a result is stored two elements of the tile at a time, in vectors of
    # 32, which a column of the tile must be a whole number of.
    (any(op -> eltype(op.c) !== OC, ops) || is_decoded(TA)) && (m = cld(m, 32) * 32)
    is_grouped(TA) && (m = BAND_ROWS)
    Ks = [size(op)[2] for op in ops]
    plain = (generic && T === Int8) ? generic_inner(Ks) : staged ? inner_layouts(T, Ks) :
        [inner_layout(T, K) for K in Ks]
    # The length along K the design is given. Operands in chunks are used as they
    # are stored, and the other one is padded to that; a run of bytes starts on a
    # 32-bit word.
    inner = map(ops, plain) do op, i
        # The bands of a B in chunks run along K: with its last band stored
        # as the last rows, that is the last tile, which overlaps the one before.
        if is_grouped(TB)
            K = size(op)[2]
            return (k = BAND_ROWS, K = (end_aligned(TB, K) && !is_grouped(TA)) ? K : stored_size(TB, size(op.b))[1])
        end
        is_grouped(TA) && return (k = BAND_ROWS, K = stored_size(TA, size(op.a))[2])
        (is_decoded(TA) || is_decoded(TB)) ? (k = i.k, K = cld(i.K, 4) * 4) : i
    end
    k = first(inner).k
    all(i -> i.k == k, inner) || return nothing
    for (op, i) in zip(ops, inner)
        (is_grouped(TA) && is_grouped(TB) && stored_size(TA, size(op.a))[2] != i.K) && error(
            "IRON: a product of two matrices in chunks needs the size they share to \
            be a multiple of $BAND_ROWS; got $(size(op)[2])"
        )
    end

    arrays, uses = launch_arrays(ops)
    stages = MatMulStage[]
    padded = []
    # The buffers after the arrays: the arguments of the functions, then the
    # products kept for a pass over their columns.
    extra = length(arrays)
    kept = extra + count(op -> !isempty(op.arguments), ops)
    # A B in chunks is used as it is stored, whatever the sizes.
    padded_b(K, N) = (is_grouped(TB) || (K.K == K.given && columns.N == N)) ? nothing : (K.K, columns.N)
    # Where a block of rows may start in A's buffer: on a 32-bit word.
    aligned(rows) = rows % (4 ÷ gcd(4, sizeof(TA))) == 0
    for (op, l, i, (ia, ib, ic)) in zip(ops, rowlayouts, inner, uses)
        M, K, _ = size(op)
        O = eltype(op.c)
        mc = m * sizeof(OC) ÷ sizeof(O)
        if is_grouped(TA)
            # The bands are the blocks of rows: with the last one stored as the
            # last rows they overlap, and the result has the rows of the product.
            rows = end_aligned(TA, M) ? M : stored_size(TA, size(op.a))[1]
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
                    c = direct_c ? nothing : (rows * mc ÷ m, columns.N),
                    # Where the product is kept for a pass over its columns.
                    intermediate = tall(op) ? (rows * mc ÷ m, columns.N) : nothing,
                    # How the rows of a padded A or result are laid out: in blocks of
                    # `blockrows` rows of the array, `m` (or `mc`) rows apart.
                    blockrows = inplace ? M : l.tilerows, mc = mc,
                )
            )
        end
        fused, pass, c = op.fused, nothing, ic
        if tall(op)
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
            fused, reducing = split_columns(op.fused)
            pass = column_pass(reducing, M, rows * mc ÷ m, columns, l.cols; out = ic)
            c = (kept += 1)
        end
        push!(
            stages, MatMulStage(;
                M = rows, l.bands, l.cols, l.tilerows, i.K, columns.N, fused, out = O,
                a = ia, b = ib, c, arguments = isempty(op.arguments) ? 0 : (extra += 1), columns = pass,
            )
        )
    end
    # A stand-in is filled before the launch and read after it, and has the
    # padding of one use. So an array with one is used once in the launch, and a
    # function's arguments, which are always gathered before the launch, are not
    # results of it.
    used = Int[]
    replaced = Int[]
    for (p, (ia, ib, ic)) in zip(padded, uses)
        append!(used, (ia, ib, ic))
        p.a === nothing || push!(replaced, ia)
        p.b === nothing || push!(replaced, ib)
        p.c === nothing || push!(replaced, ic)
    end
    shared = any(i -> count(==(i), used) > 1, replaced) || any(
        any(x -> x === op.c, later.arguments)
            for (p, op) in enumerate(ops) for later in ops[(p + 1):end]
    )
    if shared
        length(ops) == 1 && error(
            "IRON: a matrix that is both operands of a product must be whole tiles, \
            and this $(size(first(ops).a)) one needs padding; multiply a copy of it"
        )
        return nothing
    end
    # Products that share a design share its tiles, of which a core has to hold
    # what the largest needs, and the arguments of the function that takes the
    # most. One product that does not fit is an error when its design is made.
    if staged && length(ops) > 1
        Q = maximum(op -> length(op.arguments), ops)
        Q <= max_arguments(TA, m, k) || return nothing
        staged_core(TA, TB, stages; m, k, columns.n).used <= CORE_MEMORY || return nothing
    end
    return MatMulLayout(m, k, columns.n, columns.rows, stages, TA, TB), padded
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

# The plans of this session, and what `code_world` remembers. Held while a plan is
# looked up and, the first time, made, so that a launch is compiled once however
# many tasks ask for it.
const MATMUL_PLANS = Dict{Any, Any}()
const MATMUL_PLANS_LOCK = ReentrantLock()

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

# What identifies a launch, or any run of ops: the kind of every op, the code of
# its function, and how the arrays connect them. Called with `MATMUL_PLANS_LOCK`
# held.
function launch_key(ops::AbstractVector)
    arrays = Any[]
    return [(op_kind(op), map(x -> position!(arrays, x), op_arrays(op))) for op in ops]
end

op_kind(op::MatMulOp) =
    (fused_key(op.fused), fused_world(op.fused), eltype(op.a), eltype(op.b), eltype(op.c), size(op))
# The arrays of `op`: its operands, its result and the vectors its function takes.
op_arrays(op::MatMulOp) = Any[storage(op.a), storage(op.b), op.c, filter(x -> x isa NPUArray, op.arguments)...]

"""
    matmul_plan(ops) -> MatMulPlan

The plan for a launch of the products `ops` (a vector of [`MatMulOp`](@ref)). What
identifies it is the kind of each product (its fused function, sizes and element
types) and which arrays the products share, not the arrays themselves. It is
compiled the first time it is asked for in a session and returned from then on;
the compiled design itself is also kept on disk (see [`compile`](@ref)). The
numbers in a fused function that the cores take at run time are not part of
its kind, the others are (see [`runtime_arguments`](@ref)). Defining a fused
function again, or a function it calls, makes the expression a new kind of
product with a plan of its own. Tasks may ask at the same time: a plan is made
once.

A plan keeps its design open on the device and holds the arrays it pads
operands and results in; [`IRON.empty_plans!`](@ref) releases all of them.
"""
function matmul_plan(ops::AbstractVector{MatMulOp})
    return lock(MATMUL_PLANS_LOCK) do
        get!(() -> make_plan(ops), MATMUL_PLANS, (SHAPE_GENERIC[], launch_key(ops)))
    end
end

"""
    IRON.empty_plans!()

Forget the plans of the matrix products and convolutions of this session (see
[`matmul_plan`](@ref)): close their designs on the device and let the arrays they
pad operands and results in be freed. A plan is kept for every kind of launch,
and a program that computes products of many kinds, of many sizes for example,
can call this to release what they hold. The next launch of each kind makes its
plan again, from the design kept on disk if there is one.
"""
function empty_plans!()
    lock(MATMUL_PLANS_LOCK) do
        for plan in values(MATMUL_PLANS)
            @lock plan.lock close_design!(design(plan))
        end
        empty!(MATMUL_PLANS)
        empty!(SCHEDULES)
        empty!(GENERIC_DESIGNS)
        foreach(close_design!, values(CONV_DESIGNS))
        empty!(CONV_PLANS)
        empty!(CONV_DESIGNS)
        empty!(FUSED_WORLDS)
    end
    return nothing
end

# The design a plan runs on.
design(plan::MatMulPlan) = plan.compiled isa Sequence ? plan.compiled.design : plan.compiled

function make_plan(ops::AbstractVector{MatMulOp})
    found = generic_layout(ops)
    generic = found !== nothing
    generic || (found = launch_layout(ops))
    found === nothing && error("IRON: these $(length(ops)) products cannot share a launch")
    layout, padded = found
    T = operand_type(first(ops))
    TA, TB = layout.a, layout.b
    _, uses = launch_arrays(ops)
    # The launch's buffers: the arrays used directly keep their positions, and
    # every stand-in takes the place of its array or is added at the end.
    inputs, outputs = Staged[], Staged[]
    arguments = Union{Nothing, Staged}[]
    intermediates = NPUArray[]
    # A stand-in for an operand is zero where the operand has no element.
    zeroed(X, dims) = fill!(NPUArray{X}(undef, dims), zero(X))
    for (op, stage, p, (ia, ib, ic)) in zip(ops, layout.stages, padded, uses)
        if p.a !== nothing
            push!(inputs, Staged(ia, zeroed(TA, p.a), p.blockrows, layout.m))
        end
        if p.b !== nothing
            push!(inputs, Staged(ib, zeroed(TB, p.b), size(op.b, 1), size(op.b, 1)))
        end
        if p.c !== nothing
            push!(outputs, Staged(ic, NPUArray{eltype(op.c)}(undef, p.c), p.blockrows, p.mc))
        end
        if isempty(op.arguments)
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
    stages = layout.stages
    # Whatever `aiecc` says of a design that does not fit a core, the stack is
    # what the functions fused into the launch need more of.
    function compiling(build)
        workdir = mktempdir()
        return try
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
    if generic
        # The headers are the buffer after all others.
        cols = generic_cols(stages)
        header = buffers(layout) + 1
        shared = generic_design(layout; cols, header, compiling)
        sequence = instructions(shared.compiled, generic_program(layout; cols, header, shared.shims))
        return MatMulPlan(
            layout, sequence, inputs, intermediates, arguments, outputs,
            header_array(layout; cols), ReentrantLock(),
        )
    end
    program = if is_staged(ops)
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
every size of launch has a design of its own, as every other launch does.
"""
const SHAPE_GENERIC = Ref(true)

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
    generic_layout(ops) -> Union{Nothing, Tuple{MatMulLayout, Vector}}

The layout of the launch of `ops` on a shape-generic design, a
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
function generic_layout(ops::AbstractVector{MatMulOp})
    SHAPE_GENERIC[] || return nothing
    T = operand_type(first(ops))
    # A B in chunks has a design made for its sizes.
    any(op -> is_grouped(eltype(op.b)), ops) && return nothing
    N = size(first(ops))[3]
    N >= generic_minimum(T) || return nothing
    # One plain product of `Int8` matrices that its own design takes where they
    # are runs on that design, whose taller tiles make it faster.
    if !is_staged(ops)
        plain = launch_layout(ops)
        plain !== nothing && all(p -> p.a === p.b === p.c === nothing, plain[2]) && return nothing
    end
    limit = last(tile_choices(T).m)
    any(op -> reduces_columns(op.fused) && size(op)[1] > limit, ops) && return nothing
    found = launch_layout(ops; generic = true)
    found === nothing && return nothing
    layout, _ = found
    (; groups, columns) = generic_columns(N, layout.n, layout.rows)
    # A band of A is resent for every set of tiles of B, and the tiles of the
    # result are written a stride of 32-bit words apart that the host's DMA has
    # the bits for.
    groups <= 256 || return nothing
    OC = any(s -> s.out === T, layout.stages) ? T : acctype(T)
    for s in layout.stages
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
const GENERIC_DESIGNS = Dict{Any, GenericDesign}()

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
    generic_design(layout; cols, header, compiling) -> GenericDesign

The shape-generic design of launches of the kind that is laid out as `layout`
(see [`generic_layout`](@ref)) on `cols` columns of cores with `header` host
buffers: compiled the first time it is asked for in a session, or taken from the
on-disk cache, which holds one design for every kind whatever the sizes (see
[`GenericLayout`](@ref)). `compiling(build)` calls `build(workdir)`, which runs
`aiecc` in `workdir`. Called with `MATMUL_PLANS_LOCK` held.
"""
function generic_design(
        layout::MatMulLayout; cols::Integer, header::Integer, compiling = build -> build(mktempdir()),
    )
    return get!(GENERIC_DESIGNS, generic_kind(layout; cols, header)) do
        program = generic_program(layout; cols, header, canonical = true)
        compiled = compiling(workdir -> compile(program; workdir, checkpoint = true))
        GenericDesign(compiled, shim_columns(compiled.checkpoint.design))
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
                found = generic_layout([MatMulOp(nothing, array(Float32, M, N), array(T, M, k), array(T, k, N), Any[])])
                found === nothing && error(
                    "IRON: a product of $M rows and $N columns does not run on a \
                    shape-generic design" * (SHAPE_GENERIC[] ? "" : ": `IRON.SHAPE_GENERIC[]` is off")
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
        @lock MATMUL_PLANS_LOCK generic_design(layout; cols, header = 4)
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

# Gather the vector arguments of the function of `op`, each a vector, a matrix of
# one column or a number for every row, into `gathered`, for the product `stage`
# of a design laid out as `layout`. Where A is decoded, they go into its tiles as
# bytes (see `write_arguments!`).
function gather_arguments!(gathered::Staged, op::MatMulOp, layout::MatMulLayout, stage::MatMulStage)
    decoded = is_decoded(layout.a)
    values = decoded ? zeros(operand_type(op), stage.M, length(op.arguments)) : nothing
    for (q, x) in enumerate(op.arguments)
        if x isa Float32
            decoded ? float32_bits!(view(values, :, q), x) : gather!(gathered, q, x)
            continue
        end
        column = if x isa Number
            fill(x, size(op.c, 1))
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

(plan::MatMulPlan)(ops::AbstractVector{MatMulOp}) = @lock plan.lock launch!(plan, ops)

# Fail if a product of `ops` reads an array without defined contents, where each
# reads what the ones before it store, and mark their results defined: each
# stores all of its own.
function define_results!(ops::AbstractVector{MatMulOp})
    for op in ops
        check_defined(storage(op.a))
        check_defined(storage(op.b))
        foreach(x -> x isa NPUArray && check_defined(x), op.arguments)
        op.c.undefined = nothing
    end
    return nothing
end

function launch!(plan::MatMulPlan, ops::AbstractVector{MatMulOp})
    define_results!(ops)
    arrays, uses = launch_arrays(ops)
    buffers = Vector{NPUArray}(arrays)
    for s in plan.inputs
        stage_in!(s, arrays[s.index])
        buffers[s.index] = s.padded
    end
    for s in plan.outputs
        buffers[s.index] = s.padded
    end
    for (op, stage, gathered) in zip(ops, plan.layout.stages, plan.arguments)
        gathered === nothing && continue
        gather_arguments!(gathered, op, plan.layout, stage)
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

# --- launches ---------------------------------------------------------------------

# The products of the `@fuse` expression being evaluated by this task, which run
# as one launch when the expression ends or the host needs one of their arrays.
const PENDING_KEY = :IRON_pending_products

pending() = get(task_local_storage(), PENDING_KEY, nothing)::Union{Nothing, Vector{Any}}

"""
    flush!()

Run the matrix products and convolutions that the current [`@fuse`](@ref)
expression has collected so far. Everything that reads or writes an
[`NPUArray`](@ref) on the host calls this first, so they are only ever late, never
out of order.

Consecutive products run as one launch where they can share a design: products of
`BFloat16` matrices with the same number of columns, of which none takes a padded
copy of another's result. Consecutive convolutions of batches of one size run as
one launch of their own. Others run as launches of their own, in order.

If a launch fails, the destinations of its products and convolutions and of all
those after it are left without defined contents, and using them is an error (see
[`NPUArray`](@ref)); the error of the launch is rethrown.
"""
function flush!()
    queue = pending()
    (queue === nothing || isempty(queue)) && return nothing
    # Emptied first: running a launch reads arrays, which flushes.
    ops = copy(queue)
    empty!(queue)
    run_ops!(ops)
    return nothing
end

# The launches of every kind of run of ops met so far, as the ops of each.
const SCHEDULES = Dict{Any, Vector{UnitRange{Int}}}()

# The products and convolutions `ops` as launches: as few as they can share, each
# of consecutive ops. What can share one is worked out once for a kind of run.
function schedule(ops::AbstractVector)
    length(ops) == 1 && return [1:1]
    return lock(MATMUL_PLANS_LOCK) do
        get!(SCHEDULES, (SHAPE_GENERIC[], launch_key(ops))) do
            launches, start = UnitRange{Int}[], 1
            for i in 2:(length(ops) + 1)
                (i <= length(ops) && shares_launch(ops[start:(i - 1)], ops[i])) && continue
                push!(launches, start:(i - 1))
                start = i
            end
            launches
        end
    end
end

# Run `op` with the other ops of the `@fuse` expression being evaluated, or now
# if there is none.
function enqueue!(op)
    queue = pending()
    queue === nothing ? run_ops!([op]) : push!(queue, op)
    return nothing
end

# Run the products and convolutions `ops` in order, as the launches of their
# `schedule`. If one fails, what the ops from its launch on were to store is
# marked undefined.
function run_ops!(ops::AbstractVector)
    done = 0
    try
        for launch in schedule(ops)
            run_launch(ops[launch])
            done = last(launch)
        end
    catch
        for op in ops[(done + 1):end]
            destination(op).undefined = "the $(op_name(op)) that was to store into it \
                did not complete, as its launch, or one before it, failed"
        end
        rethrow()
    end
    return nothing
end

# Whether `op` can run in one launch with the ops `launch`: on a shape-generic
# design, or on one made for their sizes, as `make_plan` then lays them out.
function shares_launch(launch, op::MatMulOp)
    all(x -> x isa MatMulOp, launch) || return false
    ops = MatMulOp[launch; op]
    return generic_layout(ops) !== nothing || launch_layout(ops) !== nothing
end

destination(op::MatMulOp) = op.c
op_name(::MatMulOp) = "matrix product"

function run_launch(launch)
    if all(x -> x isa ConvOp, launch)
        ops = ConvOp[launch...]
        conv_plan(ops)(ops)
    else
        ops = MatMulOp[launch...]
        matmul_plan(ops)(ops)
    end
    return nothing
end

"""
    fusing(f, args...)

Call `f(args...)` with the matrix products it computes collected into as few
launches as possible; this is what [`@fuse`](@ref) wraps its expression in. The
products have run when `fusing` returns.
"""
function fusing(f, args...)
    pending() === nothing || return f(args...)
    storage = task_local_storage()
    storage[PENDING_KEY] = Any[]
    try
        result = f(args...)
        flush!()
        return result
    finally
        delete!(storage, PENDING_KEY)
    end
end

# Compute `fused` of the product `p` and `arguments` into `c`: now, or with the
# other products of the `@fuse` expression being evaluated. Without a function, a
# `c` of another element type than the product's is a conversion, which is a fused
# function too.
function fused_matmul!(c::NPUArray, fused, p::MatMul{S, T}, arguments) where {S, T}
    size(c) == size(p) || throw(
        DimensionMismatch("the product has dimensions $(size(p)) but its destination has $(size(c))")
    )
    (c === p.a || c === p.b || any(x -> x === c, arguments)) && error(
        "IRON: the destination of a matrix product cannot be one of its operands"
    )
    fused === nothing && eltype(c) !== S && (fused = identity_epilogue(S, 2))
    if T === Int8 && fused isa Epilogue
        # What the cores apply 16 lanes at a time is the function up to the
        # narrowing of an `Int8` result, and it leaves the product an `Int32`.
        inner = eltype(c) === Int8 ? first(narrowing(fused)) : fused
        result_eltype(inner, S) === S || error(
            "IRON: the function fused into a product of Int8 matrices computes \
            Int32 values from it, which `shift_round_saturate` can then narrow"
        )
    end
    enqueue!(MatMulOp(fused, c, p.a, p.b, collect(Any, arguments)))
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

# `x`, or the least exponent of a softmax if that is larger. A function rather
# than `max` with a number, which would be taken at run time, and could not be
# in a pass over long columns.
above_softmax_floor(x) = max(x, SOFTMAX_FLOOR)
