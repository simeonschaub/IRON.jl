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
    fused::Union{Nothing, Fused}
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

A matrix that the layout can use where it is, is. Any other is copied to or from a
zero-padded buffer of the plan's own on every call, as the vector arguments of
fused functions, and the numbers the cores take at run time, always are. Calls of a plan from several tasks run one after
another, each with the plan's buffers to itself; what the tasks do with the arrays
they pass is theirs to coordinate.
"""
struct MatMulPlan
    layout::MatMulLayout
    compiled::CompiledProgram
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
    # Held for a call: the stand-ins are the plan's.
    lock::ReentrantLock
end

# The distinct operands and results of `ops` in order of first appearance, and for
# each op the positions of its A, B and C among them.
function launch_arrays(ops::AbstractVector{MatMulOp})
    arrays = NPUArray[]
    function position(x)
        i = findfirst(y -> y === x, arrays)
        i === nothing || return i
        push!(arrays, x)
        return length(arrays)
    end
    uses = [(position(storage(op.a)), position(storage(op.b)), position(op.c)) for op in ops]
    return arrays, uses
end

# The layout of a launch of `ops` and how each array is used in it, or `nothing`
# if the ops cannot share a launch. `stage` is what is needed to make the plan:
# for every op, the sizes of padded stand-ins for A, B and C (`nothing` where the
# array is used directly).
function launch_layout(ops::AbstractVector{MatMulOp})
    T = operand_type(first(ops))
    all(op -> operand_type(op) === T, ops) || return nothing
    # The products of a launch share its FIFOs, and so what their operands are
    # stored as.
    TA, TB = eltype(first(ops).a), eltype(first(ops).b)
    all(op -> eltype(op.a) === TA && eltype(op.b) === TB, ops) || return nothing
    N = size(first(ops))[3]
    all(op -> size(op)[3] == N, ops) || return nothing
    staged = is_staged(ops)
    choices = tile_choices(T)
    # The staged design keeps a tile of the product next to the one it sends.
    (T === Int8 && staged) && (choices = (m = 16:16:64, k = choices.k, n = choices.n))
    S = acctype(T)
    # A B in chunks is used as it is stored: its tiles are whole chunks, and what
    # it is padded to are the columns of the product.
    columns = if is_grouped(TB)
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
    plain = staged ? inner_layouts(T, [size(op)[2] for op in ops]) :
        [inner_layout(T, size(op)[2]) for op in ops]
    # The length along K the design is given. Operands in chunks are used as they
    # are stored, and the other one is padded to that; a run of bytes starts on a
    # 32-bit word.
    inner = map(ops, plain) do op, i
        is_grouped(TB) && return (k = BAND_ROWS, K = stored_size(TB, size(op.b))[1])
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

    _, uses = launch_arrays(ops)
    stages = MatMulStage[]
    padded = []
    # A B in chunks is used as it is stored, whatever the sizes.
    padded_b(K, N) = (is_grouped(TB) || (K.K == K.given && columns.N == N)) ? nothing : (K.K, columns.N)
    # Where a block of rows may start in A's buffer: on a 32-bit word.
    aligned(rows) = rows % (4 ÷ gcd(4, sizeof(TA))) == 0
    for (op, l, i, (ia, ib, ic)) in zip(ops, rowlayouts, inner, uses)
        M, K, _ = size(op)
        O = eltype(op.c)
        mc = m * sizeof(OC) ÷ sizeof(O)
        if is_grouped(TA)
            rows = stored_size(TA, size(op.a))[1]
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
            inplace = T === BFloat16 && mc == m && M >= m && aligned(M - m)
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
        fused, pass = op.fused, nothing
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
        end
        push!(
            stages, MatMulStage(;
                M = rows, l.bands, l.cols, l.tilerows, i.K, columns.N, fused, out = O,
                a = ia, b = ib, c = ic, columns = pass,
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
        any(x -> x isa NPUArray && same_buffer(x, op.c), later.arguments)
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
function column_pass(fused::Fused, M::Integer, Mc::Integer, columns, cols::Integer; out::Integer)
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
const MATMUL_PLANS = Dict{Any, MatMulPlan}()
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

# The same for the functions of the fused tree `Tree`, called as `node_type` says.
tree_world(Tree, S, T) = UInt(0)
tree_world(::Type{Columnwise{F, M, X}}, S, T) where {F, M, X} = tree_world(X, S, T)
function tree_world(::Type{Apply{F, A}}, S, T) where {F, A}
    world = maximum(P -> tree_world(P, S, T), A.parameters; init = UInt(0))
    F <: Type && return world
    types = Tuple{Any[node_type(P, S, T) for P in A.parameters]...}
    return max(world, code_world(F.instance, types))
end

# Per fused function and operand type: the world age it was last looked at in,
# and its `tree_world` then.
const FUSED_WORLDS = Dict{Tuple{Fused, Type}, Tuple{UInt, UInt}}()

# The world age since which the functions of `fused` are what they are now. A
# plan is for that code: defining one of the functions again, or anything they
# call, gives the same expression another plan.
function fused_world(fused::Fused, ::Type{T}) where {T}
    now = Base.get_world_counter()
    checked, world = get(FUSED_WORLDS, (fused, T), (UInt(0), UInt(0)))
    if checked != now
        world = tree_world(typeof(fused).parameters[1], acctype(T), T)
        FUSED_WORLDS[(fused, T)] = (now, world)
    end
    return world
end
fused_world(::Nothing, ::Type) = UInt(0)

# What identifies a launch: the kind of every op, the code of its function, and
# how the arrays connect them. Called with `MATMUL_PLANS_LOCK` held.
function launch_key(ops::AbstractVector{MatMulOp})
    _, uses = launch_arrays(ops)
    return [
        (
            op.fused, fused_world(op.fused, operand_type(op)), eltype(op.a), eltype(op.b),
            eltype(op.c), size(op), use, length(op.arguments),
        ) for (op, use) in zip(ops, uses)
    ]
end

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
        get!(() -> make_plan(ops), MATMUL_PLANS, launch_key(ops))
    end
end

"""
    IRON.empty_plans!()

Forget the plans of the matrix products of this session (see
[`matmul_plan`](@ref)): close their designs on the device and let the arrays they
pad operands and results in be freed. A plan is kept for every kind of launch,
and a program that computes products of many kinds, of many sizes for example,
can call this to release what they hold. The next launch of each kind makes its
plan again, from the design kept on disk if there is one.
"""
function empty_plans!()
    plans = lock(MATMUL_PLANS_LOCK) do
        plans = collect(values(MATMUL_PLANS))
        empty!(MATMUL_PLANS)
        empty!(FUSED_WORLDS)
        plans
    end
    # Other tasks can launch while this waits for the runs of the plans.
    foreach(plan -> @lock(plan.lock, close_design!(plan.compiled)), plans)
    return nothing
end

function make_plan(ops::AbstractVector{MatMulOp})
    found = launch_layout(ops)
    found === nothing && error("IRON: these $(length(ops)) products cannot share a launch")
    layout, padded = found
    T = operand_type(first(ops))
    TA, TB = layout.a, layout.b
    arrays, uses = launch_arrays(ops)
    # The launch's buffers: the arrays used directly keep their positions, and
    # every stand-in takes the place of its array or is added at the end.
    inputs, outputs = Staged[], Staged[]
    arguments = Union{Nothing, Staged}[]
    intermediates = NPUArray[]
    stages = MatMulStage[]
    extra = length(arrays)
    # The buffers after the arrays: the arguments of the functions, then the
    # products kept for a pass over their columns.
    kept = extra + count(op -> !isempty(op.arguments), ops)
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
        e = 0
        if isempty(op.arguments)
            push!(arguments, nothing)
        else
            # Laid out like a padded A, whether A itself is padded or not. Where A
            # is decoded, they are bytes: a tile of A for every block of rows.
            gathered = is_decoded(TA) ? zeroed(
                    TA, (
                        stage.bands * stage.cols * chunk_rows(TA, layout.m),
                        layout.k ÷ chunk_columns(TA, layout.m),
                    ),
                ) : zeroed(T, (stage.M, layout.k))
            push!(arguments, Staged(0, gathered, p.blockrows, layout.m))
            e = (extra += 1)
        end
        c = stage.c
        if p.intermediate !== nothing
            push!(intermediates, NPUArray{stage.out}(undef, p.intermediate))
            c = (kept += 1)
        end
        push!(
            stages, MatMulStage(;
                stage.M, stage.bands, stage.cols, stage.tilerows, stage.K, stage.N,
                stage.fused, stage.out, stage.a, stage.b, c, arguments = e, stage.columns,
            )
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
    compiled = compile_launch(program) do short
        "the cores need $(short.needed) bytes of stack for the functions \
        fused into this launch, and its tiles of $(layout.m) x $(layout.k) of $TA, \
        $(layout.k) x $(layout.n) of $TB and $(layout.m) x $(layout.n) leave \
        $(short.given) of a core's $CORE_MEMORY bytes"
    end
    return MatMulPlan(
        MatMulLayout(layout.m, layout.k, layout.n, layout.rows, stages, TA, TB), compiled,
        inputs, intermediates, arguments, outputs, ReentrantLock(),
    )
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

# The `Int32` arguments of a function fused into a product of `Int8` matrices
# travel in a tile of A's, as bytes. A core holds that tile as strips of 8 rows,
# and applies the function to two columns of a strip of the product at a time: 16
# lanes, which are the strip's 8 rows twice. So for each strip the 8 values of
# argument `q` are stored twice in a row as 64 bytes, which run down the 8 rows
# of the strip and then along the 8 columns from `8 * (q - 1) + 1`.
function gather!(gathered::Staged, q::Integer, x::AbstractVector{Int32})
    bytes = gathered.padded.data
    rows = zeros(Int32, size(bytes, 1))
    copy_blocks!(rows, x, gathered, false)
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
    rotate!(gathered.padded)
    host_write!(gathered.padded)
    decoded = is_decoded(layout.a)
    values = decoded ? zeros(operand_type(op), stage.M, length(op.arguments)) : nothing
    for (q, x) in enumerate(op.arguments)
        column = if x isa Number
            fill(x, size(op.c, 1))
        else
            host_read!(x)
            vec(x.data)
        end
        decoded ? copy_blocks!(view(values, :, q), column, gathered, false) :
            gather!(gathered, q, column)
    end
    decoded && write_arguments!(gathered.padded.data, values, layout.m, chunk_rows(layout.a, layout.m))
    host_wrote!(gathered.padded)
    return nothing
end

# Copy `x` to its stand-in, which unfinished runs no longer use (see `rotate!`).
function stage_in!(s::Staged, x::NPUArray)
    rotate!(s.padded)
    host_read!(x)
    host_write!(s.padded)
    copy_blocks!(s.padded.data, x.data, s, false)
    host_wrote!(s.padded)
    return nothing
end

# Copy the stand-in of `x` back to it once the launch has stored into it: work for the
# host that runs when `x` is next used (see `defer_host!`).
function stage_out!(x::NPUArray, s::Staged)
    padded, data = s.padded.data, x.data
    defer_host!(() -> copy_blocks!(padded, data, s, true), s.padded, x; reason = LAUNCH_FAILED)
    return nothing
end

# How a launch uses its `arrays`: `uses` has for each of its products or convolutions the
# positions of the arrays it reads and, last, of the one it stores all of. What an earlier
# one stores, into the array or a `reshape` of it, is not read as it was before the launch.
function launch_uses(arrays, uses)
    reads, writes = falses(length(arrays)), falses(length(arrays))
    stored(i) = any(j -> writes[j] && arrays[j].shared === arrays[i].shared, eachindex(arrays))
    for positions in uses
        foreach(i -> reads[i] |= !stored(i), positions[1:(end - 1)])
        writes[last(positions)] = true
    end
    return ArrayUse[ArrayUse(a, r, w) for (a, r, w) in zip(arrays, reads, writes)]
end

(plan::MatMulPlan)(ops::AbstractVector{MatMulOp}) = @lock plan.lock launch!(plan, ops)

function launch!(plan::MatMulPlan, ops::AbstractVector{MatMulOp})
    arrays, uses = launch_arrays(ops)
    buffers = Vector{NPUArray}(arrays)
    for s in plan.inputs
        stage_in!(s, arrays[s.index])
        buffers[s.index] = s.padded
    end
    for s in plan.outputs
        # One that the copy back from the launch before still reads has a spare.
        buffers[s.index] = rotate!(s.padded; keep = false)
    end
    launched = launch_uses(buffers, uses)
    for (op, stage, gathered) in zip(ops, plan.layout.stages, plan.arguments)
        gathered === nothing && continue
        gather_arguments!(gathered, op, plan.layout, stage)
        push!(launched, ArrayUse(gathered.padded, true, false))
    end
    append!(launched, ArrayUse(a, false, true) for a in plan.intermediates)
    launch_instructions!(plan.compiled, launched)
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
copy of another's result, reads one through another array of its buffer, such as
a `reshape`, or stores into the buffer of another's result or of an operand of one
before it. Consecutive
convolutions of batches of one size run as one launch of their own, under the same
conditions, and none of their weights or fused arrays may be what another of the
launch stores, since those are packed on the host before the launch. Others run as
launches of their own, in order.

If a launch cannot be submitted, its error is rethrown, and the destinations of its
products and convolutions and of all those after it are left without defined
contents: using them is an error (see [`NPUArray`](@ref)). If one fails on the
device, that is so of what it, and the launches that read its results, were to
store, and its error is thrown where such a result is used or by
[`IRON.synchronize`](@ref).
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

# Run the products and convolutions `ops` in order, as few launches as they can
# share. If one fails, what the ops from its launch on were to store is marked
# undefined.
function run_ops!(ops::AbstractVector)
    start = 1
    try
        for i in 2:(length(ops) + 1)
            (i <= length(ops) && shares_launch(ops[start:(i - 1)], ops[i])) && continue
            run_launch(ops[start:(i - 1)])
            start = i
        end
    catch
        for op in ops[start:end]
            undefine!(
                destination(op), "the $(op_name(op)) that was to store into it did not complete, as its launch, \
                or one before it, failed"
            )
        end
        rethrow()
    end
    return nothing
end

# Whether `op` can run in one launch with the ops `launch`.
shares_launch(launch, op::MatMulOp) =
    all(x -> x isa MatMulOp, launch) && !clashes(launch, op) &&
    launch_layout(MatMulOp[launch; op]) !== nothing

# Whether `op` stores into a buffer that an op of `launch` reads, or reads or stores
# one that an op of `launch` stores into through another array, such as a `reshape`.
# A launch reads the operands of its ops as it stores the results of others. It knows
# what its ops store by the array, reads a copy made before it starts of an array it
# pads, and stores the results that it pads from copies, one after another.
function clashes(launch, op)
    c = destination(op)
    any(x -> any(r -> same_buffer(r, c), read_arrays(x)), launch) && return true
    stored = NPUArray[destination(x) for x in launch]
    return any(push!(read_arrays(op), c)) do r
        any(s -> s !== r && same_buffer(s, r), stored)
    end
end
read_arrays(op::MatMulOp) = NPUArray[storage(op.a), storage(op.b), (x for x in op.arguments if x isa NPUArray)...]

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
    # The launch reads its operands as it stores, so no operand may be of the
    # destination's buffer: the array, a `reshape` of it, or one it is a `reshape` of.
    aliases(x) = x isa NPUArray && same_buffer(x, c)
    (aliases(storage(p.a)) || aliases(storage(p.b)) || any(aliases, arguments)) && error(
        "IRON: the destination of a matrix product cannot be one of its operands, \
        or an array of the same buffer as one, such as a `reshape`"
    )
    fused === nothing && eltype(c) !== S && (fused = Fused{Product, 0}())
    if T === Int8 && fused !== nothing
        # What the cores apply 16 lanes at a time is the function up to the
        # narrowing of an `Int8` result, and it leaves the product an `Int32`.
        tree = typeof(fused).parameters[1]
        eltype(c) === Int8 && (tree = first(narrowing(tree, Int8)))
        (tree === Product || node_type(tree, S, T) === Vec{16, S}) || error(
            "IRON: the function fused into a product of Int8 matrices computes \
            Int32 values from it, which `shift_round_saturate` can then narrow"
        )
    end
    op = MatMulOp(fused, c, p.a, p.b, collect(Any, arguments))
    queue = pending()
    if queue === nothing
        run_ops!([op])
    else
        push!(queue, op)
    end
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
