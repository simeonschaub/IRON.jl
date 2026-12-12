# Matrix products of `NPUArray`s of any size: choosing the tiles and the part of
# the array for each product, padding what does not fit them, running the products
# of one `@fuse` expression as one launch, and keeping the compiled design for the
# next launch of the same kind.

"""
    MatMulOp

One product to compute: `c = fused(a * b, arguments...)`, or `c = a * b` when
`fused` is `nothing`.
"""
struct MatMulOp
    fused::Union{Nothing, Fused}
    c::NPUArray
    a::NPUArray
    b::NPUArray
    arguments::Vector{NPUArray}
end

Base.size(op::MatMulOp) = (size(op.a, 1), size(op.a, 2), size(op.b, 2))
operand_type(op::MatMulOp) = eltype(op.a)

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
# A band of A is resent for every `rows * n` columns of B, at most 256 times.
function column_layout(N::Integer, choices)
    candidates = [
        begin
            padded = cld(N, rows * n) * rows * n
            (padded ÷ rows, padded, -n) => (n, rows, padded)
        end for n in choices, rows in 1:4 if cld(N, rows * n) <= 256
    ]
    isempty(candidates) && error(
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
# `Int8` unless it is one plain product, which has a design of its own with
# taller tiles.
function is_staged(ops::AbstractVector{MatMulOp})
    T = operand_type(first(ops))
    op = first(ops)
    return T !== Int8 || length(ops) > 1 || op.fused !== nothing || eltype(op.c) !== acctype(T)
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
fused functions always are. Calls of a plan from several tasks run one after
another, each with the plan's buffers to itself; what the tasks do with the arrays
they pass is theirs to coordinate.
"""
struct MatMulPlan
    layout::MatMulLayout
    compiled::CompiledProgram
    # Stand-ins for operands, by position among the launch's arrays (the A, B and C
    # of the ops in order of first appearance).
    inputs::Vector{Staged}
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
    uses = [(position(op.a), position(op.b), position(op.c)) for op in ops]
    return arrays, uses
end

# The layout of a launch of `ops` and how each array is used in it, or `nothing`
# if the ops cannot share a launch. `stage` is what is needed to make the plan:
# for every op, the sizes of padded stand-ins for A, B and C (`nothing` where the
# array is used directly).
function launch_layout(ops::AbstractVector{MatMulOp})
    T = operand_type(first(ops))
    all(op -> operand_type(op) === T, ops) || return nothing
    N = size(first(ops))[3]
    all(op -> size(op)[3] == N, ops) || return nothing
    staged = is_staged(ops)
    choices = tile_choices(T)
    # The staged design keeps a tile of the product next to the one it sends.
    (T === Int8 && staged) && (choices = (m = 16:16:64, k = choices.k, n = choices.n))
    S = acctype(T)
    columns = column_layout(N, choices.n)
    OC = any(op -> eltype(op.c) === T, ops) ? T : S
    # Results of `Int8` products go through the result FIFOs in one element type.
    (T === Int8 && !all(op -> eltype(op.c) === eltype(first(ops).c), ops)) && return nothing
    # A result of the accumulation type that shares the FIFOs with narrower ones
    # takes two of their elements each, so half as many rows fit a tile.
    rowlayouts = map(ops) do op
        O = eltype(op.c)
        (O === OC || O === S) || error(
            "IRON: a product of $T matrices is stored as $S, or as $T by a fused \
            conversion; got a destination of $O"
        )
        limit = O === OC ? last(choices.m) : last(choices.m) ÷ 2
        row_layout(size(op)[1], filter(<=(limit), choices.m))
    end
    m = maximum(zip(ops, rowlayouts)) do (op, l)
        l.tilerows * sizeof(eltype(op.c)) ÷ sizeof(OC)
    end
    # Such a result is stored two elements of the tile at a time, in vectors of
    # 32, which a column of the tile must be a whole number of.
    any(op -> eltype(op.c) !== OC, ops) && (m = cld(m, 32) * 32)
    inner = staged ? inner_layouts(T, [size(op)[2] for op in ops]) :
        [inner_layout(T, size(op)[2]) for op in ops]
    k = first(inner).k
    all(i -> i.k == k, inner) || return nothing

    _, uses = launch_arrays(ops)
    stages = MatMulStage[]
    padded = []
    for (op, l, i, (ia, ib, ic)) in zip(ops, rowlayouts, inner, uses)
        M, K, _ = size(op)
        O = eltype(op.c)
        mc = m * sizeof(OC) ÷ sizeof(O)
        # Whole tiles of the design, in blocks that may overlap, let A and the
        # result be used where they are, on fewer columns of the array if need be.
        inplace = T === BFloat16 && mc == m && M >= m && iseven(M - m)
        if inplace
            blocks = cld(M, m)
            bands = cld(blocks, 8)
            l = (bands = bands, cols = cld(blocks, bands), tilerows = m)
        end
        blocks = l.bands * l.cols
        inplace = inplace || (blocks * m == M && l.tilerows == m)
        rows = inplace ? M : blocks * m
        direct_a = i.K == K && inplace
        direct_b = i.K == K && columns.N == N
        direct_c = columns.N == N && (mc == m ? inplace : blocks * mc == M && l.tilerows == mc)
        push!(
            padded, (
                a = direct_a ? nothing : (rows, i.K), b = direct_b ? nothing : (i.K, columns.N),
                c = direct_c ? nothing : (rows * mc ÷ m, columns.N),
                # How the rows of a padded A or result are laid out: in blocks of
                # `blockrows` rows of the array, `m` (or `mc`) rows apart.
                blockrows = inplace ? M : l.tilerows, mc = mc,
            )
        )
        push!(
            stages, MatMulStage(;
                M = rows, l.bands, l.cols, l.tilerows, i.K, columns.N, fused = op.fused, out = O,
                a = ia, b = ib, c = ic,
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
    return MatMulLayout(m, k, columns.n, columns.rows, stages), padded
end

# The plans of this session, and what `code_world` remembers. Held while a plan is
# looked up and, the first time, made, so that a launch is compiled once however
# many tasks ask for it.
const MATMUL_PLANS = Dict{Any, MatMulPlan}()
const MATMUL_PLANS_LOCK = ReentrantLock()

# The world age since which the code of `f` for arguments of `types`, with
# everything it calls, is what it is now: Julia's own record of it, in the code
# instance its inference keeps for the call. Without one, the current world age.
function code_world(@nospecialize(f), @nospecialize(types::Type{<:Tuple}))
    Base.promote_op(f, types.parameters...)
    world = Base.get_world_counter()
    instance = Base.method_instance(f, types; world)
    (instance === nothing || !isdefined(instance, :cache)) && return world
    code = instance.cache
    while !(code.owner === nothing && code.min_world <= world <= code.max_world)
        isdefined(code, :next) || return world
        code = code.next
    end
    return max(code.min_world, instance.def.primary_world)
end

# The same for the functions of the fused tree `Tree`, called as `node_type` says.
tree_world(Tree, S, T) = UInt(0)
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
            op.fused, fused_world(op.fused, eltype(op.a)), eltype(op.a), eltype(op.c),
            size(op), use, length(op.arguments),
        ) for (op, use) in zip(ops, uses)
    ]
end

"""
    matmul_plan(ops) -> MatMulPlan

The plan for a launch of the products `ops` (a vector of [`MatMulOp`](@ref)). What
identifies it is the kind of each product (its fused function, sizes and element
types) and which arrays the products share, not the arrays themselves. It is
compiled the first time it is asked for in a session and returned from then on;
the compiled design itself is also kept on disk (see [`compile`](@ref)). Defining
a fused function again, or a function it calls, makes the expression a new kind
of product with a plan of its own. Tasks may ask at the same time: a plan is made
once.
"""
function matmul_plan(ops::AbstractVector{MatMulOp})
    return lock(MATMUL_PLANS_LOCK) do
        get!(() -> make_plan(ops), MATMUL_PLANS, launch_key(ops))
    end
end

function make_plan(ops::AbstractVector{MatMulOp})
    found = launch_layout(ops)
    found === nothing && error("IRON: these $(length(ops)) products cannot share a launch")
    layout, padded = found
    T = operand_type(first(ops))
    arrays, uses = launch_arrays(ops)
    # The launch's buffers: the arrays used directly keep their positions, and
    # every stand-in takes the place of its array or is added at the end.
    inputs, outputs = Staged[], Staged[]
    arguments = Union{Nothing, Staged}[]
    stages = MatMulStage[]
    extra = length(arrays)
    # A stand-in for an operand is zero where the operand has no element.
    zeroed(dims) = fill!(NPUArray{T}(undef, dims), zero(T))
    for (op, stage, p, (ia, ib, ic)) in zip(ops, layout.stages, padded, uses)
        if p.a !== nothing
            push!(inputs, Staged(ia, zeroed(p.a), p.blockrows, layout.m))
        end
        if p.b !== nothing
            push!(inputs, Staged(ib, zeroed(p.b), size(op.b, 1), size(op.b, 1)))
        end
        if p.c !== nothing
            push!(outputs, Staged(ic, NPUArray{eltype(op.c)}(undef, p.c), p.blockrows, p.mc))
        end
        e = 0
        if isempty(op.arguments)
            push!(arguments, nothing)
        else
            # Laid out like a padded A, whether A itself is padded or not.
            gathered = zeroed((stage.M, layout.k))
            push!(arguments, Staged(0, gathered, p.blockrows, layout.m))
            e = (extra += 1)
        end
        push!(
            stages, MatMulStage(;
                stage.M, stage.bands, stage.cols, stage.tilerows, stage.K, stage.N,
                stage.fused, stage.out, stage.a, stage.b, stage.c, arguments = e,
            )
        )
    end
    program = if is_staged(ops)
        matmul_program(T, stages; layout.m, layout.k, layout.n, layout.rows)
    else
        s = only(stages)
        matmul_program(
            T, s.M, s.K, s.N;
            layout.m, layout.k, layout.n, layout.rows, s.cols,
        )
    end
    return MatMulPlan(
        MatMulLayout(layout.m, layout.k, layout.n, layout.rows, stages), compile(program),
        inputs, arguments, outputs, ReentrantLock(),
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

function launch!(plan::MatMulPlan, ops::AbstractVector{MatMulOp})
    arrays, uses = launch_arrays(ops)
    buffers = Vector{NPUArray}(arrays)
    for s in plan.inputs
        stage_in!(s, arrays[s.index])
        buffers[s.index] = s.padded
    end
    for s in plan.outputs
        buffers[s.index] = s.padded
    end
    for (op, gathered) in zip(ops, plan.arguments)
        gathered === nothing && continue
        for (q, x) in enumerate(op.arguments)
            _bo_sync_from_device(x.bo)
            gather!(gathered, q, x.data)
        end
        _bo_sync_to_device(gathered.padded.bo)
        push!(buffers, gathered.padded)
    end
    run!(plan.compiled, buffers...; sync = false)
    for s in plan.outputs
        stage_out!(arrays[s.index], s)
    end
    return nothing
end

# --- launches ---------------------------------------------------------------------

# The `@fuse` expression being evaluated by a task: its products that have not run
# yet, which run as one launch when the expression ends or the host needs one of
# their arrays, and the arrays it took from the pool for intermediate results,
# which go back there when it ends.
struct FuseScope
    ops::Vector{MatMulOp}
    temporaries::Vector{NPUArray}
end

const PENDING_KEY = :IRON_pending_products

pending() = get(task_local_storage(), PENDING_KEY, nothing)::Union{Nothing, FuseScope}

# --- intermediate results ---------------------------------------------------------

# Arrays that held the intermediate results of `@fuse` expressions which have
# ended, by element type and size, least recently returned first. Allocating a
# buffer on the device takes about as long per megabyte as a launch moves it, so
# an expression evaluated again takes its intermediates from here.
const ARRAY_POOL = Tuple{Type, Dims, NPUArray}[]
const ARRAY_POOL_LOCK = ReentrantLock()

# The most memory the pool holds on to, in bytes.
const ARRAY_POOL_LIMIT = 512 * 1024^2

"""
    empty_pool!()

Let go of the arrays kept for the intermediate results of [`@fuse`](@ref)
expressions.
"""
empty_pool!() = (lock(() -> empty!(ARRAY_POOL), ARRAY_POOL_LOCK); nothing)

# An array for an intermediate result of the current `@fuse` expression: from the
# pool if it has one of this kind. Its contents are whatever they were.
function temporary(::Type{T}, dims::Dims) where {T}
    scope = pending()
    scope === nothing && return _npu_empty(T, dims)
    x = lock(ARRAY_POOL_LOCK) do
        i = findlast(((S, d, _),) -> S === T && d == dims, ARRAY_POOL)
        i === nothing ? nothing : popat!(ARRAY_POOL, i)[3]
    end
    x === nothing && (x = _npu_empty(T, dims))
    push!(scope.temporaries, x)
    return x
end

"""
    keep!(x)

Take `x` off the intermediate results of the current [`@fuse`](@ref) expression,
if it is one: something other than a matrix product of the expression has seen
it, so it is not reused when the expression ends.
"""
function keep!(x::NPUArray)
    scope = pending()
    scope === nothing || filter!(y -> y !== x, scope.temporaries)
    return x
end
keep!(x) = x

# Return the intermediate results of `scope`, which has ended, to the pool.
function release!(scope::FuseScope)
    lock(ARRAY_POOL_LOCK) do
        for x in scope.temporaries
            sizeof(x.data) <= ARRAY_POOL_LIMIT || continue
            push!(ARRAY_POOL, (eltype(x), size(x), x))
        end
        while sum(((_, _, x),) -> sizeof(x.data), ARRAY_POOL; init = 0) > ARRAY_POOL_LIMIT
            popfirst!(ARRAY_POOL)
        end
    end
    empty!(scope.temporaries)
    return nothing
end

"""
    flush!()

Run the matrix products that the current [`@fuse`](@ref) expression has collected
so far. Everything that reads or writes an [`NPUArray`](@ref) on the host calls
this first, so the products are only ever late, never out of order.

Consecutive products run as one launch where they can share a design: products of
`BFloat16` matrices with the same number of columns, of which none takes a padded
copy of another's result. Others run as launches of their own, in order.
"""
function flush!()
    scope = pending()
    (scope === nothing || isempty(scope.ops)) && return nothing
    # Emptied first: running a launch reads arrays, which flushes.
    ops = copy(scope.ops)
    empty!(scope.ops)
    launch = MatMulOp[]
    while !isempty(ops)
        op = popfirst!(ops)
        if !isempty(launch) && launch_layout([launch; op]) === nothing
            matmul_plan(launch)(launch)
            empty!(launch)
        end
        push!(launch, op)
    end
    matmul_plan(launch)(launch)
    return nothing
end

"""
    fusing(f, args...)

Call `f(args...)` with the matrix products it computes collected into as few
launches as possible; this is what [`@fuse`](@ref) wraps its expression in. The
products have run when `fusing` returns, and the arrays the expression took for
its intermediate results are free for the next one.
"""
function fusing(f, args...)
    pending() === nothing || return f(args...)
    storage = task_local_storage()
    scope = FuseScope(MatMulOp[], NPUArray[])
    storage[PENDING_KEY] = scope
    try
        result = f(args...)
        flush!()
        release!(scope)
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
    op = MatMulOp(fused, c, p.a, p.b, collect(NPUArray, arguments))
    scope = pending()
    if scope === nothing
        matmul_plan([op])([op])
    else
        push!(scope.ops, op)
    end
    return c
end

"""
    softmax(x; dims=1) -> Array

The softmax of `x` along `dims`, `exp.(x) ./ sum(exp.(x); dims)`, computed on the
host in the element type of `x` and returned as a host array. `x` is an
[`NPUArray`](@ref) or a [`MatMul`](@ref).

The cores have no exponential and no division, and the logits of a classifier are
small next to the layers that produce them, so this is the step of a network to
leave to the host: the last layer's product and bias are computed on the NPU,
fused, and `softmax` reads the result where it is.
"""
function softmax(x::NPUArray{T}; dims::Integer = 1) where {T <: AbstractFloat}
    flush!()
    _bo_sync_from_device(x.bo)
    y = x.data .- maximum(x.data; dims)
    y .= exp.(y)
    y ./= sum(y; dims)
    return y
end
softmax(p::MatMul; dims::Integer = 1) = softmax(copy(p); dims)
