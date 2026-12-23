# Convolutions of `NPUArray`s on the array: the layout of a launch of one or more,
# the weights in the form the cores read them, and the compiled design kept for
# the next launch of the same kind.

"""
    ConvOp

One convolution to compute: `y = fused(conv(x, w; flipped), arguments...)`, or
`y = conv(x, w; flipped)` when `fused` is `nothing`.
"""
struct ConvOp
    fused::Union{Nothing, Fused}
    y::NPUArray
    x::NPUArray
    w::NPUArray
    flipped::Bool
    arguments::Vector{Any}
end

destination(op::ConvOp) = op.y
op_name(::ConvOp) = "convolution"

# The `ConvKernel` of `op` for `G` images at a time.
function conv_kernel(op::ConvOp, G::Integer)
    W, H, Cin, _ = size(op.x)
    KW, KH, _, C = size(op.w)
    F = op.fused === nothing ? Nothing : typeof(op.fused)
    return ConvKernel{G, (W, H, Cin), (KW, KH), C, F, eltype(op.y)}()
end

# Compute `fused` of the convolution `c` and `arguments` into `y`: now, or with the
# other operations of the `@fuse` expression being evaluated. Without a function,
# a `y` of `BFloat16` is a conversion, which is a fused function too.
function fused_conv!(y::NPUArray, fused, c::Conv, arguments)
    k = pool_window(fused)
    size(y) == pooled_size(size(c), k) || throw(
        DimensionMismatch("the convolution has dimensions $(pooled_size(size(c), k)) but its destination has $(size(y))")
    )
    eltype(y) in (BFloat16, Float32) || error(
        "IRON: a convolution on the NPU is stored as Float32, or as BFloat16 by a \
        conversion; got a destination of $(eltype(y))"
    )
    # As for a product (see `fused_matmul!`), no operand may be of the buffer of `y`.
    aliases(x) = x isa NPUArray && same_buffer(x, y)
    (aliases(c.x) || aliases(c.w) || any(aliases, arguments)) && error(
        "IRON: the destination of a convolution cannot be one of its operands, \
        or an array of the same buffer as one, such as a `reshape`"
    )
    fused === nothing && eltype(y) !== Float32 && (fused = Fused{Product, 0}())
    op = ConvOp(fused, y, c.x, c.w, c.flipped, collect(Any, arguments))
    queue = pending()
    if queue === nothing
        run_ops!([op])
    else
        push!(queue, op)
    end
    return y
end

# Whether `op` can run in one launch with the ops `launch` (see `flush!`). Its
# weights and fused arrays are packed on the host before the launch, so none may be
# what an op of the launch stores.
shares_launch(launch, op::ConvOp) =
    all(x -> x isa ConvOp, launch) && !reads_other_store(launch, op) &&
    !any(x -> any(a -> same_buffer(a, x.y), packed_arrays(op)), launch) &&
    conv_layout(ConvOp[launch; op]) !== nothing
packed_arrays(op::ConvOp) = NPUArray[op.w, (x for x in op.arguments if x isa NPUArray)...]
read_arrays(op::ConvOp) = NPUArray[op.x, op.w, (x for x in op.arguments if x isa NPUArray)...]

# --- layout -----------------------------------------------------------------------

"""
    ConvLayout

How the convolutions of one launch are laid out on the array: `G` images per core
at a time, `bands` rounds of them on each core of `cols` columns, objects of `X`
image elements and `Y` result elements, the [`ConvKernel`](@ref) of each
convolution and the columns of weights an object of them has.
"""
struct ConvLayout
    G::Int
    X::Int
    Y::Int
    cols::Int
    bands::Int
    kernels::Vector{ConvKernel}
    columns::Int
end

# The longest object a core receives or sends, in elements.
const CONV_OBJECT = 1024

# The length of the objects that `n` elements are whole objects of: the longest
# divisor of `n` up to `CONV_OBJECT` that the cores copy a register at a time, or
# else the longest, or `nothing` if that is shorter than 16 or not whole words.
function object_length(n::Integer, ::Type{T}) where {T}
    divisors = [d for d in 16:min(n, CONV_OBJECT) if n % d == 0 && d * sizeof(T) % 4 == 0]
    isempty(divisors) && return nothing
    return last(sort(divisors; by = d -> (copy_lanes(T, d), d)))
end

# Rounds of `G` images for every core of `cols` columns, which cover `N` images.
function conv_rounds(N::Integer, G::Integer)
    bands = cld(N, 32 * G)
    return (bands = bands, cols = cld(N, 4 * bands * G))
end

"""
    conv_layout(ops) -> ConvLayout or nothing

The layout of a launch of the convolutions `ops`, or `nothing` if they cannot
share one: they convolve batches of the same size into results of the same
element type. The number of images a core takes at a time is chosen to make the
images each core computes fewest, with some weight on fewer rounds, among those
for which the images and results of every convolution are whole objects and a
core's buffers fit its memory.
"""
function conv_layout(ops::AbstractVector{ConvOp})
    N = size(first(ops).x, 4)
    O = eltype(first(ops).y)
    all(op -> size(op.x, 4) == N && eltype(op.y) === O, ops) || return nothing
    N >= 4 || error("IRON: a convolution on the NPU takes a batch of at least 4 images; got $N")
    shapes = [conv_geometry(conv_kernel(op, 1)) for op in ops]
    columns = maximum(op -> weight_columns(conv_kernel(op, 1)), ops)
    # A round costs the cores about as much as a twentieth of an image.
    candidates = sort(1:min(16, N ÷ 4); by = G -> (r = conv_rounds(N, G); (r.bands * (G + 0.05), -G)))
    for G in candidates
        X = object_length(gcd([G * s.input for s in shapes]), BFloat16)
        Y = object_length(gcd([G * s.output for s in shapes]), O)
        (X === nothing || Y === nothing) && continue
        xs = G * maximum(s -> s.input, shapes)
        ys = G * maximum(s -> s.output, shapes)
        xb = maximum(s -> s.input, shapes)
        conv_core_bytes(X, Y, O, columns, xs, ys, xb, CONV_STACK) <= CORE_MEMORY || continue
        r = conv_rounds(N, G)
        return ConvLayout(G, X, Y, r.cols, r.bands, [conv_kernel(op, G) for op in ops], columns)
    end
    length(ops) > 1 && return nothing
    g = only(shapes)
    error(
        "IRON: no number of images fits a core for this convolution: images of \
        $(g.input) and results of $(g.output) elements, and $columns columns of 16 \
        weights, in the $CORE_MEMORY bytes of a core and in objects of 16 to \
        $CONV_OBJECT elements"
    )
end

"""
    pack_conv_weights!(columns, w, arguments, kernel; flipped = false)

Write the kernels `w` (`KW x KH x Cin x Cout`) and the `arguments`, vectors of
one element per output channel or numbers, into `columns`, a `16 x n` matrix of `BFloat16`,
as a [`ConvKernel`](@ref) reads them: for output channels `16 b + 1` to
`16 b + 16`, a column per element of a kernel in the order the image is read
(`KW` fastest, then `KH`, then the input channels), followed by a column per
argument. The kernels are stored flipped, as the convolution applies them, or as
they are if they are `flipped` already (a cross-correlation). Lanes
past the last channel are zero. Where the kernel holds two positions in a vector
(up to 8 channels pooled 2 x 2), lanes 9 to 16 repeat lanes 1 to 8.
"""
function pack_conv_weights!(
        columns::AbstractMatrix, w::AbstractArray{<:Any, 4}, arguments, kernel::ConvKernel;
        flipped::Bool = false,
    )
    g = conv_geometry(kernel)
    KW, KH, Cin, C = size(w)
    (KW, KH, Cin) == (g.KW, g.KH, g.Cin) && length(arguments) == g.Q || throw(
        DimensionMismatch("kernels of size $(size(w)) and $(length(arguments)) arguments for a convolution of $kernel")
    )
    fill!(columns, zero(eltype(columns)))
    width = g.K + g.Q
    for o in 1:C, half in 0:(g.S - 1)
        b, lane = divrem(o - 1, 16)
        lane += 8 * half
        for ci in 0:(Cin - 1), kh in 0:(KH - 1), kw in 1:KW
            columns[lane + 1, b * width + (ci * KH + kh) * KW + kw] = flipped ? w[kw, kh + 1, ci + 1, o] : w[KW - kw + 1, KH - kh, ci + 1, o]
        end
        for (q, a) in enumerate(arguments)
            columns[lane + 1, b * width + g.K + q] = a isa Number ? a : a[o]
        end
    end
    return columns
end

# --- plans ------------------------------------------------------------------------

"""
    ConvPlan

A compiled launch of one or more convolutions, each with an elementwise function
and pooling fused in or not, for images, kernels and results of given sizes and
element types. `plan(ops)` runs it on the arrays of `ops`. The images and results
are used where they are; the weights and the functions' arguments are packed
into a buffer of the plan's own on every call.
"""
struct ConvPlan
    layout::ConvLayout
    compiled::CompiledProgram
    weights::NPUArray
    lock::ReentrantLock
end

# The distinct images and results of `ops` in order of first appearance, and for
# each op the positions of its images and result among them.
function conv_arrays(ops::AbstractVector{ConvOp})
    arrays = NPUArray[]
    function position(x)
        i = findfirst(y -> y === x, arrays)
        i === nothing || return i
        push!(arrays, x)
        return length(arrays)
    end
    uses = [(position(op.x), position(op.y)) for op in ops]
    return arrays, uses
end

function conv_key(ops::AbstractVector{ConvOp})
    _, uses = conv_arrays(ops)
    return [
        (
            :conv, op.fused, fused_world(op.fused, BFloat16), size(op.x), size(op.w),
            eltype(op.y), use, length(op.arguments),
        ) for (op, use) in zip(ops, uses)
    ]
end

"""
    conv_plan(ops) -> ConvPlan

The plan for a launch of the convolutions `ops` (a vector of [`ConvOp`](@ref)),
kept like those of [`matmul_plan`](@ref).
"""
function conv_plan(ops::AbstractVector{ConvOp})
    return lock(MATMUL_PLANS_LOCK) do
        get!(() -> make_conv_plan(ops), CONV_PLANS, conv_key(ops))
    end
end
const CONV_PLANS = Dict{Any, ConvPlan}()

function make_conv_plan(ops::AbstractVector{ConvOp})
    layout = conv_layout(ops)
    layout === nothing && error("IRON: these $(length(ops)) convolutions cannot share a launch")
    arrays, uses = conv_arrays(ops)
    weights = length(arrays) + 1
    stages = [
        ConvStage(; kernel, x, y, N = size(op.x, 4), layout.cols, layout.bands)
            for (op, kernel, (x, y)) in zip(ops, layout.kernels, uses)
    ]
    program = conv_program(stages; layout.X, layout.Y, weights, layout.columns)
    compiled = in_workdir() do workdir
        try
            compile(program; workdir)
        catch
            short = stack_shortfall(joinpath(workdir, "aiecc.log"))
            short === nothing && rethrow()
            error(
                "IRON: the cores need $(short.needed) bytes of stack for the functions \
                fused into these convolutions, and they have $(short.given)"
            )
        end
    end
    buffer = fill!(NPUArray{BFloat16}(undef, (16, layout.columns, length(ops))), zero(BFloat16))
    return ConvPlan(layout, compiled, buffer, ReentrantLock())
end

(plan::ConvPlan)(ops::AbstractVector{ConvOp}) = @lock plan.lock launch!(plan, ops)

function launch!(plan::ConvPlan, ops::AbstractVector{ConvOp})
    # Each reads what the ones before it store, and stores all of its result.
    for op in ops
        check_defined(op.x)
        check_defined(op.w)
        foreach(a -> a isa NPUArray && check_defined(a), op.arguments)
        op.y.shared.undefined = nothing
    end
    arrays, _ = conv_arrays(ops)
    weights = plan.weights.data
    for (s, (op, kernel)) in enumerate(zip(ops, plan.layout.kernels))
        _bo_sync_from_device(buffer(op.w))
        foreach(a -> a isa NPUArray && _bo_sync_from_device(buffer(a)), op.arguments)
        values = Any[a isa NPUArray ? a.data : a for a in op.arguments]
        pack_conv_weights!(view(weights, :, :, s), op.w.data, values, kernel; flipped = op.flipped)
    end
    _bo_sync_to_device(buffer(plan.weights))
    run!(plan.compiled, arrays..., plan.weights; sync = false)
    return nothing
end
