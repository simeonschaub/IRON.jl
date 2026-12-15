# Convolutions of `NPUArray`s on the array: the layout of a launch of one or more,
# the weights in the form the cores read them, and the compiled design kept for
# the next launch of the same kind.

"""
    ConvOp

One convolution to compute: `y = fused(conv(x, w; flipped), arguments...)`, or
`y = conv(x, w; flipped)` when `fused` is `nothing`.
"""
struct ConvOp
    fused::Union{Nothing, Epilogue}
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
    F = typeof(hole(op.fused))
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
    (y === c.x || y === c.w || any(a -> a === y, arguments)) && error(
        "IRON: the destination of a convolution cannot be one of its operands"
    )
    fused === nothing && eltype(y) !== Float32 && (fused = identity_epilogue(Float32, 4))
    enqueue!(ConvOp(fused, y, c.x, c.w, c.flipped, collect(Any, arguments)))
    return y
end

# Whether `op` can run in one launch with the ops `launch` (see `flush!`).
shares_launch(launch, op::ConvOp) =
    all(x -> x isa ConvOp, launch) && conv_layout(ConvOp[launch; op]) !== nothing

# --- layout -----------------------------------------------------------------------

"""
    ConvLayout

How the convolutions of one launch are laid out on the array: `G` images per core
at a time, objects of `X` image elements and `Y` result elements, the
[`ConvKernel`](@ref) of each convolution and the columns of weights an object of
them has. The size of the batch is not part of it: see [`conv_shares`](@ref).
"""
struct ConvLayout
    G::Int
    X::Int
    Y::Int
    kernels::Vector{ConvKernel}
    columns::Int
end

# The longest object a core receives or sends, in elements.
const CONV_OBJECT = 1024

# The length of the objects that `n` elements are whole objects of: the longest
# divisor of `n` up to `CONV_OBJECT` that the cores copy a register at a time, or
# else the longest, or `nothing` if none is whole 32-bit words.
function object_length(n::Integer, ::Type{T}) where {T}
    divisors = [d for d in 1:min(n, CONV_OBJECT) if n % d == 0 && d * sizeof(T) % 4 == 0]
    isempty(divisors) && return nothing
    return last(sort(divisors; by = d -> (copy_lanes(T, d), d)))
end

# The numbers of images a core takes at a time that a design is made for.
const CONV_IMAGES = (1, 2, 4, 8, 16)

"""
    conv_layout(ops) -> ConvLayout or nothing

The layout of a launch of the convolutions `ops`, or `nothing` if they cannot
share one: they convolve batches of the same size into results of the same
element type. A core takes $(join(CONV_IMAGES, ", ", " or ")) images at a time: the least number
with which the cores copy the most bytes of the images and of the results at a
time (see `copy_lanes`), among those for which the images and results of every
convolution are whole objects, a core's buffers fit its memory and the batch has
images for the four cores of a column, or else the least. So the batches of
every size from four times that number on have one layout, and one design.
"""
function conv_layout(ops::AbstractVector{ConvOp})
    N = size(first(ops).x, 4)
    O = eltype(first(ops).y)
    all(op -> size(op.x, 4) == N && eltype(op.y) === O, ops) || return nothing
    shapes = [conv_geometry(conv_kernel(op, 1)) for op in ops]
    columns = maximum(op -> weight_columns(conv_kernel(op, 1)), ops)
    xb = maximum(s -> s.input, shapes)
    best, copied, least = nothing, 0, nothing
    for G in CONV_IMAGES
        X = object_length(gcd([G * s.input for s in shapes]), BFloat16)
        Y = object_length(gcd([G * s.output for s in shapes]), O)
        (X === nothing || Y === nothing) && continue
        xs = G * maximum(s -> s.input, shapes)
        ys = G * maximum(s -> s.output, shapes)
        conv_core_bytes(X, Y, O, columns, xs, ys, xb, CONV_STACK) <= CORE_MEMORY || continue
        least = something(least, G)
        bytes = 2 * copy_lanes(BFloat16, X) + sizeof(O) * copy_lanes(O, Y)
        (N >= G && (best === nothing || (N >= 4 * G && bytes > copied))) || continue
        best, copied = ConvLayout(G, X, Y, [conv_kernel(op, G) for op in ops], columns), bytes
    end
    # The last images of a batch are sent from where they are, which is on a
    # 32-bit word if the images before them are whole words.
    whole = all(s -> iseven(N * s.input) && N * s.output * sizeof(O) % 4 == 0, shapes)
    (whole || length(ops) > 1) || error(
        "IRON: a batch of $N images of $(only(shapes).input) elements with results of \
        $(only(shapes).output) of $O is not whole 32-bit words; such images are \
        convolved an even number at a time"
    )
    whole || return nothing
    (best === nothing && length(ops) == 1) && error(
        least === nothing ?
            "IRON: no number of images fits a core for this convolution: images of \
            $(only(shapes).input) and results of $(only(shapes).output) elements, and \
            $columns columns of 16 weights, in the $CORE_MEMORY bytes of a core and in \
            objects of up to $CONV_OBJECT elements" :
            "IRON: the cores take $least images of this convolution at a time, as \
            fewer are not whole objects of 32-bit words; got a batch of $N"
    )
    return best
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

A launch of one or more convolutions, each with an elementwise function and
pooling fused in or not, for images, kernels and results of given sizes and
element types. `plan(ops)` runs it on the arrays of `ops`. The images and results
are used where they are; the weights and the functions' arguments are packed
into a buffer of the plan's own on every call.

The design is that of the kind of launch, which plans for batches of every size
share (see [`conv_design`](@ref)); the plan holds the runtime sequence for its
batch and the headers that tell the cores their rounds.
"""
struct ConvPlan
    layout::ConvLayout
    sequence::Sequence
    weights::NPUArray
    header::NPUArray
    lock::ReentrantLock
end

# The distinct images and results of `ops` in order of first appearance, and for
# each op the positions of its images and result among them.
function conv_arrays(ops::AbstractVector{ConvOp})
    arrays = NPUArray[]
    uses = [(position!(arrays, op.x), position!(arrays, op.y)) for op in ops]
    return arrays, uses
end

op_kind(op::ConvOp) = (:conv, fused_key(op.fused), fused_world(op.fused), size(op.x), size(op.w), eltype(op.y))
op_arrays(op::ConvOp) = Any[op.x, op.y, filter(a -> a isa NPUArray, op.arguments)...]

"""
    conv_plan(ops) -> ConvPlan

The plan for a launch of the convolutions `ops` (a vector of [`ConvOp`](@ref)),
kept like those of [`matmul_plan`](@ref).
"""
function conv_plan(ops::AbstractVector{ConvOp})
    return lock(MATMUL_PLANS_LOCK) do
        get!(() -> make_conv_plan(ops), CONV_PLANS, launch_key(ops))
    end
end
const CONV_PLANS = Dict{Any, ConvPlan}()

# The designs of the convolutions of this session, by kind of launch.
const CONV_DESIGNS = Dict{Any, CompiledProgram}()

"""
    conv_design(ops, layout, canonical) -> CompiledProgram

The design of launches of the kind of `ops`, laid out as `layout`, whose
`canonical` program it is compiled from the first time it is asked for in a
session, or taken from the on-disk cache. The kind is what the cores are compiled
for: the sizes of an image and of the kernels, the functions with the code they
have now, the element type of the results, the images a core takes at a time,
and the number of buffers. The size of the batch is not part of it. Called with
`MATMUL_PLANS_LOCK` held.
"""
function conv_design(ops::AbstractVector{ConvOp}, layout::ConvLayout, canonical::Program)
    kind = (
        layout.kernels, layout.X, layout.Y, layout.columns, length(canonical.argtypes),
        [fused_world(op.fused) for op in ops],
    )
    return get!(CONV_DESIGNS, kind) do
        workdir = mktempdir()
        try
            compile(canonical; workdir, checkpoint = true)
        catch
            short = stack_shortfall(joinpath(workdir, "aiecc.log"))
            short === nothing && rethrow()
            error(
                "IRON: the cores need $(short.needed) bytes of stack for the functions \
                fused into these convolutions, and they have $(short.given)"
            )
        end
    end
end

function make_conv_plan(ops::AbstractVector{ConvOp})
    layout = conv_layout(ops)
    layout === nothing && error("IRON: these $(length(ops)) convolutions cannot share a launch")
    arrays, uses = conv_arrays(ops)
    stages = [
        ConvStage(; kernel, x, y, N = size(op.x, 4))
            for (op, kernel, (x, y)) in zip(ops, layout.kernels, uses)
    ]
    program(; canonical = false) =
        conv_program(stages; layout.X, layout.Y, weights = length(arrays) + 1, layout.columns, canonical)
    sequence = instructions(conv_design(ops, layout, program(; canonical = true)), program())
    weights = fill!(NPUArray{BFloat16}(undef, (16, layout.columns, length(ops))), zero(BFloat16))
    header = zeros(BFloat16, layout.X, 4, CONV_COLUMNS, length(ops))
    foreach(r -> write_header!(vec(view(header, 1, r, :, :)), vec(conv_headers(stages))), 1:4)
    return ConvPlan(layout, sequence, weights, NPUArray(header), ReentrantLock())
end

(plan::ConvPlan)(ops::AbstractVector{ConvOp}) = @lock plan.lock launch!(plan, ops)

function launch!(plan::ConvPlan, ops::AbstractVector{ConvOp})
    # Each reads what the ones before it store, and stores all of its result.
    for op in ops
        check_defined(op.x)
        check_defined(op.w)
        foreach(a -> a isa NPUArray && check_defined(a), op.arguments)
        op.y.undefined = nothing
    end
    arrays, _ = conv_arrays(ops)
    weights = plan.weights.data
    for (s, (op, kernel)) in enumerate(zip(ops, plan.layout.kernels))
        _bo_sync_from_device(op.w.bo)
        foreach(a -> a isa NPUArray && _bo_sync_from_device(a.bo), op.arguments)
        values = Any[a isa NPUArray ? a.data : a for a in op.arguments]
        pack_conv_weights!(view(weights, :, :, s), op.w.data, values, kernel; flipped = op.flipped)
    end
    _bo_sync_to_device(plan.weights.bo)
    run!(plan.sequence, arrays..., plan.weights, plan.header; sync = false)
    return nothing
end
