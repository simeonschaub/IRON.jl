# Convolutions of `NPUArray`s on the array: the layout of a launch of one or more,
# the weights in the form the cores read them, and the compiled design kept for
# the next launch of the same kind.

# What a convolution is as the producer of a `Statement`. Whether its kernels
# are `flipped` already is part of its kind.
producer_kind(::Conv) = :conv
producer_name(::Conv) = "convolution"
producer_operands(c::Conv) = (c.x, c.w)
producer_shape(c::Conv) = (size(c.x), size(c.w), c.flipped)

# The `ConvKernel` of the convolution `stage` for `G` images at a time.
function conv_kernel(stage::StageInfo, G::Integer)
    (W, H, Cin, _), (KW, KH, _, C) = stage.size
    F = typeof(hole(stage.fused))
    return ConvKernel{G, (W, H, Cin), (KW, KH), C, F, stage.out}()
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
    (same_buffer(y, c.x) || same_buffer(y, c.w) || any(a -> a isa NPUArray && same_buffer(y, a), arguments)) && error(
        "IRON: the destination of a convolution cannot be one of its operands, or \
        a `reshape` of one"
    )
    fused === nothing && eltype(y) !== Float32 && ((fused, _, arguments) = fuse_conv(as_eltype(eltype(y), c)))
    result_eltype(fused, Float32) === eltype(y) || error(
        "IRON: this expression computes $(result_eltype(fused, Float32)) elements, \
        which are not stored into an array of $(eltype(y))"
    )
    enqueue!(Statement(fused, y, c, collect(Any, arguments)))
    return y
end

# Whether `convolutions` can run in one launch: they have a layout, and their
# design is not known to be too much code for a core (see `conv_design`).
# Called with `PLANS_LOCK` held.
function fits_launch(::Val{:conv}, convolutions::Vector{StageInfo})
    layout = conv_layout(convolutions)
    layout === nothing && return false
    return get(CONV_DESIGNS, conv_kind(convolutions, layout), missing) !== nothing
end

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
    conv_layout(convolutions) -> ConvLayout or nothing

The layout of a launch of the convolutions `convolutions` (their [`StageInfo`](@ref)s), or `nothing` if they cannot
share one: they convolve batches of the same size into results of the same
element type. A core takes $(join(CONV_IMAGES, ", ", " or ")) images at a time: the least number
with which the cores copy the most bytes of the images and of the results at a
time (see `copy_lanes`), among those for which the images and results of every
convolution are whole objects, a core's buffers fit its memory and the batch has
images for the four cores of a column, or else the least. So the batches of
every size from four times that number on have one layout, and one design.
"""
function conv_layout(convolutions::AbstractVector{StageInfo})
    N = first(convolutions).size[1][4]
    O = first(convolutions).out
    all(c -> c.size[1][4] == N && c.out === O, convolutions) || return nothing
    shapes = [conv_geometry(conv_kernel(c, 1)) for c in convolutions]
    columns = maximum(c -> weight_columns(conv_kernel(c, 1)), convolutions)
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
        best, copied = ConvLayout(G, X, Y, [conv_kernel(c, G) for c in convolutions], columns), bytes
    end
    # The last images of a batch are sent from where they are, which is on a
    # 32-bit word if the images before them are whole words.
    whole = all(s -> iseven(N * s.input) && N * s.output * sizeof(O) % 4 == 0, shapes)
    (whole || length(convolutions) > 1) || error(
        "IRON: a batch of $N images of $(only(shapes).input) elements with results of \
        $(only(shapes).output) of $O is not whole 32-bit words; such images are \
        convolved an even number at a time"
    )
    whole || return nothing
    (best === nothing && length(convolutions) == 1) && error(
        least === nothing ?
            "IRON: no number of images fits a core for this convolution: images of \
            $(only(shapes).input) and results of $(only(shapes).output) elements, and \
            $columns columns of 16 weights, in the $CORE_MEMORY bytes of a core and in \
            objects of up to $CONV_OBJECT elements" :
            "IRON: the cores take $least images of this convolution at a time, as \
            fewer are not whole objects of 32-bit words; got a batch of $N"
    )
    best === nothing && return nothing
    # The kernels are packed before the launch, and the images of a batch that
    # is run as a larger one are copied to stand-ins then: neither may be what
    # an earlier convolution of the launch stores.
    staged = conv_batch(best, N) == N ? [Int[] for _ in convolutions] : staged_images(convolutions)
    prepared = [[c.arrays[2]; images] for (c, images) in zip(convolutions, staged)]
    reads_stale(convolutions, prepared, fill(conv_batch(best, N) != N, length(convolutions))) && return nothing
    return best
end

# For each of the `convolutions` of a launch whose images and results have
# stand-ins, the images that the host copies to theirs before the launch: its
# own, unless an earlier convolution of the launch stores that array, whose
# stand-in then has it, or copied it already.
function staged_images(convolutions::AbstractVector{StageInfo})
    there = Int[]
    return map(convolutions) do c
        x = c.arrays[1]
        images = x in there ? Int[] : [x]
        push!(there, x, c.arrays[3])
        images
    end
end

# Copy the images of the `convolutions` of a launch that the host stages (see
# `staged_images`) from the `arrays` of the launch to their stand-ins in
# `padded`. What is past an image in its stand-in stays as it is.
function stage_images!(padded::Vector{NPUArray}, convolutions::AbstractVector{StageInfo}, arrays::Vector{Any})
    for i in Iterators.flatten(staged_images(convolutions))
        x = arrays[i]
        _bo_sync_from_device(x.bo)
        copyto!(padded[i].data, 1, x.data, 1, length(x.data))
        _bo_sync_to_device(padded[i].bo)
    end
    return nothing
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
element types; `launch!` runs it on the arrays of its stages. The images and results
are used where they are, but for a batch that is run as a larger one (see
[`conv_batch`](@ref)), whose images and results have stand-ins in `padded`, by
buffer; the weights and the functions' arguments are packed into a buffer of the
plan's own on every call.

The design is that of the kind of launch, which plans for batches of every size
share (see [`conv_design`](@ref)); the plan holds the runtime sequence for its
batch and the headers that tell the cores their rounds.
"""
struct ConvPlan
    layout::ConvLayout
    sequence::Sequence
    weights::NPUArray
    header::NPUArray
    padded::Union{Nothing, Vector{NPUArray}}
    lock::ReentrantLock
end

"""
    conv_batch(layout, N) -> Int

The number of images that a launch of `N` images laid out as `layout` is run
with: `N`, or four times what a core takes at a time if the batch has fewer and
an image or a result is more than `CONV_REPEATED` objects. The cores of a column
all compute the images of such a batch, which the host sends them object by
object, a transfer for every `CONV_REPEATED` objects that waits for the one
before it; with the objects of 16 elements that LeNet's two convolutions share,
three images took four times as long as four. Filled up with images of zeros,
the batch is streamed like any other, and copying its few images to and from
the stand-ins costs less than those transfers.
"""
function conv_batch(layout::ConvLayout, N::Integer)
    G = layout.G
    N < 4 * G || return Int(N)
    objects = maximum(layout.kernels) do kernel
        g = conv_geometry(kernel)
        max(G * g.input ÷ layout.X, G * g.output ÷ layout.Y)
    end
    return objects > CONV_REPEATED ? 4 * G : Int(N)
end

# The designs of the convolutions of this session, by kind of launch (see
# `conv_kind`): `nothing` for several convolutions that are too much code for
# a core together.
const CONV_DESIGNS = Dict{Any, Union{Nothing, CompiledProgram}}()

# What the cores of the design of `convolutions`, laid out as `layout`, are
# compiled for: the sizes of an image and of the kernels, the functions with the
# code they have now, the element type of the results, the images a core takes
# at a time, and the number of buffers, which are the images and results, the
# kernels and the headers. The size of the batch is not part of it.
conv_kind(convolutions::AbstractVector{StageInfo}, layout::ConvLayout) = (
    layout.kernels, layout.X, layout.Y, layout.columns, conv_buffers(convolutions) + 2,
    [fused_world(c.fused) for c in convolutions],
)

"""
    conv_design(convolutions, layout, canonical; compiling = in_workdir) -> Union{Nothing, CompiledProgram}

The design of launches of the kind of `convolutions` (see `conv_kind`), laid out
as `layout`, whose `canonical` program it is compiled from the first time it is
asked for in a session, or taken from the on-disk cache. `compiling(build)`
calls `build(workdir)`, which runs `aiecc` in `workdir`. Tasks that ask for the
same kind while it is built wait for it (see [`once!`](@ref)).

`nothing` if the code of a core does not fit its program memory (a
[`ProgramOverflow`](@ref)) and there are several convolutions: a core holds the
code of every convolution of its launch, so they then run as shorter launches,
down to one each. The session remembers that, and so does the on-disk cache
(see [`compile`](@ref)). One convolution that does not fit is an error: its
design is already made for its sizes, all but the size of the batch, which
takes next to no code.
"""
function conv_design(
        convolutions::AbstractVector{StageInfo}, layout::ConvLayout, canonical::Program;
        compiling = in_workdir,
    )
    kind = conv_kind(convolutions, layout)
    return once!(CONV_DESIGNS, kind) do
        try
            compiling() do workdir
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
        catch err
            (err isa ProgramOverflow && length(convolutions) > 1) || rethrow()
            @debug(
                "IRON: the design of these convolutions does not fit a core, so they \
                run as shorter launches",
                exception = err, convolutions = length(convolutions),
            )
            nothing
        end
    end
end

# The stages of the program of the launch of `convolutions`, laid out as
# `layout`: each on the batch that the launch is run with (see `conv_batch`).
function conv_stages(convolutions::AbstractVector{StageInfo}, layout::ConvLayout)
    batch = conv_batch(layout, first(convolutions).size[1][4])
    return [
        ConvStage(; kernel, x = c.arrays[1], y = c.arrays[3], N = batch)
            for (c, kernel) in zip(convolutions, layout.kernels)
    ]
end

# The program of that launch, or with `canonical` the one its design is
# compiled from.
conv_launch_program(convolutions::Vector{StageInfo}, layout::ConvLayout; canonical::Bool = false) = conv_program(
    conv_stages(convolutions, layout);
    layout.X, layout.Y, weights = conv_buffers(convolutions) + 1, layout.columns, canonical,
)

function make_plan(::Val{:conv}, convolutions::Vector{StageInfo}; cols::Int = 0)
    layout = conv_layout(convolutions)
    layout === nothing && error("IRON: these $(length(convolutions)) convolutions cannot share a launch")
    N = first(convolutions).size[1][4]
    batch = conv_batch(layout, N)
    stages = conv_stages(convolutions, layout)
    program(; canonical = false) = conv_launch_program(convolutions, layout; canonical)
    # The design comes before the launch's buffers, which convolutions that are
    # too much code for one launch have no use for.
    compiled = conv_design(convolutions, layout, program(; canonical = true))
    compiled === nothing && return nothing
    padded = nothing
    if batch != N
        padded = Vector{NPUArray}(undef, conv_buffers(convolutions))
        for (c, kernel) in zip(convolutions, layout.kernels)
            g = conv_geometry(kernel)
            # An array that is an image of one convolution and the result of
            # another has one stand-in.
            isassigned(padded, c.arrays[1]) ||
                (padded[c.arrays[1]] = fill!(NPUArray{BFloat16}(undef, batch * g.input), zero(BFloat16)))
            isassigned(padded, c.arrays[3]) ||
                (padded[c.arrays[3]] = fill!(NPUArray{c.out}(undef, batch * g.output), zero(c.out)))
        end
    end
    sequence = instructions(compiled, program())
    weights = fill!(NPUArray{BFloat16}(undef, (16, layout.columns, length(convolutions))), zero(BFloat16))
    header = zeros(BFloat16, layout.X, 4, CONV_COLUMNS, length(convolutions))
    foreach(r -> write_header!(vec(view(header, 1, r, :, :)), vec(conv_headers(stages))), 1:4)
    return ConvPlan(layout, sequence, weights, NPUArray(header), padded, ReentrantLock())
end

# The images and results of the convolutions `convolutions` of a launch: the first of its
# arrays, and the first buffers of its design.
conv_buffers(convolutions::Vector{StageInfo}) = maximum(c -> max(c.arrays[1], c.arrays[3]), convolutions)

design(plan::ConvPlan) = plan.sequence.design

function launch!(plan::ConvPlan, convolutions::Vector{StageInfo}, arrays::Vector{Any}, numbers::Vector{Any})
    weights = plan.weights.data
    for (s, (c, kernel)) in enumerate(zip(convolutions, plan.layout.kernels))
        w = arrays[c.arrays[2]]
        _bo_sync_from_device(w.bo)
        values = map(stage_arguments(c, arrays, numbers)) do a
            a isa NPUArray || return a
            _bo_sync_from_device(a.bo)
            a.data
        end
        pack_conv_weights!(view(weights, :, :, s), w.data, values, kernel; flipped = c.size[3])
    end
    _bo_sync_to_device(plan.weights.bo)
    padded = plan.padded
    if padded === nothing
        run!(plan.sequence, arrays[1:conv_buffers(convolutions)]..., plan.weights, plan.header; sync = false)
        return nothing
    end
    # The images that no earlier convolution of the launch computes go to
    # their stand-ins, and every result comes back from its own.
    results = Set(c.arrays[3] for c in convolutions)
    stage_images!(padded, convolutions, arrays)
    run!(plan.sequence, padded..., plan.weights, plan.header; sync = false)
    for i in results
        y = arrays[i]
        _bo_sync_from_device(padded[i].bo)
        copyto!(y.data, 1, padded[i].data, 1, length(y.data))
        _bo_sync_to_device(y.bo)
    end
    return nothing
end
