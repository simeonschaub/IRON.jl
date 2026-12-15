# Convolutions on the whole NPU2 array: the images of a batch are dealt out to the
# cores, and each core computes all output channels of the images it is given.
#
#   * A core takes its images in rounds of `G`. A column of the array takes a
#     contiguous range of the batch, its four cores a quarter each. The host
#     streams the column's images through the column's memory tile in objects of
#     `X` elements, the cores' next objects one after another, and the memory
#     tile splits each into the four.
#   * Ahead of the images of a convolution, every core is sent a header with the
#     number of its rounds, so that one design computes batches of every size
#     (see `conv_shares`); the runtime sequence is what differs between them.
#   * The memory tile also broadcasts the weights of a convolution to the column's
#     cores, one object per convolution, which a core holds while it computes.
#   * A core copies the objects of its `G` images into a buffer of its own,
#     convolves them into another and sends that in objects of `Y` elements, which
#     the memory tile joins into the column's stream to the host.
#
# The four cores of a column take as many rounds, and the columns as many as each
# other or one more. Where the batch is not whole rounds of four cores, the last
# range ends with the batch, and the up to `4 G - 1` images it shares with the one
# before it are computed twice and written twice with the same values.

"""
    ConvStage(; kernel, x, y, N)

One convolution of a [`conv_program`](@ref): `kernel` (a [`ConvKernel`](@ref)) of
the `N` images in buffer `x` into buffer `y`.
"""
Base.@kwdef struct ConvStage
    kernel::ConvKernel
    x::Int
    y::Int
    N::Int
end

kernel_images(::ConvKernel{G}) where {G} = G
kernel_output(::ConvKernel{G, D, KS, C, F, O}) where {G, D, KS, C, F, O} = O

"""
    conv_core_bytes(X, Y, O, WC, xs, ys, xb, stack) -> Int

The memory a core of a convolution design needs: two objects of `X` `BFloat16` and
of `Y` elements of `O` on its FIFOs, two objects of weights of `16 x WC`
`BFloat16`, its buffers of `xs` elements of images and `ys` of results, `xb`
elements of an image in 16 lanes each, the 16 lanes of a result on their way out,
and `stack` bytes of stack. Every buffer starts at a multiple of 64 bytes.
"""
function conv_core_bytes(X, Y, O, WC, xs, ys, xb, stack)
    aligned(bytes) = cld(bytes, 64) * 64
    return 2 * aligned(2 * X) + 2 * aligned(sizeof(O) * Y) + 2 * aligned(2 * 16 * WC) +
        aligned(2 * xs) + aligned(sizeof(O) * ys) + aligned(2 * 16 * xb) +
        aligned(16 * sizeof(O)) + stack
end

# The least stack a core of a convolution design is given; it gets what its
# buffers leave of its memory. The accumulators of a pooling window and the
# function's values are kept in registers, and what spills of them goes there;
# `aiecc` rejects a design whose cores need more.
const CONV_STACK = 2048

# The columns of cores of a convolution design.
const CONV_COLUMNS = 8

# The objects in a transfer that sends each to the four cores of a column: four
# buffer descriptors each, of the 16 of the column's shim tile.
const CONV_REPEATED = 3

# The ranges of images a column's transfer is made of at most: a part each of
# the images and of the results, which leaves buffer descriptors of the column's
# shim tile for a header and the weights.
const CONV_PARTS = 6

"""
    conv_shares(N, G; limit = typemax(Int)) -> Vector{Vector{NamedTuple}}

How a batch of `N` images is dealt out to the columns of a convolution design
whose cores take `G` images a round: for every column that has any, the ranges of
the batch it computes, each as `(first, rounds, spread)`. With `spread`, the
column's four cores compute `rounds * G` images each, one core after the other
from image `first` on (0-based); without, all four compute the `G` images from
`first` on. A range has at most `limit` rounds.

The rounds of four cores that cover the batch are dealt out evenly, the first
columns taking one more where they do not divide. The last range ends with the
batch, so it overlaps the one before it where the batch is not whole rounds of
four cores. A batch of fewer than `4 G` images is `G` to a column.
"""
function conv_shares(N::Integer, G::Integer; limit::Integer = typemax(Int))
    N >= G || error(
        "IRON: the cores of this convolution design take $G images at a time, and \
        the batch has $N"
    )
    Share = @NamedTuple{first::Int, rounds::Int, spread::Bool}
    N < 4 * G &&
        return [Share[(first = min((u - 1) * G, N - G), rounds = 1, spread = false)] for u in 1:cld(N, G)]
    rounds = cld(N, 4 * G)
    cols = min(CONV_COLUMNS, rounds)
    shares = [Share[] for _ in 1:cols]
    given = 0
    for c in 1:cols
        left = rounds ÷ cols + (c <= rounds % cols)
        while left > 0
            r = min(left, limit)
            push!(shares[c], (first = min(4 * given * G, N - 4 * r * G), rounds = r, spread = true))
            given += r
            left -= r
        end
    end
    return shares
end

# The elements of a buffer of images of `per` elements each that a column sends
# or receives for the range `share` of the batch: the images of each of its four
# cores, `Z` elements at a time, one core after the other.
function share_view(A, share, G, per, Z)
    run = share.rounds * G * per
    range = share.first * per .+ (1:(4 * run))
    return PermutedDimsArray(reshape(view(A, range), Z, run ÷ Z, 4), (1, 3, 2))
end

"""
    conv_program(stages; X, Y, weights, columns, canonical = false)

The design that computes the convolutions `stages` (a vector of
[`ConvStage`](@ref)) one after another in one launch, for batches of any size.
`X` and `Y` are the elements of an object of the images and of the results a
core receives and sends, and `weights` is the position of the buffer of weights,
`16 x columns x length(stages)` `BFloat16` as [`pack_conv_weights!`](@ref)
writes it, among the design's buffers. The buffers before it are the images and
results of the stages, by their positions in `stages`, each a vector of the
elements of its array. The buffer after it holds the headers, `X` `BFloat16` for
every core of a column, column of cores and stage, of which the first is the
number of rounds of the core (see [`conv_headers`](@ref)).

The cores and the array are the same for every batch; the runtime sequence deals
the images out as [`conv_shares`](@ref) says. With `canonical`, the program is
the one the design is compiled from: its runtime sequence has one transfer on
every FIFO of the host's and is never run, and the sequence of a batch is given
to [`instructions`](@ref).

A convolution can read the result of an earlier one: the launch waits for each to
be complete in its host buffer before it starts the next. The images a core takes
in a round are whole objects, `G * W * H * Cin` a multiple of `X`, and so are
the results with `Y`. All results are of one element type.
"""
function conv_program(
        stages::AbstractVector{ConvStage}; X::Integer, Y::Integer, weights::Integer,
        columns::Integer, canonical::Bool = false,
    )
    isempty(stages) && error("IRON: a design needs at least one convolution")
    O = kernel_output(first(stages).kernel)
    all(s -> kernel_output(s.kernel) === O, stages) ||
        error("IRON: the convolutions of a design store their results in one element type")
    (iseven(X) && Y * sizeof(O) % 4 == 0) || error(
        "IRON: objects are whole 32-bit words: $X BFloat16 and $Y $O are not"
    )
    xs = maximum(s -> kernel_images(s.kernel) * conv_geometry(s.kernel).input, stages)
    ys = maximum(s -> kernel_images(s.kernel) * conv_geometry(s.kernel).output, stages)
    for s in stages
        g = conv_geometry(s.kernel)
        G = kernel_images(s.kernel)
        (G * g.input % X == 0 && G * g.output % Y == 0) || error(
            "IRON: a core's $G images of $(g.input) elements and their results of \
            $(g.output) must be whole objects of $X and $Y elements"
        )
        weight_columns(s.kernel) <= columns || error(
            "IRON: a convolution's weights take $(weight_columns(s.kernel)) columns, \
            more than the $columns of an object"
        )
    end
    xb = maximum(s -> conv_geometry(s.kernel).input, stages)
    used = conv_core_bytes(X, Y, O, columns, xs, ys, xb, CONV_STACK)
    used <= CORE_MEMORY || error(
        "IRON: a core of this convolution design needs $used bytes of its $CORE_MEMORY"
    )
    stack = CONV_STACK + (CORE_MEMORY - used) ÷ 64 * 64

    cols = CONV_COLUMNS
    Wt = Tile{BFloat16, Tuple{16, columns}}
    x_in = ObjectFifo[ObjectFifo{Tile{BFloat16, Tuple{4 * X}}}("x_in$c") for c in 1:cols]
    x = ObjectFifo[ObjectFifo{Tile{BFloat16, Tuple{X}}}("x$(r)_$c") for r in 1:4, c in 1:cols]
    w_in = ObjectFifo[ObjectFifo{Wt}("w_in$c") for c in 1:cols]
    w = ObjectFifo[ObjectFifo{Wt}("w$c") for c in 1:cols]
    y = ObjectFifo[ObjectFifo{Tile{O, Tuple{Y}}}("y$(r)_$c") for r in 1:4, c in 1:cols]
    y_out = ObjectFifo[ObjectFifo{Tile{O, Tuple{4 * Y}}}("y_out$c") for c in 1:cols]

    rt = Runtime()
    core_stages = map(stages) do s
        g = conv_geometry(s.kernel)
        G = kernel_images(s.kernel)
        ConvCoreStage{G * g.input ÷ X, G * g.output ÷ Y, typeof(s.kernel)}()
    end
    for c in 1:cols, r in 1:4
        worker = Worker(
            conv_core, [consumer(x[r, c]), consumer(w[c]), producer(y[r, c])],
            Tuple(core_stages); manual = true, tile = (c - 1, r + 1),
            scratch = (
                Tile{BFloat16, Tuple{xs}}, Tile{O, Tuple{ys}}, Tile{O, Tuple{16}},
                Tile{BFloat16, Tuple{16, xb}},
            ),
            stack_size = stack,
        )
        start!(rt, worker)
    end
    for c in 1:cols
        link!(rt, x_in[c] => x[:, c]; col = c - 1)
        link!(rt, w_in[c] => w[c]; col = c - 1)
        link!(rt, y[:, c] => y_out[c]; col = c - 1)
    end

    header = weights + 1
    if canonical
        weights >= 3 || error("IRON: a convolution has images and a result ahead of the weights")
        for c in 1:cols
            fill!(rt, producer(x_in[c]), 1; wait = true)
            drain!(rt, consumer(y_out[c]), 2)
            fill!(rt, producer(w_in[c]), weights; wait = true)
        end
        argtypes = fill!(Vector{Type}(undef, header), tiletype(x_in[1]))
        argtypes[2], argtypes[weights] = tiletype(y_out[1]), Wt
        return Program(npu2, rt, argtypes)
    end

    # The host side: the weights of all stages, which the cores take as they
    # come to each stage, then each stage's headers, images and results, the
    # stage complete before the next starts.
    held = Dict{Int, Type}()
    buffer!(i, tile) = get!(held, i, tile) === tile || error(
        "IRON: buffer $i of the design is used as a $(held[i]) and as a $tile"
    )
    buffer!(weights, Tile{BFloat16, Tuple{16, columns, length(stages)}})
    buffer!(header, Tile{BFloat16, Tuple{X, 4, cols, length(stages)}})
    sent_w = [fill!(rt, producer(w_in[c]), weights; wait = true) for c in 1:cols]
    for (index, s) in enumerate(stages)
        g = conv_geometry(s.kernel)
        G = kernel_images(s.kernel)
        buffer!(s.x, Tile{BFloat16, Tuple{s.N * g.input}})
        buffer!(s.y, Tile{O, Tuple{s.N * g.output}})
        shares = conv_shares(s.N, G; limit = round_limit(s.kernel))
        heads = [fill!(H -> view(H, :, :, c, index), rt, producer(x_in[c]), header; wait = true) for c in 1:cols]
        sent = Transfer[]
        if first(first(shares)).spread
            for (c, column) in enumerate(shares)
                length(column) <= CONV_PARTS || error(
                    "IRON: a batch of $(s.N) images is more than this convolution \
                    design streams to the cores in one launch"
                )
                parts(buffer, per, Z) =
                    Pair{Int, Any}[buffer => (A -> share_view(A, share, G, per, Z)) for share in column]
                push!(sent, drain!(rt, consumer(y_out[c]), parts(s.y, g.output, Y)))
                push!(sent, fill!(rt, producer(x_in[c]), parts(s.x, g.input, X); wait = true))
            end
        else
            # Each object four times, for the four cores of a column: a
            # transfer has the buffer descriptors for `CONV_REPEATED` objects,
            # and the column's next one waits for it.
            function each(transfer!, endpoint, buffer, per, Z)
                for objects in Iterators.partition(0:(G * per ÷ Z - 1), CONV_REPEATED), (c, column) in enumerate(shares)
                    await!(rt, heads[c])
                    start = only(column).first * per
                    repeated = Pair{Int, Any}[buffer => (A -> view(A, start + k * Z .+ (1:Z))) for k in objects for _ in 1:4]
                    heads[c] = transfer!(rt, endpoint(c), repeated; wait = true)
                end
                return nothing
            end
            each(fill!, c -> producer(x_in[c]), s.x, g.input, X)
            each(drain!, c -> consumer(y_out[c]), s.y, g.output, Y)
        end
        foreach(t -> await!(rt, t), heads)
        foreach(t -> await!(rt, t), sent)
    end
    foreach(t -> await!(rt, t), sent_w)
    all(i -> haskey(held, i), 1:maximum(keys(held))) ||
        error("IRON: the convolutions' buffers must be numbered from 1 without gaps")
    return Program(npu2, rt, Type[held[i] for i in 1:length(held)])
end

"""
    round_limit(kernel) -> Int

The most rounds in one range of [`conv_shares`](@ref) for `kernel`: the images of
a core, and its results, are no further apart in their buffers than a DMA of the
host steps.
"""
function round_limit(kernel::ConvKernel)
    g = conv_geometry(kernel)
    G = kernel_images(kernel)
    bytes = max(2 * g.input, sizeof(kernel_output(kernel)) * g.output)
    return 4 * SHIM_DMA.max_stride ÷ (G * bytes)
end

"""
    conv_headers(stages) -> Matrix{Int}

The number of rounds of the cores of every column of a convolution design, for
each of `stages`: what its headers hold (see [`conv_program`](@ref)).
"""
function conv_headers(stages::AbstractVector{ConvStage})
    headers = zeros(Int, CONV_COLUMNS, length(stages))
    for (index, s) in enumerate(stages)
        shares = conv_shares(s.N, kernel_images(s.kernel); limit = round_limit(s.kernel))
        for (c, column) in enumerate(shares)
            headers[c, index] = sum(share -> share.rounds, column)
        end
    end
    return headers
end
