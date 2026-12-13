# Convolutions on the whole NPU2 array: the images of a batch are dealt out to the
# cores, and each core computes all output channels of the images it is given.
#
#   * Column `c` of the array takes a contiguous range of `4 L` images and its four
#     cores `L` each, `G` at a time. The host streams the column's images through
#     the column's memory tile in objects of `X` elements, the cores' next objects
#     one after another, and the memory tile splits each into the four.
#   * The memory tile also broadcasts the weights of a convolution to the column's
#     cores, one object per convolution, which a core holds while it computes.
#   * A core copies the objects of its `G` images into a buffer of its own,
#     convolves them into another and sends that in objects of `Y` elements, which
#     the memory tile joins into the column's stream to the host.
#
# The work is the same for every core, `L` images. Where the batch is not `32 L`
# images, the last column takes the `4 L` images that end the batch, and the
# images it shares with the column before it are computed twice and written twice
# with the same values.

"""
    ConvStage(; kernel, x, y, N, cols, bands)

One convolution of a [`conv_program`](@ref): `kernel` (a [`ConvKernel`](@ref)) of
the `N` images in buffer `x` into buffer `y`, on `cols` columns of the array,
each core computing `bands` rounds of the kernel's `G` images.
"""
Base.@kwdef struct ConvStage
    kernel::ConvKernel
    x::Int
    y::Int
    N::Int
    cols::Int
    bands::Int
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

# Where column `c` of `cols` starts in a batch of `N` images, `4 L` per column.
column_start(c, L, N) = min((c - 1) * 4 * L, N - 4 * L)

# The elements of a buffer of images of `per` elements each that column `c`
# sends or receives: the `L` images of each of its four cores, `Z` elements at a
# time, one core after the other.
function column_view(A, c, L, N, per, Z)
    first = column_start(c, L, N) * per
    run = L * per
    return PermutedDimsArray(reshape(view(A, (first + 1):(first + 4 * run)), Z, run ÷ Z, 4), (1, 3, 2))
end

"""
    conv_program(stages; G, X, Y, weights, columns)

The design that computes the convolutions `stages` (a vector of
[`ConvStage`](@ref)) one after another in one launch. `X` and `Y` are the elements
of an object of the images and of the results a core receives and sends, and
`weights` is the position of the buffer of weights, `16 x columns x
length(stages)` `BFloat16` as [`pack_conv_weights!`](@ref) writes it, among the
design's buffers. The others are the images and results of the stages, by their
positions in `stages`, each a vector of the elements of its array.

A convolution can read the result of an earlier one: the launch waits for each to
be complete in its host buffer before it starts the next. The images of a stage
are whole objects for every core and round, `G * W * H * Cin` a multiple of `X`,
and so are the results with `Y`. All results are of one element type.
"""
function conv_program(
        stages::AbstractVector{ConvStage}; X::Integer, Y::Integer, weights::Integer,
        columns::Integer,
    )
    isempty(stages) && error("IRON: a design needs at least one convolution")
    O = kernel_output(first(stages).kernel)
    all(s -> kernel_output(s.kernel) === O, stages) ||
        error("IRON: the convolutions of a design store their results in one element type")
    cols = maximum(s -> s.cols, stages)
    all(s -> s.cols == cols, stages) ||
        error("IRON: the convolutions of a design use the same columns of the array")
    1 <= cols <= 8 || error("IRON: the array has 8 columns of cores; got $cols")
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
        L = s.bands * G
        (4 * L <= s.N <= s.cols * 4 * L) || error(
            "IRON: $(s.cols) columns of the array, 4 cores each, with $L images each \
            cover from $(4 * L) to $(s.cols * 4 * L) images; got $(s.N)"
        )
    end
    xb = maximum(s -> conv_geometry(s.kernel).input, stages)
    used = conv_core_bytes(X, Y, O, columns, xs, ys, xb, CONV_STACK)
    used <= CORE_MEMORY || error(
        "IRON: a core of this convolution design needs $used bytes of its $CORE_MEMORY"
    )
    stack = CONV_STACK + (CORE_MEMORY - used) ÷ 64 * 64

    Wt = Tile{BFloat16, Tuple{16, columns}}
    x_in = [ObjectFifo{Tile{BFloat16, Tuple{4 * X}}}("x_in$c") for c in 1:cols]
    x = [ObjectFifo{Tile{BFloat16, Tuple{X}}}("x$(r)_$c") for r in 1:4, c in 1:cols]
    w_in = [ObjectFifo{Wt}("w_in$c") for c in 1:cols]
    w = [ObjectFifo{Wt}("w$c") for c in 1:cols]
    y = [ObjectFifo{Tile{O, Tuple{Y}}}("y$(r)_$c") for r in 1:4, c in 1:cols]
    y_out = [ObjectFifo{Tile{O, Tuple{4 * Y}}}("y_out$c") for c in 1:cols]

    rt = Runtime()
    for c in 1:cols, r in 1:4
        core_stages = map(stages) do s
            g = conv_geometry(s.kernel)
            G = kernel_images(s.kernel)
            ConvCoreStage{c <= s.cols, s.bands, G * g.input ÷ X, G * g.output ÷ Y, typeof(s.kernel)}()
        end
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

    # The host side: the weights of all stages, which the cores take as they
    # come to each stage, then each stage's images and results, the stage
    # complete before the next starts.
    held = Dict{Int, Type}()
    buffer!(i, tile) = get!(held, i, tile) === tile || error(
        "IRON: buffer $i of the design is used as a $(held[i]) and as a $tile"
    )
    buffer!(weights, Tile{BFloat16, Tuple{16, columns, length(stages)}})
    sent_w = [fill!(rt, producer(w_in[c]), weights; wait = true) for c in 1:cols]
    for s in stages
        g = conv_geometry(s.kernel)
        L = s.bands * kernel_images(s.kernel)
        buffer!(s.x, Tile{BFloat16, Tuple{s.N * g.input}})
        buffer!(s.y, Tile{O, Tuple{s.N * g.output}})
        sent = []
        for c in 1:s.cols
            push!(sent, drain!(A -> column_view(A, c, L, s.N, g.output, Y), rt, consumer(y_out[c]), s.y))
            push!(sent, fill!(A -> column_view(A, c, L, s.N, g.input, X), rt, producer(x_in[c]), s.x; wait = true))
        end
        foreach(t -> await!(rt, t), sent)
    end
    foreach(t -> await!(rt, t), sent_w)
    all(i -> haskey(held, i), 1:maximum(keys(held))) ||
        error("IRON: the convolutions' buffers must be numbered from 1 without gaps")
    return Program(npu2, rt, Type[held[i] for i in 1:length(held)])
end
