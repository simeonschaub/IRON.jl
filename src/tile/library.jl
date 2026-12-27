# The tile kernel of the library: a convolution. The file is part of the
# module `NPUTile`.
#
# Dense layers, attention and layer normalization as tile kernels are in
# `examples/tile_dense.jl` and `examples/tile_attention.jl`, written with what
# this module makes public.

using ..IRON: ConvKernel, conv_geometry, conv_images!, kernel_output, kernel_images, pack_conv_weights!

public conv!

# The elements of an image, of its result, the columns of the weights and the
# images of a tile of the convolution `kernel`, as constants of a kernel.
@generated function conv_tile_sizes(kernel::ConvKernel{G, D, KS, C, F, O}) where {G, D, KS, C, F, O}
    g = conv_geometry(D, KS, C, F)
    return :(($(g.input), $(g.output), $(g.blocks * (g.K + g.Q)), $G))
end

"""
    nt.conv!(y, w, x, kernel)

The convolution `kernel`, a [`ConvKernel`](@ref) passed as an
[`nt.Constant`](@ref), as a tile kernel: a grid point is the `G` images of
the kernel, which a core convolves with the weights, applies the kernel's
function to and pools. `x` holds an image in each column and `y` a result in
each column, as `reshape` gives them from arrays of `W x H x C x N`; `w` is
the weights as [`pack_conv_weights!`](@ref) writes them.

    kernel = IRON.ConvKernel{1, (28, 28, 1), (5, 5), 6, Nothing, BFloat16}()
    @npu nt.conv!(reshape(y, :, n), w, reshape(x, :, n), nt.Constant(kernel))
"""
function conv!(y, w, x, kernel)
    input, output, columns, G = conv_tile_sizes(kernel)
    j = bid(1)
    images = load(x, (1, j), (input, G))
    weights = load(w, (1, 1), (16, columns))
    results = Tile{kernel_output(kernel)}(undef, output, G)
    conv_images!(
        reshape(images, input * G), weights, reshape(results, output * G),
        Tile{kernel_output(kernel)}(undef, 16), Tile{BFloat16}(undef, 16, input), kernel,
    )
    store(y, (1, j), results)
    return nothing
end

default_grid(::typeof(conv!), y, w, x, kernel::Constant) = (cld(size(x, 2), kernel_images(kernel[])),)
