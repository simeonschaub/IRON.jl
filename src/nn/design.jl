# What the kernel of a convolution says of itself (see `kernels.jl`).
kernel_images(::ConvKernel{G}) where {G} = G
kernel_output(::ConvKernel{G, D, KS, C, F, O}) where {G, D, KS, C, F, O} = O
