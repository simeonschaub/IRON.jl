# Convolutions of `NPUArray`s as statements of a run: what a convolution is as
# a producer, its store, and the weights in the form the cores read them.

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

# The numbers of images a core takes at a time that a design is made for.
const CONV_IMAGES = (1, 2, 4, 8, 16)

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
