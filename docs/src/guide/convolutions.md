```@meta
CurrentModule = IRON
```

# Convolutions

With NNlib loaded, `NNlib.conv(x, w)` of `BFloat16` `NPUArray`s runs on the
NPU, with sums in `Float32`. Images are `W x H x C x N` and kernels
`KW x KH x C x Cout`. The form with a `DenseConvDims`, which Flux's `Conv`
calls, works too. Kernels are flipped as NNlib does it, or not with
`flipped = true`.

Under `@fuse` a convolution fuses like a matrix product. These run in the
cores:

- a bias for each channel, an `NPUArray` of `1 x 1 x Cout`;
- elementwise functions, and `BFloat16` numbers, which are sent at run time;
- one `NNlib.maxpool`;
- the conversion to `BFloat16`.

`reshape` of the result is another array of the same memory. So a
convolutional network is one function:

```julia
using NNlib: conv, maxpool, relu, softmax

@fuse function lenet(x, w1, b1, w2, b2, W3, b3, W4, b4, W5, b5)
    h1 = BFloat16.(maxpool(relu.(conv(x, w1) .+ b1), (2, 2)))      # 12 x 12 x 6 x N
    h2 = BFloat16.(maxpool(relu.(conv(h1, w2) .+ b2), (2, 2)))     # 4 x 4 x 16 x N
    h3 = BFloat16.(relu.(W3 * reshape(h2, 256, :) .+ b3))
    h4 = BFloat16.(relu.(W4 * h3 .+ b4))
    return softmax(W5 * h4 .+ b5; dims = 1)
end
```

Consecutive convolutions are stages of one launch, and consecutive products
of another, so this is two launches. On host arrays the same function is
NNlib's and Julia's.

Each core convolves whole images. A column's memory tile splits the column's
share of the batch among its four cores and joins their results. A core keeps
the sums of a pooling window in registers and sends only the pooled
`BFloat16` activations.

## Limits

- The convolution must have stride 1, no padding, dilation 1 and one group.
- The pooling window must be square, with its stride equal to its size and no
  padding.
- The batch needs at least 4 images.
- An image and its result must fit a core's memory next to the weights.

`conv` and `maxpool` name what they get otherwise, and the error says so when
an image does not fit.

## MNIST with LeNet-5 and an MLP

`examples/mnist.jl` trains LeNet-5 and a 784-512-512-10 MLP on the CPU with
Flux and runs them on the 10000 MNIST test images, each network as one
function like the one above, on `Float32` arrays on the CPU and on
`NPUArray`s on the NPU. It runs them with weights in `BFloat16`, FP8 and
MXFP4, and the MLP in `Int8` too, and compares the classes and the accuracy
with the host's.

The MLP's `Int8` weights and activations are quantized after training: the
pixels are halved to 0 to 127, each layer's weights are scaled so the largest
is 127, and each layer's shift is the smallest that keeps the largest sum of
2000 training images within `Int8`. The FP8 and MXFP4 variants store only the
dense layers that way; LeNet's convolutions stay `BFloat16`.
