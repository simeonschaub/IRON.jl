```@meta
CurrentModule = IRON
```

# Convolutions

With IRON's extension for NNlib loaded, `NNlib.conv(x, w)` of `BFloat16`
`NPUArray`s, images `W x H x C x N` and kernels `KW x KH x C x Cout`, runs on the
NPU with sums in `Float32`, and so does the form with a `DenseConvDims` that
Flux's `Conv` calls. Kernels are flipped as NNlib does it, or not with
`flipped = true`. Under `@fuse` a convolution fuses like a product: a bias per
channel, an `NPUArray` of `1 x 1 x Cout`, elementwise functions, `BFloat16`
numbers (given at run time), one `NNlib.maxpool` and the conversion to
`BFloat16` run in the cores, and `reshape` of the result is another array of
the same buffer, which IRON knows it to be, so a convolutional network is one
function:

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

Consecutive convolutions are stages of one launch, and consecutive products of
another, so this is two launches. A product or convolution that reads a
`reshape` of what an earlier one stores gets what was stored, as it would
with the array itself: in the same launch where the cores read the buffer
itself, and in a later one where the host copies or packs what they read
before the launch (kernels, a padded matrix, the images of a batch of fewer
than four). On host arrays the same function is NNlib's
and Julia's.

Each core convolves whole images. A column's memory tile splits the column's
share of the batch among its four cores and joins their results, and the host
streams each share as one transfer. The cores read how many images they are sent
from a header ahead of them, so a design is compiled for a kind of convolution
and serves batches of every size: a new size takes a new runtime sequence, a
fraction of a second, not a build. The batch is dealt out evenly, and where it
does not divide, the last share overlaps the one before it by fewer images than
four cores take at a time. A batch of fewer images than the four cores of a
column take is sent to all four, object by object; where an image is many
objects, as for convolutions that share a launch, such a batch is filled up
with images of zeros and run like one of four, on copies of its images and
results. A core first spreads each element of
an image over the 16 lanes of a vector, so that the convolution is vector loads
and multiply-adds, 16 output channels at a time, or 8 channels at two
neighboring positions where there are at most 8 channels and a 2 x 2 pool. It
keeps the sums of a pooling window in registers and sends only the pooled
`BFloat16` activations. Only the weights are packed on the host per call.

An image and its result must fit a core's memory next to the weights; the error
says so when they do not. The
convolution must have stride 1, no padding, dilation 1 and one group, and the
pooling window must be square, with its stride equal to its size and no padding;
`conv` and `maxpool` name what they get otherwise.

## MNIST with LeNet-5 and an MLP

`examples/mnist.jl` trains LeNet-5 and a 784-512-512-10 MLP on the CPU with Flux
and runs them on the 10000 MNIST test images, each network one function like the
one above, on `Float32` arrays on the CPU and on `NPUArray`s on the NPU. Every NPU result has the same
classes as the network computed on the host with the same number formats. Time
per batch of 10000 with the images on the device, the fastest of 20 calls with
the NPU at 1730 to 1810 MHz, against the network in `Float32` on the CPU with
NNlib (Ryzen AI 7 PRO 360, 6 threads):

| network, weights          | accuracy, NPU | accuracy, CPU `Float32` | NPU     | CPU    |
|:--------------------------|--------------:|------------------------:|--------:|-------:|
| MLP, `BFloat16`           | 97.62 % | 97.63 % | 17.7 ms | 44 ms  |
| MLP, FP8 E4M3             | 97.64 % | 97.63 % | 22.9 ms | 44 ms  |
| MLP, MXFP4                | 97.51 % | 97.63 % | 22.4 ms | 44 ms  |
| MLP, `Int8`               | 97.61 % | 97.63 % | 10.8 ms | 44 ms  |
| LeNet-5, `BFloat16`       | 98.92 % | 98.92 % | 20.8 ms | 190 ms |
| LeNet-5, FP8 E4M3         | 98.85 % | 98.92 % | 22.8 ms | 190 ms |
| LeNet-5, MXFP4            | 98.85 % | 98.92 % | 25.9 ms | 190 ms |

The MLP's `Int8` weights and activations are quantized after training: the
pixels are halved to 0 to 127, each layer's weights are scaled so the largest is
127, and each layer's shift is the smallest that keeps the largest sum of 2000
training images within `Int8`. Its logits equal the host's. The FP8 and MXFP4
rows store only the dense layers that way; LeNet's convolutions stay `BFloat16`.
Run on their own at batch 10000, LeNet's convolutions take 13.1 ms and its
dense layers 4.2 ms. A core spends about a quarter of the first convolution
writing its results, one element at a time.
