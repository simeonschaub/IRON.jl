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

A core computes a convolution as one product of matrices: a row for each
position of the result, with the elements of the image that a kernel meets
there, times a column of weights for each channel. IRON chooses how much of it a
core does at a time:

- **Whole images.** A core has all the kernels and an image, and computes some
  rows of the result at a time where the patches of all of them do not fit its
  memory. This is for images with few channels.
- **16 or 32 images at a time**, where they are small.
- **Parts of the channels.** Layers with many channels, such as 14 x 14 x 64
  images with 64 kernels, load the channels of an image in parts and add up the
  products. The four cores of a column then share the channels of the result, if
  the kernels do not fit one of them.
- **Strips of an image**, where a core has room for none of these: it loads the columns
  that some rows of the result need, and the last of them again with the next strip.

The batch is dealt to the cores. A compiled design serves batches of every size:
a new size takes a fraction of a second, not a build. Only where another of the
ways above is faster for it is a design built: small images in batches of a few
and of hundreds, for example.

## Limits

- The convolution must have stride 1, no padding, dilation 1 and one group.
- The pooling window must be square, with its stride equal to its size and no
  padding.
- What a part of the result needs must fit the 64 KiB of a core: the part of the
  images for it and the weights, both twice, and the matrix of the product, which has
  2 bytes for each position of the part times each element of a kernel in the
  channels that are loaded. That matrix is what refuses most layers. A part has at
  least one line of the result along the first dimension (two or three with a
  pooling), so the first dimension of an image is limited and the second is not:
  with 3 channels and 8 kernels of 3 x 3, pooled, the first can be 336.
- With a bias or another argument for each channel, the four cores of a column share
  the channels only if each has an even number of them. Other layers take another
  of the ways above, which can be slower.

`conv` and `maxpool` name what they get otherwise, and the error says so when
an image does not fit.

## MNIST with LeNet-5 and an MLP

`examples/mnist.jl` trains LeNet-5 and a 784-512-512-10 MLP on the CPU with
Flux and runs them on the 10000 MNIST test images, each network as one
function like the one above. Every NPU result has the same classes as the
network computed on the host with the same number formats. Time for a batch
of 10000 with the images on the device, the fastest of 20 calls, against the
network in `Float32` on the CPU with NNlib (Ryzen AI 7 PRO 360, 6 threads):

| network, weights          | accuracy, NPU | accuracy, CPU `Float32` | NPU     | CPU    |
|:--------------------------|--------------:|------------------------:|--------:|-------:|
| MLP, `BFloat16`           | 97.62 % | 97.63 % | 17.7 ms | 44 ms  |
| MLP, FP8 E4M3             | 97.64 % | 97.63 % | 22.9 ms | 44 ms  |
| MLP, MXFP4                | 97.51 % | 97.63 % | 22.4 ms | 44 ms  |
| MLP, `Int8`               | 97.61 % | 97.63 % | 10.8 ms | 44 ms  |
| LeNet-5, `BFloat16`       | 98.92 % | 98.92 % | 20.8 ms | 190 ms |
| LeNet-5, FP8 E4M3         | 98.85 % | 98.92 % | 22.8 ms | 190 ms |
| LeNet-5, MXFP4            | 98.85 % | 98.92 % | 25.9 ms | 190 ms |

The MLP's `Int8` weights and activations are quantized after training, and
its logits equal the host's. The FP8 and MXFP4 rows store only the dense
layers that way; LeNet's convolutions stay `BFloat16`. Run on their own at a
batch of 10000, LeNet's convolutions take 13.1 ms and its dense layers
4.2 ms.
