# Tile kernels beyond matrix products

`examples/algorithms/` has tile kernels for computations that are no matrix
product on their face: a separable blur, a batch of FFTs, FIR filters, nearest
neighbors, trajectories of the Lorenz system with Runge-Kutta steps, and a
convolution. Each example checks its results against a version for the host
and prints the times below. This page says what they show: where an NPU2
(Strix) is the faster place for such a computation, and where it is not.

## Times

Measured on an AMD Ryzen AI 7 PRO 360 (3 Zen 5 and 5 Zen 5c cores, AVX-512),
with the NPU at 1810 MHz and nothing else running. "Launch" is one launch with
the data already in the NPU's arrays. "With copies" adds copying the input from
host arrays and the results back. The host's version runs with 4 threads; the
machine has 8 cores, so more threads give the host at most twice the speed
where the computation is not bound by memory. All times are milliseconds, the
smallest of several runs, and each row is one batch of the size given.

| Computation, one batch | Launch | With copies | Host, 4 threads | Faster |
|---|---|---|---|---|
| Blur, `BFloat16`, 1024 x 1024 pixels, as a product with a band matrix | 0.33 | 0.62 | 0.19 | host, 3.3 times |
| Blur, `Int8`, 1024 x 1024 pixels, as a product with a band matrix | 0.39 | 0.44 | 0.08 | host, 5.7 times |
| Blur, `Float32`, 1024 x 1024 pixels, by parts of a tile | 0.43 | 0.75 | 0.29 | host, 2.6 times |
| Convolution 5 x 5, 28 x 28 x 1 to 6 channels, 256 images | 0.75 | 0.83 | 1.05 | NPU, 1.3 times |
| Convolution 5 x 5, 12 x 12 x 6 to 16 channels, 256 images | 0.44 | 0.48 | 1.66 | NPU, 3.5 times |
| FFT, 2048 signals of 512 points, `Float32` | 0.68 | 2.90 | 0.47 | host, 6.1 times |
| FIR filter of 65 coefficients by FFTs, 128 signals of 24576 samples | 4.97 | 6.86 | 3.23 | host, 2.1 times |
| FIR filter of 9 coefficients, sums directly, `Float32`, 512 x 24576 samples | 4.60 | 8.88 | 2.25 | host, 3.9 times |
| FIR filter of 33 coefficients, sums directly, `Float32`, 512 x 24576 samples | 13.35 | 18.07 | 6.82 | host, 2.7 times |
| FIR filter of 9 coefficients, `BFloat16`, 256 x 24576 samples | 0.64 | 2.15 | 0.94 | host, 2.3 times |
| FIR filter of 17 coefficients, `BFloat16`, 256 x 24576 samples | 0.68 | 2.13 | 1.30 | host, 1.6 times |
| FIR filter of 17 coefficients, `Int16`, 256 x 24576 samples | 0.92 | 1.89 | 0.75 | host, 2.5 times |
| Lorenz system, 8192 trajectories, 2000 Runge-Kutta steps | 14.25 | 14.25 | 8.94 | host, 1.6 times |
| Nearest neighbors, 4096 queries among 4096 points of 64 dimensions | 1.36 | 1.91 | 12.36 | NPU, 6.5 times |

The column "Faster" compares the time with copies to the host's.

## What the times say

- **The NPU wins where the work is products of matrices with many
  multiplications for each byte that moves.** Nearest neighbors is one product
  of 4096 x 64 x 4096 and a search for the smallest of each row; the
  convolutions are sums of products with 25 to 150 terms for each result.
- **The host wins every computation that touches each element a few times.**
  A blur has 10 multiplications a pixel, a short filter 9 to 33 a sample, and an
  FFT of 512 points 9 stages. The host's vectors of 16 `Float32` do that at the
  speed of its memory. For the FFT, the copies and the reordering of the result
  on the host take three times as long as the launch.
- **A convolution is faster still as one product of tiles.** `conv_pooled!` in
  the example takes 13,400 cycles of a core for an image of 28 x 28 with 6
  kernels, a bias, `relu` and the pooling, at 10000 images, against 2.8 times
  that for the kernel behind `conv`; for 12 x 12 x 6 with 16 kernels it is
  18,500 cycles, against 1.2 times that. It is not what `conv` runs yet: its
  rows are whole vectors, which the host has to pad and cut.
- **The Lorenz system loses by a factor of 1.6 though no data moves.** A step of
  16 trajectories takes 722 cycles on a core, for 31 products and 37 sums of
  `Float32`, which the vector unit computes from parts; the host has them as
  single instructions.
- **Copies matter as much as the kernel.** Where the input is made in the NPU's
  array and the result is used there, the `BFloat16` filter of 17 coefficients
  takes 2.33 ms against 3.09 ms on the host for the same steps, and that of 9
  coefficients 2.19 ms against 2.74 ms. Copying from and to host arrays turns
  both into a loss.

## How close the kernels are to the hardware

| Kernel | Measured on a core | Limit, and where it is from |
|---|---|---|
| Nearest neighbors | 3.3 cycles a pair of a query and a point (64 multiplications) | 2.2 cycles: the product of `BFloat16` tiles at its best shape reaches 29.5 multiplications a cycle |
| Lorenz | 722 cycles a step of 16 trajectories | about 350 instructions of the vector unit, one a cycle, counted from the operations of a step |
| FFT | 33 cycles a point | 12.9 cycles with 16 lanes of `Float32`, counted the same way. AMD's library reaches 1.76 cycles a point with 16-bit integers and a kernel written by hand (Vitis DSP library 2024.2, `fft_ifft_dit_1ch`, 512 points, AIE-ML) |
| Blur as a product | 1.2 (`Int8`) and 2.3 (`BFloat16`) cycles a pixel for the product, 7.1 and 12.4 with the pass along the rows | the bytes: 2 to 6 MB a launch move in 0.04 to 0.1 ms |
| Convolution, 256 images | 0.30 to 0.47 ms a launch with `nt.conv!`; pooled, with a bias and `relu`, 0.22 to 0.27 ms | as one product of tiles 0.12 to 0.14 ms (`conv_patches!` in the example), pooled 0.14 to 0.17 ms (`conv_pooled!`); the host pads the images and cuts the results for both, which costs more than the launch today |
| Pooled convolution as a product, 10000 images | 13,400 (28 x 28 x 1 to 6) and 18,500 (12 x 12 x 6 to 16) cycles an image | 3,900 and 10,400 cycles for the products alone, at 29.5 multiplications a cycle |

None of these kernels reaches its limit. Those with a limit in cycles take 1.5 to
3.4 times as long, for three reasons:

- **Work around the products.** A convolution copies the image into patches and
  pools the results, and nearest neighbors searches each row for its smallest.
- **Vectors that are not full.** A row of the result takes whole vectors of 16:
  of the products of the two convolutions above, 75% and 50% are for positions
  that the result has.
- **`Float32` arithmetic.** A product of `Float32`, as in the FFT and the Lorenz
  system, is several instructions.

The limit for `BFloat16` is not that of the hardware either: products in block
floating point reach 137 multiplications a cycle on each core of the whole array
([arXiv 2512.13282](https://arxiv.org/abs/2512.13282)), against 29.5 here.

## Writing such a kernel

- Say the computation as a product of tiles where there is one: a blur is a
  product with a band matrix, distances are a product and two sums of squares,
  a convolution is a product of patches of the image with the weights.
- Parts of a tile at a `step` ([`nt.extract`](@ref)) read neighbors without
  copies: a stencil is a broadcast of several of them.
- `transpose` of a tile costs well under a cycle an element for sizes that are
  powers of two, and about 10 cycles otherwise: choose tiles to fit.
- Keep data in `NPUArray`s between launches. `IRON.on_host` gives the host's
  view of an array without a copy; a flush of the cache costs about 0.01 ms a
  megabyte, 0.02 ms after a write.
- A part at a step starts at a row that is known when the kernel is compiled.
  For several of them in turn, fold over a tuple of constants (`filled` in
  `examples/algorithms/conv.jl`) and not over a loop's counter.
