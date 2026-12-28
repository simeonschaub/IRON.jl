```@meta
CurrentModule = IRON
```

# How the NPU works

This page gives the picture of the NPU that the rest of the guide relies on.
It takes five minutes and has no code.

## A grid of small cores

The NPU2 (Strix) is an array of 8 columns. Each column has four cores, a
memory tile and a shim tile:

```text
        column 1     column 2            column 8
       +---------+  +---------+         +---------+
       |  core   |  |  core   |         |  core   |
       |  core   |  |  core   |   ...   |  core   |    32 cores
       |  core   |  |  core   |         |  core   |
       |  core   |  |  core   |         |  core   |
       +---------+  +---------+         +---------+
       | memory  |  | memory  |   ...   | memory  |    split, repeat and join streams
       +---------+  +---------+         +---------+
       |  shim   |  |  shim   |   ...   |  shim   |    read and write host memory
       +----+----+  +----+----+         +----+----+
            |            |                   |
       -----+------------+-------------------+-----
                 host memory (NPUArrays)
```

- A **core** is a small processor with a program of its own. It has 64 KiB of
  memory for data and 16 KiB for code. Its vector unit has registers of 512
  bits, and it multiplies `BFloat16` numbers (adding up in `Float32`) and
  `Int8` numbers (adding up in `Int32`).
- A **memory tile** passes streams on between the shim tile and the cores of
  its column. It can split one stream among the four cores, send the same data
  to all four, and join their results into one stream.
- A **shim tile** copies between host memory and the streams.

The pieces are connected by **streams**. Data arrives at a core as a sequence
of fixed-size buffers, which MLIR-AIE calls the objects of an *object FIFO*,
and leaves the same way.

## How this differs from a GPU

A GPU kernel indexes into arrays in the GPU's memory. It can read any element
at any time, and thousands of threads do so at once. On the NPU:

| | GPU | NPU |
|:--|:--|:--|
| memory | kernels share the device's memory and index it freely | a core sees only its own 64 KiB; there is no shared memory to load from |
| data | stays where it is; a kernel reads what it needs | is streamed to each core, and the results are streamed back |
| order of accesses | decided by the kernel as it runs | fixed before the launch starts: a core cannot ask for data |
| parallelism | thousands of threads run one kernel | 32 cores, each with its own program |
| what is loaded | a kernel, quickly | a *design*: the programs of all cores and the routes between them. Loading another design takes a millisecond or two |

So a computation on the NPU has two halves. The cores run a program on the
buffers that arrive. The host runs a fixed sequence of transfers that cuts the
arrays into those buffers and puts the results back together. The two must
agree exactly, and what a core works on must fit in 64 KiB.

## Tiles

A core therefore computes on a **tile**: a block of an array that is small
enough for it, such as 64 x 64 elements of a matrix. A 64 x 64 tile of
`BFloat16` is 8 KiB.

!!! note "Two meanings of tile"
    AMD's documentation calls the hardware units tiles (compute tiles, memory
    tiles, shim tiles). In this guide a *tile* is a block of an array, and a
    compute tile is called a *core*. Memory tiles and shim tiles keep their
    names.

For a matrix product or an [`@fuse`](@ref "`@fuse` and networks") expression,
IRON chooses the tiles and derives the two halves: the program of the cores
and the transfers of the host. In a
[low-level design](@ref "Writing kernels") you write both.

## What makes a launch fast or slow

Moving data costs more than computing on it. The cores multiply fast, and
most launches wait for the streams. That leads to a few rules:

1. **Send less.** Narrow a result to `BFloat16` in the cores, and half the
   data comes back. Weights in 8, 6 or 4 bits are fewer bytes to send (see
   [Operands in lower precision](@ref)).
2. **Send long runs.** The host is fast when a transfer walks through memory
   in order, and slow when it hops.
3. **Launch rarely, and stay on one design.** Every launch has a fixed cost,
   and loading another design costs more than many products take. `@fuse`
   around a function runs its products as one launch.
4. **Compute where the data is.** Apply the bias and the activation in the
   core that has the product, not in a second pass or on the host.
5. **Use the vector unit.** Matrix products and fused functions run on
   vectors. Scalar floating-point code calls a library routine for most
   operations.
6. **Fit a core's memory.** A larger tile means fewer transfers, but two
   buffers for each stream and what a kernel keeps have to fit in 64 KiB.

[Performance and caching](@ref) says what is compiled when and where it is
kept.
