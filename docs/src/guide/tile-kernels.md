# Tile kernels

A tile kernel is a Julia function that says what one core computes for one
point of a grid: which tiles of the arrays it loads, what it does with them,
and which tiles it stores. `@npu` launches it for every point of the grid on
the 32 cores. IRON reads the indices of the loads and stores, and derives from
them everything else: which data a column of cores shares, the transfers of
the host, and the code of a core. The model and its names follow
[cuTile.jl](https://github.com/JuliaGPU/cuTile.jl).

It sits between [`@fuse`](@ref), which takes array expressions and chooses the
layout itself, and the [low-level design API](@ref "Designs on the whole array"),
where every FIFO and transfer is written by hand.

## A first kernel

A dense layer, `y = relu.(W * x .+ b)`, for a matrix `x` with many columns:

```julia
using IRON
using IRON: bid, num_tiles, load, store
using BFloat16s: BFloat16

relu(x) = max(x, zero(x))

function dense_columns!(y, W, x, b, tiles)
    tm, tn, K = tiles
    j = bid(1)                                     # this grid point: a block of columns
    xs = load(x, (1, j), (K, tn))                  # tile (1, j) of x in tiles of K x tn
    for i in 1:num_tiles(W, 1, (tm, K))
        w = load(W, (i, 1), (tm, K))
        acc = muladd(w, xs, zeros(Tile{Float32}, tm, tn))
        store(y, (i, j), BFloat16.(relu.(acc .+ Float32.(load(b, i, (tm,))))))
    end
    return nothing
end

y = NPUArray{BFloat16}(undef, 512, 1024)
@npu grid = (cld(1024, 16),) tiles = (32, 16, 128) dense_columns!(y, W, x, b)
```

`bid(axis)` is the grid point, from 1. `load(A, index, shape)` is tile `index`
of the array `A` cut into tiles of `shape`, and `store(A, index, tile)` writes
one. `tiles = (...)` is passed to the kernel as its last argument; it is an
[`IRON.Constant`](@ref), so the kernel is compiled for these sizes. The grid is
an argument of the launch: the same compiled kernel runs on any grid and on
arrays of any size.

From this kernel IRON derives that

- the tile of `x` depends on the grid point, so each core is sent its own;
- the tiles of `W` and `b` do not, so the four cores of a column are sent the
  same ones, once for each of the 16 iterations of the loop;
- the tile of `y` depends on both, so a core sends 16 tiles a grid point.

[`IRON.@device_code_tiles`](@ref) prints this without launching anything:

```julia
IRON.@device_code_tiles grid = (64,) tiles = (32, 16, 128) dense_columns!(y, W, x, b)
```

```text
tile kernel `dense_columns!` on the grid (64,):
  load  arg3      tile 128x16 at (1, bid(1)); depends on bid(1)
      at kernel.jl:10; on the stream of its own grid points, used where it arrives
  load  arg2      tile 32x128 at (t1 + 1, 1); depends on no grid axis; shared along axis 1; 16 tiles along loop 1
      at kernel.jl:12; on the stream shared by the cores of a column, copied to a buffer of the core; sent once to each column of cores; in 16 objects of 512 bytes
  load  arg4      tile 32 at (t1 + 1); depends on no grid axis; shared along axis 1; 16 tiles along loop 1
      at kernel.jl:14; on the stream shared by the cores of a column, used where it arrives; sent once to each column of cores; 448 bytes of padding to an object of 512
  ...
  a core: 21568 of 65536 bytes of memory (...) and 43712 of stack
```

## What a kernel may contain

**Arguments.** `NPUArray`s, which the kernel sees as [`IRON.TileArray`](@ref)s;
integers, whose values a launch knows and a core is sent; functions; and
`IRON.Constant(x)`, whose value is part of the kernel's type. A function that
captures values is rejected: pass the values as arguments.

**Indices.** The index of a load or a store has to be a sum of constant
multiples of `bid`s, loop counters and values that are known when the launch
starts: integer arguments, `size(A, d)`, `num_blocks(axis)`, and arithmetic on
those. A core cannot ask for data, so the transfers are fixed before the
launch starts. Anything else is an error that names the line:

```text
IRON: the tile kernel `squared_index!` cannot be compiled:
  - the load at kernel.jl:7 has an index along dimension 2 that is not a sum of constant
    multiples of `bid`s, loop counters and values known when the launch starts: it is a
    product of two values that both vary, (bid(1)) * (bid(1)).
```

Tile shapes have to be constants. `eachtile(A, shape; step)` gives tiles whose
origins are `step` apart rather than `shape`, for tiles that overlap or that
start at any column:

```julia
columns = IRON.eachtile(x, (M, 16); step = (M, 1))
t = load(columns, (1, first_column))        # 16 columns from `first_column` on
```

**Tiles.** A tile is a [`Tile`](@ref), the type the code of a core has always
been written with, so everything in [Writing kernels](@ref) works on it:
`vload`, `vstore!`, scalar indexing, loops. On top of that there are

| | |
|:--|:--|
| `zeros(Tile{T}, dims...)`, `Tile{T}(undef, dims...)`, `fill!` | a new tile of the core's |
| `muladd(a, b, c)` | `a * b + c` into `c`, for `BFloat16` matrices and a `Float32` accumulator |
| `dest .= f.(a, b, ...)`, `f.(a, b, ...)` | a broadcast, 16 rows at a time; operands are tiles of the result's shape, of one column, of one row, or numbers |
| `T.(a)` | the elements converted |
| `sum(a; dims = 1)`, `maximum`, `minimum`; [`IRON.reduce_rows`](@ref) | per column; per row |
| [`IRON.subtile`](@ref)`(a, origin, shape)`, `reshape(a, dims...)` | a part of a tile, or the tile in another shape, without a copy |
| `copyto!(dest, src)`, `LinearAlgebra.transpose!(dest, src)` | |
| [`layernorm`](@ref)`(a)` | of whole columns |

A tile that is loaded is the memory the data arrived in, and a tile that is
stored right after it is made is the memory that is sent: for a kernel like
the one above, a core copies nothing.

## Arrays that do not divide into tiles

An array whose size is not a multiple of the tile shape is copied on the host
into one that is, padded with zeros, and the part that exists is copied back
after the launch. The report of `@device_code_tiles` says where that happens.
A grid with fewer than four points along its first axis is computed as one of
four, in such padding.

## Library kernels

The layers of a network are tile kernels in IRON, written like the one above.
They have a grid and tile sizes by default:

```julia
wb = NPUArray(IRON.pack_dense(W, b))             # weights and bias, a tile to a column
@npu IRON.dense_columns!(y, wb, x, identity, IRON.Biased(relu))   # many columns
@npu IRON.dense!(y, wb, x, identity, IRON.Biased(relu))           # few columns
@npu IRON.layernorm!(y, x)
@npu tiles = (d, 16, 16, heads) IRON.attention!(y, q, cache, x, bo, last)
```

- [`IRON.dense_columns!`](@ref) deals the columns of `x` to the cores, and
  [`IRON.dense!`](@ref) the rows of the weights; the first is for a batch, the
  second for a token at a time. Without a grid and tiles, `@npu` and `@tile`
  launch whichever of the two has more grid points for the sizes of the
  arrays ([`IRON.preferred_kernel`](@ref)), so that more cores share the
  layer. They take the weights with the bias packed into one array
  ([`IRON.pack_dense`](@ref)), so that a core gets all it needs for a tile of
  the result in one transfer.
- [`IRON.attention!`](@ref) computes attention over a cache of keys and values
  with an online softmax: the weights never leave the core, and a text can have
  any number of keys. [`IRON.attention_cache`](@ref) and
  [`IRON.remember!`](@ref) keep the cache. [`IRON.attention_heads!`](@ref) is
  the same on a grid of two axes, a head to a core. A kernel of your own
  takes the parts of a block of the cache with [`IRON.cached`](@ref) and
  computes a block of the softmax with [`IRON.attend_block!`](@ref), as the
  attention of `examples/transformer_tiles.jl` does.
- [`IRON.dense_parts!`](@ref) is a layer with a residual whose weights have
  more columns than a core holds a tile of: a core is sent its rows of the
  weights in parts, and adds the products up.
- [`IRON.conv!`](@ref) is a convolution of images, a
  [`ConvKernel`](@ref IRON.ConvKernel), on a grid of the images.

## Loads that take turns

Every tile that a launch moves is a part of a transfer, and a shim tile has 16
buffer descriptors for the parts of all its transfers. Tiles of one array that
follow each other in memory are one part. Two loads in a loop that share a
stream take turns, though, so every iteration is at least two parts. The
kernel at the top of this page does that with `W` and `b`, and its launch
takes 1.3 to 1.7 times as long as the same layer with packed weights. Loading
the small array once, before the loop, makes it one part again:

```julia
bias = load(b, (1,), (M,))                         # all of it, with `M` in `tiles`
for i in 1:num_tiles(W, 1, (tm, K))
    w = load(W, (i, 1), (tm, K))
    acc = muladd(w, xs, zeros(Tile{Float32}, tm, tn))
    store(y, (i, j), BFloat16.(relu.(acc .+ Float32.(subtile(bias, ((i - 1) * tm + 1,), (tm,))))))
end
```

This kernel is as fast as the library's. [`IRON.tile_report`](@ref) lists the
parts and the padding of every load of a launch.

The objects of a stream are as large as the largest tile that is loaded on it,
and a smaller tile is padded to an object. Where a small tile and a much
larger one take turns on the stream that the cores of a column share, IRON
makes the objects a part of the larger tile instead, which a core then copies
together.

## Grids

The four cores of a column of the array compute points that differ along the
first axis of the grid, and what a load does not take from `bid(1)` they share.
A grid of one axis is dealt to the columns four neighboring points at a time.
A grid of two axes has four points along the first, one for each core of a
column, and the points of the second are dealt to the columns:

```julia
@npu grid = (4, cld(n, 16)) tiles = (d, 16, 16, 4) IRON.attention_heads!(y, q, cache, x, bo, last)
```

[`IRON.tile_candidates`](@ref) lists the tile sizes a kernel could take, with
the memory a core needs for each:

```julia
IRON.tile_candidates(IRON.layernorm!, y, x)
IRON.tile_candidates(my_kernel, y, x; candidates = [(64, 16), (128, 16)], grid = t -> (cld(n, t[2]),))
```

## Programs: several stages in one launch

A function that calls kernels with `@tile` is a program. `@npu` runs it on the
host, collects the calls, and launches them as the stages of one launch, in
order; a stage sees what the stages before it stored.

```julia
function two_layers!(h, y, x, wb)
    @tile IRON.layernorm!(h, x)
    @tile IRON.dense!(y, wb, h, identity, IRON.Biased(relu))
    return nothing
end

@npu two_layers!(h, y, x, wb)        # one launch
```

One design holds the kernels of all stages; a core is told by a header which
one a stage runs. The streams of a core carry the tiles of all stages, so the
tiles that the stages load on a stream have one element type, and an object
of a stream is as large as the largest of them. A tile of another element
type can be stored: a core sends it as its bits.

Every program has a design of its own by default, and the NPU is configured
anew when a launch is of another program than the one before, which takes
far longer than a launch. [`IRON.tile_design`](@ref) makes one design for
several programs, each given as a function without arguments that calls the
stages, and `@npu design = ...` launches on it:

```julia
design = IRON.tile_design(() -> two_layers!(h, y, x, wb), () -> last_layer!(z, y, wc))
@npu design = design two_layers!(h, y, x, wb)
@npu design = design last_layer!(z, y, wc)
```

The functions are run to collect their stages and nothing is launched; a
program whose kernel the design does not have is an error. The example
`examples/transformer_tiles.jl` runs a token of a small GPT as three programs
on one design.

A launch that does not fit is an error that says what does not fit; nothing is
split behind your back:

- more than 15 arrays (a launch has 16 host buffers, one of which holds the
  headers);
- a core's memory, 64 KiB, for two objects on each of its streams and the tiles
  its kernels keep;
- a core's program memory, 16 KiB, for the code of all kernels of the design;
- tiles of two element types that are loaded on one stream.

Code that is not a tile kernel runs on the host, outside the program.

## Looking at what is generated

| | |
|:--|:--|
| [`IRON.@device_code_tiles`](@ref) | the derived tiles, the streams, the memory of a core; with [`IRON.tile_report`](@ref)`(call; program = true)`, the program memory |
| [`IRON.@device_code_design`](@ref) | the MLIR of the design: cores, FIFOs, routing |
| [`IRON.@device_code_sequence`](@ref) | the MLIR of the runtime sequence of a launch: the transfers with their access patterns |
| [`IRON.program_memory`](@ref) | the bytes of code of a core |
