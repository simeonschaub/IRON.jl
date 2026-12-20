# Tile kernels

A tile kernel is a Julia function that says what one core computes for one
point of a grid: which tiles of the arrays it loads, what it does with them,
and which tiles it stores. `@npu` launches it for every point of the grid on
the 32 cores. IRON reads the indices of the loads and stores, and derives from
them everything else: which data a column of cores shares, the transfers of
the host, and the code of a core. The model and its names follow
[cuTile.jl](https://github.com/JuliaGPU/cuTile.jl); [Differences from
cuTile.jl](@ref) lists where the NPU makes them differ.

It sits between [`@fuse`](@ref), which takes array expressions and chooses the
layout itself, and the [low-level design API](@ref "Designs on the whole array"),
where every FIFO and transfer is written by hand.

## A first kernel

A dense layer, `y = relu.(W * x .+ b)`, for a matrix `x` with many columns:

```julia
using IRON
import IRON.NPUTile as nt
using BFloat16s: BFloat16

relu(x) = max(x, zero(x))

# y = relu.(W * x .+ b) for W of M x K, x of K x N and b of M. A grid point
# computes a strip of y: all M rows of tn columns.
function dense_columns!(y, W, x, b, tiles)
    tm, tn, K = tiles
    j = nt.bid(1)                                  # this grid point: columns (j-1)*tn+1 to j*tn
    xs = nt.load(x, (1, j), (K, tn))               # all K rows of those columns
    for i in 1:nt.num_tiles(W, 1, (tm, K))         # down the rows of y, tm at a time
        w = nt.load(W, (i, 1), (tm, K))            # rows (i-1)*tm+1 to i*tm of W, all K columns
        acc = muladd(w, xs, zeros(Float32, tm, tn))
        nt.store(y, (i, j), BFloat16.(relu.(acc .+ Float32.(nt.load(b, i, (tm,))))))
    end
    return nothing
end

M, K, N = 512, 128, 1024
W = NPUArray(BFloat16.(randn(Float32, M, K) ./ sqrt(K)))
x = NPUArray(BFloat16.(randn(Float32, K, N)))
b = NPUArray(BFloat16.(randn(Float32, M)))
y = NPUArray{BFloat16}(undef, M, N)

tm, tn = 32, 16
@npu grid = (cld(N, tn),) dense_columns!(y, W, x, b, nt.Constant((tm, tn, K)))

expected = relu.(Float32.(Array(W)) * Float32.(Array(x)) .+ Float32.(Array(b)))
maximum(abs.(Float32.(Array(y)) .- expected)) / maximum(abs.(expected))   # about 2e-3, from BFloat16
```

What a kernel is written with is in the module `IRON.NPUTile`, used as `nt`,
as cuTile.jl is used as `ct`. `nt.bid(axis)` is the grid point, from 1.
`nt.load(A, index, shape)` is tile `index` of the array `A` cut into tiles of
`shape`, and `nt.store(A, index, tile)` writes one.

`grid = (64,)` says how many grid points there are: the kernel runs once for
each of `nt.bid(1) = 1, ..., 64`, and each run computes 16 columns of `y`, all
512 rows of them, in a loop of 16 tiles of 32 rows. Some tiles span a whole axis:
the tile of `x` has all `K` rows, and the tile of `W` all `K` columns, so
the products need no loop over `K`; a `K` too large for a core needs
[`nt.dense_parts!`](@ref), which loops over it. The 64 points are dealt to the
32 cores, so each core computes two of them, one after the other.

The call has the arguments of the kernel's definition. The last one, `tiles`,
is passed as an [`nt.Constant`](@ref): its value is part of the kernel's type,
so the kernel is compiled for these sizes, and `tiles` is a tuple of constants
in its code. Tile shapes have to be constants, so they reach a kernel this
way. The grid is not a constant: the same compiled kernel runs on any grid and
on arrays of any size.

From this kernel IRON derives that

- the tile of `x` depends on the grid point, so each core is sent its own;
- the tiles of `W` and `b` do not, so the four cores of a column are sent the
  same ones, once for each of the 16 iterations of the loop;
- the tile of `y` depends on both, so a core sends 16 tiles a grid point.

[`IRON.@device_code_tiles`](@ref) prints this without launching anything:

```julia
IRON.@device_code_tiles grid = (64,) dense_columns!(y, W, x, b, nt.Constant((32, 16, 128)))
```

```text
tile kernel `dense_columns!` on the grid (64,):
  load  arg3      tile 128x16 at (1, nt.bid(1)); depends on nt.bid(1)
      at kernel.jl:10; on the stream of its own grid points, used where it arrives
  load  arg2      tile 32x128 at (t1 + 1, 1); depends on no grid axis; shared along axis 1; 16 tiles along loop 1
      at kernel.jl:12; on the stream shared by the cores of a column, copied to a buffer of the core; sent once to each column of cores; in 16 objects of 512 bytes
  load  arg4      tile 32 at (t1 + 1); depends on no grid axis; shared along axis 1; 16 tiles along loop 1
      at kernel.jl:14; on the stream shared by the cores of a column, used where it arrives; sent once to each column of cores; 448 bytes of padding to an object of 512
  ...
  a core: 21568 of 65536 bytes of memory (...) and 43712 of stack
```

## What a kernel may contain

**Arguments.** `NPUArray`s, which the kernel sees as [`nt.TileArray`](@ref)s;
integers, whose values a launch knows and a core is sent; functions; and
`nt.Constant(x)`, whose value is part of the kernel's type. A function that
captures values is rejected: pass the values as arguments.

**Indices.** The index of a load or a store has to be a sum of constant
multiples of `nt.bid`s, loop counters and values that are known when the
launch starts: integer arguments, `size(A, d)`, `nt.num_blocks(axis)`, and
arithmetic on those. A core cannot ask for data, so the transfers are fixed before the
launch starts. Anything else is an error that names the line:

```text
IRON: the tile kernel `squared_index!` cannot be compiled:
  - the load at kernel.jl:7 has an index along dimension 2 that is not a sum of constant
    multiples of `nt.bid`s, loop counters and values known when the launch starts: it is a
    product of two values that both vary, (nt.bid(1)) * (nt.bid(1)).
```

Tile shapes have to be constants. `nt.eachtile(A, shape; step)` gives tiles whose
origins are `step` apart rather than `shape`, for tiles that overlap or that
start at any column:

```julia
columns = nt.eachtile(x, (M, 16); step = (M, 1))
t = nt.load(columns, (1, first_column))        # 16 columns from `first_column` on
```

**Tiles.** A tile is a [`Tile`](@ref) (also `nt.Tile`), the type the code of
a core has always been written with, so everything in [Writing kernels](@ref) works on it:
`vload`, `vstore!`, scalar indexing, loops. On top of that there are

| | |
|:--|:--|
| `zeros(T, dims...)`, `ones(T, dims...)`, `fill(x, dims...)` | a new tile of the core's, as in cuTile.jl |
| `Tile{T}(undef, dims...)`, `fill!(tile, x)` | a tile with whatever its memory holds, and all of a tile set to `x` |
| `muladd(a, b, c)` | `a * b + c` into `c`, for `BFloat16` matrices and a `Float32` accumulator |
| `dest .= f.(a, b, ...)`, `f.(a, b, ...)` | a broadcast, 16 rows at a time; operands are tiles of the result's shape, of one column, of one row, or numbers |
| `T.(a)` | the elements converted |
| `sum(a; dims = 1)`, `maximum`, `minimum`; [`nt.reduce_rows`](@ref) | per column; per row |
| [`nt.subtile`](@ref)`(a, origin, shape)`, `reshape(a, dims...)` | a part of a tile, or the tile in another shape, without a copy |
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
They have a grid by default, and tile sizes if they are called without their
last argument:

```julia
wb = NPUArray(nt.pack_dense(W, b))             # weights and bias, a tile to a column
@npu nt.dense_columns!(y, wb, x, identity, nt.Biased(relu))   # many columns
@npu nt.dense!(y, wb, x, identity, nt.Biased(relu))           # few columns
@npu nt.layernorm!(y, x)
@npu nt.attention!(y, q, cache, x, bo, last, nt.Constant((d, 16, 16, heads)))
```

- [`nt.dense_columns!`](@ref) deals the columns of `x` to the cores, and
  [`nt.dense!`](@ref) the rows of the weights; the first is for a batch, the
  second for a token at a time. Without a grid and tile sizes, `@npu` and `@tile`
  launch whichever of the two has more grid points for the sizes of the
  arrays ([`nt.preferred_kernel`](@ref)), so that more cores share the
  layer. They take the weights with the bias packed into one array
  ([`nt.pack_dense`](@ref)), so that a core gets all it needs for a tile of
  the result in one transfer.
- [`nt.attention!`](@ref) computes attention over a cache of keys and values
  with an online softmax: the weights never leave the core, and a text can have
  any number of keys. [`nt.attention_cache`](@ref) and
  [`nt.remember!`](@ref) keep the cache. [`nt.attention_heads!`](@ref) is
  the same on a grid of two axes, a head to a core. A kernel of your own
  takes the parts of a block of the cache with [`nt.cached`](@ref) and
  computes a block of the softmax with [`nt.attend_block!`](@ref), as the
  attention of `examples/transformer_tiles.jl` does.
- [`nt.dense_parts!`](@ref) is a layer with a residual whose weights have
  more columns than a core holds a tile of: a core is sent its rows of the
  weights in parts, and adds the products up.
- [`nt.conv!`](@ref) is a convolution of images, a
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
bias = nt.load(b, (1,), (M,))                         # all of it, with `M` in `tiles`
for i in 1:nt.num_tiles(W, 1, (tm, K))
    w = nt.load(W, (i, 1), (tm, K))
    acc = muladd(w, xs, zeros(Float32, tm, tn))
    nt.store(y, (i, j), BFloat16.(relu.(acc .+ Float32.(nt.subtile(bias, ((i - 1) * tm + 1,), (tm,))))))
end
```

This kernel is as fast as the library's. [`nt.report`](@ref) lists the
parts and the padding of every load of a launch.

The objects of a stream are as large as the largest tile that is loaded on it,
and a smaller tile is padded to an object. Where a small tile and a much
larger one take turns on the stream that the cores of a column share, IRON
makes the objects a part of the larger tile instead, which a core then copies
together.

## Grids

The four cores of a column of the array compute points that differ along the
first axis of the grid, and what a load does not take from `nt.bid(1)` they share.
A grid of one axis is dealt to the columns four neighboring points at a time.
A grid of two axes has four points along the first, one for each core of a
column, and the points of the second are dealt to the columns:

```julia
@npu grid = (4, cld(n, 16)) nt.attention_heads!(y, q, cache, x, bo, last, nt.Constant((d, 16, 16, 4)))
```

[`nt.candidates`](@ref) lists the tile sizes a kernel could take, with
the memory a core needs for each. The kernel is given without its tile sizes:

```julia
nt.candidates(nt.layernorm!, y, x)
nt.candidates(my_kernel, y, x; candidates = [(64, 16), (128, 16)], grid = t -> (cld(n, t[2]),))
```

## Programs: several stages in one launch

A function that calls kernels with `@tile` is a program. `@npu` runs it on the
host, collects the calls, and launches them as the stages of one launch, in
order; a stage sees what the stages before it stored.

```julia
function two_layers!(h, y, x, wb)
    @tile nt.layernorm!(h, x)
    @tile nt.dense!(y, wb, h, identity, nt.Biased(relu))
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
far longer than a launch. [`nt.design`](@ref) makes one design for
several programs, each given as a function without arguments that calls the
stages, and `@npu design = ...` launches on it:

```julia
design = nt.design(() -> two_layers!(h, y, x, wb), () -> last_layer!(z, y, wc))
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
| [`IRON.@device_code_tiles`](@ref) | the derived tiles, the streams, the memory of a core; with [`nt.report`](@ref)`(call; program = true)`, the program memory |
| [`IRON.@device_code_design`](@ref) | the MLIR of the design: cores, FIFOs, routing |
| [`IRON.@device_code_sequence`](@ref) | the MLIR of the runtime sequence of a launch: the transfers with their access patterns |
| [`IRON.program_memory`](@ref) | the bytes of code of a core |

## Differences from cuTile.jl

The names and the model are cuTile.jl's: a kernel computes one point of a
grid, `nt.bid` is the point, `nt.load` and `nt.store` move tiles of constant
shape, and what has to be a constant is passed as an `nt.Constant`. A kernel
for a GPU does not run on the NPU unchanged, though. The cores have no access
to the arrays: every tile is sent to them and fetched from them by the host,
in an order that is fixed before the launch starts.

- **The grid.** A grid has one or two axes, not three, and its points are
  dealt to 8 columns of 4 cores: a grid of one axis four neighboring points to
  a column, and a grid of two axes has four points along its first. A grid of
  fewer than four points along its first axis is computed as one of four. A
  core computes the points it is dealt one after the other.
- **Sharing.** What a load does not take from `nt.bid(1)` is sent once to a
  column of cores, which share it. cuTile.jl has nothing like it, as every
  block of a GPU reads the array itself. Which axis a kernel puts first
  decides what its cores share.
- **Indices.** The index of a load or a store is a sum of constant multiples
  of `nt.bid`s, loop counters and values known when the launch starts, so that
  the host knows every transfer in advance. An index that depends on data is
  an error, and there are no `gather`, `scatter` or atomic operations.
- **Loads are streams.** A core is sent its tiles in the order in which the
  kernel loads them, on three streams: one for the loads of its own grid
  points, one for what its column shares, and one for the stores. The order
  matters for the speed and for what fits (see [Loads that take turns](@ref)),
  and all tiles that are loaded on a stream have one element type.
- **Arguments by position.** `nt.load(A, index, shape)` and
  `nt.store(A, index, tile)` take by position what cuTile.jl's take as the
  keywords `index`, `shape` and `tile`.
- **Padding.** A load has no `padding_mode`: an array that does not hold whole
  tiles is copied to one that does on the host, padded with zeros, and a store
  to it is copied back without the padding (see [Arrays that do not divide
  into tiles](@ref)).
- **Tiles are buffers.** A cuTile.jl tile is a value without storage. A tile
  here is a [`Tile`](@ref), a buffer of the core: one that is loaded is the
  memory the data arrived in, and it can be updated in place (`acc .= ...`,
  `muladd(a, b, acc)`, `t[i, j] = x`), which the kernels of the library do to
  avoid copies. `zeros`, `ones` and `fill` make one as in cuTile.jl, and
  `Tile{T}(undef, dims...)` makes one that is not filled, which cuTile.jl has
  no use for.
- **Launches.** A kernel is launched with `@npu`, not `@cuda backend=cuTile`,
  and the grid is the option `grid`, not `blocks`. A launch can have several
  stages (`@tile` in a program), which no cuTile.jl launch has, and several
  programs can share a design ([`nt.design`](@ref)), as changing the design of
  the NPU takes far longer than a launch.
- **Defaults of the library.** The kernels of the library have a grid by
  default, and tile sizes if they are called without them, chosen for the
  sizes of the arrays; a kernel of your own is called with both.
- **Hard limits.** A launch has at most 15 arrays; a core has 64 KiB of memory
  for the tiles it holds and 16 KiB for the code of all kernels of its design;
  and the tiles loaded on a stream have one element type. A launch beyond them
  is an error and is not split.
