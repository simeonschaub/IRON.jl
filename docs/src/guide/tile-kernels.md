```@meta
CurrentModule = IRON
```

# Tile kernels

A core of the NPU cannot read your arrays. It has 64 KiB of memory, and
everything it computes on is sent to it (see [How the NPU works](@ref)). A
*tile* is a block of an array that is small enough for that. A *tile kernel*
is a Julia function that says what one core does: which tiles it loads, what
it computes, and which tiles it stores. From the indices of those loads and
stores, IRON derives the streams of the cores and the transfers of the host.

The model and its names follow
[cuTile.jl](https://github.com/JuliaGPU/cuTile.jl), which has tile kernels for
GPUs (see [Differences from cuTile.jl](@ref)).

## A first kernel

This kernel scales a matrix and adds a column of weights to each of its columns:

```julia
using IRON
import IRON.NPUTile as nt

function scale_and_add!(y, x, w, s, tiles)
    M, N = tiles
    j = nt.bid(1)                                  # this grid point, from 1
    for i in 1:nt.num_tiles(x, 1, tiles)           # down the rows, M at a time
        t = nt.load(x, (i, j), tiles)              # tile (i, j) of x: M rows, N columns
        v = nt.load(w, (i, 1), (M, 1))             # tile i of w: M rows, one column
        nt.store(y, (i, j), s .* t .+ v)
    end
    return nothing
end

x = NPUArray(rand(Float32, 256, 1024))
w = NPUArray(rand(Float32, 256, 1))
y = NPUArray{Float32}(undef, 256, 1024)

@npu grid = (64,) scale_and_add!(y, x, w, 2.0f0, nt.Constant((64, 16)))

Array(y) ≈ 2 .* Array(x) .+ Array(w)               # true
```

What the pieces mean:

- `IRON.NPUTile`, used as `nt`, has what a kernel is written with.
- [`nt.bid`](@ref)`(axis)` is the grid point that this run of the kernel computes.
- [`nt.load`](@ref)`(A, index, shape)` is tile number `index` of the array `A` cut
  into tiles of `shape`, and [`nt.store`](@ref)`(A, index, tile)` writes one.
  [`nt.num_tiles`](@ref)`(A, d, shape)` is the number of tiles along dimension `d`.
- A broadcast such as `s .* t .+ v` gives a new tile.
- [`@npu`](@ref)` grid = (64,) ...` launches the kernel for the grid points 1 to 64.
  They are dealt to the 32 cores, so each core computes two of them.
- The tile sizes are an [`nt.Constant`](@ref), as they must be known when the
  kernel is compiled. The same compiled kernel runs on any grid, on arrays of any size
  and for any `s`. What moves the tiles is made once for every grid, size of an array and value of an
  integer, in a fraction of a second.

The NPU is configured as a whole: the code of its cores and the connections between them are
one *design*. The first launch builds the design of the kernel, which takes a minute or more. It is kept on disk, so
later sessions do not build it again. A launch returns before it has run: reading `y`
waits for it.

## What IRON derives

IRON reads the index of every load and store and asks what it depends on:

| access | its index depends on | so |
|:--|:--|:--|
| the tile of `x` | `i` and the grid point `j` | each core is sent its own tiles |
| the tile of `w` | the loop counter `i` only | the four cores of a column are sent the same tiles, once for the column |
| the tile of `y` | `i` and `j` | a core sends four tiles for each grid point |

A core has three streams: one for the tiles of its own grid points, one that
it shares with the other cores of its column, and one for its results.

## Choosing the grid and the tile sizes

- **The grid** has one point for each independent piece of work. Use at least
  32 points so that every core has work. More is fine: a core computes its
  points in rounds.
- **The first axis decides what is shared.** The four cores of a column
  compute neighboring points along the first axis of the grid. What a load
  does not take from `nt.bid(1)` is sent to the column once. A grid of two
  axes has four points along the first, one for each core of a column.
- **Tiles must fit.** A core holds two objects of each stream that it loads from, each
  as large as the largest tile on the stream, one or two of its results, and the tiles that the
  kernel keeps. What needs more than 64 KiB is an error that says how much each part takes.
- **Larger tiles mean fewer, longer transfers**, which the host handles faster.

## What a kernel may contain

**Arguments.** A kernel takes

- [`NPUArray`](@ref)s, which it sees as [`nt.TileArray`](@ref)s;
- integers and `Float32` numbers, which are sent to the cores with each launch. Convert an integer `n` with
  `n % Int32`, as `Int32(n)` can throw, which a core cannot;
- functions, and `nt.Constant(x)`, whose value is part of the kernel's type;
- structs, tuples and `NamedTuple`s of these. A struct needs
  `Adapt.@adapt_structure Layer` (from Adapt.jl), which turns its `NPUArray`s
  into `nt.TileArray`s for the kernel.

**Indices.** A core cannot ask for data, so the transfers are fixed before
the launch starts. The index of a load or a store must therefore be a sum of
constant multiples of `nt.bid`s, loop counters and values that are known when
the launch starts: integer arguments, `size(A, d)`, [`nt.num_blocks`](@ref)`(axis)`,
and arithmetic on those. Anything else is an error that names the line. The same holds
for the bounds of a loop with loads or stores, and for the condition of an `if` with
some: they are known when the launch starts.

[`nt.eachtile`](@ref)`(A, shape; step)` gives tiles whose origins are `step` apart
instead of `shape`, for tiles that overlap or that start at any column.

**Operations on tiles.** A function without `!` returns a new tile and leaves
its arguments as they are: broadcasts, `map`, `+`, `-`, `*` and `/` with a number,
`zeros`, `ones`, `fill` and `reshape`. The functions that a broadcast can apply are those
that work on vectors ([Functions of numbers on lanes](@ref)).

## Programs

A launch can have several stages, each a tile kernel that [`@tile`](@ref) calls in a function
on the host, a *program*:

```julia
function twice!(y, h, x, w, tiles)
    grid = (size(x, 2) ÷ tiles[][2],)
    @tile grid = grid scale_and_add!(h, x, w, 2.0f0, tiles)
    @tile grid = grid scale_and_add!(y, h, w, 0.5f0, tiles)
    return nothing
end

@npu twice!(y, similar(x), x, w, nt.Constant((64, 16)))
```

The stages are one launch on one design, which runs when the function returns. A stage
loads what the stages before it have stored. In a program nothing else is launched, and the
arrays of its stages are not read or written on the host: both are errors.

Programs with other kernels, or with the same ones in another order, have designs of their own, and the NPU is
configured anew when a launch is on another design than the one before. [`nt.design`](@ref) makes one
design for several programs.

## Limits of a launch

Each of these is an error that says what to change:

- Tiles must divide the sizes of their arrays.
- The first axis of a grid has at least four points, and exactly four if there is a second.
  A kernel that loads from the memory it stores into needs a multiple of four.
- A launch has at most 15 arrays.
- Tiles that are not whole columns of their array limit the grid, to about 200 points if a kernel loads and
  stores one such tile in a loop: the host moves at most 16 pieces of memory for each column of cores. Use tiles
  that are whole columns, or several launches.
- A grid point loads no element that it has stored before, or that another point stores. A
  kernel can store into the array that it loads from if each point stores the tiles it has loaded.

## Differences from cuTile.jl

- Kernels are launched with `@npu`, and stages of a program with `@tile`.
- All tile shapes are constants, and the indices of loads and stores are limited as above.
- There are no atomics, tokens or reads at an index that was loaded.
- Two grid points that store the same element are an error, unless the store says
  `overlap = true`.
