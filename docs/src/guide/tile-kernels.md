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
@npu dense_columns!(y, W, x, b, nt.Constant((tm, tn, K)))

expected = relu.(Float32.(Array(W)) * Float32.(Array(x)) .+ Float32.(Array(b)))
maximum(abs.(Float32.(Array(y)) .- expected)) / maximum(abs.(expected))   # about 2e-3, from BFloat16
```

What a kernel is written with is in the module `IRON.NPUTile`, used as `nt`,
as cuTile.jl is used as `ct`. `nt.bid(axis)` is the grid point, from 1.
`nt.load(A, index, shape)` is tile `index` of the array `A` cut into tiles of
`shape`, and `nt.store(A, index, tile)` writes one.

The kernel runs once for each point of a grid, `nt.bid(1) = 1, ..., 64`. The
grid follows from the store: it writes tile `j` of the columns of `y`, 16
columns each, so 64 points cover the 1024 columns ([Grids](@ref) has the
rule, and `@npu grid = (64,)` says it outright). Each run computes 16 columns
of `y`, all 512 rows of them, in a loop of 16 tiles of 32 rows. Some tiles span
a whole axis:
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
IRON.@device_code_tiles dense_columns!(y, W, x, b, nt.Constant((32, 16, 128)))
```

```text
tile kernel `dense_columns!` on the grid (64,):
  load  x         tile 128x16 at (1, nt.bid(1)); depends on nt.bid(1)
      at kernel.jl:10; on the stream of its own grid points, used where it arrives
  load  W         tile 32x128 at (t1 + 1, 1); depends on no grid axis; shared along axis 1; 16 tiles along loop 1
      at kernel.jl:12; on the stream shared by the cores of a column, copied to a buffer of the core; sent once to each column of cores; in 16 objects of 512 bytes
  load  b         tile 32 at (t1 + 1); depends on no grid axis; shared along axis 1; 16 tiles along loop 1
      at kernel.jl:14; on the stream shared by the cores of a column, used where it arrives; sent once to each column of cores; 448 bytes of padding to an object of 512
  ...
  a core: 21568 of 65536 bytes of memory (...) and 43712 of stack
```

## What a kernel may contain

**Arguments.** `NPUArray`s, which the kernel sees as [`nt.TileArray`](@ref)s;
integers, whose values a launch knows and a core is sent; `Float32` numbers,
which a core is sent too, so that one launch runs with any of them;
functions; and `nt.Constant(x)`, whose value is part of the kernel's type. A function that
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

**Tiles.** A tile is a value, as in cuTile.jl: a function without `!` returns a
new tile and leaves the tiles it is given as they are.

| | |
|:--|:--|
| `zeros(T, dims...)`, `ones(T, dims...)`, `fill(x, dims...)` | a new tile of the core's, as in cuTile.jl |
| `muladd(a, b, c)` | `a * b + c` as a new tile, for `BFloat16` matrices and a `Float32` sum `c`; `b` may be a vector, and `c` is then one |
| `a * b` | the product of a `BFloat16` matrix and a matrix or a vector, as one of `BFloat16` |
| `f.(a, b, ...)` | a broadcast as a new tile, 16 rows at a time; operands are tiles of the result's shape, of one column, of one row, or numbers. A number takes the element type of the tile it is with, as in cuTile.jl: `t .* 2.0f0` of a tile of `BFloat16` is one of `BFloat16` |
| `a + b`, `a - b`, `-a`, `a * s`, `s * a`, `a / s`, `map(f, a, b...)` | the broadcast each is, for tiles of one shape and a number `s` |
| `T.(a)`, `convert(Tile{T}, a)` | the elements converted |
| [`nt.rsqrt`](@ref)`.(a)` | `1 / sqrt(x)` of the elements, for `Float32` |
| `sum(a; dims)`, `maximum`, `minimum` | of each column (`dims = 1`, a tile of one row) or of each row (`dims = 2`, a tile of one column), for `Float32` |
| [`layernorm`](@ref)`(a)` | of whole columns |

A new tile does not have to cost a core memory or a copy. `muladd(a, b, c)`
computes its sum in the memory of `c` where the kernel does not use `c`
afterwards, which is so for the `zeros` above and for a sum that a loop
carries:

```julia
acc = zeros(Float32, tm, tn)
for p in 1:parts
    acc = muladd(nt.load(W, (i, p), (tm, Kp)), nt.load(x, (p, j), (Kp, tn)), acc)
end
```

Where `c` is used afterwards, read or written, the sum is a tile of its own
and a core copies `c` first; [`IRON.@device_code_tiles`](@ref) names every
such copy and the line that still uses `c`.

A broadcast that a loop carries, `acc = acc .+ t`, is computed in the tile
that is carried too. A loop has one tile for what it carries, so where that
cannot be done a core copies, and the report names the copy as well: a
broadcast that also reads another part of that tile, such as one column of it
for every column; a new value whose old one is used after it is made, as in
`next = acc .+ t` followed by a use of `acc`, which is copied at the end of
every iteration; and a tile that a loop starts with and that is used after the
loop, which is copied before it. Outside of a loop a broadcast makes a new
tile. A tile that is loaded is the memory the data
arrived in, and a tile that is stored right after it is made is the memory
that is sent: for a kernel like the one at the top of this page, a core copies nothing.

[`nt.subtile`](@ref)`(a, origin, shape)` is a part of a tile and
`reshape(a, dims...)` the tile in another shape, both without a copy.

### Changing a tile in place

!!! warning "Allowed for now, and discouraged"
    What this section lists changes a tile in place. It is allowed, and it
    may be restricted in a future version. Prefer the forms above: they cost
    nothing extra where an operand is not used afterwards.

A tile is also a [`Tile`](@ref) (`nt.Tile`), the type that
[Writing kernels](@ref) writes into, and Julia's functions that change an
array change one, with the meaning they have for an `Array`: each changes its
first argument and nothing else. cuTile.jl has none of them.

| | | the form to prefer |
|:--|:--|:--|
| `dest .= f.(a, b, ...)` | a broadcast into `dest` | `dest = f.(a, b, ...)` |
| `mul!(c, a, b, true, true)`, `mul!(c, a, b)` | `a * b` added to `c`, or `c` set to it | `c = muladd(a, b, c)` |
| `fill!(t, x)`, `copyto!(dest, src)` | all of a tile | `fill(x, dims...)`, `dest = src` |
| `Tile{T}(undef, dims...)` | a new tile with whatever its memory holds | `zeros(T, dims...)` |
| `t[i, j] = x`, `vstore!(v, t, i, j)` | an element, or the elements of a vector | a broadcast |
| [`nt.attend_block!`](@ref) | the sums of a softmax | [`nt.attend_block`](@ref) |

A part of a tile and a tile in another shape are views, as `view` and
`reshape` of an `Array` are: what is written into one is written into the tile
it is of.

## Arrays that do not divide into tiles

An array whose size is not a multiple of the tile shape is copied on the host
into one that is, padded with zeros, and the part that exists is copied back
after the launch. The report of `@device_code_tiles` says where that happens.
A load says what else the padding is with cuTile.jl's keyword, a member of
[`nt.PaddingMode`](@ref):

```julia
t = nt.load(x, (1, j), (64, 16); padding_mode = nt.PaddingMode.NegInf)
```

The host pads an array once for a launch, so the loads that a launch makes of
one array name one mode.
A grid with fewer than four points along its first axis is computed as one of
four, in such padding.

## Library kernels

The layers of a network are tile kernels in IRON, written like the one above.
Called without their last argument, their tile sizes are chosen for the sizes
of the arrays (see [Choosing the tile sizes](@ref)):

```julia
wb = NPUArray(nt.pack_dense(W, b))             # weights and bias, a tile to a column
@npu nt.dense_columns!(y, wb, x, identity, nt.Biased(relu))   # many columns
@npu nt.dense!(y, wb, x, identity, nt.Biased(relu))           # few columns
@npu nt.layernorm!(y, x)
@npu nt.attention!(y, q, cache, x, bo, last, nt.Constant((d, 16, 16, heads)))
```

- [`nt.dense_columns!`](@ref) deals the columns of `x` to the cores, and
  [`nt.dense!`](@ref) the rows of the weights; the first is for a batch, the
  second for a token at a time. Without a grid, `@npu` and `@tile` launch
  whichever of the two is estimated to be faster for the sizes of the arrays.
  They take the weights with the bias packed into one array
  ([`nt.pack_dense`](@ref)), so that a core gets all it needs for a tile of
  the result in one transfer.
- [`nt.attention!`](@ref) computes attention over a cache of keys and values
  with an online softmax: the weights never leave the core, and a text can have
  any number of keys. [`nt.attention_cache`](@ref) and
  [`nt.remember!`](@ref) keep the cache. [`nt.attention_heads!`](@ref) is
  the same on a grid of two axes, a head to a core. A kernel of your own
  takes the parts of a block of the cache with [`nt.cached`](@ref) and
  computes a block of the softmax with [`nt.attend_block`](@ref), which
  returns the sums of the softmax as they are after the block, as the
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

A launch without `grid` has the grid that follows from what the kernel
stores. Where the tile index of a store along a dimension is `nt.bid(k)`,
axis `k` has as many points as the array has tiles along that dimension,
`cld(size, shape)`: the launch above has the grid `(4, cld(n, 16))` without
being told, from `nt.store(y, (h, j), ...)` with tiles of `d ÷ 4` rows and 16
columns. An index that is a multiple of `nt.bid(k)` plus loop counters and
numbers that are known when the launch starts counts the same way: the last
point of the axis is the one whose tiles reach the end of the array. The first
axis of two always has four points: with fewer tiles along it, the other
cores of a column compute in the padding of the arrays, and with more the
launch is an error.

Only the stores count where any of them says how many points an axis has: a
load may read a part of a larger array. Where none does, as for a store whose
index is computed from `nt.num_blocks`, the loads that are indexed by
`nt.bid(k)` are asked instead. [`nt.report`](@ref) prints a line for every
load that would give an axis another number of points than the stores do. A
grid that does not follow is an error that names the lines, and the launch
then needs its `grid`:

```text
IRON: the grid of the tile kernel `two_results!` does not follow from its loads and stores:
they give axis 1 different numbers of points. The store at kernel.jl:5 gives 4, for the 64
elements along dimension 2 of its array in tiles of 16; the store at kernel.jl:6 gives 8, for
the 128 elements along dimension 2 of its array in tiles of 16. Launch it with `grid = (...)`,
the number of grid points along each axis
```

A `grid` that is given is taken as it is, for a launch that computes a part of
an array, or more points than its tiles: the tiles past the end of an array
are in its padding.

## Choosing the tile sizes

An [`nt.Search`](@ref) in the place of the `nt.Constant` leaves the tile sizes
to the launch. It names the sizes, in the order in which the kernel reads
them, each with what it can be: a number, a collection of numbers, or `:` for
the powers of two from 1 to 256.

```julia
@npu dense_columns!(y, W, x, b, nt.Search(tm = (32, 64), tn = :, K = size(x, 1)))
```

The kernel is analyzed for every candidate, and the launch takes the one that
a model of the time of a launch estimates to be fastest: the model counts the
transfers, the bytes that the cores are sent and send, and the operations of a
core, without building or running anything. Of candidates that are estimated
to be equally fast, the one that takes the least memory of a core is taken.
[`nt.candidates`](@ref) lists the candidates with their estimated times:

```julia
nt.candidates(my_kernel, y, x, nt.Search(tm = 64, tn = :))
nt.candidates(nt.layernorm!, y, x)
```

Whether the code of a kernel fits the program memory of a core is known only
once it is built. If the code for the chosen tile sizes does not fit, or needs
more stack than the tiles leave, the launch builds the next candidate, and so on
until one fits; that one is the choice from then on. The stages of a program
share the memory of a core: if they do not fit together, one of them takes its
next candidate, for this program only. If none is left, the error lists what was
tried. Tile sizes that you give as an `nt.Constant` are never exchanged: a
kernel that does not fit with them is an error, and so is a design made with
[`nt.design`](@ref).

The choice is made once for the sizes and element types of the arrays, and
kept on disk. An integer argument that the number of iterations of a loop
depends on, such as the number of keys that attention reads, counts as the
next power of two: a loop that generates a text chooses anew when that number
passes 16, 32, 64 and so on, and the kernel for the new tile sizes is built
then. No other integer argument has a part in the choice.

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
stream has the narrowest element type of the tiles that the stages load on
it, and an object of a stream is as large as the largest of them. A tile of
another element type moves as its bits, in whole vectors of 64 bytes: a core
copies one that it loads, and stores one that fits an object.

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
| [`IRON.@device_code_tiles`](@ref) | the derived tiles, the streams, the memory of a core; with `program = true`, the program memory |
| [`IRON.@device_code_structured`](@ref) | the structured code of each kernel, with its loads and stores as operations |
| [`IRON.@device_code_design`](@ref) | the MLIR of the design: cores, FIFOs, routing |
| [`IRON.@device_code_sequence`](@ref) | the MLIR of the runtime sequence of a launch: the transfers with their access patterns |
| [`IRON.program_memory`](@ref) | the bytes of code of a core |

Each prints, to `io = ...` if that is given, and takes the call as `@npu`
does, with or without the `@npu`, a program included:

```julia
IRON.@device_code_tiles program = true @npu two_layers!(h, y, x, wb)
```

[`nt.report`](@ref) is the function behind the first.

## Differences from cuTile.jl

The names and the model are cuTile.jl's: a kernel computes one point of a
grid, `nt.bid` is the point, `nt.load` and `nt.store` move tiles of constant
shape, by position or with the keywords `index`, `shape` and `tile`, and what
has to be a constant is passed as an `nt.Constant`. A kernel for a GPU does
not run on the NPU unchanged, though: the cores have no access to the arrays.
Every tile is sent to them and fetched from them by the host, in an order
that is fixed before the launch starts.

| | cuTile.jl | here |
|:--|:--|:--|
| the launch | `@cuda backend=cuTile blocks=grid f(...)` | `@npu [grid = grid] f(...)`; several stages in one launch and several programs on a design ([Programs: several stages in one launch](@ref)) |
| the grid | up to three axes; a block for every point | one or two axes, dealt to 8 columns of 4 cores, which compute their points one after the other ([Grids](@ref)) |
| what blocks share | nothing: every block reads the arrays | what a load does not take from `nt.bid(1)` is sent once to a column of cores |
| indices | any value | sums of constant multiples of `nt.bid`s, loop counters and values known when the launch starts ([What a kernel may contain](@ref)); no `gather`, `scatter` or atomic operations |
| loads | in any order | streams: a core is sent its tiles in the order of the loads, which decides the speed and what fits ([Loads that take turns](@ref)) |
| keywords of `load` and `store` | `order`, `padding_mode`, `latency`, `allow_tma`, `check_bounds` | `padding_mode`, with cuTile.jl's members of [`nt.PaddingMode`](@ref): the host pads, so the loads that a launch makes of one array have one mode, and the default is zeros ([Arrays that do not divide into tiles](@ref)). Any other is an error that names the keywords |
| a stored tile | converted to the element type of the array | converted too, which costs a core time where the types differ |
| what `store` returns | the tile | the tile, as it is stored |
| tiles | values without storage | values too: a function without `!` returns a new tile and changes none. A new tile is a buffer of the core, or the memory of an operand that the kernel does not use afterwards; a loaded tile is the memory the data arrived in |
| changing a tile | not there; `Base.setindex(tile, x, i...)` returns a new one | allowed for now, discouraged, and may be restricted in a future version ([Changing a tile in place](@ref)): `dest .= ...`, `mul!`, `fill!`, `copyto!`, `t[i, j] = x`, `vstore!`, `Tile{T}(undef, dims...)`, [`nt.attend_block!`](@ref), each with the meaning Julia gives it for an `Array`, and writes through [`nt.subtile`](@ref) and `reshape`, which are views. Prefer the value forms, which cost nothing extra where an operand is not used afterwards |
| `muladd(a, b, c)` | a new tile, of any element type | a new tile; `BFloat16` matrices and a `Float32` sum, of a multiple of 16 rows |
| `a * b` | the product of matrices and vectors of any element type | of a `BFloat16` matrix of a multiple of 16 rows and a matrix or a vector: summed in `Float32` and converted, as in cuTile.jl |
| numbers in a broadcast | take the element type of the first tile of their kind (floats, integers) among the operands of the function | the same: `t .* 2.0f0` of a tile of `BFloat16` is one of `BFloat16` |
| without a dot | `a + b`, `a - b`, `-a`, `a * s`, `s * a`, `a / s`, `map` | `a + b`, `a - b`, `-a`, `a * s`, `s * a`, `a / s`, `map`. `-a` of a zero is a positive zero |
| functions of elements | many of those of `Base`, and `ct.rsqrt` | those that have a method for a [`Vec`](@ref) of 16 lanes, and [`nt.rsqrt`](@ref); any other is an error that names the function and the element type |
| reductions | of any type, to a number without `dims` | `sum`, `maximum`, `minimum` of a `Float32` matrix with `dims = 1` or `dims = 2` |
| arguments | arrays, numbers, `ct.Constant` | arrays, integers, `Float32` numbers, functions, `nt.Constant`; a number of another floating-point type is passed as an `nt.Constant`, and the kernel is compiled for its value |
| grid and tile sizes | given | the grid follows from the stores of the kernel where it is not given ([Grids](@ref)); tile sizes are given, and the kernels of the library have them by default |
| limits | those of a GPU | 15 arrays, 64 KiB and 16 KiB a core, one element type on a stream (see the list in [Programs: several stages in one launch](@ref)) |
