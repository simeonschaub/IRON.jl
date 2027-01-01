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

The problem: a dense layer, `y = relu.(W * x .+ b)`, where `W` is `M x K`, and
`x` has `K` rows and one column for each of `N` samples.

The plan: cut the `N` columns into strips of `tn` columns. The strips are
independent, so each is a *grid point*. Within a strip, a core works down the
rows, `tm` at a time:

```text
          x (K x N)                       y (M x N)
   j=1   j=2         j=64          j=1   j=2         j=64
  +-----+-----+-   -+-----+       +-----+-----+-   -+-----+
  |     |     | ... |     |       |     |     | ... |     |  i=1   (tm rows)
  +-----+-----+-   -+-----+       +-----+-----+-   -+-----+
   tn columns each                |     |     | ... |     |  i=2
                                  +-----+-----+-   -+-----+
          W (M x K)               |       ...             |
  +-----------------------+ i=1   +-----+-----+-   -+-----+
  +-----------------------+ i=2   |     |     | ... |     |  i=16
  |          ...          |       +-----+-----+-   -+-----+
  +-----------------------+ i=16
```

The kernel for grid point `j` loads tile `j` of `x` once. Then, for each `i`,
it loads tile `i` of `W` and of `b`, and stores tile `(i, j)` of `y`:

```julia
using IRON
import IRON.NPUTile as nt
using BFloat16s: BFloat16

relu(x) = max(x, zero(x))

function dense!(y, W, x, b, tiles)
    tm, tn, K = tiles
    j = nt.bid(1)                                  # this grid point, from 1
    xs = nt.load(x, (1, j), (K, tn))               # tile j of x: K rows, tn columns
    for i in 1:nt.num_tiles(W, 1, (tm, K))         # down the rows, tm at a time
        w = nt.load(W, (i, 1), (tm, K))            # tile i of W: tm rows, all K columns
        acc = muladd(w, xs, zeros(Float32, tm, tn))
        bias = Float32.(nt.load(b, i, (tm,)))
        nt.store(y, (i, j), BFloat16.(relu.(acc .+ bias)))
    end
    return nothing
end

M, K, N = 512, 128, 1024
W = NPUArray(BFloat16.(randn(Float32, M, K) ./ sqrt(K)))
x = NPUArray(BFloat16.(randn(Float32, K, N)))
b = NPUArray(BFloat16.(randn(Float32, M)))
y = NPUArray{BFloat16}(undef, M, N)

tm, tn = 32, 16
@npu grid = (cld(N, tn),) dense!(y, W, x, b, nt.Constant((tm, tn, K)))

expected = relu.(Float32.(Array(W)) * Float32.(Array(x)) .+ Float32.(Array(b)))
maximum(abs.(Float32.(Array(y)) .- expected)) / maximum(abs.(expected))   # about 2e-3, from BFloat16
```

What the pieces mean:

- `IRON.NPUTile`, used as `nt`, has what a kernel is written with.
- `nt.bid(axis)` is the grid point that this run of the kernel computes, an `Int32`.
- `nt.load(A, index, shape)` is tile number `index` of the array `A` cut
  into tiles of `shape`. `nt.store(A, index, tile)` writes one.
  `nt.num_tiles(A, d, shape)` is the number of tiles along dimension `d`.
- `muladd(w, xs, acc)` is the matrix product `w * xs` plus `acc`, and a
  broadcast such as `relu.(acc .+ bias)` gives a new tile.
- `@npu grid = (64,) ...` launches the kernel for the grid points 1 to 64.
  They are dealt to the 32 cores, so each core computes two of them.
- The tile sizes are an [`nt.Constant`](@ref): tile shapes must be known
  when the kernel is compiled. The grid is not a constant, so the same
  compiled kernel runs on any grid and on arrays of any size.

## What IRON derives

IRON reads the index of every load and store and asks what it depends on:

| access | its index depends on | so |
|:--|:--|:--|
| `xs`, the tile of `x` | the grid point `j` | each core is sent its own tile |
| `w` and `bias` | the loop counter `i` only | the four cores of a column are sent the same tiles, once for the column |
| the tile of `y` | `i` and `j` | a core sends 16 tiles for each grid point |

A core has three streams: one for the tiles of its own grid points, one that
it shares with the other cores of its column, and one for its results.
[`IRON.@device_code_tiles`](@ref) prints what was derived, without launching
anything (abridged):

```julia
IRON.@device_code_tiles grid = (64,) dense!(y, W, x, b, nt.Constant((32, 16, 128)))
```

```text
tile kernel `dense!` on the grid (64,):
  load  x         tile 128x16 at (1, nt.bid(1)); depends on nt.bid(1)
      at kernel.jl:11; on the stream of its own grid points, used where it arrives
  load  W         tile 32x128 at (t1 + 1, 1); depends on no grid axis; shared along axis 1; 16 tiles along loop 1
      at kernel.jl:13; on the stream shared by the cores of a column, ...; in 16 objects of 512 bytes
  load  b         tile 32 at (t1 + 1); depends on no grid axis; shared along axis 1; 16 tiles along loop 1
      at kernel.jl:15; on the stream shared by the cores of a column, ...; 448 bytes of padding to an object of 512
  store y         tile 32x16 at (t1 + 1, nt.bid(1)); depends on nt.bid(1); 16 tiles along loop 1
      ...
  the grid is dealt to 8 columns of 4 cores, 2 rounds each
  a core: 21696 of 65536 bytes of memory (...) and 16384 of stack, or 43584 if its code needs more
```

Read this report when a kernel is slower than you expect. Here it shows a
problem: the tiles of `W` and `b` take turns on one stream, and the small tile
of `b` is padded to the size of a buffer. [Making a kernel fast](@ref) fixes
that. [From Julia to the NPU](@ref) follows a kernel like this one through
every step of the compiler.

## Choosing the grid and the tile sizes

- **The grid** has one point for each independent piece of work. Use at least
  32 points so that every core has work. More is fine: a core computes its
  points in rounds.
- **The first axis decides what is shared.** The four cores of a column
  compute neighboring points along the first axis of the grid. What a load
  does not take from `nt.bid(1)` is sent to the column once. A grid of two
  axes has four points along the first, one for each core of a column, and
  the points of the second are dealt to the columns:
  `@npu grid = (4, cld(n, 16)) attend_heads!(...)` of
  `examples/tile_attention.jl` computes a head in each core.
- **More axes** are dealt to the columns together with the second, the earlier
  ones counting fastest: a grid `(4, y, z)` is `(4, y * z)` with two indices for its
  points, which are `mod1(n, y)` and `cld(n, y)` of a point `n` of the latter.
  An index that counts both in a row is `(nt.bid(3) - 1) * Y + nt.bid(2)`, where the
  constant `Y` is the extent `y` of the second axis: with a smaller one, several
  points have the same tile. A kernel may also compute two indices from one axis,
  as `examples/tile_fmha.jl` does with the heads and the batches: the transfers are
  the same.
- **Tiles must fit.** A core holds two buffers for each of its streams, each
  as large as the largest tile on the stream, and the tiles the kernel keeps.
  The report shows the total, and a launch that needs more than 64 KiB is an
  error that says what does not fit.
- **Larger tiles mean fewer, longer transfers**, which the host handles
  faster. A tile that spans a whole axis, such as all `K` columns of `W`
  here, saves a loop. A `K` that is too large for a core needs a loop over
  parts, as in `dense_parts!` of `examples/tile_dense.jl`.
- **Products of `BFloat16`** take tiles with a multiple of 16 rows.

[`nt.candidates`](@ref) compiles a kernel for several tile sizes and lists
the memory a core needs for each, without building or launching anything.
Pass the kernel's arguments without the tile sizes:

```julia
nt.candidates(dense!, y, W, x, b;
    candidates = [(32, 16, K), (64, 16, K), (64, 64, K)], grid = t -> (cld(N, t[2]),))
# (tiles = (32, 16, 128), fits = true, memory = 21696, grid = (64,), problem = nothing)
# (tiles = (64, 16, 128), fits = true, memory = 35136, grid = (64,), problem = nothing)
# (tiles = (64, 64, 128), fits = false, memory = 76096, grid = (16,), problem = "a core needs 78400 bytes of its 65536")
```

## What a kernel may contain

**Arguments.** A kernel takes

- `NPUArray`s, which it sees as [`nt.TileArray`](@ref)s;
- integers and `Float32` numbers, which are sent to the cores with each
  launch, so one compiled kernel runs with any values. An integer has the type
  in the kernel that it has in the call;
- functions, and `nt.Constant(x)`, whose value is part of the kernel's type;
- structs, tuples and `NamedTuple`s of these. A struct needs
  `Adapt.@adapt_structure Layer` (from Adapt.jl), which turns its `NPUArray`s
  into `nt.TileArray`s for the kernel.

**Indices.** A core cannot ask for data, so the transfers are fixed before
the launch starts. The index of a load or a store must therefore be a sum of
constant multiples of `nt.bid`s, loop counters and values that are known when
the launch starts: integer arguments, `size(A, d)`, `nt.num_blocks(axis)`,
and arithmetic on those. An `nt.bid` past the first may also be divided by such a value,
as with `cld(nt.bid(2), H)` and `mod1(nt.bid(2), H)`, or `fld(nt.bid(2) - 1, H)` and
`mod(nt.bid(2) - 1, H)`: the launch then sees the points of that axis as those of
several, so the extent has to be a multiple of `H`, and of two divisors one a multiple
of the other. Anything else is an error that names the line:

```text
IRON: the tile kernel `squared_index!` cannot be compiled:
  - the load at kernel.jl:7 has an index along dimension 2 that is not a sum of constant
    multiples of `nt.bid`s, loop counters and values known when the launch starts: it is a
    product of two values that both vary, (nt.bid(1)) * (nt.bid(1)).
```

**Integers.** `nt.bid`, `nt.num_blocks` and `nt.num_tiles` are `Int32`s, as in cuTile.jl. An index may
be of any integer type, but a core computes best in 32 bits, and cannot divide most 64-bit integers.
GPUToolbox.jl, a package to add, has a suffix for literals of `Int32`; `Int32(1)` is the same as `1i32`:

```julia
using GPUToolbox: i32

head = mod1(nt.bid(2), H % Int32)              # `H` is an integer argument
odd = (nt.bid(2) - 1i32) % 2i32 == 0i32
```

A plain literal makes an `Int` of an `nt.bid`. A core can still divide an `nt.bid`, and a sum of one and
plain literals, by a plain literal, as in `(nt.bid(2) - 1) % 7`, but not a product such as
`nt.bid(2) * 3`. With `Int32` literals it can always divide.

A variable has one type in all iterations of a loop and on both sides of a condition, as in
`ifelse(c, nt.bid(2), 1i32)`. A function of your own that takes an `nt.bid` takes an `Integer`, not an
`Int`, and `nt.bid(1) === 1` is always false: compare with `==`.

A `for j in a:b` with loads or stores may start and end at values that are known when
the launch starts, and at values computed from these, from the counters of such loops around
it, and from `nt.bid(2)` and the later axes of the grid, so a product with a lower triangular
`L` loads no tile above the diagonal:

```julia
j = 4 * (nt.bid(2) - 1) + nt.bid(1)            # the columns of `B` and `C`
for i in 1i32:nt.num_tiles(L, 1, (32, 32))
    sums = zeros(Float32, 32, 16)
    for k in 1i32:i
        sums = muladd(nt.load(L, (i, k), (32, 32)), nt.load(B, (k, j), (32, 16)), sums)
    end
    nt.store(C, (i, j), sums)
end
```

The start has to be a sum of multiples of the counters and `nt.bid`s, as in `i:K`; the end may be
any number that is computed with integers from the same values, such as `min(K, 2i)`. An `if` with
loads or stores may depend on them, too. The cores compute an end that depends on a counter or an
`nt.bid`.

The bounds of such a loop must not depend on `nt.bid(1)`: the points along the first axis are
those of the four cores of a column, which take their tiles together. Run the iterations of the
longest of their four loops, and leave out after the load what a point does not need. An end of
`typemax(Int)` is an error as well.

`nt.eachtile(A, shape; step)` gives tiles whose origins are `step` apart
instead of `shape`, for tiles that overlap or that start at any column:

```julia
columns = nt.eachtile(x, (K, 16); step = (K, 1))
t = nt.load(columns, (1, first_column))        # 16 columns from `first_column` on
```

**Operations on tiles.** A function without `!` returns a new tile and leaves
its arguments as they are.

| | |
|:--|:--|
| `zeros(T, dims...)`, `ones(T, dims...)`, `fill(x, dims...)` | a new tile |
| [`nt.arange`](@ref)`(n; dtype, start, step)` | the numbers from `start` on as a tile, to compare positions with |
| `muladd(a, b, c)` | `a * b + c`, for `BFloat16` matrices with a `Float32` sum, and for `Int8` matrices with an `Int32` sum. `b` and `c` may be vectors. `a` may be a tile in low precision (see below), or `t'`, the transpose of a tile `t` of `Int8`, as [`nt.load`](@ref) gives of `A'`, the transpose of an array (see [`nt.TransposedArray`](@ref)) |
| [`nt.muladd_rounded`](@ref)`(a, b, c; shift)` | `c + a * b / 2^shift` for `Int8` matrices, with sums of `Int8` or `Int16` that every call rounds and limits: larger tiles for large products, at the cost of exactness |
| [`nt.bfp16`](@ref)`(a; dims)` | a `BFloat16` matrix rounded to block floating point, a factor of products that are several times as fast and off by about 1% (see [Products in block floating point](@ref)) |
| `a * b` | the product of a `BFloat16` matrix and a matrix or a vector, as `BFloat16` |
| `f.(a, b, ...)` | a broadcast. Operands are tiles of the result's shape, of one column, of one row, or numbers. A number takes the element type of the tile it is with: `t .* 2.0f0` of a `BFloat16` tile is `BFloat16`, and an `Int` such as `nt.bid(1)` with a tile of integers keeps the low bits that they have. The result has a multiple of 16 rows, or one row, whose elements are computed one by one if they fill no whole vectors |
| `a + b`, `a - b`, `-a`, `a * s`, `a / s`, `map(f, a, b...)` | the broadcast each is, for a number `s` |
| `T.(a)`, `convert(Tile{T}, a)` | the elements converted |
| [`nt.rsqrt`](@ref)`.(a)` | `1 / sqrt(x)` of `Float32` elements |
| `sum(a; dims)`, `maximum`, `minimum` | over the dimensions `dims` of a tile, an integer or a tuple of them, as in cuTile.jl: a tile of the same element type in which those dimensions have the size 1. Without `dims`, of the whole tile, as a number. For `Float32`, `BFloat16`, `Int32`, `Int16`, `UInt16`, `Int8` and `UInt8`; a sum of integers wraps. What each costs is below |
| `argmin(a; dims)`, `argmax`, `findmin`, `findmax` | where the smallest or largest of each column or each row is, an `Int32` from 1, the first of equal ones, and a `NaN` before all others, as in Julia; `findmin` and `findmax` give the elements too |
| [`nt.argmax_fast`](@ref NPUTile.argmax_fast)`(a; dims)`, `nt.argmin_fast`, `nt.findmin_fast`, `nt.findmax_fast` | the same for elements without a `NaN`, which is faster for `Float32` |
| `transpose(a)`, `a'`, `permutedims(a, (2, 1))`, `nt.load(A, index, shape; order = (2, 1))` | the transpose of a matrix, or of a tile with more dimensions of size 1, with shuffles of whole vectors (well under a cycle an element): for sizes that are powers of two and fill two vectors or more, for two rows or two columns, and for `Float32` and `Int32` in multiples of 16. Other tiles go an element at a time, about 10 cycles each |
| [`layernorm`](@ref)`(a)` | of whole columns |
| [`nt.extract`](@ref)`(a, index, shape)` | the part of `a` of the constant `shape` at `index`, which counts parts of that shape from 1 |
| [`nt.insert`](@ref)`(a, index, value)` | `a` with that part replaced by `value` |
| [`nt.extract`](@ref)`(a, index, shape; step)` | a part whose index counts steps of `step` elements, so that parts overlap or start at any row: a broadcast reads it where it is, anything else a copy |
| `reshape(a, dims...)` | the tile in another shape |

The functions that a broadcast can apply are those that work on vectors
([Functions of numbers on lanes](@ref)). Any other is an error that names the
function and the element type.

A broadcast computes as many rows of a column at a time as fill a vector
register with its widest element type: 64 of `Int8`, 32 of `Int16` and of
`BFloat16`, 16 of the others. Every operand, every intermediate result and a
number before and after its conversion count, so `Int8.(sums .>> 8)` of
`Int32` sums takes 16. It takes fewer where the rows of the tile are no
multiple of that, and 16 where a function has a method for a `Vec` of 16 lanes
only. With narrow elements, give a tile 64 rows, or 32, and keep the widening
out of the expressions that do not need it.

**New tiles are usually free.** Tiles are values, but a core copies only
where an old value is still used afterwards. A loaded tile is the memory the
data arrived in. `acc = muladd(w, x, acc)` and `acc = acc .+ t` compute in the
memory of `acc`. `nt.extract` gives a part where it is in its tile, and
`nt.insert` into a tile that is not used afterwards writes into it, and a
broadcast that is only inserted is computed in the part it is inserted into,
also where that part is rows of the tile, which are not contiguous.
A tile that a kernel makes to put parts into starts as `zeros`:

```julia
columns = zeros(BFloat16, M, N)
for j in 1:N
    columns = nt.insert(columns, (1, j), column(j))
end
```

A core writes these zeros only if something may read one of them: where every
element is replaced before, which the compiler finds for loops with constant
ranges, the tile starts without contents.
The report of [`IRON.@device_code_tiles`](@ref) names every copy a core does
make and the line that makes it necessary, and every tile that is filled.

**Copy rows in multiples of 16 bytes.** A core loads and stores 16 bytes or
more at a time, which is 8 rows of `BFloat16`. A part at a `step` that is
copied, and rows that `nt.insert` copies into a taller tile, go in vectors if
they are multiples of that, the first in a tile whose rows are a multiple of 64
bytes. Others go an element at a time, at 8 to 10 cycles each, and the report
says so with the line and the number of elements.

**Broadcasts that follow each other are one loop.** A kernel may name its
intermediate results:

```julia
t = x .+ s .* w
u = t .* x .- w
```

costs what `u = (x .+ s .* w) .* x .- w` costs. A core computes both lines in
one loop over the vectors of the tiles, `t` is not stored unless something
else reads it, and what the lines share, such as the parts that a `Float32`
factor is split into for a product, is computed once. This holds for
broadcasts over tiles of one shape with nothing but other broadcasts, new
tiles, numbers, parts and `nt.insert` of their results between them, so the
two halves of a tile may be written as they read best:

```julia
both = nt.insert(nt.insert(zeros(Float32, 2R, C), (1, 1), a .+ b), (2, 1), (a .- b) .* w)
```

is one loop that stores every vector where it belongs in `both`. An operand
that a broadcast repeats, a column or a row, has to be a tile of its own for
that: a loaded one or the result of a broadcast, not a part of another tile.

**Masks are tiles of `Bool`.** A comparison of tiles gives one, `.&`, `.|`, `.!`, `xor.`,
`.==`, `.!=` and `ifelse.` combine them, and `ifelse.(mask, a, b)` selects by one. A kernel
can start from `fill(true, dims...)`, and load and store arrays of `Bool` like any others.
What a core has to keep or move of a mask takes a byte for each element. A mask that only the
next broadcasts read is not kept.

**A widened tile takes no memory.** With `x = Float32.(t)` of a tile of
`BFloat16`, a core makes no tile `x`, also where the lines that use `x` are not
one loop:

```julia
x = Float32.(t)
y = BFloat16.(x .* IRON.inverse_sqrt(sum(x .* x)))
```

Both lines load the lanes of `t` and widen them, and a product with lanes that
were `BFloat16` is a fast one: three multiply-accumulates with a `Float32`, not
eight. A core has the tile `x` if something else than a broadcast or a reduction
uses it, if the tile `t` is changed before `x` is used again, or if a loop makes
its next `t` from `x`.

**A short loop computes four vectors at a time.** A core waits several cycles
for a vector it loads, so a loop that loads, adds and stores one vector in an
iteration takes 11 cycles for it. Where the body of a broadcast is short, a
core computes the vectors of four columns in an iteration, 2.5 cycles a
vector for the same addition and 5 where the result replaces an operand, and
the rest in a loop of single ones. The results are the same, and the program
of a core grows by the three more bodies; long bodies, such as those with
products of `Float32`, stay as they are.

**A reduction is fast along dimensions that are whole vectors apart, or
neighbors in twos.** `sum`, `maximum` and `minimum` reduce one dimension after
the other, the last first. Elements that are whole vectors apart are combined
a vector at a time: those of the second dimension of a tile whose first is a
multiple of 16 (32 or 16 for `BFloat16`, 32 for `Int16`, 64 for `Int8`), and
of any dimension after it. Neighbors, as the two rows of `reshape(t, 2, :)`, are
combined by a shuffle of each two vectors, once for every factor of two;
a whole column is folded to one vector first. Pieces of another size are taken
out of the vectors they lie in and put one after the other if at most eight
of them fill whole registers, as four of 24 `BFloat16` do, and all results
together are a multiple of 16 bytes. Anything else, as three
neighbors, is copied an element at a time to where a vector holds it, at 8 to
10 cycles each. So the largest of every 2 x 2 positions of `values`, `R`
positions by `H` rows by `C` channels with `R` a multiple of 16, is

```julia
pooled = maximum(reshape(values, 2, R ÷ 2, 2, H ÷ 2, C); dims = (1, 3))
```

which is one pass of vectors for the rows and one of shuffles for the
positions, and has the size `(1, R ÷ 2, 1, H ÷ 2, C)`. A sum of `BFloat16` is kept in
`Float32`, 16 lanes at a time, and rounded once, at the end.

## Making a kernel fast

**Do not let loads take turns in a loop.** Tiles of one array that follow
each other in memory move as one piece of a transfer. Two loads in a loop
that share a stream take turns, so every iteration is at least two pieces,
and a shim tile has descriptors for only 16 pieces at a time. The first
kernel does this with `W` and `b`. Load the small array once, before the
loop:

```julia
function dense_bias_once!(y, W, x, b, tiles)
    tm, tn, K, M = tiles
    j = nt.bid(1)
    xs = nt.load(x, (1, j), (K, tn))
    bias = nt.load(b, (1,), (M,))                 # all of b, once
    for i in 1i32:nt.num_tiles(W, 1, (tm, K))
        w = nt.load(W, (i, 1), (tm, K))
        acc = muladd(w, xs, zeros(Float32, tm, tn))
        nt.store(y, (i, j), BFloat16.(relu.(acc .+ Float32.(nt.extract(bias, (i,), (tm,))))))
    end
    return nothing
end

@npu grid = (cld(N, tn),) dense_bias_once!(y, W, x, b, nt.Constant((tm, tn, K, M)))
```

The first kernel takes 1.3 to 1.7 times as long as this one.

**Mind the padding.** The buffers of a stream are as large as the largest
tile on it, and a smaller tile is padded. The report lists the padding of
every load.

**Hold several tiles of a large matrix in the memory tiles.** The host reads a
matrix in tiles as many short runs of memory, a run of `Kp` elements for each
column of a tile. In a kernel whose rows of cores share the tiles of `x`, `hold`
makes the runs longer: a memory tile takes in several tiles at once and cuts
them up for the cores.

```julia
xs = nt.eachtile(x, (Kp, tn); hold = 512)      # 512 rows of `x` at a time
```

The product of two 1024 x 1024 matrices of `Int8` takes 179 us on NPU2 (Strix)
with it and 199 without. The rows of `x` have to be a multiple of `hold` for
that, and the report says whether it is used (see [`nt.load`](@ref)).

**What a column shares is sent once.** Where the cores of a column load the same tiles again
in every iteration of a loop, as a product loads the weights for every group of
columns, the memory tiles keep them if they have the room, and the host sends them once.
IRON does that by itself where it saves time; nothing in the kernel asks for it. The
product of two 2048 x 2048 matrices of `Int8` takes 0.67 ms with it and 0.94 without.

**Unroll the loops of a transpose.** A kernel says how its code is compiled with
[`nt.@compiler_options`](@ref NPUTile.@compiler_options) in its body. With `unroll = true` a loop over
tiles computes up to four vectors in an iteration, which makes transposes faster and most other loops slower:

```julia
function transpose_tiles!(y, x, tiles)
    nt.@compiler_options unroll = true
    j = nt.bid(1)
    nt.store(y, (j, 1), transpose(nt.load(x, (1, j), tiles)))
    return nothing
end
```

**Pack what a core needs together.** The dense layers of the examples (see
below) take the weights and the bias packed into one array, so that a core gets
all it needs for a tile of the result in one transfer.

## Arrays that do not divide into tiles

By default, an array whose size is not a multiple of the tile shape is copied
on the host into a zero-padded one, and the part that exists is copied back
after the launch. `padding_mode` chooses another padding value from
[`nt.PaddingMode`](@ref), the same for all loads of an array:

```julia
t = nt.load(x, (1, j), (64, 16); padding_mode = nt.PaddingMode.NegInf)
```

An array with memory for whole tiles and that padding is not copied (see
[Arrays with memory for whole tiles](@ref)), and `nt.report` says which are.

With `edge = :overlap` nothing is copied. The last tile ends where the array
ends and overlaps the tile before it:

```julia
t = nt.load(x, (i, j), (64, 16); edge = :overlap)
nt.store(y, (i, j), f.(t); edge = :overlap)
```

The elements that two tiles share are computed and stored twice. So the
kernel must compute the same value for them in either tile, as a function of
the elements does, and a sum over tiles counts them twice. Loads and stores
with the same index along a dimension take the same `edge` there. Small
arrays are padded all the same; [`nt.load`](@ref) lists the cases, and the
report says for every load and store which of the two happens.

A kernel for small arrays, such as images of 28 rows that it loads in tiles of
64, can have the memory tiles of the NPU add the zeros and leave them out of the
results, which takes neither copy:

```julia
nt.memory_tile_padding(::typeof(convolved!)) = true
```

The number of rows is then a part of the design. [`nt.memory_tile_padding`](@ref)
says which arrays this is for; the host copies the others as before.

## Matrices in low precision

Weights take less time to send in fewer bits. A kernel loads tiles of a
[`QuantizedMatrix`](@ref), whose elements are packed codes or MX blocks (see
[Operands in lower precision](@ref)), as it loads tiles of an array:

```julia
W = QuantizedMatrix{MX{Float6_E2M3FN}}(weights)
w = nt.load(W, (i, p), (64, 64); edge = (:overlap, :pad))    # in a kernel
acc = muladd(w, xs, acc)
```

The tile stays packed in the core's memory, and `muladd` decodes a few
columns at a time as it multiplies. `BFloat16.(w)` decodes all of it, for a
tile that is used several times. The same kernel runs with weights of
`BFloat16`, or of a one-byte microfloat in an ordinary `NPUArray`.

Tile shapes are whole units of the storage format:

| stored as | rows of a tile | columns of a tile |
|:--|:--|:--|
| `Packed` 4-bit codes | a multiple of 64 | any number |
| `Packed` 6-bit codes | 64 | an even number |
| `MX` blocks | 64 | a multiple of 16 |

A matrix whose rows are not a multiple of 64 is stored with its last 64 rows
as the last tile. Load it with `edge = :overlap` along the rows, and store
what is computed from it in the same way.

## Products in block floating point

The vector unit multiplies several times as fast if 8 numbers share an exponent, a format
called `bfp16ebs8`. A kernel rounds its tiles to it with [`nt.bfp16`](@ref):

```julia
for p in 1i32:nt.num_tiles(W, 2, (M, K))
    w = nt.bfp16(nt.load(W, (i, p), (M, K)); dims = 2)
    xs = nt.bfp16(nt.load(x, (p, j), (K, N)); dims = 1)
    acc = muladd(w, xs, acc)
end
```

Each group of 8 lies along the dimension that the product sums over, so `dims` is 2
for the first factor and 1 for the second. The result is an
[`nt.BFP16Tile`](@ref). `muladd`, `*` and `mul!` take two of them, and it is an
error to multiply one by a tile that is not converted: nothing but `nt.bfp16`
rounds. The sums are in `Float32`. One core multiplies tiles of 64 x 64 by 64 x 64
in about 2,600 cycles, both conversions included, and in about 11,000 in `BFloat16`.
The sums are in blocks of 8x8 meanwhile, and putting them back in columns takes 1,066
cycles more, once for all products that are added up. A kernel is only faster by that
much if it waits for the products, and not for its tiles to arrive: a product of
1024 x 1024 matrices takes 805 µs in `BFloat16`, 319 µs with both factors converted on
the cores, and 193 µs with both converted ahead of time, as below.

The largest of 8 numbers sets their exponent, and each keeps 7 bits and a sign:

- For normally distributed factors the result is off by about 1%, as the norm of
  the error over the norm of the result.
- An outlier takes the precision of the 7 numbers next to it. Those smaller than
  1/256 of it become zero.
- An infinity, a NaN or the largest `BFloat16` makes all 8 NaN. The most negative
  `BFloat16` becomes `-Inf` alone.

A conversion that only the next product uses costs little memory. One that several
products use is made once and kept. A conversion in a loop is made again in every
iteration, so write that of a tile which does not change before the loop.
`BFloat16.(t)` converts back without rounding; only numbers below `2^-126` become
zero.

Weights can be converted ahead of time, on the host, which saves the conversion on
the core and nearly half of the transfer:

```julia
blocks = BFP16Array(weights; dims = 2)         # indexes as the rounded values
W = BFP16Array(NPUArray(blocks))               # what a launch is given
w = nt.load(W, (i, p), (64, 64))               # in the kernel: an `nt.BFP16Tile`
```

Tiles of a [`BFP16Array`](@ref) have a multiple of 8 numbers along `dims` and of 16
along the other dimension, so those of the second factor have a multiple of 16 columns.
Fill a matrix up with zeros to whole tiles on the host:
arrays that tiles reach past are copied to padded ones in every launch, which can
take longer than the product. This is not one of the MX formats of
[Operands in lower precision](@ref): those are for storage, with 32 numbers to a
scale, and are decoded to `BFloat16` before they are multiplied.

## Kernels to start from

The examples have the layers of a network as tile kernels, written with what
`nt` makes public. Copy them and change them:

- `examples/tile_dense.jl`: dense layers. `dense_columns!` deals the columns
  of `x` to the cores, for a batch, and `dense!` the rows of the weights, for
  one or a few columns. `dense_parts!` and `dense_columns_parts!` are layers
  with a residual whose weights have more columns than a core can hold.
  `layernorm!` normalizes columns.
- `examples/tile_attention.jl`: attention over a cache of keys and values, a
  head to a core, with a softmax that is computed as the keys arrive.
- `examples/tile_fmha.jl`: attention of batches of heads, as close to cuTile.jl's
  `examples/fmha.jl` as the NPU allows, with a list of what differs.
- `examples/algorithms/conv.jl`: a convolution of images as one product of
  tiles, alone and with a bias, `relu` and a max pooling.

```julia
include("examples/tile_dense.jl")
wb = NPUArray(pack_dense(W, b))                 # weights and bias in one array
tiles = nt.Constant((32, 16, K))
@npu dense_columns!(y, wb, x, identity, plus_bias, tiles)   # many columns
@npu dense!(y, wb, x, identity, plus_bias, tiles)           # few columns
@npu layernorm!(y, x)
```

Their `dense!` is not the one of this page: it takes the weights and the bias
as one array. `examples/transformer_tiles.jl` builds a small GPT from these
kernels.

**Tile sizes and a grid by default.** The calls above name no grid, and the
last no tile sizes: a kernel can say what it takes without them, with a method
of [`nt.default_tiles`](@ref) and of [`nt.default_grid`](@ref). For the first
kernel of this page:

```julia
nt.default_tiles(::typeof(dense!), y, W, x, b) = (32, 16, size(W, 2))
nt.default_grid(::typeof(dense!), y, W, x, b, tiles) = (cld(size(x, 2), tiles[][2]),)

@npu dense!(y, W, x, b)       # tiles of 32 x 16, a grid point for every 16 columns
```

`nt.default_tiles` gets the arguments without the tile sizes, and
`nt.default_grid` all of them, the sizes as the `nt.Constant` that the kernel
is passed.

A kernel can also say which tile sizes are worth trying, with a method of
[`nt.candidate_tiles`](@ref). [`nt.candidates`](@ref) then needs no list:

```julia
nt.candidate_tiles(::typeof(dense!), y, W, x, b) = [(tm, 16, size(W, 2)) for tm in (32, 64, 16)]

nt.candidates(dense!, y, W, x, b)     # what each of the three costs, on the kernel's grid
```

## Programs: several stages in one launch

A function that calls kernels with `@tile` is a program. `@npu` runs it on
the host, collects the calls, and launches them as the stages of one launch,
in order. A stage sees what the stages before it stored:

```julia
function two_layers!(h, y, x, wb)
    @tile layernorm!(h, x)
    @tile dense!(y, wb, h, identity, plus_bias, nt.Constant((32, 16, size(h, 1))))
    return nothing
end

@npu two_layers!(h, y, x, wb)        # one launch
```

Code in the program that is not a tile kernel runs on the host.

Every program has a design of its own by default, and loading another design
takes far longer than a launch. [`nt.design`](@ref) makes one design for
several programs. Give each as a function without arguments:

```julia
design = nt.design(() -> two_layers!(h, y, x, wb), () -> last_layer!(z, y, wc))
@npu design = design two_layers!(h, y, x, wb)
@npu design = design last_layer!(z, y, wc)
```

`nt.design` runs the functions to collect their stages and launches nothing.
`examples/transformer_tiles.jl` runs a token of a small GPT as three programs
on one design.

### Limits of a launch

A launch that does not fit is an error that says what does not fit. Nothing
is split behind your back, with one exception: where a stage loads the padding of
an array (see [Arrays that do not divide into tiles](@ref)) after an earlier stage
stored past the end of that array, the host fills it in between, so the program is
two launches on one design. `nt.report` says so. Tiles that divide the size, or
`padding_mode = nt.PaddingMode.Undetermined`, keep it one launch.

- **15 arrays** to a launch, with those in structs counted one by one.
- **64 KiB of memory in a core**, for two buffers on each of its streams and
  the tiles its kernels keep. Where two buffers of results do not fit, a core
  gets one and waits for each to be sent.
- **16 KiB of program memory in a core**, for the code of all kernels of the
  design. `IRON.@device_code_tiles program = true ...` shows how much a
  design takes.
- **One element type on a stream.** The stages of a program share the
  streams. A stream has the narrowest element type of the tiles on it, and a
  tile of another type moves as its bits, in whole vectors of 64 bytes.

## Looking at what is generated

[`IRON.@device_code_tiles`](@ref) prints the derived tiles, the streams and
the memory of a core, and with `program = true` the program memory.
[`IRON.@device_code_structured`](@ref), [`IRON.@device_code_design`](@ref) and
[`IRON.@device_code_sequence`](@ref) print the structured code of each
kernel, the MLIR of the design and the host's transfers. Each takes the call
as `@npu` does, with or without the `@npu`:

```julia
IRON.@device_code_tiles program = true @npu two_layers!(h, y, x, wb)
```

[From Julia to the NPU](@ref) shows the output of each for one kernel.

## Changing a tile in place

Julia's functions that change an array also change a tile: `dest .= f.(a)`,
`mul!(c, a, b)`, `fill!`, `copyto!` and `t[i, j] = x`.

!!! warning "Allowed for now, and discouraged"
    Changing a tile in place may be restricted in a future version. Prefer
    the value forms (`dest = f.(a)`, `c = muladd(a, b, c)`, `fill(x, dims...)`,
    `t = nt.insert(t, (i, j), x)`): they cost nothing extra where an operand
    is not used afterwards. A function of your own that changes a tile can
    start from `copy(tile)`, which a core does not copy either where `tile` is
    not used afterwards.

## Differences from cuTile.jl

The names and the model are cuTile.jl's. A kernel for a GPU does not run on
the NPU unchanged, though, because the cores have no access to the arrays.

| | cuTile.jl | IRON |
|:--|:--|:--|
| the launch | `@cuda backend=cuTile blocks=grid f(...)` | `@npu grid = grid f(...)`; also programs of several stages |
| the grid | up to three axes | any number of axes: the cores of a column, and those that are dealt to 8 columns |
| what blocks share | nothing: every block reads the arrays | what a load does not take from `nt.bid(1)` is sent once to a column of cores |
| indices | any value | sums of constant multiples of `nt.bid`s, of `cld`, `mod1`, `fld` and `mod` of one past the first, of loop counters and of values known at launch; no `gather`, `scatter` or atomic operations |
| stores of two blocks into one element | undefined | an error when the launch starts, which names the element and both grid points; allowed with `overlap = true` or `edge = :overlap`, where both have to store the same value |
| `muladd(a, b, c)`, `a * b` | any element type | `BFloat16` with a `Float32` sum, in multiples of 16 rows; `Int8` with an `Int32` sum |
| `order` | of loads, stores and `eachtile`; changes how an array is read | of a load of an array only, for a tile with at most two dimensions of more than one element, as `permutedims`, which the core does after the tile arrives |
| `shape` of a load | may leave out the last dimensions | has every dimension of the array |
| `nt.bid`, `nt.num_blocks`, `nt.num_tiles` | `Int32` | `Int32`; `size` is an `Int` |
| masks | tiles of `Bool` | tiles of `Bool`; one that a core has to keep takes a byte for each element |
| hints such as `latency` | yes | none, and an error: leave them out |
| limits | those of a GPU | 15 arrays, 64 KiB of data and 16 KiB of code in a core ([Limits of a launch](@ref)) |
