```@meta
CurrentModule = IRON
```

# Performance and caching

Compiling a design takes `aiecc` many seconds, and a launch
takes milliseconds. This page says what is compiled when, where it is kept, and
what a call costs besides its launch.

## The on-disk cache of designs

A compiled design is kept in Julia's on-disk object cache, keyed on its MLIR, the
flags and the toolchain artifacts, so compiling the same design again, in this
session or a later one, does not run `aiecc`. Pass `cache = false` to compile
regardless.


The cache is the object cache of the package CompilerCaching, which reads
these environment variables:

| Variable | Effect |
|---|---|
| `JULIA_OBJCACHE=0` | turn the cache off: every design is built again |
| `JULIA_OBJCACHE_PATH` | the directory of the cache |
| `JULIA_OBJCACHE_CAPACITY` | its size in bytes, 512 MiB by default; the entries used least recently are dropped when it is full |

A design built with a toolchain that is not an artifact of the package manager
(a development override of `mlir_aie_jll`) has no content hash to be kept
under, and is built in every session.

## What a matrix product compiles

`*`, `mul!` and the products under `@fuse` look for their design in three
places: the plans of the session, the on-disk cache, and only then `aiecc`.

Most products do not even need a design of their own sizes.
They run on shape-generic designs, whose cores read the sizes of each product
from a header that the host sends ahead of the operands. Such a design is
compiled for a kind of launch: the functions fused into its products, what the
operands and results are stored as, the tiles, and how many columns of the array
it uses. So
`A * B`, `@fuse C .= relu.(A * B .+ bias)` and a whole network like the `mlp` of [`@fuse` and networks](@ref)
each have a few designs, for tiles of 16 to 64 rows and 4 to 64 columns on 1 to
8 columns of the array, compiled when a launch first needs one and kept on disk.
A launch of new sizes then only needs the instructions of its runtime sequence,
which take about half a second to make where a design takes many seconds to
compile. Columns are used as they are, with no padding for any batch of at
least 16: the cores compute a part of every tile but the last ones, so that
each computes its share of the columns. Once the instructions exist, a launch
takes the time it takes on a design compiled for its sizes, to within a few
percent either way.

What the shape-generic designs do not compute has a design for its sizes:
functions of columns longer than a tile (a softmax of more than 64
classes), batches of fewer than 16 columns (32 for `Int8`), a second operand of
packed codes or MX blocks, and one plain product of `Int8` matrices that are
whole tiles of 128 rows, whose own design is faster. So does a launch whose
shape-generic cores would hold more code than the 16 KiB of program memory of a
core, such as three layers on packed 6-bit weights with a softmax: the build of
the shape-generic design tells, once, after which the on-disk cache knows, and
a message at the debug level (`ENV["JULIA_DEBUG"] = "IRON"`) says which kind of
launch it was. `IRON.SHAPE_GENERIC[] = false` gives every
launch a design for its sizes. `examples/matmul_shapes.jl` multiplies matrices of
random sizes both ways.


Convolutions have a design for a kind of convolution and serve batches of every
size with it (see [Convolutions](@ref)).

## Compiling ahead of time

The designs of plain products can be compiled before any product needs them, on
a machine without an NPU too:

```julia
IRON.precompile_classes([(512, 1024), (10, 1024)])   # those for products of these rows and columns
IRON.precompile_classes()                             # all 80 of them, several seconds each
```

They go to the on-disk cache that every session takes its designs from. The
designs of fused launches are compiled when a launch first runs and kept the
same way. What is left for the first product of a process is to compile the
Julia code that plans it and emits its design: IRON makes the design and the
runtime sequence of a small product while it is precompiled, so that most of
that code is compiled with the package, but not all of it is, and part of what
is compiled is compiled again once other packages are loaded.

As a guide, on the 8-core machine with an NPU2 these were measured on, with
Julia 1.13 and NNlib loaded, the first call of a process took about:

| First call of a process | Design in the on-disk cache | Not in the cache |
|---|---|---|
| a product of 512 x 512 `BFloat16` matrices | 12.5 s | 15.5 s |
| the same with a bias and `relu` fused in | 14 s | 18 s |

The difference is `aiecc`. Later calls in the process take far less: about
0.4 s for other sizes on a shape-generic design the process has used, 1 to
4 s for another design from the cache, and 2 to 9 s for one that has to be
built. The numbers depend on the machine and on what else it is doing.


## What a session keeps

A session keeps a plan for every kind of launch it has run: the design, open on
the device, and the buffers that operands and results are padded in. It also
remembers the function of every fused expression by the sizes it was used with.
A program that computes products of very many kinds can release all of that with
[`IRON.empty_plans!()`](@ref empty_plans!); the next launch of each kind makes
its plan again from the design on disk. A build that succeeds leaves
nothing in the temporary directory; one that fails leaves its directory, with the
log that the error names, until the session ends.

`aiecc` prints warnings and the names of what it wrote with every build. IRON
keeps that in the build's log and shows it when a build fails, with
`IRON.compile(program; verbose = true)`, and at the debug level
(`ENV["JULIA_DEBUG"] = "IRON"`).

Redefining a function that is fused into a product compiles a new design for
it on the next call. Nothing has to be emptied by hand.

## What a call costs besides its launch

- Putting another design on the array takes about 1.5 ms, longer than most
  products take. Products that alternate between two designs pay that every
  time, which is why `@fuse` runs the products of an expression as stages of
  one design. Products of one expression that cannot be stages of one launch
  still share a design where they differ only in how many columns of the
  array they need.
- Allocating an `NPUArray` takes about as long as a launch does for the
  megabyte it moves. Store into arrays made once (see
  [Storing into existing arrays](@ref)).
- What crosses the array costs time: a result that is converted to `BFloat16`
  in the cores is half the data of the `Float32` product.
- The driver scales the NPU's clock between about 1 and 1.8 GHz, and the times
  of the faster designs follow it, so timings vary with the load of the
  machine.

[`IRON.run_counts`](@ref) says what a part of a program ran: the number of
launches, how many of them had the NPU load another design than the launch
before, and the time in which launches that have ended were under way, so that
what is left of the wall time is the host's alone. A launch returns before it
ends, so wait for all of them first:

```julia
IRON.reset_run_counts!()
@elapsed IRON.@sync network!(a, x, p)
IRON.run_counts()   # (runs = 3, switches = 2, designs = 3, seconds = 0.0071)
```

Measured times are with the pages they belong to:
[Two matrix products](@ref), [Measurements](@ref) of networks,
[Operands in lower precision](@ref) and
[MNIST with LeNet-5 and an MLP](@ref).
