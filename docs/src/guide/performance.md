```@meta
CurrentModule = IRON
```

# Performance and caching

Compiling a design takes `aiecc` many seconds, and a launch takes
milliseconds or less. This page says what is compiled when, where it is kept,
and what a call costs besides its launch.
[What makes a launch fast or slow](@ref) has the general rules.

## What a call costs besides its launch

- **Loading another design** takes a millisecond or two, longer than many
  products take. Launches that alternate between two designs pay that every
  time. `@fuse` around a whole function avoids it where the products can share
  a launch (see [Networks in one launch](@ref)).
- **Allocating an `NPUArray`** takes about as long as a launch takes for the
  megabyte it moves. Store into arrays that are made once (see
  [Storing into existing arrays](@ref)).
- **Keep and reuse large arrays.** IRON asks for large pages for arrays of 2 MiB
  and more, but the system gives small ones when free memory is scattered, and
  a launch on such an array can take much longer: a product of two 1024x1024
  `Int8` matrices took 250 µs instead of 180. IRON warns of the first array that
  is mostly in small pages, and [`IRON.part_in_large_pages`](@ref) says how much of
  an array is in large ones.
- **What crosses the array costs time.** A result that is converted to
  `BFloat16` in the cores is half the data of the `Float32` product.
- **The clock varies.** The driver scales the NPU's clock between about 1 and
  1.8 GHz, and the times of fast designs follow it.

A launch returns before it ends (see [Launches do not wait](@ref)), so time
with `@elapsed IRON.@sync ...`. Take the least of several calls: the first one
compiles. [`IRON.run_counts`](@ref) says what a part of a program ran: the
number of launches, how many of them loaded another design, and the time in
which launches that have ended were under way. What is left of the wall time is
the host's alone.

```julia
IRON.reset_run_counts!()
@elapsed IRON.@sync network!(a, x, p)
IRON.run_counts()   # (runs = 3, switches = 2, designs = 3, seconds = 0.0071)
```

## The first call

The first launch of a kind compiles a design, which takes `aiecc` many
seconds, once for a machine. What makes a kind is the fused functions, the
element types and the sizes of the matrices, and for several products in one
launch, which arrays they share. A number that the cores take at run time is
not part of it (see [Functions of a product](@ref)).

## The on-disk cache of designs

A compiled design is kept in Julia's on-disk object cache (the package
CompilerCaching), keyed on its MLIR, the flags and the toolchain artifacts.
Compiling the same design again, in this session or a later one, does not run
`aiecc`. `IRON.compile(program; cache = false)` compiles regardless.

| Variable | Effect |
|---|---|
| `JULIA_OBJCACHE=0` | turn the cache off: every design is built again |
| `JULIA_OBJCACHE_PATH` | the directory of the cache |
| `JULIA_OBJCACHE_CAPACITY` | its size in bytes; entries are dropped when it is full |

A design built with a toolchain that is not an artifact of the package
manager (a development override of `mlir_aie_jll`) has no content hash to be
kept under, and is built in every session.

## What a session keeps

A session keeps a plan for every kind of launch it has run: the design, open
on the device, and the buffers that operands and results are padded in. A
program that computes products of very many kinds can release all of that
with [`IRON.empty_plans!()`](@ref empty_plans!). The next launch of each kind
makes its plan again, from the design on disk.

Redefining a function that is fused into a product compiles a new design for
it on the next call. Nothing has to be emptied by hand.

`aiecc` prints warnings with every build. IRON keeps them in the build's log
and shows them when a build fails, with `IRON.compile(program; verbose =
true)`, and at the debug level (`ENV["JULIA_DEBUG"] = "IRON"`). A build that
fails leaves its directory, with the log that the error names, until the
process exits.

## Where the measurements are

The examples print their own times: `examples/matmul_whole_array.jl` for
matrix products, `examples/mlp.jl` for networks with weights in every format,
and `examples/mnist.jl` for LeNet-5 and an MLP on MNIST. Run them with
`IRON_RUN=1`, as the head of each file says. Times change with the versions
of `mlir_aie_jll` and `AIE_LLVM_Toolchain_jll`.
