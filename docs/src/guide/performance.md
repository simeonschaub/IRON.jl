```@meta
CurrentModule = IRON
```

# Performance and caching

Compiling a design takes `aiecc` many seconds, and a launch takes
milliseconds or less. This page says what is compiled when, where it is kept,
and what a call costs besides its launch.
[What makes a launch fast or slow](@ref) has the general rules.

## What a call costs besides its launch

- **Loading another design** takes about 1.5 ms, longer than most products
  take. Launches that alternate between two designs pay that every time.
  `@fuse` around a whole function, programs of tile kernels, and shared
  designs ([`IRON.SharedDesign`](@ref), [`nt.design`](@ref)) avoid it.
- **Allocating an `NPUArray`** takes about as long as a launch takes for the
  megabyte it moves. Store into arrays that are made once (see
  [Storing into existing arrays](@ref)).
- **Keep and reuse large arrays.** IRON asks for large pages for arrays of 2 MiB
  and more, but the system gives small ones when free memory is scattered, and
  a launch on such an array can take much longer: a product of two 1024x1024
  `Int8` matrices took 250 µs instead of 180. IRON warns of the first such array, and
  [`IRON.part_in_large_pages`](@ref) says how much of an array is in large pages.
- **What crosses the array costs time.** A result that is converted to
  `BFloat16` in the cores is half the data of the `Float32` product.
- **The clock varies.** The driver scales the NPU's clock between about 1 and
  1.8 GHz, so timings vary with the load of the machine.

A launch returns before it ends (see [Launches do not wait](@ref)), so time
with `@elapsed IRON.@sync ...`. [`IRON.run_counts`](@ref) says what a part of
a program ran: the number of launches, how many of them loaded another design,
and the time in which launches that have ended were under way. What is left of
the wall time is the host's alone.

```julia
IRON.reset_run_counts!()
@elapsed IRON.@sync network!(a, x, p)
IRON.run_counts()   # (runs = 3, switches = 2, designs = 3, seconds = 0.0071, fallbacks = 0)
```

## The first call

The first launch of a kind compiles a design, which takes `aiecc` several
seconds, once for a machine. The first launch of a process also compiles the
Julia code that plans it. On the 8-core machine these were measured on, with
Julia 1.13, NNlib loaded and 2 threads:

| First call of a process | Design in the on-disk cache | Not in the cache |
|---|---|---|
| a product of 512 x 512 `BFloat16` matrices | 10.4 s | 14.4 s |
| the same with a bias and `relu` fused in | 11.8 s | 16.8 s |

The last column is a sum: the first call on the NPU with the design in the
cache, and the time that the build of the design added to the same call in a
process without the device.

Later calls in the process take far less: about 0.05 s for other sizes on a
design that the process has used, 1 to 1.5 s for sizes whose kernels the
process has not used yet, 1.5 to 6.5 s for another design from the cache, and 2
to 11 s more for one that has to be built.

Most products need no design of their own sizes. A design is compiled for
the tile kernels of a launch: the fused functions, the element types and the
sizes of the tiles, which many sizes of matrices have in common. The cores are
sent what differs with each launch, such as the number of tiles. A launch of
new sizes on kernels that are compiled only needs new instructions for the
transfers, which takes far less than a build. Some kernels are compiled for
the number of rows of the result: those whose tiles are whole columns of it,
with weights in parts or an array argument of the function, and the pass over
columns longer than a tile.

## The on-disk cache of designs

A compiled design is kept in Julia's on-disk object cache (the package
CompilerCaching), keyed on its MLIR, the flags and the toolchain artifacts.
Compiling the same design again, in this session or a later one, does not run
`aiecc`. `IRON.compile(program; cache = false)` compiles regardless.

| Variable | Effect |
|---|---|
| `JULIA_OBJCACHE=0` | turn the cache off: every design is built again |
| `JULIA_OBJCACHE_PATH` | the directory of the cache |
| `JULIA_OBJCACHE_CAPACITY` | its size in bytes, 512 MiB by default; the entries used least recently are dropped when it is full |

The size is shared with the compiled code that Julia itself keeps there. When
a write goes over it, a quarter of it is freed at once, so a session that
builds more designs than fit builds some of them again the next time: give
the cache more room then, or a directory of its own.

A design built with a toolchain that is not an artifact of the package
manager (a development override of `mlir_aie_jll`) has no content hash to be
kept under, and is built in every session.

## What a session keeps

A session keeps a plan for every kind of launch it has run: the design, open
on the device, and the buffers that operands and results are padded in. A
program that computes products of very many kinds can release all of that
with [`IRON.empty_plans!()`](@ref empty_plans!). The next launch of each kind
makes its plan again from the design on disk.

Redefining a function that is fused into a product compiles a new design for
it on the next call. Nothing has to be emptied by hand.

`aiecc` prints warnings with every build. IRON keeps them in the build's log
and shows them when a build fails, with `IRON.compile(program; verbose =
true)`, and at the debug level (`ENV["JULIA_DEBUG"] = "IRON"`). A build that
fails leaves its directory, with the log that the error names, until the
session ends.

## Where the measurements are

All times in this guide were measured in December 2026 on the NPU of a
Ryzen AI 7 PRO 360
(an NPU2, which XRT reports as "NPU Strix") with `mlir_aie_jll` 1.5 and
`AIE_LLVM_Toolchain_jll` 22.0, and they change with the version. They are with
the pages they belong to: [Measurements](@ref) of networks,
[Operands in lower precision](@ref),
[MNIST with LeNet-5 and an MLP](@ref) and [A character-level GPT](@ref).
