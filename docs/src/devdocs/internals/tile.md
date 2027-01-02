```@meta
CurrentModule = IRON
```

# [Tile kernels](@id internals-tile-kernels)

A tile kernel is a Julia function that computes one point of a grid on one core:
it loads tiles of arrays in host memory, computes with them, and stores tiles.
`src/tile` has the language that it is written with, the module
[`IRON.NPUTile`](@ref) (`nt` for short), the analysis that says what a launch of
it moves between the host and the cores, and the compiler that makes the code of
a core from it. [`@npu`](@ref) launches a kernel.

| step | file | from | to |
|:--|:--|:--|:--|
| arguments | `arguments.jl` (`flat_arguments`) | the arguments of a launch | arrays, numbers and constants, and the kernel as a function of those |
| inference | `analysis.jl` (`tile_kernel_ir`) | a Julia function and argument types | structured IR with calls of the tile intrinsics |
| conversion | `dialect.jl` (`convert_calls!`) | those calls | operations of the `nputile` dialect |
| index analysis | `analysis.jl` (`tile_kernel`) | the operands of loads and stores | affine indices |
| launch | `analysis.jl` (`plan_launch`), `overlaps.jl` | the sizes of the arrays and the grid | what every load and store moves, or an error if two grid points store the same element |
| core plan | `lower.jl` (`core_plan`) | the kernel's IR | where every tile is in a core, and the values a core is sent |
| core program | `lower.jl` (`tile_core`, `emit_tile_op!`) | the plan | the code of the core |
| design | `design.jl` (`TileDesign`, `canonical_program`) | the analyzed kernels | the program of the whole array |
| sequence | `design.jl` (`launch_program`) | the plans of a launch | the header of every core and the transfers of host memory |

A core cannot ask for data: the transfers of a launch are fixed before it
starts. So the index of a load or store is an [`Affine`](@ref), a sum of constant
multiples of the grid point's coordinates (`GridAxis`), of the counters of the
`for` loops around it (`LoopCounter`), and of numbers that the host can compute
when the launch starts (`LaunchValue`): integer arguments, sizes, the extents of
the grid, and arithmetic and conditions on those. Anything else is an error with
its line in the kernel, and all errors of a kernel are thrown together.

In the plan of a launch, `t1` is the counter of loop 1 from 0, and a load that is
shared along a grid axis is the same tile for all points along it, so that one
transfer can serve them. An array that is padded has the size printed at every load
and store of it, which holds all of their tiles whole.

```@example
using IRON
import IRON.NPUTile as nt

function copy_blocks!(y, x, tiles)
    j = nt.bid(1)
    for i in 1:nt.num_tiles(x, 1, tiles)
        nt.store(y, (i, j), nt.load(x, (i, j), tiles))
    end
    return nothing
end

matrix = nt.TileArray{Float32, 2}
kernel = IRON.tile_kernel(copy_blocks!, Tuple{matrix, matrix, typeof(nt.Constant((64, 16)))})
IRON.plan_launch(kernel; sizes = [(200, 128), (200, 128)], grid = (8,))
```

## The code of a core

A core has up to three streams: the tiles of its own grid points, the tiles that all
four cores of its column are sent, which do not depend on `nt.bid(1)`, and the tiles
that it stores. [`IRON.core_plan`](@ref) gives every tile of the kernel a place. A
loaded tile is used in the object of its stream if nothing else is loaded from that
stream before its last use, and a result is computed in the object that is sent if
nothing else is stored in between. Other tiles are in buffers of the core, which
tiles that are not in use at once share.

The program of a core is [`IRON.tile_core`](@ref). It reads the header of a stage from
its own stream: which kernel to run, the number of rounds, the grid point of the first
round and the step to the next, and the values of the kernel that the host knows when a
launch starts, such as the iterations of a loop over an array. So one program serves
arrays of all sizes. In each round the core acquires, copies and releases objects where
the kernel has its loads and stores (`emit_tile_op!`). The rest of the kernel is compiled
as any code of a core is.

A broadcast over tiles is one loop over vectors of 16, 32 or 64 elements, as many as
fill a register with the widest element type in it.

## The design and the sequence

An [`IRON.TileDesign`](@ref) runs one or more kernels on all 32 cores. The host sends each of
the eight columns the tiles of its cores' own grid points, which the memory tile deals to
the four cores, and the tiles that they share, which the memory tile passes to all four. The
results of the four cores are joined on their way back. The grid is dealt to the columns in
rounds of four points, one for each core.

The design does not depend on the sizes of the arrays or the grid. What does is in the runtime
sequence of a launch, which [`IRON.launch_program`](@ref) makes. For each stage and column it
sends the headers and then the tiles, in the order in which the kernel loads and stores them.
A loop around a single load or store is a dimension of one transfer where the hardware
has enough of them. Otherwise each tile is a piece of its own, and a column has at most 16 pieces in a
stage, its headers included. A tile that is smaller than the objects of its stream is filled up:
with the elements after it in the same piece, or with a piece of the header buffer for each core.

A launch comes from [`@npu`](@ref) as a [`IRON.TileCall`](@ref) for each stage
(`launch.jl`). [`IRON.launch_tiles`](@ref) finds the kernels of the calls, the design that runs them
and the instructions of the launch, each of which is made once. The `Float32` arguments of
a kernel are written into the headers before each run, so a launch is the same for all of their values.

## The language and the dialect

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) in (IRON, IRON.NPUTile)
Pages = ["src/tile/NPUTile.jl", "src/tile/language.jl", "src/tile/dialect.jl"]
```

## The arguments and the analysis of the indices

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/tile/arguments.jl", "src/tile/analysis.jl", "src/tile/overlaps.jl"]
```

## The code of a core, by function

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/tile/lower.jl"]
```

## The design and the launch, by function

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/tile/design.jl", "src/tile/launch.jl"]
```
