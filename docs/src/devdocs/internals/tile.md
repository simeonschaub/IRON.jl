```@meta
CurrentModule = IRON
```

# [Tile kernels](@id internals-tile-kernels)

A tile kernel is a Julia function that computes one point of a grid on one core:
it loads tiles of arrays in host memory, computes with them, and stores tiles.
`src/tile` has the language that it is written with, the module
[`IRON.NPUTile`](@ref) (`nt` for short), the analysis that says what a launch of
it moves between the host and the cores, and the compiler that makes the code of
a core from it. Nothing launches a kernel yet.

| step | file | from | to |
|:--|:--|:--|:--|
| arguments | `arguments.jl` (`flat_arguments`) | the arguments of a launch | arrays, numbers and constants, and the kernel as a function of those |
| inference | `analysis.jl` (`tile_kernel_ir`) | a Julia function and argument types | structured IR with calls of the tile intrinsics |
| conversion | `dialect.jl` (`convert_calls!`) | those calls | operations of the `nputile` dialect |
| index analysis | `analysis.jl` (`tile_kernel`) | the operands of loads and stores | affine indices |
| launch | `analysis.jl` (`plan_launch`), `overlaps.jl` | the sizes of the arrays and the grid | what every load and store moves, or an error if two grid points store the same element |
| core plan | `lower.jl` (`core_plan`) | the kernel's IR | where every tile is in a core, and the values a core is sent |
| core program | `lower.jl` (`tile_core`, `emit_tile_op!`) | the plan | the code of the core |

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

## The language and the dialect

```@autodocs
Modules = [IRON, IRON.NPUTile]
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
