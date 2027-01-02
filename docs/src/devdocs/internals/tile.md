```@meta
CurrentModule = IRON
```

# [Tile kernels](@id internals-tile-kernels)

A tile kernel is a Julia function that computes one point of a grid on one core:
it loads tiles of arrays in host memory, computes with them, and stores tiles.
`src/tile` has the language that it is written with, the module
[`IRON.NPUTile`](@ref) (`nt` for short), and the analysis that says what a launch
of it moves between the host and the cores. No code of a core is made of it yet.

| step | file | from | to |
|:--|:--|:--|:--|
| arguments | `arguments.jl` (`flat_arguments`) | the arguments of a launch | arrays, numbers and constants, and the kernel as a function of those |
| inference | `analysis.jl` (`tile_kernel_ir`) | a Julia function and argument types | structured IR with calls of the tile intrinsics |
| conversion | `dialect.jl` (`convert_calls!`) | those calls | operations of the `nputile` dialect |
| index analysis | `analysis.jl` (`tile_kernel`) | the operands of loads and stores | affine indices |
| launch | `analysis.jl` (`plan_launch`), `overlaps.jl` | the sizes of the arrays and the grid | what every load and store moves, or an error if two grid points store the same element |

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
