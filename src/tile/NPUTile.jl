"""
    IRON.NPUTile

What a tile kernel is written with. It is used under a short name, as
cuTile.jl is:

    import IRON.NPUTile as nt

    function copy_columns!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles))
        return nothing
    end

A tile kernel computes one point of a grid on one core. It is analyzed for the
types of its arguments by [`IRON.tile_kernel`](@ref), and for a launch on
arrays of given sizes by [`IRON.plan_launch`](@ref).
"""
module NPUTile

using ..IRON: IRON, IRONMethodTable, @intrinsic, KernelError, kernel_problem, BFloat16
using ..IRON: Vec, vload, vstore!, vbroadcast, tile_view, convert_elements, inverse_sqrt
import ..IRON: Tile

# The name that docstrings and messages have for this module, here and in IRON:
# a reference such as [`nt.load`](@ref) is resolved by it.
const nt = NPUTile

include("language.jl")

# --- what a launch asks of a kernel ------------------------------------------------------

"""
    nt.default_tiles(kernel, args...) -> Tuple

The tile sizes that [`@npu`](@ref IRON.@npu) and [`@tile`](@ref IRON.@tile) pass to `kernel` when it is called with
`args`, its arguments without the tile sizes. A kernel has none until a method
is defined for it, which takes exactly these arguments, as it does not apply to a call with tile sizes then:

    function scale!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles) .* 2.0f0)
        return nothing
    end
    # Whole columns, 16 of them.
    nt.default_tiles(::typeof(scale!), y, x) = (size(x, 1), 16)
    nt.default_grid(::typeof(scale!), y, x, tiles) = (cld(size(x, 2), tiles[][2]),)

    @npu scale!(y, x)    # as `@npu grid = (cld(N, 16),) scale!(y, x, nt.Constant((M, 16)))`
"""
function default_tiles end

"""
    nt.default_grid(kernel, args...) -> Dims

The grid that [`@npu`](@ref IRON.@npu) and [`@tile`](@ref IRON.@tile) launch `kernel` on when none is given. `args`
are all of its arguments, the tile sizes, an [`nt.Constant`](@ref), among
them. A kernel has none until a method is defined for it: see
[`nt.default_tiles`](@ref).
"""
function default_grid end

# Its method is in `launch.jl`.
function design end

public Tile, TileArray, Constant, bid, num_blocks, num_tiles, load, store, eachtile, rsqrt
public default_tiles, default_grid, design

end # module NPUTile
