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

public Tile, TileArray, Constant, bid, num_blocks, num_tiles, load, store, eachtile, rsqrt

end # module NPUTile
