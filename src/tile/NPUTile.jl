"""
    IRON.NPUTile

What a tile kernel is written with, and the tile kernels of the library. It is
used under a short name, as cuTile.jl is:

    import IRON.NPUTile as nt

    function scale!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles) .* 2.0f0)
        return nothing
    end

    @npu grid = (cld(size(x, 2), 16),) scale!(y, x, nt.Constant((64, 16)))

The launches, [`@npu`](@ref IRON.@npu) and [`@tile`](@ref IRON.@tile), are IRON's.
"""
module NPUTile

using ..IRON: IRON, IRONMethodTable, @intrinsic, KernelError, kernel_problem, Vec, vload, vstore!, Cursor, cursor, stepped, vbroadcast, vwindow, vshuffled, vzip, vinterleave, vjoined, vhalf, vmatmul, vtranspose, Mat, convert_elements, reduce_lanes, mac_columns!, inverse_sqrt
import ..IRON: Tile
using ..IRON: BFloat16, UNIT_LANES, decode_tile!
using LinearAlgebra: LinearAlgebra, mul!

# The name that docstrings and messages have for this module, here and in IRON:
# a reference such as [`nt.load`](@ref) is resolved by it.
const nt = NPUTile

include("language.jl")
include("windows.jl")
include("search.jl")
include("quantized.jl")
include("integers.jl")
include("strips.jl")

# The transpose of a tile of `Int8` is not computed where it is the first factor of a product
# (see `TransposedTile`). Anywhere else it is the tile that `permutedims` makes.
@inline Base.permutedims(t::TransposedTile) = t.tile
@inline Base.Broadcast.broadcastable(t::TransposedTile) = transposed_tile(t.tile)
@inline store(a::TileArray, index, t::TransposedTile; options...) = store(a, index, transposed_tile(t.tile); options...)
@inline store(v::TiledView, index, t::TransposedTile; options...) = store(v, index, transposed_tile(t.tile); options...)

# --- what a launch asks of a kernel, and what it shows ------------------------------------
#
# The functions here have their methods where the compiler is (`launch.jl`,
# `reflection.jl`) and, for the kernels of the library, in `library.jl`.

"""
    nt.default_tiles(kernel, args...) -> Tuple

The tile sizes that `@npu` and `@tile` pass to the library kernel `kernel`
called with `args`, without its last argument: the first of
[`nt.candidates`](@ref).
"""
function default_tiles end

"""
    nt.default_grid(kernel, args...) -> Dims

The grid that `@npu` and `@tile` launch the library kernel `kernel` on when
none is given. `args` are all of its arguments, the tile sizes, an
[`nt.Constant`](@ref), among them.
"""
function default_grid end

"""
    nt.preferred_kernel(kernel, args...) -> kernel

The library kernel that `@npu` and `@tile` launch for `kernel` with `args`
where no grid is given: `kernel`, or one that computes the same on another
grid and is faster for these arguments. `args` are as the call has them, with
or without the tile sizes.
"""
preferred_kernel(f, args...) = f

"""
    nt.candidate_tiles(kernel, args...) -> Vector

The tile sizes that [`nt.candidates`](@ref) tries for the library kernel
`kernel` with `args`, the preferred first.
"""
function candidate_tiles end

function candidates end
function design end
function report end

public Tile, TileArray, QuantizedTileArray, QuantizedTile, Constant, PaddingMode, bid, num_blocks, num_tiles, load, store, eachtile, extract, insert, rsqrt
public default_tiles, default_grid, preferred_kernel, candidate_tiles, candidates, design, report

end # module NPUTile
