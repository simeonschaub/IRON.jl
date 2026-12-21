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

using ..IRON: IRON, IRONMethodTable, @intrinsic, KernelError, kernel_problem, Vec, vload, vstore!, vmove!, vbroadcast, convert_elements, reduce_lanes, mac_columns!, inverse_sqrt
import ..IRON: Tile
using ..IRON: BFloat16
using LinearAlgebra: LinearAlgebra, mul!

# The name that docstrings and messages have for this module, here and in IRON:
# a reference such as [`nt.load`](@ref) is resolved by it.
const nt = NPUTile

include("language.jl")

# --- what a launch asks of a kernel, and what it shows ------------------------------------
#
# The functions here have their methods where the compiler is (`launch.jl`,
# `reflection.jl`) and, for the kernels of the library, in `library.jl`.

"""
    nt.Search(; fields...)

The tile sizes of a kernel, to be chosen at the launch: passed to a kernel in
the place of the [`nt.Constant`](@ref) of its tile sizes, it gives the kernel
the tuple of its fields, in their order, for which a launch is estimated to
take the least time. A field is a number, which it is in every candidate; a
collection of numbers to choose from; or `:`, the powers of two from 1 to 256.

    @npu my_kernel(y, x, nt.Search(tm = (32, 64), tn = :, K = size(x, 1)))

The candidates are walked upward along each field, and a candidate that does
not fit a core rules out those that are as large or larger in every field.
The choice is made once for a kernel, the sizes and element types of its
arrays, its other constants, the space and, for an integer argument that the
trips of a loop depend on, the power of two it is rounded up to; it is kept
on disk. The other integer arguments are not part of it: a launch with other
values of them takes the tiles chosen for the first.
"""
struct Search{F <: NamedTuple}
    fields::F
end
Search(; fields...) = Search(values(fields))

"""
    nt.search(kernel, args...) -> nt.Search

The tile sizes that `@npu` and `@tile` choose among for the library kernel
`kernel` called with `args`, without its last argument.
"""
function search end

# The kernels that compute what `kernel` does, on another grid, of which a
# launch without a grid takes the one estimated to be fastest; `kernel` among them.
alternatives(kernel) = (kernel,)
# The same for a call with its tile sizes given.
alternatives_given(kernel) = (kernel,)

function candidates end
function design end
function report end

public Tile, TileArray, Constant, Search, PaddingMode, bid, num_blocks, num_tiles, load, store, eachtile, subtile, rsqrt
public search, candidates, design, report

end # module NPUTile
