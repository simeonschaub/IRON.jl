"""
    IRON.NPUTile

What a tile kernel is written with. It is used under a short name, as
cuTile.jl is:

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

using ..IRON: IRON, IRONMethodTable, @intrinsic, KernelError, kernel_problem, Vec, vload, vstore!, Cursor, cursor, stepped, vbroadcast, vreinterpret, vwindow, vshuffled, vzip, vzip_wide, vinterleave, vjoined, vhalf, vmatmul, vtranspose, vsrs, vups, Mat, convert_elements, reduce_lanes, inverse_sqrt, shift_round_saturate
import ..IRON: Tile
using ..IRON: BFloat16, UNIT_LANES, Packed, MX, MX_BLOCK, MX_SUPERBLOCK, code_bits, codes_per_unit, microfloat_format, mx_format, mx_group_blocks, vunpack
using LinearAlgebra: LinearAlgebra, mul!

# The name that docstrings and messages have for this module, here and in IRON:
# a reference such as [`nt.load`](@ref) is resolved by it.
const nt = NPUTile

include("language.jl")
include("windows.jl")
include("reductions.jl")
include("search.jl")
include("quantized.jl")
include("integers.jl")
include("strips.jl")
include("bfp16.jl")

# The transpose of a tile of `Int8` is not computed where it is the first factor of a product
# (see `TransposedTile`). Anywhere else it is the tile that `permutedims` makes.
@inline Base.permutedims(t::TransposedTile) = t.tile
@inline Base.Broadcast.broadcastable(t::TransposedTile) = transposed_tile(t.tile)
@inline store(a::TileArray, index, t::TransposedTile; options...) = store(a, index, transposed_tile(t.tile); options...)
@inline store(v::TiledView, index, t::TransposedTile; options...) = store(v, index, transposed_tile(t.tile); options...)

# --- what a kernel asks of the compiler ---------------------------------------------------

# The options of `nt.@compiler_options`, with the types of their values and what they are without it.
Base.@kwdef struct KernelOptions
    unroll::Bool = false
end

"""
    nt.@compiler_options key = value...

In the body of a tile kernel: how the code of this kernel is compiled. The values are written as
they are, not computed. It does not hold for other kernels of the same launch, and in a function
that a kernel calls it has no effect.

- `unroll = true`: loops over tiles compute up to four vectors in an iteration, with the same
  results. This pays off for transposes, which take fewer cycles. The code gets longer, and most
  other loops slower. Code that does not fit a core with it is compiled without it.

      function transpose_tiles!(y, x, tiles)
          nt.@compiler_options unroll = true
          j = nt.bid(1)
          nt.store(y, (j, 1), transpose(nt.load(x, (1, j), tiles)))
          return nothing
      end
"""
macro compiler_options(options...)
    known = "it takes " * join(("`$k = ...` with a `$T`" for (k, T) in zip(fieldnames(KernelOptions), fieldtypes(KernelOptions))), ", ")
    isempty(options) && throw(ArgumentError("`nt.@compiler_options` is given no option: $known"))
    for o in options
        (Meta.isexpr(o, :(=), 2) && o.args[1] in fieldnames(KernelOptions) && o.args[2] isa fieldtype(KernelOptions, o.args[1])) ||
            throw(ArgumentError("`nt.@compiler_options` is given `$o`: $known"))
    end
    return Expr(:block, (Expr(:meta, :IRON, o.args...) for o in options)...)
end

# --- what a launch asks of a kernel, and what it shows ------------------------------------
#
# The functions here have their methods where the compiler is (`launch.jl`,
# `reflection.jl`), and a kernel adds its own to `default_tiles` and `default_grid`.

"""
    nt.default_tiles(kernel, args...) -> Tuple

The tile sizes that `@npu` and `@tile` pass to `kernel` when it is called with
`args`, its arguments without the tile sizes. A kernel has none until a method
is defined for it:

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

The grid that `@npu` and `@tile` launch `kernel` on when none is given. `args`
are all of its arguments, the tile sizes, an [`nt.Constant`](@ref), among
them. A kernel has none until a method is defined for it: see
[`nt.default_tiles`](@ref).
"""
function default_grid end

"""
    nt.memory_tile_padding(kernel) -> Bool

Whether the memory tiles of the NPU may add the rows that a tile of `kernel` has
and its array does not, instead of the host, which copies the whole array with
its padding for that. It is `false` until a method is defined for a kernel:

    nt.memory_tile_padding(::typeof(convolved!)) = true

It is made for kernels that load small arrays, such as an image, in one tile
that is larger. The number of rows of the array becomes a part of the design, so
a launch with another number of rows builds another one.

The memory tiles add zeros behind the rows of a load, and leave out those rows of
a store. The host pads instead, as it does for a kernel without this method, if

- a tile does not start at the first row, or tiles on the same stream have other
  numbers of rows, or their arrays have;
- a load has another `padding_mode` than zeros, or an `edge` other than `:pad`;
- the columns of the array or of the tile are not whole words of 32 bits, more
  than 63 words of zeros are missing, or a column has more than 1023 words;
- a kernel of the same launch has no such method: a program of several stages
  needs one for each;
- the launch is given a design made by [`nt.design`](@ref);
- the memory tiles put tiles in another order, as for products of `Int8` and for a
  grid over rows and columns.

[`nt.report`](@ref) says for every load and store which of the two happens, and why
the host pads.
"""
memory_tile_padding(kernel) = false

"""
    nt.candidate_tiles(kernel, args...) -> Vector

The tile sizes that [`nt.candidates`](@ref) tries for `kernel` with `args`, its
arguments without the tile sizes, when it is given none: the one to prefer
first. A kernel has none until a method is defined for it:

    nt.candidate_tiles(::typeof(scale!), y, x) = [(size(x, 1), columns) for columns in (16, 8, 4)]
"""
function candidate_tiles end

function candidates end
function design end
function report end

public Tile, TileArray, TransposedArray, QuantizedTileArray, QuantizedTile, BFP16TileArray, BFP16Tile, Constant, PaddingMode, bid, num_blocks, num_tiles, load, store, eachtile, extract, insert, arange, muladd_rounded, rsqrt, bfp16
public argmin_fast, argmax_fast, findmin_fast, findmax_fast
public @compiler_options, default_tiles, default_grid, memory_tile_padding, candidate_tiles, candidates, design, report

end # module NPUTile
