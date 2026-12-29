```@meta
CurrentModule = IRON
```

# [Tile kernels](@id api-tile-kernels)

Kernels over a grid of tiles, launched with `@npu`. See [Tile kernels](@ref)
in the guide for an introduction.

The launches and what shows a launch are IRON's; what a kernel is written
with is in the module [`IRON.NPUTile`](@ref),
which the guide and the examples use as `nt`:

```julia
using IRON
import IRON.NPUTile as nt
```

## Launching

```@docs
@npu
@tile
NPUTile
NPUTile.Constant
NPUTile.TileArray
NPUTile.QuantizedTileArray
NPUTile.TransposedArray
NPUTile.QuantizedTile
NPUTile.BFP16TileArray
NPUTile.BFP16Tile
NPUTile.design
```

## In a kernel

```@docs
NPUTile.@compiler_options
NPUTile.bid
NPUTile.num_blocks
NPUTile.num_tiles
NPUTile.load
NPUTile.store
NPUTile.eachtile
NPUTile.PaddingMode
NPUTile.extract
NPUTile.insert
NPUTile.arange
NPUTile.muladd_rounded
NPUTile.rsqrt
Base.argmin(::Tile)
NPUTile.argmax_fast
NPUTile.bfp16
```

`nt.Tile` is IRON's [`Tile`](@ref).

## Tile sizes and grids by default

```@docs
NPUTile.default_tiles
NPUTile.default_grid
NPUTile.memory_tile_padding
NPUTile.candidate_tiles
```

## Library kernels

Dense layers, attention and layer normalization as tile kernels are in
`examples/tile_dense.jl` and `examples/tile_attention.jl`.

```@docs
NPUTile.conv!
```

## Reflection

```@docs
@device_code_tiles
@device_code_structured
@device_code_design
@device_code_sequence
NPUTile.report
NPUTile.candidates
program_memory
```
