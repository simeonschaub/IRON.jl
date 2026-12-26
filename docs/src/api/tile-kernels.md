```@meta
CurrentModule = IRON
```

# [Tile kernels](@id api-tile-kernels)

Kernels over a grid of tiles, launched with `@npu`. See [Tile kernels](@ref)
in the guide for an introduction.

The launches and what shows a launch are IRON's; what a kernel is written
with and the kernels of the library are in the module [`IRON.NPUTile`](@ref),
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
NPUTile.QuantizedTile
NPUTile.BFP16TileArray
NPUTile.BFP16Tile
NPUTile.design
```

## In a kernel

```@docs
NPUTile.bid
NPUTile.num_blocks
NPUTile.num_tiles
NPUTile.load
NPUTile.store
NPUTile.eachtile
NPUTile.PaddingMode
NPUTile.extract
NPUTile.insert
NPUTile.rsqrt
NPUTile.bfp16
```

`nt.Tile` is IRON's [`Tile`](@ref).

## Library kernels

```@docs
NPUTile.dense_columns!
NPUTile.dense!
NPUTile.dense_parts!
NPUTile.dense_columns_parts!
NPUTile.pack_dense
NPUTile.dense_rows
NPUTile.Biased
NPUTile.BiasedSums
NPUTile.plus_residual
NPUTile.normalized
NPUTile.layernorm!
NPUTile.attention!
NPUTile.attention_heads!
NPUTile.attention_cache
NPUTile.attention_block
NPUTile.remember!
NPUTile.cached
NPUTile.attend_block
NPUTile.attend_block!
NPUTile.ATTENTION_HIDDEN
NPUTile.conv!
NPUTile.preferred_kernel
NPUTile.default_tiles
NPUTile.default_grid
```

## Reflection

```@docs
@device_code_tiles
@device_code_structured
@device_code_design
@device_code_sequence
NPUTile.report
NPUTile.candidates
NPUTile.candidate_tiles
program_memory
```
