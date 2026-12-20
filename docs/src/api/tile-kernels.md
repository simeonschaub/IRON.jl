```@meta
CurrentModule = IRON
```

# [Tile kernels](@id api-tile-kernels)

Kernels over a grid of tiles, launched with `@npu`. See [Tile kernels](@ref)
in the guide for an introduction.

## Launching

```@docs
@npu
@tile
Constant
TileArray
tile_design
```

## In a kernel

```@docs
bid
num_blocks
num_tiles
load
store
eachtile
subtile
reduce_rows
```

## Library kernels

```@docs
dense_columns!
dense!
dense_parts!
dense_columns_parts!
pack_dense
dense_rows
Biased
BiasedResidual
BiasedSums
plus_residual
normalized
layernorm!
attention!
attention_heads!
attention_cache
attention_block
remember!
cached
attend_block!
ATTENTION_HIDDEN
conv!
preferred_kernel
default_tiles
default_grid
```

## Reflection

```@docs
@device_code_tiles
@device_code_design
@device_code_sequence
tile_report
tile_candidates
candidate_tiles
program_memory
```
