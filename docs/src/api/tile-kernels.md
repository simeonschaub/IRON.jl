```@meta
CurrentModule = IRON
```

# [Tile kernels](@id api-tile-kernels)

Kernels over a grid of tiles. See [Tile kernels](@ref) in the guide for an introduction. What a
kernel is written with is in the module [`IRON.NPUTile`](@ref), which the guide uses as `nt`.

## Launching

```@docs
@npu
@tile
NPUTile
NPUTile.Constant
NPUTile.TileArray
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
NPUTile.rsqrt
```

`nt.Tile` is IRON's [`Tile`](@ref).

## Tile sizes and grids by default

```@docs
NPUTile.default_tiles
NPUTile.default_grid
```
