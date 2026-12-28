```@meta
CurrentModule = IRON
```

# API reference

The public interface of IRON: the names it exports and those it marks `public`,
which are called with the module's name (`IRON.compile`). The pages group them
by what they are for:

- [Arrays and products](@ref): `NPUArray`s, matrix products, `@fuse`, operands
  in lower precision.
- [Tile kernels](@ref api-tile-kernels): kernels over a grid of tiles, `@npu`,
  tile sizes and grids by default.
- [Kernels](@ref) and [Designs](@ref): the low level. Tiles, vectors and FIFO
  handles, which the code of a core is written with; object FIFOs, workers
  and the runtime sequence; compiling and running a design.

Everything else is internal and is documented under
[Internals](@ref internals).

```@docs
IRON
```

## Index

```@index
Pages = ["arrays.md", "tile-kernels.md", "kernels.md", "designs.md"]
```
