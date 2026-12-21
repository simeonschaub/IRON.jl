```@meta
CurrentModule = IRON
```

# [Tile kernels](@id internals-tile-kernels)

How a tile kernel becomes the code of a core and the transfers of a launch
(`src/tile`). [The `nputile` dialect and its lowering](@ref) describes the
whole path.

## The language and the dialect

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = Main.internal
Pages = Main.sources("tile/language.jl", "tile/dialect.jl")
```

## The analysis of the indices

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = Main.internal
Pages = Main.sources("tile/analysis.jl")
```

## The grid of a launch

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = Main.internal
Pages = Main.sources("tile/grid.jl")
```

## The choice of tile sizes

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = Main.internal
Pages = Main.sources("tile/cost.jl", "tile/search.jl")
```

## The code of a core

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = Main.internal
Pages = Main.sources("tile/lower.jl")
```

## The design and the launch

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = Main.internal
Pages = Main.sources("tile/design.jl", "tile/launch.jl", "tile/library.jl", "tile/reflection.jl")
```
