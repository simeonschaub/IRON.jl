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
Pages = Main.sources("tile/language.jl", "tile/windows.jl", "tile/reductions.jl", "tile/search.jl", "tile/quantized.jl", "tile/integers.jl", "tile/strips.jl", "tile/bfp16.jl", "tile/dialect.jl", "tile/broadcasts.jl")
```

## The analysis of the indices

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = Main.internal
Pages = Main.sources("tile/arguments.jl", "tile/analysis.jl", "tile/motion.jl", "tile/fills.jl")
```

## The code of a core

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = Main.internal
Pages = Main.sources("tile/lower.jl", "tile/conversions.jl", "tile/repeats.jl", "tile/unroll.jl", "tile/layouts.jl")
```

## The design and the launch

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = Main.internal
Pages = Main.sources("tile/sequence.jl", "tile/design.jl", "tile/launch.jl", "tile/library.jl", "tile/reflection.jl")
```
