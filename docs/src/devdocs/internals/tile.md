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
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) in (IRON, IRON.NPUTile)
Pages = ["src/tile/language.jl", "src/tile/windows.jl", "src/tile/reductions.jl", "src/tile/search.jl", "src/tile/quantized.jl", "src/tile/integers.jl", "src/tile/strips.jl", "src/tile/bfp16.jl", "src/tile/dialect.jl", "src/tile/broadcasts.jl"]
```

## The analysis of the indices

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) in (IRON, IRON.NPUTile)
Pages = ["src/tile/arguments.jl", "src/tile/analysis.jl", "src/tile/overlaps.jl", "src/tile/motion.jl", "src/tile/fills.jl"]
```

## The code of a core

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) in (IRON, IRON.NPUTile)
Pages = ["src/tile/lower.jl", "src/tile/conversions.jl", "src/tile/repeats.jl", "src/tile/unroll.jl", "src/tile/layouts.jl"]
```

## The design and the launch

```@autodocs
Modules = [IRON, IRON.NPUTile]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) in (IRON, IRON.NPUTile)
Pages = ["src/tile/sequence.jl", "src/tile/design.jl", "src/tile/launch.jl", "src/tile/library.jl", "src/tile/reflection.jl"]
```
