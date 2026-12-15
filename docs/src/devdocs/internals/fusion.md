```@meta
CurrentModule = IRON
```

# Fusion and the `npu` dialect

What `@fuse` builds on (`src/fuse` and the lazy objects of
`src/linalg/fusion.jl`). [The `npu` dialect](@ref) is the reference of the IR.

## Lazy objects

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("linalg/fusion.jl")
```

## The dialect

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/dialect.jl", "fuse/regionir.jl")
```

## Recording and functions

```@docs
Epilogue
```
```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/record.jl", "fuse/epilogue.jl")
```

## Runs and launches

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/launch.jl")
```

## Code of fused functions

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/lower.jl")
```
