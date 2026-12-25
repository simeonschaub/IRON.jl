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
Pages = Main.sources("fuse/dialect.jl")
```

## Recording and functions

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

## Stages on tile kernels

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/tiles.jl")
```

## Code of fused functions

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/lower.jl")
```

## Operations, their stages and the pass over typed code

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/operation.jl", "fuse/stages.jl", "fuse/planner.jl", "fuse/products.jl", "fuse/transform.jl", "fuse/program.jl")
```
