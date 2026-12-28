```@meta
CurrentModule = IRON
```

# Fusion and the `npu` dialect

What `@fuse` builds on (`src/fuse`). [The `npu` dialect](@ref) is the reference of the IR.

## Lazy objects

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/macro.jl", "fuse/broadcast.jl", "fuse/operations/matmul.jl", "fuse/operations/columns.jl")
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

## Shared designs

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/shared.jl")
```

## Stages on tile kernels

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/templates.jl", "fuse/kernels.jl", "fuse/forms.jl", "fuse/planning.jl", "fuse/cost.jl", "fuse/choice.jl", "fuse/tile_launch.jl")
```

## Code of fused functions

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/lower.jl")
```
