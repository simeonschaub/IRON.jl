```@meta
CurrentModule = IRON
```

# The pass of `@fuse` over typed code

What `@fuse` does with a function: the typed code of the function is rewritten
once, the stages it finds are written to a list while the function runs, and
a list becomes launches of tile kernels. The lazy objects that are the
expressions of the stages are on the page of [fusion](fusion.md).

## Operations

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/operation.jl")
```

## Stages and their launches

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/stages.jl", "fuse/planner.jl", "fuse/products.jl")
```

## The list of a call

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/transform.jl")
```

## The pass

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/overlays.jl", "fuse/sites.jl", "fuse/stores.jl", "fuse/pass.jl", "fuse/checks.jl", "fuse/compile.jl", "fuse/program.jl", "fuse/folds.jl")
```
