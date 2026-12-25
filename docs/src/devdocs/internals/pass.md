```@meta
CurrentModule = IRON
```

# The pass of `@fuse` over typed code

What `@fuse` does with a function when `IRON.FUSE_PASS` is on: the typed code
of the function is rewritten once, the stages it finds are written to a list
while the function runs, and a list becomes launches of tile kernels. The
queue of lazy objects that it replaces is on the page of
[fusion](fusion.md).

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
Pages = Main.sources("fuse/program.jl")
```
