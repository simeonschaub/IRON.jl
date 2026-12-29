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
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/operation.jl"]
```

## Stages and their launches

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/stages.jl", "src/fuse/planner.jl", "src/fuse/products.jl"]
```

## The list of a call

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/transform.jl"]
```

## The pass

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/overlays.jl", "src/fuse/sites.jl", "src/fuse/stores.jl", "src/fuse/pass.jl", "src/fuse/checks.jl", "src/fuse/compile.jl", "src/fuse/program.jl", "src/fuse/folds.jl"]
```
