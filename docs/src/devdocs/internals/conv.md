```@meta
CurrentModule = IRON
```

# [Convolutions](@id internals-convolutions)

Lazy convolutions (`src/fuse/operations/conv.jl`) and their core programs (`src/nn`).

## Lazy objects

```@docs
NPUArray(::Union{IRON.Conv, IRON.Pooled})
```
```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("fuse/operations/conv.jl")
```

## Core programs

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("nn/kernels.jl")
```
