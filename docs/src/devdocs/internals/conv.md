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
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/operations/conv.jl"]
```

## Core programs

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/nn/kernels.jl"]
```
