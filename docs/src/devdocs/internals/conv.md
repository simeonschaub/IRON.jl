```@meta
CurrentModule = IRON
```

# [Convolutions](@id internals-convolutions)

Lazy convolutions (`src/nn/conv.jl`), their designs and plans, and their core
programs (`src/nn`).

## Lazy objects

```@docs
Base.copy(::IRON.Conv{S}) where {S}
NPUArray(::Union{IRON.Conv, IRON.Pooled})
Base.Array(::Union{IRON.Conv, IRON.Pooled})
```
```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/nn/conv.jl"]
```

## Designs, plans and core programs

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/nn/design.jl", "src/nn/plan.jl", "src/nn/kernels.jl"]
```
