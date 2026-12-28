```@meta
CurrentModule = IRON
```

# [Convolutions](@id internals-convolutions)

Lazy convolutions (`src/nn/conv.jl`), their designs and plans, and their core
programs (`src/nn`).

## Lazy objects

```@docs
Base.copy(::IRON.Conv{S}) where {S}
```
```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("nn/conv.jl")
```

## Designs, plans and core programs

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("nn/design.jl", "nn/plan.jl", "nn/kernels.jl")
```
