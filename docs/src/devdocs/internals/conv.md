```@meta
CurrentModule = IRON
```

# [Convolutions](@id internals-convolutions)

Lazy convolutions, their layout, design and core programs (`src/nn`).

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

## Layouts and plans

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("nn/plan.jl")
```

## Design programs

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("nn/design.jl")
```

## Core programs

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("nn/kernels.jl")
```
