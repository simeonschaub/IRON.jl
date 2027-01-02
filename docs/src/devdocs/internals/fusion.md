```@meta
CurrentModule = IRON
```

# Fusion

What `@fuse` builds on: lazy products and the functions fused into them
(`src/linalg/fusion.jl`), and the plans and launches of products
(`src/linalg/plan.jl`).

## Lazy products and fused functions

```@docs
Base.copy(::MatMul{S}) where {S}
NPUArray(::MatMul)
Base.Array(::MatMul)
```
```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/linalg/fusion.jl"]
```

## Plans and launches

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/linalg/plan.jl"]
```
