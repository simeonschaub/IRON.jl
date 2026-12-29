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

## Convolutions as products of tiles

A convolution under `@fuse` is a tile kernel with one product: a row of its left factor has the
elements of the image that the kernels of the convolution meet at one position of the result.

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/operations/conv_tiles.jl"]
```

## Core programs

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/nn/kernels.jl"]
```
