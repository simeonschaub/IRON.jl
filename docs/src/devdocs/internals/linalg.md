```@meta
CurrentModule = IRON
```

# The product on the whole array

The design of an `Int8` product that is written by hand, and its core program
(`src/linalg`). The products of arrays and of `@fuse` are on tile kernels.

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("linalg/design.jl", "linalg/kernels.jl")
```
