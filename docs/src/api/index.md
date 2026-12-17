```@meta
CurrentModule = IRON
```

# API reference

The public interface of IRON: the names it exports and those it marks `public`,
which are called with the module's name (`IRON.compile`). The pages group them
by what they are for:

- [Kernels](@ref): tiles, vectors and FIFO handles, which the code of a core
  is written with.
- [Designs](@ref): object FIFOs, workers and the runtime sequence, and compiling
  and running a design.
- [Arrays and products](@ref): `NPUArray`s, matrix products, `@fuse`, operands
  in lower precision.
- [Introspection](@ref): the `@device_code` macros and the `IRON.code_...`
  functions, which print what each step of the compilation makes.

Everything else is internal and is documented under
[Internals](@ref internals).

```@docs
IRON
```

## Index

```@index
Pages = ["kernels.md", "designs.md", "arrays.md", "introspection.md"]
```
