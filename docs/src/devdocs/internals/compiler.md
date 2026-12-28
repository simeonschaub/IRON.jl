```@meta
CurrentModule = IRON
```

# Kernel compiler

How the Julia function of a core becomes the body of an `aie.core`
(`src/compiler`), and the marker types and intrinsics that it is written with
(`src/device`).

A kernel is type-inferred like any Julia function.
[RegionIR](https://github.com/JuliaCompilers/RegionIR.jl) then recovers its
structured control flow, and IRON uses
[MLIR.jl](https://github.com/JuliaLabs/MLIR.jl) to emit `scf`, `arith`,
`memref` and `vector` operations into the body of the `aie.core`. `aiecc`
turns the `vector` operations of a core into instructions of the vector unit.

[`Tile`](@ref) and [`Vec`](@ref) are marker types that are never constructed:
they exist so that a kernel can be inferred against them. Their operations
have no Julia implementation, only a lowering to MLIR: `getindex` and
`setindex!` of a `Tile` become `memref.load` and `memref.store`, and the
operations of vectors are declared with [`@intrinsic`](@ref). These methods
are never inlined and hide their result from inference, which would otherwise
fold a load to a constant and remove the arithmetic that reads it.

## Compiling a kernel

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("compiler/compiler.jl", "compiler/interpreter.jl", "compiler/intrinsics.jl", "device/intrinsics.jl")
```

## Tiles, FIFO handles and vectors

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("device/tile.jl", "device/fifo.jl", "device/vec.jl", "device/elementwise.jl")
```

## Microfloats, packed codes and MX blocks

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("device/microfloat.jl", "device/packed.jl", "device/unpack.jl", "device/mx.jl", "packed.jl", "mx.jl", "linalg/quantized.jl")
```

## MLIR helpers

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("compiler/mlir/utils.jl")
```
