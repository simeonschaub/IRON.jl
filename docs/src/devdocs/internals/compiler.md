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
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/compiler/compiler.jl", "src/compiler/interpreter.jl", "src/compiler/intrinsics.jl", "src/compiler/builder.jl", "src/compiler/pointers.jl", "src/device/intrinsics.jl"]
```

## Tiles, FIFO handles and vectors

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/device/tile.jl", "src/device/fifo.jl", "src/device/vec.jl", "src/device/elementwise.jl"]
```

## Microfloats, packed codes and MX blocks

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/device/microfloat.jl", "src/device/packed.jl", "src/device/unpack.jl", "src/device/mx.jl", "src/packed.jl", "src/mx.jl", "src/linalg/quantized.jl"]
```

## MLIR helpers

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/compiler/mlir/utils.jl"]
```
