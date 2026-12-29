```@meta
CurrentModule = IRON
```

# Kernel compiler

How the Julia function of a core becomes the body of an `aie.core`
(`src/compiler`), and the marker types and intrinsics that it is written with
(`src/device`).

## Compiling a kernel

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("compiler/compiler.jl", "compiler/interpreter.jl", "compiler/intrinsics.jl", "compiler/builder.jl", "compiler/pointers.jl", "compiler/blockfloat.jl", "device/intrinsics.jl")
```

## Tiles, FIFO handles and vectors

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("device/tile.jl", "device/fifo.jl", "device/vec.jl")
```

## Microfloats, packed codes and MX blocks

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("device/microfloat.jl", "device/packed.jl", "device/unpack.jl", "device/mx.jl", "packed.jl", "mx.jl", "quantized.jl", "bfp16.jl")
```

## MLIR helpers

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("compiler/mlir/utils.jl")
```
