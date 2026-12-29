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
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/compiler/compiler.jl", "src/compiler/interpreter.jl", "src/compiler/intrinsics.jl", "src/compiler/builder.jl", "src/compiler/pointers.jl", "src/compiler/bfp16.jl", "src/device/intrinsics.jl"]
```

## Tiles, FIFO handles and vectors

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/device/tile.jl", "src/device/fifo.jl", "src/device/vec.jl"]
```

## Microfloats, packed codes and MX blocks

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/device/microfloat.jl", "src/device/packed.jl", "src/device/unpack.jl", "src/device/mx.jl", "src/packed.jl", "src/mx.jl", "src/quantized.jl", "src/bfp16.jl"]
```

## MLIR helpers

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/compiler/mlir/utils.jl"]
```
