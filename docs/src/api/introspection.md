```@meta
CurrentModule = IRON
```

# Introspection

Printing what each step of the compilation makes of an expression or a design.
See [Looking at what is compiled](@ref) for an introduction.

## Collecting

```@docs
@device_code
device_code
DeviceCode
DesignCode
```

## The plan and the statements

```@docs
@device_code_plan
code_plan
@device_code_npu
code_npu
```

## The code of the kernels

```@docs
@device_code_lowered
code_lowered
@device_code_typed
code_typed
@device_code_warntype
code_warntype
@device_code_structured
code_structured
```

## The design and its instructions

```@docs
@device_code_mlir
code_mlir
@device_code_sequence
code_sequence
@device_code_insts
code_insts
```

## Core programs

```@docs
@device_code_llvm
code_llvm
@device_code_native
code_native
```
