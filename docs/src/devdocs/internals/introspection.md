```@meta
CurrentModule = IRON
```

# [Introspection](@id internals-introspection)

What the `@device_code` macros and the `IRON.code_...` functions are built on
(`src/reflection`). [Looking at what is compiled](@ref) introduces the tools
and the [API reference](@ref Introspection) lists them.

An expression is collected through the scoped value `CAPTURE`:
`run_statements!`, `compile` and `run!` read it, and note what they do in its
[`DeviceCode`](@ref) if it is set. A launch is noted as its statements, its
`Launch` and the plan it ran with, which is all that the tools need: every
form up to the MLIR is made again from the `Program` that the plan's design
keeps, and the LLVM IR and the assembly come from a build of that program
outside the cache ([`build!`](@ref)).

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("reflection/capture.jl", "reflection/designs.jl", "reflection/instructions.jl", "reflection/tools.jl", "reflection/macros.jl")
```
