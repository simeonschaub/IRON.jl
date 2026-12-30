```@meta
CurrentModule = IRON
```

# Fusion and the `npu` dialect

What `@fuse` builds on (`src/fuse`). [The `npu` dialect](@ref) is the reference of the IR.

## Lazy objects

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/macro.jl", "src/fuse/broadcast.jl", "src/fuse/operations/matmul.jl", "src/fuse/operations/columns.jl"]
```

## The dialect

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/dialect.jl"]
```

## Recording and functions

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/record.jl", "src/fuse/epilogue.jl"]
```

## Runs and launches

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/launch.jl"]
```

## Shared designs

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/shared.jl"]
```

## Stages on tile kernels

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/templates.jl", "src/fuse/stage_choice.jl", "src/fuse/kernels.jl", "src/fuse/forms.jl", "src/fuse/planning.jl", "src/fuse/cost.jl", "src/fuse/choice.jl", "src/fuse/tile_launch.jl"]
```

## Code of fused functions

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/lower.jl"]
```
