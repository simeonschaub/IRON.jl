```@meta
CurrentModule = IRON
```

# Runtime and `aiecc` driver

Arrays as XRT buffers, the build of a design and launching it (`src/array.jl`,
`src/runtime.jl`, `src/compiler/aiecc.jl`).

## Arrays and launches

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/array.jl", "src/runtime.jl"]
```

## The `aiecc` driver

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/compiler/aiecc.jl"]
```
