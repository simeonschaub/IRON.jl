```@meta
CurrentModule = IRON
```

# Runtime and `aiecc` driver

Arrays as XRT buffers, the build of a design, launching it and the streams of
launches (`src/array.jl`, `src/runtime.jl`, `src/stream.jl`,
`src/compiler/aiecc.jl`), and the tables that a session fills (`src/cache.jl`).

## Arrays and launches

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/array.jl", "src/runtime.jl"]
```

## Tables of a session

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/cache.jl"]
```

## Streams of launches

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/stream.jl"]
```

## The `aiecc` driver

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/compiler/aiecc.jl"]
```
