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

### Lock instructions that are too close

Peano sometimes places two lock instructions of a core so close to each other
that the second one doesn't wait for its data. IRON looks for such pairs in the
assembly of every new design, and builds a design that has one again with other
flags (`src/compiler/locks.jl`).

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/compiler/locks.jl"]
```

### Instructions under the wrong mode

Registers of the vector unit say if a narrowing shift reads accumulator lanes of
32 or of 64 bits. Peano writes them before each such instruction, but where a
loop body narrows in both ways it can order the instructions of overlapping
iterations so that one runs under the mode of the other. IRON follows the mode
through the assembly of every new design, and builds a design in which an
instruction doesn't find its mode again with other flags
(`src/compiler/modes.jl`).

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/compiler/modes.jl"]
```
