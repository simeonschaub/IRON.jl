```@meta
CurrentModule = IRON
```

# Matrix product plans and designs

Layouts, plans, designs and core programs of matrix products (`src/linalg`).

## Layouts and plans

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("linalg/plan.jl")
```

## Design programs

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("linalg/design.jl")
```

## Core programs

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("linalg/kernels.jl")
```

## Operands in chunks

```@autodocs
Modules = [IRON]
Public = false
Filter = Main.internal
Pages = Main.sources("linalg/quantized.jl")
```
