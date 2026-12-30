```@meta
CurrentModule = IRON
```

# The product on the whole array

The designs of matrix products ([`matmul_program`](@ref),
[`matmul_transposed_program`](@ref)) and their core programs (`src/linalg`).

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/linalg/design.jl", "src/linalg/kernels.jl"]
```
