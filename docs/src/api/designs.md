```@meta
CurrentModule = IRON
```

# Designs

Describing a design, compiling it and running it. See
[Designs on the whole array](@ref) for an introduction.

## Object FIFOs and workers

```@docs
AIEDevice
ObjectFifo
Endpoint
producer
consumer
Worker
```

## The runtime sequence

```@docs
Runtime
start!
link!
Base.fill!(::Any, ::Runtime, ::Endpoint, ::Integer)
drain!
await!
free!
Program
```

## Compiling and running

```@docs
generate_mlir
compile
CompiledProgram
run!
instructions
Sequence
close_design!
run_counts
reset_run_counts!
```

## Matrix products as designs

```@docs
matmul_program
matmul_transposed_program
```
