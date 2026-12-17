```@meta
CurrentModule = IRON
```

# [Internals](@id internals)

The docstrings of everything that is not part of the public interface, by
subsystem. [From `@fuse` to a launch](@ref) says how the subsystems work
together.

- [Kernel compiler](@ref): from the Julia function of a core to MLIR, and the
  element types and intrinsics it knows.
- [Dataflow layer](@ref): from a `Program` to the `aie` dialect, and the access
  patterns of DMAs.
- [Fusion and the `npu` dialect](@ref): lazy objects, recording, the IR of a
  run, and the code of fused functions.
- [Matrix product plans and designs](@ref): layouts, the designs of matrix
  products and their core programs.
- [Convolutions](@ref internals-convolutions): the same for convolutions.
- [Runtime and `aiecc` driver](@ref): arrays as buffers, launching, and the
  build.
- [Introspection](@ref internals-introspection): collecting what an expression
  launches, and the tools that print each step.
