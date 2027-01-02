```@meta
CurrentModule = IRON
```

# [Internals](@id internals)

The docstrings of everything that is not part of the public interface, by
subsystem.

- [Kernel compiler](@ref): from the Julia function of a core to MLIR, and the
  element types and intrinsics it knows.
- [Dataflow layer](@ref): from a `Program` to the `aie` dialect, and the access
  patterns of DMAs.
- [Tile kernels](@ref internals-tile-kernels): kernels over tiles of arrays, and
  what a launch of one moves.
- [Fusion](@ref): lazy products, fused functions, and the plans and launches of
  products.
- [The product on the whole array](@ref): the designs of matrix products and
  their core programs.
- [Convolutions](@ref internals-convolutions): lazy convolutions, their designs
  and their core programs.
- [Runtime and `aiecc` driver](@ref): arrays as buffers, launching, and the
  build.
