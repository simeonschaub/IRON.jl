```@meta
CurrentModule = IRON
```

# [Convolutions](@id internals-convolutions)

Lazy convolutions (`src/fuse/operations/conv.jl`) and the tile kernels that compute them (`src/fuse/operations/conv_tiles.jl`).

## Lazy objects

```@docs
NPUArray(::Union{IRON.Conv, IRON.Pooled})
```
```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/operations/conv.jl"]
```

## Convolutions as products of tiles

A convolution under `@fuse` is a tile kernel with one product: a row of its left factor has the
elements of the image that the kernels of the convolution meet at one position of the result.

The planner makes the kernel in three steps (`fused_convolution` in `src/fuse/choice.jl`):

1. [`conv_forms`](@ref) lists the tiles and grids whose sizes fit a core's memory: whole images,
   in blocks of rows of the result; parts of the channels of an image; several small images.
   Only where none of these has a call, it lists those that load an image in strips, one for
   each block of rows of the result.
2. [`conv_time`](@ref) estimates what a launch takes with each.
3. The first by that estimate whose kernel compiles, with the function of the stage, and
   whose code fits a core is the call.

Where the copies of the parts of an image are in short loops, the kernel is the same with several
vectors in an iteration (`fused_conv_short_copies!`, chosen by `copies_in_short_loops`).

The rows of a product are whole vectors, 16 positions, so a tile often has more rows and columns
than an image or a result. A memory tile can add zeros to rows and cut them, where the convolution
is alone in its launch. In a launch with other stages the core does it, or else the host
copies the arrays. A transfer moves words of 4 bytes, two elements of `BFloat16`: an image or a result
that is not whole words in one piece is loaded or stored with more rows than it has.

```@autodocs
Modules = [IRON]
Public = false
Filter = x -> !(x isa Union{Function, Type}) || parentmodule(x) === IRON
Pages = ["src/fuse/operations/conv_tiles.jl"]
```
