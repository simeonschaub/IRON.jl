```@meta
CurrentModule = IRON
```

# Kernels

What the function of a core is written with. See [Writing kernels](@ref) for an
introduction.

## Tiles and FIFO handles

```@docs
Tile
FifoHandle
acquire!
release!
KernelError
```

## Vectors

```@docs
Vec
vload
vstore!
vbroadcast
vconvert
vsrs
Base.:>>(::Vec{N, T}, ::Integer) where {N, T}
vfma
vwindow
vlt
vselect
vreinterpret
vreduce_add
reduce_lanes
Base.exp(::Vec{N, Float32}) where {N}
inverse_sqrt
Base.:*(::Vec{N, Float32}, ::Vec{N, Float32}) where {N}
```

## Small matrices

```@docs
Mat
vmatmul
vtranspose
```

## Element types in lower precision

```@docs
Packed
packed_size
MX
mx_size
vunpack
MicrofloatFormat
microfloat_format
mlir_eltype
```
