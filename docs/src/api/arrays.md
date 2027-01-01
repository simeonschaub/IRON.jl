```@meta
CurrentModule = IRON
```

# Arrays and products

Arrays on the device and what is computed on them. See
[Arrays and matrix products](@ref) and the pages after it for an introduction.

## Arrays

```@docs
NPUArray
Base.Array(::NPUArray)
Base.reshape(::NPUArray{T}, ::NTuple{N, Int}) where {T, N}
on_host
Base.unsafe_wrap(::Type{NPUArray}, ::Array{T, N}) where {T, N}
Base.unsafe_wrap(::Type{Array}, ::NPUArray)
aligned_array
synchronize
@sync
part_in_large_pages
```

## Matrix products

```@docs
Base.:*(::NPUArray{T, 2} where T, ::NPUArray{T, 2} where T)
mul!
MatMul
```

## Fusing

```@docs
@fuse
Fused
shift_round_saturate
Base.sum(::Union{IRON.ColumnReduction, MatMul, IRON.Unevaluated{<:Any, 2}})
Base.maximum(::Union{IRON.ColumnReduction, MatMul, IRON.Unevaluated{<:Any, 2}})
```

## Quantized and packed arrays

```@docs
QuantizedMatrix
Base.Array(::QuantizedMatrix)
PackedArray
pack
unpack
MXArray
```
