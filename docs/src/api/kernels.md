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
Base.:>>(::Vec, ::Integer)
Base.:<<(::Vec, ::Integer)
vfma
vwindow
vlt
vselect
vreinterpret
vreduce_add
reduce_lanes
Base.exp(::Vec{N, Float32}) where {N}
Base.:*(::Vec{N, Float32}, ::Vec{N, Float32}) where {N}
Base.:/(::Vec{N, Float32}, ::Vec{N, Float32}) where {N}
Base.inv(::Vec{N, Float32}) where {N}
```

## Methods of Base functions for vectors

```@docs
Base.:-(::Vec{N, T}) where {N, T <: AbstractFloat}
Base.abs(::Vec{N, T}) where {N, T <: IRON.UnitFloat}
Base.copysign(::Vec{N, T}, ::Vec{N, T}) where {N, T <: IRON.UnitFloat}
Base.sign(::Vec{N, T}) where {N, T <: Signed}
Base.:<(::Vec{N, T}, ::Vec{N, T}) where {N, T}
Base.ifelse(::Vec{N, Bool}, ::Vec{N, T}, ::Vec{N, T}) where {N, T}
Base.isnan(::Vec{N, T}) where {N, T <: IRON.UnitFloat}
Base.clamp(::Vec, ::Any, ::Any)
Base.clamp(::Vec{N, S}, ::Type{T}) where {N, S <: Signed, T <: Signed}
Base.rem(::Vec{N, S}, ::Type{T}) where {N, S <: Integer, T <: Integer}
Base.abs2(::Vec)
Base.:^(::Vec, ::Integer)
Base.muladd(::Vec{N}, ::Union{Vec{N}, Number}, ::Union{Vec{N}, Number}) where {N}
Base.fma(::Vec{N}, ::Union{Vec{N}, Number}, ::Union{Vec{N}, Number}) where {N}
Base.evalpoly(::Vec{N, BFloat16}, ::Tuple{Float32, Float32, Vararg{Float32}}) where {N}
IRON.inverse_sqrt
Base.sqrt(::Vec{N, Float32}) where {N}
Base.round(::Vec{N, Float32}) where {N}
Base.floor(::Vec{N, Float32}) where {N}
Base.ceil(::Vec{N, Float32}) where {N}
Base.trunc(::Vec{N, Float32}) where {N}
Base.exp2(::Vec{N, Float32}) where {N}
Base.exp10(::Vec{N, Float32}) where {N}
Base.expm1(::Vec{N, Float32}) where {N}
Base.log(::Vec{N, Float32}) where {N}
Base.log2(::Vec{N, Float32}) where {N}
Base.log10(::Vec{N, Float32}) where {N}
Base.log1p(::Vec{N, Float32}) where {N}
Base.:^(::Vec{N, Float32}, ::Vec{N, Float32}) where {N}
Base.sin(::Vec{N, Float32}) where {N}
Base.cos(::Vec{N, Float32}) where {N}
Base.sincos(::Vec)
Base.tan(::Vec{N, Float32}) where {N}
Base.sinpi(::Vec{N, Float32}) where {N}
Base.cospi(::Vec{N, Float32}) where {N}
Base.atan(::Vec{N, Float32}) where {N}
Base.atan(::Vec{N, Float32}, ::Vec{N, Float32}) where {N}
Base.asin(::Vec{N, Float32}) where {N}
Base.acos(::Vec{N, Float32}) where {N}
Base.sinh(::Vec{N, Float32}) where {N}
Base.cosh(::Vec{N, Float32}) where {N}
Base.asinh(::Vec{N, Float32}) where {N}
Base.acosh(::Vec{N, Float32}) where {N}
Base.atanh(::Vec{N, Float32}) where {N}
Base.tanh(::Vec{N, Float32}) where {N}
Base.FastMath.tanh_fast(::Vec{N, Float32}) where {N}
IRON.logistic
IRON.erf
IRON.erfc
Base.FastMath.tanh_fast(::IRON.ShortLanes)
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
BFP16
mx_size
vunpack
MicrofloatFormat
microfloat_format
mlir_eltype
```
