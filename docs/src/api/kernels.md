```@meta
CurrentModule = IRON
```

# Kernels

What the function of a core is written with. See [Writing kernels](@ref) for an
introduction.

## Tiles and FIFO handles

```@docs
Tile
acquire!
release!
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
vwindow
vlt
vle
veq
vne
vselect
vreinterpret
Base.exp(::Vec{N, Float32}) where {N}
Base.:*(::Vec{N, Float32}, ::Vec{N, Float32}) where {N}
Base.:/(::Vec{N, Float32}, ::Vec{N, Float32}) where {N}
Base.inv(::Vec{N, Float32}) where {N}
```

## Methods of Base functions for vectors

```@docs
Base.:-(::Vec{N, T}) where {N, T <: AbstractFloat}
Base.abs(::Vec{N, T}) where {N, T <: Union{BFloat16, Float32}}
Base.copysign(::Vec{N, T}, ::Vec{N, T}) where {N, T <: Union{BFloat16, Float32}}
Base.sign(::Vec{N, T}) where {N, T <: Signed}
Base.:<(::Vec{N, T}, ::Vec{N, T}) where {N, T}
Base.ifelse(::Vec{N, Bool}, ::Vec{N, T}, ::Vec{N, T}) where {N, T}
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
Base.FastMath.tanh_fast(::IRON.ShortLanes)
Base.FastMath.exp2_fast(::IRON.ShortLanes)
Base.FastMath.exp_fast(::IRON.ShortLanes)
IRON.logistic
IRON.erf
IRON.erfc
```

## Small matrices

```@docs
Mat
vmatmul
vtranspose
Base.transpose(::Mat)
```

## Element types in lower precision

```@docs
Packed
packed_size
MX
mx_size
vunpack
```
