```@meta
CurrentModule = IRON
```

# Operands in lower precision

The NPU multiplies `BFloat16` and `Int8`. This page is about operands that
are stored in fewer bits than `BFloat16`: microfloats of a byte, packed 6-bit
and 4-bit codes, and MX blocks. The cores decode them to `BFloat16` as they
compute. What you gain is that a quarter to a half of the bytes are stored
and sent. For networks of `Int8` matrices see
[Quantized networks on `Int8`](@ref).

## In matrix products

A matrix in any of these formats multiplies with `BFloat16` matrices and with
other such matrices, as either operand of `*`, `mul!` and the products under
`@fuse`:

```julia
using IRON, BFloat16s, Microfloats
using NNlib: relu

W = randn(Float32, 512, 784)
x = NPUArray(BFloat16.(randn(Float32, 784, 1024)))
b = NPUArray(BFloat16.(randn(Float32, 512)))

W8 = NPUArray(Float8_E4M3FN.(W))                  # a byte per weight
W4 = QuantizedMatrix{Packed{Float4_E2M1FN}}(W)    # packed codes, 4 bits per weight
Wm = QuantizedMatrix{MX{Float6_E2M3FN}}(W)        # MX blocks: 6 bits, and a scale per 32
Wi = QuantizedMatrix{MX{Int8}}(W)                 # MXINT8

C = W4 * x                                        # NPUArray{Float32}
@fuse h = BFloat16.(relu.(Wm * x .+ b))
Array(Wm)                                         # the values it holds, 512 x 784
```

Everything in [`@fuse` and networks](@ref) applies: the result is `Float32`,
fused functions and `softmax` work, and the products of an `@fuse` expression
share a launch if their operands are stored the same way.

A microfloat that fills a byte is an ordinary `NPUArray` of any size. Packed
codes and MX blocks come in groups that an array of single elements cannot
hold, so they are stored in a [`QuantizedMatrix`](@ref), which accepts any
size and pads with zeros. Three things to know:

- The other operand and the result are copied to and from padded buffers
  around the launch where the sizes ask for it, as for `BFloat16`.
- Two `QuantizedMatrix` operands multiply only if the dimension they share is
  a multiple of 64.
- A function of columns of more than 64 rows, such as a softmax over 1000
  classes, works with a matrix of one-byte microfloats, and is an error with
  a `QuantizedMatrix` or a second operand that is decoded.

A fused function needs stack for the vectors it keeps, and a core that decodes
has less room. If a function does not fit, the error says how much stack the
cores need and how much the tiles leave.

## What it costs

Decoding takes the cores time, though the product that follows takes several
times as long. `examples/mlp.jl` runs the 784-512-512-10 network of
[`@fuse` and networks](@ref) with its weights stored each way, and biases and
activations in `BFloat16`, and checks it against the host with the same
weights. The table shows how often the class agrees with the network that has
`BFloat16` weights, for one draw of random weights and inputs. Another draw
moves the share by several points.

| weights            | bytes per weight | same class |
|:-------------------|-----------------:|-----------:|
| FP8 E4M3           | 1     | 97 % |
| FP8 E5M2           | 1     | 95 % |
| FP6 E2M3, packed   | 0.75  | 96 % |
| FP6 E3M2, packed   | 0.75  | 95 % |
| FP4 E2M1, packed   | 0.5   | 89 % |
| MXFP8 E4M3         | 1.03  | 97 % |
| MXFP8 E5M2         | 1.03  | 95 % |
| MXFP6 E2M3         | 0.78  | 97 % |
| MXFP6 E3M2         | 0.78  | 95 % |
| MXFP4 E2M1         | 0.53  | 88 % |
| MXINT8             | 1.03  | 99 % |

The formats without a scale of their own are stored times a power of two for
each layer, which the example folds into the biases and divides out of the
logits.

A network whose layers are not whole groups still runs, but not in one launch
when the weights are in a `QuantizedMatrix`: a result that is padded and read
by the next layer makes that layer a launch of its own.

## Storage formats

A microfloat that fills a byte is stored as that byte (see
[Microfloats](@ref)). The other two formats are not arrays of their elements.

### Packed storage

In packed storage two 4-bit codes share a byte, and four 6-bit codes share
three bytes. The element type of a packed tile or `NPUArray` is
[`Packed{F}`](@ref Packed), one byte of codes, and its dimensions count
bytes. On the host a [`PackedArray{F}`](@ref PackedArray) indexes like an
`Array{F}` over that memory:

```julia
x = Float4_E2M1FN.(rand(Float32, 4096, 64))
p = pack(x)                       # PackedArray: size (4096, 64), 2048 x 64 bytes
unpack(p) == x
a = NPUArray(p)                   # NPUArray{Packed{Float4_E2M1FN}} of size (2048, 64)
PackedArray(Array(a)) == x        # and back
```

Codes are stored in *groups* along the first dimension: 64 codes in 32 bytes
for 4 bits, and 128 codes in 96 bytes for 6 bits. The bits are arranged so
that the vector unit can pick the codes out with shifts and masks within
16-bit lanes; the docstring of [`Packed`](@ref) has the layout. The first
dimension of a packed array is a whole number of groups, and
[`packed_size`](@ref)`(F, dims)` gives the size in bytes for a size in codes.

In a kernel of a [low-level design](@ref "Writing kernels"),
[`vunpack`](@ref) loads the bytes of a group, picks 32 codes out and decodes
them. The run of the group is a literal:

```julia
# src::Tile{Packed{Float4_E2M1FN}, Tuple{32G}}, dst::Tile{BFloat16, Tuple{64G}}
for g in 0:(G - 1)
    vstore!(vunpack(Vec{32, BFloat16}, src, 1, 32g + 1), dst, 64g + 1)    # codes 1:32 of the group
    vstore!(vunpack(Vec{32, BFloat16}, src, 2, 32g + 1), dst, 64g + 33)   # codes 33:64
end
```

A 6-bit group starts every 96 bytes and has runs 1 to 4.

### MX blocks

The OCP Microscaling formats (MXFP8, MXFP6, MXFP4, MXINT8) store 32 elements
with one shared scale, a power of two in a byte `X`: a value is the element
times `2^(X - 127)`. The element type of a tile of them is
[`MX{F}`](@ref MX), again one byte with dimensions that count bytes. `F` is a
microfloat type or, for MXINT8, `Int8`: a byte `c` that stands for `c / 64`.
IRON stores 32 blocks as a *superblock*, the 32 scales first and the 1024
elements after them. [`mx_size`](@ref)`(F, dims)` gives the size in bytes for
a size in values.

On the host an [`MXArray{F}`](@ref MXArray) indexes as the values, in
`Float32`:

```julia
mx = MXArray{Float4_E2M1FN}(randn(Float32, 4096, 64))   # scale and round each block
a = NPUArray(mx)                                        # NPUArray{MX{Float4_E2M1FN}}, 2176 x 64 bytes
```

Converting values follows the specification: the elements are rounded to
nearest and clamped to the largest one. The clamp can change a block's
largest value: `Float8_E4M3FN` ends at 1.75 x 2^8, so 240 = 1.875 x 2^7
becomes 224. `MXArray{F}(values; clamp = false)` departs from the
specification where that would happen: the block takes the next scale up, so
that its largest value is kept and its smallest ones are rounded one bit
coarser.

A kernel reads one block at a time with `vunpack`:

```julia
# src::Tile{MX{Float8_E4M3FN}, Tuple{1056}}: 32 blocks. With packed elements a
# group is 2 or 4 blocks, named by the literal that is 1 here.
for g in 1:32
    vstore!(vunpack(Vec{32, BFloat16}, src, 1, g, 1), dst, 32g - 31)
end
```

`BFloat16` holds every MX value from `2^-126` up. A larger value than
`BFloat16` has is decoded as infinite, and a nonzero value below `2^-126` as
zero. `NPUArray(mx)` therefore refuses blocks that hold such small values;
`NPUArray(parent(mx))` uploads them regardless.
