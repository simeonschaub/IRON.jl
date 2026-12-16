```@meta
CurrentModule = IRON
```

# Operands in lower precision

The NPU multiplies `BFloat16` and `Int8`. This page is about operands that are
stored in fewer bits than `BFloat16`: microfloats of a byte, packed 6-bit and
4-bit codes, and MX blocks. The cores decode them to `BFloat16` as they
compute. For networks of `Int8` matrices see
[Quantized networks on `Int8`](@ref).

## In matrix products

The operands of `*`, `mul!` and of the products under `@fuse` need not be
`BFloat16`. A matrix can be stored as a microfloat that fills a byte, as packed
6-bit or 4-bit codes, or as MX blocks, and multiplies with `BFloat16` matrices and
with other such matrices, as either operand:

```julia
using IRON, Microfloats

W = randn(Float32, 512, 784)
x = NPUArray(BFloat16.(randn(Float32, 784, 1024)))

W8 = NPUArray(Float8_E4M3FN.(W))                  # a byte per weight
W4 = QuantizedMatrix{Packed{Float4_E2M1FN}}(W)    # packed codes, 4 bits per weight
Wm = QuantizedMatrix{MX{Float6_E2M3FN}}(W)        # MX blocks: 6 bits, and a scale per 32
Wi = QuantizedMatrix{MX{Int8}}(W)                 # MXINT8

C = W4 * x                                        # NPUArray{Float32}
@fuse h = BFloat16.(relu.(Wm * x .+ b))
h = similar(MatMul(Wm, x), BFloat16)              # or into an array made before
@fuse h .= BFloat16.(relu.(Wm * x .+ b))
Array(Wm)                                         # the values it holds, 512 x 784
```

The cores decode each tile of such an operand into a `BFloat16` buffer of their
own and run the `BFloat16` kernel on it, so everything in
[`@fuse` and networks](@ref) applies unchanged:
the result is `Float32`, fused functions and their arguments work, `softmax` and
the sums and maxima of columns included, and the products of an `@fuse` expression
share a launch if their operands are stored the same way. What changes is what is stored and what crosses the array: a quarter to
a half of the bytes.

A microfloat that fills a byte is an ordinary `NPUArray` of any size. Packed codes
and MX blocks come in groups (64 or 128 codes, or the 1024 values of a
superblock) that do not fit a column of a core's 64-row tile, so a
`QuantizedMatrix` stores the matrix in *chunks*: bands of 64 rows, each a row of
the fewest columns whose elements are whole groups, which is one column for 4-bit
codes, two for 6-bit codes and 16 for MX blocks. The blocks of an MX format are 32
consecutive rows of a column. `QuantizedMatrix` accepts any size. Rows that are
not whole bands need no padding if there are more than 64 of them, an even
number for packed codes and a multiple of 32 for an MX format: the last band is
then the last 64 rows, some of which it stores a second time, and the product
is computed into its result where it is. Other numbers of rows are padded with
zeros to whole bands, and the columns to at least 64 in whole chunks; the other
operand and the result are copied to and from padded buffers around the launch
where the sizes ask for it, as for `BFloat16`. One combination is refused: two
matrices in chunks multiply only if the dimension they share is a multiple of 64.
`QuantizedMatrix(p)` and `QuantizedMatrix(mx)` take the codes of a `PackedArray`
or an `MXArray` as they are.

A core's 64 KiB hold the same tiles as for `BFloat16` and the buffer to decode into,
which the smaller tiles on the FIFOs pay for. For 64 x 64 x 64 tiles and a fused
function with a bias that returns `BFloat16`, in bytes:

| A stored as | A, two tiles | decoded A | B, two tiles | result | accumulator | bias | stack | total |
|:------------|-------------:|----------:|-------------:|-------:|------------:|-----:|------:|------:|
| `BFloat16`               | 16384 | 0    | 16384 | 8192 | 16384 | 128 | 4096 | 61568 |
| 8-bit microfloat         | 8192  | 8192 | 16384 | 8192 | 16384 | 128 | 4096 | 61568 |
| packed 6-bit             | 6144  | 8192 | 16384 | 8192 | 16384 | 128 | 4096 | 59520 |
| packed 4-bit             | 4096  | 8192 | 16384 | 8192 | 16384 | 128 | 4096 | 57472 |
| MXFP8, MXINT8            | 8448  | 8192 | 16384 | 8192 | 16384 | 128 | 4096 | 61824 |
| MXFP6                    | 6400  | 8192 | 16384 | 8192 | 16384 | 128 | 4096 | 59776 |
| MXFP4                    | 4352  | 8192 | 16384 | 8192 | 16384 | 128 | 4096 | 57728 |

A B that is decoded as well takes another 8192 bytes for its buffer and saves as
much or more on its FIFO.

The stack in the table is the least a core gets, 6144 bytes where a function of
whole columns is fused. A core that decodes needs more than one that does not:
its tiles are taller, a whole band of 64 rows for an operand in chunks, and a
fused function keeps the vectors of a tile's column on the stack. So such a core
is given what the tiles leave of the 64 KiB as its stack, 3712 bytes more in the
tightest row above. `softmax` on 64-row tiles needs 5056 to 6272 bytes of stack
with a decoded A, where its tiles leave 16000 or more, and `x ./ exp.(x)` up to
8704. The program, which has 16 KiB of its own, is 7.5 to 8.7 KiB for `softmax`
and at most 9.3 KiB for the functions tried. If a function does not fit, the
error says how much stack the cores need and how much the tiles leave.

A function of columns of more than 64 rows, which the cores compute in a pass of
its own after the product, works with an A that is a microfloat per byte. It is
an error with an A in chunks or a B that is decoded: the pass uses B's FIFO, and
its result takes tiles of 32 rows, half a band.

Decoding is what the smaller operand costs. The vector unit runs one instruction
per cycle, and a 64 x 64 tile takes it about 4300 cycles as E4M3 or E5M2 bytes
(34 per 32 codes), 2800 as packed 4-bit codes (22), 4000 to 4600 as packed 6-bit
codes and 5000 to 7000 as MX blocks, whose scale is applied to every block; the
64 x 64 x 64 product that follows takes several times that. `examples/mlp.jl` runs
the network of [`@fuse` and networks](@ref) with its weights stored each way, the biases and activations
staying `BFloat16`, and checks it against the host with the same weights. Time per
call at 784-512-512-10, softmax included, the fastest of 30 with the NPU's clock
at 1810 MHz, and
how often the class agrees with the network that has `BFloat16` weights, for one
draw of random weights and inputs (another moves the share by several points):

| weights            | bytes per weight | batch 1024 | batch 4096 | same class |
|:-------------------|-----------------:|-----------:|-----------:|-----------:|
| `BFloat16`         | 2     | 2.2 ms | 7.2 ms |      |
| FP8 E4M3           | 1     | 2.6 ms | 9.2 ms | 97 % |
| FP8 E5M2           | 1     | 2.7 ms | 9.1 ms | 95 % |
| FP6 E2M3, packed   | 0.75  | 2.6 ms | 9.0 ms | 96 % |
| FP6 E3M2, packed   | 0.75  | 2.6 ms | 8.9 ms | 95 % |
| FP4 E2M1, packed   | 0.5   | 2.5 ms | 8.5 ms | 89 % |
| MXFP8 E4M3         | 1.03  | 2.8 ms | 9.7 ms | 97 % |
| MXFP8 E5M2         | 1.03  | 2.7 ms | 9.8 ms | 95 % |
| MXFP6 E2M3         | 0.78  | 2.8 ms | 9.5 ms | 97 % |
| MXFP6 E3M2         | 0.78  | 2.7 ms | 9.7 ms | 95 % |
| MXFP4 E2M1         | 0.53  | 2.7 ms | 9.2 ms | 88 % |
| MXINT8             | 1.03  | 2.8 ms | 9.9 ms | 99 % |

The formats without a scale of their own are stored times a power of two per
layer, which the example folds into the biases and divides out of the logits
before the softmax, in the cores of the last layer.

A network whose layers are not whole bands or chunks is one launch too, unless
the rows of a layer are padded (see above): a result that is padded and read by
the next layer makes that layer a launch of its own. The 784-300-100-10 network
at batch 1000, without its softmax, takes 1.6 ms with a byte per weight or with
packed 6-bit codes, against 1.9 ms in `BFloat16`, and 5.2 ms as three launches
in an MX format, whose layers of 300 and 100 rows are not whole blocks.

`examples/transformer.jl` does the same for a transformer, where the weights
of the attention and of the MLP are followed by functions that do not pass a
factor on: see [Weights in lower precision](@ref) for how it is divided out
and what each format costs there.

## Storage formats

A microfloat that fills a byte is stored as that byte (see [Microfloats](@ref)).
The rest of this page describes the two formats that are not an array of their
elements, and how a kernel reads them.

### Packed storage

A tile of `Float4_E2M1FN` or of a `Float6` type spends a byte on each code. In
packed storage two 4-bit codes share a byte and four 6-bit codes share three. The
element type of a packed tile or `NPUArray` is `Packed{F}`, one byte of codes, and
its dimensions count bytes, so FIFOs, links and DMA patterns see what they move.
On the host a `PackedArray{F}` indexes like an `Array{F}` over that memory:

```julia
x = Float4_E2M1FN.(rand(Float32, 4096, 64))
p = pack(x)                       # PackedArray: size (4096, 64), 2048 x 64 bytes
unpack(p) == x
a = NPUArray(p)                   # NPUArray{Packed{Float4_E2M1FN}} of size (2048, 64)
PackedArray(Array(a)) == x        # and back
```

The vector unit shifts left and masks within a 16-bit lane, and that is all the
layout asks of it: its only right shift goes through an accumulator and takes
signed lanes, and it has no cheap way to move bits between lanes. Codes are
stored in *groups* along the first dimension, 64 codes in 32 bytes for 4 bits
and 128 codes in 96 bytes for 6 bits. Byte `j + 32m` of a group holds code
`j + 32 (m + 1)` in its upper bits, where the decoder takes it without moving it,
and a piece of code `j` in the 2 or 4 bits below, lowest piece first. For 4 bits
that is code `j` in the low nibble of byte `j` and code `j + 32` in the high one.
The first dimension of a packed array is a whole number of groups;
`packed_size(F, dims)` gives the size in bytes for a size in codes.

A kernel reads a group 32 codes at a time with `vunpack`, which loads the bytes,
picks the codes out and decodes them. The run of the group is a literal:

```julia
# src::Tile{Packed{Float4_E2M1FN}, Tuple{32G}}, dst::Tile{BFloat16, Tuple{64G}}
for g in 0:(G - 1)
    vstore!(vunpack(Vec{32, BFloat16}, src, 1, 32g + 1), dst, 64g + 1)    # codes 1:32 of the group
    vstore!(vunpack(Vec{32, BFloat16}, src, 2, 32g + 1), dst, 64g + 33)   # codes 33:64
end
```

A 6-bit group starts every 96 bytes and has runs 1 to 4.

`examples/matmul_whole_array.jl` takes packed operands as well, and unpacks a
tile into the same `BFloat16` buffer an FP8 tile is decoded into. A group need not
fit in a column of a core's tile -- a 6-bit group is 128 codes and a tile has 64
rows -- so the example stores a matrix in *chunks*: the fewest whole columns of a
tile that are whole groups end to end (one column of 64 rows for 4 bits, two for
6 bits, 16 for the 1024 values of an MX superblock). The host array is the chunks,
band of 64 rows after band, so its memory is what the cores receive and the DMA
patterns that cut a plain matrix into tiles cut it the same way.

### MX blocks

The OCP Microscaling formats (MXFP8, MXFP6, MXFP4, MXINT8) store 32 elements with
one shared scale, a power of two in a byte `X`: a value is the element times
`2^(X - 127)`, all values of a block are NaN if `X` is 255, and an infinite or NaN
element is its own value. The element type of a tile of them is `MX{F}`, again
one byte with dimensions that count bytes. `F` is a microfloat type or, for
MXINT8, `Int8`: a two's-complement byte `c` that stands for `c / 64`. The specification leaves the layout to
the implementation; IRON stores blocks 32 to a *superblock*, the 32 scales first
and the 1024 elements after them, one per byte for an FP8 type or `Int8` and packed
as above for a narrower one (1056, 800 and 544 bytes). `mx_size(F, dims)` gives the size in
bytes for a size in values.

On the host an `MXArray{F}` indexes as the values, in `Float32`:

```julia
mx = MXArray{Float4_E2M1FN}(randn(Float32, 4096, 64))   # scale and round each block
mx = MXArray(scales, elements)                          # or from the codes: 128 x 64 and 4096 x 64
a = NPUArray(mx)                                        # NPUArray{MX{Float4_E2M1FN}}, 2176 x 64 bytes
```

Converting values follows the specification: the scale of a block is the largest
power of two up to its largest magnitude, over the largest power of two among the
elements, and the elements are rounded to nearest and clamped to the largest one.
The clamp can change a block's largest value: `Float8_E4M3FN` ends at 1.75 x 2^8,
so 240 = 1.875 x 2^7 becomes 224, and `Int8` is clamped to 127/64 in either
direction, which leaves -128 unused. `MXArray{F}(values; clamp = false)` departs
from the specification where that would happen: the block takes the next scale
up, under which its largest value is an element (240 stays 240) and its smallest
ones are rounded one bit coarser.

A kernel reads one block at a time, with the element's exponent moved by the
scale after decoding:

```julia
# src::Tile{MX{Float8_E4M3FN}, Tuple{1056}}: 32 blocks. With packed elements a
# group is 2 or 4 blocks, named by the literal that is 1 here.
for g in 1:32
    vstore!(vunpack(Vec{32, BFloat16}, src, 1, g, 1), dst, 32g - 31)
end
```

`BFloat16` holds every MX value from `2^-126` up. Past its largest value the
result is infinite, which is where the specification leaves the result to the
implementation. An `Int8` element is decoded with the same operations as a
microfloat: its magnitude, at most 128, fits the 8-bit significand of a
`BFloat16`, and is shifted up to it in three compare-and-select steps. A nonzero
value below `2^-126` would be a subnormal `BFloat16`, or for MXFP8 not a
`BFloat16` at all, and a kernel decodes it to zero with the sign of
the element. `NPUArray(mx)` therefore refuses blocks that hold such values;
`NPUArray(parent(mx))` uploads them regardless.
