# IRON

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://simeonschaub.github.io/IRON.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://simeonschaub.github.io/IRON.jl/dev/)
[![Build Status](https://github.com/simeonschaub/IRON.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/simeonschaub/IRON.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/simeonschaub/IRON.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/simeonschaub/IRON.jl)

Program AMD NPUs from Julia, on top of [MLIR-AIE](https://github.com/Xilinx/mlir-aie).

Describe a design with object FIFOs and workers, as in MLIR-AIE's Python IRON API.
Write the compute kernel as an ordinary Julia function. After type inference,
[RegionIR](https://github.com/JuliaCompilers/RegionIR.jl) recovers the kernel's
structured control flow. IRON uses [MLIR.jl](https://github.com/JuliaLabs/MLIR.jl)
to emit `scf`, `arith` and `memref` operations directly into the `aie.core` body.

This project uses the commit of RegionIR that `Project.toml` names. From the
IRON checkout, run `julia --project -e 'using Pkg; Pkg.instantiate()'` before
trying the example.

```julia
using IRON

const Buf = Tile{Int32, Tuple{1024}}

# Runs on a compute tile. An ordinary Julia function, compiled to MLIR.
function add_one(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

of_in = ObjectFifo{Buf}("in")
of_out = ObjectFifo{Buf}("out")

rt = Runtime()
start!(rt, Worker(add_one, [consumer(of_in), producer(of_out)]))
fill!(rt, producer(of_in), 1)    # host buffer 1 -> of_in
drain!(rt, consumer(of_out), 2)  # of_out -> host buffer 2

program = Program(npu2, rt, [Buf, Buf])
println(generate_mlir(program))
```

See `examples/add_one.jl` for the same design end to end. It is the Julia port of
the Python IRON vector-increment example, and produces the module in
`generic.mlir`.

## Running on hardware

Generating MLIR needs nothing but Julia. Compiling and running additionally need
the MLIR-AIE toolchain, an NPU and XRT -- but no Python. The toolchain is shipped
as JLL artifacts and driven directly: `mlir_aie_jll` and `AIE_LLVM_Toolchain_jll` provide the
`aiecc` compile driver and the AIE LLVM backend, and `XRT.jl` drives the device
using `xrt_jll` and `xrt_cxxwrap_jll`. IRON needs `mlir_aie_jll` 1.5.0+3 and
`AIE_LLVM_Toolchain_jll` 22.0.0+3 or later, and `compile` says so if one is older.
Nothing to set up beyond having those installed:

```julia
using IRON

compiled = IRON.compile(program)     # writes .mlir, runs aiecc -> xclbin + insts
a = NPUArray(Int32.(0:1023))         # NPU-resident XRT buffers
b = NPUArray{Int32}(undef, Buf)
IRON.run!(compiled, a, b)
Array(b) == Int32.(1:1024)           # copy the result back to the host
```

`compile` takes a `flags` keyword passed straight through to `aiecc`.

A compiled design is kept in Julia's on-disk object cache, keyed on its MLIR, the
flags and the toolchain artifacts, so compiling the same design again, in this
session or a later one, does not run `aiecc`. Pass `cache = false` to compile
regardless.

The host's part of a design, its runtime sequence, can be replaced without compiling
the cores again. A design compiled with `checkpoint = true` keeps what `aiecc` made of
it up to the placed and routed cores, and `IRON.instructions` makes the instructions of
another program's sequence from that, in a fraction of a second. The two programs have
the same workers and FIFOs, and may differ in the sizes of the host's buffers and in
what is transferred when, for example to process more data with the same cores:

```julia
compiled = IRON.compile(program(1024); checkpoint = true)
sequence = IRON.instructions(compiled, program(4096))
IRON.run!(sequence, a, b)            # on the design of `compiled`
```

## How kernels are compiled

`Tile{T,Dims}` is an empty marker type standing for a `memref<...>`. It is never
constructed: it exists so a kernel can be inferred against it, and its
`getindex`/`setindex!` are markers the compiler rewrites into `memref.load` and
`memref.store`. Those two methods are `@noinline` and route their result through
`Base.inferencebarrier`, which matters more than it looks -- a body returning a
literal lets inference fold the load to a constant and then fold away the
arithmetic that reads it, quietly leaving an empty kernel.

Indexing is 1-based, as everywhere else in Julia; the compiler subtracts the
offset when lowering to the 0-based memref, and memoizes the adjustment so that
`a[i]` and `b[i]` share one `arith.subi`.

Kernels support `for` loops over integer ranges, `while` loops, `if`/`else` and
integer and floating-point arithmetic on tile elements (see [Scalar floating point on
a core](#scalar-floating-point-on-a-core)).
Range bounds can come from tile elements at run time.
For stepped ranges, use a positive step known at compile time.
A loop can end at one place only. So it cannot have a `break`, a `return`, or an
operation that may throw, such as `Int32(i)` (write `i % Int32`). The condition of
a `while` cannot have `&&`. `&` works instead only if the second part is safe to
compute when the first is false: in `while i <= n && a[i] > 0`, `&` would read
`a[n + 1]`, past the end of the tile.
Kernels must return `nothing` and communicate through the tiles they write.
IRON rejects unsupported operations during compilation.

## Element types

A kernel is generic in its element type: `examples/matmul.jl` writes one
`matmul!` and compiles it for each of

| Julia | MLIR | multiply-accumulate on a core |
|---|---|---|
| `Int32` | `i32` | `arith.muli` / `arith.addi` |
| `Float16` | `f16` | in f32, through compiler-rt calls -- see below; lanes of `Float16` are loaded, stored and moved, and nothing computes with them |
| `BFloat16` | `bf16` | in f32, through compiler-rt calls -- see below |
| `Float32` | `f32` | `arith.mulf` / a call of `__addsf3` |
| `Float8_E4M3FN`, `Float8_E5M2` and the other microfloats | `i8` | stored as bytes, decoded in the kernel -- see below |
| `Packed{F}`, `MX{F}` | `i8` | packed sub-byte microfloats and MX blocks -- see below |

The first four need nothing special in Julia: it lowers their arithmetic to
intrinsics already, `BFloat16` included, because LLVM has all four natively.

### Scalar floating point on a core

Peano, the compiler of the cores, does not round every scalar float operation
correctly. Measured on an NPU2 over a few thousand random operands, each result
compared bit for bit with IEEE round-to-nearest-even:

| operation, as Peano compiles it | result |
|---|---|
| f32 multiply; i32 -> f32 | correct (calls of compiler-rt) |
| f32 divide | correct, but for `1 / x` (`inv(x)`, `x^-1`), which is the vector unit's approximate inverse: 12 of 64 results 1 ulp off, subnormal results zero |
| f32 add, subtract | 2-9% of results, depending on the operands, 1 to 8 ulp off; subnormals flushed to zero (the vector unit's adder) |
| f32 -> bf16 | truncated, about half the results 1 ulp off |
| f16 <-> f32 | wrong: converted as if f16 were bf16 |
| bf16 add, multiply | 13% (add) and 37% (multiply) of results 1 ulp off, through the two above |

So the kernel compiler does not leave these to Peano. In the cores of a design,
f32 add, subtract and divide are calls of compiler-rt's `__addsf3`, `__subsf3`
and `__divsf3`, and conversions to bf16 and f16 and from f16 are calls of `__truncsfbf2`,
`__truncsfhf2` and `__extendhfsf2`; all of these measure correct. Arithmetic on
bf16 and f16 is done in f32 and rounded once to the narrow type, which gives the
correctly rounded result, since f32 has more than twice their precision. A scalar
float kernel therefore computes what the same Julia code computes on the host,
bit for bit, at the cost of a function call per operation. An integer becomes
bf16 or f16 through f32 as well, and one of more than 24 bits is first rounded to
odd, so that the result is rounded once. f64 is all compiler-rt calls in Peano
already.

A comparison of floats is a call of compiler-rt as well, on numbers widened to f32:
the core's own bf16 comparison takes negative zero as less than zero.

What a kernel can do with single numbers: of integers it has `+`, `-`, `*`, `÷`,
`%`, `&`, `|`, `xor`, `~`, the comparisons, `cmp`, `abs`, `sign`, `flipsign`,
`count_ones`, `leading_zeros`, `trailing_zeros`, also of `Int`, and shifts by any
integer count, which shift the other way when negative, as in Julia. Of `Float32` it
has `+`, `-`, `*`, `/`, `muladd` (a rounded product and a rounded sum), the
comparisons, `cmp`, `isless`, `isequal`, `isnan`, `isinf`, `isfinite`, `abs`,
`sign`, `copysign`, `max` and `min`, powers with a literal integer from -2 to 3, and
conversions to and from integers (to those of 32 bits or fewer); of `BFloat16` the
same but `max` and `min`. Of `Float64` it has the comparisons, `-x` and `abs`, but not
`max`, `min` or `copysign`. `sqrt`, `exp` and the rounding functions are not among
them. A kernel that calls a function without a method for its arguments is rejected
with an error that names the function and the line.

`_MM_COMBOS` in `aie/iron/kernels/linalg.py` lists every type combination the
accelerator multiplies in hardware -- `(i8,i8) (i8,i16) (i8,i32) (i16,i16)
(i16,i32) (bf16,bf16) (bf16,f32)` -- and f32 appears only as an accumulator,
never as an operand. Float throughput lives in the vector unit, and that is
reachable -- see below.

## Vector kernels

`aiecc` runs `convert-vector-to-aievec` over every AIE2/AIE2p core, and that
pipeline "ingests arbitrary MLIR Vector code". So the way to the vector unit is
the standard `vector` dialect; nothing here emits `aievec` directly:

```
vector.fma  ->  aievec.mac_elem  ->  the MAC intrinsic aie::mmul uses
```

A kernel says that with `Vec{N,T}` (`examples/matmul_vectorized.jl`):

```julia
for i in 1:M
    acc = zero(Vec{N,Float32})                       # stays in a vector register
    for k in 1:K
        av = Vec{N,BFloat16}(a[i,k])                 # vector.broadcast
        bv = vload(Vec{N,BFloat16}, b, k, 1)         # vector.load
        acc = muladd(Vec{N,Float32}(av),             # arith.extf, per vector
                     Vec{N,Float32}(bv), acc)        # then vector.fma
    end
    vstore!(acc, c, i, 1)                            # vector.store
end
```

Measured on an NPU2 with `examples/matmul_vectorized.jl`, `BFloat16 -> Float32`
**passes**: a pure-Julia matmul running on the AIE vector unit, through the same
`aievec.mac_elem` the C++ kernels reach via `aie::mmul`. That is the one
combination the MAC is built out of. `Int16 -> Int32` passes as well, but not
through the MAC: the MAC widens i16 internally, so there is no i32 vector
multiply for an aievec op to sit on, and the core compiler multiplies the 32-bit
lanes one at a time.

Two rules shape the kernel. Breaking the first is an error, and the second costs time:

**The vector width is the hardware's, not the algorithm's.** `vector.fma` lowers
only for f32 at 16 lanes, and bf16 at 16 or 32 -- AIE2's vector registers are 512
bits. A `vector<8xf32>` matches no pattern and aiecc stops with `failed to
legalize operation 'vector.fma'`.

**An f32 product is one instruction only when both operands come from an `arith.extf`
on bf16.** The MAC multiplies bf16 and accumulates into f32; there is no f32
multiplier in the vector unit. This is the same fact `_MM_COMBOS`
states as `(bfloat16, float32)`, enforced at the instruction level. So where the
factors are bf16 numbers, `Vec{N,Float32}(av)` is the `arith.extf` that makes the
multiply one instruction. IRON splits other f32 factors into bf16 limbs, and takes
eight instructions for their product.

`vector.fma` is floating-point only, so an integer multiply-accumulate lowers to
`arith.muli` + `arith.addi` over vectors instead, which need no widening.

**Widen the vectors, never the scalar.** Both MAC patterns want "widening ops in
the `lhs` and `rhs` operands", so each must be an `arith.extf`/`extsi` over a
vector. Broadcasting `a[i,k]` straight into the accumulator's type widens the
scalar and then splats it, leaving the multiply in a type no hardware multiplier
has. For floats that takes the eight instructions of an f32 product.

`Vec` is IRON's own rather than `SIMD.Vec`, whose element type must come from a
fixed list that `BFloat16` is not on -- and bf16 is not incidental here but the
only way to a float multiply. Like `Tile`, it is a marker type that is never
constructed; its operators exist to be inferred. It does carry one unread field,
because a type with a single inhabitant lets inference fold every intrinsic's
result into that constant before the kernel compiler sees it.

The microfloat formats -- FP8 and the narrower FP6, FP4 and E8M0 -- are a storage
format only. LLVM has no float type under 16 bits, so nothing downstream of MLIR
can compile a conversion from one, and the hardware multiplies `BFloat16`. A
microfloat tile is therefore a tile of bytes, one code in the low bits of each,
and a kernel decodes it to `BFloat16` in the vector unit, 32 codes at a time, by
converting a vector of it:

```julia
codes = vload(Vec{32, Float8_E4M3FN}, a, i)   # a::Tile{Float8_E4M3FN, ...}
x = Vec{32, BFloat16}(codes)                  # or vconvert(Vec{32, BFloat16}, codes)
```

The decoder is derived from the format's description, a `MicrofloatFormat`: its
sign, exponent and significand bits, its exponent bias, and which codes are
infinities and NaNs. It is written in Julia over `Vec` (`src/device/microfloat.jl`)
and lowers to shifts, adds and selects on 16-bit lanes. Every format below is a
subset of `BFloat16`, so the decode is exact, subnormals, infinities and NaNs
included; a format that is not is rejected when the kernel is compiled.

| package | types |
|:--------|:------|
| [Microfloats](https://github.com/JuliaMath/Microfloats.jl) | `Float8_E5M2`, `Float8_E4M3`, `Float8_E3M4`, `Float8_E4M3FN`, `Float8_E8M0FNU`, `Float8_E5M3FNU`, `Float6_E2M3FN`, `Float6_E3M2FN`, `Float4_E2M1FN`, and any type declared with `@microfloat` |
| [DLFP8Types](https://github.com/chengchingwen/DLFP8Types.jl) | `Float8_E4M3FN`, `Float8_E5M2`, `Float8_E4M3FNUZ`, `Float8_E5M2FNUZ` |

That is the only conversion a microfloat has. The integer operations of the
decoder compile at 32 lanes and no other count, there is no scalar conversion
(`Float32(a[i, k])` on a microfloat tile is rejected), and nothing converts to a
microfloat.

`examples/matmul_whole_array.jl` multiplies FP8 matrices this way. Each core
decodes a tile into a `BFloat16` buffer of its own (a `scratch` tile of its
`Worker`) and runs the `BFloat16` kernel on that.

The types are attached through package extensions in `ext/`, which define
`mlir_eltype` and `microfloat_format` for them. Another package's type needs the
same two methods.

### Functions of numbers on lanes

A `Vec` has methods for the functions that code written for numbers calls, so
that a kernel, or a function fused into a product with `@fuse`, says
`x^2`, `abs(x)` or `ifelse(x > 0, x, y)` of a vector as it would of a number.
Each works on whole vectors and none can throw. The comparisons `<`, `<=`, `>`,
`>=`, `==` and `!=` give the `Vec{N,Bool}` of `vlt` and its like, for `ifelse`;
an operand that is a number is in every lane, converted to the common type first.
So `x > 0` of float lanes compares in the type of `x`. That is not always what the
host does, which compares an integer and a float exactly: `x < 16777217` of
`Float32` lanes compares with `16777216`, and `x <= typemax(Int32)` with `2^31`.
An integer with `BFloat16` lanes is a `BFloat16`. `x > 0` or `x + 1` of `Int32` lanes
asks for lanes of `Int64`, which there are none of: integer lanes take a number of
their own type, `x > Int32(0)`. A signed integer compared with an unsigned one of
the same width or wider is an error.

Few of these are instructions of the vector unit. The others are made of what it
has, and the table says how, with the largest error measured on an NPU2 against
the host. "Exact" is the host's result for every value but in the sign of a zero.

| function | 16 lanes of `Float32` | `BFloat16` lanes |
|:---------|:----------------------|:-----------------|
| `-x` | the unit's negation of an accumulator; exact | the same, 16 or 32 lanes |
| `abs`, `copysign` | the larger or smaller of the bits of `x` and `-x`, as integers; exact | the same, 16 or 32 lanes |
| `sign` | selects by the integers ordered like the floats; a NaN gives `1` or `-1` | compares, 16 or 32 lanes; exact |
| `<`, `<=`, `==`, `!=` with `ifelse` | compare integers that are ordered like the floats, select bits; a NaN is ordered by its bits | the unit's comparisons, 16 or 32 lanes; no `!=` |
| `max`, `min`, `clamp` | integer `max` and `min` of the same integers; do not propagate a NaN | the unit's, 16 or 32 lanes |
| `x * y`, `x^2`, `abs2`, `x^p` | eight `BFloat16` multiply-accumulates a product, within a relative 3e-7 | one multiplication, rounded to `BFloat16`, 16 or 32 lanes |
| `muladd`, `fma`, `evalpoly` | a product that starts from the third operand | one multiply-accumulate |
| `inv`, `x / y` | Newton's iteration and a product, 3e-7; a quotient by a number is one product | as `Float32`, 16 lanes |
| `inverse_sqrt` | the core's instruction for one number, lane after lane; 2e-7 | as `Float32`, 16 lanes |
| `sqrt` | `x * inverse_sqrt(x)`, 5e-7; a NaN for a negative `x` | two multiply-accumulates with it, 16 lanes |
| `round`, `floor`, `ceil`, `trunc` | the rounding of the unit's adder, `(abs(x) + 2^23) - 2^23`, corrected by one; exact | as `Float32`, 16 lanes |
| `round(Int32, x)` and the like, `Vec{16,Int32}(x)`, `Vec{16,Float32}(n)` | the core compiler's conversion, lane after lane; exact | to and from `Int16`, 16 or 32 lanes |
| `exp`, `exp2` | a polynomial and a power of two from the bits, 1.2e-5 | as `Float32`, 16 lanes |
| `tanh`, `logistic` | from `exp` and `inv`, within 1e-5 and 5e-6 of the value | as `Float32`, 16 lanes |

Powers are with an integer that is known when the kernel is compiled, and are
products: `x^8` is three. `IRON.inverse_sqrt(x)` and `IRON.logistic(x)` are
functions of numbers too, `1 / sqrt(x)` and `1 / (1 + exp(-x))`, so that one
function serves the host and the cores; with NNlib loaded, `NNlib.sigmoid` and
`NNlib.tanh_fast` of a vector are `logistic` and `tanh`. A function of
`BFloat16` lanes that is computed as `Float32` is for the 16 lanes that a vector
of `Float32` has, and is rejected by name at 32.

Four things differ from the host and are worth knowing:

- The negation of a zero is a positive zero, so nothing here gives a negative
  zero, where the host's `round(-0.2f0)` or `copysign(0.0f0, -1.0f0)` does.
- The unit's arithmetic takes a subnormal number as zero, so `ceil` of one that
  is positive is zero, where the host gives one.
- An infinity does not stay one through a product: `x / 4` of an infinite lane,
  and a product of `Float32` lanes with an infinity, are a NaN.
- Nothing is an error: `sqrt` of a negative lane is a NaN, and a float that an
  integer type cannot hold converts to an unspecified integer.

There is no `log`, `sin` or `cos`, and no power with a float: neither the vector
unit nor the tools have one for a vector. A function of numbers that has no
method for a `Vec` stops the compilation with ``kernel ... always throws: `log`
has no method for (Vec{16, Float32})``.

Functions are inlined into the kernel whatever their size, so a helper may be as
long as it needs to be. A long one needs stack for the vectors it keeps: the
`stack_size` of a `Worker` is 1024 bytes unless it says otherwise, and `aiecc`
names the size a core needs when that is too little.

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
layout asks of it: its only right shift goes through an accumulator and takes signed
lanes, and it has no cheap way to move bits between lanes. Codes
are stored in *groups* along the first dimension, 64 codes in 32 bytes for 4 bits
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

## Designs that use the whole array

A design is not limited to one core. The pieces compose the way the hardware
does:

```julia
# Several workers, each on its own compute tile (optionally a specific one).
start!(rt, Worker(kernel, [consumer(a), consumer(b), producer(c)]; tile = (0, 2)))

# A FIFO consumed by several workers is broadcast to all of them. A FIFO from one
# worker to another connects the two cores directly.

# A link relays FIFOs through a memory tile: forward one, split one into several,
# or join several into one.
link!(rt, a_in => a)
link!(rt, [c1, c2, c3, c4] => c_out)

# DMAs re-lay data as they move it. A pattern is the strided view of the buffer to
# stream, written with `view`, `reshape` and `PermutedDimsArray`; IRON turns it
# into buffer descriptor dimensions and rejects what the hardware cannot do.
ObjectFifo{Tile{Int8, Tuple{8, k, m ÷ 8}}}("a";                    # on a FIFO
    to_stream = x -> PermutedDimsArray(reshape(x, 8, m ÷ 8, k), (1, 3, 2)))
t = fill!(A -> view(A, rows, :), rt, producer(a_in), 1; repeat = 4)   # on the host

# A long sequence is paced explicitly: a DMA channel queues four transfers.
u = fill!(rt, producer(b_in), 2; wait = true)
await!(rt, u)       # block until it has gone through
free!(rt, t)        # release a finished transfer's buffer descriptor
```

A worker normally acquires one tile per FIFO, runs its kernel and releases them.
With `manual = true` the function is the core's whole program and does that
itself, which is how one tile is held while several of another go by:

```julia
function accumulate(a, b, c, ::Val{KT}) where {KT}
    ct = acquire!(c)
    for _ in 1:KT
        matmul_tile!(acquire!(a), acquire!(b), ct)
        release!(a); release!(b)
    end
    release!(c)
    return nothing
end
Worker(accumulate, [consumer(a), consumer(b), producer(c)], Val(16); manual = true)
```

`Mat{R,C,T}` is a small matrix in a vector register, and `vmatmul(a, b, acc)`
is `acc + a * b`, which lowers through `vector.contract` to the vector unit's
matrix multiply-accumulate. On AIE2p an 8x8 by 8x8 `Int8` product into 8x8 `Int32`
is one instruction.

`transpose` of a `Mat{8,8,Int8}` is one shuffle instruction, for operands that
are stored row by row.

`max` and `min` work lane-wise on `Vec`s, and `vwindow(a, b, r)` takes `N` lanes
starting at lane `r` of `a` followed by `b`, which is how a kernel reads a vector
that does not start on a register boundary.

Integer vectors also have `&`, `|`, `xor`, `~`, `<<` and `>>` by any count, the
comparisons `vlt(a, b)`, `vle(a, b)`, `veq(a, b)` and `vne(a, b)`,
`vselect(mask, a, b)` and `vreinterpret(Vec{N,T}, v)`.
The vector unit has an instruction for each at some lane widths and counts only.
This is what compiles and computes the right result on AIE2p, out of 8-, 16- and
32-bit lanes at 8 to 64 lanes; IRON rejects the rest of `<<`, `>>`, `&`, `|`,
`abs`, `sign` and the comparisons by name when the kernel is compiled:

| operation | 8-bit lanes | 16-bit lanes | 32-bit lanes |
|:----------|:------------|:-------------|:-------------|
| `<<` | 64 | 32 | 16 |
| `>>`, signed | 64 | 32 | 16 |
| `>>`, unsigned, and `>>>` | none | none | none |
| `&`, `\|` | 32, 64 | 16, 32, 64 | 8, 16, 32 |
| `xor`, `~`, `+`, `-` | 16, 32, 64 | 16, 32, 64 | 8, 16, 32 |
| `*` and powers | 16, 32, 64 | 16, 32, 64 | 8, 16, 32 |
| `vlt`, `vle` with `vselect` | none | 32, 64 (64 signed only) | 16 |
| `veq`, `vne` with `vselect` | none | 16, 32, 64 | 16, 32 |
| `max`, `min`, `clamp` | 64, signed only | 32, 64 (64 signed only) | 16 |
| `abs`, `sign` | 64 | 32, 64 | 16 |
| `vreinterpret` to the float of the same width | | 16, 32, 64 | 8, 16, 32 |
| conversion to and from the float of the same width | | 16, 32 (`BFloat16`) | 16 (`Float32`) |

`>>` rounds down, as it does for a number, and there is no unsigned right
shift; unsigned lanes therefore take a count that is known only when the core
runs as an unsigned number (`v << (n % UInt32)`), which cannot be negative.
`<<` by `n` compiles to `n` additions, so keep left shifts short.
There is no integer division.

The tools have no lowering for a product of 32 lanes of 8 or 16 bits, or of 16 or
32 lanes of 32 bits, unless a sum takes it, so IRON writes `a * b` of those as
`a * b + a - a`, of which the core compiler keeps the product.
Signed lanes narrow with saturation: `clamp(v, Int8)` or `clamp(v, Int16)` of
16, 32 or 64 lanes of `Int32`. `v % T` keeps the low bits instead, also in a
core that has such a `clamp`.

Of float vectors, 16 or 32 lanes of `BFloat16` compare with `vlt`, `vle` and
`veq`, as numbers: negative zero is equal to zero, and a NaN is neither less than
nor equal to anything. `Float32` lanes neither compare nor select; their bits do,
as `Int32` lanes.

A memory tile can also change the size of what it relays. A FIFO with a `consumer`
tile type carries large objects, which the host fills in long contiguous runs, and
hands them to the cores a piece at a time; with `repeat` the memory tile sends each
object several times, so the host sends once what many passes need. `link!` takes
the column of the memory tile to use when the placement matters:

```julia
# A whole K x n band of B per object, held in the memory tile of column c and sent
# `bands` times, 128 rows at a time, to cores that buffer two such tiles.
b = ObjectFifo{Tile{Int8, Tuple{K, n}}}("b"; depth = 1, consumer_depth = 2,
    repeat = bands, consumer = Tile{Int8, Tuple{8, n, 16}},
    to_stream = x -> PermutedDimsArray(reshape(x, 8, K ÷ 8, n), (1, 3, 2)))
link!(rt, b_in => b; col = c)
```

`matmul_program` and `matmul_transposed_program` build two matrix multiplies out of
these on all 32 cores of an NPU2, and `examples/matmul_whole_array.jl` runs and
times them. In the first, A is broadcast down the columns of the array, B
along its rows, and each column's results are joined in its memory tile; the host
buffers are the plain column-major matrices. The second is `Int8` only and takes
the transpose of A (A stored row by row), so that both operands are read along K
in long runs: the memory tiles re-tile them, each column's memory tile keeps its
band of B for all bands of A, and the cores transpose the blocks of A back.

Measured on the NPU of a Ryzen AI 7 PRO 360 (XDNA2, an NPU2, which XRT reports
as "NPU Strix") with mlir_aie_jll 1.5.0 and AIE_LLVM_Toolchain_jll 22.0.0, result
compared for equality with the host's, time per launch excluding compilation:

| operands -> result      | size   | launch  | with host copies | throughput (launch) |
|-------------------------|--------|---------|------------------|---------------------|
| `Int8 -> Int32`         | 1024^3 | 0.38 ms | 0.71 ms          | 5.7 TOP/s           |
| `Int8 -> Int32`         | 2048^3 | 1.9 ms  | 3.5 ms           | 8.9 TOP/s           |
| `Int8 -> Int32`         | 4096^3 | 12.2 ms | 16.5 ms          | 11.3 TOP/s          |
| `Int8 -> Int32` from A' | 2048^3 | 1.0 ms  | 2.2 ms           | 16.6 TOP/s          |
| `Int8 -> Int32` from A' | 4096^3 | 5.7 ms  | 10.0 ms          | 23.9 TOP/s          |
| `BFloat16 -> Float32`   | 2048^3 | 14.2 ms | 15.7 ms          | 1.21 TFLOP/s        |
| `BFloat16 -> Float32`   | 4096^3 | 112 ms  | 119 ms           | 1.22 TFLOP/s        |

One multiply-add counts as two operations. The times from A' do not include
forming A', which costs the host far more than the multiply if it only has A. The
first `Int8` design is limited by how fast the host's DMAs read A in runs of 128
bytes; the one from A' moves its data in about the time its kernel needs, which
runs about 260 of the 512 multiply-adds a cycle that the instruction allows. The
`BFloat16` design is limited by its kernel.

The driver scales the NPU's clock between about 1 and 1.8 GHz, and the times of
the faster designs follow it. The table was measured with the clock at 1.65 to
1.8 GHz, its `BFloat16` rows at 1.55 to 1.65 GHz.

Two things to know when writing such a design. A core's stack shares its 64 KiB
with the FIFO buffers, and a kernel that keeps many vector registers live needs
more than the default 1 KiB: `compile` then fails and names the size, so raise
`stack_size` or shorten the unrolled code. And a vector load or store must start
on a multiple of the vector's size, because the hardware rounds the address
down; IRON rejects a subscript it can see is misaligned. Any other subscript is
right, but one that the core compiler cannot see to be such a multiple can be
several times slower: write `16k - 15` in a loop
`for k in 1:(n ÷ 16)`, which it sees.

## Matrix products and networks on `NPUArray`s

None of the above has to be written to multiply matrices. `*` and `mul!` on
`NPUArray` matrices of `BFloat16` (accumulated in `Float32`) or `Int8` (in `Int32`)
run a design on the whole array, compiled for the sizes the first time and kept,
in the session and on disk:

```julia
using IRON, BFloat16s

A = NPUArray(BFloat16.(randn(Float32, 512, 784)))
B = NPUArray(BFloat16.(randn(Float32, 784, 1024)))
C = A * B                        # NPUArray{Float32}, 512 x 1024
mul!(C, A, B)
```

Moving data costs more on this device than computing on it, so what is done to a
product should happen where the product is. `@fuse` makes the elementwise functions
broadcast over a product part of the design that computes it: the cores apply them
to each tile of the product before sending it. It applies to an expression, an
assignment or a whole function definition:

```julia
using NNlib: relu

@fuse C .= relu.(A * B .+ bias)              # one launch, one pass over the array
@fuse H = BFloat16.(relu.(A * B .+ bias))    # narrowed in the cores: half the data comes back
```

The functions are ordinary Julia functions, compiled like any kernel and called
with 16-lane `Vec`s, so they must be generic (`max(x, zero(x))`, not a method for
`Real`) and use what the vector unit has or what is built from that: `+`, `-`,
`max`, `min`, conversion between `Float32` and `BFloat16`, and for `Float32`
`*`, `/`, `inv` and `exp`. NNlib's `relu` and `softmax` fuse too: IRON has an
extension for NNlib, which `using NNlib` loads. Their other operands are numbers and `NPUArray`
vectors with one element per row of the product, such as a bias. A product outside
a broadcast, and any product without `@fuse`, is computed on its own; broadcasting
over `NPUArray`s without a product is an error rather than a loop on the host.

`@fuse` also collects the products of its expression and runs them as one launch
of one design, in which each core runs the products one after another as stages of
its program and a result goes to the next product through its buffer. This matters
more than it may seem: putting another design on the array takes about 2 ms, longer
than most of these products take. So a network is a function:

```julia
using NNlib: relu, softmax

@fuse function mlp(x, W1, b1, W2, b2, W3, b3)   # a batch is the columns of x
    h1 = BFloat16.(relu.(W1 * x .+ b1))
    h2 = BFloat16.(relu.(W2 * h1 .+ b2))
    return softmax(W3 * h2 .+ b3; dims = 1)
end

p = mlp(x, W1, b1, W2, b2, W3, b3)              # three layers, one launch
```

The products run when the expression ends or when the host needs one of their
arrays, whichever is first. The softmax is part of the last layer: `p` is an
`NPUArray` of probabilities that the cores computed. The same function works on
host arrays, where `@fuse` changes nothing.

`softmax` is a function of whole columns, not of elements. `@fuse` hands a
function that is called with a product, or with a broadcast expression over one,
that expression before it is computed, if the function has a method for it;
`softmax`, and `sum` and `maximum` with `dims = 1`, do. What they need the cores
have as operations on `Float32` vectors, none of which the vector unit has as an
instruction:

- the sum and the largest of a column in every lane of a vector, by rotating the
  vector by 8, 4, 2 and 1 lanes and combining. Floats cannot be compared, so the
  largest is found among integers that are ordered like them;
- `*`, from the `BFloat16` multiply-accumulate: each factor is split into three
  `BFloat16` limbs, and eight of their products add up to the product within a
  relative 3e-7;
- `inv`, two steps of Newton's iteration from an estimate taken from the bits,
  within 3e-7, and `/` as a product with it;
- `exp`, within 1.2e-5 for arguments between -87 and 88.

So `softmax(x; dims = 1)` is `exp.(x .- maximum(x; dims = 1))` times the
reciprocal of its sum, and `x ./ sum(x; dims = 1)` or `0.5f0 .* (A * B)` fuse as
well. A probability is within a relative 2e-5 of the exact softmax of the logits
the cores have (1.1e-5 was the largest seen over logits of all magnitudes,
equal, dominated by one class or far below zero), the columns add up to one
within 3e-7, and the largest logit has the largest probability. Probabilities
below 1e-27 come out as about that rather than smaller. Of an array that
already exists, `softmax` is computed on the host.

A column of up to 64 rows is in one tile, and the core that holds it reduces it
as part of the product. A longer one is spread over many cores, and is computed
the way the softmax kernels of MLIR-AIE's IRON are fed: the product is stored as
`Float32` in a buffer that stays in the launch, and goes through the array once
more, on the FIFOs of the second operand.

- Where a tile holds whole columns (up to 2048 rows with a batch that is a
  multiple of 256), each core is sent columns whole and makes three loops over
  what it holds: the largest, the sum of the exponentials, the scaled
  exponentials. The logits pass the shim once in each direction.
- Longer columns, and those whose padded length does not divide a tile (65 or
  1100 rows), go by in blocks of rows, three times: once for each reduction,
  which the core carries from block to block, and once for the result. That
  costs little more per row than holding the columns; padding 1100 rows to the
  2048 that divide a tile would cost more.

Either way it is one launch and one `@fuse` statement, with the same bound on a
probability (1.5e-5 was the largest error seen at 65, 100, 128, 1000, 2049, 3000
and 4096 rows); the sum of a column of 4096 was within 5e-6 of one. Time per
call of a 784-512-512 network with an output layer of that many classes, stored
into existing arrays, in one run (minimum of 20 calls):

| classes, batch | logits only | softmax in the cores | logits, softmax on the host |
|----------------|-------------|----------------------|-----------------------------|
| 10, 1024       | 2.4 ms      | 2.4 ms               | 2.3 ms                      |
| 10, 4096       | 7.4 ms      | 7.9 ms               | 8.4 ms                      |
| 100, 1024      | 2.6 ms      | 2.8 ms               | 2.9 ms                      |
| 100, 4096      | 7.9 ms      | 8.4 ms               | 10.9 ms                     |
| 1000, 1024     | 5.1 ms      | 5.8 ms               | 10.4 ms                     |
| 1000, 4096     | 18.3 ms     | 19.2 ms              | 40 ms                       |
| 4096, 1024     | 12.9 ms     | 15.7 ms              | 34 ms                       |
| 4096, 4096     | 42 ms       | 53 ms                | 154 ms                      |

On its own, with a 512-column `W` at a batch of 1024, `softmax(W * h; dims = 1)`
takes 3.3 ms for 1024 rows and 6.4 ms for 2048, held whole, against 0.9 and
1.8 ms for the products, and 5.4 ms for 1100 rows and 13.6 ms for 4096, in
blocks, against 2.4 and 3.4 ms. A core's program is 9.1 KiB of its 16 in the
network of 1000 classes. Such a function
has to do what it does to single elements before its first reduction, as
`softmax(W * h .+ b)` does, and its result is `Float32`; functions of columns
fuse into products of `BFloat16` matrices only. Anything else is an error.

Sizes are free. The design works on tiles of up to 64 x 64, with a product's rows
spread over the columns of the array and the batch over its rows, and takes the
matrices where they are whenever their sizes allow it: blocks of rows overlap when
the number of rows is not a multiple of a tile's, the last tile along K overlaps
the one before, and the tiles are made narrower to divide the batch. What is left
(an odd number of rows or of K, fewer rows than a tile, a batch with no suitable
divisor) is copied to and from a zero-padded buffer around the launch; in a
network that is typically the last layer's few rows and nothing else. Products
share a launch if they have the same number of columns and none of them reads a
padded copy of another's result; others run as launches of their own, in order.

Two properties of the arithmetic to know. The `Float32` accumulation of the vector
unit does not always round to nearest: a sum can differ from IEEE arithmetic in
its last bit, so results are compared with a tolerance unless every sum is exact.
And `max` and `min` of `Float32` vectors compare bit patterns as integers, which
orders NaNs by their bits rather than propagating them.

`examples/mlp.jl` runs this network and checks it against the host. Measured as
above, time per call of a function like `mlp` that stores into existing arrays and
returns the logits, against the same layers as one `@fuse` statement each (a design
per layer), as `mul!` with the bias, ReLU and conversion done on the host, and on
the CPU in `Float32` (Ryzen AI 7 PRO 360, 8 threads, OpenBLAS):

| network, batch              | one launch | launch per layer | `mul!` + host | CPU     |
|-----------------------------|------------|------------------|---------------|---------|
| 784-512-512-10, 1024        | 2.2 ms     | 6.4 ms           | 6.7 ms        | 4.0 ms  |
| 784-512-512-10, 4096        | 7.1 ms     | 10.5 ms          | 11.6 ms       | 18 ms   |
| 784-4096-4096-10, 1024      | 44 ms      | 42 ms            | 43 ms         | 112 ms  |
| 784-4096-4096-10, 4096      | 170 ms     | 161 ms           | 161 ms        | 441 ms  |

The small network is limited by moving its data and by launching at all, which
is where one launch and results that come back as `BFloat16` pay; the wide one is
limited by the kernel, and there the routes differ by little.

`mlp` as written above allocates what it assigns, like the same code on host
arrays: two hidden arrays and the probabilities on every call. On the device that
takes about as long as launching does for the megabyte it moves. `@fuse` does not
hide that. A network that is called again and again stores into arrays made
once, with `.=`:

```julia
h1 = similar(MatMul(W1, x), BFloat16)     # MatMul(W1, x) is W1 * x not yet computed
h2 = similar(MatMul(W2, h1), BFloat16)
p = similar(MatMul(W3, h2))               # Float32, the type of the product

@fuse function mlp!(p, h1, h2, x, W1, b1, W2, b2, W3, b3)
    h1 .= BFloat16.(relu.(W1 * x .+ b1))
    h2 .= BFloat16.(relu.(W2 * h1 .+ b2))
    p .= softmax(W3 * h2 .+ b3; dims = 1)
    return p
end
```

It is the same launch. `examples/mlp.jl` times both, and `mlp!` with the softmax
left to the host (`softmax(Array(logits))`). In one run, minimum of 20 calls:

| network, batch              | `mlp`    | `mlp!`   | `mlp!`, softmax on the host |
|-----------------------------|----------|----------|-----------------------------|
| 784-512-512-10, 1024        | 3.0 ms   | 2.9 ms   | 2.6 ms                      |
| 784-512-512-10, 4096        | 9.5 ms   | 7.8 ms   | 8.1 ms                      |
| 784-4096-4096-10, 1024      | 44 ms    | 37 ms    | 40 ms                       |
| 784-512-512-1000, 1024      | 7.2 ms   | 5.8 ms   | 10.8 ms                     |
| 784-512-512-1000, 4096      | 26 ms    | 21 ms    | 44 ms                       |

The softmax of 10 classes costs the cores about what it costs the host, 0.1 to
0.4 ms for these batches, which is within what these times vary by from run to
run; in the cores the probabilities stay on the device. With it the program of a
core is 6.1 KiB of the 16 KiB it has, against 4.4 KiB without.

The same works on `Int8` matrices, whose products the cores accumulate in
`Int32`. A fused function there computes on `Int32`, with an `Int32` vector as
the bias, and `shift_round_saturate` around it scales the result back to `Int8`
the way the vector unit does it in one instruction: shift right, round halves
up, saturate. That is a quantized layer, and the network is again one launch:

```julia
@fuse function qmlp(x, W1, b1, W2, b2, W3, b3, shift)
    h1 = shift_round_saturate.(Int8, relu.(W1 * x .+ b1), shift)
    h2 = shift_round_saturate.(Int8, relu.(W2 * h1 .+ b2), shift)
    return shift_round_saturate.(Int8, W3 * h2 .+ b3, shift)
end
```

Integer arithmetic is exact, so the result equals the host's bit for bit. The
784-512-512-10 network stored into existing arrays takes 0.6 ms at batch 1024
and 1.7 ms at 4096 (0.9 and 2.6 ms allocating its results), about a fifth
of the `BFloat16` one: the data is half the size and the cores multiply `Int8`
in 8 x 8 blocks. `Int8` products are made of whole tiles,
though, so layers whose sizes are not multiples of 16 rows and 32 columns are
padded, and a layer that reads a padded result runs as a launch of its own:
784-300-100-10 at batch 1000 takes 5 ms as three launches, against 1.9 ms for
its `BFloat16` version in one.

### Parts of an array on the host

`Array(a)` and `copyto!` move all of an array. `IRON.on_host` calls a
function with the host's `Array` of the same memory, to read or write a part of
it, such as a row that is appended to a cache:

```julia
IRON.on_host(keys) do data
    data[t, :] .= key
end
```

With `read = false` the host does not fetch what the NPU last stored: that is for a
function that writes all of the array, which has defined contents after it. With
`write = false` the NPU is not given the array again. Called with an `Array` it
calls the function with that, so the same code runs on the CPU.

### Arrays of the host's memory

The NPU uses the memory of the system, so an `NPUArray` does not have to be a
copy. `unsafe_wrap(NPUArray, A)`
makes one of the memory of an `Array`, as `unsafe_wrap(CuArray, A)` of CUDA.jl
does on a device with unified memory. The driver takes memory that starts at a
multiple of 4096 bytes, a page, and nothing else may be in its last cache line of
64 bytes. `IRON.aligned_array` allocates such an array of any size; any other is
an `ArgumentError`, not a copy:

```julia
X = IRON.aligned_array(BFloat16, 784, 1024)   # an `Array`, contents not defined yet
Y = IRON.aligned_array(Float32, 512, 1024)
x, y = unsafe_wrap(NPUArray, X), unsafe_wrap(NPUArray, Y)

X .= BFloat16.(randn(Float32, 784, 1024))    # the host writes X
mul!(y, A, x)                                # the NPU loads from X and stores into Y
sum(Y)                                       # the host reads Y
```

The host and the NPU take turns. What the host writes into the `Array` is what
the next launch loads, and after a launch the `Array` holds what the launch
stored: every launch syncs the wrapped arrays it is given, both ways, which
costs about 0.01 ms per megabyte each way. Under `@fuse` the launches run when
the expression is done, so the `Array` is read and written outside the
expression. Reading or writing it from another task while a launch runs on it
is undefined.

Every launch waits until it is done for now. Do not rely on that for wrapped
arrays: launches are to become asynchronous, as those of CUDA.jl are, and the
host will then have to synchronize before it reads or writes the `Array`. Access
through `IRON.on_host(f, x)` is right in either case.

The `NPUArray` holds on to the `Array`, so either can be dropped first. The `Array`
is not to be resized: launches on the `NPUArray` are errors then.

In the other direction, `unsafe_wrap(Array, a)` is the host's `Array` of the
memory of any `NPUArray`, with no sync: prefer `IRON.on_host`, which syncs
around a function.

### Operands in lower precision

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
own and run the `BFloat16` kernel on it, so everything above applies unchanged:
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
consecutive rows of a column. `QuantizedMatrix` accepts any size and pads with
zeros to whole bands, and to at least 64 columns in whole chunks; the other
operand and the result are copied to and from padded buffers around the launch
where the sizes ask for it, as for `BFloat16`. One combination is refused: two
matrices in chunks multiply only if the dimension they share is a multiple of 64.
`QuantizedMatrix(p)` and `QuantizedMatrix(mx)` take the codes of a `PackedArray`
or an `MXArray` as they are.

A core's 64 KiB hold the same tiles as before and the buffer to decode into,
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
the network above with its weights stored each way, the biases and activations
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

A network whose layers are not whole bands or chunks still runs, but not in one
launch when the weights are in chunks: a result that is padded and read by the
next layer makes that layer a launch of its own. The 784-300-100-10 network takes
2.0 ms with a byte per weight and 4.5 to 4.9 ms with packed codes or MX blocks,
against 1.6 ms in `BFloat16`.

### Convolutions

With IRON's extension for NNlib loaded, `NNlib.conv(x, w)` of `BFloat16`
`NPUArray`s, images `W x H x C x N` and kernels `KW x KH x C x Cout`, runs on the
NPU with sums in `Float32`, and so does the form with a `DenseConvDims` that
Flux's `Conv` calls. Kernels are flipped as NNlib does it, or not with
`flipped = true`. Under `@fuse` a convolution fuses like a product: a bias per
channel, an `NPUArray` of `1 x 1 x Cout`, elementwise functions, `BFloat16`
numbers (given at run time), one `NNlib.maxpool` and the conversion to
`BFloat16` run in the cores, and `reshape` of the result is the same buffer, so
a convolutional network is one function:

```julia
using NNlib: conv, maxpool, relu, softmax

@fuse function lenet(x, w1, b1, w2, b2, W3, b3, W4, b4, W5, b5)
    h1 = BFloat16.(maxpool(relu.(conv(x, w1) .+ b1), (2, 2)))      # 12 x 12 x 6 x N
    h2 = BFloat16.(maxpool(relu.(conv(h1, w2) .+ b2), (2, 2)))     # 4 x 4 x 16 x N
    h3 = BFloat16.(relu.(W3 * reshape(h2, 256, :) .+ b3))
    h4 = BFloat16.(relu.(W4 * h3 .+ b4))
    return softmax(W5 * h4 .+ b5; dims = 1)
end
```

Consecutive convolutions are stages of one launch, and consecutive products of
another, so this is two launches. On host arrays the same function is NNlib's
and Julia's.

Each core convolves whole images. A column's memory tile splits the column's
share of the batch among its four cores and joins their results; the host
streams each share as one transfer, and the last column overlaps the one before
it where the batch does not divide evenly. A core first spreads each element of
an image over the 16 lanes of a vector, so that the convolution is vector loads
and multiply-adds, 16 output channels at a time, or 8 channels at two
neighboring positions where there are at most 8 channels and a 2 x 2 pool. It
keeps the sums of a pooling window in registers and sends only the pooled
`BFloat16` activations. Only the weights are packed on the host per call.

The batch needs at least 4 images, and an image and its result must fit a
core's memory next to the weights; the error says so when they do not. The
convolution must have stride 1, no padding, dilation 1 and one group, and the
pooling window must be square, with its stride equal to its size and no padding;
`conv` and `maxpool` name what they get otherwise.

`examples/mnist.jl` trains LeNet-5 and a 784-512-512-10 MLP on the CPU with Flux
and runs them on the 10000 MNIST test images, each network one function like the
one above, on `Float32` arrays on the CPU and on `NPUArray`s on the NPU. Every NPU result has the same
classes as the network computed on the host with the same number formats. Time
per batch of 10000 with the images on the device, the fastest of 20 calls with
the NPU at 1730 to 1810 MHz, against the network in `Float32` on the CPU with
NNlib (Ryzen AI 7 PRO 360, 6 threads):

| network, weights          | accuracy, NPU | accuracy, CPU `Float32` | NPU     | CPU    |
|:--------------------------|--------------:|------------------------:|--------:|-------:|
| MLP, `BFloat16`           | 97.62 % | 97.63 % | 17.7 ms | 44 ms  |
| MLP, FP8 E4M3             | 97.64 % | 97.63 % | 22.9 ms | 44 ms  |
| MLP, MXFP4                | 97.51 % | 97.63 % | 22.4 ms | 44 ms  |
| MLP, `Int8`               | 97.61 % | 97.63 % | 10.8 ms | 44 ms  |
| LeNet-5, `BFloat16`       | 98.92 % | 98.92 % | 20.8 ms | 190 ms |
| LeNet-5, FP8 E4M3         | 98.85 % | 98.92 % | 22.8 ms | 190 ms |
| LeNet-5, MXFP4            | 98.85 % | 98.92 % | 25.9 ms | 190 ms |

The MLP's `Int8` weights and activations are quantized after training: the
pixels are halved to 0 to 127, each layer's weights are scaled so the largest is
127, and each layer's shift is the smallest that keeps the largest sum of 2000
training images within `Int8`. Its logits equal the host's. The FP8 and MXFP4
rows store only the dense layers that way; LeNet's convolutions stay `BFloat16`.
Run on their own at batch 10000, LeNet's convolutions take 13.1 ms and its
dense layers 4.2 ms. A core spends about a quarter of the first convolution
writing its results, one element at a time.

## The aie dialect

MLIR.jl links against upstream MLIR, which has no `aie`/`aiex` dialect. Rather
than build bindings for them, the context allows unregistered dialects and the
ops are constructed generically in `src/compiler/mlir`. MLIR keeps an opaque
properties slot on unregistered ops, so `<{...}>` inherent attributes, and
`#aie<...>` attributes and `!aie.<...>` types, all round-trip through the textual
form for `aie-opt` to parse with the real dialects registered.

Two details are load-bearing. Inherent attributes must be set with
`mlirOperationSetInherentAttributeByName` rather than passed as discardable
attributes: the generic parser only moves `<{...}>` into an op's properties, so a
misplaced attribute reappears as "missing" at verification. And the upstream ops
print with their custom assembly while the `aie` ops print generically, since
this context lacks the dialect; `aie-opt` accepts either.
