```@meta
CurrentModule = IRON
```

# Writing kernels

A kernel is the Julia function that a core runs. This page says what it can be
made of. The types and functions are listed under [Kernels](@ref) in the API
reference.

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
integer and floating-point arithmetic on tile elements (see `ARITH_OPS` in
`src/compiler/compiler.jl`).
Range bounds can come from tile elements at run time.
For stepped ranges, use a positive step known at compile time.
Kernels must return `nothing` and communicate through the tiles they write.
IRON rejects unsupported operations during compilation.


An operation that a core cannot run raises a [`KernelError`](@ref) that names
it and the line of the kernel.

## Element types

A kernel is generic in its element type: `examples/matmul.jl` writes one
`matmul!` and compiles it for each of

| Julia | MLIR | multiply-accumulate on a core |
|---|---|---|
| `Int32` | `i32` | `arith.muli` / `arith.addi` |
| `Float16` | `f16` | in f32, through compiler-rt calls -- see below |
| `BFloat16` | `bf16` | in f32, through compiler-rt calls -- see below |
| `Float32` | `f32` | `arith.mulf` / a call of `__addsf3` |
| `Float8_E4M3FN`, `Float8_E5M2` and the other microfloats | `i8` | stored as bytes, decoded in the kernel -- see below |
| `Packed{F}`, `MX{F}` | `i8` | packed sub-byte microfloats and MX blocks -- see [Operands in lower precision](@ref) |

The first four need nothing special in Julia: it lowers their arithmetic to
intrinsics already, `BFloat16` included, because LLVM has all four natively.

### Scalar floating point on a core

Peano, the compiler of the cores, does not round every scalar float operation
correctly. Measured on an NPU2 over a few thousand random operands, each result
compared bit for bit with IEEE round-to-nearest-even:

| operation, as Peano compiles it | result |
|---|---|
| f32 multiply, divide; i32 -> f32 | correct (calls of compiler-rt) |
| f32 add, subtract | 2-9% of results, depending on the operands, 1 to 8 ulp off; subnormals flushed to zero (the vector unit's adder) |
| f32 -> bf16 | truncated, about half the results 1 ulp off |
| f16 <-> f32 | wrong: converted as if f16 were bf16 |
| bf16 add, multiply | 13% (add) and 37% (multiply) of results 1 ulp off, through the two above |

So the kernel compiler does not leave these to Peano. In the cores of a design,
f32 add and subtract are calls of compiler-rt's `__addsf3` and `__subsf3`, and
conversions to bf16 and f16 and from f16 are calls of `__truncsfbf2`,
`__truncsfhf2` and `__extendhfsf2`; all of these measure correct. Arithmetic on
bf16 and f16 is done in f32 and rounded once to the narrow type, which gives the
correctly rounded result, since f32 has more than twice their precision. A scalar
float kernel therefore computes what the same Julia code computes on the host,
bit for bit, at the cost of a function call per operation. A conversion from an
integer to bf16 or f16 has no correctly rounding routine and is rejected; f64 is
all compiler-rt calls in Peano already.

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

A kernel says that with `Vec{N,T}` (`matmul_vec!` in `examples/matmul.jl`, a
column of the result at a time):

```julia
for j in 1:N
    acc = zero(Vec{M,Float32})                       # stays in a vector register
    for k in 1:K
        av = vload(Vec{M,BFloat16}, a, 1, k)         # vector.load, a column of a
        bv = Vec{M,BFloat16}(b[k,j])                 # vector.broadcast
        acc = muladd(Vec{M,Float32}(av),             # arith.extf, per vector
                     Vec{M,Float32}(bv), acc)        # then vector.fma
    end
    vstore!(acc, c, 1, j)                            # vector.store
end
```

Measured on an NPU2 with `examples/matmul.jl`, `BFloat16 -> Float32`
**passes**: a pure-Julia matmul running on the AIE vector unit, through the same
`aievec.mac_elem` the C++ kernels reach via `aie::mmul`. That is the one
combination the MAC is built out of. `Int16 -> Int32` passes as well, but not
through the MAC: the MAC widens i16 internally, so there is no i32 vector
multiply for an aievec op to sit on, and the core compiler multiplies the 32-bit
lanes one at a time.

Two rules shape the kernel, and both fail loudly rather than silently:

**The vector width is the hardware's, not the algorithm's.** `vector.fma` lowers
only for f32 at 16 lanes, and bf16 at 16 or 32 -- AIE2's vector registers are 512
bits. A `vector<8xf32>` matches no pattern and aiecc stops with `failed to
legalize operation 'vector.fma'`.

**An f32 `vector.fma` lowers only when both operands come from an `arith.extf` on
bf16.** The MAC multiplies bf16 and accumulates into f32; there is no f32
multiplier in the vector unit. This is the same fact `_MM_COMBOS`
states as `(bfloat16, float32)`, enforced at the instruction level. So the
operands are bf16 and the accumulator is f32, and `Vec{N,Float32}(av)` is the
`arith.extf` that makes the multiply legal.

`vector.fma` is floating-point only, so an integer multiply-accumulate lowers to
`arith.muli` + `arith.addi` over vectors instead, which need no widening.

**Widen the vectors, never the scalar.** Both MAC patterns want "widening ops in
the `lhs` and `rhs` operands", so each must be an `arith.extf`/`extsi` over a
vector. Broadcasting `a[i,k]` straight into the accumulator's type widens the
scalar and then splats it, leaving the multiply in a type no hardware multiplier
has. For floats that fails to compile, as above.

`Vec` is IRON's own rather than `SIMD.Vec`, whose element type must come from a
fixed list that `BFloat16` is not on -- and bf16 is not incidental here but the
only way to a float multiply. Like `Tile`, it is a marker type that is never
constructed; its operators exist to be inferred. It does carry one unread field,
because a type with a single inhabitant lets inference fold every intrinsic's
result into that constant before the kernel compiler sees it.

## Small matrices and operations on lanes

`Mat{R,C,T}` is a small matrix in a vector register, and `vmatmul(a, b, acc)`
is `acc + a * b`, which lowers through `vector.contract` to the vector unit's
matrix multiply-accumulate. On AIE2p an 8x8 by 8x8 `Int8` product into 8x8 `Int32`
is one instruction.

`transpose` of a `Mat{8,8,Int8}` is one shuffle instruction, for operands that
are stored row by row.

`max` and `min` work lane-wise on `Vec`s, and `vwindow(a, b, r)` takes `N` lanes
starting at lane `r` of `a` followed by `b`, which is how a kernel reads a vector
that does not start on a register boundary.

Integer vectors also have `&`, `|`, `xor`, `~`, `<<` and `>>` by a literal, the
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

`>>` shifts the signed lanes of a vector that fills a register, through an
accumulator and the narrowing of `vsrs`, which makes the core round as one with a
`vsrs` does. There is no other right shift, and so no `>>>`: code that needs bits
moved down otherwise arranges for them to be where they are needed, as the packed
layout does. A left shift is not an instruction either: `<<` by `n` compiles to
`n` additions, so short shifts are worth arranging for too.
There is no integer division.

The tools have no lowering for a product of 32 lanes of 8 or 16 bits, or of 16 or
32 lanes of 32 bits, unless a sum takes it, so IRON writes `a * b` of those as
`a * b + a - a`, of which the core compiler keeps the product.
Signed lanes narrow with saturation, `clamp(v, Int8)` or `clamp(v, Int16)` of 16,
32 or 64 lanes of `Int32`, which is `vsrs` without a shift; `v % T` keeps the low
bits instead. A core that has a `vsrs`, a `>>` or such a `clamp` saturates in
every narrowing, `v % T` included.

Of float vectors, 16 or 32 lanes of `BFloat16` compare with `vlt`, `vle` and
`veq`, as numbers: negative zero is equal to zero, and a NaN is neither less than
nor equal to anything. `Float32` lanes neither compare nor select; their bits do,
as `Int32` lanes.

## Functions of numbers on lanes

A `Vec` has methods for the functions that code written for numbers calls, so
that a kernel, or a function fused into a product with [`@fuse`](@ref), says
`x^2`, `abs(x)` or `ifelse(x > 0, x, y)` of a vector as it would of a number.
Each works on whole vectors and none can throw. The comparisons `<`, `<=`, `>`,
`>=`, `==` and `!=` give the `Vec{N,Bool}` of `vlt` and its like, for `ifelse`;
an operand that is a number is in every lane, promoted as on the host, so that
`x > 0` compares in the type of `x` but `x + 1` of `Int32` lanes asks for lanes
of `Int64`, which there are none of.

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

Three things differ from the host and are worth knowing:

- The negation of a zero is a positive zero, so nothing here gives a negative
  zero, where the host's `round(-0.2f0)` or `copysign(0.0f0, -1.0f0)` does.
- The unit's arithmetic takes a subnormal number as zero.
- Nothing is an error: `sqrt` of a negative lane is a NaN, and a float that an
  integer type cannot hold converts to an unspecified integer.

There is no `log`, `sin` or `cos`, and no power with a float: neither the vector
unit nor the tools have one for a vector. A function of numbers that has no
method for a `Vec` stops the compilation with ```kernel ... always throws: `log`
has no method for (Vec{16, Float32})```.

Functions are inlined into the kernel whatever their size, so a helper may be as
long as it needs to be. A long one needs stack for the vectors it keeps: the
`stack_size` of a `Worker` is 1024 bytes unless it says otherwise, and `aiecc`
names the size a core needs when that is too little.

## Operations on single numbers

Code that is not vectorized computes with the scalar instructions of the core,
which run a floating-point operation as a routine of a few hundred cycles. Of
integers a kernel has `+`, `-`, `*`, `÷`, `%`, `&`, `|`, `xor`, `~`, the
comparisons, `abs`, `flipsign`, `count_ones`, `leading_zeros` and
`trailing_zeros`, and shifts by a literal or by an unsigned count. Of `Float32`
it has `+`, `-`, `*`, `/`, `muladd`, the comparisons, `abs`, `copysign`, `max`
and `min`, powers with a literal, and conversions to and from integers; of
`BFloat16` the same but `max`, `min` and the conversion from an integer.
`sqrt`, `floor`, `round` and the other functions of [Functions of numbers on
lanes](@ref) are for vectors.


A vector load or store must start on a multiple of the vector's size, because
the hardware rounds the address down. IRON rejects a subscript it can see is
misaligned.

## Microfloats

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
decoder are all vector instructions at 32 lanes and at no other count, there is
no scalar conversion
(`Float32(a[i, k])` on a microfloat tile is rejected), and nothing converts to a
microfloat.

`examples/matmul_whole_array.jl` multiplies FP8 matrices this way. Each core
decodes a tile into a `BFloat16` buffer of its own (a `scratch` tile of its
`Worker`) and runs the `BFloat16` kernel on that.

The types are attached through package extensions in `ext/`, which define
`mlir_eltype` and `microfloat_format` for them. Another package's type needs the
same two methods.


Packed codes and MX blocks are read with `vunpack`; see
[Operands in lower precision](@ref).
