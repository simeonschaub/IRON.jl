```@meta
CurrentModule = IRON
```

# Writing kernels

This page and the next describe the low level of IRON: you write the program
of each core and connect the cores by hand, as in MLIR-AIE's Python IRON API.
Most programs do not need it. [`@fuse`](@ref "`@fuse` and networks") and
[tile kernels](@ref "Tile kernels") generate such designs for you. The
functions of numbers on vectors that this page lists are also what a fused
function and a broadcast in a tile kernel can use.

A *kernel* here is the Julia function that a core runs. The types and
functions are listed under [Kernels](@ref) in the API reference.

## A kernel and its design

```julia
using IRON

const Buf = Tile{Int32, Tuple{1024}}

# Runs on a core. An ordinary Julia function, compiled to MLIR.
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
println(generate_mlir(program))  # the whole design as MLIR; needs no NPU
```

Compile it and run it on the NPU:

```julia
compiled = IRON.compile(program)     # runs aiecc; the result is cached on disk
a = NPUArray(Int32.(0:1023))
b = NPUArray{Int32}(undef, Buf)
IRON.run!(compiled, a, b)
Array(b) == Int32.(1:1024)
```

`examples/add_one.jl` is this design end to end. `compile` takes a `flags`
keyword that is passed to `aiecc`, and `workdir` to keep the build.

## What a kernel can do

A [`Tile{T, Dims}`](@ref Tile) stands for a buffer of the core, and is indexed
from 1 like an `Array`. A kernel can use `for` loops over integer ranges,
`while` loops, `if`/`else`, and integer and floating-point arithmetic on the
elements of tiles. A stepped range needs a positive step that is known when
the kernel is compiled. A kernel returns `nothing` and communicates through
the tiles it writes. Functions are inlined, whatever their size.

An operation that a core cannot run, such as an allocation or a dynamic
dispatch, raises a [`KernelError`](@ref) that names it and the line.

## Element types

| Julia | MLIR | notes |
|---|---|---|
| `Int8`, `Int16`, `Int32` | `i8`, `i16`, `i32` | |
| `Float32` | `f32` | |
| `BFloat16`, `Float16` | `bf16`, `f16` | scalar arithmetic is done in `f32` and rounded once; lanes of `Float16` are loaded, stored and moved, and nothing computes with them |
| `Float8_E4M3FN` and the other [microfloats](@ref "Microfloats") | `i8` | stored as bytes, decoded in the kernel |
| `Packed{F}`, `MX{F}` | `i8` | see [Operands in lower precision](@ref) |

### Scalar floating point on a core

Scalar floating-point code is correct but slow. The compiler of the cores
does not round every scalar float operation correctly, so where it does not,
IRON emits calls of library routines (compiler-rt) instead. Arithmetic on
`BFloat16` and `Float16` is done in `Float32` and rounded once. A scalar
kernel therefore computes what the same Julia code computes on the host, bit
for bit, at the cost of a function call for each operation. `max` and
`min` of `Float32` and `Float16` are an exception: of a zero and a negative zero
they give the second.

The vector unit is where floating point is fast.

## Vector kernels

A [`Vec{N, T}`](@ref Vec) is a vector register of `N` lanes. The vector unit
multiplies `BFloat16` lanes and adds up in `Float32`. A matrix product, a
column of the result at a time (`matmul_vec!` in `examples/matmul.jl`):

```julia
for j in 1:N
    acc = zero(Vec{M, Float32})                      # stays in a vector register
    for k in 1:K
        av = vload(Vec{M, BFloat16}, a, 1, k)        # a column of a
        bv = Vec{M, BFloat16}(b[k, j])               # one element in every lane
        acc = muladd(Vec{M, Float32}(av), Vec{M, Float32}(bv), acc)
    end
    vstore!(acc, c, 1, j)
end
```

Three rules shape such a kernel. Breaking one stops the build with an error;
none gives wrong results silently.

- **The vector width is the hardware's.** Registers have 512 bits. A
  floating-point multiply-add works for 16 lanes of `Float32`, and for 16 or
  32 lanes of `BFloat16`. Another width stops `aiecc` with
  `failed to legalize operation 'vector.fma'`.
- **A `Float32` multiply-add needs operands that are widened from
  `BFloat16`.** The unit multiplies `BFloat16` and accumulates in `Float32`.
  It has no `Float32` multiplier. `Vec{N, Float32}(av)` is that widening.
- **Widen the vector, not the scalar.** `Vec{M, Float32}(Vec{M, BFloat16}(x))`
  works. Converting the number `x` to `Float32` first and then putting it in
  every lane does not.

An integer multiply-add needs no widening.

A vector load or store must start on a multiple of the vector's size, because
the hardware rounds the address down. IRON rejects a subscript that it can see
is misaligned, and cannot see one that is computed at run time. Any other
subscript is right, but one that the core compiler cannot see to be such a
multiple can be several times slower: write
`16k - 15` in a loop `for k in 1:(n ÷ 16)`, which it sees.

## Small matrices and operations on lanes

[`Mat{R, C, T}`](@ref Mat) is a small matrix in a vector register, and
`vmatmul(a, b, acc)` is `acc + a * b`. An 8 x 8 by 8 x 8 `Int8` product into
8 x 8 `Int32` is one instruction, and so is `transpose` of a
`Mat{8, 8, Int8}`.

`max` and `min` work lane by lane. `vwindow(a, b, r)` takes `N` lanes starting
at lane `r` of `a` followed by `b`, for a vector that does not start on a
register boundary.

Integer vectors also have `&`, `|`, `xor`, `~`, `<<` and `>>` by a literal, the
comparisons `vlt`, `vle`, `veq` and `vne`, `vselect(mask, a, b)` and
`vreinterpret(Vec{N, T}, v)`. The vector unit has an instruction for each at
some lane widths and counts only. The table lists the lane counts that
compile and compute the right result on an NPU2. IRON rejects the others by
name when the kernel is compiled.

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
shift. `<<` by `n` compiles to `n` additions, so keep left shifts short.
There is no integer division.

`*` of integer lanes uses the vector unit for 32 lanes of 8 or 16 bits, which costs 0.1
cycles an element on an NPU2, and for 16 or 32 lanes of 32 bits, which costs 0.5. An
addition of 16 lanes of `Int32` costs 0.08. Products of 64 lanes of 8 bits and of 16 lanes
of 16 bits are computed lane after lane and cost 3 cycles an element. Lanes of 64 bits have
no product.

Signed lanes narrow with saturation: `clamp(v, Int8)` or `clamp(v, Int16)` of
16, 32 or 64 lanes of `Int32`. `v % T` keeps the low bits instead, also in a
core that has such a `clamp`.

Of float vectors, 16 or 32 lanes of `BFloat16` compare with `vlt`, `vle` and
`veq`, as numbers. `Float32` lanes neither compare nor select; their bits do,
as `Int32` lanes.

## Functions of numbers on lanes

A `Vec` has methods for the functions that code for numbers calls. So a
kernel, a function fused with [`@fuse`](@ref), or a broadcast in a tile kernel
says `x^2`, `abs(x)` or `ifelse(x > 0, x, y)` of a vector as it would of a
number. Each works on whole vectors and none can throw. A number among the
operands is put in every lane and promoted as on the host: `x > 0` compares
in the type of `x`, but `x + 1` of `Int32` lanes asks for lanes of `Int64`,
which a core can neither store nor multiply. Write `x + Int32(1)`.

Few of these functions are instructions of the vector unit. The others are
built from what it has. The table says how, with the largest error measured
on an NPU2 against the host. "Exact" means the host's result for every value,
except for the sign of a zero.

| function | 16 lanes of `Float32` | `BFloat16` lanes |
|:---------|:----------------------|:-----------------|
| `-x` | the unit's negation of an accumulator; exact | the same, 16 or 32 lanes |
| `abs` | the larger of the bits of `x` and `-x`, as integers; exact | the same, 16 or 32 lanes |
| `copysign` | operations on the bits; exact | the same, 16 or 32 lanes |
| `sign` | selects by the integers ordered like the floats; a NaN gives `1` or `-1` | compares, 16 or 32 lanes; exact |
| `<`, `<=`, `==`, `!=` with `ifelse` | compare integers that are ordered like the floats, select bits; a NaN is ordered by its bits | the unit's comparisons, 16 or 32 lanes; no `!=` |
| `isnan`, `isinf`, `isfinite` with `ifelse` | compare the bits; exact | the same, 16, 32 or 64 lanes |
| `max`, `min`, `clamp` | integer `max` and `min` of the same integers; do not propagate a NaN | the unit's, 16 or 32 lanes |
| `NNlib.relu` | integer `max` of the bits and zero, exact; a NaN stays one, or gives zero if its sign bit is set; that of `Inf - Inf` on a core has none | the unit's `max`, 16 or 32 lanes; a NaN stays one |
| `x + y`, `x - y` | the unit's adder, within 1.5 last places of the larger operand | the nearest `BFloat16` to the sum, 16 or 32 lanes; a product among the operands is not rounded before it is added |
| `x * y`, `x^2`, `abs2`, `x^p` | eight `BFloat16` multiply-accumulates a product, within a relative 3e-7; three if one factor was widened from `BFloat16` or is a number that it holds, such as `3.0f0`, and one, which is exact, if both were | one multiplication, rounded to `BFloat16`, 16 or 32 lanes |
| `muladd`, `fma`, `evalpoly` | a product that starts from the third operand | one multiply-accumulate, rounded once |
| `inv`, `x / y` | Newton's iteration and a product, 3e-7; a quotient by a number is one product | as `Float32` |
| `inverse_sqrt` | the core's instruction for one number, lane after lane; 2e-7 | as `Float32` |
| `sqrt` | `x * inverse_sqrt(x)`, 5e-7; a NaN for a negative `x` | two multiply-accumulates with it, 16 lanes, or 32 in two halves |
| `round`, `floor`, `ceil`, `trunc` | the rounding of the unit's adder, `(abs(x) + 2^23) - 2^23`, corrected by one; exact | as `Float32` |
| `round(Int32, x)` and the like, `Vec{16,Int32}(x)`, `Vec{16,Float32}(n)` | the core compiler's conversion, lane after lane; exact | to and from `Int16`, 16 or 32 lanes |
| `exp`, `exp2`, `exp10` | 1.2e-5 | one unit in the last place |
| `tanh`, `expm1` | 3e-6, 8e-6; `@fastmath tanh` within 5e-6 of the value | one unit in the last place |
| `logistic` | within 5e-6 of the value, 1.5e-5 where it is small | one unit in the last place |
| `log`, `log2`, `log10`, `log1p` | 3e-6 | one unit in the last place |
| `sin`, `cos`, `sincos`, `tan` | within 2.5e-6 of the sine or cosine, for `x` up to 2e5 in magnitude | as `Float32` |
| `sinpi`, `cospi` | within 2.5e-6 of the value, for `x` up to 4e6 in magnitude | one unit in the last place, for every finite `x` |
| `IRON.erf`, `IRON.erfc` | within 3e-6 of the value | as `Float32` |
| `x^y` with a float | 1.2e-5 for `y` up to 4 in magnitude | as `Float32` |
| `sinh`, `cosh`; `asinh`, `acosh`, `atanh` | 1.2e-5; 3e-6 | as `Float32` |
| `atan`, `atan(y, x)`, `asin`, `acos` | within 3e-6 of the value | as `Float32` |

An error that is not said to be "of the value" is relative. The relative ones
hold for operands and results from 1e-30 in magnitude: below that the products
lose the last places.

Powers with an integer that is known when the kernel is compiled are products:
`x^8` is three. Other powers go through a logarithm, so `x^2.0` of a negative
lane is a NaN, where `x^2` is not. `IRON.inverse_sqrt(x)` is `1 / sqrt(x)` and
`IRON.logistic(x)` is `1 / (1 + exp(-x))`, on the host too. With NNlib loaded,
`NNlib.sigmoid` of a vector is `logistic`, and `NNlib.tanh_fast` is
`1 - 2 / (exp(2x) + 1)`, which is faster than `tanh` and within 5e-6 of the
value, not a relative 3e-6. `NNlib.swish` and `NNlib.gelu_tanh` of `BFloat16` lanes
take 16 or 32 and are within a last place too, down to `x = -87` and `x = -10`: a
smaller `x` is taken as that, and gives about `-1e-36` and `-1e-37`.

The functions that are within a last place are not always the nearest `BFloat16`,
which would take several times as long: convert to `Float32` lanes for more. They
take 32 lanes in the time of 16. A function of 32 `BFloat16` lanes that is computed
as `Float32` is computed in two halves.

`@fastmath` makes `tanh`, `exp` and `exp2` of `BFloat16` lanes the approximations that the
vector unit has instructions for, right to about four bits:

```julia
@fastmath c .= tanh.(a)
```

| `@fastmath` | relative error | 1024 elements, NPU2 (Strix) | without `@fastmath` |
|:------------|:---------------|:---------------------------|:--------------------|
| `tanh` | 8.2%, 1.8% beyond one | 137 cycles | 3365 cycles |
| `exp` | 8.6% up to 10 in magnitude, 36% up to 87 | 111 cycles | 2533 cycles |
| `exp2` | 6.2% | 137 cycles | 2376 cycles |

It changes no other function of a vector, and the functions of NNlib are the same with and
without it.

Of single `Float32` numbers `@fastmath` computes `+`, `-`, `*`, `/`, `inv`, `x^2`, `x^3` and
`tanh` as lanes: a sum takes about 15 cycles in place of 180, a product 40 in place of 110, and
the result is not always the nearest `Float32` but within 1.5 last places of the larger operand
for a sum, and a relative 3e-7 for a product and a quotient. What differs from the host for lanes,
in the list below, holds for these numbers too: a quotient by zero and a product that overflows
are a NaN, a divisor beyond about 1e38 gives a zero, and `x / 4` may be a last place off. A core
also computes the arithmetic of constants inside of `@fastmath`, so write such a constant as one
number, as `0.0009765625f0` for `1 / 1024`. For 1024 `BFloat16` elements in a tile kernel,

```julia
x = Float32.(t)
scale = IRON.inverse_sqrt(@fastmath(sum(x .* x) * 0.0009765625f0 + 1.0f-5))
y = BFloat16.(x .* scale)
```

takes 840 cycles with `@fastmath` and 1070 without it. The largest error was the same on eight
kinds of input, half a last place, which is that of the rounding to `BFloat16`.

A `sigmoid` or a softmax gets no coarse version by `@fastmath`: write one with these functions
where four bits are enough. This is `swish.(a)`, off by up to 0.021 and a zero for `x` from -6
down, in 853 cycles for 1024 elements in place of 4489:

```julia
@fastmath c .= 0.5f0 .* a .* (1.0f0 .+ tanh.(0.5f0 .* a))
```

Write `0.5f0 .* a` in the broadcast: in a function of one element `0.5f0 * x` is a `Float32`,
whose `tanh` stays accurate. In a tile kernel, a `swiglu`, the product of `a .* p` and the
`swish` of `a .* q`, is written the same way:

```julia
@fastmath c = (a .* p) .* (h -> h + h * tanh(h)).(0.5f0 .* a .* q)
```

It takes 777 cycles for 1024 elements in place of 5160. For 131072 normally distributed `a`, `p`
and `q` it was off by up to 0.4, where the values are up to 66 in magnitude, and by less than 0.07
for 999 of 1000. Where `a .* q` is far below zero the value is close to zero, and the result may
be a zero.

Five things differ from the host:

- The negation of a zero is a positive zero, and other functions may give a zero
  of the other sign too. `copysign` keeps the sign.
- The unit's arithmetic takes a subnormal number as zero. In a sum of `BFloat16`
  lanes it may count in part, so that the sum is off by up to `floatmin`.
  `tanh` of `BFloat16` lanes gives a zero of either sign for subnormal numbers,
  for `floatmin` and for `-0.0`.
- A product of `Float32` lanes with an infinity can be a NaN, as its factors are split into
  `BFloat16` parts, unless one factor is a number that a `BFloat16` holds, such as `0.5f0`,
  or both were widened from `BFloat16`. Sums, `max`, `min`, `ifelse` and products of `BFloat16` lanes take
  infinities as the host does, and `exp2` gives zero and infinity for them. `exp` gives
  the value at the end of its range. So scale the scores of a softmax before a mask
  makes some of them `-Inf`, not after.
- `max` and `min` do not propagate a NaN. Both this and the products of `Float32` as on
  the host would take several times as long. Where a kernel can meet such numbers and
  they matter, it says what it wants, as in `ifelse.(isnan.(a), a, max.(a, b))` or
  `ifelse.(isinf.(a), a, a .* scale)` for a positive `scale`.
- Nothing is an error: `sqrt` of a negative lane is a NaN, and a float that an
  integer type cannot hold converts to an unspecified integer.

The rows from the logarithms on are polynomials in products of `BFloat16`
limbs: 1 to 3 KB of a core's 16 KB of program each, and 100 to 300 ns for a
vector. Their docstrings say what a zero, an infinity or a number beyond their
range gives. With SpecialFunctions loaded, its `erf` and `erfc` of a vector are
IRON's. With NNlib loaded, its activations that are made of these functions
take a vector. A function of numbers that has no method for a `Vec` stops the
compilation with
```kernel ... always throws: `cbrt` has no method for (Vec{16, Float32})```.

A long function needs stack for the vectors it keeps. The `stack_size` of a
`Worker` is 1024 bytes unless it says otherwise, and `aiecc` names the size a
core needs when that is too little. One of the functions of the last rows
needs 1 to 5 KB of it.

## Operations on single numbers

Code that is not vectorized uses the scalar instructions of the core. Of
integers a kernel has `+`, `-`, `*`, `÷`, `%`, `&`, `|`, `xor`, `~`, the
comparisons, `abs`, `flipsign`, `count_ones`, `leading_zeros`,
`trailing_zeros`, and shifts by a literal or by an unsigned count. Of
`Float32` it has `+`, `-`, `*`, `/`, `muladd`, the comparisons, `abs`,
`copysign`, `max`, `min`, powers with a literal, and conversions to and from
integers. `BFloat16` has the same except `max`, `min` and the conversion from
an integer. `floor`, `round` and the other functions of
[Functions of numbers on lanes](@ref) are for vectors. `sqrt`,
`IRON.inverse_sqrt` and the rows from `exp` on take a single `Float32` or
`BFloat16` too, which is computed as a lane of a vector is. That is faster than
the arithmetic of single numbers: on NPU2 (Strix), `IRON.inverse_sqrt` of a
`Float32` takes about 15 cycles, and a division, which is a call of a library
routine, about 280.

## Microfloats

The microfloat formats (FP8 and the narrower FP6, FP4 and E8M0) are storage
formats: the hardware multiplies `BFloat16`. A microfloat tile is a tile of
bytes, one code in the low bits of each. A kernel decodes 32 codes at a time
to `BFloat16` by converting a vector:

```julia
codes = vload(Vec{32, Float8_E4M3FN}, a, i)   # a::Tile{Float8_E4M3FN, ...}
x = Vec{32, BFloat16}(codes)
```

Every format below is a subset of `BFloat16`, so the decoding is exact,
subnormals, infinities and NaNs included.

| package | types |
|:--------|:------|
| [Microfloats](https://github.com/JuliaMath/Microfloats.jl) | `Float8_E5M2`, `Float8_E4M3`, `Float8_E3M4`, `Float8_E4M3FN`, `Float8_E8M0FNU`, `Float8_E5M3FNU`, `Float6_E2M3FN`, `Float6_E3M2FN`, `Float4_E2M1FN`, and any type declared with `@microfloat` |
| [DLFP8Types](https://github.com/chengchingwen/DLFP8Types.jl) | `Float8_E4M3FN`, `Float8_E5M2`, `Float8_E4M3FNUZ`, `Float8_E5M2FNUZ` |

That is the only conversion a microfloat has: it works at 32 lanes, there is
no scalar conversion, and nothing converts to a microfloat. Another package's
type needs methods of [`mlir_eltype`](@ref) and [`microfloat_format`](@ref),
as the extensions in `ext/` define them.

Packed codes and MX blocks are read with [`vunpack`](@ref); see
[Operands in lower precision](@ref).
