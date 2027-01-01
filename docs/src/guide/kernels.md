```@meta
CurrentModule = IRON
```

# Writing kernels

This page and the next describe the low level of IRON: you write the program
of each core and connect the cores by hand, as in MLIR-AIE's Python IRON API.
Matrix products and [`@fuse`](@ref "`@fuse` and networks") need none of it:
they build such designs for you. The functions of numbers on vectors that this
page lists are also what a fused function can use.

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
keyword that is passed to `aiecc`, and `workdir` to keep the build. IRON needs
`mlir_aie_jll` 1.5.0+4 and `AIE_LLVM_Toolchain_jll` 22.0.0+5 or later, and
`compile` says so if one is older.

## What a kernel can do

A [`Tile{T, Dims}`](@ref Tile) stands for a buffer of the core, and is indexed
from 1 like an `Array`. A kernel can use `for` loops over integer ranges,
`while` loops, `if`/`else`, and integer and floating-point arithmetic on the
elements of tiles. The bounds of a range can come from tile elements at run
time. A stepped range needs a positive step that is known when the kernel is
compiled. A kernel returns `nothing` and communicates through the tiles it
writes. Functions are inlined, whatever their size.

A loop can end at one place only. So it cannot have a `break`, a `return`, or
an operation that may throw, such as `Int32(i)` (write `i % Int32`). The
condition of a `while` cannot have `&&`. `&` works instead only if the second
part is safe to compute when the first is false: in
`while i <= n && a[i] > 0`, `&` would read `a[n + 1]`, past the end of the
tile.

An operation that a core cannot run, such as an allocation or a dynamic
dispatch, raises a [`KernelError`](@ref) that names it and the line.

## Element types

A kernel is generic in its element type: `examples/matmul.jl` writes one
`matmul!` and compiles it for several.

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
column of the result at a time (as `matmul_vec!` in
`examples/matmul_vectorized.jl`):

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

Two rules shape such a kernel. Breaking the first is an error, and breaking
the second costs time:

- **The vector width is the hardware's.** Registers have 512 bits. A
  floating-point multiply-add works for 16 lanes of `Float32`, and for 16 or
  32 lanes of `BFloat16`. Another width stops `aiecc` with
  `failed to legalize operation 'vector.fma'`.
- **Widen the vectors, not the scalar.** The unit multiplies `BFloat16` and
  accumulates in `Float32`. It has no `Float32` multiplier. A `Float32`
  product is one instruction only when both factors are vectors widened from
  `BFloat16`, as `Vec{M, Float32}(av)` above. Converting the number `b[k, j]`
  to `Float32` first and then putting it in every lane gives a product of
  `Float32` lanes, which IRON builds from eight instructions.

An integer multiply-add needs no widening.

A vector load or store must start on a multiple of the vector's size, because
the hardware rounds the address down. IRON rejects a subscript that it can see
is misaligned. Any other subscript is right, but one that the core compiler
cannot see to be aligned can be several times slower. It sees that `i` is in a
loop such as `for i in 1:16:n`. There a load and the step of its address are
one instruction, for up to six addresses in a loop. The subscripts may add
constants to `i` and multiply it by them, but `i * i` is computed in every
iteration.

## Small matrices and operations on lanes

[`Mat{R, C, T}`](@ref Mat) is a small matrix in a vector register, and
`vmatmul(a, b, acc)` is `acc + a * b`. An 8 x 8 by 8 x 8 `Int8` product into
8 x 8 `Int32` is one instruction, and so is `transpose` of a
`Mat{8, 8, Int8}`.

`max` and `min` work lane by lane. `vwindow(a, b, r)` takes `N` lanes starting
at lane `r` of `a` followed by `b`, for a vector that does not start on a
register boundary.

Integer vectors also have `&`, `|`, `xor`, `~`, `<<` and `>>` by any count, the
comparisons `vlt`, `vle`, `veq` and `vne`, `vselect(mask, a, b)` and
`vreinterpret(Vec{N, T}, v)`. The vector unit has an instruction for each at
some lane widths and counts only. The table lists the lane counts that
compile and compute the right result on an NPU2. IRON rejects the others of
`<<`, `>>`, `&`, `|`, `abs`, `sign` and the comparisons by name when the kernel
is compiled.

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
shift. Unsigned lanes therefore take a count that is known only when the core
runs as an unsigned number (`v << (n % UInt32)`), which cannot be negative.
`<<` by `n` compiles to `n` additions, so keep left shifts short. There is no
integer division.

Signed lanes narrow with saturation: `clamp(v, Int8)` or `clamp(v, Int16)` of
16, 32 or 64 lanes of `Int32`. `v % T` keeps the low bits instead, also in a
core that has such a `clamp`.

Of float vectors, 16 or 32 lanes of `BFloat16` compare with `vlt`, `vle` and
`veq`, as numbers: negative zero is equal to zero, and a NaN is neither less
than nor equal to anything. `Float32` lanes neither compare nor select; their
bits do, as `Int32` lanes.

## Functions of numbers on lanes

A `Vec` has methods for the functions that code for numbers calls. So a
kernel, or a function fused with [`@fuse`](@ref), says `x^2`, `abs(x)` or
`ifelse(x > 0, x, y)` of a vector as it would of a number. Each works on whole
vectors and none can throw.

A number among the operands is put in every lane, converted to the common
type first. So `x > 0` of float lanes compares in the type of `x`. That is not
always what the host does, which compares an integer and a float exactly:
`x < 16777217` of `Float32` lanes compares with `16777216`. `x > 0` or `x + 1`
of `Int32` lanes promotes to lanes of `Int64`, which a core can neither store
nor multiply: write `x > Int32(0)`. A signed integer compared with an unsigned
one of the same width or wider is an error.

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
| `max`, `min`, `clamp` | integer `max` and `min` of the same integers; do not propagate a NaN | the unit's, 16 or 32 lanes |
| `x * y`, `x^2`, `abs2`, `x^p` | eight `BFloat16` multiply-accumulates a product, within a relative 3e-7 | one multiplication, rounded to `BFloat16`, 16 or 32 lanes |
| `muladd`, `fma`, `evalpoly` | a product that starts from the third operand | one multiply-accumulate |
| `inv`, `x / y` | Newton's iteration and a product, 3e-7; a quotient by a number is one product | as `Float32` |
| `inverse_sqrt` | the core's instruction for one number, lane after lane; 2e-7 | as `Float32` |
| `sqrt` | `x * inverse_sqrt(x)`, 5e-7; a NaN for a negative `x` | two multiply-accumulates with it |
| `round`, `floor`, `ceil`, `trunc` | the rounding of the unit's adder, `(abs(x) + 2^23) - 2^23`, corrected by one; exact | as `Float32` |
| `round(Int32, x)` and the like, `Vec{16,Int32}(x)`, `Vec{16,Float32}(n)` | the core compiler's conversion, lane after lane; exact | to and from `Int16`, 16 or 32 lanes |
| `exp`, `exp2`, `exp10` | 1.2e-5, `exp2` above 127.5 1.3e-5 | one unit in the last place |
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
`IRON.logistic(x)` is `1 / (1 + exp(-x))`; these two, `IRON.erf` and `IRON.erfc`
are functions of numbers on the host too. With NNlib loaded its activations take
a vector, and with SpecialFunctions its `erf` and `erfc`. A function of
`BFloat16` lanes that is computed as `Float32` takes 32 lanes in two halves. The
docstrings give the ranges of the functions, and their results at zeros,
infinities and NaNs.

`@fastmath` makes `tanh`, `exp` and `exp2` of `BFloat16` lanes the approximations that the
vector unit has instructions for, right to about four bits:

```julia
for i in 1:32:1024
    vstore!(@fastmath(tanh(vload(Vec{32, BFloat16}, a, i))), c, i)
end
```

| `@fastmath` | relative error | 1024 elements, NPU2 (Strix) | without `@fastmath` |
|:------------|:---------------|:---------------------------|:--------------------|
| `tanh` | 8.2%, 1.8% beyond one | 203 cycles | 3495 cycles |
| `exp` | 8.6% up to 10 in magnitude, 36% up to 87 | 238 cycles | 2627 cycles |
| `exp2` | 6.2% up to 126 in magnitude | 203 cycles | 2566 cycles |

Apart from these, it changes only the `tanh` of `Float32` lanes and of a single `Float32`,
as the table above says. `IRON.logistic` and NNlib's activations are the same with and
without it. Under `@fuse` the macro comes second, and a function is applied to the `Float32`
sums of the product: `@fuse @fastmath C .= tanh.(BFloat16.(A * B))` takes the approximation,
and `tanh.(A * B)` the faster `tanh` of `Float32` lanes.

Four things differ from the host:

- The negation of a zero is a positive zero, and other functions may give a zero
  of the other sign too. `copysign` keeps the sign.
- The unit's arithmetic takes a subnormal number as zero, and a function of
  `BFloat16` lanes may give zero where its value is near `floatmin`.
- An infinity does not stay one through a product of `Float32` lanes, which
  gives a NaN. `max`, `min` and `exp2` take infinities as the host does.
- Nothing is an error: `sqrt` of a negative lane is a NaN, and a float that an
  integer type cannot hold converts to an unspecified integer.

A function of numbers that has no method for a `Vec` stops the compilation with
```kernel ... always throws: `cbrt` has no method for (Vec{16, Float32})```.

A long function needs stack for the vectors it keeps. The `stack_size` of a
`Worker` is 1024 bytes unless it says otherwise, and `compile` names the size
a core needs when that is too little.

## Operations on single numbers

Code that is not vectorized uses the scalar instructions of the core. Of
integers a kernel has `+`, `-`, `*`, `÷`, `%`, `&`, `|`, `xor`, `~`, the
comparisons, `cmp`, `abs`, `sign`, `flipsign`, `count_ones`, `leading_zeros`,
`trailing_zeros`, and shifts by any integer count. Of `Float32` it has `+`,
`-`, `*`, `/`, `muladd`, the comparisons, `cmp`, `isless`, `isequal`, `isnan`,
`isinf`, `isfinite`, `abs`, `sign`, `copysign`, `max`, `min`, powers with a
literal integer from -2 to 3, and conversions to and from integers of 32 bits
or fewer. `BFloat16` has the same except `max` and `min`. Of `Float64` it has
the comparisons, `-x`, `abs` and `copysign`, but not `max` or `min`.

`sqrt` and the functions from `exp` on in the
[table for lanes](@ref "Functions of numbers on lanes") take a single `Float32`
or `BFloat16` too, in the time that a vector takes. The rounding functions are for
vectors.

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
subnormals, infinities and NaNs included. A format that is not is rejected
when the kernel is compiled.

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
