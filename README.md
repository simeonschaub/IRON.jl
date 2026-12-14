# IRON

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://simeonschaub.github.io/IRON.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://simeonschaub.github.io/IRON.jl/dev/)
[![Build Status](https://github.com/simeonschaub/IRON.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/simeonschaub/IRON.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/simeonschaub/IRON.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/simeonschaub/IRON.jl)

Program AMD NPUs from Julia, on top of [MLIR-AIE](https://github.com/Xilinx/mlir-aie).

A design is described with object FIFOs and workers, following the structure of
MLIR-AIE's Python IRON API. The difference is the compute kernel: instead of
writing it in a tracing DSL or in C++, you write an ordinary Julia function.
It is type-inferred, structurized with
[IRStructurizer](https://github.com/simeonschaub/IRStructurizer.jl) and lowered to
`scf`/`arith`/`memref` through [MLIR.jl](https://github.com/JuliaLabs/MLIR.jl),
then spliced into the `aie.core` body.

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
using `xrt_jll` and `xrt_cxxwrap_jll`.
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

Supported inside a kernel: `for` loops over ranges, `if`/`else`, and integer and
floating-point arithmetic on tile elements (see `ARITH_OPS` in `src/kernel.jl`).
Kernels must return `nothing` and communicate through the tiles they write. A
call with no registered lowering is an error rather than a silently wrong kernel.

## Element types

A kernel is generic in its element type: `examples/matmul.jl` writes one
`matmul!` and compiles it for each of

| Julia | MLIR | multiply-accumulate on a core |
|---|---|---|
| `Int32` | `i32` | `arith.muli` / `arith.addi` |
| `Float16` | `f16` | in f32, through compiler-rt calls -- see below |
| `BFloat16` | `bf16` | in f32, through compiler-rt calls -- see below |
| `Float32` | `f32` | `arith.mulf` / a call of `__addsf3` |
| `Float8_E4M3FN`, `Float8_E5M2` | `f8E4M3FN`, `f8E5M2` | storage only -- see below |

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
combination the MAC is built out of. `Int16 -> Int32` stops in peano (`unable to
legalize <16 x s32> G_MUL` -- the MAC widens i16 internally, so there is no i32
vector multiply for an aievec op to sit on), and FP8 stops in aiecc.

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
has -- for i16 that is `arith.muli : vector<16xi32>`, which reaches peano
unclaimed.

`Vec` is IRON's own rather than `SIMD.Vec`, whose element type must come from a
fixed list that `BFloat16` is not on -- and bf16 is not incidental here but the
only way to a float multiply. Like `Tile`, it is a marker type that is never
constructed; its operators exist to be inferred. It does carry one unread field,
because a type with a single inhabitant lets inference fold every intrinsic's
result into that constant before the kernel compiler sees it.

The FP8 formats are different, in a way worth knowing about. Their Julia
packages implement arithmetic and conversion in software, since a CPU has no
FP8, so inferring a kernel against those methods buries one hardware conversion
under a few hundred integer ops. IRON therefore infers kernels under its own
`AbstractInterpreter` with an overlay method table (`src/interpreter.jl`) that
replaces just the FP8 conversions with an intrinsic, leaving everything else
alone. `Float32(a[i, k])` then emits one `arith.extf`.

FP8 arithmetic itself is deliberately not overlaid. The hardware computes in f16
or f32 and uses FP8 as a storage format, which is the split cuTile makes too, so
a kernel converts on load and accumulates in a wider type:

```julia
function matmul_fp8!(a::Tile{Float8_E4M3FN,...}, b::..., c::Tile{Float32,...})
    acc = zero(Float32)
    for k in 1:K
        acc += Float32(a[i, k]) * Float32(b[k, j])   # arith.extf, then f32 math
    end
end
```

FP8 comes from either [DLFP8Types](https://github.com/chengchingwen/DLFP8Types.jl)
or [Microfloats](https://github.com/JuliaMath/Microfloats.jl), attached through
package extensions in `ext/`. Add an element type by overloading `mlir_eltype`,
and `bitwidth` too if it is sub-byte. Formats MLIR 18 lacks (the FNUZ variants,
`Float8_E8M0FNU`, `Float6_*`, `Float4_*`) raise an unsupported-type error rather
than being mapped onto a neighbouring format.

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
with the FIFO buffers and nothing checks it: a kernel that keeps many vector
registers live spills past the default 1 KiB and corrupts a buffer silently, so
raise `stack_size` or shorten the unrolled code if results go wrong as a kernel
grows. And a vector load or store must start on a multiple of the vector's size,
because the hardware rounds the address down; IRON rejects a subscript it can see
is misaligned.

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

## The aie dialect

MLIR.jl links against upstream MLIR, which has no `aie`/`aiex` dialect. Rather
than build bindings for them, the context allows unregistered dialects and the
ops are constructed generically in `src/dialects.jl`. MLIR keeps an opaque
properties slot on unregistered ops, so `<{...}>` inherent attributes, and
`#aie<...>` attributes and `!aie.<...>` types, all round-trip through the textual
form for `aie-opt` to parse with the real dialects registered.

Two details are load-bearing. Inherent attributes must be set with
`mlirOperationSetInherentAttributeByName` rather than passed as discardable
attributes: the generic parser only moves `<{...}>` into an op's properties, so a
misplaced attribute reappears as "missing" at verification. And the upstream ops
print with their custom assembly while the `aie` ops print generically, since
this context lacks the dialect; `aie-opt` accepts either.
