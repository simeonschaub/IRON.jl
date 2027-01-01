```@meta
CurrentModule = IRON
```

# Troubleshooting

## Errors from arrays and `@fuse`

| Message | Cause | What to do |
|---|---|---|
| `Scalar indexing is disallowed` | code on the host indexes or iterates over an `NPUArray` | copy with `Array(x)`, or wrap a deliberate access in `@allowscalar` |
| `IRON: a broadcast over NPUArrays runs on the NPU only under @fuse ...` | a broadcast over `NPUArray`s without a matrix product or convolution in it; IRON does not loop on the host | compute it on `Array(x)`, or make it part of a product under `@fuse` |
| ```IRON: `f` cannot be fused ...``` | `f` has no method for a `Vec`, or uses what the vector unit lacks | write `f` generically from what [Functions of a product](@ref) lists (`max(x, zero(x))`, not a method for `Real`) |
| `IRON: this ... has no defined contents` | an earlier launch that was to store into the array failed, or the array was never written | find the first error; store into the array again before reading it |
| a `VerifierError` when an `@fuse` expression ends | the IR of the expression breaks a rule of IRON's own | this is a bug in IRON; please report it with the expression |

Errors of the stages of a function under `@fuse` appear where they run: when
the function returns.

## Errors from tile kernels

A tile kernel that cannot be compiled, or a launch that does not fit, is an
error that names the line of the kernel and says what is wrong. A part from
`nt.extract` cannot be changed in place, and its tile cannot be changed while
the part is still read; either is such an error.

| Message | Cause | What to do |
|---|---|---|
| `the load at ... has an index along dimension 2 that is not a sum of constant multiples of ...` | the index of a load or a store is computed from data, or is a product of two values that vary | compute the index from `nt.bid`, loop counters, integer arguments and sizes only (see [What a kernel may contain](@ref)) |
| `a core of this tile design needs ... bytes of its 65536` | the tiles are too large: a core holds two buffers for each stream and the tiles the kernel keeps | choose smaller tiles; [`nt.candidates`](@ref) lists what fits |
| `a core cannot divide a 64-bit integer that is never negative by a constant` | `÷`, `cld` or `fld` of a `UInt64`, or of an `Int` that the core compiler knows not to be negative, by a constant such as 3; a division by 4 compiles, as does one of `nt.bid(2)`, and one for the index of a load or store is not the core's | divide `Int32`s: `mod1(nt.bid(2), H % Int32)` for an argument `H`, and `Int32(3)` for a literal (see [What a kernel may contain](@ref)) |
| `the code of the tile kernels ... does not fit the program memory of a core` | the kernels of a design are more than 16 KiB of code together | fewer kernels in one program or one [`nt.design`](@ref) |
| `... has no method for a tile of Float32: a function of tiles is applied to ...` | a broadcast applies a function that the vector unit does not have | use the functions that [Functions of numbers on lanes](@ref) lists |
| `this launch has ... arrays, and a launch has 15 host buffers besides ...` | a launch has 16 host buffers, one of which IRON uses | split the program into two launches |

If a kernel is slow, read the report of [`IRON.@device_code_tiles`](@ref):
it lists the pieces of each transfer, the padding and every copy that a core
makes (see [Making a kernel fast](@ref)).

## Results that differ from the host's

Small differences are expected, and each page says which:

- sums of `BFloat16` products can differ in the last bit, and `max` and `min`
  do not propagate NaNs ([Arithmetic](@ref));
- the functions of `Float32` vectors are accurate to between 2e-7 and 1e-5,
  and a zero may have the other sign ([Functions of numbers on lanes](@ref));
- a fused `softmax` is within a relative 2e-5
  ([Softmax and other functions of columns](@ref));
- an MX array clamps the largest values of a block ([MX blocks](@ref)).

Products of `Int8` matrices are exact.

## The first call is slow

The first launch of a kind compiles a design and the Julia code that plans
it. See [The first call](@ref) for what it takes and what is cached.

## Errors when a low-level kernel or a design is compiled

| Message | Cause | What to do |
|---|---|---|
| a [`KernelError`](@ref) naming an operation and a line | the kernel does something a core cannot run: allocation, dynamic dispatch, an operation without a lowering, a vector operation at a lane count the vector unit lacks | write the line with what [Writing kernels](@ref) lists; a kernel returns `nothing` and writes its results to tiles |
| ```kernel ... always throws: `f` has no method for (Vec{16, Float32})``` | the kernel, or a function fused into a product, calls a function of numbers that a `Vec` does not have | use the functions that [Functions of numbers on lanes](@ref) lists, or build `f` from them |
| `failed to legalize operation 'vector.fma'` from `aiecc` | a vector width that the hardware does not have, or a `Float32` multiply whose operands are not widened from `BFloat16` | use 16 lanes of `Float32`, or 16 or 32 of `BFloat16`, and widen vectors, not scalars (see [Vector kernels](@ref)) |
| ```IRON: `aiecc ...` failed``` | placement, routing or the compilation of a core failed; the message ends with the end of the log and its path | read the log; `IRON.compile(program; workdir = dir, verbose = true)` keeps `aie.mlir` and `aiecc.log` in `dir` |
| `IRON: mlir_aie_jll ... is loaded and ... is needed`, or the same for `AIE_LLVM_Toolchain_jll` | a build of the toolchain with which cores can compute wrong values; the compat bounds of a package cannot exclude a build | update both packages, as the message says, and start Julia again |
| `IRON: the code of core ... is ... bytes larger than the program memory of its tile` | the functions of a core are more than its 16 KiB of program memory hold; under `@fuse` those are the products or convolutions of a launch with what is fused into them | in a design of your own, fewer or smaller functions in the worker; under `@fuse`, simpler fused functions, or fewer products in one `@fuse` expression |
| `IRON: a core needs ... bytes of stack and has ...`, or `... needs ... bytes of stack, and the tiles of a core leave it ...` | a kernel, or a fused function, keeps more vectors alive than the stack of a core holds | in a design of your own, raise the `stack_size` of the `Worker`; in a tile kernel, use smaller tiles; under `@fuse`, fuse a smaller function, or compute a part of it in a second statement |

## Wrong results from a low-level kernel of your own

- **Stack.** A core's stack shares its 64 KiB with the FIFO buffers. A kernel that
  keeps many vector registers live needs more than the default 1 KiB; `compile`
  then fails and names the size. Raise `stack_size` of the `Worker`, or shorten
  the unrolled code.
- **Alignment.** A vector load or store must start on a multiple of the
  vector's size, because the hardware rounds the address down. IRON rejects a
  subscript it can see is misaligned, and cannot see one that is computed at
  run time. Any other subscript is right, but a slow one if the core compiler
  cannot see the multiple (see [`vload`](@ref)).
## Ruling things out

- `JULIA_OBJCACHE=0` in the environment turns the on-disk cache off, so every
  design is built again.
- [`IRON.empty_plans!()`](@ref empty_plans!) drops the plans of the session and
  closes their designs on the device.
- Without `@fuse`, every product is a launch of its own, and on host arrays
  the same function is plain Julia, which gives a reference to compare with.

The developer documentation has more on looking at each step:
[Debugging](@ref).
