```@meta
CurrentModule = IRON
```

# Troubleshooting

## Errors when a kernel or a design is compiled

| Message | Cause | What to do |
|---|---|---|
| a [`KernelError`](@ref) naming an operation and a line | the kernel does something a core cannot run: allocation, dynamic dispatch, an operation without a lowering, a vector operation at a lane count the vector unit lacks | write the line with what [Writing kernels](@ref) lists; a kernel returns `nothing` and writes its results to tiles |
| ```kernel ... always throws: `f` has no method for (Vec{16, Float32})``` | the kernel, or a function fused into a product, calls a function of numbers that a `Vec` does not have | use the functions that [Functions of numbers on lanes](@ref) lists, or build `f` from them |
| `failed to legalize operation 'vector.fma'` from `aiecc` | a vector width that the hardware does not have, or a `Float32` multiply whose operands are not widened from `BFloat16` | use 16 lanes of `Float32`, or 16 or 32 of `BFloat16`, and widen vectors, not scalars (see [Vector kernels](@ref)) |
| ```IRON: `aiecc ...` failed``` | placement, routing or the compilation of a core failed; the message ends with the end of the log and its path | read the log; `IRON.compile(program; workdir = dir, verbose = true)` keeps `aie.mlir` and `aiecc.log` in `dir` |
| `IRON: the code of core ... is ... bytes larger than the program memory of its tile` | the functions of a core are more than its 16 KiB of program memory hold; under `@fuse` those are the products or convolutions of a launch with what is fused into them | in a design of your own, fewer or smaller functions in the worker; under `@fuse`, simpler fused functions, or fewer products in one `@fuse` expression |
| `IRON: the cores need ... bytes of stack` | a fused function keeps more vectors alive than the tiles of a core leave room for | fuse a smaller function, or compute a part of it in a second statement |

## Wrong results from a kernel of your own

- **Stack.** A core's stack shares its 64 KiB with the FIFO buffers and nothing
  checks it. A kernel that keeps many vector registers live spills past the
  default 1 KiB and corrupts a buffer silently. Raise `stack_size` of the
  `Worker`, or shorten the unrolled code, if results go wrong as a kernel grows.
- **Alignment.** A vector load or store must start on a multiple of the
  vector's size, because the hardware rounds the address down. IRON rejects a
  subscript it can see is misaligned, and cannot see one that is computed at
  run time.
- **Rounding of scalar floats.** IRON replaces the scalar float operations that
  the compiler of the cores rounds wrongly (see
  [Scalar floating point on a core](@ref)), so a scalar kernel computes what
  the host computes.

## Results that differ from the host's

- The `Float32` accumulation of the vector unit does not always round to
  nearest, so a sum can differ from the host's in its last bit. Compare with a
  tolerance. Products of `Int8` matrices are exact.
- `max` and `min` of `Float32` vectors compare bit patterns, which orders NaNs
  by their bits and does not propagate them. So do `<`, `clamp` and `sign`.
- The vector unit's negation gives a positive zero for a zero, so `-x`, `round`
  and `copysign` never give a negative zero.
- `tanh`, `exp`, `sqrt` and the other functions of `Float32` vectors are built
  from `BFloat16` multiply-accumulates and are accurate to between 2e-7 and 1e-5;
  [Functions of numbers on lanes](@ref) has the bound of each.
- A fused `softmax` is within a relative 2e-5 of the exact one, and
  probabilities below 1e-27 come out as about that.
- An MX array clamps the largest values of a block as the specification says;
  see [MX blocks](@ref) for `clamp = false`.

## Errors from arrays and `@fuse`

| Message | Cause | What to do |
|---|---|---|
| `Scalar indexing is disallowed` | code on the host indexes or iterates over an `NPUArray` | copy with `Array(x)`, or wrap a deliberate access in `@allowscalar` |
| `IRON: elementwise functions of NPUArrays run on the NPU only fused into a matrix product ...` | a broadcast over `NPUArray`s without a matrix product or convolution in it; IRON does not loop on the host | compute it on `Array(x)`, or make it part of a product under `@fuse` |
| ```IRON: `f` cannot be fused ...``` | `f` has no method for a `Vec`, or uses what the vector unit lacks | write `f` generically from what [Functions of a product](@ref) lists (`max(x, zero(x))`, not a method for `Real`) |
| `IRON: this ... has no defined contents` | an earlier launch that was to store into the array failed, or the array was never written | find the first error; store into the array again before reading it |
| a `VerifierError` when an `@fuse` expression ends | the IR of the expression breaks a rule of IRON's own | this is a bug in IRON; please report it with the expression |

Errors of the products of an `@fuse` expression appear where the products run:
at the end of the expression, or earlier where the host first reads one of
their arrays.

## The first call is slow

The first product of a kind compiles a design, which takes `aiecc` several
seconds once per machine, and the first product of a process compiles the
Julia code that plans it and emits its design: roughly 12 to 14 s with the
design in the on-disk cache and 15 to 18 s without, on the machine these were
measured on. See [Compiling ahead of time](@ref).

## Ruling things out

- `IRON.SHAPE_GENERIC[] = false` gives every launch a design made for its
  sizes. If a wrong result goes away, the problem is in the shape-generic
  design and not in your function.
- `JULIA_OBJCACHE=0` in the environment turns the on-disk cache off, so every
  design is built again.
- [`IRON.empty_plans!()`](@ref empty_plans!) drops the plans of the session and
  closes their designs on the device.
- Without `@fuse`, every product is a launch of its own, and on host arrays
  the same function is plain Julia, which gives a reference to compare with.

The developer documentation has more on looking at each step:
[Debugging](@ref).
