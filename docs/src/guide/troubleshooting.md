```@meta
CurrentModule = IRON
```

# Troubleshooting

## Errors from arrays and `@fuse`

| Message | Cause | What to do |
|---|---|---|
| `Scalar indexing is disallowed` | code on the host indexes or iterates over an `NPUArray` | copy with `Array(x)`, or wrap a deliberate access in `@allowscalar` |
| `IRON: elementwise functions of NPUArrays run on the NPU only fused into a matrix product ...` | a broadcast over `NPUArray`s without a matrix product or convolution in it; IRON does not loop on the host | compute it on `Array(x)`, or make it part of a product under `@fuse` |
| ```IRON: `f` cannot be fused into a matrix product ...``` | `f` has no method for a `Vec`, or uses what the vector unit lacks | write `f` generically from what [Functions of numbers on lanes](@ref) lists (`max(x, zero(x))`, not a method for `Real`) |
| `IRON: this ... has no defined contents` | an earlier launch that was to store into the array failed | find the first error; store into the array again before reading it |
| `IRON: the destination of a matrix product cannot be one of its operands ...` | a product stores into one of its operands, or into a `reshape` of one | store into another array |

The products of an `@fuse` expression run when it ends, or when the host needs
one of their arrays. Their errors appear there.

## Results that differ from the host's

Small differences are expected, and each page says which:

- sums of `BFloat16` products can differ in the last bit, and `max` and `min`
  do not propagate NaNs ([Arithmetic](@ref));
- the functions of `Float32` vectors are accurate to between 2e-7 and 1.2e-5,
  and may give a zero of the other sign ([Functions of numbers on lanes](@ref));
- a fused `softmax` is within a relative 2e-5
  ([Softmax and other functions of columns](@ref));
- an MX array clamps the largest values of a block ([MX blocks](@ref)).

Products of `Int8` matrices are exact.

## The first call is slow

The first launch of a kind compiles a design. See [The first call](@ref) for
what a kind is and what is cached.

## Errors when a kernel or a design is compiled

| Message | Cause | What to do |
|---|---|---|
| a [`KernelError`](@ref) naming an operation and a line | the kernel does something a core cannot run: allocation, dynamic dispatch, an operation without a lowering, a vector operation at a lane count the vector unit lacks | write the line with what [Writing kernels](@ref) lists; a kernel returns `nothing` and writes its results to tiles |
| ```kernel ... always throws: `f` has no method for (Vec{16, Float32})``` | the kernel, or a function fused into a product, calls a function of numbers that a `Vec` does not have | use the functions that [Functions of numbers on lanes](@ref) lists, or build `f` from them |
| `failed to legalize operation 'vector.fma'` from `aiecc` | a vector width that the hardware does not have | use 16 lanes of `Float32`, or 16 or 32 of `BFloat16` (see [Vector kernels](@ref)) |
| ```IRON: `aiecc ...` failed``` | placement, routing or the compilation of a core failed; the message ends with the end of the log and its path | read the log; `IRON.compile(program; workdir = dir, verbose = true)` keeps `aie.mlir` and `aiecc.log` in `dir` |
| `IRON: mlir_aie_jll ... is loaded and ... is needed`, or the same for `AIE_LLVM_Toolchain_jll` | a build of the toolchain with which cores can compute wrong values; the compat bounds of a package cannot exclude a build | update both packages, as the message says, and start Julia again |
| `IRON: the code of core ... is ... bytes larger than the program memory of its tile` | the functions of a core are more than its 16 KiB of program memory hold; under `@fuse` those are the products or convolutions of a launch with what is fused into them | in a design of your own, fewer or smaller functions in the worker; under `@fuse`, simpler fused functions, or fewer products in one `@fuse` expression |
| `IRON: a core needs ... bytes of stack and has ...`, or `the cores need ... bytes of stack for the functions ...` | a kernel, or a fused function, keeps more vectors alive than the stack of a core holds | in a design of your own, raise the `stack_size` of the `Worker`; under `@fuse`, fuse a smaller function, or compute a part of it in a second statement |

## A slow kernel of your own

- **Alignment.** A vector load or store must start on a multiple of the
  vector's size, because the hardware rounds the address down. IRON rejects a
  subscript that it can see is misaligned. Any other subscript is right, but a
  slow one if the core compiler cannot see the multiple (see
  [Vector kernels](@ref)).
- **Scalar floating point** calls a library routine for most operations (see
  [Scalar floating point on a core](@ref)).
- **Products of `Float32` lanes** take eight instructions unless both factors
  are widened from `BFloat16` (see [Vector kernels](@ref)).

## Ruling things out

- `JULIA_OBJCACHE=0` in the environment turns the on-disk cache off, so every
  design is built again.
- [`IRON.empty_plans!()`](@ref empty_plans!) drops the plans of the session and
  closes their designs on the device.
- Without `@fuse`, every product is a launch of its own, and on host arrays
  the same function is plain Julia, which gives a reference to compare with.
- `generate_mlir(program)` prints the MLIR of a design of your own, and needs
  no NPU.
