```@meta
CurrentModule = IRON
```

# Arrays and matrix products

## `NPUArray`

An [`NPUArray`](@ref) is an array in memory that the NPU reads and writes. Make
one from a host array or allocate it, and copy it back with `Array`:

```julia
using IRON, BFloat16s

A = NPUArray(BFloat16.(randn(Float32, 512, 784)))   # copy a host array
C = NPUArray{Float32}(undef, 512, 1024)             # contents not defined yet
fill!(C, 0)
Array(C)                                            # back on the host
```

An `NPUArray` is for launches to compute on, not for loops on the host.
Indexing single elements is an error unless you wrap it in `@allowscalar`.
Broadcasting over `NPUArray`s without a matrix product in the expression is an
error too, not a loop on the host. `reshape` gives another array of the same
memory with other dimensions.

## Matrix products

`*` and `mul!` multiply `NPUArray` matrices of `BFloat16` (summed in
`Float32`) or `Int8` (summed in `Int32`) on the NPU:

```julia
B = NPUArray(BFloat16.(randn(Float32, 784, 1024)))
C = A * B                        # NPUArray{Float32}, 512 x 1024
mul!(C, A, B)                    # into an array that exists
```

A product runs a design on all 32 cores. The design is compiled for the sizes
of the matrices the first time, which takes many seconds, and is kept in the
session and on disk (see [Performance and caching](@ref)).

To apply a function to a product, such as a bias and an activation, use
[`@fuse`](@ref "`@fuse` and networks"): the cores then apply it before they
send the result.

## Sizes

Any sizes work. The cores compute on tiles of up to 64 x 64. A product's rows
are spread over the columns of the NPU and its columns, the batch of a
network, over the four cores of each column. Where an array does not divide
into tiles, IRON first lets the last tiles overlap their neighbors or makes
the tiles narrower. What is left is copied to and from a zero-padded buffer
around the launch: an odd number of rows, fewer rows than a tile, or a batch
with no suitable divisor. In a network that copy is typically the last layer's
few rows and nothing else.

`Int8` products are made of whole tiles, so their sizes are padded unless they
are multiples of 16 rows and 32 columns.

## Parts of an array on the host

`Array(a)` and `copyto!` move all of an array. [`IRON.on_host`](@ref) calls a
function with the host's `Array` of the same memory, to read or write a part of
it, such as a row that is appended to a cache:

```julia
IRON.on_host(keys) do data
    data[t, :] .= key
end
```

With `read = false` the host does not fetch what the NPU last stored: that is
for a function that writes all of the array. With `write = false` the NPU is
not given the array again. Called with an `Array`, `on_host` calls the function
with that, so the same code runs on the CPU.

## Arrays of the host's memory

The NPU uses the memory of the system, so an `NPUArray` does not have to be a
copy. `unsafe_wrap(NPUArray, A)` makes one of the memory of an `Array`, as
`unsafe_wrap(CuArray, A)` of CUDA.jl does on a device with unified memory. The
driver takes memory that starts at a multiple of 4096 bytes, a page, and nothing
else may be in its last cache line of 64 bytes. [`IRON.aligned_array`](@ref)
allocates such an array of any size; any other is an `ArgumentError`, not a copy:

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
the expression is done, so read and write the `Array` outside the expression.
Reading or writing it from another task while a launch runs on it is undefined.

Every launch waits until it is done, for now. Do not rely on that for wrapped
arrays: launches are to become asynchronous, as those of CUDA.jl are. Access
through `IRON.on_host(f, x)` is right in either case.

The `NPUArray` holds on to the `Array`, so either can be dropped first. Do not
resize the `Array`: launches on the `NPUArray` are errors then.

In the other direction, `unsafe_wrap(Array, a)` is the host's `Array` of the
memory of any `NPUArray`, with no sync. Prefer [`IRON.on_host`](@ref), which
syncs around a function.

## Arithmetic

- Products of `Int8` matrices are exact.
- The vector unit's `Float32` sums do not always round to nearest. A sum can
  differ from IEEE arithmetic in its last bit, so compare `BFloat16` results
  with a tolerance.
- `max` and `min` of `Float32` vectors compare bit patterns as integers. That
  orders NaNs by their bits and does not propagate them.

[Troubleshooting](@ref) lists the other differences from the host.
