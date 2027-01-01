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

## Launches do not wait

A product and an `@fuse` expression return as soon as their launches are
submitted. The launches of a task run in the order it submitted them, like
those of a stream in CUDA.jl. Reading an array on the host waits for the
launches that store into it, and writing one waits for those that use it. So a
program computes the same as if every launch waited.

To time launches, wait for them with [`IRON.@sync`](@ref):

```julia
@elapsed IRON.@sync @fuse C .= relu.(A * B)
IRON.synchronize()     # what `IRON.@sync` does after the expression
```

Without it, `@elapsed` measures only how long it takes to submit. Waiting
also throws the error of a launch that failed.

Both wait for the launches of the task that calls them, and not for those of
other tasks, including tasks it has spawned.
[`IRON.synchronize(y)`](@ref IRON.synchronize) waits for everything that uses
`y`, of any task. `IRON.run!` waits for its run unless it is called with
`async = true`.

The memory of an `Array` that an `NPUArray` was made of without a copy is the
exception: the host reads and writes it without telling, so it synchronizes
first (see [Arrays of the host's memory](@ref)).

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
IRON.synchronize()                           # wait for it
sum(Y)                                       # the host reads Y
```

The host and the NPU take turns, as with CUDA.jl. No launch waits because of a
wrapped array, so synchronize before the host reads or writes the `Array`, with
`IRON.synchronize()`, `IRON.synchronize(y)` or `IRON.@sync`. After that the
`Array` holds what the launches stored, and what the host then writes into it
is what the next launch loads. `Array(y)`, `copyto!` and `IRON.on_host(f, y)`
wait for what they need, like for any `NPUArray`. Every launch syncs the
wrapped arrays it is given, which costs about 0.01 ms per megabyte each way.
Under `@fuse` the launches run when the expression is done, so read and write
the `Array` outside the expression. Reading or writing it from another task
while a launch runs on it is undefined.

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
