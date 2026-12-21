```@meta
CurrentModule = IRON
```

# Arrays and matrix products

## `NPUArray`

An [`NPUArray`](@ref) is an array in memory that the NPU reads and writes, an
XRT buffer. It is made from a host array or allocated, and copied back with
`Array`:

```julia
using IRON, BFloat16s

A = NPUArray(BFloat16.(randn(Float32, 512, 784)))   # copy a host array
C = NPUArray{Float32}(undef, 512, 1024)             # contents not defined yet
fill!(C, 0)
Array(C)                                            # back on the host
```

It is for launches to compute on, not for loops on the host: indexing single
elements is an error unless it is wrapped in `@allowscalar`, and broadcasting
over `NPUArray`s without a matrix product in the expression is an error and not
a loop on the host. `reshape` gives another array of the same buffer with other
dimensions; what is stored through one is read through the other, under `@fuse`
too.

## Matrix products

No design has to be written to multiply matrices. `*` and `mul!` on
`NPUArray` matrices of `BFloat16` (accumulated in `Float32`) or `Int8` (in `Int32`)
run a design on the whole array, compiled the first time and kept,
in the session and on disk:

```julia
using IRON, BFloat16s

A = NPUArray(BFloat16.(randn(Float32, 512, 784)))
B = NPUArray(BFloat16.(randn(Float32, 784, 1024)))
C = A * B                        # NPUArray{Float32}, 512 x 1024
mul!(C, A, B)
```


The design is compiled the first time a product of its kind is computed, which
takes `aiecc` several seconds, and most products need no design of their own
sizes (see [Performance and caching](@ref)).

## Sizes

Sizes are free. The design works on tiles of up to 64 x 64, with a product's rows
spread over the columns of the array and the batch over its rows, and takes the
matrices where they are whenever their sizes allow it: blocks of rows overlap when
the number of rows is not a multiple of a tile's, the last tile along K overlaps
the one before, and the tiles are made narrower to divide the batch. What is left
(an odd number of rows or of K, fewer rows than a tile, a batch with no suitable
divisor) is copied to and from a zero-padded buffer around the launch; in a
network that is typically the last layer's few rows and nothing else. Products
share a launch if they have the same number of columns and none of them reads a
padded copy of another's result, through that array or a `reshape` of it;
others run as launches of their own, in order.

## Parts of an array on the host

`Array(a)` and `copyto!` move all of an array. [`IRON.on_host`](@ref) calls a
function with the host's `Array` of the same memory, to read or write a part of
it, such as a row that is appended to a cache:

```julia
IRON.on_host(keys; read = false) do data
    data[t, :] .= key
end
```

With `read = false` the host does not fetch what the NPU last stored, and with
`write = false` the NPU is not given the array again. Called with an `Array` it
calls the function with that, so the same code runs on the CPU.

## Arrays of the host's memory

The NPU uses the memory of the system, so an `NPUArray` does not have to be a
copy. [`unsafe_wrap(NPUArray, A)`](@ref Base.unsafe_wrap(::Type{NPUArray}, ::Array))
makes one of the memory of an `Array`, as `unsafe_wrap(CuArray, A)` of CUDA.jl
does on a device with unified memory. The driver takes memory that starts at a
multiple of 4096 bytes, a page, which [`IRON.aligned_array`](@ref) allocates;
any other array is an `ArgumentError`, not a copy:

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

The `NPUArray` holds on to the `Array`, so either can be dropped first. The
number of bytes does not have to be a multiple of a page.

In the other direction, `unsafe_wrap(Array, a)` is the host's `Array` of the
memory of any `NPUArray`, with no sync: prefer `IRON.on_host`, which syncs
around a function.

## Arithmetic

Two properties of the arithmetic to know. The `Float32` accumulation of the vector
unit does not always round to nearest: a sum can differ from IEEE arithmetic in
its last bit, so results are compared with a tolerance unless every sum is exact.
And `max` and `min` of `Float32` vectors compare bit patterns as integers, which
orders NaNs by their bits rather than propagating them.


Products of `Int8` matrices are exact.

## Elementwise functions

Moving data costs more on this device than computing on it, so a function of a
product is best computed where the product is: see [`@fuse` and networks](@ref).
