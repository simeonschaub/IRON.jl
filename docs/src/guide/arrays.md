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

## Launches do not wait

A product, an `@fuse` expression and an `@npu` launch return when their launches are
submitted. They run in order, as those of a CUDA stream do: every task has a
stream of its own. Reading an array on the host waits for the launches that store
into it, and writing one for those that use it, so what a program computes is the
same. To time launches, or to have the error of one that failed, wait for them:

```julia
@elapsed IRON.@sync @fuse y .= relu.(W * x .+ b)
IRON.synchronize()     # what `IRON.@sync` does after the expression
```

Both wait for the launches of the task that calls them, not for those of tasks it
has spawned. `IRON.synchronize(y)` waits for what uses `y`, of any task.

`IRON.run!` waits for its run, unless it is called with `async = true`. Tasks that
share an array order their own uses of it.

## Parts of an array on the host

`Array(a)` and `copyto!` move all of an array. [`IRON.on_host`](@ref) calls a
function with the host's `Array` of the same memory, to read or write a part of
it, such as a row that is appended to a cache:

```julia
IRON.on_host(keys; read = false) do data
    data[t, :] .= key
end
```

With `read = false` the function does not use what the NPU last stored, and with
`write = false` the NPU is not given the array again. Called with an `Array` it
calls the function with that, so the same code runs on the CPU.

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
