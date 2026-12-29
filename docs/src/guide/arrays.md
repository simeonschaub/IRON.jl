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

Of two `Int8` matrices the first may be a transpose, `A' * B`: the cores read `A`
as it is stored, and nothing is copied. So it can in `@fuse` and as an argument of
a tile kernel.

The first product of a kind compiles a design, which takes several seconds.
The design is kept in the session and on disk, and serves products of other
sizes too (see [Performance and caching](@ref)).

To apply a function to a product, such as a bias and an activation, use
[`@fuse`](@ref "`@fuse` and networks"): the cores then apply it before they
send the result.

## Sizes

Any sizes work. Where an array does not divide into the tiles that the cores
compute on, IRON either lets the last tiles overlap their neighbors or copies
the array to a zero-padded buffer around the launch. In a network that copy is
typically the last layer's few rows and nothing else. Products
share a launch if they have the same number of columns and none of them reads a
padded copy of another's result, through that array or a `reshape` of it;
others run as launches of their own, in order.

## Arrays with memory for whole tiles

The copy to a padded buffer takes time on every launch. An array can have the
memory for whole tiles itself, and keeps its size:

```julia
x = NPUArray(X; memory = (128, 48))     # X is 100 x 40
size(x), IRON.memory_size(x)            # (100, 40), (128, 48)
```

[`IRON.prepare`](@ref) finds the memory that the launches of a call need. It
compiles them, runs nothing, and returns the arguments with new arrays in place of
those that would be copied:

```julia
W, h = IRON.prepare(layer!, W, h)
for _ in 1:steps
    layer!(W, h)                        # copies nothing
end
```

It finds arrays in the arguments and in tuples, `Array`s and structs that Adapt.jl
takes apart, and warns of those that are still copied. The result that a fused
function allocates is a plain array, so to avoid its copy too, store into a
prepared one: `y .= W * h`.

What is past the elements is the padding of the array, a member of
[`nt.PaddingMode`](@ref): zeros unless the keyword `padding` says otherwise. A tile
kernel says with the keyword `padding_mode` of its loads what it is to find there.
Where the two are the same the array is used as it is, and otherwise as a padded
copy, so any array works in any call.

A launch may store past the elements. The host fills the padding again before a
later launch loads it, which waits for the launch that stored there.
`padding = nt.PaddingMode.Undetermined` saves filling it, for an array of which no
load names a mode, such as a result that is only read on the host. Where one task
launches on an array while another stores past its elements, wait in between with
`IRON.synchronize(y)`: the padding is filled when a launch is submitted.

## Launches do not wait

A product, an `@fuse` expression and an `@npu` launch return as soon as their
launches are submitted. The launches of a task run in the order it submitted
them, like those of a stream in CUDA.jl. Reading an array on the host waits
for the launches that store into it, and writing one waits for those that
use it. So a program computes the same as if every launch waited.

To time launches, wait for them with [`IRON.@sync`](@ref):

```julia
@elapsed IRON.@sync @fuse y .= relu.(W * x .+ b)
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
keys = NPUArray{BFloat16}(undef, 128, 16)
IRON.on_host(keys; read = false) do data
    data[3, :] .= 1                 # write row 3 only
end
```

With `read = false` the function does not use what the NPU last stored, and with
`write = false` the NPU is not given the array again. Called with an `Array` it
calls the function with that, so the same code runs on the CPU.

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

The host and the NPU take turns, as with CUDA.jl: no launch waits because of
a wrapped array, so synchronize before the host reads or writes the `Array`,
with `IRON.synchronize()`, `IRON.synchronize(y)` or `IRON.@sync`. After that
the `Array` holds what the launches stored, and what the host then writes
into it is what the next launch loads. `Array(y)`, `copyto!` and
`IRON.on_host(f, y)` wait for what they need, like for any `NPUArray`. Every
launch syncs the wrapped arrays it is given, which costs about 0.01 ms per
megabyte each way. Under `@fuse` the launches run when the expression is done,
so the `Array` is read and written outside the expression. Reading or writing
it from another task while a launch runs on it is undefined.

The `NPUArray` holds on to the `Array`, so either can be dropped first. The `Array`
is not to be resized: launches on the `NPUArray` are errors then.

In the other direction, `unsafe_wrap(Array, a)` is the host's `Array` of the
memory of any `NPUArray`, with no sync: prefer [`IRON.on_host`](@ref), which
syncs around a function.

## Arithmetic

- Products of `Int8` matrices are exact.
- The vector unit's `Float32` sums do not always round to nearest. A sum can
  differ from IEEE arithmetic in its last bit, so compare `BFloat16` results
  with a tolerance.
- `max` and `min` of `Float32` vectors compare bit patterns as integers. That
  orders NaNs by their bits and does not propagate them.

[Troubleshooting](@ref) lists the other differences from the host.
