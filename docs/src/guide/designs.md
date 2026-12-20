```@meta
CurrentModule = IRON
```

# Designs on the whole array

A design says which kernel runs on which core and how data moves between the
host, the memory tiles and the cores. The types and functions are listed under
[Designs](@ref) in the API reference.

## Workers, links and transfers

A design is not limited to one core. The pieces compose the way the hardware
does:

```julia
# Several workers, each on its own compute tile (optionally a specific one, as
# MLIR-AIE numbers them: column and row, both from 0; row 2 is the first row of
# compute tiles).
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

## Memory tiles that change the size of objects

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

## Things to know

A core's stack shares its 64 KiB
with the FIFO buffers and nothing checks it: a kernel that keeps many vector
registers live spills past the default 1 KiB and corrupts a buffer silently, so
raise `stack_size` or shorten the unrolled code if results go wrong as a kernel
grows. And a vector load or store must start on a multiple of the vector's size,
because the hardware rounds the address down; IRON rejects a subscript it can see
is misaligned.


## Running a design with another runtime sequence

A design can run runtime sequences other than the one it was compiled with, as
long as they use the same FIFOs and as many host buffers: other sizes of the
buffers, other transfers. `compile(program; checkpoint = true)` keeps what
`aiecc` saves of the build at the placed design, and
`IRON.instructions(compiled, other)` resumes it with the sequence of the program
`other`, which takes a few tenths of a second where a build takes many seconds:

```julia
compiled = IRON.compile(program; checkpoint = true)
sequence = IRON.instructions(compiled, other)   # same workers and FIFOs, another sequence
IRON.run!(sequence, x, y)
```

## Two matrix products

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
