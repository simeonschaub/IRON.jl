```@meta
CurrentModule = IRON
```

# Designs on the whole array

A design says which kernel runs on which core, and how data moves between the
host, the memory tiles and the cores. This is the low level of IRON (see
[Writing kernels](@ref) for a first design). The types and functions are
listed under [Designs](@ref) in the API reference.

## Workers, links and transfers

A design is not limited to one core. The fragments below show the pieces,
which compose the way the hardware does. `examples/matmul_whole_array.jl`
uses all of them in one design.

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
With `manual = true` the function acquires and releases them itself, which is
how one tile is held while several of another go by:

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

Here the size of an object and `repeat` belong to the design. With `kept`, a number
of bytes, the sequence says both: the memory tile keeps what a `fill!` sends, if it
fits, and sends it as often as the `repeat` of that `fill!`.

```julia
link!(rt, a_in => a; kept = 256 * 1024)
fill!(rt, producer(a_in), 1; repeat = 16)
```

## Running a design with another runtime sequence

The host's part of a design, its runtime sequence, can be replaced without
compiling the cores again. A design compiled with `checkpoint = true` keeps
what `aiecc` made of it up to the placed and routed cores, and
[`IRON.instructions`](@ref) makes the instructions of another program's
sequence from that, in a fraction of a second. The two programs have the same
workers and FIFOs and as many host buffers. They may differ in the sizes of
the buffers and in what is transferred when, for example to process more data
with the same cores:

```julia
compiled = IRON.compile(program(1024); checkpoint = true)
sequence = IRON.instructions(compiled, program(4096))
IRON.run!(sequence, a, b)            # on the design of `compiled`
```

## Whole designs to read

[`matmul_program`](@ref) and [`matmul_transposed_program`](@ref) build two
matrix products out of these pieces on all 32 cores of an NPU2, and
`examples/matmul_whole_array.jl` runs and times them.

- In the first, A is broadcast down the columns of the NPU and B along its
  rows, and each column's results are joined in its memory tile. The host
  buffers are the plain column-major matrices. For `Int8` it is limited by how
  fast the host's DMAs read A in short runs, and for `BFloat16` by its kernel.
- The second is `Int8` only and takes the transpose of A (A stored row by
  row), so that both operands are read along K in long runs. The memory tiles
  cut them into tiles, each column's memory tile keeps its band of B for all
  bands of A, and the cores transpose the blocks of A back. It moves its data
  in about the time its kernel needs.

`examples/matmul.jl` compiles one scalar kernel for several element types, and
`examples/matmul_vectorized.jl` is the kernel of [Vector kernels](@ref).

[Troubleshooting](@ref) lists what goes wrong most often in a design of your
own: a stack that is too small, and vector loads that are not aligned.
