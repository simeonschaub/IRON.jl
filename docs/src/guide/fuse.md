```@meta
CurrentModule = IRON
```

# `@fuse` and networks

## Functions of a product

Moving data costs more on this device than computing on it, so what is done to a
product should happen where the product is. `@fuse` makes the elementwise functions
broadcast over a product part of the design that computes it: the cores apply them
to each tile of the product before sending it. It applies to an expression, an
assignment or a whole function definition:

```julia
using NNlib: relu

@fuse C .= relu.(A * B .+ bias)              # one launch, one pass over the array
@fuse H = BFloat16.(relu.(A * B .+ bias))    # narrowed in the cores: half the data comes back
```

The functions are ordinary Julia functions, compiled like any kernel and called
with 16-lane `Vec`s, so they must be generic (`max(x, zero(x))`, not a method for
`Real`) and use what the vector unit has or what is built from that: `+`, `-`,
`*` and powers such as `x^2`, `abs`, `sign`, `max`, `min`, `clamp`, comparisons
with `ifelse`, conversion between `Float32` and `BFloat16`, and for `Float32`
also `/`, `inv`, `sqrt`, `exp`, `exp2`, `tanh`, `IRON.logistic` and rounding;
[Functions of numbers on lanes](@ref) lists them with their accuracy. NNlib's
`relu`, `sigmoid` and `softmax` fuse too: IRON has an
extension for NNlib, which `using NNlib` loads. Their other operands are numbers and `NPUArray`
vectors with one element per row of the product, such as a bias. A `BFloat16` or
`Float32` number in a product of `BFloat16` matrices, and an `Int32` in one of
`Int8` matrices, is given to the cores at run time, in every lane of a `Vec`: a
new value runs on the same design. Other numbers are compiled into the design. A product outside
a broadcast, and any product without `@fuse`, is computed on its own; broadcasting
over `NPUArray`s without a product is an error rather than a loop on the host.

## Networks in one launch

`@fuse` also collects the products of its expression and runs them as one launch
of one design, in which each core runs the products one after another as stages of
its program and a result goes to the next product through its buffer. This matters
more than it may seem: putting another design on the array takes about 1.5 ms, longer
than most of these products take. So a network is a function:

```julia
using NNlib: relu, softmax

@fuse function mlp(x, W1, b1, W2, b2, W3, b3)   # a batch is the columns of x
    h1 = BFloat16.(relu.(W1 * x .+ b1))
    h2 = BFloat16.(relu.(W2 * h1 .+ b2))
    return softmax(W3 * h2 .+ b3; dims = 1)
end

p = mlp(x, W1, b1, W2, b2, W3, b3)              # three layers, one launch
```

The products run when the expression ends or when the host needs one of their
arrays, whichever is first. They are collected by the task that evaluates the
expression: `@fuse` in one task does not change what another task computes, and
a task spawned inside the expression needs an `@fuse` of its own to have its
products share launches. The softmax is part of the last layer: `p` is an
`NPUArray` of probabilities that the cores computed. The same function works on
host arrays, where `@fuse` changes nothing.


How an expression becomes launches is the subject of the developer
documentation, starting at [From `@fuse` to a launch](@ref).

## One design for many launches

A program that needs the host between its launches, or that has more products
than a launch takes, runs several launches again and again. If each has a
design of its own, the NPU loads a design for every launch, about 1.5 ms each
time. An [`IRON.SharedDesign`](@ref) is one design for all of them. Here the
two layers of a network are a launch each, with the hidden activations on the
host in between:

```julia
@fuse hidden!(h, x) = (h .= BFloat16.(relu.(W1 * x .+ b1)); nothing)
@fuse classify!(y, h) = (y .= softmax(W2 * h .+ b2; dims = 1); nothing)

function forward!(y, h, x)
    hidden!(h, x)
    IRON.dry_run() || record!(statistics, Array(h))   # the host reads `h`: two launches
    classify!(y, h)
    return y
end

design = IRON.SharedDesign(() -> forward!(y, h, x))   # a dry run: nothing is computed

IRON.shared(design) do
    for batch in batches
        copyto!(x, batch)
        forward!(y, h, x)           # both launches run on `design`
        push!(predictions, map(argmax, eachcol(Array(y))))
    end
end
```

`IRON.SharedDesign(f)` calls `f` to see which products the program has, and
computes none of them. So the arrays keep what they held, and reading one that
a product was to store into is an error in the dry run: the `Array(y)` of the
loop above belongs in [`IRON.shared`](@ref), not in what the design is made
from, and what the program reads between its launches is left out where
[`IRON.dry_run`](@ref) says so. Only the products count, not how they are
grouped into launches, so the dry run need not end a launch where the program
does. Everything else that `f` does is done for real, a design written by
hand that it runs with [`run!`](@ref) included.

The cores of the design run one program, which reads from the header of each
product what *kind* it is: one of the fused functions of the recorded launches,
with the element type of the result. A kind is in the program once, however
many products and launches have it, and all of them add up their tiles with the
same code. So the design does not depend on which products a launch has or in
what order, and a launch is only another sequence of transfers for it. The
design is compiled when it is made, for each width of tile that a launch can
have: 3 to 5 builds at once, 15 to 30 seconds unless the on-disk cache has
them. Making it is an error if the code of its kinds does not fit a core.

With 784 inputs, 256 hidden units, 10 classes and batches of 64, a batch of
this network took 3.0 ms with a design for each launch and 0.33 ms on the
shared one. As one launch, with both layers under one `@fuse` and nothing
between them, it took 0.21 ms: a shared design is for programs that cannot be
one launch.

What runs on a shared design is launches of products of matrices stored as
`BFloat16`, with results stored as `BFloat16` or `Float32`, of at least 16
columns, with at most 15 arrays to a launch. Other launches in the scope run
as they do outside it, each on a design of its own:

- a launch with a kind that the dry run did not record, or with a function of
  columns that are longer than a tile;
- a product whose inner size is not whole tiles of 64 (784 is 12 tiles and a
  part of one), unless the dry run recorded one: the code for the last,
  shorter part of a product is about 3.7 KiB of the 16 KiB of a core, so a
  design has it only if its program needs it;
- products of `Int8` matrices or of operands in lower precision, and
  convolutions.

[`IRON.run_counts`](@ref) counts these launches as `fallbacks`, and
`IRON.shared(f, design; strict = true)` makes one an error that says why the
design does not take it. Two things in a scope are no launches of this kind,
and are neither counted nor refused: a broadcast without a matrix product in
it, such as `y .= x .+ 1`, which the host computes (only what is fused into a
product runs on the cores), and a design written by hand, with kernels of its
own, that [`run!`](@ref) runs.

`IRON.SharedDesign(f, design)` makes a design with the kinds of `design` and
those of another dry run, in tiles of the same rows: it is an error if the new
products need taller ones.

The tiles of a shared design have 64 rows, or 128 if a recorded launch has a
function of columns that long, whatever its other products need, and the
design uses all of the array. That costs a small product some time, and the
code of all kinds has to fit a core's 16 KiB together, so for a single large
network a launch on its own design is the better choice.

## Storing into existing arrays

`mlp` as written above allocates what it assigns, like the same code on host
arrays: two hidden arrays and the probabilities on every call. On the device that
takes about as long as launching does for the megabyte it moves. `@fuse` does not
hide that. A network that is called again and again stores into arrays made
once, with `.=`:

```julia
h1 = similar(MatMul(W1, x), BFloat16)     # MatMul(W1, x) is W1 * x not yet computed
h2 = similar(MatMul(W2, h1), BFloat16)
p = similar(MatMul(W3, h2))               # Float32, the type of the product

@fuse function mlp!(p, h1, h2, x, W1, b1, W2, b2, W3, b3)
    h1 .= BFloat16.(relu.(W1 * x .+ b1))
    h2 .= BFloat16.(relu.(W2 * h1 .+ b2))
    p .= softmax(W3 * h2 .+ b3; dims = 1)
    return p
end
```

It is the same launch. `examples/mlp.jl` times both, and `mlp!` with the softmax
left to the host (`softmax(Array(logits))`). In one run, minimum of 20 calls:

| network, batch              | `mlp`    | `mlp!`   | `mlp!`, softmax on the host |
|-----------------------------|----------|----------|-----------------------------|
| 784-512-512-10, 1024        | 3.0 ms   | 2.9 ms   | 2.6 ms                      |
| 784-512-512-10, 4096        | 9.5 ms   | 7.8 ms   | 8.1 ms                      |
| 784-4096-4096-10, 1024      | 44 ms    | 37 ms    | 40 ms                       |
| 784-512-512-1000, 1024      | 7.2 ms   | 5.8 ms   | 10.8 ms                     |
| 784-512-512-1000, 4096      | 26 ms    | 21 ms    | 44 ms                       |

The softmax of 10 classes costs the cores about what it costs the host, 0.1 to
0.4 ms for these batches, which is within what these times vary by from run to
run; in the cores the probabilities stay on the device. With it the program of a
core is 6.1 KiB of the 16 KiB it has, against 4.4 KiB without.

## Softmax and other functions of columns

`softmax` is a function of whole columns, not of elements. `@fuse` hands a
function that is called with a product, or with a broadcast expression over one,
that expression before it is computed, if the function has a method for it;
`softmax`, and `sum` and `maximum` with `dims = 1`, do. What they need the cores
have as operations on `Float32` vectors, none of which the vector unit has as an
instruction:

- the sum and the largest of a column in every lane of a vector, by rotating the
  vector by 8, 4, 2 and 1 lanes and combining. Floats cannot be compared, so the
  largest is found among integers that are ordered like them;
- `*`, from the `BFloat16` multiply-accumulate: each factor is split into three
  `BFloat16` limbs, and eight of their products add up to the product within a
  relative 3e-7;
- `inv`, two steps of Newton's iteration from an estimate taken from the bits,
  within 3e-7, and `/` as a product with it;
- `exp`, within 1.2e-5 for arguments between -87 and 88.

So `softmax(x; dims = 1)` is `exp.(x .- maximum(x; dims = 1))` times the
reciprocal of its sum, and `x ./ sum(x; dims = 1)` or `0.5f0 .* (A * B)` fuse as
well. A probability is within a relative 2e-5 of the exact softmax of the logits
the cores have (1.1e-5 was the largest seen over logits of all magnitudes,
equal, dominated by one class or far below zero), the columns add up to one
within 3e-7, and the largest logit has the largest probability. Probabilities
below 1e-27 come out as about that rather than smaller. Of an array that
already exists, `softmax` is computed on the host.

A column of up to 64 rows is in one tile, and the core that holds it reduces it
as part of the product. So is one of up to 128 rows of a product that is stored
as `BFloat16` or `Float32` on a shape-generic design, whose tiles are then that
tall and at most 16 columns wide, and whose code loops over the 16-row vectors
of the column instead of repeating itself for each. A longer one is spread over
many cores, and is computed
the way the softmax kernels of MLIR-AIE's IRON are fed: the product is stored as
`Float32` in a buffer that stays in the launch, and goes through the array once
more, on the FIFOs of the second operand.

- Where a tile holds whole columns (up to 2048 rows with a batch that is a
  multiple of 256), each core is sent columns whole and makes three loops over
  what it holds: the largest, the sum of the exponentials, the scaled
  exponentials. The logits pass the shim once in each direction.
- Longer columns, and those whose padded length does not divide a tile (65 or
  1100 rows), go by in blocks of rows, three times: once for each reduction,
  which the core carries from block to block, and once for the result. That
  costs little more per row than holding the columns; padding 1100 rows to the
  2048 that divide a tile would cost more.

Either way it is one launch and one `@fuse` statement, with the same bound on a
probability (1.5e-5 was the largest error seen at 65, 100, 128, 1000, 2049, 3000
and 4096 rows); the sum of a column of 4096 was within 5e-6 of one. Time per
call of a 784-512-512 network with an output layer of that many classes, stored
into existing arrays, in one run (minimum of 20 calls):

| classes, batch | logits only | softmax in the cores | logits, softmax on the host |
|----------------|-------------|----------------------|-----------------------------|
| 10, 1024       | 2.4 ms      | 2.4 ms               | 2.3 ms                      |
| 10, 4096       | 7.4 ms      | 7.9 ms               | 8.4 ms                      |
| 100, 1024      | 2.6 ms      | 2.8 ms               | 2.9 ms                      |
| 100, 4096      | 7.9 ms      | 8.4 ms               | 10.9 ms                     |
| 1000, 1024     | 5.1 ms      | 5.8 ms               | 10.4 ms                     |
| 1000, 4096     | 18.3 ms     | 19.2 ms              | 40 ms                       |
| 4096, 1024     | 12.9 ms     | 15.7 ms              | 34 ms                       |
| 4096, 4096     | 42 ms       | 53 ms                | 154 ms                      |

On its own, with a 512-column `W` at a batch of 1024, `softmax(W * h; dims = 1)`
takes 3.3 ms for 1024 rows and 6.4 ms for 2048, held whole, against 0.9 and
1.8 ms for the products, and 5.4 ms for 1100 rows and 13.6 ms for 4096, in
blocks, against 2.4 and 3.4 ms. A core's program is 9.1 KiB of its 16 in the
network of 1000 classes. Such a function
has to do what it does to single elements before its first reduction, as
`softmax(W * h .+ b)` does, and its result is `Float32`; functions of columns
fuse into products of `BFloat16` matrices only. Anything else is an error.

## Layer normalization

[`layernorm`](@ref) is a function of whole columns too: each column of a product
with its mean subtracted, divided by the root of its variance plus a small
constant. The core that holds the column makes sums over it, of the
elements and of the squared deviations, and takes the reciprocal root with
[`IRON.inverse_sqrt`](@ref), the core's instruction for it, one lane after
another.
So a product that is stored as `BFloat16` has at most 128 rows. One stored as
`Float32` can have more: its columns are then normalized in a pass of their
own, as those of a long `softmax` are.

```julia
@fuse h .= BFloat16.(layernorm(W * x .+ b))
```

Gain and bias are left to the product that reads the result: `W2 * (g .* z .+
c)` is `(W2 .* g') * z .+ W2 * c`, weights and a bias that are made once. On a
128 x 128 product the result was within 1e-6 of the host's in `Float32`. A
column of nearly equal elements far from zero is the hard case: the cores round
its mean, and the differences from it, like a `Float32` of the size of the
elements, and the division by a small root makes that larger (see
[`layernorm`](@ref) for the bound). A column of 1000s on 100 rows comes out as
0.02 and not 0.

## Sums of products

The sum of two or more products is computed as one: `A * B .+ C * D` under
`@fuse` is a product whose tiles the cores add up one term after the other,
into the same tile of the result, before the function around the sum is
applied. It costs no pass of its own and no array for a term.

```julia
@fuse y .= BFloat16.(W * h .+ U * x .+ b)
```

This is also how a function reads an array of the product's size, as a product
with an identity matrix `unit`:

- a residual connection, `unit * x .+ W * h .+ b`;
- a function of whole columns of an array that exists, `layernorm(unit * x)`;
- a mask that is added before a softmax,
  `softmax(K * Q .+ unit * mask; dims = 1)`, with a large negative number such
  as `-1.0f4` where a row is not to count. Its probability comes out as about
  1e-28.

The terms are products of `BFloat16` matrices stored as such, of the same
numbers of rows and columns, with every size along `K` a multiple of 64, on a
shape-generic design (at least 16 columns). A term adds its two arrays to the
buffers of the launch, of which a design has 16: more products than that take
are several launches.

The products of one launch need not have the same number of columns on such a
design. A stage can read the result of an earlier one reshaped, as attention
does: the scores of `heads` heads are the columns of a `keys x (heads * N)`
array, and the next product reads it as `(heads * keys) x N`, the weights of
all heads over all values for each of the `N` tokens.

## Quantized networks on `Int8`

The same works on `Int8` matrices, whose products the cores accumulate in
`Int32`. A fused function there computes on `Int32`, with an `Int32` vector as
the bias, and `shift_round_saturate` around it scales the result back to `Int8`
the way the vector unit does it in one instruction: shift right, round halves
up, saturate. That is a quantized layer, and the network is again one launch:

```julia
@fuse function qmlp(x, W1, b1, W2, b2, W3, b3, shift)
    h1 = shift_round_saturate.(Int8, relu.(W1 * x .+ b1), shift)
    h2 = shift_round_saturate.(Int8, relu.(W2 * h1 .+ b2), shift)
    return shift_round_saturate.(Int8, W3 * h2 .+ b3, shift)
end
```

Integer arithmetic is exact, so the result equals the host's bit for bit. A
function of the `Int32` lanes can also shift them right with `>>`, which rounds
down as on the host: `halve.(W * x .+ b)` with `halve(v) = v >> 1`. The
784-512-512-10 network stored into existing arrays takes 0.6 ms at batch 1024
and 1.7 ms at 4096 (0.9 and 2.6 ms allocating its results), about a fifth
of the `BFloat16` one: the data is half the size and the cores multiply `Int8`
in 8 x 8 blocks. The layers need not be whole tiles: on the shape-generic
designs the blocks of rows overlap, the host fills up the last tile along K with
zeros, and the cores compute the columns as they are from a batch of 32. So
784-300-100-10 at batch 1000 is one launch of 0.4 ms, against 1.9 ms for its
`BFloat16` version. What is copied to a padded buffer around the launch are
matrices whose rows or K are not multiples of 4 or that have fewer rows than a
tile, and everything on a design made for the sizes, whose `Int8` products are
whole tiles: a batch of fewer than 32, or `IRON.SHAPE_GENERIC[] = false`, with
which the same network takes 5 ms as three launches.

## Measurements

`examples/mlp.jl` runs this network and checks it against the host. Measured on the NPU of a Ryzen AI 7 PRO 360 (see [Two matrix products](@ref)),
time per call of a function like `mlp` that stores into existing arrays and
returns the logits, against the same layers as one `@fuse` statement each (a design
per layer), as `mul!` with the bias, ReLU and conversion done on the host, and on
the CPU in `Float32` (Ryzen AI 7 PRO 360, 8 threads, OpenBLAS):

| network, batch              | one launch | launch per layer | `mul!` + host | CPU     |
|-----------------------------|------------|------------------|---------------|---------|
| 784-512-512-10, 1024        | 2.2 ms     | 6.4 ms           | 6.7 ms        | 4.0 ms  |
| 784-512-512-10, 4096        | 7.1 ms     | 10.5 ms          | 11.6 ms       | 18 ms   |
| 784-4096-4096-10, 1024      | 44 ms      | 42 ms            | 43 ms         | 112 ms  |
| 784-4096-4096-10, 4096      | 170 ms     | 161 ms           | 161 ms        | 441 ms  |

The small network is limited by moving its data and by launching at all, which
is where one launch and results that come back as `BFloat16` pay; the wide one is
limited by the kernel, and there the routes differ by little.
