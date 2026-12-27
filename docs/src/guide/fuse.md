```@meta
CurrentModule = IRON
```

# `@fuse` and networks

## Functions of a product

Moving data costs more on the NPU than computing on it, so what is done to a
product should happen where the product is. `@fuse` makes the elementwise
functions that are broadcast over a product part of the same launch: the
cores apply them to each tile of the product before they send it. It applies
to an expression, an assignment or a whole function definition:

```julia
using IRON, BFloat16s
using NNlib: relu

@fuse C .= relu.(A * B .+ bias)              # one launch, one pass over the arrays
@fuse H = BFloat16.(relu.(A * B .+ bias))    # narrowed in the cores: half the data comes back
```

**Which functions fuse.** The cores call a fused function with vectors of 16
numbers ([`Vec`](@ref)), so it must be generic: `max(x, zero(x))` works, a
method for `Real` does not. It can use `+`, `-`, `*`, powers such as `x^2`,
`abs`, `sign`, `max`, `min`, `clamp`, comparisons with `ifelse`, and
conversion between `Float32` and `BFloat16`. On `Float32` it can also use `/`,
`inv`, `sqrt`, `exp`, `exp2`, `tanh`, `IRON.logistic`, rounding,
the logarithms, sines, `IRON.erf` and powers with a float.
[Functions of numbers on lanes](@ref) lists them all with their accuracy.
With NNlib loaded, `relu`, `sigmoid` and `softmax` fuse too.

**Other operands** are numbers and `NPUArray` vectors with one element for
each row of the product, such as a bias. A `BFloat16` or `Float32` number
next to a `BFloat16` product, or an `Int32` next to an `Int8` product, is
sent to the cores when the launch runs, so a new value needs no new design.
Other numbers are compiled into the design.

A product outside of a broadcast, and any product without `@fuse`, is
computed on its own.

## Networks in one launch

`@fuse` also collects the products of its expression and runs them as one
launch. Each core runs the products one after the other, and a result goes to
the next product without a trip to the host. This matters, because loading
another design takes about 1.5 ms, longer than most products. So write a
network as one function:

```julia
using NNlib: relu, softmax

@fuse function mlp(x, W1, b1, W2, b2, W3, b3)   # a batch is the columns of x
    h1 = BFloat16.(relu.(W1 * x .+ b1))
    h2 = BFloat16.(relu.(W2 * h1 .+ b2))
    return softmax(W3 * h2 .+ b3; dims = 1)
end

p = mlp(x, W1, b1, W2, b2, W3, b3)              # three layers, one launch
```

The softmax is part of the last layer: `p` is an `NPUArray` of probabilities
that the cores computed. The same function works on host arrays, where
`@fuse` changes nothing.

The products run when the function returns. Errors appear there too.

## What a fused function holds

A function under `@fuse` holds:

- stores of matrix products, convolutions and broadcasts over arrays of the
  NPU, the stages;
- reads of fields and sizes, and arithmetic on integers and numbers;
- checks that only throw, such as `size(x, 1) == n || error("...")`;
- calls of other functions under `@fuse`, whose stages are then its own.

It holds nothing else. Reading or writing an array on the host (`Array(x)`,
`x[1]`, `IRON.on_host`), printing, starting a task and changing memory of the
host are errors when the function is first called, which name the line. Do
these in the function that calls the fused one, before or after the call: a
call is one list of stages, launched when it returns.

`@device_code_npu`, `IRON.SharedDesign` and `IRON.shared` go around the call
of a fused function, not into it. A launch of tile kernels (`@npu`) is one of
its own, before or after the call.

A product has two factors. For `A * B * C` write `A * BFloat16.(B * C)`,
which says what the product in between is stored as. A stage computes with at
most 14 arrays besides its result: write a longer expression as two
statements. Stages that store into arrays without elements compute nothing,
and their results are such arrays; an array without elements among stages
that store elements is an error.

An ordinary function that a fused function calls is part of it: its stages
are stages of the fused function, whatever its size, with or without
keywords, and whether it is given arrays of the NPU or makes them of arrays of
the host with `NPUArray(a)`. One that is declared `@noinline` and computes
with arrays of the NPU is an error that names the call.

A fused function is one list of stages, which the types of its arguments
give. A stage can therefore not stand in a branch on a value (`if training`),
in a `try`, or in a `for` or `while` loop. What a type decides, such as a
method for each kind of layer or a function passed as an argument, is no
branch. Anything else is decided in the function that calls the fused one.

The types of what a fused function computes with must be known from the
types of its arguments. Pass the arrays themselves, or a tuple, a named tuple
or a typed structure of them. A network is a tuple of its layers, and
`foldl`, `map` and `foreach` over tuples are a stage for each element,
whether the layers have one type or several and however many there are:

```julia
@fuse layer(l, x) = BFloat16.(relu.(l.W * x .+ l.b))
@fuse forward(layers, x) = foldl((x, l) -> layer(l, x), layers; init = x)

layers = ((W = W1, b = b1), (W = W2, b = b2), (W = W3, b = b3))
forward(layers, x)                  # one launch
```

The function of `foldl` returns the new value: a variable of the fused
function that it assigned would have no known type. For several values the
state is a tuple, and several tuples go through `zip`, also under
`enumerate` or `Iterators.reverse`:

```julia
@fuse layer!(y, l, x) = (y .= BFloat16.(relu.(l.W * x .+ l.b)); y)
@fuse forward!(hs, layers, x) = foldl((x, (h, l)) -> layer!(h, l, x), zip(hs, layers); init = x)
```

`foreach` is for stores in place that need nothing of the layer before:

```julia
@fuse function heads!(ys, layers, x)
    foreach(ys, layers) do y, l
        y .= BFloat16.(l.W * x .+ l.b)
    end
    return ys
end
```

An array of the host among those of the NPU is an error that names the line:
wrap it in `NPUArray` before the call. So is a variable that is assigned more
than once and used by a closure or a `do` block, whose type Julia does not
know, and reading a global variable that is no constant.

A function that keeps its layers in a `Vector`, or in a field without a
type, is no fused function: take `@fuse` off it and leave it on the functions
that it calls with the layers, where their types are known. Each of those
calls runs its launches when it returns.

Called with arrays of the host only, a function under `@fuse` without a stage
in its code runs as it is written: that is a network on the host. If a
function that it calls with values of unknown type does compute on the NPU
then, that is an error that names the place, and not a launch for each
product.

If a function under `@fuse` throws, what it collected is dropped: an array
that one of its stages was to store into has no defined contents then, and
reading it is an error rather than an old value.

A function under `@fuse` that is called with arrays of the host only runs as
it is written.

## Storing into existing arrays

`mlp` allocates its results on every call, like the same code on host arrays.
Allocating an `NPUArray` takes about as long as a launch takes for the
megabyte it moves. A network that is called again and again should store into
arrays that are made once, with `.=`:

```julia
batch = size(x, 2)
h1 = NPUArray{BFloat16}(undef, size(W1, 1), batch)
h2 = NPUArray{BFloat16}(undef, size(W2, 1), batch)
p = NPUArray{Float32}(undef, size(W3, 1), batch)   # Float32, the type of the product

@fuse function mlp!(p, h1, h2, x, W1, b1, W2, b2, W3, b3)
    h1 .= BFloat16.(relu.(W1 * x .+ b1))
    h2 .= BFloat16.(relu.(W2 * h1 .+ b2))
    p .= softmax(W3 * h2 .+ b3; dims = 1)
    return p
end
```

It is the same launch. `examples/mlp.jl` times both: a 784-512-512-10 network
at a batch of 4096 took 9.5 ms as `mlp` and 7.8 ms as `mlp!`.

## Softmax and other functions of columns

`softmax` is a function of whole columns, not of elements. So are `sum` and
`maximum` with `dims = 1`, and [`layernorm`](@ref). Under `@fuse`, such a
function of a product, or of a broadcast over a product, is computed in the
cores:

```julia
@fuse p .= softmax(W * h .+ b; dims = 1)
@fuse z .= BFloat16.(layernorm(W * x .+ b))
```

What you need to know:

- These functions fuse into products of `BFloat16` matrices only. The
  function must do what it does to single elements before its first
  reduction, as `softmax(W * h .+ b)` does.
- The result of `softmax`, `sum` and `maximum` is `Float32`.
- A column of up to 64 rows, or up to 128 for a result with at least 16
  columns, is in one tile, and the core that holds it reduces it as part of
  the product. A longer column takes a pass of its own through the cores,
  after the product. A column has at most 5264 rows: a core holds two of
  them on the stream it loads from and one for the results. A longer column
  is an error that gives the bytes a core would need and has: compute the
  product with `@fuse` then, and the function of its columns on the host.
- The pass is part of the product's launch where that is faster, and a
  launch of its own otherwise: for a large batch, and wherever a core has
  no room for both kernels. As a launch of its own it has a design of its
  own, and the NPU loads a design in about 2.5 ms whenever a launch needs
  another one than the launch before it. A call that is repeated then
  loads two designs each time.
- `layernorm` of a product stored as `BFloat16` takes columns of at most 128
  rows. Stored as `Float32` it takes longer ones, in a pass of their own.
- A probability is within a relative 2e-5 of the exact softmax, and the
  columns add up to one within 1e-6: the furthest measured was 8.3e-7, for
  2048 classes at a batch of 1024. Probabilities below 1e-27 come out as
  about that.
- `softmax` of an array that already exists is computed on the host.

`layernorm` subtracts the mean of each column and divides by the root of its
variance plus a small constant. It has no gain and bias: fold them into the
weights of the product that reads the result, since
`W2 * (g .* z .+ c) == (W2 .* g') * z .+ W2 * c`. A column of nearly equal
elements far from zero is the hard case for its accuracy; the docstring of
[`layernorm`](@ref) has the bound.

For a large batch, a softmax of many classes is faster in the cores than
on the host from about 2000 classes on. For a 784-512-512 network with an
output layer of that many classes, stored into existing arrays (minimum of
20 calls, `softmax` of NNlib on the host, Julia with 2 threads):

| classes | batch | logits only | softmax in the cores | softmax on the host |
|---------|-------|-------------|----------------------|---------------------|
| 1000    | 4096  | 7.3 ms      | 14.5 ms              | 12.7 ms             |
| 2048    | 4096  | 8.9 ms      | 14.6 ms              | 24.6 ms             |
| 4096    | 4096  | 12.0 ms     | 20.1 ms              | 44.4 ms             |
| 1000    | 64    | 0.2 ms      | 0.5 ms               | 0.3 ms              |
| 2048    | 64    | 0.3 ms      | 0.9 ms               | 0.4 ms              |
| 4096    | 64    | 0.4 ms      | 6.1 ms               | 0.8 ms              |

At a batch of 4096 the pass is a launch of its own, so each of these calls
loads three designs: about 5 ms of the time in the cores is that. The last
row shows the same cost for a small batch, where the columns are too long
for one launch with the product: there the softmax is better left to the
host. A single product with its softmax, of 2048 classes at a batch of 4096,
takes 10.7 ms as two launches, of which the product is 3.1 ms and the pass
2.2 ms; product and softmax on the CPU take 60 ms.

## Sums of products

The sum of two or more products is computed as one. The cores add up the
terms in the same tile of the result before they apply the function around
the sum, so a term costs no pass of its own and no array:

```julia
@fuse y .= BFloat16.(W * h .+ U * x .+ b)
```

This is also how a function reads an array of the product's size: as a
product with an identity matrix `unit`.

- A residual connection: `unit * x .+ W * h .+ b`.
- A function of the columns of an array that exists: `layernorm(unit * x)`.
- A mask that is added before a softmax:
  `softmax(K * Q .+ unit * mask; dims = 1)`, with a large negative number
  such as `-1.0f4` where a row is not to count.

The terms are products of `BFloat16` matrices that are stored as `BFloat16`.
They have the same numbers of rows and columns, at least 16 columns, and
inner sizes that are multiples of 64.

A launch takes at most 15 arrays. A function with more than that runs as
several launches. A product can read the result of an earlier one through a
`reshape`, as attention does (see [A character-level GPT](@ref)).

## Quantized networks on `Int8`

Products of `Int8` matrices are summed in `Int32`. A fused function there
computes on `Int32`, with an `Int32` vector as the bias.
[`shift_round_saturate`](@ref) scales the result back to `Int8` the way the
vector unit does it in one instruction: shift right, round halves up,
saturate. That is a quantized layer, and the network is again one launch:

```julia
@fuse function qmlp(x, W1, b1, W2, b2, W3, b3, shift)
    h1 = shift_round_saturate.(Int8, relu.(W1 * x .+ b1), shift)
    h2 = shift_round_saturate.(Int8, relu.(W2 * h1 .+ b2), shift)
    return shift_round_saturate.(Int8, W3 * h2 .+ b3, shift)
end
```

Integer arithmetic is exact, so the result equals what the host computes
with the products in `Int32` (`Int32.(W1) * Int32.(x)`), bit for bit. A
function can also shift right with `>>`, which rounds down as on the host.
The data is half the size of `BFloat16` and the cores multiply `Int8` faster:
the 784-512-512-10 network stored into existing arrays takes 0.6 ms at a
batch of 1024 and 1.7 ms at 4096, about a fifth of the `BFloat16` one.

## One design for many launches

Some programs cannot be one launch: the host needs a result in the middle, or
there are more arrays than a launch takes. If every launch has a design of
its own, the NPU loads a design each time, about 1.5 ms. An
[`IRON.SharedDesign`](@ref) is one design for all of them. Here the two
layers of a network are a launch each, because the host reads the hidden
activations in between (`record!`, `batches` and `predictions` stand for the
program's own code):

```julia
@fuse hidden!(h, x, W1, b1) = (h .= BFloat16.(relu.(W1 * x .+ b1)); nothing)
@fuse classify!(y, h, W2, b2) = (y .= softmax(W2 * h .+ b2; dims = 1); nothing)

function forward!(y, h, x, W1, b1, W2, b2)
    hidden!(h, x, W1, b1)
    IRON.dry_run() || record!(statistics, Array(h))   # the host reads `h`: two launches
    classify!(y, h, W2, b2)
    return y
end

design = IRON.SharedDesign(() -> forward!(y, h, x, W1, b1, W2, b2))   # a dry run: nothing is computed

IRON.shared(design) do
    for batch in batches
        copyto!(x, batch)
        forward!(y, h, x, W1, b1, W2, b2)   # both launches run on `design`
        push!(predictions, map(argmax, eachcol(Array(y))))
    end
end
```

`IRON.SharedDesign(f)` calls `f` to see which products the program has. It
computes none of them, so the arrays keep what they held, and reading a
result in the dry run is an error. Leave such reads out where
[`IRON.dry_run`](@ref) is true. The design is compiled when it is made, which
takes 15 to 30 seconds unless the on-disk cache has it.

With 784 inputs, 256 hidden units, 10 classes and batches of 64, a batch took
3.0 ms with a design for each launch and 0.33 ms on the shared one. As one
launch, with both layers under one `@fuse`, it took 0.21 ms: a shared design
is for programs that cannot be one launch.

A shared design runs products of `BFloat16` matrices with results stored as
`BFloat16` or `Float32`, of at least 16 columns. Other launches in the scope
run as they do outside it, each on its own design:

- a launch with a fused function that the dry run did not record, or with a
  function of columns that are longer than a tile;
- a product whose inner size is not a multiple of 64, unless the dry run
  recorded one;
- products of `Int8` matrices or of operands in lower precision, and
  convolutions.

[`IRON.run_counts`](@ref) counts these as `fallbacks`, and
`IRON.shared(f, design; strict = true)` makes one an error that says why.
`IRON.SharedDesign(f, design)` extends a design with the products of another
dry run. The code for all recorded functions has to fit a core's 16 KiB of
program memory together; making the design is an error if it does not.

## Measurements

Measured on the NPU of a Ryzen AI 7 PRO 360 with the networks of
`examples/mlp.jl`: time for a call of a network that stores into existing
arrays and returns the logits, the least of 20 calls. The columns compare one
`@fuse` around the network, one `@fuse` statement for each layer, `mul!` with
the bias, ReLU and conversion on the host (2 threads), and the CPU alone in
`Float32` (OpenBLAS):

| network, batch              | one launch | launch per layer | `mul!` + host | CPU, 4 threads |
|-----------------------------|------------|------------------|---------------|----------------|
| 784-512-512-10, 1024        | 1.3 ms     | 8.4 ms           | 12 ms         | 5.4 ms         |
| 784-512-512-10, 4096        | 4.9 ms     | 12 ms            | 21 ms         | 21 ms          |
| 784-4096-4096-10, 1024      | 36 ms      | 40 ms            | 63 ms         | 151 ms         |
| 784-4096-4096-10, 4096      | 147 ms     | 144 ms           | 245 ms        | 590 ms         |

The small network is limited by moving its data and by launching at all,
which is where one launch and `BFloat16` results pay. The wide one is limited
by the multiplications: one launch and a launch for each layer differ by
little there, and the route over the host pays for reading each product and
storing it again.
