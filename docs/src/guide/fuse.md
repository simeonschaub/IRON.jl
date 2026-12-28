```@meta
CurrentModule = IRON
```

# `@fuse` and networks

## Functions of a product

Moving data costs more on the NPU than computing on it, so what is done to a
product should happen where the product is. [`@fuse`](@ref) makes the
elementwise functions broadcast over a product part of the design that
computes it: the cores apply them to each tile of the product before sending
it. It applies to an expression, an assignment or a whole function definition:

```julia
using IRON, BFloat16s
using NNlib: relu

@fuse C .= relu.(A * B .+ bias)              # one launch, one pass over the array
@fuse H = BFloat16.(relu.(A * B .+ bias))    # narrowed in the cores: half the data comes back
```

The functions are ordinary Julia functions, compiled like any kernel and
called with 16-lane [`Vec`](@ref)s, so they must be generic
(`max(x, zero(x))`, not a method for `Real`) and use what a `Vec` has:
[Functions of numbers on lanes](@ref) lists it. NNlib's `relu`, `sigmoid` and
`softmax` fuse too: IRON has an extension for NNlib, which `using NNlib`
loads.

The other operands of a fused function are numbers and `NPUArray` vectors with
one element per row of the product, such as a bias. A `BFloat16` number next
to a `BFloat16` product, or an `Int32` next to an `Int8` product, is sent to
the cores when the launch runs, so a new value needs no new design. Other
numbers, a `Float32` included, are compiled into the design.

A product outside a broadcast, and any product without `@fuse`, is computed on
its own. Broadcasting over `NPUArray`s without a product is an error rather
than a loop on the host.

## Networks in one launch

`@fuse` also collects the products of its expression and runs them as one launch
of one design, in which each core runs the products one after another as stages of
its program and a result goes to the next product through its buffer. This matters
more than it may seem: loading another design takes a millisecond or two, longer
than many of these products take. So a network is a function:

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
arrays, whichever is first. The softmax is part of the last layer: `p` is an
`NPUArray` of probabilities that the cores computed. The same function works on
host arrays, where `@fuse` changes nothing.

Products share a launch if they have the same number of columns and none of
them reads a padded copy of another's result (see [Sizes](@ref)), through
that array or a `reshape` of it. Others run as launches of their own, in
order.

`examples/mlp.jl` runs this network, checks it against the host and times it.
A small network is limited by moving its data and by launching at all, which
is where one launch and results that come back as `BFloat16` pay. A wide one
is limited by the multiplications, and there one launch and a launch for each
layer differ by little.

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

It is the same launch. The array that a product stores into cannot be one of
its operands, or a `reshape` of one.

## Softmax and other functions of columns

`softmax` is a function of whole columns, not of elements. `@fuse` hands a
function that is called with a product, or with a broadcast expression over one,
that expression before it is computed, if the function has a method for it.
`softmax`, and `sum` and `maximum` with `dims = 1`, do:

```julia
@fuse p .= softmax(W * h .+ b; dims = 1)
@fuse q = exp.(W * h) ./ sum(exp.(W * h); dims = 1)
```

What you need to know:

- These functions fuse into products of `BFloat16` matrices only, and their
  result is `Float32`. The function has to do what it does to single elements
  before its first reduction, as `softmax(W * h .+ b)` does. Anything else is
  an error.
- A column of up to 64 rows is in one tile, and the core that holds it reduces
  it as part of the product.
- A longer column is spread over many cores. The product is then stored as
  `Float32` in a buffer that stays in the launch, and goes through the cores
  once more. Where a tile holds whole columns (up to 2048 rows with a batch
  that is a multiple of 256), each core is sent columns whole. Longer columns,
  and those whose padded length does not divide a tile (65 or 1100 rows), go
  by in blocks of rows, three times: once for each reduction and once for the
  result. Either way it is one launch.
- A probability is within a relative 2e-5 of the exact softmax of the logits
  that the cores have. Probabilities below 1e-27 come out as about that, not
  smaller, and the largest logit has the largest probability.
- `softmax` of an array that already exists is computed on the host.

## Quantized networks on `Int8`

Products of `Int8` matrices are summed in `Int32`. A fused function there
computes on `Int32`, with an `Int32` vector as the bias, and
[`shift_round_saturate`](@ref) around it scales the result back to `Int8`
the way the vector unit does it in one instruction: shift right, round halves
up, saturate. That is a quantized layer, and the network is again one launch:

```julia
@fuse function qmlp(x, W1, b1, W2, b2, W3, b3, shift)
    h1 = shift_round_saturate.(Int8, relu.(W1 * x .+ b1), shift)
    h2 = shift_round_saturate.(Int8, relu.(W2 * h1 .+ b2), shift)
    return shift_round_saturate.(Int8, W3 * h2 .+ b3, shift)
end
```

Integer arithmetic is exact, so the result equals the host's bit for bit. The
data is half the size of `BFloat16`, and the cores multiply `Int8` in 8 x 8
blocks, so such a network is several times as fast as the `BFloat16` one. The
shift is compiled into the design.

`Int8` products are made of whole tiles, though. Layers whose sizes are not
multiples of 16 rows and 32 columns are padded, and a layer that reads a
padded result runs as a launch of its own.
