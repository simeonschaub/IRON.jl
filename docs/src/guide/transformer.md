```@meta
CurrentModule = IRON
```

# A character-level GPT

`examples/transformer.jl` runs a small decoder-only transformer on the NPU:
two blocks of width 128 with four heads, a context of 128 characters and a
vocabulary of 95. It is trained on the CPU on the works of Shakespeare (with
Flux, about five minutes, once). Then it continues a text one character at a
time, with every matrix product, layer normalization, attention and softmax
computed by the cores. This page shows how such a network is written for the
NPU, first with `@fuse` and then with tile kernels, and what it costs.

```sh
julia --project=examples -t 6 examples/transformer.jl             # train, check and sample on the CPU
IRON_RUN=1 julia --project=examples -t 6 examples/transformer.jl  # and on the NPU, timed
```

## The network as products

The tokens of a text are the columns of the activations, a `BFloat16` matrix
of 128 rows. Everything a block computes is a product with a function of its
columns, in the forms of [`@fuse` and networks](@ref). These are two
functions of the example:

```julia
# The normalized activations of x, and their queries, keys and values.
@fuse function project!(a, x, w, unit, T)
    a.z .= T.(layernorm(unit * x))
    a.q .= T.(w.Wq * a.z .+ w.bq)
    a.k .= T.(w.Wk * a.z)
    a.v .= T.(w.Wvo * a.z)
    return nothing
end

@fuse function attend!(a, x, cache, mask, w, unit, T)
    queries = reshape(a.q, GPT.d, :)
    a.p .= T.(softmax(cache.keys * queries .+ unit * mask; dims = 1))
    a.x .= T.(unit * x .+ cache.values * reshape(a.p, :, size(x, 2)) .+ w.bo)
    a.z .= T.(layernorm(unit * a.x))
    a.h .= T.(gelu.(w.W1 * a.z .+ w.c1))
    a.out .= T.(unit * a.x .+ w.W2 * a.h .+ w.c2)
    return nothing
end
```

- **Layer normalization** is [`layernorm`](@ref) of a product with an
  identity matrix, `unit`. The gain and the bias that the network learned are
  multiplied into the weights and biases of the products that read the
  result.
- **A residual sum** is a sum of products, `unit * x .+ W2 * h`, which the
  cores add up in one tile.
- **The heads** need no products of their own. `Wq` has the weights of the
  queries once for each head, with the rows of the other heads zero, so that
  `reshape(q, 128, :)` has a column for every token and head. The scores of
  all of them are one product, and their softmax is its function.
- **The mask** is added to the scores as a product with `unit`: 0 where a
  token may attend and -10000 where it may not.
- **The values** are stored with the output weights of their head applied,
  so that the weighted sum over the values of all heads is one product,
  `cache.values * p`.

**A cache of fixed size.** The keys and values of the tokens so far are kept
in two arrays for each block. Between `project!` and `attend!` the host
copies the keys and values of the new tokens into them with
[`IRON.on_host`](@ref). The arrays have the same size for every length of
the text, and the mask hides the positions that are not written yet. So every
token is the same launches with the same sizes, and nothing is planned or
compiled after the first one.

## One design for all launches

A token is 20 products. The host needs the keys and values in the middle of
each block, and a launch takes at most 15 arrays, so they are 5 launches.
With a design for each kind of launch, every launch loads another design,
which takes about 1.5 ms, far longer than the products. The example therefore
runs them on one [`IRON.SharedDesign`](@ref) (see
[One design for many launches](@ref)), made from a dry run of the network:

```julia
net.design = IRON.SharedDesign(() -> blocks!(net, buckets[first(BUCKETS)], mask, 1, 1))
```

A function under `@fuse` runs its launches when it returns, so two functions
that are called one after the other share none. Where the host has nothing
to do between two of them, the example calls one fused function that calls
both, which makes the attention of a block and the projections of the next
one function:

```julia
@fuse function attend_project!(attention!, a, x, cache, mask, w, next, w_next, unit, T)
    attention!(a, x, cache, mask, w, unit, T)
    return project!(next, a.out, w_next, unit, T)
end
```

Time for a token, for the tokens 17 to 64 of a text one at a time, and for a
text of 128 tokens as a whole:

| | a token | tokens/s | launches | loads of a design | 128 tokens as a whole |
|:--|--:|--:|--:|--:|--:|
| a design for each kind of launch | 18.1 ms | 55 | 11 | 11 | 19.8 ms |
| one shared design | 1.02 ms | 980 | 7 | 0 | 3.12 ms |
| and what the host does not interrupt in one fused function | 0.89 ms | 1120 | 5 | 0 | 3.4 ms |
| CPU, `Float32`, 6 threads | 0.04 ms | 27000 | | | 2.6 to 4.2 ms |

Of the 0.89 ms, 0.77 ms are the launches and 0.12 ms the host. The network
is far too small for the NPU to beat the CPU token by token: the cost is the
launches, not the arithmetic. For a text of 128 tokens as a whole the two
take about the same time.

In a new session the first token takes about 40 s with the designs in the
on-disk cache, and about 65 s without.

**Accuracy.** Over 16 held-out texts of 128 tokens, the NPU's logits are
within 0.11 of the `Float32` network's, the most likely character is the
same for 99.6 % of the tokens, and the loss is the same to three digits
(1.642 nats per character). The `BFloat16` activations cost nothing that can
be measured.

## Many texts at once, and a wider network

A launch costs the same whether its products are small or large. So the NPU
does well where a launch has real work: with a wider network, and with the
tokens of many texts as the columns of one product.
`examples/transformer_batched.jl` runs both: the network above and a wider
one (width 512, 4 blocks, 8 heads, texts of 256 tokens, 12.7 million
parameters), each for 1 to 128 texts at once.

Two things differ from the network for one text. The attention is computed
on the host, because every text has keys and values of its own, and a matrix
product has one left operand for all columns of the right one. And a layer
normalization is over each 128 rows of a column, since a function of whole
columns is computed in one tile of at most 128 rows; the wide network is
trained that way.

A step that runs one more token of each text, against the same network in
`Float32` on the CPU with 6 threads:

| network | texts | CPU, tokens/s | NPU, tokens/s | NPU over CPU |
|:--|--:|--:|--:|--:|
| wide  | 1   | 355   | 351   | 0.99 |
| wide  | 32  | 4190  | 7790  | 1.86 |
| wide  | 128 | 5140  | 11420 | 2.22 |
| small | 1   | 11600 | 1090  | 0.09 |
| small | 128 | 58200 | 60900 | 1.05 |

The small network only gets even at about 128 texts: a step's launches have a
fixed cost of about 0.7 ms, in which the CPU computes 32 tokens.

## Weights in lower precision

The matrices of weights can be stored in any of the formats of
[Operands in lower precision](@ref), with the biases, the caches and the
activations in `BFloat16`: `Network(...; store)` in the example. The same 16
texts, with the weights rounded on the CPU:

| weights | bytes per weight | same most likely character | loss |
|:--|--:|--:|--:|
| `BFloat16`       | 2    | 99.7 % | 1.6423 |
| MXINT8           | 1.03 | 99.3 % | 1.6426 |
| FP8 E4M3         | 1    | 96.9 % | 1.6435 |
| MXFP6 E2M3       | 0.78 | 97.0 % | 1.6434 |
| MXFP4 E2M1       | 0.53 | 88.7 % | 1.6649 |

The loss of the `Float32` network is 1.6422. Eight bits per weight cost at
most 0.001 nats per character, and four bits 0.02 to 0.03.

A shared design takes `BFloat16` operands only. So with these weights every
launch loads another design, and a token takes 22 to 25 ms whatever the
format, against 0.9 ms with `BFloat16` weights. For a network that runs
launch by launch, weights in lower precision do not pay with `@fuse`.

## The same network with tile kernels

`examples/transformer_tiles.jl` runs the network with
[tile kernels](@ref "Tile kernels"). A block is five stages: the queries,
keys and values as one dense layer of `3 d` rows; the attention, with a grid
point for every head, which is sent the cache 16 keys at a time and keeps a
running softmax; the output weights with the residual; and the two layers of
the MLP. The host stores the keys and values of a token in the cache between
the first stage and the second, so a token is three programs, each one
launch. In outline, for the two blocks:

```julia
@npu design = design projection!(blocks[1], x, weights[1], whole, keys)
remember!(caches[1], blocks[1].qkv, n, first)
@npu design = design block_and_next!(blocks[1], x, caches[1], mask, keys, weights[1], blocks[2], weights[2])
remember!(caches[2], blocks[2].qkv, n, first)
@npu design = design block_and_logits!(blocks[2], blocks[1].out, caches[2], mask, keys, weights[2], logits, head)
```

A token on its own is a tile of one column, and its dense layers are dealt
to the cores by the rows of their weights. A text as a whole runs in the same
three launches, with its dense layers dealt by tiles of 4 tokens. The code of
the kernels for both does not fit the 16 KiB of a core together, so a token
and a text have a design each ([`nt.design`](@ref)).

| | launches | ms a token | in launches | on the host |
|:--|--:|--:|--:|--:|
| `@fuse`, tokens 17 to 64 | 5 a token | 0.93 to 0.95 | 0.79 | 0.14 |
| tile kernels, tokens 17 to 64 | 3 a token | 0.40 | 0.33 | 0.07 |

| a text as a whole | `@fuse`, 5 launches | tile kernels, 3 launches |
|:--|--:|--:|
| 16 tokens | 1.04 ms | 0.43 ms |
| 64 tokens | 1.92 ms | 0.54 ms |
| 128 tokens | 3.13 ms | 0.72 ms |

The tile kernels are more than twice as fast, with three launches for a token
instead of five. Their logits are within 0.113 of the `Float32`
network's, and the loss is the same.
