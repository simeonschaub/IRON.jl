```@meta
CurrentModule = IRON
```

# A character-level GPT

`examples/transformer.jl` runs a small decoder-only transformer on the NPU: two
blocks of width 128 with four heads, a context of 128 characters and a
vocabulary of 95, with layer normalization before the attention and before the
MLP. It is trained on the CPU on the works of Shakespeare (with Flux, about
five minutes, once) and then continues a text one character at a time, with
every matrix product, layer normalization, attention and softmax computed by
the cores. This page is about how such a network is written for the NPU, and
what it costs.

```sh
julia --project=examples -t 6 examples/transformer.jl             # train, check and sample on the CPU
IRON_RUN=1 julia --project=examples -t 6 examples/transformer.jl  # and on the NPU, timed
```

## The network as products

The tokens of a text are the columns of the activations, a `BFloat16` matrix of
128 rows. Everything a block computes is a product with a function of its
columns, in the forms of [`@fuse` and networks](@ref):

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

- **Layer normalization** is [`layernorm`](@ref) of a product with an identity
  matrix, `unit`. The cores bring a column to mean 0 and variance 1; the gain
  and the bias that the network learned are multiplied into the weights and
  biases of the products that read the result.
- **A residual sum** is a sum of products, `unit * x .+ W2 * h`, which the
  cores add up in one tile.
- **The heads** need no products of their own. `Wq` has the weights of the
  queries once for each head, with the rows of the other heads zero, so that
  `reshape(q, 128, :)` has a column for every token and head. The scores of
  all of them over the keys are one product, and their softmax over the keys
  is its function.
- **The mask** is added to the scores as a product with `unit`: 0 where a
  token may attend and -10000 where it may not, which the softmax turns into a
  weight of 0.
- **The values** are stored with the output weights of their head applied
  (`Wvo` is those times the weights of the values, for each head), so that the
  weighted sum over the values of all heads is one product,
  `cache.values * p`, and the residual is added to it.

## A cache of fixed size

The keys and the values of the tokens so far are kept in two arrays for each
block, `cache.keys` with a row for each of the 128 positions of a text and
`cache.values` with a column for each position and head. Between `project!`
and `attend!` the host copies the keys and values of the new tokens into them
with [`IRON.on_host`](@ref), which reads or writes a part of an array without
a transfer of the rest.

The arrays have the same size for every length of the text: the mask has
-10000 in the rows of the positions that are not written yet. So a token on
its own is always the same launches with the same sizes, and nothing is
planned or generated for it after the first one. A text is first run as a
whole (`prefill!`), in arrays of 16, 32, 64 or 128 columns, whichever holds
it, with a mask that lets each token attend to those before it; every further
token is one column of an array of 16 (`decode!`). After one text of each of
the four sizes and one token, the session has all 16 plans it will use, for
any length of text. This was checked with three texts decoded token by token
to 128 and a prefill of every length from 1 to 128: no plan, schedule or
design was added, and the slowest token took 1.7 ms against a median of
1.0 ms.

## One design for all launches

A token is 20 products. The host needs the keys and values in the middle of
each block, and a launch takes at most 16 host buffers, so they are 5 launches.
With a design for each kind of launch every one of them loads another design
onto the array, which takes 1.6 ms, far longer than the products. The example
therefore runs them on one [`IRON.SharedDesign`](@ref) (see
[One design for many launches](@ref)), whose cores have the code of the six
kinds of products of the network, 9.9 KiB of the 16 KiB of program memory, and
need 4096 bytes of stack. `aiecc` takes about 9 s for each of its three
compiled forms, once; later sessions take them from the on-disk cache.

Time per token, for the tokens 17 to 64 of a text one at a time, and for a
text of 128 tokens as a whole, with the NPU's clock at 1.74 to 1.81 GHz:

| | a token | tokens/s | launches | loads of a design | 128 tokens as a whole |
|:--|--:|--:|--:|--:|--:|
| a design for each kind of launch | 18.1 ms | 55 | 11 | 11 | 19.8 ms |
| one shared design | 1.02 ms | 980 | 7 | 0 | 3.12 ms |
| and `@fuse` around the blocks | 0.89 ms | 1120 | 5 | 0 | 3.4 ms |
| CPU, `Float32`, 6 threads | 0.04 ms | 27000 | | | 2.6 to 4.2 ms |

The first row is the network as its two functions for each block, each under
its own `@fuse`; with `@fuse` around the blocks that is 14.3 ms in 10
launches. Of the 0.89 ms, 0.77 ms are the launches and 0.12 ms the host: the embedding,
the copies into the caches and the logits. A launch of one product on this
design takes 0.06 to 0.08 ms and each further product of a launch about
0.02 ms, or 0.13 ms for the scores with their softmax. The network is far too
small for the NPU to be faster than the CPU token by token, where the cost is
the launches and not the arithmetic. For a text of 128 tokens as a whole the
two take about the same time.

In a new session the first token takes about 40 s with the designs in the
on-disk cache, and about 65 s without, when `aiecc` builds the three forms of
the shared design. These are approximate and depend on the machine: 9 to 13 s
to load the packages, the text and the weights, 22 to 25 s for the network
with its shared design (46 s when the forms are built), 5 to 7 s for the first
text and 0.5 to 0.9 s for the first token after it, nearly all of it Julia
compiling the package's code.

## What the NPU computes

The NPU's logits are checked against the same functions on the CPU with every
activation rounded to `BFloat16` as the NPU stores it, and both against the
network as it was trained, in `Float32`. Over 16 texts of 128 tokens of the
held-out text:

| | largest difference of a logit | same most likely character | loss, nats per character |
|:--|--:|--:|--:|
| `Float32` on the CPU | | | 1.6422 |
| CPU with `BFloat16` activations | 0.100 | 99.7 % | 1.6423 |
| NPU | 0.110 | 99.6 % | 1.6420 |

The `BFloat16` activations cost nothing that can be measured.

A text continued by its most likely character is the same text only as long
as no two logits are closer than these differences. Of 24 prompts continued
by 96 characters, the NPU writes the text of the `Float32` network for 16, and
the CPU with `BFloat16` activations for 15; where a text differs, the two
highest logits of the `Float32` network are at most 0.05 apart.

## Weights in lower precision

The matrices of weights can be stored in any of the formats of
[Operands in lower precision](@ref), with the biases, the caches and the
activations in `BFloat16`: `Network(...; store)` in the example. A format
without scales of its own holds a matrix times a power of two. The product
that follows a layer normalization cannot pass that factor on as a ReLU does,
so it is divided out where it costs nothing: in the function of the hidden
layer before its GELU, by the host as it copies keys and values into the
caches and reads the logits, and for the output of the MLP by adding it to the
residual as a product with an identity matrix over the factor.

The same 16 texts, with the weights rounded on the CPU and for four of the
formats on the NPU, whose logits are within 0.10 of the CPU's with the same
weights:

| weights | bytes per weight | largest difference of a logit | same most likely character | loss | NPU: same character | NPU: loss |
|:--|--:|--:|--:|--:|--:|--:|
| `BFloat16`       | 2    | 0.100 | 99.7 % | 1.6423 | 99.6 % | 1.6420 |
| MXINT8           | 1.03 | 0.236 | 99.3 % | 1.6426 | 99.3 % | 1.6421 |
| MXFP6 E2M3       | 0.78 | 0.548 | 97.0 % | 1.6434 | | |
| FP8 E4M3         | 1    | 0.657 | 96.9 % | 1.6435 | 96.7 % | 1.6435 |
| MXFP8 E4M3       | 1.03 | 0.874 | 96.3 % | 1.6427 | 96.3 % | 1.6427 |
| FP6 E2M3, packed | 0.75 | 0.995 | 96.0 % | 1.6470 | | |
| FP8 E5M2         | 1    | 1.476 | 94.4 % | 1.6474 | | |
| MXFP4 E2M1       | 0.53 | 3.185 | 88.7 % | 1.6649 | 88.8 % | 1.6644 |
| FP4 E2M1, packed | 0.5  | 3.141 | 87.5 % | 1.6683 | | |

The loss of the `Float32` network is 1.6422. Eight bits per weight cost at
most 0.001 nats per character, and four bits 0.02 to 0.03.

A shared design takes `BFloat16` operands only, so the products with these
weights run on designs of their own, and the array changes designs again: a
token is 10 launches, each of which loads another design, and takes 22 to
25 ms whatever the format, against 0.9 ms with `BFloat16` weights. A core of
a shared design has no room for the buffer that a tile is decoded into: its
two tiles of A of 128 rows are half of its 64 KiB. Decoding a column at a time
as it is multiplied would need none, and is what a shared design needs before
weights in lower precision are worth their bytes in a network that runs launch
by launch.
