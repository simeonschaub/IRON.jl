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
onto the array, which takes about 1.5 ms, far longer than the products. The example
therefore runs them on one [`IRON.SharedDesign`](@ref) (see
[One design for many launches](@ref)), which it makes when the network is
made, from a dry run of the network:

```julia
net.design = IRON.SharedDesign(() -> blocks!(net, buckets[16], mask, 1, 1))
```

A dry run records the products and computes none, so there are no keys and
values for the host to copy: where `blocks!` would read them it asks
[`IRON.dry_run`](@ref) and leaves the copy out. One size of text is enough,
as the design does not depend on the sizes. Its cores have the code of the six
kinds of products of the network, 9.7 KiB of the 16 KiB of program memory, and
need 4160 bytes of stack. `aiecc` takes about 10 s for each of its three
compiled forms, one for each width of tile that a launch can have, once; later
sessions take them from the on-disk cache.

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
the launches and not the arithmetic; see
[Many texts at once, and a wider network](@ref) for where it is. For a text of 128 tokens as a whole the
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

## Many texts at once, and a wider network

A launch costs the same whether its products are small or large, so the NPU
does well where a launch has real work: with a wider network, and with the
tokens of many texts as the columns of one product. `transformer_batched.jl`,
which the example includes, runs both: the network above and a wider one
(width 512, 4 blocks, 8 heads, texts of 256 tokens, 12.7 million parameters,
trained for 15 minutes to a held-out loss of 2.12 nats per character), each
for 1 to 128 texts at once.

```julia
design = batch_design(parameters, WIDE)     # an `IRON.SharedDesign`, from a dry run
net = Batch(parameters, WIDE, NPUArray, BFloat16, BFloat16; texts = 64, design)
logits = prefill!(net, tokens)        # tokens: n x 64, logits: vocabulary x n x 64
logits = decode!(net, next)           # one more token of each text
```

Three things differ from the network for one text:

- **The attention is computed on the host.** Every text has keys and values
  of its own, and a matrix product has one left operand for all columns of the
  right one: the scores of `B` texts would be `B` products of a few columns
  each, or one product in which every query meets the keys of every text, `B`
  times the work. The products with the weights are over nine tenths of the
  arithmetic of a token, `12 d^2` multiplications a block against `2 d` for
  each key, and those are what the cores compute. The host reads the queries,
  keys and values of the new tokens, which the cores compute as one product
  with the three matrices one below the other, and writes what the tokens
  attend to.
- **A layer normalization is over each 128 rows of a column**, four parts of a
  column of the wide network, which is also how that network is trained. A
  function of whole columns is computed in one tile of a core, and a tile has
  at most 128 rows (see [`@fuse` and networks](@ref)). As a matrix of 128
  rows the activations have a column for each part:
  `layernorm(unit * reshape(x, 128, :))`. For the same reason the cores could
  not compute a softmax over the 256 keys of a text of the wide network.
- **A block is two launches**, of 13 host buffers each, with the host's
  attention between one block's second and the next one's first, so that a
  step is 5 launches for the small network and 9 for the wide one, all on one
  shared design: 4 kinds of products, 6.9 KiB of program memory and 4544
  bytes of stack. `batch_design` makes it from a dry run of a network of one
  text, and the two networks have the same kinds, so they share its compiled
  forms.

A step that runs one more token of each text, against the same network in
`Float32` on the CPU with 6 threads for BLAS, the GELU and the attention. The
NPU's clock was between 1.5 and 1.75 GHz. The machine does other work, and
from run to run the times of either side vary by a few tenths:

| network | texts | CPU, tokens/s | NPU, tokens/s | NPU over CPU | NPU, a step | in launches | attention | other host work |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| wide  | 1   | 355   | 351   | 0.99 | 2.9 ms  | 2.2 ms | 0.1 ms | 0.6 ms |
| wide  | 8   | 2190  | 3010  | 1.37 | 2.7 ms  | 2.1 ms | 0.2 ms | 0.4 ms |
| wide  | 32  | 4190  | 7790  | 1.86 | 4.1 ms  | 3.0 ms | 0.7 ms | 0.5 ms |
| wide  | 64  | 5320  | 10110 | 1.90 | 6.3 ms  | 4.7 ms | 0.9 ms | 0.8 ms |
| wide  | 128 | 5140  | 11420 | 2.22 | 11.2 ms | 8.4 ms | 1.8 ms | 1.0 ms |
| small | 1   | 11600 | 1090  | 0.09 | 0.9 ms  | 0.7 ms | 0.03 ms | 0.2 ms |
| small | 8   | 40600 | 6970  | 0.17 | 1.2 ms  | 0.8 ms | 0.05 ms | 0.3 ms |
| small | 32  | 35200 | 26500 | 0.75 | 1.2 ms  | 0.9 ms | 0.1 ms | 0.2 ms |
| small | 64  | 59200 | 47900 | 0.81 | 1.3 ms  | 1.0 ms | 0.1 ms | 0.2 ms |
| small | 128 | 58200 | 60900 | 1.05 | 2.1 ms  | 1.5 ms | 0.3 ms | 0.3 ms |

The wide network takes the NPU as long as the CPU for a single text, and
less from a few texts on, twice less at 64 to 128: its weights are 50 MB,
which the CPU reads once for every step, and a step on the NPU costs about the
same for 16 columns as for one. The small network only gets even at about 128
texts: a step's launches have a fixed cost of about 0.7 ms, in which the CPU
computes 32 tokens.

64 tokens of each text as a whole:

| network | texts | CPU, tokens/s | NPU, tokens/s | NPU over CPU |
|:--|--:|--:|--:|--:|
| wide  | 1  | 4250  | 7000  | 1.65 |
| wide  | 8  | 6100  | 12210 | 2.00 |
| wide  | 32 | 7060  | 13570 | 1.92 |
| small | 1  | 55400 | 35000 | 0.63 |
| small | 8  | 99300 | 68900 | 0.69 |
| small | 32 | 81000 | 88600 | 1.09 |

The logits of 8 texts, 16 tokens of each as a whole and 16 more one at a
time, against the `Float32` network on the CPU: for the wide network the
largest difference is 0.019 and the most likely character the same for 256 of
256 tokens (the network is less sure of itself after its short training, and
its logits are smaller), and for the small one 0.071 and 253 of 256, where the
CPU with activations rounded to `BFloat16` has 254.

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

## The same network with tile kernels

`examples/transformer_tiles.jl` runs the network with
[tile kernels](@ref "Tile kernels"), written as loads and stores of tiles on
a grid rather than found in array expressions. A block is five stages: the queries, keys and
values as one dense layer of `3 d` rows; the attention, a kernel of the
example with a grid point for every head, which is sent the cache 16 keys at a
time and keeps the softmax as they arrive; the output weights with the
residual; and the two layers of the MLP. The host stores the keys and the
values of a token in the cache between the first stage and the second, so a
token is three programs, each one launch:

```julia
@npu design = design projection!(blocks[1], x, weights[1], whole, keys)
remember!(caches[1], blocks[1].qkv, n, first)
@npu design = design block_and_next!(blocks[1], x, caches[1], mask, keys, weights[1], blocks[2], weights[2])
remember!(caches[2], blocks[2].qkv, n, first)
@npu design = design block_and_logits!(blocks[2], blocks[1].out, caches[2], mask, keys, weights[2], logits, head)
```

`keys` is the number of blocks of 16 keys that the caches hold, and `whole`
says whether the columns are a text or one token.

A token on its own is a tile of one column, and its dense layers are dealt to
the cores by the rows of their weights. A text is run as a whole, in the same
three launches: its dense layers are dealt by tiles of 4 tokens, and its
attention by the head and by blocks of 16 tokens, each of which sees the keys
of the blocks before it and, through a mask, those of its own. The kernels are
compiled for their tiles, five for each, and the code of all ten is more than
the 16 KiB of a core, so a token and a text have a design each
([`nt.design`](@ref)).

| | launches | ms a token | in launches | on the host |
|:--|--:|--:|--:|--:|
| `@fuse`, tokens 17 to 64 | 5 a token | 0.93 to 0.95 | 0.79 | 0.14 |
| tile kernels, tokens 2 to 16 | 3 a token | 0.51 | 0.48 | 0.03 |
| tile kernels, tokens 17 to 64 | 3 a token | 0.38 | 0.35 | 0.03 |
| tile kernels, tokens 65 to 128 | 3 a token | 0.38 | 0.34 | 0.03 |

| a text as a whole | `@fuse`, 5 launches | tile kernels, 3 launches |
|:--|--:|--:|
| 16 tokens | 1.04 ms | 0.53 ms |
| 32 tokens | 1.33 ms | 0.60 ms |
| 64 tokens | 1.92 ms | 0.70 ms |
| 128 tokens | 3.13 ms | 0.90 ms |

The rows of `@fuse` are those that `examples/transformer.jl` prints; the two
examples share the trained network, the checks and the timing
(`examples/transformer_common.jl`).

Over the 16 held-out texts the logits are within 0.113 of the `Float32`
network's, the most likely character is the same for 99.5 % of the tokens
and the loss is 1.6422 nats per character, as in `Float32`.
