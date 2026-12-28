```@meta
CurrentModule = IRON
```

# The `npu` dialect

IRON records what `@fuse` computes as IR of
[RegionIR](https://github.com/JuliaCompilers/RegionIR.jl): operations with
operands, attributes and results, some of which own nested regions. The
operations of IRON's own are the kinds of the `npu` dialect, which
[`register_npu_dialect!`](@ref) registers when the package is loaded
(`src/fuse/dialect.jl`). This page is the reference for them.
[From `@fuse` to a launch](@ref) shows the IR of a whole program.

The dialect is the IR of a *function*, the [`Epilogue`](@ref) of one product
or convolution. Its root holds `npu.input`, `npu.map`, `npu.reduce_cols`,
`npu.pool` and `npu.narrow`, and returns the result. The stages of a list and
their launches are not IR: see [From `@fuse` to a launch](@ref).

## Values and types

A value is a whole array or a number.

- An array has the type [`Arr{T,N}`](@ref Arr): element type and number of
  dimensions. Sizes are not part of a type, so the same computation on arrays
  of other sizes is the same IR. The sizes are kept next to the IR while an
  expression is recorded (`Expression.shapes`), and in the run IR they are the
  `size` attribute of each product and convolution.
- A number has its Julia type (`Float32`, `BFloat16`, `Int32`).
- In the body of an `npu.map` a value is what a core has for 16 elements at a
  time: a `Vec{16,T}` (`lanes(T)`), for an element of an array of `T` and for
  a number of type `T` alike.

The first argument of the root of every IR has the type `Nothing`: RegionIR
keeps that place for the function itself, and nothing uses it here.

## Kinds of a function

| Kind | Operands | Attributes | Result |
|---|---|---|---|
| `npu.input` | | `index::Int` | input `index` of the function |
| `npu.map` | `args...` | `bcast::Tuple` | the body applied to the elements of the operands |
| `npu.reduce_cols` | `x` | `op::Function` | one row: `op` over each column of `x` |
| `npu.pool` | `x` | `window::Int` | the largest of each `window x window` positions |
| `npu.narrow` | `x`, `shift` | | `x` shifted right, rounded and saturated to `Int8` |

All five are pure: they read and write no memory and may be removed, repeated
or moved, so `RegionIR.dce!` drops one that nothing uses.

### `npu.input`

Input 1 is the product or the convolution, an `Arr` of the accumulation type
(`Float32`, or `Int32` for `Int8` operands). Input `q + 1` is argument `q` of
the function: an `Arr`, or a number type for a number that the cores take at
run time.

### `npu.map`

An elementwise function. It has one region, `body`, with one argument per
operand, and `bcast` says how each operand is broadcast against the result:

| `bcast` | The operand is | A core's vector holds |
|---|---|---|
| `:elem` | an array of the size of the result | 16 elements of a column |
| `:row` | a vector with an element per row of the product (a bias) | the elements for those 16 rows |
| `:col` | one row with a value per column (a reduction, or a map of only such values) | the column's value in every lane |
| `:channel` | an array of `1 x 1 x channels` of a convolution | the elements for 16 output channels |
| `:scalar` | a number | the number in every lane |

The body is a list of `julia.call` operations, RegionIR's kind for a call of a
Julia function, and ends in a `core.yield` of one value. A conversion `T.(x)`
is recorded as a call of `convert_elements(T, x)`. The calls are not inlined or
checked further at this level: their code is taken when a core is compiled.

Rules (`check_map` and the type rules):

- The body has one argument per operand, `bcast` has one entry per operand
  from the list above, and the body yields one value.
- The body argument for an operand is `Vec{16,T}`, with `T` the element type
  of an array operand or the type of a `:scalar` operand.
- The result is an `Arr` whose element type is that of the vector the body
  yields.

### `npu.reduce_cols`

`sum` or `maximum` with `dims = 1`: `op` is `+` or `max` (`check_reduction`).
Operand and result are `Arr{Float32,2}`, so only functions of products of
`BFloat16` matrices have them. The result has one row and is broadcast as
`:col` by the maps that use it.

### `npu.pool`

`maxpool` with a square window, side by side. `window` is at least 1
(`check_pool`), and operand and result are `Arr{Float32,4}`. A function has at
most one (`fuse_conv`).

### `npu.narrow`

The outermost `shift_round_saturate.(Int8, x, shift)` of a function of a
product of `Int8` matrices. `shift` is a literal integer from 0 to 31
(`check_narrow`), the operand is `Arr{Int32,2}` and the result `Arr{Int8,2}`.
It is a kind of its own, not a call in a map, because the cores narrow 64
lanes at a time after everything else is computed 16 lanes at a time
([`narrowing`](@ref)).

## How things are represented

**Operands in lower precision.** An operand is recorded with the element type
it is stored as. A matrix of microfloats is an `Arr` of that type, and a
[`QuantizedMatrix`](@ref) is an `Arr` of [`Packed`](@ref) or [`MX`](@ref)
chunks. The product is `Arr{Float32,2}` as for `BFloat16`, since the cores
decode them to that.

**Numbers.** [`runtime_arguments`](@ref) decides by type. A number that the
cores take at run time is an `npu.input` of its type and a `:scalar` operand
of a map. Any other number is a literal operand of the
call that uses it, and a different value is different IR.

**Narrowing.** A quantized layer has its bias as an `Int32` vector, its
function on `Int32` vectors, and the `npu.narrow` last. The shift is a literal:

```julia-repl
julia> only(statements_of(quantized!, hq, Wq, xq, bq)).fused.ir   # h .= shift_round_saturate.(Int8, relu.(W * x .+ b), 7)
IR ^1(%1::Nothing) {
  %2 = npu.input {index = 1} :: Arr{Int32, 2}
  %3 = npu.input {index = 2} :: Arr{Int32, 1}
  #3: %4 = npu.map %2, %3 {bcast = (:elem, :row)} :: Arr{Int32, 2} {
    ^2(%5::Vec{16, Int32}, %6::Vec{16, Int32}):
      %7 = julia.call +, %5, %6 :: Vec{16, Int32}
      %8 = julia.call relu, %7 :: Vec{16, Int32}
      core.yield %8
  }
  %9 = npu.narrow %4, 7 :: Arr{Int8, 2}
  core.return %9
}
```

`statements_of` is the helper of [From `@fuse` to a launch](@ref).

## The verifier

`RegionIR.verify(ir)` checks an IR in three steps. First the schema of every
operation: the operands, attributes, results and regions that its kind was
registered with, and that every value is defined before it is used. Then the
`check` function of each kind, which the sections above name. Last, if all
that holds, the rules of the *layer* of the IR. Every IR of the dialect has
the layer [`NPUTypes`](@ref) (`RegionIR.setlayer!`), whose rules are the type
rules above (`type_problem`).

The IR of a function is
checked as it is recorded, by the recording code itself, which gives the
errors that a user sees. The tests build broken IR by hand and verify it with
`RegionIR.verify(ir; throw = false)` ("the npu dialect" in `test/fuse.jl`).

## What IRON uses of RegionIR

Besides the kinds and the verifier, the dialect relies on these parts of
RegionIR:

| RegionIR | Used for |
|---|---|
| `RegionIR.structural_hash`, `RegionIR.isequivalent` of whole IRs | one `Epilogue` per structure ([`intern`](@ref)) and its `key` |
| `RegionIR.inline!` into an IR made with `RegionIR.IR(RegionIR.JuliaInfo, ...)` | splicing the functions of an `Epilogue` into core code ([`apply!`](@ref)) |
| `applied` regions of a `RegionIR.RegionOwner` | the body of an `npu.map` |

Recording finds equal maps itself as it records them (`same_body` in
`src/fuse/record.jl`).
