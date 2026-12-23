```@meta
CurrentModule = IRON
```

# From `@fuse` to a launch

This page follows one program from the source that a user writes to the launch
on the NPU, and names the code that does each step. The program is a layer of a
network and a softmax head on `BFloat16` matrices; a convolution follows at the
end. [The `npu` dialect](@ref) is the reference for the IR that the steps pass
along, and [Extending and debugging](@ref) says how to change them.

```julia
using IRON, NNlib
using IRON: RegionIR, Arr
using BFloat16s: BFloat16
using NNlib: relu, softmax, conv, maxpool

@fuse function classify!(p, h, x, W1, b1, W2, b2)
    h .= BFloat16.(relu.(W1 * x .+ b1))
    p .= softmax(W2 * h .+ b2; dims = 1)
    return p
end
```

## The steps

```text
 source          @fuse function classify!(...) ... end           src/linalg/fusion.jl
    |  the macro rewrites products and calls, and wraps the body in `fusing`
    v
 lazy objects    MatMul, Conv, Broadcasted, Unevaluated, ...     src/linalg/fusion.jl, src/nn/conv.jl
    |  `.=` materializes a broadcast: `copyto!` -> `fuse` -> `recorded`
    v
 Epilogue        the function of one product, as IR              src/fuse/record.jl, epilogue.jl
    |  `enqueue!` of a `Statement`                               caches: RECORDED, EPILOGUES
    v
 queue           the statements of the expression                src/fuse/launch.jl
    |  `flush!` -> `schedule`: `record_run`, `fuse!`,            cache: SCHEDULES
    |  `partition!`, `RegionIR.verify`
    v
 launches        `Launch`es of `StageInfo`s
    |  `plan!` -> `make_plan`: layout, design, core code,        caches: PLANS, GENERIC_DESIGNS,
    |  `aiecc`, instructions                                     CONV_DESIGNS, and on disk
    v
 plan            `MatMulPlan` or `ConvPlan`                      src/linalg/plan.jl, src/nn/plan.jl
    |  `launch!`: stand-ins, arguments, headers, `run!`
    v
 NPU             XRT runs the instructions on the design         src/runtime.jl
```

Everything up to the plan runs once for a kind of program. A call that finds
its statements in the caches goes from the queue to `launch!` with a few
dictionary lookups.

Most steps need no NPU and no toolchain. The examples below run on arrays
that have no device buffer, which is how the tests make them:

```julia
host(T, dims...) = NPUArray{T, length(dims)}(nothing, zeros(T, dims...))

N = 1024                                            # the batch
W1, b1 = host(BFloat16, 512, 784), host(BFloat16, 512)
W2, b2 = host(BFloat16, 10, 512), host(BFloat16, 10)
x, h, p = host(BFloat16, 784, N), host(BFloat16, 512, N), host(Float32, 10, N)
```

## The macro and the lazy objects

[`@fuse`](@ref) changes two things in its expression. A product that is an
operand of a broadcast becomes a call of [`lazy_product`](@ref), which gives a
[`MatMul`](@ref) for `NPUArray` matrices and `a * b` for anything else. A call
of a function with such an expression as an argument becomes a call of
`unevaluated_call`, which hands the function the expression before it is
computed if the function says it can take it ([`fuses`](@ref)). The whole
expression, or the body of a function, runs inside [`fusing`](@ref):

```julia-repl
julia> Base.remove_linenums!(@macroexpand @fuse h .= BFloat16.(relu.(W1 * x .+ b1)))
:((IRON.fusing)((()->begin
              h .= BFloat16.(relu.((IRON.lazy_product)(W1, x) .+ b1))
          end)))

julia> Base.remove_linenums!(@macroexpand @fuse p .= softmax(W2 * h .+ b2; dims = 1))
:((IRON.fusing)((()->begin
              p .= (IRON.unevaluated_call)(softmax, (IRON.unevaluated).((IRON.lazy_product)(W2, h) .+ b2); dims = 1)
          end)))
```

From here on Julia's broadcasting does the work. A `MatMul` has the broadcast
style [`MatMulStyle`](@ref), so `BFloat16.(relu.(MatMul .+ b1))` is a
`Broadcasted` tree with the product as a leaf, and nothing is computed until it
is materialized. The objects that can stand in such a tree:

| Object | Made by | Stands for |
|---|---|---|
| [`MatMul`](@ref) | `lazy_product` | a matrix product |
| [`Conv`](@ref) | [`lazy_call`](@ref) of `NNlib.conv` | a convolution |
| `Broadcast.Broadcasted` | Julia, for `f.(...)` | an elementwise function |
| [`Unevaluated`](@ref) | [`unevaluated`](@ref) | a broadcast as an array, for a function such as `softmax` to take |
| [`ColumnReduction`](@ref) | `sum` and `maximum` with `dims = 1` | a value per column of a product |
| [`Pooled`](@ref) | `NNlib.maxpool` | the pooling of a convolution |

`softmax` of an `Unevaluated` is IRON's method in its extension for NNlib,
[`column_softmax`](@ref), which builds the softmax from broadcasts and two
`ColumnReduction`s and returns an `Unevaluated` again.

Storing such a tree into an `NPUArray` with `.=`, or copying it, calls
`copyto!` for the style, which splits the tree with [`fuse`](@ref) (or
[`fuse_conv`](@ref)) and queues the result:

```julia-repl
julia> lazy(f, args...) = Broadcast.broadcasted(f, args...);

julia> layer = Broadcast.instantiate(lazy(BFloat16, lazy(relu, lazy(+, IRON.lazy_product(W1, x), b1))));

julia> fused, product, arguments = IRON.fuse(layer);

julia> fused
Epilogue(BFloat16(relu(+(x, a1))))

julia> product
512×1024 MatMul{Float32}: the product of a 512×784 BFloat16 and a 784×1024 BFloat16 matrix, computed when it is materialized

julia> only(arguments) === b1
true
```

## Recording an expression

`fuse` hands the tree to [`recorded`](@ref), which records it the first time it
meets one of its kind. Recording ([`record_expression`](@ref), in
`src/fuse/record.jl`) walks the tree and builds IR of the `npu` dialect in an
[`Expression`](@ref): `npu.input` 1 is the product, every other input is an
argument of the function in the order the tree first uses it, and every
broadcast is an `npu.map` whose body calls the Julia functions on vectors of 16
elements (the lanes of a [`Vec`](@ref)).

```julia-repl
julia> e, v = IRON.record_expression(layer);

julia> e.ir
IR ^1(%1::Nothing) {
  %2 = npu.input {index = 1} :: Arr{Float32, 2}
  %3 = npu.input {index = 2} :: Arr{BFloat16, 1}
  #3: %4 = npu.map %2, %3 {bcast = (:elem, :row)} :: Arr{BFloat16, 2} {
    ^2(%5::Vec{16, Float32}, %6::Vec{16, BFloat16}):
      %7 = julia.call +, %5, %6 :: Vec{16, Float32}
      %8 = julia.call relu, %7 :: Vec{16, Float32}
      %9 = julia.call IRON.convert_elements, BFloat16, %8 :: Vec{16, BFloat16}
      core.yield %9
  }
}

julia> e.shapes[v]
(512, 1024)
```

What recording checks, and where the error messages of a rejected expression
come from:

- `body_leaf!` takes the leaves. An `NPUArray` has to be a vector along the
  rows of the product (or `1 x 1 x channels` for a convolution) of the right
  element type (`check_argument`). A number is either an argument that the
  cores take at run time or a literal in the body: [`runtime_arguments`](@ref)
  decides by its type, and `is_compiled` by its position in a call. A function
  has to be a named function or a type, not a closure that captures values.
- `typed_body` infers what every call returns for the vectors a core calls it
  with (`Base.promote_op`). A function without a method for a `Vec`, or
  without a concrete result, is rejected here with the list of what a `Vec`
  supports.
- `map_value!` makes the `npu.map`. The same body of the same operands is one
  map. A map that mixes single elements with values that a column shares is
  split (`separate!`), so that the part of a column is computed once for it.
  The outermost `shift_round_saturate.(Int8, ..., shift)` of a product of
  `Int8` matrices becomes an `npu.narrow`.
- `record_value!` has a method for each lazy object. Those for
  `ColumnReduction` and `Pooled` make `npu.reduce_cols` and `npu.pool`.
- The caller checks the size of the result (`fuse`, `fuse_conv`) and makes the
  [`Epilogue`](@ref).

### What an `Epilogue` is

An [`Epilogue`](@ref) is the function that the cores apply to a product or a
convolution right after they compute it and before the result leaves the core:
for the layer above, "add input 2 along the rows, apply `relu`, convert to
`BFloat16`". It is the recorded IR, with the values of the product and of the
result named.

Like an `Expr` it is code held as data, which IRON can read, and not a closure.
It differs from an `Expr` in three ways:

- It is typed IR, not syntax. It is recorded from the broadcast tree, after
  Julia has decided which functions are called, and every value has a type. A
  subexpression that is used twice is one value.
- It holds no arrays and no sizes. The product is input 1 and the arguments are
  inputs 2, 3 and so on, so the same function of other arrays, or of arrays of
  other sizes, is the same `Epilogue`.
- There is one object per structure. [`intern`](@ref) keeps a table for the
  session, so two expressions that compute the same function give the same
  object, and its `key`, a hash of the structure, identifies the function.

It is used for three things:

- Its `key` is part of the keys of schedules, plans and compiled designs (see
  [Caches and what invalidates them](@ref)).
- The layout asks it what the function needs: how many arguments
  (`nargs`), whether it reduces whole columns, and what element type
  it stores.
- Its operations become the code of the cores (see [Core code](@ref)).

The softmax head, written the way the macro's expansion calls it:

```julia-repl
julia> head = softmax(IRON.Unevaluated(lazy(+, IRON.MatMul(W2, h), b2)); dims = 1);

julia> IRON.fuse(head.broadcast)[1]
Epilogue(*(exp(above_softmax_floor(-(+(x, a1), maximum(+(x, a1))))), inv(sum(exp(above_softmax_floor(-(+(x, a1), maximum(+(x, a1)))))))))
```

`show` prints an `Epilogue` as an expression of `x`, the product, and `a1`,
`a2`, ..., the arguments. The repeated subexpressions are one value each in the
IR, as the next section shows.

## The queue and the IR of a run

`copyto!` ends in `fused_matmul!` or `fused_conv!`, which check the destination
and queue a [`Statement`](@ref): the destination, the lazy product, the
`Epilogue` (or `nothing`) and its arguments. `enqueue!` appends it to the queue
of the task if `fusing` made one, and runs it at once otherwise. The queue is
run by [`flush!`](@ref) when the expression ends, and before anything on the
host reads or writes an `NPUArray`.

A queue that already exists is only added to. That gives a way to see what a
function queues without running it, which the rest of this page uses:

```julia
queued(f, args...) = task_local_storage(IRON.PENDING_KEY, IRON.Statement[]) do
    f(args...)
    copy(IRON.pending())
end
```

```julia-repl
julia> statements = queued(classify!, p, h, x, W1, b1, W2, b2);

julia> [s.fused for s in statements] == [fused, IRON.fuse(head.broadcast)[1]]
true

julia> kind = statements[1].kind;

julia> kind[1], kind[2], kind[4:6]...
(:matmul, 0xc981c0efec4f5af5, (BFloat16, BFloat16), BFloat16, (512, 784, 1024))

julia> kind[3] == IRON.fused_world(fused)
true
```

The `kind` of a statement is what identifies it but for its arrays: the kind of
producer, the key of its function, the world age of the code that the function
calls (see [Caches and what invalidates them](@ref)), the element types and the
sizes. The key is a hash that is only meant to hold within a session, so the
hexadecimal numbers on this page can be others on another machine or build.

[`schedule`](@ref) turns the statements of a flush, a *run*, into launches. It
looks the run up by the kinds of its statements and by how the arrays connect
them. The first time, it builds the IR of the run and lets three passes work on
it ([`run_ir`](@ref)).

[`record_run`](@ref) makes the arrays of the run the arguments of the IR, in
the order they are first used and each once, followed by the numbers that the
cores take at run time. Every statement becomes an `npu.matmul` or `npu.conv`,
a copy of the operations of its function, and an `npu.store`. An operation
that reads an array after a store into it takes the value of the store: the
second product below reads `%17`, not `%5`.

```julia-repl
julia> ir, arrays, numbers = IRON.record_run(statements);

julia> all(splat(===), zip(arrays, (W1, x, b1, h, W2, b2, p)))
true

julia> ir
IR ^1(%1::Nothing, %2::Arr{BFloat16, 2}, %3::Arr{BFloat16, 2}, %4::Arr{BFloat16, 1}, %5::Arr{BFloat16, 2}, %6::Arr{BFloat16, 2}, %7::Arr{BFloat16, 1}, %8::Arr{Float32, 2}) {
  %9 = npu.matmul %2, %3 {size = (512, 784, 1024)} :: Arr{Float32, 2}
  %10 = npu.argument %4 {index = 2} :: Arr{BFloat16, 1}
  #3: %11 = npu.map %9, %10 {bcast = (:elem, :row)} :: Arr{BFloat16, 2} {
    ^2(%12::Vec{16, Float32}, %13::Vec{16, BFloat16}):
      %14 = julia.call +, %12, %13 :: Vec{16, Float32}
      %15 = julia.call relu, %14 :: Vec{16, Float32}
      %16 = julia.call IRON.convert_elements, BFloat16, %15 :: Vec{16, BFloat16}
      core.yield %16
  }
  %17 = npu.store %11, %5 :: Arr{BFloat16, 2}
  %18 = npu.matmul %6, %17 {size = (10, 512, 1024)} :: Arr{Float32, 2}
  %19 = npu.argument %7 {index = 2} :: Arr{BFloat16, 1}
  #11: %20 = npu.map %18, %19 {bcast = (:elem, :row)} :: Arr{Float32, 2} {
    ^3(%21::Vec{16, Float32}, %22::Vec{16, BFloat16}):
      %23 = julia.call +, %21, %22 :: Vec{16, Float32}
      core.yield %23
  }
  %24 = npu.reduce_cols %20 {op = max} :: Arr{Float32, 2}
  #15: %25 = npu.map %20, %24 {bcast = (:elem, :col)} :: Arr{Float32, 2} {
    ^4(%26::Vec{16, Float32}, %27::Vec{16, Float32}):
      %28 = julia.call -, %26, %27 :: Vec{16, Float32}
      %29 = julia.call IRON.above_softmax_floor, %28 :: Vec{16, Float32}
      %30 = julia.call exp, %29 :: Vec{16, Float32}
      core.yield %30
  }
  %31 = npu.reduce_cols %25 {op = +} :: Arr{Float32, 2}
  #21: %32 = npu.map %31 {bcast = (:col,)} :: Arr{Float32, 2} {
    ^5(%33::Vec{16, Float32}):
      %34 = julia.call inv, %33 :: Vec{16, Float32}
      core.yield %34
  }
  #24: %35 = npu.map %25, %32 {bcast = (:elem, :col)} :: Arr{Float32, 2} {
    ^6(%36::Vec{16, Float32}, %37::Vec{16, Float32}):
      %38 = julia.call *, %36, %37 :: Vec{16, Float32}
      core.yield %38
  }
  %39 = npu.store %35, %8 :: Arr{Float32, 2}
  core.return nothing
}
```

[`fuse!`](@ref) wraps every product with the operations of its function and
its store in an `npu.stage`. What the stage reads from outside become its
operands and the arguments of its body, so a stage is the same IR wherever it
stands. Its `fused` attribute is the key of the `Epilogue` that
`stage_function` reads back from the body, which is the one that was recorded.

[`partition!`](@ref) then groups consecutive stages into `npu.launch`es. It is
greedy: a launch grows by the next stage as long as `shares_launch` accepts the
group. That function refuses a group of both products and convolutions, and
otherwise asks the kind of producer whether it has a layout for the group
(`fits_launch`, see [Layout](@ref)).

No kind has a layout for a group in which a stage would read stale contents
([`reads_stale`](@ref)). The stages of a launch run one after another on the
buffers themselves, so a stage reads what the ones before it stored. What the
host copies or packs before the launch is outside of that order: the arguments
of the functions, a matrix that needs a padded stand-in, the kernels of a
convolution, and the images of a batch that is run as a larger one. None of
those may be on a buffer that an earlier stage of the launch stores, and a
result that is in a stand-in until the launch is over is not read through
another array of its buffer. Buffers, not arrays: a `reshape` is another array
of the same buffer, [`StageInfo`](@ref) says which buffer each array of a stage
is on (`run_slots` tells them apart by `buffer_key`), and that is part of the
key of `SCHEDULES`, not of `PLANS`: the plan of stages that share a launch is
the same either way. A stage that reads a `reshape` of an earlier
result where it is shares the launch like any other.

For products, `fits_launch` accepts a group that a shape-generic design takes
or one that a design made for the sizes takes. Whether the shape-generic design
fits its cores is known only once it is built, which is after the run is
scheduled. If it does not, and no design for the sizes takes the group,
`make_plan` returns `nothing`: `plan!` then forgets the schedules, and
`run_statements!` schedules the statements from that launch on again. By then
`GENERIC_DESIGNS` holds `nothing` for the kind, which `fits_launch` reads, so
the group is split into launches that have designs.

`RegionIR.verify` checks the result against the rules of the dialect. A problem
here is a bug in IRON, not in the user's program. The lines of the `npu`
operations of the finished IR:

```julia
outline(ir) = foreach(println, filter(contains(r"npu\.\w+ "), split(sprint(show, MIME"text/plain"(), ir), '\n')))
```

```julia-repl
julia> IRON.fuse!(ir)
2

julia> launches = IRON.partition!(IRON.shares_launch, ir);

julia> RegionIR.verify(ir);

julia> outline(ir)
  #33: npu.launch {
      #29: %40 = npu.stage %2, %3, %4, %5 {producer = :matmul, fused = 0xc981c0efec4f5af5} :: Arr{BFloat16, 2} {
          %9 = npu.matmul %41, %42 {size = (512, 784, 1024)} :: Arr{Float32, 2}
          %10 = npu.argument %43 {index = 2} :: Arr{BFloat16, 1}
          #3: %11 = npu.map %9, %10 {bcast = (:elem, :row)} :: Arr{BFloat16, 2} {
          %17 = npu.store %11, %44 :: Arr{BFloat16, 2}
      #31: %45 = npu.stage %6, %40, %7, %8 {producer = :matmul, fused = 0x39f9711a74cde7e4} :: Arr{Float32, 2} {
          %18 = npu.matmul %46, %47 {size = (10, 512, 1024)} :: Arr{Float32, 2}
          %19 = npu.argument %48 {index = 2} :: Arr{BFloat16, 1}
          #11: %20 = npu.map %18, %19 {bcast = (:elem, :row)} :: Arr{Float32, 2} {
          %24 = npu.reduce_cols %20 {op = max} :: Arr{Float32, 2}
          #15: %25 = npu.map %20, %24 {bcast = (:elem, :col)} :: Arr{Float32, 2} {
          %31 = npu.reduce_cols %25 {op = +} :: Arr{Float32, 2}
          #21: %32 = npu.map %31 {bcast = (:col,)} :: Arr{Float32, 2} {
          #24: %35 = npu.map %25, %32 {bcast = (:elem, :col)} :: Arr{Float32, 2} {
          %39 = npu.store %35, %49 :: Arr{Float32, 2}
```

Both layers are one launch: they have the same number of columns, and the
second reads what the first stores through its host buffer.

The IR is not kept. `schedule` reads each launch into a [`Launch`](@ref): the
statements it covers, a [`StageInfo`](@ref) for each stage (what the layout
needs: kind of producer, function, element types, sizes, and which arrays are
its operands, destination and arguments), and which arrays and numbers of the
run the launch uses. `localize` renumbers the arrays within the launch, those
that are buffers of the design first.

```julia-repl
julia> _, _, (launch,) = IRON.schedule(statements);

julia> launch.statements, launch.arrays
(1:2, [1, 2, 4, 5, 7, 3, 6])

julia> [(s.size, s.out, s.arrays, s.arguments) for s in launch.stages]
2-element Vector{Tuple{Tuple{Int64, Int64, Int64}, DataType, Tuple{Int64, Int64, Int64}, Vector{Int64}}}:
 ((512, 784, 1024), BFloat16, (1, 2, 3), [6])
 ((10, 512, 1024), Float32, (4, 3, 5), [7])
```

The second stage reads array 3 of the launch as its B, which is the result of
the first.

## Stages on tile kernels

`src/fuse/tiles.jl` makes the stages of a launch calls of tile kernels (see
[Tile kernels](tile-kernels.md)), which then run as the stages of an `@npu`
program do. It is off (`ON_TILES`): the launches below are those of the
designs of `src/linalg` and `src/nn`, which some sizes are still faster on.

- [`fused_stages`](@ref) gives the calls of a stage, or `nothing` where there
  is no kernel for it: a product of matrices with its function,
  followed by [`fused_column_pass!`](@ref) for a function of columns too long
  for a tile of the product, or a convolution ([`fused_conv!`](@ref)).
- A product has two layouts. With many columns, a grid point is a tile of
  columns of `x`, and its core loads all the weights
  ([`fused_columns!`](@ref)). With few, a grid point is a band of the weights
  and a share of the columns: the four cores of a column of the array share
  the band, and the bands are dealt to the columns of the array
  ([`fused_bands!`](@ref)). Weights of more columns than a core holds a tile
  of are loaded in parts ([`fused_columns_parts!`](@ref),
  [`fused_bands_parts!`](@ref)), which are a step apart and overlap where the
  columns of a part do not divide those of the weights. Over bands, a core
  that has several tiles of columns too is sent its weights for each of them
  ([`fused_bands_groups!`](@ref)).
- The templates are the same for operands in low precision, which they have as
  [`nt.QuantizedTileArray`](@ref)s: `x` is decoded when it is loaded and the
  weights as they are multiplied. They are the same for `Int8` too, whose sums
  are `Int32`. [`typed_forms`](@ref) has the tile sizes of these.
- A sum of products, `W1 * x1 .+ W2 * x2`, is one kernel over tiles of
  columns that adds the terms to one tile of sums
  ([`fused_sum_columns!`](@ref)), each in parts where a core does not hold
  its weights whole.
- The kernel of a product is its template with the code of the stage's
  function where the template calls [`stage_column!`](@ref)
  ([`fused_kernel`](@ref), [`splice_stage!`](@ref)). Kernels with the same
  code are one ([`interned_kernel`](@ref)). The numbers of a function are
  `Float32` arguments of the kernel, so a launch runs with any of them.
- [`dense_forms`](@ref) lists the tile sizes of a product, the first that
  compiles and fits a core is taken, and [`fused_launch`](@ref) takes
  smaller ones where the kernels of a launch do not fit the cores of one
  design otherwise. Of convolutions it makes only some with smaller tiles
  if that fits. The two of LeNet both take four images at a time.
- With a pass, the product and the pass store tiles of `Float32` on one
  stream: of the tile sizes of the two, [`fused_stages`](@ref) takes those
  that are padded least to a common object, since the stream moves the
  padding like the tiles. The pass computes what its last reduction is taken
  over once, the exponentials of a softmax, and the result from that.
- The streams of a design carry objects of one size, and a host sends a tile
  that is less than an object with its padding, as a part of a transfer of
  its own. [`fused_launch`](@ref) therefore also makes the stages of a launch
  with tiles they have in common, and takes the launch whose transfers take
  the least time ([`launch_transfers`](@ref), `transfer_time`).
- `shares_launch` asks [`fused_launch`](@ref) for stages that all have
  kernels, so `partition!` still decides the launches. `lower_launch!` then
  replaces each `npu.stage` by its `nputile.stage`s
  ([`lower_stage!`](@ref)), and [`read_launch`](@ref) reads those back as
  the [`TileRun`](@ref) that the `Launch` holds.
- The weights of a convolution and the arguments of its function are packed
  by the host before each run (`npu.conv_weights`, [`PackedWeights`](@ref)),
  into an array of the launch's plan ([`TilePlan`](@ref)).
- The plans of the launches of a run are made before any of them runs
  (`run_statements!`). A build that finds the code of a launch's kernels too
  much for a core records that (`PROGRAM_OVERFLOWS`), and the whole run is
  scheduled again; the on-disk cache keeps the overflow, so a later session
  arrives at the same launches.
- Shared designs and their dry runs are not on tile kernels (`on_tiles`).

## Layout

`run_launch!` asks `plan!` for the plan of a launch, which `make_plan` builds
the first time a launch of its kind runs. For products (`src/linalg/plan.jl`)
the first step is the layout: how the products are cut into tiles and spread
over the 4 rows and 8 columns of cores.

`launch_layout` searches it. All products of a launch share the tiles: `m x k`
of A, `k x n` of B and `m x n` of the result.

- `row_layout` picks the height `m` and how many columns of the array a product
  uses, so that the busiest core has the fewest rows to compute.
- `column_layout` picks the width `n` and the rows of the array, preferring
  widths that divide the batch.
- `inner_layout` pads K where it has to.
- The function decides what the result FIFOs carry, and a function of whole
  columns needs the product to be one tile high or adds a pass of its own
  ([`ColumnPass`](@ref)).
- The last checks are the memory of a core (`staged_core`, at most
  `CORE_MEMORY` bytes) and the number of arguments.

The search returns `nothing` for products that cannot share a launch, which is
how `partition!` learns to split them. It returns a [`MatMulLayout`](@ref),
with a [`MatMulStage`](@ref) for each product, and for each matrix either
`nothing` (the design reads or writes the array where it is) or the size of a
zero-padded stand-in that the plan copies through on every call.

### Shape-generic designs and designs for the sizes

There are two ways to turn a layout into a design.

A *shape-generic* design is compiled for a kind of launch and computes that
launch for arrays of any size. Its cores read the number of tiles, the columns
to compute and the length along K from a header that the host sends ahead of
each product ([`GenericStage`](@ref), [`generic_headers`](@ref)), and only the
host's transfers differ from one size to the next. [`generic_layout`](@ref)
decides whether a launch has one and returns its layout. The kind
(`generic_kind`) is the element types the operands are stored as, the tiles,
the rows and columns of the array, the number of buffers, and for every
product the rows of a tile it uses, its function with the world age of its
code, and the element type of its result. For plain `BFloat16` products that
is 80 designs: tiles of 16, 32, 48 or 64 rows and 4, 8, 16, 32 or 64 columns,
on 1, 2, 4 or 8 columns of the array ([`precompile_classes`](@ref)).

A design of more columns than a launch needs runs it too, with the cores of
the other columns idle. The launches of a run whose kinds differ in the number
of columns and in nothing else ([`design_class`](@ref)) are therefore planned
on the columns of the widest of them and share its design: each launch on
another design than the one before it has the array configured again, which
takes longer than the narrower design saves. `launches_of` works that out for
the run and records it in [`Launch`](@ref)`.cols`, which is part of the key of
`PLANS`: the same launch in a run of its own is planned on the columns it
needs.

A design *for the sizes* has the sizes compiled in ([`CoreStage`](@ref)). It
is used when:

- `IRON.SHAPE_GENERIC[]` is `false`;
- the batch has fewer than 16 columns (32 for `Int8`);
- B is stored as packed codes or MX blocks;
- a function reduces columns of more rows than a tile holds;
- the launch is one plain product of two distinct `Int8` matrices that the
  design for the sizes takes where they are, which has taller tiles and is
  faster;
- the shape-generic design does not fit: a product would take more than 256
  sets of tiles of B, or a stride of the host's DMA would be too long;
- the code of a shape-generic core is larger than its program memory. Only the
  build tells: [`compile`](@ref) throws a [`ProgramOverflow`](@ref) and records
  it in the on-disk cache under the key of the design, so that the build is
  tried once and not in every session. [`generic_design`](@ref) returns
  `nothing` for it, remembers that for the session and logs it at the debug
  level, and `make_plan` falls back.

With tile kernels (`ON_TILES[]`), a shared design is a design of tile kernels
([`shared_tile_design`](@ref)): the kernels that the stages of the dry run
are, over tiles of a few columns, in one design ([`SharedTiles`](@ref)). A
core of a kernel over bands of the weights keeps its band and takes as many
tiles of columns as the launch has for it ([`fused_bands!`](@ref)). In
[`shared`](@ref) a stage is a call of one of those kernels, whatever tiles it
would have on a design of its own, so a launch of more columns than the dry
run had runs the same kernels on a larger grid, and a launch with a stage
that none of them computes runs outside the design. The code of all kernels
has to fit the program memory of a core, which is why the code of a stage's
function is in loops over the vectors of a column
(`UNROLLED_FUNCTION_ROWS`).

A *shared* design ([`SharedDesign`](@ref)) is a third, which the user makes
from a dry run of the program and asks for with [`shared`](@ref). It is a
shape-generic design that is generic in the products as well: a core runs a
single [`SharedStage`](@ref) in a loop, whose header says which of the
design's *kinds* the product is ([`shared_kind`](@ref): the function, the
element type of the result and the rows a core computes at a time). The code that adds up
tiles is there once, for tiles of 64 or 128 rows, and each kind adds the code
of its function. It goes through the machinery of the shape-generic designs:

- A `SharedDesign` is a value that does not change: its kinds, with their
  functions, the rows of its tiles, and whether its cores have the code for a
  size along `K` that is not whole tiles (`remainder`, about 3.7 KiB of the
  16 KiB of a core, so only if a recorded product needs it). The dry run
  records the runs of statements (`DRY_RUN`, read by `run_statements!`) and
  marks what they were to store as undefined until it ends. It has a queue of
  statements of its own, whatever `@fuse` expression it is in, and its record
  is locked and then closed, for the tasks it starts. `shared_design` then
  lays every product out on its own, as a design of 64 and one of 128 rows
  would take it, and keeps the kinds of the one that takes more products: a
  kind does not depend on the launch a product is in.
- [`shared_layout`](@ref) lays a launch out with `launch_layout(...; shared =
  rows, quiet = true)`: tiles of that many rows, results sent as `BFloat16`,
  8 columns of the array, 16 host buffers of which the last holds the headers.
  A launch that uses fewer buffers is given the headers for the others. It
  returns `nothing` and never fails, so `fits_launch` and `make_plan` go on to
  the layouts a launch has outside the scope.
- The header of a product has the sizes that a `GenericStage` reads and the
  same code computes its tiles (`tiles_code`, `header_sizes`). It is a tile of
  B, sent to each row of the array ahead of the product's own tiles, and not a
  tile of A for each column: a tile of A of such a design is up to 16 KiB, and
  eight of them for every product cost more than most products do.
- `fits_launch` accepts a group that the shared design of the scope takes, so
  the launches are cut at 15 arrays and not where the functions of the stages
  would no longer fit a core.
- A compiled form of the design is a [`GenericDesign`](@ref) in
  `GENERIC_DESIGNS`, made by [`shared_form`](@ref) behind `once!` like any
  other. Its key (`shared_form_key`) is what it is compiled for: the rows and
  the width of its tiles, `remainder`, and the kinds with the world ages of
  their functions. A launch has tiles of B of 4 to 64 columns (to 16 with
  tiles of 128 rows), and `compile_forms` builds the form for each width when
  the design is made, in a task each. Designs of the same kinds share their
  forms, and a form whose code does not fit a core is remembered as `nothing`,
  in the session and on disk, as for a shape-generic design.
- A plan on a shared design is kept in `PLANS` under the key of its form and
  the kinds of its stages, and a schedule under [`shared_mode`](@ref): the
  design's number and the world ages of its functions. After a function of a
  kind is defined again, the launches of the scope are scheduled and planned
  again, on a new form.
- A launch in the scope that does not run on the design is counted
  (`run_counts().fallbacks`), or with `strict` refused before anything is
  compiled for it, and again once it has its plan (`check_shared_launch`): a
  form that was forgotten with `IRON.empty_plans!` is built by the launch that
  needs it, and may turn out not to fit.

For the example:

```julia-repl
julia> layout, padded = IRON.generic_layout(launch.stages);

julia> (; layout.m, layout.k, layout.n, layout.rows)
(m = 64, k = 64, n = 64, rows = 4)

julia> [(; s.M, s.bands, s.cols, s.tilerows, s.K, s.N, s.out) for s in layout.stages]
2-element Vector{@NamedTuple{M::Int64, bands::Int64, cols::Int64, tilerows::Int64, K::Int64, N::Int64, out::DataType}}:
 (M = 512, bands = 1, cols = 8, tilerows = 64, K = 784, N = 1024, out = BFloat16)
 (M = 64, bands = 1, cols = 1, tilerows = 16, K = 512, N = 1024, out = Float32)

julia> [(; p.a, p.b, p.c) for p in padded]
2-element Vector{NamedTuple{(:a, :b, :c)}}:
 (a = nothing, b = nothing, c = nothing)
 (a = (64, 512), b = nothing, c = (32, 1024))
```

The layer uses all eight columns of the array with whole tiles, and its
matrices are used where they are. The head has 10 rows: it runs on one column,
uses 16 rows of a tile, and its `W2` and `p` go through padded stand-ins. Its
`Float32` result travels through the `BFloat16` result FIFOs as pairs of
elements, which is why 16 rows of it take 32 of the stand-in.

## The design

[`matmul_program`](@ref) (`src/linalg/design.jl`) builds the design in the
dataflow layer, the same [`Program`](@ref) of FIFOs, workers and a runtime
sequence that a user of the low-level API writes by hand: a FIFO of A for each
column of the array and one of B for each row, through memory tiles, a worker
on each of the 32 cores, and the result FIFOs joined per column.

A worker is a Julia function and the arguments that are known when it is
compiled. Here the function is `staged_core`, and the arguments say what each
stage of the launch does on this core:

```julia-repl
julia> cols, header = IRON.generic_cols(layout.stages), IRON.buffers(layout) + 1
(8, 8)

julia> program = IRON.generic_program(layout; cols, header, canonical = true);

julia> worker = first(program.runtime.workers);

julia> worker.kernel, worker.args
(IRON.staged_core, (IRON.CoreBuffers{true, false, false}(), (IRON.GenericStage{64, IRON.Hole{0xc981c0efec4f5af5}, BFloat16}(), IRON.GenericStage{16, IRON.Hole{0x39f9711a74cde7e4}, Float32}())))
```

The stages are singletons: everything is in their types. A function cannot be
a type parameter, so a [`Hole`](@ref) with the key of the `Epilogue` stands for
it.

The runtime sequence is the host's side: which parts of which buffer go to
which FIFO, in what order, and when to wait (`generic_sequence!`). With
`canonical = true` the program has a fixed sequence that is never run, so that
the MLIR of the design, and with it the entry of the on-disk cache, is the same
for every size. The sequence for the sizes at hand is made separately (see
[The build, and a new size without one](@ref)).

## Core code

[`generate_mlir`](@ref) emits the design and calls the kernel compiler
([`compile_kernel!`](@ref), `src/compiler/compiler.jl`) for each worker. The
compiler infers the worker's function with [`IRONInterpreter`](@ref), gets its
structured form from RegionIR (`RegionIR.code_structured`: loops and branches
as regions, no gotos) and lowers that to MLIR operation by operation. A
[`FifoHandle`](@ref) says which of the worker's endpoints it is, not which
FIFO, so the workers that run the same function on FIFOs of their own have the
same argument types. `generate_mlir` keeps the structured form of every
function it has compiled for the design (`STRUCTURED_KERNELS`), and structures
a function once for all of them; the name of a FIFO comes in when
[`acquire!`](@ref) and [`release!`](@ref) are lowered.

The program of a core is assembled from three kinds of pieces.

**Templates.** `staged_core` calls `run_stages!`, a generated function that
pastes together the code of each stage (`stage_code` in
`src/linalg/kernels.jl`). For a [`GenericStage`](@ref) that is: read the
header, then for every tile of the result take the arguments off A's FIFO
(`load_arguments!`), accumulate the pairs of operand tiles (`accumulate!`,
`mac_columns!`), and store the tile ([`store_tile!`](@ref)). These are
ordinary Julia functions that the kernel compiler inlines.

**Placeholder intrinsics.** Where a template applies the function of a stage it
calls a function declared with [`@intrinsic`](@ref), with the `Hole` as an
argument. Such a function has no body that could be inferred, so the call
reaches the kernel compiler as it is, and the compiler calls the method of
`emit_intrinsic!` for it. The placeholders are in `src/fuse/lower.jl` and
`src/nn/kernels.jl`:

| Intrinsic | Called by | Code it stands for |
|---|---|---|
| `store_column!` | [`store_tile!`](@ref) | the function of one column of a tile, 16 rows at a time, and the reductions of the column if it has any |
| `store_strips!` | `store_tile!` for `Int8` | the function in place on the `Int32` strips, then the narrowing to `Int8` |
| [`start_reduction!`](@ref), [`reduce_block!`](@ref), [`store_block!`](@ref) | [`ColumnStage`](@ref) | a function of columns longer than a tile, block by block |
| [`fused_value`](@ref) | `conv_channels!` | the function of 16 output channels at one position, pooling included |

**The spliced function.** The method of `emit_intrinsic!` looks up the
`Epilogue` of the `Hole` and builds the code as RegionIR with `emit_code!`.
[`value!`](@ref) walks the `Epilogue` from the result back to the product. For
each call in the body of an `npu.map`, [`apply!`](@ref) takes the structured
code of the Julia function for the vector types at hand (`structured_call`,
which asks RegionIR for the code of `inlined_call(f, args...)`) and copies it
in with `RegionIR.inline!`. The finished IR goes through the same `emit_block!`
as any kernel.

The code of one column of the layer, with a tile of 16 rows to keep it short
(the two helpers are used again under [Debugging](@ref)):

```julia
function column_ir(f, S, OC, T, M, N, R, O)
    types = Any[IRON.Tile{S, Tuple{M, N, 1}}, IRON.Tile{OC, Tuple{M, N, 1}}, IRON.Tile{T, Tuple{M, max(IRON.nargs(f), 1), 1}}, Int]
    ir = RegionIR.IR(RegionIR.JuliaInfo, Any[Nothing; types])
    b = RegionIR.Builder(ir)
    acc, out, ev, j = RegionIR.arguments(ir, RegionIR.ROOT)[2:end]
    IRON.column_code!(b, f, types[1], types[2], types[3], acc, out, ev, j, Val(R), O)
    RegionIR.return!(b, RegionIR.Literal(nothing))
    return ir
end

# The IR without the method instances that `julia.invoke` operations name.
brief(ir) = print(replace(sprint(show, MIME"text/plain"(), ir), r" \{target = .*\} ::" => " ::"))
```

```julia-repl
julia> brief(column_ir(fused, Float32, BFloat16, BFloat16, 16, 64, 16, BFloat16))
IR ^1(%1::Nothing, %2::Tile{Float32, Tuple{16, 64, 1}}, %3::Tile{BFloat16, Tuple{16, 64, 1}}, %4::Tile{BFloat16, Tuple{16, 1, 1}}, %5::Int64) {
  %6 = julia.call IRON.vload, Vec{16, Float32}, %2, 1, %5, 1 :: Vec{16, Float32}
  %7 = julia.call IRON.vload, Vec{16, BFloat16}, %4, 1, 1, 1 :: Vec{16, BFloat16}
  %8 = julia.invoke IRON.vcast, Vec{16, Float32}, %6 :: Vec{16, Float32}
  %9 = julia.invoke IRON.vcast, Vec{16, Float32}, %7 :: Vec{16, Float32}
  %10 = julia.invoke IRON.vadd, %8, %9 :: Vec{16, Float32}
  %11 = julia.invoke IRON.vbroadcast, Vec{16, Float32}, 0.0f0 :: Vec{16, Float32}
  %12 = julia.invoke IRON.vbroadcast, Vec{16, Int32}, 0 :: Vec{16, Int32}
  %13 = julia.invoke IRON.vreinterpret, Vec{16, Int32}, %10 :: Vec{16, Int32}
  %14 = julia.invoke IRON.vmax, %13, %12 :: Vec{16, Int32}
  %15 = julia.invoke IRON.vbroadcast, Vec{16, Float32}, 0.0f0 :: Vec{16, Float32}
  %16 = julia.invoke IRON.vsub, %15, %10 :: Vec{16, Float32}
  %17 = julia.invoke IRON.vreinterpret, Vec{16, Int32}, %16 :: Vec{16, Int32}
  %18 = julia.invoke IRON.vmax, %17, %12 :: Vec{16, Int32}
  %19 = julia.invoke IRON.vbroadcast, Vec{16, Int32}, 0 :: Vec{16, Int32}
  %20 = julia.invoke IRON.vreinterpret, Vec{16, Int32}, %11 :: Vec{16, Int32}
  %21 = julia.invoke IRON.vmax, %20, %19 :: Vec{16, Int32}
  %22 = julia.invoke IRON.vbroadcast, Vec{16, Float32}, 0.0f0 :: Vec{16, Float32}
  %23 = julia.invoke IRON.vsub, %22, %11 :: Vec{16, Float32}
  %24 = julia.invoke IRON.vreinterpret, Vec{16, Int32}, %23 :: Vec{16, Int32}
  %25 = julia.invoke IRON.vmax, %24, %19 :: Vec{16, Int32}
  %26 = julia.invoke IRON.vmax, %14, %21 :: Vec{16, Int32}
  %27 = julia.invoke IRON.vreinterpret, Vec{16, Float32}, %26 :: Vec{16, Float32}
  %28 = julia.invoke IRON.vmin, %18, %25 :: Vec{16, Int32}
  %29 = julia.invoke IRON.vreinterpret, Vec{16, Float32}, %28 :: Vec{16, Float32}
  %30 = julia.invoke IRON.vsub, %27, %29 :: Vec{16, Float32}
  %31 = julia.invoke IRON.vcast, Vec{16, BFloat16}, %30 :: Vec{16, BFloat16}
  %32 = julia.invoke IRON.vcast, Vec{16, BFloat16}, %31 :: Vec{16, BFloat16}
  %33 = julia.call IRON.vstore!, %32, %3, 1, %5, 1 :: Nothing
  core.return nothing
}
```

Operand `%2` is the tile that holds the product, `%3` the tile to send, `%4`
the bias and `%5` the column. The first two lines load 16 elements of the
product and of the bias, the lines up to `%10` are `+`, those up to `%30` are
NNlib's `relu` for a `Vec` (`max(x, zero(x))`, which a `Vec` of `Float32`
computes on the bits of its lanes as integers), and the last convert and store.

In the MLIR of the design the same code is in the body of each core, inside
the loops of the template. `program` has 32 cores and 2.6 MB of MLIR, so this
prints only the lines of the first `relu`:

```julia-repl
julia> mlir = IRON.generate_mlir(program);

julia> lines = split(mlir, '\n');

julia> first_store = findfirst(contains("arith.truncf"), lines);

julia> foreach(println, strip.(lines[(first_store - 14):(first_store + 1)]))
%242 = vector.load %72[%c0, %241, %c0] : memref<1x64x64xf32>, vector<16xf32>
%243 = vector.load %73[%c0, %c0, %c0] : memref<1x1x64xbf16>, vector<16xbf16>
%244 = arith.extf %243 : vector<16xbf16> to vector<16xf32>
%245 = arith.addf %242, %244 : vector<16xf32>
%246 = arith.bitcast %245 : vector<16xf32> to vector<16xi32>
%247 = arith.maxsi %246, %cst_14 : vector<16xi32>
%248 = arith.subf %cst_15, %245 : vector<16xf32>
%249 = arith.bitcast %248 : vector<16xf32> to vector<16xi32>
%250 = arith.maxsi %249, %cst_14 : vector<16xi32>
%251 = arith.maxsi %247, %cst_14 : vector<16xi32>
%252 = arith.bitcast %251 : vector<16xi32> to vector<16xf32>
%253 = arith.minsi %250, %cst_14 : vector<16xi32>
%254 = arith.bitcast %253 : vector<16xi32> to vector<16xf32>
%255 = arith.subf %252, %254 : vector<16xf32>
%256 = arith.truncf %255 : vector<16xf32> to vector<16xbf16>
vector.store %256, %238[%c0, %241, %c0] : memref<1x64x64xbf16>, vector<16xbf16>
```

The functions of a fused expression are compiled like any kernel, so the same
restrictions apply: no allocation, no dynamic dispatch, loops that RegionIR can
structure, and only calls that have a lowering or can be inlined. A violation
is a [`KernelError`](@ref) from `generate_mlir`.

## The build, and a new size without one

[`compile`](@ref) (`src/runtime.jl`) writes the MLIR to a file and runs
`aiecc` on it ([`aiecc_compile`](@ref), `src/compiler/aiecc.jl`), which places
and routes the design, compiles every core with the AIE fork of LLVM and
packages an xclbin and the NPU instructions of the runtime sequence. The
result is a [`CompiledProgram`](@ref). It is kept in the on-disk object cache
under a key made of the MLIR text, the flags and the content hashes of the
toolchain artifacts, so the same design is never built twice on a machine.

A shape-generic design is compiled with `checkpoint = true`. `aiecc` then also
saves the build as it stands at the placed and routed design
([`Checkpoint`](@ref)). For the sizes of a launch, [`instructions`](@ref)
generates only the runtime sequence ([`generate_sequence`](@ref)), puts it in
place of the one in the placed design ([`splice_sequence`](@ref)) and resumes
`aiecc` from the checkpoint ([`aiecc_instructions`](@ref)). No core is
compiled and nothing is placed again. The instructions are cached on disk too,
and a [`Sequence`](@ref) pairs them with the design they run on.

These two steps need the toolchain and no NPU. The first builds the design if
the on-disk cache does not have it, which takes `aiecc` about 15 seconds here:

```julia-repl
julia> shared = IRON.generic_design(layout; cols, header);

julia> length(shared.compiled.xclbin), length(shared.compiled.insts)
(351672, 824)

julia> sequence = IRON.instructions(shared.compiled, IRON.generic_program(layout; cols, header, shared.shims));

julia> length(sequence.insts)
4265
```

The same network at a batch of 1000 has the same kind, so it finds the design
in `GENERIC_DESIGNS` and needs only new instructions, which take about half a
second the first time and come from the cache after that.

## The launch

`make_plan` puts the pieces into a [`MatMulPlan`](@ref): the layout, the
`Sequence` (or the `CompiledProgram` of a design for the sizes), the padded
stand-ins, a buffer for the arguments of each function that has any, and for a
shape-generic design the buffer of headers. It needs a device, because these
buffers are `NPUArray`s.

`run_launch!` takes the lock of the plan, checks that every array the launch
reads has defined contents (`define_results!`), and calls `launch!` with the
arrays and numbers of the launch:

1. `stage_in!` copies every operand that has a stand-in into it.
2. `gather_arguments!` writes the arguments of each function into its buffer,
   laid out like the rows of A, because they reach the cores on A's FIFO ahead
   of each tile: a vector as a column, a number in every row, a `Float32` as
   its bits in two `BFloat16` elements.
3. The buffers are put in the order the design expects: the arrays or their
   stand-ins, then the buffers of arguments, then the products kept for a pass
   over their columns, then the headers.
4. `submit!` hands the buffers and the instructions to XRT and returns without
   waiting for the run (see below).
5. `stage_out!` leaves the copy of each result that has a stand-in as work for
   the host, which is done when the result is next used.

If a launch cannot be submitted, `run_statements!` marks the destinations of its
statements and of all later ones as having no defined contents and rethrows.

## Streams

Every task has a stream of its own (`IRON.stream`), as in CUDA.jl: its launches
behave as if they ran in the order it submitted them, and none waits for the one
before it to end before it is submitted. `src/stream.jl` has the unit of this, a
`Work`: a run, or work left for the host. The arrays of one buffer share a
`BufferState`, which says which unfinished work writes the buffer and which reads
it, and which side, host or NPU, wrote it last.

`submit_run!` looks up what the new run depends on: the unfinished work that
writes a buffer it uses, and that reads a buffer it writes. The NPU runs what is
on one hardware context in the order it was started, so for a run of the same
design nothing is waited for. Across designs it keeps no order, and runs them side
by side, so work on another design, and work for the host, is waited for before
the run starts; without a buffer in common it starts at once. `DEVICE_LOCK` is held
to submit a run and to open or close a design, not to wait.

`finish!` waits for work and takes it out of the states. Unfinished work is in the
list `UNFINISHED`, which keeps its buffers alive. A host access waits for the
writer of the buffer, and to write it for its readers as well, and syncs the
caches if the NPU wrote the buffer last. Work that failed leaves the buffers it was
the last to write without defined contents, and work that read what it was to store
fails with it. The error is thrown once: by a use of such a buffer, or else by
`synchronize`. A wait that is cut short, as by Ctrl-C, changes nothing: the run
stays in `UNFINISHED`, as the NPU may still write its buffers. If the wait fails
with an error though the run has not ended, the run is `LOST`: it is kept with its
buffers for good, and using its results or its design is an error. When the process
ends, `finish_at_exit` waits for the runs that are left, as XRT aborts the process
if one is released before it has ended.

A plan writes its stand-ins, gathered arguments and packed weights on every launch.
`rotate!` gives it the second of two buffers for one that a run still uses, so that
launches of one plan overlap.

## A convolution

A convolution takes the same path, with its own layout, design and plan
(`src/nn`). One convolution with a bias, a ReLU and a pooling, stored as
`BFloat16`:

```julia-repl
julia> images, w, c = host(BFloat16, 28, 28, 1, N), host(BFloat16, 5, 5, 1, 6), host(BFloat16, 1, 1, 6);

julia> y = host(BFloat16, 12, 12, 6, N);

julia> convolve!(y, images, w, c) = @fuse y .= BFloat16.(maxpool(relu.(conv(images, w) .+ c), (2, 2)));

julia> statement = only(queued(convolve!, y, images, w, c));

julia> statement.fused
Epilogue(BFloat16(maxpool(relu(+(x, a1)), 2)))

julia> outline(first(IRON.run_ir([statement])))
  #15: npu.launch {
      #13: %18 = npu.stage %2, %3, %4, %5 {producer = :conv, fused = 0xfc552c32923c24c0} :: Arr{BFloat16, 4} {
          %6 = npu.conv %19, %20 {size = ((28, 28, 1, 1024), (5, 5, 1, 6), false)} :: Arr{Float32, 4}
          %7 = npu.argument %21 {index = 2} :: Arr{BFloat16, 3}
          #3: %8 = npu.map %6, %7 {bcast = (:elem, :channel)} :: Arr{Float32, 4} {
          %13 = npu.pool %8 {window = 2} :: Arr{Float32, 4}
          #8: %14 = npu.map %13 {bcast = (:elem,)} :: Arr{BFloat16, 4} {
          %17 = npu.store %14, %22 :: Arr{BFloat16, 4}
```

What differs from a product:

- The lazy leaf is a [`Conv`](@ref) with the style [`ConvStyle`](@ref).
  `maxpool` returns a [`Pooled`](@ref), which is recorded as `npu.pool`. An
  argument has an element per output channel and is broadcast as `:channel`.
- `fits_launch` is [`conv_layout`](@ref): consecutive convolutions share a
  launch if their batches have one size and their results one element type.
  The layout is the number of images a core takes at a time and the lengths of
  the objects on the FIFOs.
- Every convolution design serves batches of any size. A core reads its number
  of rounds from a header (`ConvCoreStage`), [`conv_shares`](@ref) deals the
  batch out to the columns of the array, and [`conv_design`](@ref) compiles
  the canonical program once for a kind: the sizes of an image and of the
  kernels, the functions, the element type of the results and the images per
  core. Each batch size has its own instructions.
- The function is applied in `conv_channels!` through [`fused_value`](@ref):
  the lanes of a vector are 16 output channels, the function of each position
  of the pooling window is computed, then the largest, then the rest of the
  function.
- `launch!` packs the kernels and the arguments into one buffer of weights
  ([`pack_conv_weights!`](@ref)) on every call. Images and results are used
  where they are, except for a batch of fewer images than a column's four cores
  take whose images are many objects: [`conv_batch`](@ref) has it run as a
  batch of four times what a core takes, on stand-ins that `launch!` copies
  the images to and the results from.

```julia-repl
julia> found = IRON.conv_layout(IRON.launch_stages([statement]));

julia> (; found.G, found.X, found.Y, found.columns)
(G = 2, X = 224, Y = 864, columns = 26)

julia> only(found.kernels)
IRON.ConvKernel{2, (28, 28, 1), (5, 5), 6, IRON.Hole{0xfc552c32923c24c0}, BFloat16}()
```
