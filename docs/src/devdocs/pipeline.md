```@meta
CurrentModule = IRON
```

# From `@fuse` to a launch

This page follows one program from the source that a user writes to the launch
on the NPU, and names the code that does each step. The program is a layer of a
network and a softmax head on `BFloat16` matrices.
[The `npu` dialect](@ref) is the reference for the IR that the steps pass
along, and [Extending and debugging](@ref) says how to change them.
[From Julia to the NPU](@ref) follows a tile kernel through the levels below
this page: structured IR, MLIR, LLVM IR and assembly.

```julia
using IRON, NNlib
using IRON: RegionIR, Arr
using BFloat16s: BFloat16
using NNlib: relu, softmax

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
[`column_softmax`](@ref). It builds the softmax from broadcasts and two
`ColumnReduction`s and returns an `Unevaluated` again.

Storing such a tree into an `NPUArray` with `.=`, or copying it, calls
`copyto!` for the style. That splits the tree with [`fuse`](@ref) (or
[`fuse_conv`](@ref)) into the function, the product and the arguments of the
function, and queues the result.

## Recording an expression

`fuse` hands the tree to [`recorded`](@ref), which records it the first time it
meets one of its kind. Recording ([`record_expression`](@ref), in
`src/fuse/record.jl`) walks the tree and builds IR of the `npu` dialect:
`npu.input` 1 is the product, every other input is an argument of the function
in the order the tree first uses it, and every broadcast is an `npu.map` whose
body calls the Julia functions on vectors of 16 elements (the lanes of a
[`Vec`](@ref)).

```julia-repl
julia> lazy(f, args...) = Broadcast.broadcasted(f, args...);

julia> layer = Broadcast.instantiate(lazy(BFloat16, lazy(relu, lazy(+, IRON.lazy_product(W1, x), b1))));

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
```

Recording is where a rejected expression gets its error message, so that the
message names the user's expression:

- `body_leaf!` takes the leaves. An `NPUArray` has to be a vector along the
  rows of the product (or `1 x 1 x channels` for a convolution) of the right
  element type. A number is either an argument that the cores take at run time
  or a literal in the body: [`runtime_arguments`](@ref) decides by its type,
  and `is_compiled` by its position in a call. A function has to be a named
  function or a type, not a closure that captures values.
- `typed_body` infers what every call returns for the vectors a core calls it
  with. A function without a method for a `Vec`, or without a concrete result,
  is rejected here.
- `map_value!` makes the `npu.map`. The same body of the same operands is one
  map. A map that mixes single elements with values that a column shares is
  split, so that the part of a column is computed once for it.

### What an `Epilogue` is

An [`Epilogue`](@ref) is the function that the cores apply to a product or a
convolution before the result leaves the core: for the layer above, "add input
2 along the rows, apply `relu`, convert to `BFloat16`". It is the recorded IR,
with the values of the product and of the result named. It is code held as
data, like an `Expr`, with three differences:

- It is typed IR, recorded after Julia has decided which functions are called.
  A subexpression that is used twice is one value.
- It holds no arrays and no sizes. The same function of other arrays, or of
  arrays of other sizes, is the same `Epilogue`.
- There is one object per structure. [`intern`](@ref) keeps a table for the
  session, and the `key` of an `Epilogue`, a hash of the structure, identifies
  the function.

The `key` is part of the keys of schedules, plans and compiled designs (see
[Caches and what invalidates them](@ref)). The layout asks the `Epilogue` what
the function needs (how many arguments, whether it reduces whole columns, what
element type it stores), and its operations become code of the cores.

`show` prints an `Epilogue` as an expression of `x`, the product, and `a1`,
`a2`, ..., the arguments: `Epilogue(BFloat16(relu(+(x, a1))))` for the layer.

## The queue and the IR of a run

`copyto!` ends in `fused_matmul!` or `fused_conv!`, which check the destination
and queue a [`Statement`](@ref): the destination, the lazy product, the
`Epilogue` (or `nothing`) and its arguments. `enqueue!` appends it to the queue
of the task if `fusing` made one, and runs it at once otherwise. The queue is
run by [`flush!`](@ref) when the expression ends, and before anything on the
host reads or writes an `NPUArray`.

A queue that already exists is only added to. That gives a way to see what a
function queues without running it:

```julia
queued(f, args...) = task_local_storage(IRON.PENDING_KEY, IRON.Statement[]) do
    f(args...)
    copy(IRON.pending())
end

statements = queued(classify!, p, h, x, W1, b1, W2, b2)
```

The `kind` of a statement is what identifies it but for its arrays: the kind of
producer, the key of its function, the world age of the code that the function
calls, the element types and the sizes. The key is a hash that only holds
within a session.

[`schedule`](@ref) turns the statements of a flush, a *run*, into launches. It
looks the run up by the kinds of its statements and by how the arrays connect
them. The first time, it builds the IR of the run and lets three passes work on
it ([`run_ir`](@ref)):

1. [`record_run`](@ref) makes the arrays of the run the arguments of the IR,
   in the order they are first used and each once, followed by the numbers
   that the cores take at run time. Every statement becomes an `npu.matmul` or
   `npu.conv`, a copy of the operations of its function, and an `npu.store`.
   An operation that reads an array after a store into it takes the value of
   the store.
2. [`fuse!`](@ref) wraps every product with the operations of its function and
   its store in an `npu.stage`. What the stage reads from outside becomes its
   operands and the arguments of its body, so a stage is the same IR wherever
   it stands.
3. [`partition!`](@ref) groups consecutive stages into `npu.launch`es. It is
   greedy: a launch grows by the next stage as long as `shares_launch` accepts
   the group. That function refuses a group of both products and convolutions,
   and otherwise asks the kind of producer whether it has a layout for the
   group (`fits_launch`).

`RegionIR.verify` then checks the result against the rules of the dialect. A
problem here is a bug in IRON, not in the user's program. The lines of the
`npu` operations of the finished IR:

```julia
outline(ir) = foreach(println, filter(contains(r"npu\.\w+ "), split(sprint(show, MIME"text/plain"(), ir), '\n')))
```

```julia-repl
julia> outline(first(IRON.run_ir(statements)))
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
second stage reads `%40`, what the first stores, through its host buffer.

**Stale contents.** No kind of producer has a layout for a group in which a
stage would read stale contents ([`reads_stale`](@ref)). The stages of a launch
run one after another on the buffers themselves, so a stage reads what the ones
before it stored. What the host copies or packs before the launch is outside
of that order: the arguments of the functions, a matrix that needs a padded
stand-in, the kernels of a convolution. None of those may be on a buffer that
an earlier stage of the launch stores. The rule is about buffers, not arrays: a
`reshape` is another array of the same buffer. [`StageInfo`](@ref) says which
buffer each array of a stage is on, and that is part of the key of `SCHEDULES`.

**A design that turns out not to fit.** Whether the code of a launch fits its
cores is known only once the design is built, which is after the run is
scheduled. If it does not fit and no other design takes the group, `make_plan`
returns `nothing`: `plan!` then forgets the schedules, and `run_statements!`
schedules the statements from that launch on again. By then the cache of
designs holds `nothing` for the kind, which `fits_launch` reads, so the group
is split into launches that have designs.

The IR is not kept. `schedule` reads each launch into a [`Launch`](@ref): the
statements it covers, a [`StageInfo`](@ref) for each stage (kind of producer,
function, element types, sizes, and which arrays are its operands, destination
and arguments), and which arrays and numbers of the run the launch uses.
`localize` renumbers the arrays within the launch, those that are buffers of
the design first.

## Stages on tile kernels

`src/fuse/tiles.jl` makes the stages of a launch calls of tile kernels (see
[The `nputile` dialect and its lowering](@ref)), which then run as the stages
of an `@npu` program do. It is off by default (`ON_TILES`): the launches of the
next section are those of the designs of `src/linalg` and `src/nn`, which some
sizes are still faster on. This code changes often; the docstrings of the file
are the reference. In outline:

- [`fused_stages`](@ref) gives the calls of a stage, or `nothing` where there
  is no kernel for it. The kernels are templates, Julia functions written in
  the tile language. A product has templates over tiles of columns of `x`, for
  many columns, and over bands of the weights, for few; both load weights that
  are too wide for a core in parts. Operands in low precision and `Int8` use
  the same templates. A convolution is one kernel, whose weights the host
  packs before the launch (`npu.conv_weights`).
- The kernel of a product is its template with the code of the stage's
  function where the template calls [`stage_column!`](@ref)
  ([`fused_kernel`](@ref)). Kernels with the same code are one. The numbers of
  a function are `Float32` arguments of the kernel, so a launch runs with any
  of them.
- [`dense_forms`](@ref) and [`typed_forms`](@ref) list the tile sizes of a
  product. [`fused_launch`](@ref) takes the first that compiles and fits a
  core, and chooses among the launches it can make the one with the shortest
  estimate, which counts the parts of its transfers
  ([`launch_transfers`](@ref)): the streams of a design carry objects of one
  size, and a tile that is smaller than an object is a part of its own, with
  padding.
- `shares_launch` asks `fused_launch` for stages that all have kernels, so
  `partition!` still decides the launches. `lower_launch!` then replaces each
  `npu.stage` by its `nputile.stage`s, and [`read_launch`](@ref) reads those
  back as the [`TileRun`](@ref) that the `Launch` holds.
- A build that finds the code of a launch's kernels too much for a core
  records that (`PROGRAM_OVERFLOWS`), and the whole run is scheduled again.
  The on-disk cache keeps the overflow, so a later session arrives at the same
  launches.
- With `ON_TILES[]` on, a [`SharedDesign`](@ref) is a design of tile kernels
  ([`shared_tile_design`](@ref)): the kernels that the stages of the dry run
  are, in one design. Stages that differ in their functions only are one kernel
  ([`SharedFunctions`](@ref)), whose header says which function a launch wants,
  so that the code of the product is there once
  ([`fused_shared!`](@ref)). Where its tiles are, over bands of rows or over
  groups of columns, is the choice of each launch.

## The designs of products and convolutions

Without tile kernels, `plan!` asks `make_plan` for the plan of a launch the
first time a launch of its kind runs. The code is in `src/linalg` for products
and in `src/nn` for convolutions. Tile kernels are replacing these designs, so
this section only says what exists.

- **Layout** (`launch_layout`, [`generic_layout`](@ref),
  [`conv_layout`](@ref)): how the products of a launch are cut into tiles and
  spread over the 4 rows and 8 columns of cores, and which matrices need a
  zero-padded stand-in. A layout function returns `nothing` for stages that
  cannot share a launch, which is how `partition!` learns to split them.
- **Kinds of designs.** A *shape-generic* design is compiled for a kind of
  launch and runs it for arrays of any size: its cores read the sizes from a
  header that the host sends ahead of each product. A design *for the sizes*
  has the sizes compiled in, and is used where no shape-generic design takes
  the launch or `IRON.SHAPE_GENERIC[]` is `false`. A [`SharedDesign`](@ref) is
  generic in the products as well: the header of a product names which of the
  design's kinds of function it is.
- **The design** ([`matmul_program`](@ref), [`conv_program`](@ref)) is a
  [`Program`](@ref) of FIFOs, workers and a runtime sequence, the same that a
  user of the low-level API writes by hand.
- **Core code.** The program of a core is a Julia function (`staged_core`)
  made of templates in `src/linalg/kernels.jl` and `src/nn/kernels.jl`. Where
  a template applies the function of a stage it calls a function declared with
  [`@intrinsic`](@ref), with a [`Hole`](@ref) that carries the key of the
  `Epilogue`. The method of `emit_intrinsic!` for it (`src/fuse/lower.jl`)
  builds the code from the `Epilogue`: for each call in the body of an
  `npu.map`, [`apply!`](@ref) takes the structured code of the Julia function
  for the vector types at hand and copies it in with `RegionIR.inline!`.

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

A design that serves several sizes is compiled with `checkpoint = true`.
`aiecc` then also saves the build as it stands at the placed and routed design
([`Checkpoint`](@ref)). For the sizes of a launch, [`instructions`](@ref)
generates only the runtime sequence ([`generate_sequence`](@ref)), puts it in
place of the one in the placed design ([`splice_sequence`](@ref)) and resumes
`aiecc` from the checkpoint ([`aiecc_instructions`](@ref)). No core is
compiled and nothing is placed again: this takes about half a second where a
build takes many seconds. The instructions are cached on disk too, and a
[`Sequence`](@ref) pairs them with the design they run on.

Such a design is built from a *canonical* program: one with a fixed runtime
sequence that is never run, so that the MLIR of the design, and with it the
entry of the on-disk cache, is the same for every size.

These steps need the toolchain and no NPU.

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
   waiting for the run (see [Streams](@ref)).
5. `stage_out!` leaves the copy of each result that has a stand-in as work for
   the host, which is done when the result is next used.

If a launch cannot be submitted, `run_statements!` marks the destinations of
its statements and of all later ones as having no defined contents and
rethrows.

## Streams

Every task has a stream of its own (`IRON.stream`), as in CUDA.jl. Its
launches behave as if they ran in the order it submitted them, and none waits
for the one before it. `src/stream.jl` has the unit of this, a `Work`: a run,
or work left for the host. The arrays of one buffer share a `BufferState`. It
says which unfinished work writes the buffer, which reads it, and which side,
host or NPU, wrote it last.

`submit_run!` looks up what the new run depends on: the unfinished work that
writes a buffer it uses, or reads a buffer it writes. The NPU runs what is on
one hardware context in the order it was started, so a run of the same design
waits for nothing. Across designs the NPU keeps no order and runs them side by
side. So work on another design, and work for the host, is waited for before
the run starts. Without a buffer in common the run starts at once.
`DEVICE_LOCK` is held to submit a run and to open or close a design, not to
wait.

`finish!` waits for work and takes it out of the states. Unfinished work is in
the list `UNFINISHED`, which keeps its buffers alive. A host access waits for
the writer of the buffer, and before a write for its readers as well, and
syncs the caches if the NPU wrote the buffer last.

Work that failed leaves the buffers it was the last to write without defined
contents, and work that read what it was to store fails with it. The error is
thrown once: by a use of such a buffer, or else by `synchronize`. A wait that
is cut short, as by Ctrl-C, changes nothing: the run stays in `UNFINISHED`, as
the NPU may still write its buffers. If the wait fails with an error although
the run has not ended, the run is `LOST`: it is kept with its buffers for
good, and using its results or its design is an error. When the process ends,
`finish_at_exit` waits for the runs that are left, because XRT aborts the
process if a run is released before it has ended.

A plan writes its stand-ins, gathered arguments and packed weights on every
launch. `rotate!` gives it the second of two buffers in place of one that a
run still uses, so that launches of one plan overlap.
