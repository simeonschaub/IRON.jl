```@meta
CurrentModule = IRON
```

# Extending and debugging

How to change the steps that [From `@fuse` to a launch](@ref) describes, what
the caches are keyed by, and how to look at each step when something goes
wrong. The examples use the setup of that page:

```julia
using IRON, NNlib
using IRON: RegionIR, Arr
using BFloat16s: BFloat16
using NNlib: relu

host(T, dims...) = NPUArray{T, length(dims)}(nothing, zeros(T, dims...))
lazy(f, args...) = Broadcast.broadcasted(f, args...)

W, x, h = host(BFloat16, 64, 128), host(BFloat16, 128, 256), host(BFloat16, 64, 256)
```

## Functions that can be fused

### Elementwise functions

A function needs no registration to be broadcast in a fused expression. It is
called with [`Vec`](@ref)s of 16 lanes, so it has to have a method for them
and be made of what a `Vec` supports. Recording asks Julia's inference what
the call returns (`typed_body` in `src/fuse/record.jl`) and accepts a concrete
`Vec` or number:

```julia-repl
julia> leaky(v) = max(v, v * 0.125f0);

julia> IRON.fuse(lazy(leaky, IRON.MatMul(W, x)))[1]
Epilogue(leaky(x))

julia> clamped(v::Real) = clamp(v, 0, 1);

julia> IRON.fuse(lazy(clamped, IRON.MatMul(W, x)))
ERROR: IRON: `clamped` cannot be fused into a matrix product: a core calls it with vectors, here (Vec{16, Float32}), for which it has no method or always throws. Fused functions are generic Julia functions made of what a `Vec` supports: `+`, `-`, `*`, powers, `abs`, `max`, `min`, `clamp`, comparisons with `ifelse`, conversions, and of Float32 also `/`, `inv`, `sqrt`, `exp`, `tanh` and rounding
```

`clamped` fails only because its method is for a `Real`, which a `Vec` is
not. To make a function of another package fusable, give it a method for `Vec`, as
IRON's extension for NNlib does for `relu`:

```julia
NNlib.relu(x::Vec) = max(x, zero(x))
```

A method that only the cores should see goes into [`IRONMethodTable`](@ref)
with `Base.Experimental.@overlay`. A new operation of the vector unit is a new
intrinsic with a lowering (`src/device/vec.jl`, `src/compiler/intrinsics.jl`).

The restrictions on an elementwise function are checked in three places.
Add a new one where it can be decided earliest, so that the error names the
user's expression:

| Where | Decides | Examples |
|---|---|---|
| `body_leaf!` (`src/fuse/record.jl`) | what may be an operand | no closures that capture values; an array is a vector along the rows; numbers are `isbits` |
| `typed_body` (`src/fuse/record.jl`) | what a call may return | a concrete `Vec{16}` or number; a conversion takes one value |
| [`apply!`](@ref) and the kernel compiler (`src/fuse/lower.jl`, `src/compiler`) | what a core can run | at most 12 arguments; no allocation or dynamic dispatch; a [`KernelError`](@ref) with the source line |

Two functions decide how a number is passed: [`runtime_arguments`](@ref)`(T, x)`
returns the arguments that carry `x` to the cores of a product of `T` at run
time, or `nothing` to compile it in, and `is_compiled(f, i)` says that argument
`i` of `f` is always compiled in (the shift of `shift_round_saturate`).

### Functions of a whole expression

A function such as `softmax` is not broadcast: it takes the expression. For
`@fuse` to pass it the expression before it is computed, declare that with
[`fuses`](@ref) and give it a method for [`MatMul`](@ref) and
[`Unevaluated`](@ref) (or [`Conv`](@ref) and `Unevaluated{<:Any,4}`) that
returns an `Unevaluated`. The method builds its result from broadcasts and
from what the dialect has for whole arrays: `sum` and `maximum` with
`dims = 1`, and `maxpool`.

```julia
normalized(x::Union{IRON.MatMul, IRON.Unevaluated{<:Any, 2}}) =
    IRON.Unevaluated(lazy(/, x, sum(x; dims = 1)))
IRON.fuses(::typeof(normalized)) = true
```

```julia-repl
julia> q = host(Float32, 64, 256);

julia> normalize!(q, W, x) = @fuse q .= normalized(relu.(W * x));

julia> only(IRON.statements_of(normalize!, q, W, x)).fused
Epilogue(/(relu(x), sum(relu(x))))
```

## An operation with a tile kernel

A package
adds an operation without touching IRON: an
[`IRON.Operation`](@ref) and a tile kernel. A kernel, its tiles and its grid
are all that is needed.

```julia
using IRON, BFloat16s
using NNlib: relu
import IRON.NPUTile as nt

struct Added{A <: NPUArray, B <: NPUArray} <: IRON.Operation{Float32, 2}
    a::A
    b::B
end
Base.size(op::Added) = size(op.a)

# kernel!(dest, arrays..., f, tiles): `f` is the function of the expression
# around the operation, called with a tile of the result and its index.
function added!(y, a, b, f::F, tiles) where {F}
    j = nt.bid(1)
    for i in 1:nt.num_tiles(a, 1, tiles)
        sums = Float32.(nt.load(a, (i, j), tiles)) .+ Float32.(nt.load(b, (i, j), tiles))
        nt.store(y, (i, j), f(sums, (i, j)))
    end
    return nothing
end
IRON.kernel(::Added) = added!
nt.default_tiles(::typeof(added!), y, a, b, f) = (16, 16)
nt.default_grid(::typeof(added!), y, a, b, f, tiles) = (cld(size(a, 2), 16),)

@fuse scaled(a, b, bias, s) = BFloat16.(relu.(Added(a, b) .+ bias) .* s)
```

The fields of the struct are the arrays of the operation in the order the
kernel takes them. A field may be an integer, which is part of the kernel, or
a vector of arrays; a `Float32` field is not passed to a kernel yet. The
expression around the operation is the function `f` of its stage
([`IRON.StageFunction`](@ref)): it holds the arrays of the size of the result,
the vectors along its rows, and the numbers, of which those of the types of
[`IRON.runtime_numbers`](@ref) are passed when the launch runs.

What a stage is made of, and what an operation may say about it:

| Method | Says | Default |
|---|---|---|
| [`IRON.operands`](@ref)`(op)` | the arguments of the kernel between the destination and `f` | the fields |
| [`IRON.applies_function`](@ref)`(op)` | whether the kernel takes `f`; if not, the kernel is `kernel!(dest, arrays..., tiles)` and the expression is a stage over the elements after it, in the same launch | `true` |
| [`IRON.takes_inner`](@ref)`(O)` | whether the kernel computes an expression that is written in place of the first array of an operation of the type `O`; it then is `kernel!(dest, arrays..., inner, f, tiles)` | `false`: the expression is a stage of its own before |
| [`IRON.runtime_numbers`](@ref)`(op)` | the types of the numbers that a launch passes | `Union{BFloat16, Float32}` |
| [`IRON.takes_expression`](@ref)`(op, x)` | whether the stage computes all of the expression `x`, asked with the sizes of a call | `true` |
| [`IRON.adds`](@ref)`(A, B)` | whether `a + b` of two operations is one operation | `false`: the second is a stage of its own before, and the expression takes its array |
| [`IRON.computes`](@ref)`(O, f)` | whether the cores compute a function of whole columns with the operation | `false`: such a function is an error |
| [`IRON.choices`](@ref)`(op, dest, f, asked)` | the ways to run the stage | one: the kernel with its default tiles and grid |

**A function inside.** `Means(relu.(a .+ b))` is two stages, and the result of the first
goes to the memory of the host and back. With `IRON.takes_inner(::Type{<:Means}) = true` it
is one, whose kernel gets the expression as a function of the tiles that it loads:

```julia
using IRON, BFloat16s
using NNlib: relu
import IRON.NPUTile as nt

struct Means{X} <: IRON.Operation{Float32, 2}
    x::X
end
Base.size(op::Means) = (size(op.x, 1) ÷ 2, size(op.x, 2))
IRON.takes_inner(::Type{<:Means}) = true

function means!(y, x, inner::G, f::F, tiles) where {G, F}
    (rows, columns), j = tiles, nt.bid(1)
    for i in 1:nt.num_tiles(y, 1, tiles)
        loaded = inner(nt.load(x, (i, j), (2rows, columns)), (i, j))
        pairs = reshape(Float32.(loaded), (2, rows, columns))
        nt.store(y, (i, j), f(reshape(sum(pairs; dims = 1), (rows, columns)) .* 0.5f0, (i, j)))
    end
    return nothing
end
IRON.kernel(::Means) = means!
nt.default_tiles(::typeof(means!), y, x, inner, f) = (16, 16)
nt.default_grid(::typeof(means!), y, x, inner, f, tiles) = (cld(size(y, 2), 16),)

@fuse means_of_sums(a, b) = BFloat16.(Means(BFloat16.(relu.(a .+ b))))
```

Here `x` is the first array of the expression that has its size, and `inner` loads the
others at the index it is given, which is therefore the one of `nt.load`. For `Means(x)`
it returns the tile as it is, so one kernel does for both.

Only an expression in place of the first array of an operation goes inside. It stays a
stage before the operation if it has an operation of its own, or if anything else reads its
array, a constructor that asks for its size included.

`inner` also computes the padding of a tile that reaches past the array, so the kernel sees
`inner` of the padding there. An operation whose result takes in padding, such as a sum over
a window that crosses the edge, must not say `takes_inner`.

**Choices.** An operation that can run with other tiles or another kernel
gives a [`IRON.StageChoice`](@ref) for each, in the order it prefers them: the
planner takes the first that compiles and fits a core. A choice is the calls of tile kernels of the
stage. A call says its tiles as the last argument, an `nt.Constant`, and its
grid by keyword; without them `IRON.tile_call` takes those of
`nt.default_tiles` and `nt.default_grid`:

```julia
function IRON.choices(op::Added, dest::NPUArray, f::IRON.StageFunction, asked::IRON.Asked)
    found = IRON.StageChoice[]
    for rows in (32, 16)
        size(op, 1) % rows == 0 || continue
        columns = cld(size(op, 2), 16)
        call = IRON.tile_call(added!, (IRON.kernel_arguments(op, dest, f)..., nt.Constant((rows, 16))); grid = (columns,))
        push!(found, IRON.StageChoice(IRON.TileCall[call]))
    end
    return found
end
```

An operation that can estimate what its choices take gives their `seconds`, as matrix
products do. The planner then tries the one with the least first, whatever their order:

```julia
IRON.StageChoice(IRON.TileCall[call]; seconds = columns * (2.0e-7 + 1.5e-9 * rows))
```

Only a comparison is made of the estimates of one stage, so they need not be exact, but
all of its choices have one or none has: some with and some without are an error.
If no choice can run, the error says what is wrong with the one that was tried first.

[`IRON.Asked`](@ref) is what the planner asks of every stage of the launch it
tries (whether the stage is `alone`); an empty vector says that there is no
kernel for it, which is an error that names what was asked. A choice may also
give arrays `between` its calls, which every run makes anew.

**Arrays of one buffer.** A stage may store into an array that it reads. A
broadcast without an operation does so in place; for an operation the planner
gives the kernel another array to store into and adds a stage that copies it,
since a kernel may read an element after its place was stored. Two arrays of
one buffer with the same size and element type are one array of a launch
([`IRON.same_place`](@ref)); with different sizes they are not in one launch
([`IRON.may_overlap`](@ref)).

A fused function that is called by another one with arguments whose types the
caller's code gives is part of the caller. For this, `fused` has a method in
the method table of the pass (`FusedMethodTable`) that calls the body in
place of compiling it again; with other arguments the call is an error that
names its line.

The sections below describe products and convolutions, which are part of
IRON, and the statements that their planner makes of them.

## A new kind of operation

A new kind is needed when a function has a part that is not elementwise and
that the cores compute differently, as `npu.pool` and `npu.narrow` are. The
places to touch, with `npu.pool` as the model:

1. **The lazy object** that stands for it in a broadcast tree ([`Pooled`](@ref)
   in `src/fuse/operations/conv.jl`), and the method that makes it (`NNlib.maxpool` in the
   extension, with `fuses`).
2. **The kind** in [`register_npu_dialect!`](@ref): operands, attributes,
   `summary = PURE` if it has no effects, and a `check` function for what the
   schema cannot say. Add it to the table in that docstring and to
   [The `npu` dialect](@ref).
3. **The type rule** in `type_problem` (`src/fuse/dialect.jl`).
4. **Recording** (`src/fuse/record.jl`): a method of `record_value!` that
   makes the operation and sets the size of its result; a method of `trace!`
   that adds what tells two such expressions apart to the key of
   [`recorded`](@ref); and a method of `find_producer`.
5. **The `Epilogue`** (`src/fuse/epilogue.jl`): a branch in `show_value`, and
   accessors for what the layout and the cores ask (`poolings`,
   `pool_window`).
6. **The run IR**: add the kind to the list in `stage_ops`
   (`src/fuse/launch.jl`).
7. **Core code**: [`value!`](@ref) computes maps and inputs and raises an error
   for anything else, so the new kind is computed by the template
   that knows where its operand comes from ([`fused_conv_tiles!`](@ref)
   for `npu.pool`).
8. **Tests**: the rules in "the npu dialect" of `test/fuse.jl`, recording in
   `test/conv.jl` or `test/linalg.jl`, and a run on the NPU in `test/npu.jl`.

## A new kind of producer

Products and convolutions share the statements, the launches of a run and
the plan cache. A kind of producer supplies the rest through these functions
(see [`Statement`](@ref)); `src/fuse/operations/matmul.jl` and `src/fuse/operations/conv.jl` are the
two sets of them, and `fused_stages` (`src/fuse/choice.jl`) has a branch for
each kind, which gives the calls of its tile kernels:

| Function | Gives |
|---|---|
| `producer_kind(lazy)` | a `Symbol`, the `producer` of its stages |
| `producer_operands(lazy)` | its two arrays |
| `producer_shape(lazy)` | the sizes of its stage (`StageInfo.size`) |

The shared code also names the two kinds in `src/fuse/launch.jl`
(`stage_reads`) and `src/fuse/record.jl` (`Expression`, `find_producer`,
`record_value!`, `trace!`, `body_leaf!`).

## A new verifier rule

Choose the place by what the rule reads:

- One operation, its attributes and the shape of its regions: the `check`
  function of its kind (`check_map`, `check_narrow` in
  `src/fuse/dialect.jl`). It returns a vector of messages, empty if the
  operation is in order. Nested regions may not be verified yet when it runs.
- The types of operands and results: a branch of `type_problem`, which returns
  one message or `nothing`. It runs only on IR that is otherwise well formed.
- Sizes, memory of a core, anything that needs a layout: not the verifier.
  These are answers of `fits_launch`.

A rule that the user can break needs an earlier check with a message about the
user's expression, because a `VerifierError` names operations of the IR. Test
a rule on IR built by hand and verified with `throw = false`, as "the npu
dialect" in `test/fuse.jl` does.

## Caches and what invalidates them

| Cache | Key | Holds | Emptied by |
|---|---|---|---|
| `RECORDED` (`src/fuse/record.jl`) | the type of the lazy expression and its trace: sizes, which arrays are the same, compiled-in numbers | the `Epilogue` of the expression | any new method definition; [`empty_plans!`](@ref) |
| `EPILOGUES` (`src/fuse/epilogue.jl`) | `Epilogue.key`: the structural hash of the IR with the positions of product and result, the number of arguments and the rows of reduced columns | one `Epilogue` per structure, so as many as the program has distinct fused expressions, whatever the sizes | never in a session: queued statements and the kernels of designs refer to them by key (only the workload that precompiles the package empties it) |
| `STRUCTURED` (`src/compiler/builder.jl`) | the signature of a call in a map body | its structured code | any new method definition; `empty_plans!` |
| `DesignContext.structured` (`src/compiler/mlir/dataflow.jl`) | a worker's function and its argument types | its structured code | kept only while `generate_mlir` compiles one design |
| `FUSED_WORLDS` (`src/fuse/epilogue.jl`) | `Epilogue.key` | the world age of the code it calls | any new method definition; [`empty_plans!`](@ref) |
| `PLANS` (`src/fuse/launch.jl`) | `plan_key`: the kernels of the launch's stages, what tells two launches of their design apart (`stages_key`), the arrays it has no use for, the columns of cores, and on a shared design its kernels | a [`TilePlan`](@ref) | `empty_plans!` |
| on disk, `IRON/design` and `IRON/checkpointed-design` | content hashes of the three toolchain artifacts, the `aiecc` flags, the MLIR text | xclbin and instructions, with the checkpoint for the second | never; a changed design is a new entry |
| on disk, `IRON/program-overflow` | as `IRON/design` | the core whose code does not fit its program memory, and by how many bytes | never |
| on disk, `IRON/instructions` | content hash of `mlir_aie_jll`, the checkpoint, the text of the runtime sequence | instructions | never |

All but the last three live for the session. The launches of tile kernels have
caches of their own (see [The `nputile` dialect and its lowering](@ref)).

A table of a session is a [`SessionCache`](@ref) that `session_cache` makes: a
`Dict` with its lock, which is emptied when a method is defined if its entries
hold for one world age. [`empty_session!`](@ref) empties all of them but those
that others are told apart by. A test in `test/latency.jl` fails for a table
that is not one of them and keeps what the precompile workload put into it.

Locks: every use of a table takes its lock. `PLANS_LOCK`, that of `PLANS`, is
also held while the launches of statements are worked out, but not while a plan
or a design is made, which can take `aiecc` a whole build.
[`once!`](@ref) gives every key that is being made a lock of its own, so tasks
that ask for the same plan or design wait for the one that makes it, while
other launches and builds go on. A call whose list is that of the call before
finds its launches without a lock. Of a build, only the kernel compiler runs for one task at a time
(`GENERATE_LOCK`); `aiecc` runs for each task at the same time.

Three points follow from the keys.

**Arrays are not part of any key.** The same code on other arrays of the same
sizes and element types finds everything. A different size is a different
statement `kind`, so a new launch and plan, but the same `Epilogue` and,
where the sizes take the same tile kernels, the same design.

**Redefining a method.** The functions of an `Epilogue` are literals of its
IR, so redefining one does not change the IR or the key. What changes is the
world age since which the code is what it is now: `fused_world` takes, over
the calls in the map bodies, the first world age of the code that inference
with [`IRONInterpreter`](@ref) holds for the call (`code_world`), which Julia
replaces when a method the call reaches is redefined, overlays in
`IRONMethodTable` included. That world age is in the `kind` of a statement and
in the keys of plans and designs, so the next call makes a new plan from the
new code, and a definition that the function does not reach changes nothing
(tested in "plans, tasks and redefinitions" of `test/linalg.jl`).

`RECORDED` and `STRUCTURED` are simply emptied when the world age moves, since
a new method anywhere may change what a call returns, and filling them again
is cheap.

**The on-disk cache is keyed by content.** If the new code compiles to the
same MLIR, the design comes from disk. A toolchain that is not a
package-manager artifact (a development override) has no content hash, and
designs built with it are not stored. `IRON.empty_plans!()` does not touch the
disk: it closes the designs on the device and drops the session's plans.

## Debugging

Each step can be run by hand on arrays without device buffers, as the
overview does. For tile kernels, use the `@device_code_*` macros that
[From Julia to the NPU](@ref) shows. For `@fuse`, in order:

| To see | Call |
|---|---|
| the statements of a function, without launching | [`IRON.statements_of(f, args...)`](@ref IRON.statements_of) |
| the function of a statement | `statement.fused`, and its IR `statement.fused.ir` |
| the recording of one expression | `IRON.record_expression(Broadcast.instantiate(bc))` |
| the launches and their stages | `IRON.launches_of(statements)`; as text, `IRON.@device_code_npu f(args...)` |
| the structured code of one Julia function | `IRON.structured_call(Tuple{typeof(f), Vec{16, Float32}})[1]` |
| the MLIR | `IRON.generate_mlir(program)`; with `canonicalize = false`, as the kernel compiler emitted it |
| the host's transfers | `IRON.generate_sequence(program)` |
| the build | `IRON.compile(program; workdir, verbose = true, cache = false)` leaves `aie.mlir` and `aiecc.log` in `workdir` |

Do not `show` a `Statement` or a `Launch`'s arrays at the REPL: they hold
`NPUArray`s, which print their contents.

Switches: `IRON.empty_plans!()` drops the plans and designs of the session;
`JULIA_OBJCACHE=0` turns the on-disk cache off and `JULIA_OBJCACHE_PATH` moves
it (both are read by CompilerCaching); `IRON_TEST_NPU=0` makes the test suite
skip the tests that run on an NPU.

Where an error comes from tells which step failed:

| Error | Raised by | Means |
|---|---|---|
| `@fuse: ...`, when the macro is expanded | `check_expression` (`src/fuse/macro.jl`) | a `return` or a nested assignment that the rewritten expression cannot keep |
| `IRON: ... cannot be fused ...`, `IRON: cannot fuse ...` and messages about vectors, sizes and element types, at the statement | recording (`src/fuse/record.jl`, `fuse`, `fuse_conv`, `matmul_statement`, `conv_statement`) | the expression is not something the cores compute |
| `IRON: the NPU does not compute ...`, at the flush | `planned_run` (`src/fuse/launch.jl`), with the reason from `launch_refusal` | tile kernels have no kernel for a stage, or none that fits a core; the message says which |
| [`KernelError`](@ref), at the flush | the kernel compiler in `generate_mlir` | a fused function, or a template, is not code a core can run; the message has the source line |
| ```IRON: `aiecc ...` failed```, with the end of its output and the path of the log | `run_tool` (`src/compiler/aiecc.jl`) | placement, routing or the compilation of a core failed |
| `IRON: ... do not fit a core ...` | `unfit_error` (`src/tile/launch.jl`) | `aiecc` found the code of a shared design's kernels too much for a core, or measured a stack larger than the tiles leave |
| an XRT error, at the flush | `run!` (`src/runtime.jl`) | the device rejected or timed out on the launch; with a design that built, look at the runtime sequence first |
| `IRON: this ... has no defined contents` | `check_defined` (`src/array.jl`) | an earlier launch that was to store into the array failed |

A core whose code does not fit its program memory is a
[`ProgramOverflow`](@ref) from [`compile`](@ref), and one that needs more stack than
it has a [`StackShortfall`](@ref). Where a launch can be
split, or its stages can have other tiles, it is not an error:
`ENV["JULIA_DEBUG"] = "IRON"` shows the message that says so, and what `aiecc`
printed in builds that succeeded.

Errors raised while the launches of a list are made or run appear where the
list is launched: at the end of the `@fuse` expression or function.

## Tests

The suite runs with the package manager, from the root of the repository:

```text
julia --project -t4 -e 'using Pkg; Pkg.test()'
```

`test/runtests.jl` includes the files below. Each of them also runs alone, in the environment of `test`, which
is a project of the repository's workspace:

```text
julia --project=test test/linalg.jl
```

`test/setup.jl` has what the files share: the packages, `npu_present`, and the
kernels and helpers that more than one file uses. Those of `test/npu.jl` and the last part of `test/tile.jl` ("tile kernels on
the NPU") run on an NPU and are left out on a machine without one. The others need no NPU, and
most of them no toolchain.

| File | Covers |
|---|---|
| `test/design.jl` | designs as they are written and compiled: the types of tiles, the declarations of intrinsics, the generated module, the designs that are rejected and those that stay open |
| `test/tools.jl` | the tools that build a design and what a build leaves on disk |
| `test/array.jl` | an `NPUArray` as an array of the host |
| `test/kernels.jl` | kernels of scalar code: what they lower to, what is rejected and where, what they compute on the host |
| `test/microfloats.jl` | floats of 8 bits and fewer: their formats, packed storage and MX blocks |
| `test/vectors.jl` | kernels that compute with vectors: integer and unsigned lanes, windows, accesses that stay in the tile, products |
| `test/jit.jl` | `run_kernel`: a kernel run on the host, compiled by MLIR's execution engine |
| `test/elementwise.jl` | the functions of numbers on the lanes of a `Vec`: what they lower to and what is rejected |
| `test/loops.jl` | the loops and branches of a kernel |
| `test/dataflow.jl` | programs of several workers, links, access patterns of DMAs, the runtime sequence |
| `test/fuse.jl` | the kinds and type rules of the dialect, structural hashing and `RegionIR.inline!`, the launches of a run |
| `test/linalg.jl` | the macro, recording and its errors, the core code of products, softmax, `Int8` and low-precision operands, plans and redefinitions |
| `test/conv.jl` | convolutions: `conv` and `maxpool`, recording, weights, their launches on tile kernels |
| `test/shapes.jl` | runtime sequences on another program's design, checkpoints |
| `test/examples.jl` | the examples that have a mode without an NPU, run in that mode |
| `test/tile.jl` | tile kernels: what the analysis derives and rejects, the code of a core, the transfers of a launch; on an NPU, kernels against the host |
| `test/tile_examples.jl` | the tile kernels of `examples/tile_dense.jl` and `examples/tile_attention.jl`: what they pack and plan; on an NPU, their results against the host |
| `test/npu.jl` | results on an NPU against the host; its tests run only if the machine has an NPU |

After a change to recording or to the IR, look at `test/fuse.jl` and the
"fused functions" and "plans, tasks and redefinitions" sets of
`test/linalg.jl` first. `test/npu.jl` and the NPU part of `test/tile.jl` are
the only checks that the cores compute the right numbers.
