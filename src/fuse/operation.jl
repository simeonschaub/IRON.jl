# What a package defines to add an operation to `@fuse`: a type of the result
# that is not computed yet, and methods of a few functions for it. Matrix
# products, convolutions and poolings are such types (see
# `src/fuse/products.jl`), and `src/fuse/stages.jl` makes the launches.

"""
    FusedMethodTable

The methods that the pass over a fused function sees in place of others (see
`src/fuse/overlays.jl`): operations on `NPUArray`s give stages there, and what
reads an array on the host is an error. Add to it with
`Base.Experimental.@overlay IRON.FusedMethodTable ...`. The host code of a
fused function is otherwise Julia's own: the methods that kernels see in
place of Base's (`IRONMethodTable`) are not among them.
"""
Base.Experimental.@MethodTable FusedMethodTable

"""
    IRON.Operation{T, N} <: AbstractArray{T, N}

The result of an operation on `NPUArray`s that tile kernels compute, not yet
computed. A package defines one as an immutable struct whose fields are the
arrays of the operation, in the order its kernel takes them, with

- `Base.size(op)`, and `T`, the element type of what the kernel computes;
- `IRON.kernel(op)`, a tile kernel `kernel!(dest, arrays..., f, tiles)` that
  stores `f(result, index)`: `result` is a tile of `T`, `index` the index it is
  stored at, and `f` the function of the expression around the operation (see
  [`IRON.StageFunction`](@ref));
- for that kernel `nt.default_tiles` and `nt.default_grid`, as for any kernel
  that `@npu` launches without them.

`copy(op)`, `dest .= op` and a broadcast over `op` are then stages of the
launch of the `@fuse` function they are in, and a launch of their own outside
of one.

    struct Added{A <: NPUArray, B <: NPUArray} <: IRON.Operation{Float32, 2}
        a::A
        b::B
    end
    Base.size(op::Added) = size(op.a)
    function added!(y, a, b, f::F, tiles) where {F}
        j = nt.bid(1)
        sums = Float32.(nt.load(a, (1, j), tiles)) .+ Float32.(nt.load(b, (1, j), tiles))
        nt.store(y, (1, j), f(sums, (1, j)))
        return nothing
    end
    IRON.kernel(::Added) = added!
    nt.default_tiles(::typeof(added!), y, a, b, f) = (size(a, 1), 16)
    nt.default_grid(::typeof(added!), y, a, b, f, tiles) = (cld(size(a, 2), 16),)

    @fuse y .= relu.(Added(a, b) .+ bias) .* scale

Further methods are optional: [`IRON.operands`](@ref),
[`IRON.applies_function`](@ref), [`IRON.takes_inner`](@ref),
[`IRON.kernel_arguments`](@ref), [`IRON.runtime_numbers`](@ref),
[`IRON.takes_expression`](@ref), [`IRON.adds`](@ref) and
[`IRON.planner`](@ref). A field may also be an integer, which is part of the
kernel, or a vector of arrays. A `Float32` field is not passed to a kernel
yet, and is an error where the stage is planned: a number that a launch is to
pass belongs in the expression around the operation.
"""
abstract type Operation{T, N} <: AbstractArray{T, N} end

"""
    IRON.kernel(op::Operation)

The tile kernel that computes `op`: see [`IRON.Operation`](@ref). Every type
of operation needs a method; without one a stage of `op` is an error that says
so.
"""
kernel(op::Operation) = error(
    "IRON: the operation `$(nameof(typeof(op)))` has no tile kernel: define \
    `IRON.kernel(::$(nameof(typeof(op)))) = kernel!`, with `kernel!(dest, arrays..., f, tiles)` \
    as the docstring of `IRON.Operation` describes it"
)

"""
    IRON.operands(op::Operation) -> Tuple

The arguments of the kernel of `op` between the destination and the function:
the fields of `op` unless a method says otherwise.
"""
operands(op::Operation) = ntuple(i -> getfield(op, i), Val(fieldcount(typeof(op))))

"""
    IRON.applies_function(op::Operation) -> Bool

Whether the kernel of `op` takes the function of the expression around it and
applies it to its tiles: `true` unless a method says otherwise. A kernel
`kernel!(dest, arrays..., tiles)` of an operation that says `false` stores its
result as it is, and an expression around the operation is a stage of its own
in the same launch, which a core computes of the result an element at a time.
"""
applies_function(::Operation) = true

"""
    IRON.takes_inner(O) -> Bool

Whether the kernel of an operation of the type `O` computes an expression over
arrays that stands in place of its first array, as in `Means(relu.(a .+ b))`:
`false` unless a method says otherwise, and the expression is then a stage of
its own before the operation. With `true` the kernel always takes one more
function, before `f` if it takes that (see [`IRON.applies_function`](@ref)):
`kernel!(dest, arrays..., inner, f, tiles)`, and so do its methods of
`nt.default_tiles` and `nt.default_grid`. A method of [`IRON.choices`](@ref)
passes [`IRON.kernel_arguments`](@ref), not the fields.

In place of the expression the kernel gets an array of the same size, and
`inner(tile, index)` is the expression for the `tile` that it loaded of that with
`nt.load(array, index, size(tile))`: `inner` loads the tiles of the other
arrays in this way, so the load has no other keywords. If the operation is of
an array, `inner` gives the tile as it is.

`inner` also computes the padding of a tile that reaches past the array: the
kernel sees `inner` of the padding there. An operation whose result takes in
padding must not say `takes_inner`.

The expression stays a stage of its own if it has an operation itself, if
anything else reads its array, a constructor that asks for the size included,
or if the type of the field is not a parameter of `O` that can be any type and
that no other field has.
So does an expression in place of a later array.
"""
takes_inner(@nospecialize(O::Type{<:Operation})) = false

"""
    IRON.runtime_numbers(op::Operation) -> Type

The type of the numbers in an expression around `op` that a launch passes when
it runs, so that another value needs no other design: `Union{BFloat16,
Float32}` unless a method says otherwise. A number of any other type is part
of the kernel.
"""
runtime_numbers(::Operation) = Union{BFloat16, Float32}
runtime_numbers(::Nothing) = Union{BFloat16, Float32}

"""
    IRON.takes_expression(op::Operation, x) -> Bool

Whether the stage of `op` computes all of the expression `x` around it:
`true` unless a method says otherwise. The pass over the typed code of a fused
function asks this where it put the expression of an operation into the one
that uses its result, with the sizes of a call; with `false` the two are
stages as they were written.
"""
takes_expression(::Operation, @nospecialize(x)) = true
takes_expression(::Nothing, @nospecialize(x)) = true

"""
    IRON.adds(A, B) -> Bool

Whether an operation of the type `A` takes one of the type `B` as a further
term: `a + b` is then an operation again (define `Base.:+` for them), and a
stage holds both, as `f.(a .+ b .+ rest)`. Products of `BFloat16` matrices do.
The default is `false`: of the operations of one expression the first is the
operation of its stage, and each of the others is a stage of its own before
it, whose result the expression takes as an array.
"""
adds(@nospecialize(A::Type{<:Operation}), @nospecialize(B::Type{<:Operation})) = false

"""
    IRON.computes(O, f) -> Bool

Whether the cores of an operation of the type `O` compute the function `f` of
its whole result with it: one that is no function of single elements, such as
a `softmax` or a sum of columns (see `fuses`). Matrix products, convolutions
and poolings do. For every other operation it is `false`, and such a function
around the operation is an error where the fused function is compiled: the
function that a kernel is given computes with elements, and has no way yet to
say that it needs whole columns.
"""
computes(@nospecialize(O::Type{<:Operation}), @nospecialize(f)) = false

"""
    IRON.StagePlanner

What makes the calls of tile kernels of stages. Stages of a function that
follow each other and have the same planner are planned together, with
[`IRON.plan_stages`](@ref). The planner of an operation is that of
[`IRON.planner`](@ref): [`IRON.KernelPlanner`](@ref) unless a method says
otherwise.
"""
abstract type StagePlanner end

"""
    IRON.KernelPlanner()

The planner of a stage that is one call of the kernel of its operation, with
the tiles and the grid that the kernel has by default.
"""
struct KernelPlanner <: StagePlanner end

"""
    IRON.planner(op) -> StagePlanner

The planner of the stages of the operation `op`, and of a broadcast over
`NPUArray`s without an operation for `nothing`.
"""
planner(::Operation) = KernelPlanner()
planner(::Nothing) = KernelPlanner()

"""
    IRON.plan_stages(planner, planning, stages, before) -> Union{Nothing, Vector{PlannedLaunch}}

The launches of `stages`, each a `(destination, expression)`, as `planner`
makes them: see [`IRON.PlannedLaunch`](@ref). `planning` is what they are planned
with (see [`Planning`](@ref)), and `before` how many numbers of the list precede
those of `stages`. `nothing` if the stages are not launches of the shared design
(see [`IRON.shared`](@ref)).
"""
function plan_stages end

Base.getindex(::Operation, ::Int...) = error(
    "IRON: an operation has no elements until it is computed; `copy` it, or store it with `.=`"
)
Base.show(io::IO, op::Operation) = print(io, nameof(typeof(op)), "{", eltype(op), "} of size ", size(op))
Base.show(io::IO, ::MIME"text/plain", op::Operation) = show(io, op)
