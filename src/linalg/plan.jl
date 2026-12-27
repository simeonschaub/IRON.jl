# Matrix products of `NPUArray`s as statements of a run: what a product is as
# a producer, shared designs and their dry run, the store of a product, and the
# functions of whole columns. The tiles and the launches are chosen in
# `src/fuse/tiles.jl`.

# What a matrix product is as the producer of a `Statement`.
producer_kind(::MatMul) = :matmul
producer_name(::MatMul) = "matrix product"
producer_operands(p::MatMul) = (p.a, p.b)
more_operands(p::MatMul) = p.more
# The sizes of a product, with those along K of the terms added to it after its
# own.
function producer_shape(p::MatMul)
    M, K, N = size(p.a, 1), size(p.a, 2), size(p.b, 2)
    isempty(p.more) && return (M, K, N)
    return (M, K, N, (size(p.more[i], 2) for i in 1:2:length(p.more))...)
end

# The element type the product of `stage` is multiplied in.
operand_type(stage::StageInfo) = operand_family(stage.operands[1])

# The rows of the tallest tile of a product of `BFloat16` matrices, which a
# function of whole columns needs (`layernorm` of 128 rows, a softmax over 128
# keys).
const TALL_ROWS = 128

# The most host buffers a design has: `aiecc` builds no design with more (its
# `kMaxHostBOs`).
const HOST_BUFFERS = 16

# The world age since which the code of `f` for arguments of `types`, with
# everything it calls, is what it is now as a core compiles it: Julia's own record
# of it, in the code instance that inference with `IRONInterpreter` keeps for the
# call, which a redefinition of a method it calls, overlays of
# `IRONMethodTable` included, replaces. Without one, the current world age.
function code_world(@nospecialize(f), @nospecialize(types::Type{<:Tuple}))
    interp = IRONInterpreter()
    Base.return_types(f, types; interp)
    world = Base.get_world_counter()
    instance = Base.method_instance(f, types; world)
    (instance === nothing || !isdefined(instance, :cache)) && return world
    owner = CC.cache_owner(interp)
    code = instance.cache
    while !(code.owner === owner && code.min_world <= world <= code.max_world)
        isdefined(code, :next) || return world
        code = code.next
    end
    return max(code.min_world, instance.def.primary_world)
end

# What `aiecc` wrote to `log` about a core whose stack is too small: the stack it
# was given and the one it needs, or `nothing`.
function stack_shortfall(log::AbstractString)
    isfile(log) || return nothing
    for line in eachline(log)
        found = match(r"stack_size = (\d+) is insufficient: this core needs (\d+) bytes", line)
        found === nothing && continue
        return (given = parse(Int, found.captures[1]), needed = parse(Int, found.captures[2]))
    end
    return nothing
end

# --- shared designs ---------------------------------------------------------------

# The number of shared designs made in this session, which tells them apart.
const SHARED_DESIGNS = Threads.Atomic{Int}(0)

"""
    IRON.SharedDesign(f)
    IRON.SharedDesign(f, design)

A design that the launches of a program share, so that the NPU does not load
another design between them, which takes longer than most launches do (see
[`IRON.run_counts`](@ref)):

    design = IRON.SharedDesign(() -> forward!(y, x, weights))   # nothing is computed
    IRON.shared(design) do
        for batch in batches
            copyto!(x, batch)
            forward!(y, x, weights)       # functions under `@fuse`
            use(Array(y))
        end
    end

`f()` is a dry run of the program: its matrix products and convolutions are
recorded and not computed, and the design has the tile kernels of the launches
that they would run as. The kernel of a stage is made for its function, the
element types and the tiles of the stage, so the design computes the recorded
launches at the recorded sizes, and stages that differ from a recorded one only
in what the kernel takes when the launch runs. With a `design`, the result has
its kernels as well.

In the dry run the arrays keep what they held, and reading one that a recorded
stage would have stored into is an error. Nothing of a fused function is
computed in the dry run, also not its stages without a product, of which the
design has nothing. A program that reads results between its launches asks
[`IRON.dry_run`](@ref) whether to. Everything else that `f` does it does for
real: what the host computes, and a design written by hand that it runs with
[`run!`](@ref). Tasks that `f` starts are part of the dry run, and `f` has to
wait for them.

The design is compiled when it is made, and kept on disk as other designs
are. The code of all kernels has to fit the program memory of a core, 16 KiB,
and their tiles its data memory: the tiles are made smaller until they do,
and if the code does not fit, making the design is an error that names the
kernels. Then record fewer of them: leave the launches with the largest
functions (those of whole columns, such as `softmax` and `layernorm`, or with
`exp`) out of `f`, or make a second design for them.

Every launch in [`IRON.shared`](@ref) that the kernels of the design do not
compute runs as it does outside it. So do a broadcast without a product, and
designs written by hand that are run with [`run!`](@ref).
"""
struct SharedDesign
    # What tells the design from every other of the session.
    id::Int
    # Its tile kernels, a `SharedTiles`.
    tiles::Any
end

Base.show(io::IO, d::SharedDesign) = print(io, "IRON.SharedDesign of ", length(d.tiles.kernels), " tile kernels")

# The shared design that the launches of this scope run on, if any, and whether
# every launch has to.
const SHARED = Base.ScopedValues.ScopedValue{Union{Nothing, SharedDesign}}(nothing)
const SHARED_STRICT = Base.ScopedValues.ScopedValue(false)

"""
    IRON.shared(f, design::SharedDesign; strict = false)

Call `f()` with the launches of its matrix products running on `design`, where
it computes them (see [`IRON.SharedDesign`](@ref)), and return what `f`
returns. Any other launch of products or convolutions runs as it does outside
`IRON.shared`, on a design of its own, and [`IRON.run_counts`](@ref) counts
those as `fallbacks`. With `strict`, such a launch is an error that says why
the design does not take it; in a scope with `strict`, an `IRON.shared` inside
it is strict too unless it says otherwise.

What is no such launch is neither counted nor refused: a broadcast without a
product, which the host computes, and a design written by hand that
[`run!`](@ref) runs.

A fused function is one list of stages, and it runs on `design` if the kernels
of the design compute all of them. Otherwise all of it runs as outside of `IRON.shared`, which is counted
for each of its launches, and with `strict` is an error that names the line.
"""
shared(f, design::SharedDesign; strict::Bool = SHARED_STRICT[]) =
    Base.ScopedValues.with(f, SHARED => design, SHARED_STRICT => strict)

# What a dry run has recorded: the runs of statements, and the arrays it has
# marked as having no contents, with what they were marked as before. Tasks
# started in the dry run record too, under `lock`, until it is `closed`.
mutable struct DryRun
    const runs::Vector{Vector{Statement}}
    const marked::Vector{Tuple{NPUArray, Any}}
    const lock::ReentrantLock
    @atomic closed::Bool
end
DryRun() = DryRun(Vector{Statement}[], Tuple{NPUArray, Any}[], ReentrantLock(), false)
const DRY_RUN = Base.ScopedValues.ScopedValue{Union{Nothing, DryRun}}(nothing)

const DRY_RUN_MARK = "a dry run for an `IRON.SharedDesign` records the matrix product that \
    was to store into it and does not compute it; read results when the launches run, \
    in `IRON.shared`"

"""
    IRON.dry_run() -> Bool

Whether this code runs in the dry run that an [`IRON.SharedDesign`](@ref) is
made from, where matrix products are recorded and not computed. A program that
reads results between its launches leaves that out there:

    hidden!(h, x)
    IRON.dry_run() || record!(statistics, Array(h))
    classify!(y, h)

It is `false` again once the dry run has ended, also in a task that the dry
run started and did not wait for.
"""
function dry_run()
    dry = DRY_RUN[]
    return dry !== nothing && !(@atomic dry.closed)
end

const DRY_RUN_LATE = "a task started in the dry run for an `IRON.SharedDesign` reached the \
    matrix product or convolution that was to store into it after the dry run had \
    ended, so it was not computed"

# Record `statements` for the dry run `dry` instead of running them. `others`
# are destinations of stages that are not computed either and of which the
# design has nothing.
function record_dry!(dry::DryRun, statements::Vector{Statement}, others::Vector{NPUArray} = NPUArray[])
    dests = NPUArray[NPUArray[s.dest for s in statements]; others]
    @lock dry.lock begin
        if @atomic dry.closed
            # Nobody may look at the error of such a task: what it was to
            # store is not left to be read as if it had.
            foreach(dest -> dest.undefined = DRY_RUN_LATE, dests)
            error(
                "IRON: a task started in the dry run for an `IRON.SharedDesign` reached a \
                matrix product or convolution after the dry run had ended, so it is not \
                computed. Wait for the tasks of a dry run before it ends"
            )
        end
        isempty(statements) || push!(dry.runs, copy(statements))
        for dest in dests
            dest.undefined === DRY_RUN_MARK && continue
            push!(dry.marked, (dest, dest.undefined))
            dest.undefined = DRY_RUN_MARK
        end
    end
    return nothing
end

# With `nothing` for `compiling` the design is not compiled here, but when the
# first launch needs it; a function is called in place of the build.
function SharedDesign(f, base::Union{Nothing, SharedDesign} = nothing; compiling = missing)
    DRY_RUN[] === nothing || error("IRON: a dry run for an `IRON.SharedDesign` is in another's")
    flush!()
    dry = DryRun()
    try
        Base.ScopedValues.with(f, DRY_RUN => dry, SHARED => nothing)
    finally
        @lock dry.lock begin
            @atomic dry.closed = true
            # The arrays are what they were, but for those the host has stored into.
            for (array, before) in Iterators.reverse(dry.marked)
                array.undefined === DRY_RUN_MARK && (array.undefined = before)
            end
        end
    end
    runs = @lock dry.lock copy(dry.runs)
    # The design of tile kernels has the kernels of each recorded run as the
    # launches of that run choose them in `IRON.shared`: the kernels of a
    # launch are chosen for the stages that are in it.
    return shared_tile_design(runs, base; compiling)
end

"""
    IRON.SharedDesign(calls::Tuple...; base = nothing)

A prototype: the design of the launches of `calls`, each `(f, args...)` for a
call `f(args...)` of a function under [`@fuse`](@ref), without a dry run of
the program. Nothing of the program runs but the fused functions, of which
nothing is computed, so the program has no need of [`IRON.dry_run`](@ref):

    design = IRON.SharedDesign((hidden!, h, x, weights), (classify!, y, h, weights))

The arrays are those of the calls, or others of their types and sizes. A
call with keyword arguments cannot be named.
"""
function SharedDesign(call::Tuple, calls::Tuple...; base::Union{Nothing, SharedDesign} = nothing, compiling = missing)
    named = map((call, calls...)) do (f, args...)
        raw = Ref{Any}(nothing)
        Base.ScopedValues.with(() -> f(args...), FUSED_RAW => raw)
        # A function that only calls fused functions is none: its own code
        # would have to run.
        (raw[] === nothing || last(raw[]) !== args) &&
            error("IRON: `$f` is no function defined with `@fuse`: an `IRON.SharedDesign` of calls names fused functions")
        raw[]
    end
    return SharedDesign(base; compiling) do
        foreach(((raw, given),) -> fused(raw, given...), named)
    end
end

"""
    shared_mode()

What tells the schedules of the launches of this scope from those of another:
`nothing` outside [`IRON.shared`](@ref), and in it the shared design with the
code that the functions of its tile kernels have now, which it is compiled of.
"""
function shared_mode()
    design = SHARED[]
    design === nothing && return nothing
    return (design.id, kernels_now!(design.tiles)::Vector{UInt})
end

# Compute `fused` of the product `p` and `arguments` into `c`: now, or as a
# statement that the task collects (see `enqueue!`). Without a function, a
# `c` of another element type than the product's is a conversion, which is a fused
# function too. The statement computes elements of the type that `c` holds.
function fused_matmul!(c::NPUArray, fused, p::MatMul{S, T}, arguments) where {S, T}
    size(c) == size(p) || throw(
        DimensionMismatch("the product has dimensions $(size(p)) but its destination has $(size(c))")
    )
    aliases(x) = same_buffer(c, x)
    (
        any(aliases, map(storage, (p.a, p.b))) || any(aliases, p.more) ||
            any(x -> x isa NPUArray && aliases(x), arguments)
    ) && error(
        "IRON: the destination of a matrix product cannot be one of its operands, \
        or a `reshape` of one"
    )
    if T === Int8
        # What the cores apply 16 lanes at a time is the function up to the
        # narrowing of an `Int8` result, and it leaves the product an `Int32`.
        inner = eltype(c) === Int8 ? first(narrowing(fused)) : fused
        result_eltype(inner, S) === S || error(
            "IRON: the function fused into a product of Int8 matrices computes \
            Int32 values from it, which `shift_round_saturate` can then narrow. This one \
            computes $(result_eltype(inner, S)): a number in it is an `Int32`, as in `.+ Int32(7)`"
        )
    elseif fused === nothing && eltype(c) !== S
        fused, _, arguments = fuse(as_eltype(eltype(c), p))
    end
    result_eltype(fused, S) === eltype(c) || error(
        "IRON: this expression computes $(result_eltype(fused, S)) elements, which \
        are not stored into an array of $(eltype(c))"
    )
    enqueue!(Statement(fused, c, p, collect(Any, arguments)))
    return c
end

# The measured bound on the relative error of a probability computed in the
# cores.
const SOFTMAX_ERROR = 2.0e-5

# The least exponent of a softmax computed in the cores: a probability is at
# least `exp(SOFTMAX_FLOOR)` over the sum of its column.
const SOFTMAX_FLOOR = -64.0f0

"""
    column_softmax(x) -> Unevaluated

The softmax of the columns of `x`, a matrix product of `BFloat16` matrices or a
broadcast expression over one that is not computed yet: `exp.(x .- m) ./
sum(exp.(x .- m); dims = 1)` with `m = maximum(x; dims = 1)`, as an expression
that the cores compute with the product. It is NNlib's `softmax(x; dims = 1)` of
such an `x` with IRON's extension for NNlib loaded (`using NNlib`), so that under
[`@fuse`](@ref)

    p = softmax(W * h .+ b; dims = 1)

is computed by the cores as part of the product and `p` is an `NPUArray` of
`Float32`: every probability is within a relative $(SOFTMAX_ERROR) of the exact
softmax of the `Float32` values the cores have for `W * h .+ b`, down to
probabilities of 1e-27; a smaller one comes out as that, never as zero.

A column of up to 64 rows is reduced by the core that holds it as part of the
product. Longer columns go through the array once more in the same launch (see
[`fused_column_pass!`](@ref)), as the softmax kernels of MLIR-AIE's IRON take theirs:
whole columns in the memory of a core, where the largest is found, then the sum
of the exponentials, then the scaled exponentials. The bound on a probability
is the same. A column that the memory of a core has no room for, from 2400 to
3700 rows by the sizes of the product, is an error that says what the core
would need.

With the extension, the softmax along other `dims` of such an `x` is that of the
computed array, and the softmax of an `NPUArray` is computed on the host and
gives a new `NPUArray`.
"""
function column_softmax(x::Union{MatMul, Unevaluated{<:Any, 2}})
    # Limited from below so that the products that follow stay clear of the
    # smallest `Float32`, where the cores' arithmetic loses its accuracy.
    shifted = Broadcast.broadcasted(above_softmax_floor, Broadcast.broadcasted(-, x, maximum(x; dims = 1)))
    powers = Unevaluated(Broadcast.broadcasted(exp, shifted))
    scale = Broadcast.broadcasted(inv, sum(powers; dims = 1))
    return Unevaluated(Broadcast.broadcasted(*, powers, scale))
end

# The measured bound on what the cores are off by in an element of a column
# before `layernorm` divides it by the root, as a multiple of the largest
# element of the column: two roundings of an element of that size, one of the
# mean and one of the difference.
const LAYERNORM_ERROR = 2.5e-7

"""
    layernorm(x; eps = 1.0f-5)

Each column of the matrix `x` with its mean subtracted and divided by
`sqrt(variance + eps)`, where the variance is the mean of the squared
deviations: layer normalization without gain and bias, which are a product and
a sum with vectors along the rows, `layernorm(x) .* g .+ b`.

Of a matrix product of `BFloat16` matrices or a broadcast expression over one
that is not computed yet, under [`@fuse`](@ref), it is an expression that the
cores compute with the product: sums over each column and
[`inverse_sqrt`](@ref). The core that holds a column makes its sums, so a
product stored as `BFloat16` has at most $TALL_ROWS rows; one stored as
`Float32` can have more, and is then normalized in a pass of its own after the
product.

The cores are off by up to $(LAYERNORM_ERROR) times the largest element of a
column in every element of it, before the division by the root: their mean is
the sum times a rounded `1 / rows`, and their `Float32` sums drop the bits of
the smaller addend that are shifted out. The root divides that too, so a column
of nearly equal elements far from zero shows it: of a column of 1000s on 100
rows, whose result is 0, the elements come out as 0.02, where the bound is
`$(LAYERNORM_ERROR) * 1000 / sqrt(eps)`, 0.08. To that comes the relative error
of [`inverse_sqrt`](@ref). Of any other matrix it is
computed on the host, and of an `NPUArray` it gives a new `NPUArray`.

      @fuse h .= BFloat16.(layernorm(W * x .+ b))
"""
function layernorm(x::AbstractMatrix; eps::Real = 1.0f-5)
    centered = x .- sum(x; dims = 1) ./ size(x, 1)
    return centered .* inverse_sqrt.(sum(abs2, centered; dims = 1) ./ size(x, 1) .+ eps)
end
layernorm(x::NPUArray{<:AbstractFloat, 2}; eps::Real = 1.0f-5) = NPUArray(layernorm(Array(x); eps))
function layernorm(x::Union{MatMul, Unevaluated{<:Any, 2}}; eps::Real = 1.0f-5)
    share = 1.0f0 / size(x, 1)
    mean = Broadcast.broadcasted(scaled, sum(x; dims = 1), share)
    centered = Unevaluated(Broadcast.broadcasted(-, x, mean))
    squares = Unevaluated(Broadcast.broadcasted(squared, centered))
    scale = Broadcast.broadcasted(normalizer, sum(squares; dims = 1), share, Float32(eps))
    return Unevaluated(Broadcast.broadcasted(*, centered, scale))
end
fuses(::typeof(layernorm)) = true

# What `layernorm` is made of. The numbers are part of the code of the cores,
# not arguments that they take at run time.
scaled(x, factor) = x * factor
squared(x) = x * x
normalizer(sum, share, eps) = inverse_sqrt(sum * share + eps)
is_compiled(::typeof(scaled), i) = i == 2
is_compiled(::typeof(normalizer), i) = i >= 2

# `x`, or the least exponent of a softmax if that is larger. A function rather
# than `max` with a number, which would be taken at run time, and could not be
# in a pass over long columns.
above_softmax_floor(x) = max(x, SOFTMAX_FLOOR)
