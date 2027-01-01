# The tile kernels that are made from the templates (`templates.jl`): of a stage
# with its function, and of the stages of a shared design.

# The kernels made from templates, by template, argument types and function.
const FUSED_KERNELS = session_cache(Any, Union{Nothing, TileKernel}; lock = TILE_KERNELS_LOCK, by_world = true)

"""
    fused_kernel(planning, template, argtypes, f) -> TileKernel

The tile kernel that is the code of `template` for `argtypes` with the code of
the function `f` of a stage in it, or `nothing` if that is no tile kernel.
Kernels with the same code are one (see [`interned_kernel`](@ref)).
"""
function fused_kernel(planning, @nospecialize(template), @nospecialize(argtypes), f)
    kernel = made_kernel(template, argtypes, f)
    sources = planning.sources
    if sources !== nothing && kernel !== nothing
        made = get!(() -> KernelSource[], sources, kernel_identity(kernel))
        any(source -> source_key(source) == source_key((template, argtypes, f)), made) || push!(made, (template, argtypes, f))
    end
    return kernel
end

function made_kernel(@nospecialize(template), @nospecialize(argtypes), f)
    key = (template, argtypes, fused_key(f), fused_world(f))
    return get!(FUSED_KERNELS, key) do
        try
            # The arrays of a stage may be one, and its templates load outside of their loops.
            interned_kernel(tile_kernel(template, argtypes; splice = ir -> splice_stage!(ir, f), distinct = false))
        catch e
            e isa KernelError || rethrow()
            @debug "no tile kernel for a stage" template argtypes exception = e
            nothing
        end
    end
end

"""
    FusedStage

A stage of `@fuse` as a call of a tile kernel: the `kernel`, the `grid`, and
what the arguments of the kernel that a launch gives it are of the stage, in
order: `:dest`, `:a`, `:b`, the number of an argument of its function, or the
`RegionIR.Literal` of an integer. `padded` has the roles of the
arrays that do not hold whole tiles, which a launch reads and writes as a copy
that does, and `plan` is what the call moves for arrays of the stage's sizes.
`own` is the bytes that the cores load on their own streams (see `rows_pay`),
and `seconds` the estimates of [`dense_time`](@ref) for the call of a product,
in a design over columns and in one over rows; `apart` is the same where the
streams of the design have no tiles in strips (see `strip_streams`).
"""
struct FusedStage
    kernel::TileKernel
    grid::Dims
    roles::Vector{Any}
    padded::Vector{Any}
    plan::LaunchPlan
    own::Int
    seconds::NTuple{2, Float64}
    apart::NTuple{2, Float64}
end

# The call of `kernel` on `grid` for a stage whose arrays have `sizes`, by role.
function FusedStage(kernel::TileKernel, grid::Dims, roles::Vector{Any}, sizes::Dict{Any, Dims}; seconds = (0.0, 0.0), apart = seconds)
    arrays = Any[role for role in roles if haskey(sizes, role)]
    integers = Int[role.value for role in roles if role isa RegionIR.Literal && role.value isa Int]
    plan = plan_launch(kernel; sizes = Dims[sizes[role] for role in arrays], grid, integers, reach = grid_reach(grid, in_place(kernel)))
    of = Dict{Int, Any}(zip(kernel.arrays, arrays))
    padded = unique!(Any[of[m.access.arg] for m in plan.mappings if m.padded != m.dims])
    own = own_bytes(kernel, Dims[sizes[role] for role in arrays])
    return FusedStage(kernel, grid, roles, padded, plan, own, seconds, apart)
end

# What `fused_kernel` made a kernel of: its template, argument types, and function.
const KernelSource = Tuple{Any, Any, Union{Nothing, Epilogue}}

# What tells a source from another, whatever the code of its function is now.
source_key((template, argtypes, f)) = (template, argtypes, fused_key(f))

"""
    SharedFunctions(functions, slots)

The functions of several stages of a shared design as the function of one kernel, the
template of whose product is the same for all: of its arguments the first is the number
of the function that a launch wants, and those of `functions[k]` are at `slots[k]` of the
others. A core picks the function for every column, and has the code of the product once.
"""
struct SharedFunctions
    functions::Vector{Any}
    slots::Vector{Vector{Int}}
end
fused_key(f::SharedFunctions) = (map(fused_key, f.functions), f.slots)
fused_world(f::SharedFunctions) = maximum(fused_world, f.functions)

function splice_stage!(ir::RegionIR.IR, f::SharedFunctions)
    return splice_stage!(ir) do b, acc, out, j, offset, (which, arguments...)
        function pick!(b, k)
            code!(b) = stage_column_code!(b, f.functions[k], acc, out, j, offset, Any[arguments[slot] for slot in f.slots[k]])
            k == length(f.functions) && return code!(b)
            wanted = call!(b, ===, Bool, which, literal(k))
            RegionIR.if!(b, wanted) do this, others, _
                code!(this)
                RegionIR.yield!(this)
                pick!(others, k + 1)
                RegionIR.yield!(others)
            end
            return nothing
        end
        pick!(b, 1)
    end
end

"""
    UnusedArgument(T, size)

What a launch gives a kernel of [`SharedFunctions`](@ref) for an array of `T` that only
other functions of it take: the role of an argument of another stage (see `stand_ins`),
or of an array of zeros of the launch's own. It has the rows of the stage, as its tiles
are placed as those of the result are.
"""
struct UnusedArgument
    type::DataType
    size::Dims
end

"""
    SharedCall

How a stage of a shared design runs on the kernel of [`SharedFunctions`](@ref) that it is
part of, which is made of `source`: the number `which` of its function there, and for every
argument of all functions the number of the stage's own that it is, or the type of one that
the stage does not have. A kernel of one function has no `which`.
"""
struct SharedCall
    source::Tuple{Any, Any, Any}
    which::Union{Nothing, Int}
    arguments::Vector{Any}
end

# The types of the arguments of the `template` of a source as it is written (see `flat_template`).
source_types(template, argtypes) = Any[(template isa RebuiltArguments ? typeof(template).parameters[2] : argtypes).parameters...]

kernel_forms((tm, tn, held, forms, place)) = forms

# How many of the arguments of `types` of `template` come before those of the function
# of its stage, or `nothing` for one whose kernels stay one for each function.
function leading_arguments(template, types::Vector{Any})
    template === fused_shared! && return 5 + 3 * length(kernel_forms(types[4].parameters[2]))
    return nothing
end

# What is past the columns of a factor, or the rows of an argument of the function, is computed with
# for what is past the end of the result. The rows of a factor past its end are multiplied by columns
# of the weights that are zeros, which gives zeros unless they are infinite or not a number, as
# `log.(W * x)` has them there. A product that stores zeros there keeps the two in one launch (see
# `stores_zeros`). The weights are the first of the two arrays of every term, which come
# after the result.
const ProductTemplates = Union{
    map(
        typeof, (
            fused_columns!, fused_columns_parts!, fused_sum_columns!, fused_bands!, fused_bands_parts!, fused_bands_groups!,
            fused_shared!, fused_spread_columns!,
        )
    )...,
}
function needed_padding(f::ProductTemplates, kernel::TileKernel, arg::Int)
    constant(i) = kernel.argtypes.parameters[i].parameters[2]
    terms = f === fused_sum_columns! ? length(last(constant(2))) : f === fused_shared! ? length(kernel_forms(constant(4))) : 1
    place = findfirst(==(arg), kernel.arrays)
    2 <= place <= 2 * terms + 1 || return ()
    iseven(place) && return (1, 2)
    return eltype(kernel.argtypes.parameters[arg]) <: AbstractFloat ? (1,) : ()
end
# The result is the first array of a template, and the weights are the second.
function stores_zeros(::ProductTemplates, kernel::TileKernel)
    arrays = filter(T -> T <: Union{TileArray, QuantizedTileArray}, source_types(kernel.f, kernel.argtypes))
    return zeroes_rows(arrays[2], eltype(arrays[1]))
end
# A function of columns is told how many rows they have.
needed_padding(::Union{typeof(fused_column_pass!), typeof(fused_spread_pass!)}, ::TileKernel, ::Int) = ()

"""
    shared_kernels(sources) -> (kernels, stages)

The kernels of the design for the kernels of `sources`: those that differ in the
functions of their stages only are one, and `stages` says for the identity of each which
it is of that (see [`SharedCall`](@ref)).
"""
function shared_kernels(sources::Vector{Pair{TileKernel, KernelSource}})
    kernels, stages = TileKernel[], Dict{UInt, SharedCall}()
    products = map(sources) do (_, (template, argtypes, _))
        types = source_types(template, argtypes)
        leading = leading_arguments(written_kernel(template), types)
        leading === nothing ? nothing : (written_kernel(template), types[1:leading])
    end
    for (n, product) in enumerate(products)
        together = product === nothing ? [n] : findall(==(product), products)
        # They are where the first of them is.
        first(together) == n || continue
        made = product === nothing ? nothing : shared_functions_kernel(sources[together], first(product), last(product))
        if made === nothing
            append!(kernels, map(m -> first(sources[m]), together))
        else
            push!(kernels, first(made))
            for (m, stage) in zip(together, last(made))
                stages[kernel_identity(first(sources[m]))] = stage
            end
        end
    end
    return unique!(kernel_identity, kernels), stages
end

# The kernel of the functions of all `sources`, whose `template` and types of `leading`
# arguments are the same, and the `SharedCall` of each; `nothing` if that is no tile kernel.
function shared_functions_kernel(sources::Vector{Pair{TileKernel, KernelSource}}, template, leading::Vector{Any})
    slots, taken = Any[], Vector{Int}[]
    for (_, (given, argtypes, _)) in sources
        mine = Int[]
        for T in source_types(given, argtypes)[(length(leading) + 1):end]
            slot = findfirst(s -> slots[s] === T && !(s in mine), eachindex(slots))
            push!(mine, slot === nothing ? length(push!(slots, T)) : slot)
        end
        push!(taken, mine)
    end
    alone = length(sources) == 1
    types = alone ? Any[leading..., slots...] : Any[leading..., Int, slots...]
    f = alone ? last(last(only(sources))) : SharedFunctions(Any[f for (_, (_, _, f)) in sources], taken)
    source = (flat_template(template, types)..., f)
    kernel = made_kernel(source...)
    kernel === nothing && return nothing
    own(mine) = Any[something(findfirst(==(s), mine), slots[s]) for s in eachindex(slots)]
    return kernel, [SharedCall(source, alone ? nothing : k, own(mine)) for (k, mine) in enumerate(taken)]
end

# The kernel of a source, one of `fused_shared!`, with its tiles at `place`, or `nothing` if
# its code would not be that of the source: a design runs both as one program.
function placed_kernel((template, argtypes, f)::Tuple{Any, Any, Any}, place::Tuple{Bool, Int})
    kernel = made_kernel(template, argtypes, f)
    types = source_types(template, argtypes)
    tiles = types[4].parameters[2]
    last(tiles) == place && return kernel
    types[4] = typeof(Constant((Base.front(tiles)..., place)))
    other = (flat_template(fused_shared!, types)..., f)
    placed = made_kernel(other...)
    placed === nothing && return nothing
    same = get!(SAME_PROGRAM, kernel_identity(placed)) do
        codes = map(((t, argtypes, f),) -> tile_kernel(t, argtypes; splice = ir -> splice_stage!(ir, f), distinct = false), ((template, argtypes, f), other))
        same_core_code(codes...) ? kernel_identity(kernel) : kernel_identity(placed)
    end
    return same == kernel_identity(kernel) ? placed : nothing
end

# The roles that a stage of `M` rows adds to those of its operands for its function with
# `count` arguments, on the kernel of `stage` or, with `nothing`, on its own. `sizes` has
# those of what the stage does not have added.
function function_roles!(sizes::Dict{Any, Dims}, stage::Union{Nothing, SharedCall}, count::Int, M::Int)
    stage === nothing && return Any[1:count;]
    roles = stage.which === nothing ? Any[] : Any[RegionIR.Literal(stage.which)]
    for argument in stage.arguments
        if argument isa Int
            push!(roles, argument)
        elseif argument === Float32
            push!(roles, RegionIR.Literal(0.0f0))
        else
            T, rank = argument.parameters
            role = UnusedArgument(T, ntuple(d -> d == 1 ? M : 1, rank))
            push!(roles, role)
            sizes[role] = role.size
        end
    end
    return roles
end

"""
    SharedTiles(sources)

The tile kernels of an [`IRON.SharedDesign`](@ref) of tile kernels: those that
the stages of its dry run are, each with the `sources` that it was made of,
which are those of every launch on the design. `ids` is what identifies them, and
`design` the kernels that the cores have for them: `stages` says which of those a kernel
is part of (see [`shared_kernels`](@ref)).
They are made again where a function of theirs is defined again (see
`kernels_now!`), of which `worlds` tells the definitions they have.
"""
mutable struct SharedTiles
    const sources::Vector{Pair{TileKernel, Vector{KernelSource}}}
    kernels::Vector{TileKernel}
    ids::Set{UInt}
    worlds::Vector{UInt}
    design::Vector{TileKernel}
    stages::Dict{UInt, SharedCall}
end
function SharedTiles(sources::Vector{Pair{TileKernel, Vector{KernelSource}}})
    kernels = map(first, sources)
    # Those of another design may be of functions as they were: no `worlds` yet.
    shared = SharedTiles(sources, kernels, Set{UInt}(map(kernel_identity, kernels)), UInt[], kernels, Dict{UInt, SharedCall}())
    kernels_now!(shared)
    return shared
end

source_worlds(sources) = UInt[fused_world(f) for (_, made) in sources for (_, _, f) in made]

# Make the kernels of `shared` again if a function of theirs was defined again since
# they were made, and give the definitions that they have.
function kernels_now!(shared::SharedTiles)
    return @lock TILE_KERNELS_LOCK begin
        worlds = source_worlds(shared.sources)
        if worlds != shared.worlds
            made = Pair{TileKernel, KernelSource}[]
            for (_, sources) in shared.sources, source in sources
                kernel = made_kernel(source...)
                # One that is no tile kernel any more is not on the design.
                kernel === nothing || push!(made, kernel => source)
            end
            unique!(kernel_identity ∘ first, made)
            shared.kernels = map(first, made)
            shared.ids = Set{UInt}(map(kernel_identity, shared.kernels))
            shared.design, shared.stages = shared_kernels(made)
            shared.worlds = worlds
        end
        worlds
    end
end

# The columns of a tile of a kernel that a shared design is given for a stage
# of `N` columns, if a core has room for them.
const DRAFT_COLUMNS = 4
draft_columns(N::Int) = min(DRAFT_COLUMNS, prevpow(2, N))

# The columns of a tile of a kernel whose grid is over the tiles of `N`
# columns: as many as leave a grid point for each of the 32 cores, and at most
# a vector of them.
dealt_columns(N::Integer) = clamp(prevpow(2, max(1, N ÷ (CORE_COLUMNS * CORE_ROWS))), 1, NPUTile.TILE_LANES)

# The most columns of a tile that the kernel of a stage of `N` columns is tried with.
most_columns(planning, N::Int) = planning.draft === nothing ? dealt_columns(N) : draft_columns(N)

# The `tiles` of `kernel`, one made from a template: its constant.
kernel_tiles(kernel::TileKernel) = only(q for q in kernel.argtypes.parameters if q <: Constant).parameters[2]

# Whether a launch can have `kernels`: on a shared design if
# they are kernels of it, and else if the cores of a design of their own have
# room for them.
function launch_takes(planning, kernels::TileKernel...)
    shared = planning.shared
    shared === nothing && return kernels_fit(planning, kernels...)
    return all(kernel -> kernel_identity(kernel) in shared.ids, kernels)
end

# The kernel of `template` for `argtypes` and `f` if it compiles and a launch can have it, or `nothing`.
function launch_kernel(planning, @nospecialize(template), @nospecialize(argtypes), f)
    kernel = fused_kernel(planning, template, argtypes, f)
    kernel === nothing && return @refused planning compile_problem(template, argtypes, f)
    launch_takes(planning, kernel) && return kernel
    return @refused planning begin
        problem = planning.shared === nothing ? fit_problem(planning, kernel) : nothing
        problem !== nothing ? problem.why : planning.shared === nothing ? "a build found that a core has no room for its code or stack" : "the shared design has no such kernel"
    end
end

# Why `template` is no tile kernel for `argtypes` and `f`: for a message, as it is compiled again.
function compile_problem(@nospecialize(template), @nospecialize(argtypes), f)
    try
        tile_kernel(template, argtypes; splice = ir -> splice_stage!(ir, f), distinct = false)
    catch e
        e isa KernelError || rethrow()
        return e.msg
    end
    return "its kernel does not compile"
end

# Whether a template applies the function `f`: one of the elements, and of
# whole columns.
function template_applies(f::Epilogue)
    return all(op -> RegionIR.kind(f.ir, op) in (k"npu.map", k"npu.reduce_cols", k"npu.input", k"npu.narrow"), f.ops)
end
template_applies(::Nothing) = true
