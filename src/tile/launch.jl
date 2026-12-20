# Launches of tile kernels: from calls with arrays to a design, a runtime
# sequence and a run.

"""
    TileCall

A call of a tile kernel that a launch runs as one stage: the kernel `f`, its
arguments, and the grid.
"""
struct TileCall
    f::Any
    args::Tuple
    grid::Dims
end

# The type a kernel is compiled for with argument `a`.
kernel_argtype(::NPUArray{T, N}) where {T, N} = TileArray{T, N}
kernel_argtype(::Integer) = Int
kernel_argtype(a::Union{Constant, Function, Type}) = singleton_argtype(a)
function singleton_argtype(a)
    T = Core.Typeof(a)
    (a isa Type || Base.issingletontype(T)) || throw(
        KernelError(
            "the function `$a` that a tile kernel is passed captures values, which a core cannot be sent: \
            pass them as arguments of the kernel"
        )
    )
    return T
end
kernel_argtype(a) = throw(
    KernelError(
        "an argument of a tile kernel is an `NPUArray`, an integer, a function or an `nt.Constant`; \
        got a $(typeof(a))"
    )
)

kernel_argtypes(call::TileCall) = Tuple{map(kernel_argtype, call.args)...}

analyzed(call::TileCall) = cached_tile_kernel(call.f, kernel_argtypes(call))

# What an object of a stream costs a core to take, in the bytes a stream moves
# in that time, and how many times a loop of a kernel is taken to run.
const OBJECT_COST = 48
const LOOP_TURNS = 8

"""
    shared_object_bytes(sizes, depths) -> Int

The bytes of an object of the stream that the cores of a column share, for
loads of tiles of `sizes` bytes that are in `depths` loops of their kernels:
those of the largest tile, or a part of it where that saves a quarter of what
the stream moves. A smaller tile is sent as a whole object, so next to a much
larger tile most of what is sent for it is padding; with smaller objects the
larger tile is several, which a core copies into one tile.
"""
function shared_object_bytes(sizes::Vector{Int}, depths::Vector{Int})
    largest = maximum(sizes)
    cost(object) = sum(((s, depth),) -> LOOP_TURNS^depth * cld(s, object) * (object + OBJECT_COST), zip(sizes, depths))
    best = largest
    for parts in (2, 4, 8, 16)
        object = largest ÷ parts
        (largest % parts == 0 && object % 64 == 0 && all(s -> s <= object || s % object == 0, sizes)) || continue
        cost(object) < cost(best) && (best = object)
    end
    return 4 * cost(best) <= 3 * cost(largest) ? best : largest
end

"""
    design_streams(kernels) -> CoreStreams

The streams of a core of a design that runs `kernels`: each carries the
elements of the tiles that the kernels move on it, in objects as large as the
largest of those tiles, or a part of it on the shared stream (see
`shared_object_bytes`). The stream of results has the narrowest element type
that is stored.
"""
function design_streams(kernels::Vector{TileKernel})
    eltypes, bytes = Vector{Any}(nothing, 3), zeros(Int, 3)
    accesses = TileAccess[a for kernel in kernels for a in kernel.accesses]
    # The loads give a stream its element type; a tile of another that is
    # stored is sent as its bits (see `core_plan`).
    for a in accesses
        slot = access_slot(a)
        eltypes[slot] === nothing && (eltypes[slot] = a.eltype)
        (a.kind === :store || eltypes[slot] === a.eltype) || throw(
            KernelError(
                "the load at $(a.line) moves tiles of $(a.eltype) on the stream $(STREAM_NAMES[slot]) of \
                a core, which carries $(eltypes[slot]) for another load of this design: the tiles that are \
                loaded on one stream have one element type"
            )
        )
        bytes[slot] = max(bytes[slot], tile_bytes(a))
    end
    narrowest = minimum(a -> sizeof(a.eltype), filter(a -> a.kind === :store, accesses); init = typemax(Int))
    for a in accesses
        a.kind === :store && sizeof(a.eltype) == narrowest && (eltypes[OUT_STREAM] = a.eltype; break)
    end
    shared = filter(a -> access_slot(a) == SHARED_STREAM, accesses)
    isempty(shared) || (bytes[SHARED_STREAM] = shared_object_bytes(map(tile_bytes, shared), map(a -> length(a.loops), shared)))
    chunks = Int[eltypes[slot] === nothing ? 0 : cld(bytes[slot], sizeof(eltypes[slot])) for slot in 1:3]
    # A stream that no kernel uses still carries objects: the header of a stage
    # arrives on a core's own.
    for slot in 1:3
        eltypes[slot] === nothing && (eltypes[slot] = Int32; chunks[slot] = 16)
    end
    return CoreStreams(Tuple(eltypes), Tuple(chunks))
end

"""
    CompiledTileDesign

A [`TileDesign`](@ref) that is compiled: `kinds` gives the kind of each of its
kernels by the kernel's `id`.
"""
struct CompiledTileDesign
    design::TileDesign
    compiled::CompiledProgram
    shims::Dict{String, Int}
    kinds::Dict{UInt, Int}
    sequences::Dict{Any, Any}
    lock::ReentrantLock
end

# The compiled designs, by the `id`s of their kernels: a table of `once!`.
const TILE_DESIGNS = Dict{Any, CompiledTileDesign}()

kernel_identity(kernel::TileKernel) = kernel.id

"""
    compiled_tile_design(kernels) -> CompiledTileDesign

The design that runs `kernels` (analyzed tile kernels), compiled. A design
that does not fit a core is an error that names what does not fit.
"""
function compiled_tile_design(kernels::Vector{TileKernel})
    key = Tuple(map(kernel_identity, kernels))
    # A build takes `aiecc` a while: only the tasks that ask for this design wait for it.
    return once!(TILE_DESIGNS, key) do
        streams = design_streams(kernels)
        design = TileDesign(CorePlan[core_plan(kernel, streams) for kernel in kernels])
        compiled = try
            compile(canonical_program(design); checkpoint = true)
        catch e
            e isa ProgramOverflow || rethrow()
            throw(
                KernelError(
                    "the code of the tile kernels $(join(("`$(k.f)`" for k in kernels), ", ")) does not fit \
                    the program memory of a core: $(sprint(showerror, e))"
                )
            )
        end
        CompiledTileDesign(
            design, compiled, shim_columns(compiled.checkpoint.design),
            Dict{UInt, Int}(kernel_identity(k) => i for (i, k) in enumerate(kernels)),
            Dict{Any, Any}(), ReentrantLock(),
        )
    end
end

# What a launch is made of that does not change from one run to the next.
struct TileLaunch
    sequence::Sequence
    header::NPUArray
    padded::Vector{Any}         # for every host buffer, an array of the padded size or `nothing`
    stores::Vector{Bool}        # whether a stage stores into the buffer
    loads::Vector{Bool}
end

# The values of the integer arguments of `call`, in order.
integer_values(call::TileCall) = Int[Int(a) for a in call.args if a isa Integer]
array_arguments(call::TileCall) = NPUArray[a for a in call.args if a isa NPUArray]

# What a launch depends on of an argument of a call: an array's place among the
# arrays of the launch, its element type and its size; an integer; and
# whatever else is part of the type of the kernel.
argument_mark(a::NPUArray, arrays::Vector{NPUArray}) = (findfirst(b -> b === a, arrays)::Int, eltype(a), size(a))
argument_mark(a::Integer, ::Vector{NPUArray}) = Int(a)
argument_mark(@nospecialize(a), ::Vector{NPUArray}) = a

# Whether `mark` is that of argument `a`: `argument_mark(a, arrays)` without
# making it.
same_mark(mark::Tuple{Int, DataType, Dims}, a::NPUArray, arrays::Vector{NPUArray}) =
    mark[2] === eltype(a) && mark[3] == size(a) && arrays[mark[1]] === a
same_mark(mark::Int, a::Integer, ::Vector{NPUArray}) = mark == a
same_mark(@nospecialize(mark), @nospecialize(a), ::Vector{NPUArray}) = !(a isa Union{NPUArray, Integer}) && mark === a

# A launch that was made, and what it was made for: the design that was asked
# for, and the function, grid and argument marks of each call. `kernels` are
# the `id`s of the kernels that the functions were in the world age `world`,
# the last one the launch was found to be of.
mutable struct MadeLaunch
    const design::Union{Nothing, CompiledTileDesign}
    const calls::Vector{Tuple{Any, Dims, Vector{Any}}}
    const kernels::Vector{UInt}
    const launch::TileLaunch
    @atomic world::UInt
end

# The launches made, by `launch_hash`.
const MADE_LAUNCHES = Dict{UInt, Vector{MadeLaunch}}()
const MADE_LAUNCHES_LOCK = ReentrantLock()

# A hash of what does not take long to hash of `calls`.
function launch_hash(calls::Vector{TileCall})
    h = hash(length(calls))
    for call in calls
        h = hash(call.grid, hash(objectid(call.f), h))
        for a in call.args
            a isa Integer && (h = hash(Int(a), h))
        end
    end
    return h
end

function is_launch_of(made::MadeLaunch, calls::Vector{TileCall}, arrays::Vector{NPUArray}, design)
    made.design === design && length(made.calls) == length(calls) || return false
    for ((f, grid, marks), call) in zip(made.calls, calls)
        f === call.f && grid == call.grid && length(marks) == length(call.args) || return false
        for (mark, a) in zip(marks, call.args)
            same_mark(mark, a, arrays) || return false
        end
    end
    return true
end

"""
    launch_tiles(calls; design = nothing)

Run `calls` (a vector of [`TileCall`](@ref)) as the stages of one launch, on
the design made for their kernels or on `design`, which must have them.
The instruction sequence of a launch is made once for its kernels, grids,
integers, and sizes and types of arrays.
"""
function launch_tiles(calls::Vector{TileCall}; design::Union{Nothing, CompiledTileDesign} = nothing)
    isempty(calls) && return nothing
    # The arrays of the launch, each a host buffer.
    arrays = NPUArray[]
    for call in calls, a in call.args
        a isa NPUArray || continue
        any(b -> b === a, arrays) || push!(arrays, a)
    end
    key = launch_hash(calls)
    world = Base.get_world_counter()
    made = @lock MADE_LAUNCHES_LOCK begin
        known = get(MADE_LAUNCHES, key, nothing)
        index = known === nothing ? nothing : findfirst(m -> is_launch_of(m, calls, arrays, design), known)
        index === nothing ? nothing : known[index]
    end
    if made === nothing || (@atomic made.world) != world
        # A method was defined since the launch was made, or there is none:
        # the kernels are analyzed, and a launch stays if they are what they were.
        kernels = TileKernel[analyzed(call) for call in calls]
        ids = map(kernel_identity, kernels)
        if made !== nothing && made.kernels == ids
            @atomic made.world = world
        else
            stale = made
            made = MadeLaunch(
                design, Tuple{Any, Dims, Vector{Any}}[(c.f, c.grid, Any[argument_mark(a, arrays) for a in c.args]) for c in calls],
                ids, new_launch(kernels, calls, arrays, design), world,
            )
            @lock MADE_LAUNCHES_LOCK begin
                known = get!(() -> MadeLaunch[], MADE_LAUNCHES, key)
                stale === nothing || filter!(m -> m !== stale, known)
                push!(known, made)
            end
        end
    end
    run_launch(made.launch, arrays)
    return nothing
end

# Release the compiled tile designs and the launches made on them: a part of
# `empty_plans!`, which holds `PLANS_LOCK`.
function empty_tile_plans!()
    @lock MADE_LAUNCHES_LOCK empty!(MADE_LAUNCHES)
    for design in values(TILE_DESIGNS)
        @lock design.lock empty!(design.sequences)
        close_design!(design.compiled)
    end
    empty!(TILE_DESIGNS)
    return nothing
end

# The launch of `calls`, whose kernels are `kernels` and whose arrays are
# `arrays`, on `design` or on the design made for the kernels.
function new_launch(
        kernels::Vector{TileKernel}, calls::Vector{TileCall}, arrays::Vector{NPUArray},
        design::Union{Nothing, CompiledTileDesign},
    )
    length(arrays) < TILE_BUFFERS || throw(
        KernelError(
            "this launch has $(length(arrays)) arrays, and a launch has $(TILE_BUFFERS - 1) host buffers besides \
            its header: $(join(("`$(c.f)` $(length(array_arguments(c)))" for c in calls), ", ")). Make two \
            launches of it"
        )
    )
    if design === nothing
        design = compiled_tile_design(unique(kernel_identity, kernels))
    end
    kinds = map(kernels) do kernel
        get(design.kinds, kernel_identity(kernel)) do
            throw(KernelError("the design of this launch was not made for the tile kernel `$(kernel.f)` with these argument types"))
        end
    end
    key = (
        kinds, map(c -> c.grid, calls), map(integer_values, calls), map(size, arrays), map(eltype, arrays),
        map(c -> Int[findfirst(b -> b === a, arrays) for a in array_arguments(c)], calls),
    )
    return @lock design.lock get!(() -> make_launch(design, kernels, kinds, calls, arrays), design.sequences, key)
end

# The program of the launch of `calls` on `design`, and what its host buffers
# are: see `make_launch`.
function launch_parts(design::CompiledTileDesign, kernels, kinds, calls, arrays)
    buffers = map(kernels, calls) do kernel, call
        Dict{Int, Int}(arg => findfirst(b -> b === a, arrays) for (arg, a) in zip(kernel.arrays, array_arguments(call)))
    end
    plan(kernel, call, sizes) =
        plan_launch(kernel; sizes, call.grid, integers = integer_values(call), reach = grid_reach(call.grid))
    # The size every array needs to hold all tiles whole. A stage sees an
    # array as padded as any stage needs it, so plan until the sizes settle.
    padded = Any[size(a) for a in arrays]
    stores, loads = falses(length(arrays)), falses(length(arrays))
    plans = LaunchPlan[]
    while true
        plans = LaunchPlan[plan(kernel, call, [padded[of[arg]] for arg in kernel.arrays]) for (kernel, call, of) in zip(kernels, calls, buffers)]
        settled = true
        for (stage, of) in zip(plans, buffers), m in stage.mappings
            b = of[m.access.arg]
            padded[b] == max.(padded[b], m.padded) || (settled = false)
            padded[b] = max.(padded[b], m.padded)
            m.access.kind === :store ? (stores[b] = true) : (loads[b] = true)
        end
        settled && break
    end
    stages = StageLaunch[
        StageLaunch(kind, stage, of, Dict{Int, Int}(arg => 0 for arg in keys(of)))
            for (kind, stage, of) in zip(kinds, plans, buffers)
    ]
    d = design.design
    H = d.streams.eltypes[OWN_STREAM]
    layout = header_layout(d, length(stages))
    lengths = fill(layout.length, TILE_BUFFERS)
    eltypes = fill!(Vector{Type}(undef, TILE_BUFFERS), H)
    for (b, a) in enumerate(arrays)
        lengths[b], eltypes[b] = prod(padded[b]), eltype(a)
    end
    program = launch_program(d, stages, lengths, eltypes; design.shims)
    return (; program, stages, layout, padded, stores, loads)
end

function make_launch(design::CompiledTileDesign, kernels, kinds, calls, arrays)
    parts = launch_parts(design, kernels, kinds, calls, arrays)
    d = design.design
    H = d.streams.eltypes[OWN_STREAM]
    sequence = instructions(design.compiled, parts.program)
    words = header_words(d, parts.stages)
    header = NPUArray(collect(reinterpret(H, words))[1:parts.layout.length])
    stand_ins = Any[
        parts.padded[b] == size(a) ? nothing : fill!(NPUArray{eltype(a)}(undef, parts.padded[b]), zero(eltype(a)))
            for (b, a) in enumerate(arrays)
    ]
    return TileLaunch(sequence, header, stand_ins, collect(parts.stores), collect(parts.loads))
end

# Copy the part that `small` and `large` both have from `src` to `dest`.
function copy_corner!(dest::AbstractArray, src::AbstractArray)
    region = CartesianIndices(map((a, b) -> 1:min(a, b), size(dest), size(src)))
    copyto!(dest, region, src, region)
    return dest
end

function run_launch(launch::TileLaunch, arrays::Vector{NPUArray})
    # The host buffers that the launch has no array for stay unset.
    passed = Vector{Union{Nothing, NPUArray}}(nothing, TILE_BUFFERS)
    passed[TILE_HEADER_BUFFER] = launch.header
    for (b, a) in enumerate(arrays)
        stand_in = launch.padded[b]
        if stand_in === nothing
            passed[b] = a
        else
            # An array that does not hold whole tiles is copied to one that does.
            launch.loads[b] && on_host(dest -> on_host(src -> copy_corner!(dest, src), a; write = false), stand_in; read = false)
            passed[b] = stand_in
        end
    end
    # The arrays have the sizes and the element types that the sequence was made for.
    run_sequence!(launch.sequence, passed; sync = false)
    for (b, a) in enumerate(arrays)
        stand_in = launch.padded[b]
        (stand_in === nothing || !launch.stores[b]) && continue
        on_host(src -> on_host(dest -> copy_corner!(dest, src), a; read = false), stand_in; write = false)
    end
    return nothing
end

# --- `@npu` and `@tile` ---------------------------------------------------------------------

# The stages that the program being run has called so far, or `nothing`.
const PROGRAM = Base.ScopedValues.ScopedValue{Union{Nothing, Vector{TileCall}}}(nothing)

"""
    IRON.tile_call(f, args; grid = nothing) -> TileCall

The call of the tile kernel `f` that `@npu` and `@tile` make: a library kernel
that is called without its tile sizes gets those it takes by default, as an
[`nt.Constant`](@ref) after `args`, and the grid is `grid` or the one a
library kernel has by default.
"""
function tile_call(f, args::Tuple; grid = nothing)
    grid === nothing && (f = preferred_kernel(f, args...))
    if applicable(default_tiles, f, args...)
        args = (args..., Constant(default_tiles(f, args...)))
    end
    if grid === nothing
        applicable(default_grid, f, args...) || throw(
            KernelError("`$f` has no grid by default: launch it with `grid = (...)`, the number of grid points along each axis")
        )
        grid = default_grid(f, args...)
    end
    return TileCall(f, args, Dims(grid))
end

# Whether `@npu f(args...)` without options launches the tile kernel `f`,
# rather than runs the program `f`: `f` is a library kernel, or has a constant
# among its arguments, which only a kernel takes.
is_kernel_call(f, args::Tuple) =
    any(a -> a isa Constant, args) || applicable(default_tiles, f, args...) || applicable(default_grid, f, args...)

"""
    IRON.run_program(f, args...; design = nothing)

Run `f(args...)` as a program: its `@tile` calls are the stages of one launch,
which runs when `f` returns, on `design` if one is given (see
[`nt.design`](@ref)). What `f` returns is returned.
"""
function run_program(f, args...; design = nothing)
    calls, result = program_stages(f, args...)
    launch_tiles(calls; design)
    return result
end

# The stages of the program `f(args...)`, and what it returns.
function program_stages(f, args...)
    PROGRAM[] === nothing || throw(KernelError("a program is launched with `@npu` from the host, not from another program"))
    calls = TileCall[]
    result = Base.ScopedValues.with(() -> f(args...), PROGRAM => calls)
    isempty(calls) && throw(KernelError("the program `$f` has no stage: it calls no tile kernel with `@tile`"))
    return calls, result
end

"""
    nt.design(programs...) -> design

One design for all of `programs`, each a function without arguments that
calls its stages with [`@tile`](@ref), as a program that [`@npu`](@ref)
launches does: the design has the kernels of all of their stages, and
`@npu design = design program(args...)` launches on it. Without it every
program has a design of its own, and the NPU is configured anew when a launch
is of another program than the one before. A design whose kernels do not fit
the cores together is an error.

    design = nt.design(() -> first!(net), () -> rest!(net))
    @npu design = design first!(net)
"""
function NPUTile.design(programs...)
    kernels = TileKernel[]
    for program in programs
        calls, _ = program_stages(program)
        append!(kernels, map(analyzed, calls))
    end
    return compiled_tile_design(unique(kernel_identity, kernels))
end

function npu_call(f, args::Tuple; grid = nothing, design = nothing)
    if grid === nothing && !is_kernel_call(f, args)
        return run_program(f, args...; design)
    end
    PROGRAM[] === nothing || throw(KernelError("a stage of a program is called with `@tile`; `@npu` launches from the host"))
    launch_tiles(TileCall[tile_call(f, args; grid)]; design)
    return nothing
end

function stage_call(f, args::Tuple; grid = nothing)
    calls = PROGRAM[]
    calls === nothing && throw(
        KernelError("`@tile` calls a stage of a program that `@npu` launches; to launch `$f` alone, call it with `@npu`")
    )
    push!(calls, tile_call(f, args; grid))
    return nothing
end

# The options that each of the macros takes ahead of its call.
const LAUNCH_OPTIONS = Dict(
    "@npu" => (:grid, :design), "@tile" => (:grid,),
    "@device_code_tiles" => (:io, :program, :grid, :design), "@device_code_structured" => (:io, :grid, :design),
    "@device_code_design" => (:io, :grid, :design), "@device_code_sequence" => (:io, :grid, :design),
)

# The call and the options of `@npu [options...] f(args...)`. A macro that
# shows a launch takes the launch with its `@npu` as well, whose options are
# then its own.
function launch_expression(name::String, runner, arguments)
    allowed = LAUNCH_OPTIONS[name]
    isempty(arguments) && throw(ArgumentError("`$name` takes a call, `$name [grid = (...)] kernel(args...)`"))
    arguments = collect(Any, arguments)
    inner = last(arguments)
    if startswith(name, "@device_code") && Meta.isexpr(inner, :macrocall) && inner.args[1] === Symbol("@npu")
        arguments = Any[arguments[1:(end - 1)]; filter(a -> !(a isa LineNumberNode), inner.args[2:end])]
    end
    call = last(arguments)
    (call isa Expr && call.head === :call && !any(a -> a isa Expr && a.head in (:parameters, :kw), call.args)) ||
        throw(ArgumentError("`$name` takes a call without keyword arguments, got `$call`"))
    options = Expr[]
    for option in arguments[1:(end - 1)]
        (option isa Expr && option.head === :(=) && option.args[1] in allowed) ||
            throw(ArgumentError("`$name` takes the options $(join(("`$o = ...`" for o in allowed), ", ")), got `$option`"))
        push!(options, Expr(:kw, option.args[1], esc(option.args[2])))
    end
    f, args = call.args[1], call.args[2:end]
    return :($runner($(esc(f)), ($(map(esc, args)...),); $(options...)))
end

"""
    @npu [grid = (...)] kernel(args...)
    @npu [design = ...] program(args...)

Launch the tile kernel `kernel` on the NPU: once for every point of `grid`,
on the 32 cores. `args` are the arguments of the kernel: `NPUArray`s,
integers, functions and [`nt.Constant`](@ref)s, such as the tile sizes. A
library kernel has a grid by default, and tile sizes if it is called without
them.

The second form runs the function `program` on the host as a program: the tile
kernels it calls with [`@tile`](@ref) are the stages of one launch, which runs
when `program` returns. A launch that does not fit the NPU is an error that
says what does not fit. The launch is on the design of the program's kernels,
or on `design`, one for several programs (see [`nt.design`](@ref)).

    @npu grid = (cld(size(x, 2), 16),) my_kernel(y, w, x, nt.Constant((32, 16, 128)))
"""
macro npu(arguments...)
    return launch_expression("@npu", npu_call, arguments)
end

"""
    @tile [grid = (...)] kernel(args...)

In a program that [`@npu`](@ref) launches: call the tile kernel `kernel` as the
next stage of the launch. A stage sees what the stages before it stored.
"""
macro tile(arguments...)
    return launch_expression("@tile", stage_call, arguments)
end
