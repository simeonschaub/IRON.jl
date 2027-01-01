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
kernel_argtype(::Float32) = Float32
kernel_argtype(a::Union{Constant, Function, Type}) = singleton_argtype(a)
function singleton_argtype(a)
    T = Core.Typeof(a)
    (a isa Type || Base.issingletontype(T)) || throw(
        KernelError(
            "the function `$a` captures values: a launch takes them apart (see `flat_arguments`)"
        )
    )
    return T
end
kernel_argtype(a) = throw(
    KernelError(
        "an argument of a tile kernel is an `NPUArray`, an integer, a `Float32`, a function, an \
        `nt.Constant`, or a struct, a tuple or a `NamedTuple` of those; got a $(typeof(a))"
    )
)

kernel_argtypes(call::TileCall) = Tuple{map(kernel_argtype, call.args)...}

# The kernel of `call`. A load that was moved out of a loop takes its array to
# be another than those the kernel stores into (`TileKernel.apart`): for a call
# that gives it one buffer for both, the kernel has its loads where they are
# written.
function analyzed(call::TileCall)
    argtypes = kernel_argtypes(call)
    kernel = cached_tile_kernel(call.f, argtypes)
    isempty(kernel.apart) && return kernel
    given = Dict{Int, NPUArray}(zip(kernel.arrays, array_arguments(call)))
    any(((loaded, stored),) -> same_buffer(given[loaded], given[stored]), kernel.apart) || return kernel
    return cached_tile_kernel(call.f, argtypes; distinct = false)
end

# What an object of a stream costs a core to take, in the bytes a stream moves
# in that time, and how many times a loop of a kernel is taken to run.
const OBJECT_COST = 48
const LOOP_TURNS = 8

"""
    shared_object_bytes(sizes, depths; fits = Returns(true)) -> Int

The bytes of an object of the stream that the cores of a column share, for
loads of tiles of `sizes` bytes that are in `depths` loops of their kernels:
those of the largest tile, or a part of it where that saves a quarter of what
the stream moves. A smaller tile is sent as a whole object, so next to a much
larger tile most of what is sent for it is padding; with smaller objects the
larger tile is several, which a core copies into one tile. `fits` says of the
bytes of an object whether the tiles can be sent in such (see `whole_steps`).
"""
function shared_object_bytes(sizes::Vector{Int}, depths::Vector{Int}; fits = Returns(true))
    largest = maximum(sizes)
    cost(object) = sum(((s, depth),) -> LOOP_TURNS^depth * cld(s, object) * (object + OBJECT_COST), zip(sizes, depths))
    best = largest
    for parts in (2, 4, 8, 16)
        object = largest ÷ parts
        (largest % parts == 0 && object % 64 == 0 && all(s -> s <= object || s % object == 0, sizes) && fits(object)) || continue
        cost(object) < cost(best) && (best = object)
    end
    return 4 * cost(best) <= 3 * cost(largest) ? best : largest
end

# Whether the tile of `a` is no larger than an object of `object` bytes, or
# whole steps of one of its dimensions in such objects: a transfer moves it as
# those (see `access_parts`).
function whole_steps(a::TileAccess, object::Int)
    bytes = tile_bytes(a)
    bytes <= object && return true
    bytes % object == 0 || return false
    X = object ÷ sizeof(a.eltype)
    return any(eachindex(a.shape)) do e
        below = prod(a.shape[1:(e - 1)]; init = 1)
        X % below == 0 && X ÷ below <= a.shape[e] && a.shape[e] % (X ÷ below) == 0
    end
end

"""
    out_object_bytes(stores, T) -> Int

The bytes of an object of the stream of results, which carries `T`, for the
tile stores `stores`: those of the largest tile, or a part of it that fewer
tiles are padded to, counted by the loops they are in. A tile smaller than an
object is sent with a filler, and the sequence then moves the tiles of a loop
one transfer each, where tiles of whole objects are one transfer.

An object is no smaller than the smallest tile, and a larger tile is whole
steps of one of its dimensions in objects, as a transfer moves it (see
`access_parts`). A tile of another element type than `T` is one object (see
[`core_plan`](@ref)).
"""
function out_object_bytes(stores::Vector{TileAccess}, ::Type{T}) where {T}
    sizes = map(tile_bytes, stores)
    largest = maximum(sizes)
    least = max(minimum(sizes), maximum((s for (a, s) in zip(stores, sizes) if a.eltype !== T); init = 64))
    padded(object) = sum((LOOP_TURNS^length(a.loops) for (a, s) in zip(stores, sizes) if s % object != 0); init = 0)
    best = largest
    for parts in (2, 4, 8, 16)
        object = largest ÷ parts
        (largest % parts == 0 && object % 64 == 0 && object >= least) || continue
        all(a -> whole_steps(a, object), stores) || continue
        padded(object) < padded(best) && (best = object)
    end
    return best
end

"""
    design_streams(kernels) -> CoreStreams

The streams of a core of a design that runs `kernels`: each carries the
elements of the tiles that the kernels move on it, in objects as large as the
largest of those tiles, or a part of it on the shared stream (see
`shared_object_bytes`) and the stream of results (see
[`out_object_bytes`](@ref)). A stream has the narrowest element type of the tiles
that are loaded on it, or stored for the stream of results; a tile of another
type moves as its bits (see [`core_plan`](@ref)).
"""
function design_streams(kernels::Vector{TileKernel})
    eltypes, bytes = Vector{Any}(nothing, 3), zeros(Int, 3)
    accesses = TileAccess[a for kernel in kernels for a in kernel.accesses]
    # The first of the narrowest tiles of a stream gives it its element type.
    for a in accesses
        slot = access_slot(a)
        T = stored_type(a.eltype)
        (eltypes[slot] === nothing || sizeof(T) < sizeof(eltypes[slot])) && (eltypes[slot] = T)
        bytes[slot] = max(bytes[slot], tile_bytes(a))
    end
    shared = filter(a -> access_slot(a) == SHARED_STREAM, accesses)
    isempty(shared) || (
        bytes[SHARED_STREAM] = shared_object_bytes(
            map(tile_bytes, shared), map(a -> length(a.loops), shared); fits = object -> all(a -> whole_steps(a, object), shared),
        )
    )
    stores = filter(a -> access_slot(a) == OUT_STREAM, accesses)
    isempty(stores) || (bytes[OUT_STREAM] = out_object_bytes(stores, eltypes[OUT_STREAM]))
    chunks = Int[eltypes[slot] === nothing ? 0 : cld(bytes[slot], sizeof(eltypes[slot])) for slot in 1:3]
    # A stream that no kernel uses still carries objects: the header of a stage
    # arrives on a core's own.
    for slot in 1:3
        eltypes[slot] === nothing && (eltypes[slot] = Int32; chunks[slot] = 16)
    end
    return CoreStreams(Tuple(eltypes), Tuple(chunks))
end

"""
    fitted_plans(kernels) -> Union{Vector{CorePlan}, Unfit}

The plans of the cores of a design that runs `kernels`, with their streams (see
[`design_streams`](@ref)), or why streams do not carry the tiles of all of them.
The tiles of products of `Int8` are in strips of 8 rows where the code of all
kernels takes them so (see `strip_uses`), with the results in strips too, or put
in columns by the function of a stage.
"""
function fitted_plans(kernels::Vector{TileKernel})
    streams = design_streams(kernels)
    for kernel in kernels
        problem = stream_problem(kernel, streams)
        problem === nothing || return Unfit(problem)
    end
    for results in (true, false)
        strips = strip_streams(kernels, streams; results)
        strips === nothing && continue
        plans = Union{Nothing, CorePlan}[core_plan(kernel, strips) for kernel in kernels]
        any(isnothing, plans) || return CorePlan[plans...]
    end
    any(kernel -> has_rounded_product(kernel.ir), kernels) && return Unfit(
        "a core computes `nt.muladd_rounded` with its tiles in strips of 8 rows only, and another use of one of them, or its \
        size, does not allow that. Load the factors whole and use them in products of the same sizes only, and use the sums in \
        products and in broadcasts such as `shift_round_saturate.(Int8, c, 4)`"
    )
    return CorePlan[core_plan(kernel, streams) for kernel in kernels]
end
core_plans(kernels::Vector{TileKernel}) = or_throw(fitted_plans(kernels))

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

# The compiled designs, by the `id`s of their kernels: made with `once!`.
const TILE_DESIGNS = session_cache(Any, CompiledTileDesign)

kernel_identity(kernel::TileKernel) = kernel.id

# Kernels that differ from another one in the indices of their tiles only, which the cores do not
# compute (see `same_core_code`): the identities of both. A design that runs the other one runs
# these.
const SAME_PROGRAM = session_cache(UInt, UInt; lock = TILE_KERNELS_LOCK)

# Whether two kernels are the same code but for the indices of their loads and stores, which are
# the host's to compute. Changes the IR of both.
function same_core_code(a::TileKernel, b::TileKernel)
    for ir in (a.ir, b.ir)
        uses = RegionIR.Use[]
        RegionIR.walk(ir) do op
            append!(uses, Iterators.filter(u -> is_index_use(ir, u), (RegionIR.Use(op, i) for i in eachindex(collect(RegionIR.operands(ir, op))))))
        end
        foreach(u -> RegionIR.setoperand!(ir, u, RegionIR.Literal(1)), uses)
        RegionIR.dce!(ir)
        # What the tiles are is in the type of an argument that nothing uses.
        for v in RegionIR.arguments(ir, RegionIR.ROOT)
            isempty(RegionIR.uses(ir, v)) && RegionIR.settype!(ir, v, Nothing)
        end
    end
    return RegionIR.isequivalent(a.ir, b.ir)
end

"""
    compiled_tile_design(kernels; options, held = 1, kept = false, borders = NO_BORDERS) -> CompiledTileDesign

The design that runs `kernels` (analyzed tile kernels) with the
[`TileOptions`](@ref) given, compiled, whose memory
tiles hold `held` tiles of a row (see [`launch_held`](@ref)), and, with `kept`, keep what the
cores of a column share (see [`launch_kept`](@ref)). They pad and cut the rows of `borders`
(see [`launch_borders`](@ref)). A design that does not fit a core is an error that names what
does not fit.
"""
function compiled_tile_design(kernels::Vector{TileKernel}; options::TileOptions, held::Int = 1, kept::Bool = false, borders = NO_BORDERS)
    return try
        built_tile_design(kernels; options, held, kept, borders, small = true)
    catch e
        divisions = e isa ToolFailure && occursin(LONG_DIVISION, e.message) ? unique!(reduce(vcat, map(long_divisions, kernels))) : String[]
        isempty(divisions) || throw(
            KernelError(
                "a core has no division of 64-bit integers, and one of those at $(join(divisions, ", ")) needs it. Divide \
                `Int32`s, as in `mod1(nt.bid(2), H % Int32)` for an integer argument `H`, or `cld(n, Int32(3))` for a literal"
            )
        )
        e isa Union{ProgramOverflow, StackShortfall} || rethrow()
        throw(unfit_error(kernels, e))
    end
end

# What the tools say of a division of 64-bit integers: the routine for it that the toolchain lacks, or the
# product of 128 bits that one by a constant becomes. Many need neither, such as those by 4 and of small loop
# counters, which only the core compiler knows.
const LONG_DIVISION = r"undefined symbol: __u?divmoddi4|unable to legalize instruction: .*\(s128\) = G_MUL"

# The lines of the divisions of 64-bit integers that the cores compute for `kernel`.
function long_divisions(kernel::TileKernel)
    ir, lines = kernel.ir, String[]
    indices = index_only_ops(ir)
    skipped = union(indices, last(launch_values(ir, indices)))
    RegionIR.walk(ir) do op
        (op in skipped || !(called(ir, op) in INTEGER_DIVISIONS)) && return
        any(v -> RegionIR.type(ir, v) in (Int64, UInt64), RegionIR.results(ir, op)) && push!(lines, kernel_line(ir, op))
    end
    return lines
end
const INTEGER_DIVISIONS = (
    Base.sdiv_int, Base.srem_int, Base.udiv_int, Base.urem_int,
    Base.checked_sdiv_int, Base.checked_srem_int, Base.checked_udiv_int, Base.checked_urem_int,
)

# The error that says what of `kernels` does not fit a core, where a build of them threw `e`.
function unfit_error(kernels::Vector{TileKernel}, e)
    code = string("the code of the tile kernels ", join(("`$(k.f)`" for k in kernels), ", "))
    e isa ProgramOverflow && return KernelError("$code does not fit the program memory of a core: $(sprint(showerror, e))")
    return KernelError("$code needs $(e.needed) bytes of stack, and the tiles of a core leave it $(e.given). Use smaller tiles")
end

# The design of `compiled_tile_design`, with the `ProgramOverflow` or the
# `StackShortfall` of a build that does not fit a core as it is thrown, over
# rows if `rows` (see `over_rows`), on the columns of `options`. With `small`, code
# that does not fit is made smaller, and slower, before that is thrown.
function built_tile_design(
        kernels::Vector{TileKernel}; options::TileOptions, rows::Bool = over_rows(kernels, options), held::Int = 1, kept::Bool = false,
        borders = NO_BORDERS, small::Bool = false,
    )
    key = (map(kernel_identity, kernels)..., rows, kept, borders, held, options.columns, small)
    # A build takes `aiecc` a while: only the tasks that ask for this design wait for it.
    return once!(TILE_DESIGNS, key) do
        design, compiled = fitting_design(compiled_design, kernels, small; rows, held, kept, borders, options)
        CompiledTileDesign(
            design, compiled, shim_columns(compiled.checkpoint.design),
            Dict{UInt, Int}(kernel_identity(k) => i for (i, k) in enumerate(kernels)),
            Dict{Any, Any}(), ReentrantLock(),
        )
    end
end

# The design of `kernels` and its build, `build(design; flags)`. Where the code does
# not fit a core, it is built again with the loops of all kernels as they are (without the `unroll`
# of `nt.@compiler_options`), and then, with `small`, with all of it as small as the compiler makes it, which
# is slower still.
function fitting_design(
        build, kernels::Vector{TileKernel}, small::Bool; rows::Bool, held::Int, kept::Bool, borders = NO_BORDERS, options::TileOptions,
    )
    return fitting_build(small, any(k -> k.options.unroll, kernels)) do unroll, flags
        design = TileDesign(core_plans(unroll ? kernels : map(without_options, kernels)); rows, held, kept, borders, cols = options.columns)
        design, build(design; flags)
    end
end

# What `build(unroll, flags)` returns for the first of these that fits a core: the code as it
# is (with unrolled loops if `unroll`), the code without unrolled loops, and with `small` that
# with `SMALL_CODE_FLAGS`. A core is short of program memory or of stack: unrolled loops are
# more code and hold more values, so the second build is tried after either, and the flags only
# for code that is too long.
# A build that does not fit is kept as such (see `compile`), so only the first launch of a
# design, in the first process, tries the ones before the one that fits.
function fitting_build(build, small::Bool, unroll::Bool)
    try
        return build(unroll, String[])
    catch e
        e isa Union{ProgramOverflow, StackShortfall} || rethrow()
        (unroll || (small && e isa ProgramOverflow)) || rethrow()
    end
    if unroll
        try
            return build(false, String[])
        catch e
            e isa Union{ProgramOverflow, StackShortfall} || rethrow()
            # The stack of the code as the kernel has it is what the caller makes other tiles for.
            (small && e isa ProgramOverflow) || rethrow()
        end
    end
    return build(false, SMALL_CODE_FLAGS)
end

# What has the compiler of the cores' code prefer less of it: 14% less for a shared
# design of five kernels.
const SMALL_CODE_FLAGS = ["--Xopt=-force-attribute=minsize", "--Xopt=-force-attribute=optsize"]

# The build of `design` with the options of `compile`. Its program says which stack its cores have (see `fitting_stack`).
compiled_design(design::TileDesign; options...) =
    fitting_stack(stack -> compile(canonical_program(design; stack); checkpoint = true, options...), design)

# What `build(stack)` returns for a stack of one bank of memory or, if the code needs more, for all that the
# buffers of `design` leave.
function fitting_stack(build, design::TileDesign)
    try
        return build(bank_stack(design))
    catch e
        (e isa StackShortfall && design.most_stack > bank_stack(design)) || rethrow()
    end
    return build(design.most_stack)
end

# What a launch is made of that does not change from one run to the next.
struct TileLaunch
    sequence::Sequence
    header::NPUArray
    floats::Vector{Vector{Int}} # for every `Float32` argument of a stage, in order, the words of the header it is in
    copied::Vector{Union{Nothing, Dims}} # for every host buffer, the memory of its padded copy or `nothing` if the array itself is used
    copies::Vector{Union{Nothing, NPUArray}} # those copies, each made for the first launch that needs it
    loads_padding::Vector{Bool} # whether the padding of the array or its copy is loaded as it was before the launch
    stores_padding::Vector{Bool} # whether a store reaches that padding
    stores::Vector{Bool}        # whether a stage stores into the buffer
    loads::Vector{Bool}         # whether the launch needs what the array holds before it
    needed::Vector{Any}         # for every host buffer, the size that holds all tiles whole
    padding::Vector{Symbol}     # and the padding mode of its loads
    lock::ReentrantLock         # held while a launch is submitted: the header and the padded arrays are this one's
end

# The values of the integer arguments of `call`, in order.
integer_values(call::TileCall) = Int[Int(a) for a in call.args if a isa Integer]
# The `Float32` arguments of `calls`, stage by stage in order.
float_values(calls::Vector{TileCall}) = Float32[a for call in calls for a in call.args if a isa Float32]
array_arguments(call::TileCall) = NPUArray[a for a in call.args if a isa NPUArray]

"""
    TileStage

A stage of a launch: the analyzed `kernel`, its `grid`, the values of its
integer arguments in order, and which of the arrays of the launch its array
arguments are. It is what a launch is made from, whichever front end the stage
comes from: a [`TileCall`](@ref), or a stage of `@fuse`.
"""
struct TileStage
    kernel::TileKernel
    grid::Dims
    integers::Vector{Int}
    arrays::Vector{Int}
end

TileStage(kernel::TileKernel, call::TileCall, arrays::Vector{NPUArray}) = TileStage(
    kernel, call.grid, integer_values(call), Int[findfirst(b -> same_place(b, a), arrays) for a in array_arguments(call)],
)

# The arrays of the launch of `calls`, each a host buffer: an array and its `reshape` to the size it
# has are one.
function launch_arrays(calls::Vector{TileCall})
    # One typed key an array: this is on the way of every launch.
    arrays, keys, partly = NPUArray[], NTuple{2, UInt}[], false
    for call in calls, a in call.args
        (a isa NPUArray && !any(b -> b === a, arrays)) || continue
        key, known = buffer_key(a)::NTuple{2, UInt}, false
        for (b, k) in zip(arrays, keys)
            k == key ? (known |= same_place(b, a)) : (partly |= overlap(k, key))
        end
        known || (push!(arrays, a); push!(keys, key))
    end
    partly && check_stores(calls, keys)
    return arrays
end

# Fail if one of `calls` stores into memory that another array of the launch has in part. `keys` are
# those of the arrays. Arrays that are only loaded may overlap in any way.
function check_stores(calls::Vector{TileCall}, keys)
    for call in calls
        kernel, given = analyzed(call), array_arguments(call)
        for a in kernel.accesses
            a.kind === :store || continue
            key = buffer_key(given[findfirst(==(a.arg), kernel.arrays)])
            foreach(k -> check_apart(k, key), keys)
        end
    end
    return nothing
end

# The first of `arrays` with the memory of each: arrays of one buffer with other sizes or
# element types are arrays of their own to a launch, but what is stored into one is in the others.
memory_of(arrays::Vector{<:NPUArray}) = Int[findfirst(b -> same_buffer(b, a), arrays) for a in arrays]

# What a launch depends on of an argument of a call: an array's place among the
# arrays of the launch, its element type, its size and memory, and the first of those
# arrays that has its buffer, which the kernel of a call depends on (see
# `analyzed`); an integer; and whatever else is part of the type of the kernel.
argument_mark(a::NPUArray, arrays::Vector{NPUArray}) =
    (findfirst(b -> same_place(b, a), arrays)::Int, eltype(a), size(a), memory_layout(a), findfirst(b -> same_buffer(b, a), arrays)::Int)
argument_mark(a::Integer, ::Vector{NPUArray}) = Int(a)
# A launch is the same for every value of a `Float32` argument.
argument_mark(::Float32, ::Vector{NPUArray}) = Float32
argument_mark(@nospecialize(a), ::Vector{NPUArray}) = a

# Whether `mark` is that of argument `a`: `argument_mark(a, arrays)` without
# making it.
same_mark(mark::Tuple{Int, DataType, Dims, Any, Int}, a::NPUArray, arrays::Vector{NPUArray}) =
    mark[2] === eltype(a) && mark[3] == size(a) && mark[4] == memory_layout(a) && mark[1] <= length(arrays) &&
    same_place(arrays[mark[1]], a) && findfirst(b -> same_buffer(b, a), arrays) == mark[5]
same_mark(mark::Int, a::Integer, ::Vector{NPUArray}) = mark == a
same_mark(mark::Type{Float32}, a::Float32, ::Vector{NPUArray}) = true
same_mark(@nospecialize(mark), @nospecialize(a), ::Vector{NPUArray}) = !(a isa Union{NPUArray, Integer, Float32}) && mark === a

# What runs some stages of a program as a `launch`: which of the program's arrays and of its
# `Float32` arguments are the launch's.
struct LaunchedStages
    launch::TileLaunch
    arrays::Vector{Int}
    floats::UnitRange{Int}
end

# A program that was launched, and what its launches were made for: the design that was asked
# for, and the function, grid and argument marks of each call. `kernels` are
# the `id`s of the kernels that the functions were in the world age `world`,
# the last one the launch was found to be of. The design of a launch and its
# sequence depend on the `options`.
mutable struct MadeLaunch
    const design::Union{Nothing, CompiledTileDesign}
    const calls::Vector{Tuple{Any, Dims, Vector{Any}}}
    const kernels::Vector{UInt}
    const launches::Vector{LaunchedStages}
    const options::TileOptions
    @atomic world::UInt
end

# The programs launched, by `launch_hash`.
const MADE_LAUNCHES = session_cache(UInt, Vector{MadeLaunch})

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

function is_launch_of(made::MadeLaunch, calls::Vector{TileCall}, arrays::Vector{NPUArray}, design, options::TileOptions)
    made.design === design && made.options === options && length(made.calls) == length(calls) || return false
    for ((f, grid, marks), call) in zip(made.calls, calls)
        f === call.f && grid == call.grid && length(marks) == length(call.args) || return false
        for (mark, a) in zip(marks, call.args)
            same_mark(mark, a, arrays) || return false
        end
    end
    return true
end

"""
    launch_tiles(calls; design = nothing, options = TileOptions())

Run `calls` (a vector of [`TileCall`](@ref)) as the stages of one launch, on
the design made for their kernels or on `design`, which must have them, with the
[`TileOptions`](@ref) given. Where a stage loads padding that an earlier one
stores into, they are several launches on that design (see `launch_ranges`).
The instruction sequence of a launch is made once for its kernels, grids,
integers, and sizes and types of arrays.
"""
function launch_tiles(calls::Vector{TileCall}; design::Union{Nothing, CompiledTileDesign} = nothing, options::TileOptions = TileOptions())
    isempty(calls) && return nothing
    arrays = launch_arrays(calls)
    key = launch_hash(calls)
    world = Base.get_world_counter()
    made = @lock MADE_LAUNCHES begin
        known = get(MADE_LAUNCHES, key, nothing)
        index = known === nothing ? nothing : findfirst(m -> is_launch_of(m, calls, arrays, design, options), known)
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
                ids, launched_ranges(TileStage[TileStage(k, c, arrays) for (k, c) in zip(kernels, calls)], arrays, design, options), options, world,
            )
            @lock MADE_LAUNCHES begin
                known = get!(() -> MadeLaunch[], MADE_LAUNCHES, key)
                stale === nothing || filter!(m -> m !== stale, known)
                push!(known, made)
            end
        end
    end
    dry, floats = SCOPE[].instead, float_values(calls)
    for part in made.launches
        given = length(part.arrays) == length(arrays) ? arrays : arrays[part.arrays]
        dry isa DryRun{MemoryNeed} ? record_needs!(dry, part.launch, given) : run_launch(part.launch, given, floats[part.floats])
    end
    return nothing
end

# Some stages of a program on `arrays` with the arrays they use alone, and which those are.
function stages_alone(stages::Vector{TileStage}, arrays)
    used = filter(b -> any(s -> b in s.arrays, stages), eachindex(arrays))
    return TileStage[TileStage(s.kernel, s.grid, s.integers, Int[findfirst(==(b), used) for b in s.arrays]) for s in stages], used
end

# The launches that run `stages` on `arrays` (see `launch_ranges`), on `design` or on one made for all
# of their kernels, so that the NPU is configured once.
function launched_ranges(stages::Vector{TileStage}, arrays::Vector{NPUArray}, design::Union{Nothing, CompiledTileDesign}, options::TileOptions)
    ranges = launch_ranges(stages, arrays, design === nothing ? stages_borders(stages, arrays, options) : design.design.borders)
    design === nothing && length(ranges) > 1 && (design = launch_design(stages, arrays, options))
    floats(range) = sum(s -> count(==(Float32), s.kernel.argtypes.parameters), stages[range]; init = 0)
    return map(ranges) do range
        own, used = stages_alone(stages[range], arrays)
        before = floats(1:(first(range) - 1))
        LaunchedStages(new_launch(own, arrays[used], design; options), used, before .+ (1:floats(range)))
    end
end

# Empty the table of the compiled tile designs, and return those that were in it.
take_tile_designs!() = @lock TILE_DESIGNS begin
    designs = values(TILE_DESIGNS)
    empty!(TILE_DESIGNS)
    designs
end

# Release a design that is out of the table, and what was made on it.
function close_tile_design!(design::CompiledTileDesign)
    @lock design.lock empty!(design.sequences)
    return close_design!(design.compiled)
end

# The launch of `stages` on `arrays`, on `design` or on the design made for
# their kernels. `whole_stores` says that a stage that stores into an array
# and does not load from it stores all of it, so that no later stage loads
# what the array held before the launch.
function new_launch(
        stages::Vector{TileStage}, arrays::Vector{NPUArray}, design::Union{Nothing, CompiledTileDesign};
        options::TileOptions, whole_stores::Bool = false,
    )
    length(arrays) < TILE_BUFFERS || throw(
        KernelError(
            "this launch has $(length(arrays)) arrays, and a launch has $(TILE_BUFFERS - 1) host buffers besides \
            its header: $(join(("`$(s.kernel.f)` $(length(s.arrays))" for s in stages), ", ")). Make two \
            launches of it"
        )
    )
    design === nothing && (design = launch_design(stages, arrays, options))
    kinds = stage_kinds(design, stages)
    key = launch_key(stages, arrays, whole_stores)
    return @lock design.lock get!(() -> make_launch(design, kinds, stages, arrays; whole_stores), design.sequences, key)
end

# What the launch of `stages` on `arrays` is kept under by its design. Two kernels of one kind may load
# and store other tiles (see `SAME_PROGRAM`), so the kernels tell launches apart and not their kinds. The
# options chose the design, and its sequences depend on nothing else of them.
launch_key(stages::Vector{TileStage}, arrays::Vector{NPUArray}, whole_stores::Bool) =
    (map(s -> kernel_identity(s.kernel), stages), stages_key(stages, arrays), whole_stores)

# What tells apart two launches of the same kernels on `arrays` of the same
# kinds: the tiles of each stage, its integers, among them the number of its
# function in a kernel that has several, and which arrays are whose and which share memory.
stages_key(stages::Vector{TileStage}, arrays::Vector{NPUArray}) = (
    map(s -> s.grid, stages), map(s -> s.integers, stages), map(s -> s.arrays, stages),
    map(size, arrays), map(memory_layout, arrays), map(eltype, arrays), memory_of(arrays),
)

# The design made for the kernels of a launch of `stages` on `arrays`.
function launch_design(stages::Vector{TileStage}, arrays::Vector{NPUArray}, options::TileOptions)
    kernels = unique(kernel_identity, TileKernel[s.kernel for s in stages])
    return compiled_tile_design(kernels; options, stages_memory(kernels, stages, arrays, options)...)
end

# The plan of each of `stages` by itself, on arrays of the sizes of `arrays`.
function plain_plans(stages::Vector{TileStage}, arrays)
    memory = memory_of(arrays)
    return LaunchPlan[
        plan_launch(
            stage.kernel; sizes = [size(arrays[b]) for b in stage.arrays], stage.grid, stage.integers,
            reach = grid_reach(stage.grid, in_place(stage, memory)),
        ) for stage in stages
    ]
end

# The `borders` of the design that is made for `stages` on `arrays`.
function stages_borders(stages::Vector{TileStage}, arrays, options::TileOptions)
    kernels = unique(kernel_identity, TileKernel[s.kernel for s in stages])
    asks_borders(kernels, options) || return NO_BORDERS
    return launch_borders(kernels, plain_plans(stages, arrays), map(stage_buffers, stages), arrays, options)
end

# What the memory tiles hold of a row, whether they keep what a column shares, and the rows that they
# pad or cut, for `stages` on `arrays`: the keywords `held`, `kept` and `borders` of a design.
function stages_memory(kernels::Vector{TileKernel}, stages::Vector{TileStage}, arrays, options::TileOptions)
    held, borders = launch_held(kernels, plain_plans(stages, arrays), options), stages_borders(stages, arrays, options)
    keeps_shared(kernels, options) || return (; held, borders, kept = false)
    (; plans, buffers, padded) = launch_memory(stages, arrays, borders)
    launched = StageLaunch[
        StageLaunch(1, plan, of, Dict{Int, Int}(arg => 0 for arg in keys(of))) for (plan, of) in zip(plans, buffers)
    ]
    return (; held, borders, kept = launch_kept(kernels, launched, Int[prod(dims) for dims in padded], held, options))
end

# The kind that the kernel of each of `stages` is in `design`.
function stage_kinds(design::CompiledTileDesign, stages::Vector{TileStage})
    return map(stages) do stage
        id = kernel_identity(stage.kernel)
        get(design.kinds, get(SAME_PROGRAM, id, id)) do
            throw(KernelError("the design of this launch was not made for the tile kernel `$(stage.kernel.f)` with these argument types"))
        end
    end
end

# The plans of `stages` on arrays of `sizes`, and the size every array needs to hold all tiles
# whole, at least that of `least`, but for the rows that memory tiles pad or cut on a design with
# `borders`; `buffers` has the array of each argument of each stage, and `memory` says which arrays
# share memory. A stage sees an array as padded as any stage needs it, so they are planned until the
# sizes settle.
function padded_plans(stages::Vector{TileStage}, buffers::Vector{Dict{Int, Int}}, sizes::Vector, memory, borders, least::Vector = sizes)
    padded = Any[least...]
    while true
        plans = LaunchPlan[]
        for (stage, of) in zip(stages, buffers)
            plan = plan_launch(
                stage.kernel; sizes = [sizes[of[arg]] for arg in stage.kernel.arrays], stage.grid, stage.integers,
                reach = grid_reach(stage.grid, in_place(stage, memory)), buffers = [padded[of[arg]] for arg in stage.kernel.arrays],
            )
            push!(plans, bordered_plan(plan, borders))
        end
        settled = true
        for (planned, of) in zip(plans, buffers), m in planned.mappings
            b = of[m.access.arg]
            padded[b] == max.(padded[b], m.padded) || (settled = false)
            padded[b] = max.(padded[b], m.padded)
        end
        settled && return plans, padded
    end
    return error("unreachable")
end

# What the loads of each array of a launch say it is padded with: one mode for a launch, since
# an array is padded once for it.
function loaded_padding(stages::Vector{TileStage}, buffers::Vector{Dict{Int, Int}}, arrays)
    padding = fill(:Undetermined, length(arrays))
    for (stage, of) in zip(stages, buffers), access in stage.kernel.accesses
        b, mode = of[access.arg], access.padding
        mode === :Undetermined && continue
        padding[b] in (:Undetermined, mode) || throw(
            KernelError(
                "the loads of an array of this launch have the padding modes `$(padding[b])` and `$mode`, the \
                second at $(access.line): the host pads an array once for a launch, so its loads have one mode"
            )
        )
        padding[b] = mode
    end
    return padding
end

# Whether a launch uses `a` itself and no copy, where its tiles need memory of the size `needed` and its
# loads have the padding `mode`.
is_direct(a::NPUArray, needed::Dims, mode::Symbol) = needed == size(a) ||
    (has_padding(a) && all(needed .<= memory_size(a)) && (mode === :Undetermined || mode === Symbol(a.padding)))

# The plans of `stages` on `arrays`, which array each argument of a stage is (`buffers`), and for every
# array: the padding mode of its loads (`padding`), the size that holds all tiles whole (`needed`), the
# size of the memory that the launch uses (`padded`), and whether that is the array itself and not a
# padded copy (`direct`). On a design with `borders` that is all as the host sees it, whose tiles
# there end with the rows of the array.
function launch_memory(stages::Vector{TileStage}, arrays, borders)
    buffers = map(stage_buffers, stages)
    padding, sizes, memory = loaded_padding(stages, buffers, arrays), map(size, arrays), memory_of(arrays)
    plans, needed = padded_plans(stages, buffers, sizes, memory, borders)
    padded = needed
    direct = Bool[is_direct(a, needed[b], padding[b]) for (b, a) in enumerate(arrays)]
    if any(b -> direct[b] && has_padding(arrays[b]), eachindex(arrays))
        # The elements of these are as far apart as their memory has them.
        plans, padded = padded_plans(stages, buffers, sizes, memory, borders, Any[d ? memory_size(a) : size(a) for (d, a) in zip(direct, arrays)])
    end
    return (; plans, buffers, padding, needed, padded, direct)
end

# The size of the array of `m` that its farthest tiles would need.
tiles_end(m::TileMapping) = min.(m.farthest, m.last) .+ m.access.shape

# The same of the tiles of the points that the grid of `plan` has: what is computed at the others, for
# which tiles are moved too (see `grid_reach`), is no element of an array.
function grid_tiles_end(plan::LaunchPlan, m::TileMapping)
    a = m.access
    beyond = map(a.index, a.step) do i, step
        step * sum(c * (plan.reach[v.axis] - plan.grid[v.axis]) for (v, c) in i.terms if v isa GridAxis && c > 0; init = 0)
    end
    return min.(m.farthest .- beyond, m.last) .+ a.shape
end

"""
    needed_padding(f, kernel::TileKernel, arg::Int) -> collection of dimensions

The dimensions along which the elements that `kernel`, written as the function
`f`, stores depend on what its tiles of the array argument `arg` hold past the
end of the array. All of them unless there is a method for `f`: the kernels of
`@fuse` name a padding mode for arrays whose padding does not matter to them.
"""
needed_padding(@nospecialize(f), kernel::TileKernel, arg::Int) = 1:ndims(kernel.argtypes.parameters[arg])

"""
    stores_zeros(f, kernel::TileKernel) -> Bool

Whether `kernel`, written as the function `f`, stores zeros in the rows past the end
of its result. A later stage that loads them then needs no launch of its own (see
`padding_reloads`). The products of `@fuse` do so for a result of `BFloat16` with weights
that are stored with rows of zeros. A result of `Float32` and a softmax keep what their
function gives there.
"""
stores_zeros(@nospecialize(f), kernel::TileKernel) = false

"""
    padding_reloads(plans, buffers, memory) -> Vector

Where the stages of `plans` cannot be one launch, as one loads the padding of an
array after an earlier one has stored there: the host pads arrays between
launches only. Rows that the earlier one stored zeros in are not such padding
(see `stores_zeros`). For each such stage: `(; stage, earlier, load)`, with the number
of the stage that stores and the [`TileMapping`](@ref) of the load. The search
starts over at each, as if it were the first stage of a launch. `buffers` and
`memory` are those of `padded_plans`.
"""
function padding_reloads(plans, buffers::Vector{Dict{Int, Int}}, memory)
    # By memory: the stage that stored past the end of an array, the array, and up to where.
    stored = Dict{Int, Tuple{Int, Int, Vector{Int}}}()
    found = @NamedTuple{stage::Int, earlier::Int, load::TileMapping}[]
    for (s, (plan, of)) in enumerate(zip(plans, buffers))
        reaches(kind) = ((m, of[m.access.arg]) for m in plan.mappings if m.access.kind === kind && haskey(of, m.access.arg) && any(tiles_end(m) .> m.dims))
        for (m, b) in reaches(:load)
            m.access.padding === :Undetermined && continue
            earlier, c, ends = get(stored, memory[b], (0, b, collect(m.dims)))
            earlier > 0 || continue
            needed = needed_padding(written_kernel(plan.kernel.f), plan.kernel, m.access.arg)
            any(d -> grid_tiles_end(plan, m)[d] > m.dims[d] && (b != c || ends[d] > m.dims[d]), needed) || continue
            push!(found, (; stage = s, earlier, load = m))
            empty!(stored)
        end
        zero_rows = stores_zeros(written_kernel(plan.kernel.f), plan.kernel)
        for (m, b) in reaches(:store)
            _, c, ends = get(stored, memory[b], (0, b, collect(m.dims)))
            reached = tiles_end(m)
            # Rows of zeros are what a later stage loads there with the padding mode `Zero`. Only
            # products store them, and no stage of a launch of theirs loads with another mode
            # that says what the padding is.
            zero_rows && (reached[1] = m.dims[1])
            stored[memory[b]] = (s, b, b == c ? max.(ends, reached) : reached)
        end
    end
    return found
end

# `found` of `padding_reloads` in words, for `plans`.
function reload_reason(plans, found)
    earlier, a = plans[found.earlier].kernel.f, found.load.access
    return "the load at $(a.line) in stage $(found.stage), `$(plans[found.stage].kernel.f)`, is of an array of $(join(found.load.dims, "x")) and \
    reaches past its end, where it is to find the padding `$(a.padding)`, and stage $(found.earlier), `$earlier`, stores there"
end

# The plans of `stages` and their `padding_reloads`.
function stage_reloads(stages::Vector{TileStage}, arrays, borders)
    (; plans, buffers) = launch_memory(stages, arrays, borders)
    return plans, padding_reloads(plans, buffers, memory_of(arrays))
end

# The stages of each launch that `stages` run as: all of them, unless one loads padding that an
# earlier one stores into (see `padding_reloads`), which the host then fills between the two. `borders`
# are those of their design.
function launch_ranges(stages::Vector{TileStage}, arrays, borders)
    length(stages) == 1 && return [1:1]
    starts = Int[1; map(f -> f.stage, last(stage_reloads(stages, arrays, borders)))]
    return UnitRange{Int}[first:(next - 1) for (first, next) in zip(starts, [starts[2:end]; length(stages) + 1])]
end

# The array of a launch that each array argument of `stage` is.
stage_buffers(stage::TileStage) = Dict{Int, Int}(arg => b for (arg, b) in zip(stage.kernel.arrays, stage.arrays))

# Whether `stage` loads from memory that it stores into, for arrays that share memory as `memory` says.
in_place(stage::TileStage, memory) = in_place(stage.kernel, Dict{Int, Int}(arg => memory[b] for (arg, b) in stage_buffers(stage)))

# Why a launch copies `a`, whose tiles need memory of the size `needed` with the padding `mode`.
function copy_reason(a::NPUArray, needed, mode::Symbol)
    all(needed .<= memory_size(a)) &&
        return "its loads have the padding mode `$mode`, and the padding of its memory is `$(a.padding)`"
    return "its tiles need memory of $(join(needed, "x")), and it has $(join(memory_size(a), "x")) (see `IRON.prepare`)"
end

# Which of its `arrays` a launch copies, and why, for its `memory` (see `launch_memory`).
launch_copies(memory, arrays) =
    Pair{Int, String}[b => copy_reason(a, memory.needed[b], memory.padding[b]) for (b, a) in enumerate(arrays) if !memory.direct[b]]

# The program of the launch of `stages` on `design`, and what its host buffers
# are: see `make_launch`.
function launch_parts(design::CompiledTileDesign, kinds, stages::Vector{TileStage}, arrays; whole_stores::Bool = false)
    memory = memory_of(arrays)
    (; plans, buffers, padding, needed, padded, direct) = launch_memory(stages, arrays, design.design.borders)
    reloads = padding_reloads(plans, buffers, memory)
    isempty(reloads) || throw(
        KernelError(
            "$(reload_reason(plans, first(reloads))). The host pads arrays between launches only: make the two stages launches of \
            their own, take tiles that divide the size of the array, or load with `nt.PaddingMode.Undetermined`"
        )
    )
    for (planned, of) in zip(plans, buffers), m in planned.mappings
        (m.access.kind === :store && has_overlap(m)) || continue
        loaded = findfirst(a -> a.kind === :load && memory[of[a.arg]] == memory[of[m.access.arg]], planned.kernel.accesses)
        loaded === nothing || throw(
            KernelError(
                "the store at $(m.access.line) has tiles that overlap, and the load at \
                $(planned.kernel.accesses[loaded].line) is of the same array: a tile could be loaded after its neighbor was \
                stored. Use `edge = :pad`, or store into another array"
            )
        )
    end
    # What the stages store into, and what they load that the arrays held
    # before the launch: not what an earlier stage stored all of.
    stores, loads = falses(length(arrays)), falses(length(arrays))
    # The same of what is past the ends of the arrays.
    stores_padding, loads_padding = falses(length(arrays)), falses(length(arrays))
    for (planned, of) in zip(plans, buffers)
        loaded = Set{Int}(of[m.access.arg] for m in planned.mappings if m.access.kind === :load)
        stored = Set{Int}(of[m.access.arg] for m in planned.mappings if m.access.kind === :store)
        for b in loaded
            (whole_stores && stores[b]) || (loads[b] = true)
        end
        foreach(b -> stores[b] = true, stored)
        for m in planned.mappings
            any(tiles_end(m) .> m.dims) || continue
            b = of[m.access.arg]
            m.access.kind === :store ? (stores_padding[b] = true) : (loads_padding[b] |= loads[b] && m.access.padding !== :Undetermined)
        end
    end
    check_copies(plans, buffers, memory, map(size, arrays), direct)
    if !whole_stores
        # All of a copy is copied back, so it first gets what its array holds unless a store covers that.
        covered = Set{Int}(of[m.access.arg] for (planned, of) in zip(plans, buffers) for m in planned.mappings if covers_array(planned, m))
        loads .|= stores .& .!direct .& .!in.(eachindex(arrays), (covered,))
    end
    launched = StageLaunch[
        StageLaunch(kind, planned, of, Dict{Int, Int}(arg => 0 for arg in keys(of)))
            for (kind, planned, of) in zip(kinds, plans, buffers)
    ]
    d = design.design
    d.held == 1 || all(planned -> holds_whole(planned, d.held), plans) || throw(
        KernelError("the memory tiles of the design of this launch hold $(d.held) tiles of a row at a time, and an array of it does not have whole objects of them")
    )
    H = d.streams.eltypes[OWN_STREAM]
    layout = header_layout(d, length(launched))
    lengths = fill(layout.length, TILE_BUFFERS)
    eltypes = fill!(Vector{Type}(undef, TILE_BUFFERS), H)
    for (b, a) in enumerate(arrays)
        lengths[b], eltypes[b] = prod(padded[b]), eltype(a)
    end
    # What the cores were built with, which is more than a bank where the code needs it.
    stack = first(design.compiled.program.runtime.workers).stack_size
    program = launch_program(d, launched, lengths, eltypes; stack, design.shims)
    return (; program, stages = launched, layout, needed, padded, direct, padding, stores, loads, stores_padding, loads_padding)
end

# Whether the store `m` of `plan` is into every element of its array. All cores run all accesses of a
# plan: one under a condition or in a loop that depends on `nt.bid(1)` is refused, and `m.runs` has what
# later axes change. So that is so if the index along every dimension takes all values from 1 to
# that of the last tile, and no two of them depend on one variable.
function covers_array(plan::LaunchPlan, m::TileMapping)
    a, used = m.access, IndexVariable[]
    a.kind === :store || return false
    length(m.runs) == 1 || return false     # its loops differ from iteration to iteration: not looked at
    return all(eachindex(a.shape)) do d
        first_tile, steps = a.index[d].constant, Tuple{Int, Int}[]
        for (v, c) in a.index[d].terms
            low, high = minmax((c .* variable_range(plan.values, only(m.runs), plan.grid, v))...)
            first_tile += low
            low == high || (push!(used, v); push!(steps, (abs(c), (high - low) ÷ abs(c))))
        end
        # How many tiles follow the first one without a gap.
        after = foldl((n, (c, count)) -> c <= n + 1 ? n + c * count : typemin(Int) ÷ 2, sort!(steps); init = 0)
        first_tile == 1 && after >= 0 && (after == 0 || a.step[d] <= a.shape[d]) && after * a.step[d] + a.shape[d] >= m.dims[d]
    end && allunique(used)
end

# Fail if a launch needs what it stores into one array in another of the same memory, and one of them
# is not used as it is (see `direct` of `launch_memory`), so that the cores have a copy of it. A stage that loads
# one and stores into the other gets by with a copy, as its points run in no order.
function check_copies(plans, buffers, memory, sizes, direct)
    function check(b, c)
        (b == c || memory[b] != memory[c] || (direct[b] && direct[c])) && return nothing
        throw(
            KernelError(
                "this launch stores into an array of $(join(sizes[b], " x ")) and also uses an array of $(join(sizes[c], " x ")) of \
                the same memory, and the host would pad a copy of one of them. Use an array with memory of its own"
            )
        )
    end
    stored = Int[]
    for (planned, of) in zip(plans, buffers)
        used(kind) = Int[of[m.access.arg] for m in planned.mappings if m.access.kind === kind]
        # What earlier stages stored, and then what they and this one store.
        foreach(b -> foreach(c -> check(b, c), used(:load)), stored)
        append!(stored, used(:store))
        foreach(b -> foreach(c -> check(b, c), stored), stored)
    end
    return nothing
end

function make_launch(design::CompiledTileDesign, kinds, stages::Vector{TileStage}, arrays; whole_stores::Bool = false)
    parts = launch_parts(design, kinds, stages, arrays; whole_stores)
    d = design.design
    H = d.streams.eltypes[OWN_STREAM]
    sequence = instructions(design.compiled, parts.program)
    words, floats = header_words(d, parts.stages)
    header = NPUArray(collect(reinterpret(H, words))[1:parts.layout.length])
    return TileLaunch(
        sequence, header, reduce(vcat, floats; init = Vector{Int}[]),
        [direct ? nothing : padded for (direct, padded) in zip(parts.direct, parts.padded)], fill(nothing, length(arrays)),
        parts.loads_padding, parts.stores_padding, parts.stores, parts.loads, parts.needed, parts.padding, ReentrantLock(),
    )
end

# The array that `launch` uses for its array `b`, `a`: that itself, or a copy with memory for whole
# tiles, which no unfinished launch uses.
function used_array!(launch::TileLaunch, b::Int, a::NPUArray)
    launch.copied[b] === nothing && return a
    copy = launch.copies[b]
    copy === nothing || return rotate!(copy)
    mode = launch.padding[b] === :Undetermined ? PaddingMode.Zero : getfield(PaddingMode, launch.padding[b])
    return launch.copies[b] = first_elements(_npu_empty(eltype(a), launch.copied[b]), size(a), mode)
end

# `copyto!` of arrays of one size, in the loop that is fast for views of matrices.
copy_all!(dest::AbstractArray, src::AbstractArray) = (all = CartesianIndices(src); copyto!(dest, all, src, all))

# Run `launch` on `arrays`, with `floats` the values of the `Float32` arguments
# of its stages, in order. With `whole_stores`, each array that a stage stores into
# and none loads first is stored whole, so what it held does not matter.
run_launch(launch::TileLaunch, arrays::Vector{NPUArray}, floats::Vector{Float32} = Float32[]; whole_stores::Bool = false) =
    @lock launch.lock submit_launch!(launch, arrays, floats; whole_stores)

function submit_launch!(launch::TileLaunch, arrays::Vector{NPUArray}, floats::Vector{Float32}; whole_stores::Bool)
    length(floats) == length(launch.floats) ||
        throw(KernelError("this launch takes $(length(launch.floats)) `Float32` arguments, and $(length(floats)) are given"))
    if !isempty(floats)
        # Only the host writes the header, whose words are 32 bits whatever its
        # elements are. A launch that still reads it has the spare one.
        rotate!(launch.header)
        host_write!(launch.header)
        header = launch.header.data
        GC.@preserve header begin
            words = Ptr{Float32}(pointer(header))
            for (x, places) in zip(floats, launch.floats), place in places
                unsafe_store!(words, x, place)
            end
        end
        host_wrote!(launch.header)
    end
    # The host buffers that the launch has no array for stay unset.
    uses = Vector{Union{Nothing, ArrayUse}}(nothing, TILE_BUFFERS)
    uses[TILE_HEADER_BUFFER] = ArrayUse(launch.header, true, false)
    for (b, a) in enumerate(arrays)
        reads = launch.loads[b] || !(whole_stores && launch.stores[b])
        reads && check_defined(a)
        used = used_array!(launch, b, a)
        launch.loads_padding[b] && fill_padding!(used)
        if used !== a && launch.loads[b]
            host_read!(a)
            host_write!(used)
            copy_all!(elements(used), elements(a))
            host_wrote!(used)
        end
        uses[b] = ArrayUse(used, reads, launch.stores[b], launch.stores_padding[b])
    end
    # The arrays have the sizes and the element types that the sequence was made for.
    launch_instructions!(launch.sequence, uses)
    # What the launch stores into a copy is copied to its array once it has
    # run, when the array is next used (see `defer_host!`).
    for (b, a) in enumerate(arrays)
        used = uses[b].array
        (used === a || !launch.stores[b]) && continue
        from, to = elements(used), elements(a)
        defer_host!(() -> copy_all!(to, from), used, a; reason = LAUNCH_FAILED)
    end
    return nothing
end

# --- `@npu` and `@tile` ---------------------------------------------------------------------

# The stages that the program being run has called so far, or `nothing`.
const PROGRAM = Base.ScopedValues.ScopedValue{Union{Nothing, Vector{TileCall}}}(nothing)

"""
    IRON.tile_call(f, args; grid = nothing) -> TileCall

The call of the tile kernel `f` that `@npu` and `@tile` make: a kernel with
[`nt.default_tiles`](@ref) that is called without its tile sizes gets them, as
an [`nt.Constant`](@ref) after `args`, and the grid is `grid` or the kernel's
[`nt.default_grid`](@ref).
"""
function tile_call(f, args::Tuple; grid = nothing)
    if applicable(default_tiles, f, args...)
        args = (args..., Constant(default_tiles(f, args...)))
    end
    if grid === nothing
        applicable(default_grid, f, args...) || throw(
            KernelError("`$f` has no grid by default: launch it with `grid = (...)`, the number of grid points along each axis")
        )
        grid = default_grid(f, args...)
    end
    return TileCall(flat_arguments(f, args)..., Dims(grid))
end

# Whether `@npu f(args...)` without options launches the tile kernel `f`,
# rather than runs the program `f`: `f` has tile sizes or a grid by default, or
# a constant among its arguments, which only a kernel takes. A kernel that has
# none of them is run as a program, and `program_stages` says so.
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
    result = try
        Base.ScopedValues.with(() -> f(args...), PROGRAM => calls)
    catch e
        e isa NPUTile.HostCall || rethrow()
        # `f` is run on the host as a program is, and computes as a kernel does.
        throw(
            KernelError(
                "`$f` calls `$(e.name)` on the host, which a tile kernel does on a core. If `$f` is a tile kernel, \
                it has no grid by default: launch it with `grid = (...)`, the number of grid points along each axis. \
                If it is a program, it calls the kernels that compute with `@tile`"
            )
        )
    end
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
    return compiled_tile_design(unique(kernel_identity, kernels); options = TileOptions())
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
        KernelError(
            "`@tile` calls a stage of a program that `@npu` launches; to launch `$f` alone, call it with `@npu`. `IRON.prepare` \
            takes a function that launches the program: `IRON.prepare((args...) -> @npu(program(args...)), args...)`"
        )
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
kernel with a method of [`nt.default_grid`](@ref) needs no `grid`, and one
with a method of [`nt.default_tiles`](@ref) no tile sizes.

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
