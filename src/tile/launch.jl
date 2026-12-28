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
        (eltypes[slot] === nothing || sizeof(a.eltype) < sizeof(eltypes[slot])) && (eltypes[slot] = a.eltype)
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
    compiled_tile_design(kernels; options, held = 1, kept = false) -> CompiledTileDesign

The design that runs `kernels` (analyzed tile kernels) with the
[`TileOptions`](@ref) given, compiled, whose memory
tiles hold `held` tiles of a row (see [`launch_held`](@ref)), and, with `kept`, keep what the
cores of a column share (see [`launch_kept`](@ref)). A design
that does not fit a core is an error that names what does not fit.
"""
function compiled_tile_design(kernels::Vector{TileKernel}; options::TileOptions, held::Int = 1, kept::Bool = false)
    return try
        built_tile_design(kernels; options, held, kept, small = true)
    catch e
        e isa Union{ProgramOverflow, StackShortfall} || rethrow()
        throw(unfit_error(kernels, e))
    end
end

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
        small::Bool = false,
    )
    key = (options.unroll, map(kernel_identity, kernels)..., rows, kept, held, options.columns, small)
    # A build takes `aiecc` a while: only the tasks that ask for this design wait for it.
    return once!(TILE_DESIGNS, key) do
        design, compiled = fitting_design(compiled_design, kernels, small; rows, held, kept, options)
        CompiledTileDesign(
            design, compiled, shim_columns(compiled.checkpoint.design),
            Dict{UInt, Int}(kernel_identity(k) => i for (i, k) in enumerate(kernels)),
            Dict{Any, Any}(), ReentrantLock(),
        )
    end
end

# The design of `kernels` and its build, `build(design; unroll, flags)`. Where the code does
# not fit a core, it is built again with the loops of its broadcasts as they are (see `unroll`
# of `TileOptions`), which is the code that fit before those loops computed several vectors in
# an iteration, and then, with `small`, with all of it as small as the compiler makes it, which
# is slower still.
function fitting_design(build, kernels::Vector{TileKernel}, small::Bool; rows::Bool, held::Int, kept::Bool, options::TileOptions)
    design = TileDesign(core_plans(kernels); rows, held, kept, cols = options.columns)
    return design, fitting_build((unroll, flags) -> build(design; unroll, flags), small, options.unroll)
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

compiled_design(design::TileDesign; unroll::Bool = true, flags = String[]) = compile(canonical_program(design); checkpoint = true, unroll, flags)

# What a launch is made of that does not change from one run to the next.
struct TileLaunch
    sequence::Sequence
    header::NPUArray
    floats::Vector{Vector{Int}} # for every `Float32` argument of a stage, in order, the words of the header it is in
    padded::Vector{Any}         # for every host buffer, an array of the padded size or `nothing` if the array itself is used
    loads_padding::Vector{Bool} # whether the padding of the array is loaded as it was before the launch
    stores_padding::Vector{Bool} # whether a store reaches the padding of the array
    stores::Vector{Bool}        # whether a stage stores into the buffer
    loads::Vector{Bool}         # whether a stage loads what the buffer holds before the launch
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

# A launch that was made, and what it was made for: the design that was asked
# for, and the function, grid and argument marks of each call. `kernels` are
# the `id`s of the kernels that the functions were in the world age `world`,
# the last one the launch was found to be of. The design of a launch and its
# sequence depend on the `options`.
mutable struct MadeLaunch
    const design::Union{Nothing, CompiledTileDesign}
    const calls::Vector{Tuple{Any, Dims, Vector{Any}}}
    const kernels::Vector{UInt}
    const launch::TileLaunch
    const options::TileOptions
    @atomic world::UInt
end

# The launches made, by `launch_hash`.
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
[`TileOptions`](@ref) given.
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
                ids, new_launch(TileStage[TileStage(k, c, arrays) for (k, c) in zip(kernels, calls)], arrays, design; options), options, world,
            )
            @lock MADE_LAUNCHES begin
                known = get!(() -> MadeLaunch[], MADE_LAUNCHES, key)
                stale === nothing || filter!(m -> m !== stale, known)
                push!(known, made)
            end
        end
    end
    dry = SCOPE[].instead
    dry isa DryRun{MemoryNeed} && return record_needs!(dry, made.launch, arrays)
    run_launch(made.launch, arrays, float_values(calls))
    return nothing
end

# Close the compiled tile designs, whose tables `empty_plans!` empties with this.
function close_tile_designs!()
    return @lock TILE_DESIGNS begin
        for design in values(TILE_DESIGNS)
            @lock design.lock empty!(design.sequences)
            close_design!(design.compiled)
        end
        empty!(TILE_DESIGNS)
    end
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

# What the memory tiles hold of a row, and whether they keep what a column shares, for `stages` on
# `arrays`: the keywords `held` and `kept` of a design.
function stages_memory(kernels::Vector{TileKernel}, stages::Vector{TileStage}, arrays, options::TileOptions)
    sizes, memory = map(size, arrays), memory_of(arrays)
    held = launch_held(
        kernels, (
            plan_launch(
                stage.kernel; sizes = [sizes[b] for b in stage.arrays], stage.grid, stage.integers,
                reach = grid_reach(stage.grid, in_place(stage, memory)),
            ) for stage in stages
        ), options,
    )
    keeps_shared(kernels, options) || return (; held, kept = false)
    buffers = map(stage_buffers, stages)
    (; plans, padded) = launch_memory(stages, buffers, arrays, loaded_padding(stages, buffers, arrays))
    launched = StageLaunch[
        StageLaunch(1, plan, of, Dict{Int, Int}(arg => 0 for arg in keys(of))) for (plan, of) in zip(plans, buffers)
    ]
    return (; held, kept = launch_kept(kernels, launched, Int[prod(dims) for dims in padded], held, options))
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
# whole, at least that of `least`; `buffers` has the array of each argument of each stage, and
# `memory` says which arrays share memory. A stage sees an array as padded as any stage needs it, so
# they are planned until the sizes settle.
function padded_plans(stages::Vector{TileStage}, buffers::Vector{Dict{Int, Int}}, sizes::Vector, memory, least::Vector = sizes)
    padded = Any[least...]
    while true
        plans = LaunchPlan[
            plan_launch(
                stage.kernel; sizes = [sizes[of[arg]] for arg in stage.kernel.arrays], stage.grid, stage.integers,
                reach = grid_reach(stage.grid, in_place(stage, memory)), buffers = [padded[of[arg]] for arg in stage.kernel.arrays],
            ) for (stage, of) in zip(stages, buffers)
        ]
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

# The plans of `stages` on `arrays`, whose loads are padded as `padding` says, and for every array:
# the size that holds all tiles whole (`needed`), the size of the memory that the launch uses
# (`padded`), whether that is the array itself and not a padded copy (`direct`), and whether tiles
# reach past the end of the array (`past`).
function launch_memory(stages::Vector{TileStage}, buffers::Vector{Dict{Int, Int}}, arrays, padding::Vector{Symbol})
    sizes, memory = map(size, arrays), memory_of(arrays)
    plans, needed = padded_plans(stages, buffers, sizes, memory)
    padded, past = needed, Bool[n != s for (n, s) in zip(needed, sizes)]
    direct = Bool[
        !past[b] || (
            has_padding(a) && all(needed[b] .<= memory_size(a)) &&
                (padding[b] === :Undetermined || padding[b] === Symbol(a.padding))
        ) for (b, a) in enumerate(arrays)
    ]
    if any(b -> direct[b] && has_padding(arrays[b]), eachindex(arrays))
        # The elements of these are as far apart as their memory has them.
        plans, padded = padded_plans(stages, buffers, sizes, memory, Any[d ? memory_size(a) : size(a) for (d, a) in zip(direct, arrays)])
    end
    return (; plans, needed, padded, direct, past)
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

# Which of its `arrays` the launch of `stages` copies, and why.
function launch_copies(stages::Vector{TileStage}, arrays)
    buffers = map(stage_buffers, stages)
    modes = loaded_padding(stages, buffers, arrays)
    memory = launch_memory(stages, buffers, arrays, modes)
    return Pair{Int, String}[b => copy_reason(a, memory.needed[b], modes[b]) for (b, a) in enumerate(arrays) if !memory.direct[b]]
end

# The program of the launch of `stages` on `design`, and what its host buffers
# are: see `make_launch`.
function launch_parts(design::CompiledTileDesign, kinds, stages::Vector{TileStage}, arrays; whole_stores::Bool = false)
    buffers = map(stage_buffers, stages)
    padding = loaded_padding(stages, buffers, arrays)
    memory = memory_of(arrays)
    (; plans, needed, padded, direct, past) = launch_memory(stages, buffers, arrays, padding)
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
    for (planned, of) in zip(plans, buffers)
        loaded = Set{Int}(of[m.access.arg] for m in planned.mappings if m.access.kind === :load)
        stored = Set{Int}(of[m.access.arg] for m in planned.mappings if m.access.kind === :store)
        for b in loaded
            (whole_stores && stores[b]) || (loads[b] = true)
        end
        foreach(b -> stores[b] = true, stored)
    end
    check_copies(plans, buffers, memory, map(size, arrays), direct)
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
    program = launch_program(d, launched, lengths, eltypes; design.shims)
    return (; program, stages = launched, layout, needed, padded, direct, past, padding, stores, loads)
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
    stand_ins = Any[
        parts.direct[b] ? nothing :
            fill!(NPUArray{eltype(a)}(undef, parts.padded[b]), padding_value(eltype(a), parts.padding[b]))
            for (b, a) in enumerate(arrays)
    ]
    # Of an array that is used as it is and that the tiles reach past.
    pads = parts.direct .& parts.past
    return TileLaunch(
        sequence, header, reduce(vcat, floats; init = Vector{Int}[]), stand_ins,
        pads .& parts.loads .& (parts.padding .!== :Undetermined), pads .& parts.stores, collect(parts.stores), collect(parts.loads),
        parts.needed, parts.padding,
        ReentrantLock(),
    )
end

# Copy the part that `small` and `large` both have from `src` to `dest`.
function copy_corner!(dest::AbstractArray, src::AbstractArray)
    region = CartesianIndices(map((a, b) -> 1:min(a, b), size(dest), size(src)))
    copyto!(dest, region, src, region)
    return dest
end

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
        stand_in = launch.padded[b]
        reads = launch.loads[b] || !(whole_stores && launch.stores[b])
        reads && check_defined(a)
        if stand_in === nothing
            launch.loads_padding[b] && fill_padding!(a)
            uses[b] = ArrayUse(a, reads, launch.stores[b])
        else
            # An array that does not hold whole tiles is copied to one that
            # does, which a launch before may still use.
            rotate!(stand_in)
            if launch.loads[b]
                host_read!(a)
                host_write!(stand_in)
                copy_corner!(stand_in.data, elements(a))
                host_wrote!(stand_in)
            end
            uses[b] = ArrayUse(stand_in, reads, launch.stores[b])
        end
    end
    # The arrays have the sizes and the element types that the sequence was made for.
    launch_instructions!(launch.sequence, uses)
    foreach((a, past) -> past && (shared_buffer(a).stale_padding = true), arrays, launch.stores_padding)
    # What the launch stores into a stand-in is copied to its array once it has
    # run, when the array is next used (see `defer_host!`).
    for (b, a) in enumerate(arrays)
        stand_in = launch.padded[b]
        (stand_in === nothing || !launch.stores[b]) && continue
        from, to = stand_in.data, elements(a)
        defer_host!(stand_in, a; reason = LAUNCH_FAILED) do
            copy_corner!(to, from)
        end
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
