# Launches of tile kernels: from calls with arrays to a design, a runtime sequence and a run.

"""
    TileCall(f, args, grid)

A call of a tile kernel that a launch runs as one stage. `args` are not taken apart any further
(see [`flat_arguments`](@ref)).
"""
struct TileCall
    f::Any
    args::Tuple
    grid::Dims
end

# --- compiled designs -------------------------------------------------------------------

"""
    CompiledTileDesign

A [`TileDesign`](@ref) that is compiled. `launches` has the [`TileLaunch`](@ref)es that were made for it, by
their [`launch_key`](@ref)s.
"""
struct CompiledTileDesign
    design::TileDesign
    compiled::CompiledProgram
    launches::SessionCache{Vector{Int}, Any}
end

# The compiled designs, by the `id`s of their kernels.
const TILE_DESIGNS = SessionCache{Vector{UInt}, CompiledTileDesign}()

"""
    compiled_tile_design(kernels; check = Returns(nothing)) -> CompiledTileDesign

The design that runs the analyzed `kernels`, compiled. It is built once in a session, and only the tasks
that ask for the same one wait for it. `check` is called with the [`TileDesign`](@ref) before it is
built, which takes long, and fails for a launch that the design cannot run.
"""
function compiled_tile_design(kernels::Vector{TileKernel}; check = Returns(nothing))
    kernels = unique(k -> k.id, kernels)
    return once!(TILE_DESIGNS, UInt[k.id for k in kernels]) do
        design = TileDesign(kernels)
        check(design)
        return CompiledTileDesign(design, build_design(design), SessionCache{Vector{Int}, Any}())
    end
end

# Build `design` with a stack of one bank of memory or, if its code needs more, with all that the tiles leave.
function build_design(design::TileDesign)
    build(stack) = compile(canonical_program(design; stack); checkpoint = true)
    return try
        try
            build(bank_stack(design))
        catch e
            e isa StackShortfall && design.most_stack > bank_stack(design) || rethrow()
            build(design.most_stack)
        end
    catch e
        code = "the code of the tile kernels $(join(("`$(p.kernel.f)`" for p in design.plans), ", "))"
        e isa ProgramOverflow && kernel_error("$code does not fit the program memory of a core: $(sprint(showerror, e))")
        e isa StackShortfall && kernel_error(
            "$code needs $(e.needed) bytes of stack, and the tiles of a core leave it $(e.given). Use smaller tiles"
        )
        rethrow()
    end
end

# Close the compiled tile designs (see `empty_plans!`).
function close_tile_designs!()
    designs = @lock TILE_DESIGNS begin
        designs = values(TILE_DESIGNS)
        empty!(TILE_DESIGNS)
        designs
    end
    foreach(d -> close_design!(d.compiled), designs)
    return nothing
end

# --- one launch -------------------------------------------------------------------------

# A stage of a launch: the analyzed kernel, its grid, its integer arguments in order, and which arrays of
# the launch its array arguments are.
struct TileStage
    kernel::TileKernel
    grid::Dims
    integers::Vector{Integer}
    arrays::Vector{Int}
end

"""
    TileLaunch

What a launch is made of that does not change from one run to the next: its `sequence`, the array
with its `header`s, and for every `Float32` argument, stage by stage, the words of the
header that hold it. `stores` says which of its arrays are stored into. `lock` is held while it is
submitted, as the header is written then.
"""
struct TileLaunch
    sequence::Sequence
    header::NPUArray
    floats::Vector{Vector{Int}}
    stores::Vector{Bool}
    lock::ReentrantLock
end

array_arguments(call::TileCall) = NPUArray[a for a in call.args if a isa NPUArray]

# The arrays of a launch of `calls`, each of which has a host buffer.
function launch_arrays(calls::Vector{TileCall})
    arrays = NPUArray[]
    for call in calls, a in array_arguments(call)
        any(b -> same_place(b, a), arrays) && continue
        foreach(b -> check_apart(b, a), arrays)
        push!(arrays, a)
    end
    length(arrays) < HOST_BUFFERS || kernel_error(
        "this launch has $(length(arrays)) arrays, and at most $(HOST_BUFFERS - 1) are possible: \
        $(join(("`$(c.f)` has $(length(array_arguments(c)))" for c in calls), ", ")). Make two launches of it"
    )
    return arrays
end

"""
    launch_tiles(calls; design = nothing)

Run `calls`, a vector of [`TileCall`](@ref)s, as the stages of one launch: on `design`, which must have
their kernels, or on a design made for them. What a launch needs is made once for its kernels, grids and
integers, and the sizes and element types of its arrays.
"""
function launch_tiles(calls::Vector{TileCall}; design::Union{Nothing, CompiledTileDesign} = nothing)
    arrays = launch_arrays(calls)
    stages = map(calls) do call
        kernel = cached_tile_kernel(call.f, Tuple{map(kernel_argtype, call.args)...})
        places = Int[findfirst(b -> same_place(b, a), arrays) for a in array_arguments(call)]
        return TileStage(kernel, call.grid, Integer[a for a in call.args if a isa Integer], places)
    end
    # Arrays of one buffer and other sizes are arrays of their own, but share what is stored.
    memory = Int[findfirst(b -> same_buffer(b, a), arrays) for a in arrays]
    design = @something design compiled_tile_design(
        TileKernel[s.kernel for s in stages]; check = d -> launched_stages(d, stages, arrays, memory)
    )
    launch = once!(() -> make_launch(design, stages, arrays, memory), design.launches, launch_key(stages, arrays, memory))::TileLaunch
    return run_launch(launch, arrays, Float32[a for call in calls for a in call.args if a isa Float32])
end

"""
    launch_key(stages, arrays, memory) -> Vector{Int}

What a launch on a design is known by. The `id`s of the kernels stand for the types of their arguments, and
so for how many numbers follow each. `memory` has the first of `arrays` with the memory of each.
"""
function launch_key(stages::Vector{TileStage}, arrays::Vector{NPUArray}, memory::Vector{Int})
    key = Int[length(stages)]
    for s in stages
        push!(key, s.kernel.id % Int, length(s.grid), s.grid...)
        # Both halves, as an integer may have 128 bits.
        foreach(x -> push!(key, x % Int, (x >> 64) % Int), s.integers)
        append!(key, s.arrays)
    end
    foreach(a -> append!(key, size(a)), arrays)
    return append!(key, memory)
end

# The stages of a launch on `design` with the program that has its runtime sequence, for cores with `stack`
# bytes of stack, and which of `arrays` are stored into.
function launched_stages(design::TileDesign, stages::Vector{TileStage}, arrays::Vector{NPUArray}, memory::Vector{Int}; stack::Int = bank_stack(design))
    stores = falses(length(arrays))
    launched = map(stages) do stage
        kernel, grid, places = stage.kernel, stage.grid, stage.arrays
        kind = findfirst(p -> p.kernel.id == kernel.id, design.plans)
        kind === nothing && kernel_error("the design of this launch was not made for the tile kernel `$(kernel.f)` with these argument types")
        plan = plan_launch(kernel; sizes = Dims[size(arrays[b]) for b in places], grid, stage.integers)
        buffers = Dict{Int, Int}(zip(kernel.arrays, places))
        stored = Set(buffers[a.arg] for a in kernel.accesses if a.kind === :store)
        check_points_apart(kernel, grid, memory, stored, Set(buffers[a.arg] for a in kernel.accesses if a.kind === :load))
        foreach(b -> stores[b] = true, stored)
        return StageLaunch(kind, plan, buffers, Dict{Int, Int}(arg => 0 for arg in kernel.arrays))
    end
    H, n = design.streams.eltypes[OWN_STREAM], header_layout(design, length(launched)).length
    # A buffer that the launch has no array for is not used.
    lengths, eltypes = fill(n, HOST_BUFFERS), fill!(Vector{Type}(undef, HOST_BUFFERS), H)
    for (b, a) in enumerate(arrays)
        lengths[b], eltypes[b] = length(a), eltype(a)
    end
    return launched, launch_program(design, launched, lengths, eltypes; stack), stores
end

function make_launch(design::CompiledTileDesign, stages::Vector{TileStage}, arrays::Vector{NPUArray}, memory::Vector{Int})
    d, stack = design.design, first(design.compiled.program.runtime.workers).stack_size
    launched, program, stores = launched_stages(d, stages, arrays, memory; stack)
    words, floats = header_words(d, launched)
    H, n = d.streams.eltypes[OWN_STREAM], header_layout(d, length(launched)).length
    header = NPUArray(collect(reinterpret(H, words))[1:n])
    return TileLaunch(instructions(design.compiled, program), header, reduce(vcat, floats; init = Vector{Int}[]), stores, ReentrantLock())
end

# Two columns compute a point of a grid whose points are no multiple of four (see `column_rounds`), and one could
# load what the other has stored. `memory` has the first array of the launch with the memory of each.
function check_points_apart(kernel::TileKernel, grid::Dims, memory, stored, loaded)
    (length(grid) != 1 || grid[1] % CORE_ROWS == 0 || isdisjoint(memory[collect(stored)], memory[collect(loaded)])) && return nothing
    return kernel_error(
        "the tile kernel `$(kernel.f)` loads from the memory that it stores into, so its grid has a multiple of $CORE_ROWS \
        points; got $(grid[1])"
    )
end

# Run `launch` on `arrays`, with `floats` the values of the `Float32` arguments of its stages in order.
function run_launch(launch::TileLaunch, arrays::Vector{NPUArray}, floats::Vector{Float32})
    return @lock launch.lock begin
        if !isempty(floats)
            # A launch that still reads the header has the other buffer of `rotate!`.
            rotate!(launch.header)
            host_write!(launch.header)
            header = reinterpret(Float32, vec(launch.header.data))
            for (x, places) in zip(floats, launch.floats)
                header[places] .= x
            end
            host_wrote!(launch.header)
        end
        uses = Vector{Union{Nothing, ArrayUse}}(nothing, HOST_BUFFERS)
        uses[TILE_HEADER_BUFFER] = ArrayUse(launch.header, true, false)
        for (b, a) in enumerate(arrays)
            # Also what is only stored into: a launch may leave some of its elements as they are.
            check_defined(a)
            uses[b] = ArrayUse(a, true, launch.stores[b])
        end
        launch_instructions!(launch.sequence, uses)
    end
end

# --- `@npu` and `@tile` -----------------------------------------------------------------

# A call of a kernel as it is written after `@npu` or `@tile`, without its tile sizes and grid if they are left
# out. `line` is that of a `@tile`, for errors.
Base.@kwdef struct WrittenCall
    f::Any
    args::Tuple
    grid::Any = nothing
    line::String = ""
end

# The calls of a launch with tile sizes and grids for all of them.
settled(calls::Vector{WrittenCall}) = TileCall[
    try
        tile_call(c.f, c.args; c.grid)
    catch e
        e isa KernelError && !isempty(c.line) || rethrow()
        throw(KernelError(e.msg, "$(e.at) ($(c.line))"))
    end for c in calls
]

"""
    tile_call(f, args; grid = nothing) -> TileCall

The call of the tile kernel `f` that [`@npu`](@ref) and [`@tile`](@ref) make. A kernel with [`nt.default_tiles`](@ref)
that is called without its tile sizes gets them, as an [`nt.Constant`](@ref) after `args`. The grid is
`grid` or the kernel's [`nt.default_grid`](@ref).
"""
function tile_call(f, args::Tuple; grid = nothing)
    if applicable(NPUTile.default_tiles, f, args...)
        args = (args..., NPUTile.Constant(NPUTile.default_tiles(f, args...)))
    end
    if grid === nothing
        applicable(NPUTile.default_grid, f, args...) || kernel_error(
            "`$f` has no grid by default: launch it with `grid = (...)`, the number of grid points along each axis"
        )
        grid = NPUTile.default_grid(f, args...)
    end
    return TileCall(flat_arguments(f, args)..., Dims(grid))
end

# The stages that the program being run has called so far, or `nothing`.
const PROGRAM = Base.ScopedValues.ScopedValue{Union{Nothing, Vector{WrittenCall}}}(nothing)

# Fail if a program is being run: a launch in it would be ahead of the stages that were called before it.
check_program_launch() = PROGRAM[] === nothing ? nothing : kernel_error(
        "a program launches nothing by itself: its stages, called with `@tile`, are one launch when it returns. \
    Launch before or after the program"
    )

# Fail if the host is about to read or write `a` in a program that has called a stage with it.
function check_program_access(a::NPUArray)
    calls = PROGRAM[]
    calls === nothing && return nothing
    used(call) = any(b -> b isa NPUArray && same_buffer(b, a), last(flat_arguments(call.f, call.args)))
    any(used, calls) && kernel_error(
        "a program reads or writes an array of a stage it has called with `@tile`, which runs only when the program \
        returns: use the array on the host after the launch, or before the program"
    )
    return nothing
end

# The stages of the program `f(args...)`, and what it returns.
function program_stages(f, args...)
    check_program_launch()
    calls = WrittenCall[]
    result = Base.ScopedValues.with(() -> f(args...), PROGRAM => calls)
    isempty(calls) && kernel_error(
        "the program `$f` has no stage: it calls no tile kernel with `@tile`. If `$f` is a tile kernel, launch it with \
        `grid = (...)`, the number of grid points along each axis"
    )
    return settled(calls), result
end

"""
    nt.design(programs...) -> design

One design for all of `programs`, each a function without arguments that calls its stages with
[`@tile`](@ref), as a program that [`@npu`](@ref) launches does. `@npu design = design program(args...)`
launches on it. Without it every program has a design of its own, and the NPU is configured anew
when a launch is of another program than the one before. It is an error if the
kernels do not fit the cores together.

    design = nt.design(() -> first!(net), () -> rest!(net))
    @npu design = design first!(net)
"""
function NPUTile.design(programs...)
    calls = reduce(vcat, map(first ∘ program_stages, programs); init = TileCall[])
    return compiled_tile_design(TileKernel[cached_tile_kernel(c.f, Tuple{map(kernel_argtype, c.args)...}) for c in calls])
end

# `@npu f(args...)` launches the tile kernel `f` if a grid is given or if `f` has tile sizes or a grid by default.
# Otherwise it runs the program `f`.
is_kernel_call(f, args::Tuple) =
    applicable(NPUTile.default_tiles, f, args...) || applicable(NPUTile.default_grid, f, args...)

function npu_call(f, args::Tuple; grid = nothing, design = nothing)
    check_program_launch()
    if grid === nothing && !is_kernel_call(f, args)
        calls, result = program_stages(f, args...)
        launch_tiles(calls; design)
        return result
    end
    launch_tiles(settled([WrittenCall(; f, args, grid)]); design)
    return nothing
end

function stage_call(f, args::Tuple; grid = nothing, line::String)
    calls = PROGRAM[]
    calls === nothing && kernel_error("`@tile` calls a stage of a program that `@npu` launches; to launch `$f` alone, call it with `@npu`")
    push!(calls, WrittenCall(f, args, grid, line))
    return nothing
end

# The call of `runner` that the macro `name` makes of `[options...] f(args...)`, with the options `allowed` and
# those of `given`.
function launch_expression(name::String, runner, allowed::Tuple, arguments; given...)
    call = isempty(arguments) ? nothing : last(arguments)
    (Meta.isexpr(call, :call) && !any(a -> Meta.isexpr(a, (:parameters, :kw)), call.args)) ||
        throw(ArgumentError("`$name` takes a call without keyword arguments, `$name [grid = (...)] kernel(args...)`"))
    options = Expr[Expr(:kw, option...) for option in given]
    for option in arguments[1:(end - 1)]
        (Meta.isexpr(option, :(=)) && option.args[1] in allowed) ||
            throw(ArgumentError("`$name` takes the options $(join(("`$o = ...`" for o in allowed), ", ")), got `$option`"))
        push!(options, Expr(:kw, option.args[1], esc(option.args[2])))
    end
    return :($runner($(esc(call.args[1])), ($(map(esc, call.args[2:end])...),); $(options...)))
end

"""
    @npu [grid = (...)] kernel(args...)
    @npu [design = ...] program(args...)

Launch the tile kernel `kernel` on the 32 cores of the NPU, once for every point of `grid`. `args` are
[`NPUArray`](@ref)s, integers, `Float32`s, functions, structs of those, and [`nt.Constant`](@ref)s, such as the
tile sizes. A kernel with a method of [`nt.default_grid`](@ref) needs no `grid`, and one with a method
of [`nt.default_tiles`](@ref) no tile sizes.

    @npu grid = (cld(size(x, 2), 16),) my_kernel(y, x, nt.Constant((64, 16)))

The second form runs the function `program` on the host. The tile kernels that it calls with
[`@tile`](@ref) are the stages of one launch, which runs when `program` returns, on `design` if one is
given (see [`nt.design`](@ref)). Launches don't nest: in a program, `@npu`, matrix products such as [`mul!`](@ref) and
[`IRON.run!`](@ref) are errors, and so is reading or writing an array on the host after a stage was called with it.

The launch is submitted to the stream of the task: reading one of its arrays waits for it, and
[`IRON.synchronize`](@ref) does.
"""
macro npu(arguments...)
    return launch_expression("@npu", npu_call, (:grid, :design), arguments)
end

"""
    @tile [grid = (...)] kernel(args...)

In a program that [`@npu`](@ref) launches: call the tile kernel `kernel` as the next stage of the
launch. A stage loads what the stages before it have stored.
"""
macro tile(arguments...)
    return launch_expression("@tile", stage_call, (:grid,), arguments; line = "$(__source__.file):$(__source__.line)")
end
