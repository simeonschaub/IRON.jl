# Launches of tile kernels: from calls with arrays to a design, a runtime sequence and a run.

"""
    TileCall(f, args, grid)

A call of a tile kernel that a launch runs as one stage. `args` are not taken apart any further
(see [`flat_arguments`](@ref)), and `argtypes` is the tuple type of what the kernel is compiled for.
"""
struct TileCall
    f::Any
    args::Tuple
    argtypes::Type
    grid::Dims
end
TileCall(f, args::Tuple, grid::Dims) = TileCall(f, args, Tuple{ntuple(i -> kernel_argtype(args[i], f, i), length(args))...}, grid)

array_arguments(call::TileCall) = NPUArray[a for a in call.args if a isa NPUArray]
called_kernel(call::TileCall) = cached_tile_kernel(call.f, call.argtypes)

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

# --- compiled designs -------------------------------------------------------------------

"""
    CompiledTileDesign

A [`TileDesign`](@ref) that is compiled. `launches` has the [`TileLaunch`](@ref)es that were made for it, by
their [`tile_launch_key`](@ref)s.
"""
struct CompiledTileDesign
    design::TileDesign
    compiled::CompiledProgram
    launches::SessionCache{Vector{Int}, TileLaunch}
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
        return CompiledTileDesign(design, build_design(design), SessionCache{Vector{Int}, TileLaunch}())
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
    # The products that `@fuse` has collected were called before this.
    flush!()
    arrays = launch_arrays(calls)
    stages = map(calls) do call
        places = Int[findfirst(b -> same_place(b, a), arrays) for a in array_arguments(call)]
        return TileStage(called_kernel(call), call.grid, Integer[a for a in call.args if a isa Integer], places)
    end
    # Arrays of one buffer and other sizes are arrays of their own, but share what is stored.
    memory = Int[findfirst(b -> same_buffer(b, a), arrays) for a in arrays]
    design = @something design compiled_tile_design(
        TileKernel[s.kernel for s in stages]; check = d -> launch_parts(d, stages, arrays, memory)
    )
    launch = once!(() -> make_launch(design, stages, arrays, memory), design.launches, tile_launch_key(stages, arrays, memory))
    return submit_launch!(launch, arrays, Float32[a for call in calls for a in call.args if a isa Float32])
end

"""
    tile_launch_key(stages, arrays, memory) -> Vector{Int}

What a launch on a design is known by. The `id`s of the kernels stand for the types of their arguments, and
so for how many numbers follow each. `memory` has the first of `arrays` with the memory of each.
"""
function tile_launch_key(stages::Vector{TileStage}, arrays::Vector{NPUArray}, memory::Vector{Int})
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

# What a launch on `design` needs, made without a build: the program that has its runtime sequence, for cores with
# `stack` bytes of stack, its header and the words of that for the `Float32` arguments of each stage, and which
# of `arrays` are stored into.
function launch_parts(design::TileDesign, stages::Vector{TileStage}, arrays::Vector{NPUArray}, memory::Vector{Int}; stack::Int = bank_stack(design))
    stores = falses(length(arrays))
    launched = map(stages) do stage
        kernel, grid, places = stage.kernel, stage.grid, stage.arrays
        kind = findfirst(p -> p.kernel.id == kernel.id, design.plans)
        kind === nothing && kernel_error("the design of this launch was not made for the tile kernel `$(kernel.f)` with these argument types, or before it was defined again: make it with `nt.design` of a program that calls the kernel")
        plan = plan_launch(kernel; sizes = Dims[size(arrays[b]) for b in places], grid, stage.integers, memory = memory[places])
        buffers = Dict{Int, Int}(zip(kernel.arrays, places))
        foreach(a -> a.kind === :store && (stores[buffers[a.arg]] = true), kernel.accesses)
        return StageLaunch(kind, plan, buffers, Dict{Int, Int}(arg => 0 for arg in kernel.arrays))
    end
    H, n = design.streams.eltypes[OWN_STREAM], header_layout(design, length(launched)).length
    # A buffer that the launch has no array for is not used.
    lengths, eltypes = fill(n, HOST_BUFFERS), fill!(Vector{Type}(undef, HOST_BUFFERS), H)
    for (b, a) in enumerate(arrays)
        lengths[b], eltypes[b] = length(a), eltype(a)
    end
    words, floats = header_words(design, launched)
    header = collect(reinterpret(H, words))[1:n]
    return (; program = launch_program(design, launched, lengths, eltypes; stack), header, floats, stores)
end

# The launch of `stages` on `design`, with the instructions of its sequence.
function make_launch(design::CompiledTileDesign, stages::Vector{TileStage}, arrays::Vector{NPUArray}, memory::Vector{Int})
    stack = first(design.compiled.program.runtime.workers).stack_size
    (; program, header, floats, stores) = launch_parts(design.design, stages, arrays, memory; stack)
    return TileLaunch(instructions(design.compiled, program), NPUArray(header), reduce(vcat, floats; init = Vector{Int}[]), stores, ReentrantLock())
end

# Submit `launch` on `arrays`, with `floats` the values of the `Float32` arguments of its stages in order.
function submit_launch!(launch::TileLaunch, arrays::Vector{NPUArray}, floats::Vector{Float32})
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

# A program that `@npu` runs: the stages it has called so far, and whether it still runs. A task that is made in
# the program has it for good.
mutable struct RunningProgram
    const calls::Vector{TileCall}
    open::Bool
end
const PROGRAM = Base.ScopedValues.ScopedValue{Union{Nothing, RunningProgram}}(nothing)

# The program that is being run, or `nothing`.
function open_program()
    program = PROGRAM[]
    return program === nothing || !program.open ? nothing : program
end

# Fail if a program is being run: a launch in it would be ahead of the stages that were called before it.
check_program_launch() = open_program() === nothing ? nothing : kernel_error(
        "a program launches nothing by itself: its stages, called with `@tile`, are one launch when it returns. \
    Launch before or after the program"
    )

# Fail if the host is about to read or write `a` in a program that has called a stage with it.
function check_program_access(a::NPUArray)
    program = open_program()
    program === nothing && return nothing
    any(call -> any(b -> same_buffer(b, a), array_arguments(call)), program.calls) && kernel_error(
        "a program reads or writes an array of a stage it has called with `@tile`, which runs only when the program \
        returns: use the array on the host after the launch, or before the program"
    )
    return nothing
end

# The stages of the program `f(args...)`, and what it returns.
function program_stages(f, args...)
    check_program_launch()
    # In the program, a read of an array would launch the products that `@fuse` has collected.
    flush!()
    program = RunningProgram(TileCall[], true)
    result = try
        Base.ScopedValues.with(() -> f(args...), PROGRAM => program)
    finally
        program.open = false
    end
    isempty(program.calls) && kernel_error(
        "the program `$f` has no stage: it calls no tile kernel with `@tile`. If `$f` is a tile kernel, launch it with \
        `grid = (...)`, the number of grid points along each axis"
    )
    return program.calls, result
end

"""
    nt.design(programs...) -> design

One design for all of `programs`, each a function without arguments that calls its stages with
[`@tile`](@ref), as a program that [`@npu`](@ref) launches does. `@npu design = design program(args...)`
launches on it. Without it, programs that run other kernels, or the same ones in another order, have
designs of their own, and the NPU is configured anew when a launch is on another design than the one before. It is
an error if the kernels do not fit the cores together.

    design = nt.design(() -> first!(net), () -> rest!(net))
    @npu design = design first!(net)
"""
function NPUTile.design(programs...)
    calls = reduce(vcat, map(first ∘ program_stages, programs); init = TileCall[])
    return compiled_tile_design(TileKernel[called_kernel(c) for c in calls])
end

# `@npu f(args...)` launches the tile kernel `f` if a grid is given or if `f` has tile sizes or a grid by default.
# Otherwise it runs the program `f`.
is_kernel_call(f, args::Tuple) =
    applicable(NPUTile.default_tiles, f, args...) || applicable(NPUTile.default_grid, f, args...)

# What `@npu` does: launch the kernel `f`, or run the program `f` and launch its stages.
function npu_call(f, args::Tuple; grid = nothing, design = nothing)
    check_program_launch()
    if grid === nothing && !is_kernel_call(f, args)
        calls, result = program_stages(f, args...)
        launch_tiles(calls; design)
        return result
    end
    call = tile_call(f, args; grid)
    isempty(array_arguments(call)) && kernel_error(
        "`$f` is launched as a tile kernel and has no array to store into. If it is a program, leave out `grid`: each of its \
        stages has a grid of its own"
    )
    launch_tiles([call]; design)
    return nothing
end

# What `@tile` does: call the kernel `f` as the next stage of the program that is being run.
function stage_call(f, args::Tuple; grid = nothing)
    program = PROGRAM[]
    program === nothing && kernel_error("`@tile` calls a stage of a program that `@npu` launches; to launch `$f` alone, call it with `@npu`")
    program.open || kernel_error("`@tile` calls `$f` in a task of a program that has returned, and its stages were launched then: wait for the task in the program")
    push!(program.calls, tile_call(f, args; grid))
    return nothing
end
# In a kernel: a program that was given a grid.
Base.Experimental.@overlay IRONMethodTable @inline stage_call(f, args::Tuple; grid = nothing) =
    kernel_problem("`@tile` calls a stage of a program, which is launched without `grid`, as each stage has its own")

# The call of `runner` that the macro `name` makes of `[options...] f(args...)`, with the options `allowed`.
function launch_expression(name::String, runner, allowed::Tuple, arguments)
    call = isempty(arguments) ? nothing : last(arguments)
    (Meta.isexpr(call, :call) && !any(a -> Meta.isexpr(a, (:parameters, :kw)), call.args)) ||
        throw(ArgumentError("`$name` takes a call without keyword arguments, `$name [grid = (...)] kernel(args...)`"))
    options = Expr[]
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
launch. A stage loads what the stages before it have stored. The stages are in the order of their calls, all
of which are made by the task that runs the program.
"""
macro tile(arguments...)
    return launch_expression("@tile", stage_call, (:grid,), arguments)
end
