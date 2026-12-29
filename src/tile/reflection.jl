# What a tile kernel compiles to, shown: the tiles a launch moves, the streams
# and the memory of a core, the code of a core, and the tile sizes a kernel
# could take.

# --- the program memory of a core -----------------------------------------------------------

# The bytes of code in the 32-bit ELF file `path`: its loaded segments that
# are executable.
function elf_code_bytes(path::AbstractString)
    data = read(path)
    word(at) = reinterpret(UInt32, data[(at + 1):(at + 4)])[1]
    half(at) = reinterpret(UInt16, data[(at + 1):(at + 2)])[1]
    (length(data) >= 52 && data[1:4] == UInt8[0x7f, 0x45, 0x4c, 0x46] && data[5] == 0x01) ||
        error("IRON: $path is not a 32-bit ELF file")
    offset, entry, count = word(0x1c), half(0x2a), half(0x2c)
    bytes = 0
    for i in 0:(count - 1)
        at = offset + i * entry
        loaded, executable = word(at) == 1, word(at + 24) & 0x01 != 0
        loaded && executable && (bytes += Int(word(at + 20)))
    end
    return bytes
end

const PROGRAM_BYTES = session_cache(Any, Int)

"""
    IRON.program_memory(design::TileDesign) -> Int

The bytes of program memory that the code of a core of `design` takes, of the
$PROGRAM_MEMORY a core has: the largest of its cores. The design is built for
it as for a launch, once in a session.
"""
function program_memory(design::TileDesign)
    key = Tuple(p.key for p in design.plans)
    return get!(PROGRAM_BYTES, key) do
        in_workdir() do workdir
            build(design; flags) = compiled_design(design; flags, workdir, cache = false)
            kernels, options = TileKernel[p.kernel for p in design.plans], TileOptions(; columns = design.cols)
            fitting_design(build, kernels, true; design.rows, design.held, kept = design.kept > 0, design.borders, options)
            sizes = Int[]
            for (root, _, files) in walkdir(workdir), file in files
                occursin(r"^elfs_main_core_\d+_\d+\.elf$", file) && push!(sizes, elf_code_bytes(joinpath(root, file)))
            end
            isempty(sizes) && error("IRON: the build of the design left no program of a core in $workdir")
            maximum(sizes)
        end
    end
end

# --- what a call compiles to ----------------------------------------------------------------

# The names that the method of `kernel` has for its array arguments, for a
# report; an array that is one of a method's trailing `args...` is `arg` with
# its position.
argument_names(kernel::TileKernel) = argument_names(kernel, kernel.f)
function argument_names(kernel::TileKernel, f::RebuiltArguments{F, D}) where {F, D}
    # An array in a struct is named by its field.
    method = which(written_call(f, D)...)
    names, leaves = Base.method_argnames(method)[2:end], String[]
    named = method.isva ? length(names) - 1 : length(names)
    for (i, T) in enumerate(D.parameters)
        name = i <= named ? string(names[i]) : "arg$i"
        (is_leaf(T) || T <: Constant || isghost(T)) ? push!(leaves, name) : leaf_names!(leaves, T, name)
    end
    return Dict{Int, String}(arg => leaves[arg] for arg in kernel.arrays)
end
function argument_names(kernel::TileKernel, f)
    method = which(written_call(f, kernel.argtypes)...)
    names = Base.method_argnames(method)[2:end]
    named = method.isva ? length(names) - 1 : length(names)
    return Dict{Int, String}(arg => arg <= named ? string(names[arg]) : "arg$arg" for arg in kernel.arrays)
end

Base.show(io::IO, p::LaunchPlan) = print(io, "LaunchPlan of `", p.kernel.f, "` on the grid ", p.grid)
function Base.show(io::IO, ::MIME"text/plain", p::LaunchPlan)
    names = argument_names(p.kernel)
    print(io, "tile kernel `", p.kernel.f, "` on the grid ", p.grid, ":")
    for m in p.mappings
        print(io, "\n  ")
        describe_mapping(io, p.kernel, m, names[m.access.arg])
    end
    return nothing
end

"""
    nt.report([io], kernel, args...; grid = nothing, program = false)
    nt.report([io], program, args...; program = false)

Print what a launch compiles to, without launching it, for the call that
`@npu [grid = ...] kernel(args...)` makes, or for every stage of the program
that `@npu program(args...)` runs: every load and store with the tiles it
moves, as derived from its indices; the stream of a core each is on, and
whether a core uses the tile where it arrives or keeps a copy; the memory of a
core; every tile that a function such as `muladd` copies, because what it is
computed from is used afterwards; the elements that it copies one at a time; and
with `program = true`, the program memory its code takes, for which the design is
built. Where the stages of a program are more than one launch, it says why.
[`@device_code_tiles`](@ref) is the same for a call that is written as for `@npu`.
"""
function NPUTile.report(io::IO, f, args...; grid = nothing, program::Bool = false)
    calls = launched_calls(f, args; grid)
    foreach(call -> NPUTile.report(io, call; program), calls)
    arrays = launch_arrays(calls)
    stages = TileStage[TileStage(analyzed(call), call, arrays) for call in calls]
    plans, reloads = stage_reloads(stages, arrays, stages_borders(stages, arrays, TileOptions()))
    for found in reloads
        println(io, "stage ", found.stage, " starts another launch on the same design: ", reload_reason(plans, found))
    end
    return nothing
end
NPUTile.report(f, args...; kwargs...) = NPUTile.report(stdout, f, args...; kwargs...)

# The calls that `@npu [grid = ...] f(args...)` launches: one of a kernel, or
# the stages of a program.
function launched_calls(f, args::Tuple; grid = nothing)
    (grid === nothing && !is_kernel_call(f, args)) || return TileCall[tile_call(f, args; grid)]
    return first(program_stages(f, args...))
end

# The design of `kernels` alone, not compiled.
kernels_design(kernels::Vector{TileKernel}; options::TileOptions = TileOptions(), memory...) = or_throw(fitted_design(kernels; options, memory...))
function fitted_design(kernels::Vector{TileKernel}; options::TileOptions, held::Int = 1, kept::Bool = false, borders = NO_BORDERS)
    plans = fitted_plans(kernels)
    return plans isa Unfit ? plans : fitted_design(plans; rows = over_rows(kernels, options), held, kept, borders, cols = options.columns)
end

function NPUTile.report(io::IO, call::TileCall; program::Bool = false)
    kernel, arrays = analyzed(call), launch_arrays(TileCall[call])
    kernels, stages = TileKernel[kernel], TileStage[TileStage(kernel, call, arrays)]
    plan = only(plain_plans(stages, arrays))
    design = kernels_design(kernels; stages_memory(kernels, stages, arrays, TileOptions())...)
    memory = launch_memory(stages, arrays, design.borders)
    core = only(design.plans)
    streams = design.streams
    names = argument_names(kernel)
    println(io, "tile kernel `", kernel.f, "` on the grid ", call.grid, plan.grid == call.grid ? "" : ", as $(plan.grid) for its indices, where the parts of a divided `nt.bid` are axes", ":")
    for m in plan.mappings
        a = m.access
        print(io, "  ")
        slot, b = access_slot(a), only(memory.buffers)[a.arg]
        describe_mapping(io, kernel, m, names[a.arg], memory.direct[b] ? m.dims : memory.needed[b])
        println(io)
        print(io, "      at ", a.line, "; on the stream ", STREAM_NAMES[slot])
        if a.kind === :load
            held = core.loads[a.op].hold
            print(io, held == 0 ? ", used where it arrives" : ", copied to a buffer of the core")
        end
        slot == SHARED_STREAM && print(io, "; sent once to each column of cores")
        slot == OWN_STREAM && design.rows && print(io, "; sent once to each row of cores")
        a.hold > 0 && print(
            io, design.held > 1 ? "; a memory tile holds $(a.hold) rows of them" :
                "; `hold = $(a.hold)` is not used, as the tiles are not those of a row, or not whole runs of them",
        )
        if has_border(design, slot)
            border = design.borders[slot]
            rows(words) = words * 4 ÷ sizeof(a.eltype)
            print(io, "; the host has ", rows(border.host), " of its ", rows(border.core), " rows, and a memory tile ", a.kind === :load ? "adds" : "leaves out", " the others")
        elseif NPUTile.memory_tile_padding(kernel.f) && !memory.direct[b] && m.dims[1] < memory.needed[b][1]
            why = design.rows ? "the design is one over rows" :
                something(border_problem(streams, m), "other tiles on its stream or of its array have another number of rows, or cannot be padded so")
            print(io, "; the host pads its rows, not a memory tile: ", why)
        end
        object = streams.chunks[slot] * sizeof(streams.eltypes[slot])
        padding = mod(-tile_bytes(a), object)
        tile_bytes(a) > object && print(io, "; in ", tile_bytes(a) ÷ object, " objects of ", object, " bytes")
        padding > 0 && print(io, "; ", padding, " bytes of padding to an object of ", object)
        println(io)
        describe_motion(io, kernel, a)
    end
    for (b, reason) in launch_copies(memory, arrays)
        name = names[kernel.arrays[findfirst(==(b), only(stages).arrays)]]
        println(io, "  ", name, " is copied for every launch: ", reason)
    end
    shares = launch_shares(plan; most = design.cols)
    println(io, "  the grid is dealt to ", length(shares), " columns of 4 cores, ", join(unique(s.rounds for s in shares), " or "), " rounds each")
    room = core_room(streams, design.pool, design.words; design.shared)
    println(
        io, "  a core: ", used_bytes(room), " of ", CORE_MEMORY, " bytes of memory (", room.fifos, " for its streams, ",
        room.buffers, " for ", length(design.pool), " tiles it keeps, ", room.header, " for the header) and ",
        bank_stack(design), " of stack",
        design.most_stack > bank_stack(design) ? ", or $(design.most_stack) if its code needs more" : "",
    )
    design.results == 1 && println(io, "  a core has room for one object of results: it waits for each to be sent")
    isempty(core.fields) || println(io, "  a core is sent ", length(core.fields), " values with the header of a stage")
    describe_copies(io, core)
    if program
        bytes = program_memory(design)
        println(io, "  program memory: ", bytes, " of ", PROGRAM_MEMORY, " bytes")
    end
    return nothing
end

# What became of a load whose tile is the same in every iteration of a loop:
# the loops it was moved out of, or why it is still in one (see `move_loads!`).
function describe_motion(io::IO, kernel::TileKernel, a::TileAccess)
    left = get(kernel.moved, a.op, Int[])
    isempty(left) || println(
        io, "      moved before loop", length(left) == 1 ? " " : "s ", join(left, ", "),
        ": its tile is the same in every iteration, and is loaded once",
    )
    haskey(kernel.stays, a.op) && println(
        io, "      stays in loop ", last(a.loops), ", where its tile is the same in every iteration: ", kernel.stays[a.op],
    )
    return nothing
end

# The copies of a plan that are tiles of their own, in the order of the code:
# for each, what is copied and what uses it afterwards.
function describe_copies(io::IO, core::CorePlan)
    ir = core.kernel.ir
    layout = CodeLayout(ir)
    for op in sort!(collect(keys(core.kept)); by = op -> layout.position[op])
        T = RegionIR.type(ir, RegionIR.result(ir, op))
        source = defined_by(ir, RegionIR.operand(ir, op, :tile))
        println(
            io, "  the tile of ", join(size(T), "x"), " of ", eltype(T), " made at ", kernel_line(ir, op),
            " is a copy, of ", sizeof(T), " bytes: the tile it is computed from, of ", kernel_line(ir, source),
            ", is used afterwards at ", kernel_line(ir, core.kept[op]),
        )
    end
    for op in sort!(RegionIR.Op[op for (op, how) in core.moved if last(how)]; by = op -> layout.position[op])
        T = RegionIR.type(ir, RegionIR.result(ir, op))
        carry = RegionIR.kind(ir, op) == k"nputile.carry"
        maker = defined_by(ir, RegionIR.operand(ir, op, :tile))
        reader = get(core.readers, op, nothing)
        println(
            io, "  the tile of ", join(size(T), "x"), " of ", eltype(T), " made at ", kernel_line(ir, carry ? maker : op),
            " is copied, ", sizeof(T), " bytes, ",
            carry ? "to the tile that the loop at $(kernel_line(ir, op)) carries, at the end of every iteration: what it is \
            computed from is used after it is made" :
                "to the tile that is kept of it: it is computed from another part of that tile too",
            reader === nothing ? "" : ", at $(kernel_line(ir, reader))",
        )
    end
    for op in sort!(RegionIR.Op[op for (op, copied) in core.inserted if copied]; by = op -> layout.position[op])
        T = RegionIR.type(ir, RegionIR.operand(ir, op, :value))
        println(
            io, "  the part of ", join(size(T), "x"), " of ", eltype(T), " inserted at ", kernel_line(ir, op),
            " is copied, ", sizeof(T), " bytes", copied_in_vectors(ir, op) ? "" : ", an element at a time",
            ": it is not computed where it is in the tile",
        )
    end
    for (line, count) in elements_by_line(ir)
        println(
            io, "  the kernel stores ", count, " elements one at a time at ", line, ", 8 to 10 cycles each: parts of a tile are copied \
            in vectors if their rows are a multiple of 16 bytes and those of the tile one of 64 bytes",
        )
    end
    # The fills that `drop_fills!` has left.
    RegionIR.walk(ir) do op
        (RegionIR.kind(ir, op) == k"nputile.tile" && !(op in core.skipped) && !isempty(RegionIR.operands(ir, op, :fill))) || return
        T = RegionIR.type(ir, RegionIR.result(ir, op))
        println(io, "  the tile of ", join(size(T), "x"), " of ", eltype(T), " made at ", kernel_line(ir, op), " is filled, ", sizeof(T), " bytes")
    end
    return nothing
end

# Whether the part of a tile that the `nt.insert` `op` copies is copied in vectors.
function copied_in_vectors(ir::RegionIR.IR, op::RegionIR.Op)
    V, T = RegionIR.type(ir, RegionIR.operand(ir, op, :value)), RegionIR.type(ir, RegionIR.result(ir, op))
    return contiguous(size(V), size(T)) || part_lanes(inserted_matrices(V, T)...; at_top = starts_at_top(ir, op)) != 1
end

# The elements that loops store one at a time for a grid point, for each line of the kernel. A loop
# whose range is known at launch only counts as one iteration.
function elements_by_line(ir::RegionIR.IR)
    found = Pair{String, Int}[]
    function count!(region, passes)
        for op in RegionIR.ops(ir, region)
            if called(ir, op) === Base.setindex! && passes > 1
                line = kernel_line(ir, op)
                i = findfirst(p -> first(p) == line, found)
                i === nothing ? push!(found, line => passes) : (found[i] = line => last(found[i]) + passes)
            end
            inside = passes
            if RegionIR.kind(ir, op) == k"scf.for"
                lower, upper, step = map(o -> constant_operand(ir, o), first(RegionIR.operands(ir, op), 3))
                all(n -> n isa Integer, (lower, upper, step)) &&
                    (inside *= length(lower:step:(RegionIR.attributes(ir, op).inclusive ? upper : upper - 1)))
            end
            foreach(r -> count!(r, inside), RegionIR.regions(ir, op))
        end
        return
    end
    count!(RegionIR.ROOT, 1)
    return found
end

report_call(f, args::Tuple; io::IO = stdout, grid = nothing, design = nothing, program::Bool = false) =
    NPUTile.report(io, f, args...; grid, program)

function structured_call(f, args::Tuple; io::IO = stdout, grid = nothing, design = nothing)
    for call in launched_calls(f, args; grid)
        kernel = analyzed(call)
        println(io, "tile kernel `", kernel.f, "`:")
        show(io, MIME"text/plain"(), kernel.ir)
        println(io)
    end
    return nothing
end

# The stages that the calls of `f(args...)` launch, and the arrays of the launch.
function launched_stages(f, args::Tuple; grid = nothing)
    calls = launched_calls(f, args; grid)
    arrays = launch_arrays(calls)
    return TileStage[TileStage(analyzed(call), call, arrays) for call in calls], arrays
end

function mlir_call(f, args::Tuple; io::IO = stdout, grid = nothing, design = nothing)
    if design === nothing
        stages, arrays = launched_stages(f, args; grid)
        kernels = unique(kernel_identity, TileKernel[s.kernel for s in stages])
        program = canonical_program(kernels_design(kernels; stages_memory(kernels, stages, arrays, TileOptions())...))
    else
        program = design.compiled.program
    end
    println(io, generate_mlir(program))
    return nothing
end

function sequence_call(f, args::Tuple; io::IO = stdout, grid = nothing, design = nothing)
    stages, arrays = launched_stages(f, args; grid)
    design === nothing && (design = launch_design(stages, arrays, TileOptions()))
    for range in launch_ranges(stages, arrays, design.design.borders)
        own, used = stages_alone(stages[range], arrays)
        println(io, generate_sequence(launch_parts(design, stage_kinds(design, own), own, arrays[used]).program))
    end
    return nothing
end

"""
    @device_code_tiles [io = stdout] [program = true] [@npu] [grid = (...)] kernel(args...)

Print what the launch that `@npu` makes of this call compiles to, without
launching it: see [`nt.report`](@ref). The call is a kernel's or a program's,
and may be written with its `@npu`, as for cuTile.jl's reflection macros:

    IRON.@device_code_tiles @npu grid = (64,) my_kernel(y, x, nt.Constant((64, 16)))
"""
macro device_code_tiles(arguments...)
    return launch_expression("@device_code_tiles", report_call, arguments)
end

"""
    @device_code_structured [io = stdout] [@npu] [grid = (...)] kernel(args...)

Print the structured code of the kernels of this launch as the compiler of
tile kernels reads it: RegionIR with the calls of the tile language as
operations of the `nputile` dialect (`nputile.load`, `nputile.store`, ...).
Nothing is built or launched. The name is cuTile.jl's.
"""
macro device_code_structured(arguments...)
    return launch_expression("@device_code_structured", structured_call, arguments)
end

"""
    @device_code_design [io = stdout] [@npu] [grid = (...)] kernel(args...)

Print the MLIR of the design that runs the kernels of this launch: the cores
with their code, the FIFOs and the routing. Nothing is built or launched.
"""
macro device_code_design(arguments...)
    return launch_expression("@device_code_design", mlir_call, arguments)
end

"""
    @device_code_sequence [io = stdout] [@npu] [grid = (...)] kernel(args...)

Print the MLIR of the runtime sequence of this launch: the transfers of the
host, with their access patterns. The launch is not run, but its design is
built, which says where its shim tiles are.
"""
macro device_code_sequence(arguments...)
    return launch_expression("@device_code_sequence", sequence_call, arguments)
end

# --- tile sizes -----------------------------------------------------------------------------

"""
    nt.candidates(kernel, args...; candidates = nothing, grid = nothing) -> Vector{NamedTuple}

The tile sizes that the tile kernel `kernel` could take for `args`, its
arguments without the tile sizes, which it is passed after them, each with
what it costs: `(; tiles, fits, memory, grid, problem)`. `fits` says whether a
core has the memory for it, `memory` is the bytes a core needs without its
stack, `grid` the grid of the launch, and `problem` why a candidate does not
fit or compile. Every candidate is compiled as far as the checks of a kernel
go; none is built or launched.

`candidates` is a collection of tile sizes; without it they are the kernel's
[`nt.candidate_tiles`](@ref). `grid` is the grid of the launch or a function of
the tiles that gives it; without it the grid is the kernel's
[`nt.default_grid`](@ref).
"""
function NPUTile.candidates(f, args...; candidates = nothing, grid = nothing)
    if candidates === nothing
        applicable(candidate_tiles, f, args...) || throw(
            KernelError(
                "`$f` has no tile sizes of its own to choose from: pass `candidates`, a collection of tile sizes, \
                or define `nt.candidate_tiles` for it"
            )
        )
        candidates = candidate_tiles(f, args...)
    end
    Candidate = @NamedTuple{tiles::Any, fits::Bool, memory::Int, grid::Any, problem::Union{Nothing, String}}
    found = Candidate[]
    for tiles in candidates
        try
            call = tile_call(f, (args..., Constant(tiles)); grid = grid isa Function ? grid(tiles) : grid)
            kernel = analyzed(call)
            core = only(core_plans(TileKernel[kernel]))
            streams = core.streams
            pool = core_pool([core])
            shared = any(a -> access_slot(a) == SHARED_STREAM, kernel.accesses)
            room = core_room(streams, pool, HEADER_FIXED + length(core.fields); shared)
            problem = fits(room) ? nothing : "a core needs $(needed_bytes(room)) bytes of its $CORE_MEMORY"
            arrays = launch_arrays(TileCall[call])
            plan_launch(
                kernel; sizes = map(size, array_arguments(call)), call.grid, integers = integer_values(call),
                reach = grid_reach(call.grid, in_place(TileStage(kernel, call, arrays), memory_of(arrays))),
            )
            push!(found, (; tiles, fits = fits(room), memory = used_bytes(room), grid = call.grid, problem))
        catch e
            e isa KernelError || rethrow()
            push!(found, (; tiles, fits = false, memory = 0, grid = nothing, problem = e.msg))
        end
    end
    return found
end
