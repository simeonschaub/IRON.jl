# What a tile kernel compiles to, shown: the tiles a launch moves, the streams
# and the memory of a core, the code of a core, and the tile sizes a kernel
# could take.

# --- the program memory of a core -----------------------------------------------------------

# The bytes of a core's program memory.
const PROGRAM_MEMORY = 16 * 1024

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

const PROGRAM_BYTES = Dict{Any, Int}()
const PROGRAM_BYTES_LOCK = ReentrantLock()

"""
    IRON.program_memory(design::TileDesign) -> Int

The bytes of program memory that the code of a core of `design` takes, of the
$PROGRAM_MEMORY a core has: the largest of its cores. The design is built for
it, once in a session.
"""
function program_memory(design::TileDesign)
    key = Tuple(p.key for p in design.plans)
    return @lock PROGRAM_BYTES_LOCK get!(PROGRAM_BYTES, key) do
        in_workdir() do workdir
            compile(canonical_program(design); workdir, cache = false)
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

# The design of one kernel alone, not compiled.
function kernel_design(kernel::TileKernel)
    streams = design_streams(TileKernel[kernel])
    return TileDesign(CorePlan[core_plan(kernel, streams)])
end

# The names of the array arguments of `call`, for a report.
argument_names(kernel::TileKernel) = Dict{Int, String}(arg => "arg$arg" for arg in kernel.arrays)

"""
    IRON.tile_report([io], call::TileCall; program = false)

Print what the tile kernel of `call` compiles to for its arguments and grid:
every load and store with the tiles it moves, as derived from its indices; the
stream of a core each is on, and whether a core uses the tile where it arrives
or keeps a copy; the memory of a core; and with `program`, the program memory
its code takes, for which the design is built. `@device_code_tiles` makes the
call from an expression.
"""
function tile_report(io::IO, call::TileCall; program::Bool = false)
    kernel = analyzed(call)
    plan = plan_launch(
        kernel; sizes = map(size, array_arguments(call)), call.grid, integers = integer_values(call),
        reach = grid_reach(call.grid),
    )
    design = kernel_design(kernel)
    core = only(design.plans)
    streams = design.streams
    names = argument_names(kernel)
    println(io, "tile kernel `", kernel.f, "` on the grid ", call.grid, ":")
    for m in plan.mappings
        a = m.access
        print(io, "  ")
        describe_mapping(io, m, names[a.arg])
        println(io)
        slot = access_slot(a)
        print(io, "      at ", a.line, "; on the stream ", STREAM_NAMES[slot])
        if a.kind === :load
            held = core.loads[a.op].hold
            print(io, held == 0 ? ", used where it arrives" : ", copied to a buffer of the core")
        end
        slot == SHARED_STREAM && print(io, "; sent once to each column of cores")
        object = streams.chunks[slot] * sizeof(streams.eltypes[slot])
        padding = mod(-tile_bytes(a), object)
        tile_bytes(a) > object && print(io, "; in ", tile_bytes(a) ÷ object, " objects of ", object, " bytes")
        padding > 0 && print(io, "; ", padding, " bytes of padding to an object of ", object)
        println(io)
    end
    shares = launch_shares(call.grid)
    println(io, "  the grid is dealt to ", length(shares), " columns of 4 cores, ", join(unique(s.rounds for s in shares), " or "), " rounds each")
    used = core_bytes(streams, design.pool, design.words; design.shared)
    println(
        io, "  a core: ", used.total, " of ", CORE_MEMORY, " bytes of memory (", used.fifos, " for its streams, ",
        used.buffers, " for ", length(design.pool), " tiles it keeps, ", used.header, " for the header) and ",
        design.stack, " of stack",
    )
    isempty(core.fields) || println(io, "  a core is sent ", length(core.fields), " values with the header of a stage")
    if program
        bytes = program_memory(design)
        println(io, "  program memory: ", bytes, " of ", PROGRAM_MEMORY, " bytes")
    end
    return nothing
end
tile_report(call::TileCall; kwargs...) = tile_report(stdout, call; kwargs...)

report_call(f, args::Tuple; grid = nothing, tiles = nothing, kwargs...) =
    tile_report(tile_call(f, args; grid, tiles); kwargs...)
mlir_call(f, args::Tuple; grid = nothing, tiles = nothing) =
    generate_mlir(canonical_program(kernel_design(analyzed(tile_call(f, args; grid, tiles)))))
function sequence_call(f, args::Tuple; grid = nothing, tiles = nothing)
    call = tile_call(f, args; grid, tiles)
    kernel = analyzed(call)
    design = compiled_tile_design(TileKernel[kernel])
    arrays = array_arguments(call)
    return generate_sequence(launch_parts(design, TileKernel[kernel], Int[1], TileCall[call], arrays).program)
end

"""
    @device_code_tiles [grid = (...)] [tiles = (...)] kernel(args...)

Print what the tile kernel compiles to for this call, without launching it:
see [`IRON.tile_report`](@ref).
"""
macro device_code_tiles(arguments...)
    return launch_expression("@device_code_tiles", report_call, arguments)
end

"""
    @device_code_design [grid = (...)] [tiles = (...)] kernel(args...)

The MLIR of the design that runs the tile kernel alone, as a string: the cores
with their code, the FIFOs and the routing.
"""
macro device_code_design(arguments...)
    return launch_expression("@device_code_design", mlir_call, arguments)
end

"""
    @device_code_sequence [grid = (...)] [tiles = (...)] kernel(args...)

The MLIR of the runtime sequence of this launch of the tile kernel, as a
string: the transfers of the host, with their access patterns.
"""
macro device_code_sequence(arguments...)
    return launch_expression("@device_code_sequence", sequence_call, arguments)
end

# --- tile sizes -----------------------------------------------------------------------------

"""
    IRON.tile_candidates(kernel, args...; grid = nothing, candidates = nothing) -> Vector{NamedTuple}

The tile sizes that the tile kernel `kernel` could take for `args`, each with
what it costs: `(; tiles, fits, memory, grid, problem)`. `fits` says whether a
core has the memory for it, `memory` is the bytes a core needs without its
stack, `grid` the grid of the launch, and `problem` why a candidate does not
fit or compile. Every candidate is compiled as far as the checks of a kernel
go; none is built or launched.

A library kernel has its own candidates, the first of which fits and is what
`@npu` takes by default; for another kernel, pass `candidates`, a collection of
tile sizes, and `grid`, a function of the tiles.
"""
function tile_candidates(f, args...; grid = nothing, candidates = nothing)
    if candidates === nothing
        applicable(candidate_tiles, f, args...) || throw(
            KernelError("`$f` has no tile sizes of its own to choose from: pass `candidates`, a collection of tile sizes")
        )
        candidates = candidate_tiles(f, args...)
    end
    Candidate = @NamedTuple{tiles::Any, fits::Bool, memory::Int, grid::Any, problem::Union{Nothing, String}}
    found = Candidate[]
    for tiles in candidates
        try
            call = tile_call(f, args; grid = grid isa Function ? grid(tiles) : grid, tiles)
            kernel = analyzed(call)
            streams = design_streams(TileKernel[kernel])
            core = core_plan(kernel, streams)
            pool = core_pool([core])
            shared = any(a -> access_slot(a) == SHARED_STREAM, kernel.accesses)
            memory = core_bytes(streams, pool, HEADER_FIXED + length(core.fields); shared).total
            fits = memory + TILE_STACK + TILE_CORE_DATA <= CORE_MEMORY
            problem = fits ? nothing : "a core needs $(memory + TILE_STACK + TILE_CORE_DATA) bytes of its $CORE_MEMORY"
            plan_launch(
                kernel; sizes = map(size, array_arguments(call)), call.grid, integers = integer_values(call),
                reach = grid_reach(call.grid),
            )
            push!(found, (; tiles, fits, memory, grid = call.grid, problem))
        catch e
            e isa KernelError || rethrow()
            push!(found, (; tiles, fits = false, memory = 0, grid = nothing, problem = e.msg))
        end
    end
    return found
end

"""
    IRON.candidate_tiles(kernel, args...) -> Vector

The tile sizes that [`IRON.tile_candidates`](@ref) tries for the library
kernel `kernel` with `args`, the preferred first.
"""
function candidate_tiles end
