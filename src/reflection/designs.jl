# What an introspection tool shows is a design: the one of a launch that a run
# of statements was scheduled as, or one that was written by hand. This file
# has the records of what an expression launched and compiled (see
# `DeviceCode`), and what there is to know of a design at each step, which is
# worked out when a tool asks for it.

# One run of statements of an `@fuse` expression (see `run_statements!`): its
# statements, whether it was scheduled for shape-generic designs, whether its
# schedule was known to the session (`:session`) or worked out now (`:new`),
# and its launches, a `CapturedLaunch` each.
struct CapturedRun
    statements::Vector{Statement}
    generic::Bool
    scheduled::Symbol
    launches::Vector{Any}
end

# One launch of a captured run: the statements of the run it computes, and
# where its plan came from when it was run: it had it already (`:launch`), the
# session had one of its kind (`:session`), it was made (`:new`), or the launch
# was not run (`:none`). `log` is what `compile` and `instructions` did for it
# (see `BUILD_LOG`), and `design` the `DesignCode` of it, once a tool asked.
mutable struct CapturedLaunch
    const run::CapturedRun
    const statements::UnitRange{Int}
    const launch::Launch
    const planned::Symbol
    const log::Vector{Any}
    design::Any
end

"""
    IRON.DesignCode

One design that an expression launched or compiled, of an
[`IRON.DeviceCode`](@ref), or a design that was written by hand:
`IRON.DesignCode(x)` of a [`Program`](@ref), a [`CompiledProgram`](@ref) or a
[`Sequence`](@ref). The functions `IRON.code_mlir`, `IRON.code_llvm` and the
others take it.

For the design of a launch of [`@fuse`](@ref), it is the one the launch ran
on if it has run in this session. Otherwise it is the one the launch would run
on as far as that is known without building it: on a shape-generic design
unless the session has found that one not to fit its cores.
"""
mutable struct DesignCode
    const title::String
    # The program that the design is compiled from.
    const program::Program
    # The program whose runtime sequence is run on it, if that is another.
    const sequence::Union{Nothing, Program}
    # The compiled design, and what is run: itself, or a `Sequence` on it.
    compiled::Union{Nothing, CompiledProgram}
    ran::Union{Nothing, CompiledProgram, Sequence}
    # Makes the two for a design that was not compiled when it was captured.
    const make::Any
    const flags::Vector{String}
    # What `compile` and `instructions` did for it (see `BUILD_LOG`).
    const log::Vector{Any}
    # For the design of a launch: its `CapturedLaunch`, the layout, whether
    # the design is shape-generic, and its columns of cores.
    const launch::Union{Nothing, CapturedLaunch}
    const layout::Any
    const generic::Bool
    const cols::Int
    # The directory of the build that keeps what `aiecc` makes on the way.
    build::Union{Nothing, String}
    const lock::ReentrantLock
end

DesignCode(title, program, sequence, compiled, ran, make, flags, log, launch = nothing, layout = nothing, generic = false, cols = 0) =
    DesignCode(title, program, sequence, compiled, ran, make, flags, log, launch, layout, generic, cols, nothing, ReentrantLock())

DesignCode(p::Program; flags::AbstractVector{<:AbstractString} = String[]) = DesignCode(
    "design \"$(p.name)\"", p, nothing, nothing, nothing, () -> (c = compile(p; flags); (c, c)), collect(String, flags), Any[],
)
DesignCode(c::CompiledProgram) =
    DesignCode("design \"$(c.program.name)\"", c.program, nothing, c, c, nothing, String[], Any[])
DesignCode(s::Sequence) = DesignCode(
    "design \"$(s.design.program.name)\" with another runtime sequence", s.design.program, s.program, s.design, s,
    nothing, String[], Any[],
)
DesignCode(d::DesignCode) = d

Base.show(io::IO, d::DesignCode) = print(io, "IRON.DesignCode(", d.title, ")")

# --- what `run_statements!`, `compile`, `instructions` and `run!` call --------------

# Whether the session has the schedule of the run of `statements`.
is_scheduled(statements::Vector{Statement}, generic::Bool) =
    @lock PLANS_LOCK haskey(SCHEDULES, (generic, run_key(statements)))

# Note the run of `statements`, which is about to be run.
function capture_run!(capture::DeviceCode, statements::Vector{Statement}, generic::Bool)
    run = CapturedRun(statements, generic, is_scheduled(statements, generic) ? :session : :new, Any[])
    @lock capture.lock push!(capture.runs, run)
    return run
end

# Where the plan of `launch` comes from if it is asked for now.
function plan_source(launch::Launch, generic::Bool)
    isassigned(launch.plan) && return :launch
    return (@lock PLANS_LOCK haskey(PLANS, plan_key(launch, generic))) ? :session : :new
end

# `run_launch!` for a launch of the captured `run`, whose statements come
# after the first `offset` of the run. A launch that turns out to have no plan
# is not one of the run: its statements are scheduled again.
function capture_launch!(
        run::CapturedRun, offset::Int, launch::Launch, arrays::Vector{Any}, numbers::Vector{Any}, generic::Bool,
    )
    captured = CapturedLaunch(run, offset .+ launch.statements, launch, plan_source(launch, generic), Any[], nothing)
    push!(run.launches, captured)
    ran = Base.ScopedValues.@with BUILD_LOG => captured.log run_launch!(launch, arrays, numbers, generic)
    ran || pop!(run.launches)
    return ran
end

# What `run_statements!` does of an expression that is only compiled: the run
# is scheduled, which takes no build and no device, and noted. What its
# statements were to store has no defined contents until the expression ends
# (see `restore!`), so that nothing on the host reads it as if they had run.
function skip_statements!(capture::DeviceCode, statements::Vector{Statement})
    generic = shape_generic()
    run = CapturedRun(statements, generic, is_scheduled(statements, generic) ? :session : :new, Any[])
    _, _, launches = schedule(statements, generic)
    for launch in launches
        push!(run.launches, CapturedLaunch(run, launch.statements, launch, :none, Any[], nothing))
    end
    @lock capture.lock begin
        push!(capture.runs, run)
        for s in statements
            state = getfield(s.dest, :state)
            push!(capture.marked, (state, state[]))
            state[] = "the $(producer_name(s.producer)) that was to store into it was not run: \
                the expression it is in is only compiled (`launch = false`)"
        end
    end
    return nothing
end

# Give the arrays that `skip_statements!` marked the states they had.
function restore!(capture::DeviceCode)
    @lock capture.lock begin
        for (state, before) in Iterators.reverse(capture.marked)
            state[] = before
        end
        empty!(capture.marked)
    end
    return nothing
end

# Note the design that `x`, a `CompiledProgram` or a `Sequence`, runs, unless it
# is the one of a launch of a captured run, and return whether to launch it.
function capture_design!(capture::DeviceCode, x::Union{CompiledProgram, Sequence}, how = nothing, flags = String[])
    BUILD_LOG[] === nothing || return capture.launch
    @lock capture.lock begin
        known = findfirst(d -> something(d.sequence, d.program) === x.program, capture.designs)
        if known === nothing
            d = DesignCode(x)
            append!(d.flags, flags)
            how === nothing || push!(d.log, how)
            push!(capture.designs, d)
        end
    end
    return capture.launch
end

# What `compile` returns: `compiled`, noted for whichever tool is watching.
function note_compiled!(compiled::CompiledProgram, built::Bool, flags)
    how = (:design, built ? :built : :disk)
    log = BUILD_LOG[]
    log === nothing || push!(log, how)
    capture = CAPTURE[]
    capture === nothing || capture_design!(capture, compiled, how, flags)
    return compiled
end

# The same for `instructions`.
function note_instructions!(sequence::Sequence, built::Bool)
    how = (:instructions, built ? :built : :disk)
    log = BUILD_LOG[]
    log === nothing || push!(log, how)
    capture = CAPTURE[]
    capture === nothing || capture_design!(capture, sequence, how)
    return sequence
end

# Note the IR that the kernel compiler splices in for the intrinsic it is
# lowering (see `SplicedCode`), once for the intrinsic and its operand types.
function note_spliced!(spliced::SplicedCode, ir::RegionIR.IR)
    open = spliced.open
    open === nothing && return nothing
    fn, types, ops = open
    key = (fn, types)
    key in spliced.seen && return nothing
    push!(spliced.seen, key)
    push!(spliced.code, (fn, types, ops) => ir)
    return nothing
end

# --- the design of a launch -------------------------------------------------------------

# What the launch of `products` runs on, as far as that is known without
# building it (see `make_plan`): its layout, whether on a shape-generic design,
# the columns of cores and the buffer of headers of that one, and the program
# the design is compiled from.
function planned_design(::Val{:matmul}, products::Vector{StageInfo}; cols::Int = 0)
    found = generic_layout(products)
    if found !== nothing
        layout = first(found)
        own = generic_cols(layout.stages)
        header = buffers(layout) + 1
        # A wider design that does not fit the cores leaves the launch's own.
        for c in unique((max(cols, own), own))
            known = @lock PLANS_LOCK get(GENERIC_DESIGNS, generic_kind(layout; cols = c, header), missing)
            known === nothing && continue
            program = generic_program(layout; cols = c, header, canonical = true)
            return (; layout, generic = true, cols = c, header, program, sequence = nothing)
        end
    end
    found = launch_layout(products)
    found === nothing && error("IRON: these $(length(products)) products cannot share a launch")
    layout = first(found)
    cols = maximum(s -> s.cols, layout.stages)
    return (; layout, generic = false, cols, header = 0, program = sized_program(products, layout), sequence = nothing)
end

function planned_design(::Val{:conv}, convolutions::Vector{StageInfo}; cols::Int = 0)
    layout = conv_layout(convolutions)
    layout === nothing && error("IRON: these $(length(convolutions)) convolutions cannot share a launch")
    return (;
        layout, generic = true, cols = CONV_COLUMNS, header = 0,
        program = conv_launch_program(convolutions, layout; canonical = true),
        sequence = conv_launch_program(convolutions, layout),
    )
end

# Compile the design that `planned_design` gave as `planned`, as the plan of
# the launch does, and return it with what the launch runs; `nothing` if the
# design turns out not to fit its cores.
function compile_planned(::Val{:matmul}, products::Vector{StageInfo}, planned)
    if planned.generic
        shared = generic_design(planned.layout; planned.cols, planned.header)
        shared === nothing && return nothing
        program = generic_program(planned.layout; planned.cols, planned.header, shared.shims)
        return shared.compiled, instructions(shared.compiled, program)
    end
    compiled = compile(planned.program)
    return compiled, compiled
end

function compile_planned(::Val{:conv}, convolutions::Vector{StageInfo}, planned)
    compiled = conv_design(convolutions, planned.layout, planned.program)
    compiled === nothing && return nothing
    return compiled, instructions(compiled, planned.sequence)
end

# What a launch is called in the titles of what the tools print.
function launch_title(captured::CapturedLaunch, capture::Union{Nothing, DeviceCode} = nothing)
    stages = captured.launch.stages
    what = first(stages).producer === :conv ? "convolution" : "matrix product"
    n = length(stages)
    at = findfirst(l -> l === captured, captured.run.launches)
    run = capture === nothing ? nothing : findfirst(r -> r === captured.run, capture.runs)
    where = run === nothing ? "launch $at" : "run $run, launch $at"
    return "$where: $n $what$(n == 1 ? "" : "s")"
end

# The `DesignCode` of the captured launch: of its plan if it has one, and as
# `planned_design` gives it otherwise.
function DesignCode(captured::CapturedLaunch, capture::Union{Nothing, DeviceCode} = nothing)
    captured.design === nothing || return captured.design::DesignCode
    launch = captured.launch
    kind = Val(first(launch.stages).producer)
    title = launch_title(captured, capture)
    plan = @atomic :acquire launch.plan.plan
    captured.design = if plan !== nothing
        compiled = design(plan)
        ran = plan isa ConvPlan ? plan.sequence : plan.compiled
        DesignCode(
            title, compiled.program, ran isa Sequence ? ran.program : nothing, compiled, ran, nothing, String[],
            captured.log, captured, plan.layout, ran isa Sequence,
            plan isa ConvPlan ? CONV_COLUMNS : ran isa Sequence ? length(compiled.program.runtime.workers) ÷ plan.layout.rows :
                maximum(s -> s.cols, plan.layout.stages),
        )
    else
        planned = Base.ScopedValues.@with RUN_SHAPE_GENERIC => captured.run.generic begin
            planned_design(kind, launch.stages; launch.cols)
        end
        make = () -> Base.ScopedValues.@with RUN_SHAPE_GENERIC => captured.run.generic begin
            compile_planned(kind, launch.stages, planned)
        end
        DesignCode(
            title, planned.program, planned.sequence, nothing, nothing, make, String[], captured.log,
            captured, planned.layout, planned.generic, planned.cols,
        )
    end
    return captured.design::DesignCode
end

# --- the designs of a `DeviceCode` -------------------------------------------------------

# The designs of `code`: those of the launches of its runs, then the others.
function designs(code::DeviceCode)
    return @lock code.lock DesignCode[
        (DesignCode(l, code) for run in code.runs for l in run.launches)...,
        code.designs...,
    ]
end

Base.length(code::DeviceCode) = @lock code.lock sum(r -> length(r.launches), code.runs; init = 0) + length(code.designs)
Base.isempty(code::DeviceCode) = @lock code.lock isempty(code.runs) && isempty(code.designs)
Base.getindex(code::DeviceCode, i::Integer) = designs(code)[i]
Base.firstindex(code::DeviceCode) = 1
Base.lastindex(code::DeviceCode) = length(code)
Base.iterate(code::DeviceCode, state = (designs(code), 1)) =
    state[2] > length(state[1]) ? nothing : (state[1][state[2]], (state[1], state[2] + 1))
Base.eltype(::Type{DeviceCode}) = DesignCode

# --- compiling and building a design for a tool -------------------------------------------

# The compiled design of `d`, which is compiled now if it was not: from the
# on-disk cache if that has it, as any design.
function compiled!(d::DesignCode)
    return @lock d.lock begin
        if d.compiled === nothing
            made = Base.ScopedValues.@with BUILD_LOG => d.log CAPTURE => nothing d.make()
            made === nothing && error(
                "IRON: the shape-generic design of this launch does not fit its cores, \
                which only its build has told. Its launch runs on a design made for \
                its sizes: evaluate the expression again to see that one"
            )
            d.compiled, d.ran = made
        end
        d.compiled::CompiledProgram
    end
end

# What is run on the design: the compiled design or a `Sequence` on it.
ran!(d::DesignCode) = (compiled!(d); d.ran::Union{CompiledProgram, Sequence})

# The flags that the build of `d` for the tools adds to `aiecc`'s: all that it
# makes on the way is kept, and its log says what it ran.
const BUILD_FLAGS = ["--verbose", "--dump-intermediates"]

"""
    build!(d::DesignCode; dir = nothing) -> String

The directory in which `aiecc` built the design of `d` with everything it makes
on the way kept: the LLVM IR, objects and ELFs of the cores, the design as it
is placed and routed, and its log. Nothing of that is in a compiled design or
in the on-disk cache, so the design is built again for it, once for `d`, with
the cache off: in `dir`, or in a temporary directory that lasts as long as the
session.
"""
function build!(d::DesignCode; dir::Union{Nothing, AbstractString} = nothing)
    return @lock d.lock begin
        if d.build === nothing || (dir !== nothing && abspath(dir) != d.build)
            where = dir === nothing ? mktempdir() : abspath(dir)
            Base.ScopedValues.@with CAPTURE => nothing BUILD_LOG => nothing begin
                compile(d.program; workdir = where, cache = false, flags = [d.flags; BUILD_FLAGS])
            end
            d.build = where
        end
        d.build::String
    end
end

# The distinct programs of the cores of the design built in `dir`, as `aiecc`
# found them: for each the name it gave it and the cores that run it, read
# from its log.
function core_programs(dir::AbstractString)
    programs = Pair{String, Vector{String}}[]
    for line in eachline(joinpath(dir, "aiecc.log"))
        found = match(r"^aiecc: (\S+): \S*/(canonical_[0-9A-Fa-f]+)\.o renamed to", line)
        found === nothing && continue
        core, name = found.captures
        at = findfirst(p -> first(p) == name, programs)
        at === nothing ? push!(programs, String(name) => String[core]) : push!(last(programs[at]), core)
    end
    isempty(programs) && error(
        "IRON: the log of aiecc in $dir does not name the programs of the cores as \
        that of mlir-aie 1.5 does"
    )
    foreach(p -> sort!(last(p)), programs)
    return programs
end

# The command line with which `aiecc` ran the tool `tool` (`"llc"`, `"opt"`) on
# a file whose name contains `name`, from its log in `dir`.
function tool_arguments(dir::AbstractString, tool::AbstractString, name::AbstractString)
    for line in eachline(joinpath(dir, "aiecc.log"))
        startswith(line, "aiecc: exec: ") || continue
        words = split(chopprefix(line, "aiecc: exec: "), ' ')
        basename(first(words)) == tool && any(contains(name), words) && return String.(words)
    end
    error("IRON: the log of aiecc in $dir has no call of `$tool` for $name")
end

# --- the kernels of a design -----------------------------------------------------------

# The distinct kernels of `program`: the function and argument types that each
# worker's core is compiled from, with the positions of the workers that run it.
function kernels(program::Program)
    found = Pair{Tuple{Any, Any}, Vector{Int}}[]
    for (i, w) in enumerate(program.runtime.workers)
        key = (w.kernel, kernel_types(w))
        at = findfirst(k -> first(k) == key, found)
        at === nothing ? push!(found, key => Int[i]) : push!(last(found[at]), i)
    end
    return found
end

# The structured code of `program`: the IR of every function the kernel
# compiler compiled for it, by function and argument types, and the code it
# spliced in for placeholder intrinsics (see `SplicedCode`). The MLIR that is
# generated on the way is not kept.
function structured_code(program::Program)
    structured = Dict{Tuple{Any, Any}, RegionIR.IR}()
    spliced = SplicedCode()
    @lock GENERATE_LOCK Base.ScopedValues.@with STRUCTURED_KERNELS => structured SPLICED => spliced begin
        generate_mlir(program)
    end
    return structured, spliced.code
end
