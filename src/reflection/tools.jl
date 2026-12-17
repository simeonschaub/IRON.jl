# The introspection tools: one function for each step of the pipeline, which
# prints what that step made of a design. They are modeled on InteractiveUtils'
# `code_typed`, `code_llvm` and `code_native` and on GPUCompiler's reflection:
# `code_X([io], x; kwargs...)`, with `x` a `DeviceCode` (every design of it, in
# order, under a line that says which), one `DesignCode`, a design written by
# hand, or for the steps that are of one kernel a function and its argument
# types. The macros of `reflection/macros.jl` call them.

# A design as the tools take it.
const DesignLike = Union{DesignCode, Program, CompiledProgram, Sequence}

# The line that says what the text after it is of, as a comment of the
# language of that text.
heading(io::IO, comment::AbstractString, text::AbstractString) =
    printstyled(io, comment, " ", text, "\n"; color = :light_black)

# `show_one(design)` for every design of `code`, each under its title.
function each_design(show_one, io::IO, code::DeviceCode, comment::AbstractString)
    all = designs(code)
    isempty(all) && error("IRON: nothing was launched or compiled, so there is no design to show")
    for (i, d) in enumerate(all)
        i > 1 && println(io)
        heading(io, comment, d.title)
        show_one(d)
    end
    return nothing
end

# Positions as ranges: "1:4, 7".
function ranges(positions::AbstractVector{<:Integer})
    parts = String[]
    i = 1
    while i <= length(positions)
        j = i
        while j < length(positions) && positions[j + 1] == positions[j] + 1
            j += 1
        end
        push!(parts, i == j ? string(positions[i]) : "$(positions[i]):$(positions[j])")
        i = j + 1
    end
    return join(parts, ", ")
end

signature(@nospecialize(f), @nospecialize(types)) =
    string(f, "(", join(("::$T" for T in types.parameters), ", "), ")")

kernel_title(@nospecialize(f), @nospecialize(types), workers) =
    "kernel $(signature(f, types)), of worker$(length(workers) == 1 ? "" : "s") $(ranges(workers))"

# --- the `npu` IR ------------------------------------------------------------------------

const NPU_PASSES = (:record, :fuse, :partition)

# The IR of the captured `run` after `pass`. The launches are those the run was
# given, not what `partition!` would make of it now: what the session knows of
# its designs may have changed since.
function npu_ir(run::CapturedRun, pass::Symbol)
    pass in NPU_PASSES || error("IRON: `pass` is one of $(join(repr.(NPU_PASSES), ", ", " and ")); got $(repr(pass))")
    ir, = record_run(run.statements)
    pass === :record && return ir
    fuse!(ir)
    pass === :fuse && return ir
    index = Dict(stage => i for (i, stage) in enumerate(stages(ir)))
    together = [l.statements for l in run.launches]
    partition!(ir) do _, members
        any(r -> index[first(members)] in r && index[last(members)] in r, together)
    end
    RegionIR.verify(ir)
    return ir
end

function run_title(code::Union{Nothing, DeviceCode}, run::CapturedRun)
    at = code === nothing ? nothing : findfirst(r -> r === run, code.runs)
    n, l = length(run.statements), length(run.launches)
    return "$(at === nothing ? "run" : "run $at"): $n statement$(n == 1 ? "" : "s") in $l launch$(l == 1 ? "" : "es")"
end

"""
    IRON.code_npu([io], code; pass = :partition)

Print the IR of the `npu` dialect of every run of statements that `code`, an
[`IRON.DeviceCode`](@ref), has of [`@fuse`](@ref) expressions (see
[The `npu` dialect](@ref)): what the statements were recorded as
(`pass = :record`), that with an `npu.stage` for each product or convolution
(`:fuse`), or that with the stages in the `npu.launch`es they ran as
(`:partition`). For one [`IRON.DesignCode`](@ref) of a launch, it is the IR of
the run the launch is of.
"""
function code_npu(io::IO, code::DeviceCode; pass::Symbol = :partition)
    isempty(code.runs) && error(
        "IRON: no statement of an `@fuse` expression was queued, so there is no `npu` IR to show"
    )
    for (i, run) in enumerate(code.runs)
        i > 1 && println(io)
        heading(io, "#", "$(run_title(code, run)), after `$pass`")
        show(io, MIME"text/plain"(), npu_ir(run, pass))
        println(io)
    end
    return nothing
end

function code_npu(io::IO, d::DesignCode; pass::Symbol = :partition)
    d.launch === nothing && error("IRON: $(d.title) is not of an `@fuse` expression, so it has no `npu` IR")
    show(io, MIME"text/plain"(), npu_ir(d.launch.run, pass))
    println(io)
    return nothing
end

# --- the schedule and the plans --------------------------------------------------------------

times(dims) = join(dims, " × ")

function build_source(d::DesignCode, what::Symbol)
    how = [last(entry) for entry in d.log if first(entry) === what]
    :built in how && return "built by `aiecc` now"
    :disk in how && return "from the on-disk cache"
    return d.compiled === nothing ? "not compiled" : "of this session"
end

const PLAN_SOURCES = (
    launch = "the launch had it", session = "of this session", new = "made now",
    none = "none: nothing was launched",
)

function show_stage(io::IO, i::Int, s::StageInfo)
    if s.producer === :conv
        (W, H, C, N), (KW, KH, _, O), flipped = s.size
        print(io, "    convolution $i: $N images of $(times((W, H, C))), $O kernels of $(times((KW, KH)))")
        flipped && print(io, " (flipped)")
    else
        print(io, "    product $i: ", times(s.size[1:2]), " ", s.operands[1], " by ", times(s.size[2:3]), " ", s.operands[2])
    end
    print(io, ", stored as ", s.out)
    s.fused === nothing || print(io, ", ", s.fused)
    return println(io)
end

# What the launch of the design `d` is laid out as.
function show_layout(io::IO, d::DesignCode)
    launch = d.launch.launch
    stages = launch.stages
    layout = d.layout
    if layout isa ConvLayout
        N = first(stages).size[1][4]
        batch = conv_batch(layout, N)
        println(
            io, "    layout: ", layout.G, " image", layout.G == 1 ? "" : "s", " to a core at a time, objects of ", layout.X,
            " image and ", layout.Y, " result elements, ", layout.columns, " columns of weights",
        )
        batch == N || println(io, "    the batch is run as one of ", batch, " images, on stand-ins for the images and the results")
        println(io, "    buffers: ", conv_buffers(stages), " of images and results, then the weights and the headers")
        foreach(((i, s),) -> show_stage(io, i, s), enumerate(stages))
        return nothing
    end
    println(
        io, "    tiles: A ", times((layout.m, layout.k)), " ", layout.a, ", B ", times((layout.k, layout.n)), " ", layout.b,
        ", result ", times((layout.m, layout.n)), "; ", layout.rows, " row", layout.rows == 1 ? "" : "s", " of cores",
    )
    println(io, "    buffers: ", buffers(layout) + d.generic, d.generic ? ", the last one the headers" : "")
    found = Base.ScopedValues.@with RUN_SHAPE_GENERIC => d.generic begin
        d.generic ? generic_layout(stages) : launch_layout(stages)
    end
    padded = found === nothing ? nothing : last(found)
    for (i, (s, stage)) in enumerate(zip(stages, layout.stages))
        show_stage(io, i, s)
        print(
            io, "      ", stage.bands, " band", stage.bands == 1 ? "" : "s", " on ", stage.cols, " column",
            stage.cols == 1 ? "" : "s", " of cores, ", stage.tilerows, " rows of a tile",
        )
        stage.columns === nothing || print(io, "; then a pass over its columns in blocks of ", stage.columns.block, " rows")
        println(io)
        padded === nothing && continue
        p = padded[i]
        standins = ["$name $(times(size))" for (name, size) in (("A", p.a), ("B", p.b), ("result", p.c)) if size !== nothing]
        println(
            io, "      ", isempty(standins) ? "its arrays are used where they are" :
                "padded stand-ins: " * join(standins, ", "),
        )
    end
    return nothing
end

function show_plan(io::IO, d::DesignCode)
    if d.launch === nothing
        p = d.program
        k = length(kernels(p))
        println(
            io, "  ", length(p.runtime.workers), " worker", length(p.runtime.workers) == 1 ? "" : "s", " (", k, " kernel", k == 1 ? "" : "s", "), ",
            length(fifos(p)), " FIFOs, ", length(p.argtypes), " host buffers",
        )
        println(io, "  design: ", build_source(d, :design))
        d.sequence === nothing || println(io, "  instructions of another runtime sequence: ", build_source(d, :instructions))
        d.ran === nothing || println(io, "  instructions: ", length(d.ran.insts), " words")
        return nothing
    end
    captured = d.launch
    println(io, "    statements ", captured.statements, "; plan: ", PLAN_SOURCES[captured.planned])
    kind = d.layout isa ConvLayout ? "for batches of any size" : d.generic ? "shape-generic" : "made for the sizes"
    println(
        io, "    design: ", kind, ", on ", d.cols, " column", d.cols == 1 ? "" : "s", " of cores; ",
        build_source(d, :design),
    )
    if d.ran !== nothing
        print(io, "    instructions: ", length(d.ran.insts), " words")
        d.ran isa Sequence && print(io, "; ", build_source(d, :instructions))
        println(io)
    end
    show_layout(io, d)
    return nothing
end

"""
    IRON.code_plan([io], code)

Print what `code`, an [`IRON.DeviceCode`](@ref) or one
[`IRON.DesignCode`](@ref) of it, ran or would run on: for every run of
statements its launches, and for each launch the statements it computes, the
kind of its design (shape-generic or made for the sizes), the tiles, the rows
and columns of cores, what each product or convolution is laid out as, and
which of its arrays have padded stand-ins.

It also says where things came from: whether the session had the schedule of
the run; whether the launch had its plan, the session had one for its kind, or
it was made; and whether the design and the instructions were built by `aiecc`
now, came from the on-disk cache, or were the session's already. A design that
was not captured while it was launched (`launch = false`) is not compiled, and
is laid out as its launch would be.
"""
function code_plan(io::IO, code::DeviceCode)
    runs, others = code.runs, code.designs
    launches = sum(r -> length(r.launches), runs; init = 0)
    print(
        io, "IRON.DeviceCode: ", length(runs), " run", length(runs) == 1 ? "" : "s", " of statements in ", launches, " launch",
        launches == 1 ? "" : "es",
    )
    isempty(others) || print(io, ", ", length(others), " other design", length(others) == 1 ? "" : "s")
    println(io, code.launch ? "" : " (compiled only: nothing was launched)")
    for run in runs
        println(
            io, run_title(code, run), "; shape-generic designs ", run.generic ? "on" : "off", "; schedule: ",
            run.scheduled === :session ? "of this session" : "made now",
        )
        for captured in run.launches
            println(io, "  ", launch_title(captured))
            # A launch that has no layout is one that failed for that, which
            # is what there is to say of it.
            d = try
                DesignCode(captured, code)
            catch err
                err isa ErrorException || rethrow()
                println(io, "    no design: ", first(split(err.msg, '\n')))
                continue
            end
            show_plan(io, d)
        end
    end
    for d in others
        println(io, d.title)
        show_plan(io, d)
    end
    return nothing
end

function code_plan(io::IO, d::DesignCode)
    println(io, d.title)
    show_plan(io, d)
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", code::DeviceCode) = code_plan(io, code)
Base.show(io::IO, code::DeviceCode) = print(
    io, "IRON.DeviceCode(", length(code.runs), " run", length(code.runs) == 1 ? "" : "s", " of statements, ", length(code),
    " design", length(code) == 1 ? "" : "s", ")",
)
Base.show(io::IO, ::MIME"text/plain", d::DesignCode) = code_plan(io, d)

# --- Julia code of the kernels --------------------------------------------------------------

"""
    IRON.code_lowered([io], x; debuginfo = :default)
    IRON.code_lowered(f, types; debuginfo = :default)

Print the lowered Julia code of every distinct kernel of the designs of `x`: the
function of each worker with the argument types its core is compiled for. The
second form returns that of the kernel `f` for the argument types `types`, as
`Base.code_lowered` does.
"""
function code_lowered(io::IO, d::DesignCode; debuginfo::Symbol = :default)
    for ((f, types), workers) in kernels(d.program)
        heading(io, "#", kernel_title(f, types, workers))
        foreach(code -> println(io, code), Base.code_lowered(f, types; debuginfo))
    end
    return nothing
end

code_lowered(@nospecialize(f), @nospecialize(types::Union{Tuple, Type{<:Tuple}}); debuginfo::Symbol = :default) =
    Base.code_lowered(f, types; debuginfo)

"""
    IRON.code_typed([io], x; optimize = true, debuginfo = :default)
    IRON.code_typed(f, types; optimize = true, debuginfo = :default)

Print the typed Julia code of every distinct kernel of the designs of `x`, as
the kernel compiler infers it: with [`IRONInterpreter`](@ref), which applies
what holds on a core. The second form returns that of the kernel `f` for the
argument types `types`, as `Base.code_typed` does.

The kernel of a launch of [`@fuse`](@ref) is the template of its cores, in
which the functions fused into the launch are calls of placeholders:
[`IRON.code_structured`](@ref) shows what they become.
"""
function code_typed(io::IO, d::DesignCode; optimize::Bool = true, debuginfo::Symbol = :default)
    for ((f, types), workers) in kernels(d.program)
        heading(io, "#", kernel_title(f, types, workers))
        foreach(code -> println(io, code), code_typed(f, types; optimize, debuginfo))
    end
    return nothing
end

code_typed(
    @nospecialize(f), @nospecialize(types::Union{Tuple, Type{<:Tuple}});
    optimize::Bool = true, debuginfo::Symbol = :default,
) = Base.code_typed(f, types; optimize, debuginfo, interp = IRONInterpreter())

"""
    IRON.code_warntype([io], x; optimize = false, debuginfo = :default)
    IRON.code_warntype([io], f, types; optimize = false, debuginfo = :default)

Print the typed Julia code of every distinct kernel of the designs of `x`, or
of the kernel `f` for the argument types `types`, with the types that are not
concrete marked, as `InteractiveUtils.code_warntype` does. A kernel that the
kernel compiler takes has none.
"""
function code_warntype(io::IO, d::DesignCode; kwargs...)
    for ((f, types), workers) in kernels(d.program)
        heading(io, "#", kernel_title(f, types, workers))
        code_warntype(io, f, types; kwargs...)
    end
    return nothing
end

code_warntype(io::IO, @nospecialize(f), @nospecialize(types::Union{Tuple, Type{<:Tuple}}); kwargs...) =
    InteractiveUtils.code_warntype(io, f, types; interp = IRONInterpreter(), kwargs...)
code_warntype(@nospecialize(f), @nospecialize(types::Union{Tuple, Type{<:Tuple}}); kwargs...) =
    code_warntype(stdout, f, types; kwargs...)

# What the code spliced in for an intrinsic is called: the intrinsic with the
# types of its operands, and the function it is of.
function spliced_title((fn, types, ops))
    holes = [epilogue(o) for o in ops if o isa Hole]
    return "spliced for $(signature(fn, Tuple{types...}))" * (isempty(holes) ? "" : ": $(join(holes, ", "))")
end

"""
    IRON.code_structured([io], x)
    IRON.code_structured(f, types) -> RegionIR.IR

Print the structured code of the designs of `x`, which is what the kernel
compiler lowers to MLIR: the IR that RegionIR recovers of every kernel, with
loops and branches as regions, then of the functions that are compiled into it
without being inlined, and then the code that is spliced in for each
placeholder of a launch of [`@fuse`](@ref): the functions fused into its
products and convolutions, as the cores apply them (see [Core code](@ref)).

The second form returns the IR of the kernel `f` for the argument types
`types`.
"""
function code_structured(io::IO, d::DesignCode)
    structured, spliced = structured_code(d.program)
    main = kernels(d.program)
    shown = Set{Any}()
    for (key, workers) in main
        haskey(structured, key) || continue
        push!(shown, key)
        heading(io, "#", kernel_title(key..., workers))
        show(io, MIME"text/plain"(), structured[key])
        println(io)
    end
    for key in sort!([k for k in keys(structured) if k ∉ shown]; by = k -> signature(k...))
        heading(io, "#", "compiled into them: $(signature(key...))")
        show(io, MIME"text/plain"(), structured[key])
        println(io)
    end
    for (what, ir) in spliced
        heading(io, "#", spliced_title(what))
        show(io, MIME"text/plain"(), ir)
        println(io)
    end
    return nothing
end

code_structured(@nospecialize(f), @nospecialize(types::Union{Tuple, Type{<:Tuple}})) =
    @lock GENERATE_LOCK structure_kernel(f, Base.to_tuple_type(types))

# --- MLIR ----------------------------------------------------------------------------------------

# The text of the `aie.core` operation of worker `core` in the MLIR `text` of a
# design: from its line to the next that closes a region at its indentation.
function core_text(text::AbstractString, core::Integer)
    lines = split(text, '\n')
    starts = findall(contains("\"aie.core\"("), lines)
    1 <= core <= length(starts) || error("IRON: the design has $(length(starts)) cores; got `core = $core`")
    first = starts[core]
    indent = match(r"^ *", lines[first]).match
    last = findnext(startswith(indent * "})"), lines, first)
    last === nothing && error("IRON: the `aie.core` operation of core $core does not end")
    return join(lines[first:last], '\n')
end

"""
    IRON.code_mlir([io], x; core = nothing, canonicalize = true)
    IRON.code_mlir([io], f, types; canonicalize = true)

Print the MLIR of the designs of `x` in the `aie` dialect: the text that
[`generate_mlir`](@ref) makes and `aiecc` is given. With `core = i`, only the
`aie.core` operation of worker `i`: the designs of [`@fuse`](@ref) have a core
for every tile they use, most with the same code. `canonicalize = false` shows
what the kernel compiler emitted, before constants are folded and repeated
values merged.

For a launch on a shape-generic design, this is the design, which is the same
for all sizes; [`IRON.code_sequence`](@ref) shows what differs.

The second form prints the kernel `f` for the argument types `types` compiled
on its own, into a function that takes a `memref` for every tile.
"""
function code_mlir(io::IO, d::DesignCode; core::Union{Nothing, Integer} = nothing, canonicalize::Bool = true)
    text = @lock GENERATE_LOCK generate_mlir(d.program; canonicalize)
    println(io, chomp(core === nothing ? text : core_text(text, core)))
    return nothing
end

function code_mlir(
        io::IO, @nospecialize(f), @nospecialize(types::Union{Tuple, Type{<:Tuple}}); canonicalize::Bool = true,
    )
    println(io, chomp(kernel_mlir(f, Base.to_tuple_type(types); canonicalize)))
    return nothing
end
code_mlir(@nospecialize(f), @nospecialize(types::Union{Tuple, Type{<:Tuple}}); kwargs...) =
    code_mlir(stdout, f, types; kwargs...)

# The MLIR of the kernel `f` for `argtypes` as a function of its own, which
# takes what the kernel takes at run time.
function kernel_mlir(@nospecialize(f), @nospecialize(argtypes); canonicalize::Bool = true)
    return @lock GENERATE_LOCK begin
        ctx = context()
        types = IR.Type[mlir_type(ctx, T) for T in argtypes.parameters if !isghost(T)]
        block = IR.Block(types, [loc(ctx) for _ in types])
        compile_kernel!(ctx, block, f, argtypes, IR.Value[IR.argument(block, i) for i in eachindex(types)])
        push!(block, create_op("func.return", loc(ctx)))
        fn = create_op(
            "func.func", loc(ctx);
            regions = [region(block)],
            properties = [
                "sym_name" => IR.Attribute(string(nameof(f)); context = ctx),
                "function_type" => IR.Attribute(IR.FunctionType(types, IR.Type[]; context = ctx)),
            ],
        )
        mod = IR.Module(loc(ctx))
        push!(IR.body(mod), fn)
        IR.verify(IR.Operation(mod)) || error("IRON: generated an invalid MLIR module (see the diagnostics above)")
        canonicalize && canonicalize!(mod, ctx)
        string(IR.Operation(mod))
    end
end

"""
    IRON.code_sequence([io], x)

Print the runtime sequence of the designs of `x` as MLIR: the
`aie.runtime_sequence` operation with the host's transfers, which
[`generate_sequence`](@ref) makes. For a launch on a shape-generic design it is
the sequence of the sizes of the launch, the part of it that is not the same
for all sizes; that one depends on where `aiecc` placed the design, so the
design of a launch that has not run is compiled for it.
"""
function code_sequence(io::IO, d::DesignCode)
    program = if d.ran !== nothing
        d.ran.program
    elseif d.sequence !== nothing
        d.sequence
    elseif d.launch !== nothing && d.generic
        ran!(d).program
    else
        d.program
    end
    println(io, chomp(@lock GENERATE_LOCK generate_sequence(program)))
    return nothing
end

# --- what `aiecc` makes ----------------------------------------------------------------------

"""
    IRON.code_insts([io], x; raw = false)

Print the NPU instructions of the designs of `x`, the stream that the host
hands to the device with every launch, one operation to a line (see
[`Instruction`](@ref)): the registers that are written, by tile and offset,
where the addresses of the host buffers are put in, and which transfers are
waited for. With `raw = true`, the words of the stream.

The instructions are part of a compiled design, so a design that is not
compiled yet is compiled for this, from the on-disk cache if that has it.
"""
function code_insts(io::IO, d::DesignCode; raw::Bool = false)
    insts = ran!(d).insts
    if raw
        for at in 1:8:length(insts)
            println(io, join((string(w; base = 16, pad = 8) for w in insts[at:min(at + 7, end)]), ' '))
        end
        return nothing
    end
    header, instructions = disassemble(insts)
    heading(
        io, "#", "$(length(insts)) words: $(header.operations) operations for a device of \
        $(header.columns) columns and $(header.rows) rows (format $(join(header.version, '.')))",
    )
    foreach(i -> println(io, i), instructions)
    return nothing
end

program_title(name::AbstractString, cores::Vector{String}) =
    "core program $name, of $(length(cores)) core$(length(cores) == 1 ? "" : "s"): $(join(cores, ", "))"

# LLVM IR without the lines that only say where the module was written.
plain_llvm(text::AbstractString) =
    join(Iterators.filter(l -> !startswith(l, "; ModuleID") && !startswith(l, "source_filename"), eachsplit(text, '\n')), '\n')

"""
    IRON.code_llvm([io], x; optimize = true, raw = false, dir = nothing)

Print the LLVM IR of the cores of the designs of `x`: one module for every
distinct program, under a line that names the cores that run it (`aiecc`
compiles the cores that run the same code over buffers of their own once).
`optimize = false` shows the IR as it is translated from MLIR, before `opt`
runs; `raw = true` keeps the lines that name the files of the build.

`aiecc` makes the IR on the way and keeps none of it, so the design is built
again for this, with the on-disk cache off: once for a design, in `dir` or in a
temporary directory (see [`build!`](@ref)). That takes as long as the first
build of the design did.
"""
function code_llvm(
        io::IO, d::DesignCode; optimize::Bool = true, raw::Bool = false,
        dir::Union{Nothing, AbstractString} = nothing,
    )
    where = build!(d; dir)
    for (i, (name, cores)) in enumerate(core_programs(where))
        i > 1 && println(io)
        heading(io, ";", program_title(name, cores))
        text = read(joinpath(where, optimize ? "peano-opted_$name.ll" : "$name.ll"), String)
        raw || (text = plain_llvm(text))
        if get(io, :color, false)::Bool
            InteractiveUtils.print_llvm(io, text)
        else
            print(io, text)
        end
        endswith(text, '\n') || println(io)
    end
    return nothing
end

# The assembly of the core program `name` of the build in `dir`: `llc` as
# `aiecc` ran it for the object, asked for text.
function core_assembly(dir::AbstractString, name::AbstractString)
    arguments = tool_arguments(dir, "llc", "peano-opted_$name.ll")[2:end]
    output = joinpath(dir, "$name.s")
    at = findfirst(==("-o"), arguments)
    at === nothing && error("IRON: `llc` is not called by aiecc as by that of mlir-aie 1.5: no `-o`")
    arguments[at + 1] = output
    arguments = replace(arguments, "--filetype=obj" => "--filetype=asm")
    run_tool(`$(AIE_LLVM_Toolchain_jll.llc()) $arguments`, joinpath(dir, "$name.llc.log"))
    return read(output, String)
end

"""
    IRON.code_native([io], x; dir = nothing)

Print the assembly of the cores of the designs of `x`, for the `aie2p` cores of
an NPU2: one listing for every distinct program, under a line that names the
cores that run it. It is what the compiler of the cores makes of the optimized
LLVM IR ([`IRON.code_llvm`](@ref)), with the options `aiecc` compiles the cores
with. Like the IR it takes a build of the design (see [`build!`](@ref)).
"""
function code_native(io::IO, d::DesignCode; dir::Union{Nothing, AbstractString} = nothing)
    where = build!(d; dir)
    for (i, (name, cores)) in enumerate(core_programs(where))
        i > 1 && println(io)
        heading(io, ";", program_title(name, cores))
        text = core_assembly(where, name)
        print(io, text)
        endswith(text, '\n') || println(io)
    end
    return nothing
end

# --- the forms that all tools share ---------------------------------------------------------

for (tool, comment) in (
        (:code_lowered, "#"), (:code_typed, "#"), (:code_warntype, "#"), (:code_structured, "#"),
        (:code_mlir, "//"), (:code_sequence, "//"), (:code_insts, "#"), (:code_llvm, ";"), (:code_native, ";"),
    )
    @eval begin
        $tool(io::IO, code::DeviceCode; kwargs...) = each_design(d -> $tool(io, d; kwargs...), io, code, $comment)
        $tool(io::IO, x::Union{Program, CompiledProgram, Sequence}; kwargs...) = $tool(io, DesignCode(x); kwargs...)
        $tool(x::Union{DeviceCode, DesignLike}; kwargs...) = $tool(stdout, x; kwargs...)
    end
end

code_npu(x::Union{DeviceCode, DesignCode}; kwargs...) = code_npu(stdout, x; kwargs...)
code_plan(x::Union{DeviceCode, DesignLike}) = code_plan(stdout, x)
code_plan(io::IO, x::Union{Program, CompiledProgram, Sequence}) = code_plan(io, DesignCode(x))

# --- everything, in a directory ----------------------------------------------------------------

"""
    write_code(dir, code::DeviceCode) -> dir

Write everything the tools show of `code` to the directory `dir`, as
[`@device_code`](@ref) does with `dir = ...`:

- `plan.txt`, what [`IRON.code_plan`](@ref) prints;
- for run `r` of statements, `run<r>.record.npu`, `run<r>.fuse.npu` and
  `run<r>.partition.npu` ([`IRON.code_npu`](@ref));
- for every design a directory, `run<r>-launch<l>` or `design<i>`, with
  `lowered.jl`, `typed.jl`, `warntype.txt`, `structured.rir`, `design.mlir`,
  `sequence.mlir`, `insts.txt`, `unopt.ll`, `opt.ll` and `native.asm`, each what
  the tool of that name prints; `insts.bin` and `design.xclbin`, what the
  device is given; and `aiecc`, the directory of the build (see
  [`build!`](@ref)) with the ELF of every core, the design as it is placed and
  routed, and `aiecc.log`.
"""
function write_code(dir::AbstractString, code::DeviceCode)
    isempty(code) && error("IRON: nothing was launched or compiled, so there is nothing to write")
    mkpath(dir)
    plain(f, file) = open(io -> f(IOContext(io, :color => false)), file, "w")
    plain(io -> code_plan(io, code), joinpath(dir, "plan.txt"))
    for (r, run) in enumerate(code.runs), pass in NPU_PASSES
        plain(joinpath(dir, "run$r.$pass.npu")) do io
            show(io, MIME"text/plain"(), npu_ir(run, pass))
            println(io)
        end
    end
    others = 0
    for d in designs(code)
        name = if d.launch === nothing
            "design$(others += 1)"
        else
            r = findfirst(run -> run === d.launch.run, code.runs)
            "run$r-launch$(findfirst(l -> l === d.launch, d.launch.run.launches))"
        end
        sub = joinpath(dir, name)
        mkpath(sub)
        build = build!(d; dir = joinpath(sub, "aiecc"))
        plain(io -> code_lowered(io, d), joinpath(sub, "lowered.jl"))
        plain(io -> code_typed(io, d), joinpath(sub, "typed.jl"))
        plain(io -> code_warntype(io, d), joinpath(sub, "warntype.txt"))
        plain(io -> code_structured(io, d), joinpath(sub, "structured.rir"))
        plain(io -> code_mlir(io, d), joinpath(sub, "design.mlir"))
        plain(io -> code_sequence(io, d), joinpath(sub, "sequence.mlir"))
        plain(io -> code_insts(io, d), joinpath(sub, "insts.txt"))
        plain(io -> code_llvm(io, d; optimize = false, dir = build), joinpath(sub, "unopt.ll"))
        plain(io -> code_llvm(io, d; dir = build), joinpath(sub, "opt.ll"))
        plain(io -> code_native(io, d; dir = build), joinpath(sub, "native.asm"))
        write(joinpath(sub, "insts.bin"), ran!(d).insts)
        write(joinpath(sub, "design.xclbin"), compiled!(d).xclbin)
    end
    return dir
end
