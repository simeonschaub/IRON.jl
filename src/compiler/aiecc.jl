# Compiling generated MLIR to an xclbin and the instructions of its runtime
# sequence. The toolchain is two JLL packages: `mlir_aie_jll` has `aiecc`, which
# lowers the design and packages the xclbin, and `AIE_LLVM_Toolchain_jll` has
# Peano, the LLVM that `aiecc` compiles the code of the cores with
# (`--peano=<dir>`). `aiecc` is asked for both outputs (`--get-npu-insts
# --get-xclbin`, see `tools/aiecc/README.md` in MLIR-AIE).

# The name `aiecc` gives the xclbin's kernel by default (we do not pass
# `--xclbin-kernel-name`); the runtime opens the kernel under the same name.
const KERNEL_NAME = "MLIR_AIE"

# How many lines of a failed tool's output its error shows.
const TOOL_OUTPUT_TAIL = 40

# The flags of every build. The optimizer of a core's code makes a loop that
# copies memory a `memcpy`, and one of more than 2 KB becomes a call, which was
# measured to take about twenty times as long as the loop with its vectors. So it
# is told to keep the loop, as `aiecc` tells it for those that fill memory.
const CORE_FLAGS = ["--Xopt=-disable-loop-idiom-memcpy"]

# The packages of the toolchain and the first build of each whose cores compute what their
# kernels say. The compat bounds of a package cannot name a build.
const TOOLCHAIN_BUILDS = (mlir_aie_jll => v"1.5.0+3", AIE_LLVM_Toolchain_jll => v"22.0.0+3")

# It is an error if a package of the toolchain that a design is compiled with is older than
# `TOOLCHAIN_BUILDS` asks for. Peano's is not used with another Peano in `peano`.
function check_toolchain(peano; builds = TOOLCHAIN_BUILDS)
    for (package, first_build) in builds
        package === AIE_LLVM_Toolchain_jll && peano != package.artifact_dir && continue
        version = pkgversion(package)
        (version === nothing || version >= first_build) || error(
            "IRON: $(nameof(package)) $version is loaded and $first_build is needed: with older \
            builds, cores can compute wrong values. Update both packages of the toolchain with \
            `import Pkg; Pkg.update([\"mlir_aie_jll\", \"AIE_LLVM_Toolchain_jll\"])`, and start Julia again."
        )
    end
    return nothing
end

"""
    run_tool(cmd, log; show = false)

Run the external tool `cmd` with its output, standard and error, written to the
file `log`. The output of a tool that succeeds is for whoever asks for it: it is
passed on to `stderr` with `show`, which is `verbose = true` of
[`compile`](@ref), and it is a message at the debug level otherwise
(`JULIA_DEBUG=IRON`). `aiecc` warns about much that is as it should be, and
names what it wrote, with every build.

When it fails, the error names the program and its arguments, the exit status,
the last $TOOL_OUTPUT_TAIL lines of the output and `log`; when it cannot be
started, the program, its arguments and why. It never shows `cmd` itself: a `Cmd`
prints with its environment, which here is the whole environment of the process
plus what the JLL wrapper adds, secrets included.
"""
function run_tool(cmd::Cmd, log::AbstractString; show::Bool = false)
    # Base's error for a process that cannot be started shows the `Cmd`, so it is
    # replaced, outside the `catch` so that it is not shown as the cause either.
    code = nothing
    process = open(log, "w") do io
        try
            run(pipeline(ignorestatus(cmd); stdout = io, stderr = io))
        catch err
            err isa Base.IOError || rethrow()
            code = err.code
            nothing
        end
    end
    code === nothing || error(
        "IRON: could not start `$(join(cmd.exec, ' '))`: $(Base.struverror(code)) \
        ($(Base.uverrorname(code)))"
    )
    output = read(log, String)
    if success(process)
        if show
            print(stderr, output)
        elseif !isempty(output)
            @debug "IRON: `$(basename(first(cmd.exec)))` succeeded" log output = Text(output)
        end
        return nothing
    end
    lines = split(chomp(output), '\n')
    shown = lines[max(1, end - TOOL_OUTPUT_TAIL + 1):end]
    status = process.termsignal == 0 ? "exit status $(process.exitcode)" :
        "signal $(process.termsignal)"
    throw(
        ToolFailure(
            abspath(log), "IRON: `$(join(cmd.exec, ' '))` failed with $status. " *
                (length(lines) > length(shown) ? "The last $(length(shown)) lines of its" : "Its") *
                " output (all of it is in $log):\n" * join(shown, '\n')
        )
    )
end

"""
    IRON.ToolFailure

The error of an external tool that failed, such as `aiecc`: its message, and the
log of the tool's output, which the message names.
"""
struct ToolFailure <: Exception
    log::String
    message::String
end
Base.showerror(io::IO, err::ToolFailure) = print(io, err.message)

"""
    aiecc_compile(mlir_file; workdir, xclbin, insts, flags = String[], verbose = false,
                  checkpoint = nothing) -> (xclbin, insts)

Compile the AIE MLIR in `mlir_file` to an NPU `xclbin` and its NPU instruction
stream (`insts`, a little-endian `UInt32` blob), returning the two paths.

`aiecc` emits the kernel under the default name `MLIR_AIE`, which is what the
runtime opens. Intermediate build products land in `workdir`. Files already at
`xclbin` and `insts` are removed first, so that what is returned was written by
this compile.

`peano` is the Peano/llvm-aie install `aiecc` shells out to for per-core code
generation and linking; it defaults to `AIE_LLVM_Toolchain_jll`. Its compiler-rt
builtins (`libclang_rt.builtins.a`) are linked into every core, and the kernel
compiler calls their floating-point routines by name. Override it to point at
another llvm-aie.

`flags` are passed through to `aiecc` verbatim, after those of every build
(`CORE_FLAGS`). `aiecc` runs in the directory of `xclbin`, `workdir` by default,
and relative paths in `flags` and `peano` are taken from there.

With `checkpoint`, a directory, `aiecc` also saves the build there as it stands
at the placed and routed design (see [`read_checkpoint`](@ref)).
"""
function aiecc_compile(
        mlir_file::AbstractString;
        workdir::AbstractString = mktempdir(),
        xclbin::AbstractString = joinpath(workdir, "design.xclbin"),
        insts::AbstractString = joinpath(workdir, "insts.bin"),
        peano::AbstractString = AIE_LLVM_Toolchain_jll.artifact_dir,
        flags::AbstractVector{<:AbstractString} = String[],
        verbose::Bool = false,
        checkpoint::Union{Nothing, AbstractString} = nothing,
    )
    # `aiecc` runs in the directory of the xclbin, where a relative path means another directory.
    workdir = abspath(workdir)
    isdir(workdir) || mkpath(workdir)
    rm(xclbin; force = true)
    rm(insts; force = true)
    # `aiecc` names its outputs by the names given and writes them where it runs,
    # so it runs in the directory of the xclbin, which the instructions share.
    dirname(abspath(xclbin)) == dirname(abspath(insts)) ||
        error("IRON: aiecc writes the xclbin and the instructions to one directory")
    directory = dirname(abspath(xclbin))
    args = String[
        "--peano=$peano",
        "--get-npu-insts", "--npu-insts-name=$(basename(insts))",
        "--get-xclbin", "--xclbin-name=$(basename(xclbin))",
        "--tmpdir=$workdir",
        "--no-progress",            # the one-line progress display assumes a terminal
    ]
    # With a checkpoint, the build stops at the placed and routed design, the
    # xclbin and the instructions, and saves all three; the placed design is
    # what instructions for other runtime sequences are made from (see
    # `aiecc_instructions`). The command line is recorded in the checkpoint and
    # used again wherever it is resumed, so its paths are relative.
    built = joinpath(workdir, "built")
    if checkpoint !== nothing
        rm(built; force = true, recursive = true)
        rm(checkpoint; force = true, recursive = true)
        args[findfirst(startswith("--tmpdir="), args)] = "--tmpdir=$(relpath(workdir, directory))"
        push!(
            args, "--checkpoint=$(relpath(built, directory))",
            "--cut=$CHECKPOINT_IR,$(basename(xclbin)),$(basename(insts))",
        )
    end
    verbose && push!(args, "--verbose")
    append!(args, CORE_FLAGS, flags)
    # `aiecc()` yields a Cmd carrying the JLL's library environment; the Peano tools
    # it spawns are found through `--peano` above. `xclbinutil`, the last step that
    # packages the xclbin, ships in `xrt_jll`, a different artifact. Without it
    # aiecc skips xclbin generation with only a warning and no error.
    push!(args, "--xclbinutil-path=$(joinpath(xrt_jll.artifact_dir, "bin", "xclbinutil"))")
    input = checkpoint === nothing ? abspath(mlir_file) : relpath(mlir_file, directory)
    cmd = Cmd(`$(aiecc()) $input $args`; dir = directory)
    log = joinpath(workdir, "aiecc.log")
    run_tool(cmd, log; show = verbose)
    if checkpoint !== nothing
        # A cut build leaves its outputs in the checkpoint only.
        for file in (xclbin, insts)
            saved = joinpath(built, basename(file), basename(file))
            isfile(saved) && cp(saved, file; force = true)
        end
        # The checkpoint that other sequences resume is cut at the placed design
        # alone: `aiecc` makes it of the one it just wrote, which takes no build.
        recut = Cmd(
            `$(aiecc()) --resume=$(relpath(joinpath(built, CHECKPOINT_MANIFEST), directory)) --cut=$CHECKPOINT_IR --checkpoint=$(relpath(checkpoint, directory))`;
            dir = directory,
        )
        run_tool(recut, joinpath(workdir, "aiecc-checkpoint.log"); show = verbose)
    end
    # aiecc can exit 0 having generated the NPU instructions but no xclbin -- a
    # failed place/route or core compile that it does not propagate to its exit
    # code. Catch it here, where the design is named, rather than letting it surface
    # later as an opaque "could not open NPU design" at launch.
    isfile(xclbin) || throw(
        ToolFailure(
            abspath(log), "IRON: aiecc exited successfully but wrote no xclbin to $xclbin. \
            The device artifacts are incomplete -- usually a place/route or per-core \
            compile that aiecc did not flag. Its output is in $log."
        )
    )
    isfile(insts) || error("IRON: aiecc wrote no instruction stream to $insts")
    return (xclbin, insts)
end

# The edge of aiecc's build graph at which a design is checkpointed: the placed and
# routed design with the addresses of its buffers, from which the instructions of a
# runtime sequence are made and nothing else (see `aiecc --emit-dot`).
const CHECKPOINT_IR = "input_with_addresses.mlir"

# The file of a checkpoint that `aiecc --resume` is given.
const CHECKPOINT_MANIFEST = "manifest.json"

"""
    Checkpoint

What `aiecc` saved of a build that was cut at the placed and routed design (see
`aiecc --checkpoint` and `--cut` in `tools/aiecc/README.md` of MLIR-AIE):
`design`, the placed design as MLIR text, `manifest`, the file `aiecc` wrote to
resume the build from, kept as it is, and `insts`, the name the build gives its
instructions. [`aiecc_instructions`](@ref) resumes it with another runtime
sequence in the design.
"""
struct Checkpoint
    manifest::String
    design::String
    insts::String
end

"""
    read_checkpoint(dir, insts) -> Checkpoint

The checkpoint that `aiecc_compile` saved in the directory `dir`, of a build that
names its instructions `insts`. A checkpoint is `manifest.json` and, for the
edge it was cut at, a directory of the edge's name with the file of that name;
anything else is an `aiecc` that this version of IRON does not know how to
resume.
"""
function read_checkpoint(dir::AbstractString, insts::AbstractString)
    manifest = joinpath(dir, CHECKPOINT_MANIFEST)
    design = joinpath(dir, CHECKPOINT_IR, CHECKPOINT_IR)
    (isfile(manifest) && isfile(design)) || error(
        "IRON: aiecc's checkpoint in $dir is not laid out as that of mlir-aie 1.5: \
        $CHECKPOINT_MANIFEST and $CHECKPOINT_IR/$CHECKPOINT_IR are expected, and it \
        holds $(isdir(dir) ? join(readdir(dir), ", ") : "nothing")"
    )
    text = read(manifest, String)
    # The manifest is aiecc's to write and read. All IRON needs of it is that it
    # resumes at the placed design and nowhere else.
    count("\"name\"", text) == 1 && occursin("\"$CHECKPOINT_IR\"", text) || error(
        "IRON: aiecc's checkpoint in $dir does not resume at $CHECKPOINT_IR alone; \
        its manifest is\n$text"
    )
    return Checkpoint(text, read(design, String), String(insts))
end

"""
    relocate_manifest(manifest; artifacts) -> String

`manifest`, the text of a checkpoint's `manifest.json`, with the toolchain where
it is now. `aiecc` records the command line of the build in the manifest and
resumes with it, and that names `aiecc` itself, `--peano` and `xclbinutil` by
their absolute paths as they were where the design was built. A checkpoint is kept on disk with
its design (see [`compile`](@ref)), and the depot may since have been moved, or
the cache copied to another machine. An artifact is the same wherever it is, and
its directory is named by its content hash, so every path into a directory of
that name is replaced by the path into the artifact of that hash among
`artifacts`, the toolchain's as they are installed now: up to the first
directory of the path that has the hash of one of them for its name. Other
paths, a toolchain that is not an artifact for one, stay as they are.

A path is in a JSON string, and starts at the start of the string, after the `=`
of a leading `--flag=`, or after a `:` of a list that is followed by a `/`; so a
depot path may have `=` in it, and `:` that is not followed by a `/`.
"""
function relocate_manifest(
        manifest::AbstractString;
        artifacts = (mlir_aie_jll.artifact_dir, AIE_LLVM_Toolchain_jll.artifact_dir, xrt_jll.artifact_dir),
    )
    here = Dict{String, String}()
    for dir in artifacts
        hash = artifact_identity(dir)
        hash === nothing || (here[hash] = rstrip(dir, '/'))
    end
    # A string that needs escaping is left to fail as it is.
    return replace(manifest, r"\"[^\"\\]*\"" => string -> "\"" * relocate_paths(string[2:(end - 1)], here) * "\"")
end

# `sequence` with the transfers of memory tiles that keep what they are sent (see `kept.jl`) on
# the buffers, locks, tiles and channels of `design`. Several links can be on one tile, so the
# channels of a link are those of the tasks that use its buffer.
function placed_tasks(design::AbstractString, sequence::AbstractString)
    # Each `placed_op` is a line of its own. Its value is a number, such as `%3`, which is not its
    # name in `design`.
    for m in eachmatch(r"\h*(%\d+) = \"iron\.placed\"\(\) <\{sym_name = \"([^\"]+)\"\}>.*\n", sequence)
        number, name = m
        placed = match(Regex("(%\\S+) = aie\\.(?:buffer|lock)\\(.*sym_name = \"\\Q$name\\E\""), design)
        placed === nothing && error("IRON: the runtime sequence uses \"$name\" of a memory tile, which the checkpointed design does not have")
        value = placed[1]
        sequence = replace(replace(sequence, m.match => ""), Regex("$number\\b") => value)
        endswith(name, "_kept") || continue
        link = chopsuffix(name, "_kept")
        for (endpoint, way, direction) in (("$(link)_recv", "S2MM", 0), ("$(link)_send", "MM2S", 1))
            task = Regex("\"aiex\\.dma_configure_task_for\"\\(\\) <\\{alloc = \\Q$(symbol_ref(endpoint))\\E(?=[,}])(.*?)\\}> \\(\\{(.*?)\\}\\) : \\(\\)", "s")
            occursin(task, sequence) || continue
            on = match(Regex("aiex\\.dma_configure_task\\((%\\S+), $way, (\\d+)\\) \\{[^}]*?aie\\.dma_bd\\(\\Q$value\\E "), design)
            on === nothing && error("IRON: the runtime sequence uses \"$endpoint\", which the checkpointed design has no channel for")
            tile, channel = on
            sequence = replace(
                sequence, task => SubstitutionString(
                    "\"aiex.dma_configure_task\"($tile) <{channel = $channel : i32, direction = $direction : i32\\1}> ({\\2}) : (index)"
                )
            )
        end
    end
    return sequence
end

# The paths of the text of a JSON string `text`, each with the artifact of
# `here` (by hash) that it is into where that is now.
function relocate_paths(text::AbstractString, here::Dict{String, String})
    starts = [1]
    flag = match(r"^--[\w-]+=", text)
    flag === nothing || push!(starts, ncodeunits(flag.match) + 1)
    append!(starts, (m.offset + 1 for m in eachmatch(r":(?=/)", text)))
    sort!(unique!(starts))
    ends = [starts[2:end] .- 1; ncodeunits(text)]
    parts = map(zip(starts, ends)) do (first, last)
        path = text[first:last]
        # The separator of the list, if any, stays where it is.
        separator = endswith(path, ':') && last < ncodeunits(text) ? ":" : ""
        path = chop(path; tail = ncodeunits(separator))
        startswith(path, '/') || return path * separator
        names = split(path, '/')
        at = findfirst(name -> haskey(here, name), names)
        at === nothing && return path * separator
        dir = here[names[at]]
        occursin(r"[\"\\]", dir) && return path * separator
        return join([dir; names[(at + 1):end]], '/') * separator
    end
    return join(parts)
end

# A reference to a symbol in MLIR's text: `@name`, or `@"name"` for a name that is
# not an identifier, such as one with a `-` or that starts with a digit.
const SYMBOL = raw"@(?:\"(?:[^\"\\]|\\.)*\"|[A-Za-z_][\w$.]*)"
symbol_name(ref::AbstractString) = startswith(ref, "@\"") ? unescape_string(ref[3:(end - 1)]) : ref[2:end]
symbol_ref(name::AbstractString) = occursin(r"^[A-Za-z_][\w$.]*$", name) ? "@$name" : "@\"$(escape_string(name))\""

"""
    splice_sequence(design, sequence) -> String

`design`, the MLIR text of a placed design, with its runtime sequence replaced by
`sequence`, the text of another `aie.runtime_sequence` op. The FIFOs that the
sequence fills and drains are referred to by their names, which the placed
design gives the shim DMA allocations of host FIFOs as `<name>__shim_alloc`, or
as they are. A FIFO whose name ends in `__shim_alloc` could be taken for another
one, and is an error.
"""
function splice_sequence(design::AbstractString, sequence::AbstractString)
    lines = split(design, '\n')
    first = findfirst(l -> startswith(lstrip(l), "aie.runtime_sequence"), lines)
    first === nothing && error("IRON: the checkpointed design has no runtime sequence")
    count(l -> startswith(lstrip(l), "aie.runtime_sequence"), lines) == 1 ||
        error("IRON: the checkpointed design has more than one runtime sequence")
    # The op ends on the first line after which its braces are balanced again;
    # braces in string literals do not count.
    depth, last = 0, nothing
    for i in first:length(lines)
        quoted, escaped = false, false
        for ch in lines[i]
            if quoted
                escaped ? (escaped = false) : ch == '\\' ? (escaped = true) : ch == '"' && (quoted = false)
            elseif ch == '"'
                quoted = true
            elseif ch == '{'
                depth += 1
            elseif ch == '}'
                depth -= 1
            end
        end
        if depth == 0 && i > first
            last = i
            break
        end
    end
    last === nothing && error("IRON: the runtime sequence of the checkpointed design does not end")
    allocations = Set(symbol_name(m.captures[1]) for m in eachmatch(Regex("aie\\.shim_dma_allocation ($SYMBOL)\\("), design))
    renamed = replace(
        placed_tasks(design, sequence), Regex(SYMBOL) => function (ref)
            name = symbol_name(ref)
            endswith(name, "__shim_alloc") && error(
                "IRON: the runtime sequence uses $ref, and a FIFO whose name ends in \
                `__shim_alloc` could be taken for another one in the placed design; rename it"
            )
            name in allocations && return ref
            "$(name)__shim_alloc" in allocations && return symbol_ref("$(name)__shim_alloc")
            error("IRON: the runtime sequence uses $ref, which the checkpointed design does not allocate")
        end,
    )
    return join([lines[1:(first - 1)]; renamed; lines[(last + 1):end]], '\n')
end

"""
    aiecc_instructions(checkpoint, sequence; workdir) -> Vector{UInt32}

The NPU instructions of the runtime sequence `sequence` (the text of an
`aie.runtime_sequence` op) for the design of `checkpoint`, a [`Checkpoint`](@ref)
of a build: what `aiecc` would make of the design with this sequence, without
placing, routing or compiling anything again. The sequence must use only what
the design has: its FIFOs to and from the host, and as many host buffers as the
sequence it was compiled with.

This is `aiecc --resume` on the checkpoint as `aiecc` saved it, in which the
placed design has its sequence replaced: an intermediate result that is changed
before the build goes on, which is what a checkpoint is for. The build goes on
with the command line of the one that was cut, so with its flags and toolchain,
where the toolchain is now ([`relocate_manifest`](@ref)).
"""
function aiecc_instructions(
        checkpoint::Checkpoint, sequence::AbstractString;
        workdir::Union{Nothing, AbstractString} = nothing,
    )
    workdir === nothing &&
        return in_workdir(dir -> aiecc_instructions(checkpoint, sequence; workdir = dir))
    dir = joinpath(workdir, "resumed")
    rm(dir; force = true, recursive = true)
    mkpath(joinpath(dir, "checkpoint", CHECKPOINT_IR))
    write(joinpath(dir, "checkpoint", CHECKPOINT_MANIFEST), relocate_manifest(checkpoint.manifest))
    write(
        joinpath(dir, "checkpoint", CHECKPOINT_IR, CHECKPOINT_IR),
        splice_sequence(checkpoint.design, sequence),
    )
    insts = joinpath(dir, checkpoint.insts)
    cmd = Cmd(`$(aiecc()) --resume=checkpoint/$CHECKPOINT_MANIFEST --get=$(checkpoint.insts)`; dir)
    run_tool(cmd, joinpath(workdir, "aiecc.log"))
    isfile(insts) || error(
        "IRON: aiecc resumed the checkpoint and wrote no instructions to $insts; \
        this version of IRON resumes checkpoints as mlir-aie 1.5 does"
    )
    bytes = read(insts)
    length(bytes) % sizeof(UInt32) == 0 ||
        error("IRON: instruction stream is not a whole number of 32-bit words")
    return collect(reinterpret(UInt32, bytes))
end
