# Compiling generated MLIR to an NPU xclbin + instruction stream.
#
# This is the Python-free replacement for the compile half of `aie.iron.jit`.
# The whole toolchain comes from JLL artifacts, so nothing outside Julia's
# package depot is needed -- no MLIR-AIE checkout, no ironenv:
#
#   * `mlir_aie_jll` ships the native `aiecc` compile driver (plus `aie-opt` /
#     `aie-translate`). `aiecc` orchestrates the full lowering, links bootgen for
#     PDI generation, and packages the xclbin -- everything the Python `aiecc.py`
#     did, in one executable.
#   * `AIE_LLVM_Toolchain_jll` ships the AIE LLVM fork (`clang`/`lld`/`llc`/`opt`) that `aiecc`
#     shells out to for per-core code generation. It is handed to `aiecc` via
#     `--peano=<dir>`; Peano is `aiecc`'s default core compiler, and the
#     chess/xchesscc path (which needs the proprietary Vitis toolchain) is opt-in.
#
# The outputs requested are `aiecc`'s instruction-sequence + xclbin flow
# (`--get-npu-insts --get-xclbin`, see `tools/aiecc/README.md` in MLIR-AIE).

# The name `aiecc` gives the xclbin's kernel by default (we do not pass
# `--xclbin-kernel-name`); the runtime opens the kernel under the same name.
const KERNEL_NAME = "MLIR_AIE"

# How many lines of a failed tool's output its error shows.
const TOOL_OUTPUT_TAIL = 40

"""
    run_tool(cmd, log)

Run the external tool `cmd` with its output, standard and error, written to the
file `log`, and pass that output on to `stderr` when the tool succeeds.

When it fails, the error names the program and its arguments, the exit status,
the last $TOOL_OUTPUT_TAIL lines of the output and `log`; when it cannot be
started, the program, its arguments and why. It never shows `cmd` itself: a `Cmd`
prints with its environment, which here is the whole environment of the process
plus what the JLL wrapper adds, secrets included.
"""
function run_tool(cmd::Cmd, log::AbstractString)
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
        print(stderr, output)
        return nothing
    end
    lines = split(chomp(output), '\n')
    shown = lines[max(1, end - TOOL_OUTPUT_TAIL + 1):end]
    status = process.termsignal == 0 ? "exit status $(process.exitcode)" :
        "signal $(process.termsignal)"
    error(
        "IRON: `$(join(cmd.exec, ' '))` failed with $status. " *
            (length(lines) > length(shown) ? "The last $(length(shown)) lines of its" : "Its") *
            " output (all of it is in $log):\n" * join(shown, '\n')
    )
end

"""
    aiecc_compile(mlir_file; workdir, xclbin, insts, flags=String[], verbose=false)
        -> (xclbin, insts)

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

`flags` are passed through to `aiecc` verbatim.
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
    isdir(workdir) || mkpath(workdir)
    rm(xclbin; force = true)
    rm(insts; force = true)
    args = String[
        "--peano=$peano",
        "--get-npu-insts", "--npu-insts-name=$(basename(insts))",
        "--get-xclbin", "--xclbin-name=$(basename(xclbin))",
        "--tmpdir=$workdir",
        "--no-progress",            # the one-line progress display assumes a terminal
    ]
    # With a checkpoint, the build stops at the placed and routed design, the
    # xclbin and the instructions, and saves all three under `checkpoint`; the
    # placed design is what instructions for other runtime sequences are made
    # from (see `aiecc_instructions`).
    if checkpoint !== nothing
        rm(checkpoint; force = true, recursive = true)
        push!(
            args, "--checkpoint=$checkpoint",
            "--cut=$CHECKPOINT_IR,$(basename(xclbin)),$(basename(insts))",
        )
    end
    verbose && push!(args, "--verbose")
    append!(args, flags)
    # `aiecc()` yields a Cmd carrying the JLL's library environment; the Peano tools
    # it spawns are found through `--peano` above. `xclbinutil`, the last step that
    # packages the xclbin, is instead located via PATH (or next to aiecc) -- and it
    # ships in `xrt_jll`, a different artifact, so put that bin on PATH. Without it
    # aiecc skips xclbin generation with only a warning and no error. aiecc names
    # its outputs by the names given, and writes them where it runs, so it runs in
    # the directory of the xclbin, which the instructions share.
    dirname(abspath(xclbin)) == dirname(abspath(insts)) ||
        error("IRON: aiecc writes the xclbin and the instructions to one directory")
    xrt_bin = joinpath(xrt_jll.artifact_dir, "bin")
    cmd = addenv(
        Cmd(`$(aiecc()) $(abspath(mlir_file)) $args`; dir = dirname(abspath(xclbin))),
        "PATH" => xrt_bin * ":" * get(ENV, "PATH", ""),
    )
    run_tool(cmd, joinpath(workdir, "aiecc.log"))
    if checkpoint !== nothing
        # A cut build leaves its outputs in the checkpoint only.
        for file in (xclbin, insts)
            saved = joinpath(checkpoint, basename(file), basename(file))
            isfile(saved) && cp(saved, file; force = true)
        end
    end
    # aiecc can exit 0 having generated the NPU instructions but no xclbin -- a
    # failed place/route or core compile that it does not propagate to its exit
    # code. Catch it here, where the design is named, rather than letting it surface
    # later as an opaque "could not open NPU design" at launch.
    isfile(xclbin) || error(
        "IRON: aiecc exited successfully but wrote no xclbin to $xclbin. The device \
        artifacts are incomplete -- usually a place/route or per-core compile that \
        aiecc did not flag. Re-run with `verbose = true` to see its output."
    )
    isfile(insts) || error("IRON: aiecc wrote no instruction stream to $insts")
    return (xclbin, insts)
end

# The edge of aiecc's build graph at which a design is checkpointed: the placed and
# routed design with the addresses of its buffers, from which the instructions of a
# runtime sequence are made and nothing else (see `aiecc --emit-dot`).
const CHECKPOINT_IR = "input_with_addresses.mlir"

"""
    checkpoint_ir(checkpoint) -> String

The placed and routed design that `aiecc_compile` saved in the directory
`checkpoint`, as MLIR text.
"""
checkpoint_ir(dir::AbstractString) = read(joinpath(dir, CHECKPOINT_IR, CHECKPOINT_IR), String)

"""
    splice_sequence(design, sequence) -> String

`design`, the MLIR text of a placed design, with its runtime sequence replaced by
`sequence`, the text of another `aie.runtime_sequence` op. The FIFOs that the
sequence fills and drains are referred to by their names, which the placed
design gives the shim DMA allocations of host FIFOs as `<name>__shim_alloc`.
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
    allocations = Set(m.captures[1] for m in eachmatch(r"aie\.shim_dma_allocation @([\w$.-]+)\(", design))
    renamed = replace(
        sequence, r"@([\w$.-]+)" => function (ref)
            name = ref[2:end]
            name in allocations && return ref
            "$(name)__shim_alloc" in allocations && return "@$(name)__shim_alloc"
            error("IRON: the runtime sequence uses $ref, which the checkpointed design does not allocate")
        end,
    )
    return join([lines[1:(first - 1)]; renamed; lines[(last + 1):end]], '\n')
end

"""
    aiecc_instructions(design, sequence; workdir, peano, flags) -> Vector{UInt32}

The NPU instructions of the runtime sequence `sequence` (the text of an
`aie.runtime_sequence` op) for `design`, the placed design that a checkpointed
build saved (see [`checkpoint_ir`](@ref)): what `aiecc` would make of the design
with this sequence, without placing, routing or compiling anything again. The
sequence must use only what the design has: its FIFOs to and from the host, and
as many host buffers as the sequence it was compiled with.

This resumes `aiecc` from a checkpoint of its own making, whose placed design is
the one given with its sequence replaced.
"""
function aiecc_instructions(
        design::AbstractString, sequence::AbstractString;
        workdir::AbstractString = mktempdir(),
        peano::AbstractString = AIE_LLVM_Toolchain_jll.artifact_dir,
        flags::AbstractVector{<:AbstractString} = String[],
    )
    dir = joinpath(workdir, "checkpoint")
    rm(dir; force = true, recursive = true)
    mkpath(joinpath(dir, CHECKPOINT_IR))
    write(joinpath(dir, CHECKPOINT_IR, CHECKPOINT_IR), splice_sequence(design, sequence))
    # The manifest of a checkpoint cut at the placed design: the command line the
    # graph is rebuilt from, and the one artifact on the cut.
    quoted(s) = "\"" * escape_string(s) * "\""
    argv = [
        "aiecc", "--peano=$peano", "--get-npu-insts", "--npu-insts-name=insts.bin",
        "--no-progress", flags..., "aie.mlir",
    ]
    write(
        joinpath(dir, "manifest.json"), """
        {"argv": [$(join(map(quoted, argv), ", "))],
         "frontier": [{"descriptor": {"items": [{"key": $(quoted(CHECKPOINT_IR)), "path": $(quoted(CHECKPOINT_IR))}]},
                       "dir": $(quoted(CHECKPOINT_IR)), "name": $(quoted(CHECKPOINT_IR))}]}
        """
    )
    insts = joinpath(dir, "insts.bin")
    cmd = Cmd(`$(aiecc()) --resume=manifest.json --get=insts.bin`; dir)
    run_tool(cmd, joinpath(workdir, "aiecc.log"))
    isfile(insts) || error("IRON: aiecc wrote no instruction stream to $insts")
    bytes = read(insts)
    length(bytes) % sizeof(UInt32) == 0 ||
        error("IRON: instruction stream is not a whole number of 32-bit words")
    return collect(reinterpret(UInt32, bytes))
end
