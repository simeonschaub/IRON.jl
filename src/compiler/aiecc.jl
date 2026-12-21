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
    )
    isdir(workdir) || mkpath(workdir)
    rm(xclbin; force = true)
    rm(insts; force = true)
    args = String[
        "--peano=$peano",
        "--get-npu-insts", "--npu-insts-name=$insts",
        "--get-xclbin", "--xclbin-name=$xclbin",
        "--tmpdir=$workdir",
        "--no-progress",            # the one-line progress display assumes a terminal
    ]
    verbose && push!(args, "--verbose")
    append!(args, flags)
    # `aiecc()` yields a Cmd carrying the JLL's library environment; the Peano tools
    # it spawns are found through `--peano` above. `xclbinutil`, the last step that
    # packages the xclbin, is instead located via PATH (or next to aiecc) -- and it
    # ships in `xrt_jll`, a different artifact, so put that bin on PATH. Without it
    # aiecc skips xclbin generation with only a warning and no error.
    xrt_bin = joinpath(xrt_jll.artifact_dir, "bin")
    cmd = addenv(`$(aiecc()) $mlir_file $args`, "PATH" => xrt_bin * ":" * get(ENV, "PATH", ""))
    log = joinpath(workdir, "aiecc.log")
    run_tool(cmd, log; show = verbose)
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
