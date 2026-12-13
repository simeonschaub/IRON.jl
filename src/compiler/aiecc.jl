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
generation and linking; it defaults to `AIE_LLVM_Toolchain_jll`. Override it to point at
another llvm-aie (e.g. one whose AIE bare-metal runtimes -- `libclang_rt.builtins.a`,
`crt0.o`/`crt1.o`, `libc.a`/`libm.a` -- are present, which `AIE_LLVM_Toolchain_jll` does not
yet ship).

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
    run(cmd)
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
