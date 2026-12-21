# Compiling and running a design on the NPU, with no Python in the loop.
#
# Compilation goes through `aiecc` and Peano (see `compiler/aiecc.jl`); it turns
# the generated MLIR into an xclbin and an NPU instruction stream. Everything
# below that -- opening the device, loading the xclbin, allocating XRT buffers and
# launching the kernel -- is XRT, through XRT.jl's CxxWrap wrapper (`XRT.XRTWrap`).
# The NPU launch path is register_xclbin + hw_context + kernel-by-name; the buffer
# objects and the launch context are CxxWrap objects, released by the GC.

# --- XRT.jl bindings ---------------------------------------------------------
# `Bo` is a resident buffer object; `nothing` is a buffer with no device backing
# (an NPUArray built over a plain host array), which has nothing to sync or map.

const Bo = XRT.XRTWrap.BO
const _TO_DEVICE = XRT.XRTWrap.BOSyncDirection.TO_DEVICE
const _FROM_DEVICE = XRT.XRTWrap.BOSyncDirection.FROM_DEVICE

# A buffer of `nbytes` on `dev` in bank `group`. Data buffers are host-only, the
# same default the Python XRTTensor uses; the instruction stream is cacheable.
function _bo_alloc(dev, nbytes::Integer, group, cacheable::Bool)
    flags = cacheable ? XRT.XRTWrap.BOFlags.CACHEABLE : XRT.XRTWrap.BOFlags.HOST_ONLY
    return Bo(dev, Csize_t(nbytes), flags, group)
end

_bo_map(bo::Bo) = XRT.XRTWrap.map(bo)

_bo_sync_to_device(bo::Bo) = (XRT.XRTWrap.sync!(bo, _TO_DEVICE); nothing)
_bo_sync_to_device(::Nothing) = nothing
_bo_sync_from_device(bo::Bo) = (XRT.XRTWrap.sync!(bo, _FROM_DEVICE); nothing)
_bo_sync_from_device(::Nothing) = nothing

# Open the design: register the xclbin, open a hardware context on it and make the
# kernel by name. The three objects are returned together because each must stay
# alive for the kernel to be usable. XRT reads an xclbin only from a file, so the
# bytes are written to a file of their own, which XRT has read in full when the
# `Xclbin` is constructed.
function _open_design(dev, xclbin_bytes::Vector{UInt8}, kernel_name::AbstractString)
    xclbin = mktemp() do path, io
        write(io, xclbin_bytes)
        close(io)
        XRT.XRTWrap.Xclbin(path)
    end
    uuid = XRT.XRTWrap.register_xclbin(dev, xclbin)
    hwctx = XRT.XRTWrap.HwContext(dev, uuid)
    kernel = XRT.XRTWrap.Kernel(hwctx, String(kernel_name))
    return xclbin, hwctx, kernel
end

# The bank XRT assigns to a kernel argument.
_group_id(kernel, argno::Integer) = XRT.XRTWrap.group_id(kernel, Cint(argno))

# Launch: the fixed NPU argument layout is opcode (3), instruction BO, instruction
# word count, then the data BOs in order. Scalars go as 64-bit; XRT copies only as
# many bytes as the kernel's argument declares.
function _run(kernel, instr::Bo, ninstr::Integer, args::Vector{Bo})
    run = XRT.Run(kernel)
    XRT.set_arg!(run, 0, UInt64(3))
    XRT.set_arg!(run, 1, instr)
    XRT.set_arg!(run, 2, UInt64(ninstr))
    for (i, bo) in enumerate(args)
        XRT.set_arg!(run, 2 + i, bo)
    end
    XRT.start(run)
    state = XRT.wait(run)
    # The run holds on to the kernel's hardware context until it is released.
    finalize(run)
    # A launch that the driver gave up on has not written its results.
    state == XRT.XRTWrap.ErtCmdState.COMPLETED || error(
        "IRON: the launch did not complete: the device reports $state. The buffers \
        of its results are not valid"
    )
    return nothing
end

# --- process-wide device -----------------------------------------------------
# One device handle, opened on first use and shared by every buffer and launch --
# the way MLIR-AIE's Python runtime keeps a single `pyxrt.device(0)`. It lives for
# the process; there is nothing to release it against.

const _DEVICE = Ref{Union{XRT.XRTWrap.Device, Nothing}}(nothing)

# Held while the device is opened, while a design is opened or closed, and for the
# whole of a launch. The array runs one design at a time in any case, so tasks
# that launch lose nothing by taking turns, and a design is never closed to make
# room for another while a launch of it is under way.
const DEVICE_LOCK = ReentrantLock()

function _device!()
    return @lock DEVICE_LOCK begin
        if _DEVICE[] === nothing
            _DEVICE[] = XRT.XRTWrap.Device(0)
        end
        _DEVICE[]
    end
end

# --- NPUArray allocation (used by array.jl) ----------------------------------

# Allocate an NPU-resident, host-mapped buffer of shape `dims`, its contents left
# uninitialized. Data buffers are host-only in bank 0, the default the Python
# XRTTensor uses; the caller fills and syncs it. The mapping is wrapped as a
# column-major array over the buffer, so it indexes like any Julia array. The
# buffer object is owned by the NPUArray and freed with it by the GC.
function _npu_empty(::Type{T}, dims::Dims{N}) where {T, N}
    dev = _device!()
    bo = _bo_alloc(dev, prod(dims) * sizeof(T), 0, false)
    data = unsafe_wrap(Array, Ptr{T}(_bo_map(bo)), dims; own = false)
    return NPUArray{T, N}(bo, data)
end

# --- compiled program --------------------------------------------------------

"""
    CompiledProgram

A [`Program`](@ref) lowered to an xclbin plus its NPU instruction stream, ready
to run. Both are held in memory, so a later compile that writes to the same
directory does not change what this design runs. The XRT launch context and the instruction buffer are opened lazily on
the first [`run!`](@ref) and reused thereafter; they are released with the
`CompiledProgram` by the garbage collector.
"""
mutable struct CompiledProgram
    program::Program
    xclbin::Vector{UInt8}
    insts::Vector{UInt32}
    # The launch context and instruction buffer, opened lazily on the first run! and
    # reused. `nothing` until then; the XRT objects are released with the CompiledProgram
    # by the GC. `xclbin_obj` and `hwctx` are held only to keep the kernel usable.
    xclbin_obj::Union{XRT.XRTWrap.Xclbin, Nothing}
    hwctx::Union{XRT.XRTWrap.HwContext, Nothing}
    kernel::Union{XRT.XRTWrap.Kernel, Nothing}
    instr_bo::Union{Bo, Nothing}
end

# The identity of an artifact directory is its content hash, which is the name the
# package manager stores it under. Any other directory (a development override, a
# hand-built toolchain) can change without its path changing, so it has no identity
# a cache key could use.
function artifact_identity(dir::AbstractString)
    name = basename(rstrip(dir, '/'))
    return occursin(r"^[0-9a-f]{40}$", name) ? name : nothing
end

# One byte vector holding both outputs of a compile: the length of the xclbin as a
# little-endian UInt64, the xclbin, then the instruction stream.
function pack_design(xclbin::Vector{UInt8}, insts::Vector{UInt8})
    io = IOBuffer()
    write(io, htol(UInt64(length(xclbin))), xclbin, insts)
    return take!(io)
end

function unpack_design(bytes::Vector{UInt8})
    length(bytes) >= 8 || error("IRON: compiled design is truncated ($(length(bytes)) bytes)")
    n = Int(ltoh(only(reinterpret(UInt64, bytes[1:8]))))
    length(bytes) >= 8 + n ||
        error("IRON: compiled design is truncated: xclbin of $n bytes in $(length(bytes))")
    insts = bytes[(9 + n):end]
    length(insts) % sizeof(UInt32) == 0 ||
        error("IRON: instruction stream is not a whole number of 32-bit words")
    return bytes[9:(8 + n)], collect(reinterpret(UInt32, insts))
end

"""
    in_workdir(f)

`f(dir)` for a new temporary directory `dir`, which is removed when `f` returns
or throws. Only after a tool failed whose log is in the directory (a
[`ToolFailure`](@ref IRON.ToolFailure), whose message names the log) is it left
there, until the process exits.
"""
function in_workdir(f)
    dir = mktempdir()
    result = try
        f(dir)
    catch err
        (err isa ToolFailure && startswith(err.log, dir)) || rm(dir; recursive = true, force = true)
        rethrow()
    end
    rm(dir; recursive = true, force = true)
    return result
end

"""
    compile(program; path = nothing, workdir = nothing, flags = String[], verbose = false,
            cache = true) -> CompiledProgram

Generate `program`'s MLIR, compile it to an NPU xclbin + instruction stream with
`aiecc`/Peano, and wrap the result. `path`, if given, is where the `.mlir` is
written; otherwise it goes under `workdir`. `flags` are passed through to `aiecc`.
The build is made in the directory `workdir`, which keeps `aie.mlir`, `aiecc.log`
and what `aiecc` leaves there. Without one it is made in a temporary directory
that is removed afterwards, unless the build fails with an error that names a log
in it (see `in_workdir`).
`peano` overrides the Peano/llvm-aie install used for per-core codegen and linking
(see [`aiecc_compile`](@ref)).

With `cache = true` the compiled design is kept in Julia's on-disk object cache
(see `CompilerCaching.ObjCache`), keyed on the MLIR, `flags` and the toolchain
artifacts, and a later `compile` of the same design in any session returns it
without running `aiecc`. A toolchain that is not a package-manager artifact has no
content hash to key on, so a design compiled with one is never stored.
"""
function compile(
        p::Program;
        path::Union{Nothing, AbstractString} = nothing,
        workdir::Union{Nothing, AbstractString} = nothing,
        peano::AbstractString = AIE_LLVM_Toolchain_jll.artifact_dir,
        flags::AbstractVector{<:AbstractString} = String[],
        verbose::Bool = false,
        cache::Bool = true,
    )
    workdir === nothing && return in_workdir() do dir
        compile(p; path, workdir = dir, peano, flags, verbose, cache)
    end
    isdir(workdir) || mkpath(workdir)
    mlir = generate_mlir(p)
    mlir_file = path === nothing ? joinpath(workdir, "aie.mlir") : String(path)
    write(mlir_file, mlir)
    xclbin_file = joinpath(workdir, "design.xclbin")
    build = function ()
        xclbin, insts = aiecc_compile(mlir_file; workdir, xclbin = xclbin_file, peano, flags, verbose)
        return pack_design(read(xclbin), read(insts))
    end
    # aiecc, the Peano tools it runs, and xclbinutil from XRT all shape the output.
    toolchain = map(artifact_identity, (mlir_aie_jll.artifact_dir, peano, xrt_jll.artifact_dir))
    packed = if cache && !any(isnothing, toolchain)
        ObjCache.get!(
            build, "IRON/design", toolchain..., join(flags, '\0'), mlir;
            schema = 1, persistable = true,
        )
    else
        build()
    end
    xclbin, insts = unpack_design(packed)
    return CompiledProgram(p, xclbin, insts, nothing, nothing, nothing, nothing)
end

# The designs of this session that hold a hardware context, least recently run
# first. Weak, so that a design nothing else refers to is still released by the GC.
const OPEN_DESIGNS = WeakRef[]

"""
    close_design!(compiled)

Release the hardware context of `compiled` and what was opened with it. The design
stays compiled, and opens again when it is next run.
"""
function close_design!(c::CompiledProgram)
    @lock DEVICE_LOCK begin
        for field in (:instr_bo, :kernel, :hwctx, :xclbin_obj)
            object = getfield(c, field)
            object === nothing || finalize(object)
            setfield!(c, field, nothing)
        end
        filter!(w -> w.value !== nothing && w.value !== c, OPEN_DESIGNS)
    end
    return nothing
end

# The most designs a session keeps open. The device has a limited number of
# hardware contexts (16 on an NPU2) for all the processes that use it.
const MAX_OPEN_DESIGNS = 8

# Close the least recently run design of this session that is still open, if there
# is one, and say whether there was. A design the GC has collected in the meantime
# is skipped: its context went with it.
function close_oldest_design!()
    while !isempty(OPEN_DESIGNS)
        design = popfirst!(OPEN_DESIGNS).value
        design === nothing && continue
        close_design!(design)
        return true
    end
    return false
end

# The message, the only thing XRT's error has to tell it by, with which opening a
# design fails when the device has no hardware context left (`ENOSPC`).
const DEVICE_FULL = "No space left on device"

is_device_full(err) = occursin(DEVICE_FULL, sprint(showerror, err))

# Call `open` until it does not fail for want of a hardware context, closing the
# least recently run design of this session before each new try. Any other error,
# or this one with no design of the session left to close, is rethrown.
function open_evicting(open)
    try
        return open()
    catch err
        (is_device_full(err) && close_oldest_design!()) || rethrow()
    end
    return open_evicting(open)
end

# Open the kernel on first use and cache it. Beyond `MAX_OPEN_DESIGNS`, or when the
# device has no hardware context left, the least recently run design of this
# session is closed to make room, and reopens when it is run again.
function _kernel!(c::CompiledProgram)
    filter!(w -> w.value !== nothing && w.value !== c, OPEN_DESIGNS)
    if c.kernel === nothing
        while length(OPEN_DESIGNS) >= MAX_OPEN_DESIGNS && close_oldest_design!()
        end
        c.xclbin_obj, c.hwctx, c.kernel = open_evicting(() -> _open_design(_device!(), c.xclbin, KERNEL_NAME))
    end
    push!(OPEN_DESIGNS, WeakRef(c))
    return c.kernel
end

# Upload the instruction stream once, into a cacheable buffer in the bank XRT
# assigns to kernel argument 1 (the fixed NPU layout: opcode, instr, count, ...).
function _instr_bo!(c::CompiledProgram, kernel)
    if c.instr_bo === nothing
        gid = _group_id(kernel, 1)
        bo = _bo_alloc(_device!(), sizeof(c.insts), gid, true)
        n = sizeof(c.insts)
        GC.@preserve c unsafe_copyto!(Ptr{UInt8}(_bo_map(bo)), Ptr{UInt8}(pointer(c.insts)), n)
        _bo_sync_to_device(bo)
        c.instr_bo = bo
    end
    return c.instr_bo
end

# The DMAs of a design move the bytes its buffer types describe, so an array of
# fewer elements is read or written past its end, and one of another element type
# is reinterpreted.
function check_arguments(p::Program, arrays)
    length(arrays) == length(p.argtypes) ||
        error("IRON: design takes $(length(p.argtypes)) buffers, got $(length(arrays))")
    for (i, (a, A)) in enumerate(zip(arrays, p.argtypes))
        (eltype(a) === eltype(A) && length(a) == length(A)) || error(
            "IRON: buffer $i of the design is a $A ($(length(A)) elements of \
            $(eltype(A))), but the array passed for it has $(length(a)) elements of \
            $(eltype(a))"
        )
    end
    return nothing
end

"""
    run!(compiled, arrays...; sync=true) -> nothing

Run the design on the NPU and wait for it to finish. `arrays` are the NPU-resident
[`NPUArray`](@ref)s -- one per runtime sequence argument, in order. Their buffers
are used in place; copy results to the host with `Array`.

With `sync = true` every buffer is flushed to the device before the launch and
read back after it, so data written straight into an array's host mapping is seen
by the design. An `NPUArray` is already flushed when it is constructed or written
through `setindex!`, and `Array` reads it back, so `sync = false` is enough when
the buffers are only touched that way; the call then costs the launch alone.

Each array must have the element type and the number of elements of the
[`Tile`](@ref) type the [`Program`](@ref) gives for its buffer; its shape may
differ, since the design sees only its column-major storage.

The first call opens the device and loads the xclbin; later calls reuse them.
Launches from several tasks run one after another.
"""
function run!(c::CompiledProgram, arrays::NPUArray...; sync::Bool = true)
    check_arguments(c.program, arrays)
    flush!()
    foreach(check_defined, arrays)
    @lock DEVICE_LOCK begin
        kernel = _kernel!(c)
        instr = _instr_bo!(c, kernel)

        # The design's resident buffers, in argument order.
        bos = Bo[buffer(a) for a in arrays]
        sync && foreach(_bo_sync_to_device, bos)
        _run(kernel, instr, length(c.insts), bos)
        sync && foreach(_bo_sync_from_device, bos)
    end
    return nothing
end
