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
function _run(kernel, instr::Bo, ninstr::Integer, arrays)
    run = XRT.Run(kernel)
    XRT.set_arg!(run, 0, UInt64(3))
    XRT.set_arg!(run, 1, instr)
    XRT.set_arg!(run, 2, UInt64(ninstr))
    for (i, a) in enumerate(arrays)
        XRT.set_arg!(run, 2 + i, buffer(a))
    end
    state = _wait_for(run, arrays)
    # The run holds on to the kernel's hardware context until it is released.
    finalize(run)
    # A launch that the driver gave up on has not written its results.
    state == XRT.XRTWrap.ErtCmdState.COMPLETED || error(
        "IRON: the launch did not complete: the device reports $state. The buffers \
        of its results are not valid"
    )
    return nothing
end

# The arrays made by `unsafe_wrap` of launches that are not known to have ended. The
# driver keeps the memory of its own buffers while the NPU uses it, but not that of
# an `Array`, so they are kept for as long as the process runs.
const UNFINISHED = NPUArray[]

# Start `run`, a launch on `arrays`, and wait until it ends. The caller holds
# `DEVICE_LOCK`, so one task at a time adds to `UNFINISHED`.
function _wait_for(run, arrays)
    state = nothing
    try
        GC.@preserve arrays begin
            XRT.start(run)
            state = XRT.wait(run)
        end
    finally
        state == XRT.XRTWrap.ErtCmdState.COMPLETED || foreach(arrays) do a
            a.shared.wrapped && !any(b -> b === a, UNFINISHED) && push!(UNFINISHED, a)
        end
    end
    return state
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

# An NPU buffer of the memory of `A`, which starts at a multiple of a page and
# has at least one byte: a host-only buffer over the user's pointer, the one
# kind that the driver takes one for. The array's `data` is an array of the memory of
# `A`, so the memory is there while the array is. The buffer may be freed after the memory:
# that does not touch the memory.
function _npu_wrap(A::Array{T, N}) where {T, N}
    dev = _device!()
    bo = Bo(dev, Ptr{Nothing}(pointer(A)), Csize_t(sizeof(A)), XRT.XRTWrap.BOFlags.HOST_ONLY, 0)
    return NPUArray{T, N}(SharedBuffer(bo; wrapped = true), reshape(A, size(A)), A)
end

# Launch on `arrays`, the buffers of the design in argument order, and sync around
# it: all of them with `sync`, and otherwise those of an `Array` of the user's, which
# the host writes and reads without a sync of its own.
function _launch(kernel, instr::Bo, ninstr::Integer, arrays, sync::Bool)
    synced = filter(a -> sync || a.shared.wrapped, arrays)
    foreach(a -> _bo_sync_to_device(buffer(a)), synced)
    foreach(a -> a.shared.current = false, arrays)
    _run(kernel, instr, ninstr, arrays)
    foreach(sync_from_device!, synced)
    return nothing
end

# --- compiled program --------------------------------------------------------

"""
    CompiledProgram

A [`Program`](@ref) lowered to an xclbin plus its NPU instruction stream, ready
to run. Both are held in memory, so a later compile that writes to the same
directory does not change what this design runs. A program compiled with
`checkpoint = true` also keeps its placed design, from which
[`instructions`](@ref) makes the instructions of other runtime sequences that run
on the same xclbin. The XRT launch context and the instruction buffer are opened lazily on
the first [`run!`](@ref) and reused thereafter; they are released by
[`close_design!`](@ref), or with the `CompiledProgram` by the garbage collector.
"""
mutable struct CompiledProgram
    program::Program
    xclbin::Vector{UInt8}
    insts::Vector{UInt32}
    # What `aiecc` saved of the build at the placed and routed design, kept when
    # the program was compiled with `checkpoint = true` so that other runtime
    # sequences can be run on it (see `instructions`); `nothing` otherwise.
    checkpoint::Union{Nothing, Checkpoint}
    # The launch context and instruction buffer, opened lazily on the first run! and
    # reused. `nothing` until then; the XRT objects are released with the CompiledProgram
    # by the GC. `xclbin_obj` and `hwctx` are held only to keep the kernel usable.
    xclbin_obj::Union{XRT.XRTWrap.Xclbin, Nothing}
    hwctx::Union{XRT.XRTWrap.HwContext, Nothing}
    kernel::Union{XRT.XRTWrap.Kernel, Nothing}
    instr_bo::Union{Bo, Nothing}
    # The `Sequence`s that have an instruction buffer on this design while it is
    # open, which is closed with it. Weak: a sequence nothing else refers to is
    # released by the GC.
    sequences::Vector{WeakRef}
end

# A design that is not open.
CompiledProgram(program, xclbin, insts, checkpoint = nothing) =
    CompiledProgram(program, xclbin, insts, checkpoint, nothing, nothing, nothing, nothing, WeakRef[])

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

# Byte vectors end to end, each after its length as a little-endian UInt64.
function pack_parts(parts::AbstractVector{<:AbstractVector{UInt8}})
    io = IOBuffer()
    for part in parts
        write(io, htol(UInt64(length(part))), part)
    end
    return take!(io)
end

function unpack_parts(bytes::Vector{UInt8})
    parts = Vector{UInt8}[]
    at = 1
    while at <= length(bytes)
        at + 7 <= length(bytes) || error("IRON: compiled design is truncated")
        n = Int(ltoh(only(reinterpret(UInt64, bytes[at:(at + 7)]))))
        at + 7 + n <= length(bytes) || error("IRON: compiled design is truncated")
        push!(parts, bytes[(at + 8):(at + 7 + n)])
        at += 8 + n
    end
    return parts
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

# Held while a design or a runtime sequence is turned into MLIR by `compile`
# and `instructions`: tasks build their designs at the same time (see `once!`),
# `aiecc` running for each, but the kernel compiler works for one at a time.
const GENERATE_LOCK = ReentrantLock()

"""
    ProgramOverflow <: Exception

The code of `core` does not fit the program memory of its tile, by `bytes` bytes
(`nothing` if the linker did not say by how many): what [`compile`](@ref) throws
for such a design. Only the code can shrink, so a design needs less of it in a
core: fewer or smaller functions in a worker. A core of a launch of
[`@fuse`](@ref) holds the code of all its products or convolutions with the
functions fused into them. Stages whose kernels are too much code together run
as shorter launches; what is still too much is this error.
"""
struct ProgramOverflow <: Exception
    core::String
    bytes::Union{Nothing, Int}
end

function Base.showerror(io::IO, err::ProgramOverflow)
    print(io, "IRON: the code of core ", err.core, " is ")
    print(io, err.bytes === nothing ? "larger than" : "$(err.bytes) bytes larger than")
    print(
        io, " the program memory of its tile. Only the code can shrink. In a design \
        of your own, put fewer or smaller functions into the worker. Under `@fuse`, \
        a core holds the matrix products or convolutions of a launch and the \
        functions fused into them: fuse fewer or simpler functions into each, or \
        put fewer of them into one `@fuse` expression.",
    )
    return nothing
end

"""
    StackShortfall <: Exception

A core of a design needs `needed` bytes of stack and has `given`: what
[`compile`](@ref) throws for such a design. In a design of your own, raise the
`stack_size` of the [`Worker`](@ref). The stack of a tile kernel is what its tiles
leave of the memory of a core, so it needs smaller tiles.
"""
struct StackShortfall <: Exception
    needed::Int
    given::Int
end

Base.showerror(io::IO, err::StackShortfall) = print(
    io, "IRON: a core needs $(err.needed) bytes of stack and has $(err.given). In a design of your \
    own, raise the `stack_size` of its `Worker`, or have its kernel keep fewer vectors at a time.",
)

# What `aiecc` wrote to `log` about a core whose code is larger than its program
# memory, the one that is over by the most, or `nothing`. The linker's line with
# the number of bytes comes before `aiecc`'s that names the core.
function program_overflow(log::AbstractString)
    isfile(log) || return nothing
    worst, bytes = nothing, nothing
    for line in eachline(log)
        over = match(r"will not fit in region 'program': overflowed by (\d+) bytes", line)
        over === nothing || (bytes = parse(Int, over.captures[1]))
        found = match(r"aiecc: core (\S+): its code exceeds the tile's program memory", line)
        found === nothing && continue
        if worst === nothing || (bytes !== nothing && (worst.bytes === nothing || bytes > worst.bytes))
            worst = ProgramOverflow(found.captures[1], bytes)
        end
        bytes = nothing
    end
    return worst
end

# What `aiecc` wrote to `log` about a core whose stack is too small: the
# `StackShortfall`, or `nothing`.
function stack_shortfall(log::AbstractString)
    isfile(log) || return nothing
    for line in eachline(log)
        found = match(r"stack_size = (\d+) is insufficient: this core needs (\d+) bytes", line)
        found === nothing && continue
        return StackShortfall(parse(Int, found.captures[2]), parse(Int, found.captures[1]))
    end
    return nothing
end

# The on-disk records that a design does not fit its cores: the namespaces of the
# object cache, and what is stored of the errors.
const OVERFLOW_NAMESPACE = "IRON/program-overflow"
pack_overflow(err::ProgramOverflow) =
    Vector{UInt8}(string(err.core, '\0', something(err.bytes, "")))
function unpack_overflow(bytes::Vector{UInt8})
    core, over = split(String(copy(bytes)), '\0')
    return ProgramOverflow(core, isempty(over) ? nothing : parse(Int, over))
end
const STACK_NAMESPACE = "IRON/stack-shortfall"
pack_shortfall(err::StackShortfall) = Vector{UInt8}(reinterpret(UInt8, Int64[err.needed, err.given]))
unpack_shortfall(bytes::Vector{UInt8}) = StackShortfall(reinterpret(Int64, bytes)...)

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
    cached_build(build, namespace, fields...; schema) -> Vector{UInt8}

What the object cache holds under `fields` in `namespace`, or the bytes that
`build()` returns, which are stored there then.

The cache has a budget of bytes that it shares with Julia's compiled code
(`JULIA_OBJCACHE_CAPACITY`). When a write goes over it, entries are removed
until a quarter of the budget is free: first those that were never read
since they were stored, oldest first, then the others by their last read. A
build that was just stored is such an entry, so it would go before every
design that any session has loaded, and the session after this one would
build it again. So a build is read once after it is stored, which makes it
the entry that was read last.

That holds for the store that CompilerCaching keeps itself, which Julia 1.13
and earlier use: it has written an entry when `put!` returns. The store of a
Julia that has one of its own queues its writes and has no way to wait for
them, so the read may come before the entry is there, and then changes
nothing.
"""
function cached_build(build, namespace::AbstractString, fields...; schema::Integer)
    built = false
    bytes = ObjCache.get!(namespace, fields...; schema, persistable = true) do
        built = true
        build()
    end
    built && ObjCache.enabled() && ObjCache.get(namespace, ObjCache.keyhash(schema, fields...))
    return bytes
end

# What identifies the design that `aiecc` builds of `mlir` with `flags` and the Peano
# in `peano`, in the on-disk cache; `nothing` if part of the toolchain has no identity.
# The number of the checks of its assembly is part of it: a design from the cache has
# passed the checks there are.
function design_key(mlir::AbstractString, peano, flags)
    # aiecc, the Peano tools it runs, and xclbinutil from XRT all shape the output.
    toolchain = map(artifact_identity, (mlir_aie_jll.artifact_dir, peano, xrt_jll.artifact_dir))
    any(isnothing, toolchain) && return nothing
    return (toolchain..., join([CORE_FLAGS; flags; "assembly-checks-$ASSEMBLY_CHECKS"], '\0'), mlir)
end

"""
    compile(program; path = nothing, workdir = nothing, flags = String[], verbose = false,
            cache = true, checkpoint = false) -> CompiledProgram

Generate `program`'s MLIR, compile it to an NPU xclbin + instruction stream with
`aiecc`/Peano, and wrap the result. `path`, if given, is where the `.mlir` is
written; otherwise it goes under `workdir`. `flags` are passed through to `aiecc`.
The build is made in the directory `workdir`, which keeps `aie.mlir`, `aiecc.log`
and what `aiecc` leaves there. Without one it is made in a temporary directory
that is removed afterwards, unless the build fails with an error that names a log
in it (see `in_workdir`).
`peano` overrides the Peano/llvm-aie install used for per-core codegen and linking
(see [`aiecc_compile`](@ref)). With `checkpoint = true` the placed design is kept
as well, which [`instructions`](@ref) needs to make other runtime sequences for
this design.

With `cache = true` the compiled design is kept in Julia's on-disk object cache
(see `CompilerCaching.ObjCache`), keyed on the MLIR, `flags` and the toolchain
artifacts, and a later `compile` of the same design in any session returns it
without running `aiecc`, and without the check of the cores' lock instructions
that every build has (see `checked_compile`). A toolchain that is not a package-manager artifact has no
content hash to key on, so a design compiled with one is never stored.

A design with a core whose code does not fit its program memory throws a
[`ProgramOverflow`](@ref), and one with a core that needs more stack than it has
a [`StackShortfall`](@ref). Both are known only once `aiecc` has compiled
the cores, which is most of a build, so with `cache = true` the error is kept
in the object cache as well, under the key of the design: a later `compile` of
the same design throws without running `aiecc`. So is the [`CloseLocks`](@ref) of a
design whose lock instructions are too close in both builds that are made of it,
and the [`WrongModes`](@ref) of one with an instruction of the vector unit under
a wrong mode in both.
"""
function compile(
        p::Program;
        path::Union{Nothing, AbstractString} = nothing,
        workdir::Union{Nothing, AbstractString} = nothing,
        peano::AbstractString = AIE_LLVM_Toolchain_jll.artifact_dir,
        flags::AbstractVector{<:AbstractString} = String[],
        verbose::Bool = false,
        cache::Bool = true,
        checkpoint::Bool = false,
    )
    workdir === nothing && return in_workdir() do dir
        compile(p; path, workdir = dir, peano, flags, verbose, cache, checkpoint)
    end
    isdir(workdir) || mkpath(workdir)
    mlir = @lock GENERATE_LOCK generate_mlir(p)
    mlir_file = path === nothing ? joinpath(workdir, "aie.mlir") : String(path)
    write(mlir_file, mlir)
    xclbin_file = joinpath(workdir, "design.xclbin")
    build = function ()
        saved = checkpoint ? joinpath(workdir, "checkpoint") : nothing
        xclbin, insts = checked_compile(
            mlir_file; workdir, xclbin = xclbin_file, peano, flags, verbose, checkpoint = saved,
        )
        checkpoint || return pack_design(read(xclbin), read(insts))
        kept = read_checkpoint(saved, basename(insts))
        return pack_parts([read(xclbin), read(insts), map(Vector{UInt8}, (kept.manifest, kept.design, kept.insts))...])
    end
    key = design_key(mlir, peano, flags)
    cache &= key !== nothing
    # Whether the cores hold the code, their lock instructions keep their distance and
    # their instructions find their modes is the same with and without a checkpoint.
    # The last two are kept under `locks_key` and `modes_key`.
    failure_key = cache ? ObjCache.keyhash(1, key...) : nothing
    known = cache ? ObjCache.get(OVERFLOW_NAMESPACE, failure_key) : nothing
    known === nothing || throw(unpack_overflow(known))
    short = cache ? ObjCache.get(STACK_NAMESPACE, failure_key) : nothing
    short === nothing || throw(unpack_shortfall(short))
    close = cache ? ObjCache.get(LOCKS_NAMESPACE, locks_key(key)) : nothing
    close === nothing || throw(CloseLocks(String(copy(close))))
    wrong = cache ? ObjCache.get(MODES_NAMESPACE, modes_key(key)) : nothing
    wrong === nothing || throw(WrongModes(String(copy(wrong))))
    # What `aiecc` says of this build is read from its log, and thrown outside
    # the `catch`, so that the failed tool is not shown as the cause.
    log = joinpath(workdir, "aiecc.log")
    rm(log; force = true)
    unfit = nothing
    packed = try
        if cache
            cached_build(build, checkpoint ? "IRON/checkpointed-design" : "IRON/design", key...; schema = checkpoint ? 2 : 1)
        else
            build()
        end
    catch err
        err isa CloseLocks && cache && ObjCache.put!(LOCKS_NAMESPACE, locks_key(key), Vector{UInt8}(kept_message(err.message)))
        err isa WrongModes && cache && ObjCache.put!(MODES_NAMESPACE, modes_key(key), Vector{UInt8}(kept_message(err.message)))
        unfit = err isa Union{CloseLocks, WrongModes} ? nothing : something(program_overflow(log), stack_shortfall(log), Some(nothing))
        unfit === nothing && rethrow()
        UInt8[]
    end
    if unfit !== nothing
        cache && unfit isa ProgramOverflow && ObjCache.put!(OVERFLOW_NAMESPACE, failure_key, pack_overflow(unfit))
        cache && unfit isa StackShortfall && ObjCache.put!(STACK_NAMESPACE, failure_key, pack_shortfall(unfit))
        throw(unfit)
    end
    if checkpoint
        xclbin, insts, kept... = unpack_parts(packed)
        length(insts) % sizeof(UInt32) == 0 ||
            error("IRON: instruction stream is not a whole number of 32-bit words")
        return CompiledProgram(
            p, xclbin, collect(reinterpret(UInt32, insts)), Checkpoint(map(String, kept)...)
        )
    end
    xclbin, insts = unpack_design(packed)
    return CompiledProgram(p, xclbin, insts)
end

# `compile(program)` for the program of a launch. If a core has too little stack, the
# error is what `explain(err)` says of the `StackShortfall` `err`.
function compile_launch(explain, program::Program)
    try
        return compile(program)
    catch err
        err isa StackShortfall || rethrow()
        error("IRON: ", explain(err))
    end
end

"""
    Sequence

The NPU instructions of a runtime sequence for a [`CompiledProgram`](@ref) that
was compiled for another: see [`instructions`](@ref). Run it with
[`run!`](@ref)`(sequence, arrays...)`. Its instruction buffer is uploaded on the
first run and reused, and released when its design is closed
([`close_design!`](@ref)) or with the `Sequence` by the garbage collector.
"""
mutable struct Sequence
    design::CompiledProgram
    program::Program
    insts::Vector{UInt32}
    instr_bo::Union{Bo, Nothing}
    # The kernel the instruction buffer was allocated for: a design that is closed
    # and opened again has another.
    kernel::Union{XRT.XRTWrap.Kernel, Nothing}
end

"""
    instructions(compiled, program; cache = true, workdir = nothing) -> Sequence

The instructions of `program`'s runtime sequence for the design `compiled`, which
was compiled with `checkpoint = true` for another program: the two must be the
same but for the host's transfers and the sizes of the host buffers, which is to
say the same workers, links and FIFOs, and as many buffers. Only the runtime
sequence is generated and lowered to instructions; no core is compiled and the
xclbin is `compiled`'s, so this takes a fraction of a second where compiling the
program would take aiecc's whole build. The workers are compared as they are
given, not compiled: the same kernels with the same arguments and endpoints, so a
kernel that is defined again with other code is the caller's to know of. `aiecc`
makes the instructions with the flags and the toolchain `compiled` was built with.

With `cache = true` the instructions are kept in the on-disk object cache, keyed
on what `aiecc` saved of the design and on the sequence, as [`compile`](@ref)
keeps designs. `aiecc` runs in `workdir`, a temporary directory if none is given,
as for `compile`.
"""
function instructions(
        c::CompiledProgram, p::Program; cache::Bool = true,
        workdir::Union{Nothing, AbstractString} = nothing,
    )
    workdir === nothing && return in_workdir(dir -> instructions(c, p; cache, workdir = dir))
    c.checkpoint === nothing && error(
        "IRON: a design runs other runtime sequences only if it was compiled with \
        `checkpoint = true`"
    )
    q = c.program
    p.device === q.device || error("IRON: the program is for $(p.device), the design for $(q.device)")
    length(p.argtypes) == length(q.argtypes) || error(
        "IRON: the design takes $(length(q.argtypes)) host buffers, and a sequence \
        on it must too; this one takes $(length(p.argtypes))"
    )
    known = Dict(f.name => f for f in fifos(q))
    for t in transfers(p.runtime)
        f = t.endpoint.fifo
        g = get(known, f.name, nothing)
        (g !== nothing && tiletype(g) === tiletype(f) && g.consumer === f.consumer) || error(
            "IRON: the sequence moves $(tiletype(f)) objects through FIFO \"$(f.name)\", \
            which the design does not have"
        )
        producers, consumers = holders(q, f.name)
        host = t.endpoint.port === Produce ? producers : consumers
        any(h -> h.kind === :host, host) || error(
            "IRON: the sequence $(t.endpoint.port === Produce ? "fills" : "drains") FIFO \
            \"$(f.name)\", which the host does not $(t.endpoint.port === Produce ? "fill" : "drain") in the design"
        )
    end
    difference = design_difference(q, p)
    difference === nothing || error("IRON: the sequence's program is not the design's: $difference")
    sequence = @lock GENERATE_LOCK generate_sequence(p)
    build() = reinterpret(UInt8, aiecc_instructions(c.checkpoint, sequence; workdir))
    toolchain = artifact_identity(mlir_aie_jll.artifact_dir)
    bytes = if cache && toolchain !== nothing
        cached_build(
            () -> collect(build()), "IRON/instructions", toolchain,
            c.checkpoint.manifest, c.checkpoint.design, sequence; schema = 2,
        )
    else
        collect(build())
    end
    return Sequence(c, p, collect(reinterpret(UInt32, bytes)), nothing, nothing)
end

# What differs between the designs of the programs `q` and `p`, outside of their
# runtime sequences and host buffers, as far as it is seen without compiling them:
# their workers, links and FIFOs; or `nothing`.
function design_difference(q::Program, p::Program)
    a, b = q.runtime, p.runtime
    length(a.workers) == length(b.workers) ||
        return "the design and the program have $(length(a.workers)) and $(length(b.workers)) workers"
    ends(w) = [(e.fifo.name, e.port) for e in w.endpoints]
    for (i, (v, w)) in enumerate(zip(a.workers, b.workers))
        for (what, f) in (
                ("kernel", w -> w.kernel), ("arguments", w -> w.args), ("endpoints", ends), ("`manual`", w -> w.manual),
                ("scratch tiles", w -> w.scratch), ("stack size", w -> w.stack_size), ("tile", w -> w.tile),
            )
            isequal(f(v), f(w)) || return "worker $i has other $what"
        end
    end
    length(a.links) == length(b.links) ||
        return "the design has $(length(a.links)) links, the program $(length(b.links))"
    names(fs) = map(f -> f.name, fs)
    for (i, (k, l)) in enumerate(zip(a.links, b.links))
        (names(k.inputs), names(k.outputs), k.src_offsets, k.dst_offsets, k.col) ==
            (names(l.inputs), names(l.outputs), l.src_offsets, l.dst_offsets, l.col) || return "link $i is another"
    end
    known = Dict(f.name => f for f in fifos(q))
    for f in fifos(p)
        g = get(known, f.name, nothing)
        g === nothing && return "the design has no FIFO \"$(f.name)\""
        fields = (:depth, :to_stream, :from_stream, :consumer, :consumer_depth, :repeat)
        (tiletype(g) === tiletype(f) && all(x -> isequal(getfield(g, x), getfield(f, x)), fields)) ||
            return "FIFO \"$(f.name)\" is another"
    end
    return nothing
end

# The designs of this session that hold a hardware context, least recently run
# first. Weak, so that a design nothing else refers to is still released by the GC.
const OPEN_DESIGNS = WeakRef[]

"""
    close_design!(compiled)

Release the hardware context of `compiled` and what was opened with it: its
instruction buffer and those of the [`Sequence`](@ref)s that ran on it. The
design stays compiled, and opens again when it or one of them is next run.
"""
function close_design!(c::CompiledProgram)
    @lock DEVICE_LOCK begin
        for w in c.sequences
            sequence = w.value
            sequence === nothing && continue
            sequence.instr_bo === nothing || finalize(sequence.instr_bo)
            sequence.instr_bo = sequence.kernel = nothing
        end
        empty!(c.sequences)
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

# A buffer on the device that holds the instruction stream `insts`: cacheable, in
# the bank XRT assigns to kernel argument 1 (the fixed NPU layout: opcode, instr,
# count, ...).
function upload_instructions(kernel, insts::Vector{UInt32})
    bo = _bo_alloc(_device!(), sizeof(insts), _group_id(kernel, 1), true)
    GC.@preserve insts unsafe_copyto!(Ptr{UInt8}(_bo_map(bo)), Ptr{UInt8}(pointer(insts)), sizeof(insts))
    _bo_sync_to_device(bo)
    return bo
end

# Upload the instruction stream of `c` once.
function _instr_bo!(c::CompiledProgram, kernel)
    c.instr_bo === nothing && (c.instr_bo = upload_instructions(kernel, c.insts))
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
    run!(compiled, arrays...; sync = true) -> nothing

Run the design on the NPU and wait for it to finish. `arrays` are the NPU-resident
[`NPUArray`](@ref)s -- one per runtime sequence argument, in order. Their buffers
are used in place; copy results to the host with `Array`.

With `sync = true` every buffer is flushed to the device before the launch and
read back after it, so data written straight into an array's host mapping is seen
by the design. An `NPUArray` is already flushed when it is constructed or written
through `setindex!`, and `Array` reads it back, so `sync = false` is enough when
the buffers are only touched that way; the call then costs the launch alone.
An array made by `unsafe_wrap(NPUArray, A)` is synced both ways whatever `sync`
is, since the host writes and reads `A` directly.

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
        _launch(kernel, instr, length(c.insts), arrays, sync)
    end
    return nothing
end

"""
    run!(sequence, arrays...; sync = true) -> nothing

Run the [`Sequence`](@ref) `sequence` on its design, as [`run!`](@ref) runs a
compiled program: `arrays` are its program's host buffers.
"""
function run!(s::Sequence, arrays::NPUArray...; sync::Bool = true)
    check_arguments(s.program, arrays)
    flush!()
    foreach(check_defined, arrays)
    @lock DEVICE_LOCK begin
        kernel = _kernel!(s.design)
        if s.instr_bo === nothing || s.kernel !== kernel
            s.instr_bo === nothing || finalize(s.instr_bo)
            s.instr_bo = s.kernel = nothing
            s.instr_bo, s.kernel = upload_instructions(kernel, s.insts), kernel
            filter!(w -> w.value !== nothing && w.value !== s, s.design.sequences)
            push!(s.design.sequences, WeakRef(s))
        end
        _launch(kernel, s.instr_bo, length(s.insts), arrays, sync)
    end
    return nothing
end
