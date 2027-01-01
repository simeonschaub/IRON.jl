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

# Destroy the buffer object, as its finalizer does, which does nothing afterwards.
_bo_destroy!(bo::Bo) = (XRT.XRTWrap.CxxWrap.CxxWrapCore.delete(bo); nothing)

_bo_sync_to_device(bo::Bo) = (XRT.XRTWrap.sync!(bo, _TO_DEVICE); nothing)
_bo_sync_to_device(::Nothing) = nothing
_bo_sync_from_device(bo::Bo) = (XRT.XRTWrap.sync!(bo, _FROM_DEVICE); nothing)
_bo_sync_from_device(::Nothing) = nothing

# What a design holds on the device while it is open. The xclbin and the
# hardware context are kept because the kernel needs both.
struct OpenDesign
    xclbin::XRT.XRTWrap.Xclbin
    context::XRT.XRTWrap.HwContext
    kernel::XRT.XRTWrap.Kernel
    # The instruction buffers on this context, by the `CompiledProgram` or
    # `Sequence` whose instructions they hold. Weak: the buffer of a sequence that
    # the GC has collected goes when the design next uploads instructions, or closes.
    instructions::WeakKeyDict{Any, Bo}
end

# Open the design: register the xclbin, open a hardware context on it and make the
# kernel by name. XRT reads an xclbin only from a file, so the bytes are written
# to a file of their own, which XRT has read in full when the `Xclbin` is
# constructed.
function OpenDesign(dev, xclbin_bytes::Vector{UInt8}, kernel_name::AbstractString)
    xclbin = mktemp() do path, io
        write(io, xclbin_bytes)
        close(io)
        XRT.XRTWrap.Xclbin(path)
    end
    uuid = XRT.XRTWrap.register_xclbin(dev, xclbin)
    context = XRT.XRTWrap.HwContext(dev, uuid)
    kernel = XRT.XRTWrap.Kernel(context, String(kernel_name))
    return OpenDesign(xclbin, context, kernel, WeakKeyDict{Any, Bo}())
end

# End what the design holds on the device: the instruction buffers first, then
# the kernel, its hardware context and the xclbin.
function Base.close(design::OpenDesign)
    foreach(finalize, values(design.instructions))
    empty!(design.instructions)
    foreach(finalize, (design.kernel, design.context, design.xclbin))
    return nothing
end

# The bank XRT assigns to a kernel argument.
_group_id(kernel, argno::Integer) = XRT.XRTWrap.group_id(kernel, Cint(argno))

# Start a run: the fixed NPU argument layout is opcode (3), instruction BO,
# instruction word count, then the data BOs in order. Scalars go as 64-bit; XRT
# copies only as many bytes as the kernel's argument declares.
function start_run(kernel, instr::Bo, ninstr::Integer, args::AbstractVector)
    run = XRT.Run(kernel)
    XRT.set_arg!(run, 0, UInt64(3))
    XRT.set_arg!(run, 1, instr)
    XRT.set_arg!(run, 2, UInt64(ninstr))
    for (i, bo) in enumerate(args)
        bo === nothing || XRT.set_arg!(run, 2 + i, bo)
    end
    XRT.start(run)
    return run
end

const ERT = XRT.XRTWrap.ErtCmdState
const RUNNING_STATES = (ERT.NEW, ERT.QUEUED, ERT.SUBMITTED, ERT.RUNNING)

run_finished(run::XRT.XRTWrap.Run) = XRT.XRTWrap.state(run) ∉ RUNNING_STATES

# A run that the driver gave up on has not written its results.
function run_wait(run::XRT.XRTWrap.Run)
    state = XRT.wait(run)
    return state == ERT.COMPLETED ? nothing : "the device reports $state"
end

# The run holds on to the kernel's hardware context until it is released.
run_release!(run::XRT.XRTWrap.Run) = (finalize(run); nothing)

# Why the buffers a launch was to store into have no defined contents when it fails.
const LAUNCH_FAILED = "the launch that was to store into it did not complete"

# --- process-wide device -----------------------------------------------------
# One device handle, opened on first use and shared by every buffer and launch --
# the way MLIR-AIE's Python runtime keeps a single `pyxrt.device(0)`. It lives for
# the process; there is nothing to release it against.

const _DEVICE = Ref{Union{XRT.XRTWrap.Device, Nothing}}(nothing)

# Held while the device is opened, while a design is opened or closed, and while
# a run is submitted (see `submit_run!`); not while a run is waited for.
const DEVICE_LOCK = ReentrantLock()

function _device!()
    return @lock DEVICE_LOCK begin
        if _DEVICE[] === nothing
            _DEVICE[] = try
                XRT.XRTWrap.Device(0)
            catch err
                err isa InterruptException && rethrow()
                error(
                    "IRON: no NPU was found: XRT could not open the first device ($(strip(sprint(showerror, err)))). \
                    Check that this machine has an NPU2 (Strix), that the driver `amdxdna` is loaded, and that \
                    this user may open `/dev/accel/accel0`"
                )
            end
        end
        _DEVICE[]
    end
end

# --- NPUArray allocation (used by array.jl) ----------------------------------

# The NPU reads host memory a page at a time, and a transfer in short runs of bytes,
# such as the rows of a tile of a tall matrix, takes much longer over pages of 4 KiB,
# where every run may be in another page, than over large ones. The memory that XRT
# allocates is in small pages. So the buffer of an array of `LARGE_PAGE` bytes or
# more is of memory that is mapped here, for which the system is asked for large
# pages. It may not give them, and the array is then in small ones. A smaller array
# has no whole large page to be in, and measured on NPU2 (Strix), it gains nothing
# from one.

# The bytes of a large page, which starts at a multiple of them, and of a small one.
const LARGE_PAGE = 2^21
const SMALL_PAGE = 4096

# Of `mmap` and `madvise` on Linux.
const PROT_READ_WRITE = Cint(0x03)
const MAP_PRIVATE_ANONYMOUS = Cint(0x22)
const MADV_DONTFORK = Cint(10)
const MADV_HUGEPAGE = Cint(14)

unmap(p::Ptr{Cvoid}, nbytes::Integer) = (@ccall munmap(p::Ptr{Cvoid}, nbytes::Csize_t)::Cint; nothing)

# Map `nbytes`, a multiple of `SMALL_PAGE`, from a multiple of `LARGE_PAGE` on, with
# the advice to have them in large pages. Those lie within the mapping, so that its
# last bytes are in small pages and no more memory is used than asked for. `nothing`
# if the system does not do it.
#
# A child process does not get the mapping. With a child of `fork` that has it, a
# write splits the large pages into small ones, which they stay after the child has
# ended. (One that `run` starts was not seen to do that.)
function map_large_pages(nbytes::Int)
    mapped = nbytes + LARGE_PAGE
    p = @ccall mmap(C_NULL::Ptr{Cvoid}, mapped::Csize_t, PROT_READ_WRITE::Cint, MAP_PRIVATE_ANONYMOUS::Cint, (-1)::Cint, 0::Clong)::Ptr{Cvoid}
    p == Ptr{Cvoid}(-1) && return nothing
    # What is mapped before and after is given back.
    before = Int(mod(-UInt(p), LARGE_PAGE))
    before == 0 || unmap(p, before)
    start = p + before
    unmap(start + nbytes, LARGE_PAGE - before)
    for advice in (MADV_HUGEPAGE, MADV_DONTFORK)
        (@ccall madvise(start::Ptr{Cvoid}, nbytes::Csize_t, advice::Cint)::Cint) == 0 && continue
        unmap(start, nbytes)
        return nothing
    end
    return start
end

# A buffer of `nbytes` in large pages that IRON maps, or `nothing` if there
# cannot be one: the driver may also limit how much memory of a process it takes.
# The memory is given back with the buffer (see `end_buffer!`), which is after
# every run that uses it (see `Work`), and never for what a lost run may still use.
function large_buffer(dev, nbytes::Int)
    whole = cld(nbytes, SMALL_PAGE) * SMALL_PAGE
    p = map_large_pages(whole)
    p === nothing && return nothing
    bo = try
        Bo(dev, p, Csize_t(nbytes), XRT.XRTWrap.BOFlags.HOST_ONLY, 0)
    catch err
        unmap(p, whole)
        err isa InterruptException && rethrow()
        @debug "IRON: no buffer in large pages" nbytes err
        return nothing
    end
    # The driver has all pages in place from here on, and they stay as they are.
    warn_small_pages(p, whole)
    return SharedBuffer(bo; mapping = p => whole)
end

# The argument of the system call `PAGEMAP_SCAN`, which finds the pages of memory that are of
# some kind: `struct pm_scan_arg` of Linux.
struct PageScan
    size::UInt64
    flags::UInt64
    start::UInt64
    stop::UInt64
    walked::UInt64
    found::UInt64
    most_found::UInt64
    most_pages::UInt64
    inverted::UInt64
    wanted::UInt64
    any_wanted::UInt64
    returned::UInt64
end
const PAGEMAP_SCAN = Culong(0xc0606610)
const PAGE_IS_HUGE = UInt64(1) << 6

# How many of the `nbytes` from `p` on are in large pages, or `nothing` if the system does not say:
# Linux does from 6.7 on, in some microseconds. The driver of the NPU came to Linux later.
function large_page_bytes(p::Ptr, nbytes::Int)
    # The runs of large pages that are found, each its start, its end and its kind.
    runs = Vector{NTuple{3, UInt64}}(undef, cld(nbytes, LARGE_PAGE) + 1)
    count = GC.@preserve runs open("/proc/self/pagemap") do io
        scan = PageScan(sizeof(PageScan), 0, UInt(p), UInt(p) + nbytes, 0, UInt(pointer(runs)), length(runs), 0, 0, PAGE_IS_HUGE, 0, PAGE_IS_HUGE)
        @ccall ioctl(fd(io)::Cint, PAGEMAP_SCAN::Culong; scan::Ref{PageScan})::Cint
    end
    return count < 0 ? nothing : sum(((start, stop, _),) -> Int(stop - start), view(runs, 1:count); init = 0)
end

"""
    IRON.part_in_large_pages(a::NPUArray) -> Float64

How much of the memory of `a` is in large pages, from 0 to 1. IRON asks the system for them for
arrays of 2 MiB and more, and it gives small ones where it has no large ones free. A launch with
such an array may take much longer. Of an array whose size is not a multiple of 2 MiB, the rest
is always in small pages. An error on Linux before 6.7.
"""
function part_in_large_pages(a::NPUArray)
    isempty(a) && return 0.0
    # The call is of whole pages.
    start, stop = memory_range(a.data)
    from = start - start % SMALL_PAGE
    bytes = large_page_bytes(Ptr{Cvoid}(from), Int(cld(stop - from, SMALL_PAGE) * SMALL_PAGE))
    bytes === nothing && error("IRON: the system does not say which pages an array is in, as Linux does from 6.7 on")
    return min(1.0, bytes / sizeof(a.data))
end

# Whether the system gives large pages to those that ask.
function large_pages_given()
    file = "/sys/kernel/mm/transparent_hugepage/enabled"
    return isfile(file) && !occursin("[never]", read(file, String))
end

# Whether the warning about small pages has been given, which is once in a session.
const SMALL_PAGES_TOLD = Threads.Atomic{Bool}(false)

# Warn, the first time, if less than half of the `nbytes` from `p` on, for which IRON asked for large
# pages, are in them. An array that got all it could has more than half in them, whatever its size.
function warn_small_pages(p::Ptr, nbytes::Int)
    (SMALL_PAGES_TOLD[] || !large_pages_given()) && return nothing
    bytes = large_page_bytes(p, nbytes)
    (bytes === nothing || 2 * bytes >= nbytes || Threads.atomic_xchg!(SMALL_PAGES_TOLD, true)) && return nothing
    @warn "IRON: the system has no large pages free for an array of $(Base.format_bytes(nbytes)), \
    which is now in small ones. Large matrix products with such arrays can take up to about 1.7 \
    times as long. It helps to free memory, or to allocate the arrays early in the session. \
    `IRON.part_in_large_pages(a)` says how much of an array is in large pages. This is said once."
    return nothing
end

# Allocate an NPU-resident, host-mapped buffer of shape `dims`, its contents left
# uninitialized. Data buffers are host-only in bank 0, the default the Python
# XRTTensor uses; the caller fills and syncs it. The mapping is wrapped as a
# column-major array over the buffer, so it indexes like any Julia array. The
# buffer object is owned by the NPUArray and freed with it by the GC. An array
# without elements has no buffer, as the driver makes none of no bytes; no
# launch takes it (see `check_buffers`).
function _npu_empty(::Type{T}, dims::Dims{N}) where {T, N}
    nbytes = prod(dims) * sizeof(T)
    nbytes == 0 && return NPUArray{T, N}(nothing, Array{T, N}(undef, dims))
    dev = _device!()
    shared = nbytes >= LARGE_PAGE ? large_buffer(dev, nbytes) : nothing
    shared === nothing && (shared = SharedBuffer(_bo_alloc(dev, nbytes, 0, false)))
    p = shared.mapping === nothing ? _bo_map(shared.bo) : first(shared.mapping)
    data = unsafe_wrap(Array, Ptr{T}(p), dims; own = false)
    return NPUArray{T, N}(shared, data)
end

# An NPU buffer of the memory of `A`, which starts at a multiple of a page and
# has at least one byte: a host-only buffer over the user's pointer, the one
# kind that the driver takes one for. The array's `data` is an array of the memory of
# `A`, so the memory is there while the array is. The GC may free the memory
# before the buffer object: the driver has the pages pinned until then and does
# not read the address again (see `end_buffer!`).
function _npu_wrap(A::Array{T, N}) where {T, N}
    dev = _device!()
    bo = Bo(dev, Ptr{Nothing}(pointer(A)), Csize_t(sizeof(A)), XRT.XRTWrap.BOFlags.HOST_ONLY, 0)
    return NPUArray{T, N}(SharedBuffer(bo; wrapped = true, memory = memory_range(A)), reshape(A, size(A)), A)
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
    const program::Program
    const xclbin::Vector{UInt8}
    const insts::Vector{UInt32}
    # What `aiecc` saved of the build at the placed and routed design, kept when
    # the program was compiled with `checkpoint = true` so that other runtime
    # sequences can be run on it (see `instructions`); `nothing` otherwise.
    const checkpoint::Union{Nothing, Checkpoint}
    # What the design holds on the device, from its first run until it is closed.
    # The GC releases it with the `CompiledProgram`.
    open::Union{Nothing, OpenDesign}
end

# A design that is not open.
CompiledProgram(program, xclbin, insts, checkpoint = nothing) = CompiledProgram(program, xclbin, insts, checkpoint, nothing)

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

A build is read once after it is stored. When the cache is over its budget
(`JULIA_OBJCACHE_CAPACITY`), the entries that were never read are removed first,
and a build that was just stored would be one of them. (A Julia with an object
cache of its own queues its writes, and the read may then come too early to count.)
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
function design_key(mlir::AbstractString, peano, flags)
    # aiecc, the Peano tools it runs, and xclbinutil from XRT all shape the output.
    toolchain = map(artifact_identity, (mlir_aie_jll.artifact_dir, peano, xrt_jll.artifact_dir))
    any(isnothing, toolchain) && return nothing
    return (toolchain..., join([CORE_FLAGS; flags], '\0'), mlir)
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
without running `aiecc`. A toolchain that is not a package-manager
artifact has no content hash to key on, so a design compiled with one is never
stored.

A design with a core whose code does not fit its program memory throws a
[`ProgramOverflow`](@ref), and one with a core that needs more stack than it has
a [`StackShortfall`](@ref). Both are known only once `aiecc` has compiled
the cores, which is most of a build, so with `cache = true` the error is kept
in the object cache as well, under the key of the design: a later `compile` of
the same design throws without running `aiecc`.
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
    check_toolchain(peano)
    isdir(workdir) || mkpath(workdir)
    mlir = @lock GENERATE_LOCK generate_mlir(p)
    mlir_file = path === nothing ? joinpath(workdir, "aie.mlir") : String(path)
    write(mlir_file, mlir)
    xclbin_file = joinpath(workdir, "design.xclbin")
    build = function ()
        saved = checkpoint ? joinpath(workdir, "checkpoint") : nothing
        xclbin, insts = aiecc_compile(
            mlir_file; workdir, xclbin = xclbin_file, peano, flags, verbose, checkpoint = saved,
        )
        checkpoint || return pack_design(read(xclbin), read(insts))
        kept = read_checkpoint(saved, basename(insts))
        return pack_parts([read(xclbin), read(insts), map(Vector{UInt8}, (kept.manifest, kept.design, kept.insts))...])
    end
    key = design_key(mlir, peano, flags)
    cache &= key !== nothing
    # Whether the cores hold the code is the same with and without a checkpoint.
    failure_key = cache ? ObjCache.keyhash(1, key...) : nothing
    known = cache ? ObjCache.get(OVERFLOW_NAMESPACE, failure_key) : nothing
    known === nothing || throw(unpack_overflow(known))
    short = cache ? ObjCache.get(STACK_NAMESPACE, failure_key) : nothing
    short === nothing || throw(unpack_shortfall(short))
    # What `aiecc` says of this build is read from its log, and thrown outside
    # the `catch`, so that the failed tool is not shown as the cause.
    log = joinpath(workdir, "aiecc.log")
    rm(log; force = true)
    unfit = nothing
    packed = try
        if cache
            cached_build(build, checkpoint ? "IRON/checkpointed-design" : "IRON/design", key...; schema = checkpoint ? 3 : 1)
        else
            build()
        end
    catch err
        unfit = something(program_overflow(log), stack_shortfall(log), Some(nothing))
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

"""
    Sequence

The NPU instructions of a runtime sequence for a [`CompiledProgram`](@ref) that
was compiled for another: see [`instructions`](@ref). Run it with
[`run!`](@ref)`(sequence, arrays...)`. Its instruction buffer is uploaded on the
first run and reused, and released when its design is closed
([`close_design!`](@ref)) or with the `Sequence` by the garbage collector.
"""
mutable struct Sequence # mutable to be a key of `OpenDesign`'s instruction buffers
    const design::CompiledProgram
    const program::Program
    const insts::Vector{UInt32}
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
    # Part of the key only: what `aiecc` gets is made for the design if there is no entry.
    sequence = @lock GENERATE_LOCK generate_sequence(p)
    build() = reinterpret(UInt8, aiecc_instructions(c.checkpoint, p; workdir))
    toolchain = artifact_identity(mlir_aie_jll.artifact_dir)
    bytes = if cache && toolchain !== nothing
        cached_build(
            () -> collect(build()), "IRON/instructions", toolchain,
            c.checkpoint.manifest, c.checkpoint.design, sequence; schema = 3,
        )
    else
        collect(build())
    end
    return Sequence(c, p, collect(reinterpret(UInt32, bytes)))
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
        (names(k.inputs), names(k.outputs), k.src_offsets, k.dst_offsets, k.col, k.kept) ==
            (names(l.inputs), names(l.outputs), l.src_offsets, l.dst_offsets, l.col, l.kept) || return "link $i is another"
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
Unfinished runs on it are waited for first, also those that other tasks submit
meanwhile.
"""
function close_design!(c::CompiledProgram)
    while true
        runs = @lock DEVICE_LOCK close_finished!(c)
        isempty(runs) && return nothing
        foreach(finish!, runs)
    end
    return
end

# Close `c` if no unfinished run is on it, and return those that are. With
# `DEVICE_LOCK` held, under which runs are submitted, so none is added before it is closed.
# A design that a lost run used is only taken out of the list of open ones.
function close_finished!(c::CompiledProgram)
    runs = unfinished_runs(c)
    isempty(runs) || return runs
    forget_open!(c)
    # What a lost run may still use is not freed.
    (@lock STATE_LOCK any(w -> runs_on(w, c), LOST)) && return runs
    c.open === nothing || close(c.open)
    c.open = nothing
    return runs
end

# The most designs a session keeps open. The device has a limited number of
# hardware contexts (16 on an NPU2) for all the processes that use it.
const MAX_OPEN_DESIGNS = 8

# Close the least recently run design of this session that is still open, and return
# the unfinished runs that keep it open, if any, or `nothing` if no design is open.
# A design the GC has collected in the meantime is skipped: its context went with it.
function close_oldest_design!()
    while !isempty(OPEN_DESIGNS)
        design = first(OPEN_DESIGNS).value
        if design === nothing
            popfirst!(OPEN_DESIGNS)
            continue
        end
        # This takes it out of the list if it has no unfinished runs.
        return close_finished!(design)
    end
    return nothing
end

# The message, the only thing XRT's error has to tell it by, with which opening a
# design fails when the device has no hardware context left (`ENOSPC`).
const DEVICE_FULL = "No space left on device"

is_device_full(err) = occursin(DEVICE_FULL, sprint(showerror, err))

# Call `open` until it does not fail for want of a hardware context, closing the
# least recently run design of this session before each new try. If that has
# unfinished runs, they are returned. Any other error, or this one with no design of
# the session left to close, is rethrown.
function open_evicting(open)
    while true
        try
            return open()
        catch err
            runs = is_device_full(err) ? close_oldest_design!() : nothing
            runs === nothing && rethrow()
            isempty(runs) || return runs
        end
    end
    return
end

# Take `c` out of the designs that are open, and those that the GC has collected.
forget_open!(c::CompiledProgram) = filter!(w -> w.value !== nothing && w.value !== c, OPEN_DESIGNS)

# What `c` holds on the device, opened on its first use. Beyond
# `MAX_OPEN_DESIGNS`, or when the device has no hardware context left, the least
# recently run design of this session is closed to make room, and opens again
# when it is next run. If that has unfinished runs, `c` is not opened, and they are
# returned: `submit_run!` waits for them without `DEVICE_LOCK` and calls this again.
# That can take several rounds while another task keeps all open designs busy.
function open!(c::CompiledProgram)
    forget_open!(c)
    if c.open === nothing
        while length(OPEN_DESIGNS) >= MAX_OPEN_DESIGNS
            runs = close_oldest_design!()
            runs === nothing && break
            isempty(runs) || return runs
        end
        opened = open_evicting(() -> OpenDesign(_device!(), c.xclbin, KERNEL_NAME))
        opened isa OpenDesign || return opened
        c.open = opened
    end
    push!(OPEN_DESIGNS, WeakRef(c))
    return c.open::OpenDesign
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

# The kernel of the open design of `owner` (a `CompiledProgram` or one of its
# `Sequence`s) and the buffer of the owner's instructions on it, uploaded once
# for each time that the design is opened; or the runs to wait for first (see `open!`).
function kernel_and_instructions!(owner::Union{CompiledProgram, Sequence})
    design = open!(compiled(owner))
    design isa OpenDesign || return design
    return design.kernel, get!(() -> upload_instructions(design.kernel, owner.insts), design.instructions, owner)
end

# What the runs of this session add up to since `reset_run_counts!`, the design
# of the last one submitted, and when the last one seen to end ended. Guarded by
# `STATE_LOCK`.
mutable struct RunCounts
    runs::Int
    switches::Int
    seconds::Float64
    last::WeakRef
    # The launches in `IRON.shared` that did not run on its design.
    fallbacks::Int
    ended::UInt64
end
const RUN_COUNTS = RunCounts(0, 0, 0.0, WeakRef(nothing), 0, 0)

"""
    IRON.run_counts() -> (; runs, switches, designs, seconds, fallbacks)

What this session has run on the NPU since [`IRON.reset_run_counts!`](@ref): the
number of runs of a design submitted, which is the number of launches; how many
of them were submitted on another design than the run before, for which the NPU
loads that design first; the number of designs that hold a hardware context now;
and the time the runs that have been seen to end took, from their start until
that was seen, in seconds, with a time when several runs were under way counted
once: call [`IRON.synchronize`](@ref) first for all that were submitted. That
includes the NPU's loading of a design that is not the one of the
run before, and not what a design's first run does before it starts: opening
the design and its hardware context. `fallbacks` is the number of launches in
[`IRON.shared`](@ref) that did not run on its design, but on one of their own.
"""
function run_counts()
    designs = @lock DEVICE_LOCK count(w -> w.value !== nothing, OPEN_DESIGNS)
    return @lock STATE_LOCK (;
        RUN_COUNTS.runs, RUN_COUNTS.switches, designs, RUN_COUNTS.seconds, RUN_COUNTS.fallbacks,
    )
end

count_fallback!() = @lock STATE_LOCK (RUN_COUNTS.fallbacks += 1; nothing)

"""
    IRON.reset_run_counts!()

Start the counts of [`IRON.run_counts`](@ref) again from zero.
"""
function reset_run_counts!()
    @lock STATE_LOCK begin
        RUN_COUNTS.runs = RUN_COUNTS.switches = RUN_COUNTS.fallbacks = 0
        RUN_COUNTS.seconds = 0.0
    end
    return nothing
end

# Count a run of `design` that is being submitted. With `STATE_LOCK` held.
function count_run!(design)
    RUN_COUNTS.runs += 1
    if RUN_COUNTS.last.value !== design
        RUN_COUNTS.switches += 1
        RUN_COUNTS.last = WeakRef(design)
    end
    return nothing
end

# Add the time of a run that started at `started` and was seen to end at
# `ended`, less what an earlier run seen to end counted of it. With `STATE_LOCK` held.
function add_seconds!(started::UInt64, ended::UInt64)
    from = max(started, RUN_COUNTS.ended)
    ended > from && (RUN_COUNTS.seconds += 1.0e-9 * (ended - from))
    RUN_COUNTS.ended = max(RUN_COUNTS.ended, ended)
    return nothing
end

# The DMAs of a design move the bytes its buffer types describe, so an array of
# fewer elements is read or written past its end, and one of another element type
# is reinterpreted.
function check_arguments(p::Program, arrays)
    length(arrays) == length(p.argtypes) ||
        error("IRON: design takes $(length(p.argtypes)) buffers, got $(length(arrays))")
    for (i, (a, A)) in enumerate(zip(arrays, p.argtypes))
        # The design moves all of the memory of an array (see `memory_size`).
        elements = prod(memory_size(a))
        (eltype(a) === eltype(A) && elements == length(A)) || error(
            "IRON: buffer $i of the design is a $A ($(length(A)) elements of \
            $(eltype(A))), but the array passed for it has $elements elements of \
            $(eltype(a))"
        )
    end
    return nothing
end

"""
    run!(compiled, arrays...; sync = true, async = false) -> nothing

Run the design on the NPU and wait for it to finish. `arrays` are the NPU-resident
[`NPUArray`](@ref)s -- one per runtime sequence argument, in order. Their buffers
are used in place; copy results to the host with `Array`.

With `async = true` the run is submitted to the task's stream and `run!`
returns without waiting for it, as a CUDA launch does: reading one of the
arrays on the host waits for it (see [`NPUArray`](@ref)), and
[`IRON.synchronize`](@ref) waits for all of the task's runs. A run that fails
then has the error thrown at the wait. The run counts as writing all of
`arrays`, so a later run that uses one of them comes after it.

An `NPUArray` keeps track of which side wrote it last, so its caches are synced
only where that is needed. With `sync = true`, every buffer is synced to the
device before the launch anyway, and, without `async`, read back after it, so
data written straight into an array's host mapping (`a.data`) is seen by the
design, and the other way. That is a cache flush per buffer; `sync = false`
leaves it out. An array made by `unsafe_wrap(NPUArray, A)` is synced to the
device whatever `sync` is, since the host writes and reads `A` directly, and
synced back when a run that stored into it is found to have ended: with `async`,
synchronize before the host uses `A`.

Each array must have the element type and the number of elements of the
[`Tile`](@ref) type the [`Program`](@ref) gives for its buffer; its shape may
differ, since the design sees only its column-major storage. Of an array with
memory for more than its elements, that is all of its memory (see
[`IRON.memory_size`](@ref)), whose padding holds its value when the run starts and
is taken to be overwritten by it.

The first call opens the device and loads the xclbin; later calls reuse them.
"""
function run!(c::CompiledProgram, arrays::NPUArray...; sync::Bool = true, async::Bool = false)
    return run_arrays!(c, c.program, arrays; sync, async)
end

# Run `owner`, a design or a sequence of `program`, on `arrays`, all of whose memory it may
# load and store.
function run_arrays!(owner, program::Program, arrays; sync::Bool, async::Bool)
    check_arguments(program, arrays)
    foreach(fill_padding!, arrays)
    return launch_instructions!(owner, [ArrayUse(a, true, true, has_padding(a)) for a in arrays]; sync, async)
end

"""
    run!(sequence, arrays...; sync = true, async = false) -> nothing

Run the [`Sequence`](@ref) `sequence` on its design, as [`run!`](@ref) runs a
compiled program: `arrays` are its program's host buffers.
"""
function run!(s::Sequence, arrays::NPUArray...; sync::Bool = true, async::Bool = false)
    return run_arrays!(s, s.program, arrays; sync, async)
end

# Fail if an array of the `uses` of a launch has no buffer on the device (see
# `_npu_empty`): the run would be started without it.
function check_buffers(uses)
    for use in uses
        (use === nothing || use.array.shared.bo !== nothing) && continue
        error(
            "IRON: a launch was given an array of size $(join(size(use.array), " x ")), which has no buffer on the device, \
            as an array without elements has none; it was not run"
        )
    end
    return nothing
end

compiled(c::CompiledProgram) = c
compiled(s::Sequence) = s.design

# Submit a run of the instructions of `owner`, a design or one of its sequences,
# and without `async` wait for it. `uses` has an `ArrayUse` for each host buffer
# of the owner's program, which is known to fit it, or `nothing` for a buffer
# that the instructions move nothing from or to: the run is not given such a
# buffer, which saves what the driver does for each (see `submit_run!`).
function launch_instructions!(
        owner::Union{CompiledProgram, Sequence}, uses::AbstractVector;
        sync::Bool = false, async::Bool = true, reason::AbstractString = LAUNCH_FAILED,
    )
    check_buffers(uses)
    check_host_access()
    prepare() = kernel_and_instructions!(owner)
    # The run keeps the sequence, whose instruction buffer goes with it.
    start((kernel, instr), bos) = (start_run(kernel, instr, length(owner.insts), bos), Any[kernel, instr, owner])
    work = submit_run!(prepare, start, compiled(owner), uses; reason, flush_all = sync)
    async && return nothing
    finish!(work; throw = true)
    sync && foreach(use -> use === nothing || host_sync!(use.array), uses)
    return nothing
end
