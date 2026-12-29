# Asynchronous launches, in CUDA's model of streams.
#
# Every task has a stream of its own, and its launches behave as if they ran in
# the order it submitted them. A launch does not wait for the one before it: the
# device runs the runs of one hardware context in the order they were started,
# so a run is started at once, unless it uses a buffer that unfinished work on
# another context, or on the host, still writes or reads. That work is waited for
# first: the device keeps no order across contexts, which run side by side.
#
# What a buffer waits for is in its `SharedBuffer`, which the arrays of the buffer
# (an array and its reshapes) share: the unfinished work that writes it last, and
# the unfinished work since then that reads it. Host reads wait for the writer,
# host writes for the writer and the readers. It also says which side,
# host or device, has written the buffer since the caches were last synced, so
# that a sync happens only where one is needed.
#
# All of it changes under `STATE_LOCK`, which is never held while waiting for the
# device. The locks are taken in the order `DEVICE_LOCK`, a work's own lock,
# `STATE_LOCK`; finishing work never takes `DEVICE_LOCK`.
#
# Work leaves the lists only when it is known to have ended. A wait that is cut
# short, as by Ctrl-C, leaves it where it is, with what it uses alive, and the
# next wait takes it up again. A run whose wait fails with an error while it may
# still be under way is `LOST`: it counts as failed, and what it uses is kept and
# not used again.

"""
    check_host_access()

What everything that reads or writes an [`NPUArray`](@ref) on the host calls
first: it calls `HOST_ACCESS_CHECK[]`, which does nothing until `@fuse` sets it.
In a fused function that is running, a use of an array by the host is an error
(see `host_access`), as the stages of the function run when it returns.
"""
check_host_access() = (HOST_ACCESS_CHECK[]()::Nothing; nothing)
const HOST_ACCESS_CHECK = Ref{Any}(Returns(nothing))

# Which side has written the buffer since the caches of the host were last synced
# with the device.
const IN_SYNC = 0x00
const HOST_NEWER = 0x01
const DEVICE_NEWER = 0x02

# A run on the NPU.
mutable struct DeviceRun
    # The device's handle of the run (an `XRT.Run`); `nothing` once the run has
    # ended and is released.
    run::Any
    # What the run's hardware context is: the `CompiledProgram` it runs on.
    const context::Any
    # When the run started (`time_ns`).
    const started::UInt64
end

# Work on the host that comes after other work. `W` is `Work`, which is defined
# after this as it names it.
mutable struct HostWork{W}
    # The function it calls, with no arguments; `nothing` once it has ended.
    f::Any
    # The unfinished work it comes after.
    deps::Vector{W}
end

# An array that a launch uses, whether the launch reads and writes it, and whether it stores
# past the elements of the array (see `fill_padding!`).
struct ArrayUse
    # An `NPUArray`.
    array::Any
    reads::Bool
    writes::Bool
    pads::Bool
end
ArrayUse(array, reads::Bool, writes::Bool) = ArrayUse(array, reads, writes, false)

# A buffer that a piece of work uses and whether the work reads and writes it.
struct BufferUse
    # A `SharedBuffer`, which is defined after `Work` as it names it.
    buffer::Any
    reads::Bool
    writes::Bool
end

"""
    Work

A run on the NPU, or a piece of host work that comes after runs, such as copying
a padded result to its destination: what a stream has submitted and not yet seen
finish. It holds what it uses until then, so that no buffer is freed while a run
reads or writes it.
"""
mutable struct Work
    # What kind it is, with what only that kind has.
    const job::Union{DeviceRun, HostWork{Work}}
    # The buffers it uses, each once. It stores all of a buffer that it writes
    # and does not read.
    const uses::Vector{BufferUse}
    # The unfinished work that writes what it reads: if one fails, so does this.
    inputs::Vector{Work}
    # What else is to stay alive until it finishes: the kernel, the instruction
    # buffer.
    const keep::Vector{Any}
    # The `Stream` that it was submitted to.
    const stream::Any
    # Why the buffers it writes have no defined contents if it fails.
    const reason::String
    const lock::ReentrantLock
    @atomic done::Bool
    # If it failed: what is said of the buffers it was to store into, and what
    # went wrong, here or in the work whose result it read.
    failure::Union{Nothing, String}
    cause::String
    # The work whose own error made it fail: itself, or one it reads from.
    root::Union{Nothing, Work}
    # Whether its error has been thrown in the task that submitted it.
    reported::Bool
    # Whether it may still be under way though the wait for it failed (see `LOST`).
    lost::Bool
end

Work(job, uses, inputs, keep, stream, reason) =
    Work(job, uses, inputs, keep, stream, reason, ReentrantLock(), false, nothing, "", nothing, false, false)

is_run(w::Work) = w.job isa DeviceRun
# Whether `w` is a run on the hardware context `context`.
runs_on(w::Work, context) = (job = w.job; job isa DeviceRun && job.context === context)

isdone(w::Work) = @atomic :acquire w.done

# In one line: what a work holds leads to all other work.
Base.show(io::IO, w::Work) =
    print(io, "IRON.Work(", is_run(w) ? "a run" : "for the host", ", ", !isdone(w) ? "unfinished" : something(w.failure, "finished"), ")")

# A stand-in for a buffer object in tests, which runs no device: a subtype is all they
# have, with methods of `_bo_sync_to_device` and `_bo_sync_from_device`.
abstract type SimulatedBuffer end

"""
    SharedBuffer

What the arrays of one buffer share (an [`NPUArray`](@ref), its `reshape`s, and
the arrays that `unsafe_wrap` gives of the same memory): the buffer object; the
memory that IRON mapped for it, if it did; whether the buffer is of the memory of an `Array` of the user's; why its
contents are not defined, if they are not, with the work whose error that is,
if it is one's; whether a lost run may still write it; which side has written
it since the caches were synced; whether a launch has stored past the elements of
its arrays since their padding was filled (see `fill_padding!`); and the
unfinished work that writes it last and that reads it since.
"""
mutable struct SharedBuffer
    # The XRT buffer object, which the GC frees with this; `nothing` for an array
    # without elements and without a device.
    const bo::Union{XRT.XRTWrap.BO, SimulatedBuffer, Nothing}
    # Whether the buffer is of the memory of an `Array` of the user's (see
    # `unsafe_wrap`), which the host writes and reads without telling IRON, so
    # every launch syncs it, and is waited for.
    const wrapped::Bool
    # The memory of a wrapped buffer, from its first byte up to the one after its
    # last: another wrapped buffer may be of the same memory.
    const memory::NTuple{2, UInt}
    # The memory that IRON mapped for the buffer (large pages) and its size in
    # bytes, which `end_buffer!` gives back; `nothing` for any other buffer.
    const mapping::Union{Nothing, Tuple{Ptr{Cvoid}, Int}}
    undefined::Union{Nothing, String}
    failed::Union{Nothing, Work}
    lost::Bool
    newer::UInt8
    stale_padding::Bool
    writer::Union{Nothing, Work}
    readers::Vector{Work}
end

function SharedBuffer(bo; wrapped::Bool = false, memory::NTuple{2, UInt} = (UInt(0), UInt(0)), mapping = nothing)
    shared = SharedBuffer(bo, wrapped, memory, mapping, nothing, nothing, false, IN_SYNC, false, nothing, Work[])
    mapping === nothing || finalizer(end_buffer!, shared)
    return shared
end

# End a buffer whose memory IRON mapped, when the GC finds no array of it and no
# work that uses it. The driver has the memory until the buffer object is destroyed,
# so that comes first. It is not left to the finalizer of the buffer object, which
# the GC may run later than this one: `finalize` does nothing for an object that the
# GC has found dead. That finalizer then has nothing left to destroy.
function end_buffer!(shared::SharedBuffer)
    _bo_destroy!(shared.bo)
    unmap(shared.mapping...)
    return nothing
end

# Whether two ranges of memory, each from a first byte up to the one after its
# last, have a byte in common.
overlap(a::NTuple{2, UInt}, b::NTuple{2, UInt}) = a[1] < b[2] && b[1] < a[2]

# Say why the contents of the buffer are not defined, or with `nothing`, that they
# are, and which work's error it is.
function undefine!(st::SharedBuffer, why, failed = nothing)
    st.undefined, st.failed = why, failed
    return nothing
end

"""
    Stream

The unfinished work of a task, in the order it was submitted, and that of it which
failed and whose error has not been thrown yet. Every task has one of its own
(see [`IRON.stream`](@ref)).
"""
mutable struct Stream
    pending::Vector{Work}
    failures::Vector{Work}
end

Stream() = Stream(Work[], Work[])

# Guards the shared buffers, the streams' lists, `UNFINISHED` and `RUN_COUNTS`.
const STATE_LOCK = ReentrantLock()

# All unfinished work, in the order it was submitted: what keeps it, and what it
# uses, alive.
const UNFINISHED = Work[]

# The runs whose wait failed with an error though they may still be under way. They
# are never released, and all they use stays alive with them: the NPU may still
# write the buffers.
const LOST = Work[]

# The most unfinished work a stream keeps; a submission beyond it waits for the
# oldest first.
const MAX_PENDING = 32

const STREAM_KEY = :IRON_stream

"""
    IRON.stream() -> Stream

The stream of the current task, made on first use.
"""
stream() = get!(Stream, task_local_storage(), STREAM_KEY)::Stream

# --- the device's side of a run ---------------------------------------------------
# A run is anything with these four methods; `runtime.jl` has them for an
# `XRT.Run`, and the tests for runs of their own.

# Whether the run has ended, without waiting.
function run_finished end
# Wait for the run to end: `nothing` if it completed, else what the device says.
function run_wait end
# Release what the device holds for the run.
function run_release! end

# --- what buffers wait for ---------------------------------------------------------

# Remove from `st` work that has finished. With `STATE_LOCK` held.
function prune!(st::SharedBuffer)
    st.writer === nothing || isdone(st.writer) && (st.writer = nothing)
    filter!(!isdone, st.readers)
    return st
end

# Whether unfinished work uses the buffer of `st`.
busy(st::SharedBuffer) = @lock STATE_LOCK (prune!(st); st.writer !== nothing || !isempty(st.readers))

# The unfinished work that `uses` come after: the writers of their buffers, and
# of those they write, their readers. With `STATE_LOCK` held.
function dependencies(uses)
    isempty(UNFINISHED) && return Work[]
    deps = Work[]
    for use in uses
        st = use.buffer::SharedBuffer
        prune!(st)
        st.writer === nothing || push!(deps, st.writer)
        use.writes && append!(deps, st.readers)
        st.wrapped && overlapping!(deps, st, use.writes)
    end
    return unique!(deps)
end

# Add to `deps` the unfinished work on other wrapped buffers of memory that `st`
# has too, as `unsafe_wrap` makes them of memory it is given again: what writes
# it, and for a use that writes (`write`), what reads it.
function overlapping!(deps::Vector{Work}, st::SharedBuffer, write::Bool)
    for work in UNFINISHED, use in work.uses
        other = use.buffer::SharedBuffer
        (other !== st && other.wrapped && (write || use.writes) && overlap(st.memory, other.memory)) && push!(deps, work)
    end
    return deps
end

# The buffers that the arrays of `uses` are on, each once, read and written if
# one of its arrays is. `nothing` among `uses` stands for no array.
function merged_uses(uses)
    merged = BufferUse[]
    for use in uses
        use === nothing && continue
        st = shared_buffer(use.array)
        i = findfirst(m -> m.buffer === st, merged)
        if i === nothing
            push!(merged, BufferUse(st, use.reads, use.writes))
        else
            merged[i] = BufferUse(st, merged[i].reads | use.reads, merged[i].writes | use.writes)
        end
    end
    return merged
end

# The unfinished writers of the buffers that `uses` read. With `STATE_LOCK` held.
inputs(uses) = isempty(UNFINISHED) ? Work[] :
    unique!(Work[use.buffer.writer for use in uses if use.reads && use.buffer.writer !== nothing])

# Record the new `work` in its buffers and in its stream. With
# `STATE_LOCK` held.
function register!(work::Work)
    for use in work.uses
        st = use.buffer::SharedBuffer
        if use.writes
            # What stores all of a buffer defines it.
            use.reads || undefine!(st, nothing)
            st.writer = work
            empty!(st.readers)
        else
            push!(st.readers, work)
        end
    end
    push!(UNFINISHED, work)
    push!(work.stream.pending, work)
    return work
end

# --- finishing work ---------------------------------------------------------------

"""
    finish!(work; throw = false) -> work

Wait for `work` to end, if it has not, and record that it has: in the buffers it
used and in its stream. Host work runs then, after what it comes after. If the
work failed, the buffers it was the last to write have no defined contents, with
the reason. With `throw`, its error is thrown if it failed and was not thrown
before.

An `InterruptException` is thrown in any case, and leaves the work unfinished: the
device may still be running it.
"""
function finish!(w::Work; throw::Bool = false)
    if !isdone(w)
        # The device has finished the runs of the context that came before.
        is_run(w) && finish_before!(w)
        @lock w.lock isdone(w) || complete!(w)
    end
    throw && report!(w)
    return w
end

# Throw the error of `w`, if it failed and that was not thrown yet.
function report!(w::Work)
    (w.failure === nothing || w.reported) && return nothing
    @lock STATE_LOCK mark_reported!(w)
    throw(failure_error(w))
end

# Record that the error of `w` is being thrown, and with it that of the work it
# comes from, so that the task does not throw it again. If another task submitted
# them, that one still has it thrown. With `STATE_LOCK` held.
function mark_reported!(w::Work)
    s = stream()
    for x in (w, w.root)
        (x === nothing || x.stream !== s) && continue
        x.reported = true
        filter!(f -> f !== x, s.failures)
    end
    return nothing
end

failure_error(w::Work) = ErrorException("IRON: $(w.failure)")

# Finish the unfinished runs on the context of `w` that were started before it.
function finish_before!(w::Work)
    earlier = @lock STATE_LOCK begin
        i = something(findfirst(x -> x === w, UNFINISHED), 1)
        i == 1 ? Work[] : filter(x -> runs_on(x, w.job.context), UNFINISHED[1:(i - 1)])
    end
    foreach(finish!, earlier)
    return nothing
end

# What `finish!` does with the lock of `w` held. If the wait is interrupted, nothing
# is recorded. Ctrl-C is held off while the end of the work is.
function complete!(w::Work)
    job = w.job
    wrong = job isa DeviceRun ? wait_run!(w, job) : finish_host!(w, job)
    ended = time_ns()
    disable_sigint() do
        # The run is released first, as it refers to the buffers: once its end is
        # recorded, they may be freed.
        if job isa DeviceRun && !w.lost && job.run !== nothing
            run = job.run
            job.run = nothing
            run_release!(run)
        end
        @lock STATE_LOCK record_end!(w, wrong, ended)
    end
    return nothing
end

# Wait for the run of `w`, and return what went wrong, if anything. An error of the
# wait is the run's, which is lost unless it has ended.
function wait_run!(w::Work, job::DeviceRun)
    try
        return run_wait(job.run)
    catch err
        err isa InterruptException && rethrow()
        w.lost = !has_ended(job.run)
        return sprint(showerror, err)
    end
end

function has_ended(run)
    try
        return run_finished(run)
    catch err
        err isa InterruptException && rethrow()
        return false
    end
end

# Do the host work `w` once what it comes after has finished, and return what went
# wrong, if anything. If its inputs failed it is not done, and fails with them.
function finish_host!(w::Work, job::HostWork)
    foreach(finish!, job.deps)
    (isempty(w.cause) && all(input -> input.failure === nothing, w.inputs)) || return nothing
    @lock STATE_LOCK foreach(use -> sync_to_host!(use.buffer), w.uses)
    try
        job.f()
        return nothing
    catch err
        err isa InterruptException && rethrow()
        return sprint(showerror, err)
    finally
        @lock STATE_LOCK for use in w.uses
            use.writes && (use.buffer.newer = HOST_NEWER)
        end
    end
end

# Record that `w` has ended, at the time `ended`, and what went `wrong`, if
# anything: in its buffers, its stream and the counts. With `STATE_LOCK` held.
function record_end!(w::Work, wrong, ended::UInt64)
    job = w.job
    job isa DeviceRun && add_seconds!(job.started, ended)
    if wrong !== nothing
        w.cause, w.root = wrong, w
        w.failure = "$(w.reason): $wrong"
        push!(w.stream.failures, w)
    else
        i = findfirst(input -> input.failure !== nothing, w.inputs)
        i === nothing || ((w.cause, w.root) = (w.inputs[i].cause, w.inputs[i].root))
        isempty(w.cause) || (w.failure = "$(w.reason), as a launch whose result it reads failed: $(w.cause)")
    end
    for use in w.uses
        st, written = use.buffer::SharedBuffer, use.writes
        # Of a buffer that later work writes, that work says what it holds, unless
        # this one may still write it.
        last = st.writer === w
        last && (st.writer = nothing)
        st.lost |= w.lost && written
        # The host reads an array of its own memory without telling, so what a run
        # stored into one is synced here, whichever wait finished the run. Until
        # then the host keeps the rule not to write the array, so no line of its
        # caches is dirty.
        if written && st.wrapped && job isa DeviceRun && !w.lost
            _bo_sync_from_device(st.bo)
            last && st.newer == DEVICE_NEWER && (st.newer = IN_SYNC)
        end
        (last || st.lost) && w.failure !== nothing && undefine!(st, w.failure, w)
        filter!(r -> r !== w, st.readers)
    end
    filter!(x -> x !== w, UNFINISHED)
    filter!(x -> x !== w, w.stream.pending)
    job isa HostWork && ((job.f, job.deps) = (nothing, Work[]))
    w.inputs = Work[]
    w.lost ? push!(LOST, w) : foreach(empty!, (w.keep, w.uses))
    @atomic :release w.done = true
    return nothing
end

# Sync the buffer `st` back from the device if that wrote it last. With
# `STATE_LOCK` held.
function sync_to_host!(st::SharedBuffer)
    st.newer == DEVICE_NEWER || return nothing
    _bo_sync_from_device(st.bo)
    st.newer = IN_SYNC
    return nothing
end

# Finish the oldest unfinished work, of any task, that has ended on the device: a
# task may end without waiting for its own. Beyond `MAX_PENDING` unfinished in the
# stream `s`, finish its oldest whether or not it has ended.
function reap!(s::Stream)
    while true
        w = @lock STATE_LOCK isempty(UNFINISHED) ? nothing : first(UNFINISHED)
        (w === nothing || !finished_now(w)) && break
        finish!(w)
    end
    while true
        w = @lock STATE_LOCK length(s.pending) < MAX_PENDING ? nothing : first(s.pending)
        w === nothing && return nothing
        finish!(w)
    end
    return
end

# Whether `w` can be finished without waiting: a run the device has ended, or
# host work after work that has all finished.
function finished_now(w::Work)
    isdone(w) && return true
    trylock(w.lock) || return false
    try
        job = w.job
        return isdone(w) || (job isa DeviceRun ? run_finished(job.run) : all(isdone, job.deps))
    finally
        unlock(w.lock)
    end
end

# Wait until the host may read the buffer of `st` (`write = false`) or write it, and
# call `then()` before other work can be submitted.
function wait_host!(then, st::SharedBuffer, write::Bool)
    while true
        deps = @lock STATE_LOCK begin
            found = dependencies((BufferUse(st, !write, write),))
            isempty(found) && then()
            found
        end
        isempty(deps) && return nothing
        foreach(finish!, deps)
    end
    return
end

wait_host!(st::SharedBuffer, write::Bool) = wait_host!(Returns(nothing), st, write)

# Wait for the unfinished runs on `context`.
function finish_context!(context)
    runs = @lock STATE_LOCK filter(w -> runs_on(w, context), UNFINISHED)
    foreach(finish!, runs)
    return nothing
end

# Fail if a lost run used `context`: the NPU may be stuck in it. It is not closed
# and opened again, as that would free what the run may still use.
function check_context(context)
    i = @lock STATE_LOCK findfirst(w -> runs_on(w, context), LOST)
    i === nothing || error(
        "IRON: this design cannot run any more, as the NPU may still be running a launch of it that \
        could not be waited for: $(LOST[i].cause). Restart Julia to use it again"
    )
    return nothing
end

# How long the end of the process waits for the next unfinished run to end, in
# seconds.
const EXIT_SECONDS = 10.0

# Finish the unfinished runs before the process ends (see `__init__`), as XRT aborts
# it when a run that has not ended is released. What is left for the host is not
# done: nothing reads it any more. This gives up when no run has ended for
# `seconds`, and never throws.
function finish_at_exit(; seconds = EXIT_SECONDS)
    deadline = time() + seconds
    try
        runs = @lock STATE_LOCK filter(is_run, UNFINISHED)
        while !isempty(runs) && time() < deadline
            i = findfirst(finished_now, runs)
            if i === nothing
                # Another task may be the one that waits for a run.
                yield()
                Libc.systemsleep(1.0e-4)
            else
                finish!(popat!(runs, i))
                deadline = time() + seconds
            end
        end
    catch err
        @debug "IRON: waiting for the unfinished runs failed" err
    end
    return nothing
end

# --- submitting -------------------------------------------------------------------

"""
    submit_run!(prepare, start, context, uses; reason, flush_all = false) -> Work

Submit a run on the hardware context `context` that uses the arrays of `uses`,
an `ArrayUse` for each buffer of the design in their order or `nothing` for no
array: an array that it writes and does not read, it stores all of.
Unfinished work that it depends on (it reads or writes what that writes, or writes
what that reads) is waited for first, unless it is a run on the same context, which
the device runs first. That what it reads has defined contents is checked then, and
that no lost run may still write what it writes, or used the context.
`prepare()` is called with `DEVICE_LOCK` held, to open the design;
`start(prepared, bos)` with the buffers locked too, to start the run on the
buffer objects `bos` (in the order of `uses`, `nothing` for none) and return it
with a `Vector{Any}` of what else it is to keep alive. Buffers the host has written since
are synced to the device first, and all of them with `flush_all`.
"""
function submit_run!(prepare, start, context, uses; reason::AbstractString, flush_all::Bool = false)
    s = stream()
    reap!(s)
    merged = merged_uses(uses)
    arrays = Any[use === nothing ? nothing : use.array for use in uses]
    arguments = Any[a === nothing ? nothing : buffer(a) for a in arrays]
    # The arrays of the host's own memory, which it writes and reads without telling.
    wrapped = Any[a for a in arrays if a !== nothing && is_wrapped(a)]
    others() = filter!(d -> !runs_on(d, context), dependencies(merged))
    function check_uses()
        check_context(context)
        for use in uses
            use === nothing && continue
            use.writes && check_memory(use.array)
            use.reads && check_defined(use.array)
        end
        return nothing
    end
    # Start the run, unless another task has submitted work to wait for since; what
    # it reads may also have been found to be undefined since.
    function start_now(prepared)
        isempty(others()) || return nothing
        check_uses()
        for use in merged
            st = use.buffer::SharedBuffer
            (st.newer == HOST_NEWER || flush_all) && _bo_sync_to_device(st.bo)
            st.newer == HOST_NEWER && (st.newer = IN_SYNC)
        end
        # An earlier run on this context may still store into one of them. The
        # sync writes back the lines of the caches that the host has written
        # and drops the others, and the host writes none before it has
        # synchronized, so nothing that such a run stored is overwritten.
        flush_all || foreach(a -> _bo_sync_to_device(a.shared.bo), wrapped)
        run, keep = start(prepared, arguments)
        count_run!(context)
        for use in merged
            use.writes && (use.buffer.newer = DEVICE_NEWER)
        end
        foreach(use -> use !== nothing && use.pads && (shared_buffer(use.array).stale_padding = true), uses)
        push!(keep, arrays)
        return register!(Work(DeviceRun(run, context, time_ns()), merged, inputs(merged), keep, s, reason))
    end
    while true
        # Waiting on the host holds no lock.
        while true
            waits = @lock STATE_LOCK others()
            isempty(waits) && break
            foreach(finish!, waits)
        end
        check_uses()
        work = @lock DEVICE_LOCK begin
            prepared = prepare()
            # Ctrl-C is held off: a run that is started is registered.
            disable_sigint(() -> @lock STATE_LOCK start_now(prepared))
        end
        work === nothing || return work
    end
    return
end

is_wrapped(a) = shared_buffer(a).wrapped

"""
    defer_host!(f, from, to; reason) -> Work

Host work, `f()`, that reads the buffer of `from` and stores all of that of `to`,
to run once the unfinished work it comes after has finished: when a later use of
one of the buffers needs it, or the stream is synchronized. `f` uses the host
arrays it captures, not the `NPUArray`s, whose buffers a plan may swap for others
in the meantime (see `rotate!`). It is called again if it was interrupted.
"""
function defer_host!(f, from, to; reason::AbstractString)
    check_memory(to)
    s = stream()
    uses = merged_uses((ArrayUse(from, true, false), ArrayUse(to, false, true)))
    work = @lock STATE_LOCK begin
        job = HostWork{Work}(f, dependencies(uses))
        work = Work(job, uses, inputs(uses), Any[from, to], s, reason)
        st = shared_buffer(from)
        st.undefined === nothing || ((work.cause, work.root) = (st.undefined, st.failed === nothing ? nothing : st.failed.root))
        register!(work)
    end
    return work
end

# --- the host's side --------------------------------------------------------------

shared_buffer(a) = a.shared

# Wait until the host may read `a`, or with `write`, write it, and make its host
# mapping hold what the device stored last: also before a write, so that what the
# host leaves as it is stays what the device has.
function host_sync!(a; write::Bool = false)
    st = shared_buffer(a)
    buffer(a)
    wait_host!(() -> sync_to_host!(st), st, write)
    write && check_memory(a)
    return nothing
end

# What comes before the host reads `a`, which is to have defined contents, and
# before it writes it.
host_read!(a) = (host_sync!(a); check_defined(a))
host_write!(a) = host_sync!(a; write = true)

# Record that the host has written `a`: the device is given it before it next
# reads it. A run that writes `a`, which only another task can have submitted since
# `host_write!`, is waited for: when it ended, the host's side would be the older.
function host_wrote!(a)
    st = shared_buffer(a)
    return wait_host!(() -> (st.newer = HOST_NEWER), st, false)
end

"""
    IRON.synchronize()

Wait for the launches of the current task. A launch (a product, an
[`@fuse`](@ref) expression, an `@npu` launch, or [`run!`](@ref) with `async =
true`) returns when it is submitted, before it has finished; reading its result
waits for it, so this is needed only to time launches or to have their errors.
Launches of other tasks are not waited for, also of tasks that this one has
spawned: they call it themselves.

In a function under [`@fuse`](@ref), whose stages are submitted when it
returns, this is an error. If a run
failed and its error was not thrown yet, it is thrown now; the buffers that the
run was to store into have no defined contents (see [`NPUArray`](@ref)).

See also [`IRON.@sync`](@ref).
"""
function synchronize()
    check_host_access()
    s = stream()
    while true
        w = @lock STATE_LOCK isempty(s.pending) ? nothing : first(s.pending)
        w === nothing && break
        finish!(w)
    end
    failed = @lock STATE_LOCK begin
        found = copy(s.failures)
        foreach(mark_reported!, found)
        found
    end
    isempty(failed) || throw(failure_error(first(failed)))
    return nothing
end

"""
    IRON.synchronize(a::NPUArray)

Wait for the unfinished work, of any task, that reads or writes the buffer of `a`.
"""
function synchronize(a)
    check_host_access()
    wait_host!(shared_buffer(a), true)
    return nothing
end

"""
    IRON.@sync ex

Evaluate `ex`, wait for the launches of the current task as
[`IRON.synchronize`](@ref) does, and return the value of `ex`. A launch returns
before it has finished, so this is how to time one:

    @elapsed IRON.@sync mul!(C, A, B)
"""
macro sync(ex)
    return quote
        local value = $(esc(ex))
        synchronize()
        value
    end
end
