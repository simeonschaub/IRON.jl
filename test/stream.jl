# Asynchronous launches: what waits for what, the syncs of the caches, errors at the
# wait and work kept alive. The first testsets run on the host, with a device of
# their own (`FakeRun`, `FakeBuffer`); the last ones run on the NPU when the machine
# has one.
#
#     julia --project=test test/stream.jl

using IRON
using IRON: ArrayUse
using BFloat16s: BFloat16
using NNlib: NNlib, conv, relu
using Random: Xoshiro
using Test

@isdefined(npu_present) || (
    npu_present() = get(ENV, "IRON_TEST_NPU", "1") != "0" && isdir("/dev/accel") &&
        !isempty(readdir("/dev/accel"))
)
# Run `f` without what a compilation prints.
quietly(f) = redirect_stdout(f, devnull)

include("stream_designs.jl")

# Whether the address `p` is in memory of this process.
is_mapped(p) = any(eachline("/proc/self/maps")) do line
    first, last = parse.(UInt, split(line[1:(findfirst(' ', line) - 1)], '-'); base = 16)
    first <= UInt(p) < last
end
# Mapped memory for which the system is told to give small pages.
function map_small_pages(nbytes)
    p = IRON.map_large_pages(nbytes)
    MADV_NOHUGEPAGE = Cint(15)
    p === nothing || @ccall madvise(p::Ptr{Cvoid}, nbytes::Csize_t, MADV_NOHUGEPAGE::Cint)::Cint
    return p
end
# The flags that the system has for the memory at `p`, two letters each.
function memory_flags(p)
    inside = false
    for line in eachline("/proc/self/smaps")
        if (range = match(r"^([0-9a-f]+)-([0-9a-f]+) ", line)) !== nothing
            first, last = parse.(UInt, range.captures; base = 16)
            inside = first <= UInt(p) < last
        elseif inside && startswith(line, "VmFlags:")
            return split(line)[2:end]
        end
    end
    return String[]
end

# --- a device on the host ---------------------------------------------------------
# It keeps the order of runs on one context and none across contexts, as the NPU
# does. Nothing depends on how long anything takes: a slow run ends when it is
# waited for, or when a test ends it, and any other as soon as those before it on
# its context have. So a run that should have waited for a slow one computes with
# what was there before.

mutable struct FakeContext
    queue::Vector{Any}
end
FakeContext() = FakeContext(Any[])

mutable struct FakeRun
    context::FakeContext
    effect::Any      # what it does to the device's memory when it ends
    slow::Bool
    fail::Bool
    on_wait::Any     # called at every wait for it
    ended::Bool
    released::Bool
    on_ask::Any      # called when its state is asked for
end

function fake_start(context, effect; slow, fail, on_wait)
    run = FakeRun(context, effect, slow, fail, on_wait, false, false, Returns(nothing))
    push!(context.queue, run)
    end_quick!(context)
    return run
end

function end_first!(context)
    run = popfirst!(context.queue)
    run.fail || run.effect()
    run.ended = true
    return nothing
end

function end_quick!(context)
    while !isempty(context.queue) && !first(context.queue).slow
        end_first!(context)
    end
    return nothing
end

# End `run`, the runs before it on its context, and the quick ones after it.
function end!(run::FakeRun)
    while !run.ended
        end_first!(run.context)
    end
    return end_quick!(run.context)
end

IRON.run_finished(run::FakeRun) = (run.on_ask(); run.ended)
function IRON.run_wait(run::FakeRun)
    run.released && error("waited for a run that was released")
    run.on_wait()
    end!(run)
    return run.fail ? "the device reports ERT_CMD_STATE_ERROR" : nothing
end
IRON.run_release!(run::FakeRun) = (run.ended || error("released a run that has not ended"); run.released = true; nothing)

# The device's memory of a buffer, which only a sync makes the same as the host's.
mutable struct FakeBuffer <: IRON.Bo
    memory::Vector{Int32}
    host::Vector{Int32}
    to_device::Int
    from_device::Int
end
IRON._bo_sync_to_device(b::FakeBuffer) = (copyto!(b.memory, b.host); b.to_device += 1; nothing)
IRON._bo_sync_from_device(b::FakeBuffer) = (copyto!(b.host, b.memory); b.from_device += 1; nothing)

# A buffer object that notes when it is destroyed: its address, and whether its memory is mapped then.
mutable struct EndedBuffer <: IRON.Bo
    log::Vector{Tuple{UInt, Bool}}
    address::UInt
    destroyed::Bool
end
function IRON._bo_destroy!(b::EndedBuffer)
    b.destroyed || push!(b.log, (b.address, is_mapped(b.address)))
    b.destroyed = true
    return nothing
end

function fake_array(x::Vector{Int32})
    data = copy(x)
    a = IRON.NPUArray{Int32, 1}(FakeBuffer(fill(typemin(Int32), length(x)), data, 0, 0), data)
    IRON.host_wrote!(a)
    return a
end
fake_array() = fake_array(zeros(Int32, 16))
syncs(a) = (a.shared.bo.to_device, a.shared.bo.from_device)

# Submit a run on `context` that computes `f.(from)` into `to`.
function fake_run!(f, context, to, from; slow = false, fail = false, on_wait = Returns(nothing), prepare = Returns(nothing))
    start(_, (out, in)) = (fake_start(context, () -> (out.memory .= f.(in.memory)); slow, fail, on_wait), Any[])
    return IRON.submit_run!(prepare, start, context, [ArrayUse(to, false, true), ArrayUse(from, true, false)]; reason = "the fake run did not complete")
end

# Two launches with a buffer in common, each a design and the arrays it reads and
# writes, the first of them long: in all orders of reads and writes. The other is on
# the same design or on another one, for which the device keeps no order.
hazards(second) = (
    "read after write" => ((:long, :a, :b), (second, :b, :c)),
    "write after read" => ((:long, :b, :c), (second, :a, :b)),
    "write after write" => ((:long, :a, :b), (second, :a, :b)),
    "read after read" => ((:long, :a, :b), (second, :a, :c)),
)

# Launch `launches` with `launch!(design, from, to)` on arrays that `array` makes, of
# numbers that `seed` gives, and say whether the arrays end up as if the launches
# had run one after the other.
function in_order(launch!, array, n, launches, seed)
    rng = Xoshiro(seed)
    expected = Dict(name => rand(rng, Int32(-1000):Int32(1000), n) for name in (:a, :b, :c))
    arrays = Dict(name => array(x) for (name, x) in expected)
    for (design, from, to) in launches
        launch!(design, arrays[from], arrays[to])
        expected[to] = STREAM_FUNCTIONS[design].(expected[from])
    end
    IRON.synchronize()
    return all(Array(arrays[name]) == expected[name] for name in (:a, :b, :c))
end

@testset "asynchronous launches" begin
    one, two = FakeContext(), FakeContext()
    x0 = collect(Int32, 1:16)
    failed = "ERT_CMD_STATE_ERROR"

    @testset "$name on $(second === :long ? "one design" : "two designs")" for second in (:long, :one), (name, launches) in hazards(second)
        contexts = Dict(:long => FakeContext(), :one => FakeContext())
        works = IRON.Work[]
        waited = Bool[]
        @test in_order(fake_array, 16, launches, 1) do design, from, to
            push!(works, fake_run!(STREAM_FUNCTIONS[design], contexts[design], to, from; slow = design === :long))
            push!(waited, IRON.isdone(first(works)))
        end
        # Only another design, and only with something to wait for, waits.
        @test last(waited) == (second === :one && name != "read after read")
    end

    @testset "arrays of the host's own memory" begin
        # A run that stores into one is not waited for. Each way to synchronize
        # gives the host what it stored: the host reads such an array without
        # telling.
        wrapped() = (data = zeros(Int32, 16); NPUArray{Int32, 1}(IRON.SharedBuffer(FakeBuffer(fill(typemin(Int32), 16), data, 0, 0); wrapped = true), data, data))
        a, y = fake_array(x0), wrapped()
        ways = (() -> IRON.synchronize(), () -> IRON.synchronize(y), () -> Array(y), () -> IRON.on_host(sum, y))
        for (i, synchronize) in enumerate(ways)
            fill!(y.data, 0)
            w = fake_run!(add_one, one, y, a; slow = true)
            @test !IRON.isdone(w) && all(iszero, y.data) && syncs(y) == (i, i - 1)
            synchronize()
            @test IRON.isdone(w) && y.data == x0 .+ 1 && syncs(y) == (i, i)
        end
        # Two runs into the same array, and a third that loads what they stored.
        n, z = syncs(y)[2], fake_array()
        fake_run!(add_one, one, y, a; slow = true)
        fake_run!(add_one, one, z, y; slow = true)
        w = fake_run!(add_one, one, y, z; slow = true)
        @test !IRON.isdone(w) && y.data == x0 .+ 1
        IRON.synchronize()
        @test y.data == x0 .+ 3 && syncs(y)[2] == n + 2 && Array(z) == x0 .+ 2
        # A run that fails throws at the synchronization, and the array has no
        # defined contents.
        w = fake_run!(add_one, one, y, a; slow = true, fail = true)
        @test !IRON.isdone(w)
        @test_throws failed IRON.synchronize()
        @test_throws "no defined contents" Array(y)
        # So does the wait for the array, as the host is about to read its memory.
        fake_run!(add_one, one, y, a; slow = true, fail = true)
        @test_throws failed IRON.synchronize(y)
        @test IRON.synchronize() === nothing
        # One that the host wrote is synced once for a run, also if it is given twice.
        for write! in (() -> fill!(y, 1), () -> (y.data .= 1))
            write!()
            before = syncs(y)[1]
            fake_run!(add_one, one, reshape(y, 16), y)
            @test syncs(y)[1] == before + 1
            IRON.synchronize()
            @test all(==(2), y.data)
        end
        # Host work that stores into one is not waited for either.
        y2 = wrapped()
        w = fake_run!(add_one, one, z, a; slow = true)
        h = IRON.defer_host!(() -> (y2.data .= z.data .+ 1), z, y2; reason = "test")
        @test !IRON.isdone(h) && all(iszero, y2.data)
        IRON.synchronize()
        @test IRON.isdone(h) && y2.data == x0 .+ 2
        # One that only loads from it is not, and the device is given what the
        # host wrote before every run.
        x, b = wrapped(), fake_array()
        x.data .= x0
        w = fake_run!(add_one, one, b, x; slow = true)
        @test !IRON.isdone(w) && syncs(x) == (1, 0)
        @test Array(b) == x0 .+ 1 && IRON.isdone(w)
        x.data .= 5
        fake_run!(add_one, one, b, x)
        @test Array(b) == fill(Int32(6), 16) && syncs(x) == (2, 0)
    end

    @testset "arrays without an NPU" begin
        # An array without elements has no buffer, and opens no device.
        @test size(NPUArray{Float32}(undef, 0, 4)) == (0, 4) && isempty(Array(NPUArray(Int32[])))
        # What XRT says is in the error, whatever it is. Errors that are not XRT's stay as they are.
        @test_throws ["could not open the NPU (No such device)", "`amdxdna`"] IRON.open_device(() -> error("No such device"))
        @test_throws InterruptException IRON.open_device(() -> throw(InterruptException()))
        @test_throws UndefVarError IRON.open_device(() -> throw(UndefVarError(:Device)))
    end

    @testset "two wrapped arrays of the same memory" begin
        # `unsafe_wrap` of memory that is wrapped already gives another buffer.
        # Launches on the two come in the order they were submitted, also on two
        # designs, where only part of the memory is shared as well.
        wrapped(memory) = (data = zeros(Int32, 16); NPUArray{Int32, 1}(IRON.SharedBuffer(FakeBuffer(zeros(Int32, 16), data, 0, 0); wrapped = true, memory), data, data))
        whole, half, other = (UInt(4096), UInt(8192)), (UInt(6144), UInt(10240)), (UInt(8192), UInt(12288))
        for second in (whole, half), stores_first in (true, false)
            a, b, x, y = wrapped(whole), wrapped(second), fake_array(x0), fake_array()
            w = stores_first ? fake_run!(add_one, one, a, x; slow = true) : fake_run!(add_one, one, y, a; slow = true)
            stores_first ? fake_run!(add_one, two, y, b) : fake_run!(add_one, two, b, x)
            @test IRON.isdone(w)
            # The host's use of one waits for a run that stores into the other.
            w = fake_run!(add_one, one, a, x; slow = true)
            IRON.synchronize(b)
            @test IRON.isdone(w)
        end
        # Two that only load, and arrays of other memory, wait for nothing.
        a, b, c, x, y = wrapped(whole), wrapped(whole), wrapped(other), fake_array(x0), fake_array()
        w = fake_run!(add_one, one, y, a; slow = true)
        fake_run!(add_one, two, x, b)
        @test !IRON.isdone(w)
        IRON.synchronize()
        w = fake_run!(add_one, one, a, x; slow = true)
        fake_run!(add_one, two, y, c)
        fake_run!(add_one, two, c, x)
        @test !IRON.isdone(w)
        IRON.synchronize()
    end

    @testset "writing an array on the host without reading it" begin
        # With `read = false` nothing is synced from the device, and an array
        # without defined contents is taken and has them after.
        a, b = fake_array(x0), fake_array()
        w = fake_run!(add_one, one, b, a; slow = true)
        IRON.on_host(data -> fill!(data, 7), b; read = false)
        @test IRON.isdone(w) && syncs(b)[2] == 0 && Array(b) == fill(Int32(7), 16)
        IRON.undefine!(b, "test")
        @test_throws "no defined contents" IRON.on_host(sum, b)
        IRON.on_host(data -> fill!(data, 3), b; read = false)
        @test b.shared.undefined === nothing && Array(b) == fill(Int32(3), 16)
        # So with the methods that store all of an array, but not a part of it.
        for (write!, synced) in ((b -> fill!(b, 7), 0), (b -> copyto!(b, x0), 0), (b -> copyto!(b, x0[1:8]), 1))
            fake_run!(add_one, one, b, a)
            before = syncs(b)[2]
            write!(b)
            @test syncs(b)[2] == before + synced
        end
        @test Array(b) == [x0[1:8]; x0[9:end] .+ 1]
        # Without `write` the device is not given the array again.
        before = syncs(a)
        IRON.on_host(sum, a; read = false, write = false)
        fake_run!(add_one, one, b, a)
        @test syncs(a) == before
    end

    @testset "the host waits for runs" begin
        a, b = fake_array(x0), fake_array()
        # To write what a run reads, through a reshape as well.
        writes = (
            a -> copyto!(a, zero(x0)), a -> fill!(a, 0), a -> IRON.on_host(d -> fill!(d, 0), a),
            a -> fill!(reshape(a, 4, 4), 0),
        )
        for write! in writes
            copyto!(a, x0)
            w = fake_run!(add_one, one, b, a; slow = true)
            write!(a)
            @test IRON.isdone(w)
            @test Array(b) == x0 .+ 1 && all(iszero, Array(a))
        end
        # To write what a run writes, and to read it, but not to read what it reads.
        fake_run!(add_one, one, b, a; slow = true)
        fill!(b, -1)
        @test all(==(-1), Array(b))
        w = fake_run!(add_one, one, b, a; slow = true)
        @test all(iszero, Array(a)) && !IRON.isdone(w)
        @test all(==(1), Array(reshape(b, 4, 4))) && IRON.isdone(w)
        fake_run!(add_one, one, b, a; slow = true)
        IRON.synchronize(reshape(a, 4, 4))
        @test isempty(IRON.UNFINISHED)
    end

    @testset "syncs of the caches" begin
        a, b = fake_array(x0), fake_array()
        # What the host wrote goes to the device once, before a run that uses it.
        @test syncs(a) == (0, 0)
        fake_run!(add_one, one, b, a)
        fake_run!(add_one, one, b, a)
        @test syncs(a) == (1, 0)
        # What a run wrote comes back once, when the host reads it.
        @test syncs(b)[2] == 0
        @test Array(b) == Array(b) == x0 .+ 1
        @test syncs(b)[2] == 1
        # What a run wrote is not sent again for the next run.
        sent = syncs(b)[1]
        fake_run!(add_one, one, a, b)
        @test syncs(b) == (sent, 1)
        @test Array(a) == x0 .+ 2 && syncs(a) == (1, 1)
        # A host write goes again, and one of a part of what a run wrote keeps the
        # rest of it.
        fake_run!(add_one, one, b, a)
        IRON.on_host(d -> (d[1] = 100), b)
        @test syncs(b) == (sent, 2)
        fake_run!(add_one, one, a, b)
        @test syncs(b) == (sent + 1, 2)
        @test Array(a) == [101; x0[2:end] .+ 4]
        # Only a read leaves the two in sync.
        IRON.on_host(sum, a; write = false)
        fake_run!(add_one, one, b, a)
        @test syncs(a) == (1, 2)
    end

    @testset "work for the host after a run" begin
        a, b, c, d = fake_array(x0), fake_array(), fake_array(), fake_array()
        # The device has what c holds before the copy.
        fake_run!(add_one, two, d, c)
        w = fake_run!(add_one, one, b, a; slow = true)
        from, to = b.data, c.data
        host = IRON.defer_host!(() -> copyto!(to, from), b, c; reason = "the copy did not complete")
        @test !IRON.isdone(host) && !IRON.isdone(w)
        # A run that reads c has the copy made first, after the run.
        fake_run!(add_two, two, d, c)
        @test IRON.isdone(host) && Array(d) == x0 .+ 3
        # The copy stores all of c, so what a run stored there is not synced for it.
        fake_run!(add_one, two, c, a)
        before = syncs(c)[2]
        IRON.defer_host!(() -> copyto!(to, from), b, c; reason = "the copy did not complete")
        @test Array(c) == x0 .+ 1 && syncs(c)[2] == before
        IRON.synchronize()
    end

    @testset "every task has a stream of its own" begin
        @test IRON.stream() === IRON.stream()
        results = map(1:4) do t
            Threads.@spawn begin
                local context, a, b = FakeContext(), fake_array(x0 .* Int32(t)), fake_array()
                for _ in 1:10
                    fake_run!(add_one, context, b, a; slow = true)
                    fake_run!(identity, context, a, b; slow = true)
                end
                s = IRON.stream()
                pending = length(s.pending)
                IRON.synchronize()
                (Array(a), pending, isempty(s.pending), s)
            end
        end
        results = fetch.(results)
        @test all(r[1] == x0 .* Int32(t) .+ 10 && r[2] == 20 && r[3] for (t, r) in enumerate(results))
        @test allunique(objectid(r[4]) for r in results)
    end

    @testset "how much is unfinished" begin
        # A run that a task left, and that has ended, is finished by the next
        # submission of another.
        a = fake_array(x0)
        w = fetch(Threads.@spawn fake_run!(add_one, FakeContext(), fake_array(), a; slow = true))
        end!(w.job.run)
        @test !IRON.isdone(w)
        fake_run!(add_one, one, fake_array(), a)
        @test IRON.isdone(w)
        # So it is behind a run that has not ended, and a run whose state cannot be
        # asked for is left alone.
        stuck = fake_run!(add_one, two, fake_array(), a; slow = true)
        broken = fake_run!(add_one, FakeContext(), fake_array(), a; slow = true)
        broken.job.run.on_ask = () -> error("no state")
        w = fetch(Threads.@spawn fake_run!(add_one, FakeContext(), fake_array(), a))
        fake_run!(add_one, one, fake_array(), a)
        @test IRON.isdone(w) && !IRON.isdone(stuck) && !IRON.isdone(broken)
        broken.job.run.on_ask = Returns(nothing)
        IRON.synchronize()
        # Beyond `MAX_PENDING`, a submission waits for the oldest run and no other.
        works = [fake_run!(add_one, one, fake_array(), a; slow = true) for _ in 1:IRON.MAX_PENDING]
        @test !any(IRON.isdone, works)
        push!(works, fake_run!(add_one, one, fake_array(), a; slow = true))
        @test IRON.isdone.(works) == [true; falses(IRON.MAX_PENDING)]
        IRON.synchronize()
        @test all(IRON.isdone, works)
    end

    @testset "an error is thrown where its result is used" begin
        a, b, c = fake_array(x0), fake_array(), fake_array()
        fail!(context, to, from) = fake_run!(add_one, context, to, from; slow = true, fail = true)
        # By the reads of what the run was to store and of what follows from it,
        # and not again by `synchronize`.
        fail!(one, b, a)
        fake_run!(add_one, one, c, b)
        @test_throws "the fake run did not complete: the device reports $failed" Array(b)
        @test_throws "as a launch whose result it reads failed: the device reports $failed" Array(c)
        @test IRON.synchronize() === nothing
        # The result of the later run alone reports it too, and the wait for it.
        for check in (_ -> Array(c), w -> IRON.finish!(w; throw = true))
            fail!(one, b, a)
            w = fake_run!(add_one, one, c, b)
            @test_throws "as a launch whose result it reads failed" check(w)
            @test IRON.synchronize() === nothing
        end
        # By `synchronize`, once, if nothing else did.
        fail!(one, b, a)
        fill!(b, 0)
        @test_throws failed IRON.synchronize()
        @test IRON.synchronize() === nothing
        @test all(iszero, Array(b))
        # Of several, the first, with how many more there are.
        fail!(one, b, a)
        fail!(two, c, a)
        foreach(x -> fill!(x, 0), (b, c))
        @test_throws "$failed (1 more failed)" IRON.synchronize()
        @test IRON.synchronize() === nothing
        # By the wait for the run itself.
        w = fail!(one, b, a)
        @test_throws failed IRON.finish!(w; throw = true)
        @test IRON.synchronize() === nothing
        # In the task that submitted the run also if another one had it thrown.
        for check in (w -> IRON.finish!(w; throw = true), _ -> IRON.synchronize())
            w = fail!(one, b, a)
            @test fetch(
                Threads.@spawn try
                    Array(b)
                catch err
                    err
                end
            ) isa ErrorException
            @test_throws failed check(w)
        end
        @test IRON.synchronize() === nothing
        # By a run on another design that reads the result, which is not started.
        fail!(one, b, a)
        @test_throws "has no defined contents: the fake run" fake_run!(add_one, two, c, b)
        @test IRON.synchronize() === nothing
        # So also if the failure is found only while the run is being submitted.
        fill!(b, 0)
        w = fail!(one, b, a)
        @test_throws "has no defined contents: the fake run" fake_run!(add_one, one, c, b; prepare = () -> IRON.finish!(w))
    end

    @testset "what stores all of a buffer defines it" begin
        a, b, c = fake_array(x0), fake_array(), fake_array()
        # The run between the one that fails and the last one read what the first
        # left.
        for last_context in (one, two)
            fake_run!(add_one, one, b, a; slow = true, fail = true)
            last_context === one && fake_run!(add_one, one, c, b)
            fake_run!(add_two, last_context, b, a)
            @test Array(b) == x0 .+ 2
            last_context === one && @test_throws "a launch whose result it reads failed" Array(c)
            last_context === two && @test_throws failed IRON.synchronize()
        end
        # A copy of what a failed run stores is not made.
        fake_run!(add_one, one, b, a; slow = true, fail = true)
        called = Ref(false)
        IRON.defer_host!(() -> (called[] = true), b, c; reason = "the copy did not complete")
        @test_throws "the copy did not complete, as a launch" Array(c)
        @test !called[]
        # The next launch of a plan writes its buffers again.
        @test IRON.rotate!(b).shared.undefined === nothing
        # A copy that throws fails like a run.
        IRON.defer_host!(() -> error("no copy"), a, c; reason = "the copy did not complete")
        @test_throws "the copy did not complete: no copy" Array(c)
        @test IRON.synchronize() === nothing
    end

    @testset "a wait that is cut short" begin
        a, b, c = fake_array(x0), fake_array(), fake_array()
        # The run is still under way: it stays registered and is not released, and
        # the next wait takes it up.
        armed = Ref(true)
        w = fake_run!(add_one, one, b, a; slow = true, on_wait = () -> armed[] && (armed[] = false; throw(InterruptException())))
        @test_throws InterruptException fill!(a, 0)
        @test !IRON.isdone(w) && w in IRON.UNFINISHED && !w.job.run.released && b.shared.undefined === nothing
        @test Array(b) == x0 .+ 1
        # So does a copy that is interrupted.
        armed = Ref(true)
        to, from = c.data, b.data
        IRON.defer_host!(b, c; reason = "the copy did not complete") do
            armed[] && (armed[] = false; throw(InterruptException()))
            copyto!(to, from)
        end
        @test_throws InterruptException Array(c)
        @test Array(c) == x0 .+ 1
        # An error of the wait for a run that has ended is the run's.
        w = fake_run!(add_one, one, b, a; on_wait = () -> error("no state"))
        @test_throws "the fake run did not complete: no state" IRON.finish!(w; throw = true)
        @test isempty(IRON.UNFINISHED)
    end

    @testset "a run that cannot be waited for" begin
        a, b, c = fake_array(x0), fake_array(), fake_array()
        context = FakeContext()
        w = fake_run!(add_one, context, b, a; slow = true, on_wait = () -> error("device gone"))
        fake_run!(add_one, context, c, b; slow = true, on_wait = () -> error("device gone"))
        # It fails like any other, and nothing waits for it again.
        @test_throws "cannot be used again, as the NPU may still write its memory: the fake run did not complete: device gone" Array(b)
        @test_throws "Allocate a new array" Array(c)
        @test isempty(IRON.UNFINISHED) && IRON.synchronize() === nothing
        # What it writes is not used again, also through a reshape; what it reads is.
        for write! in (b -> fill!(b, 0), b -> copyto!(b, x0), b -> IRON.on_host(first, reshape(b, 4, 4)))
            @test_throws "Allocate a new array" write!(b)
        end
        @test_throws "Allocate a new array" fake_run!(add_one, one, b, a)
        @test_throws "Allocate a new array" IRON.defer_host!(() -> nothing, a, b; reason = "")
        @test all(iszero, Array(fill!(a, 0)))
        # Its design is not used again, and other designs are.
        d = fake_array()
        @test_throws "Restart Julia" fake_run!(add_one, context, d, a)
        fake_run!(add_one, one, d, a)
        @test all(==(1), Array(d))
        # It is kept with all it uses, and never released.
        @test w in IRON.LOST && w.job.run isa FakeRun && !w.job.run.released && length(w.uses) == 2 && !isempty(w.keep)
        empty!(IRON.LOST)
    end

    @testset "a run that ends without completing" begin
        # The NPU may still use its memory, so its arrays are kept, with that of a
        # wrapped one, but may be stored into again, and its design runs again.
        empty!(IRON.FAILED_RUNS)
        context, y = FakeContext(), fake_array()
        @noinline function launch()
            data = zeros(Int32, 16)
            a = NPUArray{Int32, 1}(IRON.SharedBuffer(FakeBuffer(zeros(Int32, 16), data, 0, 0); wrapped = true), data, data)
            fake_run!(add_one, context, y, a; slow = true, fail = true)
            return WeakRef(data), WeakRef(a.shared)
        end
        kept = launch()
        @test_throws failed IRON.synchronize()
        foreach(_ -> GC.gc(true), 1:2)
        @test length(IRON.FAILED_RUNS) == 1 && all(ref -> ref.value !== nothing, kept)
        fake_run!(add_one, context, fill!(y, 0), fake_array(x0))
        @test Array(y) == x0 .+ 1
        empty!(IRON.FAILED_RUNS)
        foreach(_ -> GC.gc(true), 1:2)
        @test all(ref -> ref.value === nothing, kept)
    end

    @testset "the end of the process" begin
        a = fake_array(x0)
        # It finishes what has ended, in any order, and gives up on what does not end.
        stuck = fake_run!(add_one, two, fake_array(), a; slow = true)
        ended = [fake_run!(add_one, one, fake_array(), a; slow = true) for _ in 1:3]
        end!(last(ended).job.run)
        @test !any(IRON.isdone, ended)
        @test (@elapsed IRON.finish_at_exit(; seconds = 0.05)) < 5
        @test all(IRON.isdone, ended) && !IRON.isdone(stuck)
        # Runs may take longer together than one is waited for: here each ends 0.3 s
        # after the one before it.
        runs = [stuck; [fake_run!(add_one, two, fake_array(), a; slow = true) for _ in 1:3]]
        ender = Threads.@spawn foreach(w -> (sleep(0.3); end!(w.job.run)), runs)
        IRON.finish_at_exit(; seconds = 0.9)
        @test all(IRON.isdone, runs)
        wait(ender)
        # It does not throw.
        broken = fake_run!(add_one, one, fake_array(), a; on_wait = () -> throw(InterruptException()))
        @test !IRON.isdone(broken)
        @test IRON.finish_at_exit() === nothing && !IRON.isdone(broken)
        broken.job.run.on_wait = Returns(nothing)
        IRON.synchronize()
    end

    @testset "tasks that share an array" begin
        # A run that is submitted while the host writes the array is waited for, and
        # what the host wrote is the newer.
        a, b = fake_array(x0), fake_array()
        w = Ref{Any}()
        IRON.on_host(b) do d
            w[] = fake_run!(add_one, one, b, a; slow = true)
            fill!(d, 5)
        end
        @test IRON.isdone(w[]) && b.shared.newer == IRON.HOST_NEWER
        # One that is submitted while the host waits to read is waited for too.
        w[] = fake_run!(add_one, one, b, a; slow = true, on_wait = () -> (w[] = fake_run!(add_two, one, b, a; slow = true)))
        @test Array(b) == x0 .+ 2 && IRON.isdone(w[])
    end

    @testset "unfinished work keeps what it uses alive" begin
        finalized = Ref(0)
        submit_dropped() = (a = fake_array(x0); finalizer(_ -> (finalized[] += 1), a); fake_run!(add_one, one, fake_array(), a; slow = true); nothing)
        foreach(_ -> submit_dropped(), 1:5)
        GC.gc(true)
        @test finalized[] == 0
        IRON.synchronize()
        foreach(_ -> GC.gc(true), 1:2)
        @test finalized[] == 5
    end

    @testset "the unfinished runs of a design" begin
        a = fake_array(x0)
        w1 = fake_run!(add_one, one, fake_array(), a; slow = true)
        w2 = fake_run!(add_one, two, fake_array(), a; slow = true)
        @test IRON.unfinished_runs(one) == [w1] && IRON.unfinished_runs(two) == [w2]
        IRON.finish!(w1)
        @test isempty(IRON.unfinished_runs(one)) && !IRON.isdone(w2)
        IRON.synchronize()
    end

    @testset "other tasks can launch while a closed design is waited for" begin
        # A design that is not open, and a slow run on it that notes whether another
        # task gets the lock that a launch takes while it is waited for.
        design = IRON.CompiledProgram(stream_program(add_one), UInt8[], UInt32[])
        free = Bool[]
        on_wait() = push!(free, fetch(Threads.@spawn trylock(IRON.DEVICE_LOCK) && (unlock(IRON.DEVICE_LOCK); true)))
        a = fake_array(x0)
        start(_, _) = (fake_start(one, Returns(nothing); slow = true, fail = false, on_wait), Any[])
        launch() = IRON.submit_run!(Returns(nothing), start, design, [ArrayUse(a, true, false)]; reason = "it failed")
        w = launch()
        IRON.close_design!(design)
        @test IRON.isdone(w) && free == [true]
        # A launch that closes it to make room.
        saved = copy(IRON.OPEN_DESIGNS)
        try
            w = launch()
            push!(empty!(IRON.OPEN_DESIGNS), WeakRef(design))
            full = ErrorException(IRON.DEVICE_FULL)
            prepare() = IRON.open_evicting(() -> isempty(IRON.OPEN_DESIGNS) ? :opened : throw(full))
            b = fake_array()
            fake_run!(add_two, two, b, a; prepare)
            @test IRON.isdone(w) && free == [true, true]
            @test Array(b) == x0 .+ 2
        finally
            append!(empty!(IRON.OPEN_DESIGNS), saved)
        end
    end

    @testset "rotate! keeps a plan's buffers apart from unfinished runs" begin
        # On the host only, as the spare is a buffer of the same kind.
        a, b = IRON.NPUArray{Int32, 1}(nothing, copy(x0)), fake_array()
        first_data = a.data
        start(effect) = (_, _) -> (fake_start(one, effect; slow = true, fail = false, on_wait = Returns(nothing)), Any[])
        w = IRON.submit_run!(Returns(nothing), start(() -> (b.shared.bo.memory .= first_data .+ 1)), one, [ArrayUse(a, true, false), ArrayUse(b, false, true)]; reason = "it failed")
        IRON.rotate!(a)
        # The host writes the spare while the run reads the first.
        @test a.data !== first_data && a.data == x0
        fill!(a, 0)
        @test !IRON.isdone(w) && Array(b) == x0 .+ 1
        # With nothing unfinished, the buffer stays.
        data = a.data
        @test IRON.rotate!(a).data === data
        # A buffer that a lost run may still write is not used again.
        a.shared.lost = true
        @test IRON.rotate!(a).data !== data && fill!(a, 1) === a
        # A spare of what a run is still to store is not waited for, nor its copy.
        a, x = IRON.NPUArray{Int32, 1}(nothing, zeros(Int32, 16)), fake_array(x0)
        unfinished = a.data
        w = IRON.submit_run!(Returns(nothing), start(Returns(nothing)), one, [ArrayUse(a, false, true), ArrayUse(x, true, false)]; reason = "it failed")
        @test IRON.rotate!(a; keep = false).data !== unfinished && !IRON.isdone(w)
        @test a.shared.newer == IRON.IN_SYNC
        IRON.synchronize()
    end

    @testset "memory in large pages" begin
        for nbytes in (IRON.LARGE_PAGE, IRON.LARGE_PAGE + IRON.PAGE_SIZE, 3 * IRON.LARGE_PAGE - IRON.PAGE_SIZE)
            p = IRON.map_large_pages(nbytes)
            # A system without large pages gives none.
            p === nothing && continue
            @test UInt(p) % IRON.LARGE_PAGE == 0
            @test is_mapped(p) && is_mapped(p + nbytes - 1)
            # Large pages are asked for, and no child process gets the memory.
            @test all(p -> ["hg", "dc"] ⊆ memory_flags(p), (p, p + nbytes - 1))
            bytes = unsafe_wrap(Array, Ptr{UInt8}(p), nbytes)
            @test all(iszero, bytes) && all(==(0x01), fill!(bytes, 0x01))
            IRON.unmap(p, nbytes)
            @test !is_mapped(p) && !is_mapped(p + nbytes - 1)
        end
        # How much of an array is in them: none before it is touched, and none where the
        # system is told to give small ones.
        nbytes = 2 * IRON.LARGE_PAGE
        for map in (IRON.map_large_pages, map_small_pages)
            p = map(nbytes)
            p === nothing && continue
            bytes = NPUArray{UInt8, 1}(nothing, unsafe_wrap(Array, Ptr{UInt8}(p), nbytes))
            @test IRON.part_in_large_pages(bytes) == 0
            fill!(bytes.data, 0x01)
            # The system may have had none, one or two large pages free.
            @test IRON.part_in_large_pages(bytes) in (map === map_small_pages ? (0,) : (0, 0.5, 1))
            # The first array in small pages is warned of, if the system gives large ones at all.
            if map === map_small_pages && IRON.large_pages_given()
                IRON.SMALL_PAGES_TOLD[] = false
                # Memory that the system cannot tell of, as it does not start at a page, is passed over.
                @test_throws SystemError IRON.large_page_bytes(p + 1, nbytes)
                @test_logs IRON.warn_small_pages(p + 1, nbytes)
                @test_logs (:warn, r"only 0 % of an array of 4.000 MiB") IRON.warn_small_pages(p, nbytes)
                @test_logs IRON.warn_small_pages(p, nbytes)
                IRON.SMALL_PAGES_TOLD[] = false
            end
            IRON.unmap(p, nbytes)
        end
        @test IRON.part_in_large_pages(NPUArray{UInt8, 1}(nothing, UInt8[])) == 0
        # More than there are addresses for.
        @test IRON.map_large_pages(2^50) === nothing
    end

    @testset "a buffer in large pages that the GC ends" begin
        ended = Tuple{UInt, Bool}[]
        function dropped()
            p = IRON.map_large_pages(IRON.LARGE_PAGE)
            p === nothing && return nothing
            bo = EndedBuffer(ended, UInt(p), false)
            # As the wrapper of XRT's buffer object has a finalizer.
            finalizer(IRON._bo_destroy!, bo)
            IRON.SharedBuffer(bo; mapping = p => IRON.LARGE_PAGE)
            return UInt(p)
        end
        addresses = filter(!isnothing, [dropped() for _ in 1:3])
        foreach(_ -> GC.gc(true), 1:3)
        # Each buffer object is destroyed once, while its memory is mapped.
        @test sort(ended) == [(p, true) for p in sort(addresses)]
        @test !any(is_mapped, addresses)
    end

    @testset "a launch with two arrays of one buffer" begin
        a, b, seen = fake_array(x0), fake_array(x0), Ref{Any}()
        # Without an array for the second buffer of the design.
        uses = Union{Nothing, IRON.ArrayUse}[
            IRON.ArrayUse(a, true, false), nothing, IRON.ArrayUse(reshape(a, length(x0), 1), false, true), IRON.ArrayUse(b, true, false),
        ]
        start(_, bos) = (seen[] = bos; (fake_start(FakeContext(), () -> nothing; slow = false, fail = false, on_wait = Returns(nothing)), Any[]))
        work = IRON.submit_run!(Returns(nothing), start, FakeContext(), uses; reason = "failed")
        @test [(use.buffer === a.shared, use.reads, use.writes) for use in work.uses] == [(true, true, true), (false, true, false)]
        @test seen[][1] === seen[][3] === a.shared.bo && seen[][2] === nothing && seen[][4] === b.shared.bo
        @test a.shared.writer === work && b.shared.readers == [work]
        IRON.synchronize()
        @test isempty(IRON.UNFINISHED)
    end

    @testset "run counts" begin
        a, first_design, second_design = fake_array(x0), FakeContext(), FakeContext()
        local value, elapsed
        # The first round compiles what the second one times.
        for _ in 1:2
            IRON.reset_run_counts!()
            elapsed = @elapsed value = IRON.@sync begin
                foreach(_ -> fake_run!(add_one, first_design, fake_array(), a; slow = true, on_wait = () -> sleep(0.1)), 1:2)
                fake_run!(add_one, second_design, fake_array(), a)
                7
            end
        end
        @test value == 7 && isempty(IRON.UNFINISHED)
        @test IRON.run_counts().runs == 3 && IRON.run_counts().switches == 2
        # The time in which several runs are under way counts once.
        @test 0.2 <= IRON.run_counts().seconds <= elapsed
    end
end

# Launches in a row of one kind: `launch!(y, x)` stores `right(h)` for the numbers `h`
# of `x`, one of `inputs`, which are exact.
function launches_in_a_row(launch!, right, inputs, ::Type{T}) where {T}
    x, ys = NPUArray(first(inputs)), [NPUArray{T}(undef, size(right(first(inputs)))) for _ in inputs]
    launch!(ys[1], x)
    # Every launch has the numbers that `x` held at its time.
    for (y, h) in zip(ys, inputs)
        copyto!(x, h)
        launch!(y, x)
    end
    @test all(Array(y) == right(h) for (y, h) in zip(ys, inputs))
    # Launches that nothing waits for, whose plans and designs are then dropped.
    xs = map(NPUArray, inputs)
    IRON.synchronize()
    foreach(launch!, ys, xs)
    @test !isempty(IRON.stream().pending)
    foreach(empty!, (IRON.MATMUL_PLANS, IRON.CONV_PLANS))
    GC.gc()
    @test all(Array(ys[i]) == right(inputs[i]) for i in reverse(eachindex(inputs)))
    # The last of several into one array is what it holds.
    foreach(x -> launch!(ys[1], x), xs)
    @test Array(ys[1]) == right(last(inputs))
    return nothing
end

if npu_present()
    @testset "asynchronous launches on the NPU" begin
        designs = map(stream_design, STREAM_FUNCTIONS)
        (; one, two, long) = designs
        x0 = rand(Xoshiro(1), Int32(-1000):Int32(1000), 1024)
        a, b, c = NPUArray(x0), NPUArray(zero(x0)), NPUArray(zero(x0))
        # All designs are open before anything counts on when their runs start.
        foreach(design -> IRON.run!(design, a, b), designs)

        @testset "$name on $(second === :long ? "one design" : "two designs")" for second in (:long, :one), (name, launches) in hazards(second)
            launch!(design, from, to) = IRON.launch_instructions!(designs[design], [ArrayUse(from, true, false), ArrayUse(to, false, true)])
            # Other numbers every time: what a launch before left is not right. Without
            # the wait across designs, the NPU gets 17 to 29 of 100 seeds wrong, so 50
            # all but surely have one.
            @test all(seed -> in_order(launch!, NPUArray, 1024, launches, seed), 1:50)
        end

        @testset "chains of runs" begin
            for (other, sum) in ((one, 100), (two, 150))
                copyto!(a, x0)
                for _ in 1:50
                    IRON.run!(one, a, b; sync = false, async = true)
                    IRON.run!(other, b, a; sync = false, async = true)
                end
                @test Array(a) == x0 .+ sum
            end
        end

        @testset "a host write while a run reads" begin
            for write! in (a -> fill!(a, 7), a -> IRON.on_host(d -> fill!(d, 7), reshape(a, 32, 32)))
                copyto!(a, x0)
                IRON.run!(long, a, b; async = true)
                write!(a)
                @test Array(b) == steps.(x0) && all(==(7), Array(a))
            end
        end

        @testset "several tasks" begin
            tasks = map(1:4) do t
                Threads.@spawn begin
                    local x, y = NPUArray(x0 .* Int32(t)), NPUArray(zero(x0))
                    for _ in 1:10
                        IRON.run!(isodd(t) ? one : two, x, y; async = true)
                        IRON.run!(one, y, x; async = true)
                    end
                    Array(x)
                end
            end
            @test all(fetch(task) == x0 .* Int32(t) .+ Int32(isodd(t) ? 20 : 30) for (t, task) in enumerate(tasks))
        end

        @testset "arrays dropped while runs use them" begin
            kept = NPUArray(zero(x0))
            for i in 1:20
                x, y = NPUArray(x0), NPUArray(zero(x0))
                IRON.run!(long, x, y; async = true)
                IRON.run!(one, y, i == 20 ? kept : NPUArray(zero(x0)); async = true)
                GC.gc(false)
            end
            GC.gc(true)
            @test Array(kept) == steps.(x0) .+ 1
            IRON.synchronize()
            @test isempty(IRON.UNFINISHED)
        end

        @testset "arrays in large pages" begin
            rows = IRON.LARGE_PAGE ÷ sizeof(Int32)
            # The first elements of `a`, on its buffer, for a design of that many.
            part(a) = NPUArray{Int32, 1}(a.shared, unsafe_wrap(Array, pointer(a.data), length(x0)))
            in_large_pages(a) = UInt(pointer(a.data)) % IRON.LARGE_PAGE == 0 && IRON.buffer(a) isa IRON.Bo && is_mapped(pointer(a.data))
            values = rand(Xoshiro(2), Int32, rows, 3)
            IRON.SMALL_PAGES_TOLD[] = false
            x = NPUArray(values)
            @test Array(x) == values
            # The system gives large pages only where it can, so this is of the memory
            # it was asked for.
            @test in_large_pages(x) skip = !IRON.large_pages_given()
            # It is warned of an array exactly if it is mostly in small pages, whatever the system had free.
            @test IRON.SMALL_PAGES_TOLD[] == (IRON.part_in_large_pages(x) < 0.5) skip = !IRON.large_pages_given()
            # The pages are in place once there is a buffer, before anything is written.
            fresh = NPUArray{Int32}(undef, rows, 3)
            part_then = IRON.part_in_large_pages(fresh)
            fill!(fresh.data, 1)
            @test IRON.part_in_large_pages(fresh) == part_then
            # A buffer in small pages gives the warning.
            if IRON.large_pages_given()
                IRON.SMALL_PAGES_TOLD[] = false
                small = @test_logs (:warn, r"only 0 % of an array of 4.000 MiB") IRON.large_buffer(
                    IRON._device!(), 2 * IRON.LARGE_PAGE; map = map_small_pages
                )
                @test small isa IRON.SharedBuffer
                finalize(small)
            end
            IRON.SMALL_PAGES_TOLD[] = false
            copyto!(x, repeat(x0, rows ÷ length(x0), 3))
            y = NPUArray(zeros(Int32, rows))
            IRON.run!(one, part(x), part(y); async = true)
            @test Array(y)[1:length(x0)] == x0 .+ 1 && all(iszero, Array(y)[(length(x0) + 1):end])

            # Dropped with runs under way: its buffer is there until they have ended.
            # Something else may be at its address after that, so `ended` tells.
            function drop!()
                local big, ended = NPUArray(repeat(x0, rows ÷ length(x0))), Ref(false)
                finalizer(_ -> (ended[] = true), big.shared.bo)
                foreach(_ -> IRON.run!(long, a, b; async = true), 1:8)
                IRON.run!(long, part(big), c; async = true)
                return ended, last(IRON.stream().pending)
            end
            copyto!(a, x0)
            ended, run = drop!()
            GC.gc(true)
            @test !ended[]
            @test Array(c) == steps.(x0)
            @test IRON.isdone(run)
            foreach(_ -> GC.gc(true), 1:2)
            @test ended[]
            # What a lost run may still use stays.
            ended, run = drop!()
            uses = copy(run.uses)
            IRON.synchronize()
            append!(run.uses, uses)
            empty!(uses)
            push!(IRON.LOST, run)
            foreach(_ -> GC.gc(true), 1:2)
            @test !ended[]
            empty!(IRON.LOST)
            # The memory goes with the buffer.
            big = NPUArray(zeros(Int32, rows))
            p = UInt(pointer(big.data))
            finalize(big.shared)
            @test !is_mapped(p) skip = !IRON.large_pages_given()
            # The GC ends many buffers while runs use others.
            for k in 1:20
                foreach(_ -> NPUArray(fill(Int32(k), rows)), 1:4)
                used = NPUArray(repeat(x0 .+ Int32(k), rows ÷ length(x0)))
                IRON.run!(one, part(used), c; async = true)
                GC.gc(true)
                @test Array(c) == x0 .+ k .+ 1
            end
        end

        @testset "designs closed with runs under way" begin
            copyto!(a, x0)
            foreach(_ -> IRON.run!(long, a, b; async = true), 1:5)
            IRON.close_design!(long)
            @test all(w -> !IRON.runs_on(w, long), IRON.UNFINISHED)
            @test Array(b) == steps.(x0)
            # It opens again, and `run!` waits by default.
            IRON.run!(long, b, c)
            @test isempty(IRON.stream().pending)
            @test Array(c) == steps.(steps.(x0))
            # More designs than stay open, twice, with the runs of all under way.
            many = [stream_design(steps) for _ in 1:(IRON.MAX_OPEN_DESIGNS + 2)]
            xs = [NPUArray(x0 .+ Int32(i)) for i in eachindex(many)]
            ys = [NPUArray(zero(x0)) for _ in many]
            for _ in 1:2
                foreach((d, x, y) -> IRON.run!(d, x, y; async = true), many, xs, ys)
            end
            @test IRON.run_counts().designs <= IRON.MAX_OPEN_DESIGNS
            @test all(Array(y) == steps.(x0 .+ Int32(i)) for (i, y) in enumerate(ys))
            foreach(IRON.close_design!, (many..., designs...))
            # One with a run that was given up on is not freed, and does not run again.
            design = first(many)
            IRON.run!(design, a, b; async = true)
            w = last(IRON.stream().pending)
            IRON.synchronize()
            w.cause = "it was given up on"
            push!(IRON.LOST, w)
            IRON.close_design!(design)
            @test design.open !== nothing
            @test_throws "Restart Julia" IRON.run!(design, a, b)
            empty!(IRON.LOST)
            IRON.close_design!(design)
            @test design.open === nothing
        end

        @testset "a process ends with runs under way" begin
            script = """
            include($(repr(joinpath(@__DIR__, "stream_designs.jl"))))
            long, x = stream_design(steps), NPUArray(zeros(Int32, 1024))
            foreach(_ -> IRON.run!(long, x, NPUArray{Int32}(undef, 1024); async = true), 1:20)
            print(length(IRON.UNFINISHED) > 0)
            """
            process = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $script`
            out = IOBuffer()
            @test success(pipeline(process; stdout = out)) && String(take!(out)) == "true"
        end

        @testset "launches of every kind in a row" begin
            rng = Xoshiro(2)
            ints(dims...) = BFloat16.(rand(rng, -2:2, dims...))
            # Sizes that are taken as they are, and sizes whose arrays have padded
            # stand-ins, which launches in a row use in turn.
            for (M, K, N) in ((64, 64, 16), (13, 27, 7))
                W, B = ints(M, K), ints(M)
                w, b = NPUArray(W), NPUArray(B)
                right(h) = Float32.(W) * Float32.(h) .+ Float32.(B)
                product!(y, x) = quietly(() -> (@fuse y .= w * x .+ b; nothing))
                launches_in_a_row(product!, right, [ints(K, N) for _ in 1:6], Float32)
            end
            # A convolution.
            V = ints(5, 5, 1, 6)
            v = NPUArray(V)
            convolve!(y, x) = quietly(() -> (@fuse y .= conv(x, v); nothing))
            launches_in_a_row(convolve!, h -> NNlib.conv(Float32.(h), Float32.(V)), [ints(28, 28, 1, 4) for _ in 1:4], Float32)
            # One that takes the result of the last of several into one array.
            W, inputs = ints(64, 64), [ints(64, 16) for _ in 1:4]
            w, hidden, z = NPUArray(W), NPUArray{BFloat16}(undef, 64, 16), NPUArray{Float32}(undef, 64, 16)
            xs = map(NPUArray, inputs)
            quietly(() -> (foreach(x -> (@fuse hidden .= BFloat16.(w * x)), xs); @fuse z .= w * hidden))
            @test Array(z) == Float32.(W) * (Float32.(W) * Float32.(last(inputs)))
        end
    end
end
