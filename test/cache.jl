# Tests of the tables of a session (`src/cache.jl`), without the toolchain or an NPU.

@testset "tables of a session" begin
    # The entries of a table that is of a world age are gone once a method is defined.
    table = IRON.SessionCache{Symbol, Int}()
    @test isempty(table) && get(table, :a, 0) == 0 && get!(() -> 1, table, :a) == 1
    @test get!(() -> 2, table, :a) == 1 && get(table, :a, 0) == 1 && values(table) == [1] && !isempty(table)
    @test isempty(empty!(table))
    of_world = IRON.SessionCache{Symbol, Int}(; by_world = true)
    @test get!(() -> 1, of_world, :a) == 1 && get(of_world, :a, 0) == 1
    @eval a_new_method() = 1
    @test isempty(of_world) && get!(() -> 2, of_world, :a) == 2
    # What is made while a method is defined is returned and not kept: it may be of the one before.
    for entry! in (get!, IRON.once!)
        empty!(of_world)
        made = entry!(of_world, :b) do
            before = Base.invokelatest(a_new_method)
            @eval a_new_method() = $before + 1
            before
        end
        @test made == Base.invokelatest(a_new_method) - 1 && get(of_world, :b, 0) == 0
        @test entry!(() -> Base.invokelatest(a_new_method), of_world, :b) == made + 1 == get(of_world, :b, 0)
    end
    # The locks of a world age go with its entries.
    @eval a_new_method() = 0
    @test isempty(of_world) && isempty(of_world.making)
end

@testset "entries made by several tasks" begin
    # Tasks that ask for the same entry while it is made get the one that is
    # made, once; a task that asks for another does not wait for it; and what
    # is found there takes no making.
    table, made = IRON.SessionCache{Any, Any}(), Threads.Atomic{Int}(0)
    started, release = Channel{Nothing}(1), Channel{Nothing}(1)
    function slow()
        Threads.atomic_add!(made, 1)
        put!(started, nothing)
        take!(release)
        return :slow
    end
    # Whether a task waits for `lock`, which another has.
    waits_for(lock) = !isempty(lock.cond_wait.waitq)
    # A task that is to finish without waiting for what the test holds back:
    # one that waits anyway fails its test here and does not hang the tests.
    finishes(task) = timedwait(() -> istaskdone(task), 60) === :ok
    builders = [Threads.@spawn IRON.once!(slow, table, :design) for _ in 1:4]
    take!(started)
    @test !any(istaskdone, builders)
    # The lock of the table is free while the design is built.
    another = Threads.@spawn IRON.once!(() -> :other, table, :another)
    @test finishes(another) && fetch(another) === :other
    @test trylock(table.lock)
    unlock(table.lock)
    put!(release, nothing)
    @test all(finishes, builders) && all(t -> fetch(t) === :slow, builders)
    @test made[] == 1
    @test table.entries == Dict(:design => :slow, :another => :other)
    @test IRON.once!(() -> error("made again"), table, :design) === :slow
    # What is not kept is made again, and an error leaves nothing behind.
    @test IRON.once!(() -> nothing, table, :none; keep = !isnothing) === nothing
    @test get(table, :none, missing) === missing
    @test_throws "no design" IRON.once!(() -> error("no design"), table, :failed)
    @test IRON.once!(() -> :now, table, :failed) === :now
    # After a build that fails, the task that waited for it and one that asks
    # only then make the entry one after the other, and the second finds it.
    building, most, builds = Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)
    failing, fail, retrying, retry = (Channel{Nothing}(1) for _ in 1:4)
    function build(start, go, result)
        Threads.atomic_add!(builds, 1)
        Threads.atomic_max!(most, Threads.atomic_add!(building, 1) + 1)
        put!(start, nothing)
        take!(go)
        Threads.atomic_sub!(building, 1)
        result === nothing && error("the build failed")
        return result
    end
    failed = Threads.@spawn IRON.once!(() -> build(failing, fail, nothing), table, :again)
    take!(failing)
    waiting = Threads.@spawn IRON.once!(() -> build(retrying, retry, :second), table, :again)
    @test timedwait(() -> waits_for(table.making[:again]), 60) === :ok
    put!(fail, nothing)
    @test finishes(failed) && failed.result isa ErrorException
    # The waiting task builds now, while a third asks.
    @test timedwait(() -> isready(retrying), 60) === :ok
    take!(retrying)
    late = Threads.@spawn IRON.once!(() -> build(retrying, retry, :third), table, :again)
    @test timedwait(() -> waits_for(table.making[:again]), 60) === :ok
    @test !istaskdone(late) && builds[] == 2
    put!(retry, nothing)
    @test finishes(waiting) && fetch(waiting) === :second
    @test finishes(late) && fetch(late) === :second
    @test builds[] == 2 && most[] == 1 && get(table, :again, nothing) === :second
end
