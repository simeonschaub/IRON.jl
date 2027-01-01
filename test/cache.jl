# Tests of the tables of a session (`src/cache.jl`), without the toolchain or an NPU.

@testset "tables of a session" begin
    # The entries of a table that is of a world age are gone once a method is defined, and what is
    # made meanwhile is not kept.
    table = IRON.SessionCache{Symbol, Int}(; by_world = true)
    @test get!(() -> 1, table, :a) == 1 == get!(() -> 2, table, :a)
    @eval a_new_method() = 1
    @test get!(() -> 2, table, :a) == 2
    @test IRON.once!(() -> (@eval a_new_method() = 2; 1), table, :b) == 1
    @test IRON.once!(() -> 2, table, :b) == 2
end

@testset "entries made by several tasks" begin
    table, made = IRON.SessionCache{Any, Any}(), Threads.Atomic{Int}(0)
    started, release = Channel{Nothing}(1), Channel{Nothing}(1)
    function slow()
        Threads.atomic_add!(made, 1)
        put!(started, nothing)
        take!(release)
        return :slow
    end
    # A task that waits for what the test holds back fails its test and does not hang the tests.
    finishes(task) = timedwait(() -> istaskdone(task), 60) === :ok
    builders = [Threads.@spawn IRON.once!(slow, table, :design) for _ in 1:4]
    take!(started)
    # A task that asks for another entry does not wait for this one.
    another = Threads.@spawn IRON.once!(() -> :other, table, :another)
    @test finishes(another) && fetch(another) === :other && !any(istaskdone, builders)
    put!(release, nothing)
    @test all(finishes, builders) && all(t -> fetch(t) === :slow, builders) && made[] == 1
    # An error leaves nothing behind.
    @test_throws "no design" IRON.once!(() -> error("no design"), table, :failed)
    @test IRON.once!(() -> :now, table, :failed) === :now
    # Nor does it hold up a task that waited for the entry, which makes it then.
    failing, fail = Channel{Nothing}(1), Channel{Nothing}(1)
    failed = Threads.@spawn IRON.once!(() -> (put!(failing, nothing); take!(fail); error("no design")), table, :again)
    take!(failing)
    waiting = Threads.@spawn IRON.once!(() -> :second, table, :again)
    @test timedwait(() -> !isempty(table.making[:again].cond_wait.waitq), 60) === :ok
    put!(fail, nothing)
    @test finishes(failed) && failed.result isa ErrorException
    @test finishes(waiting) && fetch(waiting) === :second
end
