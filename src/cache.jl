# The tables that a session fills with what it works out once, such as plans.

# The lock that the task making an entry holds, and how many tasks make or
# wait for it (see `once!`).
mutable struct Making
    const lock::ReentrantLock
    tasks::Int
end

"""
    SessionCache{K, V}(; by_world = false)

A table of what a session has worked out, by key. It is used as a `Dict` is,
from any task: every use of it takes its lock. `get!` makes an entry with the
lock held, and [`once!`](@ref) one that takes long without it.

With `by_world` the entries hold for one world age: a new method anywhere may
change what they say, so the table is empty once one is defined.
"""
mutable struct SessionCache{K, V}
    const entries::Dict{K, V}
    const lock::ReentrantLock
    const by_world::Bool
    # The world age of the entries, for `by_world`.
    world::UInt
    # What `once!` is making. An entry is there for as long as a task makes or waits for it.
    const making::Dict{K, Making}
end
SessionCache{K, V}(; by_world::Bool = false) where {K, V} =
    SessionCache{K, V}(Dict{K, V}(), ReentrantLock(), by_world, UInt(0), Dict{K, Making}())

# The entries that hold now. Called with the lock held.
function current(c::SessionCache)
    c.by_world || return c.entries
    world = Base.get_world_counter()
    c.world == world || (empty!(c.entries); c.world = world)
    return c.entries
end

Base.lock(c::SessionCache) = lock(c.lock)
Base.unlock(c::SessionCache) = unlock(c.lock)
Base.get(c::SessionCache, key, default) = @lock c get(current(c), key, default)
Base.getindex(c::SessionCache, key) = @lock c current(c)[key]
Base.setindex!(c::SessionCache, value, key) = (@lock c current(c)[key] = value; c)
# What is made while a method is defined is of the world age before, and is not kept.
function Base.get!(make::Base.Callable, c::SessionCache, key)
    return @lock c begin
        found = get(current(c), key, missing)
        found === missing || return found
        world = c.world
        value = make()
        c.world == world && (c.entries[key] = value)
        value
    end
end
Base.haskey(c::SessionCache, key) = @lock c haskey(current(c), key)
Base.delete!(c::SessionCache, key) = (@lock c delete!(c.entries, key); c)
Base.length(c::SessionCache) = @lock c length(current(c))
Base.isempty(c::SessionCache) = length(c) == 0
Base.keys(c::SessionCache) = @lock c collect(keys(current(c)))
Base.values(c::SessionCache) = @lock c collect(values(current(c)))
Base.empty!(c::SessionCache) = (@lock c (empty!(c.entries); c.world = 0); c)
Base.show(io::IO, c::SessionCache{K, V}) where {K, V} = print(io, "SessionCache{", K, ", ", V, "} with ", length(c), " entries")

"""
    once!(make, cache, key; keep = Returns(true))

The entry of `cache` for `key`, which `make()` makes if there is none and which
is then stored if `keep` says so of it.

Making a plan or a design can take `aiecc` a whole build, so the lock of the
cache is held only to look at it and to store into it. Tasks that ask for the
same key while it is made wait for the one making it and get its entry, so a
design is built once; tasks that ask for anything else, or run launches that
have their plans, do not wait. If `make` throws, or what it makes is not kept,
the tasks that wait, and those that ask before the last of them is done, try one
after another: no two tasks make the entry of a key at the same time.
"""
function once!(make, cache::SessionCache, key; keep = Returns(true))
    making = @lock cache begin
        found = get(cache, key, missing)
        found === missing || return found
        making = get!(() -> Making(ReentrantLock(), 0), cache.making, key)
        making.tasks += 1
        making
    end
    try
        return @lock making.lock begin
            found = get(cache, key, missing)
            found === missing || return found
            value = make()
            keep(value) && (cache[key] = value)
            value
        end
    finally
        @lock cache ((making.tasks -= 1) == 0 && delete!(cache.making, key))
    end
end
