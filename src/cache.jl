# The tables that a session fills with what it works out once, such as plans.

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
    # For each key that `once!` was asked for, the lock that the task making its entry holds.
    const making::Dict{K, ReentrantLock}
end
SessionCache{K, V}(; by_world::Bool = false) where {K, V} =
    SessionCache{K, V}(Dict{K, V}(), ReentrantLock(), by_world, UInt(0), Dict{K, ReentrantLock}())

# The entries that hold now. Called with the lock held.
function current_entries(c::SessionCache)
    c.by_world || return c.entries
    world = Base.get_world_counter()
    c.world == world && return c.entries
    # Nor does a task wait for what is made of the methods before.
    empty!(c.making)
    c.world = world
    return empty!(c.entries)
end

# The entry for `key`, or `missing`, and the world age for which that is said.
look_up(c::SessionCache, key) = @lock c (get(current_entries(c), key, missing), c.world)

# Store what was made after `look_up` said `world`, unless a method was defined since: what is
# made of the methods before is not kept.
function store!(c::SessionCache, key, value, world::UInt)
    @lock c begin
        entries = current_entries(c)
        c.world == world && (entries[key] = value)
    end
    return value
end

Base.lock(c::SessionCache) = lock(c.lock)
Base.unlock(c::SessionCache) = unlock(c.lock)
Base.get(c::SessionCache, key, default) = @lock c get(current_entries(c), key, default)
function Base.get!(make::Base.Callable, c::SessionCache, key)
    return @lock c begin
        found, world = look_up(c, key)
        found === missing ? store!(c, key, make(), world) : found
    end
end
Base.isempty(c::SessionCache) = @lock c isempty(current_entries(c))
Base.values(c::SessionCache) = @lock c collect(values(current_entries(c)))
Base.empty!(c::SessionCache) = (@lock c empty!(c.entries); c)

"""
    once!(make, cache, key; keep = Returns(true))

The entry of `cache` for `key`, which `make()` makes if there is none and which
is then stored if `keep` says so of it.

Making a plan or a design can take `aiecc` a whole build, so the lock of the
cache is held only to look at it and to store into it. Tasks that ask for the
same key while it is made wait for the one making it and get its entry, so a
design is built once; tasks that ask for anything else, or run launches that
have their plans, do not wait. If `make` throws, or what it makes is not kept,
the tasks that wait try one after another: no two tasks make the entry of a key
at the same time.
"""
function once!(make, cache::SessionCache, key; keep = Returns(true))
    found, _ = look_up(cache, key)
    found === missing || return found
    making = @lock cache get!(ReentrantLock, cache.making, key)
    return @lock making begin
        found, world = look_up(cache, key)
        found === missing || return found
        value = make()
        keep(value) ? store!(cache, key, value, world) : value
    end
end
