# The tables that a session fills with what it works out once: the code of
# expressions, analyzed tile kernels, designs and launches.

"""
    SessionCache{K, V}(; lock = ReentrantLock(), by_world = false, identities = false)

A table of what a session has worked out, by key. It is used as a `Dict` is,
from any task: every use of it takes its `lock`, which several tables may
share. `get!` makes an entry with the lock held, and [`once!`](@ref) one that
takes long without it.

With `by_world` the entries hold for one world age: a new method anywhere may
change what they say, so the table is empty once one is defined.

[`empty_session!`](@ref) forgets the entries of the tables made with
`session_cache`. With `identities` they are what others are told apart by, or
found again with, while the session goes on, and only the end of a session
forgets them.
"""
mutable struct SessionCache{K, V}
    const entries::Dict{K, V}
    const lock::ReentrantLock
    const by_world::Bool
    const identities::Bool
    # The world age of the entries, for `by_world`.
    world::UInt
    # For each key that `once!` was asked for, the lock that the task making its entry holds.
    const making::Dict{K, ReentrantLock}
end
SessionCache{K, V}(; lock::ReentrantLock = ReentrantLock(), by_world::Bool = false, identities::Bool = false) where {K, V} =
    SessionCache{K, V}(Dict{K, V}(), lock, by_world, identities, UInt(0), Dict{K, ReentrantLock}())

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
Base.getindex(c::SessionCache, key) = @lock c current_entries(c)[key]
Base.setindex!(c::SessionCache, value, key) = (@lock c current_entries(c)[key] = value; c)
function Base.get!(make::Base.Callable, c::SessionCache, key)
    return @lock c begin
        found, world = look_up(c, key)
        found === missing ? store!(c, key, make(), world) : found
    end
end
Base.haskey(c::SessionCache, key) = @lock c haskey(current_entries(c), key)
Base.delete!(c::SessionCache, key) = (@lock c delete!(c.entries, key); c)
Base.length(c::SessionCache) = @lock c length(current_entries(c))
Base.isempty(c::SessionCache) = length(c) == 0
Base.keys(c::SessionCache) = @lock c collect(keys(current_entries(c)))
Base.values(c::SessionCache) = @lock c collect(values(current_entries(c)))
Base.empty!(c::SessionCache) = (@lock c empty!(c.entries); c)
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

# The tables of the package, which `session_cache` makes.
const SESSION_CACHES = SessionCache[]
function session_cache(::Type{K}, ::Type{V}; options...) where {K, V}
    cache = SessionCache{K, V}(; options...)
    push!(SESSION_CACHES, cache)
    return cache
end

"""
    empty_session!(; identities = false)

Forget the entries of every table of the session, with `identities` also of
those that others are told apart by (see [`SessionCache`](@ref)). That is for a
session that ends, as the one that precompiles the package does: a design that
is open, a `SharedDesign` or a `TileProgram` of the user names its kernels by
their `id`, and a kernel that is analyzed again gets another.
"""
function empty_session!(; identities::Bool = false)
    foreach(cache -> (identities || !cache.identities) && empty!(cache), SESSION_CACHES)
    return nothing
end
