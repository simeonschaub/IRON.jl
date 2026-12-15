# Object FIFO ends as seen from inside a core, for workers that acquire and release
# their own objects (see `Worker` with `manual = true`).

"""
    FifoHandle{Name,Port,T}

One end of an object FIFO as a core program sees it: the FIFO named `Name`, accessed
through `Port` (`Produce` or `Consume`), carrying [`Tile`](@ref)s of type `T`.

A handle is a singleton whose whole content is its type. `aie.objectfifo.acquire`
names its FIFO with a symbol attribute rather than an operand, so the name has to
be known when the core is compiled, and a type parameter is what inference can see.
A [`Worker`](@ref) builds the handle types from its endpoints; a core program only
receives handles and passes them to [`acquire!`](@ref) and [`release!`](@ref).
"""
struct FifoHandle{Name, Port, T <: Tile} end

# What a handle type says, read from its parameters: not compiled again for
# every FIFO of a design, each of which has a handle type of its own.
fifo_name(@nospecialize(H::Type{<:FifoHandle})) = String(H.parameters[1]::Symbol)
fifo_port(@nospecialize(H::Type{<:FifoHandle})) = H.parameters[2]
tiletype(@nospecialize(H::Type{<:FifoHandle})) = H.parameters[3]::Type

"""
    acquire!(fifo) -> Tile

Take the next object of `fifo`, blocking until one is available: a free buffer to
fill on a producing end, a filled buffer to read on a consuming end. Lowers to
`aie.objectfifo.acquire`, which yields the buffer.

The object stays held until the matching [`release!`](@ref). Where the pair sits
in the loop nest sets the object's lifetime: an output acquired outside a loop
that acquires and releases inputs accumulates over all of them.
"""
@intrinsic acquire!(fifo::FifoHandle{Name, Port, T})::T where {Name, Port, T}

"""
    release!(fifo)

Hand the object held from `fifo` back: a filled buffer becomes visible to the
consumer, a read buffer becomes free for the producer. Lowers to
`aie.objectfifo.release`.
"""
@intrinsic release!(fifo::FifoHandle)::Nothing
