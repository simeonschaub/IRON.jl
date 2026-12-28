# The runtime sequence of a launch as it is put together: which transfers hold
# the buffer descriptors of the shim tiles, and when it waits for them.

# A transfer whose buffer descriptors are taken: `count` of them on shim tile
# `tile`. It is `ready` once the sequence may wait for it, which is when
# everything it needs to complete has been started, and `early` if it is then
# known to complete well before the transfers started with it.
mutable struct HeldTransfer
    const transfer::Transfer
    const tile::Int
    const count::Int
    const early::Bool
    ready::Bool
end

"""
    Descriptors(shims)

The buffer descriptors that the transfers of a runtime sequence hold while it is
put together, by shim tile: `shims` gives the column of the shim tile of every
FIFO of the host's, by name, or is `nothing` if that is not known. A transfer
takes one descriptor per part from when it is started ([`issue!`](@ref)) until the
sequence awaits or frees it ([`retire!`](@ref)), and a shim tile has
$SHIM_DESCRIPTORS for all its channels.

A sequence awaits its transfers as late as it can, so that the host has the next
ones queued before the cores are done with these. Where a transfer would take
more descriptors than its tile has left, the oldest transfers on the tile that
the sequence may wait for (see [`ready!`](@ref)) are awaited first, those that
complete early before the others. With `shims` unknown nothing is counted, and
`aiecc` rejects a sequence that takes too many.
"""
struct Descriptors
    shims::Union{Nothing, Dict{String, Int}}
    used::Dict{Int, Int}
    held::Vector{HeldTransfer}
end
Descriptors(shims) = Descriptors(shims, Dict{Int, Int}(), HeldTransfer[])

# Await or free `held`, which gives its descriptors back.
function release!(d::Descriptors, rt::Runtime, index::Integer)
    held = d.held[index]
    held.transfer.wait ? await!(rt, held.transfer) : free!(rt, held.transfer)
    d.used[held.tile] -= held.count
    deleteat!(d.held, index)
    return nothing
end

"""
    issue!(descriptors, rt, endpoint, parts; repeat=1, wait=true, early=false, steps=[0, ...]) -> transfer

Start the transfer of `parts` on `endpoint` in the sequence of `rt`, as
[`fill!`](@ref) or [`drain!`](@ref) does, once its shim tile has a buffer
descriptor for every part: transfers on the tile that are ready are awaited
first if need be (see [`Descriptors`](@ref)). It is an error if those do not
free enough.
"""
function issue!(
        d::Descriptors, rt::Runtime, ep::Endpoint, parts::AbstractVector{<:Pair};
        repeat::Integer = 1, wait::Bool = true, early::Bool = false, steps = zeros(Int, length(parts)),
    )
    name = ep.fifo.name
    tile = 0
    if d.shims !== nothing
        tile = get(d.shims, name) do
            error("IRON: the placed design has no shim tile for FIFO \"$name\"")
        end
        while get(d.used, tile, 0) + length(parts) > SHIM_DESCRIPTORS
            on_tile(h) = h.tile == tile && h.ready
            index = findfirst(h -> on_tile(h) && h.early, d.held)
            index === nothing && (index = findfirst(on_tile, d.held))
            index === nothing && error(
                "IRON: the transfer on \"$name\" needs $(length(parts)) of the \
                $SHIM_DESCRIPTORS buffer descriptors of shim tile $tile, of which \
                $(d.used[tile]) are held by transfers that the sequence cannot wait for yet"
            )
            release!(d, rt, index)
        end
    end
    t = ep.port === Produce ? fill!(rt, ep, parts; repeat, wait, steps) : drain!(rt, ep, parts; repeat, wait, steps)
    push!(d.held, HeldTransfer(t, tile, length(parts), early, false))
    d.used[tile] = get(d.used, tile, 0) + length(parts)
    return t
end

"""
    ready!(descriptors, transfers)

Note that the sequence may wait for `transfers` from here on without stalling:
what they need to complete has been started.
"""
function ready!(d::Descriptors, transfers)
    for h in d.held
        any(t -> t === h.transfer, transfers) && (h.ready = true)
    end
    return nothing
end

"""
    retire!(descriptors, rt, transfer)

Await `transfer` in the sequence of `rt`, or free it if it issues no token, unless
that was done already to make room for another.
"""
function retire!(d::Descriptors, rt::Runtime, t::Transfer)
    index = findfirst(h -> h.transfer === t, d.held)
    index === nothing || release!(d, rt, index)
    return nothing
end

"""
    shim_columns(design) -> Dict{String, Int}

The column of the shim tile that each FIFO between the host and the placed
`design` (MLIR text, see [`Checkpoint`](@ref)) was given, by the FIFO's name.
"""
function shim_columns(design::AbstractString)
    found = Dict{String, Int}()
    allocation = r"aie\.shim_dma_allocation @([\w$.-]+?)(?:__shim_alloc)?\(%shim_noc_tile_(\d+)_0,"
    for m in eachmatch(allocation, design)
        found[m.captures[1]] = parse(Int, m.captures[2])
    end
    count("aie.shim_dma_allocation", design) == length(found) || error(
        "IRON: the placed design allocates shim channels in a form that is not understood"
    )
    return found
end
