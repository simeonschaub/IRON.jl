# `IRON.prepare`: arrays with the memory that launches need to use them as they are and not as
# copies (see `launch_memory`).

# Record what `launch` needs of those of its `arrays` that are at `places` in place of running it.
function record_needs!(dry::DryRun{MemoryNeed}, launch::TileLaunch, arrays::Vector{NPUArray}, places = eachindex(arrays))
    @lock dry.lock begin
        mark_dry!(dry, NPUArray[arrays[b] for b in places if launch.stores[b]])
        append!(dry.found, MemoryNeed[MemoryNeed(arrays[b], launch.needed[b], launch.padding[b]) for b in places])
    end
    return nothing
end

# In place of an array, the one that `prepare` made for it.
struct PreparedArrays
    arrays::IdDict{NPUArray, NPUArray}
end
Adapt.adapt_storage(p::PreparedArrays, a::NPUArray) = get(p.arrays, a, a)

# Collects the arrays in the arguments that are adapted to it.
struct GivenArrays
    arrays::Vector{NPUArray}
end
Adapt.adapt_storage(g::GivenArrays, a::NPUArray) = (push!(g.arrays, a); a)

"""
    IRON.prepare(f, args...; grid = nothing) -> Tuple

The arguments `args` with memory for the launches of `f(args...)`: a launch
copies an array whose memory does not hold its tiles whole, and each such array
in `args` is replaced by one of the same elements that need not be copied (see
the keyword `memory` of [`NPUArray`](@ref)). Any array works in any launch, so
this is about time only:

    W, h = IRON.prepare(layer!, W, h)
    for _ in 1:steps
        layer!(W, h)
    end

`f` is a function that launches, such as one under [`@fuse`](@ref) or one that
calls [`@npu`](@ref), or with `grid`, which [`@npu`](@ref) takes too, a tile
kernel. It is called in a dry run: its launches are made and compiled, but none
runs, so it cannot read their results there (see [`IRON.dry_run`](@ref)).

The memory is the largest that a launch needs, and the padding what the loads
of the array ask for. An array that was given memory for more than its elements
keeps its padding, and one that is only stored into gets `Zero`. An array
stays as it is if no launch copies it, if it was made by `unsafe_wrap`, or if
the arguments or the launches have another array of the same buffer, such as a
`reshape` of it.
"""
function prepare(f, args...; grid = nothing)
    SCOPE[].instead isa DryRun && error("IRON: `IRON.prepare` is called in a dry run")
    check_host_access()
    dry = DryRun{MemoryNeed}()
    launches = grid === nothing && !is_kernel_call(f, args) ? () -> f(args...) : () -> launch_tiles(TileCall[tile_call(f, args; grid)])
    try
        Base.ScopedValues.with(launches, SCOPE => LaunchScope(SCOPE[]; instead = dry))
    finally
        end_dry_run!(dry)
    end
    needs = IdDict{NPUArray, Vector{MemoryNeed}}()
    foreach(n -> push!(get!(() -> MemoryNeed[], needs, n.array), n), dry.found)
    given = GivenArrays(collect(NPUArray, keys(needs)))
    foreach(x -> Adapt.adapt(given, x), args)
    arrays = IdDict{NPUArray, NPUArray}()
    for (a, of) in needs
        alone = !is_wrapped(a) && !any(b -> b !== a && same_buffer(a, b), given.arrays)
        alone && (arrays[a] = with_needs(a, of))
    end
    return map(x -> Adapt.adapt(PreparedArrays(arrays), x), args)
end

# `a`, or if the launches that need `needs` of it would copy it, an array of the same
# elements that they do not copy.
function with_needs(a::NPUArray{T}, needs::Vector{MemoryNeed}) where {T}
    memory = foldl((m, n) -> max.(m, n.size), needs; init = memory_size(a))
    modes = unique!(Symbol[n.mode for n in needs if n.mode !== :Undetermined && n.size != size(a)])
    padding = has_padding(a) || isempty(modes) ? a.padding : getfield(PaddingMode, first(modes))
    (memory == memory_size(a) && padding === a.padding) && return a
    # The first dimension of the memory is a whole number of 32-bit words.
    memory = (cld(memory[1] * sizeof(T), 4) * 4 ÷ sizeof(T), Base.tail(memory)...)
    b = NPUArray{T}(undef, size(a); memory, padding)
    if a.shared.undefined === nothing
        on_host(data -> on_host(to -> copyto!(to, data), b; read = false), a; write = false)
    else
        undefine!(b, a.shared.undefined)
    end
    return b
end
