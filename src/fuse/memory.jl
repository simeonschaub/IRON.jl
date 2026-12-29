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

# Adapt leaves an `Array` of arrays as it is.
Adapt.adapt_storage(to::Union{PreparedArrays, GivenArrays}, v::Array) = isbitstype(eltype(v)) ? v : map(x -> Adapt.adapt(to, x), v)

"""
    IRON.prepare(f, args...; grid = nothing) -> Tuple

The arguments `args` with memory for the launches of `f(args...)`: a launch
copies an array whose memory does not hold its tiles whole, and each such array
in `args` is replaced by a new one of the same elements that need not be copied
(see the keyword `memory` of [`NPUArray`](@ref)). Any array works in any launch,
so this is about time only:

    W, h = IRON.prepare(layer!, W, h)
    for _ in 1:steps
        layer!(W, h)
    end

`f` is a function that launches, such as one under [`@fuse`](@ref) or one that
calls [`@npu`](@ref), or with `grid`, which [`@npu`](@ref) takes too, a tile
kernel. It is called in a dry run: its launches are made and compiled, but none
runs, so it cannot read their results there (see [`IRON.dry_run`](@ref)). For a
program, whose stages are called with [`@tile`](@ref), `f` launches it:
`IRON.prepare((args...) -> @npu(program!(args...)), args...)`.

Arrays are found among `args` and in the tuples, named tuples and `Array`s there,
and in structs that Adapt.jl takes apart (`Adapt.@adapt_structure`). A
warning names the arrays that the launches still copy: those that are not found,
such as what a closure captures, a `Dict` holds or `f` allocates, those made by
`unsafe_wrap`, and those that share their memory with another array, such as
a `reshape`.

The memory is the largest that a launch needs, and its padding is what the loads
of the array name as their `padding_mode`, or `Zero` if there is none. An array has
one padding, so it is an error if they name two, or another than that of an array
that was given memory for more than its elements.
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
    given = GivenArrays(NPUArray[])
    foreach(x -> Adapt.adapt(given, x), args)
    launched = unique(objectid, NPUArray[n.array for n in dry.found])
    arrays, copied = IdDict{NPUArray, NPUArray}(), String[]
    for a in launched
        needs = filter(n -> n.array === a, dry.found)
        all(n -> is_direct(a, n.size, n.mode), needs) && continue
        why = if !any(b -> b === a, given.arrays)
            "is not found in the arguments"
        elseif is_wrapped(a)
            "was made by `unsafe_wrap`"
        elseif any(b -> b !== a && same_buffer(a, b), Iterators.flatten((given.arrays, launched)))
            "shares its memory with another array"
        else
            arrays[a] = with_needs(a, needs)
            continue
        end
        push!(copied, "a $(summary(a)), which $why")
    end
    isempty(copied) || @warn "IRON.prepare: the launches still copy $(join(unique(copied), "; "))"
    return map(x -> Adapt.adapt(PreparedArrays(arrays), x), args)
end

# An array of the elements of `a` that the launches with the `needs` do not copy.
function with_needs(a::NPUArray{T}, needs::Vector{MemoryNeed}) where {T}
    memory = foldl((m, n) -> max.(m, n.size), needs; init = memory_size(a))
    modes = unique!(Symbol[n.mode for n in needs if n.mode !== :Undetermined && n.size != size(a)])
    length(modes) > 1 && throw(
        ArgumentError(
            "the launches load a $(summary(a)) with the padding modes $(join(("`$m`" for m in modes), " and ")), and an array has \
            one padding: launches of all but one of them would copy it. Give them arrays of their own, or tiles that divide its size"
        )
    )
    padding = isempty(modes) ? a.padding : getfield(PaddingMode, only(modes))
    has_padding(a) && padding !== a.padding && throw(
        ArgumentError(
            "the launches load a $(summary(a)) with the padding mode `$padding`, so they would copy it: \
            make it with `padding = nt.PaddingMode.$padding`, or without `memory` and leave that to `IRON.prepare`"
        )
    )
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
