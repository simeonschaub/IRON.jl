# The tile sizes, and of the kernels that compute the same the one, that a
# launch takes where they are not given: the candidate that the cost model of
# `cost.jl` estimates to be fastest.
#
#     searched_call(f, args; grid) -> TileCall
#
# The candidates of an `nt.Search` are walked upward along each field. One that
# does not fit a core rules out every candidate that is as large or larger in
# every field. The choice is kept for the session and on disk.

# The values of a field of an `nt.Search`: `:` is the powers of two from 1 to 256.
const SEARCH_RANGE = ntuple(i -> 2^(i - 1), 9)
field_values(v::Integer) = (Int(v),)
field_values(::Colon) = SEARCH_RANGE
field_values(v) = Tuple(sort!(unique!(Int[Int(x) for x in v])))

# The candidates of `space`: every tuple of the values of its fields, the
# smaller first.
search_candidates(space::Search) = vec([reverse(t) for t in Iterators.product(reverse(map(field_values, Tuple(space.fields)))...)])

"""
    SEARCH_TIE

Candidates whose estimated times are within this fraction of the fastest one
count as equally fast: the spread of the times of one launch measured again.
Of those, a launch takes the one whose core takes the least memory, and of
those the one of the fewest grid points.
"""
const SEARCH_TIE = 0.05

"""
    SearchChoice

What a search chose: the kernel `f` of the alternatives, its tile sizes
`tiles` and its `grid`, with the estimated `time` in seconds.
"""
struct SearchChoice
    f::Any
    tiles::Tuple
    grid::Dims
    time::Float64
end

"""
    SearchCandidate

A candidate of a search, as [`nt.candidates`](@ref) lists them: the kernel
`f` and its tiles, its grid, the estimate of its launch (`nothing` where it
was not made) and why it was not taken, if it was not considered.
"""
struct SearchCandidate
    f::Any
    tiles::Tuple
    grid::Union{Nothing, Dims}
    estimate::Union{Nothing, LaunchEstimate}
    time::Float64
    why::String
end

# `args` with the argument at `i` replaced by `x`.
replace_argument(args::Tuple, i::Int, x) = ntuple(k -> k == i ? x : args[k], length(args))

# The analyzed kernel `f` for `args`, which can be arrays of the host.
searched_kernel(f, args::Tuple) = cached_tile_kernel(f, Tuple{map(grid_argtype, args)...})

# Whether `t` is as large or larger than `smaller` in every field.
covers(t::Tuple, smaller::Tuple) = all(map(>=, t, smaller))

"""
    search_estimates(kernels, args, at; grid = nothing) -> Vector{SearchCandidate}

Every candidate of the `nt.Search` at position `at` of `args`, for each of
`kernels`, with what its launch is estimated to take. A candidate that the
analysis of the kernel rejects is skipped; one that does not fit a core rules
out those that are as large or larger in every field without being analyzed.
"""
function search_estimates(kernels, args::Tuple, at::Int; grid = nothing)
    space = args[at]::Search
    found = SearchCandidate[]
    given = [a for a in args if a isa AbstractArray]
    arrays = unique(objectid, given)
    places = Int[findfirst(b -> b === a, arrays) for a in given]
    integers = Int[Int(a) for a in args if a isa Integer]
    for g in kernels
        failed = Tuple[]
        for tiles in search_candidates(space)
            if any(f -> covers(tiles, f), failed)
                push!(found, SearchCandidate(g, tiles, nothing, nothing, Inf, "larger than tiles that do not fit a core"))
                continue
            end
            full = replace_argument(args, at, Constant(tiles))
            points, kernel = nothing, nothing
            estimate, why = try
                kernel = searched_kernel(g, full)
                points = Dims(grid === nothing ? inferred_grid(g, full) : grid)
                stage = TileStage(kernel, points, integers, places)
                launch_estimate([stage], Dims[size(a) for a in arrays], Type[eltype(a) for a in arrays]), ""
            catch e
                e isa KernelError || rethrow()
                # Only a lack of memory says something of larger tiles.
                kernel === nothing || kernels_fit(kernel) || push!(failed, tiles)
                nothing, String(first(split(e.msg, '\n')))
            end
            time = estimate === nothing ? Inf : estimated_time(estimate)
            push!(found, SearchCandidate(g, tiles, points, estimate, time, why))
        end
    end
    return found
end

"""
    fastest(estimates) -> Int

The index of the launch to take of those with the `estimates`: of the ones
estimated to be as fast as the fastest within [`SEARCH_TIE`](@ref), the one
whose core takes the least memory, then the one of the fewest grid points.
"""
function fastest(estimates)
    times = map(estimated_time, estimates)
    limit = minimum(times) * (1 + SEARCH_TIE)
    return argmin(i -> (estimates[i].memory, estimates[i].points, times[i]), [i for i in eachindex(times) if times[i] <= limit])
end

# The candidate that a launch takes, see `fastest`, or `nothing` if none can be launched.
function choose(candidates::Vector{SearchCandidate})
    made = filter(c -> c.estimate !== nothing, candidates)
    return isempty(made) ? nothing : made[fastest(LaunchEstimate[c.estimate for c in made])]
end

# --- the integers of a launch that a choice depends on --------------------------------------

# The arguments, by position, that the value `o` of `ir` is computed from.
function argument_sources!(found::Set{Int}, ir::RegionIR.IR, o, seen::Set{RegionIR.Value})
    o isa RegionIR.Value || return found
    o in seen && return found
    push!(seen, o)
    RegionIR.known_constant(ir, o) === nothing || return found
    d = RegionIR.def(ir, o)
    if d isa RegionIR.ArgumentOf
        d.region == RegionIR.ROOT && push!(found, d.k - 2)
        return found
    end
    foreach(x -> argument_sources!(found, ir, x, seen), RegionIR.operands(ir, d.op))
    if RegionIR.kind(ir, d.op) == k"core.if"
        foreach(r -> argument_sources!(found, ir, yielded(ir, r)[d.k], seen), RegionIR.regions(ir, d.op))
    end
    return found
end

function loop_sources!(found::Set{Int}, ir::RegionIR.IR, region, seen::Set{RegionIR.Value})
    for op in RegionIR.ops(ir, region)
        if RegionIR.kind(ir, op) == k"scf.for"
            foreach(name -> argument_sources!(found, ir, RegionIR.operand(ir, op, name), seen), (:lower, :upper, :step))
        end
        foreach(r -> loop_sources!(found, ir, r, seen), RegionIR.regions(ir, op))
    end
    return found
end

"""
    trip_arguments(kernel) -> Vector{Int}

The integer arguments of the analyzed `kernel`, by position, that the trips
of one of its loops are computed from. A choice of tile sizes depends on
these: their values, rounded up to a power of two, are part of its key.
"""
trip_arguments(kernel::TileKernel) =
    sort!(collect(intersect(loop_sources!(Set{Int}(), kernel.ir, RegionIR.ROOT, Set{RegionIR.Value}()), kernel.integers)))

# The value an integer of a trip count is chosen for: the power of two it is rounded up to.
trip_bucket(v::Integer) = nextpow(2, max(1, Int(v)))

# --- the cache of choices -------------------------------------------------------------------

# What the key of a choice holds of an argument: an array's element type and
# size, the value of a constant or the space of a search, the type of anything else.
choice_mark(a::AbstractArray) = (eltype(a), size(a))
choice_mark(a::Constant) = (:constant, a[])
choice_mark(a::Search) = (:search, a.fields)
choice_mark(a::Integer) = :integer
choice_mark(a) = Core.Typeof(a)

# The trip arguments of a kernel, by the `id` of the analyzed kernel.
const KERNEL_TRIPS = Dict{UInt, Vector{Int}}()
# The first candidate that each kernel accepts, by the kernel, the types of its
# other arguments and the space: the one its code is looked at for.
const SEARCH_PROBES = Dict{Any, Tuple}()
# The choices of this session, by key; those of earlier sessions are on disk.
const SEARCH_CHOICES = Dict{Any, SearchChoice}()
const SEARCH_LOCK = ReentrantLock()
const SEARCH_NAMESPACE = "IRON/tile-search"

# The kernel `f` for the first of the tiles of a search that it accepts, or `nothing`.
function probed_kernel(f, args::Tuple, at::Int)
    key = (f, map(grid_argtype, replace_argument(args, at, 0)), args[at])
    known = @lock SEARCH_LOCK get(SEARCH_PROBES, key, nothing)
    for tiles in (known === nothing ? search_candidates(args[at]) : (known,))
        kernel = try
            searched_kernel(f, replace_argument(args, at, Constant(tiles)))
        catch e
            e isa KernelError || rethrow()
            continue
        end
        known === nothing && @lock SEARCH_LOCK SEARCH_PROBES[key] = tiles
        return kernel
    end
    known === nothing && return nothing
    # The kernel was redefined, and rejects what it accepted.
    @lock SEARCH_LOCK delete!(SEARCH_PROBES, key)
    return probed_kernel(f, args, at)
end

# The kernels of `kernels` that accept a candidate of the search at `at` of
# `args`, each analyzed for the first one it accepts.
probed_kernels(kernels, args::Tuple, at::Int) =
    TileKernel[k for k in map(g -> probed_kernel(g, args, at), kernels) if k !== nothing]

# The trip arguments of any of the kernels `probed`.
function search_trips(probed::Vector{TileKernel})
    found = Int[]
    for kernel in probed
        union!(found, @lock SEARCH_LOCK get!(() -> trip_arguments(kernel), KERNEL_TRIPS, kernel.id))
    end
    return sort!(found)
end

function pack_choice(c::SearchChoice, kernels)
    k = findfirst(g -> g === c.f, kernels)
    return Vector{UInt8}(string(k, ';', join(c.tiles, ','), ';', join(c.grid, ','), ';', c.time))
end
function unpack_choice(bytes::Vector{UInt8}, kernels)
    k, tiles, grid, time = split(String(copy(bytes)), ';')
    numbers(s) = Tuple(parse.(Int, split(s, ',')))
    return SearchChoice(kernels[parse(Int, k)], numbers(tiles), Dims(numbers(grid)), parse(Float64, time))
end

"""
    search_choice(kernels, args, at; grid = nothing) -> SearchChoice

The choice of a launch of one of `kernels` with `args`, the `nt.Search` at
position `at` among them: see [`fastest`](@ref). It is made once for the
kernels, the marks of the arguments (see `choice_mark`), the grid if one is
given and the integers that the trips of a loop depend on, each rounded up to
a power of two, at which value it is chosen. The other integers are not part
of the key: the search uses those of the first launch. A choice is kept on
disk with the code of the kernels and the version of [`COST_MODEL`](@ref).
"""
function search_choice(kernels, args::Tuple, at::Int; grid = nothing)
    probed = probed_kernels(kernels, args, at)
    trips = search_trips(probed)
    bucketed = ntuple(k -> k in trips ? trip_bucket(args[k]) : args[k], length(args))
    key = (kernels, map(choice_mark, args), Int[bucketed[k] for k in trips], grid, UInt[k.id for k in probed])
    known = @lock SEARCH_LOCK get(SEARCH_CHOICES, key, nothing)
    known === nothing || return known
    # The `id` of a kernel is of this session; on disk its code stands for it.
    code = map(k -> sprint(show, k.ir), probed)
    disk = ObjCache.keyhash(1, string(map(g -> (parentmodule(g), nameof(g)), kernels), key[2:4], COST_MODEL.version), code...)
    stored = ObjCache.get(SEARCH_NAMESPACE, disk)
    choice = stored === nothing ? nothing : unpack_choice(stored, kernels)
    if choice === nothing
        candidates = search_estimates(kernels, bucketed, at; grid)
        best = choose(candidates)
        if best === nothing && !isempty(trips)
            # The power of two may be past what the arrays hold.
            candidates = search_estimates(kernels, args, at; grid)
            best = choose(candidates)
        end
        best === nothing && throw(
            KernelError(
                "none of the tile sizes of `$(first(kernels))` to choose from can be launched: " *
                    join(first(unique(c.why for c in candidates), 3), "; ")
            )
        )
        choice = SearchChoice(best.f, best.tiles, best.grid, best.time)
        ObjCache.put!(SEARCH_NAMESPACE, disk, pack_choice(choice, kernels))
    end
    return @lock SEARCH_LOCK SEARCH_CHOICES[key] = choice
end

"""
    searched_call(f, args; grid = nothing) -> TileCall

The call of a tile kernel whose tile sizes are an `nt.Search` among `args`,
or which is a library kernel called without its tile sizes (see
[`nt.search`](@ref)), with the tiles, the grid and, where no grid is given,
the kernel of its alternatives that [`search_choice`](@ref) chooses. A call
with its tile sizes given takes, where no grid is given, the alternative of
`f` that is estimated to be fastest with them.
"""
function searched_call(f, args::Tuple; grid = nothing)
    at = findfirst(a -> a isa Search, args)
    if at === nothing && applicable(search, f, args...)
        args = (args..., search(f, args...))
        at = length(args)
    end
    kernels = grid !== nothing ? (f,) : at === nothing ? alternatives_given(f) : alternatives(f)
    if at === nothing
        # The tiles are given: the alternative that is fastest with them.
        at = findlast(a -> a isa Constant, args)::Int
        tiles = args[at][]
        args = replace_argument(args, at, Search(NamedTuple{ntuple(k -> Symbol(:t, k), length(tiles))}(tiles)))
    end
    choice = search_choice(kernels, args, at; grid)
    full = replace_argument(args, at, Constant(choice.tiles))
    return TileCall(choice.f, full, grid === nothing ? inferred_grid(choice.f, full) : Dims(grid))
end
