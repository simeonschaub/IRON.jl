# The tile sizes, and of the kernels that compute the same the one, that a
# launch takes where they are not given: the candidate that the cost model of
# `cost.jl` estimates to be fastest.
#
#     searched_call(f, args; grid) -> TileCall
#
# The candidates of an `nt.Search` are walked upward along each field. One that
# does not fit a core rules out every candidate that is as large or larger in
# every field. Whether the code of a kernel fits a core is known only from a
# build: the launch goes on to the next candidate if it does not
# (`fitting_design`). The choice is kept for the session, and on disk once its
# design was built.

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
One that a build found not to fit is no candidate either.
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
                estimated = launch_estimate([stage], Dims[size(a) for a in arrays], Type[eltype(a) for a in arrays])
                known = build_refusal(kernel)
                known === nothing ? (estimated, "") : (nothing, known)
            catch e
                e isa KernelError || rethrow()
                # Only a lack of memory says something of larger tiles.
                kernel === nothing || (build_refusal(kernel) === nothing && !kernels_fit(kernel) && push!(failed, tiles))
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

# --- what only a build tells ----------------------------------------------------------------

# Why a build found kernels not to fit a core, by their `id`s: with the sets
# that `kernels_fit` reads (see `code_overflows`), and as long as those.
const BUILD_REFUSALS = Dict{Vector{UInt}, String}()

refusal(e::ProgramOverflow) =
    "the code is $(e.bytes === nothing ? "" : "$(e.bytes) bytes ")larger than the program memory of a core"
refusal(e::StackShortfall) = "the code needs $(e.needed) bytes of stack, and the tiles leave it $(e.given)"

function note_refusal!(kernels::Vector{TileKernel}, e::Union{ProgramOverflow, StackShortfall})
    ids = sort!(map(kernel_identity, kernels))
    @lock TILE_KERNELS_LOCK begin
        push!(e isa ProgramOverflow ? PROGRAM_OVERFLOWS : STACK_SHORTFALLS, ids)
        BUILD_REFUSALS[ids] = refusal(e)
        empty!(KERNELS_FIT)
    end
    return nothing
end

# Why a build found that `kernels` do not fit a core together, or `nothing` if
# none did. Code that is too much stays so with the code of more kernels.
function build_refusal(kernels::TileKernel...)
    ids = sort!(UInt[kernel_identity(k) for k in kernels])
    return @lock TILE_KERNELS_LOCK begin
        found = nothing
        for (known, why) in BUILD_REFUSALS
            (known == ids || (known in PROGRAM_OVERFLOWS && issubset(known, ids))) && (found = why)
        end
        found
    end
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

# The estimates of the candidates of a search, with the integers of `trips`
# rounded up, or as they are where no candidate can be launched with that:
# the power of two may be past what the arrays hold.
function bucketed_estimates(kernels, args::Tuple, at::Int, trips::Vector{Int}; grid = nothing)
    bucketed = ntuple(k -> k in trips ? trip_bucket(args[k]) : args[k], length(args))
    candidates = search_estimates(kernels, bucketed, at; grid)
    (choose(candidates) === nothing && !isempty(trips)) || return candidates
    return search_estimates(kernels, args, at; grid)
end

# The tiles of `candidates` that cannot be launched, by kernel and reason.
function refusals(candidates::Vector{SearchCandidate})
    lines = String[]
    for (f, why) in unique((c.f, c.why) for c in candidates if !isempty(c.why))
        push!(lines, "`$f` with $(join((c.tiles for c in candidates if c.f === f && c.why == why), ", ")): $why")
    end
    return join(lines, "; ")
end

# The key of a choice on disk: `key`, where the code of the kernels stands for
# their `id`s, which are of this session, and the toolchain that built it.
# `nothing` if the toolchain cannot be told.
function choice_disk_key(kernels, key, probed::Vector{TileKernel})
    toolchain = map(artifact_identity, (mlir_aie_jll.artifact_dir, AIE_LLVM_Toolchain_jll.artifact_dir, xrt_jll.artifact_dir))
    any(isnothing, toolchain) && return nothing
    names = map(g -> (parentmodule(g), nameof(g)), kernels)
    return ObjCache.keyhash(2, string(names, key[2:4], COST_MODEL.version), toolchain..., map(k -> sprint(show, k.ir), probed)...)
end

# The choice on disk for `disk`, if its kernel is one that can be launched.
function stored_choice(disk::Vector{UInt8}, kernels, args::Tuple, at::Int)
    bytes = ObjCache.get(SEARCH_NAMESPACE, disk)
    bytes === nothing && return nothing
    choice = unpack_choice(bytes, kernels)
    fits = try
        kernels_fit(searched_kernel(choice.f, replace_argument(args, at, Constant(choice.tiles))))
    catch e
        e isa KernelError || rethrow()
        false
    end
    return fits ? choice : nothing
end

"""
    search_choice(kernels, args, at; grid = nothing) -> SearchChoice, key

The choice of a launch of one of `kernels` with `args`, the `nt.Search` at
position `at` among them: see [`fastest`](@ref). It is made once for its
`key`: the kernels, the marks of the arguments (see `choice_mark`), the grid
if one is given and the integers that the trips of a loop depend on, each
rounded up to a power of two, at which value it is chosen. The other integers
are not part of the key: the search uses those of the first launch. A choice
is read from disk, where [`keep_choice`](@ref) puts it.
"""
function search_choice(kernels, args::Tuple, at::Int; grid = nothing)
    probed = probed_kernels(kernels, args, at)
    trips = search_trips(probed)
    key = (kernels, map(choice_mark, args), Int[trip_bucket(args[k]) for k in trips], grid, UInt[k.id for k in probed])
    known = @lock SEARCH_LOCK get(SEARCH_CHOICES, key, nothing)
    known === nothing || return known, key
    disk = choice_disk_key(kernels, key, probed)
    choice = disk === nothing ? nothing : stored_choice(disk, kernels, args, at)
    kept = choice !== nothing
    if !kept
        candidates = bucketed_estimates(kernels, args, at, trips; grid)
        best = choose(candidates)
        best === nothing && throw(
            KernelError("none of the tile sizes of `$(first(kernels))` to choose from can be launched: $(refusals(candidates))")
        )
        choice = SearchChoice(best.f, best.tiles, best.grid, best.time)
    end
    @lock SEARCH_LOCK begin
        SEARCH_CHOICES[key] = choice
        (kept || disk === nothing) || (UNKEPT_CHOICES[key] = disk)
    end
    return choice, key
end

# The keys of the choices of this session that are not on disk, with their key there.
const UNKEPT_CHOICES = Dict{Any, Vector{UInt8}}()

"""
    keep_choice(key)

Put the choice for `key` on disk, if it is not there: called once a design
with its kernel was built, so that a later session does not start with one
that does not fit a core.
"""
function keep_choice(key)
    disk, choice = @lock SEARCH_LOCK (pop!(UNKEPT_CHOICES, key, nothing), get(SEARCH_CHOICES, key, nothing))
    (disk === nothing || choice === nothing) && return nothing
    ObjCache.put!(SEARCH_NAMESPACE, disk, pack_choice(choice, first(key)))
    return nothing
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
    given = at === nothing
    kernels = grid !== nothing ? (f,) : given ? alternatives_given(f) : alternatives(f)
    if given
        # The tiles are given: the alternative that is fastest with them.
        at = findlast(a -> a isa Constant, args)::Int
        tiles = args[at][]
        args = replace_argument(args, at, Search(NamedTuple{ntuple(k -> Symbol(:t, k), length(tiles))}(tiles)))
    end
    grid === nothing || (grid = Dims(grid))
    choice, key = search_choice(kernels, args, at; grid)
    # Tiles that are given are not exchanged for others, whatever a build says.
    given && (keep_choice(key); return chosen_call(choice, args, at, grid, nothing))
    return chosen_call(choice, args, at, grid, TileSearch(kernels, args, at, grid, key))
end

# The call with the kernel and the tiles of `choice`.
function chosen_call(choice, args::Tuple, at::Int, grid, search)
    full = replace_argument(args, at, Constant(choice.tiles))
    return TileCall(choice.f, full, grid === nothing ? inferred_grid(choice.f, full) : grid, search)
end
chosen_call(choice, s::TileSearch) = chosen_call(choice, s.args, s.at, s.grid, s)

# --- the design of a launch whose tile sizes are searched -----------------------------------

# The choices of the programs of several kernels whose stages do not fit a core
# with the choices for each of them alone, by `program_key`; `nothing` for a
# program that neither this session nor the disk has others for.
const PROGRAM_CHOICES = Dict{Any, Union{Nothing, Dict{Any, SearchChoice}}}()

program_key(calls::Vector{TileCall}) =
    Any[c.search === nothing ? (kernel_identity(analyzed(c)), c.grid) : c.search.key for c in calls]

# The searches of `calls`, each once.
call_searches(calls::Vector{TileCall}) = unique(s -> s.key, TileSearch[c.search for c in calls if c.search !== nothing])

# The key of the choices of a program on disk, or `nothing`.
function program_disk_key(calls::Vector{TileCall})
    fields = map(calls) do c
        c.search === nothing && return string(sprint(show, analyzed(c).ir), c.grid)
        s = c.search
        return choice_disk_key(s.kernels, s.key, probed_kernels(s.kernels, s.args, s.at))
    end
    return any(isnothing, fields) ? nothing : ObjCache.keyhash(1, "program", fields...)
end

# `calls` with the kernels and tiles of `choices`, by the key of their search.
with_choices(calls::Vector{TileCall}, choices) =
    TileCall[c.search !== nothing && haskey(choices, c.search.key) ? chosen_call(choices[c.search.key], c.search) : c for c in calls]

# The stages `calls` of a program with the tile sizes that a build found to fit
# a core together, if those chosen for each stage alone did not.
function stored_program(calls::Vector{TileCall})
    (length(calls) > 1 && any(c -> c.search !== nothing, calls)) || return calls
    key = program_key(calls)
    known = @lock SEARCH_LOCK get(PROGRAM_CHOICES, key, missing)
    if known === missing
        disk = program_disk_key(calls)
        bytes = disk === nothing ? nothing : ObjCache.get(SEARCH_NAMESPACE, disk)
        known = bytes === nothing ? nothing : Dict{Any, SearchChoice}(
                s.key => unpack_choice(Vector{UInt8}(line), s.kernels) for (s, line) in zip(call_searches(calls), split(String(copy(bytes)), '\n'))
            )
        @lock SEARCH_LOCK PROGRAM_CHOICES[key] = known
    end
    return known === nothing ? calls : with_choices(calls, known)
end

"""
    fitting_design(calls; building = built_tile_design) -> design, calls

The compiled design of a launch of `calls`, some of whose tile sizes were
searched (see [`TileSearch`](@ref)), and the calls it was made for. Whether
the kernels fit a core together is known only here: their memory, and from a
build their code and its stack. If they do not, one of the searches goes on to
its next candidate, the one whose estimated time grows the least by it, until
a design is built. That becomes the choice of a launch of one kernel, and of
several the choice for this program, in the session and on disk. It is an
error if no candidate is left. Tiles that were given stay.
"""
function fitting_design(calls::Vector{TileCall}; building = built_tile_design)
    requested, searches = calls, call_searches(calls)
    calls = stored_program(calls)
    current = Dict{Any, SearchChoice}(
        c.search.key => SearchChoice(c.f, c.args[c.search.at][], c.grid, estimate_of_choice(c)) for c in calls if c.search !== nothing
    )
    left = Dict{Any, Vector{SearchCandidate}}()
    replaced, tried = false, String[]
    while true
        kernels = unique(kernel_identity, map(analyzed, calls))
        design, why = try_design(kernels, building)
        if design !== nothing
            replaced && keep_replaced(requested, kernels, searches, current)
            for s in searches
                chosen = @lock SEARCH_LOCK get(SEARCH_CHOICES, s.key, nothing)
                chosen !== nothing && same_choice(chosen, current[s.key]) && keep_choice(s.key)
            end
            return design, calls
        end
        push!(tried, "$(join(unique("`$(c.f)`$(c.search === nothing ? "" : " with $(c.args[c.search.at][])")" for c in calls), " and ")): $why")
        @debug "IRON: tile sizes that do not fit a core, so the launch takes others" last(tried)
        best, least, of = nothing, Inf, nothing
        for s in searches
            others = get!(left, s.key) do
                trips = search_trips(probed_kernels(s.kernels, s.args, s.at))
                bucketed_estimates(s.kernels, s.args, s.at, trips; s.grid)
            end
            filter!(c -> !same_choice(c, current[s.key]), others)
            next = choose(others)
            next === nothing && continue
            more = next.time - current[s.key].time
            (best === nothing || more < least) && ((best, least, of) = (next, more, s.key))
        end
        best === nothing && throw(
            KernelError(
                "no tile sizes of the $(length(kernels) == 1 ? "tile kernel" : "tile kernels") \
                $(join(unique("`$(c.f)`" for c in requested), ", ")) to choose from fit a core. Tried: $(join(tried, "; "))"
            )
        )
        current[of] = SearchChoice(best.f, best.tiles, best.grid, best.time)
        calls = with_choices(calls, current)
        replaced = true
    end
    return
end

same_choice(a, b) = a.f === b.f && a.tiles == b.tiles

# The estimated time of the choice that `call` was made with.
function estimate_of_choice(call::TileCall)
    chosen = @lock SEARCH_LOCK get(SEARCH_CHOICES, call.search.key, nothing)
    return chosen === nothing ? 0.0 : chosen.time
end

# The design of `kernels`, or `nothing` and why they do not fit a core. A design
# that a build found not to fit is not built again.
function try_design(kernels::Vector{TileKernel}, building)
    known = build_refusal(kernels...)
    known === nothing || return nothing, known
    return try
        building(kernels), ""
    catch e
        e isa Union{ProgramOverflow, StackShortfall, KernelError} || rethrow()
        if e isa KernelError
            # What the design alone says is that the memory of a core is too
            # small; anything else is an error of the kernels.
            short = design_problem(kernels)
            short === nothing && rethrow()
            nothing, short
        else
            note_refusal!(kernels, e)
            nothing, refusal(e)
        end
    end
end

# Why `kernels` make no design, without a build, or `nothing`.
function design_problem(kernels::Vector{TileKernel})
    try
        kernels_design(kernels)
        return nothing
    catch e
        e isa KernelError || rethrow()
        return String(first(split(e.msg, '\n')))
    end
end

# Keep the choices `current` that a launch of `requested` was built with, on
# the design of `kernels`, instead of those it was asked for with.
function keep_replaced(requested::Vector{TileCall}, kernels::Vector{TileKernel}, searches::Vector{TileSearch}, current)
    if length(kernels) == 1 && length(searches) == 1
        s = only(searches)
        disk = choice_disk_key(s.kernels, s.key, probed_kernels(s.kernels, s.args, s.at))
        @lock SEARCH_LOCK begin
            SEARCH_CHOICES[s.key] = current[s.key]
            disk === nothing || (UNKEPT_CHOICES[s.key] = disk)
        end
    else
        @lock SEARCH_LOCK PROGRAM_CHOICES[program_key(requested)] = copy(current)
        disk = program_disk_key(requested)
        disk === nothing ||
            ObjCache.put!(SEARCH_NAMESPACE, disk, Vector{UInt8}(join((String(pack_choice(current[s.key], s.kernels)) for s in searches), '\n')))
    end
    return nothing
end
