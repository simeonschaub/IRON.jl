# What the compiled code of a fused function calls for its stages: the stores
# into the list of the task, and the arrays that are kept between calls.

# The arrays that a function keeps between calls, of one task: one for every
# slot, as a stage runs once in a call. `lock` is held while one is looked at:
# `empty_plans!` releases them from another task (see `forget_kept!`).
mutable struct Kept
    const arrays::Vector{Union{Nothing, NPUArray}}
    const lock::Threads.SpinLock
end
function Kept(slots::Int)
    k = Kept(Union{Nothing, NPUArray}[nothing for _ in 1:slots], Threads.SpinLock())
    @lock ALL_KEPT_LOCK push!(ALL_KEPT, WeakRef(k))
    return k
end
# Those of all tasks and functions, while they exist.
const ALL_KEPT = WeakRef[]
const ALL_KEPT_LOCK = ReentrantLock()

function kept!(scope::LaunchScope, k::Kept, slot::Int, ::Type{T}, dims::Dims{N}) where {T, N}
    a = @lock k.lock k.arrays[slot]
    # An array of the host, which a call left that only collected lists, is not
    # for one that runs.
    usable = a isa NPUArray{T, N} && size(a) == dims && (getfield(a, :shared).bo !== nothing || scope.instead isa StageLists)
    usable && return a::NPUArray{T, N}
    # Another size than the call before: the old array stays with the
    # launches that still use it.
    a = fresh_array(scope, T, dims)
    @lock k.lock k.arrays[slot] = a
    return a
end

# Let go of the arrays that functions keep between calls: the next call of
# each makes new ones, and a launch under way has its arrays itself.
function forget_kept!()
    @lock ALL_KEPT_LOCK begin
        filter!(w -> w.value !== nothing, ALL_KEPT)
        for w in ALL_KEPT
            k = w.value
            k isa Kept && @lock k.lock fill!(k.arrays, nothing)
        end
    end
    return nothing
end

# The stage of `site` with the result in a new array, or with `slot > 0` in one
# that is kept.
@inline function site_value!(r::Recorder, site::Site, slot::Int, ::Type{T}, ::Val{N}, leaves::Vararg{Any, L}) where {T, N, L}
    x = instantiated(site(leaves...))
    dims = result_size(x)::Dims{N}
    dest = slot == 0 ? fresh_array(r.scope, T, dims) : kept!(r.scope, r.kept::Kept, slot, T, dims)
    record_stage!(r, dest, x, site_line(site))
    return dest::NPUArray{T, N}
end
@inline function site_store!(r::Recorder, site::Site, dest::NPUArray, leaves::Vararg{Any, L}) where {L}
    record_stage!(r, dest, instantiated(site(leaves...)), site_line(site))
    return dest
end

"""
    IRON.Split{T, I, O, L}()

A stage at the line `L` that the pass made of two: the expression `T`, in which the
expression `I` of an operation is. Whether the operation takes all of `T` is
known when the sizes are (see [`IRON.takes_expression`](@ref)): if not, the
two are stages as they were written, `I` with its result in an array that is
kept, and `O`, which is `T` with that array as its first leaf in place of `I`.
"""
struct Split{T, I, O, L} end
site_line(::Split{T, I, O, L}) where {T, I, O, L} = L

@inline function split_value!(
        r::Recorder, ::Split{T, I, O, line}, dest, slot::Int, between::Int, ::Type{E}, ::Val{N}, leaves::Vararg{Any, L},
    ) where {T, I, O, line, E, N, L}
    x = instantiated(Site{T}()(leaves...))
    if takes_expression(operation_of(x), x)
        into = dest === nothing ? new_result!(r, slot, E, result_size(x)::Dims{N}) : dest
        record_stage!(r, into, x, line)
        return into
    end
    operation = Site{I}()(leaves...)
    inner = kept!(r.scope, r.kept::Kept, between, eltype(operation), size(operation))
    record_stage!(r, inner, operation, line)
    dest === nothing && return site_value!(r, Site{O, line}(), slot, E, Val(N), inner, leaves...)
    return site_store!(r, Site{O, line}(), dest, inner, leaves...)::NPUArray{E, N}
end

# The array of a result that has no destination: a new one, or with `slot > 0`
# the one that is kept. A destination may be of another size than the result,
# which is an error when the list is planned.
@inline new_result!(r::Recorder, slot::Int, ::Type{E}, dims::Dims{N}) where {E, N} =
    (slot == 0 ? fresh_array(r.scope, E, dims) : kept!(r.scope, r.kept::Kept, slot, E, dims))::NPUArray{E, N}

# A stage with a function that the cores of its operation compute with it
# (see `fuses`), which cannot be made two stages: the operation has to take all
# of the expression.
@inline function whole_value!(
        r::Recorder, site::Site, dest, slot::Int, ::Val{line}, ::Type{E}, ::Val{N}, leaves::Vararg{Any, L},
    ) where {line, E, N, L}
    x = instantiated(site(leaves...))
    takes_expression(operation_of(x), x) || refused(site, operation_of(x), line)
    into = dest === nothing ? new_result!(r, slot, E, result_size(x)::Dims{N}) : dest
    record_stage!(r, into, x, line)
    return into
end
@noinline function refused(site::Site{T}, operation, line::Symbol) where {T}
    throw(
        ProgramError(
            "the stage at $line cannot run with arrays of these sizes: its cores compute \
            `$(replace(sprint(show_expression, T, operation_node(T)), r"\$\d+" => "_"))`, where `p` is the \
            $(nameof(typeof(operation))) of size $(join(size(operation), " x ")) and `_` an argument, and a function \
            that is computed with `p` takes numbers and \
            arrays with one element for each row only. Take the other arrays out of the expression: add or multiply \
            them in a statement after it, or on the host"
        )
    )
end

"""
    IRON.Whole{T, L}()

A stage at the line `L` with the expression `T` that cannot be two: see `whole_value!`.
"""
struct Whole{T, L} end
site_line(::Whole{T, L}) where {T, L} = L

# The stage that `how` says (a `Site`, a `Split` or a `Whole`), stored into
# `dest`, or with `nothing` into a new array or the kept one of `slot`.
@inline stage_value!(r::Recorder, site::Site, dest::Nothing, slot::Int, between::Int, line::Val, ::Type{E}, n::Val, leaves::Vararg{Any, L}) where {E, L} =
    site_value!(r, site, slot, E, n, leaves...)
@inline stage_value!(r::Recorder, site::Site, dest::NPUArray, slot::Int, between::Int, line::Val, ::Type{E}, n::Val, leaves::Vararg{Any, L}) where {E, L} =
    site_store!(r, site, dest, leaves...)
@inline stage_value!(r::Recorder, split::Split, dest, slot::Int, between::Int, line::Val, ::Type{E}, n::Val, leaves::Vararg{Any, L}) where {E, L} =
    split_value!(r, split, dest, slot, between, E, n, leaves...)
@inline stage_value!(r::Recorder, ::Whole{T, S}, dest, slot::Int, between::Int, line::Val, ::Type{E}, n::Val, leaves::Vararg{Any, L}) where {T, S, E, L} =
    whole_value!(r, Site{T, S}(), dest, slot, line, E, n, leaves...)

# Whether one of `leaves`, the arrays and numbers of a stage, is an array on
# the buffer of `dest`.
@inline reads_buffer(dest::NPUArray) = false
@inline reads_buffer(dest::NPUArray, leaf, rest::Vararg{Any, L}) where {L} = on_buffer(dest, leaf) || reads_buffer(dest, rest...)
@inline on_buffer(dest::NPUArray, leaf::NPUArray) = same_buffer(dest, leaf)
@inline on_buffer(dest::NPUArray, leaves::AbstractVector{<:NPUArray}) = any(a -> same_buffer(dest, a), leaves)
@inline on_buffer(dest::NPUArray, leaf) = false

"""
    joined_store!(recorder, how, dest, spare, between, Val(line), E, Val(N), leaves...)

A stage that stores into `dest` and that the pass made of that store and of
earlier stages. As it was written, the earlier stages read their arrays before
`dest` was stored into. If one of those arrays is on the buffer of `dest`,
which is known only now, the joined stage would read what it writes: its
result then goes into the kept array of the slot `spare`, and a second stage
copies it to `dest`.
"""
@inline function joined_store!(
        r::Recorder, how::H, dest::NPUArray, spare::Int, between::Int, line::Val, ::Type{E}, n::Val{N}, leaves::Vararg{Any, L},
    ) where {H, E, N, L}
    reads_buffer(dest, leaves...) || return stage_value!(r, how, dest, 0, between, line, E, n, leaves...)::NPUArray{E, N}
    result = stage_value!(r, how, nothing, spare, between, line, E, n, leaves...)::NPUArray{E, N}
    return site_store!(r, Site{Bc{typeof(identity), Tuple{Leaf{1}}}, site_line(how)}(), dest, result)::NPUArray{E, N}
end

function Base.show(io::IO, ::Split{T, I, O, L}) where {T, I, O, L}
    print(io, "stage ")
    show_tree(io, T)
    print(io, ", or ")
    show_tree(io, I)
    print(io, " and ")
    return show_tree(io, O)
end
