# Folds over tuples in a fused function, written out before inference.
#
# A fused function is one list of stages, which the types of its arguments
# give (see `src/fuse/program.jl`). A network is a tuple of layers that may
# each have a type of their own, and Base folds a tuple of more than a few
# elements by a loop, whose body inference sees once for all elements. In
# the method table of fused functions, `foldl`, `map` and `foreach` over
# tuples are therefore one call for each element, in the order of Base, for
# any length that the type gives. Anything else keeps the method of Base.

# In place of `init` where none is given.
struct NoInit end

"""
    fixed_elements(T, ex) -> Union{Vector{Any}, Nothing}

An expression for each element of `ex`, an iterator of the type `T`, if the
type gives their number: a tuple without `Vararg`, a `NamedTuple`, `pairs`
of a `NamedTuple`, and `zip`, `enumerate` and `Iterators.reverse` of those.
`zip` ends with the shortest. `nothing` otherwise.
"""
function fixed_elements(@nospecialize(T), ex)
    T isa DataType || return nothing
    if T <: Tuple || (T <: NamedTuple && isconcretetype(T))
        any(Base.isvarargtype, T.parameters) && return nothing
        return Any[:(getfield($ex, $i)) for i in 1:fieldcount(T)]
    elseif T <: Base.Iterators.Enumerate
        inner = fixed_elements(fieldtype(T, :itr), :(getfield($ex, :itr)))
        return inner === nothing ? nothing : Any[:(($i, $(inner[i]))) for i in eachindex(inner)]
    elseif T <: Base.Iterators.Reverse
        inner = fixed_elements(fieldtype(T, :itr), :(getfield($ex, :itr)))
        return inner === nothing ? nothing : reverse!(inner)
    elseif T <: Base.Pairs{Symbol, <:Any, Nothing, <:NamedTuple}
        # `pairs` of a `NamedTuple`. Each pair has the type of its value,
        # where Base gives all of them the type that holds every value.
        D = fieldtype(T, :data)
        isconcretetype(D) || return nothing
        return Any[:($(QuoteNode(fieldname(D, i))) => getfield(getfield($ex, :data), $i)) for i in 1:fieldcount(D)]
    elseif T <: Base.Iterators.Zip
        Is = fieldtype(T, :is)
        (Is isa DataType && !isempty(Is.parameters) && !any(Base.isvarargtype, Is.parameters)) || return nothing
        parts = Any[fixed_elements(Is.parameters[j], :(getfield(getfield($ex, :is), $j))) for j in 1:length(Is.parameters)]
        any(isnothing, parts) && return nothing
        return Any[Expr(:tuple, (part[i] for part in parts)...) for i in 1:minimum(length, parts)]
    end
    return nothing
end

@inline function fold_fixed(op::OP, init, itr) where {OP}
    if @generated
        elements = fixed_elements(itr, :itr)
        base = init <: NoInit ? :(Base.mapfoldl(identity, op, itr)) : :(Base.mapfoldl(identity, op, itr; init))
        # An empty fold without `init` is what Base makes of it: an error, or the zero of `op`.
        (elements === nothing || (isempty(elements) && init <: NoInit)) && return base
        folded = init <: NoInit ? popfirst!(elements) : :init
        for element in elements
            folded = :(op($folded, $element))
        end
        return folded
    else
        return init isa NoInit ? Base.mapfoldl(identity, op, itr) : Base.mapfoldl(identity, op, itr; init)
    end
end

# The calls of `f` with the elements of the tuples `ts`, as many as the shortest has.
function calls_fixed(ts)
    any(T -> fixed_elements(T, :t) === nothing, ts) && return nothing
    return Any[:(f($((:(getfield(getfield(ts, $j), $i)) for j in eachindex(ts))...))) for i in 1:minimum(fieldcount, ts)]
end
@inline function map_fixed(f::F, ts::Vararg{Tuple, N}) where {F, N}
    if @generated
        calls = calls_fixed(ts)
        return calls === nothing ? :((Base.Generator(f, ts...)...,)) : Expr(:tuple, calls...)
    else
        return (Base.Generator(f, ts...)...,)
    end
end
@inline function foreach_fixed(f::F, ts::Vararg{Tuple, N}) where {F, N}
    if @generated
        calls = calls_fixed(ts)
        calls === nothing && return :(Base.foreach(splat(f), Base.Iterators.zip(ts...)))
        return Expr(:block, calls..., nothing)
    else
        return Base.foreach(splat(f), Base.Iterators.zip(ts...))
    end
end

const FoldedOver = Union{Tuple, NamedTuple, Base.Pairs, Base.Iterators.Zip, Base.Iterators.Enumerate, Base.Iterators.Reverse}
Base.Experimental.@overlay FusedMethodTable @inline Base.foldl(op::OP, itr::FoldedOver; init = NoInit()) where {OP} =
    fold_fixed(op, init, itr)
Base.Experimental.@overlay FusedMethodTable @inline Base.map(f::F, t::Tuple, ts::Tuple...) where {F} = map_fixed(f, t, ts...)
Base.Experimental.@overlay FusedMethodTable @inline Base.foreach(f::F, t::Tuple, ts::Tuple...) where {F} = foreach_fixed(f, t, ts...)
