# The expression of a stage as a type (`Site`), which the compiled code of a fused
# function makes the object of with the arrays and numbers of a call.

# The expression of a stage as a type: the leaf `I` of the stage (an array or a
# number), a constant (`Lit`), a broadcast call, a `Lazy` call, the fields of
# an operation or another struct, and a `Ref`. `Fz` is a `Lazy` call of a function
# of an operation that the cores of the operation compute with it (see `fuses`).
struct Leaf{I} end
struct Bc{F, A <: Tuple} end
struct Lz{F, A <: Tuple} end
struct Fz{F, A <: Tuple} end
struct Op{T, A <: Tuple} end
struct Rf{C} end

"""
    IRON.Site{T, L}()

A stage of a fused function as its typed code has it, at the line `L` of the
function: called with the leaves of the stage, it gives the expression `T` as
the object that a store of `@fuse` takes, an [`IRON.Operation`](@ref) or a
broadcast over one.
"""
struct Site{T, L} end
Site{T}() where {T} = Site{T, Symbol("")}()
# The line of the fused function that the stage is on, for messages.
site_line(::Site{T, L}) where {T, L} = L

function site_code(@nospecialize(T))
    T <: Leaf && return :(leaves[$(T.parameters[1])])
    T <: Lit && return QuoteNode(T.parameters[1])
    if T <: Rf
        C = T.parameters[1]
        # A type keeps its name in the type of the expression.
        (C <: Lit && C.parameters[1] isa Type) && return :(Base.RefValue{Type{$(C.parameters[1])}}($(C.parameters[1])))
        return :(Ref($(site_code(C))))
    end
    F, A = T.parameters
    children = map(site_code, A.parameters)
    T <: Op && return Expr(:new, F, children...)
    f = lazy_function(F)
    T <: Bc && return :(Broadcast.broadcasted($f, $(children...)))
    # A function of an operation takes an expression over the operation as
    # one that is not computed.
    T <: Fz && (children = Any[C <: Bc ? :(unevaluated_value($c)) : c for (C, c) in zip(A.parameters, children)])
    F <: Keyworded && return :(lazy_call($f, $(children[2:end]...); $(children[1])...))
    return :(lazy_call($f, $(children...)))
end
@generated (::Site{T, L})(leaves::Vararg{Any, N}) where {T, L, N} = site_code(T)

function show_tree(io::IO, @nospecialize(T))
    if T <: Leaf
        print(io, "#", T.parameters[1])
    elseif T <: Lit
        show(io, T.parameters[1])
    elseif T <: Rf
        print(io, "Ref(")
        show_tree(io, T.parameters[1])
        print(io, ")")
    else
        F, A = T.parameters
        print(io, T <: Op ? nameof(F) : F === Nothing ? :f : nameof(lazy_function(F)), T <: Bc ? ".(" : "(")
        for (i, C) in enumerate(A.parameters)
            i > 1 && print(io, ", ")
            show_tree(io, C)
        end
        print(io, ")")
    end
    return nothing
end
Base.show(io::IO, ::Site{T, L}) where {T, L} = (print(io, "stage "); show_tree(io, T))

# The object and its size.
@inline instantiated(x::Broadcast.Broadcasted) = Broadcast.instantiate(x)
@inline instantiated(x::Unevaluated) = x.broadcast
@inline instantiated(x) = x
@inline result_size(x::Broadcast.Broadcasted) = map(length, axes(x))
@inline result_size(x) = size(x)
