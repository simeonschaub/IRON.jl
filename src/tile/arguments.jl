# The arguments of tile kernels, and structs among them.
#
# A launch has arrays, `Int`s and `Float32` numbers for its kernels, each an
# argument of its own. A struct, a tuple, a `NamedTuple` or a function that
# captures values is taken apart into those on the host, its *leaves*, and the
# kernel is wrapped in a function that puts it together again. An integer of
# another type is sent as an `Int` in the same way, and is of its type in the kernel:
#
#     kernel(y, layer, tiles)  ->  RebuiltArguments(kernel)(y, layer.W, layer.b, layer.scale, tiles)
#
# Inference removes the struct, so the analysis of the indices sees arrays that
# are arguments, as if the kernel had been written with them, and the code of
# the cores is the same.
#
# What a type is on a core, Adapt.jl says: `Adapt.@adapt_structure Layer`, as
# for the kernels of the other back ends.

"The type that a tile kernel is compiled for with the argument `a`, which is not taken apart."
kernel_argtype(::NPUArray{T, N}) where {T, N} = TileArray{T, N}
kernel_argtype(::Int) = Int
kernel_argtype(::Float32) = Float32
kernel_argtype(a) = is_constant_type(Core.Typeof(a)) ? Core.Typeof(a) : throw(
        KernelError(
            "an argument of a tile kernel is an `NPUArray`, an integer, a `Float32`, a function, an \
        `nt.Constant`, or a struct, a tuple or a `NamedTuple` of those; got a $(typeof(a))"
        )
    )

# Whether a kernel has a value of type `T` for each launch: an array or a number. What
# `is_constant_type` says of is a part of the kernel instead: a function, a type or an `nt.Constant`.
is_leaf(@nospecialize(T)) = T <: TileArray || T <: Integer || T === Float32
is_constant_type(@nospecialize(T)) = T <: Constant || isghost(T)

# Whether the argument `a` of a launch is taken apart, as an integer of another type than `Int` is:
# it is sent as an `Int` and is of its type in the kernel. A host array and a number that no core
# is sent are errors of `kernel_argtype`.
is_struct_argument(a) = a isa Integer ? !(a isa Int) : !(a isa Union{Number, AbstractArray, AbstractString, Symbol}) && !is_constant_type(Core.Typeof(a))

"""
    TileAdaptor

The `Adapt.jl` adaptor that gives an argument of a launch the form that a tile
kernel has it in: an `NPUArray` becomes a [`nt.TileArray`](@ref) whose slot is
its place in `arrays`, where the arrays are collected.
"""
struct TileAdaptor
    arrays::Vector{NPUArray}
end

function Adapt.adapt_storage(to::TileAdaptor, a::NPUArray{T, N}) where {T, N}
    push!(to.arrays, a)
    return TileArray{T, N}(length(to.arrays))
end

"""
    RebuiltArguments{F, D}(f)

The tile kernel `f` called with the leaves of its arguments, of which it makes
the arguments, of the types in the `Tuple` type `D`, before it calls `f`.
"""
struct RebuiltArguments{F, D <: Tuple} <: Function
    f::F
end

Base.show(io::IO, k::RebuiltArguments) = print(io, latest_string(k.f))
Base.show(io::IO, ::MIME"text/plain", k::RebuiltArguments) = show(io, k)

@generated function (k::RebuiltArguments{F, D})(leaves::Vararg{Any, L}) where {F, D, L}
    places = Iterators.Stateful(1:L)
    leaf() = :(leaves[$(popfirst!(places))])
    function rebuild(@nospecialize(T))
        Base.issingletontype(T) && return T.instance
        T === Bool && return :($(leaf()) != 0)
        T <: Integer && return :($(leaf()) % $T)
        is_leaf(T) && return leaf()
        return Expr(:new, T, map(rebuild, fieldtypes(T))...)
    end
    # An argument that is a constant is passed on, as its value.
    arguments = Any[is_constant_type(T) ? leaf() : rebuild(T) for T in D.parameters]
    return quote
        Base.@_inline_meta
        k.f($(arguments...))
    end
end

"""
    flat_arguments(f, args) -> (f, args)

The call of the tile kernel `f` with `args` as one whose arguments are arrays,
numbers and constants: the same if they are, or else one of
[`RebuiltArguments`](@ref) with the leaves of the arguments.
"""
function flat_arguments(f, args::Tuple)
    any(is_struct_argument, args) || return f, args
    leaves, types = Any[], Any[]
    for (i, a) in enumerate(args)
        if !is_struct_argument(a)
            push!(leaves, a)
            push!(types, kernel_argtype(a))
            continue
        end
        arrays = NPUArray[]
        adapted = adapt(TileAdaptor(arrays), a)
        push!(types, Core.Typeof(adapted))
        push_leaves!(leaves, arrays, adapted, () -> "argument $i of the tile kernel `$f`, a `$(typeof(a))`", "")
    end
    return RebuiltArguments{Core.Typeof(f), Tuple{types...}}(f), Tuple(leaves)
end

# The leaves of `x`, an argument as a kernel has it, in the order of its
# fields. `path` is where `x` is in the argument that `what` names.
function push_leaves!(leaves::Vector{Any}, arrays::Vector{NPUArray}, x, what, path::String)
    T = typeof(x)
    problem(message) = throw(KernelError(string(what(), isempty(path) ? "" : ": the field `$(lstrip(path, '.'))`", message)))
    if x isa TileArray
        push!(leaves, arrays[x.slot])
    elseif x isa Integer && isbits(x)
        typemin(Int) <= x <= typemax(Int) || problem(": the integer $x is sent to a core as an `Int`, which does not hold it")
        push!(leaves, Int(x))
    elseif x isa Float32
        push!(leaves, x)
    elseif Base.issingletontype(T)
    elseif x isa NPUArray
        problem(
            " is an `NPUArray` that `Adapt.adapt` leaves as it is. Say how the struct around it is adapted: \
            `Adapt.@adapt_structure` with the name of its type, whose fields must be able to hold what a kernel \
            has of an array, a `nt.TileArray`"
        )
    elseif isstructtype(T) && !ismutabletype(T) && !(x isa Type) && fieldcount(T) > 0
        for i in 1:fieldcount(T)
            field = field_path(path, T, i)
            isconcretetype(fieldtype(T, i)) || throw(
                KernelError("$(what()): the field `$(lstrip(field, '.'))` can hold any `$(fieldtype(T, i))`. The type of a field has to be known: make it a type parameter")
            )
            push_leaves!(leaves, arrays, getfield(x, i), what, field)
        end
    else
        problem(
            " is a `$T`, which a core cannot be sent. A struct that a tile kernel takes is made of `NPUArray`s, \
            integers, `Float32` numbers, functions, `nt.Constant`s and structs of those"
        )
    end
    return nothing
end

field_path(path::String, @nospecialize(T), i::Int) = (name = fieldname(T, i); name isa Int ? "$path[$name]" : "$path.$name")

# The names of the leaves of an argument `name` of type `T` in a kernel, in the
# order of `push_leaves!`.
function leaf_names!(names::Vector{String}, @nospecialize(T), name::String)
    if is_leaf(T)
        push!(names, name)
    elseif !Base.issingletontype(T)
        foreach(i -> leaf_names!(names, fieldtype(T, i), field_path(name, T, i)), 1:fieldcount(T))
    end
    return names
end

# The names that the method of the kernel `f` has for its arguments of
# `argtypes`. One of a method's trailing `args...` is `arg` with its position,
# and one that was in a struct has the name of its field.
argument_names(@nospecialize(f), @nospecialize(argtypes)) = method_names(f, argtypes)
function argument_names(f::RebuiltArguments{F, D}, @nospecialize(argtypes)) where {F, D}
    leaves = String[]
    for (T, name) in zip(D.parameters, method_names(f.f, D))
        is_constant_type(T) ? push!(leaves, name) : leaf_names!(leaves, T, name)
    end
    return leaves
end
function method_names(@nospecialize(f), @nospecialize(argtypes))
    types = Any[T <: Constant ? T.parameters[1] : T for T in argtypes.parameters]
    method = which(f, Tuple{types...})
    names = Base.method_argnames(method)[2:end]
    named = length(names) - method.isva
    return String[i <= named ? string(names[i]) : "arg$i" for i in eachindex(types)]
end
