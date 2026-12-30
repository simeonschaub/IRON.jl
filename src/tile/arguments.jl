# Structs as arguments of tile kernels.
#
# A launch has arrays, integers and `Float32` numbers for its kernels, each an
# argument of its own. A struct, a tuple, a `NamedTuple` or a function that
# captures values is taken apart into those on the host, its *leaves*, and the
# kernel is wrapped in a function that puts it together again:
#
#     kernel(y, layer, tiles)  ->  RebuiltArguments(kernel)(y, layer.W, layer.b, layer.scale, tiles)
#
# Inference removes the struct, so the analysis of the indices sees arrays that
# are arguments, as if the kernel had been written with them, and the code of
# the cores is the same.
#
# What a type is on a core, Adapt.jl says: `Adapt.@adapt_structure Layer`, as
# for the kernels of the other back ends.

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
Adapt.adapt_structure(to::TileAdaptor, t::TurnedMatrix{Int8}) = adjoint(adapt(to, parent(t)))

# A matrix in low precision: the array that stores it and its size. What a
# kernel loads of it are chunks, `chunk_rows` elements of storage for `rows`
# rows of `chunk_columns` columns.
function Adapt.adapt_structure(to::TileAdaptor, q::QuantizedMatrix{T}) where {T}
    return QuantizedTileArray{T, band_chunk(T), quantized_state(T, size(q)), 2}(adapt(to, q.data), size(q))
end

band_chunk(::Type{T}) where {T} = (BAND_ROWS, chunk_columns(T, BAND_ROWS), chunk_rows(T, BAND_ROWS))

# What the storage of a `QuantizedMatrix` of `dims` holds past whole chunks.
quantized_state(::Type{T}, dims::Dims{2}) where {T} = (
    dims[1] % BAND_ROWS == 0 ? :whole : end_aligned(T, dims[1]) ? :ended : :padded,
    last(stored_size(T, dims)) == dims[2] ? :whole : :padded,
)

# These hold groups of codes, or superblocks, along the first dimension.
Adapt.adapt_structure(to::TileAdaptor, p::PackedArray{F, N, <:NPUArray}) where {F, N} =
    QuantizedTileArray{Packed{F}, (group_codes(Packed{F}), 1, group_extent(Packed{F})), ntuple(_ -> :whole, N), N}(adapt(to, p.data), size(p))
Adapt.adapt_structure(to::TileAdaptor, mx::MXArray{F, N, <:NPUArray}) where {F, N} =
    QuantizedTileArray{MX{F}, (group_codes(MX{F}), 1, group_extent(MX{F})), ntuple(_ -> :whole, N), N}(adapt(to, mx.data), size(mx))
Adapt.adapt_structure(to::TileAdaptor, b::BFP16Array{Dim, <:NPUArray}) where {Dim} = BFP16TileArray{Dim}(adapt(to, b.data), size(b))

"""
    RebuiltArguments{F, D}(f)

The tile kernel `f` called with the leaves of its arguments, of which it makes
the arguments, of the types in the `Tuple` type `D`, before it calls `f`.
"""
struct RebuiltArguments{F, D <: Tuple} <: Function
    f::F
end

Base.show(io::IO, k::RebuiltArguments) = print(io, latest_string(k.f))
Base.show(io::IO, ::MIME"text/plain", k::RebuiltArguments) = print(io, latest_string(k.f))
Base.nameof(k::RebuiltArguments) = nameof(k.f)

# The function that a kernel was written as.
written_kernel(f) = f
written_kernel(k::RebuiltArguments) = k.f
written_call(k::RebuiltArguments{F, D}, argtypes) where {F, D} = written_call(k.f, D)

# What an argument or a field is on the way to a core: an argument of the
# kernel itself, or a struct of such.
is_leaf(@nospecialize(T)) = T <: TileArray || T <: Integer || T === Float32
is_plain(a) = a isa Union{NPUArray, Int, Float32, Constant, Type} || Base.issingletontype(typeof(a))

# Whether the argument `a` of a launch is taken apart, as an integer of another type than
# `Int` is: it is sent as an `Int` and is of its type in the kernel. A host array and a
# number that no core is sent are errors of `kernel_argtype`.
is_struct_argument(a) = !is_plain(a) && (a isa Integer || a isa Union{PackedArray, MXArray, BFP16Array, TurnedMatrix{Int8}} || !(a isa Union{Number, AbstractArray, AbstractString, Symbol}))

@generated function (k::RebuiltArguments{F, D})(leaves::Vararg{Any, L}) where {F, D, L}
    next = 0
    leaf() = :(leaves[$(next += 1)])
    function rebuild(@nospecialize(T))
        Base.issingletontype(T) && return T.instance
        T <: TileArray && return leaf()
        T === Int && return leaf()
        T === Bool && return :($(leaf()) != 0)
        T <: Integer && return :($(leaf()) % $T)
        T === Float32 && return leaf()
        return Expr(:new, T, map(rebuild, fieldtypes(T))...)
    end
    arguments = Any[]
    for T in D.parameters
        # A constant is passed on as its value.
        push!(arguments, (T <: Constant || isghost(T)) ? leaf() : rebuild(T))
    end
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
    if x isa TileArray
        push!(leaves, arrays[x.slot])
    elseif x isa Integer && isbits(x)
        typemin(Int) <= x <= typemax(Int) || throw(
            KernelError("$(what())$(field_name(path)): the integer $x is sent to a core as an `Int`, which does not hold it")
        )
        push!(leaves, Int(x))
    elseif x isa Float32
        push!(leaves, x)
    elseif Base.issingletontype(T)
    elseif x isa NPUArray
        throw(
            KernelError(
                "$(what())$(field_name(path)) is an `NPUArray` that `Adapt.adapt` leaves as it is. Say how the struct \
                around it is adapted: `Adapt.@adapt_structure` with the name of its type, whose fields must be able to \
                hold what a kernel has of an array, a `nt.TileArray`"
            )
        )
    elseif isstructtype(T) && !ismutabletype(T) && !(x isa Type) && fieldcount(T) > 0
        for i in 1:fieldcount(T)
            name = fieldname(T, i)
            push_leaves!(leaves, arrays, getfield(x, i), what, name isa Int ? "$path[$name]" : "$path.$name")
        end
    else
        throw(
            KernelError(
                "$(what())$(field_name(path)) is a `$T`, which a core cannot be sent. A struct that a tile kernel takes \
                is made of `NPUArray`s, integers, `Float32` numbers, functions, `nt.Constant`s and structs of those"
            )
        )
    end
    return nothing
end
field_name(path::String) = isempty(path) ? "" : ": the field `$(lstrip(path, '.'))`"

# The names of the leaves of an argument `name` of type `T` in a kernel, in the
# order of `push_leaves!`.
function leaf_names!(names::Vector{String}, @nospecialize(T), name::String)
    if is_leaf(T)
        push!(names, name)
    elseif !Base.issingletontype(T)
        for i in 1:fieldcount(T)
            field = fieldname(T, i)
            leaf_names!(names, fieldtype(T, i), field isa Int ? "$name[$field]" : "$name.$field")
        end
    end
    return names
end
