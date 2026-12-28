# `@fuse` as a pass over typed code.
#
# A fused function is inferred with an interpreter of its own
# (`FusedInterpreter`), under whose overlays an operation on `NPUArray`s and a
# broadcast over them are calls of `fuse_value`: they mean what they mean on
# the host, a new array with the result, and `fuse_store!` is `.=`. The pass
#
#   - makes every such call a stage with the expression it computes
#     (`mark_stages!`);
#   - puts a stage whose array nothing else uses into the stage that uses it,
#     where that changes no value (`join_stages!`);
#   - gives a result that never leaves the function an array that is kept
#     between calls (`keep_arrays!`);
#   - checks that all other code computes sizes, integers and numbers only
#     and has no effects (`program_problems!`);
#   - replaces every stage by a call that writes it to the list of the task
#     (`lower_stages!`, `record_stage!`), and makes an opaque closure of the
#     result (`program_closure`).
#
# What a list of stages runs as is not decided here: see `src/fuse/stages.jl`.
#
#     compile_fused(f, argtypes)        once per argument types
#     ready_launches(stages)            once per list
#     run_code(code, f, args)           every call

# --- the front end ---------------------------------------------------------------------------

const PROGRAM_RESULT = Ref{Any}(nothing)

# The new array of `T` and `N` dimensions that the expression `x` computes, and
# the store of `x` into `dest`. Only inference sees these: the pass replaces
# every call of them.
@noinline fuse_value(x, ::Type{T}, ::Val{N}) where {T, N} = PROGRAM_RESULT[]::NPUArray{T, N}
@noinline fuse_store!(dest::NPUArray, x) = (PROGRAM_RESULT[]; dest)

"""
    IRON.Lazy(f, args)

In the typed code of a fused function, the result of `f(args...)` that is not
computed yet: `lazy_call(f, args...)` makes the [`IRON.Operation`](@ref) of it
when a stage is planned, with the checks of its constructor.
"""
struct Lazy{F, A <: Tuple}
    f::F
    args::A
end

"""
    IRON.Keyworded{F}()

In a [`IRON.Lazy`](@ref), the function of type `F` called with keyword
arguments, which are the first of the arguments, as a `NamedTuple`.
"""
struct Keyworded{F} end
@inline keyworded(f::F, keywords::NamedTuple, args::Vararg{Any, N}) where {F, N} = Lazy(Keyworded{Core.Typeof(f)}(), (keywords, args...))

# The function that a `Lazy` of the function type `F` calls.
lazy_function(@nospecialize(F)) = F <: Keyworded ? lazy_function(F.parameters[1]) : F <: Type ? F.parameters[1] : F.instance
# Whether it is a function of an operation that runs in the cores of the
# operation (see `fuses`), and no operation itself.
function fuses_lazily(followed::Vector{Any}, @nospecialize(F))
    f = lazy_function(F)
    follows!(followed, fuses, Tuple{Core.Typeof(f)})
    return fuses(f)
end

# Note in `followed` a call whose method the pass went by, as function and types
# of the arguments: the code it makes is right for as long as those methods
# are what they were (see `still_right`).
function follows!(followed::Vector{Any}, @nospecialize(f), @nospecialize(types::Type{<:Tuple}))
    push!(followed, (f, types))
    return nothing
end

@inline value_of(x::Operation{T, N}) where {T, N} = fuse_value(x, T, Val(N))
@inline value_of(bc::Broadcast.Broadcasted{<:Broadcast.AbstractArrayStyle{N}}) where {N} =
    fuse_value(bc, Broadcast.combine_eltypes(bc.f, bc.args), Val(N))

Base.Experimental.@overlay FusedMethodTable @inline Broadcast.materialize(
    bc::Broadcast.Broadcasted{<:Union{NPUArrayStyle, OperationStyle}},
) = value_of(bc)
Base.Experimental.@overlay FusedMethodTable @inline Broadcast.materialize!(dest::NPUArray, bc::Broadcast.Broadcasted{<:Any}) =
    fuse_store!(dest, bc)
Base.Experimental.@overlay FusedMethodTable @inline Base.copy(op::Operation) = value_of(op)
Base.Experimental.@overlay FusedMethodTable @inline Base.copyto!(dest::NPUArray, op::Operation) = fuse_store!(dest, op)

# The functions of an operation that its cores compute with it (see
# `IRON.computes`), of the array that holds its result or of the operation itself.
const Computed{T, N} = Union{NPUArray{T, N}, Operation{T, N}}
@inline column_value(f::F, x::Computed{T, 2}, dims) where {F, T} =
    dims == 1 ? fuse_value(keyworded(f, (; dims = 1), x), T, Val(2)) : other_dims(f, x)::NPUArray{T, 2}
# A function of whole columns with `dims` that are not the constant 1.
@noinline other_dims(f, x) = PROGRAM_RESULT[]
Base.Experimental.@overlay FusedMethodTable @inline Base.sum(x::Computed{<:Any, 2}; dims = :) = column_value(sum, x, dims)
Base.Experimental.@overlay FusedMethodTable @inline Base.maximum(x::Computed{<:Any, 2}; dims = :) = column_value(maximum, x, dims)
Base.Experimental.@overlay FusedMethodTable @inline layernorm(x::Computed{T, 2}; eps::Real = 1.0f-5) where {T <: AbstractFloat} =
    fuse_value(keyworded(layernorm, (; eps = Float32(eps)), x), T, Val(2))

# What a fused function may not do: read what the NPU computes.
@noinline program_reads(a) = PROGRAM_RESULT[]
Base.Experimental.@overlay FusedMethodTable @inline Base.Array(a::NPUArray{T, N}) where {T, N} = program_reads(a)::Array{T, N}
Base.Experimental.@overlay FusedMethodTable @inline Base.getindex(a::NPUArray{T}, i...) where {T} = program_reads(a)::T
Base.Experimental.@overlay FusedMethodTable @inline Base.collect(a::NPUArray{T, N}) where {T, N} = program_reads(a)::Array{T, N}
# Nor run what was collected or wait for the NPU, which every access from the
# host does first. Without these, inference would go on into the code that
# plans and builds launches.
@noinline program_runs() = PROGRAM_RESULT[]
Base.Experimental.@overlay FusedMethodTable @inline check_host_access() = (program_runs(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline synchronize() = (program_runs(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline synchronize(a) = (program_runs(); a)
Base.Experimental.@overlay FusedMethodTable @inline host_sync!(a; write::Bool = false) = (program_runs(); nothing)
# Nor print its launches or make or enter a shared design: those are for the
# function that calls the fused one, and their code is that of the planner.
@noinline program_plans() = PROGRAM_RESULT[]
Base.Experimental.@overlay FusedMethodTable @inline device_code_npu(f; io::IO = stdout) = (program_plans(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline SharedDesign(f, base::Union{Nothing, SharedDesign} = nothing; compiling = missing) =
    program_plans()::SharedDesign
Base.Experimental.@overlay FusedMethodTable @inline shared(f, design::SharedDesign; strict::Bool = false) = (program_plans(); f())
# Nor launch tile kernels or print them: a launch of `@npu` is one of its own,
# and its code is that of the compiler of tile kernels.
@noinline program_tiles() = PROGRAM_RESULT[]
Base.Experimental.@overlay FusedMethodTable @inline npu_call(f, args::Tuple; grid = nothing, design = nothing) = (program_tiles(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline stage_call(f, args::Tuple; grid = nothing) = (program_tiles(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline report_call(
    f, args::Tuple; io::IO = stdout, grid = nothing, design = nothing, program::Bool = false,
) = (program_tiles(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline structured_call(f, args::Tuple; io::IO = stdout, grid = nothing, design = nothing) =
    (program_tiles(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline mlir_call(f, args::Tuple; io::IO = stdout, grid = nothing, design = nothing) =
    (program_tiles(); nothing)
Base.Experimental.@overlay FusedMethodTable @inline NPUTile.design(programs...) = program_tiles()::CompiledTileDesign
# Nor compute with an array of the host and one of the NPU: without this,
# the product would be the generic one of the host, element by element.
@noinline mixed_arrays(a, b) = PROGRAM_RESULT[]
# The third method is for a product of arrays of the NPU that is no stage, as
# of a matrix and a vector, and keeps the first two from being ambiguous.
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(a::AbstractVecOrMat{<:Number}, b::NPUArray{T, N}) where {T, N} =
    mixed_arrays(a, b)::NPUArray{T, N}
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(a::NPUArray{T, N}, b::AbstractVecOrMat{<:Number}) where {T, N} =
    mixed_arrays(b, a)::NPUArray{T, N}
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(a::NPUArray{T, N}, b::NPUArray) where {T, N} =
    mixed_arrays(a, b)::NPUArray{T, N}
# A product of three factors or more, which Julia multiplies in the order it
# finds cheapest: under `@fuse` a product has two, as what the product in
# between is stored as is for the code to say.
@noinline several_factors(a, b, c) = PROGRAM_RESULT[]
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(
    a::NPUArray{<:Any, 2}, b::NPUArray{<:Any, 2}, c::NPUArray{<:Any, N}, rest::NPUArray...,
) where {N} = several_factors(a, b, c)::NPUArray{Float32, N}
# Another array on the buffer of `a`: nothing is read or computed.
Base.Experimental.@overlay FusedMethodTable @inline Base.reshape(a::NPUArray{T}, dims::Dims{N}) where {T, N} =
    reshaped(a, dims)
@noinline function reshaped(a::NPUArray{T}, dims::Dims{N}) where {T, N}
    data = getfield(a, :data)
    prod(dims) == length(data) || throw(
        DimensionMismatch("an array of size $(size(data)) cannot be reshaped to $dims")
    )
    return NPUArray{T, N}(getfield(a, :shared), reshape(data, dims), getfield(a, :host))
end
# An array made of one of the host, and a new one, are code of the host that
# runs when the list of stages is made: the stages take them as they take
# the arguments.
Base.Experimental.@overlay FusedMethodTable @inline NPUArray(A::Array{T, N}) where {T, N} = uploaded(A)
# What `NPUArray(A)` does, written out: called here, it would be this method again.
@noinline function uploaded(A::Array{T, N}) where {T, N}
    a = fresh_array(SCOPE[], T, size(A))
    copyto!(getfield(a, :data), A)
    host_wrote!(a)
    return a::NPUArray{T, N}
end
Base.Experimental.@overlay FusedMethodTable @inline (::Type{NPUArray{T}})(::UndefInitializer, dims::Dims{N}) where {T, N} = new_array(T, dims)
@noinline new_array(::Type{T}, dims::Dims{N}) where {T, N} = fresh_array(SCOPE[], T, dims)::NPUArray{T, N}

Base.Experimental.@overlay FusedMethodTable @inline Base.size(a::NPUArray) = size(getfield(a, :data))
Base.Experimental.@overlay FusedMethodTable @inline Base.size(a::NPUArray, d::Integer) = size(getfield(a, :data), d)


# --- expressions -------------------------------------------------------------------------------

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

# --- what the compiled code calls ---------------------------------------------------------------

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

# --- the pass ----------------------------------------------------------------------------------

const IRON_SOURCE = dirname(@__DIR__)
const IRON_EXTENSIONS = joinpath(dirname(IRON_SOURCE), "ext")

# The line of the fused function that `op` is on: the outermost frame that is
# code of the user's, and after it those of the functions it was inlined from.
# Code of a fused function that this one calls has no frames: its line is that
# of the code before it.
function program_line(ir::RegionIR.IR, op::RegionIR.Op)
    ir.ext isa RegionIR.JuliaInfo || return "an unknown line"
    lines = user_lines(ir, op)
    if isempty(lines)
        passed = false
        RegionIR.walk(ir) do other
            passed |= other == op
            before = passed ? String[] : user_lines(ir, other)
            isempty(before) || (lines = before[1:1])
            return nothing
        end
    end
    isempty(lines) && return "an unknown line"
    return length(lines) == 1 ? only(lines) : string(first(lines), " (in the function called there, at ", join(lines[2:end], ", "), ")")
end
# The file and line of the definition of the function that the code of `op`
# was inlined from, as its location names it, or nothing.
function inlined_definition(ir::RegionIR.IR, op::RegionIR.Op)
    info = RegionIR.julia_info(ir).debuginfo
    location = RegionIR.location(ir, op)
    (info === nothing || length(location) < 2) && return ()
    edge = Int(location[2])
    0 < edge <= length(info.edges) || return ()
    def = info.edges[edge].def
    def isa Core.MethodInstance && (def = def.def)
    def isa Method || return ()
    return ((string(def.file), Int(def.line)),)
end
function user_lines(ir::RegionIR.IR, op::RegionIR.Op)
    lines = String[]
    function add!(file::String, number::Integer)
        (number <= 0 || startswith(file, IRON_SOURCE) || startswith(file, IRON_EXTENSIONS) || !isabspath(file) || occursin("/share/julia/", file)) && return
        line = string(file, ":", number)
        (isempty(lines) || last(lines) != line) && push!(lines, line)
        return
    end
    frames = RegionIR.source_location(ir, op)
    for frame in frames
        add!(string(frame.file), frame.line)
    end
    # Julia gives no frames for some code that is inlined around calls
    # without types: the line is then that of the definition of the function
    # that the code is from.
    isempty(frames) && foreach(((file, number),) -> add!(file, number), inlined_definition(ir, op))
    return lines
end

# The line of an operation in a message: looked for when the message is
# made, as that reads the source locations of the code before it, and the
# code of a fused function may be long.
struct OpLine
    ir::RegionIR.IR
    op::RegionIR.Op
end
Base.print(io::IO, l::OpLine) = print(io, program_line(l.ir, l.op))

struct ProgramError <: Exception
    msg::String
end
Base.showerror(io::IO, e::ProgramError) = print(io, "IRON: ", e.msg)

# The expression of a stage while a pass works on it, with operands of the IR
# as its leaves: `(:bc, F, children)`, `(:lz, F, children)`,
# `(:op, T, children)`, `(:ref, child)`, `(:lit, value)`, `(:leaf, operand)`.
# The operations in it are counted, the same one twice as one.
operations(tree) = length(operations!(Any[], tree))
function operations!(found::Vector{Any}, tree)
    kind = tree[1]
    if kind === :op || kind === :lz
        any(isequal(tree), found) || push!(found, tree)
    elseif kind === :bc || kind === :fz
        foreach(c -> operations!(found, c), tree[3])
    elseif kind === :ref
        operations!(found, tree[2])
    end
    return found
end

# The type of the operation that `tree` is, or `nothing`: an operation, a call
# that makes one of leaves, whose types `leaf_type` gives, or a sum of
# operations, which is of the type of its first term.
function tree_operation(followed::Vector{Any}, tree, leaf_type)
    tree[1] === :op && return tree[2]
    (tree[1] === :lz && !(tree[2] <: Keyworded)) || return nothing
    f = lazy_function(tree[2])
    first_term = f === (+) ? tree_operation(followed, tree[3][1], leaf_type) : nothing
    first_term === nothing || return first_term
    types = Any[]
    for c in tree[3]
        c[1] in (:leaf, :lit) || return nothing
        push!(types, c[1] === :leaf ? leaf_type(c[2]) : Core.Typeof(c[2]))
    end
    follows!(followed, lazy_call, Tuple{Core.Typeof(f), types...})
    T = Base.promote_op(lazy_call, Core.Typeof(f), types...)
    return (isconcretetype(T) && T <: Operation) ? T : nothing
end

# `tree` with the operations that a broadcast `+` adds made one operation,
# where the first takes the others (see `adds`).
function add_operations(followed::Vector{Any}, tree, leaf_type)
    kind = tree[1]
    kind === :ref && return (:ref, add_operations(followed, tree[2], leaf_type))
    (kind === :bc || kind === :fz) || return tree
    children = Any[add_operations(followed, c, leaf_type) for c in tree[3]]
    if kind === :bc && tree[2] === typeof(+)
        i = findfirst(c -> tree_operation(followed, c, leaf_type) !== nothing, children)
        added = false
        j = i === nothing ? length(children) + 1 : i + 1
        while j <= length(children)
            B = tree_operation(followed, children[j], leaf_type)
            A = tree_operation(followed, children[i], leaf_type)
            B === nothing || follows!(followed, adds, Tuple{Type{A}, Type{B}})
            if B !== nothing && !isequal(children[i], children[j]) && adds(A, B)
                children[i] = (:lz, typeof(+), Any[children[i], children[j]])
                deleteat!(children, j)
                added = true
            else
                j += 1
            end
        end
        (added && length(children) == 1) && return children[1]
    end
    return (kind, tree[2], children)
end

# The leaves of `tree` that a function of the elements takes.
function function_leaves!(found::Vector{Any}, tree)
    kind = tree[1]
    if kind === :leaf
        any(o -> o === tree[2], found) || push!(found, tree[2])
    elseif kind === :bc || kind === :fz
        foreach(c -> function_leaves!(found, c), tree[3])
    end
    return found
end

is_literal(@nospecialize(c)) = c isa Type || c isa Symbol || (isbits(c) && !(c isa Ptr))

# Whether `T` is an array of numbers of the host, or one around such an
# array, as its adjoint or a view of it.
host_array(@nospecialize(T)) = T <: Array{<:Number} ||
    (T <: AbstractArray{<:Number} && isconcretetype(T) && !ismutabletype(T) && any(i -> host_array(fieldtype(T, i)), 1:fieldcount(T)))

# The expression that the operand `o` of a mark is.
function expression_tree(followed::Vector{Any}, ir::RegionIR.IR, o, problems::Vector{String}, line::String)
    if !(o isa RegionIR.Value)
        c = constant_operand(ir, o)
        host_array(typeof(c)) && push!(problems, "the expression at $line holds an array of the host, a $(latest_string(typeof(c))): $WRAP_ARRAY")
        return is_literal(c) ? (:lit, c) : (:leaf, o)
    end
    T = RegionIR.type(ir, o)
    host_array(T) && push!(problems, "the expression at $line holds an array of the host, a $(latest_string(T)): $WRAP_ARRAY")
    op = RegionIR.defining_op(ir, o)
    if op !== nothing && RegionIR.kind(ir, op) == k"julia.new"
        fields = collect(Any, RegionIR.operands(ir, op))[2:end]
        children(os) = Any[expression_tree(followed, ir, c, problems, line) for c in os]
        if T <: Broadcast.Broadcasted || T <: Lazy
            f = constant_operand(ir, fields[T <: Lazy ? 1 : 2])
            F = Core.Typeof(f)
            # A function that is no constant has `nothing` in its place.
            (f !== nothing && (f isa Type || Base.issingletontype(F))) || push!(
                problems, "the function of the expression at $line is not a constant: a core cannot be passed a function that holds values"
            )
            args = tuple_elements(ir, fields[T <: Lazy ? 2 : 3])
            args === nothing && (push!(problems, "the arguments of the expression at $line are not known"); args = Any[])
            return (T <: Lazy ? (fuses_lazily(followed, F) ? :fz : :lz) : :bc, F, children(args))
        elseif T <: Operation
            return (:op, T, children(fields))
        elseif T <: Base.RefValue
            return (:ref, expression_tree(followed, ir, fields[1], problems, line))
        end
    end
    return (:leaf, o)
end

# The tree of the expression `T` of a stage whose leaves are `leaves`.
function site_tree(@nospecialize(T), leaves::Vector{Any})
    T <: Leaf && return (:leaf, leaves[T.parameters[1]])
    T <: Lit && return (:lit, T.parameters[1])
    T <: Rf && return (:ref, site_tree(T.parameters[1], leaves))
    F, A = T.parameters
    return (T <: Bc ? :bc : T <: Lz ? :lz : T <: Fz ? :fz : :op, F, Any[site_tree(C, leaves) for C in A.parameters])
end

# The elements of the tuple that the operand `o` is.
function tuple_elements(ir::RegionIR.IR, o)
    if !(o isa RegionIR.Value)
        c = constant_operand(ir, o)
        return c isa Tuple ? Any[RegionIR.Literal(x) for x in c] : nothing
    end
    op = RegionIR.defining_op(ir, o)
    (op !== nothing && called(ir, op) === Core.tuple) || return nothing
    return collect(Any, RegionIR.operands(ir, op, :args))
end

# The tree with its leaves numbered, as a type, and the leaves.
function tree_type!(leaves::Vector{Any}, tree)
    kind = tree[1]
    kind === :lit && return Lit{tree[2]}
    kind === :ref && return Rf{tree_type!(leaves, tree[2])}
    if kind === :leaf
        return Leaf{place!(leaves, tree[2])}
    end
    children = Tuple{Any[tree_type!(leaves, c) for c in tree[3]]...}
    return kind === :bc ? Bc{tree[2], children} : kind === :lz ? Lz{tree[2], children} :
        kind === :fz ? Fz{tree[2], children} : Op{tree[2], children}
end

# Whether everything that uses the array `v` is a stage or reads its size: it
# does not leave the function. A stage that stores into it gives it on.
function stays_inside(ir::RegionIR.IR, v::RegionIR.Value)
    for user in RegionIR.users(ir, v)
        if is_stage(ir, user)
            into = RegionIR.attributes(ir, user).into && first(RegionIR.operands(ir, user)) == v
            (into && !stays_inside(ir, RegionIR.result(ir, user))) && return false
        elseif !is_size_read(ir, user)
            return false
        end
    end
    return true
end

# Whether `op` reads the field `data` of an array for its size only.
function is_size_read(ir::RegionIR.IR, op::RegionIR.Op)
    called(ir, op) === Core.getfield || return false
    args = collect(Any, RegionIR.operands(ir, op, :args))
    (length(args) >= 2 && constant_operand(ir, args[2]) === :data) || return false
    return all(RegionIR.users(ir, RegionIR.result(ir, op))) do user
        called(ir, user) === Core.getfield && constant_operand(ir, collect(Any, RegionIR.operands(ir, user, :args))[2]) === :size
    end
end

const PURE_BUILTINS = (
    Core.getfield, Core.tuple, Core.ifelse, Core.:(===), Core.isa, Core.typeof, Core.sizeof, Core.nfields,
    Core.memoryrefnew, Core.memoryrefget, Core.typeassert, Core.throw, Core.isdefined, Core.apply_type,
)

# Whether `region` only throws: every way through it ends at a call that
# never returns, so its code is that of an error message. A region that
# returns, or that goes on after it, is ordinary code.
function throws(ir::RegionIR.IR, region::RegionIR.Region)
    for op in RegionIR.ops(ir, region)
        if is_call(ir, op)
            results = RegionIR.results(ir, op)
            length(results) == 1 && RegionIR.type(ir, results[1]) === Union{} && return true
        elseif RegionIR.kind(ir, op) in (k"core.if", k"core.block")
            inner = RegionIR.regions(ir, op)
            !isempty(inner) && all(r -> throws(ir, r), inner) && return true
        end
    end
    return false
end

# The types of the operand `o`, and of the arguments of the call `op`.
operand_type(ir::RegionIR.IR, o) = o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(constant_operand(ir, o))
argument_types(ir::RegionIR.IR, op::RegionIR.Op) = Any[operand_type(ir, o) for o in RegionIR.operands(ir, op, :args)]

# Whether `op` is a call of host code that stays in a fused function: of a
# method that was not inlined and that neither takes nor returns arrays of
# the NPU.
function is_host_call(ir::RegionIR.IR, op::RegionIR.Op)
    RegionIR.kind(ir, op) == k"julia.invoke" || return false
    f = called(ir, op)
    (f === nothing || f isa Core.Builtin || f isa Core.IntrinsicFunction || any(g -> g === f, PASS_FUNCTIONS)) && return false
    given = Any[argument_types(ir, op)..., (RegionIR.type(ir, r) for r in RegionIR.results(ir, op))...]
    return !any(T -> concerns_arrays(T, 0), given)
end

# Whether the host call `op` has effects, as Julia's own inference of the
# method says: it may write an array or a global, print, start a task or call
# a function that is known only when it runs, or it reads memory that such a
# call may write (a `Ref`, a global array). Only a call that computes its
# result from its arguments alone has none, and only such a call may be in a
# fused function.
function has_effects(followed::Vector{Any}, ir::RegionIR.IR, op::RegionIR.Op)
    f, types = called(ir, op), Tuple{argument_types(ir, op)...}
    follows!(followed, f, types)
    effects = Base.infer_effects(f, types)
    return !(CC.is_effect_free(effects) && (CC.is_consistent(effects) || CC.is_inaccessiblememonly(effects)))
end

# The functions that the pass puts into the code or leaves there as they are.
const PASS_FUNCTIONS = (
    fuse_value, fuse_store!, program_reads, program_runs, program_plans, program_tiles, other_dims, mixed_arrays, several_factors, reshaped, uploaded, new_array, site_value!, site_store!,
    split_value!, whole_value!, joined_store!,
)

# A call of host code that stays in a fused function, one that was not
# inlined and takes no arrays, computes its result from its arguments alone:
# a call with effects is a problem that names the line. So is one whose code
# reads an array of the NPU: the pass infers a fused function with its own
# methods for those, and the call runs the methods of the host, which return
# another type.
function host_call_problem!(problems::Vector{String}, followed::Vector{Any}, ir::RegionIR.IR, op::RegionIR.Op, line::OpLine)
    is_host_call(ir, op) || return problems
    f, types = called(ir, op), argument_types(ir, op)
    results = RegionIR.results(ir, op)
    length(results) == 1 || return problems
    T = RegionIR.type(ir, results[1])
    # A call that never returns is on the way to an error.
    T === Union{} && return problems
    native = Base.infer_return_type(f, Tuple{types...})
    if !(native <: T)
        push!(
            problems, "the call of `$(latest_string(f))` at $line returns a $(latest_string(native)) when it runs, and under `@fuse`, where reading an \
            array of the NPU is not allowed, its code has the type $(latest_string(T)): it reads or indexes an array of the NPU, or \
            calls a function that means something else for one. Do that outside of the fused function"
        )
    elseif has_effects(followed, ir, op)
        push!(
            problems, "the call of `$(latest_string(f))` at $line has effects: it may print, change memory of the host, read \
            memory that changes, start a task, or call a function that is known only when it runs. A function \
            under `@fuse` holds stages and code that computes with sizes, integers and numbers and changes \
            nothing. Call `$(latest_string(f))` before or after the fused function, in the function that calls it"
        )
    end
    return problems
end

# What to do about a call that the types do not give, next to stages.
const UNTYPED = "a fused function needs concrete types"
const TYPED_PART = "Take `@fuse` off this function, and put it on functions that hold the stages and are called with \
    the values: where they are called, their types are known"

# A call whose method the types `types` of its arguments do not give, of the
# function `f` if that is known, for a message. A fused function that is
# called has its name, not that of the function that stands for the call.
function untyped_call(@nospecialize(f), types::Vector{Any}, line)
    if f === inlined_call && !isempty(types)
        return "the call of $(fused_title(types[1])) at $line has arguments of the types ($(join(map(latest_string, types[2:end]), ", "))), which do not give its stages"
    elseif f === nothing
        return "the call at $line is of a function that the types of the arguments do not give"
    end
    name = f isa Function && startswith(string(nameof(f)), "#") ? "a function without a name" : "`$(latest_string(f))`"
    return "the call of $name at $line has arguments of the types ($(join(map(latest_string, types), ", "))), which do not give the method"
end

# What keeps the code of `region` from being a fused function, as messages.
# Code that ends by throwing (`thrown`) makes the message of an error from
# values of any type, with calls that are known only when it runs: it may do
# that, and like all other code it may not read an array of the NPU.
function program_problems!(problems::Vector{String}, followed::Vector{Any}, ir::RegionIR.IR, region::RegionIR.Region, thrown::Bool = false)
    thrown |= throws(ir, region)
    for op in RegionIR.ops(ir, region)
        line = OpLine(ir, op)
        if is_call(ir, op)
            f = called(ir, op)
            args = collect(Any, RegionIR.operands(ir, op, :args))
            type(o) = o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(constant_operand(ir, o))
            if f === reshaped || f === uploaded || f === new_array || f isa Core.IntrinsicFunction
            elseif f === other_dims || f === mixed_arrays || f === several_factors
                # Said by `dims_problems!`, before what follows from it.
            elseif f === program_reads || (f === Core.getfield && type(args[1]) <: NPUArray && !is_size_read(ir, op))
                push!(
                    problems, "the code at $line reads the contents of an array: a fused function computes with sizes, \
                    integers and numbers only, and its launches are fixed before the NPU has computed. Read the array \
                    after the fused function has returned, in the function that calls it"
                )
            elseif f === program_runs
                push!(
                    problems, "the code at $line reads or writes an array on the host, or waits for the NPU: a fused \
                    function computes with sizes, integers and numbers only, and its launches are fixed before the NPU \
                    has computed. End the fused function before it, and call another after it"
                )
            elseif f === program_plans
                push!(
                    problems, "the code at $line prints the launches of an expression (`@device_code_npu`), or makes or \
                    enters a shared design (`IRON.SharedDesign`, `IRON.shared`): a fused function is one list of \
                    stages, and those are for the code around it. Do that in the function that calls the fused one, \
                    with the call inside"
                )
            elseif f === program_tiles
                push!(
                    problems, "the code at $line launches a tile kernel (`@npu`), makes a design of tile kernels \
                    (`nt.design`) or prints one (`@device_code_tiles` and the like): a fused function is one list of \
                    stages, and a launch of tile kernels is one of its own. Do that in the function that calls the \
                    fused one, before or after the call"
                )
            elseif f in PURE_BUILTINS || thrown
            elseif f === nothing || (RegionIR.kind(ir, op) == k"julia.call" && !(f isa Core.Builtin))
                push!(problems, "$(untyped_call(f, Any[type(a) for a in args], line)): $UNTYPED. $TYPED_PART")
            else
                # A call that was not inlined and has nothing to do with arrays
                # is code of the host, which runs at every call of the fused
                # function.
                results = RegionIR.results(ir, op)
                given = Any[map(type, args)..., (RegionIR.type(ir, r) for r in results)...]
                if f === Core.getglobal
                    name = join((string(constant_operand(ir, a)) for a in args[1:min(2, end)] if !(a isa RegionIR.Value)), ".")
                    push!(
                        problems, "the code at $line reads the global variable `$name` when the function runs: a global \
                        variable that is no constant may change at any time, and so may what a `const` global holds \
                        that can be changed, as a `Ref`. Pass the value to the fused function as an argument, or \
                        declare a number `const`"
                    )
                elseif isdefined(Core, :memorynew) && f === Core.memorynew
                    push!(
                        problems, "the code at $line makes an array of the host (as `zeros`, `Array{T}(undef, n)`, `similar`, \
                        `collect` or a comprehension do), which a fused function cannot do: it holds stages, and arithmetic \
                        on sizes, integers and numbers. Make the array before the call and pass it as an argument"
                    )
                elseif f isa Core.Builtin
                    (length(results) == 1 && RegionIR.type(ir, results[1]) === Union{}) || push!(
                        problems, "the call of `$(latest_string(f))` at $line is neither a stage nor arithmetic on sizes, integers and numbers"
                    )
                elseif any(T -> concerns_arrays(T, 0), given)
                    push!(
                        problems, "the call of `$(latest_string(f))` at $line takes or returns arrays of the NPU and is not a stage: the \
                        pass cannot see what it does with them (a function declared `@noinline`, or one that recurs)"
                    )
                else
                    host_call_problem!(problems, followed, ir, op, line)
                end
            end
        elseif is_stage(ir, op)
        elseif RegionIR.kind(ir, op) == k"julia.foreigncall" && !thrown
            push!(
                problems, "the code at $line calls C, as starting a task, taking the time and printing do: a fused \
                function computes with sizes, integers and numbers only. Do that before or after the fused \
                function, in the function that calls it"
            )
        end
        foreach(sub -> program_problems!(problems, followed, ir, sub, thrown), RegionIR.regions(ir, op))
    end
    return problems
end

# The first of `problems` for every line of the fused function.
function first_of_lines(problems::Vector{String})
    seen = Set{String}()
    return filter(problems) do p
        m = match(r" at (/\S+:\d+)", p)
        key = m === nothing ? p : String(m[1])
        key in seen ? false : (push!(seen, key); true)
    end
end

# The name of the function that `@fuse` made the function `f` for.
# For a message. A function without a name is said by its place, since the
# name that Julia gives it (`#63`) says nothing. `f` is the function or its type.
function fused_name(@nospecialize(f))
    F = f isa Type ? f : Core.Typeof(f)
    name = string(nameof(F))
    m = match(r"^#(.+?)##\d+", name)
    m === nothing || return "`$(m[1])`"
    startswith(name, "#") || return "`$name`"
    found = Base._methods_by_ftype(Tuple{F, Vararg{Any}}, -1, Base.get_world_counter())
    (found isa Vector && !isempty(found)) || return "an anonymous function"
    method = found[1].method
    return "the anonymous function at $(method.file):$(method.line)"
end
# The same with what it is: "the fused function `f`".
function fused_title(@nospecialize(f))
    name = fused_name(f)
    return startswith(name, "`") ? "the fused function $name" : "$name under `@fuse`"
end

# The entry that is compiled: the fused function `f` with the recorder of the
# task before its arguments. A compiled call of an opaque closure reads its
# arguments wrongly on Julia 1.13 if three or more of them are boxed and none
# is not (JuliaLang/julia#65933, fixed in 1.14). The arguments of `f` are one
# tuple here, which leaves `f` and the recorder as boxed arguments of their
# own, and `pad` is an argument that is never boxed. The call of `f` is
# inlined whatever its size and the types of its arguments: a function that
# takes arrays of the host only and makes them arrays of the NPU has stages
# too.
@inline fused_entry(f::F, r::Recorder, pad::Int, args::Tuple) where {F} = @inline f(map(given_type, args)...)

# A type that is an argument of a fused function, as the compiled code takes
# it: a tuple that holds `BFloat16` has the type `Tuple{DataType}`, which does
# not say which type, and no value has the type `Tuple{Type{BFloat16}}`.
struct TypeArgument{T} end
@inline entry_argument(x) = x
@inline entry_argument(::Type{T}) where {T} = TypeArgument{T}()
@inline given_type(x) = x
@inline given_type(::TypeArgument{T}) where {T} = T

"""
    FusedCode

A fused function compiled for the types of its arguments: `call`, the opaque
closure of the code that the pass made (`nothing` for code of the host only,
which runs as it is written, see `host_code`), the `slots` of arrays it keeps between
calls, its stages as text, and its IR as text: `before` the pass, with every
computed array `marked` as a stage, `after` the stages were joined and the
arrays that are kept were found, and `lowered` to the stores that a call runs.
"""
mutable struct FusedCode
    const call::Any
    # Whether the function has no stage, and calls that the types of its
    # code do not give: it runs as it is written (see `run_untyped`).
    const untyped::Bool
    # The lists of the function: those of the code before, where a method that
    # it calls was defined again (see `compiled_code`).
    program::FusedProgram
    const slots::Int
    # The world age that the code was last found to be right in, and what it
    # was made from: Julia's records of the inferred code of the function and
    # of the calls that the pass went by or put in (see `inferred_code`), and
    # the calls among them that had no method.
    @atomic world::UInt
    const inferred::Vector{Core.CodeInstance}
    const absent::Vector{Any}
    # Whether a record was missing: the code is then made again after any new method.
    const unknown::Bool
    stages::Vector{String}
    before::String
    marked::String
    after::String
    lowered::String
end

# `code` as an opaque closure of its arguments: the one place that makes
# something callable of the IR. A generated function that returns typed IR
# (JuliaLang/julia#65392) could replace it, and would be precompiled.
function program_closure(code::CC.IRCode)
    for i in 1:length(code.stmts)
        stmt = code.stmts[i][:stmt]
        # The host's own code of a method, not that of the kernels' interpreter.
        if Meta.isexpr(stmt, :invoke) && stmt.args[1] isa Core.CodeInstance
            stmt.args[1] = CC.get_ci_mi(stmt.args[1])
            code.stmts[i][:stmt] = stmt
        end
    end
    code.argtypes[1] = Tuple{}
    CC.verify_ir(code)
    return Core.OpaqueClosure(code; do_compile = true)
end

# --- the stage as an operation of the IR ------------------------------------------------------

"""
    npu.fused

A stage of a fused function in its IR: `leaves...` are the arrays and numbers of
its expression, after the array it stores into if `into` is set. The
attribute `of` is the operation and `f` the function of its elements, which
are shown with `\$i` for the leaf `i`; `kept` says that the result is an array
that the function keeps between calls, as no other code sees it, and `joined`
that the stage stores into an array and has the expression of an earlier
stage in it. The result is the array that holds the stage's values.

The passes that join stages and keep arrays work on these operations.
`lower_stages!` turns them into the stores that a call runs.
"""
function register_fused_kind!()
    RegionIR.register_kind!(
        :npu, :fused; operands = [Symbol("leaves...")], results = 1,
        attributes = [:of => ShownOperation, :f => ShownFunction, :into => Bool, :kept => Bool, :joined => Bool],
    )
    return nothing
end

# The two attributes that show a stage. Both hold the whole expression `T`.
struct ShownOperation{T} end
struct ShownFunction{T} end
expression(::ShownOperation{T}) where {T} = T
expression(::ShownFunction{T}) where {T} = T

# The operation in the expression `T`, or `nothing`.
function operation_node(@nospecialize(T))
    (T <: Op || T <: Lz) && return T
    T <: Rf && return operation_node(T.parameters[1])
    (T <: Bc || T <: Fz) || return nothing
    for C in T.parameters[2].parameters
        found = operation_node(C)
        found === nothing || return found
    end
    return nothing
end

# Whether a function of an operation (see `fuses`) is in `T`.
function calls_function(@nospecialize(T))
    T <: Rf && return calls_function(T.parameters[1])
    T <: Fz && return true
    T <: Bc || return false
    return any(calls_function, T.parameters[2].parameters)
end

const INFIX = (:+, :-, :*, :/)
function show_expression(io::IO, @nospecialize(T), inner, nested::Bool = false)
    if T === inner
        print(io, "p")
    elseif T <: Leaf
        print(io, "\$", T.parameters[1])
    elseif T <: Lit
        show(io, T.parameters[1])
    elseif T <: Rf
        show_expression(io, T.parameters[1], inner, nested)
    else
        F, A = T.parameters
        # `Nothing` is in the place of a function that is no constant, which
        # is an error of the fused function (see `expression_tree`).
        name = T <: Op ? nameof(F) : F === Nothing ? :f : nameof(lazy_function(F))
        children = collect(Any, A.parameters)
        keywords = F <: Keyworded ? popfirst!(children) : nothing
        if name in INFIX && length(children) == 2
            nested && print(io, "(")
            show_expression(io, children[1], inner, true)
            print(io, " ", name, " ")
            show_expression(io, children[2], inner, true)
            nested && print(io, ")")
        else
            print(io, name, "(")
            for (i, C) in enumerate(children)
                i > 1 && print(io, ", ")
                show_expression(io, C, inner)
            end
            if keywords !== nothing && keywords <: Lit
                for (i, (k, v)) in enumerate(pairs(keywords.parameters[1]))
                    print(io, i == 1 ? "; " : ", ", k, " = ", repr(v))
                end
            elseif keywords !== nothing
                print(io, "; ")
                show_expression(io, keywords, inner)
                print(io, "...")
            end
            print(io, ")")
        end
    end
    return nothing
end
function Base.show(io::IO, ::ShownOperation{T}) where {T}
    node = operation_node(T)
    return node === nothing ? print(io, "nothing") : show_expression(io, node, nothing)
end
function Base.show(io::IO, ::ShownFunction{T}) where {T}
    node = operation_node(T)
    node === T && return print(io, "identity")
    node === nothing || print(io, "p -> ")
    return show_expression(io, T, node)
end

is_stage(ir::RegionIR.IR, op::RegionIR.Op) = RegionIR.kind(ir, op) == k"npu.fused"
function stage_ops(ir::RegionIR.IR)
    found = RegionIR.Op[]
    RegionIR.walk(op -> is_stage(ir, op) && push!(found, op), ir)
    return found
end
# The expression of the stage `op` as a tree, and the array it stores into.
function stage_parts(ir::RegionIR.IR, op::RegionIR.Op)
    attributes = RegionIR.attributes(ir, op)
    given = collect(Any, RegionIR.operands(ir, op))
    dest = attributes.into ? popfirst!(given) : nothing
    return site_tree(expression(attributes.f), given), dest, attributes
end
function set_stage!(ir::RegionIR.IR, op::RegionIR.Op, tree, dest, kept::Bool, joined::Bool = false)
    leaves = Any[]
    T = tree_type!(leaves, tree)
    dest === nothing || pushfirst!(leaves, dest)
    RegionIR.replace!(
        ir, op, k"npu.fused", leaves...;
        attributes = (; of = ShownOperation{T}(), f = ShownFunction{T}(), into = dest !== nothing, kept, joined),
    )
    return op
end

# The array that holds the result of an operation of the type `O`.
array_of(::Type{<:Operation{T, N}}) where {T, N} = NPUArray{T, N}
# `tree` with the leaf `value` where the function of its elements has the
# expression `part`.
function with_leaf(tree, part, value)
    isequal(tree, part) && return (:leaf, value)
    kind = tree[1]
    kind === :ref && return (:ref, with_leaf(tree[2], part, value))
    (kind === :bc || kind === :fz) && return (kind, tree[2], Any[with_leaf(c, part, value) for c in tree[3]])
    return tree
end

# Every mark of the front end becomes a stage.
function mark_stages!(followed::Vector{Any}, ir::RegionIR.IR, problems::Vector{String})
    found = RegionIR.Op[]
    RegionIR.walk(ir) do op
        called(ir, op) in (fuse_value, fuse_store!) && push!(found, op)
    end
    for op in found
        args = collect(Any, RegionIR.operands(ir, op, :args))
        store = called(ir, op) === fuse_store!
        tree = expression_tree(followed, ir, args[store ? 2 : 1], problems, program_line(ir, op))
        # Operations that one broadcast adds are one operation (see `adds`).
        tree = add_operations(followed, tree, o -> operand_type(ir, o))
        # A stage has one operation: every other of the expression is a stage
        # of its own before it, whose array the expression takes.
        for extra in operations!(Any[], tree)[2:end]
            O = tree_operation(followed, extra, o -> operand_type(ir, o))
            O === nothing && continue
            leaves = Any[]
            T = tree_type!(leaves, extra)
            made = RegionIR.add!(
                RegionIR.Builder(ir, RegionIR.before(op); loc = RegionIR.location(ir, op)), k"npu.fused", leaves...;
                types = (array_of(O),),
                attributes = (; of = ShownOperation{T}(), f = ShownFunction{T}(), into = false, kept = false, joined = false),
            )
            tree = with_leaf(tree, extra, RegionIR.result(ir, made))
        end
        set_stage!(ir, op, tree, store ? args[1] : nothing, false)
    end
    # What made the expressions is not used any more.
    RegionIR.dce!(ir)
    return ir
end

# `tree` with the leaves that `joined` gives an expression for replaced by it,
# where a function of the elements is what is asked of them.
function join_tree(joined, tree)
    kind = tree[1]
    if kind === :leaf
        found = joined(tree[2])
        return found === nothing ? tree : found
    end
    (kind === :bc || kind === :fz) && return (kind, tree[2], Any[join_tree(joined, c) for c in tree[3]])
    return tree
end

"""
    join_stages!(followed, ir)

Make one stage of two where a stage computes an array that one later stage
uses as a function of its elements and nothing else uses: the later stage gets
the expression in place of the array. The result has one operation at most,
which may be a sum of operations where the first takes the others (see
[`IRON.adds`](@ref)).
A join never changes a value, and computes nothing twice: an array that the
later stage also stores into or gives its operation as an operand stays an
array, and so does the result of an operation that the later stage takes
twice, as in `t .* 2 .+ t`, where the operation would be computed for each
(but for an expression with a function of whole columns, whose argument is
computed once).
A stage that stores into an array which its expression then reads does so by
way of another array (see `joined_store!`).
No stage between the two stores into an array that exists, which may be one
that the expression reads. The two run equally often, as all stages of a
function do (see `fixed_problems!`).
"""
function join_stages!(followed::Vector{Any}, ir::RegionIR.IR)
    stages = stage_ops(ir)
    # Where every stage is in the code, and what no join goes across: a store
    # into an array that exists.
    position, stores, count = Dict{RegionIR.Op, Int}(), Int[], 0
    RegionIR.walk(ir) do op
        count += 1
        if is_stage(ir, op)
            position[op] = count
            RegionIR.attributes(ir, op).into && push!(stores, count)
        end
    end
    for later in stages
        RegionIR.isalive(ir, later) || continue
        region = RegionIR.def_region(ir, RegionIR.result(ir, later))
        leaf_type(o) = o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(constant_operand(ir, o))
        # The stage that computes the leaf `o`, if `later` may take its expression.
        function joins(o)
            o isa RegionIR.Value || return nothing
            earlier = RegionIR.defining_op(ir, o)
            (earlier !== nothing && is_stage(ir, earlier) && earlier != later) || return nothing
            RegionIR.attributes(ir, earlier).into && return nothing
            all(==(later), RegionIR.users(ir, o)) || return nothing
            any(i -> position[earlier] < i < position[later], stores) && return nothing
            return earlier
        end
        # Again after every join: a stage that two stages used may then be used
        # by one, as in `x ./ sum(x; dims = 1)`.
        joined = true
        while joined
            joined = false
            tree, dest, attributes = stage_parts(ir, later)
            for o in function_leaves!(Any[], tree)
                earlier = joins(o)
                earlier === nothing && continue
                inner = first(stage_parts(ir, earlier))
                # An operation whose result the stage takes twice would be in
                # its expression twice, and computed twice. With a function of
                # whole columns it is one all the same: the argument of such a
                # function is written once and computed once, as in
                # `x ./ sum(x; dims = 1)`.
                (operations(inner) > 0 && leaf_count(tree, o) > 1 && !has_columns(tree)) && continue
                trial = add_operations(followed, join_tree(x -> x === o ? inner : nothing, tree), leaf_type)
                operations(trial) <= 1 || continue
                # The array stays one where the later stage needs it besides:
                # as an operand of its operation, or to store into.
                left = Any[]
                tree_type!(left, trial)
                (o === dest || any(l -> l === o, left)) && continue
                set_stage!(ir, later, trial, dest, attributes.kept, attributes.joined || dest !== nothing)
                RegionIR.erase!(ir, earlier)
                joined = true
                break
            end
        end
    end
    return ir
end

# Whether `tree` has a function of whole columns (see `fuses`).
function has_columns(tree)
    kind = tree[1]
    kind === :fz && return true
    kind === :ref && return has_columns(tree[2])
    return kind === :bc && any(has_columns, tree[3])
end
# How often the leaf `o` is in the function of `tree`.
function leaf_count(tree, o)
    kind = tree[1]
    kind === :leaf && return Int(tree[2] === o)
    kind === :ref && return leaf_count(tree[2], o)
    (kind === :bc || kind === :fz) || return 0
    return sum(c -> leaf_count(c, o), tree[3]; init = 0)
end

# A function of whole columns whose `dims` are not the constant 1 (see
# `column_value`): with a variable, the code has both ways, and the other
# problems of the line follow from that.
function dims_problems!(problems::Vector{String}, ir::RegionIR.IR)
    RegionIR.walk(ir) do op
        (is_call(ir, op) && called(ir, op) === other_dims) || return
        f = constant_operand(ir, first(RegionIR.operands(ir, op, :args)))
        push!(
            problems, "`$(f === nothing ? "a function of whole columns" : nameof(f))` at $(program_line(ir, op)) has `dims` \
            that are not the constant 1: under `@fuse` the cores compute such a function along the columns, which the \
            code has to say as `dims = 1`, not by a variable"
        )
    end
    return problems
end

const WRAP_ARRAY = "a stage computes with arrays of the NPU and numbers. Make the array one of the NPU before \
    the fused function is called, with `NPUArray(a)`"
function mixed_problems!(problems::Vector{String}, ir::RegionIR.IR)
    RegionIR.walk(ir) do op
        (is_call(ir, op) && called(ir, op) === several_factors) && push!(
            problems, "the product at $(program_line(ir, op)) has three factors or more: under `@fuse` a product has \
            two, and the code says what the product in between is stored as. Write `A * BFloat16.(B * C)` for \
            `A * B * C`"
        )
        (is_call(ir, op) && called(ir, op) === mixed_arrays) || return
        a = first(RegionIR.operands(ir, op, :args))
        type(o) = o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(constant_operand(ir, o))
        T, other = map(type, collect(Any, RegionIR.operands(ir, op, :args))[1:2])
        push!(
            problems, host_array(T) ?
                "the product at $(program_line(ir, op)) is of an array of the host, a $(latest_string(T)), and an array of the NPU: $WRAP_ARRAY" :
                "the product at $(program_line(ir, op)) is of a $(latest_string(T)) and a $(latest_string(other)), which is no stage: a product of arrays \
                of the NPU is one if both are matrices"
        )
    end
    return problems
end

# A variable that is assigned more than once and used by a function defined
# in the fused function is kept in a `Core.Box`, whose contents have no type.
# The typed code may show nothing of the box, only calls without types, so
# the variables are those of the code as it was lowered.
function boxed_variables(@nospecialize(f), @nospecialize(argtypes), world::UInt)
    names = Symbol[]
    m = Base._which(Tuple{Core.Typeof(f), argtypes.parameters...}; world, raise = false)
    m === nothing && return names
    src = Base.uncompressed_ir(m.method)
    is_box(x) = x === Core.Box || (x isa GlobalRef && x.mod === Core && x.name === :Box)
    for stmt in src.code
        (Meta.isexpr(stmt, :(=), 2) && stmt.args[1] isa Core.SlotNumber) || continue
        made = stmt.args[2]
        (made isa Expr && made.head in (:call, :new) && !isempty(made.args) && is_box(made.args[1])) || continue
        push!(names, src.slotnames[stmt.args[1].id])
    end
    return unique!(names)
end
function boxed_problem(names::Vector{Symbol})
    which = length(names) == 1 ? "the variable `$(only(names))` is" : "the variables " * join(("`$n`" for n in names), ", ", " and ") * " are"
    return "$which assigned more than once and used by a function that is defined in the fused function (a \
        closure, a `do` block or a generator): Julia keeps such a variable in a box of unknown type, and \
        $UNTYPED. Assign it once, under a new name where it changes, or pass its value to that function as \
        an argument. The function of a `foldl` returns the new value instead of assigning it: \
        `x = foldl((x, l) -> l(x), layers; init = x)`"
end

# A fused function is one list of stages for the types of its arguments:
# every stage runs once in a call that does not throw. A stage in a loop, or
# in a branch whose other side does more than throw, is a problem.
function fixed_problems!(problems::Vector{String}, ir::RegionIR.IR)
    # The regions around each stage, from the innermost out, with the
    # operations that own them.
    around = map(stage_ops(ir)) do op
        found = Tuple{RegionIR.Op, RegionIR.Region}[]
        region = RegionIR.def_region(ir, RegionIR.result(ir, op))
        while region != RegionIR.ROOT
            push!(found, (RegionIR.owner(ir, region), region))
            region = RegionIR.parent_region(ir, region)
        end
        op => found
    end
    is_loop(owner) = RegionIR.kind(ir, owner) in (k"core.loop", k"scf.for", k"scf.while")
    for (op, found) in around
        # A `try` around a stage: an error that is caught would leave the
        # stages before it in the list and skip those after it.
        any(o -> RegionIR.kind(ir, o[1]) == k"core.try", found) && push!(
            problems, "the stage at $(program_line(ir, op)) is in a `try`: a fused function is one list of stages \
            that all run, or none of them if it throws. Catch errors in the function that calls the fused one"
        )
    end
    loop_lines = Set{String}()
    RegionIR.walk(ir) do op
        is_loop(op) && push!(loop_lines, program_line(ir, op))
        return nothing
    end
    for (op, found) in around
        line = program_line(ir, op)
        at = findfirst(found) do (owner, region)
            is_loop(owner) || (RegionIR.kind(ir, owner) == k"core.if" && any(other -> other != region && !throws(ir, other), RegionIR.regions(ir, owner)))
        end
        at === nothing && continue
        # A loop is a branch on whether it runs at all, with the code of its
        # first time round, and the loop in it.
        looped = any(o -> is_loop(o[1]), found) || any(around) do (_, others)
            i = findfirst(==(found[at]), others)
            i !== nothing && any(o -> is_loop(o[1]), others[1:(i - 1)])
        end
        # As `map` and a comprehension over a `Vector` are: the stage is that
        # of the first element, and the loop over the others is a call.
        looped |= line in loop_lines
        if looped
            push!(
                problems, "the stage at $line is in a loop: a fused function is one list of stages, which the \
                types of its arguments give, and a `for` or `while` loop is none. Keep the layers in a tuple and \
                fold over it, which is a stage for each element: `x = foldl((x, l) -> l(x), layers; init = x)`, \
                with a tuple as the state for several values, `zip` for several tuples, and `foreach` for stores \
                in place. Or loop in the function that calls the fused one"
            )
        else
            push!(
                problems, "the stage at $line is in a branch on a value that is known only when the function \
                runs: a fused function is one list of stages, which the types of its arguments give. Decide by \
                a type (a method for each, or a function passed as an argument), or branch in the function \
                that calls the fused one. A check that only throws may stay"
            )
        end
    end
    return unique!(problems)
end

# A function of an operation (see `fuses`) that has no operation to run with,
# or one whose cores do not compute it (see `computes`).
function stage_problems!(problems::Vector{String}, followed::Vector{Any}, ir::RegionIR.IR)
    for op in stage_ops(ir)
        tree = first(stage_parts(ir, op))
        found = operations!(Any[], tree)
        O = isempty(found) ? nothing : tree_operation(followed, found[1], o -> operand_type(ir, o))
        whole_functions!(problems, followed, tree, O, program_line(ir, op))
    end
    return problems
end
function whole_functions!(problems::Vector{String}, followed::Vector{Any}, tree, @nospecialize(O), line::String)
    kind = tree[1]
    kind === :ref && return whole_functions!(problems, followed, tree[2], O, line)
    (kind === :bc || kind === :fz) || return problems
    if kind === :fz
        f = lazy_function(tree[2])
        if operations(tree) == 0
            push!(
                problems, "`$(nameof(f))` at $line is applied to an array: under `@fuse` the cores of an operation \
                compute it with the operation, so its argument has to be an expression over an operation that this \
                function computes and uses nowhere else"
            )
            return problems
        end
        O === nothing || follows!(followed, computes, Tuple{Type{O}, Core.Typeof(f)})
        if O !== nothing && !computes(O, f)
            push!(
                problems, "`$(nameof(f))` at $line is applied to an expression over a `$(nameof(O))`, whose cores do not \
                compute it: it is no function of single elements, and only the cores of an operation can compute it \
                with the operation (see `IRON.computes`)"
            )
            return problems
        end
    end
    foreach(c -> whole_functions!(problems, followed, c, O, line), tree[3])
    return problems
end

"""
    keep_arrays!(ir)

Mark the stages whose array no code but stages and reads of sizes uses: the
array does not leave the function, so a call can use that of the call before.
"""
function keep_arrays!(ir::RegionIR.IR)
    for op in stage_ops(ir)
        tree, dest, attributes = stage_parts(ir, op)
        (dest === nothing && stays_inside(ir, RegionIR.result(ir, op))) || continue
        set_stage!(ir, op, tree, dest, true, attributes.joined)
    end
    return ir
end

# `T` with the expression `inner` in it replaced by the leaf 1 and the other
# leaves moved one up.
function around(@nospecialize(T), @nospecialize(inner))
    T === inner && return Leaf{1}
    T <: Leaf && return Leaf{T.parameters[1] + 1}
    T <: Lit && return T
    T <: Rf && return Rf{around(T.parameters[1], inner)}
    F, A = T.parameters
    children = Tuple{Any[around(C, inner) for C in A.parameters]...}
    return T <: Bc ? Bc{F, children} : T <: Lz ? Lz{F, children} : T <: Fz ? Fz{F, children} : Op{F, children}
end

"""
    lower_stages!(followed, ir, recorder) -> (slots, stages)

Replace every stage of `ir` by the call that writes it to the list of the task
(`recorder`). A stage whose array is kept gets a slot. A function around an
operation gets a second form, as the operation may not take all of the
function for the sizes of a call (see [`IRON.takes_expression`](@ref)): the
operation into an array that is kept, and the function of that array.
"""
function lower_stages!(followed::Vector{Any}, ir::RegionIR.IR, recorder)
    slots, stages = 0, String[]
    for op in stage_ops(ir)
        attributes = RegionIR.attributes(ir, op)
        given = collect(Any, RegionIR.operands(ir, op))
        dest = attributes.into ? popfirst!(given) : RegionIR.Literal(nothing)
        T = expression(attributes.f)
        A = RegionIR.type(ir, RegionIR.result(ir, op))
        slot = attributes.kept ? (slots += 1) : 0
        E, N = RegionIR.Literal(eltype(A)), RegionIR.Literal(Val(ndims(A)))
        inner = operation_node(T)
        at = Symbol(program_line(ir, op))
        line = RegionIR.Literal(Val(at))
        whole = inner !== nothing && calls_function(T)
        split = !whole && inner !== nothing && inner !== T
        between = split ? (slots += 1) : 0
        if attributes.into && attributes.joined
            how = whole ? Whole{T, at}() : split ? Split{T, inner, around(T, inner), at}() : Site{T, at}()
            target = joined_store!
            call = Any[recorder, RegionIR.Literal(how), dest, RegionIR.Literal(slots += 1), RegionIR.Literal(between), line, E, N, given...]
        elseif whole
            target = whole_value!
            call = Any[recorder, RegionIR.Literal(Site{T, at}()), dest, RegionIR.Literal(slot), line, E, N, given...]
        elseif split
            target = split_value!
            call = Any[recorder, RegionIR.Literal(Split{T, inner, around(T, inner), at}()), dest, RegionIR.Literal(slot), RegionIR.Literal(between), E, N, given...]
        else
            site = RegionIR.Literal(Site{T, at}())
            target = attributes.into ? site_store! : site_value!
            call = attributes.into ? Any[recorder, site, dest, given...] : Any[recorder, site, RegionIR.Literal(slot), E, N, given...]
        end
        push!(stages, string(program_line(ir, op), ": ", stage_text(ir, op)))
        type(o) = o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(constant_operand(ir, o))
        types = Tuple{map(type, call)...}
        precompile(target, Tuple(types.parameters))
        follows!(followed, target, types)
        mi = Base.method_instance(target, types)
        RegionIR.replace!(ir, op, k"julia.invoke", RegionIR.Literal(target), call...; attributes = (; target = mi))
    end
    return slots, stages
end

# The printed IR with the leaves of every stage named in its expression.
function stage_text(ir::RegionIR.IR, op::RegionIR.Op)
    return named_leaves(sprint(RegionIR.print_op_line, ir, op))
end
function named_leaves(line::AbstractString)
    m = match(r"^(.*npu\.fused )(.*?)( \{of = .*)$", line)
    m === nothing && return String(line)
    names = split(m[2], ", ")
    occursin("into = true", m[3]) && popfirst!(names)
    rest = replace(m[3], r"\$(\d+)" => x -> (i = parse(Int, x[2:end]); i <= length(names) ? names[i] : x))
    return string(m[1], m[2], rest)
end
fused_text(ir::RegionIR.IR) = join(map(named_leaves, split(sprint(show, MIME"text/plain"(), ir), '\n')), '\n')

"""
    FusedInterpreter(; world)

The interpreter that infers a fused function: an [`IRONInterpreter`](@ref) with
the methods of [`FusedMethodTable`](@ref) and `fused` set. A kernel is one
function on a core, so its interpreter inlines every call. A fused function is host code around
operations on arrays: the pass has to see every one of those, so a call that
has to do with arrays of the NPU is inlined beyond the size that Julia
inlines, up to `FUSED_INLINE_LIMIT` statements, and every other call as Julia
inlines it. A call has to do with them if the types of its arguments do, if
what it returns does, or if a value in its code does (`makes_arrays`): a
function that takes arrays of the host and makes them arrays of the NPU
itself. Inlining all calls makes the code of a function that prints or
iterates over untyped containers too large to compile, and so does inlining
code of any size that is given arrays, such as that which plans launches.
"""
function FusedInterpreter(; world::UInt = Base.get_world_counter())
    table = CC.CachedMethodTable(CC.OverlayMethodTable(world, FusedMethodTable))
    cache = isdefined(CC, :InferenceCache) ? CC.InferenceCache() : CC.InferenceResult[]
    return IRONInterpreter(true, world, table, cache, CC.InferenceParams(), CC.OptimizationParams())
end

function CC.src_inlining_policy(
        interp::IRONInterpreter, mi::Core.MethodInstance, @nospecialize(src), @nospecialize(info::CC.CallInfo),
        stmt_flag::UInt32,
    )
    mi.def isa Method && CC.hasgenerator(mi) && !CC.may_invoke_generator(mi) && return false
    interp.fused || return CC.src_inlining_policy(interp, src, info, stmt_flag)
    src isa CC.OptimizationState && (src = src.src)
    src isa CC.MaybeCompressed || return src isa CC.IRCode
    CC.is_stmt_inline(stmt_flag) && return true
    CC.is_declared_noinline(src) && return false
    CC.is_inlineable(src) && return true
    code = inferred_source(interp, mi, src)
    (concerns_arrays(mi.specTypes, 0) || makes_arrays(interp, mi, code)) || return false
    return !(code isa Core.CodeInfo) || length(code.code) <= FUSED_INLINE_LIMIT
end

# The most statements of a call that the pass inlines for the arrays it has
# to do with. The functions of the examples have at most 150 with all that
# they call; the code that plans a launch has thousands for each of its
# functions, and inlined into one function it takes more than 10 GB of memory
# to compile.
const FUSED_INLINE_LIMIT = 4000

# The code of `mi` as inferred for fused functions, from `src` as the
# inlining is given it, or `nothing` if it is not to be had.
function inferred_source(interp::IRONInterpreter, mi::Core.MethodInstance, @nospecialize(src))
    src isa String || return src isa Core.CodeInfo ? src : nothing
    ci = CC.get(CC.code_cache(interp), mi, nothing)
    return ci === nothing ? nothing : CC._uncompressed_ir(ci, src)
end

# Whether `mi`, as inferred for fused functions with the code `code` (see
# `inferred_source`), returns a value that has to do with arrays of the NPU,
# or holds one.
function makes_arrays(interp::IRONInterpreter, mi::Core.MethodInstance, @nospecialize(code))
    ci = CC.get(CC.code_cache(interp), mi, nothing)
    ci === nothing || !concerns_arrays(CC.widenconst(ci.rettype), 0) || return true
    code isa Core.CodeInfo || return false
    types = code.ssavaluetypes
    types isa Vector{Any} || return false
    return any(T -> concerns_arrays(CC.widenconst(T), 0), types)
end

# Whether the type `T` has to do with arrays of the NPU: it is one of this
# package's or of an operation, or is made of such types.
function concerns_arrays(@nospecialize(T), depth::Int)
    T isa Union && return concerns_arrays(T.a, depth) || concerns_arrays(T.b, depth)
    T isa UnionAll && return concerns_arrays(Base.unwrap_unionall(T), depth)
    T isa DataType || return false
    (T.name.module === IRON || T.name.wrapper <: Operation) && return true
    depth >= 6 && return false
    any(P -> concerns_arrays(P, depth + 1), T.parameters) && return true
    (isconcretetype(T) && isstructtype(T) && !(T <: Tuple || T <: NamedTuple)) || return false
    return any(i -> concerns_arrays(fieldtype(T, i), depth + 1), 1:fieldcount(T))
end

"""
    compile_fused(f, argtypes) -> FusedCode

Compile the fused function `f` for arguments of the types `argtypes`, a tuple
type. What it may not do is an error that names the lines.
"""
function compile_fused(@nospecialize(f), @nospecialize(argtypes::Type{<:Tuple}))
    world = Base.get_world_counter()
    F = Core.Typeof(f)
    for i in 1:fieldcount(F)
        fieldtype(F, i) === Core.Box && throw(
            ProgramError(
                "`@fuse` in $(fused_name(f)) assigns the variable `$(fieldname(F, i))`, which the code around it has \
                too (in a loop, a branch or a function defined there): Julia keeps such a variable in a box of unknown \
                type, so the code cannot be compiled on its own. Apply `@fuse` to a function definition that holds all \
                uses of the variable, or assign it in a statement of a `begin` block that `@fuse` is applied to"
            )
        )
    end
    host = host_code(f, argtypes, world)
    host === nothing || return host
    signature = Tuple{F, Recorder, Int, argtypes}
    # First, so that the typed code below is made from what this has inferred.
    entry = inferred_code(fused_entry, signature, world, FusedInterpreter())
    return compile_fused(f, signature, world, entry)
end

# Whether a value of the type `T` is, or is made of, an array of the NPU or an
# expression over one that is not computed yet. Unlike `may_hold_arrays`, a
# type that does not say what it holds shows none.
function shows_arrays(@nospecialize(T), depth::Int)
    T isa Union && return shows_arrays(T.a, depth) || shows_arrays(T.b, depth)
    T isa UnionAll && return shows_arrays(Base.unwrap_unionall(T), depth)
    T isa DataType || return false
    T <: Union{NPUArray, Operation, Unevaluated, ColumnReduction, QuantizedMatrix} && return true
    depth >= 6 && return false
    any(P -> P isa Type && shows_arrays(P, depth + 1), T.parameters) && return true
    (isconcretetype(T) && isstructtype(T)) || return false
    return any(i -> shows_arrays(fieldtype(T, i), depth + 1), 1:fieldcount(T))
end

# Whether the statement of host code is a call, of a function that is not
# Base's, that Julia infers never to return.
function never_returns(stmt::CC.Instruction)
    stmt[:type] === Union{} || return false
    call = stmt[:stmt]
    Meta.isexpr(call, :invoke) || return false
    target = call.args[1]
    target isa Core.CodeInstance && (target = target.def)
    target isa Core.MethodInstance || return true
    def = target.def
    def isa Method || return true
    return !(Base.moduleroot(def.module) in (Base, Core))
end

"""
    host_code(f, argtypes, world) -> Union{Nothing, FusedCode}

The code of a fused function that is code of the host only, without the pass.
Host code is a call for which both hold:

- the types of its arguments, and of what the function captured, say that
  they hold no array of the NPU (`may_hold_arrays`: a type that does not say
  what it holds, such as `Any` or `Vector{Any}`, may hold one);
- in the function's code as Julia infers it for the host, no value and no
  constant has the type of an array of the NPU or of an expression over one
  (`shows_arrays`), and no call of a function outside of Base is one that
  never returns. Such a call may be of a function that makes arrays of the
  NPU and computes with them: outside of a fused function a broadcast over
  them is an error, so Julia infers nothing of what follows it. What else a
  function that is called and not inlined does inside is not looked at
  here, and a value of unknown type shows nothing; if such code does reach
  a stage when it runs, that is an error (see `stage_in_host_code`).

Such a function, a network called with arrays of the host, is not inferred a
second time for the pass, which would do that for all the host code it
calls. It runs as it is written. `nothing`
if the call is not known to be host code: then the pass decides.
"""
function host_code(@nospecialize(f), @nospecialize(argtypes::Type{<:Tuple}), world::UInt)
    given = Tuple{Any[P <: TypeArgument ? Type{P.parameters[1]} : P for P in argtypes.parameters]...}
    may_hold_arrays(Tuple{Core.Typeof(f), given.parameters...}, 0) && return nothing
    codes = Base.code_ircode(f, given; world)
    length(codes) == 1 || return nothing
    ir = first(only(codes))
    function shown(@nospecialize(x))
        x isa Union{Core.SSAValue, Core.Argument} && return false
        x isa GlobalRef && return isdefined(x.mod, x.name) && isconst(x.mod, x.name) && shows_arrays(Core.Typeof(getglobal(x.mod, x.name)), 0)
        return shows_arrays(Core.Typeof(x isa QuoteNode ? x.value : x), 0)
    end
    for i in 1:length(ir.stmts)
        shows_arrays(CC.widenconst(ir.stmts[i][:type]), 0) && return nothing
        never_returns(ir.stmts[i]) && return nothing
        for use in CC.userefs(ir.stmts[i][:stmt])
            shown(use[]) && return nothing
        end
    end
    code = inferred_code(f, given, world, CC.NativeInterpreter(world))
    text = sprint(show, MIME"text/plain"(), ir)
    return FusedCode(
        nothing, false, FusedProgram(), 0, world, code === nothing ? Core.CodeInstance[] : Core.CodeInstance[code], Any[], code === nothing,
        String[], text, text, text, text,
    )
end

function compile_fused(@nospecialize(f), @nospecialize(signature), world::UInt, entry)
    results = RegionIR.code_structured(fused_entry, signature; profile = :single_exit, interp = FusedInterpreter())
    length(results) == 1 || throw(ProgramError("expected one method of `$(latest_string(f))` for $(latest_string(signature.parameters[4])), found $(length(results))"))
    ir, rettype = only(results)
    RegionIR.dce!(ir)
    before = sprint(show, MIME"text/plain"(), ir)
    recorder = RegionIR.arguments(ir, RegionIR.ROOT)[3]
    problems, followed = String[], Any[]
    dims_problems!(problems, ir)
    mixed_problems!(problems, ir)
    mark_stages!(followed, ir, problems)
    fixed_problems!(problems, ir)
    marked = fused_text(ir)
    join_stages!(followed, ir)
    keep_arrays!(ir)
    stage_problems!(problems, followed, ir)
    if isempty(stage_ops(ir)) && isempty(problems)
        # No stage in the code as the types give it. If the types show no
        # array of the NPU, the function runs as it is written: it is code
        # of the host, or its types say nothing of the values, as those of a
        # network in a `Vector{Any}`, which may be arrays of the host (see
        # `run_untyped`). With arrays of the NPU among its types it runs as
        # it is written if nothing in it is a problem.
        given = Tuple{signature.parameters[1], signature.parameters[4].parameters...}
        shown = shows_arrays(given, 0)
        (!shown || isempty(program_problems!(String[], followed, ir, RegionIR.ROOT))) && return FusedCode(
            nothing, !shown && may_hold_arrays(given, 0), FusedProgram(), 0, world, followed_code(followed, entry, world)..., String[],
            before, marked, marked, before,
        )
    end
    program_problems!(problems, followed, ir, RegionIR.ROOT)
    if any(p -> occursin(": $UNTYPED", p), problems)
        boxed = boxed_variables(f, signature.parameters[4], world)
        isempty(boxed) || push!(problems, boxed_problem(boxed))
    end
    isempty(problems) || throw(
        ProgramError("$(fused_title(f)) cannot be compiled:\n" * join(("  - " * p for p in first_of_lines(problems)), "\n"))
    )
    after = fused_text(ir)
    slots, stages = lower_stages!(followed, ir, recorder)
    lowered = sprint(show, MIME"text/plain"(), ir)
    RegionIR.expand_loops!(ir)
    call = program_closure(CC.IRCode(ir))
    return FusedCode(call, false, FusedProgram(), slots, world, followed_code(followed, entry, world)..., stages, before, marked, after, lowered)
end

# What the code of a fused function was made from, for `still_right`: the
# records of the inferred code of its `entry` and of the calls `followed`, the
# calls that had no method, and whether a record was missing.
function followed_code(followed::Vector{Any}, entry, world::UInt)
    inferred, absent = Core.CodeInstance[], Any[]
    unknown = entry === nothing
    entry === nothing || push!(inferred, entry)
    for (g, types) in unique!(followed)
        if Base.method_instance(g, types; world) === nothing
            push!(absent, (g, types))
        else
            code = inferred_code(g, types, world, CC.NativeInterpreter(world))
            code === nothing ? (unknown = true) : push!(inferred, code)
        end
    end
    return inferred, absent, unknown
end

# What inference with `interp` keeps for the call of `f` with `types` in the
# world age `world`: Julia ends its validity when a method that the code was
# inferred from is defined again, overlays included, or when a new method
# changes what one of its calls means.
function inferred_code(@nospecialize(f), @nospecialize(types::Type{<:Tuple}), world::UInt, interp::CC.AbstractInterpreter)
    Base.return_types(f, types; interp)
    instance = Base.method_instance(f, types; world)
    (instance === nothing || !isdefined(instance, :cache)) && return nothing
    owner = CC.cache_owner(interp)
    code = instance.cache
    while !(code.owner === owner && code.min_world <= world <= code.max_world)
        isdefined(code, :next) || return nothing
        code = code.next
    end
    return code
end

# Whether `code` is still the code of its function in the world age `world`:
# nothing that it was made from has changed since, which includes the methods
# that say how operations are planned (`fuses`, `takes_expression`,
# `runtime_numbers` and the like). Methods defined since that it does not use
# leave it as it is.
function still_right(code::FusedCode, world::UInt)
    (@atomic code.world) == world && return true
    code.unknown && return false
    all(c -> c.max_world >= world, code.inferred) || return false
    all(((g, types),) -> Base.method_instance(g, types; world) === nothing, code.absent) || return false
    @atomic code.world = world
    return true
end

# Whether values of the type `T` are known to hold no array of the NPU:
# numbers, arrays of the host, and what is made of them. A type that does not
# say what it holds (`Any`, an abstract type, a boxed variable) may hold one.
function may_hold_arrays(@nospecialize(T), depth::Int)
    T isa Union && return may_hold_arrays(T.a, depth) || may_hold_arrays(T.b, depth)
    T isa UnionAll && return may_hold_arrays(Base.unwrap_unionall(T), depth)
    T isa DataType || return !(T isa Core.TypeofBottom)
    T <: Union{Number, AbstractString, AbstractChar, Symbol, Nothing, Missing} && return false
    Base.issingletontype(T) && return false
    (T.name.module === IRON || T.name.wrapper <: Operation || T === Core.Box) && return true
    T <: Type && return false
    any(P -> P isa Type && may_hold_arrays(P, depth + 1), T.parameters) && return true
    (T <: Tuple || T <: NamedTuple || T <: Array) && return false
    (isabstracttype(T) || depth >= 6) && return true
    return any(i -> may_hold_arrays(fieldtype(T, i), depth + 1), 1:fieldcount(T))
end

# The types of the arguments `args` as the compiled code takes them, where a
# type that is an argument is itself known (see `TypeArgument`).
@inline types_of(args::Tuple) = Tuple{map(a -> Core.Typeof(entry_argument(a)), args)...}

# The compiled code of every signature, in a place of its own each. The code
# is a closure and holds launches, which are of the session: the table starts
# empty in each, and nothing of it is part of compiled code, which a package
# that calls a fused function while it is precompiled would keep in its image.
# The table is replaced and never changed, so that a call reads it without a lock.
mutable struct CodeTable
    @atomic slots::IdDict{Any, Base.RefValue{Any}}
end
const CODE_TABLE = CodeTable(IdDict{Any, Base.RefValue{Any}}())
const COMPILE_LOCK = ReentrantLock()
@inline function code_slot(@nospecialize(S::Type))
    slot = get((@atomic CODE_TABLE.slots), S, nothing)
    return slot === nothing ? new_code_slot(S) : slot
end
@noinline function new_code_slot(@nospecialize(S::Type))
    return @lock COMPILE_LOCK begin
        slots = @atomic CODE_TABLE.slots
        get(slots, S, nothing) === nothing || return slots[S]
        slots = copy(slots)
        slot = slots[S] = Ref{Any}(nothing)
        @atomic CODE_TABLE.slots = slots
        slot
    end
end
# Forget all compiled code and the lists of launches: when a session begins.
function forget_compiled!()
    @lock COMPILE_LOCK (@atomic CODE_TABLE.slots = IdDict{Any, Base.RefValue{Any}}())
    forget!(LONE_STAGES)
    return nothing
end
# Forget the lists of launches of all compiled code, with their designs (see
# `empty_plans!`, which has made them old before).
function forget_lists!()
    for slot in values(@atomic CODE_TABLE.slots)
        code = slot[]
        code isa FusedCode && forget!(code.program)
    end
    forget!(LONE_STAGES)
    forget_kept!()
    return nothing
end
# How often a fused function was compiled, for tests.
const COMPILED_FUSED = Ref(0)

@noinline function compiled_code(slot::Base.RefValue{Any}, f::F, args::Tuple) where {F}
    return @lock COMPILE_LOCK begin
        code = slot[]
        world = Base.get_world_counter()
        if code === nothing || !still_right(code::FusedCode, world)
            made = Base.invokelatest(compile_fused, f, types_of(args))
            # Tasks keep arrays by the lists of a function, so it keeps those.
            code === nothing || (made.program = code.program)
            code = slot[] = made
            COMPILED_FUSED[] += 1
        end
        code::FusedCode
    end
end

"""
    fused_code(f, args...) -> FusedCode

The code of the function `f` defined with [`@fuse`](@ref) for arguments like
`args`, as the pass compiles it: its fields `before`, `after` and `stages`
are the IR before and after the pass and the stages, as text.
"""
function fused_code(f, args...)
    query = CodeQuery(Ref{Any}(nothing))
    Base.ScopedValues.with(() -> f(args...), SCOPE => LaunchScope(SCOPE[]; instead = query))
    query.asked[] === nothing && error("IRON: `$f` is no function defined with `@fuse` whose arguments have names")
    g, given = query.asked[]
    return compiled_code(code_slot(Tuple{Core.Typeof(g), types_of(given)}), g, given)
end

# The call of the compiled code, with its type known.
@inline call_compiled(call::C, f::F, r::Recorder, args::Tuple) where {C, F} = call(f, r, 0, args)

# The code of `f` for `args` in the current world.
@inline function current_code(f::F, args::Tuple) where {F}
    slot = code_slot(Tuple{F, types_of(args)})
    code = slot[]
    (code === nothing || (@atomic (code::FusedCode).world) != Base.get_world_counter()) && (code = compiled_code(slot, f, args))
    return code::FusedCode
end
function run_code(code::FusedCode, scope::LaunchScope, f::F, args::Tuple) where {F}
    storage = task_local_storage()
    r = get!(Recorder, storage, RECORDER_KEY)::Recorder
    (r.depth == 0 && r.untyped === nothing) || called_inside(r, f)
    kept = get(r.keeps, code.program, nothing)
    # The first call of the task, or other code than that of the call before.
    (kept === nothing || length(kept.arrays) != code.slots) && (kept = r.keeps[code.program] = Kept(code.slots))
    r.kept = kept::Kept
    r.program, r.scope, r.depth = code.program, scope, 1
    Threads.atomic_add!(RECORDING, 1)
    try
        result = call_compiled(code.call, f, r, map(entry_argument, args))
        flush_recorded!(r)
        return result
    catch
        abandon_recorded!(r)
        rethrow()
    finally
        r.depth = 0
        reset!(r)
        Threads.atomic_sub!(RECORDING, 1)
    end
end

# A fused function with stages is called while another runs: by a function
# under `@fuse` whose code does not give the types of what it calls, or by
# host code that a fused function calls.
@noinline function called_inside(r::Recorder, f)
    outer = r.untyped === nothing ? "by a fused function, in code of it that the pass did not see" :
        "while $(fused_name(r.untyped)), a function under `@fuse`, ran as it is written: the pass found no stage in it, \
        and did not see this call"
    throw(
        ProgramError(
            "$(fused_title(f)) was called$(place_outside(1)) $outer. A fused function calls fused \
            functions in code that the pass looks into, with arguments of known types, and their stages are then \
            its own. The pass does not look into a function that is given to another one to call (as to \
            `IRON.SharedDesign`, `lock`, `sum` or a task), into one that is declared `@noinline`, or into a call \
            with values whose types the code does not give. Take `@fuse` off the function that calls it, so \
            that $(fused_name(f)) runs its launches when it returns, or call it there directly"
        )
    )
end

# A stage outside of a fused function is reached while a function under
# `@fuse` runs as it is written: in a function that it calls, which the pass
# did not look into. It would be a launch of its own.
@noinline function stage_in_host_code(r::Recorder)
    name = fused_name(r.untyped)
    throw(
        ProgramError(
            "$name, a function under `@fuse`, computes on the NPU$(place_outside()) in code whose stages the pass \
            did not see: it found no stage in $name and ran it as it is written, in which this would be a \
            launch of its own and no stage. The types of what a fused function computes with must be known from \
            the types of its arguments: pass the arrays themselves, or a tuple, a named tuple or a typed \
            structure of them, and not a `Dict` or a `Vector` of `Any`, a field without a type or a global \
            variable that is no constant. A function that it calls is looked into if it is called with values \
            of known types and is not declared `@noinline`, and a stage whose result nothing uses is none. Or \
            take `@fuse` off $name and put it on the functions that it calls with the arrays"
        )
    )
end

# Where the code that is running was called from outside of this package and
# of Julia, as " at FILE:LINE", or "" if no such place is found. With `skip`
# the place is the one that called the first `skip` of those: the first is
# the definition of a fused function while it runs.
function place_outside(skip::Int = 0)
    own = dirname(@__DIR__)
    last = nothing
    for frame in stacktrace()
        file = string(frame.file)
        (startswith(file, own) || startswith(file, "./") || !isabspath(file) || occursin("/share/julia/", file)) && continue
        place = (file, frame.line)
        place == last && continue
        last = place
        (skip -= 1) < 0 && return " at $file:$(frame.line)"
    end
    return ""
end

"""
    run_untyped(code, f, args)

Run `f(args...)`, a function under `@fuse` without a stage in its typed code,
as it is written: code of the host, or a function whose types say nothing of
the values (`code.untyped`), which may be one for arrays of the host that
keeps them in containers without types. If it does reach a stage, in a
function that it calls and that the pass did not look into, that is an error
which names the place (`stage_in_host_code`), and so is a fused function with
stages (`called_inside`): each would be a launch of its own.
"""
function run_untyped(code::FusedCode, f::F, args::Tuple) where {F}
    r = get!(Recorder, task_local_storage(), RECORDER_KEY)::Recorder
    (r.depth == 0 && r.untyped === nothing) || return f(args...)
    r.untyped = f
    Threads.atomic_add!(RECORDING, 1)
    try
        return f(args...)
    finally
        r.untyped = nothing
        Threads.atomic_sub!(RECORDING, 1)
    end
end

"""
    fused(raw, args...)

What [`@fuse`](@ref) makes of its expression: `raw(args...)`, the expression
or the body of the definition as it is written, as the code that the pass
over its typed code makes of it. The dry run of a shared design and
`@device_code_npu` take the list of the function where it would be launched
(see `flush_recorded!`).
"""
@inline function fused(raw::F, args::Vararg{Any, N}) where {F, N}
    scope = SCOPE[]
    scope.instead isa CodeQuery && return (scope.instead.asked[] = (raw, args); nothing)
    code = current_code(raw, args)
    code.call === nothing || return run_code(code, scope, raw, args)
    # Code of the host only.
    return run_untyped(code, raw, args)
end

# A fused function called by another is part of the caller's, where the code
# of the caller gives the types of the arguments: a generated function has a
# body for those only. Where it does not, the call stays one, which is a
# problem of the caller that names the line (see `program_problems!`).
Base.Experimental.@overlay FusedMethodTable @generated function inlined_call(raw::F, args::Vararg{Any, N}) where {F, N}
    return :(raw(args...))
end
Base.Experimental.@overlay FusedMethodTable @inline fused(raw::F, args::Vararg{Any, N}) where {F, N} =
    inlined_call(raw, args...)

# What a process compiles before its first fused function runs, for the
# precompile workload: the pass over a layer that stores and over two layers
# with an array between them. Only types are needed.
workload_layer!(y, W, x, b) = (y .= BFloat16.(workload_activation.(W * x .+ b)); y)
function workload_layers(x, W1, b1, W2, b2)
    h = BFloat16.(workload_activation.(W1 * x .+ b1))
    return W2 * h .+ b2
end
function fused_workload()
    M, B = NPUArray{BFloat16, 2}, NPUArray{Float32, 1}
    compile_fused(workload_layer!, Tuple{M, M, M, B})
    compile_fused(workload_layers, Tuple{M, M, B, M, B})
    return nothing
end
