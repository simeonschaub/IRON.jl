# `@fuse` as a pass over typed code: a prototype, off by default
# (`IRON.FUSE_PASS`).
#
# A fused function is inferred with the interpreter of the kernels, in which a
# product of `NPUArray`s and a broadcast over them are calls of `fuse_value`:
# they mean what they mean on the host, a new array with the result, and
# `fuse_store!` is `.=`. The pass
#
#   - reads, for every such call, the expression it computes from the IR;
#   - puts an expression whose array nothing else uses into the one that uses
#     it, so that the two are one stage (also across a function that was
#     inlined);
#   - gives a result that never leaves the function an array that is kept
#     between calls;
#   - checks that the code between the stages only computes sizes, integers
#     and numbers that a launch takes when it runs;
#   - replaces every stage by a call that writes it to the list of the task
#     (`record_stage!`), and compiles the result as an opaque closure.
#
# What a list of stages runs as is not decided here: see `src/fuse/stages.jl`.
#
#     compile_fused(f, argtypes)        once per argument types
#     ready_launches(stages)            once per list
#     run_fused(f, args...)           every call

"""
    IRON.FUSE_PASS

Whether a function defined with [`@fuse`](@ref) runs as the code that the pass
over its typed code makes (a prototype). Tile kernels run its launches.
"""
const FUSE_PASS = Base.ScopedValues.ScopedValue(false)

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

@inline value_of(x::Operation{T, N}) where {T, N} = fuse_value(x, T, Val(N))
@inline value_of(bc::Broadcast.Broadcasted{<:Broadcast.AbstractArrayStyle{N}}) where {N} =
    fuse_value(bc, Broadcast.combine_eltypes(bc.f, bc.args), Val(N))

Base.Experimental.@overlay IRONMethodTable @inline Broadcast.materialize(
    bc::Broadcast.Broadcasted{<:Union{NPUArrayStyle, OperationStyle}},
) = value_of(bc)
Base.Experimental.@overlay IRONMethodTable @inline Broadcast.materialize!(dest::NPUArray, bc::Broadcast.Broadcasted{<:Any}) =
    fuse_store!(dest, bc)
Base.Experimental.@overlay IRONMethodTable @inline Base.copy(op::Operation) = value_of(op)
Base.Experimental.@overlay IRONMethodTable @inline Base.copyto!(dest::NPUArray, op::Operation) = fuse_store!(dest, op)

# What a fused function may not do: read what the NPU computes.
@noinline program_reads(a::NPUArray) = PROGRAM_RESULT[]
Base.Experimental.@overlay IRONMethodTable @inline Base.Array(a::NPUArray{T, N}) where {T, N} = program_reads(a)::Array{T, N}
Base.Experimental.@overlay IRONMethodTable @inline Base.getindex(a::NPUArray{T}, i...) where {T} = program_reads(a)::T
Base.Experimental.@overlay IRONMethodTable @inline Base.collect(a::NPUArray{T, N}) where {T, N} = program_reads(a)::Array{T, N}
Base.Experimental.@overlay IRONMethodTable @inline Base.size(a::NPUArray) = size(getfield(a, :data))
Base.Experimental.@overlay IRONMethodTable @inline Base.size(a::NPUArray, d::Integer) = size(getfield(a, :data), d)


# --- expressions -------------------------------------------------------------------------------

# The expression of a stage as a type: the leaf `I` of the stage (an array or a
# number), a constant (`Lit`), a broadcast call, a `Lazy` call, the fields of
# an operation or another struct, and a `Ref`.
struct Leaf{I} end
struct Bc{F, A <: Tuple} end
struct Lz{F, A <: Tuple} end
struct Op{T, A <: Tuple} end
struct Rf{C} end

"""
    IRON.Site{T}()

A stage of a fused function as its typed code has it: called with the leaves
of the stage, it gives the expression `T` as the object that a store of
`@fuse` takes, an [`IRON.Operation`](@ref) or a broadcast over one.
"""
struct Site{T} end

function site_code(@nospecialize(T))
    T <: Leaf && return :(leaves[$(T.parameters[1])])
    T <: Lit && return QuoteNode(T.parameters[1])
    T <: Rf && return :(Ref($(site_code(T.parameters[1]))))
    F, A = T.parameters
    children = map(site_code, A.parameters)
    T <: Op && return Expr(:new, F, children...)
    f = F <: Type ? F.parameters[1] : F.instance
    return T <: Bc ? :(Broadcast.broadcasted($f, $(children...))) : :(lazy_call($f, $(children...)))
end
@generated (::Site{T})(leaves::Vararg{Any, N}) where {T, N} = site_code(T)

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
        print(io, T <: Op ? nameof(F) : F <: Type ? F.parameters[1] : nameof(F.instance), T <: Bc ? ".(" : "(")
        for (i, C) in enumerate(A.parameters)
            i > 1 && print(io, ", ")
            show_tree(io, C)
        end
        print(io, ")")
    end
    return nothing
end
Base.show(io::IO, ::Site{T}) where {T} = (print(io, "stage "); show_tree(io, T))

# The object and its size.
@inline instantiated(x::Broadcast.Broadcasted) = Broadcast.instantiate(x)
@inline instantiated(x) = x
@inline result_size(x::Broadcast.Broadcasted) = map(length, axes(x))
@inline result_size(x) = size(x)

# --- what the compiled code calls ---------------------------------------------------------------

# The arrays that a function keeps between calls, of one task: for every slot
# those of the times the code came by it in one call, and how often it has in
# this one.
struct Kept
    arrays::Vector{Vector{NPUArray}}
    counts::Vector{Int}
end
Kept(slots::Int) = Kept([NPUArray[] for _ in 1:slots], zeros(Int, slots))

function kept!(k::Kept, slot::Int, ::Type{T}, dims::Dims{N}) where {T, N}
    n = (k.counts[slot] += 1)
    list = k.arrays[slot]
    if n <= length(list)
        a = list[n]
        (a isa NPUArray{T, N} && size(a) == dims) && return a
        # Another size than the call before: the old array stays with the
        # launches that still use it.
        return list[n] = _npu_empty(T, dims)
    end
    a = _npu_empty(T, dims)
    push!(list, a)
    return a
end

# The stage of `site` with the result in a new array, or with `slot > 0` in one
# that is kept.
@inline function site_value!(r::Recorder, site::Site, slot::Int, ::Type{T}, ::Val{N}, leaves::Vararg{Any, L}) where {T, N, L}
    x = instantiated(site(leaves...))
    dims = result_size(x)::Dims{N}
    dest = slot == 0 ? _npu_empty(T, dims) : kept!(r.kept::Kept, slot, T, dims)
    record_stage!(r, dest, x)
    return dest::NPUArray{T, N}
end
@inline function site_store!(r::Recorder, site::Site, dest::NPUArray, leaves::Vararg{Any, L}) where {L}
    record_stage!(r, dest, instantiated(site(leaves...)))
    return dest
end

"""
    IRON.Split{T, I, O}()

A stage that the pass made of two: the expression `T`, in which the
expression `I` of an operation is. Whether the operation takes all of `T` is
known when the sizes are (see [`IRON.takes_expression`](@ref)): if not, the
two are stages as they were written, `I` with its result in an array that is
kept, and `O`, which is `T` with that array as its first leaf in place of `I`.
"""
struct Split{T, I, O} end

@inline function split_value!(
        r::Recorder, ::Split{T, I, O}, dest, slot::Int, between::Int, ::Type{E}, ::Val{N}, ::Type{E1}, ::Val{N1}, leaves::Vararg{Any, L},
    ) where {T, I, O, E, N, E1, N1, L}
    x = instantiated(Site{T}()(leaves...))
    if takes_expression(operation_of(x), x)
        dims = result_size(x)::Dims{N}
        into = dest === nothing ? (slot == 0 ? _npu_empty(E, dims) : kept!(r.kept::Kept, slot, E, dims)) : dest
        record_stage!(r, into, x)
        return into::NPUArray{E, N}
    end
    inner = site_value!(r, Site{I}(), between, E1, Val(N1), leaves...)
    dest === nothing && return site_value!(r, Site{O}(), slot, E, Val(N), inner, leaves...)
    return site_store!(r, Site{O}(), dest, inner, leaves...)::NPUArray{E, N}
end

function Base.show(io::IO, ::Split{T, I, O}) where {T, I, O}
    print(io, "stage ")
    show_tree(io, T)
    print(io, ", or ")
    show_tree(io, I)
    print(io, " and ")
    return show_tree(io, O)
end

# --- the pass ----------------------------------------------------------------------------------

const IRON_SOURCE = dirname(@__DIR__)

# The line of the fused function that `op` is on: the outermost frame that is
# code of the user's, and after it those of the functions it was inlined from.
function program_line(ir::RegionIR.IR, op::RegionIR.Op)
    ir.ext isa RegionIR.JuliaInfo || return "an unknown line"
    lines = String[]
    for frame in RegionIR.source_location(ir, op)
        file = string(frame.file)
        (frame.line <= 0 || startswith(file, IRON_SOURCE) || !isabspath(file) || occursin("/share/julia/", file)) && continue
        line = string(file, ":", frame.line)
        (isempty(lines) || last(lines) != line) && push!(lines, line)
    end
    isempty(lines) && return "an unknown line"
    return length(lines) == 1 ? only(lines) : string(first(lines), " (in the function called there, at ", join(lines[2:end], ", "), ")")
end

struct ProgramError <: Exception
    msg::String
end
Base.showerror(io::IO, e::ProgramError) = print(io, "IRON: ", e.msg)

# A stage while the pass works on it: the call, the expression with values of
# the IR as its leaves, and whether it is a store into an array that exists.
mutable struct SiteDraft
    op::RegionIR.Op
    tree::Any
    store::Bool
    line::String
end

# Nodes of a draft: `(:bc, F, children)`, `(:lz, F, children)`, `(:op, T, children)`,
# `(:ref, child)`, `(:lit, value)`, `(:leaf, operand)`.
# `(:inner, tree, draft)` is the expression of a stage with an operation that
# was put into the expression around it.
operations(tree) = tree[1] in (:lz, :op) ? 1 : tree[1] === :bc ? sum(operations, tree[3]; init = 0) :
    tree[1] in (:ref, :inner) ? operations(tree[2]) : 0

# The first `:inner` of `tree`, or `nothing`.
function inner_of(tree)
    tree[1] === :inner && return tree
    tree[1] === :ref && return inner_of(tree[2])
    tree[1] === :bc || return nothing
    for c in tree[3]
        found = inner_of(c)
        found === nothing || return found
    end
    return nothing
end
# `tree` with `inner` replaced by `leaf`.
function without_inner(tree, inner, leaf)
    tree === inner && return leaf
    tree[1] === :ref && return (:ref, without_inner(tree[2], inner, leaf))
    tree[1] === :bc && return (:bc, tree[2], Any[without_inner(c, inner, leaf) for c in tree[3]])
    return tree
end

is_literal(@nospecialize(c)) = c isa Type || c isa Symbol || (isbits(c) && !(c isa Ptr))

function draft_tree(ir::RegionIR.IR, o, drafts::Dict{RegionIR.Value, SiteDraft}, elementwise::Bool, problems::Vector{String}, line::String)
    if !(o isa RegionIR.Value)
        c = constant_operand(ir, o)
        return is_literal(c) ? (:lit, c) : (:leaf, o)
    end
    T = RegionIR.type(ir, o)
    op = RegionIR.defining_op(ir, o)
    if op !== nothing && RegionIR.kind(ir, op) == k"julia.new"
        fields = collect(Any, RegionIR.operands(ir, op))[2:end]
        children(os, into) = Any[draft_tree(ir, c, drafts, into, problems, line) for c in os]
        if T <: Broadcast.Broadcasted || T <: Lazy
            f = constant_operand(ir, fields[T <: Lazy ? 1 : 2])
            F = Core.Typeof(f)
            (f isa Type || Base.issingletontype(F)) || push!(
                problems, "the function of the expression at $line is not a constant: a core cannot be passed a function that holds values"
            )
            args = tuple_elements(ir, fields[T <: Lazy ? 2 : 3])
            args === nothing && (push!(problems, "the arguments of the expression at $line are not known"); args = Any[])
            return (T <: Lazy ? :lz : :bc, F, children(args, !(T <: Lazy)))
        elseif T <: Operation
            return (:op, T, children(fields, false))
        elseif T <: Base.RefValue
            return (:ref, draft_tree(ir, fields[1], drafts, elementwise, problems, line))
        end
    end
    # An array that a stage before computes and nothing else uses is that
    # stage's expression, if a function of its elements is what is asked.
    draft = get(drafts, o, nothing)
    if draft !== nothing && elementwise && RegionIR.nuses(ir, o) == 1
        return (:fused, draft, o)
    end
    return (:leaf, o)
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
    kind === :inner && return tree_type!(leaves, tree[2])
    if kind === :leaf
        return Leaf{place!(leaves, tree[2])}
    end
    children = Tuple{Any[tree_type!(leaves, c) for c in tree[3]]...}
    return kind === :bc ? Bc{tree[2], children} : kind === :lz ? Lz{tree[2], children} : Op{tree[2], children}
end

# Whether code of the region `to` runs once at most for every time that code of
# `from` runs: `to` is `from` or inside it, and in no loop that `from` is not in.
function runs_once_before(ir::RegionIR.IR, from::RegionIR.Region, to::RegionIR.Region)
    r = to
    while r != from
        r == RegionIR.ROOT && return false
        RegionIR.kind(ir, RegionIR.owner(ir, r)) in (k"core.if", k"core.block") || return false
        r = RegionIR.parent_region(ir, r)
    end
    return true
end

# Whether everything that uses the array `v` is a stage or reads its size: it
# does not leave the function.
function stays_inside(ir::RegionIR.IR, v::RegionIR.Value, sites::Set{RegionIR.Op})
    for user in RegionIR.users(ir, v)
        user in sites && continue
        k = RegionIR.kind(ir, user)
        if k == k"julia.new" || called(ir, user) === Core.tuple
            stays_inside(ir, RegionIR.result(ir, user), sites) || return false
        elseif is_size_read(ir, user)
        else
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

# Whether `region` ends by throwing: its code is that of an error message.
function throws(ir::RegionIR.IR, region::RegionIR.Region)
    t = RegionIR.terminator(ir, region)
    (t !== nothing && RegionIR.kind(ir, t) == k"core.unreachable") || return false
    # The call before it does not return. A region whose branches all return
    # ends the same way, and is ordinary code.
    last = nothing
    for op in RegionIR.ops(ir, region)
        op == t || (last = op)
    end
    (last !== nothing && is_call(ir, last)) || return false
    results = RegionIR.results(ir, last)
    return length(results) == 1 && RegionIR.type(ir, results[1]) === Union{}
end

# What keeps the code of `region` from being a fused function, as messages.
function program_problems!(problems::Vector{String}, ir::RegionIR.IR, region::RegionIR.Region)
    throws(ir, region) && return problems
    for op in RegionIR.ops(ir, region)
        line = program_line(ir, op)
        if is_call(ir, op)
            f = called(ir, op)
            args = collect(Any, RegionIR.operands(ir, op, :args))
            type(o) = o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(constant_operand(ir, o))
            if f === site_value! || f === site_store! || f === split_value! || f isa Core.IntrinsicFunction
            elseif f === program_reads || (f === Core.getfield && type(args[1]) <: NPUArray && !is_size_read(ir, op))
                push!(
                    problems, "the code at $line reads the contents of an array: a fused function computes with sizes, \
                    integers and numbers only, and its launches are fixed before the NPU has computed"
                )
            elseif f === fuse_value || f === fuse_store!
                push!(problems, "the expression at $line is not one that the pass can read: its type is $(type(args[1]))")
            elseif f in PURE_BUILTINS
            elseif f === nothing
                push!(
                    problems, "the call at $line is of a function that the types of the arguments do not give: a fused \
                    function needs concrete types"
                )
            elseif RegionIR.kind(ir, op) == k"julia.call" && !(f isa Core.Builtin)
                push!(
                    problems, "the call of `$f` at $line has arguments of the types ($(join(map(type, args), ", "))), which do not \
                    give the method: a fused function needs concrete types"
                )
            else
                results = RegionIR.results(ir, op)
                (length(results) == 1 && RegionIR.type(ir, results[1]) === Union{}) || push!(
                    problems, "the call of `$f` at $line is neither a stage nor arithmetic on sizes, integers and numbers"
                )
            end
        elseif RegionIR.kind(ir, op) == k"julia.foreigncall"
            push!(problems, "the code at $line calls C: a fused function computes with sizes, integers and numbers only")
        end
        foreach(sub -> program_problems!(problems, ir, sub), RegionIR.regions(ir, op))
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
fused_name(f) = replace(string(nameof(f)), r"^#(.+?)##\d+$" => s"\1")

# The entry that is compiled: the fused function `f` with the recorder of the
# task before its arguments. `pad` is an argument that is not boxed, without
# which a compiled call of an opaque closure whose arguments are all boxed
# reads them wrongly (JuliaLang/julia#65933, fixed in 1.14).
@inline fused_entry(f::F, r::Recorder, pad::Int, args::Tuple) where {F} = f(args...)

"""
    FusedCode

A fused function compiled for the types of its arguments: `call`, the opaque
closure of the code that the pass made, the `slots` of arrays it keeps between
calls, its stages as text, and the IR before and after the pass, as text.
"""
struct FusedCode
    call::Any
    program::FusedProgram
    slots::Int
    world::UInt
    stages::Vector{String}
    before::String
    after::String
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

"""
    compile_fused(f, argtypes) -> FusedCode

Compile the fused function `f` for arguments of the types `argtypes`, a tuple
type. What it may not do is an error that names the lines.
"""
function compile_fused(@nospecialize(f), @nospecialize(argtypes::Type{<:Tuple}))
    world = Base.get_world_counter()
    signature = Tuple{Core.Typeof(f), Recorder, Int, argtypes}
    results = RegionIR.code_structured(fused_entry, signature; profile = :single_exit, interp = IRONInterpreter())
    length(results) == 1 || throw(ProgramError("expected one method of `$f` for $argtypes, found $(length(results))"))
    ir, rettype = only(results)
    RegionIR.dce!(ir)
    before = sprint(show, MIME"text/plain"(), ir)
    recorder = RegionIR.arguments(ir, RegionIR.ROOT)[3]
    problems = String[]
    found = RegionIR.Op[]
    RegionIR.walk(ir) do op
        called(ir, op) in (fuse_value, fuse_store!) && push!(found, op)
    end
    # The stages in the order of the code. `open` are those whose array a later
    # stage of the same region may take the expression of: none across a store
    # into an array that exists, which may be one that the expression reads.
    drafts = SiteDraft[]
    open = Dict{RegionIR.Value, SiteDraft}()
    fused = Set{SiteDraft}()
    for op in found
        args = collect(Any, RegionIR.operands(ir, op, :args))
        store = called(ir, op) === fuse_store!
        line = program_line(ir, op)
        region = RegionIR.def_region(ir, RegionIR.result(ir, op))
        here = filter(((v, d),) -> runs_once_before(ir, RegionIR.def_region(ir, v), region), open)
        tree = draft_tree(ir, args[store ? 2 : 1], here, true, problems, line)
        tree = splice_fused(tree, fused)
        draft = SiteDraft(op, tree, store, line)
        push!(drafts, draft)
        store ? empty!(open) : (open[RegionIR.result(ir, op)] = draft)
    end
    drafts = filter(d -> !(d in fused), drafts)
    sites = Set{RegionIR.Op}(d.op for d in drafts)
    union!(sites, (d.op for d in fused))
    stages, slots = String[], 0
    RegionIR.batch!(ir) do
        for draft in drafts
            op = draft.op
            leaves = Any[]
            T = tree_type!(leaves, draft.tree)
            type(o) = o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(constant_operand(ir, o))
            A = RegionIR.type(ir, RegionIR.result(ir, op))
            dest = draft.store ? first(RegionIR.operands(ir, op, :args)) : RegionIR.Literal(nothing)
            slot = (draft.store || !stays_inside(ir, RegionIR.result(ir, op), sites)) ? 0 : (slots += 1)
            where = draft.store ? "stored into an array of the caller" : slot == 0 ? "in a new array" : "in an array that is kept (slot $slot)"
            inner = inner_of(draft.tree)
            if inner === nothing
                site = Site{T}()
                given = draft.store ? Any[recorder, RegionIR.Literal(site), dest, leaves...] : Any[
                        recorder, RegionIR.Literal(site), RegionIR.Literal(slot), RegionIR.Literal(eltype(A)), RegionIR.Literal(Val(ndims(A))), leaves...,
                    ]
                target = draft.store ? site_store! : site_value!
                push!(stages, "$(draft.line): $(sprint(show, site)), $where")
            else
                # The expression of the operation, and the one around it with
                # the array of the operation as its first leaf.
                I = tree_type!(leaves, inner[2])
                mark = RegionIR.Literal(:between)
                O = tree_type!(Any[mark; leaves], without_inner(draft.tree, inner, (:leaf, mark)))
                B = RegionIR.type(ir, RegionIR.result(ir, inner[3].op))
                between = (slots += 1)
                given = Any[
                    recorder, RegionIR.Literal(Split{T, I, O}()), dest, RegionIR.Literal(slot), RegionIR.Literal(between),
                    RegionIR.Literal(eltype(A)), RegionIR.Literal(Val(ndims(A))), RegionIR.Literal(eltype(B)), RegionIR.Literal(Val(ndims(B))), leaves...,
                ]
                target = split_value!
                push!(
                    stages, "$(draft.line): $(sprint(show, Site{T}())), $where; or, if the operation does not take all of it for \
                    the sizes of a call, $(sprint(show, Site{I}())) in an array that is kept (slot $between) and then \
                    $(sprint(show, Site{O}())), where #1 is that array"
                )
            end
            types = Tuple{map(type, given)...}
            precompile(target, Tuple(types.parameters))
            mi = Base.method_instance(target, types)
            RegionIR.replace!(ir, op, k"julia.invoke", RegionIR.Literal(target), given...; attributes = (; target = mi))
        end
    end
    # What made the expressions of the stages is not used any more, and with
    # it the arrays of the stages that went into others.
    RegionIR.dce!(ir)
    for draft in sort!(collect(fused); by = d -> RegionIR.order(ir, d.op), rev = true)
        RegionIR.erase!(ir, draft.op)
        RegionIR.dce!(ir)
    end
    program_problems!(problems, ir, RegionIR.ROOT)
    (isempty(drafts) && isempty(problems)) && push!(problems, "it has no stage: no product, operation or broadcast of `NPUArray`s")
    isempty(problems) || throw(
        ProgramError("the fused function `$(fused_name(f))` cannot be compiled:\n" * join(("  - " * p for p in first_of_lines(problems)), "\n"))
    )
    after = sprint(show, MIME"text/plain"(), ir)
    RegionIR.expand_loops!(ir)
    call = program_closure(CC.IRCode(ir))
    return FusedCode(call, FusedProgram(), slots, world, stages, before, after)
end

# Replace the marks of `draft_tree` by the expressions of the stages they
# name, which are then no stages of their own (`fused`), where the result has
# one operation at most.
function splice_fused(tree, fused::Set{SiteDraft})
    marks = SiteDraft[]
    collect_marks!(marks, tree)
    own = operations_without_marks(tree)
    for draft in marks
        if own + operations(draft.tree) <= 1
            own += operations(draft.tree)
            push!(fused, draft)
        end
    end
    return resolve_marks(tree, fused)
end
function collect_marks!(marks::Vector{SiteDraft}, tree)
    tree[1] === :fused && return push!(marks, tree[2])
    tree[1] === :ref && return collect_marks!(marks, tree[2])
    tree[1] === :bc && foreach(c -> collect_marks!(marks, c), tree[3])
    return marks
end
operations_without_marks(tree) = tree[1] === :fused ? 0 : operations(tree)
function resolve_marks(tree, fused::Set{SiteDraft})
    kind = tree[1]
    if kind === :fused
        tree[2] in fused || return (:leaf, tree[3])
        inner = tree[2].tree
        return (operations(inner) == 1 && inner[1] !== :inner) ? (:inner, inner, tree[2]) : inner
    end
    kind === :ref && return (:ref, resolve_marks(tree[2], fused))
    kind === :bc && return (kind, tree[2], Any[resolve_marks(c, fused) for c in tree[3]])
    return tree
end

# --- a call --------------------------------------------------------------------------------------

# The types of the arguments `args`, where a type that is an argument is
# itself known: `Type{BFloat16}` and not `DataType`.
@inline types_of(args::Tuple) = Tuple{map(Core.Typeof, args)...}

# The compiled code of a signature, one place for each.
@generated code_slot(::Type{S}) where {S} = Ref{Any}(nothing)
const COMPILE_LOCK = ReentrantLock()

@noinline function compiled_code(slot::Base.RefValue{Any}, f::F, args::Tuple) where {F}
    return @lock COMPILE_LOCK begin
        code = slot[]
        if code === nothing || (code::FusedCode).world != Base.get_world_counter()
            code = slot[] = Base.invokelatest(compile_fused, f, types_of(args))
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
    raw = Ref{Any}(nothing)
    Base.ScopedValues.with(FUSED_RAW => raw) do
        f(args...)
    end
    raw[] === nothing && error("IRON: `$f` is no function defined with `@fuse` whose arguments have names")
    g, given = raw[]
    return compiled_code(code_slot(Tuple{Core.Typeof(g), types_of(given)}), g, given)
end
# Set while `fused_code` asks a function for what it is compiled from.
const FUSED_RAW = Base.ScopedValues.ScopedValue{Union{Nothing, Base.RefValue{Any}}}(nothing)

# The call of the compiled code, with its type known.
@inline call_compiled(call::C, f::F, r::Recorder, args::Tuple) where {C, F} = call(f, r, 0, args)

"""
    run_fused(f, args...)

Run the fused function `f` as the code that the pass makes of its typed code
(see [`compile_fused`](@ref)), and its stages as launches when it returns.
"""
function run_fused(f::F, args::Vararg{Any, N}) where {F, N}
    slot = code_slot(Tuple{F, types_of(args)})
    code = slot[]
    (code === nothing || (code::FusedCode).world != Base.get_world_counter()) && (code = compiled_code(slot, f, args))
    code = code::FusedCode
    storage = task_local_storage()
    r = get!(Recorder, storage, RECORDER_KEY)::Recorder
    r.depth == 0 || error("IRON: a fused function was called from another through a call that was not inlined")
    flush!()
    kept = get!(() -> Kept(code.slots), r.keeps, code.program)::Kept
    fill!(kept.counts, 0)
    r.kept = kept
    r.program, r.segment, r.depth = code.program, 0, 1
    Threads.atomic_add!(RECORDING, 1)
    try
        result = call_compiled(code.call, f, r, args)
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

"""
    fused(raw, queued, args...)

What a function definition under [`@fuse`](@ref) calls: `raw(args...)`, the
body as it is written, compiled by the pass with `IRON.FUSE_PASS`, and
`queued()`, the body as the macro rewrote it, otherwise.
"""
@inline function fused(raw::F, queued::Q, args::Vararg{Any, N}) where {F, Q, N}
    (FUSE_PASS[] && on_tiles()) || return fusing(queued)
    asked = FUSED_RAW[]
    asked === nothing || return (asked[] = (raw, args); nothing)
    return run_fused(raw, args...)
end

# A fused function called by another is part of the caller's.
Base.Experimental.@overlay IRONMethodTable @inline fused(raw::F, queued::Q, args::Vararg{Any, N}) where {F, Q, N} = raw(args...)
