# The pass over the typed code of a fused function: it marks the stages, joins
# them, finds the arrays that are kept, and lowers the stages to stores.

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
# Whether `frame` says only where its method is defined, or the macro around that.
# A method that a macro defines, as `@fuse` does, has that line on Julia 1.14, and
# the line of its code is in the frame of the macro, which is the next one.
function only_defines(frame, next)
    m = frame.method isa Core.MethodInstance ? frame.method.def : frame.method
    return m isa Method && frame.line <= m.line && next.method === Symbol("macro expansion") && next.file == frame.file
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
    for (i, frame) in enumerate(frames)
        i < length(frames) && only_defines(frame, frames[i + 1]) && continue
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
        return Leaf{position!(leaves, tree[2])}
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
An expression without an operation is also put into the later stage in place of
the first array of its operation, if that takes it (see [`IRON.takes_inner`](@ref)).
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
        tree, dest, attributes = stage_parts(ir, later)
        o = inner_leaf(followed, tree)
        earlier = o === nothing || o === dest ? nothing : joins(o)
        earlier === nothing && continue
        inner = first(stage_parts(ir, earlier))
        operations(inner) == 0 || continue
        trial = with_operand(tree, o, inner)
        # The operation and the expression around it may take the array too.
        left = Any[]
        tree_type!(left, trial)
        any(l -> l === o, left) && continue
        set_stage!(ir, later, trial, dest, attributes.kept, attributes.joined || dest !== nothing)
        RegionIR.erase!(ir, earlier)
    end
    return ir
end

# The first array of the operation of `tree`, or `nothing` if the operation takes no expression in its place.
function inner_leaf(followed::Vector{Any}, tree)
    found = operations!(Any[], tree)
    (length(found) == 1 && only(found)[1] === :op) || return nothing
    O = only(found)[2]
    follows!(followed, takes_inner, Tuple{Type{O}})
    i = takes_inner(O) ? findfirst(A -> A <: NPUArray, fieldtypes(O)) : nothing
    i === nothing && return nothing
    A, c = fieldtype(O, i), only(found)[3][i]
    return c[1] === :leaf && with_field_type(O, i, Unevaluated{eltype(A), ndims(A)}) !== nothing ? c[2] : nothing
end
# `tree` with `inner` in place of the array `o` of its operation, where that has it first.
function with_operand(tree, o, inner)
    kind = tree[1]
    if kind === :op
        i = findfirst(c -> c[1] === :leaf && c[2] === o, tree[3])
        return (:op, tree[2], Any[k == i ? inner : c for (k, c) in enumerate(tree[3])])
    end
    kind === :ref && return (:ref, with_operand(tree[2], o, inner))
    kind === :bc && return (:bc, tree[2], Any[with_operand(c, o, inner) for c in tree[3]])
    return tree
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
