# Loops over tuples in a fused function, written out before inference.
#
# A stage has to be at a fixed place of the code, and a loop over the layers
# of a network is none. Where the number of iterations is known from the type
# of what is iterated (a tuple, a `NamedTuple`, `zip` and `enumerate` of
# those), the loop is peeled in the lowered code of its method, before it is
# inferred: its statements are copied as many times in front of it, each copy
# ending where the next begins.
#
#     peeled_loops(interp, mi, src)    the code of a method with such loops peeled
#     tuple_loops(src)                 the `for` loops of lowered code
#     peel!(src, loop, n)              `n` copies of the statements of one
#
# Lowered code keeps its variables in slots, so the copies are the program
# itself whatever the body does: assignments, `break`, `continue`, `try`,
# closures and macros need no thought. The loop stays behind the copies. In
# each copy the state of `iterate` is a constant, so inference gives every
# copy the types of its own element, finds that `iterate` returns `nothing`
# after the last, and drops the loop that is left. The method itself is not
# changed: it runs as it is written wherever the pass does not compile it.

# A `for` loop of lowered code: `header` is the statement `state = iterate(x)`,
# `first:last` are the statements that are repeated, from the one after the
# test of the header to the jump back, and `latch` is the statement
# `state = iterate(x, s)` among them.
struct LoweredLoop
    header::Int
    first::Int
    last::Int
    latch::Int
end

is_iterate(@nospecialize(f)) = f isa GlobalRef && f.name === :iterate && f.mod === Base

# The loops of `code` as lowering writes them, with the statements that test
# the state after each `iterate`:
#
#     h    state = Base.iterate(x)
#          ... goto #exit if not %b
#     f    ...                              the first statement that is repeated
#     l    state = Base.iterate(x, %s)
#          ... goto #exit if not %d
#          goto #f
function tuple_loops(code::Vector{Any})
    loops = LoweredLoop[]
    for (h, stmt) in enumerate(code)
        (Meta.isexpr(stmt, :(=), 2) && stmt.args[1] isa Core.SlotNumber) || continue
        call = stmt.args[2]
        (Meta.isexpr(call, :call, 2) && is_iterate(call.args[1])) || continue
        slot, x = stmt.args[1], call.args[2]
        t = findfirst(i -> code[i] isa Core.GotoIfNot, (h + 1):min(h + 6, length(code)))
        t === nothing && continue
        test = code[h + t]
        first = h + t + 1
        # The jump back of this loop: `continue` jumps to the latch, and a
        # loop inside to its own first statement.
        back = findfirst(i -> i > first && code[i] isa Core.GotoNode && code[i].label == first, eachindex(code))
        back === nothing && continue
        (code[back - 1] isa Core.GotoIfNot && code[back - 1].dest == test.dest && test.dest > back) || continue
        l = findlast((first + 1):(back - 2)) do i
            latch = code[i]
            Meta.isexpr(latch, :(=), 2) && latch.args[1] == slot && Meta.isexpr(latch.args[2], :call, 3) &&
                is_iterate(latch.args[2].args[1]) && latch.args[2].args[2] == x
        end
        (l === nothing || first + l < back - 6) && continue
        push!(loops, LoweredLoop(h, first, back, first + l))
    end
    return loops
end

# Calls `f` with every SSA value and every label of the statement `stmt` and
# returns the statement with what `f` gave for them: `f(:ssa, id)` and
# `f(:label, n)`.
function renumbered(f, @nospecialize(stmt))
    if stmt isa Core.SSAValue
        return Core.SSAValue(f(:ssa, stmt.id))
    elseif stmt isa Core.GotoNode
        return Core.GotoNode(f(:label, stmt.label))
    elseif stmt isa Core.GotoIfNot
        return Core.GotoIfNot(renumbered(f, stmt.cond), f(:label, stmt.dest))
    elseif stmt isa Core.ReturnNode
        return isdefined(stmt, :val) ? Core.ReturnNode(renumbered(f, stmt.val)) : stmt
    elseif stmt isa Core.EnterNode
        dest = stmt.catch_dest == 0 ? 0 : f(:label, stmt.catch_dest)
        return isdefined(stmt, :scope) ? Core.EnterNode(dest, renumbered(f, stmt.scope)) : Core.EnterNode(dest)
    elseif stmt isa Expr
        return Expr(stmt.head, Any[renumbered(f, a) for a in stmt.args]...)
    end
    return stmt
end

# Whether the statements of `loop` can be copied: nothing outside of them jumps
# into them or uses a value of theirs.
function is_closed(code::Vector{Any}, loop::LoweredLoop)
    inside = loop.first:loop.last
    closed = true
    for (i, stmt) in enumerate(code)
        i in inside && continue
        renumbered(stmt) do kind, n
            kind === :ssa && n in inside && (closed = false)
            kind === :label && n in inside && n != loop.first && (closed = false)
            n
        end
    end
    return closed
end

# The line of every statement of `src`, as three numbers each.
function code_lines(src::Core.CodeInfo)
    n = length(src.code)
    lines = Vector{Int32}(undef, 3 * n)
    for i in 1:n
        lines[(3 * i - 2):(3 * i)] .= ccall(:jl_uncompress1_codeloc, NTuple{3, Int32}, (Any, Int), src.debuginfo.codelocs, i)
    end
    return lines
end
function set_lines!(src::Core.CodeInfo, lines::Vector{Int32})
    old = src.debuginfo
    firstline = ccall(:jl_uncompress1_codeloc, NTuple{3, Int32}, (Any, Int), old.codelocs, 0)[1]
    compressed = ccall(:jl_compress_codelocs, Any, (Int32, Any, Int), firstline, lines, length(src.code))::String
    src.debuginfo = Core.DebugInfo(old.def, old.linetable, old.edges, compressed)
    return src
end

const SLOT_ASSIGNED_ONCE = 0x10

"""
    peel!(src, loop, n) -> src

Copy the statements of `loop` `n` times in front of it in the lowered code
`src`. A copy ends where the next begins, and the last where the loop does:
the code does what it did before.
"""
function peel!(src::Core.CodeInfo, loop::LoweredLoop, n::Int)
    code = src.code
    first, last = loop.first, loop.last
    size = last - first + 1
    added = n * size
    lines = code_lines(src)
    copies, flags, copied_lines = Any[], UInt32[], Int32[]
    for c in 1:n
        by = (c - 1) * size
        for i in first:last
            stmt = renumbered(code[i]) do kind, m
                if kind === :ssa
                    m in first:last ? m + by : m
                else
                    # The jump back is one to the next copy, or to the loop.
                    m == first ? first + c * size : m in first:last ? m + by : m > last ? m + added : m
                end
            end
            push!(copies, stmt)
            push!(flags, src.ssaflags[i])
            append!(copied_lines, @view lines[(3 * i - 2):(3 * i)])
            if Meta.isexpr(stmt, :(=), 2) && stmt.args[1] isa Core.SlotNumber
                src.slotflags[stmt.args[1].id] &= ~SLOT_ASSIGNED_ONCE
            end
        end
    end
    for i in eachindex(code)
        inside = i in first:last
        code[i] = renumbered(code[i]) do kind, m
            if kind === :ssa
                m >= first ? m + added : m
            else
                m > first || (m == first && inside) ? m + added : m
            end
        end
    end
    splice!(code, first:(first - 1), copies)
    splice!(src.ssaflags, first:(first - 1), flags)
    splice!(lines, (3 * first - 2):(3 * first - 3), copied_lines)
    src.ssavaluetypes = length(code)
    return set_lines!(src, lines)
end

# The most iterations of a loop that is peeled, and the most statements that
# the peeled loops of one method may add.
const MOST_PEELED = 256
const MOST_PEELED_STATEMENTS = 50_000

"""
    iterations(T) -> Union{Int, Nothing}

How many elements an iterator of the type `T` has, if the type says so: a
tuple, a `NamedTuple`, and `zip`, `enumerate`, `pairs` and
`Iterators.reverse` of those. For `zip` it is the fewest of those that say
it. `nothing` otherwise.
"""
function iterations(@nospecialize(T))
    T isa DataType || return nothing
    if T <: Tuple
        (isempty(T.parameters) || !Base.isvarargtype(T.parameters[end])) || return nothing
        return length(T.parameters)
    elseif T <: NamedTuple
        return isconcretetype(T) ? fieldcount(T) : nothing
    elseif T <: Base.Iterators.Zip
        Is = fieldtype(T, :is)
        Is isa DataType || return nothing
        counts = Int[n for n in Any[iterations(I) for I in Is.parameters] if n !== nothing]
        return isempty(counts) ? nothing : minimum(counts)
    elseif T <: Union{Base.Iterators.Enumerate, Base.Iterators.Reverse}
        return iterations(fieldtype(T, :itr))
    elseif T <: Base.Pairs
        return iterations(fieldtype(T, :data))
    end
    return nothing
end

"""
    peel_loops!(types, src) -> src

Peel the loops of the lowered code `src` whose number of iterations the type
of what they iterate gives (see [`iterations`](@ref), [`peel!`](@ref)).
`types(src)` gives the types of the statements of `src` as inference finds
them, or `nothing`. A loop inside a peeled one may have the type of what it
iterates only in the copies, so the code is inferred and peeled until nothing
is left to peel.
"""
function peel_loops!(types, src::Core.CodeInfo)
    # The headers of the loops that are left behind their copies.
    done = Int[]
    budget = MOST_PEELED_STATEMENTS
    for round in 1:MOST_PEELING_ROUNDS
        found = Tuple{Int, Int}[]
        candidates = LoweredLoop[loop for loop in tuple_loops(src.code) if !(loop.header in done)]
        isempty(candidates) && break
        inferred = types(src)
        inferred === nothing && break
        for loop in candidates
            x = src.code[loop.header].args[2].args[2]
            x isa Core.SSAValue || continue
            T = inferred[x.id]
            T === CC.NOT_FOUND && continue
            n = iterations(CC.widenconst(T))
            (n === nothing || n > MOST_PEELED) && continue
            is_closed(src.code, loop) || continue
            push!(found, (loop.header, n))
        end
        # From the last to the first, so that the headers of the others stay
        # where they are; a loop around one that was peeled has grown by it,
        # and is looked up again.
        grown = 0
        for (header, n) in Iterators.reverse(found)
            loop = only(l for l in tuple_loops(src.code) if l.header == header)
            size = loop.last - loop.first + 1
            cost = n * size
            cost <= budget || continue
            budget -= cost
            peel!(src, loop, n)
            # The loops that were peeled before: those in a copy are in every copy.
            moved = Int[]
            for d in done
                if d < loop.first
                    push!(moved, d)
                elseif d <= loop.last
                    append!(moved, d .+ (0:n) .* size)
                else
                    push!(moved, d + cost)
                end
            end
            done = push!(moved, header)
            grown += cost
        end
        grown == 0 && break
    end
    return src
end
const MOST_PEELING_ROUNDS = 8

# The types of the statements of the lowered code `src` of `mi`, as inference
# with `interp` gives them, or `nothing`. Nothing of it is kept but what it
# infers of the methods that the code calls.
function statement_types(interp::CC.AbstractInterpreter, mi::Core.MethodInstance, src::Core.CodeInfo)
    result = CC.InferenceResult(mi, CC.typeinf_lattice(interp))
    frame = CC.InferenceState(result, copy(src), CC.CACHE_MODE_NULL, interp)
    frame === nothing && return nothing
    CC.typeinf(interp, frame)
    CC.is_inferred(frame) || return nothing
    return frame.ssavaluetypes
end

# The methods whose loops are being peeled by the task: the inference that
# finds the types of what they iterate takes them as they are.
const PEELING_KEY = :IRON_peeling
# The peeled code of a method instance and the world age it was made in.
const PEELED = IdDict{Core.MethodInstance, Tuple{UInt, Core.CodeInfo}}()
const PEELED_LOCK = ReentrantLock()

"""
    peeled_loops(interp, mi, src) -> CodeInfo

The lowered code `src` of the method instance `mi` with its loops over tuples
peeled (see [`peel_loops!`](@ref)), for the interpreter of fused functions.
Only methods that are called with arrays of the NPU are looked at.
"""
function peeled_loops(interp::IRONInterpreter, mi::Core.MethodInstance, src::Core.CodeInfo)
    mi.def isa Method || return src
    isempty(tuple_loops(src.code)) && return src
    concerns_arrays(mi.specTypes, 0) || return src
    world = CC.get_inference_world(interp)
    kept = @lock PEELED_LOCK get(PEELED, mi, nothing)
    (kept !== nothing && kept[1] == world) && return copy(kept[2])
    peeling = get!(() -> Base.IdSet{Core.MethodInstance}(), task_local_storage(), PEELING_KEY)::Base.IdSet{Core.MethodInstance}
    mi in peeling && return src
    push!(peeling, mi)
    try
        peel_loops!(code -> statement_types(interp, mi, code), src)
        @lock PEELED_LOCK PEELED[mi] = (world, copy(src))
        return src
    finally
        delete!(peeling, mi)
    end
end

function CC.InferenceState(result::CC.InferenceResult, cache_mode::UInt8, interp::IRONInterpreter)
    world = CC.get_inference_world(interp)
    mi = result.linfo
    src = CC.retrieve_code_info(mi, world)
    src === nothing && return nothing
    CC.maybe_validate_code(mi, src, "lowered")
    interp.fused && (src = peeled_loops(interp, mi, src))
    return CC.InferenceState(result, src, cache_mode, interp)
end

"""
    peeled_code(f, types) -> CodeInfo

The lowered code of the method of `f` for arguments of the tuple type
`types`, with its loops peeled as the pass peels them.
"""
function peeled_code(@nospecialize(f), @nospecialize(types::Type{<:Tuple}))
    world = Base.get_world_counter()
    mi = Base.method_instance(f, types; world)
    src = CC.retrieve_code_info(mi, world)
    interp = CC.NativeInterpreter(world)
    return peel_loops!(code -> statement_types(interp, mi, code), src)
end

"""
    peeled_function(f, types) -> OpaqueClosure

The method of `f` for arguments of the tuple type `types` with its loops
peeled (see [`peeled_code`](@ref)), as a function of those arguments. For
tests: it has to do what `f` does. `f` captures nothing.
"""
function peeled_function(@nospecialize(f), @nospecialize(types::Type{<:Tuple}))
    src = peeled_code(f, types)
    return Base.Experimental.generate_opaque_closure(types, Union{}, Any, src, Int(src.nargs) - 1, false; isinferred = false)
end
