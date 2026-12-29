# Code of a tile kernel that repeats what other code of it does, which a core has
# once. The file is part of IRON, as `lower.jl` is.
#
# A kernel that places its last tiles otherwise than the ones before them, or
# all of them otherwise for few columns, calls the same code in a loop, after
# the loop and in the other branch. Only the host computes where a tile is in
# its array, so for a core these are iterations of one loop.

# How often code is run, in values that are known when a launch starts: `trips`
# of the loop `loop`, `sum` more often than `a`, or as `a` or `b` says by `cond`.
struct Repeats
    how::Symbol                         # :none, :trips, :sum or :either
    of::Any                             # the loop, the number of more runs, or the condition
    a::Union{Nothing, Repeats}
    b::Union{Nothing, Repeats}
end
const NO_REPEATS = Repeats(:none, nothing, nothing, nothing)

# The operations of `region` that a core has code for.
core_ops(plan::CorePlan, region::RegionIR.Region) =
    RegionIR.Op[op for op in RegionIR.ops(plan.kernel.ir, region) if !(op in plan.skipped)]

# Whether a core has the operand `o` when a stage starts.
is_sent(plan::CorePlan, o) = constant_operand(plan.kernel.ir, o) !== nothing || o in plan.fields

# Whether nothing but where tiles are in their arrays is computed from `v`.
function only_places(plan::CorePlan, v::RegionIR.Value)
    ir = plan.kernel.ir
    return all(u -> u.op in plan.skipped || is_index_use(ir, u), RegionIR.uses(ir, v))
end

"""
    repeated_code(plan, op) -> (; body, repeats, copies) or nothing

What the branch `op` of a kernel is for a core if it is the same code a number
of times: the loop `body` whose body that code is, how often it is run, and how
many `copies` of it the kernel has. `nothing` if it is anything else.
"""
function repeated_code(plan::CorePlan, op::RegionIR.Op)
    ir = plan.kernel.ir
    (RegionIR.kind(ir, op) == k"core.if" && plain_op(plan, op) && isempty(RegionIR.results(ir, op))) || return nothing
    cond = RegionIR.operand(ir, op, :cond)
    is_sent(plan, cond) || return nothing
    yes, no = (repeated_region(plan, RegionIR.region(ir, op, name)) for name in (:then, :else))
    (yes === nothing || no === nothing) && return nothing
    body = yes.body === nothing ? no.body : yes.body
    if yes.body !== nothing && no.body !== nothing
        same_code(plan, loop_ops(plan, yes.body), loop_ops(plan, no.body)) || return nothing
    end
    return (; body, repeats = Repeats(:either, cond, yes.repeats, no.repeats), copies = yes.copies + no.copies)
end

# Whether nothing is done before or after `op` besides its own code.
plain_op(plan::CorePlan, op::RegionIR.Op) = !haskey(plan.releases, op) && !haskey(plan.conversions, op)

# The code of the body of `loop`, without the end of it.
loop_ops(plan::CorePlan, loop::RegionIR.Op) = core_ops(plan, RegionIR.region(plan.kernel.ir, loop, :body))[1:(end - 1)]

# `repeated_code` of a region: one loop or branch, and then the same code again.
function repeated_region(plan::CorePlan, region::RegionIR.Region)
    ir = plan.kernel.ir
    ops = core_ops(plan, region)[1:(end - 1)]
    isempty(ops) && return (; body = nothing, repeats = NO_REPEATS, copies = 0)
    first_op = popfirst!(ops)
    found = is_counted(plan, first_op) ? (; body = first_op, repeats = Repeats(:trips, first_op, nothing, nothing), copies = 1) :
        repeated_code(plan, first_op)
    (found === nothing || found.body === nothing) && return nothing
    isempty(ops) && return found
    code = loop_ops(plan, found.body)
    (!isempty(code) && length(ops) % length(code) == 0) || return nothing
    again = collect(Iterators.partition(ops, length(code)))
    all(part -> same_code(plan, code, part), again) || return nothing
    return (; found.body, repeats = Repeats(:sum, length(again), found.repeats, nothing), copies = found.copies + length(again))
end

# Whether `op` is a loop that carries nothing, whose code is the same in every
# iteration, and of which the core knows how many there are.
function is_counted(plan::CorePlan, op::RegionIR.Op)
    ir = plan.kernel.ir
    (RegionIR.kind(ir, op) == k"scf.for" && plain_op(plan, op) && isempty(RegionIR.results(ir, op))) || return false
    counter = only(RegionIR.arguments(ir, RegionIR.region(ir, op, :body)))
    return RegionIR.type(ir, counter) === Int && constant_operand(ir, RegionIR.operand(ir, op, :step)) === 1 &&
        all(name -> is_sent(plan, RegionIR.operand(ir, op, name)), (:lower, :upper)) && only_places(plan, counter)
end

# --- comparing code ---------------------------------------------------------------------

# Whether a core does the same for the operations `code` and `other`, but for
# where the host has their tiles.
function same_code(plan::CorePlan, code, other)
    return same_ops(plan, code, other, Dict{RegionIR.Value, RegionIR.Value}())
end

function same_ops(plan::CorePlan, code, other, same::Dict{RegionIR.Value, RegionIR.Value})
    return length(code) == length(other) && all(((x, y),) -> same_op(plan, x, y, same), zip(code, other))
end

function same_op(plan::CorePlan, x::RegionIR.Op, y::RegionIR.Op, same)
    ir = plan.kernel.ir
    k = RegionIR.kind(ir, x)
    k == RegionIR.kind(ir, y) || return false
    moves = k == k"nputile.load" || k == k"nputile.store"
    # How tiles are placed in their array are attributes of these.
    (moves || RegionIR.attributes(ir, x) === RegionIR.attributes(ir, y)) || return false
    given, others = collect(RegionIR.operands(ir, x)), collect(RegionIR.operands(ir, y))
    length(given) == length(others) || return false
    for (i, (o, p)) in enumerate(zip(given, others))
        moves && is_index_use(ir, RegionIR.Use(x, i)) && continue
        same_operand(plan, o, p, same) || return false
    end
    same_plan(plan, x, y, same) || return false
    regions, others = collect(RegionIR.regions(ir, x)), collect(RegionIR.regions(ir, y))
    length(regions) == length(others) || return false
    for (r, s) in zip(regions, others)
        pair_values!(same, ir, RegionIR.arguments(ir, r), RegionIR.arguments(ir, s)) || return false
        same_ops(plan, core_ops(plan, r), core_ops(plan, s), same) || return false
    end
    return pair_values!(same, ir, RegionIR.results(ir, x), RegionIR.results(ir, y))
end

# Note that each of `values` is what the one of `others` is in the other code.
function pair_values!(same, ir::RegionIR.IR, values, others)
    length(values) == length(others) || return false
    for (v, w) in zip(values, others)
        RegionIR.type(ir, v) === RegionIR.type(ir, w) || return false
        same[v] = w
    end
    return true
end

function same_operand(plan::CorePlan, o, p, same)
    (o isa RegionIR.Value && p isa RegionIR.Value) || return o === p
    haskey(same, o) && return same[o] == p
    return o == p || same_sent(plan, o, p, same)
end

# Whether `op`, or an operation that it is inside of, is not compiled for a core.
function is_skipped(plan::CorePlan, op::RegionIR.Op)
    ir = plan.kernel.ir
    while op !== nothing
        op in plan.skipped && return true
        op = RegionIR.owner(ir, parent(ir, op))
    end
    return false
end

# Whether the values `v` and `w`, which the host computes, are computed the same way.
function same_sent(plan::CorePlan, v::RegionIR.Value, w::RegionIR.Value, same)
    ir = plan.kernel.ir
    x, y = defined_by(ir, v), defined_by(ir, w)
    (x !== nothing && y !== nothing && is_skipped(plan, x) && is_skipped(plan, y)) || return false
    k = RegionIR.kind(ir, x)
    (k == RegionIR.kind(ir, y) && RegionIR.attributes(ir, x) === RegionIR.attributes(ir, y)) || return false
    # A result, and not the argument of a region.
    index = findfirst(==(v), RegionIR.results(ir, x))
    (index !== nothing && index == findfirst(==(w), RegionIR.results(ir, y))) || return false
    alike(a, b) = length(a) == length(b) && all(((o, p),) -> same_operand(plan, o, p, same), zip(a, b))
    alike(collect(RegionIR.operands(ir, x)), collect(RegionIR.operands(ir, y))) || return false
    # A branch of the host's is what each side of it gives.
    regions, others = collect(RegionIR.regions(ir, x)), collect(RegionIR.regions(ir, y))
    (isempty(regions) || k == k"core.if") || return false
    if !(length(regions) == length(others) && all(((r, s),) -> alike(collect(yielded(ir, r)), collect(yielded(ir, s))), zip(regions, others)))
        return false
    end
    RegionIR.type(ir, v) === RegionIR.type(ir, w) || return false
    same[v] = w
    return true
end

# Whether `plan` has the tiles of `x` and `y` in the same kind of memory, and
# does the same before and after them.
function same_plan(plan::CorePlan, x::RegionIR.Op, y::RegionIR.Op, same)
    both(table) = (get(table, x, nothing), get(table, y, nothing))
    agree(f, table) = ((a, b) = both(table); a === nothing ? b === nothing : b !== nothing && f(a, b))
    matches(v, w) = same_operand(plan, v, w, same)
    all(ops -> (x in ops) == (y in ops), (plan.strips, plan.straight, keys(plan.fresh), values(plan.fresh))) || return false
    return agree((a, b) -> a.slot == b.slot && a.chunks == b.chunks && (a.hold == 0) == (b.hold == 0), plan.loads) &&
        agree((a, b) -> (a == 0) == (b == 0), plan.tiles) &&
        agree((a, b) -> a.chunks == b.chunks && a.bound == b.bound, plan.stores) &&
        agree(==, plan.releases) && agree(==, plan.inserted) &&
        agree((a, b) -> last(a) == last(b) && matches(first(a), first(b)), plan.moved) &&
        agree(matches, plan.aliases) &&
        agree((a, b) -> length(a) == length(b) && all(((c, d),) -> last(c) == last(d) && matches(first(c), first(d)), zip(a, b)), plan.conversions)
end

# --- emitting it --------------------------------------------------------------------------

@inline loop_trips(lower::Int, upper::Int, inclusive::Bool) = max(upper - lower + inclusive, 0)
@inline run_more(runs::Int, more::Int) = runs + more
@inline either_runs(cond::Bool, yes::Int, no::Int) = ifelse(cond, yes, no)

# How often code is run, as a constant or as the pair that `emit_helper!` takes.
function emit_repeats!(kc::KernelContext, block::IR.Block, r::Repeats)
    ir = kc.ir
    function given(o)
        c = constant_operand(ir, o)
        return c === nothing ? RegionIR.type(ir, o) => lookup!(kc, block, o) : c
    end
    compute(f, args...) = any(a -> a isa Pair, args) ? Int => emit_helper!(kc, block, f, args...) : f(args...)
    r.how === :none && return 0
    if r.how === :trips
        lower, upper = (given(RegionIR.operand(ir, r.of, name)) for name in (:lower, :upper))
        return compute(loop_trips, lower, upper, RegionIR.attributes(ir, r.of).inclusive)
    end
    r.how === :sum && return compute(run_more, emit_repeats!(kc, block, r.a), r.of)
    return compute(either_runs, given(r.of), emit_repeats!(kc, block, r.a), emit_repeats!(kc, block, r.b))
end

# Emit the branch `op` as one loop, if it is the same code more than once, and
# return whether it was.
function emit_repeated!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    em = emitted_plan(kc)
    em === nothing && return false
    found = repeated_code(em.plan, op)
    (found === nothing || found.copies < 2) && return false
    runs = emit_repeats!(kc, block, found.repeats)
    upper = runs isa Pair ? last(runs) : read_operand!(kc, block, literal(runs))
    lower, step = read_operand!(kc, block, literal(0)), read_operand!(kc, block, literal(1))
    r = RegionIR.region(kc.ir, found.body, :body)
    body, inner = build_body!(kc, r)
    emit_yield!(inner, body, r, ())
    push!(block, scf.for_(lower, upper, step, IR.Value[]; region = region(body), results = IR.Type[], location = loc(kc.ctx)))
    return true
end
