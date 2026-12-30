# How the loops of a broadcast are emitted: with several vectors in each iteration, or as one loop over all
# columns (`emit_in_one_loop!`, at the end).
#
# Several vectors in an iteration:
#
# This is done where `unroll` of `nt.@compiler_options` asks for it. The core's compiler overlaps the iterations of a
# loop that carries its pointers (see `pointers.jl`) by itself, and most loops are faster with one vector in an
# iteration. Transposes are what it is for: that of 1024 `BFloat16` takes 246 cycles with four and 310 with one.
#
# The kernel IR keeps the loop that a broadcast is (`copyto!` of a broadcast,
# in `language.jl`), and so all that reads it does: `fuse_broadcasts!`, the
# plan of a core and its report. Only the code of a core differs.
# `emit_unrolled!` emits such a loop (a `LaneLoop`) with its body several
# times in an iteration, each for a counter further on:
#
# - The body of the outermost loop of the nest is repeated, and with it those
#   of the loops in it (the columns of four vectors of a tile of 16 rows, or
#   the same row of four columns of a taller one).
# - All loads of an iteration come before all its stores, as in the loop that
#   `fuse_broadcasts!` makes of several: no vector is loaded from where an
#   earlier iteration of the same loop has stored, or the plain loop would not
#   compute the broadcast either.
# - Iterations that do not fill the last group run in a plain loop after it.
#
# A body is repeated only while it is small (`UNROLLED_OPERATIONS`): the
# program memory of a core is 16 KiB, and a long body, such as one with
# products of `Float32`, fills the vector unit by itself and gains little.

# The operations of a nest up to which its body is in an iteration four
# times, and twice. A product of `Float32` counts as 42 operations, and four of them
# in an iteration were measured at 38 cycles a vector instead of 42: its
# chains of accumulators fill the registers of the vector unit, and the rest
# is stored and loaded again. An addition and `max` of `Float32` are 25.
const UNROLLED_OPERATIONS = Ref((32, 32))

# Add to `block` the loop over `bounds`, the operands from which, up to which and by which it counts, with the
# code `body`, which it ends. The loop has no results.
function push_loop!(kc::KernelContext, block::IR.Block, bounds, body::IR.Block)
    push!(body, scf.yield(IR.Value[]; location = loc(kc.ctx)))
    lower, upper, step = map(o -> read_operand!(kc, block, o), bounds)
    push!(block, scf.for_(lower, upper, step, IR.Value[]; region = region(body), results = IR.Type[], location = loc(kc.ctx)))
    return nothing
end

# The iterations of a loop over the constants `bounds`, exclusive of the upper one.
nest_trips((lower, upper, step, inclusive)) = max(0, cld(upper - lower + (inclusive ? 1 : 0), step))

# As how many operations `op` counts: a product of `Float32` lanes as those on the
# `BFloat16` limbs of its factors, which are fewer for one that was widened from
# `BFloat16` (as `is_widened` finds it in the MLIR) or is such a number (see `is_short_constant`).
function operations(ir::RegionIR.IR, op::RegionIR.Op)
    called(ir, op) === vfma && eltype(RegionIR.type(ir, RegionIR.result(ir, op))) === Float32 || return 1
    function has_one_limb(factor)
        is_short_constant(ir, factor) && return true
        d = RegionIR.def(ir, factor)
        return d isa RegionIR.ResultOf && called(ir, d.op) === vcast &&
            eltype(RegionIR.type(ir, RegionIR.operands(ir, d.op, :args)[2])) === BFloat16
    end
    return (42, 11, 1)[count(has_one_limb, RegionIR.operands(ir, op, :args)[1:2]) + 1]
end

# The operations of the bodies of a nest, without the loops in it and what ends a body.
function nest_operations(ir::RegionIR.IR, nest::LaneLoop)
    n = 0
    for loop in nest.loops
        r = RegionIR.region(ir, loop, :body)
        n += sum(o -> o == RegionIR.terminator(ir, r) || o in nest.loops ? 0 : operations(ir, o), RegionIR.ops(ir, r))
    end
    return n
end

"""
    unrolled_copies(ir, nest) -> Int

How often the body of the outermost loop of the nest `nest` of a broadcast is
in an iteration of the code of a core: 1 for the loop as it is.
"""
function unrolled_copies(ir::RegionIR.IR, nest::LaneLoop)
    all(b -> !b[4] && b[3] > 0, nest.bounds) || return 1
    four, two = UNROLLED_OPERATIONS[]
    n = nest_operations(ir, nest)
    most = n <= four ? 4 : n <= two ? 2 : 1
    most == 1 && return 1
    trips = nest_trips(nest.bounds[1])
    trips % most == 0 && return most
    # A loop in this one that divides is repeated when its turn comes.
    length(nest.loops) > 1 && nest_trips(nest.bounds[2]) % most == 0 && return 1
    trips >= 2 * most && return most
    return (trips >= 2 && trips % 2 == 0) ? 2 : 1
end

# Emit the loops of `nest` from `level` on into `block`, once for each of `copies`,
# the contexts that have the counters of the loops around: all that is not a
# store for every copy, then the stores.
function emit_copies!(copies::Vector{KernelContext}, block::IR.Block, nest::LaneLoop, level::Int)
    kc = first(copies)
    ir = kc.ir
    r = RegionIR.region(ir, nest.loops[level], :body)
    last = RegionIR.terminator(ir, r)
    inner = level < length(nest.loops) ? nest.loops[level + 1] : nothing
    for k in copies, o in RegionIR.ops(ir, r)
        (o == last || o == inner || o in nest.stores) && continue
        emit_op!(k, block, o)
    end
    if inner === nothing
        for k in copies, o in RegionIR.ops(ir, r)
            o in nest.stores && emit_op!(k, block, o)
        end
        return nothing
    end
    ri = RegionIR.region(ir, inner, :body)
    counter = only(RegionIR.arguments(ir, ri))
    index = IR.IndexType(; context = kc.ctx)
    body = IR.Block(IR.Type[index], [loc(kc.ctx)])
    inners = map(copies) do k
        k2 = copy(k)
        k2.values[counter] = IR.argument(body, 1)
        k2
    end
    emit_copies!(inners, body, nest, level + 1)
    return push_loop!(kc, block, map(role -> RegionIR.operand(ir, inner, role), (:lower, :upper, :step)), body)
end

# Emit the nest with `copies` bodies of its outermost loop in an iteration,
# for the counters from `lower` up to `upper`.
function emit_nest!(kc::KernelContext, block::IR.Block, nest::LaneLoop, copies::Int, lower::Int, upper::Int)
    ir = kc.ir
    step = nest.bounds[1][3]
    counter = only(RegionIR.arguments(ir, RegionIR.region(ir, nest.loops[1], :body)))
    index = IR.IndexType(; context = kc.ctx)
    body = IR.Block(IR.Type[index], [loc(kc.ctx)])
    contexts = map(0:(copies - 1)) do c
        k = copy(kc)
        first = IR.argument(body, 1)
        k.values[counter] = c == 0 ? first :
            push_result!(body, arith.addi(first, read_operand!(k, body, literal(c * step)); result = index, location = loc(kc.ctx)))
        k
    end
    emit_copies!(contexts, body, nest, 1)
    return push_loop!(kc, block, map(literal, (lower, upper, copies * step)), body)
end

"""
    emit_unrolled!(kc, block, op) -> Bool

Emit the loop `op` of a tile kernel with several bodies in an iteration, if it
is the loop of a broadcast, the kernel asks for it with `nt.@compiler_options` and
`unrolled_copies` says so, and return whether it was emitted.
"""
function emit_unrolled!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    em = emitted_plan(kc)
    (em !== nothing && em.plan.kernel.options.unroll) || return false
    ir = kc.ir
    nest = lane_loop(ir, op)
    nest === nothing && return false
    copies = unrolled_copies(ir, nest)
    copies == 1 && return false
    lower, upper, step, _ = nest.bounds[1]
    whole = lower + (nest_trips(nest.bounds[1]) ÷ copies) * copies * step
    emit_nest!(kc, block, nest, copies, lower, whole)
    whole < upper && emit_nest!(kc, block, nest, 1, whole, upper)
    return true
end

"""
    emit_in_one_loop!(kc, block, op) -> Bool

Emit the loop `op` over the columns of whole tiles, with one over the vectors of a column in it, as one loop
over all vectors of the tiles, if it is such a loop of a broadcast that computes lane by lane (see `is_straight`),
and return whether it was emitted. A core starts a loop anew for every column otherwise, which for two tiles of
64 x 16 `BFloat16` takes most of the time of their sum. The kernel IR keeps the two loops, which all that reads it knows.
"""
function emit_in_one_loop!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    em, ir = emitted_plan(kc), kc.ir
    nest = em === nothing ? nothing : lane_loop(ir, op)
    (nest !== nothing && length(nest.loops) == 2) || return false
    accesses = [nest.loads; nest.stores]
    # Tiles in strips that are not read straight through have no column after the other.
    any(o -> o in em.plan.strips && !(o in em.plan.straight), accesses) && return false
    is_straight(ir, nest) || return false
    columns, rows = (RegionIR.region(ir, loop, :body) for loop in nest.loops)
    tile, (row, _) = accessed(ir, first(accesses))
    row == only(RegionIR.arguments(ir, rows)) || return false
    # The vectors of all columns are rows of the first one.
    k = copy(kc)
    k.values[only(RegionIR.arguments(ir, columns))] = read_operand!(kc, block, literal(1))
    for o in RegionIR.ops(ir, columns)
        o == RegionIR.terminator(ir, columns) || o in nest.loops || emit_op!(k, block, o)
    end
    body, _ = build_body!(k, rows)
    push_loop!(kc, block, map(literal, (1, length(RegionIR.type(ir, tile)) + 1, last(nest.bounds)[3])), body)
    return true
end
