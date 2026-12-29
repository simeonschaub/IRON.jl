# Several vectors in each iteration of the loop of a broadcast.
#
# A loop that loads, computes and stores one vector in an iteration costs a
# core far more than its instructions: every iteration waits for its load,
# and the loop of a `Float32` addition takes 11 cycles a vector. With the
# vectors of four columns in an iteration the core starts the next loads
# while one is on its way, and the same addition takes 2.5, or 5 where the
# result is stored in the tile that is loaded: the core's compiler then keeps
# the loads of an iteration behind the stores of the one before.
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

# The iterations of a loop over the constants `bounds`, exclusive of the upper one.
nest_trips((lower, upper, step, inclusive)) = max(0, cld(upper - lower + (inclusive ? 1 : 0), step))

# As how many operations `op` counts: a product of `Float32` lanes as those on the
# `BFloat16` limbs of its factors, which are fewer for one that was widened from
# `BFloat16` (as `is_widened` finds it in the MLIR).
function operations(ir::RegionIR.IR, op::RegionIR.Op)
    called(ir, op) === vfma && eltype(RegionIR.type(ir, RegionIR.result(ir, op))) === Float32 || return 1
    function widened(factor)
        d = RegionIR.def(ir, factor)
        return d isa RegionIR.ResultOf && called(ir, d.op) === vcast &&
            eltype(RegionIR.type(ir, RegionIR.operands(ir, d.op, :args)[2])) === BFloat16
    end
    return (42, 11, 1)[count(widened, RegionIR.operands(ir, op, :args)[1:2]) + 1]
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
    push!(body, scf.yield(IR.Value[]; location = loc(kc.ctx)))
    bound(role) = read_operand!(kc, block, RegionIR.operand(ir, inner, role))
    push!(
        block, scf.for_(
            bound(:lower), bound(:upper), bound(:step), IR.Value[];
            region = region(body), results = IR.Type[], location = loc(kc.ctx),
        )
    )
    return nothing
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
    push!(body, scf.yield(IR.Value[]; location = loc(kc.ctx)))
    bound(n) = read_operand!(kc, block, literal(n))
    push!(
        block, scf.for_(
            bound(lower), bound(upper), bound(copies * step), IR.Value[];
            region = region(body), results = IR.Type[], location = loc(kc.ctx),
        )
    )
    return nothing
end

"""
    emit_unrolled!(kc, block, op) -> Bool

Emit the loop `op` of a tile kernel with several bodies in an iteration, if it
is the loop of a broadcast, `unrolled_copies` says so and the design is made with
`unroll` (see [`generate_mlir`](@ref)), and return whether it was emitted.
"""
function emit_unrolled!(kc::KernelContext, block::IR.Block, op::RegionIR.Op)
    (emitted_plan(kc) === nothing || (in_core(kc) && !kc.core.design.unroll)) && return false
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
