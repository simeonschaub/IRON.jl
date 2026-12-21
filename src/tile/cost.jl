# What a launch of tile kernels is estimated to take, from what is known on the
# host before anything is built: the transfers of its sequence, the bytes its
# busiest column of cores is sent and sends, and the operations a core runs.
#
#     launch_estimate(stages, sizes, eltypes) -> LaunchEstimate
#     estimated_time(estimate)                -> seconds
#
# The model is
#
#     t0 + task * tasks + descriptor * descriptors + padding * padded bytes
#        + byte * column bytes + sum over classes of weight * operations
#
# with constants fitted to launches measured on the NPU (see `COST_MODEL`).

"""
    OP_CLASSES

The classes that the operations of a core are counted in for the cost of a
launch, each with its own cost per operation: multiply-accumulates, plain
vector operations (arithmetic, loads and stores of vectors, broadcasts),
functions of several instructions (`inverse_sqrt`, division), lane reductions
and shuffles, conversions of element types, and scalar operations (integer
arithmetic, elements of tiles, the iterations of loops).
"""
const OP_CLASSES = (:mac, :vector, :function, :lanes, :conversion, :scalar)

# The class of the operation whose name is `name` (an intrinsic, a function or
# an operation of the IR), as its index in `OP_CLASSES`; `nothing` for what is
# no work of a core of its own, such as a load of a tile, which the transfers
# are counted for.
function op_class(name::AbstractString)
    (startswith(name, "core.") || startswith(name, "nputile.") || name in ("tile_view", "fused_value")) && return nothing
    name in ("vfma", "vmatmul") && return 1
    name in ("vrsqrt", "vdiv", "inverse_sqrt", "rsqrt") && return 3
    name in ("vreduce_add", "vreduce_max", "vwindow", "vtranspose", "reduce_lanes", "all_lanes") && return 4
    name in ("vcast", "convert_float", "vsrs") && return 5
    startswith(name, "v") && return 2
    return 6
end

# The operations of `region` of the kernel whose launch has the values `env`,
# by class, each weighted by the iterations of the loops around it. A loop
# whose trips are not known at the launch counts once; of a condition that is
# not known, each branch counts as often as it is likely to be taken.
function count_ops!(counts::Vector{Float64}, ir::RegionIR.IR, region, weight::Float64, env::LaunchValues)
    known(o) = try
        launch_value(env, o)
    catch e
        e isa KernelError || rethrow()
        nothing
    end
    for op in RegionIR.ops(ir, region)
        k = RegionIR.kind(ir, op)
        if k == k"scf.for"
            lower, upper, step = (known(RegionIR.operand(ir, op, name)) for name in (:lower, :upper, :step))
            trips = all(x -> x isa Integer, (lower, upper, step)) ? max(0, cld(upper - lower, step)) : 1
            # An iteration of a loop is a few scalar instructions.
            counts[6] += weight * trips
            count_ops!(counts, ir, RegionIR.region(ir, op, :body), weight * trips, env)
        elseif k == k"core.if"
            regions = collect(RegionIR.regions(ir, op))
            taken = known(RegionIR.operand(ir, op, :cond))
            if taken isa Bool
                i = taken ? 1 : 2
                i <= length(regions) && count_ops!(counts, ir, regions[i], weight, env)
            else
                foreach(r -> count_ops!(counts, ir, r, weight / length(regions), env), regions)
            end
        else
            f = called(ir, op)
            class = op_class(f === nothing ? string(k) : string(nameof(f)))
            class === nothing || (counts[class] += weight)
            foreach(r -> count_ops!(counts, ir, r, weight, env), RegionIR.regions(ir, op))
        end
    end
    return counts
end

"""
    LaunchEstimate

What [`estimated_time`](@ref) reads of a launch: the `tasks` and the buffer
`descriptors` of its runtime sequence, the `padded` bytes of the arrays that
the host copies to a padded stand-in, the bytes on the three streams of the
column of cores with the most rounds (`column_bytes`, tiles rounded up to the
objects of their stream, the own and result streams times the four cores of a
column), the operations of a core of that column by class (`ops`, in the
order of [`OP_CLASSES`](@ref), times its rounds), the bytes of memory a core
takes (`memory`) and the grid points of all stages (`points`).
"""
struct LaunchEstimate
    tasks::Int
    descriptors::Int
    padded::Int
    column_bytes::Float64
    ops::NTuple{6, Float64}
    memory::Int
    points::Int
end

"""
    launch_estimate(stages, sizes, eltypes) -> LaunchEstimate

The features of the launch of `stages` (a vector of [`TileStage`](@ref)) on
host buffers of `sizes` and `eltypes`, without building anything: the design
of its kernels as `kernels_design` makes it, its launch plans and its
runtime sequence. It is a [`KernelError`](@ref) if the kernels do not fit a
core.
"""
function launch_estimate(stages::Vector{TileStage}, sizes::Vector{Dims}, eltypes::Vector{Type})
    kernels = unique(kernel_identity, TileKernel[s.kernel for s in stages])
    d = kernels_design(kernels)
    kinds = Int[findfirst(k -> kernel_identity(k) == kernel_identity(s.kernel), kernels) for s in stages]
    parts = launch_parts(d, nothing, kinds, stages, sizes, eltypes)
    sequence = transfers(parts.program.runtime)
    padded = sum((prod(parts.padded[b]) * sizeof(eltypes[b]) for b in eachindex(sizes) if Dims(parts.padded[b]) != sizes[b]); init = 0)
    bytes, ops = 0.0, zeros(length(OP_CLASSES))
    for stage in parts.stages
        plan = stage.plan
        rounds = maximum(share -> share.rounds, launch_shares(plan.grid))
        for m in plan.mappings
            slot = access_slot(m.access)
            object = chunk_bytes(d.streams, slot)
            tile = cld(tile_bytes(m.access), object) * object
            bytes += rounds * prod(m.trips; init = 1) * tile * (slot == SHARED_STREAM ? 1 : CORE_ROWS)
        end
        ops .+= rounds .* count_ops!(zeros(length(OP_CLASSES)), plan.kernel.ir, RegionIR.ROOT, 1.0, plan.values)
    end
    memory = core_bytes(d.streams, d.pool, d.words; d.shared).total
    return LaunchEstimate(
        length(sequence), sum(t -> length(t.parts), sequence; init = 0), padded, bytes, Tuple(ops), memory,
        sum(s -> prod(s.grid), stages),
    )
end

"""
    COST_MODEL

The constants of [`estimated_time`](@ref), in seconds: of a launch, of a task
and of a buffer descriptor of its sequence, of a padded byte that the host
copies, of a byte on the streams of the busiest column, and of an operation
of each of [`OP_CLASSES`](@ref). They are fitted to 240 launches measured on an
NPU of 8 columns, which they give with an error of 9% (the root mean square of
its logarithm). In the kernels that were measured, multiply-accumulates and
conversions come with their loads in fixed proportions, so that their cost of
their own is not known: it is taken to be that of a vector operation. `version` is part of the key of the choices
that are kept on disk, so that a new fit makes them again.
"""
const COST_MODEL = (;
    version = 3,
    t0 = 53.3e-6, task = 0.15e-6, descriptor = 0.326e-6, padding = 0.15e-9, byte = 0.0413e-9,
    ops = (0.127e-9, 0.127e-9, 20.7e-9, 29.1e-9, 0.127e-9, 0.475e-9),
)

"""
    estimated_time(estimate::LaunchEstimate) -> Float64

The seconds that a launch is estimated to take from host to host: what
starting it costs, its transfers, what its busiest column of cores is sent and
sends, and what a core of that column computes.
"""
function estimated_time(e::LaunchEstimate; model = COST_MODEL)
    fixed = model.t0 + model.task * e.tasks + model.descriptor * e.descriptors + model.padding * e.padded
    compute = sum(model.ops[i] * e.ops[i] for i in eachindex(OP_CLASSES))
    return fixed + model.byte * e.column_bytes + compute
end
