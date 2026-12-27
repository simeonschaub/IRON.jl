# Matrix products, convolutions and poolings as operations of `@fuse` (see
# `src/fuse/operation.jl`). Their stages are planned together by the planner
# of products (`schedule`, `src/fuse/tiles.jl`), which chooses among the
# templates and puts the function of a stage into their code. So they have a
# planner here and no `IRON.kernel`.

"""
    IRON.ProductPlanner()

The planner of the stages of matrix products, convolutions and poolings: it
makes [`Statement`](@ref)s of them, and the launches of those (`schedule`).
"""
struct ProductPlanner <: StagePlanner end

planner(::Union{MatMul, Conv, Pooled}) = ProductPlanner()

# In the typed code of a fused function (see `src/fuse/program.jl`), a product
# of matrices of the NPU is a new array with the product, which the pass makes
# a stage of or puts into the expression that uses it.
lazy_call(::typeof(*), a::MatrixOperand, b::MatrixOperand) = MatMul(a, b)
@inline product_value(a, b, ::Type{T}) where {T} = fuse_value(Lazy(*, (a, b)), acctype(operand_family(T)), Val(2))
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(a::NPUArray{T, 2}, b::NPUArray{<:Any, 2}) where {T} = product_value(a, b, T)
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(a::QuantizedMatrix{T}, b::NPUArray{<:Any, 2}) where {T} = product_value(a, b, T)
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(a::NPUArray{T, 2}, b::QuantizedMatrix) where {T} = product_value(a, b, T)
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(a::TurnedMatrix{T}, b::MatrixOperand) where {T} = product_value(a, b, T)
Base.Experimental.@overlay FusedMethodTable @inline Base.:*(a::Union{NPUArray{T, 2}, QuantizedMatrix{T}}, b::TurnedMatrix) where {T} = product_value(a, b, T)
Base.Experimental.@overlay FusedMethodTable @inline LinearAlgebra.mul!(c::NPUArray{<:Any, 2}, a::MatrixOperand, b::MatrixOperand) =
    fuse_store!(c, Lazy(*, (a, b)))

# The numbers that the functions of these stages take at run time (see
# `runtime_arguments`).
function runtime_numbers(p::MatMul)
    family = argument_family(p)
    return family === BFloat16 ? Union{BFloat16, Float32} : family === Int8 ? Int32 : Union{}
end
runtime_numbers(::Conv) = BFloat16
runtime_numbers(p::Pooled) = runtime_numbers(operation_of(p.x))

# The templates of products take the function of a stage with numbers and
# vectors along the rows of the product, not with arrays of its size.
takes_expression(p::MatMul, x) = only_row_vectors(x, size(p, 2))
# The cores of these operations compute the functions that say so (see `fuses`).
computes(::Type{<:Union{MatMul, Conv, Pooled}}, f) = fuses(f)
# The cores add products of `BFloat16` matrices that are stored as such into
# one result (see `+` of two `MatMul`).
adds(::Type{<:MatMul{<:Any, <:Any, <:NPUMatrix{BFloat16}, <:NPUMatrix{BFloat16}}}, ::Type{<:MatMul{<:Any, <:Any, <:NPUMatrix{BFloat16}, <:NPUMatrix{BFloat16}}}) = true
only_row_vectors(x::NPUArray, columns::Int) = ndims(x) == 1 || size(x, 2) == 1
only_row_vectors(x::Broadcast.Broadcasted, columns::Int) = all(a -> only_row_vectors(a, columns), x.args)
only_row_vectors(x::Unevaluated, columns::Int) = only_row_vectors(x.broadcast, columns)
only_row_vectors(x::ColumnReduction, columns::Int) = only_row_vectors(x.x, columns)
only_row_vectors(@nospecialize(x), columns::Int) = true

# Store the stage `dest = x` as a statement: see `queued_statements`.
enqueue_stage!(dest::NPUArray, p::MatMul) = fused_matmul!(dest, nothing, p, NPUArray[])
enqueue_stage!(dest::NPUArray, c::Conv) = fused_conv!(dest, nothing, c, Any[])
enqueue_stage!(dest::NPUArray, p::Pooled) = copyto!(dest, Broadcast.broadcasted(identity, p))
enqueue_stage!(dest::NPUArray, x::Unevaluated) = copyto!(dest, x.broadcast)
enqueue_stage!(dest::NPUArray, bc::Broadcast.Broadcasted) = copyto!(dest, bc)

# The statements of `stages`: what storing each makes, collected in place of
# being run.
function queued_statements(stages)
    storage = task_local_storage()
    outer = get(storage, PENDING_KEY, nothing)
    statements = storage[PENDING_KEY] = Statement[]
    try
        for (dest, x) in stages
            enqueue_stage!(dest, x)
        end
    finally
        outer === nothing ? delete!(storage, PENDING_KEY) : (storage[PENDING_KEY] = outer)
    end
    return statements
end

# The step on the host before a launch of convolutions: the weights and the
# arguments of each are packed for its kernel.
struct PackedStep
    packed::Vector{NPUArray}
    tiles::TileRun
    # The arrays of the launch before those that are packed, and the numbers of
    # the list that are the numbers of the launch.
    arrays::Int
    numbers::Vector{Int}
    types::Vector{Any}
end
function (p::PackedStep)(arrays::Vector{NPUArray}, numbers::Vector{Float32})
    mine = Any[received_number(T, numbers[q]) for (q, T) in zip(p.numbers, p.types)]
    return pack_weights!(p.packed, p.tiles, arrays[1:p.arrays], mine)
end

function plan_stages(::ProductPlanner, stages, before::Int)
    statements = queued_statements(stages)
    arrays, numbers, launches = schedule(statements)
    expected = Float32[]
    for (_, x) in stages
        append!(expected, stage_numbers(x))
    end
    # Compared as they are sent, by their bits: an `Int32` is sent by its own.
    sent = Float32[sent_number(n) for n in numbers]
    if length(sent) != length(expected) || reinterpret(UInt32, sent) != reinterpret(UInt32, expected)
        @debug "IRON: the planner of products has other numbers for these stages than their list" numbers expected
        return nothing
    end
    planned = PlannedLaunch[]
    # In `IRON.shared`, a list whose launches are not all on the design runs as
    # outside of the scope (see `scope_launches`).
    any(launch -> launch.fallback, launches) && return nothing
    for launch in launches
        tiles = launch.tiles
        given = NPUArray[a for a in arrays[launch.arrays]]
        # An argument that the function of this stage does not have is sent as zero.
        floats = Int[q == 0 ? 0 : before + launch.numbers[q] for q in tiles.floats]
        checks = map(launch.stages) do s
            (Int[s.arrays[1], s.arrays[2], s.more..., filter(>(0), s.arguments)...], s.arrays[3])
        end
        own = function ()
            plan = tile_plan!(launch, given)
            plan === nothing && return nothing
            prepare = isempty(plan.packed) ? nothing : PackedStep(
                    plan.packed, tiles, length(given), before .+ launch.numbers, Any[typeof(numbers[q]) for q in launch.numbers],
                )
            return ReadyLaunch(plan.launch, plan.lock, NPUArray[given; plan.packed], Int[], floats, checks, prepare)
        end
        push!(planned, PlannedLaunch(tiles.stages, given, Int[], floats, checks, !isempty(tiles.packed), own))
    end
    return planned
end

# Stages without launches here run as statements, which are scheduled again
# where a launch turns out to have no plan (see `run_statements!`).
unplanned!(::ProductPlanner, stages) = run_statements!(queued_statements(stages))
