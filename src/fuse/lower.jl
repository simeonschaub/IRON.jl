# The code of the function of a stage in a core: `value!` inlines the Julia functions
# of an `Epilogue` from their own structured code where a kernel is built. What
# goes around it, the loads, stores and loops of a column, is in `templates.jl`
# for products and in `src/nn/kernels.jl` for convolutions.

"""
    Hole{K}()

Stands for the [`Epilogue`](@ref) with the key `K` in the type of a kernel of
convolutions: where the kernel applies the function of its stage, it calls an
intrinsic with this, and the code that is compiled there is made from the
`Epilogue`.
"""
struct Hole{K} end

hole(f::Epilogue) = Hole{f.key}()
hole(::Nothing) = nothing

epilogue(::Type{Hole{K}}) where {K} = EPILOGUES[K]
epilogue(::Hole{K}) where {K} = epilogue(Hole{K})
epilogue(::Type{Nothing}) = nothing
epilogue(::Nothing) = nothing

nargs(::Type{F}) where {F <: Union{Hole, Nothing}} = nargs(epilogue(F))
nargs(h::Hole) = nargs(epilogue(h))

# --- the values of a function -----------------------------------------------------------

# Whether the map `op` of `f` is of nothing but what a column shares.
function is_column_map(f::Epilogue, op::RegionIR.Op)
    is_kind(f, op, k"npu.map") || return false
    bcast = RegionIR.attributes(f.ir, op).bcast
    return :col in bcast && all(in((:col, :scalar)), bcast)
end

"""
    value!(builder, f, v, values, argument) -> operand

The code that computes the value `v` of the [`Epilogue`](@ref) `f` for one
vector of elements. `values` has what is computed already, which the product is
part of, and gets what this computes; `argument(q, X)` builds the vector of
argument `q`, an input of type `X`, that goes with the elements.
"""
function value!(b::RegionIR.Builder, f::Epilogue, v::RegionIR.Value, values::Dict{Any, Any}, argument)
    haskey(values, v) && return values[v]
    ir = f.ir
    op = RegionIR.defining_op(ir, v)
    k = RegionIR.kind(ir, op)
    if k == k"npu.input"
        return values[v] = argument(input_index(ir, v) - 1, RegionIR.type(ir, v))
    elseif k == k"npu.reduce_cols"
        error("IRON: a function of whole columns is fused into products of BFloat16 matrices only")
    elseif k == k"npu.pool"
        error("IRON: `maxpool` is fused into convolutions only")
    elseif k != k"npu.map"
        error("IRON: a core has no code for a `$k` here")
    end
    body = RegionIR.region(ir, op, :body)
    inner = Dict{Any, Any}()
    for (x, a) in zip(RegionIR.operands(ir, op, :args), RegionIR.arguments(ir, body))
        inner[a] = value!(b, f, x, values, argument)
    end
    operand(x) = x isa RegionIR.Value ? inner[x] : x
    for call in RegionIR.ops(ir, body)
        RegionIR.isterminator(RegionIR.kind(ir, call)) && break
        fn = something(RegionIR.callee(ir, call))
        inner[RegionIR.result(ir, call)] = apply!(b, fn, map(operand, RegionIR.operands(ir, call, :args))...)
    end
    return values[v] = operand(only(RegionIR.operands(ir, RegionIR.terminator(ir, body))))
end

# The value of the product alone, without a function.
value!(b::RegionIR.Builder, ::Nothing, v, values::Dict{Any, Any}, argument) = values[v]

product_value(f::Epilogue) = f.product
product_value(::Nothing) = :product
result_value(f::Epilogue) = f.result
result_value(::Nothing) = :product
