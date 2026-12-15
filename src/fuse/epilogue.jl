# The function fused into a matrix product or a convolution, as the cores are
# given it: the IR of an expression (see `record.jl`), what of it a stage
# computes, and what the layout of a launch and the code of a core ask of it.

"""
    Epilogue

A function of the elements of a matrix product or a convolution that the cores
apply before they send a result: `c .= f.(a * b, arguments...)`. It is IR of the
`npu` dialect, in which `product` is the value the function is of and `result`
the one it gives; `npu.input` `q + 1` of the IR is argument `q` of the function.

`f` and what it calls are compiled for a core with everything else, so they are
subject to the same restrictions as a kernel. They are called with
[`Vec`](@ref)s: 16 lanes of the product's accumulation type for the product, and
16 of the operands' element type for an argument (`Int32` where the operands are
`Int8`). An argument that is a vector has an element per row of the product; one
that is a number of that type is taken at run time (see
[`runtime_arguments`](@ref)), and other numbers are compiled in.

The sums and maxima of the columns of the product (`npu.reduce_cols`) can be
part of the function, which is how a softmax is fused: the core that holds a
column computes them from all of it. A function of a convolution may take the
largest of every `window x window` positions (`npu.pool`).

Two expressions with the same structure have the same `Epilogue`, which
`show` prints as an expression of `x`, the product, and `a1`, `a2`, ..., the
arguments.
"""
struct Epilogue
    ir::RegionIR.IR
    result::RegionIR.Value
    product::RegionIR.Value
    # The operations that compute `result` from `product`, in order.
    ops::Vector{RegionIR.Op}
    nargs::Int
    # The rows of the columns that the function reduces, 0 if it reduces none.
    rows::Int
    # What identifies the function among those of this session: see `intern`.
    key::UInt
end

nargs(f::Epilogue) = f.nargs
nargs(::Nothing) = 0

# The operations of `ir` that `result` is computed with from `product`, in the
# order of the IR.
function function_ops(ir::RegionIR.IR, result::RegionIR.Value, product::RegionIR.Value)
    needed = Set{RegionIR.Op}()
    function visit(v)
        (v isa RegionIR.Value && v != product) || return
        op = RegionIR.defining_op(ir, v)
        (op === nothing || op in needed) && return
        push!(needed, op)
        return foreach(visit, RegionIR.operands(ir, op))
    end
    visit(result)
    return RegionIR.Op[op for op in RegionIR.ops(ir, RegionIR.ROOT) if op in needed]
end

is_kind(f::Epilogue, op::RegionIR.Op, k) = RegionIR.kind(f.ir, op) == k

# The reductions of columns in `f`, in the order they are computed in.
reductions(f::Epilogue) = filter(op -> is_kind(f, op, k"npu.reduce_cols"), f.ops)
reductions(::Nothing) = RegionIR.Op[]
reduction_function(f::Epilogue, op::RegionIR.Op) = RegionIR.attributes(f.ir, op).op

# The number of rows of the columns that a function reduces: zero if it reduces
# none.
column_rows(f::Epilogue) = f.rows

# The poolings in `f`.
poolings(f::Epilogue) = filter(op -> is_kind(f, op, k"npu.pool"), f.ops)

# The window a function pools with: 1 if it does not.
function pool_window(f::Epilogue)
    pools = poolings(f)
    return isempty(pools) ? 1 : RegionIR.attributes(f.ir, only(pools)).window
end
pool_window(::Nothing) = 1

# --- one function per structure -----------------------------------------------------

# The functions of this session by their keys. A key is the structural hash of
# the function, so that the same expression has the same key in every session,
# moved on where two different functions share a hash.
const EPILOGUES = Dict{UInt, Epilogue}()
const EPILOGUES_LOCK = ReentrantLock()

# The position of the operation that defines `v` among those of the root.
function root_position(ir::RegionIR.IR, v::RegionIR.Value)
    op = RegionIR.defining_op(ir, v)
    return something(findfirst(==(op), collect(RegionIR.ops(ir, RegionIR.ROOT))))
end

same_function(f::Epilogue, g::Epilogue) = f.nargs == g.nargs && f.rows == g.rows &&
    root_position(f.ir, f.result) == root_position(g.ir, g.result) &&
    root_position(f.ir, f.product) == root_position(g.ir, g.product) &&
    (f.ir === g.ir || isequivalent(f.ir, RegionIR.ROOT, g.ir, RegionIR.ROOT))

"""
    intern(ir, result, product, nargs, rows) -> Epilogue

The [`Epilogue`](@ref) of this session for the function that `ir` computes
`result` with from `product`: the one made before for IR of the same structure
if there is one, so that functions are compared with `===`, and plans and core
programs made for one are found again by its `key`.
"""
function intern(ir::RegionIR.IR, result::RegionIR.Value, product::RegionIR.Value, nargs::Int, rows::Int)
    ops = function_ops(ir, result, product)
    any(op -> RegionIR.kind(ir, op) == k"npu.reduce_cols", ops) || (rows = 0)
    h = hash((root_position(ir, result), root_position(ir, product), nargs, rows))
    key = structural_hash(ir, RegionIR.ROOT, h)
    f = Epilogue(ir, result, product, ops, nargs, rows, key)
    return @lock EPILOGUES_LOCK begin
        while true
            found = get(EPILOGUES, f.key, nothing)
            found === nothing && return EPILOGUES[f.key] = f
            same_function(found, f) && return found
            f = Epilogue(ir, result, product, ops, nargs, rows, f.key + 1)
        end
    end
end

# `f` computed up to `result`, or from `product` on.
part(f::Epilogue; result = f.result, product = f.product, nargs = f.nargs) =
    intern(f.ir, result, product, nargs, f.rows)

"""
    identity_epilogue(S, N) -> Epilogue

The function that gives an array of `N` dimensions of `S` as it is: what a
destination of another element type than the product's fuses, since storing
converts.
"""
function identity_epilogue(::Type{S}, N::Int) where {S}
    ir = RegionIR.IR(Any[Nothing])
    RegionIR.setlayer!(ir, NPUTypes())
    builder = RegionIR.Builder(ir)
    product = RegionIR.value!(builder, k"npu.input"; type = Arr{S, N}, attributes = (; index = 1))
    RegionIR.return!(builder, product)
    return intern(ir, product, product, 0, 0)
end

# --- printing -----------------------------------------------------------------------

function show_value(io::IO, f::Epilogue, v, names)
    ir = f.ir
    if v isa RegionIR.Literal
        return show(io, v.value)
    elseif haskey(names, v)
        return print(io, names[v])
    end
    op = RegionIR.defining_op(ir, v)
    k = RegionIR.kind(ir, op)
    if k == k"npu.input"
        print(io, "a", RegionIR.attributes(ir, op).index - 1)
    elseif k == k"npu.reduce_cols"
        print(io, RegionIR.attributes(ir, op).op === (+) ? "sum(" : "maximum(")
        show_value(io, f, RegionIR.operand(ir, op, :x), names)
        print(io, ")")
    elseif k == k"npu.pool"
        print(io, "maxpool(")
        show_value(io, f, RegionIR.operand(ir, op, :x), names)
        print(io, ", ", RegionIR.attributes(ir, op).window, ")")
    elseif k == k"npu.narrow"
        print(io, "shift_round_saturate(Int8, ")
        show_value(io, f, RegionIR.operand(ir, op, :x), names)
        print(io, ", ")
        show_value(io, f, RegionIR.operand(ir, op, :shift), names)
        print(io, ")")
    elseif k == k"npu.map"
        body = RegionIR.region(ir, op, :body)
        inner = copy(names)
        for (x, a) in zip(RegionIR.operands(ir, op, :args), RegionIR.arguments(ir, body))
            inner[a] = sprint(show_value, f, x, names)
        end
        show_value(io, f, only(RegionIR.operands(ir, RegionIR.terminator(ir, body))), inner)
    else
        call = RegionIR.callee(ir, op)
        args = collect(RegionIR.operands(ir, op, :args))
        fn = something(call)
        if fn === convert_elements
            show_value(io, f, popfirst!(args), names)
        else
            print(io, fn)
        end
        print(io, "(")
        for (i, arg) in enumerate(args)
            i > 1 && print(io, ", ")
            show_value(io, f, arg, names)
        end
        print(io, ")")
    end
    return nothing
end

function Base.show(io::IO, f::Epilogue)
    print(io, "Epilogue(")
    show_value(io, f, f.result, Dict{Any, String}(f.product => "x"))
    return print(io, ")")
end

# --- functions of columns -----------------------------------------------------------

# The values of `f` that depend on a reduction of columns.
function reduced_values(f::Epilogue)
    reduced = Set{RegionIR.Value}()
    for op in f.ops
        (is_kind(f, op, k"npu.reduce_cols") || any(in(reduced), RegionIR.operands(f.ir, op))) &&
            push!(reduced, RegionIR.result(f.ir, op))
    end
    return reduced
end

"""
    split_columns(f) -> (elements, columns)

An [`Epilogue`](@ref) that reduces columns as two functions, one after the
other: `elements` of the single elements of the product and the arguments (or
`nothing` if it is the product itself), which the cores that compute the product
apply, and `columns` of the result of that, which has the reductions and takes
no arguments. That is how the function of columns too long for one core is
computed: as a pass of its own over the values of `elements` (see
[`ColumnPass`](@ref)). The function has to be written so: everything it does to
the elements one by one is done before the first reduction.
"""
function split_columns(f::Epilogue)
    ir = f.ir
    reduced = reduced_values(f)
    # What the reductions, and the functions of them, take of single elements:
    # values of the function, and vectors of arguments.
    nodes = Any[]
    numbers = false
    for op in f.ops
        RegionIR.result(ir, op) in reduced || continue
        if is_kind(f, op, k"npu.reduce_cols")
            x = RegionIR.operand(ir, op, :x)
            (x in reduced || x in nodes) || push!(nodes, x)
            continue
        end
        for (x, how) in zip(RegionIR.operands(ir, op, :args), RegionIR.attributes(ir, op).bcast)
            if how === :scalar
                numbers = true
            elseif !(x in reduced || x in nodes)
                push!(nodes, x)
            end
        end
    end
    length(nodes) == 1 || error(
        "IRON: a function of columns of more rows than a core holds is computed \
        from one matrix of elements, as in `softmax(W * h .+ b)`; this one takes \
        $(length(nodes)) different functions of the product and its arguments. \
        Add vectors and apply elementwise functions inside the reductions"
    )
    numbers && error(
        "IRON: a function of columns of more rows than a core holds is computed in a \
        pass of its own, which takes no arguments, and this one has numbers after its \
        first reduction. Write them into a function of their own, as in \
        `half(x) = x * 0.5f0`"
    )
    x = only(nodes)
    return x == f.product ? nothing : part(f; result = x), part(f; product = x, nargs = 0)
end

# Whether the result of `f` can be computed from what its last reduction is
# taken over, in place of the product: a core that holds its columns whole then
# keeps those values, as it computes them once.
function keeps_operand(f::Epilogue)
    ir = f.ir
    x = RegionIR.operand(ir, last(reductions(f)), :x)
    x == f.product && return false
    # Whether `v` takes the elements of the product only as `x` and in reductions.
    function through(v)
        v == x && return true
        v == f.product && return false
        op = RegionIR.defining_op(ir, v)
        is_kind(f, op, k"npu.input") && return false
        is_kind(f, op, k"npu.reduce_cols") && return true
        return all(zip(RegionIR.operands(ir, op, :args), RegionIR.attributes(ir, op).bcast)) do (v, how)
            how === :scalar || through(v)
        end
    end
    return through(f.result)
end

"""
    narrowing(f) -> (inner, shift)

The function under the outermost `shift_round_saturate` to `Int8` of `f` (or
`nothing` if that is the product itself), and its shift: the vector unit narrows
64 lanes at a time, and everything before that is computed 16 lanes at a time
like any fused function.
"""
function narrowing(f::Epilogue)
    op = f.result == f.product ? nothing : RegionIR.defining_op(f.ir, f.result)
    (op !== nothing && is_kind(f, op, k"npu.narrow")) || narrowing(nothing)
    x = RegionIR.operand(f.ir, op, :x)
    return x == f.product ? nothing : part(f; result = x), RegionIR.operand(f.ir, op, :shift).value
end
narrowing(::Nothing) = error(
    "IRON: a product of Int8 matrices is stored as Int32, or as Int8 by a fused \
    expression whose outermost function is `shift_round_saturate.(Int8, ..., shift)` \
    with a literal shift"
)

# The element type of the result of `f`, or of a product of `S` without one.
result_eltype(f::Epilogue, S) = array_eltype(RegionIR.type(f.ir, f.result))
result_eltype(::Nothing, S) = S

# --- the code a function stands for -----------------------------------------------------

# The world age since which the functions that `f` calls are what they are now,
# as a core compiles them (see `code_world`).
function calls_world(f::Epilogue)
    ir = f.ir
    world = UInt(0)
    for op in f.ops
        is_kind(f, op, k"npu.map") || continue
        for call in RegionIR.ops(ir, RegionIR.region(ir, op, :body))
            RegionIR.kind(ir, call) == k"julia.call" || continue
            types = Any[
                x isa RegionIR.Value ? RegionIR.type(ir, x) : Core.Typeof(x.value)
                    for x in RegionIR.operands(ir, call, :args)
            ]
            world = max(world, code_world(something(RegionIR.callee(ir, call)), Tuple{types...}))
        end
    end
    return world
end

# Per function: the world age it was last looked at in, and its `calls_world`
# then.
const CALL_WORLDS = Dict{UInt, Tuple{UInt, UInt}}()

# The world age since which the functions of `f` are what they are now. A plan
# is for that code: defining one of the functions again, or anything they call,
# gives the same expression another plan. Called with `MATMUL_PLANS_LOCK` held.
function fused_world(f::Epilogue)
    now = Base.get_world_counter()
    checked, world = get(CALL_WORLDS, f.key, (UInt(0), UInt(0)))
    if checked != now
        world = calls_world(f)
        CALL_WORLDS[f.key] = (now, world)
    end
    return world
end
fused_world(f::Epilogue, ::Type) = fused_world(f)

# What stands for a function in the key of a plan.
fused_key(f::Epilogue) = f.key
fused_key(f) = f

# --- the type-level form ----------------------------------------------------------------

# The `Fused` tree of the value `v` of the function `f`.
function fused_tree(f::Epilogue, v::RegionIR.Value)
    ir = f.ir
    v == f.product && return Product
    op = RegionIR.defining_op(ir, v)
    k = RegionIR.kind(ir, op)
    if k == k"npu.reduce_cols"
        return Columnwise{typeof(RegionIR.attributes(ir, op).op), f.rows, fused_tree(f, RegionIR.operand(ir, op, :x))}
    elseif k == k"npu.pool"
        return Pool{RegionIR.attributes(ir, op).window, fused_tree(f, RegionIR.operand(ir, op, :x))}
    elseif k == k"npu.narrow"
        shift = RegionIR.operand(ir, op, :shift).value
        return Apply{typeof(shift_round_saturate), Tuple{Literal{Int8}, fused_tree(f, RegionIR.operand(ir, op, :x)), Literal{shift}}}
    end
    k == k"npu.map" || error("IRON: a `$k` is not part of a fused function")
    body = RegionIR.region(ir, op, :body)
    bcast = RegionIR.attributes(ir, op).bcast
    leaves = Dict{RegionIR.Value, Any}()
    for (x, how, a) in zip(RegionIR.operands(ir, op, :args), bcast, RegionIR.arguments(ir, body))
        leaves[a] = if how === :scalar
            Scalar{input_index(ir, x) - 1, RegionIR.type(ir, x)}
        elseif how === :row || how === :channel
            Argument{input_index(ir, x) - 1}
        else
            fused_tree(f, x)
        end
    end
    function node(x)
        x isa RegionIR.Literal && return Literal{x.value}
        haskey(leaves, x) && return leaves[x]
        call = RegionIR.defining_op(ir, x)
        fn = something(RegionIR.callee(ir, call))
        args = Any[node(arg) for arg in RegionIR.operands(ir, call, :args)]
        fn === convert_elements && return Apply{Type{args[1].parameters[1]}, Tuple{args[2:end]...}}
        return Apply{typeof(fn), Tuple{args...}}
    end
    return node(only(RegionIR.operands(ir, RegionIR.terminator(ir, body))))
end

# `f` as the `Fused` that the core programs are written for.
to_fused(f::Epilogue) = Fused{fused_tree(f, f.result), f.nargs}()
to_fused(f) = f
