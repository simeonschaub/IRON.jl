# The code of a fused function in a core. The programs of the cores are Julia
# functions that call `store_tile!` and the other functions declared here where
# the function of a stage is applied. Those are intrinsics: where `compile_kernel!`
# meets a call of one, the method of `emit_intrinsic!` here builds the loops over
# the tile as RegionIR, with the Julia functions of the `Epilogue` inlined from
# their own structured code, and emits that in place of the call.

"""
    Hole{K}()

Stands for the [`Epilogue`](@ref) with the key `K` in the type of a core's
program, which is made of singletons: where the program applies the function of
a stage, it calls an intrinsic with this, and the code that is compiled there is
made from the `Epilogue`.
"""
struct Hole{K} end

hole(f::Epilogue) = Hole{f.key}()
hole(::Nothing) = nothing

epilogue(::Type{Hole{K}}) where {K} = @lock EPILOGUES_LOCK EPILOGUES[K]
epilogue(::Hole{K}) where {K} = epilogue(Hole{K})
epilogue(::Type{Nothing}) = nothing
epilogue(::Nothing) = nothing

nargs(::Type{F}) where {F <: Union{Hole, Nothing}} = nargs(epilogue(F))
nargs(h::Hole) = nargs(epilogue(h))

# --- building code ------------------------------------------------------------------

literal(x) = RegionIR.Literal(x)

# The parameter of a `Val`.
unval(::Val{X}) where {X} = X

# The type of the operand `x` of code that is being built.
code_type(ir::RegionIR.IR, x) = x isa RegionIR.Value ? RegionIR.type(ir, x) : Core.Typeof(x.value)

# A call of `f`, which the kernel compiler has a lowering for, that gives a `T`.
call!(b::RegionIR.Builder, f, @nospecialize(T), args...) =
    RegionIR.value!(b, k"julia.call", literal(f), args...; type = T)

load!(b::RegionIR.Builder, ::Type{V}, tile, indices...) where {V} = call!(b, vload, V, literal(V), tile, indices...)
store!(b::RegionIR.Builder, value, tile, indices...) = call!(b, vstore!, Nothing, value, tile, indices...)

# `f(arguments...)` with `f` inlined, as a function of a fixed number of
# arguments: the structured code of this is the code of `f` itself, whatever
# method of it is called, with a parameter for every argument.
for n in 0:12
    arguments = [Symbol(:a, i) for i in 1:n]
    @eval @inline inlined_call(f::F, $(arguments...)) where {F} = @inline f($(arguments...))
end

"""
    apply!(builder, f, args...) -> operand

The code of `f(args...)` where `builder` is: the structured code of `f` for the
types of `args`, copied there. An intrinsic is called. `f` and what it calls and
Julia does not inline have to be what a kernel can be made of.
"""
function apply!(b::RegionIR.Builder, @nospecialize(f), args...)
    ir = b.ir
    types = Any[code_type(ir, x) for x in args]
    extended(isintrinsic, f)::Bool && return call!(b, f, extended(Base.promote_op, f, types...), args...)
    length(args) <= 12 || throw(KernelError("a call of `$(latest_string(f))` in a fused function takes $(length(args)) arguments; at most 12 are inlined"))
    code, T = structured_call(Tuple{Core.Typeof(f), types...})
    (isconcretetype(T) && T !== Union{}) || throw(
        KernelError("`$(latest_string(f))` of ($(join(map(latest_string, types), ", "))) in a fused function returns a $(latest_string(T))")
    )
    return RegionIR.inline!(b, code, Any[literal(inlined_call), literal(f), args...])
end

# The structured code of `inlined_call` for each signature it was asked for in
# the world age `STRUCTURED_WORLD`: the cores of a design, and the vectors of a
# tile, apply the same functions many times.
const STRUCTURED = Dict{Any, Any}()
const STRUCTURED_WORLD = Ref{UInt}(0)
const STRUCTURED_LOCK = ReentrantLock()

# The structured code of `inlined_call` for `signature`, as a kernel is compiled,
# and the type it returns. The code is shared: it is copied from, never changed.
function structured_call(@nospecialize(signature))
    return @lock STRUCTURED_LOCK begin
        world = Base.get_world_counter()
        if STRUCTURED_WORLD[] != world
            empty!(STRUCTURED)
            STRUCTURED_WORLD[] = world
        end
        get!(() -> invoke_compiler(structure_call, signature)::Tuple{RegionIR.IR, Any}, STRUCTURED, signature)::Tuple{RegionIR.IR, Any}
    end
end

# The entry of the compiler for it (see `invoke_compiler`).
function structure_call(@nospecialize(signature))
    code, T = only(RegionIR.code_structured(inlined_call, signature; profile = :single_exit, interp = IRONInterpreter()))
    RegionIR.exclusive_loops!(code)
    RegionIR.dce!(code)
    check_region_owners(code)
    return (code, T)
end

"""
    loop!(body, builder, range, carried...) -> results

A loop over the `StepRange` or `UnitRange` of `Int` `range`: `body(inner, i,
carried...)` builds an iteration with the builder `inner`, the index `i` and what
the iteration before it left of `carried`, and returns what it leaves of them.
"""
function loop!(body, b::RegionIR.Builder, range::AbstractRange{Int}, carried...)
    ir = b.ir
    types = Any[code_type(ir, x) for x in carried]
    op = RegionIR.build!(
        b, k"scf.for", literal(first(range)), literal(last(range) + 1), literal(step(range)), carried...;
        types = Tuple(types), attributes = (; inclusive = false), regions = 1,
        region_args = ((Int, types...),),
    ) do op
        inner = only(RegionIR.region_builders(b, op))
        left = body(inner, RegionIR.arguments(ir, RegionIR.region(ir, op, :body))...)
        RegionIR.yield!(inner, (left === nothing ? () : left)...)
    end
    return RegionIR.results(ir, op)
end

# Emit into `block` the code that `build(builder, parameters...)` builds, with
# the operands `given` of the kernel being compiled as its parameters. If `build`
# returns a value of that code, this returns the MLIR value of it.
function emit_code!(build, kc::KernelContext, block::IR.Block, given)
    ir = RegionIR.IR(RegionIR.JuliaInfo, Any[Nothing; Any[value_type(kc, x) for x in given]])
    b = RegionIR.Builder(ir)
    parameters = RegionIR.arguments(ir, RegionIR.ROOT)[2:end]
    result = build(b, parameters...)
    RegionIR.return!(b, literal(nothing))
    inner = KernelContext(kc.ctx, ir, kc.fifos)
    for (parameter, x) in zip(parameters, given)
        inner.values[parameter] = lookup!(kc, block, x)
    end
    emit_block!(inner, block, RegionIR.ROOT)
    return result isa RegionIR.Value ? inner.values[result] : nothing
end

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

# --- a tile of a product ----------------------------------------------------------------

# The `Float32` number that is argument `q` in the tile of arguments `ev`, in
# every lane: its bits are two elements, the low half first, down all of the
# column (see `gather!`).
@inline function float32_argument(ev::Tile{Core.BFloat16}, q::Int)
    low, high = reinterpret(UInt16, ev[1, q, 1]), reinterpret(UInt16, ev[2, q, 1])
    return vbroadcast(Vec{16, Float32}, reinterpret(Float32, UInt32(low) + UInt32(high) * 0x00010000))
end

"""
    store_tile!(f, acc, out, ev, Val(R), O, width)

Write the first `R` rows of the result tile `out` from the tile `acc` of the
product, 16 lanes at a time: the function `f` (a [`Hole`](@ref), or `nothing`)
of each element and of the arguments in `ev` (one per column), converted to `O`.
`out` may be `acc` itself. `width` is `nothing`, or a number the core has at run
time: only the first `width` columns of the tile are then written.

`out` normally has elements of `O`. A `Float32` result can also go out through a
tile of `BFloat16`, when a design sends results of both types through one FIFO:
each element then takes the place of two, and the tile arrives in the host's
`Float32` buffer bit for bit.

The tiles of a design for `Int8` operands are strips of 8 rows: `acc` holds the
`Int32` product, a vector of 16 lanes is two columns of a strip, and an argument
is the 16 values that go with them (see `load_arguments!`). The function
is applied in place, and a result of `Int8` is then narrowed into `out`.
"""
@inline function store_tile!(
        f, acc::Tile{S, Tuple{M, N, 1}}, out::Tile{OC, Tuple{M, N, 1}}, ev::Tile, r::Val, ::Type{O}, width,
    ) where {S, OC, M, N, O}
    # A design whose result tiles have the product's element type accumulates in
    # them, so the product itself is already where it goes.
    (f === nothing && O === S === OC) && return nothing
    if width === nothing
        for j in 1:N
            store_column!(f, acc, out, ev, r, O, j)
        end
    else
        for column in one(width):width
            store_column!(f, acc, out, ev, r, O, Int(column))
        end
    end
    return nothing
end

store_tile!(
    f, acc::Tile{Int32, Tuple{8, N, MB}}, out::Tile{OC, Tuple{8, N, MB}}, ev::Tile, r::Val, ::Type{O}, ::Nothing,
) where {OC, N, MB, O} = store_strips!(f, acc, out, ev, O)

# Column `j` of a tile for `store_tile!`.
@intrinsic store_column!(f, acc::Tile, out::Tile, ev::Tile, r::Val, O::Type, j::Int)::Nothing

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(store_column!), ops)
    h, acc, out, ev, r, O, j = ops
    f = epilogue(h)
    emit_code!(kc, block, (acc, out, ev, j)) do b, acc, out, ev, j
        ir = b.ir
        column_code!(b, f, code_type(ir, acc), code_type(ir, out), code_type(ir, ev), acc, out, ev, j, r, O)
    end
    return nothing
end

function column_code!(
        b::RegionIR.Builder, f, ::Type{Tile{S, Tuple{M, N, 1}}}, ::Type{Tile{OC, Tuple{M, N, 1}}},
        ::Type{Tile{T, Tuple{M, QQ, 1}}}, acc, out, ev, j, ::Val{R}, ::Type{O},
    ) where {S, OC, T, M, N, QQ, R, O}
    (O === OC || (O === Float32 && OC === BFloat16 && 2 * R <= M)) || error(
        "IRON: a result of $O cannot be sent through a tile of $OC with $M rows, of \
        which $R are used"
    )
    V = Vec{16, S}
    R > UNROLLED_ROWS && return looped_column_code!(b, f, V, Vec{16, T}, OC, acc, out, ev, j, R, O)
    product, result = product_value(f), result_value(f)
    rows = 1:16:R
    chunks = [Dict{Any, Any}() for _ in rows]
    argument(row) = (q, X) -> X === Float32 ? apply!(b, float32_argument, ev, literal(q)) :
        load!(b, Vec{16, T}, ev, literal(row), literal(q), literal(1))
    load(row) = load!(b, V, acc, literal(row), j, literal(1))
    # What is the same down a column is computed first, from all of the column.
    if reduces_columns(f)
        foreach((chunk, row) -> chunk[product] = load(row), chunks, rows)
        for op in f.ops
            v = RegionIR.result(f.ir, op)
            if is_kind(f, op, k"npu.reduce_cols")
                x, fn = RegionIR.operand(f.ir, op, :x), reduction_function(f, op)
                parts = Any[]
                for (chunk, row) in zip(chunks, rows)
                    count = min(f.rows - row + 1, 16)
                    count > 0 || continue
                    value = value!(b, f, x, chunk, argument(row))
                    # The rows past the end of the column are padding.
                    push!(parts, apply!(b, keep_lanes, literal(fn), value, literal(Val(count))))
                end
                shared = apply!(b, reduce_lanes, literal(fn), parts...)
            elseif is_column_map(f, op)
                shared = value!(b, f, v, first(chunks), argument(first(rows)))
            else
                continue
            end
            foreach(chunk -> chunk[v] = shared, chunks)
        end
    end
    for (chunk, row) in zip(chunks, rows)
        haskey(chunk, product) || (chunk[product] = load(row))
        value = apply!(b, convert_elements, literal(O), value!(b, f, result, chunk, argument(row)))
        if O === OC
            store!(b, value, out, literal(row), j, literal(1))
        else
            bits = call!(b, vreinterpret, Vec{32, OC}, literal(Vec{32, OC}), value)
            store!(b, bits, out, literal(2 * row - 1), j, literal(1))
        end
    end
    return nothing
end

# The most rows of a tile whose column has the code of its function written out
# for each of its vectors, which is the fastest. A taller column is computed in
# loops over its vectors, so that the code does not grow with it.
const UNROLLED_ROWS = 64

# The code of `column_code!` for a column of `R` rows as loops over its vectors
# of 16: one for every reduction, which is carried from vector to vector, and
# one for the result. A column that ends within the last vector has that one
# reduced after the loop, without the lanes past its end.
function looped_column_code!(
        b::RegionIR.Builder, f, ::Type{V}, ::Type{VA}, ::Type{OC}, acc, out, ev, j, R::Int, ::Type{O},
    ) where {V, VA, OC, O}
    product, result = product_value(f), result_value(f)
    whole, rest = reduces_columns(f) ? divrem(column_rows(f), 16) : (R ÷ 16, 0)
    whole + (rest > 0) == R ÷ 16 || error(
        "IRON: a function of columns of $(column_rows(f)) rows is computed in a \
        tile of the rows that hold them, not of $R"
    )
    one_based(b, i, step) = call!(
        b, Base.add_int, Int, call!(b, Base.mul_int, Int, call!(b, Base.sub_int, Int, i, literal(1)), literal(step)), literal(1),
    )
    argument(b, row) = (q, X) -> X === Float32 ? apply!(b, float32_argument, ev, literal(q)) :
        load!(b, VA, ev, row, literal(q), literal(1))
    # The values of vector `i` of the column: the product, and what the column
    # shares.
    function chunk(b, i, shared)
        row = one_based(b, i, 16)
        values = copy(shared)
        values[product] = load!(b, V, acc, row, j, literal(1))
        return values, row
    end
    shared = Dict{Any, Any}()
    if reduces_columns(f)
        for op in f.ops
            v = RegionIR.result(f.ir, op)
            if is_kind(f, op, k"npu.reduce_cols")
                x, fn = RegionIR.operand(f.ir, op, :x), reduction_function(f, op)
                neutral = apply!(b, lane_neutral, literal(fn), apply!(b, zero, literal(V)))
                total = only(
                    loop!(b, 1:whole, neutral) do inner, i, total
                        values, row = chunk(inner, i, shared)
                        (apply!(inner, fn, total, value!(inner, f, x, values, argument(inner, row))),)
                    end
                )
                if rest > 0
                    values, row = chunk(b, literal(whole + 1), shared)
                    last = apply!(b, keep_lanes, literal(fn), value!(b, f, x, values, argument(b, row)), literal(Val(rest)))
                    total = apply!(b, fn, total, last)
                end
                shared[v] = apply!(b, reduce_lanes, literal(fn), total)
            elseif is_column_map(f, op)
                value!(b, f, v, shared, argument(b, literal(1)))
            end
        end
    end
    loop!(b, 1:(R ÷ 16)) do inner, i
        values, row = chunk(inner, i, shared)
        value = apply!(inner, convert_elements, literal(O), value!(inner, f, result, values, argument(inner, row)))
        if O === OC
            store!(inner, value, out, row, j, literal(1))
        else
            bits = call!(inner, vreinterpret, Vec{32, OC}, literal(Vec{32, OC}), value)
            store!(inner, bits, out, one_based(inner, i, 32), j, literal(1))
        end
        nothing
    end
    return nothing
end

# The strips of a tile of a product of `Int8` matrices for `store_tile!`.
@intrinsic store_strips!(f, acc::Tile, out::Tile, ev::Tile, O::Type)::Nothing

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(store_strips!), ops)
    h, acc, out, ev, O = ops
    f = epilogue(h)
    emit_code!(kc, block, (acc, out, ev)) do b, acc, out, ev
        ir = b.ir
        strips_code!(b, f, code_type(ir, acc), code_type(ir, out), acc, out, ev, O)
    end
    return nothing
end

function strips_code!(
        b::RegionIR.Builder, f, ::Type{Tile{Int32, Tuple{8, N, MB}}}, ::Type{Tile{OC, Tuple{8, N, MB}}},
        acc, out, ev, ::Type{O},
    ) where {OC, N, MB, O}
    O === OC || error("IRON: a result of $O cannot be sent through a tile of $OC")
    shift = nothing
    if O !== Int32
        O === Int8 || error("IRON: a product of Int8 matrices is stored as Int32 or Int8, not $O")
        f, shift = narrowing(f)
    end
    V = Vec{16, Int32}
    if f !== nothing && f.result != f.product
        loop!(b, 1:MB) do b, bi
            loop!(b, 1:2:N) do b, j
                values = Dict{Any, Any}(f.product => load!(b, V, acc, literal(1), j, bi))
                argument(q, X) = call!(b, vreinterpret, V, literal(V), load!(b, Vec{64, Int8}, ev, literal(1), literal(q), bi))
                store!(b, value!(b, f, f.result, values, argument), acc, literal(1), j, bi)
                nothing
            end
            nothing
        end
    end
    if shift !== nothing
        loop!(b, 1:MB) do b, bi
            loop!(b, 1:8:N) do b, j
                wide = load!(b, Vec{64, Int32}, acc, literal(1), j, bi)
                narrow = call!(b, vsrs, Vec{64, Int8}, literal(Vec{64, Int8}), wide, literal(Int32(shift)))
                store!(b, narrow, out, literal(1), j, bi)
                nothing
            end
            nothing
        end
    end
    return nothing
end

# --- functions of columns longer than a tile ----------------------------------------
#
# A column that the cores computing the product do not hold whole is reduced in a
# pass of its own (see `ColumnPass`). A core then works on blocks of `MB` rows of
# `Q` columns of `Float32`, which it keeps in the first 32 rows of a buffer
# `work` of 64: 32 consecutive rows of the block to a column of `work`, so
# `MB ÷ 32` of them to a column of the block. The other rows hold what the
# reductions of each column have come to so far, 16 lanes each: reduction `p` of
# column `j` in rows `16p + 17` on of column `j`.

const BLOCK = Vec{16, Float32}

no_argument(q, X) = error("IRON: a function of columns computed in a pass of its own takes no arguments")

# The row of `work` that reduction `p` of a column is kept in.
kept_row(p::Int) = 16 * p + 17

# Give the values of `f` that column `j` of a block shares, as far as they are
# computed before `stop` (an operation of `f`, or `nothing` for all of them),
# their code: a reduction from what is kept of it in `work`, any other from
# those.
function column_values!(b::RegionIR.Builder, f::Epilogue, work, j, stop)
    values = Dict{Any, Any}()
    p = 0
    for op in f.ops
        op == stop && break
        v = RegionIR.result(f.ir, op)
        if is_kind(f, op, k"npu.reduce_cols")
            kept = load!(b, BLOCK, work, literal(kept_row(p += 1)), j, literal(1))
            values[v] = apply!(b, reduce_lanes, literal(reduction_function(f, op)), kept)
        elseif is_column_map(f, op)
            value!(b, f, v, values, no_argument)
        end
    end
    return values
end

# Column `(j - 1) * wide + i` of `work`.
function work_column(b::RegionIR.Builder, j, wide::Int, i)
    before = call!(b, Base.mul_int, Int, call!(b, Base.sub_int, Int, j, literal(1)), literal(wide))
    return call!(b, Base.add_int, Int, before, i)
end

"""
    start_reduction!(f, work, Val(P), Val(Q))

Start reduction `P` of the function `f` for the `Q` columns of a block.
"""
@intrinsic start_reduction!(f::Hole, work::Tile, p::Val, q::Val)::Nothing

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(start_reduction!), ops)
    h, work, P, Q = ops[1], ops[2], unval(ops[3]), unval(ops[4])
    f = epilogue(h)
    fn = reduction_function(f, reductions(f)[P])
    emit_code!(kc, block, (work,)) do b, work
        neutral = apply!(b, lane_neutral, literal(fn), apply!(b, zero, literal(BLOCK)))
        loop!(b, 1:Q) do b, j
            store!(b, neutral, work, literal(kept_row(P)), j, literal(1))
            nothing
        end
    end
    return nothing
end

"""
    reduce_block!(f, work, Val(P), Val(MB), Val(Q), Val(V), Val(Keep))

Take the first `V` rows of the block in `work`, of `MB` rows and `Q` columns,
into reduction `P` of its columns. With `Keep`, what is reduced is left in place
of the product it is computed from.
"""
@intrinsic reduce_block!(f::Hole, work::Tile, p::Val, mb::Val, q::Val, v::Val, keep::Val)::Nothing

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(reduce_block!), ops)
    h, work = ops[1], ops[2]
    P, MB, Q, V, Keep = map(unval, ops[3:7])
    f = epilogue(h)
    reduction = reductions(f)[P]
    fn, x = reduction_function(f, reduction), RegionIR.operand(f.ir, reduction, :x)
    wide = MB ÷ 32
    emit_code!(kc, block, (work,)) do b, work
        loop!(b, 1:Q) do b, j
            shared = column_values!(b, f, work, j, reduction)
            # The rows `row` on of column `column` of `work`, of which `count`
            # are taken into `total`.
            function take(b, total, row, column, count)
                values = copy(shared)
                values[f.product] = load!(b, BLOCK, work, literal(row), column, literal(1))
                value = value!(b, f, x, values, no_argument)
                Keep && store!(b, value, work, literal(row), column, literal(1))
                return apply!(b, fn, total, apply!(b, keep_lanes, literal(fn), value, literal(Val(count))))
            end
            total = load!(b, BLOCK, work, literal(kept_row(P)), j, literal(1))
            total = only(
                loop!(b, 1:(V ÷ 32), total) do b, i, total
                    column = work_column(b, j, wide, i)
                    (take(b, take(b, total, 1, column, 16), 17, column, 16),)
                end
            )
            rest = V % 32
            last = work_column(b, j, wide, literal(V ÷ 32 + 1))
            rest > 0 && (total = take(b, total, 1, last, min(rest, 16)))
            rest > 16 && (total = take(b, total, 17, last, rest - 16))
            store!(b, total, work, literal(kept_row(P)), j, literal(1))
            nothing
        end
    end
    return nothing
end

"""
    store_block!(f, work, out, Val(MB), Val(Q), Val(Kept))

Write the function `f` of the block in `work` to the FIFO object `out`, as pairs
of `BFloat16`, with the reductions of its columns complete. With `Kept`, the
block holds what the last reduction is taken over (see [`reduce_block!`](@ref)).
"""
@intrinsic store_block!(f::Hole, work::Tile, out::Tile, mb::Val, q::Val, kept::Val)::Nothing

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(store_block!), ops)
    h, work, out = ops[1], ops[2], ops[3]
    MB, Q, Kept = map(unval, ops[4:6])
    f = epilogue(h)
    wide = MB ÷ 32
    # What the block holds in place of the product.
    held = Kept ? RegionIR.operand(f.ir, last(reductions(f)), :x) : f.product
    emit_code!(kc, block, (work, out)) do b, work, out
        loop!(b, 1:Q) do b, j
            shared = column_values!(b, f, work, j, nothing)
            loop!(b, 1:wide) do b, i
                column = work_column(b, j, wide, i)
                for row in (1, 17)
                    values = copy(shared)
                    values[held] = load!(b, BLOCK, work, literal(row), column, literal(1))
                    value = apply!(b, convert_elements, literal(Float32), value!(b, f, f.result, values, no_argument))
                    bits = call!(b, vreinterpret, Vec{32, BFloat16}, literal(Vec{32, BFloat16}), value)
                    store!(b, bits, out, literal(2 * row - 1), column, literal(1))
                end
                nothing
            end
            nothing
        end
    end
    return nothing
end
