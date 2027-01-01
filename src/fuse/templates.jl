# `@fuse` on the tile back end: a stage that `@fuse` records becomes a call of a
# tile kernel, a `TileStage` of its launch, and runs as the stages of `@npu`
# programs do.
#
# The kernel of a stage is made from a template, a tile kernel written here as
# a user's kernel is, that calls `stage_columns` where the function
# of the stage is applied. The code of that function, which `@fuse` recorded as
# IR, is put there (`splice_stage!`), so a kernel is the code of its template
# with the function in it, and two stages with the same code are one kernel.
#
# The kernels are made in `kernels.jl`. Which tiles a stage has is chosen among
# the forms of `forms.jl` by the times of `cost.jl`, in `choice.jl`, and
# `tile_launch.jl` makes launches of the stages.

# --- the function of a stage in a kernel ---------------------------------------------------

"""
    stage_columns(sums, O, offset, arguments...) -> Tile

Where a template applies the function of its stage: a tile of `O` of the size of the tile
`sums`, each column of which is the function of that column of `sums`. An argument of the
function that is a column holds an element for every row of the result, of which those of
this tile start after the first `offset`; one that is a row holds a number for each column,
and one that is a `Float32` is a number of the launch.

It is replaced by the code of the function before the kernel is analyzed (see
`splice_stage!`), which may change `sums`: nothing reads them afterwards.
"""
@intrinsic stage_columns(sums::Tile{S, D}, ::Type{O}, offset::Int, arguments...)::Tile{O, D} where {S, D, O}

"""
    pooled_columns(sums, O, offset, arguments...) -> Tile

Where the template of a convolution applies the part of the function of its stage before the
pooling, as [`stage_columns`](@ref) is the part after it.
"""
@intrinsic pooled_columns(sums::Tile{S, D}, ::Type{O}, offset::Int, arguments...)::Tile{O, D} where {S, D, O}

# The most rows of a tile whose column has the code of a function written out
# for each of its vectors. A taller one is computed in loops over its vectors,
# which is as fast, as measured, and less code: the code of the kernels of a
# launch, or of a shared design, has to fit the program memory of a core.
# Without a function the vectors are only converted, which is faster written
# out, for up to `UNROLLED_ROWS`.
const UNROLLED_FUNCTION_ROWS = 16
const UNROLLED_ROWS = 64

# The code of `stage_columns` for column `j` of the result `out` and the function `f`, an
# `Epilogue` or `nothing`, where `b` builds: its vectors of 16 rows, one after another.
function stage_column_code!(b::RegionIR.Builder, f, acc, out, j, offset, arguments::Vector{Any})
    ir = b.ir
    S, O = eltype(code_type(ir, acc)), eltype(code_type(ir, out))
    R = first(size(code_type(ir, acc)))
    V = Vec{16, S}
    # The narrowing of a product of `Int8` is part of the store.
    f, shift = O === Int8 ? narrowing(f) : (f, nothing)
    if R > (f === nothing ? UNROLLED_ROWS : UNROLLED_FUNCTION_ROWS)
        return looped_stage_column_code!(b, f, shift, V, O, acc, out, j, offset, arguments, R)
    end
    product, result = product_value(f), result_value(f)
    rows = 1:16:R
    chunks = [Dict{Any, Any}() for _ in rows]
    argument(row) = stage_argument(b, arguments, offset, literal(row))
    sums_at(row) = load!(b, V, acc, literal(row), j)
    # What is the same down a column is computed first, from all of the column.
    if has_reductions(f)
        foreach((chunk, row) -> chunk[product] = sums_at(row), chunks, rows)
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
        haskey(chunk, product) || (chunk[product] = sums_at(row))
        value = stored_value!(b, O, shift, value!(b, f, result, chunk, argument(row)))
        store!(b, value, out, literal(row), j)
    end
    return nothing
end

# The vector `value` of a result as elements of `O`: converted, or shifted right
# by `shift` bits, rounded and saturated.
stored_value!(b, ::Type{O}, ::Nothing, value) where {O} = apply!(b, convert_elements, literal(O), value)
stored_value!(b, ::Type{O}, shift::Integer, value) where {O} =
    call!(b, vsrs, Vec{16, O}, literal(Vec{16, O}), value, literal(Int32(shift)))

# Whether the function `f` has sums or maxima of columns in it. The part of a
# function that is split has the rows of the columns of all of it (see
# `split_columns`), with or without reductions of its own.
has_reductions(f::Epilogue) = !isempty(reductions(f))
has_reductions(::Nothing) = false

# What builds the vector of an argument of the function of a stage for the
# rows from `row` on, where `b` builds: see `value!`.
function stage_argument(b::RegionIR.Builder, arguments::Vector{Any}, offset, row)
    ir = b.ir
    return function (q, X)
        x = arguments[q]
        T = code_type(ir, x)
        if T === Float32
            # An element of an array of channels is a number of its column too.
            X <: Arr && (X = array_eltype(X))
            # A number of the launch, in every lane: as the `Float32` it is
            # sent as, as the `BFloat16` it was given as, or as the `Int32` whose
            # bits were sent (see `sent_number`).
            X === Int32 && return call!(
                b, vbroadcast, Vec{16, Int32}, literal(Vec{16, Int32}), call!(b, Base.bitcast, Int32, literal(Int32), x),
            )
            lanes = call!(b, vbroadcast, Vec{16, Float32}, literal(Vec{16, Float32}), x)
            return X === Float32 ? lanes : apply!(b, convert_elements, literal(X), lanes)
        end
        T <: Tile || throw(KernelError("a function of a stage takes a $T as an argument, which a tile kernel has no code for"))
        return load!(b, Vec{16, eltype(T)}, x, call!(b, Base.add_int, Int, offset, row))
    end
end

# A number of a launch as the `Float32` that it is sent as: an `Int32` by its
# bits, as a `Float32` does not have all of them.
sent_number(x::Int32) = reinterpret(Float32, x)
sent_number(x) = Float32(x)
sent_number(x::Float64) = single(x)

# The code of `stage_column_code!` for a column of `R` rows as loops over its
# vectors of 16: one for every reduction, which is carried from vector to
# vector, and one for the result. A column that ends within a vector has that
# one reduced after the loop, without the lanes past its end, and the vectors
# after it are padding. Where the result is a function of what the last
# reduction is taken over (the exponentials of a softmax), those values are
# computed once: the loop of that reduction writes them over the column in
# `acc`, which nothing else reads after this code, and the result is computed
# from them.
function looped_stage_column_code!(
        b::RegionIR.Builder, f, shift, ::Type{V}, ::Type{O}, acc, out, j, offset, arguments::Vector{Any}, R::Int,
    ) where {V, O}
    product, result = product_value(f), result_value(f)
    whole, rest = has_reductions(f) ? divrem(column_rows(f), 16) : (R ÷ 16, 0)
    whole + (rest > 0) <= R ÷ 16 || throw(
        KernelError("a function of columns of $(column_rows(f)) rows is computed in a tile that holds them, not one of $R rows")
    )
    first_row(b, i) = call!(b, Base.add_int, Int, call!(b, Base.mul_int, Int, call!(b, Base.sub_int, Int, i, literal(1)), literal(16)), literal(1))
    # The values of vector `i` of the column: the product, and what the column shares.
    function chunk(b, i, shared)
        row = first_row(b, i)
        values = copy(shared)
        values[product] = load!(b, V, acc, row, j)
        return values, row
    end
    shared = Dict{Any, Any}()
    kept = (has_reductions(f) && keeps_operand(f)) ? RegionIR.operand(f.ir, last(reductions(f)), :x) : nothing
    if has_reductions(f)
        for op in f.ops
            v = RegionIR.result(f.ir, op)
            if is_kind(f, op, k"npu.reduce_cols")
                x, fn = RegionIR.operand(f.ir, op, :x), reduction_function(f, op)
                keep = op == last(reductions(f)) && kept !== nothing
                # The values of vector `i` that are reduced, written over the column if they are kept.
                function reduced(b, i)
                    values, row = chunk(b, i, shared)
                    value = value!(b, f, x, values, stage_argument(b, arguments, offset, row))
                    keep && store!(b, value, acc, row, j)
                    return value
                end
                neutral = apply!(b, lane_neutral, literal(fn), apply!(b, zero, literal(V)))
                total = only(loop!((inner, i, total) -> (apply!(inner, fn, total, reduced(inner, i)),), b, 1:whole, neutral))
                if rest > 0
                    last_lanes = apply!(b, keep_lanes, literal(fn), reduced(b, literal(whole + 1)), literal(Val(rest)))
                    total = apply!(b, fn, total, last_lanes)
                end
                shared[v] = apply!(b, reduce_lanes, literal(fn), total)
            elseif is_column_map(f, op)
                value!(b, f, v, shared, stage_argument(b, arguments, offset, literal(1)))
            end
        end
    end
    # The counter is the row, as in a broadcast: `emit_in_one_loop!` then makes one loop of all columns.
    loop!(b, 1:16:R) do inner, row
        values = copy(shared)
        values[something(kept, product)] = load!(inner, V, acc, row, j)
        value = stored_value!(inner, O, shift, value!(inner, f, result, values, stage_argument(inner, arguments, offset, row)))
        store!(inner, value, out, row, j)
        nothing
    end
    return nothing
end

"""
    splice_stage!(ir, f)

Put the code of the function `f` of a stage, an [`Epilogue`](@ref) or `nothing`
for none, where the code `ir` of a template calls [`stage_columns`](@ref).
"""
function splice_stage!(ir::RegionIR.IR, f)
    before, after = pool_sides(f)
    splice_stage!((b, code...) -> stage_column_code!(b, before, code...), ir, pooled_columns)
    return splice_stage!((b, code...) -> stage_column_code!(b, after, code...), ir)
end
# With `code!` as what builds the code of a column.
function splice_stage!(code!, ir::RegionIR.IR, intrinsic = stage_columns)
    calls = RegionIR.Op[]
    RegionIR.walk(op -> called(ir, op) === intrinsic && push!(calls, op), ir)
    for op in calls
        sums, _, offset, arguments... = collect(Any, RegionIR.operands(ir, op, :args))
        T = RegionIR.type(ir, RegionIR.result(ir, op))
        b = RegionIR.Builder(ir, RegionIR.before(op))
        out = call!(b, new_tile, T, literal(T))
        loop!(b, 1:last(size(T))) do inner, j
            code!(inner, sums, out, j, offset, Any[column_argument!(inner, a, j) for a in arguments])
            nothing
        end
        RegionIR.replace_uses!(ir, RegionIR.result(ir, op) => out)
        RegionIR.erase!(ir, op)
    end
    return ir
end

# What column `j` takes of the argument `a` of a function: of a row its number, as a `Float32`.
column_argument!(b::RegionIR.Builder, a, j) = code_type(b.ir, a) <: Tile{<:Any, <:Tuple{1, Any}} ? apply!(b, column_number, a, j) : a
@inline column_number(a::Tile, j::Int) = Float32(a[1, j])

# --- templates -------------------------------------------------------------------------------

# The tile of an argument of the function of a stage: its `rows` elements.
@inline rows_tile(a::TileArray{T, 1}, ::Val{rows}) where {T, rows} = nt.load(a, (1,), (rows,))
@inline rows_tile(a::TileArray{T, 2}, ::Val{rows}) where {T, rows} = reshape(nt.load(a, (1, 1), (rows, 1)), rows)
# A number of the launch is what it is for every row.
@inline rows_tile(a::Float32, ::Val) = a

# The `edge` of the tiles of rows of a stage that is computed over its columns.
# The tiles overlap where the rows are not whole tiles, unless the function of
# the stage has arguments that are arrays: a core holds those whole, and has
# the vectors of them only that start at whole vectors. Weights in low precision
# may be stored with their last rows as the last band, and then the tiles
# overlap, and a core is sent the arguments a tile of rows at a time. Or they
# are stored with zeros after their last rows, and then the tiles are padded.
@inline rows_edge(W, arguments::Tuple) = pads_rows(W) ? :pad : holds_rows(W) ? rows_edge(arguments) : :overlap
@inline pads_rows(W) = pads_rows(typeof(W))
pads_rows(::Type) = false
pads_rows(::Type{<:QuantizedTileArray{T, Chunk, State}}) where {T, Chunk, State} = first(State) === :padded
@inline rows_edge(::Tuple{}) = :overlap
@inline rows_edge(arguments::Tuple) = first(arguments) isa TileArray ? :pad : rows_edge(Base.tail(arguments))
@inline holds_rows(W) = true
@inline holds_rows(::QuantizedTileArray{T, Chunk, State}) where {T, Chunk, State} = first(State) !== :ended

# The arguments of a stage over columns that a core holds from the start, as
# tiles of `M` rows, or as they are if it does not hold them.
@inline held_rows(W, arguments::Tuple, ::Val{M}) where {M} = holds_rows(W) ? map(a -> rows_tile(a, Val(M)), arguments) : arguments

# The columns of `sums` of the tile `i` of rows, in its memory: the function of
# a stage may change them in place (`stage_columns`), which `nt.extract` does
# not allow, and nothing reads them afterwards.
@inline sums_rows(sums::Tile{S}, i::Int, (tm, tn)::NTuple{2, Int}) where {S} =
    tile_view(Tile{S, Tuple{tm, tn}}, sums, (i - 1) * tm * tn)

# The function of the stage of the tile `acc` of sums for the tile `i` of rows.
@inline staged_rows(W, acc::Tile{S, Tuple{tm, tn}}, ::Type{O}, i::Int, held::Tuple) where {S, tm, tn, O} =
    holds_rows(W) ? staged(acc, O, (i - 1) * tm, held) : staged(acc, O, 0, map(a -> band_tile(a, i, Val(tm)), held))

# Whether a product with weights of the type `W` stores zeros past the last row
# of a result of `O`. They are rows of zeros that the next product may load from
# its `x`, also where the function of this one is infinite or not a number.
zeroes_rows(W::Type, O::Type) = O === BFloat16 && pads_rows(W)

# `out`, the tile `i` of rows of the result of a product with the weights `W`,
# with zeros past the last row of the result (see `zeroes_rows`).
@inline function zero_padding(W, out::Tile{O, Tuple{tm, tn}}, i::Integer) where {O, tm, tn}
    zeroes_rows(typeof(W), O) || return out
    lanes = 32
    V = Vec{lanes, O}
    rows = clamp(size(W, 1) - tm * (i - 1), 0, tm)
    for c in 1:tn, v in (rows ÷ lanes + 1):(tm ÷ lanes)
        row = lanes * (v - 1) + 1
        # The first `kept` lanes are moved to the end of a register and back to
        # its start, which puts zeros after them.
        kept = max(rows - row + 1, 0)
        moved = vwindow(zero(V), vload(V, out, row, c), kept)
        vstore!(vwindow(moved, zero(V), lanes - kept), out, row, c)
    end
    return out
end

# The type that a core adds up the products of the weights `W` in.
@inline sums_type(W) = eltype(W) === Int8 ? Int32 : Float32

# The `edge` of the tiles of the inner dimension of a product, the columns of
# the weights and the rows of `x`: they are added up, so the last ones are
# padded, unless the last band of an `x` in low precision is stored as its last
# rows (see `end_aligned`). Some of those are in the band before too, which
# `part_rows` makes zeros.
@inline inner_edge(x) = :pad
@inline inner_edge(::QuantizedTileArray{T, Chunk, State}) where {T, Chunk, State} = first(State) === :ended ? :overlap : :pad

# The `edge` of `inner_edge` for a kernel that takes `x` in more than one part:
# the last part of an `x` of `Int8` is its last rows too, as the host would
# copy the weights and `x` to arrays of whole parts for every launch otherwise.
@inline parts_edge(x) = inner_edge(x)
@inline parts_edge(::TileArray{Int8}) = :overlap

# The part `p` of `parts` of `x`, whose tile is `xs`, for its `edge` (see
# `inner_edge` and `parts_edge`).
@inline part_rows(xs::Tile, x, ::Val{:pad}, p::Int, parts::Int) = xs
# A tile of `Int8` is made zeros where it is. The launch says how many rows the
# last part shares with the one before, none where it is padded.
@inline function part_rows(xs::Tile{Int8, Tuple{Kp, tn}}, x, ::Val{:overlap}, p::Int, parts::Int) where {Kp, tn}
    p == parts || return xs
    clear_rows!(xs, tile_overlap(x, 1, Kp))
    return xs
end
# An `x` in low precision is stored so, whatever the launch does.
@inline function part_rows(xs::Tile{BFloat16, Tuple{Kp, tn}}, x, ::Val{:overlap}, p::Int, parts::Int) where {Kp, tn}
    twice = ifelse(p == parts, Kp * parts - size(x, 1), 0)
    out = tile_copy(xs)
    for c in 1:tn, k in 1:twice
        out[k, c] = zero(BFloat16)
    end
    return out
end

# The function of the stage of the tile `acc` of sums, as a tile of `O`, or the
# sums as they are for an `O` of `Nothing` (see `results_type`).
@inline staged(acc::Tile, ::Type{Nothing}, offset::Int, held::Tuple{}) = acc
@inline staged(acc::Tile, ::Type{O}, offset::Int, held::Tuple) where {O} = stage_columns(acc, O, offset, held...)

"""
    fused_columns!(y, W, x, tiles, O, arguments...)

The template of a stage `y .= f.(W * x, arguments...)` as a tile kernel over
the columns of `x`: a grid point is `tn` columns, for which a core holds the
tile of `x` and the arguments, and is sent the weights `tm` rows at a time.
`tiles` is `(tm, tn, K, M)`, with `M` the rows of the result in whole tiles,
and `O` the element type of `y`. The weights and `x` may be in low precision:
`x` is decoded once, and so is a tile of the weights, before it is multiplied (see
[`nt.QuantizedTile`](@ref)). Only the tiles of the arguments depend on
`M`: without arguments that are arrays it is 0, and the kernel is one for
results of any number of rows.

Columns that are not whole tiles are computed in tiles that overlap, as the
rows are without arguments that are arrays (see `rows_edge`): an element of the
result is the same in every tile, and no array is copied to be padded.
"""
function fused_columns!(y, W, x, tiles, ::Type{O}, arguments::Vararg{Any, Q}) where {O, Q}
    tm, tn, K, M = tiles
    j, rows = nt.bid(1), rows_edge(W, arguments)
    xs = decoded(nt.load(x, (1, j), (K, tn); edge = (:pad, :overlap)))
    held = held_rows(W, arguments, Val(M))
    for i in 1:nt.num_tiles(W, 1, (tm, K))
        acc = muladd(decoded(nt.load(W, (i, 1), (tm, K); edge = (rows, :pad))), xs, zeros(sums_type(W), tm, tn))
        out = zero_padding(W, staged_rows(W, acc, O, i, held), i)
        nt.store(y, (i, j), out; edge = (rows, :overlap))
    end
    return nothing
end

"""
    fused_columns_parts!(y, W, x, parts, tiles, O, arguments...)

The stage of [`fused_columns!`](@ref) for weights of more columns than a core
holds a tile of: `x` is loaded in `parts` tiles of `Kp` rows, and for each the
weights of every tile of rows, whose sums a core keeps side by side until all
parts are added. `tiles` is `(tm, tn, Kp, M, step)`.

The parts are `step` columns of the weights apart, and each but the last is
multiplied in its first `step` columns only: with a `step` of less than `Kp`
the tiles overlap, and the parts of weights of any number of columns are
tiles of `Kp`, as the tiles of the other stages of a launch are (see
[`dense_forms`](@ref)).
"""
function fused_columns_parts!(y, W, x, parts::Int, tiles, ::Type{O}, arguments::Vararg{Any, Q}) where {O, Q}
    tm, tn, Kp, M, step = tiles
    j, rows = nt.bid(1), rows_edge(W, arguments)
    held = held_rows(W, arguments, Val(M))
    sums = add_terms(zeros(sums_type(W), tm, tn * (M ÷ tm)), y, j, (tm, tn), rows, ((Kp, step, parts),), (W, x), Val(true))
    for i in 1:nt.num_tiles(y, 1, (tm, tn))
        out = zero_padding(W, staged_rows(W, sums_rows(sums, i, (tm, tn)), O, i, held), i)
        nt.store(y, (i, j), out; edge = (rows, :overlap))
    end
    return nothing
end

# The products of the terms `forms`, each `(Kp, step, parts)`, added to `sums`:
# `rest` starts with the weights and the `x` of each. A term is added as the
# parts of [`fused_columns_parts!`](@ref) are, all of it as one part where a
# core holds a tile of its weights. `rows` is the `edge` of the tiles of rows
# (the parts of the columns of weights are added up, so they are padded).
# The product of a part is added to the columns of `sums` of its tile of rows
# (`add_rows`), for the first `step` columns of the weights and as many rows
# of `x` where the parts overlap. With `many`, every term is more than one
# part (see `parts_edge`).
@inline add_terms(sums::Tile, y, j::Integer, shape::NTuple{2, Int}, rows::Symbol, ::Tuple{}, rest::Tuple, ::Val) = sums
@inline function add_terms(sums::Tile, y, j::Integer, shape::NTuple{2, Int}, rows::Symbol, forms::Tuple, rest::Tuple, many::Val{Many}) where {Many}
    tm, tn = shape
    Kp, step, parts = first(forms)
    x = rest[2]
    inner = Many ? parts_edge(x) : inner_edge(x)
    weights = nt.eachtile(rest[1], (tm, Kp); step = (tm, step), edge = (rows, inner))
    columns = nt.eachtile(x, (Kp, tn); step = (step, tn), edge = (inner, :overlap))
    if step == Kp
        # Parts that do not overlap are all added whole: one loop, and its code once.
        for p in 1:parts
            xs = part_rows(decoded(nt.load(columns, (p, j))), x, Val(inner), p, parts)
            for i in 1:nt.num_tiles(y, 1, (tm, tn))
                sums = add_rows(sums, i, decoded(nt.load(weights, (i, p))), xs)
            end
        end
    else
        for p in 1:(parts - 1)
            xs = nt.load(columns, (p, j))
            for i in 1:nt.num_tiles(y, 1, (tm, tn))
                w = nt.load(weights, (i, p))
                sums = add_rows(sums, i, nt.extract(w, (1, 1), (tm, step)), nt.extract(xs, (1, 1), (step, tn)))
            end
        end
        xs = nt.load(columns, (parts, j))
        for i in 1:nt.num_tiles(y, 1, (tm, tn))
            sums = add_rows(sums, i, decoded(nt.load(weights, (i, parts))), xs)
        end
    end
    return add_terms(sums, y, j, shape, rows, Base.tail(forms), Base.tail(Base.tail(rest)), many)
end

# `sums` with the product `w * xs` added to its tile of rows `i`, the columns
# of the product's size after those of the tiles of rows before it. A core
# adds it where it is, in the memory of `sums`.
@inline function add_rows(sums::Tile, i::Int, w, xs)
    shape = (size(w, 1), size(xs, 2))
    return nt.insert(sums, (1, i), muladd(w, xs, nt.extract(sums, (1, i), shape)))
end

# What follows the weights and the `x` of the terms `forms` in `rest`.
@inline after_terms(::Tuple{}, rest::Tuple) = rest
@inline after_terms(forms::Tuple, rest::Tuple) = after_terms(Base.tail(forms), Base.tail(Base.tail(rest)))

"""
    fused_sum_columns!(y, tiles, O, operands...)

The template of a stage `y .= f.(W1 * x1 .+ W2 * x2 .+ ..., arguments...)`, a
sum of products, as a tile kernel over the columns of the `x`: a grid point
is `tn` columns, and a core adds the products of all terms to one tile of
sums, each as [`fused_columns_parts!`](@ref) adds its parts. `tiles` is
`(tm, tn, M, forms)` with `(Kp, step, parts)` for each term in `forms`, and
`operands` are the weights and the `x` of each term, then the arguments of
`f`.
"""
function fused_sum_columns!(y, tiles, ::Type{O}, operands::Vararg{Any, Q}) where {O, Q}
    tm, tn, M, forms = tiles
    j, arguments = nt.bid(1), after_terms(forms, operands)
    W = first(operands)
    rows = rows_edge(W, arguments)
    held = held_rows(W, arguments, Val(M))
    sums = add_terms(zeros(sums_type(W), tm, tn * (M ÷ tm)), y, j, (tm, tn), rows, forms, operands, Val(false))
    for i in 1:nt.num_tiles(y, 1, (tm, tn))
        nt.store(y, (i, j), staged_rows(W, sums_rows(sums, i, (tm, tn)), O, i, held); edge = (rows, :overlap))
    end
    return nothing
end

# The tile of an argument of the function of a stage for band `i` of `rows`
# rows, of which the last overlaps the one before it.
@inline band_tile(a::TileArray{T, 1}, i::Integer, ::Val{rows}) where {T, rows} = nt.load(a, (i,), (rows,); edge = :overlap)
@inline band_tile(a::TileArray{T, 2}, i::Integer, ::Val{rows}) where {T, rows} =
    reshape(nt.load(a, (i, 1), (rows, 1); edge = (:overlap, :pad)), rows)
@inline band_tile(a::Union{Float32, Int}, ::Integer, ::Val) = a

"""
    fused_bands!(y, W, x, groups, tiles, O, arguments...)

The stage of [`fused_columns!`](@ref) as a tile kernel over bands of the
weights: the grid is `(4, M / tm)`. A column of the array computes a band of
`tm` rows of the result at a time, each of its four cores `groups` tiles of
`tn` columns of it, one after the other, so a column is sent a band of the
weights once where [`fused_columns!`](@ref) sends it all of them in every
round. `tiles` is `(tm, tn, K, 0)`: the kernel does not depend on the rows of
the result.

A kernel is one for any number of columns: `groups` is a number of the
launch. The stage for few columns, with one tile for each core, and the one
of a shared design, whose launches differ in their columns.

The bands, and the tiles of columns, overlap where the rows and columns of the
result are not whole tiles.
"""
function fused_bands!(y, W, x, groups::Int, tiles, ::Type{O}, arguments::Vararg{Any, Q}) where {O, Q}
    tm, tn, K, M = tiles
    j, i = nt.bid(1), nt.bid(2)
    held = map(a -> band_tile(a, i, Val(tm)), arguments)
    w = decoded(nt.load(W, (i, 1), (tm, K); edge = (:overlap, :pad)))
    for g in 1:groups
        c = CORE_ROWS * (g - 1) + j
        acc = muladd(w, decoded(nt.load(x, (1, c), (K, tn); edge = (:pad, :overlap))), zeros(sums_type(W), tm, tn))
        out = zero_padding(W, staged(acc, O, 0, held), i)
        nt.store(y, (i, c), out; edge = :overlap)
    end
    return nothing
end

# The `edge` of the parts of `fused_bands_parts!`: those of `Int8`, which are
# `Kp` apart, end with `x` as for `parts_edge`; the others are padded.
@inline bands_edge(x) = :pad
@inline bands_edge(::TileArray{Int8}) = :overlap

"""
    fused_bands_parts!(y, W, x, parts, tiles, O, arguments...)

The stage of [`fused_bands!`](@ref) for weights of more columns than a core
holds a tile of: the band and `x` are loaded in `parts` tiles of `Kp` columns
and rows, `step` apart as those of [`fused_columns_parts!`](@ref) are.
`tiles` is `(tm, tn, Kp, 0, step)`.
"""
function fused_bands_parts!(y, W, x, parts::Int, tiles, ::Type{O}, arguments::Vararg{Any, Q}) where {O, Q}
    tm, tn, Kp, M, step = tiles
    j, i = nt.bid(1), nt.bid(2)
    held = map(a -> band_tile(a, i, Val(tm)), arguments)
    inner = bands_edge(x)
    weights = nt.eachtile(W, (tm, Kp); step = (tm, step), edge = (:overlap, inner))
    columns = nt.eachtile(x, (Kp, tn); step = (step, tn), edge = (inner, :overlap))
    sums = zeros(sums_type(W), tm, tn)
    for p in 1:(parts - 1)
        w, xs = nt.load(weights, (i, p)), nt.load(columns, (p, j))
        sums = muladd(nt.extract(w, (1, 1), (tm, step)), nt.extract(xs, (1, 1), (step, tn)), sums)
    end
    last = part_rows(nt.load(columns, (parts, j)), x, Val(inner), parts, parts)
    sums = muladd(nt.load(weights, (i, parts)), last, sums)
    out = zero_padding(W, staged(sums, O, 0, held), i)
    nt.store(y, (i, j), out; edge = :overlap)
    return nothing
end

"""
    fused_bands_groups!(y, W, x, parts, groups, tiles, O, arguments...)

The stage of [`fused_bands!`](@ref) for weights of more columns than a core
holds a tile of, which are loaded in `parts` tiles of `Kp` columns for each of
the `groups` tiles of `tn` columns of the result. Such a kernel computes a
stage of any size with tiles of any size. `tiles` is `(tm, tn, Kp, 0)`, or
`(tm, tn, Kp, 0, hold)` for tiles of `x` that a memory tile holds `hold` rows of
(see [`nt.load`](@ref)).

A group is a tile of columns for each core of a column of the array. Where
the columns are not whole groups, the last group is moved back as a whole to
end with them, rather than its last tile alone: its four tiles are then a
step apart, as those of the other groups are, and each part of them is one
transfer. Columns of fewer than a group are tiles of their own.

Parts that are `step` columns of the weights apart, fewer than `Kp`, are the
fourth of `tiles`: `(tm, tn, Kp, step)`. They are then evenly apart where whole
ones are not, which the launch sends as one transfer. The rows of `x` that a
part has in common with the one before count once: they are left out of the
product, or zeros in it for `Int8`.
"""
function fused_bands_groups!(y, W, x, parts::Int, groups::Int, tiles, ::Type{O}, arguments::Vararg{Any, Q}) where {O, Q}
    tm, tn, Kp, M = tiles
    apart = parts_apart(tiles)
    j, i, inner = nt.bid(1), nt.bid(2), parts_edge(x)
    held = map(a -> band_tile(a, i, Val(tm)), arguments)
    N, wide, hold = size(y, 2), CORE_ROWS * tn, tiles_hold(tiles...)
    # The columns of a tile of `x`, of which several are the tile of a group.
    n = loaded_columns(x, tn, Kp)
    if moves_groups(x) && N >= wide
        # Tiles placed at any column: those of a group are `tn` apart.
        xs = nt.eachtile(x, (Kp, n); step = (apart, 1), edge = (inner, :pad), hold)
        ys = nt.eachtile(y, (tm, n); step = (tm, 1), edge = (:overlap, :pad))
        for g in 1:(groups - 1)
            group_tile!(ys, W, xs, x, i, wide * (g - 1) + tn * (j - 1) + 1, n, parts, tiles, O, held)
        end
        group_tile!(ys, W, xs, x, i, N - wide + tn * (j - 1) + 1, n, parts, tiles, O, held)
    else
        xs = nt.eachtile(x, (Kp, n); step = (apart, n), edge = (inner, :overlap), hold)
        ys = nt.eachtile(y, (tm, n); edge = :overlap)
        for g in 1:groups
            group_tile!(ys, W, xs, x, i, (CORE_ROWS * (g - 1) + j - 1) * (tn ÷ n) + 1, 1, parts, tiles, O, held)
        end
    end
    return nothing
end

"""
    fused_shared!(y, blocks, wide, tiles, O, operands...)

The template of a stage of a shared design that is a product, or a sum of them, whose
function has no whole columns: `blocks` times, a core computes `wide` tiles of `tn` columns
of a tile of `tm` rows, of which it holds the sums, so that each part of the weights is sent
once for all of them. `operands` are the weights, `x` and the number of parts of each term,
then the arguments of the function. `tiles` is `(tm, tn, held, forms, place)`: a core has
room for `held` tiles of columns, and `forms` has the columns of a part of each term.

`place` says which tiles those are, and only that: kernels that differ in it have the same
code. It is `(over_bands, step)`, with `step = 4 * wide` tiles of columns for the cores of a
column of the array. Over bands the grid is `(4, M / tm)`, so a column of the array has one
band of the weights, and each block is the next columns. Otherwise it is
`(4, N / (tn * step))`: all cores are sent all weights, a band each block. The tiles that
the cores of a column compute at the same time are next to one another in both, so that the
host sends `x` and takes the result in runs of columns.
"""
function fused_shared!(y, blocks::Int, wide::Int, tiles, ::Type{O}, operands::Vararg{Any, Q}) where {O, Q}
    tm, tn, held, forms, place = tiles
    over_bands, step = first(place), last(place)
    W, arguments = first(operands), after_shared_terms(forms, operands)
    for q in 1:blocks
        i = over_bands ? nt.bid(2) : q
        j = step * ((over_bands ? q : nt.bid(2)) - 1) + nt.bid(1)
        given = map(a -> band_tile(a, i, Val(tm)), arguments)
        sums = add_shared_terms(zeros(sums_type(W), tm, tn * held), i, j, wide, (tm, tn), forms, operands)
        for c in 1:wide
            out = zero_padding(W, staged(sums_rows(sums, c, (tm, tn)), O, 0, given), i)
            nt.store(y, (i, j + CORE_ROWS * (c - 1)), out; edge = :overlap)
        end
    end
    return nothing
end

# What follows the weights, `x` and parts of the terms `forms` in `rest`.
@inline after_shared_terms(::Tuple{}, rest::Tuple) = rest
@inline after_shared_terms(forms::Tuple, rest::Tuple) = after_shared_terms(Base.tail(forms), Base.tail(Base.tail(Base.tail(rest))))

# The products of the terms `forms` for the band `i` and the `wide` tiles of columns from `j` on,
# `CORE_ROWS` apart, added to `sums`.
@inline add_shared_terms(sums::Tile, i::Integer, j::Int, wide::Int, shape, ::Tuple{}, rest::Tuple) = sums
@inline function add_shared_terms(sums::Tile, i::Integer, j::Int, wide::Int, shape, forms::Tuple, rest::Tuple)
    tm, tn = shape
    Kp = first(forms)
    W, x, parts = rest[1], rest[2], rest[3]
    inner = parts_edge(x)
    for p in 1:parts
        w = decoded(nt.load(W, (i, p), (tm, Kp); edge = (:overlap, inner)))
        for c in 1:wide
            xs = decoded(nt.load(x, (p, j + CORE_ROWS * (c - 1)), (Kp, tn); edge = (inner, :overlap)))
            sums = add_rows(sums, c, w, part_rows(xs, x, Val(inner), p, parts))
        end
    end
    return add_shared_terms(sums, i, j, wide, shape, Base.tail(forms), Base.tail(Base.tail(Base.tail(rest))))
end

# The `hold` of the tiles of `x` in the `tiles` of `fused_bands_groups!`.
@inline tiles_hold(tm, tn, Kp, M) = 0
@inline tiles_hold(tm, tn, Kp, M, hold) = hold

# How far apart the parts of `tiles` are: the fourth, or 0 for as far as they are wide.
@inline parts_apart(tiles) = tiles[4] == 0 ? tiles[3] : tiles[4]

# Whether the last group of columns of `x` can be moved back as a whole: a
# matrix in low precision is placed in whole chunks only.
@inline moves_groups(x) = true
@inline moves_groups(::QuantizedTileArray) = false

# The columns that a tile of `x` has of the `tn` of a group: all, or the half or the
# quarter of them that a core has room for two such tiles of.
@inline loaded_columns(x, tn::Int, Kp::Int) = eltype(x) === Int8 ? tn : loaded_columns(tn, Kp)
@inline loaded_columns(tn::Int, Kp::Int) = Kp * tn <= GROUP_COLUMN_ELEMENTS ? tn : Kp * tn <= 2 * GROUP_COLUMN_ELEMENTS ? tn ÷ 2 : tn ÷ 4

# Whether tiles of `x` of `TB` make up the group of `form` whole: the columns of the
# result that are left over otherwise would not be stored.
whole_groups(form, ::Type{TB}) where {TB} = whole_groups(form.kind, form.tn, form.Kp, TB)
function whole_groups(kind::Symbol, tn::Int, Kp::Int, ::Type{TB}) where {TB}
    (kind === :groups && TB !== Int8) || return true
    n = loaded_columns(tn, Kp)
    return n > 0 && tn % n == 0
end

# The tile of the result of `fused_bands_groups!` at column `c` of the tiles
# `ys`, from the tiles `xs` of `x`, which are those of its columns. Where a tile
# of `x` has fewer columns than the group, the tiles of it are `next` apart, and
# every tile of the weights is multiplied with all of them. A last group that is moved
# back to end with the array has columns in common with the one before: both compute
# them from the same weights and columns of `x`, and may store them (`overlap`).
@inline function group_tile!(ys, W, xs, x, i::Integer, c::Int, next::Int, parts::Int, tiles, ::Type{O}, held) where {O}
    tm, tn, Kp, M = tiles
    inner = parts_edge(x)
    sums = zeros(sums_type(W), tm, tn)
    step = parts_apart(tiles)
    if step != Kp && eltype(x) !== Int8
        # Parts that overlap: each but the last is multiplied in its first columns.
        weights = nt.eachtile(W, (tm, Kp); step = (tm, step), edge = (:overlap, inner))
        for p in 1:(parts - 1)
            w, part = nt.load(weights, (i, p)), nt.load(xs, (p, c))
            sums = muladd(nt.extract(w, (1, 1), (tm, step)), nt.extract(part, (1, 1), (step, tn)), sums)
        end
        sums = muladd(nt.load(weights, (i, parts)), nt.load(xs, (parts, c)), sums)
        out = zero_padding(W, staged(sums, O, 0, held), i)
        nt.store(ys, (i, c), out; overlap = true)
        return nothing
    end
    n = loaded_columns(x, tn, Kp)
    if n < tn
        for p in 1:parts
            w = decoded(nt.load(W, (i, p), (tm, Kp); edge = (:overlap, inner)))
            for q in 1:(tn ÷ n)
                part = part_rows(decoded(nt.load(xs, (p, c + next * (q - 1)))), x, Val(inner), p, parts)
                sums = add_rows(sums, q, w, part)
            end
        end
        for q in 1:(tn ÷ n)
            out = zero_padding(W, staged(sums_rows(sums, q, (tm, n)), O, 0, held), i)
            nt.store(ys, (i, c + next * (q - 1)), out; overlap = true)
        end
        return nothing
    end
    if step != Kp
        # `Int8` in blocks of 8x8: the rows that a part shares with the one before are zeros in it.
        weights = nt.eachtile(W, (tm, Kp); step = (tm, step), edge = (:overlap, inner))
        for p in 1:parts
            part = nt.load(xs, (p, c))
            p == 1 || clear_rows!(part, Kp - step)
            sums = muladd(nt.load(weights, (i, p)), part, sums)
        end
        out = zero_padding(W, staged(sums, O, 0, held), i)
        nt.store(ys, (i, c), out; overlap = true)
        return nothing
    end
    for p in 1:parts
        part = part_rows(decoded(nt.load(xs, (p, c))), x, Val(inner), p, parts)
        sums = muladd(decoded(nt.load(W, (i, p), (tm, Kp); edge = (:overlap, inner))), part, sums)
    end
    out = zero_padding(W, staged(sums, O, 0, held), i)
    nt.store(ys, (i, c), out; overlap = true)
    return nothing
end

"""
    fused_spread_columns!(y, W, x, parts, groups, tiles, O, arguments...)

The template of a stage whose function takes whole columns, as a tile kernel
that can run on a design over rows: the grid is `(4, 8)`, every core of a row
is sent the same tiles of `x`, those of all 8 cores, and computes the columns
of its own. The weights are one tile of `tm` rows, the whole columns, in
`parts`. `tiles` is `(tm, tn, Kp, 0)`, or `(tm, tn, Kp, 0, cols)` for a design on
`cols` columns, whose grid is `(4, cols)`.
"""
function fused_spread_columns!(y, W, x, parts::Int, groups::Int, tiles, ::Type{O}, arguments::Vararg{Any, Q}) where {O, Q}
    tm, tn, Kp, M = tiles
    apart = parts_apart(tiles)
    j, c, inner = nt.bid(1), nt.bid(2), parts_edge(x)
    held = held_rows(W, arguments, Val(tm))
    weights = nt.eachtile(W, (tm, Kp); step = (tm, apart), edge = (:pad, inner))
    cols = spread_cols(tiles)
    N, wide = size(y, 2), CORE_ROWS * cols * tn
    if moves_groups(x) && N >= wide
        # Tiles placed at any column: the last group ends with the columns.
        xs = nt.eachtile(x, (Kp, tn); step = (apart, 1), edge = (inner, :pad))
        ys = nt.eachtile(y, (tm, tn); step = (tm, 1), edge = :pad)
        for g in 1:(groups - 1)
            spread_tile!(ys, weights, xs, W, wide * (g - 1) + tn * (cols * (j - 1)) + 1, tn, c, parts, tiles, O, held)
        end
        spread_tile!(ys, weights, xs, W, N - wide + tn * (cols * (j - 1)) + 1, tn, c, parts, tiles, O, held)
    else
        xs = nt.eachtile(x, (Kp, tn); step = (apart, tn), edge = (inner, :overlap))
        ys = nt.eachtile(y, (tm, tn); edge = (:pad, :overlap))
        for g in 1:groups
            spread_tile!(ys, weights, xs, W, cols * (CORE_ROWS * (g - 1) + j - 1) + 1, 1, c, parts, tiles, O, held)
        end
    end
    return nothing
end

# The columns of the array that the `tiles` of `fused_spread_columns!` are for, and of a
# `fused_spread_pass!` of tiles `(M, tn, cols)`.
@inline spread_cols(tiles::NTuple{4, Int}) = CORE_COLUMNS
@inline spread_cols(tiles::NTuple{2, Int}) = CORE_COLUMNS
@inline spread_cols(tiles) = last(tiles)
# What `spread_cols` reads, for the end of the tiles of a kernel for `cols` columns.
spread_tail(cols::Int) = cols == CORE_COLUMNS ? () : (cols,)

# The tile of the result of `fused_spread_columns!` of the core in column `c` of
# the array: the tiles of `x` of its row are `next` apart, from column `first` on.
# Two groups may store the same columns, as in `group_tile!`.
@inline function spread_tile!(ys, weights, xs, W, first::Int, next::Int, c::Integer, parts::Int, tiles, ::Type{O}, held) where {O}
    tm, tn, Kp, M = tiles
    sums = zeros(sums_type(W), tm, tn)
    for p in 1:parts
        w = decoded(nt.load(weights, (1, p)))
        for q in 1:spread_cols(tiles)
            part = decoded(nt.load(xs, (p, first + next * (q - 1))))
            q == c && (sums = add_part(sums, w, part, p, parts, Val(parts_apart(tiles))))
        end
    end
    out = zero_padding(W, staged(sums, O, 0, held), 1)
    nt.store(ys, (1, first + next * (c - 1)), out; overlap = true)
    return nothing
end
@inline add_part(sums, w::Tile{A, Tuple{tm, Kp}}, part, p::Int, parts::Int, ::Val{Kp}) where {A, tm, Kp} = muladd(w, part, sums)
@inline function add_part(sums, w::Tile{A, Tuple{tm, Kp}}, part::Tile{B, Tuple{Kp, tn}}, p::Int, parts::Int, ::Val{step}) where {A, B, tm, Kp, tn, step}
    p == parts && return muladd(w, part, sums)
    return muladd(nt.extract(w, (1, 1), (tm, step)), nt.extract(part, (1, 1), (step, tn)), sums)
end

"""
    fused_spread_pass!(y, groups, tiles)

[`fused_column_pass!`](@ref) for a design over rows: the grid is `(4, 8)`, and
every core of a row is sent the columns of all 8, as in
[`fused_spread_columns!`](@ref). `tiles` is `(M, tn)`, or `(M, tn, cols)` for a
design on `cols` columns.
"""
function fused_spread_pass!(y, groups::Int, tiles)
    M, tn = tiles
    cols = spread_cols(tiles)
    j, c = nt.bid(1), nt.bid(2)
    for g in 1:groups
        own = Tile{Float32}(undef, M, tn)
        for q in 1:cols
            columns = nt.load(y, (1, cols * (CORE_ROWS * (g - 1) + j - 1) + q), (M, tn))
            q == c && copyto!(own, columns)
        end
        nt.store(y, (1, cols * (CORE_ROWS * (g - 1) + j - 1) + c), staged(own, Float32, 0, ()))
    end
    return nothing
end

# The type that the template of a stage with weights of `T`, results of `O` and
# the function `f` is given for its results: `Nothing` where they are the sums of
# products of `Int8` themselves, which a core then adds up in the tile that it
# stores. `fused_columns_parts!` keeps those of several tiles side by side.
results_type(template, @nospecialize(T), @nospecialize(O), f) =
    f === nothing && T === Int8 && O === Int32 && template !== fused_columns_parts! ? Nothing : O

"""
    fused_column_pass!(y, tiles)

The template of a function of the columns of `y`, a matrix of `Float32`, that
is computed in place: a grid point is `tn` columns, which a core holds whole.
`tiles` is `(M, tn)`, with `M` the rows of `y` in whole vectors.
"""
function fused_column_pass!(y, tiles)
    M, tn = tiles
    j = nt.bid(1)
    nt.store(y, (1, j), staged(nt.load(y, (1, j), (M, tn)), Float32, 0, ()))
    return nothing
end
