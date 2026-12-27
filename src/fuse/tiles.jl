# `@fuse` on the tile back end: a stage that `@fuse` records becomes a call of a
# tile kernel, an `nputile.stage` of its launch, and runs as the stages of
# `@npu` programs do.
#
#     #2: npu.launch {
#       %9 = nputile.stage %5, %2, %3, %4, 16 {kernel = 0x07, arguments = 4, axes = 1, stores = (1,)}
#       core.yield %9
#     }
#
# The kernel of a stage is made from a template, a tile kernel written here as
# the kernels of the library are, that calls `stage_column!` where the function
# of the stage is applied. The code of that function, which `@fuse` recorded as
# IR, is put there (`splice_stage!`), so a kernel is the code of its template
# with the function in it, and two stages with the same code are one kernel.

# --- the function of a stage in a kernel ---------------------------------------------------

"""
    stage_column!(acc, out, j, offset, arguments...)

Where a template applies the function of its stage: column `j` of the tile
`out` is the function of column `j` of the tile `acc` of sums, converted to the
element type of `out`. An argument of the function that is a tile holds an
element for every row of the result, of which those of this tile start after
the first `offset`; one that is a `Float32` is a number of the launch.

It is replaced by the code of the function before the kernel is analyzed (see
`splice_stage!`).
"""
@intrinsic stage_column!(acc::Tile, out::Tile, j::Int, offset::Int, arguments...)::Nothing

# The most rows of a tile whose column has the code of a function written out
# for each of its vectors. A taller one is computed in loops over its vectors,
# which is as fast, as measured, and less code: the code of the kernels of a
# launch, or of a shared design, has to fit the program memory of a core.
# Without a function the vectors are only converted, which is faster written
# out, for up to `UNROLLED_ROWS`.
const UNROLLED_FUNCTION_ROWS = 16

# The code of `stage_column!` for the function `f`, an `Epilogue` or `nothing`,
# where `b` builds: the vectors of 16 rows of the column, one after another.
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
    loop!(b, 1:(R ÷ 16)) do inner, i
        row = first_row(inner, i)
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
for none, where the code `ir` of a template calls [`stage_column!`](@ref).
"""
splice_stage!(ir::RegionIR.IR, f) = splice_stage!((b, code...) -> stage_column_code!(b, f, code...), ir)
function splice_stage!(code!, ir::RegionIR.IR)
    calls = RegionIR.Op[]
    RegionIR.walk(op -> called(ir, op) === stage_column! && push!(calls, op), ir)
    for op in calls
        acc, out, j, offset, arguments... = collect(Any, RegionIR.operands(ir, op, :args))
        code!(RegionIR.Builder(ir, RegionIR.before(op)), acc, out, j, offset, collect(Any, arguments))
        RegionIR.erase!(ir, op)
    end
    return ir
end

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
@inline pads_rows(W) = false
@inline pads_rows(::QuantizedTileArray{T, Chunk, State}) where {T, Chunk, State} = first(State) === :padded
@inline rows_edge(::Tuple{}) = :overlap
@inline rows_edge(arguments::Tuple) = first(arguments) isa TileArray ? :pad : rows_edge(Base.tail(arguments))
@inline holds_rows(W) = true
@inline holds_rows(::QuantizedTileArray{T, Chunk, State}) where {T, Chunk, State} = first(State) !== :ended

# The arguments of a stage over columns that a core holds from the start, as
# tiles of `M` rows, or as they are if it does not hold them.
@inline held_rows(W, arguments::Tuple, ::Val{M}) where {M} = holds_rows(W) ? map(a -> rows_tile(a, Val(M)), arguments) : arguments

# The columns of `sums` of the tile `i` of rows, in its memory: the function of
# a stage may change them in place (`stage_column!`), which `nt.extract` does
# not allow, and nothing reads them afterwards.
@inline sums_rows(sums::Tile{S}, i::Int, (tm, tn)::NTuple{2, Int}) where {S} =
    tile_view(Tile{S, Tuple{tm, tn}}, sums, (i - 1) * tm * tn)

# The function of the stage of the tile `acc` of sums for the tile `i` of rows.
@inline staged_rows(W, acc::Tile{S, Tuple{tm, tn}}, ::Type{O}, i::Int, held::Tuple) where {S, tm, tn, O} =
    holds_rows(W) ? staged(acc, O, (i - 1) * tm, held) : staged(acc, O, 0, map(a -> band_tile(a, i, Val(tm)), held))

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
@inline staged(acc::Tile{S, Tuple{tm, tn}}, ::Type{Nothing}, offset::Int, held::Tuple{}) where {S, tm, tn} = acc
@inline function staged(acc::Tile{S, Tuple{tm, tn}}, ::Type{O}, offset::Int, held::Tuple) where {S, tm, tn, O}
    out = Tile{O}(undef, tm, tn)
    for c in 1:tn
        stage_column!(acc, out, c, offset, held...)
    end
    return out
end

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
        nt.store(y, (i, j), staged_rows(W, acc, O, i, held); edge = (rows, :overlap))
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
        out = staged_rows(W, sums_rows(sums, i, (tm, tn)), O, i, held)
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
@inline add_terms(sums::Tile, y, j::Int, shape::NTuple{2, Int}, rows::Symbol, ::Tuple{}, rest::Tuple, ::Val) = sums
@inline function add_terms(sums::Tile, y, j::Int, shape::NTuple{2, Int}, rows::Symbol, forms::Tuple, rest::Tuple, many::Val{Many}) where {Many}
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
        out = staged_rows(W, sums_rows(sums, i, (tm, tn)), O, i, held)
        nt.store(y, (i, j), out; edge = (rows, :overlap))
    end
    return nothing
end

# The tile of an argument of the function of a stage for band `i` of `rows`
# rows, of which the last overlaps the one before it.
@inline band_tile(a::TileArray{T, 1}, i::Int, ::Val{rows}) where {T, rows} = nt.load(a, (i,), (rows,); edge = :overlap)
@inline band_tile(a::TileArray{T, 2}, i::Int, ::Val{rows}) where {T, rows} =
    reshape(nt.load(a, (i, 1), (rows, 1); edge = (:overlap, :pad)), rows)
@inline band_tile(a::Union{Float32, Int}, ::Int, ::Val) = a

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
        nt.store(y, (i, c), staged(acc, O, 0, held); edge = :overlap)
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
    nt.store(y, (i, j), staged(sums, O, 0, held); edge = :overlap)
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
            nt.store(y, (i, j + CORE_ROWS * (c - 1)), staged(sums_rows(sums, c, (tm, tn)), O, 0, given); edge = :overlap)
        end
    end
    return nothing
end

# What follows the weights, `x` and parts of the terms `forms` in `rest`.
@inline after_shared_terms(::Tuple{}, rest::Tuple) = rest
@inline after_shared_terms(forms::Tuple, rest::Tuple) = after_shared_terms(Base.tail(forms), Base.tail(Base.tail(Base.tail(rest))))

# The products of the terms `forms` for the band `i` and the `wide` tiles of columns from `j` on,
# `CORE_ROWS` apart, added to `sums`.
@inline add_shared_terms(sums::Tile, i::Int, j::Int, wide::Int, shape, ::Tuple{}, rest::Tuple) = sums
@inline function add_shared_terms(sums::Tile, i::Int, j::Int, wide::Int, shape, forms::Tuple, rest::Tuple)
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
# every tile of the weights is multiplied with all of them.
@inline function group_tile!(ys, W, xs, x, i::Int, c::Int, next::Int, parts::Int, tiles, ::Type{O}, held) where {O}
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
        nt.store(ys, (i, c), staged(sums, O, 0, held))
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
            nt.store(ys, (i, c + next * (q - 1)), staged(sums_rows(sums, q, (tm, n)), O, 0, held))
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
        nt.store(ys, (i, c), staged(sums, O, 0, held))
        return nothing
    end
    for p in 1:parts
        part = part_rows(decoded(nt.load(xs, (p, c))), x, Val(inner), p, parts)
        sums = muladd(decoded(nt.load(W, (i, p), (tm, Kp); edge = (:overlap, inner))), part, sums)
    end
    nt.store(ys, (i, c), staged(sums, O, 0, held))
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
# What `spread_cols` reads, for the end of the tiles of a kernel.
spread_tail() = tile_columns() == CORE_COLUMNS ? () : (tile_columns(),)

# The tile of the result of `fused_spread_columns!` of the core in column `c` of
# the array: the tiles of `x` of its row are `next` apart, from column `first` on.
@inline function spread_tile!(ys, weights, xs, W, first::Int, next::Int, c::Int, parts::Int, tiles, ::Type{O}, held) where {O}
    tm, tn, Kp, M = tiles
    sums = zeros(sums_type(W), tm, tn)
    for p in 1:parts
        w = decoded(nt.load(weights, (1, p)))
        for q in 1:spread_cols(tiles)
            part = decoded(nt.load(xs, (p, first + next * (q - 1))))
            q == c && (sums = add_part(sums, w, part, p, parts, Val(parts_apart(tiles))))
        end
    end
    nt.store(ys, (1, first + next * (c - 1)), staged(sums, O, 0, held))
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

# The size of an image and of its result, the columns of the weights and the
# images of a tile of the convolution `kernel`, as constants of a kernel.
@generated function conv_tile_dims(::ConvKernel{G, D, KS, C, F, O}) where {G, D, KS, C, F, O}
    g = conv_geometry(D, KS, C, F)
    return :(($D, $((g.PW, g.PH, C)), $(g.blocks * (g.K + g.Q)), $G))
end

"""
    fused_conv!(y, w, x, kernel)

The template of a stage that is a convolution, with its function and its
pooling, as a tile kernel: a grid point is the `G` images of `kernel`, a
[`ConvKernel`](@ref) whose function is that of the stage. `x` and `y` are the
arrays of `W x H x C x N` of the images and the results, and `w` the weights
with the arguments of the function as [`pack_conv_weights!`](@ref) writes them.
The last images of a batch that is not whole tiles are in two tiles.
"""
function fused_conv!(y, w, x, kernel)
    image, result, columns, G = conv_tile_dims(kernel)
    O = kernel_output(kernel)
    j = nt.bid(1)
    images = nt.load(x, (1, 1, 1, j), (image..., G); edge = (:pad, :pad, :pad, :overlap))
    weights = nt.load(w, (1, 1), (16, columns))
    results = Tile{O}(undef, result..., G)
    conv_images!(
        reshape(images, prod(image) * G), weights, reshape(results, prod(result) * G),
        Tile{O}(undef, 16), Tile{BFloat16}(undef, 16, prod(image)), kernel,
    )
    nt.store(y, (1, 1, 1, j), results; edge = (:pad, :pad, :pad, :overlap))
    return nothing
end

# The type that the template of a stage with weights of `T`, results of `O` and
# the function `f` is given for its results: `Nothing` where they are the sums of
# products of `Int8` themselves, which a core then adds up in the tile that it
# stores. `fused_columns_parts!` keeps those of several tiles side by side.
results_type(template, @nospecialize(T), @nospecialize(O), f) =
    f === nothing && T === Int8 && O === Int32 && template !== fused_columns_parts! ? Nothing : O

# --- the kernel of a stage -------------------------------------------------------------------

# The kernels made from templates, by template, argument types and function,
# each with the world age it was made in.
const FUSED_KERNELS = Dict{Any, Tuple{UInt, Union{Nothing, TileKernel}}}()

"""
    fused_kernel(template, argtypes, f) -> TileKernel

The tile kernel that is the code of `template` for `argtypes` with the code of
the function `f` of a stage in it, or `nothing` if that is no tile kernel.
Kernels with the same code are one (see [`interned_kernel`](@ref)).
"""
function fused_kernel(@nospecialize(template), @nospecialize(argtypes), f)
    kernel = made_kernel(template, argtypes, f)
    sources = KERNEL_SOURCES[]
    if sources !== nothing && kernel !== nothing
        made = get!(() -> KernelSource[], sources, kernel_identity(kernel))
        any(source -> source_key(source) == source_key((template, argtypes, f)), made) || push!(made, (template, argtypes, f))
    end
    return kernel
end

function made_kernel(@nospecialize(template), @nospecialize(argtypes), f)
    key = (template, argtypes, fused_key(f), fused_world(f))
    return @lock TILE_KERNELS_LOCK begin
        world = Base.get_world_counter()
        kept = get(FUSED_KERNELS, key, nothing)
        (kept !== nothing && kept[1] == world) && return kept[2]
        kernel = try
            # The arrays of a stage may be one, and its templates load outside of their loops.
            interned_kernel(tile_kernel(template, argtypes; splice = ir -> splice_stage!(ir, f), distinct = false))
        catch e
            e isa KernelError || rethrow()
            @debug "no tile kernel for a stage" template argtypes exception = e
            nothing
        end
        FUSED_KERNELS[key] = (world, kernel)
        kernel
    end
end

"""
    FusedStage

A stage of `@fuse` as a call of a tile kernel: the `kernel`, the `grid`, and
what the arguments of the kernel that a launch gives it are of the stage, in
order: `:dest`, `:a`, `:b`, the number of an argument of its function, or the
`RegionIR.Literal` of an integer, or `:weights` for the weights and the
arguments of a convolution as the host packs them for `packed`, its
[`ConvKernel`](@ref) (see `npu.conv_weights`). `padded` has the roles of the
arrays that do not hold whole tiles, which a launch reads and writes as a copy
that does, and `plan` is what the call moves for arrays of the stage's sizes.
`own` is the bytes that the cores load on their own streams (see `rows_pay`),
and `seconds` the estimates of [`dense_time`](@ref) for the call of a product,
in a design over columns and in one over rows; `apart` is the same where the
streams of the design have no tiles in strips (see `strip_streams`).
"""
struct FusedStage
    kernel::TileKernel
    grid::Dims
    roles::Vector{Any}
    padded::Vector{Any}
    packed::Union{Nothing, ConvKernel}
    plan::LaunchPlan
    own::Int
    seconds::NTuple{2, Float64}
    apart::NTuple{2, Float64}
end

# The call of `kernel` on `grid` for a stage whose arrays have `sizes`, by role.
function FusedStage(kernel::TileKernel, grid::Dims, roles::Vector{Any}, sizes::Dict{Any, Dims}, packed = nothing; seconds = (0.0, 0.0), apart = seconds)
    arrays = Any[role for role in roles if haskey(sizes, role)]
    integers = Int[role.value for role in roles if role isa RegionIR.Literal && role.value isa Int]
    plan = plan_launch(kernel; sizes = Dims[sizes[role] for role in arrays], grid, integers, reach = grid_reach(grid, in_place(kernel)))
    of = Dict{Int, Any}(zip(kernel.arrays, arrays))
    padded = unique!(Any[of[m.access.arg] for m in plan.mappings if m.padded != m.dims])
    own = own_bytes(kernel, Dims[sizes[role] for role in arrays])
    return FusedStage(kernel, grid, roles, padded, packed, plan, own, seconds, apart)
end

# What `fused_kernel` made a kernel of: its template, argument types, and function.
const KernelSource = Tuple{Any, Any, Union{Nothing, Epilogue}}

# What tells a source from another, whatever the code of its function is now.
source_key((template, argtypes, f)) = (template, argtypes, fused_key(f))

# Where `fused_kernel` adds what it makes kernels of, by kernel: set for a dry run.
const KERNEL_SOURCES = Base.ScopedValues.ScopedValue{Union{Nothing, Dict{UInt, Vector{KernelSource}}}}(nothing)

"""
    SharedFunctions(functions, slots)

The functions of several stages of a shared design as the function of one kernel, the
template of whose product is the same for all: of its arguments the first is the number
of the function that a launch wants, and those of `functions[k]` are at `slots[k]` of the
others. A core picks the function for every column, and has the code of the product once.
"""
struct SharedFunctions
    functions::Vector{Any}
    slots::Vector{Vector{Int}}
end
fused_key(f::SharedFunctions) = (map(fused_key, f.functions), f.slots)
fused_world(f::SharedFunctions) = maximum(fused_world, f.functions)

function splice_stage!(ir::RegionIR.IR, f::SharedFunctions)
    return splice_stage!(ir) do b, acc, out, j, offset, (which, arguments...)
        function pick!(b, k)
            code!(b) = stage_column_code!(b, f.functions[k], acc, out, j, offset, Any[arguments[slot] for slot in f.slots[k]])
            k == length(f.functions) && return code!(b)
            wanted = call!(b, ===, Bool, which, literal(k))
            RegionIR.if!(b, wanted) do this, others, _
                code!(this)
                RegionIR.yield!(this)
                pick!(others, k + 1)
                RegionIR.yield!(others)
            end
            return nothing
        end
        pick!(b, 1)
    end
end

"""
    UnusedArgument(T, size)

What a launch gives a kernel of [`SharedFunctions`](@ref) for an array of `T` that only
other functions of it take: the role of an argument of another stage (see `stand_ins`),
or of an array of zeros of the launch's own. It has the rows of the stage, as its tiles
are placed as those of the result are.
"""
struct UnusedArgument
    type::DataType
    size::Dims
end

"""
    SharedCall

How a stage of a shared design runs on the kernel of [`SharedFunctions`](@ref) that it is
part of, which is made of `source`: the number `which` of its function there, and for every
argument of all functions the number of the stage's own that it is, or the type of one that
the stage does not have. A kernel of one function has no `which`.
"""
struct SharedCall
    source::Tuple{Any, Any, Any}
    which::Union{Nothing, Int}
    arguments::Vector{Any}
end

# The types of the arguments of the `template` of a source as it is written (see `flat_template`).
source_types(template, argtypes) = Any[(template isa RebuiltArguments ? typeof(template).parameters[2] : argtypes).parameters...]

kernel_forms((tm, tn, held, forms, place)) = forms

# How many of the arguments of `types` of `template` come before those of the function
# of its stage, or `nothing` for one whose kernels stay one for each function.
function leading_arguments(template, types::Vector{Any})
    template === fused_shared! && return 5 + 3 * length(kernel_forms(types[4].parameters[2]))
    return nothing
end

"""
    shared_kernels(sources) -> (kernels, stages)

The kernels of the design for the kernels of `sources`: those that differ in the
functions of their stages only are one, and `stages` says for the identity of each which
it is of that (see [`SharedCall`](@ref)).
"""
function shared_kernels(sources::Vector{Pair{TileKernel, KernelSource}})
    kernels, stages = TileKernel[], Dict{UInt, SharedCall}()
    products = map(sources) do (_, (template, argtypes, _))
        types = source_types(template, argtypes)
        leading = leading_arguments(written_kernel(template), types)
        leading === nothing ? nothing : (written_kernel(template), types[1:leading])
    end
    for (n, product) in enumerate(products)
        together = product === nothing ? [n] : findall(==(product), products)
        # They are where the first of them is.
        first(together) == n || continue
        made = product === nothing ? nothing : shared_functions_kernel(sources[together], first(product), last(product))
        if made === nothing
            append!(kernels, map(m -> first(sources[m]), together))
        else
            push!(kernels, first(made))
            for (m, stage) in zip(together, last(made))
                stages[kernel_identity(first(sources[m]))] = stage
            end
        end
    end
    return unique!(kernel_identity, kernels), stages
end

# The kernel of the functions of all `sources`, whose `template` and types of `leading`
# arguments are the same, and the `SharedCall` of each; `nothing` if that is no tile kernel.
function shared_functions_kernel(sources::Vector{Pair{TileKernel, KernelSource}}, template, leading::Vector{Any})
    slots, taken = Any[], Vector{Int}[]
    for (_, (given, argtypes, _)) in sources
        mine = Int[]
        for T in source_types(given, argtypes)[(length(leading) + 1):end]
            slot = findfirst(s -> slots[s] === T && !(s in mine), eachindex(slots))
            push!(mine, slot === nothing ? length(push!(slots, T)) : slot)
        end
        push!(taken, mine)
    end
    alone = length(sources) == 1
    types = alone ? Any[leading..., slots...] : Any[leading..., Int, slots...]
    f = alone ? last(last(only(sources))) : SharedFunctions(Any[f for (_, (_, _, f)) in sources], taken)
    source = (flat_template(template, types)..., f)
    kernel = made_kernel(source...)
    kernel === nothing && return nothing
    own(mine) = Any[something(findfirst(==(s), mine), slots[s]) for s in eachindex(slots)]
    return kernel, [SharedCall(source, alone ? nothing : k, own(mine)) for (k, mine) in enumerate(taken)]
end

# The kernel of a source, one of `fused_shared!`, with its tiles at `place`, or `nothing` if
# its code would not be that of the source: a design runs both as one program.
function placed_kernel((template, argtypes, f)::Tuple{Any, Any, Any}, place::Tuple{Bool, Int})
    kernel = made_kernel(template, argtypes, f)
    types = source_types(template, argtypes)
    tiles = types[4].parameters[2]
    last(tiles) == place && return kernel
    types[4] = typeof(Constant((Base.front(tiles)..., place)))
    other = (flat_template(fused_shared!, types)..., f)
    placed = made_kernel(other...)
    placed === nothing && return nothing
    same = @lock TILE_KERNELS_LOCK get!(SAME_PROGRAM, kernel_identity(placed)) do
        codes = map(((t, argtypes, f),) -> tile_kernel(t, argtypes; splice = ir -> splice_stage!(ir, f), distinct = false), ((template, argtypes, f), other))
        same_core_code(codes...) ? kernel_identity(kernel) : kernel_identity(placed)
    end
    return same == kernel_identity(kernel) ? placed : nothing
end

# The roles that a stage of `M` rows adds to those of its operands for its function with
# `count` arguments, on the kernel of `stage` or, with `nothing`, on its own. `sizes` has
# those of what the stage does not have added.
function function_roles!(sizes::Dict{Any, Dims}, stage::Union{Nothing, SharedCall}, count::Int, M::Int)
    stage === nothing && return Any[1:count;]
    roles = stage.which === nothing ? Any[] : Any[RegionIR.Literal(stage.which)]
    for argument in stage.arguments
        if argument isa Int
            push!(roles, argument)
        elseif argument === Float32
            push!(roles, RegionIR.Literal(0.0f0))
        else
            T, rank = argument.parameters
            role = UnusedArgument(T, ntuple(d -> d == 1 ? M : 1, rank))
            push!(roles, role)
            sizes[role] = role.size
        end
    end
    return roles
end

"""
    SharedTiles(sources)

The tile kernels of an [`IRON.SharedDesign`](@ref) of tile kernels: those that
the stages of its dry run are, each with the `sources` that it was made of,
which are those of every launch on the design. `ids` is what identifies them, and
`design` the kernels that the cores have for them: `stages` says which of those a kernel
is part of (see [`shared_kernels`](@ref)).
They are made again where a function of theirs is defined again (see
`shared_tiles`), of which `worlds` tells the definitions they have.
"""
mutable struct SharedTiles
    const sources::Vector{Pair{TileKernel, Vector{KernelSource}}}
    kernels::Vector{TileKernel}
    ids::Set{UInt}
    worlds::Vector{UInt}
    design::Vector{TileKernel}
    stages::Dict{UInt, SharedCall}
end
function SharedTiles(sources::Vector{Pair{TileKernel, Vector{KernelSource}}})
    kernels = map(first, sources)
    # Those of another design may be of functions as they were: no `worlds` yet.
    shared = SharedTiles(sources, kernels, Set{UInt}(map(kernel_identity, kernels)), UInt[], kernels, Dict{UInt, SharedCall}())
    kernels_now!(shared)
    return shared
end

source_worlds(sources) = UInt[fused_world(f) for (_, made) in sources for (_, _, f) in made]

# Make the kernels of `shared` again if a function of theirs was defined again since
# they were made, and give the definitions that they have.
function kernels_now!(shared::SharedTiles)
    return @lock TILE_KERNELS_LOCK begin
        worlds = source_worlds(shared.sources)
        if worlds != shared.worlds
            made = Pair{TileKernel, KernelSource}[]
            for (_, sources) in shared.sources, source in sources
                kernel = fused_kernel(source...)
                # One that is no tile kernel any more is not on the design.
                kernel === nothing || push!(made, kernel => source)
            end
            unique!(kernel_identity ∘ first, made)
            shared.kernels = map(first, made)
            shared.ids = Set{UInt}(map(kernel_identity, shared.kernels))
            shared.design, shared.stages = shared_kernels(made)
            shared.worlds = worlds
        end
        worlds
    end
end

# The tile kernels of the shared design of the scope, if it is one of tile
# kernels, with the functions that they apply as they are defined now.
function shared_tiles()
    design = SHARED[]
    design === nothing && return nothing
    shared = design.tiles::SharedTiles
    kernels_now!(shared)
    return shared
end

# Set while the stages of a dry run are made the kernels of a shared design,
# to the first of `OWN_TILE_LIMITS` that their tiles are made for. Such
# kernels have tiles of a few columns (see `DRAFT_COLUMNS`), of which a launch
# of more columns has more: on a larger grid, or over bands of the weights as
# more tiles for each core.
const TILE_DRAFT = Base.ScopedValues.ScopedValue{Union{Nothing, Int}}(nothing)

# The columns of a tile of a kernel that a shared design is given for a stage
# of `N` columns, if a core has room for them.
const DRAFT_COLUMNS = Base.ScopedValues.ScopedValue(4)
draft_columns(N::Int) = min(DRAFT_COLUMNS[], prevpow(2, N))

# The most columns of a tile that the kernel of a stage of `N` columns is tried with.
most_columns(N::Int) = TILE_DRAFT[] === nothing ? NPUTile.dealt_columns(N) : draft_columns(N)

# The `tiles` of `kernel`, one made from a template: its constant.
kernel_tiles(kernel::TileKernel) = only(q for q in kernel.argtypes.parameters if q <: Constant).parameters[2]

# Whether a launch can have `kernels`: on the shared design of the scope if
# they are kernels of it, and else if the cores of a design of their own have
# room for them.
function launch_takes(kernels::TileKernel...)
    shared = shared_tiles()
    shared === nothing && return kernels_fit(kernels...)
    return all(kernel -> kernel_identity(kernel) in shared.ids, kernels)
end

# The outer values of the `npu.stage` `stage` of `ir`: its operands `a` and
# `b`, its destination, the arguments of its function in order, and in `more`
# the operands of the terms that are added to a product.
function stage_values(ir::RegionIR.IR, stage::RegionIR.Op)
    body = RegionIR.region(ir, stage, :body)
    outer = Dict{Any, Any}(zip(RegionIR.arguments(ir, body), RegionIR.operands(ir, stage)))
    ops = collect(RegionIR.ops(ir, body))
    producer, store = ops[1], ops[end - 1]
    arguments = sort!(
        [RegionIR.attributes(ir, op).index => outer[RegionIR.operand(ir, op, :x)] for op in ops if RegionIR.kind(ir, op) == k"npu.argument"]
    )
    a, b, more... = RegionIR.operands(ir, producer)
    return (;
        a = outer[a], b = outer[b], dest = outer[RegionIR.operand(ir, store, :dest)],
        arguments = Any[last(p) for p in arguments], more = Any[outer[v] for v in more],
    )
end

# Whether a template applies the function `f`: one of the elements, and of
# whole columns.
function template_applies(f::Epilogue)
    return all(op -> RegionIR.kind(f.ir, op) in (k"npu.map", k"npu.reduce_cols", k"npu.input", k"npu.narrow"), f.ops)
end
template_applies(::Nothing) = true

"""
    DenseForm

How a stage that is a product is a tile kernel: with tiles of `tm` rows and
`tn` columns, and with the `K` columns of the weights in parts of `Kp`,
`step` columns apart (see [`fused_columns_parts!`](@ref)). `kind` is what the
grid is:

- `:columns`: the grid is the tiles of columns ([`fused_columns!`](@ref),
  [`fused_columns_parts!`](@ref));
- `:bands`: the grid is the bands of `tm` rows of the weights, for each of
  which the four cores of a column of the array have a tile of columns each
  ([`fused_bands!`](@ref), [`fused_bands_parts!`](@ref));
- `:groups`: as `:bands` with several tiles of columns for each core and the
  weights in parts ([`fused_bands_groups!`](@ref)).

`hold` is the rows of `x` that a memory tile holds of the tiles of a row of
cores, a multiple of `Kp` that divides `K` (see [`nt.load`](@ref)), or 0. Only
`:groups` have it.
"""
struct DenseForm
    tm::Int
    tn::Int
    Kp::Int
    kind::Symbol
    step::Int
    hold::Int
end
DenseForm(tm::Int, tn::Int, Kp::Int, kind::Symbol = :columns, step::Int = Kp) = DenseForm(tm, tn, Kp, kind, step, 0)

# The parts that weights of `K` columns are loaded in as `form`.
dense_parts(form::DenseForm, K::Int) = form.Kp >= K ? 1 : cld(K - form.Kp, form.step) + 1

function dense_template(form::DenseForm, K::Int)
    form.kind === :groups && return fused_bands_groups!
    form.kind === :spread && return fused_spread_columns!
    form.kind === :bands && return dense_parts(form, K) == 1 ? fused_bands! : fused_bands_parts!
    return dense_parts(form, K) == 1 ? fused_columns! : fused_columns_parts!
end
dense_grid(form::DenseForm, M::Int, N::Int) = form.kind === :spread ? (CORE_ROWS, tile_columns()) : form.kind !== :columns ? (CORE_ROWS, cld(M, form.tm)) : (cld(N, form.tn),)

# The form that stages take instead of the one that is chosen for them: for
# measuring one against another.
const DENSE_FORM = Base.ScopedValues.ScopedValue{Union{Nothing, DenseForm}}(nothing)

# The most elements of a tile of weights: two of them are on a core's stream
# at a time.
const WEIGHT_TILE_ELEMENTS = 8256

# The columns of a part of weights of `K` columns in tiles of `tm` rows: all
# of them if a core holds such a tile, or the largest even divisor of `K` that it
# holds; `nothing` if that is less than a vector of columns. A column of a part of `x`
# has an even number of elements, which are whole 32-bit words.
function part_columns(tm::Int, K::Int)
    most = WEIGHT_TILE_ELEMENTS ÷ tm
    K <= most && return K
    Kp = maximum(d for d in 2:2:most if K % d == 0; init = 0)
    return Kp >= 16 ? Kp : nothing
end

"""
    dense_forms(M, K, N, f, limit, common = nothing; alone = true) -> Vector{DenseForm}

The forms the product of `M x K` and `K x N` with the function `f` can take as
a tile kernel, the one to prefer first: the first whose kernel compiles and
fits a core is taken (see [`fused_stages`](@ref)). A tile of `x` has at most
`limit` bytes. Tiles in groups of columns are only for a stage that is `alone`
in its launch: next to larger tiles of other stages each would be sent with
padding, of which a launch then has several times as many parts.

With `common`, a tuple `(Kp, tn, tm, low, bands)`, the forms are those whose
tiles of `x` are `Kp x tn` and whose tiles of weights are `tm x Kp`, or of
fewer columns for an `x` of fewer rows: the tiles of the stages of a launch
that all have such a form are as large as the objects of the streams of its
design, which a host sends without padding (see [`fused_launch`](@ref)). If
`bands`, they are only those over bands of the weights.
Weights of more columns are in parts that overlap where `Kp` does not divide
them. Weights of at most `low` rows are in tiles of `low` rows, which is what
a result of them of another element type may need to be as many bytes as the
other results. A function of columns of more rows keeps the height its
columns need.
"""
function dense_forms(M::Int, K::Int, N::Int, f, limit::Int, common = nothing; alone::Bool = true)
    override = DENSE_FORM[]
    override === nothing || return DenseForm[override]
    shared = shared_tiles()
    shared === nothing || return shared_forms(shared, M, K, N)
    draft = TILE_DRAFT[] !== nothing
    forms = DenseForm[]
    # A function of whole columns has them in one tile.
    heights = has_reductions(f) ? (cld(column_rows(f), 16) * 16,) : filter(tm -> tm == 16 || tm < M + 16, (64, 32, 16))
    if common !== nothing
        Kp, tn, tm, low, bands = common
        wanted = M <= low ? low : tm
        # A function of whole columns needs them in one tile.
        (has_reductions(f) && wanted < first(heights)) || (heights = (wanted,))
        step = K <= Kp ? K : part_step(K, Kp)
        (step !== nothing && iseven(min(K, Kp)) && min(K, Kp) * tn * sizeof(BFloat16) <= limit) || return forms
        # Over bands a core has the tiles of its columns, one or several: the
        # latter in whole parts of the weights.
        over = cld(N, CORE_ROWS) == tn ? :bands : (N > CORE_ROWS * tn && min(K, Kp) * tn <= GROUP_COLUMN_ELEMENTS) ? :groups : nothing
        spread = !draft && has_reductions(f) && M <= tm && cld(N, tn) >= CORE_ROWS * tile_columns()
        kinds = spread ? (:columns, :spread) : (draft || has_reductions(f) || over === nothing) ? (:columns,) : (:columns, over)
        for kind in kinds, tm in heights
            bands && kind === :columns && continue
            tm * min(K, Kp) <= WEIGHT_TILE_ELEMENTS && push!(forms, DenseForm(tm, tn, min(K, Kp), kind, step))
        end
        return sort!(forms; by = form -> dense_time(form, M, K, N), alg = MergeSort)
    end
    # Weights of a number of columns that has no such divisor for a height
    # are padded in tiles of that height.
    padded(tm) = (WEIGHT_TILE_ELEMENTS ÷ tm) ÷ 16 * 16
    parts = Tuple{Int, Int}[(tm, something(part_columns(tm, K), padded(tm))) for tm in heights]
    for (tm, Kp) in parts
        # A grid point is a tile of columns: as many columns as leave one for
        # each core, and fewer where a core has no room for them.
        # In a draft tiles of more than a band of rows, whose parts of the weights
        # are of fewer columns, have more columns, so that their tiles of `x` are
        # as large as those of a band: smaller ones are sent with filler.
        tn = draft ? min(DRAFT_COLUMNS[] * cld(tm, BAND_ROWS), prevpow(2, N)) : most_columns(N)
        # Columns of `x` of an even number of elements, as those of parts have to be.
        iseven(Kp) || continue
        while tn >= 1
            Kp * tn * sizeof(BFloat16) <= limit && push!(forms, DenseForm(tm, tn, Kp))
            tn ÷= 2
        end
    end
    has_reductions(f) || append!(forms, band_forms(M, K, N, limit), alone ? group_forms(M, K, N, limit) : DenseForm[])
    # The one that is done first, and of those the first listed.
    return sort!(forms; by = form -> dense_time(form, M, K, N), alg = MergeSort)
end

# The forms of the kernels of `shared` that the product of `M x K` and `K x N`
# can take, the one to prefer first. Tiles of operands of other types
# than `BFloat16` may have more columns than those.
function shared_forms(shared::SharedTiles, M::Int, K::Int, N::Int, TA = BFloat16, TB = BFloat16)
    forms = DenseForm[]
    decoded = !(TA === TB === BFloat16)
    for kernel in shared.kernels
        template = written_kernel(kernel.f)
        if template === fused_columns!
            tm, tn, Kp, Mp = kernel_tiles(kernel)
            ((Kp == K || (decoded && Kp > K)) && Mp in (0, cld(M, tm) * tm)) && push!(forms, DenseForm(tm, tn, Kp))
        elseif template === fused_bands!
            tm, tn, Kp, Mp = kernel_tiles(kernel)
            (Kp == K || (decoded && Kp > K)) && push!(forms, DenseForm(tm, tn, Kp, :bands))
        elseif template === fused_columns_parts!
            tm, tn, Kp, Mp, step = kernel_tiles(kernel)
            (Kp < K && ((K - Kp) % step == 0 || (decoded && step == Kp)) && Mp == cld(M, tm) * tm) && push!(forms, DenseForm(tm, tn, Kp, :columns, step))
        end
    end
    return sort!(unique!(forms); by = form -> dense_time(form, M, K, N, TA, TB), alg = MergeSort)
end

# The array that stores an operand of `dims` whose elements are `T`.
function operand_size(::Type{T}, dims::Dims{2}) where {T}
    is_grouped(T) || return dims
    rows, columns = stored_size(T, dims)
    return (rows ÷ BAND_ROWS * chunk_rows(T, BAND_ROWS), columns ÷ chunk_columns(T, BAND_ROWS))
end

# What an element of an operand of `T` is on a stream, as a share of a `BFloat16`.
operand_bytes(::Type{T}) where {T} =
    is_grouped(T) ? chunk_rows(T, BAND_ROWS) / (2 * BAND_ROWS * chunk_columns(T, BAND_ROWS)) : sizeof(T) / 2

"""
    typed_forms(TA, TB, M, K, N, f, limit, common = nothing; out = 4, beside = false) -> Vector{DenseForm}

The forms of [`dense_forms`](@ref) for weights of `TA` and an `x` of `TB` that
are not both `BFloat16`: in low precision, of which a tile is whole runs of
$UNIT_LANES codes, or whole chunks (see [`nt.QuantizedTileArray`](@ref)), or
`Int8`, of which a tile is whole blocks of 8x8. The parts of the weights do not
overlap. An element of the result takes `out` bytes.
"""
function typed_forms(::Type{TA}, ::Type{TB}, M::Int, K::Int, N::Int, f, limit::Int, common = nothing; out::Int = 4, beside::Bool = false) where {TA, TB}
    override = DENSE_FORM[]
    override === nothing || return DenseForm[override]
    forms = DenseForm[]
    # The last band of `x` starts anywhere in the columns of the weights, which
    # have to be stored without padding then.
    ends = is_grouped(TB) && end_aligned(TB, K)
    (ends && is_grouped(TA) && last(stored_size(TA, (M, K))) != K) && return forms
    shared = shared_tiles()
    shared === nothing || return shared_forms(shared, M, K, N, TA, TB)
    draft = TILE_DRAFT[] !== nothing
    # The most elements of a tile of `x` and of one of the sums over bands.
    most_x, most_sums = TB === Int8 ? (8 * BAND_COLUMN_ELEMENTS, 8 * BAND_COLUMN_ELEMENTS) :
        (max(BAND_COLUMN_ELEMENTS, BAND_ROWS * column_unit(TB)), 4 * BAND_COLUMN_ELEMENTS)
    function add!(tm, tn, Kp, kind)
        whole_groups(kind, tn, Kp, TB) || return nothing
        whole_runs(TB, Kp * tn) && Kp * tn * sizeof(TB === Int8 ? Int8 : BFloat16) <= limit && push!(forms, DenseForm(tm, tn, Kp, kind))
        return nothing
    end
    if common !== nothing
        # The tiles of the stages of a launch are the objects of its streams.
        Kp, tn, tm, low, bands = common
        heights = typed_heights(TA, M, f)
        wanted = is_grouped(TA) || has_reductions(f) ? first(heights) : M <= low ? low : tm
        unit = max(parts_unit(TA, TB), 16)
        whole = min(cld(K, unit) * unit, Kp)
        (wanted <= tm && wanted % (is_decoded(TA) ? UNIT_LANES : 16) == 0 && Kp % parts_unit(TA, TB) == 0 && tn % column_unit(TB) == 0) || return forms
        (is_grouped(TB) && !(whole in typed_parts(TA, TB, K, wanted))) && return forms
        bands || add!(wanted, tn, whole, :columns)
        # Over bands, any number of parts of `Int8` end with the weights (see `parts_edge`).
        most = TB === Int8 ? most_x : is_decoded(TA) && whole < K ? LOADS_OF_GROUP * GROUP_COLUMN_ELEMENTS : GROUP_COLUMN_ELEMENTS
        if (TA === TB === Int8 || !is_grouped(TB)) && !has_reductions(f) && !draft && whole * tn <= most && wanted * tn <= most_sums
            step = TB === Int8 && whole < K ? block_step(K, whole) : whole
            step < whole ? push!(forms, DenseForm(wanted, tn, whole, :groups, step)) : add!(wanted, tn, whole, whole >= K ? :bands : :groups)
        end
        if !is_grouped(TB) && has_reductions(f) && !draft && M <= wanted && cld(N, tn) >= CORE_ROWS * tile_columns()
            add!(wanted, tn, whole, :spread)
        end
        return sort!(forms; by = form -> dense_time(form, M, K, N, TA, TB; out, sums = f === nothing), alg = MergeSort)
    end
    for tm in typed_heights(TA, M, f)
        parts = typed_parts(TA, TB, K, tm)
        # Of forms that take as long, the one with the fewest parts.
        for Kp in reverse(parts)
            widths = typed_widths(TB, N)
            Kp == maximum(parts) && foreach(tn -> add!(tm, tn, Kp, :columns), widths)
            (has_reductions(f) || draft) && continue
            quarter = cld(cld(N, CORE_ROWS), column_unit(TB)) * column_unit(TB)
            # Weights in low precision are decoded for every group: wide ones, whose
            # columns of `x` are several tiles (see `loaded_columns`), are fewer.
            several = is_decoded(TA) && !is_grouped(TB) && TB !== Int8
            for width in unique!([quarter; TB === Int8 || several ? [64, 32] : Int[]; several ? [16, group_width(N)] : Int[]; widths])
                most = several && iseven(width) && Kp < K && N > CORE_ROWS * width ? LOADS_OF_GROUP * GROUP_COLUMN_ELEMENTS : most_x
                (Kp * width <= most && tm * width <= most_sums) || continue
                add!(tm, width, Kp, Kp >= K ? :bands : :groups)
            end
        end
    end
    seconds(form) = dense_time(form, M, K, N, TA, TB; out, sums = f === nothing, beside)
    # Ordered as if every launch sent its weights.
    sending(f) = Base.ScopedValues.with(f, KEEP_SHARED => false)
    sending(() -> sort!(forms; by = seconds, alg = MergeSort))
    (isempty(forms) || !(TA === TB === Int8)) && return forms
    # A form with a memory tile that holds tiles of `x` goes right before the one
    # without: the estimate says what that saves, not how forms with other tiles
    # compare that send in as many runs of bytes.
    sent = sending(() -> DenseForm[choice for form in forms for choice in (held_forms(form, seconds, K, out)..., form)])
    # The forms whose memory tiles keep the weights, held tiles of `x` or not, come first
    # where the best of them pays.
    kept = filter!(
        form -> int8_kept(form, M, K, N, alone_over_rows(form, M, N), out, beside),
        DenseForm[choice for form in forms for choice in (held_choices(form, KEPT_HELD_ROWS, K, out)..., form)],
    )
    isempty(kept) && return sent
    sort!(kept; by = seconds, alg = MergeSort)
    # Where the form that comes first if every launch sends its weights is one of them, keeping
    # them is a gain on that. Else the best of each are compared by the same estimate.
    best = first(sent)
    over_rows_time(form, keeps) = groups_time(form, M, K, N, out; kept = keeps, beside)
    pays = best in kept || !alone_over_rows(best, M, N) || best.kind !== :groups ||
        over_rows_time(first(kept), true) * (1 + HOLD_GAIN) < over_rows_time(best, false)
    return pays ? DenseForm[kept; filter(!in(kept), sent)] : sent
end

# `form` with a memory tile that holds tiles of an `x` of `K` rows, for each number
# of `HELD_ROWS` that is whole tiles, divides `K`, leaves the memory tile room for
# results of `out` bytes an element and pays by the estimate `seconds`, in the
# order of those.
held_forms(form::DenseForm, seconds, K::Int, out::Int) =
    filter(choice -> seconds(choice) * (1 + HOLD_GAIN) < seconds(form), held_choices(form, HELD_ROWS, K, out))
function held_choices(form::DenseForm, rows, K::Int, out::Int)
    (form.kind === :groups && form.step == form.Kp) || return DenseForm[]
    return DenseForm[
        DenseForm(form.tm, form.tn, form.Kp, form.kind, form.step, hold) for hold in rows
            if hold > form.Kp && hold % form.Kp == 0 && K % hold == 0 &&
            memory_tile_bytes(hold * form.tn, form.tm * form.Kp, form.tm * form.tn * out) <= MEMORY_TILE_BYTES
    ]
end

# The bytes that the memory tile of a column has to keep weights for a product of `Int8` as `form`
# with results of `out` bytes an element, and whether it does in the design over rows of the product
# alone (see `launch_kept`).
int8_kept_bytes(form::DenseForm, out::Int) = kept_bytes(max(form.hold, form.Kp) * form.tn, form.tm * form.Kp, form.tm * form.tn * out)
function int8_kept(form::DenseForm, M::Int, K::Int, N::Int, over::Bool, out::Int, beside::Bool = false)
    (over && form.kind === :groups && KEEP_SHARED[] !== false && shared_tiles() === nothing) || return false
    kept_walks(8 * form.Kp) || return false
    # With columns of the array that have no band, the others wait for those.
    cld(M, form.tm) >= tile_columns() || return false
    groups, band, room = cld(cld(N, CORE_ROWS), form.tn), form.tm * dense_parts(form, K) * form.Kp, int8_kept_bytes(form, out)
    (band <= room && kept_pieces(groups) <= KEPT_PIECES) || return false
    bands = cld(M, form.tm)
    descriptors_fit(int8_kept_descriptors(form, M, K, N, room, beside)) || return false
    waited = (2 * band > room ? bands * band / KEPT_BAND_RATE : 0.0) + (beside ? cld(bands, tile_columns()) * KEPT_BESIDE_TIME : 0.0)
    return (groups - 1) * bands * K * cld(form.tm, KEPT_RUN_BYTES) * KEPT_RUN_TIME > KEPT_TIME + waited
end

# The descriptors that the memory tile's tasks take in a launch of such a product (see
# `kept_descriptors_used`), whose weights have `room` bytes in it.
function int8_kept_descriptors(form::DenseForm, M::Int, K::Int, N::Int, room::Int, beside::Bool)
    tile = Tile{Int8, Tuple{form.tm * form.Kp}}
    strips = x -> PermutedDimsArray(reshape(x, 8, form.tm ÷ 8, form.Kp), (1, 3, 2))
    link = Link([ObjectFifo{tile}("in")], [ObjectFifo{Tile{Int8, Tuple{form.tm, form.Kp}}}("out"; to_stream = strips)], Int[], Int[], nothing, room)
    piece = (form.tm * form.Kp, 1)
    round = [fill(piece, beside); (form.tm * dense_parts(form, K) * form.Kp, cld(cld(N, CORE_ROWS), form.tn))]
    return kept_descriptors_used(link, [piece; repeat(round, cld(cld(M, form.tm), tile_columns()))])
end

# The columns that a tile of an `x` of `TB` has a multiple of, whether one of
# `n` elements is whole runs of codes, and the numbers of columns to try for a
# stage of `N`.
column_unit(::Type{TB}) where {TB} = is_grouped(TB) ? chunk_columns(TB, BAND_ROWS) : TB === Int8 ? 8 : 1
whole_runs(::Type{TB}, n::Int) where {TB} = is_grouped(TB) || !is_decoded(TB) || n % UNIT_LANES == 0
typed_widths(::Type{TB}, N::Int) where {TB} =
    unique!([cld(tn, column_unit(TB)) * column_unit(TB) for tn in (most_columns(N) .>> (0:6)) if tn >= 1])

# The rows that a tile of weights of `TA` can have, of which there are `M`: see
# `dense_forms`. Those of `Int8` can have 128: the taller they are, the fewer
# times a column is sent `x`, and the longer the runs of bytes that it reads
# the weights and writes the result in.
function typed_heights(::Type{TA}, M::Int, f) where {TA}
    is_grouped(TA) && return (BAND_ROWS,)
    lanes = is_decoded(TA) ? UNIT_LANES : 16
    has_reductions(f) && return (cld(column_rows(f), lanes) * lanes,)
    return filter(tm -> tm == lanes || tm < M + 16, TA === Int8 ? (128, 64, 32, 16) : lanes == 16 ? (64, 32, 16) : (64, 32))
end

# The columns that a part of weights of `TA` has a multiple of, for an `x` of `TB`.
parts_unit(::Type{TA}, ::Type{TB}) where {TA, TB} =
    lcm(is_grouped(TA) ? chunk_columns(TA, BAND_ROWS) : 1, is_grouped(TB) ? BAND_ROWS : TB === Int8 ? 8 : sizeof(TB) == 1 ? 4 : 2)

# The columns that the parts of weights of `TA` of `K` columns can have in tiles
# of `tm` rows, for an `x` of `TB`: divisors of `K`, or else padded ones, which
# are all the columns if a core holds them, and else as many as it does. A tile
# of an `x` in chunks of several columns has the rows of a band, and so has one
# whose last band is its last rows.
function typed_parts(::Type{TA}, ::Type{TB}, K::Int, tm::Int) where {TA, TB}
    is_grouped(TB) && (end_aligned(TB, K) || chunk_columns(TB, BAND_ROWS) > 1) && return [BAND_ROWS]
    inner = parts_unit(TA, TB)
    most = WEIGHT_TILE_ELEMENTS ÷ tm ÷ inner * inner
    parts = [d for d in inner:inner:min(most, K) if K % d == 0 && (d >= 16 || d == K)]
    isempty(parts) || return parts
    whole = cld(K, max(inner, 16)) * max(inner, 16)
    return [whole <= most ? whole : max(most ÷ 16 * 16, inner)]
end

# The types that a template has its operand of `T` and size `dims` as, and the
# roles of what the launch gives it for that: the array `role`, and with chunks
# its size in values (see `RebuiltArguments`).
function operand_argument(::Type{T}, dims::Dims{2}, role; turned::Bool = false) where {T}
    turned && return nt.TransposedArray{TileArray{T, 2}}, Any[role]
    is_grouped(T) || return TileArray{T, 2}, Any[role]
    return QuantizedTileArray{T, band_chunk(T), quantized_state(T, dims), 2}, Any[role, map(RegionIR.Literal, dims)...]
end

# The call of `template` with arguments of `types`, as its function and the
# types of the arguments of that: see `flat_arguments`.
function flat_template(template, types::Vector{Any})
    any(T -> T <: Union{QuantizedTileArray, nt.TransposedArray}, types) || return template, Tuple{types...}
    leaves = Any[]
    for T in types
        T <: QuantizedTileArray ? append!(leaves, Any[fieldtype(T, :codes), fill(Int, ndims(T))...]) :
            push!(leaves, T <: nt.TransposedArray ? fieldtype(T, :parent) : T)
    end
    return RebuiltArguments{typeof(template), Tuple{types...}}(template), Tuple{leaves...}
end

# How far apart the parts of `Kp` columns of weights of `K > Kp` columns are
# that end with the weights: the most columns, an even number of them, that
# is at least half of `Kp`; `nothing` if there is no such number.
function part_step(K::Int, Kp::Int)
    steps = [s for s in (Kp ÷ 2):Kp if iseven(s) && (K - Kp) % s == 0]
    return isempty(steps) ? nothing : maximum(steps)
end

# `part_step` for `Int8`, whose tiles are blocks of 8 rows: `Kp` where the parts
# are evenly apart with none, or cannot be.
function block_step(K::Int, Kp::Int)
    K % Kp == 0 && return Kp
    steps = [s for s in (cld(Kp, 16) * 8):8:Kp if (K - Kp) % s == 0]
    return isempty(steps) ? Kp : maximum(steps)
end

# The most elements of a tile of `x` of a kernel over bands of the weights:
# with larger ones a launch was measured to take longer.
const BAND_COLUMN_ELEMENTS = 1024

# The columns of a part of weights that a tile over bands has at least where they
# divide the weights, with as many elements of `x` as a tile of a group: narrower parts
# take a core longer (see `dense_time`). 1000x1024 by 1024x100 takes 192 us in parts
# of 64 columns on NPU2 (Strix) and 212 in parts of 32.
const LEAST_BAND_PART = 64

# The forms of `dense_forms` that are over bands of the weights: each core of
# a column has a quarter of the columns, and `x` is in the largest parts that
# divide it of which a tile is small enough.
function band_forms(M::Int, K::Int, N::Int, limit::Int)
    forms = DenseForm[]
    draft = TILE_DRAFT[] !== nothing
    tn = draft ? min(draft_columns(N), cld(N, CORE_ROWS)) : cld(N, CORE_ROWS)
    most = min(BAND_COLUMN_ELEMENTS, limit ÷ sizeof(BFloat16)) ÷ tn
    for tm in filter(tm -> tm == 16 || tm < M + 16, (64, 32, 16))
        # The sums of a band are a tile of the core's.
        tm * tn <= 4 * BAND_COLUMN_ELEMENTS || continue
        wide = most < LEAST_BAND_PART && !draft && K % LEAST_BAND_PART == 0 && LEAST_BAND_PART * tn <= min(GROUP_COLUMN_ELEMENTS, limit ÷ sizeof(BFloat16))
        parts = [d for d in 16:2:min(wide ? LEAST_BAND_PART : most, WEIGHT_TILE_ELEMENTS ÷ tm, K) if K % d == 0]
        # A kernel of a shared design has a core load several tiles of `x`
        # for a band, which it has with weights that are not in parts.
        (isempty(parts) || (draft && maximum(parts) < K)) || push!(forms, DenseForm(tm, tn, maximum(parts), :bands))
    end
    return forms
end

# The most elements of a tile of `x` of a kernel over bands of the weights and
# groups of columns.
const GROUP_COLUMN_ELEMENTS = 2048

# The most tiles that a core loads the columns of `x` of a group in where it decodes
# weights (see `loaded_columns`), the most columns of a group, and what the columns
# of one are a multiple of.
const LOADS_OF_GROUP = 4
const WIDEST_GROUP = 64
const GROUP_UNIT = 8

# The columns of a group with which the cores of a column have `N` columns in the
# fewest groups, and no more columns than they need.
group_width(N::Int) = GROUP_UNIT * cld(N, CORE_ROWS * GROUP_UNIT * cld(N, CORE_ROWS * WIDEST_GROUP))

# The forms of `dense_forms` over bands of the weights whose cores have several
# tiles of columns each ([`fused_bands_groups!`](@ref)): for every width that
# divides the columns of a core, the largest parts of the weights of which a
# tile of `x` is small enough. With shorter parts a core waits for its streams.
function group_forms(M::Int, K::Int, N::Int, limit::Int)
    forms = DenseForm[]
    TILE_DRAFT[] === nothing || return forms
    for tm in filter(tm -> tm == 16 || tm < M + 16, (64, 32, 16)), tn in (32, 16, 8)
        (N % (CORE_ROWS * tn) == 0 && N > CORE_ROWS * tn) || continue
        most = min(min(GROUP_COLUMN_ELEMENTS, limit ÷ sizeof(BFloat16)) ÷ tn, WEIGHT_TILE_ELEMENTS ÷ tm, K)
        parts = [d for d in 16:2:most if K % d == 0]
        isempty(parts) || push!(forms, DenseForm(tm, tn, maximum(parts), :groups))
    end
    return forms
end

# What a stream moves in a second, in elements of `BFloat16`, what a core
# multiplies and adds in a second with `Int8`, and the seconds that a round takes to
# start: as launches of shared and spread stages were measured, whose streams
# carry small tiles.
const STREAM_RATE = 2.0e9
# The seconds that a shim tile takes for a run of rows of a part of `x` whose
# columns are at least so many bytes apart, a page of host memory: 4096x4096 by
# 4096x1024 over columns, with 524288 runs, took 88 ms on NPU2 (Strix).
const FAR_RUN_TIME = 1.7e-7
const FAR_COLUMN_BYTES = 4096
# What a stream moves of `x` in a second for a stage whose groups of columns are on
# all cores ([`fused_spread_columns!`](@ref)), as 7 products of 10 to 64 rows took on
# NPU2 (Strix) over rows, in parts of 64 and of 128 rows alike.
const SPREAD_RATE = 8.0e8
# As layers of 512x512 by 512x1024 were measured in tiles of 8 to 64 columns.
const DECODE_TIME = 4.9e-10
const CHUNK_DECODE_TIME = 9.2e-10
const INT8_RATE = 2.0e11
const ROUND_TIME = 2.5e-6

# For weights that a core multiplies as `BFloat16` (see `dense_time`), fitted to 266 forms
# of 36 products on NPU2 (Strix) in launches in a row. In this order: the bytes in a
# second of the weights of a column of the array, and of its `x`; the seconds for each
# run of bytes that `x` is read in where it is sent in parts; the bytes in a second that all
# columns move from and to host memory; the seconds that each round of each column takes to
# start; and the exponent of the norm that adds up what goes on at once. Of the forms
# measured, the one that comes first was on average 1.2% slower than the fastest, and at
# most 8% (200x784x16).
const DENSE_WEIGHT_RATE = 7.7e9
const DENSE_X_RATE = 1.14e10
const DENSE_RUN_TIME = 1.16e-8
const DENSE_HOST_RATE = 6.2e10
const DENSE_START_TIME = 1.2e-6
const DENSE_NORM = 12

# The cycles of a core in a second, and those that it takes for a product of tiles of
# `BFloat16` (see `product_time`): for each column of the weights with four sums under
# way, of 32 lanes and of 16, and with fewer sums; to load and store these sums, those of 64
# rows and more and those of fewer; and for each product of tiles besides.
const CORE_CLOCK = 1.81e9
const FOUR_SUMS_CYCLES = 4
const FOUR_SHORT_SUMS_CYCLES = 6
const FEW_SUMS_CYCLES = 3
const SUMS_CYCLES = 22
const SHORT_SUMS_CYCLES = 70
const PRODUCT_CYCLES = 800

# For `Int8` (see `int8_time`), as 131 forms of 44 products took on NPU2 (Strix)
# in launches in a row, with the host idle: the bytes a stream of a column of
# the array moves in a second of the weights, as many as it can carry, and of
# `x` in parts; the seconds for each run of bytes that a shim tile reads the
# weights in, a column of a tile of them; the seconds that the host takes for each
# part of a transfer of a column (a buffer descriptor), for each transfer of every
# column, and for a launch; those that a column takes longer for each band of the weights
# after the first; and those that a core takes for each product of tiles besides
# its sums, to load and store them, and for each byte of its factors and sums that
# it puts in blocks or back in columns.
const WEIGHT_BYTE_RATE = 7.2e9
const X_BYTE_RATE = 3.5e9
const INT8_RUN_TIME = 8.0e-9
const PART_TIME = 3.5e-7
const TRANSFER_TIME = 5.0e-7
const LAUNCH_TIME = 1.5e-5
const INT8_ROUND_TIME = 2.0e-6
const INT8_PRODUCT_TIME = 2.5e-7
const INT8_BLOCK_BYTE_TIME = 1.0e-10

# The bytes that all columns of the array together move from and to host memory
# in a second for a product of `Int8`: its weights and `x`, as often as they are
# sent, and its results. Each column could move more on its own. 1536x1024 by
# 1024x192 in tiles of 64 rows takes 105 us, as long without the multiplications,
# and 77 without the weights. With any rate from 36 to 49 GB in a second the
# estimate chooses the same forms for 66 sizes, and with more it misses those
# that send less in all.
const HOST_BYTE_RATE = 4.4e10

# The seconds that host memory takes for each run of bytes that `x` is read in
# besides its bytes, where a memory tile holds several tiles of it (see
# `DenseForm`): 1024x1024x1024 took 1.1 to 1.8 ns less for each run less on NPU2
# (Strix), with runs of 128 to 512 bytes in place of 64, and as much less where the
# cores multiplied nothing. The other rates here are those of runs of
# `HOST_RUN_BYTES` bytes and more.
const HOST_RUN_TIME = 1.5e-9
const HOST_RUN_BYTES = 64

# The rows of `x` that a memory tile holds at a time, those tried first where they
# divide it. Longer runs save ever less, and the header of a stage is one object of
# as many rows, which the cores wait for: 1024x1024x1024 took 187 us with 256
# rows on NPU2 (Strix), 179 with 512 and 182 with 1024, and 200 without. Where the
# memory tiles keep the weights too, `x` is most of what the host sends, and it took
# 173 us with 512 rows and 160 with 1024.
const HELD_ROWS = (512, 256)
const KEPT_HELD_ROWS = (1024, 512, 256)

# The bytes in a second of the header of a stage that is as large as what a memory
# tile holds, which the cores wait for. Of 17 products that were timed with 256 and 512
# rows on NPU2 (Strix), 16 were as fast or faster with 512, and the one with tiles
# of 128 columns 7% slower: at this rate the estimate has 512 for the former alone
# where it saves more than `HOLD_GAIN`.
const HEADER_BYTE_RATE = 1.44e10

# How much less a product has to take by the estimate for a memory tile to hold
# tiles of `x`: a design of its own is built for that, which takes most of a
# minute, and the one without it runs `x` of any number of rows.
const HOLD_GAIN = 0.02

# How many times as long the streams and the cores take for a round of a column
# that has more parts of transfers than a shim tile has buffer descriptors, as
# the streams then wait for the ones before. 512x512 by 512x4096 on 4 columns of
# the array, with 16 groups of columns, takes 1406 us on NPU2 (Strix), and 290
# for half the columns.
const STALL = 2.5

# For an array that the host copies to one of whole tiles before a launch, or
# from one after it (see `run_launch`), as products of `Int8` took on NPU2
# (Strix): the seconds of the copy besides its bytes, and the bytes it copies
# in a second.
const PAD_TIME = 2.0e-6
const PAD_BYTE_RATE = 4.0e10

# The rows of weights whose sums a core of `Int8` adds at once: 4 blocks of 8
# (see `mac_blocked!`). With fewer it waits for the sums in between.
const INT8_SUM_ROWS = 32

# For products of `Int8` over rows whose memory tiles keep the weights (see `launch_kept`) and
# those that they are compared with, fitted for `groups_time` to 531 times of 65 sizes on
# NPU2 (Strix). In this order: what a core adds in strips in a second, and the seconds
# besides for each product of tiles, for each of its sums, and for each result that is not a
# sum as it is; the bytes in a second from a memory tile to a core, and from and to host
# memory where the weights are kept and where they are sent for every group; the seconds for
# each run of rows of `x`, and for each column of a tile of the weights, in host memory; the seconds
# for a launch that keeps the weights and for one that doesn't, besides `LAUNCH_TIME`, and for
# each round after the first; how many tiles of results the last ones take to leave; and the
# exponent of the norm that adds up what goes on at once. Of the forms measured, the one that
# comes first was on average 1% slower than the fastest, and at most 11% (1024x1024x1024).
const GROUPS_CORE_RATE = 1.1e12
const GROUPS_PRODUCT_TIME = 2.3e-7
const GROUPS_SUM_TIME = 3.5e-11
const GROUPS_ROUNDING_TIME = 2.0e-10
const GROUPS_STREAM_RATE = 1.3e10
const KEPT_HOST_RATE = 8.0e10
const SENT_HOST_RATE = 9.5e10
const GROUPS_RUN_TIME = 1.1e-9
const GROUPS_COLUMN_TIME = 9.0e-10
const KEPT_LAUNCH_TIME = 3.0e-5
const SENT_LAUNCH_TIME = 5.3e-6
const GROUPS_ROUND_TIME = 5.4e-6
const GROUPS_RESULT_TILES = 4.6
const GROUPS_NORM = 10

"""
    dense_time(form, M, K, N, TA, TB; rows, out, sums, strips, beside) -> Float64

An estimate of the seconds that the cores take for the product of `M x K` and
`K x N` as `form`, for comparing forms: the longest of what a column of the
array is sent of the weights, of what it is sent of `x`, of what a core computes, and
of what all columns move from and to host memory, and what the host takes to start
the transfers of every round of every column. Over the tiles of columns
([`fused_columns!`](@ref)) a column is sent all weights in every round, and
over bands of the weights ([`fused_bands!`](@ref)) one band and all of `x`.
How fast a core multiplies depends on the tile (`product_time`). The weights
are of `TA` and `x` is of `TB`, which say what an element takes on a stream.
For `Int8` the estimate is [`int8_time`](@ref).
`rows` is whether the design is one over rows, by default as if the stage is the
only one of its design. Of the result, `out` is the bytes of an element and
`sums` whether it is the sums as they are, and `strips` is whether the streams
have tiles in strips where the form takes them so, which the estimate for `Int8`
counts.
"""
function dense_time(form::DenseForm, M::Int, K::Int, N::Int, TA = BFloat16, TB = BFloat16; rows::Bool = alone_over_rows(form, M, N), out::Int = 4, sums::Bool = true, strips::Bool = true, beside::Bool = false)
    shares = launch_shares(dense_grid(form, M, N))
    rounds = maximum(share -> share.rounds, shares)
    form.kind === :spread && return spread_time(form, M, K, N, TA, TB)
    bands = form.kind !== :columns
    elements = bands ? form.tm * K : M * K
    form.kind === :groups && (elements *= cld(N, CORE_ROWS * form.tn))
    # Over bands a core has all the tiles of columns that are its own, which
    # the cores of a row share (see `row_kernel`), in groups whole ones.
    columns = !bands ? form.tn : form.kind === :groups ? form.tn * cld(N, CORE_ROWS * form.tn) : cld(N, CORE_ROWS)
    TA === Int8 && return int8_time(form, M, K, N, length(shares), rounds, rows, out, strips && takes_strips(form, K, sums), beside)
    # Parts that overlap are sent whole.
    covered = form.step < form.Kp < K ? dense_parts(form, K) * form.Kp / K : 1.0
    weights = rounds * covered * elements * operand_bytes(TA) * sizeof(BFloat16)
    x = rounds * covered * x_streams(form, rows) * K * columns
    bytes = operand_bytes(TB) * sizeof(BFloat16)
    read = x * bytes / DENSE_X_RATE + (form.Kp < K ? x / form.Kp * DENSE_RUN_TIME : 0.0)
    # The runs of rows of `x` that a column reads, where they are far apart.
    far = bands && !rows && form.Kp < K && K * bytes >= FAR_COLUMN_BYTES
    far && (read = max(read, rounds * dense_parts(form, K) * N * FAR_RUN_TIME))
    # In a design over rows all columns have the `x` of the 4 rows.
    host = length(shares) * weights + (rows && bands ? CORE_ROWS : length(shares)) * x * bytes + M * N * out
    products = rounds * (bands ? form.tm : M) * K * columns
    computed = products / core_rate(form) + rounds * elements * decode_time(TA)
    times = (weights / covered / DENSE_WEIGHT_RATE, read, host / DENSE_HOST_RATE, computed)
    moved = maximum(times) * sum(t -> (t / maximum(times))^DENSE_NORM, times)^(1 / DENSE_NORM)
    # What parts that overlap have in common is sent while the core waits, whatever else takes long:
    # 9 parts of 128 columns, 82 apart, take 6 to 9 us more than 14 parts of 56 for 512x784x64.
    moved += weights * (1 - 1 / covered) / DENSE_WEIGHT_RATE
    # More transfers than a shim tile has buffer descriptors, as in `int8_time`.
    form.kind === :groups && !rows && cld(N, CORE_ROWS * form.tn) + 3 > WHOLE_STAGE_PARTS && (moved *= STALL)
    return moved + sum(share -> share.rounds, shares) * DENSE_START_TIME
end

# The seconds that a core takes for a product of tiles of `BFloat16` of `tm` rows, `K` columns
# of weights and `tn` columns of `x`: it has up to four sums of 32 lanes under way, of one
# to four columns, and of 16 lanes for rows that are not a multiple of 32 (see `mac_part!`).
function product_time(tm::Int, tn::Int, K::Int)
    lanes, cycles = tm % 32 == 0 ? (32, FOUR_SUMS_CYCLES) : (16, FOUR_SHORT_SUMS_CYCLES)
    ends = lanes == 32 && tm >= 64 ? SUMS_CYCLES : SHORT_SUMS_CYCLES
    fours, fewer = divrem(cld(tm, lanes) * tn, 4)
    return (fours * (cycles * K + ends) + (fewer > 0) * (FEW_SUMS_CYCLES * K + ends) + PRODUCT_CYCLES) / CORE_CLOCK
end

# What a core multiplies and adds in a second with the tiles of `form`. Of parts of the weights
# that overlap it multiplies the columns that they are apart.
function core_rate(form::DenseForm)
    columns = min(form.step, form.Kp)
    return form.tm * form.tn * columns / product_time(form.tm, form.tn, columns)
end

# The seconds that a core takes to decode an element of weights of type `T`: in
# chunks, whose elements share an exponent, or each on its own.
decode_time(::Type{T}) where {T} = !is_decoded(T) ? 0.0 : is_grouped(T) ? CHUNK_DECODE_TIME : DECODE_TIME

function spread_time(form::DenseForm, M::Int, K::Int, N::Int, TA, TB)
    groups = cld(N, CORE_ROWS * tile_columns() * form.tn)
    weights, x = groups * form.tm * K * operand_bytes(TA), K * cld(N, CORE_ROWS) * operand_bytes(TB)
    computed = groups * form.tm * K * form.tn
    return max(weights / STREAM_RATE, x / SPREAD_RATE, computed / core_rate(form) + groups * form.tm * K * decode_time(TA)) + ROUND_TIME
end

# The streams of a column that carry the columns of `x` of the cores of the
# column as `form`: those of its 4 cores, or in a design over `rows` the
# stream of a row, whose cores the 8 columns share (see `row_kernel`).
x_streams(form::DenseForm, rows::Bool) = form.kind !== :columns && rows ? 1 : CORE_ROWS

# Whether the design of a product as `form` alone is one over rows.
alone_over_rows(form::DenseForm, M::Int, N::Int) =
    form.kind !== :columns && TILE_ROWS[] && rows_pay((dense_grid(form, M, N),), (1,), 1)

# Whether a memory tile puts the operands of `Int8` of a product as `form` in
# strips (see `strip_uses`): not where the sums of several tiles of rows are
# parts of one tile, as in `fused_columns_parts!`, nor where a core stores the
# `sums` as they are in tiles that its DMA does not put back in columns.
takes_strips(form::DenseForm, K::Int, sums::Bool) = (form.kind !== :columns || dense_parts(form, K) == 1) &&
    (!sums || strips_walk((form.tm, form.tn), Int32, OUT_STREAM))

"""
    int8_time(form, M, K, N, cols, rounds, over, out, strips, beside) -> Float64

The estimate of [`dense_time`](@ref) for `Int8`, in `rounds` of each of `cols`
columns of the array and in a design `over` rows or not: the longest of what a
column is sent of the weights, of what it is sent of `x`, and of what a core
computes, and what the host takes for the transfers of a column. Of the latter,
a column has a transfer for each stream and, over the columns of the result
([`fused_columns_parts!`](@ref)), one for every 4 parts of the weights, the
parts that a tile of rows of weights that ends with them is one more of. Over
bands with groups of columns ([`fused_bands_groups!`](@ref)) a round has the
weights as one part that is sent for every group, and `x` as one for each.
Where a stage of few columns of the array has more groups than a shim tile has
buffer descriptors, a round waits for the one before it and takes `STALL`
times as long; a design over rows queues them (see [`rows_ahead!`](@ref)).
Every column of a tile of the weights takes
`INT8_RUN_TIME` besides its bytes, as it is a run of bytes of its own in host
memory, so of two forms that move as much the one of taller tiles is chosen.
Over bands every round after the first takes `INT8_ROUND_TIME`. All columns
together move the factors, as often as they are sent, and the results of `out`
bytes an element at `HOST_BYTE_RATE`, so of two forms the one that sends `x` in
fewer rounds may take less time although each column is sent more. A core takes
`INT8_PRODUCT_TIME` for every product of tiles, one for each part of the weights
and tile of rows or group of columns, and `INT8_BLOCK_BYTE_TIME` for each byte
of the factors and the sums of it where they are not in `strips` of 8 rows (see
`takes_strips`), and with
tiles of fewer than `INT8_SUM_ROWS` rows it adds as
many fewer in a second. Where the parts of the weights do not divide `K`, the last ends with
them (see `parts_edge`), so a column is sent and a core adds the rows of every
part. The host takes `PAD_TIME` and `PAD_BYTE_RATE` for each array that it
copies to one of whole tiles (see [`padded_bytes`](@ref)). Where a memory tile
of a design over rows holds several tiles of `x`, that is read and sent in
fewer runs of bytes, which take `HOST_RUN_TIME` and `INT8_RUN_TIME` each, and the
header of the stage is as large as what the memory tile holds. Where the memory tiles
keep the weights (see `int8_kept`) the time is [`groups_time`](@ref).
"""
function int8_time(form::DenseForm, M::Int, K::Int, N::Int, cols::Int, rounds::Int, over::Bool, out::Int, strips::Bool, beside::Bool)
    int8_kept(form, M, K, N, over, out, beside) && return groups_time(form, M, K, N, out; kept = true, beside)
    parts = dense_parts(form, K)
    groups = cld(cld(N, CORE_ROWS), form.tn)
    if form.kind === :columns
        weights, columns, rows = M * K, form.tn, M
        # Every part of every tile of rows, with one more for an edge.
        held = parts == 1 ? 1 : parts * (M % form.tm == 0 ? 1 : 2)
        descriptors = rounds * (held + 3)
        transfers = rounds * ((held <= 8 ? 1 : cld(held, 4)) + 2)
        products = rounds * parts * cld(M, form.tm)
        between, runs = 0.0, K * cld(M, form.tm)
        read = cols * M * K + K * N
    else
        runs = (form.kind === :groups ? groups : 1) * K
        weights = runs * form.tm
        columns, rows = groups * form.tn, form.tm
        # The weights are one part for all groups of a round.
        descriptors = form.kind === :groups ? 1 + rounds * (groups + 2) : 2 + 2 * groups
        transfers = 3
        products = rounds * parts * groups
        between = (rounds - 1) * INT8_ROUND_TIME
        # `x` is sent in every round, to the rows of the array or to each column.
        read = (form.kind === :groups ? groups : 1) * M * K + (over ? rounds : cld(M, form.tm)) * K * CORE_ROWS * columns
    end
    covered = (parts == 1 ? K : parts * form.Kp) / K
    # Whole columns of `x` are one run of bytes, which a stream moves at its rate.
    x_rate = parts == 1 ? WEIGHT_BYTE_RATE : X_BYTE_RATE
    # What a memory tile holds comes in runs of its rows.
    held = over ? form.hold : 0
    x_sent = held == 0 ? x_streams(form, over) * K * columns / x_rate : K * columns / WEIGHT_BYTE_RATE + K ÷ held * columns * INT8_RUN_TIME
    sent = rounds * covered * max(weights / WEIGHT_BYTE_RATE + runs * INT8_RUN_TIME, x_sent)
    slower = INT8_SUM_ROWS / min(form.tm, INT8_SUM_ROWS)
    computed = rounds * rows * columns * K * covered * slower
    blocked = strips ? 0 : form.tm * form.Kp + form.Kp * form.tn + sizeof(Int32) * form.tm * form.tn
    shared = (covered * read + out * M * N) / HOST_BYTE_RATE
    moved = max(sent, shared, computed / INT8_RATE + products * (INT8_PRODUCT_TIME + blocked * INT8_BLOCK_BYTE_TIME))
    # The groups of `x`, the weights, the result and the header of a column.
    form.kind === :groups && !over && groups + 3 > WHOLE_STAGE_PARTS && (moved *= STALL)
    # Parts that are not evenly apart are two transfers for every group.
    uneven = form.kind === :groups && over && K > form.Kp && (K - form.Kp) % form.step != 0
    uneven && 2 * groups + 2 > WHOLE_STAGE_PARTS && (moved *= STALL)
    padded = padded_bytes(form, M, K, N)
    copied = length(padded) * PAD_TIME + sum(padded; init = 0) / PAD_BYTE_RATE
    if held > 0
        # The runs that are saved, and the header of the stage, which is an object of a row.
        saved = rounds * CORE_ROWS * columns * max(K / max(form.Kp, HOST_RUN_BYTES) - K / held, 0)
        moved += held * form.tn / HEADER_BYTE_RATE - saved * HOST_RUN_TIME
    end
    return moved + descriptors * PART_TIME + cols * transfers * TRANSFER_TIME + between + LAUNCH_TIME + copied
end

"""
    groups_time(form, M, K, N, out; kept, beside = false) -> Float64

The estimate for a product of `Int8` over rows in groups of columns, with results of `out` bytes an
element, that compares forms whose memory tiles keep the weights (`kept`) with each other
and with one whose weights the host sends for every group: close to the longest of what a core is
sent of the weights and of `x`, of what all columns of the array together move, and of what a
core computes, all in the constants from `GROUPS_CORE_RATE` on. A band of the weights that needs more
than half of what the memory tile has for them arrives before any of it is sent, one with an array
besides (`beside`), as a bias, later, and the
last results are sent on once the memory tile has those of the four cores.
"""
function groups_time(form::DenseForm, M::Int, K::Int, N::Int, out::Int; kept::Bool, beside::Bool = false)
    shares = launch_shares(dense_grid(form, M, N))
    cols, rounds = length(shares), maximum(share -> share.rounds, shares)
    parts, groups = dense_parts(form, K), cld(cld(N, CORE_ROWS), form.tn)
    rows, columns = parts * form.Kp, groups * form.tn
    held = form.hold > 0 ? form.hold : form.Kp
    products, band, sent = rounds * groups * parts, form.tm * rows, kept ? 1 : groups
    weights = kept ? rounds * groups * band / GROUPS_STREAM_RATE : rounds * groups * (band / WEIGHT_BYTE_RATE + rows * INT8_RUN_TIME)
    x = rounds * columns * (rows / WEIGHT_BYTE_RATE + rows / held * INT8_RUN_TIME)
    moved = (sent * cols * rounds * band + rounds * CORE_ROWS * columns * rows + out * M * N) / (kept ? KEPT_HOST_RATE : SENT_HOST_RATE) +
        rounds * CORE_ROWS * columns * rows / held * GROUPS_RUN_TIME + sent * cols * rounds * rows * GROUPS_COLUMN_TIME
    computed = products * (form.tm * form.tn * form.Kp / GROUPS_CORE_RATE + GROUPS_PRODUCT_TIME + form.tm * form.tn * GROUPS_SUM_TIME) +
        (out < sizeof(Int32) ? rounds * groups * form.tm * form.tn * GROUPS_ROUNDING_TIME : 0.0)
    waited = kept ? (2 * band > int8_kept_bytes(form, out) ? rounds : 1) * cols * band / KEPT_BAND_RATE : 0.0
    waited += kept && beside ? rounds * KEPT_BESIDE_TIME : 0.0
    launched = (kept ? KEPT_LAUNCH_TIME : SENT_LAUNCH_TIME) + (rounds - 1) * GROUPS_ROUND_TIME
    padded = padded_bytes(form, M, K, N)
    longest = max(weights, x, moved, computed)
    return longest * sum(t -> (t / longest)^GROUPS_NORM, (weights, x, moved, computed))^(1 / GROUPS_NORM) + waited + held * form.tn / HEADER_BYTE_RATE +
        GROUPS_RESULT_TILES * out * form.tm * form.tn / WEIGHT_BYTE_RATE + LAUNCH_TIME + launched +
        length(padded) * PAD_TIME + sum(padded; init = 0) / PAD_BYTE_RATE
end

"""
    padded_bytes(form, M, K, N) -> Vector{Int}

The bytes of the arrays of whole tiles that the host copies the weights, `x`
and the sums of a product of `Int8` as `form` to or from, for a launch: the
weights and `x` where one part of the weights reaches past `K` (more parts end
with it, see `parts_edge`) or the last of more would start at other than a
whole 32-bit word, the weights and the sums where the tiles of rows reach past
`M` or overlap at other than a whole 32-bit word, and `x` and the sums where
those of columns of the cores of a column reach past their columns, or over
bands do not divide them. Dimensions of as many elements in tiles of as many
are padded together (see `last_origins`).
"""
function padded_bytes(form::DenseForm, M::Int, K::Int, N::Int)
    inner = K < form.Kp || (K - form.Kp) * sizeof(Int8) % sizeof(UInt32) != 0
    rows = M < form.tm || M * sizeof(Int8) % sizeof(UInt32) != 0
    own = cld(N, CORE_ROWS)
    columns = own < form.tn || (form.kind === :bands && own % form.tn != 0)
    # The tiles of rows overlap, as do those of the parts where there is more
    # than one, and of the columns unless whole groups are moved back.
    parts, moved = K > form.Kp, form.kind === :groups && N >= CORE_ROWS * form.tn
    for _ in 1:2
        alike = (parts && M == K && form.tm == form.Kp, !moved && M == N && form.tm == form.tn, parts && !moved && K == N && form.Kp == form.tn)
        rows, inner, columns = rows || (alike[1] && inner) || (alike[2] && columns), inner || (alike[1] && rows) || (alike[3] && columns),
            columns || (alike[2] && rows) || (alike[3] && inner)
    end
    Mp = rows ? cld(M, form.tm) * form.tm : M
    Kp = inner ? cld(K, form.Kp) * form.Kp : K
    Np = columns ? cld(own, form.tn) * form.tn * CORE_ROWS : N
    bytes = Int[]
    (inner || rows) && push!(bytes, Mp * Kp * sizeof(Int8))
    (inner || columns) && push!(bytes, Kp * Np * sizeof(Int8))
    (rows || columns) && push!(bytes, Mp * Np * sizeof(Int32))
    return bytes
end

# Whether the cores of one design have room for `kernels`: for their tiles,
# and for their code as far as a build has shown (see `code_overflows`).
function kernels_fit(kernels::TileKernel...)
    ids = Tuple(sort!(unique!(UInt[kernel.id for kernel in kernels])))
    return @lock TILE_KERNELS_LOCK get!(KERNELS_FIT, (ids, tile_columns())) do
        (code_overflows(kernels...) || collect(ids) in STACK_SHORTFALLS) && return false
        try
            planned_design(TileKernel[kernels...])
            true
        catch e
            e isa KernelError || rethrow()
            @debug "tile kernels that do not fit a core together" kernels = map(k -> k.f, kernels) exception = e
            false
        end
    end
end
const KERNELS_FIT = Dict{Any, Bool}()

# The design of `kernels` as the estimates of a launch read it, in any order of
# the kernels: a launch that is tried has it looked at several times.
function planned_design(kernels::Vector{TileKernel})
    ids = sort!(unique!(UInt[kernel.id for kernel in kernels]))
    return @lock TILE_KERNELS_LOCK get!(() -> kernels_design(unique(kernel_identity, kernels)), PLANNED_DESIGNS, (ids, over_rows(kernels), tile_columns()))
end
const PLANNED_DESIGNS = Dict{Tuple{Vector{UInt}, Bool, Int}, TileDesign}()

# The kernels, by `id`, whose code a build found to be too much for the program
# memory of a core together. That is known only once `aiecc` has linked the
# cores; the on-disk cache keeps it (see `compile`), so a later session finds
# it out without a build, at the same launch.
const PROGRAM_OVERFLOWS = Set{Vector{UInt}}()

# The kernels, by `id`, that a build found to need more stack than their
# tiles leave a core. With smaller tiles they may have it.
const STACK_SHORTFALLS = Set{Vector{UInt}}()

# Whether a build found the code of `kernels`, or of some of them, to be too
# much for a core.
function code_overflows(kernels::TileKernel...)
    ids = UInt[kernel.id for kernel in kernels]
    return @lock TILE_KERNELS_LOCK any(known -> issubset(known, ids), PROGRAM_OVERFLOWS)
end

# Whether elements of `T` are more bits than the cores compute with.
wide_result(@nospecialize(T)) = T isa DataType && isbitstype(T) && sizeof(T) > 4

# Where the reasons are collected for which tile kernels compute no stage or
# launch (see `@refused`), in a scope that asks for them (see `launch_refusal`).
const REFUSALS = Base.ScopedValues.ScopedValue{Union{Nothing, Vector{String}}}(nothing)

# `nothing`, for a stage or a launch that tile kernels do not compute, with the
# reason `why` noted where one asks for it. The search for the tiles of a launch
# meets many of these, so the text is only made then.
macro refused(why)
    return quote
        reasons = REFUSALS[]
        reasons === nothing || push!(reasons, $(esc(why)))
        nothing
    end
end

# What a core lacks to hold `kernels` in one design, as the design says it, or
# `nothing` if it has room for them.
function fit_problem(kernels::TileKernel...)
    try
        planned_design(TileKernel[kernels...])
        return nothing
    catch e
        e isa KernelError || rethrow()
        return e.msg
    end
end

# Of the texts of `fit_problem`, the one that needs the fewest bytes.
function least_problem(problems::Vector{String})
    needed(text) = something(tryparse(Int, something(match(r"needs (\d+) bytes", text), (; captures = ("",))).captures[1]), typemax(Int))
    return isempty(problems) ? nothing : argmin(needed, problems)
end

# Why tile kernels do not compute a product of `M` rows whose function is one
# of whole columns that take a pass of their own: a core holds whole columns
# of the result for the pass, in two objects of a stream and in a tile, next
# to what the kernel of the product needs. `problem` is what the design that
# came closest lacks.
function long_columns(M::Int, problem::Union{Nothing, String})
    return "its function is one of whole columns of $M rows, which a pass over the columns of the product computes, \
        and a core has no room for $(problem === nothing ? "the kernels of the product and of that pass" : "them: $(replace(problem, r"\. Use smaller tiles$" => ""))"). \
        Compute the product with `@fuse`, and the function of its columns on the host; \
        a product of fewer rows, and in some cases one of fewer terms, leaves room for the pass"
end

"""
    fused_stages(read, limit = typemax(Int), common = nothing; alone = true) -> Union{Nothing, Vector{FusedStage}}

The stage `read` (a [`StageRead`](@ref)) as calls of tile kernels, one after the other,
or `nothing` if there are no tile kernels for it. Most stages are one call; a
function of columns of more rows than a tile of the product holds is a second
one, over the columns of what the first stores (see
[`fused_column_pass!`](@ref)). The tiles that a core loads on its own stream
have at most `limit` bytes: the smaller they are, the more kernels a design
has room for (see [`fused_launch`](@ref)). `common` and `alone` are those of
[`dense_forms`](@ref).
"""
function fused_stages(read::StageRead, limit::Int = typemax(Int), common = nothing; alone::Bool = true)
    info = read.info
    wide_result(info.out) && error(
        "IRON: a stage stores elements of `$(latest_string(info.out))`, and the cores compute with at most 32 bits. \
        A number written as `0.1` is a `Float64` and makes the result one: write `0.1f0`, or convert in \
        the expression, as in `Float32.(...)`"
    )
    info.producer === :conv && return fused_convolution(info, limit)
    info.producer === :matmul || return @refused "it is no matrix product and no convolution"
    TA, TB = info.operands
    types = read.types
    all(v -> v <: Arr{<:Any, 2}, (types.a, types.b, types.dest)) ||
        return @refused "the factors and the result of a product are matrices, and here one is a vector"
    A = TA === Int8 ? Int32 : BFloat16
    numbers = TA === Int8 ? Int32 : Union{BFloat16, Float32}
    all(v -> v <: Union{Arr{A, 1}, Arr{A, 2}, numbers}, types.arguments) || return @refused(
        "its function takes $(join(("`$(latest_string(v <: Arr ? Array{array_eltype(v), v.parameters[2]} : v))`" for v in types.arguments if !(v <: Union{Arr{A, 1}, Arr{A, 2}, numbers})), ", ")), \
        and next to a product of `$TA` the function takes vectors of `$A` along the rows and numbers of `$(TA === Int8 ? "Int32" : "BFloat16` or `Float32")`"
    )
    f = info.fused
    template_applies(f) || return @refused "its function does more than compute elements and reduce whole columns"
    if TILE_DRAFT[] !== nothing || shared_tiles() !== nothing
        shared = fused_shared(info, types, limit)
        shared === nothing || return shared
    end
    isempty(info.more) || return fused_sum(info, types, limit, common)
    M, K, N = info.size
    check_column_bytes(info.out, M, "rows")
    is_grouped(TA) || check_column_bytes(TA, M, "rows")
    is_grouped(TB) || check_column_bytes(TB, K, "columns of its first factor")
    passes = Any[nothing]
    apart = apart_pass(read)
    if column_rows(f) > (is_grouped(TA) ? BAND_ROWS : TALL_ROWS)
        # The columns are too long for a tile of the product: the cores that
        # compute it apply what the function does to single elements, and the
        # rest is a pass over the columns of that.
        info.out === Float32 || return @refused(
            "its function is one of whole columns of $(column_rows(f)) rows, more than a tile of the product holds \
            ($(is_grouped(TA) ? BAND_ROWS : TALL_ROWS)), and such a result is stored as `Float32`, not as `$(info.out)`: \
            store it into an array of `Float32`, and convert that in a stage of its own"
        )
        f, columns = try
            split_columns(f)
        catch e
            e isa ErrorException || rethrow()
            return @refused "its function of whole columns of $(column_rows(f)) rows is not one that a pass over the columns computes: $(e.msg)"
        end
        if apart
            # A launch of its own: the pass with the most columns in a tile that
            # still has a grid point for every core.
            passes = column_passes(columns, M, N, typemax(Int))
            isempty(passes) && return @refused longest_columns(columns, M)
            passes = Any[passes[something(findfirst(pass -> prod(pass.grid) >= CORE_ROWS * tile_columns(), passes), length(passes))]]
        else
            passes = common !== nothing && last(common) === true ? spread_passes(columns, M, N, limit) : column_passes(columns, M, N, limit)
            isempty(passes) && return @refused long_columns(M, pass_problem(columns, M))
        end
    end
    product = product_stage(info, types, f)
    K = product.size[2]
    forms = product_forms(product, limit, common; alone)
    choices = [(pass, form) for pass in passes for form in forms]
    # With a pass in the launch of the product, the two are taken together.
    first(passes) !== nothing && !apart && sort!(choices; by = choice -> padded_time(product, choice...), alg = MergeSort)
    spare = nothing
    # Where reasons are asked for: what the cores lack for a product with its pass.
    problems = String[]
    for (pass, form) in choices
        call = product_call(product, form)
        call === nothing && continue
        if pass !== nothing && !apart && !launch_takes(call.kernel, pass.kernel)
            (REFUSALS[] === nothing || shared_tiles() !== nothing) || push!(problems, something(fit_problem(call.kernel, pass.kernel), ""))
            continue
        end
        pass === nothing && return FusedStage[call]
        # The first whose rounds take no more transfers than the interface has
        # descriptors for, or else the first.
        both = FusedStage[call, pass]
        (apart || launch_transfers([both]).most <= SHIM_DESCRIPTORS) && return both
        spare === nothing && (spare = both)
    end
    spare === nothing && @refused(
        first(passes) === nothing ? "no kernel for the $M x $K x $N product of `$TA` and `$TB` compiles and fits a core" :
            long_columns(M, least_problem(filter!(!isempty, problems)))
    )
    return spare
end

"""
    ProductStage

What a stage of one product is to the choice of its kernel, read from the IR
once (see [`product_stage`](@ref)): the element types of the factors
(`operands`) and of the result (`out`), the `size` as `(M, K, N)` with the `K`
that is transferred, the function `f` of the kernel, whether the first factor
is stored `turned`, the types of the `arrays` and of the `arguments` of the
function as a kernel takes them, the `roles` of the arrays, the `sizes` of all
of them, and whether arrays of the function are `beside` the weights on their
stream. The forms that compute it ([`product_forms`](@ref)) and the call of a
kernel for one of them ([`product_call`](@ref)) need nothing else, so all the
forms of a stage can be compared by what they give.
"""
struct ProductStage
    operands::Tuple{Any, Any}
    out::Any
    size::NTuple{3, Int}
    f::Any
    turned::Bool
    arrays::Vector{Any}
    arguments::Vector{Any}
    roles::Vector{Any}
    sizes::Dict{Any, Dims}
    beside::Bool
end

"""
    product_stage(info, types, f) -> ProductStage

The stage of one product with the `info` and the `types` of a
[`StageRead`](@ref), for the function `f` that its kernel applies: `info.fused`,
or what that does to single elements where a pass over the columns does the
rest.
"""
function product_stage(info::StageInfo, types, f)
    TA, TB = info.operands
    M, K, N = info.size
    # An array is loaded in tiles, and a number is sent as a `Float32` (see `sent_number`).
    tile_type(v) = v <: Arr ? TileArray{array_eltype(v), v.parameters[2]} : Float32
    weights, weight_roles = operand_argument(TA, (M, K), :a; info.turned)
    columns, column_roles = operand_argument(TB, (K, N), :b)
    arrays = Any[tile_type(types.dest), weights, columns]
    arguments = Any[tile_type(v) for v in types.arguments]
    sizes = Dict{Any, Dims}(:dest => (M, N), :a => info.turned ? (K, M) : operand_size(TA, (M, K)), :b => operand_size(TB, (K, N)))
    for (q, v) in enumerate(types.arguments)
        v <: Arr && (sizes[q] = v <: Arr{<:Any, 1} ? (M,) : (M, 1))
    end
    # Arrays of a row or a number for every row are on the stream of the weights.
    beside = any(v -> v <: Arr, types.arguments)
    # A transfer of the host moves whole 32-bit words, columns of `x` of an even
    # number of elements: an odd number of them is padded.
    TA === TB === BFloat16 && (K += isodd(K))
    return ProductStage((TA, TB), info.out, (M, K, N), f, info.turned, arrays, arguments, Any[:dest, weight_roles..., column_roles...], sizes, beside)
end

"""
    product_forms(product, limit, common = nothing; alone = true) -> Vector

The forms of tile kernels for `product`, in the order in which they are tried
(see [`dense_forms`](@ref) and [`typed_forms`](@ref), whose arguments `limit`,
`common` and `alone` are).
"""
function product_forms(product::ProductStage, limit::Int, common = nothing; alone::Bool = true)
    (TA, TB), (M, K, N), f = product.operands, product.size, product.f
    forms = TA === TB === BFloat16 ? dense_forms(M, K, N, f, limit, common; alone) :
        typed_forms(TA, TB, M, K, N, f, limit, common; out = sizeof(product.out), product.beside)
    # The results of a shared design's kernels are whole objects of their
    # stream (see `out_object_bytes`): a tile of results of `Float32` has no
    # more bytes than one of the `BFloat16` results of the tallest bands, with
    # fewer rows or, of weights in groups of rows, fewer columns.
    if TILE_DRAFT[] !== nothing && sizeof(product.out) > sizeof(BFloat16) && !has_reductions(f)
        filter!(form -> form.tm * form.tn * sizeof(product.out) <= 64 * draft_columns(N) * sizeof(BFloat16), forms)
    end
    forced = findfirst(form -> !whole_groups(form, TB), forms)
    forced === nothing || throw(
        KernelError("the groups of `$(forms[forced])` have $(forms[forced].tn) columns, which are not whole tiles of the columns that a core loads at a time")
    )
    return forms
end

# The estimate that a `form` of `product` is ordered by where `pass` shares its
# launch. The product and the pass store tiles of `Float32` on one stream, in
# objects of the larger of the two: the smaller tiles are padded to it, which
# the stream moves like the tiles.
function padded_time(product::ProductStage, pass, form)
    (TA, TB), (M, K, N), f = product.operands, product.size, product.f
    stored = form.tm * form.tn * sizeof(Float32)
    passed = prod(only(q for q in pass.kernel.argtypes.parameters if q <: Constant).parameters[2]) * sizeof(Float32)
    object = max(stored, passed)
    padding = cld(M, form.tm) * cld(N, form.tn) * (object - stored) + prod(pass.grid) * (object - passed)
    if length(pass.grid) == 2
        # Over rows, the pass loads its columns on the stream of `x`.
        xs = form.Kp * loaded_columns(form.tn, form.Kp) * sizeof(BFloat16)
        padding += cld(M, form.tm) * dense_parts(form, K) * cld(N * form.Kp * sizeof(BFloat16), xs) * max(0, passed - xs)
    end
    return dense_time(form, M, K, N, TA, TB; out = sizeof(product.out), sums = f === nothing, product.beside) + padding / (STREAM_RATE * sizeof(BFloat16))
end

"""
    product_call(product, form) -> Union{Nothing, FusedStage}

The call of the tile kernel that computes `product` in the `form`, with its
estimates, or `nothing` where the form does not take the product, no kernel
compiles for it, or a core has no room for the kernel.
"""
function product_call(product::ProductStage, form)
    (TA, TB), (M, K, N), f = product.operands, product.size, product.f
    parts = dense_parts(form, K)
    # Parts of `Int8` that overlap have the same rows in common everywhere,
    # which the kernel takes from its tiles.
    TB === Int8 && form.step != form.Kp && (K - form.Kp) % form.step != 0 && return nothing
    # These templates multiply a part of such a tile, which is contiguous only as it is stored.
    product.turned && form.step != form.Kp && form.kind in (:columns, :bands) && return nothing
    # The numbers of the launch that the kernel takes: the parts of its
    # weights, or over bands the tiles of columns of a core, or both.
    groups = cld(N, CORE_ROWS * form.tn)
    counts = form.kind === :spread ? [parts, cld(N, CORE_ROWS * tile_columns() * form.tn)] : form.kind === :groups ? [parts, groups] : parts > 1 ? [parts] : form.kind !== :columns ? [groups] : Int[]
    # A kernel over bands is one for results of any number of rows, and
    # so is the one over tiles of columns of a function without arrays
    # (see `fused_columns!`): their `M` is 0.
    whole = form.kind === :columns && (parts > 1 || product.beside)
    Mp = whole ? cld(M, form.tm) * form.tm : form.kind in (:groups, :spread) && form.step != form.Kp ? form.step : 0
    steps = (parts > 1 && form.kind in (:columns, :bands)) ? (form.step,) : form.hold > 0 ? (form.hold,) : form.kind === :spread ? spread_tail() : ()
    tiles = typeof(Constant((form.tm, form.tn, form.Kp, Mp, steps...)))
    results = results_type(dense_template(form, K), TA, product.out, f)
    types = Any[product.arrays..., map(_ -> Int, counts)..., tiles, Type{results}, product.arguments...]
    kernel = fused_kernel(flat_template(dense_template(form, K), types)..., f)
    (kernel !== nothing && launch_takes(kernel)) || return nothing
    roles = Any[product.roles..., map(RegionIR.Literal, counts)...]
    seconds(strips) = map(rows -> dense_time(form, M, K, N, TA, TB; rows, out = sizeof(product.out), sums = f === nothing, strips, product.beside), (false, true))
    return FusedStage(
        kernel, dense_grid(form, M, N), append!(roles, eachindex(product.arguments)), product.sizes;
        seconds = seconds(true), apart = seconds(false),
    )
end

# Throws where the columns of a matrix of `n` rows of `T` are further apart
# than a transfer of the host steps from one to the next: a product with such a
# factor or result has too many `what`.
function check_column_bytes(::Type{T}, n::Int, what::String) where {T}
    most = 4 * SHIM_DMA.max_stride ÷ sizeof(T)
    n <= most || error("IRON: a product with a matrix of `$T` can have at most $most $what, got $n; multiply in several parts")
    return nothing
end

# The most tiles of columns that a core holds the sums of for a stage of a shared design.
const HELD_COLUMN_TILES = 8

# The parts of `K` columns of weights of `TA` in tiles of `Kp`, for an `x` of `TB`, or `nothing`
# if the parts have to be whole and are not.
shared_parts(::Type{TA}, ::Type{TB}, K::Int, Kp::Int) where {TA, TB} =
    K % Kp == 0 ? K ÷ Kp : TA === TB === BFloat16 ? nothing : cld(K, Kp)

# The stage `info` of a product or a sum of products, with the types `outer` of its
# arrays (see `StageRead`), as a call of [`fused_shared!`](@ref): the kernel of a shared
# design for it, or one that a shared design is to have. `nothing` where that template
# does not take it. The first of the tiles of `shared_forms` whose call passes is taken.
function fused_shared(info::StageInfo, outer, limit::Int)
    (has_reductions(info.fused) || info.turned) && return nothing
    # Bands of groups of rows are stored whole only if the rows are whole bands.
    (is_grouped(info.operands[1]) && info.size[1] % BAND_ROWS != 0) && return nothing
    shared = shared_stage(info, outer)
    for tiles in shared_forms(shared, limit)
        call = shared_call(shared, tiles)
        call === nothing || return FusedStage[call]
    end
    return nothing
end

# What the choice of a kernel of [`fused_shared!`](@ref) needs of the stage `info`
# with the types `outer`: the columns `Ks` of the weights of its terms, the types of the
# `operands` and of the `arguments` as the kernel takes them, the `roles` of what it
# takes, with `nothing` where a call puts a number (at 2, 3 and `counted`), and the
# `sizes` of its arrays.
function shared_stage(info::StageInfo, outer)
    M, K, N = info.size[1:3]
    TA, TB = info.operands
    plain = TA === TB === BFloat16
    # Columns of `x` of an odd number of elements are padded (see `fused_stages`).
    Ks = map(Kt -> plain ? Kt + isodd(Kt) : Kt, (K, info.terms...))
    operands, roles = Any[], Any[:dest, nothing, nothing]
    sizes = Dict{Any, Dims}(:dest => (M, N))
    counted = Int[]
    for (t, Kt) in enumerate((K, info.terms...))
        for (T, dims, role) in ((TA, (M, Kt), t == 1 ? :a : :more => 2 * t - 3), (TB, (Kt, N), t == 1 ? :b : :more => 2 * t - 2))
            sizes[role] = operand_size(T, dims)
            argument, given = operand_argument(T, dims, role)
            push!(operands, argument)
            append!(roles, given)
        end
        push!(operands, Int)
        push!(counted, length(push!(roles, nothing)))
    end
    tile_type(v) = v <: Arr ? TileArray{array_eltype(v), v.parameters[2]} : Float32
    for (q, v) in enumerate(outer.arguments)
        v <: Arr && (sizes[q] = v <: Arr{<:Any, 1} ? (M,) : (M, 1))
    end
    return (; info, Ks, operands, roles, sizes, counted, dest = tile_type(outer.dest), arguments = Any[tile_type(v) for v in outer.arguments])
end

# The tiles that a kernel of [`fused_shared!`](@ref) is tried with for the stage
# `shared` (see `shared_stage`), in the order they are tried: those of the kernels of
# the shared design of the scope, or else what a design is drafted with.
function shared_forms(shared, limit::Int)
    design = shared_tiles()
    design === nothing || return Any[kernel_tiles(kernel) for kernel in design.kernels if written_kernel(kernel.f) === fused_shared!]
    info = shared.info
    return draft_tiles(info.operands..., info.size[1], shared.Ks, info.size[3], info.fused, info.out, limit)
end

# The call of the kernel of [`fused_shared!`](@ref) with `tiles` for the stage `shared`
# (see `shared_stage`): `nothing` where these tiles do not take the stage, no kernel
# compiles, or the launch has no room for it.
function shared_call(shared, tiles)
    info = shared.info
    M, N = info.size[1], info.size[3]
    TA, TB = info.operands
    tm, tn, held, forms, _ = tiles
    length(forms) == length(shared.Ks) || return nothing
    parts = map((Kt, Kp) -> shared_parts(TA, TB, Kt, Kp), shared.Ks, forms)
    (any(isnothing, parts) || !(tm == 16 || tm < M + 16)) && return nothing
    types = Any[shared.dest, Int, Int, typeof(Constant(tiles)), Type{info.out}, shared.operands..., shared.arguments...]
    kernel = fused_kernel(flat_template(fused_shared!, types)..., info.fused)
    (kernel !== nothing && launch_takes(kernel)) || return nothing
    design = shared_tiles()
    stage = design === nothing ? nothing : design.stages[kernel_identity(kernel)]
    over_bands, wide = design === nothing ? (true, 1) :
        shared_place(tiles, M, sum(parts .* forms), N; bands_only = over_rows(design.design))
    placed = stage === nothing ? kernel : placed_kernel(stage.source, (over_bands, CORE_ROWS * wide))
    placed === nothing && return nothing
    rows, groups = cld(M, tm), cld(N, CORE_ROWS * tn * wide)
    roles, sizes = copy(shared.roles), copy(shared.sizes)
    roles[2:3] = Any[RegionIR.Literal(n) for n in (over_bands ? groups : rows, wide)]
    roles[shared.counted] = Any[RegionIR.Literal(n) for n in parts]
    append!(roles, function_roles!(sizes, stage, length(shared.arguments), M))
    return FusedStage(placed, (CORE_ROWS, over_bands ? rows : groups), roles, sizes)
end

# Where the tiles of `fused_shared!` are for `M` rows, `K` columns of weights in all terms and `N`
# columns, as its `(over_bands, wide)`: the place that takes the least time for the products and
# for what is sent to a column of the array, the weights of a band on one stream and `x` for each
# core on the other. A design over rows sends the cores of a row the same `x`, so that its
# stages are over bands only.
function shared_place((tm, tn, held, _, _), M::Int, K::Int, N::Int; bands_only::Bool)
    rows, cols = cld(M, tm), tile_columns()
    places = Tuple{Float64, Tuple{Bool, Int}}[]
    # The most tiles for a core first: of places that take as long, that is the fewest transfers.
    for wide in Iterators.reverse(filter(ispow2, 1:held))
        groups = cld(N, CORE_ROWS * tn * wide)
        # A core has several tiles only where that computes no more columns past the last one.
        wide == 1 || groups * wide == cld(N, CORE_ROWS * tn) || continue
        sent = max(tm, CORE_ROWS * tn * wide) / STREAM_RATE
        time = max(sent * K, product_time(tm, tn * wide, K)) + ROUND_TIME
        push!(places, (cld(rows, cols) * groups * time, (true, wide)))
        bands_only || push!(places, (rows * cld(groups, cols) * time, (false, wide)))
    end
    return last(argmin(first, places))
end

# The tiles of `fused_shared!` to try for a stage whose terms have `Ks` columns of weights:
# those that stages of most sizes have in common. Parts are whole tiles for 64 rows.
function draft_tiles(::Type{TA}, ::Type{TB}, M::Int, Ks::Tuple, N::Int, f, ::Type{O}, limit::Int) where {TA, TB, O}
    tried = Any[]
    plain = TA === TB === BFloat16
    unit = column_unit(TB)
    tn = cld(draft_columns(N), unit) * unit
    heights = plain ? filter(tm -> tm == 16 || tm < M + 16, (64, 32, 16)) : typed_heights(TA, M, f)
    held = clamp(limit ÷ 512, 1, HELD_COLUMN_TILES)
    for tm in heights
        # Results of `Float32` have no more bytes a tile than those of `BFloat16` (see `fused_stages`).
        wide = tm * tn * sizeof(O) > BAND_ROWS * tn * sizeof(BFloat16) && O === Float32
        columns = !wide ? tn : is_grouped(TA) ? max(tn ÷ 2, 1) : continue
        columns % unit == 0 || continue
        forms = map(Ks) do K
            most = min(WEIGHT_TILE_ELEMENTS ÷ BAND_ROWS, limit ÷ (sizeof(TB === Int8 ? Int8 : BFloat16) * columns))
            parts = plain ? [d for d in 2:2:min(most, K) if K % d == 0 && (d >= 16 || d == K)] :
                [d for d in typed_parts(TA, TB, K, tm) if d <= most && whole_runs(TB, d * columns)]
            isempty(parts) ? nothing : maximum(parts)
        end
        any(isnothing, forms) || push!(tried, (tm, columns, held, forms, (true, CORE_ROWS)))
    end
    return tried
end

# The columns of the parts of the weights of a sum whose terms have `Ks`
# columns of weights, all even, in tiles of `tm` rows, and how far apart the
# parts of each term are (see `part_step`); `nothing` if there are none. The
# parts are those of the widest term alone (see `part_columns`), or, where a
# narrower term has no step for these, of the most columns that a core holds
# for which every term has one: along 784 and 512, parts of 392 columns leave
# the second without one, and parts of 512 are two of the first.
function sum_parts(tm::Int, Ks)
    most = WEIGHT_TILE_ELEMENTS ÷ tm
    widest = part_columns(tm, maximum(Ks))
    for Kp in Iterators.flatten((widest === nothing ? () : (widest,), (most - isodd(most)):-2:16))
        steps = [Kt <= Kp ? Kt : part_step(Kt, Kp) for Kt in Ks]
        all(!isnothing, steps) && return Kp, steps
    end
    return nothing
end

# The stage `info` that is a sum of products, with the types `outer` of its
# arrays (see `StageRead`), as a call of [`fused_sum_columns!`](@ref): see
# `fused_stages`. The first of the tiles of `sum_forms` whose call passes is
# taken.
function fused_sum(info::StageInfo, outer, limit::Int, common)
    f = info.fused
    # Tiles in common with other stages, and a pass over long columns, are
    # those of single products.
    common === nothing || return @refused "a sum of products has no tiles in common with other stages"
    column_rows(f) <= TALL_ROWS || return @refused(
        "the function of a sum of products is one of whole columns of $(column_rows(f)) rows, and a tile holds at most $TALL_ROWS"
    )
    all(v -> v <: Arr{<:Any, 2}, outer.more) || return @refused "the factors of a sum of products are matrices, and here one is a vector"
    TA = first(info.operands)
    (is_grouped(TA) && column_rows(f) > BAND_ROWS) && return @refused(
        "the function of a sum of products of `$TA` is one of whole columns of $(column_rows(f)) rows, and a tile of those holds at most $BAND_ROWS"
    )
    summed = sum_stage(info, outer)
    for tiles in sum_forms(summed, limit)
        call = sum_call(summed, tiles)
        call === nothing || return FusedStage[call]
    end
    M, Ks = info.size[1], (info.size[2], info.terms...)
    return @refused "no kernel for the sum of $(length(Ks)) products of $M rows and $(join(Ks, ", ")) terms compiles and fits a core"
end

# What the choice of a kernel of [`fused_sum_columns!`](@ref) needs of the
# stage `info` with the types `outer`: the columns `Ks` of the weights of its
# terms, the types of the `operands` and of the `arguments` as the kernel takes
# them, the `roles` of what it takes, and the `sizes` of its arrays.
function sum_stage(info::StageInfo, outer)
    M, K, N = info.size[1:3]
    Ks = (K, info.terms...)
    TA, TB = info.operands
    tile_type(v) = v <: Arr ? TileArray{array_eltype(v), v.parameters[2]} : Float32
    operands, roles = Any[], Any[:dest]
    sizes = Dict{Any, Dims}(:dest => (M, N))
    for (t, Kt) in enumerate(Ks)
        for (T, dims, role) in ((TA, (M, Kt), t == 1 ? :a : :more => 2 * t - 3), (TB, (Kt, N), t == 1 ? :b : :more => 2 * t - 2))
            sizes[role] = operand_size(T, dims)
            argument, given = operand_argument(T, dims, role)
            push!(operands, argument)
            append!(roles, given)
        end
    end
    append!(roles, eachindex(outer.arguments))
    for (q, v) in enumerate(outer.arguments)
        v <: Arr && (sizes[q] = v <: Arr{<:Any, 1} ? (M,) : (M, 1))
    end
    return (; info, Ks, operands, roles, sizes, dest = tile_type(outer.dest), arguments = Any[tile_type(v) for v in outer.arguments])
end

# The tiles that a kernel of [`fused_sum_columns!`](@ref) is tried with for
# the stage `summed` (see `sum_stage`), `(tm, tn, forms)` each, in the order
# they are tried: those of the kernels of the shared design of the scope, or
# else what a core may hold. The tiles of weights of all terms have the rows
# that the function needs and the most columns that a core holds of the widest
# weights, or all their own if those are fewer.
function sum_forms(summed, limit::Int)
    info, Ks = summed.info, summed.Ks
    M, N = info.size[1], info.size[3]
    TA, TB = info.operands
    f = info.fused
    tried = Tuple{Int, Int, Any}[]
    shared = shared_tiles()
    if shared !== nothing
        for kernel in shared.kernels
            written_kernel(kernel.f) === fused_sum_columns! || continue
            tm, tn, Mp, forms = kernel_tiles(kernel)
            (Mp == cld(M, tm) * tm && length(forms) == length(Ks)) && push!(tried, (tm, tn, forms))
        end
        return tried
    end
    if TA === TB === BFloat16
        # Columns of `x` of an odd number of elements are padded (see `fused_stages`).
        wide = map(Kt -> Kt + isodd(Kt), Ks)
        heights = has_reductions(f) ? (cld(column_rows(f), 16) * 16,) : filter(tm -> tm == 16 || tm < M + 16, (64, 32, 16))
        for tm in heights
            found = sum_parts(tm, wide)
            found === nothing && continue
            Kp, steps = found
            forms = Tuple((min(Kt, Kp), step, Kt <= Kp ? 1 : (Kt - Kp) ÷ step + 1) for (Kt, step) in zip(wide, steps))
            tn = most_columns(N)
            while tn >= 1
                min(maximum(wide), Kp) * tn * sizeof(BFloat16) <= limit && push!(tried, (tm, tn, forms))
                tn ÷= 2
            end
        end
    else
        for tm in typed_heights(TA, M, f)
            forms = Tuple((Kp, Kp, cld(Kt, Kp)) for Kt in Ks for Kp in (maximum(typed_parts(TA, TB, Kt, tm)),))
            for tn in typed_widths(TB, N)
                all(form -> whole_runs(TB, form[1] * tn), forms) || continue
                maximum(first, forms) * tn * sizeof(BFloat16) <= limit && push!(tried, (tm, tn, forms))
            end
        end
    end
    return tried
end

# The call of the kernel of [`fused_sum_columns!`](@ref) with the tiles
# `(tm, tn, forms)` for the stage `summed` (see `sum_stage`): `nothing` where
# no kernel compiles or the launch has no room for it.
function sum_call(summed, (tm, tn, forms))
    info = summed.info
    M, N = info.size[1], info.size[3]
    tiles = typeof(Constant((tm, tn, cld(M, tm) * tm, forms)))
    types = Any[summed.dest, tiles, Type{info.out}, summed.operands..., summed.arguments...]
    kernel = fused_kernel(flat_template(fused_sum_columns!, types)..., info.fused)
    (kernel !== nothing && launch_takes(kernel)) || return nothing
    return FusedStage(kernel, (cld(N, tn),), copy(summed.roles), summed.sizes)
end

# The stage `info` that is a convolution as a call of a tile kernel: see
# `fused_stages`. The first of the numbers of `convolution_forms` whose call
# passes is taken.
function fused_convolution(info::StageInfo, limit::Int)
    for G in convolution_forms(info, limit)
        call = convolution_call(info, G)
        call === nothing || return FusedStage[call]
    end
    return @refused begin
        g = conv_geometry(conv_kernel(info, 1))
        "an image of $(join(info.size[1][1:3], " x ")) ($(g.input * sizeof(BFloat16)) bytes), its result \
        ($(g.output * sizeof(info.out)) bytes of `$(info.out)`) and the weights as a core reads them \
        ($(16 * weight_columns(conv_kernel(info, 1)) * sizeof(BFloat16)) bytes) do not fit the $CORE_MEMORY bytes \
        of a core, which holds two objects of the images and of the weights on their way in, one of the results \
        on its way out, and the tiles its kernel computes in"
    end
end

# The numbers of images that a core takes at a time for the convolution
# `info`, in the order they are tried, of those whose tiles have at most
# `limit` bytes. Of the numbers that compute as many images, whole tiles and
# four grid points, the most images a grid point that leave one for each core.
function convolution_forms(info::StageInfo, limit::Int)
    N = info.size[1][4]
    batch(G) = max(cld(N, G), 4) * G
    idle(G) = cld(N, G) < CORE_ROWS * tile_columns()
    return filter!(sort!(collect(CONV_IMAGES); by = G -> (batch(G), idle(G), -G))) do G
        g = conv_geometry(conv_kernel(info, G))
        max(G * g.input * sizeof(BFloat16), G * g.output * sizeof(info.out)) <= limit
    end
end

# The call of the kernel of the convolution `info` for `G` images at a time:
# `nothing` where no kernel compiles or the launch has no room for it.
function convolution_call(info::StageInfo, G::Int)
    N, C = info.size[1][4], info.size[2][4]
    packed = conv_kernel(info, G)
    g = conv_geometry(packed)
    argtypes = Tuple{TileArray{info.out, 4}, TileArray{BFloat16, 2}, TileArray{BFloat16, 4}, typeof(Constant(packed))}
    kernel = fused_kernel(fused_conv!, argtypes, info.fused)
    (kernel !== nothing && launch_takes(kernel)) || return nothing
    sizes = Dict{Any, Dims}(:dest => (g.PW, g.PH, C, N), :weights => (16, weight_columns(packed)), :a => info.size[1])
    return FusedStage(kernel, (cld(N, G),), Any[:dest, :weights, :a], sizes, packed)
end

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

# The calls of the kernels that compute the function `f` of the columns of a
# matrix of `M x N` of `Float32` in place, of ever fewer columns at a grid
# point: those with a core that holds such columns, in tiles of at most `limit`
# bytes.
function column_passes(f::Epilogue, M::Int, N::Int, limit::Int)
    Mp = cld(M, 16) * 16
    passes = Any[]
    # On a shared design the columns of a tile are those of a kernel of it.
    tn = shared_tiles() === nothing ? most_columns(N) : NPUTile.TILE_LANES
    while tn >= 1
        kernel = fused_kernel(fused_column_pass!, Tuple{TileArray{Float32, 2}, typeof(Constant((Mp, tn)))}, f)
        if Mp * tn * sizeof(Float32) <= limit && kernel !== nothing && launch_takes(kernel)
            push!(passes, FusedStage(kernel, (cld(N, tn),), Any[:dest], Dict{Any, Dims}(:dest => (M, N))))
        end
        tn ÷= 2
    end
    return passes
end

# Why tile kernels do not compute a product of `M` rows whose function `f` of
# whole columns takes a pass in a launch of its own: a core has no room for a
# column, of which it holds two on the stream it loads them from and one on
# that of the results. With the most rows that it has room for, where the
# kernel keeps no tile besides: its other bytes are then the same for any rows.
function longest_columns(f::Epilogue, M::Int)
    problem = pass_problem(f, M)
    sizes = problem === nothing ? nothing : match(r"needs (\d+) bytes of its (\d+): .* 0 for the tiles its kernels keep", problem)
    most = if sizes === nothing
        ""
    else
        needed, memory = parse.(Int, sizes.captures)
        column = cld(M, NPUTile.TILE_LANES) * NPUTile.TILE_LANES * sizeof(Float32)
        ", and a core has room for columns of at most $(fld(memory - (needed - 3 * column), 3 * NPUTile.TILE_LANES * sizeof(Float32)) * NPUTile.TILE_LANES) rows"
    end
    return "its function is one of whole columns of $M rows, which a pass over the columns of the product computes in a \
        launch of its own$most$(problem === nothing ? "" : ": $(replace(problem, r"\. Use smaller tiles$" => ""))"). \
        Compute the product with `@fuse`, and the function of its columns on the host"
end

# What a core lacks for the pass of `f` over single columns of `M` rows alone.
function pass_problem(f::Epilogue, M::Int)
    kernel = fused_kernel(fused_column_pass!, Tuple{TileArray{Float32, 2}, typeof(Constant((cld(M, 16) * 16, 1)))}, f)
    return kernel === nothing || shared_tiles() !== nothing ? nothing : fit_problem(kernel)
end

function spread_passes(f::Epilogue, M::Int, N::Int, limit::Int)
    Mp = cld(M, 16) * 16
    passes = Any[]
    for tn in (8, 4, 2, 1)
        Mp * tn * sizeof(Float32) <= limit || continue
        kernel = fused_kernel(fused_spread_pass!, Tuple{TileArray{Float32, 2}, Int, typeof(Constant((Mp, tn, spread_tail()...)))}, f)
        (kernel !== nothing && launch_takes(kernel)) || continue
        push!(passes, FusedStage(kernel, (CORE_ROWS, tile_columns()), Any[:dest, RegionIR.Literal(cld(N, CORE_ROWS * tile_columns() * tn))], Dict{Any, Dims}(:dest => (M, N))))
    end
    return passes
end

# The value of `values` (see `stage_values`) that has `role` in a stage.
role_value(values, role::Symbol) = getproperty(values, role)
role_value(values, role::Int) = values.arguments[role]
role_value(values, role::Pair{Symbol, Int}) = values.more[role.second]
role_value(values, role::RegionIR.Literal) = role
role_value(values, role::UnusedArgument) = RegionIR.Literal(role)

"""
    lower_stage!(ir, stage, calls) -> Vector{RegionIR.Op}

Replace the `npu.stage` `stage` of `ir` by the `nputile.stage`s that call the
kernels of `calls`, one after the other (see [`fused_stages`](@ref)), each
after the `npu.conv_weights` of what the host packs for it.
"""
function lower_stage!(ir::RegionIR.IR, stage::RegionIR.Op, calls::Vector{FusedStage})
    values = stage_values(ir, stage)
    stored = RegionIR.result(ir, stage)
    lowered = RegionIR.Op[]
    for call in calls
        if call.packed !== nothing
            # What the host packs before the launch is an array of its own.
            weights = RegionIR.value!(
                RegionIR.Builder(ir, RegionIR.before(stage)), k"npu.conv_weights", values.b, values.arguments...;
                type = Arr{BFloat16, 2}, attributes = (; kernel = call.packed, flipped = stage_info(ir, stage).size[3]),
            )
            values = merge(values, (; weights))
        end
        operands = Any[role_value(values, role) for role in call.roles]
        op = RegionIR.add!(
            RegionIR.Builder(ir, RegionIR.before(stage)), k"nputile.stage", operands..., map(RegionIR.Literal, call.grid)...;
            types = (RegionIR.type(ir, stored),),
            attributes = (;
                kernel = call.kernel.id, template = nothing, arguments = length(operands), axes = length(call.grid),
                stores = (findfirst(==(:dest), call.roles),),
            ),
        )
        push!(lowered, op)
        # The next call takes the destination as this one leaves it.
        values = merge(values, (; dest = RegionIR.result(ir, op)))
    end
    RegionIR.batch!(ir) do
        RegionIR.replace_uses!(ir, stored => values.dest)
        RegionIR.erase!(ir, stage)
    end
    return lowered
end

# The stages of `region` of `ir` that are calls of tile kernels, in order.
tile_stages(ir::RegionIR.IR, region::RegionIR.Region) =
    RegionIR.Op[op for op in RegionIR.ops(ir, region) if RegionIR.kind(ir, op) == k"nputile.stage"]

"""
    PackedWeights

The weights and the arguments of a convolution of a launch as the host packs
them before it runs (see [`pack_conv_weights!`](@ref)): for `kernel`, from the
array `w` of the launch and the `arguments`, arrays of the launch or, negated,
numbers of it.
"""
struct PackedWeights
    kernel::ConvKernel
    flipped::Bool
    w::Int
    arguments::Vector{Int}
end

"""
    TileRun

A launch of `@fuse` that tile kernels run: its `stages`, the numbers of the
launch that their `Float32` arguments are, stage by stage in order, and what
the host packs for it. The arrays of the stages are those of the launch, and
after them the arrays of what is `packed`, or has no use (see [`UnusedArgument`](@ref)).
"""
struct TileRun
    stages::Vector{TileStage}
    floats::Vector{Int}
    packed::Vector{Union{PackedWeights, UnusedArgument}}
    cols::Int                   # the columns of the array of its design
end

"""
    tile_run(stages, count, stand_ins, cols) -> TileRun

The calls of tile kernels of the `stages` of a launch as a [`TileRun`](@ref)
on a design on `cols` columns of the array. A stage is where its arrays and
numbers are among those of the launch (see `stage_places`) with its calls.
The launch has `count` arrays, and `stand_ins` are those of the function of
that name.
"""
function tile_run(stages, count::Int, stand_ins::Dict{UnusedArgument, Int}, cols::Int)
    run = TileRun(TileStage[], Int[], Union{PackedWeights, UnusedArgument}[], cols)
    function place(unused::UnusedArgument)
        haskey(stand_ins, unused) && return stand_ins[unused]
        at = findfirst(==(unused), run.packed)
        return count + something(at, length(at === nothing ? push!(run.packed, unused) : run.packed))
    end
    for (places, calls) in stages, call in calls
        integers, placed, floats = Int[], Int[], Int[]
        for role in call.roles
            if role isa RegionIR.Literal
                role.value isa Int && push!(integers, role.value)
                # A number that the function of the stage does not take is the one at 0.
                role.value isa Float32 && push!(floats, 0)
            elseif role isa UnusedArgument
                push!(placed, place(role))
            elseif role === :weights
                # What the host packs before the launch is an array of its own.
                push!(run.packed, PackedWeights(call.packed, places.flipped, places.b, places.arguments))
                push!(placed, count + length(run.packed))
            else
                q = role_place(places, role)::Int
                q > 0 ? push!(placed, q) : push!(floats, -q)
            end
        end
        push!(run.stages, TileStage(kernel_of(call.kernel.id), call.grid, integers, placed))
        append!(run.floats, floats)
    end
    return run
end

# Where what has `role` in a stage is among the arrays of its launch, or,
# negated, among its numbers (see `stage_places`).
role_place(places, role::Symbol) = getproperty(places, role)
role_place(places, role::Int) = places.arguments[role]
role_place(places, role::Pair{Symbol, Int}) = places.more[role.second]

# --- the launches of tile kernels --------------------------------------------------------------

# The most bytes of the tiles on a core's own stream that the stages of a
# launch are made for, from the first choice on.
const OWN_TILE_LIMITS = (typemax(Int), 4096, 2048, 1024, 512)

# The seconds that the NPU takes to load another design than the one of the run
# before, for each of its cores: two launches in turns on NPU2 (Strix) took 2.5 ms
# with designs on 32 cores and 1.3 ms with designs on 16, whatever their code.
const CORE_LOAD_TIME = 7.8e-5
load_time(cols::Int) = CORE_ROWS * cols * CORE_LOAD_TIME

# The columns of the array of the designs that a launch between those on other designs
# is tried on besides all of them (see `narrow_launch`).
const NARROW_COLUMNS = 4

# The most stages of a launch for which every choice of the stages that are
# made with smaller tiles is tried.
const MIXED_STAGES = 4

"""
    fused_launch(members, infos; rows = nothing, before = nothing) -> Union{Nothing, Vector{Vector{FusedStage}}}

The stages `members` (each a [`StageRead`](@ref)), whose localized `infos` are
given, as the calls of tile kernels of one launch, stage by stage; `nothing` if they are not one
launch of tile kernels. They are if each is calls of tile kernels (see
[`fused_stages`](@ref)), a launch has a host buffer for each of their arrays
(see `arrays_share`), and the cores of one design have room for the kernels:
where they have not, the stages are made with smaller tiles: all of them,
or only some where they are convolutions (see `MIXED_STAGES`).

The streams of a design carry objects of one size, so of the tiles of
several stages some are less than an object, and the host sends each of those
with its padding, one part of a transfer after the other. The stages are
therefore also made with common tiles (see `common_tiles`), and the launch is
the one with the shortest estimate, which counts those parts (see
`launch_time`). Where even that has so many of them that the NPU loads a
design for every stage in less time, the stages are launches of their own.

With `rows` only launches on a design over rows are considered, or with `false`
only those over columns: `nothing` if there is none of that kind. `before` is the
launch of all of `members` but the last, if that is known: its tiles are tried first,
as they are often the best ones here, which then leaves out most of the others.
"""
function fused_launch(members::Vector{StageRead}, infos::Vector{StageInfo}; rows::Union{Nothing, Bool} = nothing, before = nothing)
    # A core that narrows `Int8` rounds all its results as that does.
    allequal(info -> info.producer === :matmul && info.operands[1] === Int8, infos) ||
        return @refused "products of `Int8` share no launch with other stages"
    apart = any(s -> apart_pass(s), members)
    (apart && length(members) > 1) &&
        return @refused "a product with a pass over its columns, which is a launch of its own, shares no launch with other stages"
    # Whether memory tiles keep the weights is up to all stages of a launch (see `launch_kept`), so
    # the estimates of several do not count on it.
    if length(members) > 1 && KEEP_SHARED[] !== false
        return Base.ScopedValues.with(() -> fused_launch(members, infos; rows, before), KEEP_SHARED => false)
    end
    kernels_of(calls) = TileKernel[call.kernel for stage in calls for call in stage]
    function launch_calls(limit, common)
        calls = [fused_stages(s, limit, common; alone = length(members) == 1) for s in members]
        any(isnothing, calls) && return nothing
        calls = Vector{FusedStage}[calls...]
        return arrays_share(infos, calls) ? calls : nothing
    end
    # On a shared design the kernels are those of the design, whatever their tiles.
    shared_tiles() === nothing || return launch_calls(typemax(Int), nothing)
    for (index, limit) in enumerate(OWN_TILE_LIMITS)
        index < something(TILE_DRAFT[], 1) && continue
        calls = launch_calls(limit, nothing)
        calls === nothing && return nothing
        # A pass that is a launch of its own has a design of its own.
        fit = apart ? all(kernel -> kernels_fit(kernel), kernels_of(calls)) : kernels_fit(kernels_of(calls)...)
        # Whether the design of `calls` is one of those asked for.
        asked(calls) = rows === nothing || over_rows(kernels_of(calls)) == rows
        (fit && length(members) == 1) && return asked(calls) ? calls : nothing
        function cost(calls, most = typemax(Int))
            transfers = launch_transfers(calls, most)
            return (max(0, transfers.piece - SHIM_DESCRIPTORS), launch_time(calls, transfers.parts, transfers.waits))
        end
        best, least = fit && asked(calls) ? (calls, cost(calls)) : (nothing, nothing)
        # One stage over the tiles of columns makes the design one over columns
        # (see `rows_pay`), so where the stages differ in that they are tried
        # with all over bands as well.
        mixed_axes(calls) = !allequal(call -> length(call.grid), Iterators.flatten(calls))
        differ = false
        # Tiles of `x` wider than a stage has alone save the launch weights, over
        # columns only if there is one for every core: with fewer the wide tiles of
        # `BFloat16` leave cores without work.
        own_widths = [product_tiles(call)[2] for stage in calls for call in stage if product_tiles(call) !== nothing]
        plain = all(info -> info.operands === (BFloat16, BFloat16), infos)
        busy(tn) = all(info -> info.producer !== :matmul || cld(last(info.size), tn) >= CORE_ROWS * tile_columns(), infos)
        # The tiles whose stages take the least by the estimate first: a launch takes
        # longer than its stages, so those after the best one found need no kernels.
        tried = length(members) == 1 ? () : common_tiles(calls, infos)
        stage_forms_of(tiles, bands) = map(info -> stage_forms(info, limit, (tiles..., bands)), infos)
        bound_of(forms) = sum(map(stage_bound, infos, forms))
        bounds = Dict(tiles => bound_of(stage_forms_of(tiles, false)) for tiles in tried)
        # Low-precision weights have parts of the widths of all stages: of two that are
        # close, only the wider one is tried if its bound is not larger.
        near(a, b) = a[2:end] == b[2:end] && first(a) < first(b) <= CLOSE_WIDTHS * first(a) && bounds[b] <= bounds[a]
        low_precision = all(info -> info.producer === :matmul && is_grouped(first(info.operands)), infos)
        low_precision && (tried = filter(a -> !any(b -> near(a, b), tried), tried))
        # Whether a launch that takes `seconds` at least is longer than the best one.
        longer(seconds) = best !== nothing && first(least) == 0 && seconds >= last(least)
        seen = Set{Any}()
        first_tiles = before === nothing ? () : [(Kp, tn, tm) for (tm, tn, Kp) in (product_tiles(call) for stage in before for call in stage if product_tiles(call) !== nothing)]
        for tiles in sort!(collect(tried); by = tiles -> (!(tiles[1:3] in first_tiles), bounds[tiles]), alg = MergeSort), bands in (false, true)
            # What the tiles before these found says nothing of them.
            bands || (differ = false)
            bands && !differ && rows !== true && continue
            (!bands && (isinf(bounds[tiles]) || longer(bounds[tiles]))) && continue
            # Tiles that leave every stage the same forms are the same launch.
            forms = stage_forms_of(tiles, bands)
            (forms, bands) in seen && continue
            push!(seen, (forms, bands))
            bound = bound_of(forms)
            (isinf(bound) || longer(bound)) && continue
            others = launch_calls(limit, (tiles..., bands))
            bands || (differ = others !== nothing && mixed_axes(others))
            (others !== nothing && kernels_fit(kernels_of(others)...)) || continue
            asked(others) || continue
            (!plain || tiles[2] in own_widths || busy(tiles[2]) || over_rows(kernels_of(others))) || continue
            alone = launch_time(others, 0)
            longer(alone) && continue
            # More parts than these make the launch longer than the best one.
            most = best === nothing || first(least) > 0 ? typemax(Int) : ceil(Int, (last(least) - alone) / PART_TIME)
            taken = cost(others, most)
            (best === nothing || taken < least) && ((best, least) = (others, taken))
        end
        # Stages whose tiles differ too much for the streams are launches of their own.
        best === nothing || (first(least) == 0 && !switches_pay(best) || length(members) == 1) && return best
        best === nothing || return @refused "the tiles of the stages differ too much for the streams of one design"
        # Smaller tiles make room for tiles, not for code.
        code_overflows(kernels_of(calls)...) && return @refused "the code of the kernels does not fit the program memory of a core"
        # Some of the stages with the tiles of the next limit, or all of
        # them: the launch with the fewest grid points, of which a call has
        # one for every core at least, and of those the one with more stages
        # of smaller tiles. For convolutions: the tiles of products are
        # chosen for what they have in common, above.
        (1 < length(members) <= MIXED_STAGES && index < length(OWN_TILE_LIMITS)) || continue
        all(info -> info.producer === :conv, infos) || continue
        smaller = launch_calls(OWN_TILE_LIMITS[index + 1], nothing)
        smaller === nothing && continue
        points(calls) = sum(call -> max(prod(call.grid), CORE_ROWS * tile_columns()), Iterators.flatten(calls))
        mixed = Vector{Vector{FusedStage}}[]
        for choice in (2^length(members) - 1):-1:1
            all_smaller = choice == 2^length(members) - 1
            some = all_smaller ? smaller :
                Vector{FusedStage}[(choice >> (m - 1)) & 1 == 1 ? smaller[m] : calls[m] for m in eachindex(members)]
            (arrays_share(infos, some) && kernels_fit(kernels_of(some)...)) || continue
            launch_transfers(some).most <= SHIM_DESCRIPTORS && push!(mixed, some)
        end
        isempty(mixed) && continue
        least = argmin(points, mixed)
        # All with smaller tiles are the launch of the next limit.
        least === smaller || return least
    end
    return @refused "the kernels do not fit the cores of one design, with tiles of $(last(OWN_TILE_LIMITS)) bytes either"
end

# Whether the function of the stage `info` is one of columns of more rows than a
# tile of its product holds: a pass over the columns of the product computes it.
has_pass(info::StageInfo) =
    info.producer === :matmul && isempty(info.more) && column_rows(info.fused) > (is_grouped(first(info.operands)) ? BAND_ROWS : TALL_ROWS)

# The function that the kernel of the product of the stage `info` applies to whole
# columns or elements: that of a function of longer columns has none of whole ones.
product_function(info::StageInfo) = column_rows(info.fused) > (is_grouped(first(info.operands)) ? BAND_ROWS : TALL_ROWS) ? nothing : info.fused

# Whether a pass over the columns of a product is a launch of its own, after
# that of the product: `false` for one launch of both, `nothing` for the rule
# (see `apart_pass`).
const PASS_APART = Base.ScopedValues.ScopedValue{Union{Nothing, Bool}}(nothing)

# What `apart_pass` found for a stage of a kind: its operands, result, sizes and
# function, with the switches of the scope. `PASSES_APART_LOCK` is a lock of a
# table (see `PLANS_LOCK`): nothing is computed while it is held.
const PASSES_APART = Dict{Any, Bool}()
const PASSES_APART_LOCK = ReentrantLock()

"""
    apart_pass(read) -> Bool

Whether the stage `read` is two launches: its product, and then
the pass over the columns of the result (see [`fused_column_pass!`](@ref)), each
on a design of its own.

The streams of a design carry objects of one size, and its memory tiles deal
them out over rows or over columns for all its kernels. A product and a pass
seldom agree on either, and the sequence of their launch then waits for many
more transfers than those of each alone: for a 2048 x 512 x 4096 product with
`softmax`, 25640 instead of 236, and the launch took 44.5 ms on NPU2 (Strix)
where the product takes 3.0 ms and the pass 2.2 ms. Apart, each kernel has the
cores to itself: the product has the tiles it has without a function of
columns, and a column may be as long as the pass alone has room for. But the
NPU loads a design for each, about 2.5 ms (see `load_time`): the same launch
of 256 columns took 2.4 ms as one and 5.1 ms as two.

So the two are apart where a core has no room for both kernels, and where one
launch takes longer by the estimate (see `launch_time`, with `PASS_WAITS` of
its waits) than the two and loading their designs. `PASS_APART` sets it for a
scope. A shared design has the kernels of all its launches, so there the two
stay one launch.
"""
function apart_pass(read::StageRead)
    info = read.info
    (has_pass(info) && shared_tiles() === nothing && TILE_DRAFT[] === nothing) || return false
    set = PASS_APART[]
    set === nothing || return set
    key = (
        info.operands, info.out, info.size, info.fused, info.turned,
        read.types.arguments, tile_switches(),
    )
    found = @lock PASSES_APART_LOCK get(PASSES_APART, key, nothing)
    found === nothing || return found
    infos = first(localize([info]))
    one = Base.ScopedValues.with(() -> fused_launch([read], infos), PASS_APART => false, REFUSALS => nothing)
    two = Base.ScopedValues.with(() -> fused_launch([read], infos), PASS_APART => true, REFUSALS => nothing)
    # Without one launch of both, the two are apart, or the reason why not is that of the pass alone.
    apart = if one === nothing || two === nothing
        one === nothing
    else
        transfers = launch_transfers(one)
        together = launch_time(one, transfers.parts, PASS_WAITS * transfers.waits)
        together > sum(call -> launch_seconds([FusedStage[call]]), only(two)) + 2 * load_time(tile_columns())
    end
    @lock PASSES_APART_LOCK PASSES_APART[key] = apart
    return apart
end

# The part of the waits of `launch_transfers` that one launch of a product and
# its pass took on NPU2 (Strix): 41 ms where the estimate has 160 (2048 x 512 x 4096
# with `softmax`), 10 for 40 (1024 columns), 4.6 for 20 (512) and 1.8 for 6.4 (16).
# `ORDERED_TIME` is measured on launches of 16 to 64 such transfers; the sequence
# itself waits about 1 us for one.
const PASS_WAITS = 0.26

# The forms that the stage `info` of a launch can have with the tiles `common` of the
# launch, from its sizes alone; `nothing` for a stage that is not one product.
function stage_forms(info::StageInfo, limit::Int, common)
    (info.producer === :matmul && isempty(info.more)) || return nothing
    TA, TB = info.operands
    M, K, N = info.size
    f = product_function(info)
    TA === TB === BFloat16 && return dense_forms(M, K + isodd(K), N, f, limit, common; alone = false)
    return typed_forms(TA, TB, M, K, N, f, limit, common; out = sizeof(info.out))
end

# The seconds that the launch of `calls` takes by the estimate.
function launch_seconds(calls::Vector{Vector{FusedStage}})
    transfers = launch_transfers(calls)
    return launch_time(calls, transfers.parts, transfers.waits)
end

"""
    narrow_launch(members, infos, calls) -> Union{Nothing, Vector{Vector{FusedStage}}}

The stages `members` of products of a launch that [`fused_launch`](@ref) gives as
`calls`, as those of a launch on `NARROW_COLUMNS` columns of the array, if that
takes less by the estimate with the time to load its design: the NPU loads a design
of fewer cores in less time. `nothing` otherwise.
"""
function narrow_launch(members::Vector{StageRead}, infos::Vector{StageInfo}, calls::Vector{Vector{FusedStage}})
    (all(info -> info.producer === :matmul, infos) && shared_tiles() === nothing && TILE_DRAFT[] === nothing) || return nothing
    # The estimate is of one launch, which a product and a pass apart are not.
    any(s -> apart_pass(s), members) && return nothing
    most = launch_seconds(calls) + load_time(tile_columns()) - load_time(NARROW_COLUMNS)
    return Base.ScopedValues.@with TILE_COLUMNS => NARROW_COLUMNS begin
        narrow = fused_launch(members, infos)
        narrow === nothing || launch_seconds(narrow) >= most ? nothing : narrow
    end
end



# The least that the stage `info` takes by the estimate (see `dense_time`) in one of
# `forms`, in seconds: `Inf` if there is none, and 0 if it is not one product.
stage_bound(::StageInfo, ::Nothing) = 0.0
function stage_bound(info::StageInfo, forms::Vector{DenseForm})
    TA, TB = info.operands
    M, K, N = info.size
    TA === TB === BFloat16 && (K += isodd(K))
    return minimum(((form, rows) for form in forms for rows in (false, true)); init = Inf) do (form, rows)
        dense_time(form, M, K, N, TA, TB; rows, out = sizeof(info.out), sums = product_function(info) === nothing)
    end
end

# The `tiles` of `call`, if it is a call of a kernel of a product.
function product_tiles(call::FusedStage)
    written_kernel(call.kernel.f) in (fused_columns!, fused_columns_parts!, fused_bands!, fused_bands_parts!, fused_bands_groups!, fused_spread_columns!) || return nothing
    return only(q for q in call.kernel.argtypes.parameters if q <: Constant).parameters[2]
end

# How many times as fast as a stream moves them a core copies the bytes of a
# tile that is several objects of its stream.
const COPY_RATE = 8
# The columns of a tile from which on the copies count in full: a core with
# fewer waits for its streams, and copies meanwhile. In networks of `BFloat16`
# on NPU2 (Strix), stages over columns with tiles of several objects took about
# as long as others or less with tiles of 1 and 2 columns, and made a launch 13%
# slower with 25. The value is one between those.
const COPY_COLUMNS = 8

# The seconds that a launch of `calls` takes whose transfers have `parts` parts
# in all: those of the products, those of the host for the parts, and those of
# the cores that copy tiles of weights, because they are several objects of the
# shared stream in the design of the kernels.
function launch_time(calls::Vector{Vector{FusedStage}}, parts::Int, waits::Float64 = 0.0)
    stages = FusedStage[call for stage in calls for call in stage]
    streams = planned_design(TileKernel[call.kernel for call in stages]).streams
    object = chunk_bytes(streams, SHARED_STREAM)
    rows = over_rows(TileKernel[call.kernel for call in stages]) &&
        rows_pay(map(call -> call.grid, stages), map(call -> call.own, stages), shared_weight(streams))
    # The tiles of a stream are in strips where those of all stages are equal.
    strips = in_strips(streams, OWN_STREAM) && in_strips(streams, SHARED_STREAM)
    computed = sum(stages; init = 0.0) do call
        tiles = product_tiles(call)
        seconds = (strips ? call.seconds : call.apart)[rows ? 2 : 1]
        tiles === nothing && return seconds
        T = eltype(call.kernel.argtypes.parameters[call.kernel.arrays[2]])
        tile = tiles[1] * tiles[3] * operand_bytes(T) * sizeof(BFloat16)
        tile > object || return seconds
        return seconds * (1 + min(tiles[2], COPY_COLUMNS) / COPY_COLUMNS / COPY_RATE)
    end
    return computed + parts * PART_TIME + waits
end

# Whether the launch of `calls` has so many more parts of transfers than the
# stages have as launches of their own, for tiles that are padded to the
# objects of its streams, that the NPU loads a design for each in less time.
function switches_pay(calls::Vector{Vector{FusedStage}})
    length(calls) > 1 || return false
    parts = launch_transfers(calls).parts
    switches_pay(parts, 0, length(calls)) || return false
    return switches_pay(parts, sum(stage -> launch_transfers([stage]).parts, calls), length(calls))
end
switches_pay(parts::Int, alone::Int, stages::Int) = (parts - alone) * PART_TIME > stages * load_time(tile_columns())

# The fewest columns of a common part of weights that are tried, and for how
# many widths of a part a launch is made: those that the weights of all stages
# are the fewest columns in, with `PART_COLUMNS` more for every part, which is
# what a core takes for one besides its columns (see `dense_time`).
const LEAST_COMMON_COLUMNS = 32
const COMMON_WIDTHS = 2
const PART_COLUMNS = 8

# Up to how many times as wide as another a part of low-precision weights is close to
# it (see `fused_launch`): in 24 networks the narrower of two such parts was never the
# better one, but one of half the width often is.
const CLOSE_WIDTHS = 1.25

# The tiles that the stages `infos` of a launch, whose calls are `calls`, are
# tried with in common, as the first of the `common` of `dense_forms`: `(Kp, tn, tm, low)`
# for the `tm` and `tn` of each call of a product, for `BFloat16` also with a `tm`
# of `BAND_ROWS`, and as `low` every height of a tile that a stage has no more
# rows than, and `tm`. `Kp` is what the call has, or the widths of a part that suit
# all of the stages best: `Kp` columns of weights, or parts of them that end with the
# weights, `part_step` apart for `BFloat16`.
function common_tiles(calls::Vector{Vector{FusedStage}}, infos::Vector{StageInfo})
    found = Tuple{Int, Int, Int, Int}[]
    products = all(info -> info.producer === :matmul && info.operands in ((BFloat16, BFloat16), (Int8, Int8)), infos)
    function add!(Kp, tn, tm)
        # A `low` that no stage has fewer rows than is the same launch as `tm`.
        for low in (16, 32, 64)
            low < tm && !any(info -> info.producer === :matmul && info.size[1] <= low, infos) && continue
            low <= tm && !((Kp, tn, tm, low) in found) && push!(found, (Kp, tn, tm, low))
        end
        return nothing
    end
    for stage in calls, call in stage
        tiles = product_tiles(call)
        tiles === nothing && continue
        tm, tn, Kp = tiles
        call_in_parts = !(written_kernel(call.kernel.f) in (fused_columns!, fused_bands!))
        # Alone, a stage of few columns is fastest in low tiles, of which more
        # cores have one. In a launch of `BFloat16`, tall ones are often faster,
        # as fewer columns of the array are sent `x`.
        for tall in (products && first(infos).operands[1] === BFloat16 && tm < BAND_ROWS ? (tm, BAND_ROWS) : (tm,))
            call_in_parts && Kp * tall <= WEIGHT_TILE_ELEMENTS && add!(Kp, tn, tall)
            products && foreach(width -> add!(width, tn, tall), common_widths(infos, WEIGHT_TILE_ELEMENTS ÷ tall))
            # Tiles for several groups of columns, as wide as a core has them.
            if !products && all(info -> info.producer === :matmul, infos)
                most = (is_decoded(first(infos).operands[1]) ? LOADS_OF_GROUP : 1) * GROUP_COLUMN_ELEMENTS
                for wide in unique((group_width(first(infos).size[3]), 32, 16, 8)), width in (Kp, Kp ÷ 2)
                    all(info -> info.size[3] > CORE_ROWS * wide, infos) && width * wide <= most && add!(width, wide, tall)
                end
            end
            if products && first(infos).operands[1] === BFloat16
                for wide in (32, 16, 8)
                    all(info -> info.size[3] > CORE_ROWS * wide, infos) || continue
                    foreach(width -> add!(width, wide, tall), common_widths(infos, min(WEIGHT_TILE_ELEMENTS ÷ tall, GROUP_COLUMN_ELEMENTS ÷ wide)))
                end
            end
        end
    end
    return found
end

# The `COMMON_WIDTHS` best widths of a part, of at most `most` columns, for
# products of the sizes and operands of `infos` (see `common_tiles`), and those
# that all weights of one of them are: with these the stages have equal tiles,
# which the streams need for strips (see `strip_streams`), and no core copies
# a tile from several objects.
function common_widths(infos::Vector{StageInfo}, most::Int)
    unit = first(infos).operands[1] === Int8 ? parts_unit(Int8, Int8) : 2
    # The columns that the weights of a stage are sent as, and those of its parts.
    function columns(info, Kp)
        M, K = info.size
        K += isodd(K)
        K <= Kp && return M * (K + PART_COLUMNS)
        step = unit == 2 ? part_step(K, Kp) : block_step(K, Kp)
        return step === nothing ? nothing : M * (cld(K - Kp, step) + 1) * (Kp + PART_COLUMNS)
    end
    widths = Tuple{Int, Int}[]
    for Kp in (cld(LEAST_COMMON_COLUMNS, unit) * unit):unit:most
        taken = map(info -> columns(info, Kp), infos)
        any(isnothing, taken) || push!(widths, (sum(taken), Kp))
    end
    whole = Int[cld(info.size[2], unit) * unit for info in infos]
    tried = map(last, widths)
    return union!(map(last, first(sort!(widths), COMMON_WIDTHS)), filter!(in(tried), whole))
end

# The seconds that a launch over columns takes longer for each transfer that the
# sequence starts in the order of the kernel (see `round_script`): it waits for
# the ones before, and the cores with it. 16 to 64 of them took 50 to 53 us each
# on NPU2 (Strix). As many as the queues of the two channels of a shim tile that
# send take, four each, are started without waiting.
const ORDERED_TIME = 5.0e-5
const QUEUED_TRANSFERS = 8
# The same for a stage whose groups of columns are on all cores
# ([`fused_spread_columns!`](@ref)): 32 to 784 transfers took 13 to 14 us each. A sum of
# products takes no more: with 50 us each, launches of 128 columns were on 8 columns of the
# array, where 4 took 10.5 ms rather than 16.7 with the time to load their designs.
const SPREAD_ORDERED_TIME = 1.33e-5

"""
    launch_transfers(calls, enough = typemax(Int)) -> (; most, parts, piece, waits)

The parts of the transfers of a launch of `calls` on the three streams of the
design of their kernels: `most` is the most that the first round of a column
of the array takes for one of the calls, each of which takes a buffer
descriptor of a shim tile, and `parts` how many there are in all, with every
round and column taken to be as the first. A tile that is less than an object
of its stream is a part with another for its padding, and the tiles of a loop
that are whole objects are one part together, and so are those of parts that
recur in a round (see [`repeated_parts`](@ref)). `piece` is the most parts that
the sequence starts as one transfer, which are at most `SHIM_DESCRIPTORS` in a
launch that runs. `waits` is the seconds that the sequence of a launch over
columns waits for transfers. Of a launch with more than `enough` parts the rest is not
counted: it takes too long whatever that is.
"""
function launch_transfers(calls::Vector{Vector{FusedStage}}, enough::Int = typemax(Int))
    stages = FusedStage[call for stage in calls for call in stage]
    design = planned_design(TileKernel[call.kernel for call in stages])
    layout = header_layout(design, length(stages))
    most, parts, piece = 0, 0, 0
    waits = 0.0
    rows = over_rows(TileKernel[call.kernel for call in stages]) &&
        rows_pay(map(call -> call.grid, stages), map(call -> call.own, stages), shared_weight(design.streams))
    for call in stages
        # Every array of the call as a host buffer of its own, as large as its tiles need.
        arrays = call.kernel.arrays
        lengths = fill(layout.length, TILE_BUFFERS)
        for (b, arg) in enumerate(arrays)
            lengths[b] = maximum(prod(m.padded) for m in call.plan.mappings if m.access.arg == arg)
        end
        stage = StageLaunch(1, call.plan, Dict{Int, Int}(arg => b for (b, arg) in enumerate(arrays)), Dict{Int, Int}(arg => 0 for arg in arrays))
        shares = launch_shares(call.plan.reach)
        share = first(shares)
        taken, own = 0, 0
        for slot in 1:3
            context = StreamContext(design, stage, slot, share, lengths, layout.filler)
            taken += try
                listed = stream_parts(context; round = 0)
                # What recurs in a round is listed once.
                slot == OWN_STREAM && (own = length(listed))
                slot == SHARED_STREAM ? sum(length ∘ first, repeated_parts(listed); init = 0) : length(listed)
            catch e
                # Tiles that no transfer moves this way: of no launch.
                e isa KernelError || rethrow()
                return (; most = typemax(Int), parts = typemax(Int) ÷ 2, piece = typemax(Int), waits = Inf)
            end
        end
        most = max(most, taken)
        # Over rows, each row is sent its tiles once for all columns. Those of a stage
        # on all cores took no longer for being more parts.
        spread = written_kernel(call.kernel.f) === fused_spread_columns!
        counted = rows ? (taken - own) * share.rounds * length(shares) + (spread ? 0 : own * CORE_ROWS * share.rounds) : taken * share.rounds * length(shares)
        parts += counted
        parts > enough && break
        if taken >= WHOLE_STAGE_PARTS
            eltypes = Type[b <= length(arrays) ? eltype(call.kernel.argtypes.parameters[arrays[b]]) : design.streams.eltypes[OWN_STREAM] for b in 1:TILE_BUFFERS]
            column = (; share, context = slot -> StreamContext(design, stage, slot, share, lengths, layout.filler))
            script = round_script(design, stage, column, 0, eltypes)
            piece = max(piece, maximum(t -> length(t[2]), script.transfers; init = 0))
            started = share.rounds * length(script.transfers)
            if script.ordered && !rows && started > QUEUED_TRANSFERS
                quick = spread || written_kernel(call.kernel.f) === fused_sum_columns!
                waits += (quick ? SPREAD_ORDERED_TIME : ORDERED_TIME) * started
                # This time of a stage on all cores has that of its parts in it.
                spread && (parts -= counted)
            end
        end
    end
    return (; most, parts, piece, waits)
end

# The arrays of the launch of `calls`, whose localized stages are `infos`, that have the
# type and the size of what a stage does not have (see [`UnusedArgument`](@ref)): arguments of
# others that no stage stores. A launch has few arrays, and the cores do not use this one.
function stand_ins(infos::Vector{StageInfo}, calls::Vector{Vector{FusedStage}})
    found = Dict{UnusedArgument, Int}()
    any(role -> role isa UnusedArgument, (role for stage in calls for call in stage for role in call.roles)) || return found
    stored = Set{Int}(s.buffers[3] for s in infos)
    for (s, stage) in zip(infos, calls), call in stage
        types = source_types(call.kernel.f, call.kernel.argtypes)
        for (q, T) in zip(Iterators.reverse(call.roles), Iterators.reverse(types))
            # The arguments of the function come last.
            (q isa Int && T <: TileArray && !(s.argument_buffers[q] in stored)) || continue
            element, rank = T.parameters
            get!(found, UnusedArgument(element, ntuple(d -> d == 1 ? first(s.size) : 1, rank)), s.arguments[q])
        end
    end
    return found
end

# Whether the arrays of the stages `infos`, which are localized and whose calls
# of tile kernels are `calls`, can be those of one launch: it has a host buffer
# for each, none that the launch pads is on a buffer with another array, and
# none that the host packs before the launch is stored by a stage before.
# The stages run one after the other on the buffers themselves, so a stage
# reads what the ones before it stored, through whichever array of the buffer.
# An array that does not hold whole tiles is read and written as a copy that
# does, which the other arrays of its buffer are not.
function arrays_share(infos::Vector{StageInfo}, calls::Vector{Vector{FusedStage}})
    on_buffer = Dict{Int, Set{Int}}()
    padded = Set{Int}()
    stored = Set{Int}()
    for (s, stage) in zip(infos, calls)
        array(role::Symbol) = s.arrays[findfirst(==(role), (:a, :b, :dest))]
        array(role::Int) = s.arguments[role]
        array(role::Pair{Symbol, Int}) = s.more[role.second]
        for (q, b) in zip((s.arrays..., s.arguments..., s.more...), (s.buffers..., s.argument_buffers..., s.more_buffers...))
            q > 0 && push!(get!(() -> Set{Int}(), on_buffer, b), q)
        end
        foreach(call -> union!(padded, Int[array(role) for role in call.padded if !(role isa UnusedArgument)]), stage)
        # Tiles that overlap are not stored into a buffer that they are computed from.
        if any(call -> any(m -> m.access.kind === :store && has_overlap(m), call.plan.mappings), stage)
            s.buffers[3] in (s.buffers[1:2]..., s.argument_buffers..., s.more_buffers...) &&
                return (@refused "a stage stores into the array that it computes from, and its tiles overlap: store into another array"; false)
        end
        # What the host packs before the launch is none of what the launch stores.
        if any(call -> call.packed !== nothing, stage)
            packed = Int[b for (q, b) in zip((s.arrays[2], s.arguments...), (s.buffers[2], s.argument_buffers...)) if q > 0]
            isdisjoint(packed, stored) ||
                return (@refused "the weights of a convolution are packed on the host before the launch, and an earlier stage of it stores them"; false)
        end
        push!(stored, s.buffers[3])
    end
    packs = count(call -> call.packed !== nothing, Iterators.flatten(calls)) +
        length(setdiff(Any[role for call in Iterators.flatten(calls) for role in call.roles if role isa UnusedArgument], keys(stand_ins(infos, calls))))
    sum(length, values(on_buffer); init = 0) + packs < TILE_BUFFERS ||
        return (@refused "a launch takes at most $(TILE_BUFFERS - 1) arrays"; false)
    all(arrays -> length(arrays) == 1 || isdisjoint(arrays, padded), values(on_buffer)) ||
        return (@refused "an array that is loaded with padding shares its memory with another array of the launch, such as a `reshape` of it"; false)
    return true
end

"""
    TilePlan

The plan of a launch of tile kernels: the `TileLaunch` it runs, the
arrays that the host packs weights into before it does (see
[`PackedWeights`](@ref)), and the lock that the task that runs it holds.
"""
struct TilePlan
    lock::ReentrantLock
    launch::TileLaunch
    packed::Vector{NPUArray}
end

# The bytes of stack that a core is to have on a shared design, whose code of several functions
# keeps more there than that of one launch: 4032 for the example with weights in low precision.
const SHARED_STACK = 4608

"""
    shared_tile_design(runs, base; compiling) -> SharedDesign

The [`IRON.SharedDesign`](@ref) of tile kernels for the statements `runs` that
a dry run recorded, with the kernels of `base` first: one design of the
kernels of all their launches that tile kernels run (see `TILE_DRAFT`). The
tiles are made smaller until the cores have room for those of all kernels and the stack. It
is compiled here unless `compiling` is `nothing`; code that is too much for a
core is an error.
"""
function shared_tile_design(runs::Vector{Vector{Statement}}, base::Union{Nothing, SharedDesign}; compiling)
    kept = base === nothing ? Pair{TileKernel, Vector{KernelSource}}[] : (base.tiles::SharedTiles).sources
    tried = UInt[]
    for index in eachindex(OWN_TILE_LIMITS)
        kernels = TileKernel[]
        sources = Dict{UInt, Vector{KernelSource}}()
        Base.ScopedValues.with(SHARED => nothing, TILE_DRAFT => index, KERNEL_SOURCES => sources) do
            for statements in runs, launch in (@lock PLANS_LOCK launches_of(statements))
                append!(kernels, TileKernel[s.kernel for s in launch.tiles.stages])
            end
        end
        isempty(kernels) && isempty(kept) && error("IRON: the dry run recorded no matrix product and no convolution")
        # Two functions with the same code are one kernel until one of them changes.
        found = copy(kept)
        for kernel in unique!(kernel_identity, kernels)
            made = get(() -> KernelSource[], sources, kernel_identity(kernel))
            known = findfirst(((other, _),) -> kernel_identity(other) == kernel_identity(kernel), found)
            known === nothing ? push!(found, kernel => made) : (found[known] = kernel => unique(source_key, [last(found[known]); made]))
        end
        shared = SharedTiles(found)
        last_choice = index == length(OWN_TILE_LIMITS)
        # The same kernels as those of the choice before, which did not fit.
        ids = map(kernel_identity, shared.design)
        (ids == tried && !last_choice) && continue
        tried = ids
        try
            stack = kernels_design(shared.design).stack
            (stack < SHARED_STACK && !last_choice) && continue
            # A function in place of the build is for tests of what a build throws.
            compiling === nothing || (compiling isa Function ? compiling(shared.design) : built_tile_design(shared.design; small = true))
        catch e
            e isa ProgramOverflow && throw(unfit_error(shared.design, e))
            e isa Union{KernelError, StackShortfall} || rethrow()
            last_choice && (e isa StackShortfall ? throw(unfit_error(shared.design, e)) : rethrow())
            continue
        end
        id = Threads.atomic_add!(SHARED_DESIGNS, 1) + 1
        return SharedDesign(id, shared)
    end
    return error("unreachable")
end

# What a plan of the launch `run` on `arrays` is kept under: a plan is one
# launch of a design (see `stages_key`), so what tells two launches of a
# design apart tells their plans apart. All switches of the scope are in it
# (`tile_switches`), so that a new one is named in one place.
function plan_key(run::TileRun, arrays::Vector{NPUArray})
    shared = shared_tiles()
    return (
        :tiles, map(s -> kernel_identity(s.kernel), run.stages), stages_key(run.stages, arrays),
        map(p -> p isa PackedWeights ? p.kernel : p, run.packed), run.cols, tile_switches(),
        shared === nothing ? nothing : map(kernel_identity, shared.design),
    )
end

# The plan of the launch `run` on `arrays`, or `nothing` if its kernels
# turned out not to fit a core, by their code or by the stack it needs: the
# stages are not this launch after all, which `kernels_fit` says from then on.
tile_plan(run::TileRun, arrays::Vector{NPUArray}) = Base.ScopedValues.@with TILE_COLUMNS => run.cols columns_plan(run, arrays)
function columns_plan(run::TileRun, arrays::Vector{NPUArray})
    stages = run.stages
    shared = shared_tiles()
    return once!(PLANS, plan_key(run, arrays); keep = !isnothing) do
        kernels = unique(kernel_identity, TileKernel[s.kernel for s in stages])
        design = try
            if shared === nothing
                rows = over_rows(kernels) &&
                    rows_pay(
                    map(s -> s.grid, stages), map(s -> own_bytes(s.kernel, map(b -> size(arrays[b]), s.arrays)), stages),
                    shared_weight(design_streams(kernels)),
                )
                built_tile_design(kernels; rows, (rows ? stages_memory(kernels, stages, map(size, arrays)) : (;))...)
            else
                compiled_tile_design(shared.design)
            end
        catch e
            # The stages are made again: of kernels that are too much code
            # together, in launches of fewer, and of one, with other tiles.
            # On a shared design, the code of a function that was defined again is
            # too much for it, which other tiles of this launch do not change.
            (shared === nothing && (e isa ProgramOverflow || e isa StackShortfall)) || rethrow()
            @debug "IRON: these tile kernels do not fit a core, so their stages are made again" exception = e
            @lock TILE_KERNELS_LOCK begin
                push!(e isa ProgramOverflow ? PROGRAM_OVERFLOWS : STACK_SHORTFALLS, sort!(map(kernel_identity, kernels)))
                empty!(KERNELS_FIT)
            end
            # What was found with the kernels as they seemed to fit.
            @lock PASSES_APART_LOCK empty!(PASSES_APART)
            return nothing
        end
        packed = NPUArray[packed_array(p) for p in run.packed]
        TilePlan(ReentrantLock(), new_launch(stages, NPUArray[arrays; packed], design; whole_stores = true), packed)
    end
end

# The array of a launch's own for what is packed, or for no use.
packed_array(p::PackedWeights) = fill!(NPUArray{BFloat16}(undef, 16, weight_columns(p.kernel)), padding_value(BFloat16, :Zero))
packed_array(p::UnusedArgument) = fill!(NPUArray{p.type}(undef, p.size...), zero(p.type))

# Pack the weights of the launch `run` into the arrays `packed` of its plan,
# from the `arrays` and the `numbers` of the launch.
function pack_weights!(packed::Vector{NPUArray}, run::TileRun, arrays::Vector{NPUArray}, numbers::Vector{Any})
    for (p, columns) in zip(run.packed, packed)
        p isa PackedWeights || continue
        w = arrays[p.w]
        host_read!(w)
        values = map(p.arguments) do q
            q < 0 && return numbers[-q]
            host_read!(arrays[q])
            arrays[q].data
        end
        # The plan's buffer, swapped for its spare if a launch still reads it.
        rotate!(columns)
        host_write!(columns)
        pack_conv_weights!(columns.data, w.data, values, p.kernel; p.flipped)
        host_wrote!(columns)
    end
    return nothing
end
