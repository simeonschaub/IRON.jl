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

# The code of `stage_column!` for the function `f`, an `Epilogue` or `nothing`,
# where `b` builds: the vectors of 16 rows of the column, one after another.
function stage_column_code!(b::RegionIR.Builder, f, acc, out, j, offset, arguments::Vector{Any})
    ir = b.ir
    S, O = eltype(code_type(ir, acc)), eltype(code_type(ir, out))
    R = first(size(code_type(ir, acc)))
    V = Vec{16, S}
    R > UNROLLED_ROWS && return looped_stage_column_code!(b, f, V, O, acc, out, j, offset, arguments, R)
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
        value = apply!(b, convert_elements, literal(O), value!(b, f, result, chunk, argument(row)))
        store!(b, value, out, literal(row), j)
    end
    return nothing
end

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
            # sent as, or as the `BFloat16` it was given as.
            lanes = call!(b, vbroadcast, Vec{16, Float32}, literal(Vec{16, Float32}), x)
            return X === Float32 ? lanes : apply!(b, convert_elements, literal(X), lanes)
        end
        T <: Tile || throw(KernelError("a function of a stage takes a $T as an argument, which a tile kernel has no code for"))
        return load!(b, Vec{16, eltype(T)}, x, call!(b, Base.add_int, Int, offset, row))
    end
end

# The code of `stage_column_code!` for a column of `R` rows as loops over its
# vectors of 16: one for every reduction, which is carried from vector to
# vector, and one for the result. A column that ends within the last vector
# has that one reduced after the loop, without the lanes past its end.
function looped_stage_column_code!(
        b::RegionIR.Builder, f, ::Type{V}, ::Type{O}, acc, out, j, offset, arguments::Vector{Any}, R::Int,
    ) where {V, O}
    product, result = product_value(f), result_value(f)
    whole, rest = has_reductions(f) ? divrem(column_rows(f), 16) : (R ÷ 16, 0)
    whole + (rest > 0) == R ÷ 16 || throw(
        KernelError("a function of columns of $(column_rows(f)) rows is computed in a tile of the rows that hold them, not of $R")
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
    if has_reductions(f)
        for op in f.ops
            v = RegionIR.result(f.ir, op)
            if is_kind(f, op, k"npu.reduce_cols")
                x, fn = RegionIR.operand(f.ir, op, :x), reduction_function(f, op)
                neutral = apply!(b, lane_neutral, literal(fn), apply!(b, zero, literal(V)))
                total = only(
                    loop!(b, 1:whole, neutral) do inner, i, total
                        values, row = chunk(inner, i, shared)
                        (apply!(inner, fn, total, value!(inner, f, x, values, stage_argument(inner, arguments, offset, row))),)
                    end
                )
                if rest > 0
                    values, row = chunk(b, literal(whole + 1), shared)
                    last = apply!(b, keep_lanes, literal(fn), value!(b, f, x, values, stage_argument(b, arguments, offset, row)), literal(Val(rest)))
                    total = apply!(b, fn, total, last)
                end
                shared[v] = apply!(b, reduce_lanes, literal(fn), total)
            elseif is_column_map(f, op)
                value!(b, f, v, shared, stage_argument(b, arguments, offset, literal(1)))
            end
        end
    end
    loop!(b, 1:(R ÷ 16)) do inner, i
        values, row = chunk(inner, i, shared)
        value = apply!(inner, convert_elements, literal(O), value!(inner, f, result, values, stage_argument(inner, arguments, offset, row)))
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
function splice_stage!(ir::RegionIR.IR, f)
    calls = RegionIR.Op[]
    RegionIR.walk(op -> called(ir, op) === stage_column! && push!(calls, op), ir)
    for op in calls
        acc, out, j, offset, arguments... = collect(Any, RegionIR.operands(ir, op, :args))
        stage_column_code!(RegionIR.Builder(ir, RegionIR.before(op)), f, acc, out, j, offset, collect(Any, arguments))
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

# The function of the stage of the tile `acc` of sums, as a tile of `O`.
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
and `O` the element type of `y`.
"""
function fused_columns!(y, W, x, tiles, ::Type{O}, arguments::Vararg{Any, Q}) where {O, Q}
    tm, tn, K, M = tiles
    j = nt.bid(1)
    xs = nt.load(x, (1, j), (K, tn))
    held = map(a -> rows_tile(a, Val(M)), arguments)
    for i in 1:nt.num_tiles(W, 1, (tm, K))
        acc = muladd(nt.load(W, (i, 1), (tm, K)), xs, zeros(Float32, tm, tn))
        nt.store(y, (i, j), staged(acc, O, (i - 1) * tm, held))
    end
    return nothing
end

"""
    fused_columns_parts!(y, W, x, parts, tiles, O, arguments...)

The stage of [`fused_columns!`](@ref) for weights of more columns than a core
holds a tile of: `x` is loaded in `parts` tiles of `Kp` rows, and for each the
weights of every tile of rows, whose sums a core keeps side by side until all
parts are added. `tiles` is `(tm, tn, Kp, M)`.
"""
function fused_columns_parts!(y, W, x, parts::Int, tiles, ::Type{O}, arguments::Vararg{Any, Q}) where {O, Q}
    tm, tn, Kp, M = tiles
    j = nt.bid(1)
    held = map(a -> rows_tile(a, Val(M)), arguments)
    sums = zeros(Float32, tm, tn * (M ÷ tm))
    for p in 1:parts
        xs = nt.load(x, (p, j), (Kp, tn))
        for i in 1:nt.num_tiles(y, 1, (tm, tn))
            # In place, into a part of `sums`: no other value is of that memory.
            mul!(nt.subtile(sums, (1, (i - 1) * tn + 1), (tm, tn)), nt.load(W, (i, p), (tm, Kp)), xs, true, true)
        end
    end
    for i in 1:nt.num_tiles(y, 1, (tm, tn))
        nt.store(y, (i, j), staged(nt.subtile(sums, (1, (i - 1) * tn + 1), (tm, tn)), O, (i - 1) * tm, held))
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
"""
function fused_conv!(y, w, x, kernel)
    image, result, columns, G = conv_tile_dims(kernel)
    O = kernel_output(kernel)
    j = nt.bid(1)
    images = nt.load(x, (1, 1, 1, j), (image..., G))
    weights = nt.load(w, (1, 1), (16, columns))
    results = Tile{O}(undef, result..., G)
    conv_images!(
        reshape(images, prod(image) * G), weights, reshape(results, prod(result) * G),
        Tile{O}(undef, 16), Tile{BFloat16}(undef, 16, prod(image)), kernel,
    )
    nt.store(y, (1, 1, 1, j), results)
    return nothing
end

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
    key = (template, argtypes, fused_key(f), fused_world(f))
    return @lock TILE_KERNELS_LOCK begin
        world = Base.get_world_counter()
        kept = get(FUSED_KERNELS, key, nothing)
        (kept !== nothing && kept[1] == world) && return kept[2]
        kernel = try
            interned_kernel(tile_kernel(template, argtypes; splice = ir -> splice_stage!(ir, f)))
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
that does.
"""
struct FusedStage
    kernel::TileKernel
    grid::Dims
    roles::Vector{Any}
    padded::Vector{Any}
    packed::Union{Nothing, ConvKernel}
end

# The call of `kernel` on `grid` for a stage whose arrays have `sizes`, by role.
function FusedStage(kernel::TileKernel, grid::Dims, roles::Vector{Any}, sizes::Dict{Any, Dims}, packed = nothing)
    arrays = Any[role for role in roles if haskey(sizes, role)]
    integers = Int[role.value for role in roles if role isa RegionIR.Literal]
    plan = plan_launch(kernel; sizes = Dims[sizes[role] for role in arrays], grid, integers, reach = grid_reach(grid))
    of = Dict{Int, Any}(zip(kernel.arrays, arrays))
    padded = unique!(Any[of[m.access.arg] for m in plan.mappings if m.padded != m.dims])
    return FusedStage(kernel, grid, roles, padded, packed)
end

# What `@fuse` runs on: the designs of `src/linalg` and `src/nn` only, or the
# tile kernels where they have a kernel for a stage. Off until no launch is
# slower on tile kernels than on those designs.
const ON_TILES = Base.ScopedValues.ScopedValue(false)

# Whether the stages of a run are made calls of tile kernels. A shared design
# is one of `src/linalg`, and so is what runs on it and the dry run that makes it.
on_tiles() = ON_TILES[] && SHARED[] === nothing && DRY_RUN[] === nothing

# The outer values of the `npu.stage` `stage` of `ir`: its operands `a` and
# `b`, its destination, and the arguments of its function in order.
function stage_values(ir::RegionIR.IR, stage::RegionIR.Op)
    body = RegionIR.region(ir, stage, :body)
    outer = Dict{Any, Any}(zip(RegionIR.arguments(ir, body), RegionIR.operands(ir, stage)))
    ops = collect(RegionIR.ops(ir, body))
    producer, store = ops[1], ops[end - 1]
    arguments = sort!(
        [RegionIR.attributes(ir, op).index => outer[RegionIR.operand(ir, op, :x)] for op in ops if RegionIR.kind(ir, op) == k"npu.argument"]
    )
    a, b = RegionIR.operands(ir, producer)
    return (; a = outer[a], b = outer[b], dest = outer[RegionIR.operand(ir, store, :dest)], arguments = Any[last(p) for p in arguments])
end

# Whether a template applies the function `f`: one of the elements, and of
# whole columns.
function template_applies(f::Epilogue)
    return all(op -> RegionIR.kind(f.ir, op) in (k"npu.map", k"npu.reduce_cols", k"npu.input"), f.ops)
end
template_applies(::Nothing) = true

"""
    DenseForm

How a stage that is a product is a tile kernel: with tiles of `tm` rows and
`tn` columns, and with the `K` columns of the weights in parts of `Kp`.
"""
struct DenseForm
    tm::Int
    tn::Int
    Kp::Int
end

dense_template(form::DenseForm, K::Int) = form.Kp == K ? fused_columns! : fused_columns_parts!

# The form that stages take instead of the one that is chosen for them: for
# measuring one against another.
const DENSE_FORM = Base.ScopedValues.ScopedValue{Union{Nothing, DenseForm}}(nothing)

# The most elements of a tile of weights: two of them are on a core's stream
# at a time.
const WEIGHT_TILE_ELEMENTS = 8256

# The columns of a part of weights of `K` columns in tiles of `tm` rows: all
# of them if a core holds such a tile, or the largest divisor of `K` that it
# holds; `nothing` if that is less than a vector of columns.
function part_columns(tm::Int, K::Int)
    most = WEIGHT_TILE_ELEMENTS ÷ tm
    K <= most && return K
    Kp = maximum(d for d in 1:most if K % d == 0)
    return Kp >= 16 ? Kp : nothing
end

"""
    dense_forms(M, K, N, f, limit) -> Vector{DenseForm}

The forms the product of `M x K` and `K x N` with the function `f` can take as
a tile kernel, the one to prefer first: the first whose kernel compiles and
fits a core is taken (see [`fused_stages`](@ref)). A tile of `x` has at most
`limit` bytes.
"""
function dense_forms(M::Int, K::Int, N::Int, f, limit::Int)
    override = DENSE_FORM[]
    override === nothing || return DenseForm[override]
    forms = DenseForm[]
    # A function of whole columns has them in one tile.
    heights = has_reductions(f) ? (cld(column_rows(f), 16) * 16,) : filter(tm -> tm == 16 || tm < M + 16, (64, 32, 16))
    parts = Tuple{Int, Int}[(tm, Kp) for tm in heights for Kp in (part_columns(tm, K),) if Kp !== nothing]
    # Weights of a number of columns that has no such divisor are padded.
    isempty(parts) && (parts = Tuple{Int, Int}[(tm, (WEIGHT_TILE_ELEMENTS ÷ tm) ÷ 16 * 16) for tm in heights])
    for (tm, Kp) in parts
        # A grid point is a tile of columns: as many columns as leave one for
        # each core, and fewer where a core has no room for them.
        tn = NPUTile.dealt_columns(N)
        # A transfer of the host moves whole 32-bit words: columns of `x` of
        # an even number of elements.
        iseven(Kp) || continue
        while tn >= 1
            Kp * tn * sizeof(BFloat16) <= limit && push!(forms, DenseForm(tm, tn, Kp))
            tn ÷= 2
        end
    end
    return forms
end

# Whether the cores of one design have room for `kernels`: for their tiles,
# and for their code as far as a build has shown (see `code_overflows`).
function kernels_fit(kernels::TileKernel...)
    ids = Tuple(sort!(unique!(UInt[kernel.id for kernel in kernels])))
    return @lock TILE_KERNELS_LOCK get!(KERNELS_FIT, ids) do
        (code_overflows(kernels...) || collect(ids) in STACK_SHORTFALLS) && return false
        try
            kernels_design(unique(kernel_identity, TileKernel[kernels...]))
            true
        catch e
            e isa KernelError || rethrow()
            @debug "tile kernels that do not fit a core together" kernels = map(k -> k.f, kernels) exception = e
            false
        end
    end
end
const KERNELS_FIT = Dict{Any, Bool}()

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

"""
    fused_stages(ir, stage, limit = typemax(Int)) -> Union{Nothing, Vector{FusedStage}}

The `npu.stage` `stage` of `ir` as calls of tile kernels, one after the other,
or `nothing` if there are no tile kernels for it. Most stages are one call; a
function of columns of more rows than a tile of the product holds is a second
one, over the columns of what the first stores (see
[`fused_column_pass!`](@ref)). The tiles that a core loads on its own stream
have at most `limit` bytes: the smaller they are, the more kernels a design
has room for (see [`fused_launch`](@ref)).
"""
function fused_stages(ir::RegionIR.IR, stage::RegionIR.Op, limit::Int = typemax(Int))
    on_tiles() || return nothing
    info = stage_info(ir, stage)
    info.producer === :conv && return fused_convolution(ir, stage, info, limit)
    (info.producer === :matmul && isempty(info.more)) || return nothing
    info.operands == (BFloat16, BFloat16) || return nothing
    values = stage_values(ir, stage)
    type(v) = RegionIR.type(ir, v)
    all(v -> type(v) <: Arr{<:Any, 2}, (values.a, values.b, values.dest)) || return nothing
    all(v -> type(v) <: Union{Arr{BFloat16, 1}, Arr{BFloat16, 2}, BFloat16, Float32}, values.arguments) || return nothing
    f = info.fused
    template_applies(f) || return nothing
    M, K, N = info.size
    passes = Any[nothing]
    if column_rows(f) > TALL_ROWS
        # The columns are too long for a tile of the product: the cores that
        # compute it apply what the function does to single elements, and the
        # rest is a pass over the columns of that.
        info.out === Float32 || return nothing
        f, columns = try
            split_columns(f)
        catch e
            e isa ErrorException || rethrow()
            return nothing
        end
        passes = column_passes(columns, M, N, limit)
    end
    # An array is loaded in tiles, and a number is sent as a `Float32`.
    tile_type(v) = type(v) <: Arr ? TileArray{array_eltype(type(v)), type(v).parameters[2]} : Float32
    arrays = map(tile_type, (values.dest, values.a, values.b))
    arguments = map(tile_type, values.arguments)
    sizes = Dict{Any, Dims}(:dest => (M, N), :a => (M, K), :b => (K, N))
    for (q, v) in enumerate(values.arguments)
        type(v) <: Arr && (sizes[q] = type(v) <: Arr{<:Any, 1} ? (M,) : (M, 1))
    end
    for pass in passes, form in dense_forms(M, K, N, f, limit)
        Mp = cld(M, form.tm) * form.tm
        parts = cld(K, form.Kp)
        tiles = typeof(Constant((form.tm, form.tn, form.Kp, Mp)))
        argtypes = parts == 1 ? Tuple{arrays..., tiles, Type{info.out}, arguments...} :
            Tuple{arrays..., Int, tiles, Type{info.out}, arguments...}
        kernel = fused_kernel(dense_template(form, K), argtypes, f)
        (kernel !== nothing && kernels_fit(kernel)) || continue
        pass === nothing || kernels_fit(kernel, pass.kernel) || continue
        roles = Any[:dest, :a, :b]
        parts == 1 || push!(roles, RegionIR.Literal(parts))
        product = FusedStage(kernel, (cld(N, form.tn),), append!(roles, eachindex(values.arguments)), sizes)
        return pass === nothing ? FusedStage[product] : FusedStage[product, pass]
    end
    return nothing
end

# The stage `stage` of `ir` that is a convolution, whose `info` is given, as a
# call of a tile kernel: see `fused_stages`. A core takes as many images at a
# time as it has room for, of the numbers that the batch is padded least for.
function fused_convolution(ir::RegionIR.IR, stage::RegionIR.Op, info::StageInfo, limit::Int)
    N, C = info.size[1][4], info.size[2][4]
    # The images of the batch as a launch pads it: whole tiles, and four grid points.
    batch(G) = max(cld(N, G), 4) * G
    for G in sort!(collect(CONV_IMAGES); by = G -> (batch(G), -G))
        packed = conv_kernel(info, G)
        g = conv_geometry(packed)
        max(G * g.input * sizeof(BFloat16), G * g.output * sizeof(info.out)) <= limit || continue
        argtypes = Tuple{TileArray{info.out, 4}, TileArray{BFloat16, 2}, TileArray{BFloat16, 4}, typeof(Constant(packed))}
        kernel = fused_kernel(fused_conv!, argtypes, info.fused)
        (kernel !== nothing && kernels_fit(kernel)) || continue
        sizes = Dict{Any, Dims}(:dest => (g.PW, g.PH, C, N), :weights => (16, weight_columns(packed)), :a => info.size[1])
        return FusedStage[FusedStage(kernel, (cld(N, G),), Any[:dest, :weights, :a], sizes, packed)]
    end
    return nothing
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
    tn = NPUTile.dealt_columns(N)
    while tn >= 1
        kernel = fused_kernel(fused_column_pass!, Tuple{TileArray{Float32, 2}, typeof(Constant((Mp, tn)))}, f)
        if Mp * tn * sizeof(Float32) <= limit && kernel !== nothing && kernels_fit(kernel)
            push!(passes, FusedStage(kernel, (cld(N, tn),), Any[:dest], Dict{Any, Dims}(:dest => (M, N))))
        end
        tn ÷= 2
    end
    return passes
end

# The value of `values` (see `stage_values`) that has `role` in a stage.
role_value(values, role::Symbol) = getproperty(values, role)
role_value(values, role::Int) = values.arguments[role]
role_value(values, role::RegionIR.Literal) = role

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
after them the arrays of what is `packed`.
"""
struct TileRun
    stages::Vector{TileStage}
    floats::Vector{Int}
    packed::Vector{PackedWeights}
end

"""
    read_launch(ir, ops, arrays, numbers) -> TileRun

The `nputile.stage`s `ops` of `ir` as the stages of a launch whose arrays and
numbers are `arrays` and `numbers`, positions among those of the run.
"""
function read_launch(ir::RegionIR.IR, ops::Vector{RegionIR.Op}, arrays::Vector{Int}, numbers::Vector{Int})
    is_array(v) = v isa RegionIR.Value && RegionIR.type(ir, v) <: Arr
    # The numbers of a run are the arguments of its IR after the arrays.
    count = Base.count(a -> RegionIR.type(ir, a) <: Arr, RegionIR.arguments(ir, RegionIR.ROOT))
    array(v) = findfirst(==(array_position(ir, v)), arrays)::Int
    number(v) = findfirst(==(array_position(ir, v) - count), numbers)::Int
    run = TileRun(TileStage[], Int[], PackedWeights[])
    function place(v)
        packing = RegionIR.defining_op(ir, v)
        (packing !== nothing && RegionIR.kind(ir, packing) == k"npu.conv_weights") || return array(v)
        w, arguments... = RegionIR.operands(ir, packing)
        attributes = RegionIR.attributes(ir, packing)
        given = Int[is_array(a) ? array(a) : -number(a) for a in arguments]
        push!(run.packed, PackedWeights(attributes.kernel, attributes.flipped, array(w), given))
        return length(arrays) + length(run.packed)
    end
    for op in ops
        attributes = RegionIR.attributes(ir, op)
        operands = collect(Any, RegionIR.operands(ir, op))
        given = operands[1:attributes.arguments]
        grid = Dims(constant_operand(ir, o)::Int for o in operands[(attributes.arguments + 1):(attributes.arguments + attributes.axes)])
        integers = Int[constant_operand(ir, v)::Int for v in given if !(v isa RegionIR.Value)]
        push!(run.stages, TileStage(kernel_of(attributes.kernel::UInt), grid, integers, Int[place(v) for v in given if is_array(v)]))
        append!(run.floats, Int[number(v) for v in given if v isa RegionIR.Value && !is_array(v)])
    end
    return run
end

# --- the launches of tile kernels --------------------------------------------------------------

# The most bytes of the tiles on a core's own stream that the stages of a
# launch are made for, from the first choice on.
const OWN_TILE_LIMITS = (typemax(Int), 4096, 2048, 1024, 512)

"""
    fused_launch(ir, members, infos) -> Union{Nothing, Vector{Vector{FusedStage}}}

The stages `members` of `ir`, whose localized `infos` are given, as the calls
of tile kernels of one launch, stage by stage; `nothing` if they are not one
launch of tile kernels. They are if each is calls of tile kernels (see
[`fused_stages`](@ref)), a launch has a host buffer for each of their arrays
(see `arrays_share`), and the cores of one design have room for the kernels:
where they have not, the stages are made with smaller tiles.
"""
function fused_launch(ir::RegionIR.IR, members::Vector{RegionIR.Op}, infos::Vector{StageInfo})
    for limit in OWN_TILE_LIMITS
        calls = [fused_stages(ir, s, limit) for s in members]
        any(isnothing, calls) && return nothing
        calls = Vector{FusedStage}[calls...]
        arrays_share(infos, calls) || return nothing
        kernels = TileKernel[call.kernel for stage in calls for call in stage]
        kernels_fit(kernels...) && return calls
        # Smaller tiles make room for tiles, not for code.
        code_overflows(kernels...) && return nothing
    end
    return nothing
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
        for (q, b) in zip((s.arrays..., s.arguments...), (s.buffers..., s.argument_buffers...))
            q > 0 && push!(get!(() -> Set{Int}(), on_buffer, b), q)
        end
        foreach(call -> union!(padded, Int[array(role) for role in call.padded]), stage)
        # What the host packs before the launch is none of what the launch stores.
        if any(call -> call.packed !== nothing, stage)
            packed = Int[b for (q, b) in zip((s.arrays[2], s.arguments...), (s.buffers[2], s.argument_buffers...)) if q > 0]
            isdisjoint(packed, stored) || return false
        end
        push!(stored, s.buffers[3])
    end
    packs = count(call -> call.packed !== nothing, Iterators.flatten(calls))
    sum(length, values(on_buffer); init = 0) + packs < TILE_BUFFERS || return false
    return all(arrays -> length(arrays) == 1 || isdisjoint(arrays, padded), values(on_buffer))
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

# The plan of the launch `run` on `arrays`, or `nothing` if its kernels
# turned out not to fit a core, by their code or by the stack it needs: the
# stages are not this launch after all, which `kernels_fit` says from then on.
function tile_plan(run::TileRun, arrays::Vector{NPUArray})
    stages = run.stages
    key = (
        :tiles, map(s -> kernel_identity(s.kernel), stages), map(s -> s.grid, stages), map(s -> s.arrays, stages),
        map(size, arrays), map(eltype, arrays), map(p -> p.kernel, run.packed),
    )
    return once!(PLANS, key; keep = !isnothing) do
        kernels = unique(kernel_identity, TileKernel[s.kernel for s in stages])
        design = try
            built_tile_design(kernels)
        catch e
            # One kernel that is too much code is an error: there is nothing to split.
            ((e isa ProgramOverflow && length(kernels) > 1) || e isa StackShortfall) || rethrow()
            @debug "IRON: these tile kernels do not fit a core, so their stages are made again" exception = e
            @lock TILE_KERNELS_LOCK begin
                push!(e isa ProgramOverflow ? PROGRAM_OVERFLOWS : STACK_SHORTFALLS, sort!(map(kernel_identity, kernels)))
                empty!(KERNELS_FIT)
            end
            return nothing
        end
        packed = NPUArray[fill!(NPUArray{BFloat16}(undef, 16, weight_columns(p.kernel)), zero(BFloat16)) for p in run.packed]
        TilePlan(ReentrantLock(), new_launch(stages, NPUArray[arrays; packed], design), packed)
    end
end

# Pack the weights of the launch `run` into the arrays `packed` of its plan,
# from the `arrays` and the `numbers` of the launch.
function pack_weights!(packed::Vector{NPUArray}, run::TileRun, arrays::Vector{NPUArray}, numbers::Vector{Any})
    for (p, columns) in zip(run.packed, packed)
        w = arrays[p.w]
        _bo_sync_from_device(w.bo)
        values = map(p.arguments) do q
            q < 0 && return numbers[-q]
            _bo_sync_from_device(arrays[q].bo)
            arrays[q].data
        end
        pack_conv_weights!(columns.data, w.data, values, p.kernel; p.flipped)
        _bo_sync_to_device(columns.bo)
    end
    return nothing
end
