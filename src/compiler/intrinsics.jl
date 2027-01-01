# Lowerings of the device intrinsics: one `emit_intrinsic!` method per intrinsic
# declared with `@intrinsic`.

"""
    emit_intrinsic!(kc, block, T, f, ops) -> Union{IR.Value, Nothing}

Emit the MLIR for a call of intrinsic `f` into `block` and return the value the
call yields, or `nothing` if it yields none. `T` is the inferred result type.
Arguments in `ops` are RegionIR values or Julia constants. A type has no MLIR value.
"""
function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, @nospecialize(f), ops)
    return error("IRON: intrinsic $f has no lowering; define `emit_intrinsic!` for `typeof($f)`")
end

function push_result!(block::IR.Block, op::IR.Operation)
    push!(block, op)
    return IR.result(op, 1)
end

# A microfloat is stored as bytes: `arith.extf` and `arith.truncf` do not apply to
# it. The one conversion it has, 32 lanes of it decoded to `BFloat16`, never
# reaches a conversion op.
function reject_microfloat(types...)
    for T in types
        format = microfloat_format(T)
        format === nothing && continue
        check_bf16_subset(format)
        kernel_error(
            "$(latest_string(T)) is stored as bytes, and its only conversion is from a \
            `Vec{$DECODE_LANES}` of it to a `Vec{$DECODE_LANES}` of BFloat16, which \
            decodes it. It has no scalar conversion, and nothing converts to it"
        )
    end
    return nothing
end

# The vector unit has no lanes of `Float16`, and `aiecc` takes them for `BFloat16`
# without a word. Loading, storing and moving them is right; computing is not.
function reject_float16(does, types...)
    any(T -> eltype(T) === Float16, types) || return nothing
    V = first(T for T in types if eltype(T) === Float16)
    kernel_error(
        "$does not compile for $(latest_string(V)): the vector unit computes with lanes of \
        BFloat16 and Float32, and has none of Float16. Use one of those two types"
    )
end

# --- scalar conversion --------------------------------------------------------

# `arith.extf` widens and `arith.truncf` narrows; MLIR has no single float cast, and
# each rejects the other's direction. The direction is decided from the Julia
# types, which are at hand.
function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(convert_float), ops)
    # The target is the second argument, a type rather than a value, so it is read
    # off the inferred result type instead of the operand list.
    source = lookup!(kc, block, ops[1])
    from, to = value_type(kc, ops[1]), T
    reject_microfloat(from, to)
    from === to && return source
    builder = bitwidth(to) > bitwidth(from) ? arith.extf : arith.truncf
    return push_result!(block, builder(source; out = mlir_type(kc.ctx, to), location = loc(kc.ctx)))
end

# --- object FIFO locks --------------------------------------------------------

# The FIFO is identified by the type of the handle, so there is no MLIR value to
# look up for the operand.
function fifo_handle(kc, f, op)
    handle = value_type(kc, op)
    (handle <: FifoHandle && isconcretetype(handle)) ||
        kernel_error("$f needs a FIFO handle known at compile time, got $handle")
    return handle
end

# The name of the FIFO a handle is an end of: that of the endpoint at its
# position among those of the worker being compiled.
function fifo_name(kc::KernelContext, @nospecialize(handle))
    position = fifo_position(handle)
    position in eachindex(kc.fifos) || kernel_error(
        "a core program uses the FIFO handle of endpoint $position, and its \
        worker has $(length(kc.fifos)) endpoints"
    )
    return kc.fifos[position]
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(acquire!), ops)
    handle = fifo_handle(kc, acquire!, ops[1])
    type = memref_type(kc.ctx, tiletype(handle))
    return push_result!(
        block, objectfifo_acquire_op(kc.ctx, kc.core, fifo_name(kc, handle), fifo_port(handle), type)
    )
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(release!), ops)
    handle = fifo_handle(kc, release!, ops[1])
    push!(block, objectfifo_release_op(kc.ctx, kc.core, fifo_name(kc, handle), fifo_port(handle), 1))
    return nothing
end

# --- vector unit --------------------------------------------------------------

# The vector unit rounds the address of an access down to a multiple of its width
# (at most one 512-bit register) instead of faulting.
# The core compiler takes apart a `vload` or `vstore!` that it cannot tell to be
# aligned, so a misaligned subscript that the core computes is right, and slow.
# Subscripts that are literals are checked here, also against the end of the tile:
# nothing stops a computed one that runs past it from touching the buffer next to it.
function check_vector_alignment(@nospecialize(tile), @nospecialize(V), indices)
    (tile <: Tile && all(i -> i isa Integer, indices)) || return nothing
    dims = size(tile)
    length(indices) == length(dims) || return nothing   # reported by `subscripts!`
    offset = 0
    for d in length(dims):-1:1
        offset = offset * dims[d] + (Int(indices[d]) - 1)
    end
    0 <= offset && offset + lanes(V) <= length(tile) || kernel_error(
        "vector access of $(latest_string(V)) at subscript $(Tuple(Int.(indices))) of a $tile \
        covers elements $(offset + 1) to $(offset + lanes(V)), outside the tile's \
        $(length(tile))"
    )
    align = min(lanes(V), 512 ÷ bitwidth(eltype(V)))
    offset % align == 0 || kernel_error(
        "vector access of $(latest_string(V)) at subscript $(Tuple(Int.(indices))) of a $tile \
        starts at element offset $offset, which is not a multiple of $align; the \
        hardware would round the address down"
    )
    return nothing
end

# A call that only some of the ways through a kernel reach. If all of them do, the kernel
# always throws (see `throwing_call`).
emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(kernel_problem), ops) = kernel_error(only(ops))

# --- views of tiles -----------------------------------------------------------

# The sizes and strides of the memref of a tile of type `T`, outermost dimension first.
view_shape(@nospecialize(T::Type{<:Tile})) =
    reverse(Int[size(T)...]), reverse(cumprod(Int[1; collect(Int, size(T))[1:(end - 1)]]))

# The memref type of a tile of type `T` that starts `offset` elements into a
# buffer: contiguous where it starts with it, and strided, with the strides of
# its own dimensions, from an offset that is not zero. `offset` is `nothing`
# where it is known at run time only.
function view_type(ctx::IR.Context, @nospecialize(T::Type{<:Tile}), offset::Union{Int, Nothing})
    offset === 0 && return memref_type(ctx, T)
    dims, strides = view_shape(T)
    return parse(
        IR.Type,
        "memref<$(join(dims, "x"))x$(mlir_eltype(ctx, eltype(T))), \
        strided<[$(join(strides, ", "))], offset: $(something(offset, "?"))>>";
        context = ctx,
    )
end

"""
    emit_view!(kc, block, T, source, offset) -> IR.Value

The MLIR value of the tile of type `T` that starts `offset` elements, an `Int`
or an MLIR value of type `index`, into the tile `source`. It is made from the
buffer `source` is in, with the offsets added up (see `CoreContext`).
"""
function emit_view!(kc::KernelContext, block::IR.Block, @nospecialize(T::Type{<:Tile}), source::IR.Value, offset)
    ctx = kc.ctx
    in_core(kc) || throw(KernelError("a view of a tile is compiled in the core of a design only"))
    base, before = view_base(kc, source)
    total = if before isa Int && offset isa Int
        before + offset
    elseif before === 0
        offset
    elseif offset === 0
        before
    else
        a = before isa Int ? lookup!(kc, block, before) : before
        b = offset isa Int ? lookup!(kc, block, offset) : offset
        push_result!(block, arith.addi(a, b; result = IR.type(a), location = loc(ctx)))
    end
    dims, strides = view_shape(T)
    i64s(v) = IR.Attribute(API.mlirDenseI64ArrayGet(ctx, length(v), collect(Int64, v)))
    i32s(v) = IR.Attribute(API.mlirDenseI32ArrayGet(ctx, length(v), collect(Int32, v)))
    static = total isa Int
    op = create_op(
        "memref.reinterpret_cast", loc(ctx);
        operands = static ? IR.Value[base] : IR.Value[base, total],
        results = IR.Type[view_type(ctx, T, static ? total : nothing)],
        properties = [
            # An offset that is an operand is marked by the smallest `Int64`.
            "static_offsets" => i64s([static ? total : typemin(Int64)]),
            "static_sizes" => i64s(dims), "static_strides" => i64s(strides),
            "operandSegmentSizes" => i32s([1, static ? 0 : 1, 0, 0]),
        ],
    )
    push!(block, op)
    view = IR.result(op, 1)
    kc.core.views[view] = (base, total)
    return view
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(tile_view), ops)
    S = value_type(kc, ops[1])
    (T isa DataType && S isa DataType) || throw(KernelError("a view of a $S as a $T: both are tiles of constant sizes"))
    source, offset = lookup!(kc, block, ops[1]), ops[2]
    if offset isa Integer
        0 <= offset && offset + length(T) <= length(S) || throw(
            KernelError("a view of $(length(T)) elements from element $offset on does not lie within a tile of $(length(S))")
        )
        return emit_view!(kc, block, T, source, Int(offset))
    end
    return emit_view!(kc, block, T, source, lookup!(kc, block, offset))
end

# --- cursors ------------------------------------------------------------------

function pointer_type(ctx::IR.Context)
    IR.get_or_load_dialect!("llvm"; context = ctx)
    return parse(IR.Type, "!llvm.ptr"; context = ctx)
end

# The functions here that take `add!` give it the operations they make: it puts one into the
# code and returns its result.

# The `index` `n` as the 64-bit integer that pointers are computed with.
as_i64!(add!, ctx::IR.Context, n::IR.Value, at) =
    add!(arith.index_cast(n; out = parse(IR.Type, "i64"; context = ctx), location = at))

# The pointer to the start of the buffer that the tile `tile` is in, made of its address as an
# integer, which LLVM drops again.
function buffer_pointer!(add!, ctx::IR.Context, tile::IR.Value, at)
    address = add!(memref.extract_aligned_pointer_as_index(tile; aligned_pointer = IR.IndexType(; context = ctx), location = at))
    return add!(create_op("llvm.inttoptr", at; operands = IR.Value[as_i64!(add!, ctx, address, at)], results = IR.Type[pointer_type(ctx)]))
end

# The pointer `n` elements of `T` after `p`. A constant is part of the operation, which is
# what makes a load and the step after it one instruction.
function pointer_step!(kc::KernelContext, block::IR.Block, p::IR.Value, n, ::Type{T}) where {T}
    ctx = kc.ctx
    constant = n isa Integer
    index = constant ? Int32(n * Base.aligned_sizeof(T)) : STEP_OPERAND
    operands = constant ? IR.Value[p] : IR.Value[p, as_i64!(op -> push_result!(block, op), ctx, n isa IR.Value ? n : lookup!(kc, block, n), loc(ctx))]
    return push_result!(block, pointer_step_op(ctx, operands, index, constant ? "i8" : "i$(8 * Base.aligned_sizeof(T))"))
end

# What stands for an operand among the constant steps of a `llvm.getelementptr`.
const STEP_OPERAND = typemin(Int32)

# `operands` are the pointer and, if `index` is `STEP_OPERAND`, the number of elements to step.
pointer_step_op(ctx::IR.Context, operands::Vector{IR.Value}, index::Int32, element::String) = create_op(
    "llvm.getelementptr", loc(ctx); operands, results = IR.Type[pointer_type(ctx)],
    properties = [
        "rawConstantIndices" => parse(IR.Attribute, "array<i32: $index>"; context = ctx),
        "elem_type" => parse(IR.Attribute, element; context = ctx),
    ],
)

# The bytes that the address of an access to lanes of `type` is a multiple of.
lane_alignment(type::IR.Type) = min(64, prod(size(type)) * something(element_bytes(type), 1))

# The bytes of an element of the vectors `type`, or `nothing` for one that is not whole bytes or
# of a type that is none of MLIR's own.
function element_bytes(type::IR.Type)
    element = eltype(type)
    bits = API.mlirTypeIsAInteger(element) ? IR.bitwidth(element) :
        API.mlirTypeIsAFloat(element) ? API.mlirFloatTypeGetWidth(element) : 1
    return bits % 8 == 0 ? Int(bits ÷ 8) : nothing
end

# What loads and stores through pointers are emitted as. The MLIR of this process and the newer one of
# `aiecc` write `llvm.load` and `llvm.store` in two ways. Both read the generic form, which is how
# operations print that this process does not know.
const POINTER_LOAD, POINTER_STORE = "iron.load", "iron.store"

# The names that a module's text gives the operations that are emitted under names of our own.
const OPERATION_NAMES = (
    "\"$EXTERNAL_CALL\"" => "\"func.call\"", "\"$POINTER_LOAD\"" => "\"llvm.load\"", "\"$POINTER_STORE\"" => "\"llvm.store\"",
)

# A load and a store of the lanes of a vector at a pointer, which is a multiple of `alignment`
# bytes. Both say so. Where a load says nothing it promises the alignment of its type, 128 bytes
# for two registers. Where a store says nothing `aiecc` goes by the element, and takes the store
# of a vector of two halves apart into one of each element.
pointer_load(ctx::IR.Context, pointer::IR.Value, type::IR.Type, at, alignment::Int = lane_alignment(type)) = create_op(
    POINTER_LOAD, at; operands = IR.Value[pointer], results = IR.Type[type], properties = access_properties(ctx, alignment),
)
pointer_store(ctx::IR.Context, value::IR.Value, pointer::IR.Value, at, alignment::Int = lane_alignment(IR.type(value))) =
    create_op(POINTER_STORE, at; operands = IR.Value[value, pointer], properties = access_properties(ctx, alignment))
access_properties(ctx::IR.Context, alignment::Int) =
    [name => parse(IR.Attribute, "$n : i64"; context = ctx) for (name, n) in ("alignment" => alignment, "ordering" => 0)]

# The bytes that the address of an access to lanes of `type` at the cursor `pointer` is a multiple
# of: those of `lane_alignment`, or fewer where the place of the cursor is known and says so.
function cursor_alignment(kc::KernelContext, pointer::IR.Value, type::IR.Type)
    _, offset = in_core(kc) ? get(kc.core.views, pointer, (pointer, nothing)) : (pointer, nothing)
    return offset isa Int ? gcd(lane_alignment(type), offset * something(element_bytes(type), 1)) : lane_alignment(type)
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, C, ::typeof(cursor), ops)
    tile = lookup!(kc, block, ops[1])
    # The aligned pointer of a view is that of the buffer it is a view of.
    base, offset = view_base(kc, tile)
    start = buffer_pointer!(op -> push_result!(block, op), kc.ctx, tile, loc(kc.ctx))
    return cursor_at!(kc, block, cursor_at!(kc, block, start, (base, 0), offset, C), (base, offset), ops[2], C)
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, C, ::typeof(stepped), ops)
    pointer = lookup!(kc, block, ops[1])
    place = in_core(kc) ? get(kc.core.views, pointer, (pointer, nothing)) : (pointer, nothing)
    return cursor_at!(kc, block, pointer, place, ops[2], C)
end

# The cursor of type `C` that is `n` elements after `pointer`, whose place is `place`: its buffer and
# offset there. The core remembers the place of the new one if it is known (see `cursor_alignment`).
function cursor_at!(kc::KernelContext, block::IR.Block, pointer::IR.Value, (base, before), n, @nospecialize(C))
    n === 0 || (pointer = pointer_step!(kc, block, pointer, n, C.parameters[1]))
    in_core(kc) && before isa Int && n isa Integer && (kc.core.views[pointer] = (base, before + Int(n)))
    return pointer
end

# --- vector memory ------------------------------------------------------------

function emit_intrinsic!(kc::KernelContext, block::IR.Block, V, ::typeof(vload), ops)
    if value_type(kc, ops[2]) <: Cursor
        pointer, type = lookup!(kc, block, ops[2]), mlir_type(kc.ctx, V)
        return push_result!(block, pointer_load(kc.ctx, pointer, type, loc(kc.ctx), cursor_alignment(kc, pointer, type)))
    end
    # The first operand is the vector type, known from the result.
    tile = lookup!(kc, block, ops[2])
    check_vector_alignment(value_type(kc, ops[2]), V, @view ops[3:end])
    indices = subscripts!(kc, block, tile, @view ops[3:end])
    return push_result!(
        block, vector.load(tile, indices; result = mlir_type(kc.ctx, V), location = loc(kc.ctx))
    )
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vstore!), ops)
    value = lookup!(kc, block, ops[1])
    tile = lookup!(kc, block, ops[2])
    V, stored = value_type(kc, ops[1]), value_type(kc, ops[2])
    if stored <: Cursor
        push!(block, pointer_store(kc.ctx, value, tile, loc(kc.ctx), cursor_alignment(kc, tile, IR.type(value))))
        return nothing
    end
    mlir_type(kc.ctx, eltype(V)) == mlir_type(kc.ctx, eltype(stored)) || kernel_error(
        "`vstore!` of a $(latest_string(V)) into a tile of $(latest_string(eltype(stored))): convert the lanes first, as `Vec{$(lanes(V)), $(latest_string(eltype(stored)))}(v)` does"
    )
    check_vector_alignment(stored, V, @view ops[3:end])
    indices = subscripts!(kc, block, tile, @view ops[3:end])
    push!(block, vector.store(value, tile, indices; location = loc(kc.ctx)))
    return nothing
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vbroadcast), ops)
    source = lookup!(kc, block, ops[2])
    return push_result!(
        block,
        vector.broadcast(source; vector = mlir_type(kc.ctx, T), location = loc(kc.ctx)),
    )
end

# Element type first, value second, as with the scalar conversions.
emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vcast), ops) =
    emit_conversion!(kc, block, T, value_type(kc, ops[2]), lookup!(kc, block, ops[2]))

# The lanes of `source`, which are a `V`, as those of `T`.
function emit_conversion!(kc::KernelContext, block::IR.Block, @nospecialize(T), @nospecialize(V), source::IR.Value)
    from, to = eltype(V), eltype(T)
    reject_microfloat(from, to)
    from === to && return source
    reject_float16("a conversion of lanes does", V, T)
    if to <: Unsigned && from <: Unsigned && bitwidth(to) > bitwidth(from)
        # Widened as signed lanes, which then lose the bits of the sign: the core compiler has no
        # code for some of the lanes that `arith.extui` gives.
        wide = emit_conversion!(kc, block, Vec{lanes(T), signed(to)}, Vec{lanes(T), signed(from)}, source)
        type = mlir_type(kc.ctx, T)
        mask = push_result!(block, vector.broadcast(lookup!(kc, block, signed(to)(typemax(from))); vector = type, location = loc(kc.ctx)))
        return push_result!(block, arith.andi(wide, mask; result = type, location = loc(kc.ctx)))
    end
    if to <: Integer && from <: Integer && (to <: Signed) == (from <: Signed) && lanes(T) == 8 && 8 in (bitwidth(to), bitwidth(from))
        return convert_eight_lanes!(kc, block, T, V, source)
    end
    builder = if to <: Signed && from <: Signed
        bitwidth(to) > bitwidth(from) ? arith.extsi : arith.trunci
    elseif to <: Unsigned && from <: Unsigned
        arith.trunci
    elseif to <: AbstractFloat && from <: AbstractFloat
        bitwidth(to) > bitwidth(from) ? arith.extf : arith.truncf
    elseif to <: AbstractFloat && from <: Integer
        check_lane_conversion(V, T)
        from <: Signed ? arith.sitofp : arith.uitofp
    elseif to <: Integer && from <: AbstractFloat
        check_lane_conversion(V, T)
        to <: Signed ? arith.fptosi : arith.fptoui
    else
        kernel_error("unsupported vector conversion from $(latest_string(from)) to $(latest_string(to))")
    end
    return push_result!(
        block, builder(source; out = mlir_type(kc.ctx, T), location = loc(kc.ctx))
    )
end

# 8 lanes of integers of `V` as those of `T`, one of which has 8 bits: the core compiler converts no
# fewer than 16 of those, so the lanes twice are converted, and this is half of what that gives.
function convert_eight_lanes!(kc::KernelContext, block::IR.Block, @nospecialize(T), @nospecialize(V), source::IR.Value)
    from, to = eltype(V), eltype(T)
    twice = emit_lanes!(kc, block, Vec{16, from}, IR.Value[source, source], 0:15)
    if bitwidth(to) == 8
        narrowed = emit_conversion!(kc, block, Vec{16, to}, Vec{16, from}, twice)
        return emit_lanes!(kc, block, T, IR.Value[narrowed, narrowed], 0:7)
    end
    wide = emit_half!(kc, block, Vec{8, Int32}, emit_conversion!(kc, block, Vec{16, Int32}, Vec{16, from}, twice), 0)
    return emit_conversion!(kc, block, Vec{8, signed(to)}, Vec{8, Int32}, wide)
end

# Whether `value` is the constant zero of `Int32`.
is_zero_shift(kc::KernelContext, value::IR.Value) = IR.is_op_res(value) && IR.name(IR.op_owner(value)) == "arith.constant" &&
    IR.getattr(IR.op_owner(value), "value") == float_or_int_attr(kc.ctx, Int32(0))

# The operations in `block` and in the regions of these, each after those in it.
function nested_operations!(found::Vector{IR.Operation}, block::IR.Block)
    for op in block
        for region in op, inner in region
            nested_operations!(found, inner)
        end
        push!(found, op)
    end
    return found
end

# Integer lanes keep the low bits where a conversion has more, but in a core with a
# saturating `aievec.srs` the vector unit limits what it narrows, as the setting is one
# of the whole core. If `body`, the code of a core, has such an operation, conversions
# are made of numbers that the narrower type holds (see `narrow_low_bits!`).
function keep_low_bits!(ctx::IR.Context, body::IR.Block)
    ops = nested_operations!(IR.Operation[], body)
    any(op -> IR.name(op) == "aievec.srs" && IR.getattr(op, "saturate") !== nothing, ops) || return nothing
    for op in ops
        IR.name(op) == "arith.trunci" || continue
        type = IR.type(IR.result(op, 1))
        IR.isvector(type) || continue
        bits = Int(IR.bitwidth(eltype(type)))
        bits >= 8 && narrow_low_bits!(ctx, op, bits)
    end
    return nothing
end

# The operation that `new` makes, before `op`: its result.
before!(op::IR.Operation, new::IR.Operation) = (IR.insert_before!(IR.block(op), op, new); IR.result(new, 1))

# The low `bits` of what `op`, an `arith.trunci`, narrows, moved to where no limits apply and back:
# `(x & (2half - 1)) - half`, narrowed, plus `half`. The core compiler makes two shifts of
# extending the sign of the bits in place of that, which take several times as long.
function narrow_low_bits!(ctx::IR.Context, op::IR.Operation, bits::Int)
    source, result, at = IR.operand(op, 1), IR.result(op, 1), IR.location(op)
    wide, narrow = IR.type(source), IR.type(result)
    all_lanes(x::Int64, type) = before!(
        op, arith.constant(; value = parse(IR.Attribute, "dense<$x> : $type"; context = ctx), result = type, location = at)
    )
    half = Int64(1) << (bits - 1)
    low = before!(op, arith.andi(source, all_lanes(2half - 1, wide); result = wide, location = at))
    moved = before!(op, arith.subi(low, all_lanes(half, wide); result = wide, location = at))
    narrowed = before!(op, arith.trunci(moved; out = narrow, location = at))
    API.mlirValueReplaceAllUsesOfWith(result, before!(op, arith.addi(narrowed, all_lanes(-half, narrow); result = narrow, location = at)))
    IR.rmfromparent!(op)
    return nothing
end

# The conversions between float and integer lanes that compile and convert as the
# host does, as (float, integer, lanes). All but `Int16` to `BFloat16` go through
# the core's scalar conversions, one lane after another.
const LANE_CONVERSIONS = (
    (Float32, Int32, 16), (BFloat16, Int16, 16), (BFloat16, Int16, 32),
)

function check_lane_conversion(@nospecialize(from), @nospecialize(to))
    F, I = eltype(from) <: AbstractFloat ? (from, to) : (to, from)
    (eltype(F), eltype(I), lanes(F)) in LANE_CONVERSIONS && return nothing
    shapes = join(("$n lanes of $f and $i" for (f, i, n) in LANE_CONVERSIONS), ", ")
    kernel_error("cannot convert $(latest_string(from)) to $(latest_string(to)): float and integer lanes convert between $shapes")
end

only_parameter(::Val{x}) where {x} = x
function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vrejected), ops)
    message, args... = (value_type(kc, op).instance for op in ops[2:end])
    return kernel_error("$(message(T, map(only_parameter, args)...))")
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vsrs), ops)
    from, to = eltype(value_type(kc, ops[2])), eltype(T)
    (from <: Signed && to <: Signed) || kernel_error(
        "`vsrs` narrows signed integers, not $(latest_string(from)) to $(latest_string(to))"
    )
    ((from === Int32 && to in (Int8, Int16) && lanes(T) in (16, 32, 64)) || (from === Int64 && to in (Int16, Int32) && lanes(T) == 16)) || kernel_error(
        "`vsrs` does not compile from $(latest_string(value_type(kc, ops[2]))) to $(latest_string(T)): the vector \
        unit narrows 16, 32 or 64 lanes of Int32 to Int8 or Int16, and 16 lanes of Int64 \
        to Int16 or Int32"
    )
    # `saturate` marks an SRS that is only right if it saturates, and `aiecc`
    # turns saturation on in a core that has one. It also sets the rounding of
    # every core with an SRS to nearest with halves upwards, for all the core
    # rounds. A core without an SRS that shifts sets it back (see
    # `emit_core_body!`).
    shift = lookup!(kc, block, ops[3])
    (in_core(kc) && !is_zero_shift(kc, shift)) && (kc.core.shifts = true)
    return push_result!(
        block,
        create_op(
            "aievec.srs", loc(kc.ctx);
            operands = IR.Value[lookup!(kc, block, ops[2]), shift],
            results = IR.Type[mlir_type(kc.ctx, T)],
            attributes = [IR.NamedAttribute("saturate", IR.Attribute(API.mlirUnitAttrGet(kc.ctx)))],
        ),
    )
end

# A reduction of a vector's lanes to a scalar is a `vector.reduction`. The vector
# unit's largest lane is the signed one, whatever the reduction says: of unsigned
# lanes it is taken with their top bits flipped, which orders them as signed
# integers, and the bit is flipped back in the result.
for (f, float_kind, int_kind) in ((:vreduce_add, "add", "add"), (:vreduce_max, "maximumf", "maxsi"))
    @eval function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof($f), ops)
        reject_float16("a reduction of lanes does", value_type(kc, ops[1]))
        source = lookup!(kc, block, ops[1])
        flip = T <: Unsigned && $(f === :vreduce_max)
        if flip
            top = lookup!(kc, block, typemin(signed(T)))
            tops = push_result!(block, vector.broadcast(top; vector = IR.type(source), location = loc(kc.ctx)))
            source = push_result!(block, arith.xori(source, tops; result = IR.type(source), location = loc(kc.ctx)))
        end
        kind = T <: AbstractFloat ? $float_kind : $int_kind
        result = push_result!(
            block,
            vector.reduction(
                source; dest = mlir_type(kc.ctx, T),
                kind = parse(IR.Attribute, "#vector.kind<$kind>"; context = kc.ctx), location = loc(kc.ctx),
            ),
        )
        flip || return result
        return push_result!(block, arith.xori(result, top; result = mlir_type(kc.ctx, T), location = loc(kc.ctx)))
    end
end

# The core compiler would call a routine for each product of 64-bit lanes.
function check_product(@nospecialize(V))
    eltype(V) <: Integer && bitwidth(eltype(V)) == 64 && kernel_error(
        "`*` and `muladd` do not compile for $(latest_string(V)): the vector unit multiplies \
        lanes of at most 32 bits. A number like `2` makes lanes 64 bits wide; write `Int32(2)`"
    )
    return nothing
end

# Elementwise vector arithmetic is `arith` over a vector type, not a separate
# dialect: `arith.mulf %a, %b : vector<8xf32>` is what convert-vector-to-aievec
# turns into an `aievec.mul_elem`.
for (f, name, float_op, int_op, unsigned_op) in (
        (:vadd, "+", :(arith.addf), :(arith.addi), :(arith.addi)),
        (:vsub, "-", :(arith.subf), :(arith.subi), :(arith.subi)),
        (:vmul, "*", :(arith.mulf), :(arith.muli), :(arith.muli)),
        (:vdiv, "/", :(arith.divf), :(arith.divsi), :(arith.divui)),
        (:vmax, "max", :(arith.maximumf), :(arith.maxsi), :(arith.maxui)),
        (:vmin, "min", :(arith.minimumf), :(arith.minsi), :(arith.minui)),
    )
    @eval function emit_intrinsic!(kc::KernelContext, block::IR.Block, R, ::typeof($f), ops)
        T = eltype(R)
        reject_float16($("`$name` of lanes does"), R)
        (T === UInt8 && $(f in (:vmax, :vmin))) && kernel_error(
            "`max` and `min` do not compile for $(latest_string(R)): 8-bit lanes compare \
            as signed only"
        )
        $(f in (:vmax, :vmin)) && check_unsigned_order("`max` and `min` do", R)
        (T <: Integer && $(f === :vdiv)) && kernel_error(
            "`/` does not compile for $(latest_string(R)): the vector unit has no \
            integer division"
        )
        ($(f in (:vmax, :vmin)) && T <: Integer && bitwidth(T) == 32 && lanes(R) == 64) && kernel_error(
            "`max` and `min` do not compile for $(latest_string(R)): of 32 bits, 16 lanes compare"
        )
        $(f === :vmul) && check_product(R)
        builder = T <: AbstractFloat ? $float_op : T <: Unsigned ? $unsigned_op : $int_op
        a, b = (lookup!(kc, block, o) for o in ops)
        result = mlir_type(kc.ctx, R)
        return push_result!(block, builder(a, b; result, location = loc(kc.ctx)))
    end
end

# `aievec.shift` concatenates its operands and shifts by a byte count. It is emitted
# directly: the equivalent `vector.shuffle` lowers to one extract and one insert
# per lane.
function emit_intrinsic!(kc::KernelContext, block::IR.Block, V, ::typeof(vwindow), ops)
    r = ops[3]
    r isa Integer || kernel_error("vwindow needs a literal offset, got $(repr(r))")
    0 <= r <= lanes(V) || kernel_error("vwindow offset $r is outside 0:$(lanes(V))")
    bytes = lookup!(kc, block, Int32(r * (bitwidth(eltype(V)) ÷ 8)))
    return push_result!(
        block,
        create_op(
            "aievec.shift", loc(kc.ctx);
            operands = IR.Value[lookup!(kc, block, ops[1]), lookup!(kc, block, ops[2]), bytes],
            results = IR.Type[mlir_type(kc.ctx, V)],
        ),
    )
end

# The integer operations below are taken only with the lane widths and counts
# listed, as (bits, lanes); `nothing` stands for no restriction. Those are the
# shapes, of 8-, 16- and 32-bit lanes at 8 to 64 lanes, that are known to compile
# to instructions of the vector unit. Most of the others build as well and
# compute the right numbers, but nothing checks that they do so with vector
# instructions rather than lane by lane, so a kernel that has one is rejected.
# `>>` is a vector instruction for signed lanes that fill one register, and is
# taken for those only.
const FULL_REGISTERS = ((8, 64), (16, 32), (32, 16))
const INTEGER_VECTORS = (
    vshl = ("`<<`", FULL_REGISTERS),
    vshr = ("`>>`", FULL_REGISTERS),
    vand = ("`&`", ((8, 32), FULL_REGISTERS..., (16, 16), (16, 64), (32, 8), (32, 32))),
    vor = ("`|`", ((8, 32), FULL_REGISTERS..., (16, 16), (16, 64), (32, 8), (32, 32))),
    vxor = ("`xor`", nothing),
    vlt = ("`vlt`", ((16, 32), (16, 64), (32, 16))),
    vle = ("`vle`", ((16, 32), (16, 64), (32, 16))),
    veq = ("`veq`", ((16, 16), (16, 32), (16, 64), (32, 16), (32, 32))),
    vne = ("`vne`", ((16, 16), (16, 32), (16, 64), (32, 16), (32, 32))),
)

# Fail for an integer operation on vectors `V` that the vector unit has no
# instruction for.
function check_integer_vector(f::Symbol, @nospecialize(V))
    T, N = eltype(V), lanes(V)
    T <: Integer || return nothing
    name, supported = INTEGER_VECTORS[f]
    supported === nothing && return nothing
    shapes = join(("$n lanes of $b bits" for (b, n) in supported), ", ")
    (bitwidth(T), N) in supported ||
        kernel_error("$name does not compile for $(latest_string(V)): the vector unit has it for $shapes")
    return nothing
end

# Fail for an operation, named with its verb in `does`, that orders the lanes of
# vectors `V` as unsigned integers where the vector unit orders them as signed
# only.
function check_unsigned_order(does, @nospecialize(V))
    (eltype(V) === UInt16 && lanes(V) == 64) && kernel_error(
        "$does not compile for $(latest_string(V)): 64 lanes of 16 bits compare as signed only"
    )
    return nothing
end

# Fail for a comparison of float vectors `V` that the vector unit does not have:
# it compares `BFloat16` lanes only.
function check_float_compare(name, @nospecialize(V))
    T, N = eltype(V), lanes(V)
    T <: AbstractFloat || return nothing
    (T === BFloat16 && N in (16, 32)) || kernel_error(
        "`$name` does not compile for $(latest_string(V)): the vector unit compares 16 or 32 \
        lanes of BFloat16, and no other floats"
    )
    name === :vne && kernel_error(
        "`!=` does not compile for BFloat16 lanes, for which the vector unit gives \
        it as false of a NaN: select by `==`, with the two values the other way round"
    )
    return nothing
end

for (f, op) in (
        (:vand, :(arith.andi)), (:vor, :(arith.ori)), (:vxor, :(arith.xori)),
        (:vshl, :(arith.shli)),
    )
    @eval function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof($f), ops)
        check_integer_vector($(QuoteNode(f)), T)
        a, b = (lookup!(kc, block, o) for o in ops)
        return push_result!(
            block, $op(a, b; result = mlir_type(kc.ctx, T), location = loc(kc.ctx))
        )
    end
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, V, ::typeof(vshr), ops)
    eltype(V) <: Signed || kernel_error(
        "`>>` does not compile for $(latest_string(V)): the vector unit shifts signed lanes \
        right, and no others. A `<<` by a signed count that is known only when the core runs \
        has a `>>` for the negative ones: make its count unsigned, as `n % UInt32` does"
    )
    check_integer_vector(:vshr, V)
    a, b = (lookup!(kc, block, o) for o in ops)
    return push_result!(block, arith.shrsi(a, b; result = mlir_type(kc.ctx, V), location = loc(kc.ctx)))
end

# arith.cmpi predicates: 0 eq, 1 ne, 2 slt, 3 sle, 6 ult, 7 ule. arith.cmpf: 1 oeq,
# 4 olt, 5 ole, 13 une.
for (f, signed, unsigned, float) in ((:vlt, 2, 6, 4), (:vle, 3, 7, 5), (:veq, 0, 0, 1), (:vne, 1, 1, 13))
    @eval function emit_intrinsic!(kc::KernelContext, block::IR.Block, R, ::typeof($f), ops)
        T = eltype(value_type(kc, ops[1]))
        check_integer_vector($(QuoteNode(f)), value_type(kc, ops[1]))
        $(f in (:vlt, :vle)) && check_unsigned_order($("`$f` does"), value_type(kc, ops[1]))
        check_float_compare($(QuoteNode(f)), value_type(kc, ops[1]))
        a, b = (lookup!(kc, block, o) for o in ops)
        builder, predicate = T <: AbstractFloat ? (arith.cmpf, $float) :
            T <: Unsigned ? (arith.cmpi, $unsigned) : (arith.cmpi, $signed)
        return push_result!(
            block,
            builder(
                a, b; result = mlir_type(kc.ctx, R),
                predicate = IR.Attribute(predicate, IR.Type(Int64; context = kc.ctx)),
                location = loc(kc.ctx),
            ),
        )
    end
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vselect), ops)
    eltype(T) === Float32 && kernel_error(
        "`vselect` does not compile for $(T): select its bits, as \
        `Int32` lanes, with `vreinterpret`"
    )
    mask, a, b = (lookup!(kc, block, o) for o in ops)
    return push_result!(
        block, arith.select(mask, a, b; result = mlir_type(kc.ctx, T), location = loc(kc.ctx))
    )
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vreinterpret), ops)
    from, to = value_type(kc, ops[2]), T
    lanes(from) * bitwidth(eltype(from)) == lanes(to) * bitwidth(eltype(to)) ||
        kernel_error("vreinterpret needs vectors of equal size in bits, got $(latest_string(from)) and $(latest_string(to))")
    source = lookup!(kc, block, ops[2])
    out = mlir_type(kc.ctx, to)
    IR.type(source) == out && return source
    # `arith.bitcast` is lane by lane; regrouping the bits into other lanes is
    # `vector.bitcast`.
    lanes(from) == lanes(to) ||
        return push_result!(block, vector.bitcast(source; result = out, location = loc(kc.ctx)))
    return push_result!(block, arith.bitcast(source; out, location = loc(kc.ctx)))
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, V, ::typeof(vunpack_rejected), ops)
    T = value_type(kc, ops[2])
    K = value_type(kc, ops[3])
    k = K <: Val && !isempty(K.parameters) ? K.parameters[1] : "one that is not a literal"
    why = unpack_obstacle(T <: Tile ? packed_format(eltype(T)) : nothing, V, T, k)
    return kernel_error("cannot `vunpack` $(latest_string(V)) from a $(latest_string(T)): $(something(why, "unsupported"))")
end

# Whether `value` is a vector of `Float32` lanes that an `arith.extf` widened.
is_widened(value::IR.Value) = IR.is_op_res(value) && IR.name(IR.op_owner(value)) == "arith.extf"

# The three `BFloat16` limbs of the `Float32` vector `x`, each widened again: what
# `bf16_limbs3` gives.
function widened_limbs!(kc::KernelContext, block::IR.Block, x::IR.Value, N::Int)
    wide, narrow = mlir_type(kc.ctx, Vec{N, Float32}), mlir_type(kc.ctx, Vec{N, BFloat16})
    limbs = IR.Value[]
    for last in (false, false, true)
        limb = push_result!(block, arith.truncf(x; out = narrow, location = loc(kc.ctx)))
        push!(limbs, push_result!(block, arith.extf(limb; out = wide, location = loc(kc.ctx))))
        last || (x = push_result!(block, arith.subf(x, limbs[end]; result = wide, location = loc(kc.ctx))))
    end
    return limbs
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vfma), ops)
    reject_float16("`muladd` of lanes does", T)
    check_product(T)
    a, b, c = (lookup!(kc, block, o) for o in ops)
    result = mlir_type(kc.ctx, T)
    fma(x, y, acc) = push_result!(block, vector.fma(x, y, acc; result, location = loc(kc.ctx)))
    if eltype(T) === Float32 && !(is_widened(a) && is_widened(b))
        # The vector unit multiplies `BFloat16` lanes. Factors that are not two
        # of them widened are multiplied as `limbs_muladd` does it.
        x, y = widened_limbs!(kc, block, a, lanes(T)), widened_limbs!(kc, block, b, lanes(T))
        for (i, j) in ((1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1), (2, 3), (3, 2))
            c = fma(x[i], y[j], c)
        end
        return c
    end
    eltype(T) <: AbstractFloat && return fma(a, b, c)
    # vector.fma is floating-point only, so an integer multiply-accumulate is
    # spelled out. The two ops fuse again downstream.
    product = push_result!(block, arith.muli(a, b; result, location = loc(kc.ctx)))
    return push_result!(block, arith.addi(product, c; result, location = loc(kc.ctx)))
end

# --- negation, roots ------------------------------------------------------------

# `arith.negf` is the vector unit's negation of an accumulator for these float
# vectors, as (type, lanes). For any other it reaches the core compiler as a
# negation of a vector, which that cannot compile.
const NEGATED_VECTORS = ((Float32, 16), (BFloat16, 16), (BFloat16, 32))

function emit_intrinsic!(kc::KernelContext, block::IR.Block, V, ::typeof(vneg), ops)
    (eltype(V), lanes(V)) in NEGATED_VECTORS || kernel_error(
        "`-` does not compile for $(latest_string(V)): the vector unit negates 16 lanes of \
        Float32 and 16 or 32 lanes of BFloat16"
    )
    return push_result!(
        block, arith.negf(lookup!(kc, block, ops[1]); result = mlir_type(kc.ctx, V), location = loc(kc.ctx))
    )
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, V, ::typeof(vrsqrt), ops)
    V === Vec{16, Float32} || kernel_error(
        "`inverse_sqrt` does not compile for $(latest_string(V)): it is for 16 lanes of Float32"
    )
    return push_result!(
        block, math.rsqrt(lookup!(kc, block, ops[1]); result = mlir_type(kc.ctx, V), location = loc(kc.ctx))
    )
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vmatmul), ops)
    ctx = kc.ctx
    # Each operand takes its matrix shape for the multiply. That shape is the
    # transpose of the `Mat` (see `matrix_type`), so `a * b` over the storage is
    # the contraction `b' * a'`, which yields `(a * b)'`: the operands are swapped
    # and the result, cast back, is again a `Mat`.
    a, b, acc = map(ops) do o
        push_result!(
            block,
            vector.shape_cast(
                lookup!(kc, block, o);
                result = matrix_type(ctx, value_type(kc, o)), location = loc(ctx),
            ),
        )
    end
    product = push_result!(
        block,
        vector.contract(
            b, a, acc;
            result_0 = matrix_type(ctx, T),
            indexing_maps = parse(
                IR.Attribute,
                "[affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (k, j)>, " *
                    "affine_map<(i, j, k) -> (i, j)>]"; context = ctx,
            ),
            iterator_types = parse(
                IR.Attribute,
                "[#vector.iterator_type<parallel>, #vector.iterator_type<parallel>, " *
                    "#vector.iterator_type<reduction>]"; context = ctx,
            ),
            location = loc(ctx),
        ),
    )
    return push_result!(
        block,
        vector.shape_cast(product; result = mlir_type(ctx, T), location = loc(ctx)),
    )
end

# The `aievec.shuffle` mode that transposes a `Mat`. The op is emitted directly:
# `convert-vector-to-aievec` matches no `vector` op to it.
shuffle_transpose_mode(::Type{Mat{8, 8, Int8}}) = "t8_8x8"
shuffle_transpose_mode(::Type{M}) where {M <: Mat} =
    kernel_error("the vector unit has no transpose for $M; only Mat{8, 8, Int8} is supported")

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vtranspose), ops)
    mode = shuffle_transpose_mode(value_type(kc, ops[1]))
    return push_result!(
        block,
        create_op(
            "aievec.shuffle", loc(kc.ctx);
            operands = IR.Value[lookup!(kc, block, ops[1])],
            results = IR.Type[mlir_type(kc.ctx, T)],
            attributes = [
                IR.NamedAttribute("mode", parse(IR.Attribute, "#aievec<mode[$mode]>"; context = kc.ctx)),
            ],
        ),
    )
end

emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vjoined), ops) = push_result!(
    block,
    create_op("aievec.concat", loc(kc.ctx); operands = IR.Value[lookup!(kc, block, v) for v in ops], results = IR.Type[mlir_type(kc.ctx, T)]),
)
emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vhalf), ops) =
    emit_half!(kc, block, T, lookup!(kc, block, ops[1]), ops[2] === Val(1) ? 0 : 1)

# The first (`index = 0`) or the second half of `source`, a vector of 64 bytes, as a `T`.
emit_half!(kc::KernelContext, block::IR.Block, @nospecialize(T), source::IR.Value, index::Int) = push_result!(
    block, create_op(
        "aievec.ext", loc(kc.ctx);
        operands = IR.Value[source], results = IR.Type[mlir_type(kc.ctx, T)],
        attributes = [IR.NamedAttribute("index", parse(IR.Attribute, "$index : i8"; context = kc.ctx))],
    )
)

# The lanes `places`, from 0, of two vectors one after the other.
function emit_lanes!(kc::KernelContext, block::IR.Block, @nospecialize(T), operands::Vector{IR.Value}, places)
    mask = parse(IR.Attribute, "array<i64: $(join(places, ", "))>"; context = kc.ctx)
    return push_result!(
        block,
        create_op(
            "vector.shuffle", loc(kc.ctx);
            operands, results = IR.Type[mlir_type(kc.ctx, T)], attributes = [IR.NamedAttribute("mask", mask)],
        ),
    )
end
