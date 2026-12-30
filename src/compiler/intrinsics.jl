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

# --- cursors ------------------------------------------------------------------

function pointer_type(ctx::IR.Context)
    IR.get_or_load_dialect!("llvm"; context = ctx)
    return parse(IR.Type, "!llvm.ptr"; context = ctx)
end

# `n` as the 64-bit integer that pointers are computed with.
pointer_offset!(ctx::IR.Context, block::IR.Block, n::IR.Value) =
    push_result!(block, arith.index_cast(n; out = parse(IR.Type, "i64"; context = ctx), location = loc(ctx)))

# The pointer `n` elements of `T` after `p`. A constant is part of the operation, which is
# what makes a load and the step after it one instruction.
function pointer_step!(kc::KernelContext, block::IR.Block, p::IR.Value, n, ::Type{T}) where {T}
    ctx = kc.ctx
    constant = n isa Integer
    index = constant ? Int32(n * sizeof(T)) : STEP_OPERAND
    operands = constant ? IR.Value[p] : IR.Value[p, pointer_offset!(ctx, block, n isa IR.Value ? n : lookup!(kc, block, n))]
    return push_result!(block, pointer_step_op(ctx, operands, index, constant ? "i8" : "i$(8 * sizeof(T))"))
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

# A load and a store of the lanes of a vector at a pointer, which is a multiple of
# `lane_alignment`. Both say so. Where a load says nothing it promises the alignment of its
# type, 128 bytes for two registers. Where a store says nothing `aiecc` goes by the element,
# and takes the store of a vector of two halves apart into one of each element.
pointer_load(ctx::IR.Context, pointer::IR.Value, type::IR.Type, at) = create_op(
    "llvm.load", at; operands = IR.Value[pointer], results = IR.Type[type], properties = [stated_alignment(ctx, type)],
)
pointer_store(ctx::IR.Context, value::IR.Value, pointer::IR.Value, at) = create_op(
    "llvm.store", at; operands = IR.Value[value, pointer],
    properties = [stated_alignment(ctx, IR.type(value))],
)
stated_alignment(ctx::IR.Context, type::IR.Type) =
    "alignment" => parse(IR.Attribute, "$(lane_alignment(type)) : i64"; context = ctx)

function emit_intrinsic!(kc::KernelContext, block::IR.Block, C, ::typeof(cursor), ops)
    ctx = kc.ctx
    address = push_result!(
        block, memref.extract_aligned_pointer_as_index(
            lookup!(kc, block, ops[1]); aligned_pointer = IR.IndexType(; context = ctx), location = loc(ctx),
        )
    )
    start = push_result!(
        block, create_op("llvm.inttoptr", loc(ctx); operands = IR.Value[pointer_offset!(ctx, block, address)], results = IR.Type[pointer_type(ctx)])
    )
    # The aligned pointer of a view is that of the buffer it is a view of.
    _, offset = view_base(kc, lookup!(kc, block, ops[1]))
    offset === 0 || (start = pointer_step!(kc, block, start, offset, C.parameters[1]))
    return pointer_step!(kc, block, start, ops[2], C.parameters[1])
end

emit_intrinsic!(kc::KernelContext, block::IR.Block, C, ::typeof(stepped), ops) =
    pointer_step!(kc, block, lookup!(kc, block, ops[1]), ops[2], C.parameters[1])

# --- vector memory ------------------------------------------------------------

# A tile of `Bool` is kept as bytes, 1 for `true`: what is stored for a `Bool` or a mask, and
# what a load makes of it.
stored_mask(b::Bool) = b % Int8
stored_mask(mask::Vec{N, Bool}) where {N} = Vec{N, Int8}(mask_numbers(mask))
loaded_mask(b::Int8) = b != zero(b)
loaded_mask(bytes::Vec{N, Int8}) where {N} = is_one(Vec{N, mask_number(Val(N))}(bytes))
mask_bits(::Val{Vec{N, Bool}}, v::Vec) where {N} = loaded_mask(vreinterpret(Vec{N, Int8}, v))
mask_bits(::Val{V}, mask::Vec{N, Bool}) where {V, N} = vreinterpret(V, stored_mask(mask))

function emit_intrinsic!(kc::KernelContext, block::IR.Block, V, ::typeof(vload), ops)
    if value_type(kc, ops[2]) <: Cursor
        return push_result!(block, pointer_load(kc.ctx, lookup!(kc, block, ops[2]), mlir_type(kc.ctx, V), loc(kc.ctx)))
    end
    # The first operand is the vector type, known from the result.
    tile = lookup!(kc, block, ops[2])
    check_vector_alignment(value_type(kc, ops[2]), V, @view ops[3:end])
    indices = subscripts!(kc, block, tile, @view ops[3:end])
    M = eltype(V) === Bool ? Vec{lanes(V), Int8} : V
    value = push_result!(block, vector.load(tile, indices; result = mlir_type(kc.ctx, M), location = loc(kc.ctx)))
    return M === V ? value : emit_helper!(kc, block, loaded_mask, M => value)
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vstore!), ops)
    value = lookup!(kc, block, ops[1])
    tile = lookup!(kc, block, ops[2])
    V, stored = value_type(kc, ops[1]), value_type(kc, ops[2])
    if stored <: Cursor
        push!(block, pointer_store(kc.ctx, value, tile, loc(kc.ctx)))
        return nothing
    end
    mlir_type(kc.ctx, eltype(V)) == mlir_type(kc.ctx, eltype(stored)) || kernel_error(
        "`vstore!` of a $(latest_string(V)) into a tile of $(latest_string(eltype(stored))): convert the lanes first, as `Vec{$(lanes(V)), $(latest_string(eltype(stored)))}(v)` does"
    )
    check_vector_alignment(stored, V, @view ops[3:end])
    eltype(V) === Bool && (value = emit_helper!(kc, block, stored_mask, V => value))
    indices = subscripts!(kc, block, tile, @view ops[3:end])
    push!(block, vector.store(value, tile, indices; location = loc(kc.ctx)))
    return nothing
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vbroadcast), ops)
    source = lookup!(kc, block, ops[2])
    eltype(T) === Bool && return emit_helper!(kc, block, mask_of, Val(lanes(T)), Bool => source)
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
    # turns saturation on in a core that has one. It also makes a core with an
    # SRS that shifts round to nearest with halves upwards, for all the core rounds.
    shift = lookup!(kc, block, ops[3])
    # Without a shift nothing is rounded.
    is_zero_shift(kc, shift) || round_halves!(kc, :up)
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

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vups), ops)
    from, shift = value_type(kc, ops[2]), typeof(ops[3]).parameters[1]
    (T === Mat{8, 8, Int32} && from in (Mat{8, 8, Int8}, Mat{8, 8, Int16})) || kernel_error(
        "`vups` does not compile from $(latest_string(from)) to $(latest_string(T)): it widens blocks of 8x8 of Int8 or Int16 to Int32"
    )
    return push_result!(
        block,
        create_op(
            "aievec.ups", loc(kc.ctx);
            operands = IR.Value[lookup!(kc, block, ops[2])], results = IR.Type[mlir_type(kc.ctx, T)],
            attributes = [IR.NamedAttribute("shift", parse(IR.Attribute, "$shift : i8"; context = kc.ctx))],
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

# `c + x * y` of `BFloat16` lanes, added in `Float32` and rounded once. A core multiplies
# 32 lanes and adds them to an operand that it loads widened in every cycle.
function short_fma!(kc::KernelContext, block::IR.Block, R, x::IR.Value, y::IR.Value, c::IR.Value)
    wide = mlir_type(kc.ctx, Vec{lanes(R), Float32})
    x, y, c = (push_result!(block, arith.extf(v; out = wide, location = loc(kc.ctx))) for v in (x, y, c))
    sum = push_result!(block, vector.fma(x, y, c; result = wide, location = loc(kc.ctx)))
    return push_result!(block, arith.truncf(sum; out = mlir_type(kc.ctx, R), location = loc(kc.ctx)))
end
has_short_fma(R) = eltype(R) === BFloat16 && lanes(R) in (16, 32)

# `a + b`, or `a - b` for a `sign` of -1, as `short_fma!` of a product among the operands,
# or of one with one: the unit's adder gives the same bits, for 16 lanes every other cycle.
# A product that is added has to stay one operation with the sum, as mlir-aie makes one of
# `arith.mulf` and `arith.addf`: rounded first, it would give other bits.
function short_sum!(kc::KernelContext, block::IR.Block, R, a::IR.Value, b::IR.Value, sign::Int)
    is_product(v) = sign == 1 && IR.is_op_res(v) && IR.name(IR.op_owner(v)) == "arith.mulf"
    is_product(a) && ((a, b) = (b, a))
    is_product(b) && return short_fma!(kc, block, R, IR.operand(IR.op_owner(b), 1), IR.operand(IR.op_owner(b), 2), a)
    unit = push_result!(
        block, vector.broadcast(
            lookup!(kc, block, BFloat16(sign)); vector = mlir_type(kc.ctx, R), location = loc(kc.ctx)
        )
    )
    return short_fma!(kc, block, R, b, unit, a)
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
        $(f in (:vadd, :vsub)) && has_short_fma(R) && return short_sum!(kc, block, R, a, b, $(f === :vsub ? -1 : 1))
        result = mlir_type(kc.ctx, R)
        # The vector unit compares integers a register at a time. The core compiler would take the
        # lanes of a half or a quarter of one apart, so a register is compared that has them repeatedly.
        copies = 512 ÷ (lanes(R) * bitwidth(T))
        if $(f in (:vmax, :vmin)) && T <: Integer && copies in (2, 4)
            whole = mlir_type(kc.ctx, Vec{copies * lanes(R), T})
            filled(v) = push_result!(block, create_op("aievec.concat", loc(kc.ctx); operands = fill(v, copies), results = IR.Type[whole]))
            return emit_half!(kc, block, R, push_result!(block, builder(filled(a), filled(b); result = whole, location = loc(kc.ctx))), 0)
        end
        return push_result!(block, builder(a, b; result, location = loc(kc.ctx)))
    end
end

# `aievec.shift` concatenates its operands and shifts by a byte count. It is emitted
# directly: the equivalent `vector.shuffle` lowers to one extract and one insert
# per lane.
function emit_intrinsic!(kc::KernelContext, block::IR.Block, V, ::typeof(vwindow), ops)
    r, width = ops[3], sizeof(eltype(V))
    lanes(V) * width == 64 || kernel_error("`vwindow` takes lanes that fill a vector register, not a $(latest_string(V))")
    if r isa Integer
        0 <= r <= lanes(V) || kernel_error("vwindow offset $r is outside 0:$(lanes(V))")
        bytes = lookup!(kc, block, Int32(r * width))
    else
        count = push_result!(block, arith.index_cast(lookup!(kc, block, r); out = IR.Type(Int32; context = kc.ctx), location = loc(kc.ctx)))
        bytes = push_result!(block, arith.muli(count, lookup!(kc, block, Int32(width)); location = loc(kc.ctx)))
    end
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
    if eltype(from) !== eltype(to) && Bool in (eltype(from), eltype(to))
        # The bits of a mask are those of the bytes that it is kept as.
        return emit_helper!(kc, block, mask_bits, Val(to), from => source)
    end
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

# Whether `value` is a vector of `Float32` lanes that an `arith.extf` widened. `operations`
# in `src/tile/unroll.jl` finds the same before there is MLIR.
is_widened(value::IR.Value) = IR.is_op_res(value) && IR.name(IR.op_owner(value)) == "arith.extf"

# Whether `factor` is a number in all lanes that a `BFloat16` holds exactly, such as `3.0f0`.
function is_short_constant(ir::RegionIR.IR, factor)
    d = RegionIR.def(ir, factor)
    d isa RegionIR.ResultOf && called(ir, d.op) === vbroadcast || return false
    c = constant_operand(ir, RegionIR.operands(ir, d.op, :args)[2])
    return c isa Float32 && Float32(BFloat16(c)) === c
end

# The first `count` of the three `BFloat16` limbs of the `Float32` vector `x`, each widened again:
# what `bf16_limbs3` gives.
function widened_limbs!(kc::KernelContext, block::IR.Block, x::IR.Value, N::Int, count::Int)
    wide, narrow = mlir_type(kc.ctx, Vec{N, Float32}), mlir_type(kc.ctx, Vec{N, BFloat16})
    limbs = IR.Value[]
    for i in 1:count
        limb = push_result!(block, arith.truncf(x; out = narrow, location = loc(kc.ctx)))
        push!(limbs, push_result!(block, arith.extf(limb; out = wide, location = loc(kc.ctx))))
        i == count || (x = push_result!(block, arith.subf(x, limbs[end]; result = wide, location = loc(kc.ctx))))
    end
    return limbs
end

# `a` where it is an infinity or a NaN, and `b` in the other lanes.
function unless_finite!(kc::KernelContext, block::IR.Block, T, a::IR.Value, b::IR.Value)
    type = mlir_type(kc.ctx, Vec{lanes(T), Int32})
    bits(v) = push_result!(block, arith.bitcast(v; out = type, location = loc(kc.ctx)))
    exponent = push_result!(block, vector.broadcast(lookup!(kc, block, reinterpret(Int32, Inf32)); vector = type, location = loc(kc.ctx)))
    a, b = bits(a), bits(b)
    masked = push_result!(block, arith.andi(a, exponent; result = type, location = loc(kc.ctx)))
    mask = compare!(kc, block, arith.cmpi, 0, masked, exponent, Vec{lanes(T), Bool})
    result = push_result!(block, arith.select(mask, a, b; result = type, location = loc(kc.ctx)))
    return push_result!(block, arith.bitcast(result; out = mlir_type(kc.ctx, T), location = loc(kc.ctx)))
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vfma), ops)
    reject_float16("`muladd` of lanes does", T)
    check_product(T)
    a, b, c = (lookup!(kc, block, o) for o in ops)
    result = mlir_type(kc.ctx, T)
    fma(x, y, acc) = push_result!(block, vector.fma(x, y, acc; result, location = loc(kc.ctx)))
    if eltype(T) === Float32
        # The vector unit multiplies `BFloat16` lanes. A factor that is not one of them
        # widened is multiplied in limbs, as `limbs_muladd` does it: one if it is a number with no more.
        limbs(x, o) = is_widened(x) ? [x] : widened_limbs!(kc, block, x, lanes(T), is_short_constant(kc.ir, o) ? 1 : 3)
        x, y = limbs(a, ops[1]), limbs(b, ops[2])
        first_sum = sum = fma(x[1], y[1], c)
        for (i, j) in ((1, 2), (2, 1), (2, 2), (1, 3), (3, 1), (2, 3), (3, 2))
            i <= length(x) && j <= length(y) && (sum = fma(x[i], y[j], sum))
        end
        # The second limb of an infinity is a NaN. If the other factor has one limb, the first sum is the product there.
        # It is taken for a number only: for a widened factor the selection costs more than it is worth.
        one_split = (length(x) == 1) != (length(y) == 1)
        keeps_infinity = one_split && any(o -> is_short_constant(kc.ir, o), ops[1:2])
        return keeps_infinity ? unless_finite!(kc, block, T, first_sum, sum) : sum
    end
    has_short_fma(T) && return short_fma!(kc, block, T, a, b, c)
    eltype(T) <: AbstractFloat && return fma(a, b, c)
    # vector.fma is floating-point only, so an integer multiply-accumulate is
    # spelled out. The two ops fuse again downstream.
    product = push_result!(block, arith.muli(a, b; result, location = loc(kc.ctx)))
    return push_result!(block, arith.addi(product, c; result, location = loc(kc.ctx)))
end

# The approximations of `@fastmath` (`src/device/fastmath.jl`).
for (f, op) in ((:unit_tanh, "aievec.tanh"), (:unit_exp2, "aievec.exp2"))
    @eval emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof($f), ops) = push_result!(
        block,
        create_op($op, loc(kc.ctx); operands = IR.Value[lookup!(kc, block, ops[1])], results = IR.Type[mlir_type(kc.ctx, T)]),
    )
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

# The control word of a product of 8x8 blocks of `Int8` with sums of `Int32`, as `mul_8x8_8x8` of the
# compiler's `aie2p_vmult.h` has it.
const INT8_BLOCK_PRODUCT = Int32(776)

# A product that is added to nothing. No operation of `vector` or `aievec` stands for it, and the
# compiler keeps a register for the zeros of one that is added to zeros, so the compiler's own
# function for it is called by name.
function emit_block_product!(kc::KernelContext, block::IR.Block, T, a, b)
    ctx = kc.ctx
    type(s) = parse(IR.Type, s; context = ctx)
    words(o, W) = push_result!(
        block, vector.bitcast(
            push_result!(block, vector.shape_cast(lookup!(kc, block, o); result = type("vector<64xi8>"), location = loc(ctx)));
            result = type(W), location = loc(ctx),
        )
    )
    # In the order of `vector.contract` below.
    operands = IR.Value[words(b, "vector<16xi32>"), words(a, "vector<32xi16>"), lookup!(kc, block, INT8_BLOCK_PRODUCT)]
    product = external_call!(kc, block, "llvm.aie2p.I512.I512.ACC2048.mul.conf", operands, type("vector<32xi64>"))
    sums = push_result!(block, vector.bitcast(product; result = type("vector<64xi32>"), location = loc(ctx)))
    return push_result!(block, vector.shape_cast(sums; result = mlir_type(ctx, T), location = loc(ctx)))
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vmatmul), ops)
    length(ops) == 2 && return emit_block_product!(kc, block, T, ops...)
    ctx = kc.ctx
    A, B = value_type(kc, ops[1]), value_type(kc, ops[2])
    rounds_to_blocks(A) && kernel_error(
        "`vmatmul` and `muladd` do not multiply $(latest_string(A)) by $(latest_string(B)): for this shape the \
        vector unit rounds the factors to blocks of 8 numbers that share an exponent, \
        and the result is off by about 1%. Multiply a Mat{4, 8, BFloat16} by a \
        Mat{8, 4, BFloat16}, or use `muladd` of 16 lanes of Float32 widened from \
        BFloat16, which is faster; both multiply exactly"
    )
    # `aiecc` makes every core with a product of `BFloat16` round halves to even.
    eltype(A) <: AbstractFloat && round_halves!(kc, :even)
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

# Whether the vector unit rounds the factors of `a * b`, with `a` of type `A`, to
# blocks of 8 numbers that share an exponent (`bfp16ebs8`). It multiplies floats
# so where `a` is 8x8, whatever the columns of `b`, and exactly where `a` has 4 rows.
rounds_to_blocks(::Type{A}) where {A <: Mat} = size(A) == (8, 8) && eltype(A) <: AbstractFloat

# The `aievec.shuffle` mode that transposes a `Mat`: its columns are the rows of what
# the mode reads. The op is emitted directly: `convert-vector-to-aievec` matches no
# `vector` op to it.
function shuffle_transpose_mode(::Type{Mat{R, C, T}}) where {R, C, T}
    mode = Symbol("t", bitwidth(T), "_", C, "x", R)
    (mode in SHUFFLE_MODES && R * C * sizeof(T) == 64) ||
        kernel_error("the vector unit has no transpose for Mat{$R, $C, $T}; it has one for those of 64 bytes among `IRON.SHUFFLE_MODES`")
    return String(mode)
end

emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vtranspose), ops) =
    emit_shuffle!(kc, block, mlir_type(kc.ctx, T), IR.Value[lookup!(kc, block, ops[1])], shuffle_transpose_mode(value_type(kc, ops[1])))

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vshuffled), ops)
    mode = only(typeof(last(ops)).parameters)
    shape = shuffle_shape(mode)
    lanes(T) * sizeof(eltype(T)) == 64 || kernel_error("`vshuffled` takes vectors of 64 bytes, not $(latest_string(T))")
    shape.bits % bitwidth(eltype(T)) == 0 ||
        kernel_error("the shuffle mode `$mode` moves pieces of $(shape.bits) bits, which are no whole lanes of $(latest_string(T))")
    length(ops) - 1 == 1 + shape.two ||
        kernel_error("the shuffle mode `$mode` takes $(shape.two ? "two vectors" : "one vector"), not $(length(ops) - 1)")
    # The op wants the pieces of its mode as the elements.
    pieces = parse(IR.Type, "vector<$(512 ÷ shape.bits)xi$(shape.bits)>"; context = kc.ctx)
    as(type, v) = IR.type(v) == type ? v : push_result!(block, vector.bitcast(v; result = type, location = loc(kc.ctx)))
    vectors = IR.Value[as(pieces, lookup!(kc, block, v)) for v in ops[1:(end - 1)]]
    return as(mlir_type(kc.ctx, T), emit_shuffle!(kc, block, pieces, vectors, String(mode)))
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vjoined), ops)
    bytes = lanes(T) * sizeof(eltype(T))
    bytes in (16, 32, 64, 128) || kernel_error("`vjoined` makes a vector of 16, 32, 64 or 128 bytes, not $(latest_string(T))")
    operands = IR.Value[lookup!(kc, block, v) for v in ops[1:2]]
    if bytes < 64
        return emit_lanes!(kc, block, T, operands, 0:(lanes(T) - 1))
    end
    return push_result!(block, create_op("aievec.concat", loc(kc.ctx); operands, results = IR.Type[mlir_type(kc.ctx, T)]))
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vhalf), ops)
    bytes = lanes(T) * sizeof(eltype(T))
    bytes in (8, 16, 32, 64) || kernel_error("`vhalf` takes a vector of 16, 32, 64 or 128 bytes, whose half is not $(latest_string(T))")
    if bytes < 32
        v, first = lookup!(kc, block, ops[1]), ops[2] === Val(1) ? 0 : lanes(T)
        return emit_lanes!(kc, block, T, IR.Value[v, v], first:(first + lanes(T) - 1))
    end
    return emit_half!(kc, block, T, lookup!(kc, block, ops[1]), ops[2] === Val(1) ? 0 : 1)
end

# The part `index` (from 0) of the size of a `T` of `source`, a vector of 64 or 128 bytes.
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

function emit_shuffle!(kc::KernelContext, block::IR.Block, type::IR.Type, operands::Vector{IR.Value}, mode::String)
    return push_result!(
        block,
        create_op(
            "aievec.shuffle", loc(kc.ctx);
            operands, results = IR.Type[type],
            attributes = [
                IR.NamedAttribute("mode", parse(IR.Attribute, "#aievec<mode[$mode]>"; context = kc.ctx)),
            ],
        ),
    )
end
