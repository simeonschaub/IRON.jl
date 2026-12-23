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
        error(
            "IRON: $T is stored as bytes, and its only conversion is from a \
            `Vec{$DECODE_LANES}` of it to a `Vec{$DECODE_LANES}` of BFloat16, which \
            decodes it. It has no scalar conversion, and nothing converts to it"
        )
    end
    return nothing
end

# --- scalar conversion --------------------------------------------------------

# `arith.extf` widens and `arith.truncf` narrows; MLIR has no single float cast, and
# each rejects the other's direction. The direction is decided from the Julia types,
# since MLIR's C API exposes a width query for integers but not for floats.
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
        error("IRON: $f needs a FIFO handle known at compile time, got $handle")
    return handle
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(acquire!), ops)
    handle = fifo_handle(kc, acquire!, ops[1])
    type = memref_type(kc.ctx, tiletype(handle))
    return push_result!(
        block, objectfifo_acquire_op(kc.ctx, fifo_name(handle), fifo_port(handle), type)
    )
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(release!), ops)
    handle = fifo_handle(kc, release!, ops[1])
    push!(block, objectfifo_release_op(kc.ctx, fifo_name(handle), fifo_port(handle), 1))
    return nothing
end

# --- vector unit --------------------------------------------------------------

# The hardware rounds the address of a vector access down to a multiple of the
# access width (at most one 512-bit register) instead of faulting, so a misaligned
# `vload`/`vstore!` silently touches the wrong elements, and nothing stops one that
# runs past the end of the tile from touching the buffer next to it. Subscripts
# that are literals are checked here; computed ones cannot be.
function check_vector_alignment(@nospecialize(tile), @nospecialize(V), indices)
    (tile <: Tile && all(i -> i isa Integer, indices)) || return nothing
    dims = size(tile)
    length(indices) == length(dims) || return nothing   # reported by `subscripts!`
    offset = 0
    for d in length(dims):-1:1
        offset = offset * dims[d] + (Int(indices[d]) - 1)
    end
    0 <= offset && offset + lanes(V) <= length(tile) || error(
        "IRON: vector access of $V at subscript $(Tuple(Int.(indices))) of a $tile \
        covers elements $(offset + 1) to $(offset + lanes(V)), outside the tile's \
        $(length(tile))"
    )
    align = min(lanes(V), 512 ÷ bitwidth(eltype(V)))
    offset % align == 0 || error(
        "IRON: vector access of $V at subscript $(Tuple(Int.(indices))) of a $tile \
        starts at element offset $offset, which is not a multiple of $align; the \
        hardware would round the address down"
    )
    return nothing
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, V, ::typeof(vload), ops)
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
    check_vector_alignment(value_type(kc, ops[2]), value_type(kc, ops[1]), @view ops[3:end])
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

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vcast), ops)
    # Element type first, value second, as with the scalar conversions.
    source = lookup!(kc, block, ops[2])
    from, to = eltype(value_type(kc, ops[2])), eltype(T)
    reject_microfloat(from, to)
    from === to && return source
    builder = if to <: Signed && from <: Signed
        bitwidth(to) > bitwidth(from) ? arith.extsi : arith.trunci
    elseif to <: Unsigned && from <: Unsigned
        bitwidth(to) > bitwidth(from) ? arith.extui : arith.trunci
    elseif to <: AbstractFloat && from <: AbstractFloat
        bitwidth(to) > bitwidth(from) ? arith.extf : arith.truncf
    else
        error("IRON: unsupported vector conversion from $from to $to")
    end
    return push_result!(
        block, builder(source; out = mlir_type(kc.ctx, T), location = loc(kc.ctx))
    )
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vsrs), ops)
    from, to = eltype(value_type(kc, ops[2])), eltype(T)
    (from <: Signed && to <: Signed) || error(
        "IRON: `vsrs` narrows signed integers, not $from to $to"
    )
    # Without a shift nothing is rounded.
    ops[3] === Int32(0) || round_halves!(:up)
    # `saturate` marks an SRS that is only right if it saturates, and `aiecc`
    # turns saturation on in a core that has one. It also sets the rounding of
    # every core with an SRS to nearest with halves upwards.
    return push_result!(
        block,
        create_op(
            "aievec.srs", loc(kc.ctx);
            operands = IR.Value[lookup!(kc, block, ops[2]), lookup!(kc, block, ops[3])],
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
                kind = opaque_attr("#vector.kind<$kind>"; context = kc.ctx), location = loc(kc.ctx),
            ),
        )
        flip || return result
        return push_result!(block, arith.xori(result, top; result = mlir_type(kc.ctx, T), location = loc(kc.ctx)))
    end
end

# Elementwise vector arithmetic is `arith` over a vector type, not a separate
# dialect: `arith.mulf %a, %b : vector<8xf32>` is what convert-vector-to-aievec
# turns into an `aievec.mul_elem`.
for (f, float_op, int_op, unsigned_op) in (
        (:vadd, :(arith.addf), :(arith.addi), :(arith.addi)),
        (:vsub, :(arith.subf), :(arith.subi), :(arith.subi)),
        (:vmul, :(arith.mulf), :(arith.muli), :(arith.muli)),
        (:vdiv, :(arith.divf), :(arith.divsi), :(arith.divui)),
        (:vmax, :(arith.maximumf), :(arith.maxsi), :(arith.maxui)),
        (:vmin, :(arith.minimumf), :(arith.minsi), :(arith.minui)),
    )
    @eval function emit_intrinsic!(kc::KernelContext, block::IR.Block, R, ::typeof($f), ops)
        T = eltype(R)
        (T === UInt8 && $(f in (:vmax, :vmin))) && error(
            "IRON: `max` and `min` do not compile for $R: 8-bit lanes compare \
            as signed only"
        )
        $(f in (:vmax, :vmin)) && check_unsigned_order("`max` and `min` do", R)
        (T <: Integer && $(f === :vdiv)) && error(
            "IRON: `/` does not compile for $R: the vector unit has no \
            integer division"
        )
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
    r isa Integer || error("IRON: vwindow needs a literal offset, got $(repr(r))")
    0 <= r <= lanes(V) || error("IRON: vwindow offset $r is outside 0:$(lanes(V))")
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

# The integer operations below compile for the vector unit only with some lane
# widths and counts; the others fail in aiecc's instruction selection, or before
# it. This is what building each one for 8-, 16- and 32-bit lanes at 8 to 64 lanes
# found, as (bits, lanes); `nothing` stands for no restriction. `>>` is a vector
# instruction for signed lanes that fill one register, and is taken for those only.
const FULL_REGISTERS = ((8, 64), (16, 32), (32, 16))
const INTEGER_VECTORS = (
    vshl = ("`<<`", FULL_REGISTERS),
    vshr = ("`>>`", FULL_REGISTERS),
    vand = ("`&`", ((8, 32), FULL_REGISTERS..., (16, 16), (16, 64), (32, 8), (32, 32))),
    vor = ("`|`", ((8, 32), FULL_REGISTERS..., (16, 16), (16, 64), (32, 8), (32, 32))),
    vxor = ("`xor`", nothing),
    vlt = ("`vlt`", ((16, 32), (16, 64), (32, 16))),
    veq = ("`veq`", ((16, 16), (16, 32), (16, 64), (32, 16), (32, 32))),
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
        error("IRON: $name does not compile for $V: the vector unit has it for $shapes")
    return nothing
end

# Fail for an operation, named with its verb in `does`, that orders the lanes of
# vectors `V` as unsigned integers where the vector unit orders them as signed
# only.
function check_unsigned_order(does, @nospecialize(V))
    (eltype(V) === UInt16 && lanes(V) == 64) && error(
        "IRON: $does not compile for $V: 64 lanes of 16 bits compare as signed only"
    )
    return nothing
end

# Fail for a comparison of float vectors `V` that the vector unit does not have:
# it compares `BFloat16` lanes only.
function check_float_compare(name, @nospecialize(V))
    T, N = eltype(V), lanes(V)
    T <: AbstractFloat || return nothing
    (T === Core.BFloat16 && N in (16, 32)) || error(
        "IRON: `$name` does not compile for $V: the vector unit compares 16 or 32 \
        lanes of BFloat16, and no other floats"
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
    eltype(V) <: Signed || error(
        "IRON: `>>` does not compile for $V: the vector unit shifts signed lanes \
        right, and no others"
    )
    check_integer_vector(:vshr, V)
    a, b = (lookup!(kc, block, o) for o in ops)
    return push_result!(block, arith.shrsi(a, b; result = mlir_type(kc.ctx, V), location = loc(kc.ctx)))
end

# arith.cmpi predicates: 0 eq, 2 slt, 6 ult. arith.cmpf: 1 oeq, 4 olt.
for (f, signed, unsigned, float) in ((:vlt, 2, 6, 4), (:veq, 0, 0, 1))
    @eval function emit_intrinsic!(kc::KernelContext, block::IR.Block, R, ::typeof($f), ops)
        T = eltype(value_type(kc, ops[1]))
        check_integer_vector($(QuoteNode(f)), value_type(kc, ops[1]))
        $(f === :vlt) && check_unsigned_order("`vlt` does", value_type(kc, ops[1]))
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
    eltype(T) === Float32 && error(
        "IRON: `vselect` does not compile for $(T): select its bits, as \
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
        error("IRON: vreinterpret needs vectors of equal size in bits, got $from and $to")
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
    return error("IRON: cannot `vunpack` $V from a $T: $(something(why, "unsupported"))")
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vfma), ops)
    a, b, c = (lookup!(kc, block, o) for o in ops)
    result = mlir_type(kc.ctx, T)
    eltype(T) <: AbstractFloat &&
        return push_result!(block, vector.fma(a, b, c; result, location = loc(kc.ctx)))
    # vector.fma is floating-point only, so an integer multiply-accumulate is
    # spelled out. The two ops fuse again downstream.
    product = push_result!(block, arith.muli(a, b; result, location = loc(kc.ctx)))
    return push_result!(block, arith.addi(product, c; result, location = loc(kc.ctx)))
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vmatmul), ops)
    ctx = kc.ctx
    A, B = value_type(kc, ops[1]), value_type(kc, ops[2])
    rounds_to_blocks(A) && error(
        "IRON: `vmatmul` and `muladd` do not multiply $A by $B: for this shape the \
        vector unit rounds the factors to blocks of 8 numbers that share an exponent, \
        and the result is off by about 1%. Multiply a Mat{4, 8, BFloat16} by a \
        Mat{8, 4, BFloat16}, or use `muladd` of 16 lanes of Float32 widened from \
        BFloat16, which is faster; both multiply exactly"
    )
    # `aiecc` makes every core with a product of `BFloat16` round halves to even.
    eltype(A) <: AbstractFloat && round_halves!(:even)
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
            indexing_maps = opaque_attr(
                "[affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (k, j)>, " *
                    "affine_map<(i, j, k) -> (i, j)>]"; context = ctx,
            ),
            iterator_types = opaque_attr(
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

# The `aievec.shuffle` mode that transposes a `Mat`. The op is emitted directly:
# `convert-vector-to-aievec` matches no `vector` op to it.
shuffle_transpose_mode(::Type{Mat{8, 8, Int8}}) = "t8_8x8"
shuffle_transpose_mode(::Type{M}) where {M <: Mat} =
    error("IRON: the vector unit has no transpose for $M; only Mat{8, 8, Int8} is supported")

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vtranspose), ops)
    mode = shuffle_transpose_mode(value_type(kc, ops[1]))
    return push_result!(
        block,
        create_op(
            "aievec.shuffle", loc(kc.ctx);
            operands = IR.Value[lookup!(kc, block, ops[1])],
            results = IR.Type[mlir_type(kc.ctx, T)],
            attributes = [
                IR.NamedAttribute("mode", opaque_attr("#aievec<mode[$mode]>"; context = kc.ctx)),
            ],
        ),
    )
end
