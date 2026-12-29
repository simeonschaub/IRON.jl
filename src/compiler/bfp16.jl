# Intrinsics for the block floating-point unit of AIE2P. It multiplies blocks of
# 8x8 numbers in `bfp16ebs8`: 8 numbers in a row share an exponent of 8 bits, and
# each has a mantissa of 8 bits with its sign. A block is 72 bytes in memory, the
# exponent and the 8 mantissas of one row after another.
#
# In registers a block is two values, the mantissas and the exponents, and a
# value of the code of a core is one. It is the mantissas here, `Vec{64,Int8}`,
# and the exponents are the second result of the operation that made them. A
# block is therefore made in the code that uses it: it is not kept in a variable
# that a loop changes.

const BFP16_BYTES = 72

"""
    BFP16{Dim}

One byte of blocks in block floating point (`bfp16ebs8`), the element type of the
memory of a [`BFP16Array`](@ref): the numbers of a matrix share exponents by 8 along
its dimension `Dim`. Its dimensions count bytes.
"""
primitive type BFP16{Dim} 8 end

Base.zero(::Type{BFP16{Dim}}) where {Dim} = reinterpret(BFP16{Dim}, 0x00)

mlir_eltype(ctx::IR.Context, ::Type{<:BFP16}) = mlir_eltype(ctx, Int8)

# The block at byte `offset` (from 0) of `tile`, one of bytes.
@intrinsic load_bfp16(tile::Tile, offset::Int)::Vec{64, Int8}

# Store the block `b` at byte `offset` (from 0) of `tile`.
@intrinsic store_bfp16!(b::Vec{64, Int8}, tile::Tile, offset::Int)::Nothing

# A matrix of 8x8 as a block, from the vectors of its first and its last 4 columns.
# The 8 numbers of a column share an exponent, or those of a row with `Val(true)`.
# Rounds to nearest, with halves to even.
@intrinsic to_bfp16(left::Vec{32, Core.BFloat16}, right::Vec{32, Core.BFloat16}, ::Val{Rows})::Vec{64, Int8} where {Rows}

# acc + a * b, with `a` a block of rows and `b` one of columns (see `to_bfp16`).
@intrinsic multiply_bfp16(a::Vec{64, Int8}, b::Vec{64, Int8}, acc::Mat{8, 8, Float32})::Mat{8, 8, Float32}

# As `vzip`, with pieces of `Bytes` bytes, 16 or 32.
@intrinsic vzip_wide(a::Vec{N, T}, b::Vec{N, T}, ::Val{Half}, ::Val{Bytes})::Vec{N, T} where {N, T, Half, Bytes}

# An operation of the names of MLIR types and its results.
function push_named_op!(kc::KernelContext, block::IR.Block, name, operands, types; attributes = IR.NamedAttribute[])
    op = create_op(
        name, loc(kc.ctx); operands = IR.Value[operands...], attributes,
        results = IR.Type[parse(IR.Type, type; context = kc.ctx) for type in types],
    )
    push!(block, op)
    return IR.Value[IR.result(op, i) for i in eachindex(types)]
end

const MANTISSAS = "vector<64xi8>"
const EXPONENTS = "vector<8xi8>"
# A store of blocks in progress: where it is, the bytes not written yet, and their number.
const STORE_STATE = ("!llvm.ptr", "vector<32xi32>", "i32")

function exponents_of(mantissas::IR.Value)
    op = IR.is_op_res(mantissas) ? IR.op_owner(mantissas) : nothing
    (op !== nothing && IR.name(op) in ("aievec.to_bfp16", "aievec.load_bfp16")) ||
        kernel_error("a block of `bfp16ebs8` is used where it was made only, not after a loop or a branch")
    return IR.result(op, 2)
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(load_bfp16), ops)
    tile, offset = lookup!(kc, block, ops[1]), lookup!(kc, block, ops[2])
    return first(push_named_op!(kc, block, "aievec.load_bfp16", (tile, offset), (MANTISSAS, EXPONENTS)))
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(store_bfp16!), ops)
    b, tile, offset = (lookup!(kc, block, o) for o in ops)
    exponents = exponents_of(b)
    state = push_named_op!(kc, block, "aievec.fifo_start", (tile, offset), STORE_STATE)
    # The `freeze` keeps the conversion and the store two instructions. Peano has one for
    # both, `vst.push.576.conv.bfp16ebs8.fp32`, and `vst.flush.512.conv` to go with it. Up to
    # 22.0.0+3 it may place these 4 cycles after a store of 8 or 16 bits (`st.s8`, `st.s16`),
    # where both write one port in the same cycle and the store of 8 or 16 bits is lost.
    # Without the conversion they are placed at least 7 cycles after such a store.
    # llvm-aie 99cd5a6834dc has the fix: the `freeze` can go once Peano is built with it.
    kept = only(push_named_op!(kc, block, "llvm.freeze", (b,), (MANTISSAS,)))
    push_named_op!(kc, block, "aievec.fifo_st_push_bfp16", (state..., kept, exponents), STORE_STATE)
    return nothing
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(to_bfp16), ops)
    round_halves!(kc, :even)
    whole = create_op(
        "aievec.concat", loc(kc.ctx); operands = IR.Value[lookup!(kc, block, o) for o in ops[1:2]],
        results = IR.Type[mlir_type(kc.ctx, Vec{64, Core.BFloat16})],
    )
    m = vector.shape_cast(push_result!(block, whole); result = matrix_type(kc.ctx, Mat{8, 8, Core.BFloat16}), location = loc(kc.ctx))
    attributes = ops[3] === Val(true) ? [IR.NamedAttribute("transpose", IR.Attribute(API.mlirUnitAttrGet(kc.ctx)))] : IR.NamedAttribute[]
    return first(push_named_op!(kc, block, "aievec.to_bfp16", (push_result!(block, m),), (MANTISSAS, EXPONENTS); attributes))
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(multiply_bfp16), ops)
    round_halves!(kc, :even)
    a, b, acc = (lookup!(kc, block, o) for o in ops)
    cast(v, type) = push_result!(block, vector.shape_cast(v; result = type, location = loc(kc.ctx)))
    # The unit multiplies matrices stored by rows, so it computes `b' * a'` into `acc'`.
    product = push_named_op!(
        kc, block, "aievec.matmul_aie2p_bfp16", (b, exponents_of(b), a, exponents_of(a), cast(acc, matrix_type(kc.ctx, T))),
        ("vector<8x8xf32>",),
    )
    return cast(only(product), mlir_type(kc.ctx, T))
end

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(vzip_wide), ops)
    lanes(T) * sizeof(eltype(T)) == 64 || kernel_error("`vzip_wide` takes vectors of 64 bytes, not $(latest_string(T))")
    # The mode is one of elements of the size of the pieces.
    pieces, words = ops[4] === Val(16) ? ("t128_2x4", "vector<4xi128>") : ("t256_2x2", "vector<2xi256>")
    words = parse(IR.Type, words; context = kc.ctx)
    as(type, v) = push_result!(block, vector.bitcast(v; result = type, location = loc(kc.ctx)))
    vectors = IR.Value[as(words, lookup!(kc, block, v)) for v in ops[1:2]]
    return as(mlir_type(kc.ctx, T), emit_shuffle!(kc, block, words, vectors, pieces * (ops[3] === Val(1) ? "_lo" : "_hi")))
end
