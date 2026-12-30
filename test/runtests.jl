using IRON
using IRON: Tile, compile_kernel!, context, memref_type, objectfifo_type, region
using MLIR: IR
using MLIR.Dialects: func
using BFloat16s: BFloat16
using DLFP8Types: Float8_E4M3FN, Float8_E5M2
import DLFP8Types, Microfloats
using Random: Xoshiro
using Test

# The text of a generated module with its calls of functions of the cores'
# runtime under the name they are generated with. The verifier of a context
# here cannot resolve the callee of a `func.call` in a device (see
# `IRON.EXTERNAL_CALL`), and every core has such a call.
verifiable(mlir::AbstractString) = replace(mlir, "\"func.call\"" => "\"$(IRON.EXTERNAL_CALL)\"")

const Buf = Tile{Int32, Tuple{1024}}

# Whether an NPU is there to run on: the accelerator device of the driver, unless
# `IRON_TEST_NPU=0` asks to leave it alone.
npu_present() = get(ENV, "IRON_TEST_NPU", "1") != "0" && isdir("/dev/accel") &&
    any(startswith("accel"), readdir("/dev/accel"))

# A 7-bit microfloat, for packed storage with a single spare bit per byte.
Microfloats.@microfloat Float7_E3M3FN exponent = 3 significand = 3 nonfinite = Microfloats.FiniteOnly

# Copies parts of a tile through cursors of views: the second quarter of `a` through a view of a
# view, and the part that `b` has the number of, which the core computes, into parts of `o`.
function moves_parts!(a::Tile{Int32, Tuple{64}}, b::Tile{Int32, Tuple{16}}, o::Tile{Int32, Tuple{64}})
    half = IRON.tile_view(a, 0, (32,))
    n = Int(@inbounds b[1])
    vstore!(vload(Vec{64, Int32}, IRON.cursor(a, 0)) * Int32(0), IRON.cursor(o, 0))
    vstore!(vload(Vec{16, Int32}, IRON.cursor(IRON.tile_view(half, 16, (16,)), 0)), IRON.cursor(IRON.tile_view(o, 32, (16,)), 0))
    vstore!(vload(Vec{16, Int32}, IRON.cursor(IRON.tile_view(a, 16 * n, (16,)), 0)), IRON.cursor(IRON.tile_view(o, 16 * n, (16,)), 0))
    return nothing
end

# Loops over vectors whose addresses are those of stepped pointers: nested and stepped loops, a
# place that the core reads from `b`, a start in the tile, accesses in an `if`, a triangle, and a
# loop that carries a sum too, loads from a view and stores where it loads.
function walks_tiles!(a::Tile{Int32, Tuple{64, 4}}, b::Tile{Int32, Tuple{64, 4}}, o::Tile{Int32, Tuple{64, 8}})
    V = Vec{16, Int32}
    n = Int(@inbounds b[1, 1])
    for j in 1:4, i in 1:16:64
        vstore!(vload(V, a, i, j) + vload(V, b, i, j), o, i, j)
    end
    for i in 1:32:64
        vstore!(vload(V, a, i, 1) - vload(V, a, i, n), o, i, 5)
    end
    for i in 1:32:64
        vstore!(vload(V, a, i, 1), o, i + 16, 5)
    end
    for i in 0:3
        x = vload(V, a, 16i + 1, 2)
        i == 2 && (x += vload(V, b, 16i + 1, 2))
        vstore!(x, o, 16i + 1, 6)
    end
    for j in 7:8, i in 1:16:64
        vstore!(zero(V), o, i, j)
    end
    for j in 7:8, i in 1:16:(16 * (j - 6))
        vstore!(vload(V, a, i, j - 4), o, i, j)
    end
    # As often as the core reads from `b`: twice, and not at all.
    for k in 0:(n - 2)
        vstore!(vload(V, a, 16k + 1, 2), o, 16k + 33, 7)
    end
    for k in 0:(n - 4)
        vstore!(vload(V, a, 16k + 1, 2), o, 16k + 1, 1)
    end
    part, sum = IRON.tile_view(b, 64, (64,)), zero(V)
    for i in 1:16:64
        sum += vload(V, a, i, 1)
        vstore!(vload(V, o, i, 1) + vload(V, part, i), o, i, 1)
    end
    vstore!(sum, o, 33, 8)
    return nothing
end
function walked_tiles(a, b)
    o = zeros(Int32, 64, 8)
    o[:, 1:4] = a + b
    n = b[1, 1]
    for i in (1, 33)
        o[i:(i + 15), 5] = a[i:(i + 15), 1] - a[i:(i + 15), n]
        o[(i + 16):(i + 31), 5] = a[i:(i + 15), 1]
    end
    o[:, 6] = a[:, 2]
    o[33:48, 6] += b[33:48, 2]
    o[1:16, 7] = a[1:16, 3]
    o[1:32, 8] = a[1:32, 4]
    o[33:64, 7] = a[1:32, 2]
    o[:, 1] += b[:, 2]
    o[33:48, 8] = sum(reshape(a[:, 1], 16, 4); dims = 2)
    return o
end

# The sums of the columns of `a`, read through a cursor that a loop carries, with a step that is
# a constant and one that the core reads from `b`.
function sums_columns!(a::Tile{Int32, Tuple{32, 4}}, b::Tile{Int32, Tuple{16}}, o::Tile{Int32, Tuple{32}})
    n = Int(@inbounds b[1])
    p, q = IRON.cursor(a, 0), IRON.cursor(o, 0)
    for _ in 1:2
        sum, column = zero(Vec{16, Int32}), p
        for _ in 1:4
            sum += vload(Vec{16, Int32}, column)
            column = IRON.stepped(column, n)
        end
        vstore!(sum, q)
        p, q = IRON.stepped(p, 16), IRON.stepped(q, 16)
    end
    return nothing
end

function max_window!(a::Tile{Int32, Tuple{64}}, o::Tile{Int32, Tuple{64}})
    V = Vec{16, Int32}
    w = vwindow(vload(V, a, 1), vload(V, a, 17), 3)
    vstore!(max(vload(V, a, 33), w), o, 1)
    return nothing
end

# The operations whose signed and unsigned forms differ, on unsigned lanes.
function unsigned_lanes!(a::Tile{T, Tuple{128}}, o::Tile{T, Tuple{128}}) where {T}
    V = Vec{64 ÷ sizeof(T), T}
    x, y = vload(V, a, 1), vload(V, a, 65)
    vstore!(max(x, y), o, 1)
    vstore!(vselect(vlt(x, y), min(x, y), x - y), o, 65)
    o[128] = maximum(x)
    return nothing
end

function unsigned_scalars!(a::Tile{UInt32, Tuple{4}}, o::Tile{Float32, Tuple{4}})
    x, y = a[1], a[2]
    a[3] = x < y ? div(x, y) : rem(x, y)
    o[1] = Float32(x)
    a[4] = unsafe_trunc(UInt32, o[2])
    return nothing
end

function narrows_unsigned!(a::Tile{UInt32, Tuple{64}}, o::Tile{UInt8, Tuple{64}})
    vstore!(vsrs(Vec{64, UInt8}, vload(Vec{64, UInt32}, a, 1), Int32(2)), o, 1)
    return nothing
end

function narrows!(a::Tile{Int32, Tuple{64}}, o::Tile{Int8, Tuple{64}})
    vstore!(vsrs(Vec{64, Int8}, vload(Vec{64, Int32}, a, 1), Int32(2)), o, 1)
    return nothing
end

# Copies the first half of a tile, by vectors and by elements, and fills the other.
function copies_and_fills!(a::Tile{Int32, Tuple{1024}}, o::Tile{Int32, Tuple{1024}})
    for i in 0:15
        vstore!(vload(Vec{16, Int32}, a, 16 * i + 1), o, 16 * i + 1)
    end
    for i in 257:512
        o[i] = a[i]
    end
    for i in 32:63
        vstore!(zero(Vec{16, Int32}), o, 16 * i + 1)
    end
    return nothing
end

function subtracts_widened!(a::Tile{Float32, Tuple{16}}, b::Tile{BFloat16, Tuple{16}}, o::Tile{Float32, Tuple{16}})
    vstore!(vload(Vec{16, Float32}, a, 1) - Vec{16, Float32}(vload(Vec{16, BFloat16}, b, 1)), o, 1)
    return nothing
end

function window_too_far!(a::Tile{Int32, Tuple{64}})
    V = Vec{16, Int32}
    vstore!(vwindow(vload(V, a, 1), vload(V, a, 17), 17), a, 33)
    return nothing
end

# One vector past the end of a 16-element tile, which would overwrite the buffer
# after it.
function stores_past_end!(a::Tile{Int32, Tuple{16}}, b::Tile{Int32, Tuple{16}})
    vstore!(vload(Vec{16, Int32}, a, 1), b, 17)
    return nothing
end

# Reads the last 16 of a 4 x 8 tile, from column 3 on.
function loads_last_columns!(a::Tile{Int32, Tuple{4, 8}}, b::Tile{Int32, Tuple{16}})
    vstore!(vload(Vec{16, Int32}, a, 1, 5), b, 1)
    return nothing
end

function loads_from_column_zero!(a::Tile{Int32, Tuple{4, 8}}, b::Tile{Int32, Tuple{16}})
    vstore!(vload(Vec{16, Int32}, a, 1, 0), b, 1)
    return nothing
end

function shifts_right!(a::Tile{T, Tuple{N}}, b::Tile{T, Tuple{N}}, o::Tile{T, Tuple{N}}) where {T, N}
    vstore!(xor(vload(Vec{N, T}, a, 1) >> 3, vload(Vec{N, T}, b, 1) >> 1), o, 1)
    return nothing
end

const OFFSET = Int32(77)
mutable_offset::Int32 = Int32(77)

function adds_const_global(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = a[i] + OFFSET
    end
    return nothing
end

function adds_mutable_global(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = a[i] + mutable_offset
    end
    return nothing
end

# Kernels shared by the matmul testsets.
function matmul!(
        a::Tile{T, Tuple{M, K}}, b::Tile{T, Tuple{K, N}}, c::Tile{T, Tuple{M, N}}
    ) where {T, M, K, N}
    for i in 1:M, j in 1:N
        acc = zero(T)
        for k in 1:K
            acc += a[i, k] * b[k, j]
        end
        c[i, j] = acc
    end
    return nothing
end

# bf16 operands widened to an f32 accumulator. `_MM_COMBOS` in
# aie/iron/kernels/linalg.py lists every type combination the accelerator can
# multiply, and (bfloat16, float32) is one of them, while f32 x f32 is not.
function matmul_mixed!(
        a::Tile{BFloat16, Tuple{M, K}}, b::Tile{BFloat16, Tuple{K, N}},
        c::Tile{Float32, Tuple{M, N}},
    ) where {M, K, N}
    for i in 1:M, j in 1:N
        acc = zero(Float32)
        for k in 1:K
            acc += Float32(a[i, k]) * Float32(b[k, j])
        end
        c[i, j] = acc
    end
    return nothing
end

# FP8 operands converted one element at a time, which a microfloat cannot be.
function matmul_fp8!(
        a::Tile{F, Tuple{M, K}}, b::Tile{F, Tuple{K, N}}, c::Tile{Float32, Tuple{M, N}}
    ) where {F, M, K, N}
    for i in 1:M, j in 1:N
        acc = zero(Float32)
        for k in 1:K
            acc += Float32(a[i, k]) * Float32(b[k, j])
        end
        c[i, j] = acc
    end
    return nothing
end

# One output column per vector: read the matching column of `a`, broadcast an
# element of `b`, multiply-accumulate. This is the column-major mirror of the shape
# aie::mmul has -- a tile is column-major, so the contiguous `vector.load` runs down
# a column of `a`, and the accumulator carries a whole column of `c`.
#
# The operands are widened as vectors, never as scalars: both MAC patterns require
# "widening ops in the lhs and rhs operands", so a scalar widened before the
# broadcast leaves the multiply in the accumulator's type, which no hardware
# multiplier has. `Vec{N,T}(::Vec{N,T})` emits nothing, so one kernel covers the
# same-type case too.
mac_via(::Type{T}, ::Type{Tacc}) where {T, Tacc} = Tacc
mac_via(::Type{Float8_E4M3FN}, ::Type{Float32}) = BFloat16

function matmul_vec!(
        a::Tile{T, Tuple{M, K}}, b::Tile{T, Tuple{K, N}}, c::Tile{Tacc, Tuple{M, N}}
    ) where {T, Tacc, M, K, N}
    Mid = mac_via(T, Tacc)
    for j in 1:N
        acc = zero(Vec{M, Tacc})
        for k in 1:K
            av = vload(Vec{M, T}, a, 1, k)
            bv = Vec{M, T}(b[k, j])
            acc = muladd(Vec{M, Tacc}(Vec{M, Mid}(av)), Vec{M, Tacc}(Vec{M, Mid}(bv)), acc)
        end
        vstore!(acc, c, 1, j)
    end
    return nothing
end

# Every microfloat type of the two packages.
const MICROFLOATS = Type[
    Microfloats.Float8_E5M2, Microfloats.Float8_E4M3, Microfloats.Float8_E3M4,
    Microfloats.Float8_E4M3FN, Microfloats.Float8_E8M0FNU, Microfloats.Float8_E5M3FNU,
    Microfloats.Float6_E2M3FN, Microfloats.Float6_E3M2FN, Microfloats.Float4_E2M1FN,
    DLFP8Types.Float8_E4M3FN, DLFP8Types.Float8_E5M2,
    DLFP8Types.Float8_E4M3FNUZ, DLFP8Types.Float8_E5M2FNUZ,
]

# A byte-sized float whose format reaches past BFloat16's largest value.
primitive type TooLarge <: AbstractFloat 8 end
IRON.mlir_eltype(ctx::IR.Context, ::Type{TooLarge}) = IRON.mlir_eltype(ctx, Int8)
IRON.microfloat_format(::Type{TooLarge}) =
    IRON.MicrofloatFormat(; exponent = 7, significand = 0, bias = -100, nonfinite = :none)

isnan_bits(u::UInt16) = (u & 0x7fff) > 0x7f80
isnan_bits(u::UInt32) = (u & 0x7fffffff) > 0x7f800000

# The BFloat16 bits IRON's decoder gives the code in byte `c`, computed on the host.
decoded_bits(format, c::UInt8) =
    reinterpret(UInt16, IRON.bf16_bits(format, Int16(reinterpret(Int8, c))))

# Too few subscripts for the tile's rank.
const BAD_RANK_LINE = @__LINE__() + 3
function bad_rank(a::Tile{Float32, Tuple{4, 4}}, b::Tile{Float32, Tuple{4, 4}})
    for i in 1:4
        b[i, i] = a[i]
    end
    return nothing
end

# The design from examples/add_one.jl, which mirrors the Python IRON example that
# the reference generic.mlir was generated from.
function add_one(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

returns_value(a::Buf) = 1

# The checked conversion can throw, which prevents loop promotion. Diagnose
# the unsupported loop before trying to lower its undefined initial value.
const CHECKED_COUNTER_LINE = @__LINE__() + 4     # the loop's body
function checked_counter!(a::Buf, b::Buf)
    n = Int(a[1])
    for i in 0:(n - 1)
        b[i + 1] = Int32(i)
    end
    return nothing
end

# Reading y on the false branch would throw. Testing `@isdefined(y)` is safe.
const MAYBE_UNDEFINED_LINE = @__LINE__() + 5
function maybe_undefined(a::Buf, b::Buf)
    if a[1] > Int32(0)
        y = Int32(7)
    end
    b[1] = y
    return nothing
end

# Here the variable holds no data, so only the `UndefVarError` check is left.
const UNDEF_CHECK_LINE = @__LINE__() + 5
function maybe_undefined_nothing(a::Buf, b::Buf)
    if a[1] > Int32(0)
        y = nothing
    end
    y === nothing && (b[1] = Int32(7))
    return nothing
end

function is_defined(a::Buf, b::Buf)
    if a[1] > Int32(0)
        y = Int32(7)
    end
    b[1] = Int32(@isdefined(y))
    return nothing
end

# The callee comes from the tile and is unknown at compile time.
struct Store end
@noinline (x::Int32)(::Store, b::Buf) = (b[1] = x; nothing)
const UNKNOWN_FUNCTION_LINE = @__LINE__() + 1
calls_unknown_function(a::Buf, b::Buf) = (a[1](Store(), b); nothing)

function counts_down(a::Buf, b::Buf)
    for i in 10:-1:1
        b[i] = a[i]
    end
    return nothing
end

# A step that may be zero, which the range checks.
function steps_at_run_time(a::Buf, b::Buf)
    for i in 1:(a[1] % Int):1024
        b[i] = a[i]
    end
    return nothing
end

function while_and(a::Buf, b::Buf)
    i = 1
    while i <= 1024 && a[i] > Int32(0)
        b[i] = a[i]
        i += 1
    end
    return nothing
end

# A helper of a cost far beyond that at which Julia leaves a function out of line.
# The kernel uses its result.
function many_steps(x::Int32)
    Base.Cartesian.@nexprs 4000 i -> (x = x * Int32(3) + Int32(i))
    return x
end
calls_large_function!(a::Buf, b::Buf) = (b[1] = many_steps(a[1]); nothing)

# A helper that calls a function without a method for its argument.
squared_logarithm(x) = log(x) * log(x)
@noinline rejects(x) = throw(DomainError(x))
@noinline checked_logarithm(v, x) = x > 0 ? log(v) : rejects(x)
const LOGARITHM_LINE = @__LINE__() + 3
function takes_logarithm!(a::Buf, b::Buf)
    v = vload(Vec{16, Int32}, a, 1)
    vstore!(squared_logarithm(v), b, 1)
    return nothing
end

# A constructor of which no method takes the arguments.
struct Halves
    x::Int16
end
constructs_halves!(a::Buf, b::Buf) = (b[1] = Int32(Halves(a[1], a[2]).x); nothing)

# A generated kernel, and a generated helper that is not inlined, each with a loop.
@generated function generated_add!(a::Tile{T, Tuple{N}}, b::Tile{T, Tuple{N}}) where {T, N}
    return quote
        for i in 1:$N
            b[i] = a[i] + $(one(T))
        end
        return nothing
    end
end
@generated function generated_double!(b::Tile{T, Tuple{N}}, ::Val{K}) where {T, N, K}
    return quote
        $(Expr(:meta, :noinline))
        for i in 1:$K
            b[i] += b[i]
        end
        return nothing
    end
end
function calls_generated(a::Buf, b::Buf)
    generated_add!(a, b)
    generated_double!(b, Val(512))
    return nothing
end

# `~` of an integer and `!` of a `Bool`, both `Base.not_int`.
function inverts(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = ~a[i] + Int32(!(a[i] > Int32(0)))
    end
    return nothing
end

# The caller keeps the tile alive, so `GC.@preserve` needs no device code.
function preserves(a::Buf, b::Buf)
    GC.@preserve a begin
        b[1] = a[1]
    end
    return nothing
end

# A call with no entry in the lowering table, to check the error rather than a
# silently wrong kernel.
@noinline unknown_op(x::Int32) = Base.inferencebarrier(x)::Int32

const UNKNOWN_OP_LINE = @__LINE__() + 3
function calls_unknown(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = unknown_op(a[i])
    end
    return nothing
end

# Report the call site in the kernel even when the failing operation was inlined.
@inline apply_unknown_op(x) = unknown_op(x)
const INLINED_UNKNOWN_OP_LINE = @__LINE__() + 1
calls_unknown_inlined(a::Buf, b::Buf) = (b[1] = apply_unknown_op(a[1]); nothing)

# A return from inside an `if`, which `scf.if` cannot express.
const EARLY_RETURN_LINE = @__LINE__() + 3
function returns_early(a::Buf, b::Buf)
    if a[1] > Int32(0)
        return nothing
    end
    b[1] = Int32(1)
    return nothing
end

# A closure that is not inlined, which has to be constructed in the kernel.
function copies_through_closure(a::Buf, b::Buf)
    f = @noinline i -> (b[i] = a[i])
    for i in 1:1024
        f(i)
    end
    return nothing
end

# Calls a tile, whose type does not identify one value and so not the function
# called either.
@noinline (t::Buf)(i::Int) = (t[i] = Int32(0); nothing)

function calls_tile(a::Buf, b::Buf)
    a(1)
    return nothing
end

function breaks_early(a::Buf, b::Buf)
    for i in 1:1024
        a[i] == Int32(0) && break
        b[i] = a[i]
    end
    return nothing
end

# The exit test is computed in the loop.
function copies_until_zero(a::Buf, b::Buf)
    i = 1
    while a[i] != Int32(0)
        b[i] = a[i]
        i += 1
    end
    return nothing
end

# A one-core design running `kernel` on two input tiles and one output tile.
function kernel_program(kernel, A, B, C; stack_size::Int = 1024)
    fa, fb, fc = ObjectFifo{A}("a"), ObjectFifo{B}("b"), ObjectFifo{C}("c")
    rt = Runtime()
    start!(rt, Worker(kernel, [consumer(fa), consumer(fb), producer(fc)]; stack_size))
    fill!(rt, producer(fa), 1)
    fill!(rt, producer(fb), 2)
    drain!(rt, consumer(fc), 3)
    return Program(npu2, rt, [A, B, C])
end

function quotients!(a::Tile{T, Tuple{16}}, b::Tile{T, Tuple{16}}, c::Tile{T, Tuple{16}}) where {T}
    for i in 1:8
        c[i] = a[i] / b[i]
        c[i + 8] = inv(a[i])
    end
    return nothing
end

function differences!(a::Tile{T, Tuple{16}}, b::Tile{T, Tuple{16}}, c::Tile{T, Tuple{16}}) where {T}
    for i in 1:16
        c[i] = a[i] - b[i]
    end
    return nothing
end

function to_bf16!(a::Tile{Int32, Tuple{16}}, b::Tile{Int32, Tuple{16}}, c::Tile{BFloat16, Tuple{16}})
    for i in 1:16
        c[i] = BFloat16(a[i])
    end
    return nothing
end

function to_bf16_unsigned!(a::Tile{UInt32, Tuple{16}}, b::Tile{UInt32, Tuple{16}}, c::Tile{BFloat16, Tuple{16}})
    for i in 1:16
        c[i] = BFloat16(a[i])
    end
    return nothing
end

function from_bf16_unsigned!(a::Tile{UInt32, Tuple{16}}, b::Tile{UInt32, Tuple{16}}, c::Tile{BFloat16, Tuple{16}})
    for i in 1:16
        b[i] = unsafe_trunc(UInt32, c[i])
    end
    return nothing
end

function add_one_program()
    of_in = ObjectFifo{Buf}("in")
    of_out = ObjectFifo{Buf}("out")
    rt = Runtime()
    start!(rt, Worker(add_one, [consumer(of_in), producer(of_out)]))
    fill!(rt, producer(of_in), 1)
    drain!(rt, consumer(of_out), 2)
    return Program(npu2, rt, [Buf, Buf])
end

# Lower `f` on its own into a `func.func` taking plain memrefs, so a test can cover
# the Julia -> MLIR translation without the surrounding design. The function has to
# be wrapped in a module before printing: MLIR's printer verifies as it goes, and
# verifying an operation that is not inside a region reads a null parent.
function lower(@nospecialize(f), @nospecialize(argtypes))
    ctx = context()
    loc = IR.Location(; context = ctx)
    types = IR.Type[memref_type(ctx, T) for T in argtypes.parameters]
    block = IR.Block(types, [loc for _ in types])
    args = IR.Value[IR.argument(block, i) for i in eachindex(types)]

    compile_kernel!(ctx, block, f, argtypes, args)
    push!(block, func.return_(IR.Value[]; location = loc))

    fn = func.func_(;
        sym_name = IR.Attribute("kernel"; context = ctx),
        function_type = IR.FunctionType(types, IR.Type[]; context = ctx),
        body = region(block),
        location = loc,
    )
    mod = IR.Module(loc)
    push!(IR.body(mod), fn)
    return string(IR.Operation(mod))
end

@testset "IRON.jl" begin
    @testset "tile types" begin
        ctx = context()
        @test string(memref_type(ctx, Buf)) == "memref<1024xi32>"
        # Column-major tile -> row-major memref of the reversed shape.
        @test string(memref_type(ctx, Tile{Float32, Tuple{8, 16}})) == "memref<16x8xf32>"
        @test string(objectfifo_type(ctx, Buf)) == "!aie.objectfifo<memref<1024xi32>>"
        @test size(Buf) == (1024,)
        @test eltype(Buf) === Int32
    end

    @testset "intrinsic declarations" begin
        IRON.@intrinsic test_intrinsic(x::T, ::Type{S})::S where {T, S}
        IRON.@intrinsic test_intrinsic(x::Int)::Nothing
        @test IRON.isintrinsic(test_intrinsic)
        @test IRON.isintrinsic(vload)
        @test !IRON.isintrinsic(sin)
        @test length(methods(test_intrinsic)) == 2
        @test Base.infer_return_type(test_intrinsic, Tuple{Int8, Type{Float32}}) === Float32
        # A call whose result is unused has to survive optimization.
        unused(x) = (test_intrinsic(x); x)
        @test occursin("test_intrinsic", string(only(code_typed(unused, Tuple{Int}))))
        @test_throws "@intrinsic expects" @macroexpand IRON.@intrinsic f(x)
    end

    @testset "compiled design packing" begin
        xclbin, insts = rand(UInt8, 37), rand(UInt8, 16)
        packed = IRON.pack_design(xclbin, insts)
        @test IRON.unpack_design(packed) == (xclbin, reinterpret(UInt32, insts))
        @test IRON.unpack_design(IRON.pack_design(UInt8[], UInt8[])) == (UInt8[], UInt32[])
        @test_throws "truncated" IRON.unpack_design(packed[1:20])
        @test_throws "32-bit words" IRON.unpack_design(packed[1:(end - 1)])
        @test IRON.artifact_identity("/depot/artifacts/" * "0a"^20) == "0a"^20
        @test IRON.artifact_identity("/depot/artifacts/" * "0a"^20 * "/") == "0a"^20
        @test IRON.artifact_identity("/opt/llvm-aie") === nothing
    end

    @testset "aiecc leaves no earlier outputs" begin
        # Outputs of an earlier compile in the same directory must not pass for this
        # one's when aiecc writes none.
        mktempdir() do dir
            mlir = joinpath(dir, "bad.mlir")
            write(mlir, "this is not MLIR")
            xclbin, insts = joinpath(dir, "design.xclbin"), joinpath(dir, "insts.bin")
            write(xclbin, "stale")
            write(insts, "stale")
            # The exception holds the command, environment included; it is not shown.
            failed = try
                redirect_stdio(; stdout = devnull, stderr = devnull) do
                    IRON.aiecc_compile(mlir; workdir = dir, xclbin, insts)
                end
                false
            catch
                true
            end
            @test failed
            @test !isfile(xclbin)
            @test !isfile(insts)
        end
    end

    @testset "builds of the toolchain that are needed" begin
        jll, peano = IRON.mlir_aie_jll, IRON.AIE_LLVM_Toolchain_jll
        @test IRON.check_toolchain(peano.artifact_dir) === nothing
        for package in (jll, peano)
            newer = (package => v"99.0.0+1",)
            message = "$(nameof(package)) $(pkgversion(package)) is loaded and 99.0.0+1 is needed"
            @test_throws message IRON.check_toolchain(peano.artifact_dir; builds = newer)
        end
        # The number of the build counts, and a Peano of the user's own has none.
        exact = pkgversion(jll)
        after = VersionNumber(exact.major, exact.minor, exact.patch, (), (exact.build[1] + 1,))
        @test IRON.check_toolchain(peano.artifact_dir; builds = (jll => exact,)) === nothing
        @test_throws "is needed" IRON.check_toolchain(peano.artifact_dir; builds = (jll => after,))
        @test IRON.check_toolchain("/opt/llvm-aie"; builds = (peano => v"99",)) === nothing
        @test_throws "is needed" IRON.check_toolchain("/opt/llvm-aie"; builds = (jll => v"99",))
    end

    @testset "external tools" begin
        mktempdir() do dir
            log = joinpath(dir, "tool.log")
            # A failure reports the command line and the output, and nothing of
            # the environment the command carries.
            failing = addenv(`sh -c 'echo first; echo oops >&2; exit 3'`, "IRON_TEST_SECRET" => "hunter2")
            failure = try
                IRON.run_tool(failing, log)
                nothing
            catch err
                err
            end
            # Of which the log is known.
            @test failure isa IRON.ToolFailure && failure.log == abspath(log)
            message = sprint(showerror, failure)
            @test occursin("sh -c", message) && occursin("exit status 3", message)
            @test occursin("first\noops", message) && occursin(log, message)
            @test !occursin("hunter2", message) && !occursin("IRON_TEST_SECRET", message)
            @test !occursin("setenv", message)
            @test read(log, String) == "first\noops\n"
            # Only the end of a long output is shown.
            noisy = `sh -c 'seq 1 100; exit 1'`
            message = try
                IRON.run_tool(noisy, log)
                ""
            catch err
                sprint(showerror, err)
            end
            @test occursin("last 40 lines", message)
            @test occursin("\n61\n", message) && !occursin("\n60\n", message)
            @test IRON.run_tool(`true`, log) === nothing
            # What a tool that succeeds prints is for those who ask for it.
            chatty = `sh -c 'echo wrote; echo warning >&2'`
            shown(; kwargs...) = mktemp() do _, io
                redirect_stderr(() -> IRON.run_tool(chatty, log; kwargs...), io)
                flush(io)
                read(seekstart(io), String)
            end
            @test shown() == ""
            @test read(log, String) == "wrote\nwarning\n"
            @test shown(; show = true) == "wrote\nwarning\n"
            @test_logs (:debug, r"`sh` succeeded") min_level = Base.CoreLogging.Debug IRON.run_tool(chatty, log)
            # A program that cannot be started is named with its arguments, and
            # neither the error nor what is shown as its cause has the
            # environment. The command carries a dummy environment only.
            unstartable(program) = setenv(`$program --flag`, "IRON_TEST_SECRET" => "hunter2")
            noexec = joinpath(dir, "noexec")
            touch(noexec)
            for (program, why) in ((joinpath(dir, "missing"), "no such file"), (noexec, "permission denied"))
                stack = try
                    IRON.run_tool(unstartable(program), log)
                    []
                catch
                    current_exceptions()
                end
                @test length(stack) == 1
                message = sprint(showerror, only(stack).exception)
                @test occursin("could not start `$program --flag`", message) && occursin(why, message)
                @test !occursin("hunter2", message) && !occursin("IRON_TEST_SECRET", message)
            end
        end
    end

    @testset "temporary build directories" begin
        # One that was used is removed, unless an error may name a log in it.
        used = IRON.in_workdir() do dir
            write(joinpath(dir, "aiecc.log"), "built")
            dir
        end
        @test !ispath(used)
        kept = Ref("")
        @test_throws "its output is in" IRON.in_workdir() do dir
            kept[] = dir
            throw(IRON.ToolFailure(joinpath(dir, "aiecc.log"), "the tool failed; its output is in $(joinpath(dir, "aiecc.log"))"))
        end
        @test isdir(kept[])
        rm(kept[]; recursive = true)
        # An error that names the directory for another reason has no use for it.
        @test_throws "nothing in" IRON.in_workdir() do dir
            kept[] = dir
            error("nothing in $dir")
        end
        @test !ispath(kept[])
        # An error that says all there is to say has no use for the directory.
        @test_throws DimensionMismatch IRON.in_workdir() do dir
            kept[] = dir
            throw(DimensionMismatch("4 words for 5"))
        end
        @test !ispath(kept[])
    end

    @testset "closing designs to make room" begin
        # Designs that are not open: closing them finalizes nothing.
        unopened() = IRON.CompiledProgram(add_one_program(), UInt8[], UInt32[])
        designs = IRON.OPEN_DESIGNS
        saved = copy(designs)
        try
            empty!(designs)
            # Designs the GC has collected are skipped, also the last one.
            push!(designs, WeakRef(), WeakRef())
            @test IRON.close_oldest_design!() === nothing && isempty(designs)
            a, b = unopened(), unopened()
            push!(designs, WeakRef(), WeakRef(a), WeakRef(b))
            @test isempty(IRON.close_oldest_design!()) && [w.value for w in designs] == [b]
            # A full device closes the oldest design and tries again; any other
            # error, or one with no design left to close, is passed on.
            full = ErrorException("open: hwctx: $(IRON.DEVICE_FULL)")
            @test IRON.is_device_full(full) && !IRON.is_device_full(ErrorException("busy"))
            tries = Ref(0)
            @test IRON.open_evicting(() -> (tries[] += 1) < 2 ? throw(full) : :opened) === :opened
            @test tries[] == 2 && isempty(designs)
            @test_throws "No space left" IRON.open_evicting(() -> throw(full))
            push!(designs, WeakRef(a))
            @test_throws "busy" IRON.open_evicting(() -> error("busy"))
            @test length(designs) == 1
        finally
            empty!(designs)
            append!(designs, saved)
        end
    end

    @testset "NPUArray host array" begin
        # Built over a plain host array with no device buffer behind it: this exercises
        # the Julia-side array interface and the Adapt mapping without an NPU, and
        # without ever calling into XRT (a `nothing` buffer makes the syncs no-ops).
        a = IRON.NPUArray{Int32, 2}(nothing, zeros(Int32, 2, 3))
        @test a isa IRON.AbstractGPUArray{Int32, 2}
        @test eltype(a) === Int32
        @test size(a) == (2, 3)
        @test ndims(a) == 2
        @test length(a) == 6

        # `fill!` sets every element, with the value converted to the element type.
        @test fill!(a, 7.0) === a
        @test a.data == fill(Int32(7), 2, 3)
        @test_throws InexactError fill!(a, 0.5)
        fill!(a, 0)

        # A host buffer adapts to the kernel-side Tile view it will be compiled
        # against -- the IRON analogue of CuArray -> CuDeviceArray.
        @test IRON.kernelconvert(a) === Tile{Int32, Tuple{2, 3}}

        # Scalar access is guarded off by default (assertscalar fires before the
        # buffer is touched); under @allowscalar it reaches the host mapping, the
        # syncs around it being no-ops without a device buffer.
        @test_throws Exception a[1, 1]
        @test hasmethod(getindex, Tuple{typeof(a), Int, Int})
        @test hasmethod(setindex!, Tuple{typeof(a), Int32, Int, Int})
        @allowscalar begin
            @test a[1, 1] == 0
            a[2, 3] = 7
            @test a[2, 3] == 7
            a[2, 3] = 0
        end

        # Show renders through a single host copy (the GPUArrays convention), never
        # scalar-indexing the buffer: the compact form matches the host array's, and
        # the multi-line form prefixes it with a "2×3 NPUArray{...}" summary.
        @test sprint(show, a) == sprint(show, Array(a))
        @test occursin("NPUArray", sprint(show, MIME("text/plain"), a))
        @test occursin("2×3", sprint(show, MIME("text/plain"), a))
    end

    @testset "launch arguments are checked" begin
        host(A) = IRON.NPUArray{eltype(A), ndims(A)}(nothing, A)
        p = add_one_program()
        @test IRON.check_arguments(p, (host(zeros(Int32, 1024)), host(zeros(Int32, 1024)))) === nothing
        # The shape is free: the design sees the column-major storage.
        @test IRON.check_arguments(p, (host(zeros(Int32, 32, 32)), host(zeros(Int32, 1024)))) === nothing
        @test_throws "takes 2 buffers, got 1" IRON.check_arguments(p, (host(zeros(Int32, 1024)),))
        @test_throws "buffer 2 of the design is a Tile{Int32, Tuple{1024}} (1024 elements of Int32), but the array passed for it has 1000 elements of Int32" IRON.check_arguments(
            p, (host(zeros(Int32, 1024)), host(zeros(Int32, 1000)))
        )
        @test_throws "has 1024 elements of Float32" IRON.check_arguments(
            p, (host(zeros(Float32, 1024)), host(zeros(Int32, 1024)))
        )
    end

    @testset "kernel lowering" begin
        ir = lower(add_one, Tuple{Buf, Buf})
        # The loop and the arithmetic survive as ops rather than being folded away:
        # if the load were not opaque to inference, the whole body would vanish.
        @test occursin("scf.for", ir)
        @test occursin("memref.load", ir)
        @test occursin("memref.store", ir)
        @test occursin("arith.addi", ir)

        # The add is on i32, not on the index type of the loop counter. Sharing one
        # constant between the two would be a type error, since Julia considers
        # `Int32(1)` and `1` equal but MLIR does not.
        @test occursin("arith.constant 1 : i32", ir)

        # A dead comparison, left behind by turning the loop's exit test into scf.for
        # bounds, is not emitted.
        @test !occursin("arith.cmpi", ir)
    end

    @testset "extents of a tile" begin
        # They are constants, so that a kernel need not take them as parameters.
        T = Tile{Int32, Tuple{6, 4}}
        ir = lower(Tuple{T, T}) do a, b
            for j in axes(a)[2], i in 1:size(a, 1)
                b[i, j] = a[i, j] + Int32(length(b) + ndims(b))
            end
            return nothing
        end
        @test occursin("arith.constant 26 : i32", ir) && count("scf.for", ir) == 2
        # The bounds of the loops, which end before 6 + 1 and 4 + 1.
        @test occursin("arith.constant 7 : index", ir) && occursin("arith.constant 5 : index", ir)
    end

    @testset "globals" begin
        ir = lower(adds_const_global, Tuple{Buf, Buf})
        @test occursin("arith.constant 77 : i32", ir)
        @test_throws "can only read constant globals" lower(adds_mutable_global, Tuple{Buf, Buf})
    end

    @testset "unsupported kernels are rejected" begin
        @test_throws "must return nothing" lower(returns_value, Tuple{Buf})
        here = @__FILE__
        @test_throws ["no lowering registered for unknown_op", "at $here:$UNKNOWN_OP_LINE"] lower(
            calls_unknown, Tuple{Buf, Buf}
        )
        @test_throws ["no lowering registered for unknown_op", "at $here:$INLINED_UNKNOWN_OP_LINE"] lower(
            calls_unknown_inlined, Tuple{Buf, Buf}
        )
        @test_throws "not known when compiling at $here:$UNKNOWN_FUNCTION_LINE" lower(
            calls_unknown_function, Tuple{Buf, Buf}
        )
        @test_throws ["no lowering for core.return", "at $here:$EARLY_RETURN_LINE"] lower(
            returns_early, Tuple{Buf, Buf}
        )
        @test_throws ["no lowering for core.loop", "at $here:$CHECKED_COUNTER_LINE"] lower(
            checked_counter!, Tuple{Buf, Buf}
        )
        @test_throws "cannot construct a var\"#copies_through_closure" lower(
            copies_through_closure, Tuple{Buf, Buf}
        )
        @test_throws "cannot compile a call of a Tile{Int32, Tuple{1024}}" lower(
            calls_tile, Tuple{Buf, Buf}
        )
        @test_throws ["no lowering for core.loop", "through a `break`"] lower(breaks_early, Tuple{Buf, Buf})
        @test_throws ["no lowering for core.loop", "count up by a step that is a constant"] lower(counts_down, Tuple{Buf, Buf})
        @test_throws ["no lowering for core.loop", "a step known only at run time"] lower(steps_at_run_time, Tuple{Buf, Buf})
        @test_throws ["no lowering for core.loop", "`&&` in the condition of a `while`"] lower(while_and, Tuple{Buf, Buf})
        @test_throws ["no lowering for core.loop", "`i % Int32` for `Int32(i)`"] lower(checked_counter!, Tuple{Buf, Buf})
        # The error names the call that has no method, inside whatever functions.
        @test_throws ["always throws: `log` has no method for (Vec{16, Int32})", "at $here:$LOGARITHM_LINE"] lower(
            takes_logarithm!, Tuple{Buf, Buf}
        )
        @test_throws "always throws: `Halves` has no method for (Int32, Int32)" lower(constructs_halves!, Tuple{Buf, Buf})
        # A check that throws on purpose is not what is wrong with the kernel.
        @test_throws "always throws: `log` has no method for (Vec{16, Int32})" lower(Tuple{Buf, Buf}) do a, b
            checked_logarithm(vload(Vec{16, Int32}, a, 1), a[1])
            return nothing
        end
        @test_throws "always throws: it throws a DomainError" lower((a, b) -> rejects(a[1]), Tuple{Buf, Buf})
        # What says what is wrong comes before a function without a method that is all a branch does.
        @test_throws "always throws: the tiles do not fit at" lower(Tuple{Buf, Buf}) do a, b
            v = vload(Vec{16, Int32}, a, 1)
            a[1] > 0 && log(v)
            b[1] = a[2]
            IRON.kernel_problem("the tiles do not fit")
        end
        # It is an error also where the kernel calls it on some ways only.
        problem = IRON.kernel_problem
        @test_throws "IRON: the tiles do not fit at" lower((a, b) -> (a[1] > 0 && problem("the tiles do not fit"); nothing), Tuple{Buf, Buf})
        # A function is inlined whatever its size.
        @test count("arith.muli", lower(calls_large_function!, Tuple{Buf, Buf})) == 4000
        # A `while` loop is supported.
        @test occursin("scf.while", lower(copies_until_zero, Tuple{Buf, Buf}))
    end

    @testset "unsupported designs are rejected" begin
        # Two workers that both produce one FIFO: its objects would have no single
        # owner, so this must not silently emit a module.
        two_producers = let rt = Runtime(), f = ObjectFifo{Buf}("in"), g = ObjectFifo{Buf}("out")
            start!(rt, Worker(add_one, [consumer(f), producer(g)]))
            start!(rt, Worker(add_one, [consumer(f), producer(g)]))
            fill!(rt, producer(f), 1)
            drain!(rt, consumer(g), 2)
            Program(npu2, rt, [Buf, Buf])
        end
        @test_throws "has 2 producers" generate_mlir(two_producers)

        # A FIFO nothing reads would stall its producer after `depth` objects.
        unread = let rt = Runtime(), f = ObjectFifo{Buf}("in"), g = ObjectFifo{Buf}("mid")
            start!(rt, Worker(add_one, [consumer(f), producer(g)]))
            fill!(rt, producer(f), 1)
            Program(npu2, rt, [Buf])
        end
        @test_throws "has no consumer" generate_mlir(unread)
    end

    @testset "generated module" begin
        mlir = generate_mlir(add_one_program())

        # Device and tiles: one core, plus one shim per host transfer.
        @test occursin("device = 8 : i32", mlir)      # npu2
        @test occursin("tile_type = 0 : i32", mlir)   # CoreTile
        @test count("tile_type = 2 : i32", mlir) == 2 # two ShimNOCTiles

        # Both FIFOs exist, and the core sees `in` as a consumer (port 1) and `out`
        # as a producer (port 0).
        @test occursin("sym_name = \"in\"", mlir)
        @test occursin("sym_name = \"out\"", mlir)
        @test occursin("objFifo_name = @in, port = 1 : i32", mlir)
        @test occursin("objFifo_name = @out, port = 0 : i32", mlir)

        # The drained task issues a token and is awaited; the filled one is freed.
        @test occursin("alloc = @out, issue_token = true", mlir)
        @test occursin("aiex.dma_await_task", mlir)
        @test occursin("aiex.dma_free_task", mlir)

        # The kernel is inlined into the core rather than called.
        @test occursin("aie.core", mlir)
        @test occursin("memref.load", mlir)
    end

    @testset "matmul over element types" begin
        # One generic kernel, instantiated per element type: the arithmetic op and
        # its MLIR type follow the tile's element type with no per-type code.
        cases = (
            Int32 => ("arith.muli", "arith.addi", "i32"),
            Float16 => ("arith.mulf", "arith.addf", "f16"),
            BFloat16 => ("arith.mulf", "arith.addf", "bf16"),
            Float32 => ("arith.mulf", "arith.addf", "f32"),
            Float64 => ("arith.mulf", "arith.addf", "f64"),
        )
        for (T, (mul, add, mlir_ty)) in cases
            S = Tile{T, Tuple{4, 4}}
            ir = lower(matmul!, Tuple{S, S, S})
            @test occursin("memref<4x4x$mlir_ty>", ir)
            @test occursin("$mul %", ir)
            @test occursin("$add %", ir)
            # The accumulator is carried by the k loop rather than through memory.
            @test occursin(Regex("scf\\.for.*iter_args.*-> \\($mlir_ty"), ir)
        end
    end

    @testset "scalar floats on a core" begin
        # The core compiler's own f32 add and subtract are not correctly rounded,
        # and its f32 -> bf16 and f16 conversions are wrong; a core calls
        # compiler-rt for them instead.
        S(T) = Tile{T, Tuple{4, 4}}
        f32 = generate_mlir(kernel_program(matmul!, S(Float32), S(Float32), S(Float32)))
        @test occursin(r"\"func\.call\"\(%\w+, %\w+\) <\{callee = @__addsf3\}> : \(f32, f32\) -> f32", f32)
        @test occursin("func.func private @__addsf3(f32, f32) -> f32", f32)
        # Peano calls compiler-rt for the multiply itself.
        @test occursin(r"arith\.mulf .* : f32", f32)
        @test !occursin("arith.addf", f32)
        @test !occursin("iron.external_call", f32)

        # bf16 and f16 are computed in f32 and rounded once to the narrow type.
        bf16 = generate_mlir(kernel_program(matmul!, S(BFloat16), S(BFloat16), S(BFloat16)))
        @test occursin(r"arith\.extf .* : bf16 to f32", bf16)
        @test occursin(r"arith\.mulf .* : f32", bf16)
        @test occursin("callee = @__truncsfbf2}> : (f32) -> bf16", bf16)
        @test !occursin(r"arith\.(add|mul)f .* : bf16", bf16)
        f16 = generate_mlir(kernel_program(matmul!, S(Float16), S(Float16), S(Float16)))
        @test occursin("callee = @__extendhfsf2}> : (f16) -> f32", f16)
        @test occursin("callee = @__truncsfhf2}> : (f32) -> f16", f16)
        @test !occursin("arith.extf", f16)
        @test occursin("func.func private @__extendhfsf2(f16) -> f32", f16)

        V(T) = Tile{T, Tuple{16}}
        @test occursin("callee = @__subsf3", generate_mlir(kernel_program(differences!, V(Float32), V(Float32), V(Float32))))
        # A quotient `1 / x` is no approximate inverse either.
        quotients = generate_mlir(kernel_program(quotients!, V(Float32), V(Float32), V(Float32)))
        @test count("callee = @__divsf3", quotients) == 2 && !occursin("arith.divf", quotients)
        # f64 is all compiler-rt calls in the core compiler already.
        @test occursin(r"arith\.subf .* : f64", generate_mlir(kernel_program(differences!, V(Float64), V(Float64), V(Float64))))
        # From an integer through f32, which rounds a wide one to odd first.
        narrowed = generate_mlir(kernel_program(to_bf16!, V(Int32), V(Int32), V(BFloat16)))
        @test occursin(r"arith\.sitofp .* : i32 to f32", narrowed) && occursin("callee = @__truncsfbf2", narrowed)
        @test count("arith.select", narrowed) == 2
        narrowed = generate_mlir(kernel_program(to_bf16_unsigned!, V(UInt32), V(UInt32), V(BFloat16)))
        @test occursin(r"arith\.uitofp .* : i32 to f32", narrowed)
        # From bf16 to an unsigned integer: widened exactly, then converted.
        unsigned = generate_mlir(kernel_program(from_bf16_unsigned!, V(UInt32), V(UInt32), V(BFloat16)))
        @test occursin(r"arith\.extf .* : bf16 to f32", unsigned)
        @test occursin(r"arith\.fptoui .* : f32 to i32", unsigned)
        @test !occursin(r"arith\.fptoui .* : bf16", unsigned)

        # A kernel compiled for the host keeps `arith`.
        @test occursin(r"arith\.addf .* : f32", lower(matmul!, Tuple{S(Float32), S(Float32), S(Float32)}))
    end

    @testset "multi-dimensional indexing" begin
        ir = lower(
            matmul!, Tuple{
                Tile{Float32, Tuple{4, 8}}, Tile{Float32, Tuple{8, 2}}, Tile{Float32, Tuple{4, 2}},
            }
        )
        # Two subscripts per access, and the non-square shapes stay distinct. The
        # memref shapes are the tile shapes reversed: a column-major tile lowers to
        # the row-major memref of the reversed extents.
        @test occursin(r"memref\.load %\w+\[%\w+, %\w+\] : memref<8x4xf32>", ir)
        @test occursin(r"memref\.load %\w+\[%\w+, %\w+\] : memref<2x8xf32>", ir)
        # The stored value is `%N#0`: the accumulator comes out of the k loop, which
        # carries more than one result.
        @test occursin(r"memref\.store %[\w#]+, %\w+\[%\w+, %\w+\] : memref<2x4xf32>", ir)

        @test_throws "takes 2 subscripts, got 1 at $(@__FILE__):$BAD_RANK_LINE" lower(
            bad_rank, Tuple{Tile{Float32, Tuple{4, 4}}, Tile{Float32, Tuple{4, 4}}}
        )
    end

    @testset "microfloat formats" begin
        ctx = context()
        MF = IRON.MicrofloatFormat
        @test IRON.microfloat_format(Float32) === nothing
        @test IRON.microfloat_format(Float8_E4M3FN) === MF{1, 4, 3, 7, :nan_all_ones}()
        @test IRON.microfloat_format(Float8_E5M2) === MF{1, 5, 2, 15, :ieee}()
        @test IRON.microfloat_format(DLFP8Types.Float8_E4M3FNUZ) ===
            MF{1, 4, 3, 8, :nan_negative_zero}()
        @test IRON.microfloat_format(Microfloats.Float8_E8M0FNU) ===
            MF{0, 8, 0, 127, :nan_all_ones}()
        @test IRON.microfloat_format(Microfloats.Float6_E3M2FN) === MF{1, 3, 2, 3, :none}()

        @testset "$F" for F in MICROFLOATS
            format = IRON.microfloat_format(F)
            S, E, M = typeof(format).parameters
            @test IRON.check_bf16_subset(format) === nothing

            # LLVM has no float under 16 bits: a tile is bytes, decoded in the kernel.
            @test string(IRON.mlir_eltype(ctx, F)) == "i8"
            @test IRON.bitwidth(F) == 8

            # The decoder agrees with the package's own conversion on every byte.
            # That conversion is to Float32; the half of it BFloat16 lacks being
            # zero is what makes the format a subset of BFloat16.
            want = [reinterpret(UInt32, Float32(reinterpret(F, c))) for c in 0x00:0xff]
            @test all(u -> isnan_bits(u) || iszero(u % UInt16), want)
            got = [decoded_bits(format, c) for c in 0x00:0xff]
            @test all(zip(got, want)) do (g, w)
                isnan_bits(w) ? isnan_bits(g) : UInt32(g) << 16 == w
            end

            ir = lower(Tuple{Tile{F, Tuple{64}}, Tile{BFloat16, Tuple{64}}}) do a, o
                for i in 1:32:64
                    vstore!(Vec{32, BFloat16}(vload(Vec{32, F}, a, i)), o, i)
                end
            end
            @test occursin("memref<64xi8>", ir)
            # Bytes widen to 16-bit lanes, are rearranged with integer operations
            # and reinterpreted: no float conversion is involved.
            @test occursin(r"vector\.load .*, vector<32xi8>", ir)
            @test count("arith.extsi", ir) == 1
            @test occursin(r"arith\.extsi .*: vector<32xi8> to vector<32xi16>", ir)
            @test count("arith.bitcast", ir) == 1
            @test occursin(r"arith\.bitcast .*: vector<32xi16> to vector<32xbf16>", ir)
            @test !occursin("arith.extf", ir)
            @test !occursin(r"arith\.muli .*vector", ir)
            # One minimum per class of subnormals and a select for zero, or a select
            # for the smallest code of a format without significand bits, and one
            # for the non-finite codes of a format that has them. The sign of a
            # code that fills its byte is the top bit of the widened lane; one
            # further down is selected on rather than shifted up.
            nonfinite = typeof(format).parameters[5] === :none ? 0 : 1
            far_sign = S == 1 && E + M < 7 ? 1 : 0
            # A class whose formula can pass 2^15 is selected by a comparison.
            classes = IRON.classes_fit(format) ? 0 : M
            @test count("arith.select", ir) == 1 + nonfinite + far_sign + classes
            @test count("arith.minsi", ir) == M - classes

            # Nothing else converts: not one element, not another lane count, not
            # to another float type, and not to the microfloat.
            @test_throws "has no scalar conversion" lower(
                matmul_fp8!, Tuple{
                    Tile{F, Tuple{2, 2}}, Tile{F, Tuple{2, 2}}, Tile{Float32, Tuple{2, 2}},
                }
            )
            @test_throws "its only conversion is from a `Vec{32}`" lower(
                (a, o) -> vstore!(vconvert(Vec{16, BFloat16}, vload(Vec{16, F}, a, 1)), o, 1),
                Tuple{Tile{F, Tuple{64}}, Tile{BFloat16, Tuple{64}}},
            )
            @test_throws "its only conversion is" lower(
                (a, o) -> vstore!(Vec{32, Float16}(vload(Vec{32, F}, a, 1)), o, 1),
                Tuple{Tile{F, Tuple{64}}, Tile{Float16, Tuple{64}}},
            )
            @test_throws "nothing converts to it" lower(
                (a, o) -> vstore!(Vec{32, F}(vload(Vec{32, BFloat16}, a, 1)), o, 1),
                Tuple{Tile{BFloat16, Tuple{64}}, Tile{F, Tuple{64}}},
            )
        end

        @testset "formats outside the packages" begin
            # Subnormals that are subnormal in BFloat16 too, down to its smallest.
            format = MF(; exponent = 4, significand = 3, bias = 127, nonfinite = :none)
            @test IRON.check_bf16_subset(format) === nothing
            for c in 0x00:0xff
                e, m = (c >> 3) & 0x0f, c & 0x07
                value = e == 0 ? m / 8 * 2.0^(1 - 127) : (1 + m / 8) * 2.0^(e - 127)
                want = reinterpret(UInt32, Float32(c >> 7 == 1 ? -value : value))
                @test UInt32(decoded_bits(format, c)) << 16 == want
            end

            # A format that is not a subset of BFloat16 is rejected, not approximated.
            @test_throws "below BFloat16's" IRON.check_bf16_subset(
                MF(; exponent = 4, significand = 3, bias = 128, nonfinite = :none)
            )
            @test_throws "BFloat16 ends below 2^128" IRON.check_bf16_subset(
                MF(; sign = 0, exponent = 8, significand = 0, nonfinite = :none)
            )
            @test_throws "does not fit the byte" IRON.check_bf16_subset(
                MF(; exponent = 5, significand = 3, nonfinite = :ieee)
            )
            @test_throws "cannot be decoded to BFloat16: it reaches 2^227" lower(
                (a, o) -> vstore!(Vec{32, BFloat16}(vload(Vec{32, TooLarge}, a, 1)), o, 1),
                Tuple{Tile{TooLarge, Tuple{64}}, Tile{BFloat16, Tuple{64}}},
            )
        end
    end

    @testset "packed microfloats" begin
        F4, F6a, F6b = Microfloats.Float4_E2M1FN, Microfloats.Float6_E2M3FN, Microfloats.Float6_E3M2FN
        raw(x) = Microfloats.raw_bits(x)
        code(F, c) = Microfloats.from_raw_bits(F, UInt8(c))
        byte(p, i...) = reinterpret(UInt8, parent(p)[i...])

        @test packed_size(F4, 128, 3) == (64, 3)
        @test packed_size(F6a, (256, 3)) == (192, 3)
        @test_throws "groups of 64 codes" packed_size(F4, 96)
        @test_throws "groups of 128 codes" packed_size(F6b, 64, 2)
        @test_throws "fills its byte" packed_size(Float8_E5M2, 64)
        @test_throws "is not a microfloat" packed_size(Float32, 64)
        @test_throws "groups of 96 bytes" PackedArray(zeros(Packed{F6a}, 64))
        @test string(IRON.mlir_eltype(context(), Packed{F4})) == "i8"

        @test packed_size(Float7_E3M3FN, 256) == (224,)
        @testset "$F" for F in (F4, F6a, F6b, Float7_E3M3FN)
            bits = Microfloats.bitwidth(F)
            group = 32 * IRON.codes_per_unit(bits)
            # Every code in every position of a group, in two columns.
            A = [code(F, (i + 5j) % 2^bits) for i in 1:(group * 2^bits), j in 1:2]
            p = pack(A)
            @test p isa PackedArray{F, 2}
            @test size(p) == size(A)
            @test size(parent(p)) == packed_size(F, size(A))
            @test raw.(unpack(p)) == raw.(A)
            @test raw.(unpack(parent(p))) == raw.(A)
            @test raw.(PackedArray(parent(p))) == raw.(A)
            # Writing one code leaves the others alone.
            q = pack(A)
            q[group + 3, 2] = code(F, 2^bits - 1)
            q[group + 35, 2] = code(F, 0)
            B = copy(A)
            B[group + 3, 2] = code(F, 2^bits - 1)
            B[group + 35, 2] = code(F, 0)
            @test raw.(q) == raw.(B)

            # The decoder takes a code from where it is packed: above the spare bits
            # of a sign-extended byte, whatever those bits hold.
            format = IRON.microfloat_format(F)
            spare = 8 - bits
            @test all(
                decoded_bits(format, UInt8(c)) == reinterpret(
                    UInt16, IRON.bf16_bits(
                        format, Int16(reinterpret(Int8, UInt8(c << spare | junk))), Val(spare)
                    )
                )
                    for c in 0:(2^bits - 1), junk in 0:(2^spare - 1)
            )
            # So it does with the sign read from the top of the lane, where the
            # sign extension of the byte has put a copy.
            @test all(
                decoded_bits(format, UInt8(c)) == reinterpret(
                    UInt16, IRON.bf16_bits(
                        format, Int16(reinterpret(Int8, UInt8(c << spare | junk))), Val(spare),
                        IRON.extended_sign(7),
                    )
                )
                    for c in 0:(2^bits - 1), junk in 0:(2^spare - 1)
            )
        end

        # Two 4-bit codes to a byte: code j low, code j + 32 high.
        p = pack([code(F4, (i * 7) % 16) for i in 1:64])
        @test all(byte(p, j) == raw(p[j]) | raw(p[j + 32]) << 4 for j in 1:32)
        # Four 6-bit codes to three bytes: codes j + 32, j + 64 and j + 96 in the
        # upper bits of bytes j, j + 32 and j + 64, and code j in the bits below.
        p = pack([code(F6a, (i * 11) % 64) for i in 1:128])
        @test all(byte(p, j + 32m) >> 2 == raw(p[j + 32(m + 1)]) for j in 1:32, m in 0:2)
        @test all(
            raw(p[j]) == byte(p, j) & 0x03 | (byte(p, j + 32) & 0x03) << 2 |
                (byte(p, j + 64) & 0x03) << 4 for j in 1:32
        )

        ir = lower(Tuple{Tile{Packed{F4}, Tuple{64}}, Tile{BFloat16, Tuple{128}}}) do a, o
            for g in 0:1
                vstore!(vunpack(Vec{32, BFloat16}, a, 1, 32g + 1), o, 64g + 1)
                vstore!(vunpack(Vec{32, BFloat16}, a, 2, 32g + 1), o, 64g + 33)
            end
        end
        @test occursin("memref<64xi8>", ir)
        @test count("vector.load", ir) == 2
        @test count("arith.bitcast", ir) == 2
        # The decoder shifts left only.
        @test !occursin("arith.shr", ir)
        @test !occursin("scf.if", ir)

        ir = lower(Tuple{Tile{Packed{F6b}, Tuple{96, 2}}, Tile{BFloat16, Tuple{128, 2}}}) do a, o
            for q in 1:2
                vstore!(vunpack(Vec{32, BFloat16}, a, 1, 1, q), o, 1, q)
                vstore!(vunpack(Vec{32, BFloat16}, a, 2, 1, q), o, 33, q)
                vstore!(vunpack(Vec{32, BFloat16}, a, 3, 1, q), o, 65, q)
                vstore!(vunpack(Vec{32, BFloat16}, a, 4, 1, q), o, 97, q)
            end
        end
        @test occursin("memref<2x96xi8>", ir)
        # The first run gathers its code from all three byte vectors.
        @test count("vector.load", ir) == 6
        @test count("arith.bitcast", ir) == 4
        @test !occursin("arith.shr", ir)

        # Eight 7-bit codes to seven bytes: the first run gathers a bit from each.
        ir = lower(Tuple{Tile{Packed{Float7_E3M3FN}, Tuple{224}}, Tile{BFloat16, Tuple{256}}}) do a, o
            vstore!(vunpack(Vec{32, BFloat16}, a, 1, 1), o, 1)
            vstore!(vunpack(Vec{32, BFloat16}, a, 8, 1), o, 225)
        end
        @test count("vector.load", ir) == 8
        @test count("arith.bitcast", ir) == 2

        O = Tile{BFloat16, Tuple{64}}
        first_run(a, o) = vstore!(vunpack(Vec{32, BFloat16}, a, 1, 1), o, 1)
        @test_throws "named by a literal from 1 to 2, not 3" lower(
            (a, o) -> vstore!(vunpack(Vec{32, BFloat16}, a, 3, 1), o, 1),
            Tuple{Tile{Packed{F4}, Tuple{64}}, O},
        )
        @test_throws "unpack to Vec{32, BFloat16}" lower(
            (a, o) -> vstore!(vunpack(Vec{16, BFloat16}, a, 1, 1), o, 1),
            Tuple{Tile{Packed{F4}, Tuple{64}}, O},
        )
        @test_throws "not a multiple of the 96 bytes" lower(first_run, Tuple{Tile{Packed{F6a}, Tuple{64}}, O})
        @test_throws "fills its byte" lower(first_run, Tuple{Tile{Packed{Float8_E5M2}, Tuple{64}}, O})
        @test_throws "is not a tile of `Packed` codes" lower(first_run, Tuple{Tile{F4, Tuple{64}}, O})
        # A group starts on a vector boundary.
        @test_throws "starts at element offset 16" lower(
            (a, o) -> vstore!(vunpack(Vec{32, BFloat16}, a, 1, 17), o, 1),
            Tuple{Tile{Packed{F4}, Tuple{64}}, Tile{BFloat16, Tuple{64}}},
        )
    end

    @testset "MX blocks" begin
        ELEMENTS = (
            Microfloats.Float8_E4M3FN, Microfloats.Float8_E5M2, Float8_E4M3FN, Float8_E5M2,
            Microfloats.Float6_E2M3FN, Microfloats.Float6_E3M2FN, Microfloats.Float4_E2M1FN,
            Int8,
        )
        byte(mx, i...) = reinterpret(UInt8, parent(mx)[i...])

        @test mx_size(Float8_E5M2, 2048, 3) == (2112, 3)
        @test mx_size(Microfloats.Float6_E3M2FN, 1024) == (800,)
        @test mx_size(Microfloats.Float4_E2M1FN, (1024, 2)) == (544, 2)
        @test mx_size(Int8, 1024) == (1056,)
        @test_throws "superblocks of 1024 values" mx_size(Float8_E5M2, 512)
        @test_throws "neither a microfloat nor Int8" mx_size(Float32, 1024)
        @test_throws "zero or normal numbers in BFloat16" mx_size(Microfloats.Float8_E8M0FNU, 1024)
        @test_throws "superblocks of 544 bytes" MXArray(zeros(MX{Microfloats.Float4_E2M1FN}, 1024))
        @test string(IRON.mlir_eltype(context(), MX{Float8_E5M2})) == "i8"

        # The value of an element under a scale, by the rules of the specification.
        @test IRON.mx_value(0x7f, Float8_E5M2(1.5f0)) === 1.5f0
        @test IRON.mx_value(0x82, Float8_E5M2(-1.5f0)) === -12.0f0
        @test IRON.mx_value(0x00, Float8_E5M2(1.0f0)) === ldexp(1.0f0, -127)
        @test IRON.mx_value(0xff, Float8_E5M2(1.0f0)) === NaN32
        @test IRON.mx_value(0x10, Float8_E5M2(Inf32)) === Inf32
        @test isnan(IRON.mx_value(0x10, Float8_E5M2(NaN32)))
        @test IRON.mx_value(0xfe, Float8_E5M2(4.0f0)) === Inf32
        @test IRON.mx_value(0x00, Float8_E5M2(-0.0f0)) === -0.0f0

        # What a kernel makes of a value: the BFloat16 it is, infinity beyond the
        # largest, and zero for a nonzero value below the smallest normal number.
        function decoded(v::Float32)
            u = reinterpret(UInt32, v)
            isnan(v) && return 0x7fc0
            (v != 0 && abs(v) < floatmin(Float32)) && return UInt16((u >> 16) & 0x8000)
            iszero(u % UInt16) || error("MX value $v is not a BFloat16")
            return (u >> 16) % UInt16
        end

        @testset "$F" for F in ELEMENTS
            format = IRON.check_mx(F)
            bits = IRON.code_bits(format)
            ncodes = 2^bits
            element(c) = IRON.from_code_byte(F, UInt8(c))

            # The scaling a kernel runs, on every code under every scale.
            wrong = 0
            for x in 0x00:0xff, c in 0:(ncodes - 1)
                want = decoded(IRON.mx_value(x, element(c)))
                got = reinterpret(
                    UInt16, IRON.mx_scaled(
                        format, IRON.bf16_bits(format, Int16(reinterpret(Int8, UInt8(c)))), Int16(x),
                    )
                )
                wrong += !(isnan_bits(want) ? isnan_bits(got) : got == want)
            end
            @test wrong == 0

            # Scales and elements go in and come back out, and index as values.
            rng = Xoshiro(1)
            scales = UInt8.(rand(rng, 100:150, 64, 2))
            codes = [element(rand(rng, 0:(ncodes - 1))) for _ in 1:2048, _ in 1:2]
            mx = MXArray(scales, codes)
            @test size(mx) == (2048, 2)
            @test size(parent(mx)) == mx_size(F, 2048, 2)
            @test IRON.scales(mx) == scales
            @test IRON.code_byte.(IRON.elements(mx)) == IRON.code_byte.(codes)
            @test all(
                isequal(mx[i, j], IRON.mx_value(scales[(i - 1) ÷ 32 + 1, j], codes[i, j]))
                    for i in 1:2048, j in 1:2
            )
            @test MXArray(parent(mx)) == mx || any(isnan, mx)
            # A superblock starts with its 32 scales.
            @test all(byte(mx, b, 2) == scales[b, 2] for b in 1:32)
            @test all(byte(mx, size(parent(mx), 1) ÷ 2 + b, 1) == scales[32 + b, 1] for b in 1:32)

            # Conversion divides a block by the largest power of two up to its
            # largest magnitude, over the largest power of two in the element type.
            # Values that are elements times a power of two convert exactly unless
            # that takes the largest one past the largest element.
            largest = IRON.largest_element(F)
            values = [IRON.element_value(element(rand(rng, 0:(ncodes - 1)))) for _ in 1:1024]
            values = ifelse.(isfinite.(values) .& (abs.(values) .<= largest), values, 1.0f0)
            values[1:32] .= 0
            values[33] = largest
            quantized = MXArray{F}(values .* 2.0f0^-20)
            peaks = [maximum(abs, values[(32b - 31):(32b)]) for b in 1:32]
            fits = [significand(peak) <= significand(largest) for peak in peaks]
            @test all(
                quantized[i] == values[i] * 2.0f0^-20 for b in findall(fits) for i in (32b - 31):(32b)
            )
            @test fits[1] && fits[2] && count(fits) >= 16
            # A block whose largest magnitude does not fit has it clamped.
            @test all(
                abs(quantized[(32b - 31):(32b)][argmax(abs.(values[(32b - 31):(32b)]))]) ==
                    largest / 2.0f0^exponent(largest) * 2.0f0^(exponent(peaks[b]) - 20)
                    for b in findall(!, fits)
            )
            @test IRON.scales(quantized)[2] == 127 - 20
            @test IRON.scales(quantized)[1] == 0
            @test IRON.check_bf16_exact(quantized) === nothing
            @test_throws "built from finite values" MXArray{F}(fill(Inf32, 1024))
            @test_throws "one per 32 elements" MXArray(zeros(UInt8, 31), fill(element(0), 1024))

            # A nonzero value below BFloat16's normal range is not uploaded.
            tiny = MXArray(zeros(UInt8, 32), fill(element(1), 1024))
            @test_throws "is below 2^-126" IRON.check_bf16_exact(tiny)
        end

        # E4M3FN has no 1.875 x 2^8: its top binade ends at 1.75 x 2^8 = 448. A block
        # whose largest magnitude is 240 = 1.875 x 2^7 gets the scale 2^-1, under
        # which 240 would be the element 480 and is clamped to 448, so it reads 224.
        # The rest of the block is exact.
        for F in (Float8_E4M3FN, Microfloats.Float8_E4M3FN)
            block = zeros(Float32, 1024)
            block[1:4] .= (240, -240, 1, 0.0234375)
            mx = MXArray{F}(block)
            @test IRON.scales(mx)[1] == 126
            @test mx[1:4] == Float32[224, -224, 1, 0.0234375]
            @test Float32.(IRON.elements(mx)[1:4]) == Float32[448, -448, 2, 0.046875]
            # With 224 as the largest magnitude the same scale loses nothing.
            block[1:2] .= (224, -224)
            @test MXArray{F}(block) == block
            @test IRON.scales(MXArray{F}(block))[1] == 126
            # Without the clamp the block takes the next scale, under which 240 is
            # an element, and here nothing else is lost.
            block[1:2] .= (240, -240)
            exact = MXArray{F}(block; clamp = false)
            @test IRON.scales(exact)[1] == 127 && exact == block
            @test Float32.(IRON.elements(exact)[1:4]) == Float32[240, -240, 1, 0.0234375]
            # A peak that rounds to the largest element is not clamped, and what
            # fits is converted the same either way.
            block[1:2] .= (230, -224)
            @test MXArray{F}(block; clamp = false) == MXArray{F}(block)
            @test MXArray{F}(block; clamp = false)[1] == 224
            # Halfway between 448 and 480, 464 rounds to the even 448: not clamped.
            block[1:2] .= (232, -224)
            @test IRON.scales(MXArray{F}(block; clamp = false))[1] == 126
            @test MXArray{F}(block; clamp = false)[1] == 224
        end

        # E5M2's largest element is 1.75 x 2^15, odd in its last bit, so the peak
        # halfway to 2^16 rounds to 2^16 and is clamped: without the clamp the block
        # takes the next scale, under which 1.875 x 2^15 rounds to 2^16 as well.
        for F in (Float8_E5M2, Microfloats.Float8_E5M2)
            block = zeros(Float32, 1024)
            block[1] = 1.875f0 * 2.0f0^15
            @test IRON.scales(MXArray{F}(block))[1] == 127 && MXArray{F}(block)[1] == 1.75f0 * 2.0f0^15
            @test IRON.scales(MXArray{F}(block; clamp = false))[1] == 128
            @test MXArray{F}(block; clamp = false)[1] == 2.0f0^16
        end

        # MXINT8: an element is its byte over 64. Conversion rounds ties to even and
        # clamps to 127/64 in either direction, so it never yields -128, which
        # stands for -2 all the same.
        block = zeros(Float32, 1024)
        block[1:6] .= (1, 2.5f0 / 64, 3.5f0 / 64, -2.5f0 / 64, 1.9999f0, -1.9999f0)
        block[33:34] .= (-2, 0.5f0)
        mx = MXArray{Int8}(block)
        @test IRON.elements(mx)[1:6] == Int8[64, 2, 4, -2, 127, -127]
        @test IRON.elements(mx)[33:34] == Int8[-64, 16]
        @test IRON.scales(mx)[1:2] == [127, 128]
        @test mx[5] == 127.0f0 / 64 && mx[33] == -2
        # 127.5 / 64 is halfway to 2, which its byte cannot hold: clamped to 127/64,
        # or without the clamp the next scale, under which it rounds to 2.
        block[1:6] .= (127.5f0 / 64, 0, 0, 0, 0, 0)
        @test IRON.scales(MXArray{Int8}(block))[1] == 127 && MXArray{Int8}(block)[1] == 127.0f0 / 64
        @test IRON.scales(MXArray{Int8}(block; clamp = false))[1] == 128
        @test MXArray{Int8}(block; clamp = false)[1] == 2
        @test MXArray(fill(0x80, 32), fill(Int8(-128), 1024))[1] == -4
        @test all(
            reinterpret(UInt16, IRON.bf16_bits(IRON.ScaledInt8(), Int16(c))) ==
                reinterpret(UInt16, BFloat16(c / 64)) for c in -128:127
        )
        ir = lower(Tuple{Tile{MX{Int8}, Tuple{1056}}, Tile{BFloat16, Tuple{1024}}}) do a, o
            for g in 1:32
                vstore!(vunpack(Vec{32, BFloat16}, a, 1, g, 1), o, 32g - 31)
            end
        end
        @test count("vector.load", ir) == 1
        @test occursin(r"arith\.maxsi .* : vector<32xi16>", ir)
        @test !occursin("arith.shr", ir)
        @test !occursin(r"arith\.muli .*vector", ir)

        ir = lower(Tuple{Tile{MX{Float8_E4M3FN}, Tuple{1056}}, Tile{BFloat16, Tuple{1024}}}) do a, o
            for g in 1:32
                vstore!(vunpack(Vec{32, BFloat16}, a, 1, g, 1), o, 32g - 31)
            end
        end
        @test occursin("memref<1056xi8>", ir)
        # The scale is read as a scalar, and what it comes to is broadcast.
        @test occursin(r"memref\.load .* : memref<1056xi8>", ir)
        @test occursin(r"arith\.extui .* : i8 to i16", ir)
        @test occursin(r"arith\.select .* : i16", ir)
        @test occursin(r"vector\.broadcast %\d+ : i16 to vector<32xi16>", ir)
        @test count("vector.load", ir) == 1
        @test !occursin("arith.shr", ir)
        @test !occursin("scf.if", ir)

        F4 = Microfloats.Float4_E2M1FN
        ir = lower(Tuple{Tile{MX{F4}, Tuple{544}}, Tile{BFloat16, Tuple{1024}}}) do a, o
            for g in 1:16
                vstore!(vunpack(Vec{32, BFloat16}, a, 1, g, 1), o, 64g - 63)
                vstore!(vunpack(Vec{32, BFloat16}, a, 2, g, 1), o, 64g - 31)
            end
        end
        @test occursin("memref<544xi8>", ir)
        @test count("memref.load", ir) == 2
        @test count("vector.load", ir) == 2

        O = Tile{BFloat16, Tuple{64}}
        first_block(a, o) = vstore!(vunpack(Vec{32, BFloat16}, a, 1, 1, 1), o, 1)
        @test_throws "named by a literal from 1 to 1, not 2" lower(
            (a, o) -> vstore!(vunpack(Vec{32, BFloat16}, a, 2, 1, 1), o, 1),
            Tuple{Tile{MX{Float8_E5M2}, Tuple{1056}}, O},
        )
        @test_throws "not a multiple of the 544 bytes" lower(first_block, Tuple{Tile{MX{F4}, Tuple{1056}}, O})
        @test_throws "zero or normal numbers" lower(
            first_block, Tuple{Tile{MX{Microfloats.Float8_E8M0FNU}, Tuple{1056}}, O}
        )
    end

    @testset "integer vector operations" begin
        A16, A8, A32 = Tile{Int16, Tuple{64}}, Tile{Int8, Tuple{64}}, Tile{Int32, Tuple{64}}
        ir = lower(Tuple{A16, A16}) do a, o
            x = vload(Vec{32, Int16}, a, 1)
            y = xor(x << 3 & Vec{32, Int16}(0x70), x) | Vec{32, Int16}(1)
            vstore!(vselect(IRON.vlt(x, y), x, vselect(IRON.veq(x, y), y, x)), o, 1)
        end
        for op in ("shli", "andi", "xori", "ori", "cmpi", "select")
            @test occursin(Regex("arith\\.$op .*vector<32xi16>"), ir)
        end
        # Unsigned lanes take the unsigned maximum and comparison.
        U16 = Tile{UInt16, Tuple{64}}
        ir = lower(Tuple{U16, U16}) do a, o
            x = vload(Vec{32, UInt16}, a, 1)
            vstore!(vselect(IRON.vlt(x, Vec{32, UInt16}(9)), x, max(x, Vec{32, UInt16}(40000))), o, 1)
        end
        @test occursin("arith.maxui", ir) && occursin("arith.cmpi ult", ir)

        # The vector unit has these for some lane widths and counts only, and the
        # others are named when the kernel is compiled.
        @test_throws "`<<` does not compile for Vec{16, Int16}" lower(
            (a, o) -> vstore!(vload(Vec{16, Int16}, a, 1) << 2, o, 1), Tuple{A16, A16}
        )
        @test_throws "`<<` does not compile for Vec{32, Int8}" lower(
            (a, o) -> vstore!(vload(Vec{32, Int8}, a, 1) << 2, o, 1), Tuple{A8, A8}
        )
        @test_throws "`&` does not compile for Vec{16, Int8}" lower(
            (a, o) -> vstore!(vload(Vec{16, Int8}, a, 1) & Vec{16, Int8}(3), o, 1), Tuple{A8, A8}
        )
        @test_throws "`vlt` does not compile for Vec{32, Int32}" lower(Tuple{A32, A32}) do a, o
            x = vload(Vec{32, Int32}, a, 1)
            vstore!(vselect(IRON.vlt(x, Vec{32, Int32}(3)), x, Vec{32, Int32}(3)), o, 1)
        end
        @test_throws "`veq` does not compile for Vec{64, Int8}" lower(Tuple{A8, A8}) do a, o
            x = vload(Vec{64, Int8}, a, 1)
            vstore!(vselect(IRON.veq(x, Vec{64, Int8}(3)), x, Vec{64, Int8}(0)), o, 1)
        end
        U8 = Tile{UInt8, Tuple{64}}
        @test_throws "`vlt` does not compile for Vec{64, Int8}" lower(Tuple{A8, A8}) do a, o
            x = vload(Vec{64, Int8}, a, 1)
            vstore!(vselect(IRON.vlt(x, Vec{64, Int8}(3)), Vec{64, Int8}(1), x), o, 1)
        end
        @test_throws "`/` does not compile for Vec{16, Int32}" lower(Tuple{A32, A32}) do a, o
            vstore!(vload(Vec{16, Int32}, a, 1) / Vec{16, Int32}(3), o, 1)
        end
        # Of floats, BFloat16 lanes compare, and Float32 lanes do not select.
        B16, F32 = Tile{BFloat16, Tuple{64}}, Tile{Float32, Tuple{32}}
        ir = lower(Tuple{B16, B16}) do a, o
            x, y = vload(Vec{32, BFloat16}, a, 1), vload(Vec{32, BFloat16}, a, 33)
            vstore!(vselect(IRON.vlt(x, y), x, vselect(IRON.veq(x, y), y, x)), o, 1)
        end
        @test occursin(r"arith\.cmpf olt, .*vector<32xbf16>", ir) && occursin("arith.cmpf oeq", ir)
        @test_throws "`vlt` does not compile for Vec{16, Float32}" lower(Tuple{F32, F32}) do a, o
            x, y = vload(Vec{16, Float32}, a, 1), vload(Vec{16, Float32}, a, 17)
            vstore!(vreinterpret(Vec{16, Float32}, vselect(IRON.vlt(x, y), vreinterpret(Vec{16, Int32}, x), vreinterpret(Vec{16, Int32}, y))), o, 1)
        end
        @test_throws "`vselect` does not compile for Vec{16, Float32}" lower(Tuple{F32, F32}) do a, o
            x, y = vload(Vec{16, Float32}, a, 1), vload(Vec{16, Float32}, a, 17)
            bits = vreinterpret(Vec{16, Int32}, x)
            vstore!(vselect(IRON.vlt(bits, vreinterpret(Vec{16, Int32}, y)), x, y), o, 1)
        end
        @test_throws "`max` and `min` do not compile for Vec{64, UInt8}" lower(
            (a, o) -> vstore!(max(vload(Vec{64, UInt8}, a, 1), Vec{64, UInt8}(3)), o, 1), Tuple{U8, U8}
        )
        @test_throws "`max` and `min` do not compile for Vec{64, UInt16}" lower(
            (a, o) -> vstore!(min(vload(Vec{64, UInt16}, a, 1), Vec{64, UInt16}(3)), o, 1), Tuple{U16, U16}
        )
        @test_throws "`vlt` does not compile for Vec{64, UInt16}" lower(Tuple{U16, U16}) do a, o
            x = vload(Vec{64, UInt16}, a, 1)
            vstore!(vselect(IRON.vlt(x, Vec{64, UInt16}(3)), Vec{64, UInt16}(1), x), o, 1)
        end
        # `>>` shifts signed lanes that fill a register, and nothing else.
        for (T, N) in ((Int8, 64), (Int16, 32), (Int32, 16))
            A = Tile{T, Tuple{N}}
            @test occursin(Regex("arith\\.shrsi .*vector<$(N)xi$(8 * sizeof(T))>"), lower(shifts_right!, Tuple{A, A, A}))
        end
        @test_throws "`>>` does not compile for Vec{16, Int16}" lower(
            (a, o) -> vstore!(vload(Vec{16, Int16}, a, 1) >> 2, o, 1), Tuple{A16, A16}
        )
        @test_throws "`>>` does not compile for Vec{64, Int16}" lower(
            (a, o) -> vstore!(vload(Vec{64, Int16}, a, 1) >> 2, o, 1), Tuple{A16, A16}
        )
        @test_throws "`>>` does not compile for Vec{32, UInt16}: the vector unit shifts signed lanes" lower(
            (a, o) -> vstore!(vload(Vec{32, UInt16}, a, 1) >> 2, o, 1), Tuple{U16, U16}
        )
        @test !hasmethod(>>>, Tuple{Vec{32, Int16}, Int})
        # Signed lanes convert to signed ones and unsigned to unsigned, at any number of lanes.
        @test_throws "unsupported vector conversion from Int8 to UInt16" lower(
            (a, o) -> vstore!(Vec{8, UInt16}(vload(Vec{8, Int8}, a, 1)), o, 1), Tuple{A8, U16}
        )
        @test_throws "unsupported vector conversion from Int8 to UInt16" lower(
            (a, o) -> vstore!(Vec{16, UInt16}(vload(Vec{16, Int8}, a, 1)), o, 1), Tuple{A8, U16}
        )
        # A count outside of the width of a lane gives what it gives for an integer. A
        # constant count costs no operation.
        shifted(f) = lower((a, o) -> vstore!(f(vload(Vec{16, Int32}, a, 1), a[1]), o, 1), Tuple{A32, A32})
        ir = shifted((x, n) -> x >> 40)
        @test occursin("arith.shrsi", ir) && occursin("constant 31 : i32", ir) && !occursin("arith.cmpi", ir)
        ir = shifted((x, n) -> x << 40)
        @test !occursin("arith.shli", ir) && !occursin("arith.cmpi", ir)
        ir = shifted((x, n) -> x << -1)
        @test occursin("arith.shrsi", ir) && !occursin("arith.shli", ir) && !occursin("arith.cmpi", ir)
        ir = shifted((x, n) -> x >> -2)
        @test occursin("arith.shli", ir) && !occursin("arith.shrsi", ir) && !occursin("arith.cmpi", ir)
        ir = shifted((x, n) -> x >> 3)
        @test occursin("arith.shrsi", ir) && occursin("constant 3 : i32", ir) && !occursin("arith.cmpi", ir)
        # A count of the data is compared before the shift, outside of the lanes.
        for f in ((x, n) -> x >> n, (x, n) -> x << n)
            ir = shifted(f)
            @test occursin("arith.shrsi", ir) && occursin("arith.shli", ir)
            @test occursin(r"arith\.cmpi[^\n]*: i32", ir) && !occursin(r"arith\.(cmpi|select|minsi|minui)[^\n]*vector", ir)
        end
        # One without a sign shifts one way only, so lanes without a sign shift left by it.
        for (T, N) in ((UInt8, 64), (UInt16, 32), (UInt32, 16))
            A = Tile{T, Tuple{N}}
            ir = lower((a, o) -> vstore!(vload(Vec{length(a), eltype(a)}, a, 1) << a[1], o, 1), Tuple{A, A})
            @test occursin("arith.shli", ir) && !occursin("arith.shr", ir)
        end
        ir = shifted((x, n) -> x >> (n % UInt32))
        @test occursin("arith.shrsi", ir) && !occursin("arith.shli", ir)
        @test_throws "make its count unsigned, as `n % UInt32` does" lower(
            (a, o) -> vstore!(vload(Vec{32, UInt16}, a, 1) << (a[1] % Int32), o, 1), Tuple{U16, U16}
        )
    end

    @testset "scalar selects and reinterpretation" begin
        ir = lower(Tuple{Tile{Int8, Tuple{16}}, Tile{Int16, Tuple{16}}}) do a, o
            for i in 1:16
                x = reinterpret(UInt8, a[i]) % Int16
                o[i] = ifelse(x > Int16(100), Int16(100), x)
            end
        end
        # Signed and unsigned bytes are one MLIR type, so reinterpreting is no op.
        @test !occursin("arith.bitcast", ir)
        @test occursin(r"arith\.extui .* : i8 to i16", ir)
        @test occursin(r"arith\.select .* : i16", ir)
    end

    @testset "kernels compute the right answer" begin
        include("jit.jl")

        # add_one, run rather than read.
        a = Int32.(1:1024)
        b = zeros(Int32, 1024)
        run_kernel(add_one, Tuple{Buf, Buf}, a, b)
        @test b == a .+ Int32(1)

        # matmul: asymmetric operands, neither one the identity, so a transposed
        # tile or a swapped operand pair changes the answer. Exact in f32.
        S = Tile{Float32, Tuple{8, 8}}
        x = Float32[10i + j for i in 1:8, j in 1:8]
        y = Float32[i - 2j for i in 1:8, j in 1:8]
        z = zeros(Float32, 8, 8)
        run_kernel(matmul!, Tuple{S, S, S}, x, y, z)
        @test z == x * y

        # Non-square, so a swapped pair of subscripts cannot go unnoticed.
        A, B, C = Tile{Float32, Tuple{4, 8}}, Tile{Float32, Tuple{8, 2}}, Tile{Float32, Tuple{4, 2}}
        x = Float32[i + 2j for i in 1:4, j in 1:8]
        y = Float32[3i - j for i in 1:8, j in 1:2]
        z = zeros(Float32, 4, 2)
        run_kernel(matmul!, Tuple{A, B, C}, x, y, z)
        @test z == x * y

        a = Int32.(1:1024)
        b = zeros(Int32, 1024)
        run_kernel(preserves, Tuple{Buf, Buf}, a, b)
        @test b[1] == 1

        a = Int32.(1:1024)
        run_kernel(calls_generated, Tuple{Buf, Buf}, a, b)
        @test b == [2a[1:512] .+ 2; a[513:end] .+ 1]

        a = Int32.(-512:511)
        run_kernel(inverts, Tuple{Buf, Buf}, a, b)
        @test b == (~).(a) .+ Int32.(a .<= 0)

        # bf16 operands into an f32 accumulator: the mixed precision the hardware
        # multiplies. Every value is a small integer, exact in bf16 and in f32.
        Abf = Tile{BFloat16, Tuple{4, 4}}
        Cf = Tile{Float32, Tuple{4, 4}}
        p = BFloat16[i + j for i in 1:4, j in 1:4]
        q = BFloat16[i - 2j for i in 1:4, j in 1:4]
        r = zeros(Float32, 4, 4)
        run_kernel(matmul_mixed!, Tuple{Abf, Abf, Cf}, p, q, r)
        @test r == Float32.(p) * Float32.(q)
    end

    @testset "vector max and window" begin
        ir = lower(max_window!, Tuple{Tile{Int32, Tuple{64}}, Tile{Int32, Tuple{64}}})
        @test occursin(r"arith\.maxsi .*vector<16xi32>", ir)
        # Three lanes of i32 are twelve bytes.
        @test occursin("arith.constant 12 : i32", ir)
        @test occursin("aievec.shift", ir)
        @test_throws "outside 0:16" lower(window_too_far!, Tuple{Tile{Int32, Tuple{64}}})
    end

    @testset "lanes of Float16 are moved and not computed" begin
        H, F = Tile{Float16, Tuple{32}}, Tile{Float32, Tuple{32}}
        V = Vec{16, Float16}
        moved = string(lower((a, o) -> vstore!(vload(V, a, 17), o, 1), Tuple{H, H}))
        @test occursin("vector<16xf16>", moved)
        for kernel in (
                (a, o) -> vstore!(vload(V, a, 1) + vload(V, a, 17), o, 1),
                (a, o) -> vstore!(vload(V, a, 1) * vload(V, a, 17), o, 1),
                (a, o) -> vstore!(max(vload(V, a, 1), vload(V, a, 17)), o, 1),
                (a, o) -> vstore!(muladd(vload(V, a, 1), vload(V, a, 17), vload(V, o, 1)), o, 1),
            )
            @test_throws "has none of Float16. Use one of those two types" lower(kernel, Tuple{H, H})
        end
        @test_throws IRON.KernelError lower((a, o) -> vstore!(vload(V, a, 1) + vload(V, a, 17), o, 1), Tuple{H, H})
        # To and from the other floats, and to integers.
        @test_throws "a conversion of lanes does not compile for Vec{16, Float16}" lower(
            (a, o) -> vstore!(Vec{16, Float32}(vload(V, a, 1)), o, 1), Tuple{H, F},
        )
        @test_throws "a conversion of lanes does not compile for Vec{16, Float16}" lower(
            (a, o) -> vstore!(V(vload(Vec{16, Float32}, a, 1)), o, 1), Tuple{F, H},
        )
        @test_throws "a conversion of lanes does not compile for Vec{16, Float16}" lower(
            (a, o) -> vstore!(Vec{16, Int16}(vload(V, a, 1)), o, 1), Tuple{H, Tile{Int16, Tuple{32}}},
        )
    end

    @testset "vector accesses stay in the tile" begin
        T16 = Tile{Int32, Tuple{16}}
        T48 = Tile{Int32, Tuple{4, 8}}
        @test_throws "covers elements 17 to 32, outside the tile's 16" lower(
            stores_past_end!, Tuple{T16, T16}
        )
        # The error is the kernel's, and says where in it.
        @test_throws IRON.KernelError lower(stores_past_end!, Tuple{T16, T16})
        @test_throws r"outside the tile's 16.* at .*runtests\.jl:\d+" lower(stores_past_end!, Tuple{T16, T16})
        @test occursin("vector.load", lower(loads_last_columns!, Tuple{T48, T16}))
        @test_throws "covers elements -3 to 12" lower(loads_from_column_zero!, Tuple{T48, T16})
    end

    @testset "unsigned lanes and scalars" begin
        # Integers are signless in MLIR: each operation says how it reads them.
        ir = lower(unsigned_lanes!, Tuple{Tile{UInt16, Tuple{128}}, Tile{UInt16, Tuple{128}}})
        @test occursin(r"arith\.maxui .*vector<32xi16>", ir)
        @test occursin(r"arith\.minui .*vector<32xi16>", ir)
        @test occursin(r"arith\.cmpi ult, .*vector<32xi16>", ir)
        # The vector unit's reduction is signed: unsigned lanes are reduced with
        # their top bits flipped.
        @test occursin(r"arith\.xori .*vector<32xi16>", ir)
        @test occursin(r"vector\.reduction <maxsi>, .*vector<32xi16>", ir)
        @test occursin(r"arith\.xori .*: i16", ir)
        @test !occursin(r"arith\.(maxsi|minsi|divsi)|<maxui>|cmpi slt", ir)
        signed = lower(unsigned_lanes!, Tuple{Tile{Int16, Tuple{128}}, Tile{Int16, Tuple{128}}})
        @test occursin(r"arith\.maxsi .*vector<32xi16>", signed)
        @test occursin(r"vector\.reduction <maxsi>, .*vector<32xi16>", signed)
        @test !occursin("arith.xori", signed)
        @test occursin(r"arith\.cmpi slt, .*vector<32xi16>", signed)
        @test_throws "8-bit lanes compare as signed only" lower(
            unsigned_lanes!, Tuple{Tile{UInt8, Tuple{128}}, Tile{UInt8, Tuple{128}}}
        )
        @test_throws "narrows signed integers" lower(
            narrows_unsigned!, Tuple{Tile{UInt32, Tuple{64}}, Tile{UInt8, Tuple{64}}}
        )
        @test occursin(
            r"\"aievec\.srs\"\(%\w+, %\w+\) \{saturate\}",
            lower(narrows!, Tuple{Tile{Int32, Tuple{64}}, Tile{Int8, Tuple{64}}}),
        )
        # `aiecc` starts a core that narrows by turning saturation on (control
        # register 0) and setting the rounding to nearest with halves upwards
        # (mode 9 in register 1).
        mktempdir() do dir
            A, O = Tile{Int32, Tuple{64}}, Tile{Int8, Tuple{64}}
            fa, fo = ObjectFifo{A}("a"), ObjectFifo{O}("o")
            rt = Runtime()
            start!(rt, Worker(narrows!, [consumer(fa), producer(fo)]))
            fill!(rt, producer(fa), 1)
            drain!(rt, consumer(fo), 2)
            redirect_stdio(; stdout = devnull, stderr = devnull) do
                IRON.compile(Program(npu2, rt, [A, O]); workdir = dir, cache = false)
            end
            core = read(joinpath(dir, only(filter(startswith("peano-compat_"), readdir(dir)))), String)
            @test occursin("@llvm.aie2p.set.ctrl.reg(i32 0, i32 1)", core)
            @test occursin("@llvm.aie2p.set.ctrl.reg(i32 1, i32 9)", core)
        end
        # The loops of a kernel that copy or fill a tile stay loops, whether
        # over vectors or elements: a core's `memcpy` and `memset` are slow.
        mktempdir() do dir
            T = Tile{Int32, Tuple{1024}}
            fa, fo = ObjectFifo{T}("a"), ObjectFifo{T}("o")
            rt = Runtime()
            start!(rt, Worker(copies_and_fills!, [consumer(fa), producer(fo)]))
            fill!(rt, producer(fa), 1)
            drain!(rt, consumer(fo), 2)
            redirect_stdio(; stdout = devnull, stderr = devnull) do
                IRON.compile(Program(npu2, rt, [T, T]); workdir = dir, cache = false)
            end
            cores = filter(f -> startswith(f, "peano-opted_") && endswith(f, ".ll"), readdir(dir))
            @test !isempty(cores)
            @test !any(f -> occursin(r"call .*@(llvm\.)?mem(cpy|set|move)", read(joinpath(dir, f), String)), cores)
        end
        # A design for an NPU1 builds: its cores are AIE2.
        mktempdir() do dir
            T = Tile{Int32, Tuple{1024}}
            fa, fo = ObjectFifo{T}("a"), ObjectFifo{T}("o")
            rt = Runtime()
            start!(rt, Worker(copies_and_fills!, [consumer(fa), producer(fo)]))
            fill!(rt, producer(fa), 1)
            drain!(rt, consumer(fo), 2)
            program = Program(IRON.npu1, rt, [T, T])
            @test !occursin("set.ctrl.reg", IRON.generate_mlir(program))
            redirect_stdio(; stdout = devnull, stderr = devnull) do
                IRON.compile(program; workdir = dir, cache = false)
            end
            cores = filter(f -> startswith(f, "peano-opted_") && endswith(f, ".ll"), readdir(dir))
            @test !isempty(cores) && all(f -> occursin("target triple = \"aie2\"", read(joinpath(dir, f), String)), cores)
            @test filesize(joinpath(dir, "design.xclbin")) > 0
        end
        scalar = lower(unsigned_scalars!, Tuple{Tile{UInt32, Tuple{4}}, Tile{Float32, Tuple{4}}})
        @test occursin("arith.cmpi ult", scalar)
        @test occursin("arith.divui", scalar) && occursin("arith.remui", scalar)
        @test occursin("arith.uitofp", scalar) && occursin("arith.fptoui", scalar)
        @test !occursin(r"arith\.(divsi|remsi|sitofp|fptosi)|cmpi slt", scalar)
    end

    @testset "subtracting a widened vector" begin
        # The subtraction takes the widened subtrahend as it is.
        ir = lower(subtracts_widened!, Tuple{Tile{Float32, Tuple{16}}, Tile{BFloat16, Tuple{16}}, Tile{Float32, Tuple{16}}})
        a = match(r"(%\w+) = vector\.load %arg0", ir)[1]
        wide = match(r"(%\w+) = arith\.extf %\w+ : vector<16xbf16> to vector<16xf32>", ir)[1]
        @test occursin("arith.subf $a, $wide : vector<16xf32>", ir)
        @test !occursin("arith.addf", ir)
    end

    @testset "vector kernels" begin
        # 16 lanes: convert-vector-to-aievec lowers vector.fma only for f32 at 16
        # lanes and bf16 at 16 or 32, matching AIE2's 512-bit vector registers.
        S = Tile{Float32, Tuple{16, 16}}
        ir = lower(matmul_vec!, Tuple{S, S, S})

        # The vector dialect is what convert-vector-to-aievec ingests; these four
        # ops are the whole interface to the AIE vector unit.
        @test occursin("vector.broadcast %", ir)
        @test occursin(r"vector\.load .*vector<16xf32>", ir)
        @test occursin(r"vector\.fma .*: vector<16xf32>", ir)
        @test occursin(r"vector\.store .*vector<16xf32>", ir)

        # The accumulator stays in a vector register across the k loop.
        @test occursin(r"scf\.for.*iter_args.*-> \(vector<16xf32>", ir)

        # They must be registered ops, not unregistered ones that happen to print:
        # the generic form is the tell, and it reaches aiecc as something no
        # pattern matches.
        @test !occursin("\"vector.fma\"", ir)

        # bf16 in, f32 accumulator: both fma operands must come from an extf on
        # bf16 or aiecc refuses to legalize the vector.fma.
        A = Tile{BFloat16, Tuple{16, 16}}
        C = Tile{Float32, Tuple{16, 16}}
        bf = lower(matmul_vec!, Tuple{A, A, C})
        @test occursin(r"vector\.load .*memref<16x16xbf16>, vector<16xbf16>", bf)
        @test count("arith.extf", bf) == 2
        @test occursin("arith.extf %16 : vector<16xbf16> to vector<16xf32>", bf) ||
            occursin(r"arith\.extf .*: vector<16xbf16> to vector<16xf32>", bf)
        @test occursin(r"vector\.fma .*: vector<16xf32>", bf)
        @test occursin(r"vector\.store .*vector<16xf32>", bf)

        # vector.fma is floating-point only, so integers spell the MAC out.
        I = Tile{Int32, Tuple{16, 16}}
        int_ir = lower(matmul_vec!, Tuple{I, I, I})
        @test !occursin("vector.fma", int_ir)
        @test occursin(r"arith\.muli .*: vector<16xi32>", int_ir)
        @test occursin(r"arith\.addi .*: vector<16xi32>", int_ir)

        # i16 -> i32 widens as vectors, not the scalar before the broadcast.
        I16 = Tile{Int16, Tuple{16, 16}}
        I32 = Tile{Int32, Tuple{16, 16}}
        mixed = lower(matmul_vec!, Tuple{I16, I16, I32})
        @test occursin(r"vector\.broadcast .*: i16 to vector<16xi16>", mixed)
        @test count("arith.extsi", mixed) == 2
        @test occursin(r"arith\.extsi .*: vector<16xi16> to vector<16xi32>", mixed)
        @test !occursin(r"arith\.extsi %\w+ : i16 to i32", mixed)

        # Narrowing an integer vector wraps, as one truncation.
        narrowed = lower(Tuple{I32, I16}) do a, c
            vstore!(vconvert(Vec{16, Int16}, vload(Vec{16, Int32}, a, 1, 1)), c, 1, 1)
        end
        @test occursin(r"arith\.trunci .*: vector<16xi32> to vector<16xi16>", narrowed)

        # An FP8 vector is decoded 32 lanes at a time and not otherwise.
        F = Tile{Float8_E4M3FN, Tuple{16, 16}}
        @test_throws "its only conversion is" lower(matmul_vec!, Tuple{F, F, C})
    end

    @testset "vector kernels compute the right answer" begin
        # Run it, rather than trust that vector.fma means what it reads like.
        S = Tile{Float32, Tuple{16, 16}}
        x = Float32[10i + j for i in 1:16, j in 1:16]
        y = Float32[i - 2j for i in 1:16, j in 1:16]
        z = zeros(Float32, 16, 16)
        run_kernel(matmul_vec!, Tuple{S, S, S}, x, y, z)
        @test z == x * y

        I = Tile{Int32, Tuple{16, 16}}
        p = Int32[10i + j for i in 1:16, j in 1:16]
        q = Int32[i - 2j for i in 1:16, j in 1:16]
        r = zeros(Int32, 16, 16)
        run_kernel(matmul_vec!, Tuple{I, I, I}, p, q, r)
        @test r == p * q

        # The bf16 -> f32 kernel: values are small integers, exact in bf16.
        A = Tile{BFloat16, Tuple{16, 16}}
        C = Tile{Float32, Tuple{16, 16}}
        u = BFloat16[(i + j) % 7 for i in 1:16, j in 1:16]
        v = BFloat16[(i - 2j) % 5 for i in 1:16, j in 1:16]
        w = zeros(Float32, 16, 16)
        run_kernel(matmul_vec!, Tuple{A, A, C}, u, v, w)
        @test w == Float32.(u) * Float32.(v)

        # Views of tiles, and cursors in them and carried by loops.
        a, o = Int32.(1:64), zeros(Int32, 64)
        run_kernel(moves_parts!, Tuple{Tile{Int32, Tuple{64}}, Tile{Int32, Tuple{16}}, Tile{Int32, Tuple{64}}}, a, fill(Int32(3), 16), o; core = true)
        @test o == [zeros(Int32, 32); a[17:32]; a[49:64]]
        a, o = reshape(Int32.(1:128), 32, 4), zeros(Int32, 32)
        run_kernel(sums_columns!, Tuple{Tile{Int32, Tuple{32, 4}}, Tile{Int32, Tuple{16}}, Tile{Int32, Tuple{32}}}, a, fill(Int32(32), 16), o; core = true)
        @test o == vec(sum(a; dims = 2))

        # Loops that carry pointers in place of their subscripts.
        T = Tile{Int32, Tuple{64, 4}}
        a, b, o = reshape(Int32.(1:256), 64, 4), reshape(Int32.(1000 .+ 3 .* (1:256)), 64, 4), zeros(Int32, 64, 8)
        b[1, 1] = 3
        pointers = 0
        function with_pointers(ctx, block)
            IRON.carry_pointers!(ctx, IRON.CoreContext(IRON.DesignContext()), block)
            pointers = count(op -> IR.name(op) in (IRON.POINTER_LOAD, IRON.POINTER_STORE), IRON.nested_operations!(IR.Operation[], block))
        end
        run_kernel(walks_tiles!, Tuple{T, T, Tile{Int32, Tuple{64, 8}}}, a, b, o; core = true, change! = with_pointers)
        @test o == walked_tiles(a, b) && pointers > 10

        # The FP8 vector kernel is checked as MLIR above but cannot be run here:
        # lowering `vector<16xf8E4M3FN>` to LLVM asks x86's DataLayout for the
        # alignment of an FP8 vector, which it has no answer for, and MLIR 18
        # crashes rather than reporting it. The scalar FP8 kernels below do run.
    end

    include("cache.jl")
    include("elementwise.jl")
    include("loops.jl")
    include("tile.jl")

    @testset "undefined variables" begin
        @test_throws ["may be read before it is assigned", "at $(@__FILE__):$MAYBE_UNDEFINED_LINE"] lower(
            maybe_undefined, Tuple{Buf, Buf}
        )
        @test_throws ["may be read before it is assigned", "at $(@__FILE__):$UNDEF_CHECK_LINE"] lower(
            maybe_undefined_nothing, Tuple{Buf, Buf}
        )
        for x in (-1, 0, 1)
            b = zeros(Int32, 1024)
            run_kernel(is_defined, Tuple{Buf, Buf}, Int32[x; 2:1024], b)
            @test b[1] == (x > 0)
        end
    end

    @testset "generated module round-trips" begin
        # Re-parsing the text is the closest check available without the toolchain to
        # what aie-opt does first: syntax, types and attributes must all be valid.
        # Note the aie attributes only survive because unregistered dialects are
        # allowed -- they parse as opaque and print back identically.
        mlir = generate_mlir(add_one_program())
        ctx = context()
        mod = parse(IR.Module, verifiable(mlir); context = ctx)
        @test IR.verify(IR.Operation(mod))
        @test occursin("aie.objectfifo", string(IR.Operation(mod)))
    end

    @testset "a build that is stored outlasts entries that were never read" begin
        # In a process of its own, since the cache reads its folder and its
        # budget once: a small budget, an entry that is only stored, a build,
        # and then writes that go over the budget.
        mktempdir() do dir
            script = """
            using IRON
            using IRON: ObjCache
            filler(i) = fill(UInt8(i), 256 * 1024)
            ObjCache.put!("IRON/test", ObjCache.keyhash(1, "stored"), filler(0))
            IRON.cached_build(() -> filler(1), "IRON/test", "built"; schema = 1)
            for i in 2:40
                ObjCache.put!("IRON/test", ObjCache.keyhash(1, "filler", i), filler(i))
            end
            held(fields...) = ObjCache.get("IRON/test", ObjCache.keyhash(1, fields...)) !== nothing
            print(ObjCache.enabled(), " ", ObjCache.HAS_KV_API, " ", held("stored"), " ", held("built"), " ", held("filler", 40))
            """
            command = addenv(
                `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`,
                "JULIA_OBJCACHE_PATH" => dir, "JULIA_OBJCACHE_CAPACITY" => string(4 * 1024 * 1024),
            )
            errors = IOBuffer()
            printed = read(pipeline(command; stderr = errors), String)
            said = String(take!(errors))
            if startswith(printed, "false")
                # No store in this environment (`JULIA_OBJCACHE=0`, or a
                # folder that cannot hold one): nothing to test.
                @test_skip printed == "true false false true true"
            elseif startswith(printed, "true true")
                # Julia's own store queues its writes, so the read after a
                # build may miss (see `cached_build`).
                @test_skip printed == "true false false true true"
            else
                printed == "true false false true true" || println(stderr, said)
                @test printed == "true false false true true"
            end
        end
    end

    include("dataflow.jl")
    include("sequences.jl")
    include("linalg.jl")
    include("conv.jl")
    include("shapes.jl")
    include("npu.jl")
    include("wrap.jl")
    include("stream.jl")
end
