# Tests for kernels of scalar code: how they are lowered to MLIR, what is
# rejected and where, and what they compute on the host, where they are compiled
# with `run_kernel`. None of them needs an NPU.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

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

# Too few subscripts for the tile's rank.
const BAD_RANK_LINE = @__LINE__() + 3
function bad_rank(a::Tile{Float32, Tuple{4, 4}}, b::Tile{Float32, Tuple{4, 4}})
    for i in 1:4
        b[i, i] = a[i]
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
    # A function is inlined whatever its size.
    @test count("arith.muli", lower(calls_large_function!, Tuple{Buf, Buf})) == 4000
    # A `while` loop is supported.
    @test occursin("scf.while", lower(copies_until_zero, Tuple{Buf, Buf}))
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
