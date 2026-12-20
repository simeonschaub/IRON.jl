# A matrix multiply on one core, twice: with scalar arithmetic, written once and
# compiled for several element types, and with the vector unit.
#
# The scalar kernel is generic Julia: `matmul!` is not specialized per element
# type, and the same source lowers to i32, f16, bf16 or f32 arithmetic depending on
# the tile types it is instantiated with.
#
# On a core, integer arithmetic is native and scalar float arithmetic is a call of
# a software routine per operation; the kernel compiler picks routines that round
# correctly, so each type computes exactly what the same Julia code computes on the
# host (see "Scalar floating point on a core" under "Writing kernels" in the
# documentation). This example runs every element type on the NPU and compares the
# results bit for bit.
#
# Float throughput lives in the vector unit, which the C++ kernels reach through
# `aie::mmul`. The vector kernel, `matmul_vec!`, gets there without emitting a
# single `aievec` op, because aiecc already runs `convert-vector-to-aievec` over
# every AIE2/AIE2p core and that pipeline "ingests arbitrary MLIR Vector code":
#
#     arith.extf + vector.fma  ->  aievec.mac_elem  ->  the MAC intrinsic
#
# Two rules shape that kernel, both from
# lib/Dialect/AIEVec/Transforms/VectorToAIEVecConversions.cpp:
#
#  1. The vector width is the hardware's, not the algorithm's. vector.fma lowers
#     only for f32 at 16 lanes, and bf16 at 16 or 32 -- AIE2's vector registers are
#     512 bits. A vector<8xf32> matches no pattern and aiecc stops with "failed to
#     legalize operation 'vector.fma'".
#
#  2. An f32 vector.fma lowers only when *both* operands come from an arith.extf on
#     bf16, and says so: "vector.fma operands are f32, and they don't come from
#     arith.extf on bf16; can't lower to aievec." There is no f32 multiplier
#     anywhere on the core -- the MAC multiplies bf16 and accumulates into f32,
#     which is the same fact as `_MM_COMBOS` listing (bfloat16, float32) and no f32
#     entry.
#
# So the operands are bf16, widened per vector, and the accumulator is f32: the
# mixed precision the hardware is built around. `Vec{16,BFloat16}` is how a kernel
# says it -- IRON's own Vec rather than SIMD.jl's, whose element type must come
# from a fixed list that BFloat16 is not on.
#
# Compiling and running need the AIE toolchain JLLs and an NPU -- but no Python:
#   julia --project=examples examples/matmul.jl

using IRON
using BFloat16s: BFloat16

# --- scalar kernels ---------------------------------------------------------------

"""
    matmul!(a, b, c)

`c = a * b`, accumulating in the element type of the tiles.
"""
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

"""
    matmul_mixed!(a, b, c)

`c = a * b` with narrow operands and a wide accumulator.

This is the shape the accelerator is built around: it multiplies bf16 (or i8/i16)
and accumulates into something wider, so a kernel widens each element on load and
adds in the accumulator's type. `Float32(a[i, k])` is one `arith.extf`.
"""
function matmul_mixed!(
        a::Tile{Tin, Tuple{M, K}}, b::Tile{Tin, Tuple{K, N}}, c::Tile{Tacc, Tuple{M, N}}
    ) where {Tin, Tacc, M, K, N}
    for i in 1:M, j in 1:N
        acc = zero(Tacc)
        for k in 1:K
            acc += Tacc(a[i, k]) * Tacc(b[k, j])
        end
        c[i, j] = acc
    end
    return nothing
end

# --- the vector kernel -------------------------------------------------------------

"""
    tile_size(Tacc) -> Int

How wide a tile is, which is how wide a vector is: one 512-bit AIE2 register holds
16 f32 or i32, 32 bf16 or i16, 64 i8. The accumulator sets it, since that is what
the kernel carries across the k loop.
"""
tile_size(::Type{Tacc}) where {Tacc} = 512 ÷ (8 * sizeof(Tacc))

"""
    matmul_vec!(a, b, c)

`c = a * b` with operands of type `T` and an accumulator of type `Tacc`, a column of
`c` at a time. One kernel for i16 -> i16, i16 -> i32 and bf16 -> f32.

A tile is column-major, so the contiguous vector is a *column*: `vload` reads down a
column of `a`, `b[k, j]` is broadcast, and the accumulator carries a whole column of
`c`. Passing column-major Julia arrays (the norm) and reading the result back
column-major then needs no transpose and no operand swap -- `c` really is `a * b`.

Widen the vectors, never the scalar. Both MAC patterns -- `vector.fma` for floats
and `arith.muli`+`arith.addi` for integers -- ask the same thing of their operands:

    "widening ops in the `lhs` and `rhs` operands, or fail otherwise"

so each must be an `arith.extf`/`extsi` over a vector. Broadcasting `b[k, j]`
straight into `Tacc` widens the scalar and then splats it, which leaves the
multiply in the accumulator's type, matching nothing:

    %17 = arith.extsi %16 : i16 to i32              # scalar
    %18 = vector.broadcast %17 : i32 to vector<16xi32>
    %20 = arith.muli %18, %19 : vector<16xi32>      # no i32 multiplier exists

For floats that does not compile. Broadcasting in `T` first and widening the
vector afterwards puts the multiply back where the hardware has one.
"""
function matmul_vec!(
        a::Tile{T, Tuple{M, K}}, b::Tile{T, Tuple{K, N}}, c::Tile{Tacc, Tuple{M, N}}
    ) where {T, Tacc, M, K, N}
    for j in 1:N
        acc = zero(Vec{M, Tacc})
        for k in 1:K
            av = vload(Vec{M, T}, a, 1, k)          # vector.load, a column of `a`, in T
            bv = Vec{M, T}(b[k, j])                 # vector.broadcast, in T
            acc = muladd(Vec{M, Tacc}(av), Vec{M, Tacc}(bv), acc)   # widen the vectors, then MAC
        end
        vstore!(acc, c, 1, j)
    end
    return nothing
end

# --- the design and its check ------------------------------------------------------

"""
    matmul_program(kernel, A, B, C)

A design streaming both operands in and the product back out.
"""
function matmul_program(kernel, ::Type{A}, ::Type{B}, ::Type{C}) where {A, B, C}
    of_a = ObjectFifo{A}("a")
    of_b = ObjectFifo{B}("b")
    of_c = ObjectFifo{C}("c")

    rt = Runtime()
    start!(rt, Worker(kernel, [consumer(of_a), consumer(of_b), producer(of_c)]))
    fill!(rt, producer(of_a), 1)
    fill!(rt, producer(of_b), 2)
    drain!(rt, consumer(of_c), 3)

    return Program(npu2, rt, [A, B, C])
end

square(::Type{T}, n) where {T} = Tile{T, Tuple{n, n}}

# One tile per core for the scalar kernels. A real design tiles a larger matrix
# over these.
const SCALAR_SIZE = 8

# The product as the kernel computes it, in the same order and types, on the host.
function host_matmul(a, b, ::Type{Tacc}) where {Tacc}
    c = zeros(Tacc, size(a, 1), size(b, 2))
    for i in axes(a, 1), j in axes(b, 2)
        acc = zero(Tacc)
        for k in axes(a, 2)
            acc += Tacc(a[i, k]) * Tacc(b[k, j])
        end
        c[i, j] = acc
    end
    return c
end

# An `n x n` operand of `f(i, j)`, divided by 7 with `fractions` so that every
# operation of a float kernel rounds.
operand(::Type{T}, n, f; fractions = false) where {T} =
    T[fractions && T <: AbstractFloat ? f(i, j) / 7 : f(i, j) for i in 1:n, j in 1:n]

function run_case(kernel, ::Type{Tin}, ::Type{Tacc}, a, b) where {Tin, Tacc}
    n = size(a, 1)
    compiled = IRON.compile(matmul_program(kernel, square(Tin, n), square(Tin, n), square(Tacc, n)))
    dc = NPUArray{Tacc}(undef, square(Tacc, n))
    IRON.run!(compiled, NPUArray(a), NPUArray(b), dc)

    result = Array(dc)
    expected = host_matmul(a, b, Tacc)
    label = rpad(Tin === Tacc ? "$Tin" : "$Tin -> $Tacc", 22)
    if result == expected
        println(label, "matches the host")
    else
        println(label, "MISMATCH in $(count(result .!= expected)) of $(length(expected))")
    end
    return nothing
end

# The scalar kernels. The operands are asymmetric, and neither one the identity,
# so a transposed tile or a swapped pair of operands changes the answer. A
# symmetric `a` with `b = I` is a trap: it is invariant under exactly the mistakes
# worth catching. The floats are not small integers, so every operation rounds.
function run_scalar(kernel, ::Type{Tin}, ::Type{Tacc}) where {Tin, Tacc}
    a = operand(Tin, SCALAR_SIZE, (i, j) -> 10i + j; fractions = true)
    b = operand(Tin, SCALAR_SIZE, (i, j) -> i - 2j; fractions = true)
    return run_case(kernel, Tin, Tacc, a, b)
end

# The vector kernel. Every value is a small integer, exact in bf16, so each
# product can be compared for equality rather than tolerance.
function run_vector(::Type{Tin}, ::Type{Tacc}) where {Tin, Tacc}
    a = operand(Tin, tile_size(Tacc), (i, j) -> (i + j) % 7)
    b = operand(Tin, tile_size(Tacc), (i, j) -> (i - 2j) % 5)
    return run_case(matmul_vec!, Tin, Tacc, a, b)
end

if get(ENV, "IRON_RUN", "0") == "1"
    # Needs an NPU, XRT and the MLIR-AIE toolchain.
    println("scalar kernels:")
    for T in (Int32, Float16, BFloat16, Float32)
        run_scalar(matmul!, T, T)
    end
    run_scalar(matmul_mixed!, BFloat16, Float32)

    println("the vector kernel:")
    # Measured on an NPU2:
    #
    #   BFloat16 -> Float32       PASS, through the MAC.
    #   Int16 -> Int16            PASS. Nothing widens, so the multiply stays in i16,
    #                             the type the vector unit multiplies. It wraps, so
    #                             the products have to fit in i16.
    #   Int16 -> Int32            PASS, but not through the MAC: nothing converts an
    #                             integer multiply on AIE2p
    #                             (configureAIEVecV2PLegalizations has no MulIOp
    #                             rule), so it reaches the core compiler as a plain
    #                             LLVM mul of 32-bit lanes, which it computes one
    #                             lane at a time.
    #   Float8_E4M3FN -> Float32  does not compile, and throws: a microfloat vector
    #                             converts 32 lanes at a time and this kernel has
    #                             16.
    #
    run_vector(BFloat16, Float32)
    run_vector(Int16, Int16)
    run_vector(Int16, Int32)
else
    # The same kernel source, compiled for each element type. Only the accumulate
    # is interesting; the arithmetic on `index` is subscript bookkeeping.
    function mac(mlir)
        lines = split(mlir, '\n')
        return [
            strip(replace(l, r"^\s*%\w+ = " => "")) for l in lines
                if occursin(r"arith\.(mul|add)[fi] |func\.call", l) && !occursin(": index", l)
        ]
    end

    println("one kernel, one line of Julia per element type:\n")
    for T in (Int16, Int32, Float16, BFloat16, Float32)
        A = square(T, SCALAR_SIZE)
        mlir = generate_mlir(matmul_program(matmul!, A, A, A))
        println("  ", rpad(string(T), 10), join(mac(mlir), " ; "))
    end

    function widening(mlir)
        for l in split(mlir, '\n')
            m = match(r"arith\.extf [^:]*: (.+)$", l)
            m === nothing || return "arith.extf " * m.captures[1]
        end
        return "(none)"
    end

    println("\nnarrow operands, wide accumulator -- the shape the hardware is built for:\n")
    for (Tin, Tacc) in ((BFloat16, Float32),)
        A, C = square(Tin, SCALAR_SIZE), square(Tacc, SCALAR_SIZE)
        mlir = generate_mlir(matmul_program(matmul_mixed!, A, A, C))
        println("  ", rpad("$Tin -> $Tacc", 26), widening(mlir), " ; ", join(mac(mlir), " ; "))
    end

    # A `Float8_E4M3FN` operand is not among them: lowering it throws, as noted
    # above.
    println("\nthe vector kernel, the design of each case:\n")
    for (Tin, Tacc) in ((Int16, Int16), (Int16, Int32), (BFloat16, Float32))
        S = tile_size(Tacc)
        println("  $Tin -> $Tacc:")
        println(generate_mlir(matmul_program(matmul_vec!, square(Tin, S), square(Tin, S), square(Tacc, S))))
        println()
    end
end
