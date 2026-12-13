# A tiled matrix multiply, written once and compiled for several element types.
#
# The kernel is generic Julia: `matmul!` is not specialised per element type, and
# the same source lowers to i32, f16, bf16 or f32 arithmetic depending on the tile
# types it is instantiated with.
#
# On a core, integer arithmetic is native and scalar float arithmetic is a call of
# a software routine per operation; the kernel compiler picks routines that round
# correctly, so each type computes exactly what the same Julia code computes on the
# host (see "Scalar floating point on a core" in the README). This example runs
# every element type on the NPU and compares the results bit for bit.
#
# Compiling and running need the AIE toolchain JLLs and an NPU -- but no Python:
#   julia --project examples/matmul.jl

using IRON
using BFloat16s: BFloat16
using DLFP8Types: Float8_E4M3FN

# One tile per core. A real design tiles a larger matrix over these.
const M, K, N = 8, 8, 8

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

The same source serves any narrow input type, FP8 included -- see `fp8.jl`.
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

square(::Type{T}) where {T} = Tile{T, Tuple{M, K}}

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

# Asymmetric, and neither one the identity, so a transposed tile or a swapped pair
# of operands changes the answer. A symmetric `a` with `b = I` is a trap: it is
# invariant under exactly the mistakes worth catching. The floats are not small
# integers, so every operation rounds.
operand(::Type{T}, f) where {T <: Integer} = T[f(i, j) for i in 1:M, j in 1:K]
operand(::Type{T}, f) where {T <: AbstractFloat} = T[f(i, j) / 7 for i in 1:M, j in 1:K]

function run_case(kernel, ::Type{Tin}, ::Type{Tacc}) where {Tin, Tacc}
    program = matmul_program(kernel, square(Tin), square(Tin), square(Tacc))
    compiled = IRON.compile(program)
    a = operand(Tin, (i, j) -> 10i + j)
    b = operand(Tin, (i, j) -> i - 2j)
    dc = NPUArray{Tacc}(undef, square(Tacc))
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

if get(ENV, "IRON_RUN", "0") == "1"
    # Needs an NPU, XRT and the MLIR-AIE toolchain.
    for T in (Int32, Float16, BFloat16, Float32)
        run_case(matmul!, T, T)
    end
    run_case(matmul_mixed!, BFloat16, Float32)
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
        mlir = generate_mlir(matmul_program(matmul!, square(T), square(T), square(T)))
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
    for (Tin, Tacc) in ((BFloat16, Float32), (Float8_E4M3FN, Float32))
        mlir = generate_mlir(
            matmul_program(matmul_mixed!, square(Tin), square(Tin), square(Tacc))
        )
        println("  ", rpad("$Tin -> $Tacc", 26), widening(mlir), " ; ", join(mac(mlir), " ; "))
    end
end
