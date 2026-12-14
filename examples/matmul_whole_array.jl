# Matrix multiplication on the whole NPU2 array: `C = A * B` for matrices far larger
# than a compute tile holds, on all 32 cores, with the vector unit's matrix
# multiply-accumulate.
#
# The designs are the package's own, `IRON.matmul_program` and
# `IRON.matmul_transposed_program` (`src/linalg/design.jl` describes how they cut
# the matrices up over the array); this example builds them for whole-tile sizes,
# checks them against the host and times them. `*` and `mul!` on `NPUArray`s run
# the same designs for matrices of any size.
#
#     julia --project=examples examples/matmul_whole_array.jl            # print the design
#     IRON_RUN=1 julia --project=examples examples/matmul_whole_array.jl # run and time it

using IRON
using IRON: acctype
using BFloat16s: BFloat16
using Random, Printf

# --- running it -----------------------------------------------------------------

# Test operands and the exact product. `Int8` sums of up to 2^12 products stay
# below 2^26, so they are exact in `Int32` on the NPU and in `Float64` here, which
# lets BLAS compute the reference. The `BFloat16` operands are small integers, so
# every product and partial sum is an integer below 2^24 and exact in `Float32`
# whatever the order of summation: the comparison is for equality there too.
function operands(::Type{Int8}, M, K, N)
    K <= 2^16 || error("Int8 products of K = $K terms can overflow Int32")
    return rand(Int8, M, K), rand(Int8, K, N)
end
function operands(::Type{BFloat16}, M, K, N)
    64 * K < 2^24 || error("these BFloat16 test operands are exact only up to K = 2^18")
    return BFloat16.(rand(-8:8, M, K)), BFloat16.(rand(-8:8, K, N))
end
reference(A, B) = acctype(eltype(A)).(Float64.(A) * Float64.(B))

# With `transposed` the design takes A' and the host array uploaded is A'; forming
# it from A is not timed.
function run_case(::Type{T}, M, K, N; launches = 20, transposed = false, kwargs...) where {T}
    program = transposed ? matmul_transposed_program(M, K, N; kwargs...) :
        matmul_program(T, M, K, N; kwargs...)
    compiled = IRON.compile(program)

    A, B = operands(T, M, K, N)
    expected = reference(A, B)
    transposed && (A = permutedims(A))
    a, b = NPUArray(A), NPUArray(B)
    c = NPUArray{acctype(T)}(undef, M, N)
    IRON.run!(compiled, a, b, c)
    Array(c) == expected || error(
        "$T $(M)x$(K)x$(N): the NPU result differs from the host's in \
        $(count(Array(c) .!= expected)) of $(length(expected)) entries"
    )

    # The launch alone, then with the operands uploaded from host arrays and the
    # result downloaded into one.
    launch = minimum(@elapsed(IRON.run!(compiled, a, b, c; sync = false)) for _ in 1:launches)
    result = similar(expected)
    total = minimum(1:launches) do _
        @elapsed begin
            copyto!(a, A)
            copyto!(b, B)
            IRON.run!(compiled, a, b, c; sync = false)
            copyto!(result, c)
        end
    end
    result == expected || error("$T $(M)x$(K)x$(N): the result changed between launches")
    ops = 2.0 * M * K * N
    @printf(
        "%-13s %5d x %5d x %5d   exact   launch %8.3f ms (%7.1f GOP/s)   with transfers %8.3f ms (%7.1f GOP/s)\n",
        transposed ? "$T from A'" : "$T", M, K, N, 1.0e3 * launch, 1.0e-9 * ops / launch, 1.0e3 * total, 1.0e-9 * ops / total,
    )
    return nothing
end

if get(ENV, "IRON_RUN", "0") == "1"
    Random.seed!(1)
    run_case(Int8, 512, 512, 512; m = 64)
    for s in (1024, 2048, 4096)
        run_case(Int8, s, s, s)
    end
    for s in (1024, 2048, 4096)
        run_case(Int8, s, s, s; transposed = true)
    end
    for s in (512, 1024, 2048, 4096)
        run_case(BFloat16, s, s, s)
    end
else
    mlir = generate_mlir(matmul_program(Int8, 1024, 1024, 1024))
    println(count("aie.core", mlir), " cores, ", count("aie.objectfifo.link", mlir), " links, ")
    for line in split(mlir, '\n')
        occursin(r"aie\.objectfifo(\.link)?\"", line) && println(first(strip(line), 200))
    end
end
