# Matrix multiplication on the whole NPU2 array with a design written by hand:
# `C = A * B` of `Int8` matrices far larger than a compute tile holds, on all 32
# cores, with the vector unit's matrix multiply-accumulate.
#
# The design is the package's `matmul_transposed_program`, which takes A' so that
# a core reads the columns of both operands as they are stored
# (`src/linalg/design.jl` describes how it cuts the matrices up over the array).
# It is a `Program` of object FIFOs, workers and a runtime sequence like any that
# a user writes; this example builds it for whole-tile sizes, checks it against
# the host and times it. `*` and `mul!` on `NPUArray`s need no such design: they
# run on tile kernels, for matrices of any size.
#
#     julia --project=examples examples/matmul_whole_array.jl            # print the design
#     IRON_RUN=1 julia --project=examples examples/matmul_whole_array.jl # run and time it

using IRON
using Random, Printf

include("check.jl")

# --- running it -----------------------------------------------------------------

# Test operands and the exact product. `Int8` sums of up to 2^12 products stay
# below 2^26, so they are exact in `Int32` on the NPU and in `Float64` here, which
# lets BLAS compute the reference.
function operands(M, K, N)
    K <= 2^16 || error("Int8 products of K = $K terms can overflow Int32")
    return rand(Int8, M, K), rand(Int8, K, N)
end
reference(A, B) = Int32.(Float64.(A) * Float64.(B))

# The design takes A', and the host array uploaded is A'; forming it from A is not
# timed.
function run_case(M, K, N; launches = 20, kwargs...)
    T = Int8
    compiled = IRON.compile(matmul_transposed_program(M, K, N; kwargs...))

    A, B = operands(M, K, N)
    expected = reference(A, B)
    A = permutedims(A)
    a, b = NPUArray(A), NPUArray(B)
    c = NPUArray{Int32}(undef, M, N)
    IRON.run!(compiled, a, b, c)
    check(
        Array(c) == expected,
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
    check(result == expected, "$T $(M)x$(K)x$(N): the result changed between launches")
    ops = 2.0 * M * K * N
    @printf(
        "%-13s %5d x %5d x %5d   exact   launch %8.3f ms (%7.1f GOP/s)   with transfers %8.3f ms (%7.1f GOP/s)\n",
        "$T from A'", M, K, N, 1.0e3 * launch, 1.0e-9 * ops / launch, 1.0e3 * total, 1.0e-9 * ops / total,
    )
    return nothing
end

if get(ENV, "IRON_RUN", "0") == "1"
    Random.seed!(1)
    for s in (1024, 2048, 4096)
        run_case(s, s, s)
    end
else
    mlir = generate_mlir(matmul_transposed_program(1024, 1024, 1024))
    println(count("aie.core", mlir), " cores, ", count("aie.objectfifo.link", mlir), " links, ")
    for line in split(mlir, '\n')
        occursin(r"aie\.objectfifo(\.link)?\"", line) && println(first(strip(line), 200))
    end
end
