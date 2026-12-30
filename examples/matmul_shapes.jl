# Matrix products of many sizes: `*` and `mul!` of `BFloat16` `NPUArray`s run on
# tile kernels, for matrices of any size. Sizes that are not whole tiles are used
# as they are, with no padded copy. The first product of a size compiles the
# design of its kernels, unless an earlier size or an earlier session left it in
# the cache, and makes the instructions of its launch; later products of the size
# only launch.
#
# This example multiplies matrices of random sizes, checks each product against the
# host and reports how long the first product of each size took, and how long a
# product takes after that.
#
#     julia --project=examples examples/matmul_shapes.jl            # list the sizes
#     IRON_RUN=1 julia --project=examples examples/matmul_shapes.jl # run them

using IRON
using BFloat16s: BFloat16
using LinearAlgebra: mul!
using Random, Printf, Statistics

include("check.jl")

# Small integers, so that every product and sum is exact in `Float32` and the
# result is compared for equality.
operands(M, K, N) = BFloat16.(rand(-8:8, M, K)), BFloat16.(rand(-8:8, K, N))

function shapes(count; seed = 1)
    rng = Random.Xoshiro(seed)
    return [(2 * rand(rng, 32:1024), 2 * rand(rng, 32:1024), rand(rng, 64:2048)) for _ in 1:count]
end

# The first product of a size, and the median of later ones.
function run_case(M, K, N; launches = 20)
    A, B = operands(M, K, N)
    a, b, c = NPUArray(A), NPUArray(B), NPUArray{Float32}(undef, M, N)
    first = @elapsed IRON.@sync mul!(c, a, b)
    check(
        Array(c) == Float32.(Float64.(A) * Float64.(B)),
        "$(M)x$(K)x$(N): the NPU result differs from the host's"
    )
    later = median(@elapsed(IRON.@sync mul!(c, a, b)) for _ in 1:launches)
    return first, later
end

if get(ENV, "IRON_RUN", "0") == "1"
    # The code that plans launches is compiled first.
    run_case(512, 512, 512)
    @printf("%-18s  %17s  %19s\n", "M x K x N", "first product (s)", "later products (ms)")
    for (M, K, N) in shapes(parse(Int, get(ENV, "IRON_SHAPES", "12")))
        first, later = run_case(M, K, N)
        @printf("%-18s  %17.3f  %19.3f\n", "$(M)x$(K)x$(N)", first, 1.0e3 * later)
    end
else
    println("Products of these sizes:")
    foreach(s -> println("  ", join(s, " x ")), shapes(12))
end
