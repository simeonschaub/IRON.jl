# Matrix products of many sizes on a few designs: `*` of `BFloat16` `NPUArray`s
# runs on a shape-generic design (see `IRON.generic_layout`), one of a few by the
# tiles a size takes, each compiled once. The cores read the sizes of each
# product at run time, and a new size only needs the instructions of its runtime
# sequence, which take a fraction of a second to make. The first product on a
# design also compiles it. Sizes that are not whole tiles are used as they are,
# with no padded copy.
#
# This example multiplies matrices of random sizes, checks each product against the
# host and reports how long the first product of each size took, and how long a
# product takes once its instructions are made, next to the design that is
# compiled for the size alone (`IRON.SHAPE_GENERIC[] = false`).
#
#     julia --project=examples examples/matmul_shapes.jl            # list the sizes
#     IRON_RUN=1 julia --project=examples examples/matmul_shapes.jl # run them

using IRON
using BFloat16s: BFloat16
using LinearAlgebra: mul!
using Random, Printf, Statistics

# Small integers, so that every product and sum is exact in `Float32` and the
# result is compared for equality.
operands(M, K, N) = BFloat16.(rand(-8:8, M, K)), BFloat16.(rand(-8:8, K, N))

function shapes(count; seed = 1)
    rng = Random.Xoshiro(seed)
    return [(2 * rand(rng, 32:1024), 2 * rand(rng, 32:1024), rand(rng, 64:2048)) for _ in 1:count]
end

# The first product of a size, and the median of later ones.
function run_case(M, K, N; generic::Bool, launches = 20)
    IRON.SHAPE_GENERIC[] = generic
    A, B = operands(M, K, N)
    a, b, c = NPUArray(A), NPUArray(B), NPUArray{Float32}(undef, M, N)
    first = @elapsed IRON.@sync mul!(c, a, b)
    Array(c) == Float32.(Float64.(A) * Float64.(B)) || error(
        "$(M)x$(K)x$(N): the NPU result differs from the host's"
    )
    later = median(@elapsed(IRON.@sync mul!(c, a, b)) for _ in 1:launches)
    return first, later
end

if get(ENV, "IRON_RUN", "0") == "1"
    # The code that makes plans is compiled first.
    run_case(512, 512, 512; generic = true)
    run_case(512, 512, 512; generic = false)
    @printf("%-18s  %21s  %21s\n", "", "first product (s)", "later products (ms)")
    @printf("%-18s  %10s %10s  %10s %10s\n", "M x K x N", "generic", "own", "generic", "own")
    for (M, K, N) in shapes(parse(Int, get(ENV, "IRON_SHAPES", "12")))
        g = run_case(M, K, N; generic = true)
        o = run_case(M, K, N; generic = false)
        @printf("%-18s  %10.3f %10.3f  %10.3f %10.3f\n", "$(M)x$(K)x$(N)", g[1], o[1], 1.0e3 * g[2], 1.0e3 * o[2])
    end
    IRON.SHAPE_GENERIC[] = true
else
    println("Products of these sizes, each on the shape-generic design and on its own:")
    foreach(s -> println("  ", join(s, " x ")), shapes(12))
end
