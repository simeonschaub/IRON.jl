# What needs no NPU: the sites that typed code gives, and that the launches build.
include(joinpath(@__DIR__, "cases.jl"))
function show_sites(f, args...)
    F = typeof(f)
    sites, problems = IRON.fused_sites(F, Tuple{map(Core.Typeof, args)...})
    println(f, ": ", length(sites), " sites, ", length(problems), " problems")
    foreach(s -> println("    ", basename(String(s.file)), ":", s.line, "  ", s.kind), sites)
    return foreach(p -> println("    problem: ", p), problems)
end
M, K, N = 64, 64, 32
host(a) = NPUArray{eltype(a), ndims(a)}(nothing, a)
W, x, b = host(bf(M, K)), host(bf(K, N)), host(bf(M))
show_sites(dense, W, x, b)
show_sites(mlp, x, W, b, W, b, W, b)
show_sites(deep, x, [W, W, W], [b, b, b], 0.5f0)
show_sites(read_between, x, W, b, W, b)
show_sites(custom, x, x)
show_sites(custom_then_dense, x, x, W, b)
# Untyped: a `Vector{Any}` of weights.
show_sites(deep, x, Any[W, W], Any[b, b], 0.5f0)
