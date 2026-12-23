# With the NPU hidden: methods defined after a `@fuse` function has run take
# effect, the time of the search for sites, and the error for untyped code.
pushfirst!(ARGS, "host")
include(joinpath(@__DIR__, "bench.jl"))
launch_of(f) = only(launches_of(on_path, f))[1]

f = () -> custom(n1.A, n1.B)
before = launch_of(f)
println("same launch when called again: ", launch_of(f) === before)
@eval unrelated(x) = x
println("same launch after an unrelated method: ", launch_of(f) === before)
@eval half_relu(x) = max(x, zero(x)) * 0.25f0
println("another launch after `half_relu` was defined again: ", launch_of(f) !== before)

# An operation that is defined after fused code has run, with its kernel.
@eval begin
    struct Doubled{A <: NPUArray{BFloat16, 2}} <: IRON.Operation{Float32, 2}
        a::A
    end
    Base.size(op::Doubled) = size(op.a)
    function doubled!(y, a, f::F, tiles) where {F}
        M, tn = tiles
        j = nt.bid(1)
        nt.store(y, (1, j), f(Float32.(nt.load(a, (1, j), (M, tn))) .* 2.0f0))
        return nothing
    end
    IRON.kernel(::Doubled) = doubled!
    nt.default_tiles(::typeof(doubled!), y, a, f) = (size(a, 1), 16)
    nt.default_grid(::typeof(doubled!), y, a, f, tiles) = (cld(size(a, 2), 16),)
    @fuse twice(a, b) = BFloat16.(relu.(Doubled(BFloat16.(half_relu.(added(a, b))))))
end
seen = launches_of(on_path, () -> twice(n1.A, n1.B))
println("an operation defined later: ", length(seen), " launch of ", length(seen[1][2]), " arrays")

sites_time(g, args...) = @elapsed IRON.fused_sites(typeof(g), Tuple{map(Core.Typeof, args)...})
for _ in 1:2
    @printf(
        "search for sites: dense %.3f s, mlp %.3f s, deep %.3f s\n",
        sites_time(dense, n1.W1, n1.x, n1.b1), sites_time(mlp, n1.x, n1.W1, n1.b1, n1.W2, n1.b2, n1.W3, n1.b3),
        sites_time(deep, n1.x128, n1.Ws, n1.bs, 0.75f0)
    )
end

untyped = Any[n1.Ws...]
try
    Base.ScopedValues.with(() -> deep(n1.x128, untyped, n1.bs, 0.75f0), IRON.ON_TILES => true, IRON.FUSE_TRANSFORM => true, IRON.FUSE_STRICT => true)
catch e
    println(first(sprint(showerror, e), 700))
end
# Without `FUSE_STRICT` the same call runs, with its stages found as it runs.
println("untyped, not strict: ", length(launches_of(on_path, () -> deep(n1.x128, untyped, n1.bs, 0.75f0))), " launch")
