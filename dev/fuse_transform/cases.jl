# The cases of the prototype of the compiled `@fuse` (see `src/fuse/transform.jl`).
using IRON, NNlib, BFloat16s, Random, LinearAlgebra
using IRON: nt, NPUArray
using NNlib: relu, softmax

# --- products ---------------------------------------------------------------------------

@fuse dense(W, x, b) = BFloat16.(relu.(W * x .+ b))

@fuse function mlp(x, W1, b1, W2, b2, W3, b3)
    h1 = BFloat16.(relu.(W1 * x .+ b1))
    h2 = BFloat16.(relu.(W2 * h1 .+ b2))
    return softmax(W3 * h2 .+ b3; dims = 1)
end

# A loop over layers of one size, with a number that the cores take at run time.
@fuse function deep(x, Ws, bs, s)
    h = x
    for l in eachindex(Ws)
        h = BFloat16.(relu.(Ws[l] * h .+ bs[l]) .* s)
    end
    return h
end

# The host reads between two layers.
@fuse function read_between(x, W1, b1, W2, b2)
    h = BFloat16.(relu.(W1 * x .+ b1))
    scale = Float32(maximum(Float32.(Array(h))))
    return BFloat16.((W2 * h .+ b2) .* inv(scale))
end

# --- an operation that is neither a product nor a convolution, defined here -----------------

# The sum of two matrices, as `Float32`.
struct Added{A <: NPUArray{BFloat16, 2}, B <: NPUArray{BFloat16, 2}} <: IRON.Operation{Float32, 2}
    a::A
    b::B
end
Base.size(op::Added) = size(op.a)
added(a::NPUArray, b::NPUArray) = Added(a, b)
added(a::AbstractArray, b::AbstractArray) = Float32.(a) .+ Float32.(b)

# The kernel: a grid point is a tile of `tn` columns of all rows.
function added!(y, a, b, f::F, tiles) where {F}
    M, tn = tiles
    j = nt.bid(1)
    sums = Float32.(nt.load(a, (1, j), (M, tn))) .+ Float32.(nt.load(b, (1, j), (M, tn)))
    nt.store(y, (1, j), f(sums, (1, j)))
    return nothing
end
IRON.kernel(::Added) = added!
nt.default_tiles(::typeof(added!), y, a, b, f) = (size(a, 1), 16)
nt.default_grid(::typeof(added!), y, a, b, f, tiles) = (cld(size(a, 2), 16),)

half_relu(x) = max(x, zero(x)) * 0.5f0

@fuse custom(a, b) = BFloat16.(half_relu.(added(a, b)))
@fuse custom_scaled(a, b, s) = BFloat16.(relu.(added(a, b)) .* s)
@fuse custom_biased(a, b, bias, s) = BFloat16.(relu.(added(a, b) .+ bias) .* s)

# The same sum by a kernel that takes no function: the expression around it is
# a stage of its own in the same launch.
struct Summed{A <: NPUArray{BFloat16, 2}, B <: NPUArray{BFloat16, 2}} <: IRON.Operation{Float32, 2}
    a::A
    b::B
end
Base.size(op::Summed) = size(op.a)
summed(a::NPUArray, b::NPUArray) = Summed(a, b)
function summed!(y, a, b, tiles)
    M, tn = tiles
    j = nt.bid(1)
    nt.store(y, (1, j), Float32.(nt.load(a, (1, j), (M, tn))) .+ Float32.(nt.load(b, (1, j), (M, tn))))
    return nothing
end
IRON.kernel(::Summed) = summed!
IRON.applies_function(::Summed) = false
nt.default_tiles(::typeof(summed!), y, a, b) = (size(a, 1), 16)
nt.default_grid(::typeof(summed!), y, a, b, tiles) = (cld(size(a, 2), 16),)
@fuse without_function(a, b, bias, s) = BFloat16.(relu.(summed(a, b) .+ bias) .* s)
@fuse without_function_alone(a, b) = copy(summed(a, b))

# Broadcasts over arrays without an operation, and one over the result of a product.
@fuse plain(a, b, bias, s) = BFloat16.(relu.(Float32.(a) .+ Float32.(b) .+ Float32.(bias)) .* s)
@fuse plain_same_type(a, b) = max.(a, b)
@fuse function plain_after_dense(W, x, b, c)
    h = BFloat16.(relu.(W * x .+ b))
    return max.(h, c)
end

# A convolution, pooled.
@fuse convolved(x, w, b) = BFloat16.(NNlib.maxpool(relu.(NNlib.conv(x, w) .+ b), (2, 2)))

# The operation and a product in one function.
@fuse function custom_then_dense(a, b, W, bias)
    h = BFloat16.(relu.(added(a, b)))
    return BFloat16.(relu.(W * h .+ bias))
end

# The same with results in arrays that exist.
@fuse dense!(h, W, x, b) = (h .= BFloat16.(relu.(W * x .+ b)); h)
@fuse function mlp!(p, h1, h2, x, W1, b1, W2, b2, W3, b3)
    h1 .= BFloat16.(relu.(W1 * x .+ b1))
    h2 .= BFloat16.(relu.(W2 * h1 .+ b2))
    p .= softmax(W3 * h2 .+ b3; dims = 1)
    return p
end
@fuse function deep!(hs, x, Ws, bs, s)
    h = x
    for l in eachindex(Ws)
        hs[l] .= BFloat16.(relu.(Ws[l] * h .+ bs[l]) .* s)
        h = hs[l]
    end
    return h
end
@fuse custom!(y, a, b) = (y .= BFloat16.(half_relu.(added(a, b))); y)
@fuse function custom_then_dense!(h, y, a, b, W, bias)
    h .= BFloat16.(relu.(added(a, b)))
    y .= BFloat16.(relu.(W * h .+ bias))
    return y
end

on_path(f) = Base.ScopedValues.with(f, IRON.ON_TILES => true, IRON.FUSE_TRANSFORM => true)
on_queue(f) = Base.ScopedValues.with(f, IRON.ON_TILES => true)

bf(dims...) = BFloat16.(rand(MersenneTwister(sum(dims)), Float32, dims...) .- 0.5f0)
