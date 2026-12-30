# An operation that a package outside of IRON adds to `@fuse`, with nothing but
# what the manual documents (see "An operation with a tile kernel" there): what
# it can do today, and marked as broken what only products and convolutions can.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

module Outside

    using IRON, BFloat16s
    import IRON.NPUTile as nt

    # The mean of each two rows that follow each other: `2M x N` to `M x N`.
    struct PairMeans{X} <: IRON.Operation{Float32, 2}
        x::X
    end
    Base.size(op::PairMeans) = (size(op.x, 1) ÷ 2, size(op.x, 2))

    function pair_means!(y, x, f::F, tiles) where {F}
        (rows, columns), j = tiles, nt.bid(1)
        for i in 1:nt.num_tiles(y, 1, tiles)
            pairs = reshape(Float32.(nt.load(x, (i, j), (2rows, columns))), (2, rows, columns))
            means = reshape(sum(pairs; dims = 1), (rows, columns)) .* 0.5f0
            nt.store(y, (i, j), f(means, (i, j)))
        end
        return nothing
    end
    IRON.kernel(::PairMeans) = pair_means!
    nt.default_tiles(::typeof(pair_means!), y, x, f) = (16, 16)
    nt.default_grid(::typeof(pair_means!), y, x, f, tiles) = (cld(size(y, 2), 16),)

    # The same, with a kernel for each of two widths of tiles and the seconds that
    # its author expects of them.
    struct PairMeansOf{X} <: IRON.Operation{Float32, 2}
        x::X
    end
    Base.size(op::PairMeansOf) = size(PairMeans(op.x))
    function IRON.choices(op::PairMeansOf, dest::NPUArray, f::IRON.StageFunction, asked::IRON.Asked)
        call(columns) = IRON.tile_call(
            pair_means!, (dest, op.x, f, nt.Constant((16, columns))); grid = (cld(size(op, 2), columns),),
        )
        return map([(32, 2.0e-4), (16, 1.0e-4)]) do (columns, seconds)
            IRON.StageChoice(IRON.TileCall[call(columns)], NPUArray[]; seconds)
        end
    end

end

using .Outside: PairMeans, PairMeansOf

outside_relu(x) = max(x, zero(x))
@fuse outside_alone!(y, x, b) = (y .= BFloat16.(outside_relu.(PairMeans(x) .+ b)); y)
@fuse outside_chosen!(y, x) = (y .= BFloat16.(PairMeansOf(x)); y)
@fuse outside_inner!(y, a, b) = (y .= BFloat16.(PairMeans(BFloat16.(outside_relu.(a .+ b)))); y)
# A product, an operation from outside and a product.
@fuse function outside_between!(y, h, m, W1, x, W2)
    h .= BFloat16.(W1 * x)
    m .= BFloat16.(PairMeans(h))
    y .= BFloat16.(W2 * m)
    return y
end

# The plan of what `f()` runs, as text.
outside_plan(f) = sprint(io -> IRON.@device_code_npu io = io f())

@testset "an operation from outside" begin
    x, b = host_array(BFloat16, 64, 32), host_array(BFloat16, 32)
    y = host_array(BFloat16, 32, 32)
    text = outside_plan(() -> outside_alone!(y, x, b))
    @test count("launch ", text) == 1 && occursin("`pair_means!` for tiles (16, 16) on a grid of 2", text)
    # Of several choices, the one with the least seconds.
    @test_broken occursin("`pair_means!` for tiles (16, 16) on a grid of 2", outside_plan(() -> outside_chosen!(y, x)))
    # The function inside of the operation is computed by its kernel.
    @test_broken count(r"^    `"m, outside_plan(() -> outside_inner!(y, x, host_array(BFloat16, 64, 32)))) == 1
end

if npu_present()
    @testset "an operation from outside on the NPU" begin
        numbers(rng, dims...) = BFloat16.(rand(rng, -2:2, dims...))
        rng = Xoshiro(1)
        means(x) = (Float32.(x[1:2:end, :]) .+ Float32.(x[2:2:end, :])) ./ 2
        X, B = numbers(rng, 64, 32), numbers(rng, 32)
        @test Array(outside_alone!(NPUArray{BFloat16}(undef, 32, 32), NPUArray(X), NPUArray(B))) == max.(means(X) .+ B, 0)
        C = numbers(rng, 64, 32)
        @test Array(outside_inner!(NPUArray{BFloat16}(undef, 32, 32), NPUArray(X), NPUArray(C))) == means(max.(X .+ C, 0))

        # One launch with the products before and after it.
        W1, W2 = numbers(rng, 64, 64), numbers(rng, 16, 32)
        run!() = outside_between!(
            NPUArray{BFloat16}(undef, 16, 32), NPUArray{BFloat16}(undef, 64, 32), NPUArray{BFloat16}(undef, 32, 32),
            NPUArray(W1), NPUArray(X), NPUArray(W2),
        )
        result = run!()
        @test Array(result) == BFloat16.(Float32.(W2) * BFloat16.(means(BFloat16.(Float32.(W1) * Float32.(X)))))
        IRON.reset_run_counts!()
        IRON.synchronize(run!())
        @test IRON.run_counts().runs == 1
    end
end
