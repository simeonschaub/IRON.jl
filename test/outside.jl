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

    # `inner` is the expression that `x` may be, computed for each tile that is loaded.
    function pair_means!(y, x, inner::G, f::F, tiles) where {G, F}
        (rows, columns), j = tiles, nt.bid(1)
        for i in 1:nt.num_tiles(y, 1, tiles)
            pairs = reshape(Float32.(inner(nt.load(x, (i, j), (2rows, columns)), (i, j))), (2, rows, columns))
            means = reshape(sum(pairs; dims = 1), (rows, columns)) .* 0.5f0
            nt.store(y, (i, j), f(means, (i, j)))
        end
        return nothing
    end
    IRON.kernel(::PairMeans) = pair_means!
    IRON.takes_inner(::Type{<:PairMeans}) = true
    nt.default_tiles(::typeof(pair_means!), y, x, inner, f) = (16, 16)
    nt.default_grid(::typeof(pair_means!), y, x, inner, f, tiles) = (cld(size(y, 2), 16),)

    # The same of an array only, with a kernel for each of two widths of tiles and the
    # seconds that its author expects of them.
    as_loaded(tile, index) = tile
    array_means!(y, x, f::F, tiles) where {F} = pair_means!(y, x, as_loaded, f, tiles)
    struct PairMeansOf{X} <: IRON.Operation{Float32, 2}
        x::X
    end
    Base.size(op::PairMeansOf) = size(PairMeans(op.x))
    function IRON.choices(op::PairMeansOf, dest::NPUArray, f::IRON.StageFunction, asked::IRON.Asked)
        call(columns) = IRON.tile_call(
            array_means!, (IRON.kernel_arguments(op, dest, f)..., nt.Constant((16, columns))); grid = (cld(size(op, 2), columns),),
        )
        return map([(32, 2.0e-4), (16, 1.0e-4)]) do (columns, seconds)
            IRON.StageChoice(IRON.TileCall[call(columns)], NPUArray[]; seconds)
        end
    end

    # The means of the pairs of rows times `K`, which no field says. Its only constructor takes a keyword.
    struct Scaled{K, X} <: IRON.Operation{Float32, 2}
        x::X
        rows::Int
        Scaled{K}(x::X; rows::Int = 2) where {K, X} = new{K, X}(x, rows)
    end
    Base.size(op::Scaled) = (size(op.x, 1) ÷ op.rows, size(op.x, 2))
    IRON.operands(op::Scaled) = (op.x,)
    twice(tile, index) = 2 .* tile
    thrice(tile, index) = 3 .* tile
    means_twice!(y, x, inner::G, tiles) where {G} = pair_means!(y, x, inner, twice, tiles)
    means_thrice!(y, x, inner::G, tiles) where {G} = pair_means!(y, x, inner, thrice, tiles)
    IRON.kernel(::Scaled{2}) = means_twice!
    IRON.kernel(::Scaled{3}) = means_thrice!
    IRON.takes_inner(::Type{<:Scaled}) = true
    IRON.applies_function(::Scaled) = false
    nt.default_tiles(::Union{typeof(means_twice!), typeof(means_thrice!)}, y, x, inner) = (16, 16)
    nt.default_grid(::Union{typeof(means_twice!), typeof(means_thrice!)}, y, x, inner, tiles) = (cld(size(y, 2), 16),)

    # An operation that asks for an expression inside, but whose field can only be an array.
    struct Bounded{X <: NPUArray} <: IRON.Operation{Float32, 2}
        x::X
    end
    Base.size(op::Bounded) = size(PairMeans(op.x))
    IRON.kernel(::Bounded) = pair_means!
    IRON.takes_inner(::Type{<:Bounded}) = true

    # One whose two fields can only have one type.
    struct Alike{X} <: IRON.Operation{Float32, 2}
        a::X
        b::X
    end
    Base.size(op::Alike) = size(PairMeans(op.a))
    IRON.takes_inner(::Type{<:Alike}) = true

    # The means of the pairs of rows of `a .- b`.
    struct Differences{A, B} <: IRON.Operation{Float32, 2}
        a::A
        b::B
    end
    Base.size(op::Differences) = size(PairMeans(op.a))
    function differences!(y, a, b, inner::G, f::F, tiles) where {G, F}
        (rows, columns), j = tiles, nt.bid(1)
        for i in 1:nt.num_tiles(y, 1, tiles)
            first = Float32.(inner(nt.load(a, (i, j), (2rows, columns)), (i, j)))
            pairs = reshape(first .- Float32.(nt.load(b, (i, j), (2rows, columns))), (2, rows, columns))
            nt.store(y, (i, j), f(reshape(sum(pairs; dims = 1), (rows, columns)) .* 0.5f0, (i, j)))
        end
        return nothing
    end
    IRON.kernel(::Differences) = differences!
    IRON.takes_inner(::Type{<:Differences}) = true
    nt.default_tiles(::typeof(differences!), y, a, b, inner, f) = (16, 16)
    nt.default_grid(::typeof(differences!), y, a, b, inner, f, tiles) = (cld(size(y, 2), 16),)

    # Its method of `choices` passes the field.
    struct FieldPassed{X} <: IRON.Operation{Float32, 2}
        x::X
    end
    Base.size(op::FieldPassed) = size(PairMeans(op.x))
    IRON.takes_inner(::Type{<:FieldPassed}) = true
    IRON.choices(op::FieldPassed, dest::NPUArray, f::IRON.StageFunction, asked::IRON.Asked) =
        [IRON.StageChoice(IRON.TileCall[IRON.tile_call(array_means!, (dest, op.x, f, nt.Constant((16, 16))); grid = (2,))])]

    # Each 8 columns and the 8 after them, swapped: the result has the size of the array.
    struct Swapped{X} <: IRON.Operation{BFloat16, 2}
        x::X
    end
    Base.size(op::Swapped) = size(op.x)
    function swapped!(y, x, inner::G, f::F, tiles) where {G, F}
        (rows, columns), j = tiles, nt.bid(1)
        for i in 1:nt.num_tiles(x, 1, tiles)
            both = inner(nt.load(x, (i, j), (rows, 2columns)), (i, j))
            nt.store(y, (i, 2j - 1), f(nt.extract(both, (1, 2), tiles), (i, 2j - 1)))
            nt.store(y, (i, 2j), f(nt.extract(both, (1, 1), tiles), (i, 2j)))
        end
        return nothing
    end
    IRON.kernel(::Swapped) = swapped!
    IRON.takes_inner(::Type{<:Swapped}) = true
    nt.default_tiles(::typeof(swapped!), y, x, inner, f) = (16, 8)
    nt.default_grid(::typeof(swapped!), y, x, inner, f, tiles) = (cld(size(y, 2), 16),)

end

using .Outside: PairMeans, PairMeansOf, Swapped, Scaled, Bounded, Alike, Differences, FieldPassed

outside_relu(x) = max(x, zero(x))
@fuse outside_alone!(y, x, b) = (y .= BFloat16.(outside_relu.(PairMeans(x) .+ b)); y)
@fuse outside_chosen!(y, x) = (y .= BFloat16.(PairMeansOf(x)); y)
@fuse outside_inner!(y, a, b) = (y .= BFloat16.(PairMeans(BFloat16.(outside_relu.(a .+ b)))); y)
@fuse outside_apart!(y, a, b) = (y .= BFloat16.(PairMeansOf(BFloat16.(outside_relu.(a .+ b)))); y)
@fuse outside_numbers!(y, a, b, r, s, t) = (y .= BFloat16.((s .+ PairMeans(BFloat16.(outside_relu.(a .+ b) .* r))) .* t); y)
# The array of the function inside is used again.
@fuse function outside_again!(y, z, a, b)
    t = BFloat16.(outside_relu.(a .+ b))
    y .= BFloat16.(PairMeans(t))
    z .= BFloat16.(t .* 2.0f0)
    return y, z
end
# The function inside reads the array that the stage stores into.
@fuse outside_into!(y, a) = (y .= BFloat16.(Swapped(BFloat16.(outside_relu.(a .+ y)))); y)
@fuse outside_scaled!(y, a, b, s) = (y .= BFloat16.(Scaled{3}(BFloat16.(outside_relu.(a .+ b) .* s)) .+ s); y)
@fuse outside_bounded!(y, a, b) = (y .= BFloat16.(Bounded(BFloat16.(outside_relu.(a .+ b)))); y)
@fuse outside_alike!(y, a, b) = (y .= BFloat16.(Alike(BFloat16.(outside_relu.(a .+ b)), b)); y)
@fuse outside_passed!(y, a, b) = (y .= BFloat16.(FieldPassed(BFloat16.(outside_relu.(a .+ b)))); y)
# An expression in place of the first array, of the second, of both, and of both the same.
@fuse outside_first!(y, a, b, s) = (y .= BFloat16.(Differences(BFloat16.(outside_relu.(a .* s)), b)); y)
@fuse outside_second!(y, a, b, s) = (y .= BFloat16.(Differences(a, BFloat16.(outside_relu.(b .* s)))); y)
@fuse outside_both!(y, a, b, r, s) = (y .= BFloat16.(Differences(BFloat16.(outside_relu.(a .* r)), BFloat16.(outside_relu.(b .* s)))); y)
@fuse outside_same!(y, a, b) = (t = BFloat16.(a .+ b); y .= BFloat16.(Differences(t, t)); y)
# The operation is in the expression around it twice, with a number between.
@fuse outside_twice!(y, a, b, r, s, t) = (m = PairMeans(BFloat16.(outside_relu.(a .* s .+ b))); y .= BFloat16.(r .* m .+ t .* m); y)
# An operation inside, the array of the function inside in the expression around, and as the destination.
@fuse outside_nested!(y, a, b) = (y .= BFloat16.(PairMeans(BFloat16.(outside_relu.(PairMeans(a) .+ b)))); y)
@fuse outside_around!(y, a, b) = (t = BFloat16.(outside_relu.(a .+ b)); y .= BFloat16.(Swapped(t) .+ t); y)
@fuse outside_onto!(a, b) = (t = BFloat16.(outside_relu.(a .+ b)); t .= BFloat16.(Swapped(t)); t)
@fuse outside_last!(a, b) = (t = BFloat16.(outside_relu.(a .+ b)); t .= BFloat16.(Swapped(t)))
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
    @test occursin("`array_means!` for tiles (16, 16) on a grid of 2", outside_plan(() -> outside_chosen!(y, x)))
    # The function inside of the operation is computed by its kernel, if that takes one.
    c = host_array(BFloat16, 64, 32)
    @test count(r"^    `"m, outside_plan(() -> outside_inner!(y, x, c))) == 1
    stages(f) = length(only(IRON.stage_lists(f)))
    @test stages(() -> outside_inner!(y, x, c)) == 1
    @test stages(() -> outside_apart!(y, x, c)) == 2
    @test stages(() -> outside_again!(y, host_array(BFloat16, 64, 32), x, c)) == 3
    # The stage stores into another array, which a second one copies.
    @test stages(() -> outside_into!(c, x)) == 2
    # The numbers of the function inside go before those of the one around, whatever their order in the code.
    (dest, stage), = only(IRON.stage_lists(() -> outside_numbers!(y, x, c, 2.0f0, 1.0f0, 0.5f0)))
    @test IRON.stage_numbers(stage) == [1, 2, 0.5]
    @test only(IRON.plan_list(IRON.Planning(), [(dest, stage)], 3)).floats == 3 .+ [2, 1, 3]
    floats(f) = only(IRON.plan_list(IRON.Planning(), only(IRON.stage_lists(f)), 0)).floats
    @test floats(() -> outside_twice!(y, x, c, 1.0f0, 2.0f0, 3.0f0)) == [2, 1, 3]

    # The operation keeps its type, whatever its constructors give.
    (_, stage), = only(IRON.stage_lists(() -> outside_scaled!(y, x, c, 2.0f0)))
    @test IRON.operation_of(stage) isa Scaled{3} && IRON.operation_of(stage).rows == 2
    text = outside_plan(() -> outside_scaled!(y, x, c, 2.0f0))
    @test occursin("`means_thrice!`", text) && !occursin("`means_twice!`", text)
    @test floats(() -> outside_scaled!(y, x, c, 2.0f0)) == [1, 2]
    @test stages(() -> outside_bounded!(y, x, c)) == 2
    @test stages(() -> outside_alike!(y, x, c)) == 2
    @test_throws "kernel_arguments(op, dest, f)" outside_plan(() -> outside_passed!(y, x, c))
    # Only the first array of an operation is computed by its kernel.
    @test stages(() -> outside_first!(y, x, c, 2.0f0)) == 1
    @test stages(() -> outside_second!(y, x, c, 2.0f0)) == 2
    @test stages(() -> outside_both!(y, x, c, 2.0f0, 3.0f0)) == 2
    @test stages(() -> outside_same!(y, x, c)) == 2
    # Not one with an operation, nor one that is used besides.
    @test stages(() -> outside_nested!(host_array(BFloat16, 16, 32), x, y)) == 2
    @test stages(() -> outside_around!(host_array(BFloat16, 64, 32), x, c)) == 2
    @test stages(() -> outside_onto!(x, c)) == stages(() -> outside_last!(x, c)) == 2
    # The kernel would read the array of the function inside after it stored there.
    (dest, stage), = only(IRON.stage_lists(() -> outside_into!(c, x)))
    @test IRON.stage_choices(c, stage) === nothing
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

        again = outside_again!(NPUArray{BFloat16}(undef, 32, 32), NPUArray{BFloat16}(undef, 64, 32), NPUArray(X), NPUArray(C))
        @test map(Array, again) == (means(max.(X .+ C, 0)), max.(X .+ C, 0) .* 2)
        swapped = max.(X .+ C, 0)[:, [9:16; 1:8; 25:32; 17:24]]
        @test Array(outside_into!(NPUArray(C), NPUArray(X))) == swapped
        @test Array(outside_onto!(NPUArray(X), NPUArray(C))) == swapped
        inner = max.(X .+ C, 0) .* 2
        @test Array(outside_numbers!(NPUArray{BFloat16}(undef, 32, 32), NPUArray(X), NPUArray(C), 2.0f0, 1.0f0, 0.5f0)) ==
            (1 .+ means(inner)) .* 0.5

        relu2(x) = max.(x .* 2, 0)
        new() = NPUArray{BFloat16}(undef, 32, 32)
        @test Array(outside_scaled!(new(), NPUArray(X), NPUArray(C), 2.0f0)) == means(inner) .* 3 .+ 2
        @test Array(outside_first!(new(), NPUArray(X), NPUArray(C), 2.0f0)) == means(relu2(X) .- C)
        @test Array(outside_second!(new(), NPUArray(X), NPUArray(C), 2.0f0)) == means(X .- relu2(C))
        @test Array(outside_both!(new(), NPUArray(X), NPUArray(C), 2.0f0, 2.0f0)) == means(relu2(X) .- relu2(C))
        @test Array(outside_twice!(new(), NPUArray(X), NPUArray(C), 1.0f0, 2.0f0, 0.5f0)) == means(max.(X .* 2 .+ C, 0)) .* 1.5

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
