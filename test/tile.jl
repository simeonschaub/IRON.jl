# Tile kernels: what the analysis derives from a kernel, what it rejects, and,
# on a machine with an NPU, kernels against the host. The kernels of the
# examples (`tile_examples.jl`) are the subjects of some of these tests.
#
#     julia --project=test test/tile.jl

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

using IRON
import IRON.NPUTile as nt
using BFloat16s: BFloat16
import NNlib
using Microfloats: Microfloats
using LinearAlgebra: LowerTriangular, UpperTriangular
using Random: Xoshiro
using Test

include("tile_example_kernels.jl")

module TileKernels
    using IRON
    import IRON.NPUTile as nt
    using BFloat16s: BFloat16
    using LinearAlgebra: mul!
    using ..TileExamples: layernorm!, dense!, normalized, plus_bias_sums

    # The tile sizes of `dense!` for the packed weights `wb` and the input `x`.
    dense_tiles(wb, x) = nt.Constant((size(wb, 1) ÷ (size(x, 1) + 1), 16, size(x, 1)))

    relu(x) = max(x, zero(x))
    relu_bias(acc, b) = BFloat16.(relu.(acc .+ Float32.(b)))

    # Sums of `M` tiles of rows held side by side, stored for as many tiles as
    # the result has: more than it holds if the result has more rows.
    function held_columns!(y, M)
        j, sums = nt.bid(1), zeros(BFloat16, 16, 16 * M)
        for i in 1:nt.num_tiles(y, 1, (16, 16))
            nt.store(y, (i, j), nt.extract(sums, (1, i), (16, 16)))
        end
        return nothing
    end

    # `x` times 2, and the last of `groups` tiles of columns times `last`: the
    # tile is loaded and stored at three places in the code.
    function doubled_groups!(y, x, groups::Int, tiles)
        tm, tn, last = tiles
        j = nt.bid(1)
        place!(c, by) = nt.store(y, (1, c), BFloat16.(by .* Float32.(nt.load(x, (1, c), (tm, tn)))))
        if groups >= 3
            for g in 1:(groups - 1)
                place!(4 * (g - 1) + j, 2.0f0)
            end
            place!(4 * (groups - 1) + j, Float32(last))
        else
            for g in 1:groups
                place!(4 * (g - 1) + j, 2.0f0)
            end
        end
        return nothing
    end

    # A product over bands of the weights and `groups` of columns, with `x` in
    # tiles that a memory tile holds `hold` rows of. `which` is how it is loaded:
    # in a loop of its own, or `:shared` by the cores of a column too, `:late`
    # from the second part on, with a bias of the core's `:own` before it, or
    # `:twice` in the loop.
    function held_product!(y, W, x, b, parts::Int, groups::Int, tiles, ::Val{which} = Val(:alone)) where {which}
        tm, tn, Kp, hold = tiles
        j, i = nt.bid(1), nt.bid(2)
        xs = nt.eachtile(x, (Kp, tn); edge = (:overlap, :pad), hold)
        for g in 1:groups
            c = which === :shared ? g : 4 * (g - 1) + j
            sums = zeros(eltype(W) === Int8 ? Int32 : Float32, tm, tn)
            if which === :own
                sums = sums .+ nt.load(b, (1, c), (1, tn))
            end
            for p in (which === :late ? 2 : 1):parts
                w = nt.load(W, (i, p), (tm, Kp); edge = :overlap)
                sums = muladd(w, nt.load(xs, (p, c)), sums)
                if which === :twice
                    sums = muladd(w, nt.load(xs, (p, c + 4)), sums)
                end
            end
            nt.store(y, (i, 4 * (g - 1) + j), sums; edge = (:overlap, :pad))
        end
        return nothing
    end

    # A dense layer with the weights and the bias as arrays of their own.
    function dense_columns!(y, W, x, b, f::F, tiles) where {F}
        tm, tn, K = tiles
        j = nt.bid(1)
        xs = nt.load(x, (1, j), (K, tn))
        for i in 1:nt.num_tiles(W, 1, (tm, K))
            acc = muladd(nt.load(W, (i, 1), (tm, K)), xs, zeros(Float32, tm, tn))
            nt.store(y, (i, j), f(acc, nt.load(b, i, (tm,))))
        end
        return nothing
    end

    # Products of `Int8`, whose sums a core holds in blocks of 8x8, and what
    # else uses them: `how`, a constant, says what.
    function int8_uses!(y, s, W, x, b, how, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        xs = nt.load(x, (1, j), (K, tn))
        for i in 1:nt.num_tiles(W, 1, (tm, K))
            w = nt.load(W, (i, 1), (tm, K))
            acc = int8_use(Val(how), w, xs, zeros(Int32, tm, tn), j)
            if how === :stored_and_biased
                # A sum stored and also added to: put in columns once.
                nt.store(s, (i, j), acc)
                nt.store(y, (i, j), acc .+ nt.load(b, i, (tm,)))
            else
                nt.store(y, (i, j), acc)
            end
        end
        return nothing
    end
    @inline int8_use(::Val, w, xs, acc, j) = muladd(w, xs, acc)
    # In a loop, which carries the sums in blocks.
    @inline function int8_use(::Val{:loop}, w, xs, acc, j)
        for _ in 1:3
            acc = muladd(w, xs, acc)
        end
        return acc
    end
    # Products in one arm of a branch, and a broadcast in the other.
    @inline function int8_use(::Val{:branch}, w, xs, acc, j)
        if j & 1 == 1
            acc = muladd(w, xs, acc)
        else
            acc = acc .+ Int32(1)
        end
        return acc
    end
    # The sums of products in the loop, read by a broadcast in it.
    @inline function int8_use(::Val{:read_in_loop}, w, xs, acc, j)
        for _ in 1:2
            acc = muladd(w, xs, acc) .+ Int32(1)
        end
        return acc
    end
    # The functions of tiles, on sums in blocks.
    @inline int8_use(::Val{:broadcast}, w, xs, acc, j) = muladd(w, xs, acc) .* Int32(2)
    @inline function int8_use(::Val{:indexed}, w, xs, acc, j)
        sums = muladd(w, xs, acc)
        sums[2, 3] = sums[1, 1]
        return sums
    end
    @inline int8_use(::Val{:copied}, w, xs, acc, j) = copyto!(zeros(Int32, size(acc)...), muladd(w, xs, acc))
    @inline function int8_use(::Val{:reshaped}, w, xs, acc, j)
        tm, tn = size(acc)
        return reshape(reshape(muladd(w, xs, acc), tm * tn) .+ Int32(1), tm, tn)
    end
    @inline function int8_use(::Val{:part}, w, xs, acc, j)
        # A product into the columns of a part of the sums, which are whole
        # blocks, and a part read.
        tm, tn = size(acc)
        acc = nt.insert(acc, (1, 2), muladd(w, nt.extract(xs, (1, 1), (size(xs, 1), 8)), nt.extract(acc, (1, 2), (tm, 8))))
        return acc .+ nt.extract(acc, (1, 1), (tm, tn))
    end

    # `x` rounded to `Int8`, whole or a vector at a time.
    function rounded!(y, x, n::Int, how, shift)
        index = (nt.bid(1), nt.bid(2))
        t = nt.load(x, index, (32, 16))
        nt.store(y, index, shift_round_saturate.(Int8, how === :lanes ? t .+ t : t, how === :computed ? n : shift))
        return nothing
    end

    function int8_rounded!(y, W, x, n::Int, ::Type{S}, how, shift) where {S}
        w, xs = nt.load(W, (nt.bid(2), 1), (32, 64)), nt.load(x, (1, nt.bid(1)), (64, 16))
        c = zeros(S, 32, 16)
        how === :bias && (c = c .+ S(9))
        how === :indexed && (w[3, 3] = Int8(1))
        c = nt.muladd_rounded(w, xs, c; shift = how === :computed ? n : shift)
        how in (:relu, :twice) && (c = max.(c, S(0)))
        how === :twice && (c = min.(c .- S(3), S(40)))
        # A column of ones that is repeated has no other lanes than its own.
        how === :column && (c = c .+ ones(S, 32, 1))
        nt.store(y, (nt.bid(2), nt.bid(1)), S === Int16 ? shift_round_saturate.(Int8, c, 4) : c)
        return nothing
    end

    # A function to `Int8` of the sums of a product.
    function int8_transposed!(y, Wt, x, how, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        xs = nt.load(x, (1, j), (K, tn))
        for i in 1:nt.num_tiles(Wt, 2, (K, tm))
            w = nt.load(Wt, (1, i), (K, tm))
            acc = muladd(how === :transpose ? transpose(w) : w', xs, zeros(Int32, tm, tn))
            how === :indexed && (acc[1, 1] += Int32(1))
            nt.store(y, (i, j), acc)
        end
        return
    end
    function int8_narrowed!(y, W, x, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        acc = muladd(nt.load(W, (1, 1), (tm, K)), nt.load(x, (1, j), (K, tn)), zeros(Int32, tm, tn))
        nt.store(y, (1, j), Int8.(max.(acc, Int32(0))))
        return nothing
    end

    # Vectors of a tile from rows that are the first of a strip of 8, but for
    # the last one.
    function rows_loaded!(y, x)
        t, out = nt.load(x, (1, 1), (64, 16)), zeros(Int32, 64, 16)
        for j in 1:16
            IRON.vstore!(IRON.vload(IRON.Vec{16, Int32}, t, 17, j), out, 1, j)
            for i in 1:16:64
                IRON.vstore!(IRON.vload(IRON.Vec{16, Int32}, t, i, j), out, i, j)
            end
            for i in 1:4
                IRON.vstore!(IRON.vload(IRON.Vec{16, Int32}, t, 16 * (i - 1) + 1, j), out, 16 * (i - 1) + 1, j)
                IRON.vstore!(IRON.vload(IRON.Vec{16, Int32}, t, 12 * (i - 1) + 1, j), out, 1, j)
            end
        end
        nt.store(y, (1, 1), out)
        return nothing
    end

    # A part of a tile that is not contiguous, stored.
    function part_stored!(y, x, tiles)
        tm, tn, K = tiles
        nt.store(y, (1, 1), nt.extract(nt.load(x, (1, 1), (tm, tn)), (1, 1), (16, tn)))
        return nothing
    end

    # The first `U` columns of the weights times as many rows of `x`, into
    # the columns of a part of the sums. `U` is a constant.
    function part_products!(y, W, x, U, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        xs = nt.load(x, (1, j), (K, tn))
        for i in 1:nt.num_tiles(W, 1, (tm, K))
            w = nt.load(W, (i, 1), (tm, K))
            sums = zeros(Float32, tm, 2 * tn)
            product = muladd(nt.extract(w, (1, 1), (tm, U)), nt.extract(xs, (1, 1), (U, tn)), nt.extract(sums, (1, 2), (tm, tn)))
            sums = nt.insert(sums, (1, 2), product)
            nt.store(y, (i, j), nt.extract(sums, (1, 2), (tm, tn)))
        end
        return nothing
    end

    # Parts at an index that counts parts, as in cuTile.jl: the quarters of
    # a tile in another order, two elements of a column, with the forms of
    # `Val` too, and an element inserted as a number.
    function quadrants!(y, x)
        t = nt.load(x, (1, 1), (16, 64))
        out = zeros(BFloat16, 16, 64)
        out = nt.insert(out, (1, 1), nt.extract(t, (1, 4), (16, 16)))
        out = nt.insert(out, Val((1, 2)), nt.extract(t, Val((1, 3)), Val((16, 16))))
        out = nt.insert(out, (1, 3), nt.extract(t, (1, 1), (16, 16)))
        out = nt.insert(out, (1, 4), nt.extract(t, (1, 2), (16, 16)))
        out = nt.insert(out, (2, 7), nt.extract(t, (5, 3), (2, 1)))
        out = nt.insert(out, (3, 5), 7.0f0)
        nt.store(y, (1, 1), out)
        return nothing
    end

    # An insert into a tile that is used afterwards, which is left as it is. The tile is doubled so that a core
    # has one: tiles that are only widened are read where they come from.
    function kept_insert!(y1, y2, x)
        t = 2 .* Float32.(nt.load(x, (1, 1), (16, 32)))
        u = nt.insert(t, (1, 2), zeros(Float32, 16, 16))
        nt.store(y2, (1, 1), BFloat16.(u))
        nt.store(y1, (1, 1), BFloat16.(t))
        return nothing
    end

    # A part at an index computed at run time.
    function computed_extract!(y, x)
        t = nt.load(x, (1, 1), (16, 32))
        nt.store(y, (1, nt.bid(1)), nt.extract(t, (1, nt.bid(1)), (16, 16)))
        return nothing
    end

    # An insert at an index computed at run time.
    function computed_insert!(y, x)
        u = nt.insert(zeros(BFloat16, 16, 32), (1, nt.bid(1)), nt.load(x, (1, 1), (16, 16)))
        nt.store(y, (1, nt.bid(1)), u)
        return nothing
    end

    # A part at one of two indices, whichever a branch on data picks: a launch
    # checks both.
    function chosen_extract!(y, x, a)
        k = 1 + ifelse(nt.load(a, (1,), (16,))[1] > 0, Int32(0), nt.bid(1))
        t = nt.load(x, (1, 1), (16, 32))
        nt.store(y, (1, 1), nt.extract(t, (1, k), (16, 16)))
        return nothing
    end

    # Parts at an index read from data, which a launch cannot check.
    function data_extract!(y, x, a)
        k = Int(nt.load(a, (1,), (16,))[1])
        t = nt.load(x, (1, 1), (16, 32))
        nt.store(y, (1, 1), nt.extract(t, (1, k), (16, 16)))
        return nothing
    end
    function data_insert!(y, x, a)
        k = Int(nt.load(a, (1,), (16,))[1])
        nt.store(y, (1, 1), nt.insert(zeros(BFloat16, 16, 32), (1, k), nt.load(x, (1, 1), (16, 16))))
        return nothing
    end

    # A part that is changed in place, and a tile changed while its part is read.
    function part_changed!(y, x)
        t = Float32.(nt.load(x, (1, 1), (16, 32)))
        p = nt.extract(t, (1, 1), (16, 16))
        p[1, 1] = 1.0f0
        nt.store(y, (1, 1), BFloat16.(p))
        return nothing
    end
    function tile_changed!(y, x)
        t = Float32.(nt.load(x, (1, 1), (16, 32)))
        p = nt.extract(t, (1, 1), (16, 16))
        t[1, 1] = 1.0f0
        nt.store(y, (1, 1), BFloat16.(p))
        return nothing
    end

    # A product with the weights in tiles along both dimensions, of any element types.
    function any_product!(y, W, x, ::Type{S}, tiles) where {S}
        tm, tn, Kp = tiles
        j = nt.bid(1)
        for i in 1:nt.num_tiles(W, 1, (tm, Kp))
            acc = zeros(S, tm, tn)
            for p in 1:nt.num_tiles(W, 2, (tm, Kp))
                w, xs = nt.load(W, (i, p), (tm, Kp); edge = (:overlap, :pad)), nt.load(x, (p, j), (Kp, tn); edge = (:pad, :overlap))
                acc = muladd(w, xs, acc)
            end
            nt.store(y, (i, j), acc; edge = :overlap)
        end
        return nothing
    end

    # The same with one part of the weights, all rows of the result held at
    # once, and a loop of its own to store them.
    function held_product!(y, W, x, M)
        j = nt.bid(1)
        xs, sums = nt.load(x, (1, j), (32, 4); edge = (:pad, :overlap)), zeros(Float32, 64, 4 * M)
        for i in 1:nt.num_tiles(W, 1, (64, 32))
            acc = muladd(nt.load(W, (i, 1), (64, 32); edge = (:overlap, :pad)), xs, nt.extract(sums, (1, i), (64, 4)))
            sums = nt.insert(sums, (1, i), acc)
        end
        for i in 1:nt.num_tiles(y, 1, (64, 4))
            nt.store(y, (i, j), nt.extract(sums, (1, i), (64, 4)); edge = :overlap)
        end
        return nothing
    end

    # Two tiles of rows written out, and tiles that one loop loads and another
    # stores, with the last one after it.
    widened(t) = eltype(t) === Int8 ? Int32.(t) : Float32.(t)
    function two_tiles!(y, x, tiles)
        j = nt.bid(1)
        first, second = nt.load(x, (1, j), tiles; edge = :overlap), nt.load(x, (2, j), tiles; edge = :overlap)
        nt.store(y, (1, j), widened(first); edge = :overlap)
        nt.store(y, (2, j), widened(second); edge = :overlap)
        return nothing
    end
    function split_stores!(y, x, n::Int, tiles)
        tm, tn, most = tiles
        j, kept = nt.bid(1), zeros(eltype(y), tm, tn * most)
        for i in 1:n
            kept = nt.insert(kept, (1, i), widened(nt.load(x, (i, j), (tm, tn); edge = :overlap)))
        end
        for i in 1:(n - 1)
            nt.store(y, (i, j), nt.extract(kept, (1, i), (tm, tn)); edge = :overlap)
        end
        nt.store(y, (n, j), nt.extract(kept, (1, n), (tm, tn)); edge = :overlap)
        return nothing
    end
    # The second tile is moved back where it is loaded, and padded where it is stored.
    function mixed_edges!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (2, j), widened(nt.load(x, (2, j), tiles; edge = :overlap)); edge = (:pad, :overlap))
        return nothing
    end

    # Tiles of a matrix in low precision as values, `edge` along the rows.
    function decoded_tiles!(y, W, edge, tiles)
        at = (1, nt.bid(1))
        nt.store(y, at, BFloat16.(nt.load(W, at, tiles; edge = (edge, :pad))); edge = (edge, :pad))
        return nothing
    end

    # A layer as a struct: what a launch is given of it and what a kernel has.
    struct Layer{A, B, S, F}
        W::A
        b::B
        scale::S
        f::F
        parts::Int
    end
    IRON.Adapt.@adapt_structure Layer
    struct Unadapted{A}
        W::A
    end

    # `parts` times the layer's product, scaled.
    function scaled_layer!(y, W, b, scale::Float32, f::F, parts::Int, x, tiles) where {F}
        tm, tn, K = tiles
        j = nt.bid(1)
        xs = nt.load(x, (1, j), (K, tn))
        acc = zeros(Float32, tm, tn)
        for _ in 1:parts
            acc = muladd(nt.load(W, (1, 1), (tm, K)), xs, acc)
        end
        nt.store(y, (1, j), BFloat16.(f.(acc .+ Float32.(nt.load(b, 1, (tm,)))) .* scale))
        return nothing
    end
    struct_layer!(y, l, x, tiles) = scaled_layer!(y, l.W, l.b, l.scale, l.f, l.parts, x, tiles)
    tuple_layer!(y, l, x, tiles) = scaled_layer!(y, l.W, l.rest[1], l.rest[2][1], relu, Int(l.rest[2][2]), x, tiles)
    applied!(y, x, f, tiles) = (nt.store(y, (1, nt.bid(1)), f(nt.load(x, (1, nt.bid(1)), tiles))); nothing)
    scaled_by(s) = t -> BFloat16.(Float32.(t) .* s)
    first_of!(y, xs, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(xs[1], (1, nt.bid(1)), tiles)); nothing)

    # Each tile of 16 columns doubled, read from `shift` columns further on.
    function doubled!(y, x, shift::Int, tiles)
        M, tn = tiles
        j = nt.bid(1)
        columns = nt.eachtile(x, (M, tn); step = (M, 1))
        nt.store(y, (1, j), BFloat16.(Float32.(nt.load(columns, (1, tn * (j - 1) + 1 + shift))) .* 2.0f0))
        return nothing
    end

    # Heads `h` of keys, each for a group of heads `g`: the tiles of `w` are those of one of the two.
    function grouped!(y, x, w, by_head)
        g, h = nt.bid(2), nt.bid(3)
        t = reshape(nt.load(x; index = (nt.bid(1), g, h), shape = (16, 1, 1)), (16, 1))
        for j in 1:(size(w, 1) ÷ 16)
            t = t .+ nt.load(w; index = (j, by_head ? h : g), shape = (16, 1))
        end
        nt.store(y; index = (nt.bid(1), g, h), tile = reshape(t .+ (100h + g), (16, 1, 1)))
        return nothing
    end

    # The same heads one after the other in `y` and `x`, and no number of the grid in the core.
    function grouped_in_a_row!(y, x, w, ::Val{G}) where {G}
        head = (nt.bid(3) - 1) * G + nt.bid(2)
        t = nt.load(x; index = (nt.bid(1), head), shape = (16, 1)) .+ nt.load(w; index = (1, nt.bid(3)), shape = (16, 1))
        nt.store(y; index = (nt.bid(1), head), tile = t)
        return nothing
    end

    # Tiles by the indices of three dealt axes, the sums of those with the numbers `a` and `b`.
    function by_axes!(y, x, w, a, b)
        points = (nt.bid(2), nt.bid(3), nt.bid(4))
        t = nt.load(x; index = (nt.bid(1), 1 + sum(a .* (points .- 1))), shape = (16, 1))
        t = t .+ nt.load(w; index = (1, 1 + sum(b .* (points .- 1))), shape = (16, 1))
        nt.store(y; index = (nt.bid(1), points...), tile = reshape(t .+ sum((10000, 100, 1) .* points), (16, 1, 1, 1)))
        return nothing
    end

    # Tiles by the indices of both dealt axes, those of `w` down its columns, `R` rows apart: long columns deal the points in turn.
    function dealt!(y, x, w, numbers)
        (a2, a3, a0), (b2, b3), J, R = numbers
        g, h = nt.bid(2), nt.bid(3)
        t = nt.load(x; index = (nt.bid(1), a2 * g + a3 * h + a0), shape = (16, 1))
        for j in 1:J
            t = t .+ nt.load(nt.eachtile(w, (16, 1); step = (R, 16)), (b2 * g + b3 * h, j))
        end
        nt.store(y; index = (nt.bid(1), g, h), tile = reshape(t .+ (100h + g), (16, 1, 1)))
        return nothing
    end

    # Two tiles of `y` for every core and point, which the cores of a column store in turn: a round is eight runs of
    # 16 elements, not in the order of `y`. Each core loads a tile of weights and, before it in `w`, one of a bias.
    function in_blocks!(y, x, w)
        t = nt.load(x; index = (nt.bid(1), 1), shape = (16, 1)) .* nt.load(w; index = (2, nt.bid(2)), shape = (16, 1))
        t = t .+ nt.load(w; index = (1, nt.bid(2)), shape = (16, 1))
        for j in 1:2
            nt.store(y; index = (j, nt.bid(1), nt.bid(2)), tile = reshape(t .+ j, (16, 1, 1)))
        end
        return nothing
    end

    # A tile of weights and one of a bias that is a quarter of it, which is `before` tiles of its size into `w`.
    function with_bias!(y, x, w, before::Int)
        r, p = nt.bid(1), nt.bid(2)
        weights = nt.load(w; index = (p,), shape = (64,))
        t = nt.extract(weights, (1,), (16,)) .+ nt.load(w; index = (before + p,), shape = (16,))
        nt.store(y; index = (r, p), tile = nt.load(x; index = (r, 1), shape = (16, 1)) .+ reshape(t, (16, 1)))
        return nothing
    end

    # As `in_blocks!` with the tile of `w` in the column `place(p)`, which is loaded `again` times, and the `tiles` of a row.
    function by_places!(y, x, w, place, again::Int, tiles::Tuple)
        r, p = nt.bid(1), nt.bid(2)
        t = nt.load(w; index = (1, place(p)), shape = (16, 1))
        for _ in 2:again
            t = t .+ nt.load(w; index = (1, place(p)), shape = (16, 1))
        end
        t = foldl((t, i) -> t .+ nt.load(x; index = (i, r), shape = (16, 1)), tiles; init = t)
        for j in 1:2
            nt.store(y; index = (j, r, p), tile = reshape(j == 1 ? t : t .+ t, (16, 1, 1)))
        end
        return nothing
    end

    # Remainders and choices that are not of the points of the grid alone.
    function other_index!(y, x, n::Int)
        for j in 1:8
            nt.store(y; index = (nt.bid(1), j), tile = nt.load(x; index = (nt.bid(1), mod1(j, 3)), shape = (16, 1)))
        end
        nt.store(y; index = (nt.bid(1), 9), tile = nt.load(x; index = (nt.bid(1), ifelse(n > 3, nt.bid(2), Int32(1))), shape = (16, 1)))
        return nothing
    end

    function summed_store!(y, x, c)
        n = 1 + sum(c .* (nt.bid(2) - 1, nt.bid(3) - 1))
        nt.store(y; index = (nt.bid(1), n), tile = nt.load(x; index = (nt.bid(1), n), shape = (16, 1)))
        return nothing
    end

    function group_store!(y, x)
        nt.store(y; index = (nt.bid(1), nt.bid(2)), tile = nt.load(x; index = (nt.bid(1), nt.bid(3)), shape = (16, 1)))
        return nothing
    end

    # A tile by `f`, one of `DIVIDED`, of the point, and one that the four cores share.
    function divided!(y, x, w, f, H::Int, G::Int)
        n = nt.bid(2)
        t = nt.load(x; index = (nt.bid(1), f(n, H, G)), shape = (16, 1)) .+ nt.load(w; index = (1, cld(n, H)), shape = (16, 1))
        nt.store(y; index = (nt.bid(1), n), tile = t)
        return nothing
    end
    const DIVIDED = (
        (n, H, G) -> cld(n, H), (n, H, G) -> mod1(n, H), (n, H, G) -> fld(n - 1, H) + 1, (n, H, G) -> mod(n - 1, H) + 1, (n, H, G) -> fld1(n, G),
        (n, H, G) -> (n - 1) ÷ G + 1, (n, H, G) -> (n - 1) % H + 1, (n, H, G) -> cld(mod1(n, H), G), (n, H, G) -> mod1(mod1(n, H), G),
        (n, H, G) -> 3 * cld(n, H) + n - mod1(n, G), (n, H, G) -> (cld(n, H) - 1) * G + mod1(n, G),
    )

    const SHIFTED = (n, H, G) -> fld(n, H) + 1
    const UNEVEN = (n, H, G) -> n < 3 ? 1 : 2n

    # The same number as an index and as a value of the core.
    function counted_heads!(y, x, H::Int)
        n, h = nt.bid(2) % Int32, H % Int32
        head = mod1(n, h)
        t = nt.load(x; index = (nt.bid(1), head), shape = (16, 1)) .+ (100 * cld(n, h) + head)
        nt.store(y; index = (nt.bid(1), nt.bid(2)), tile = t)
        return nothing
    end

    # What `by_axes!` stores with `a = (0, 1, 0)`, for the points of the grid `(4, G, H ÷ G, B)` in a row.
    function by_divisions!(y, x, w, H, G, b)
        head, batch = mod1(nt.bid(2), H), cld(nt.bid(2), H)
        points = (mod1(head, G), cld(head, G), batch)
        t = nt.load(x; index = (nt.bid(1), points[2]), shape = (16, 1))
        t = t .+ nt.load(w; index = (1, 1 + sum(b .* (points .- 1))), shape = (16, 1))
        nt.store(y; index = (nt.bid(1), points...), tile = reshape(t .+ 1, (16, 1, 1, 1)))
        return nothing
    end

    function stored_at!(y, x, f, H::Int, G::Int)
        nt.store(y; index = (nt.bid(1), f(nt.bid(2), H, G)), tile = nt.load(x; index = (nt.bid(1), nt.bid(2)), shape = (16, 1)))
        return nothing
    end

    # Tiles by `f` of the second axis and `g` of the third.
    function divided_axes!(y, x, w, f, g, H::Int, G::Int)
        t = nt.load(x; index = (nt.bid(1), f(nt.bid(2), H, G)), shape = (16, 1)) .+ nt.load(w; index = (1, g(nt.bid(3), H, G)), shape = (16, 1))
        nt.store(y; index = (nt.bid(1), nt.bid(2), nt.bid(3)), tile = reshape(t, (16, 1, 1)))
        return nothing
    end

    # A part of a tile by a division that a launch with `H = 0` does not make.
    function guarded_part!(y, x, H::Int)
        t = nt.load(x; index = (nt.bid(1), 1), shape = (16, 4))
        part = nt.extract(t, (1, 1), (16, 1))
        if H > 0
            part = nt.extract(t, (1, mod1(nt.bid(2), H)), (16, 1))
        end
        nt.store(y; index = (nt.bid(1), nt.bid(2)), tile = part .+ 1)
        return nothing
    end

    function core_index!(y, x)
        nt.store(y; index = (nt.bid(1), nt.bid(2)), tile = nt.load(x; index = (cld(nt.bid(1), 2), nt.bid(2)), shape = (16, 1)))
        return nothing
    end

    function squared_index!(y, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j * j), (M, tn)))
        return nothing
    end

    function data_index!(y, x, tiles)
        M, tn = tiles
        t = nt.load(x, (1, nt.bid(1)), (M, tn))
        nt.store(y, (1, Int(t[1, 1])), t)
        return nothing
    end

    function mixed_types!(y, x, z, tiles)
        M, tn = tiles
        j = nt.bid(1)
        nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), (M, tn))) .+ nt.load(z, (1, j), (M, tn))))
        return nothing
    end

    # What a launch computes of its integers and sends as numbers of other types:
    # `n`, and a size with it, as a `Float32`, and the bits of `n` as an `Int32`.
    function launch_numbers!(y, z, x, i, n)
        j = nt.bid(1)
        nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), (64, 16))) .* Float32(n) .+ Float32(size(x, 1) + n)))
        nt.store(z, (1, j), nt.load(i, (1, j), (64, 16)) .+ n % Int32)
        return nothing
    end

    # The counter of a loop as a number.
    function loop_number!(y, x)
        j = nt.bid(1)
        t = Float32.(nt.load(x, (1, j), (64, 16)))
        s = zeros(Float32, 64, 16)
        for i in 1:4
            s = s .+ t .* Float32(i)
        end
        nt.store(y, (1, j), BFloat16.(s))
        return nothing
    end

    # A number that is given when the launch runs.
    function scaled!(y, x, s::Float32, tiles)
        M, tn = tiles
        j = nt.bid(1)
        nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), (M, tn))) .* s))
        return nothing
    end

    # Every fourth tile of rows, from one that a launch is given.
    function every_fourth!(y, x, n::Int, tiles)
        for i in n:4:nt.num_tiles(x, 1, tiles)
            nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles) .+ 1.0f0)
        end
        return nothing
    end
    function every_other!(y, x, tiles)
        for i in 1:2:nt.num_tiles(x, 1, tiles)
            nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles))
        end
        return nothing
    end
    function up_to_point!(y, x, tiles)
        for i in 1:nt.bid(1)
            nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles))
        end
        return nothing
    end
    # The tiles `k` from `bounds(i, K)` of a row `i` of tiles, in one loop after the other, and for each those from `k`
    # to `i` in a loop inside it. `x` has a column for every point, or for every core of a column with `alone`.
    function triangle!(y, x, w, bounds, alone::Bool)
        j = 4 * (nt.bid(2) - 1) + nt.bid(1)
        for i in 1:nt.num_tiles(y, 1, (16, 1))
            s = zeros(Int32, (16, 1))
            first_tile, last_tile = bounds(i, nt.num_tiles(x, 1, (16, 1)))
            for k in first_tile:last_tile
                s = s .+ nt.load(x; index = (k, alone ? nt.bid(1) : j), shape = (16, 1)) .* nt.load(w; index = (i, k), shape = (16, 1))
            end
            nt.store(y; index = (i, j), tile = s)
        end
        return nothing
    end
    function pyramid!(y, x, w)
        s = zeros(Int32, (16, 1))
        for i in 1:nt.num_tiles(x, 1, (16, 1)), k in 1:(i - 1)
            s = s .+ nt.load(x; index = (k, nt.bid(1)), shape = (16, 1))
            for h in k:i
                s = s .- nt.load(w; index = (h, k), shape = (16, 1)) .* Int32(2)
            end
        end
        nt.store(y; index = (1, nt.bid(1)), tile = s)
        return nothing
    end
    # The first `CORE_TRIANGLES` have what a core computes in a way of its own: a start, divisions of negative numbers,
    # the least and greatest of two, a choice, and no iteration for the first or the last `i`.
    const TRIANGLES = (
        (i, K) -> (1, i), (i, K) -> (i + 1, K), (i, K) -> (1, cld(i - 4, 2)), (i, K) -> (1, max(min(K, 2i) - 3, fld(-i, 2) + 2)), (i, K) -> (2, i > 2 ? K : Int32(1)),
        (i, K) -> (i, K), (i, K) -> (i, min(K, i + 1)), (i, K) -> (K + 1 - i, K),
    )
    const CORE_TRIANGLES = 5
    # The same with counters of 32 bits, and with tiles of one array or the other.
    function narrow_triangle!(y, x, w, n::Int)
        s = zeros(Int32, (16, 1))
        for i in Int32(1):(n % Int32), k in Int32(1):i
            if (i + k) % 2 == 0
                s = s .+ nt.load(w; index = (k, i), shape = (16, 1))
            else
                s = s .- nt.load(x; index = (i, nt.bid(1)), shape = (16, 1))
            end
        end
        nt.store(y; index = (1, nt.bid(1)), tile = s)
        return nothing
    end
    # Loads nothing of a core's own, and what a column shares from the last to the first: a transfer for each round.
    function shared_backward!(y, w)
        g = nt.bid(2)
        nt.store(y, (1, 4 * (g - 1) + nt.bid(1)), nt.load(w, (1, nt.num_blocks(2) + 1 - g), (16, 1)) .+ Int32(1))
        return nothing
    end
    # Three loops in one, of which the last has no iteration at first.
    function boxes!(y, x, w, n::Int)
        s = nt.load(x; index = (1, nt.bid(1)), shape = (16, 1))
        for i in 1:n, k in 1:2, h in 1:(i - 1)
            s = s .+ nt.load(w; index = (h, k), shape = (16, 1))
        end
        nt.store(y; index = (1, nt.bid(1)), tile = s)
        return nothing
    end
    # How often a core runs the loops over `RANGES`: row `i` of column `f` for range `f`.
    const RANGES = (
        (i, n, a) -> 1:cld(i - n, 2), (i, n, a) -> 1:fld(i - n, 4), (i, n, a) -> 1:-fld(n - 2i, 2), (i, n, a) -> max(i - n, 1):n, (i, n, a) -> i:min(n, 2i),
        (i, n, a) -> a:i, (i, n, a) -> Int32(1):cld((i - n) % Int32, Int32(3)), (i, n, a) -> (i - n):2:-a, (i, n, a) -> 1:(i > n ? a : i),
        (i, n, a) -> (a % Int32):fld(n % Int32, Int32(-3)), (i, n, a) -> Int32(1):Int32(4):(n % Int32),
        (i, n, a) -> (typemax(Int32) - i % Int32):Int32(8):typemax(Int32), (i, n, a) -> Int32(-2000000000):(Int32(1) << 30):((i - n) % Int32),
    )
    function stepped!(y, n::Int)
        s = zeros(Int32, (16, 1))
        for i in Int32(1):Int32(4):(n % Int32)
            s = s .+ i
        end
        nt.store(y, (1, nt.bid(1)), s)
        return nothing
    end
    @generated function counts!(y, n::Int, a::Int)
        columns = map(eachindex(RANGES)) do f
            quote
                counts = zeros(Int32, (16, 1))
                for i in 1:16
                    row = ifelse.(rows .== i % Int32, Int32(1), Int32(0))
                    for _ in RANGES[$f](i, n, a)
                        counts = counts .+ row
                    end
                end
                nt.store(y; index = (1, $f, nt.bid(1)), tile = reshape(counts, 16, 1, 1))
            end
        end
        return Expr(:block, :(rows = nt.arange(16)), columns..., :(return nothing))
    end
    # A product whose loop over the rows of `x` ends with the counter of another one, or not.
    function held_triangle!(y, W, x, last)
        for i in 1:4
            sums = zeros(Int32, 32, 16)
            for k in 1:last(i)
                sums = muladd(nt.load(W, (nt.bid(2), k), (32, 32); edge = (:overlap, :pad)), nt.load(x, (k, nt.bid(1)), (32, 16); hold = 128), sums)
            end
            nt.store(y, (nt.bid(2), 4 * (i - 1) + nt.bid(1)), sums; edge = (:overlap, :pad))
        end
        return nothing
    end
    function half_start!(y, x, tiles)
        for i in 1:4, k in cld(i, 2):4
            nt.store(y, (k, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles); overlap = true)
        end
        return nothing
    end
    # `c = l * b` for a triangular `l`, without the tiles on its other side; with `side = :full`, for any `l`.
    function triangular!(c, l, b, (m, n), side::Symbol)
        j, K = 4 * (nt.bid(2) - 1) + nt.bid(1), nt.num_tiles(l, 1, (m, m))
        for i in 1:K
            sums = zeros(eltype(c), (m, n))
            for k in (side === :upper ? i : 1):(side === :lower ? i : K)
                sums = muladd(nt.load(l, (i, k), (m, m)), nt.load(b, (k, j), (m, n)), sums)
            end
            nt.store(c, (i, j), sums)
        end
        return nothing
    end
    # A view that is within its tile for the iterations that there are, and past it for others of the two loops.
    function parts_of_triangle!(y, x, n::Int)
        t = nt.load(x, (1, nt.bid(1)), (64, 1))
        s = zeros(Int32, (16, 1))
        for i in 1:n, k in i:4
            s = s .+ nt.extract(t, (k - i + 1, 1), (16, 1)) .* nt.load(x, (k, nt.bid(1)), (16, 1))
        end
        nt.store(y, (1, nt.bid(1)), s)
        return nothing
    end
    # Loops from and to what `bounds` gives for the point `(g, h)` past the first axis, and a load that only some points make.
    # `x` is loaded in the loop or, with `once`, before it. With `same`, the tiles of `w` are those of the other points too.
    # There are `G` points `g`, and where they are not an axis of their own both are computed from `nt.bid(2)`, `divided`.
    function lengths_by_point!(y, x, w, bounds, once::Bool, same::Bool, G::Int, divided::Bool)
        n, d = nt.bid(2), G % Int32       # a core divides in 32 bits
        g, h = divided ? (mod1(n, d), cld(n, d)) : (nt.bid(2), nt.bid(3))
        s = once ? nt.load(x, (1, nt.bid(1)), (16, 1)) : zeros(Int32, (16, 1))
        for i in 1:2, k in UnitRange(bounds(g, h, i, nt.num_tiles(w, 1, (16, 1)))...)
            t = nt.load(w, (k, same ? i : g + h + i), (16, 1))
            s = s .+ (once ? t : t .* nt.load(x, (k, nt.bid(1)), (16, 1)))
        end
        if isodd(g + h)
            s = s .- nt.load(w, (1, g), (16, 1))
        end
        nt.store(y, (1, 4 * (G * (h - 1) + g - 1) + nt.bid(1)), s)
        return nothing
    end
    # With no iteration at some points, starts and ends of their own, and both axes and the loop around in one.
    const POINT_BOUNDS = (
        (g, h, i, K) -> (1, g), (g, h, i, K) -> (g + 1, K - 1), (g, h, i, K) -> (h, min(K, g + h)), (g, h, i, K) -> (i, cld(g - 1, 2) * h),
        (g, h, i, K) -> (1, h > 1 ? K : Int32(0)), (g, h, i, K) -> (1, mod1(g, Int32(2)) + 1),
    )
    # Tiles that the cores of a row share, after a loop that is longer at every point.
    function row_tiles_last!(y, x, w, v, n::Int, m::Int)
        g, s = nt.bid(2), zeros(Int32, (16, 1))
        for k in 1:(n * g)
            s = s .+ nt.load(w, (k, 1), (16, 1)) .- nt.load(v, (k, 1), (16, 1))
        end
        for i in 1:m
            s = s .+ nt.load(x, (i, nt.bid(1)), (16, 1))
        end
        nt.store(y, (1, 4 * (g - 1) + nt.bid(1)), s)
        return nothing
    end
    # A transfer for every tile, as they go down the array, in as many iterations as the point says.
    function last_rows!(y, x, w, n::Int)
        for k in 1:(n * (nt.bid(2) - 1))
            row, j = nt.num_tiles(y, 1, (16, 1)) + 1 - k, 4 * (nt.bid(2) - 1) + nt.bid(1)
            nt.store(y, (row, j), nt.load(x, (row, j), (16, 1)) .+ nt.load(w, (row, nt.bid(2)), (16, 1)))
        end
        return nothing
    end
    # Rounds with 0 to 12 transfers of what a column shares, so that a launch of many has each round's queued apart.
    # A round's own tiles are at `place(g, G)` of the `G` that the arrays have room for: next to those of the last
    # round, with a gap after every 5, or before them.
    const ROUND_PLACES = ((g, G) -> g, (g, G) -> g + cld(g, 5) - 1, (g, G) -> G + 1 - g)
    function rounds_apart!(y, x, w, v, place)
        g = nt.bid(2)
        j = 4 * (place(g, size(x, 2) ÷ 4) - 1) + nt.bid(1)
        s = nt.load(x, (1, j), (16, 1))
        for k in 1:(mod1(g % Int32, Int32(7)) - 1)       # a core divides in 32 bits
            s = s .+ nt.load(w, (k, 1), (16, 1)) .- 2 .* nt.load(v, (k, 1), (16, 1))
        end
        nt.store(y, (1, j), s)
        return nothing
    end
    # A tile on each stream in a round, of which each has places of its own.
    function placed!(y, x, w, places)
        g, G = nt.bid(2), nt.num_blocks(2)
        to, from, shared = map(place -> place(g, G), places)
        nt.store(y, (1, 4 * (to - 1) + nt.bid(1)), nt.load(x, (1, 4 * (from - 1) + nt.bid(1)), (16, 1)) .+ nt.load(w, (1, shared), (16, 1)))
        return nothing
    end
    # The second stage loads what the first one stores.
    function rounds_apart_twice!(z, y, x, w, v, place, rounds)
        @tile grid = (4, rounds) rounds_apart!(y, x, w, v, place)
        @tile grid = (4, rounds) rounds_apart!(z, y, w, v, place)
        return nothing
    end
    # Points that share a column only in iterations that there are not.
    function stored_by_point!(y, x, last)
        for k in 1:(last - nt.bid(2))
            nt.store(y, (nt.bid(1), k + 2 * (nt.bid(2) - 1)), nt.load(x, (1, nt.bid(1)), (16, 1)))
        end
        return nothing
    end
    # Stores that share an element only in iterations that there are not.
    function stored_triangle!(y, x, last)
        for i in 1:2, k in 1:(last - i)
            nt.store(y, (1, k + i - 1 + 2 * (nt.bid(1) - 1)), nt.load(x, (1, nt.bid(1)), (16, 1)) .+ Int32(1))
        end
        return nothing
    end
    const DOWN_LINE = @__LINE__() + 3
    function counts_down!(y, x, tiles)
        for i in 4:-1:1
            nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles))
        end
        return nothing
    end
    untyped_tile!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), Base.inferencebarrier(nt.load(x, (1, nt.bid(1)), tiles))); nothing)

    # Stores of two grid points that share elements.
    const SUM_LINE = @__LINE__() + 1
    sum_store!(y, x, tiles) = (nt.store(y, (1, nt.bid(1) + nt.bid(2)), nt.load(x, (1, 1), tiles)); nothing)
    window_store!(y, x, tiles) = (nt.store(nt.eachtile(y, tiles; step = (64, 1)), (1, nt.bid(1)), nt.load(x, (1, 1), tiles)); nothing)
    function loop_store!(y, x, tiles)
        for i in 1:4
            nt.store(y, (1, i + nt.bid(1)), nt.load(x, (1, 1), tiles))
        end
        return nothing
    end
    # One grid point may store a tile again, and tiles far apart share nothing.
    function interleaved!(y, x, tiles)
        for again in 1:3, i in 1:100
            nt.store(y, (1, nt.bid(1) + 1000 * (i - 1)), nt.load(x, (1, again), tiles))
        end
        return nothing
    end
    function pairs_of_columns!(y, x, tiles)
        for i in 1:cld(nt.num_tiles(y, 2, tiles), 2)
            nt.store(y, (1, nt.bid(1) + 2 * (i - 1)), nt.load(x, (1, nt.bid(1)), tiles))
        end
        return nothing
    end
    # The last four tiles are moved back to end with the array.
    moved_back!(y, x, tiles) = move_back!(y, x, tiles, nt.Constant(false))
    moved_groups!(y, x, tiles) = move_back!(y, x, tiles, nt.Constant(true))
    @inline function move_back!(y, x, tiles, ::nt.Constant{Bool, overlap}) where {overlap}
        ys, xs = nt.eachtile(y, tiles; step = (64, 1)), nt.eachtile(x, tiles; step = (64, 1))
        j = 16 * (nt.bid(1) - 1) + 1
        for g in 1:(cld(size(y, 2), 64) - 1)
            nt.store(ys, (1, 64 * (g - 1) + j), nt.load(xs, (1, 64 * (g - 1) + j)); overlap)
        end
        nt.store(ys, (1, size(y, 2) - 64 + j), nt.load(xs, (1, size(y, 2) - 64 + j)); overlap)
        return nothing
    end
    # Of these two stores, one may store what the other does, and the other may not.
    function one_overlaps!(y, x, tiles)
        nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles); overlap = true)
        nt.store(y, (1, nt.bid(1) + 1), nt.load(x, (1, nt.bid(1) + 1), tiles))
        return nothing
    end
    first_column!(y, x, tiles) = (nt.store(y, (1, 1), nt.load(x, (1, nt.bid(1)), tiles)); nothing)
    column_copy!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles)); nothing)
    overlapping_copy!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, 1), tiles); edge = :overlap); nothing)
    narrow_index!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, Int((nt.bid(1) * 100) % Int8)), tiles)); nothing)
    checked_index!(y, x, tiles) = (nt.store(y, (1, nt.bid(1)), nt.load(x, (1, Int16(nt.bid(1))), tiles)); nothing)
    past_end!(y, x, tiles) = (nt.store(y, (1, nt.bid(1) + 100), nt.load(x, (1, nt.bid(1)), tiles)); nothing)
    const DIVISION_LINE = @__LINE__() + 2
    function divides!(y, x, tiles)
        for i in 1:(size(x, 1) ÷ (size(x, 2) - 640))
            nt.store(y, (i, nt.bid(1)), nt.load(x, (i, nt.bid(1)), tiles))
        end
        return nothing
    end

    function shared_store!(y, x, tiles)
        M, tn = tiles
        nt.store(y, (1, 1), nt.load(x, (1, nt.bid(1)), (M, tn)))
        return nothing
    end

    # Each column less its largest element.
    function below_largest!(y, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        t = Float32.(nt.load(x, (1, j), (M, tn)))
        nt.store(y, (1, j), BFloat16.(t .- maximum(t; dims = 1)))
        return nothing
    end

    # Tiles made as Base makes arrays: each element plus one, and a tile of twos.
    function plus_one!(y, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        t = Float32.(nt.load(x, (1, j), (M, tn)))
        nt.store(y, (1, j), BFloat16.((t .+ ones(Float32, M, tn)) .* fill(2.0f0, M, tn)))
        return nothing
    end

    # The sum, the largest and the smallest of each row and of each column,
    # with loads and stores written with keywords.
    function reduced!(rows, columns, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        t = convert(Tile{Float32}, nt.load(x; index = (1, j), shape = (M, tn)))
        by_row = reshape(sum(t; dims = 2) .+ maximum(t; dims = 2) .* 2.0f0 .+ minimum(t; dims = 2) .* 4.0f0, (M, 1))
        nt.store(rows; index = (1, j), tile = BFloat16.(by_row))
        # A value per column, in every row of a tile.
        by_column = zeros(Float32, M, tn) .+ sum(t; dims = 1) .+ maximum(t; dims = 1) .* 2.0f0 .+ minimum(t; dims = 1) .* 4.0f0
        nt.store(columns; index = (1, j), tile = BFloat16.(by_column))
        return nothing
    end

    # Tiles of `n` rows that are not made in the object they are sent in: the tile that is
    # loaded, the first rows of a larger one, and one that is stored twice.
    function copied_small!(y, x, n)
        nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), (n, 1)))
        return nothing
    end
    function first_rows_stored!(y, x, n)
        nt.store(y, (1, nt.bid(1)), nt.extract(nt.load(x, (1, nt.bid(1)), (64, 1)), (1, 1), (n, 1)))
        return nothing
    end
    function stored_twice!(y, x, n)
        j = nt.bid(1)
        t = nt.load(x, (1, j), (64, 1))
        doubled = nt.extract(t .+ t, (1, 1), (n, 1))
        nt.store(y, (1, 2j - 1), doubled)
        nt.store(y, (1, 2j), doubled)
        return nothing
    end

    function padded_load!(y, x, tiles)
        nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles; padding_mode = :zero))
        return nothing
    end

    # Tiles that may have more rows than their arrays, on all three streams of a core. A sum over
    # the rows needs the others to be zeros.
    function small_images!(y, x, s, mode, tiles)
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles; padding_mode = mode)
        nt.store(y, (1, j), t .+ nt.load(s, (1, 1), tiles) .+ sum(t; dims = 1))
        return nothing
    end
    nt.memory_tile_padding(::typeof(small_images!)) = true
    # The same without memory tiles that pad.
    small_images_by_host!(args...) = small_images!(args...)

    const HINTED_LOAD_LINE = @__LINE__() + 2
    function hinted_load!(y, x, tiles)
        nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), tiles; latency = 1))
        return nothing
    end

    const HINTED_TILES_LINE = @__LINE__() + 2
    function hinted_tiles!(y, x, tiles)
        tiled = nt.eachtile(x, tiles; latency = 1)
        nt.store(y, (1, nt.bid(1)), nt.load(tiled, (1, nt.bid(1))))
        return nothing
    end
    # Masks that are combined, each in the broadcast that uses it.
    function combined_masks!(out, x, y, tiles)
        a, b, n = nt.load(x, (1, nt.bid(1)), tiles), nt.load(y, (1, nt.bid(1)), tiles), 7 * (nt.bid(1) - 1)
        none = zero(eltype(a))
        nt.store(out, (1, n + 1), ifelse.((a .< b) .& (a .> none), a, b))
        nt.store(out, (1, n + 2), ifelse.((a .< b) .| (a .> none), a, b))
        nt.store(out, (1, n + 3), ifelse.(xor.(a .< b, a .> none), a, b))
        nt.store(out, (1, n + 4), ifelse.(.!(a .< b), a, b))
        nt.store(out, (1, n + 5), ifelse.(fill(true, tiles) .& (a .<= b) .| false, a, b))
        nt.store(out, (1, n + 6), ifelse.(ifelse.(a .> none, a .< b, a .== b), a, b))
        nt.store(out, (1, n + 7), ifelse.((a .< b) .== (a .> none), a, b))
        return nothing
    end
    # Masks in tiles of their own, as sums between their uses keep them, and one of two such.
    function kept_masks!(out, x, y, tiles)
        a, b = nt.load(x, (1, nt.bid(1)), tiles), nt.load(y, (1, nt.bid(1)), tiles)
        none = zero(eltype(a))
        less, positive = a .< b, a .> none
        low, high = sum(ifelse.(less, a, none); dims = 1), sum(ifelse.(positive, a, none); dims = 1)
        both = less .& .!positive
        nt.store(out, (1, nt.bid(1)), ifelse.(both, a .+ low, high))
        return nothing
    end
    # A mask that a branch and a loop change, and one of a row.
    function changed_mask!(out, x, first::Int, n::Int, tiles)
        a, at = nt.load(x, (1, nt.bid(1)), tiles), nt.arange(tiles[1])
        mask = fill(true, (tiles[1], 1))
        if nt.bid(1) > first
            mask = mask .& (at .> 8)
        end
        for i in 1:n
            mask = mask .& (at .!= i)
        end
        even = reshape(nt.arange(tiles[2]), (1, tiles[2])) .== 2
        nt.store(out, (1, nt.bid(1)), ifelse.(mask .| even, a, zero(eltype(a))))
        return nothing
    end
    # Sums over ranges that start at an argument, also at steps, and at a number computed from a size.
    function sum_from!(out, x, a::Int, b::Int, last::Int, tiles)
        some, steps, rest = zeros(Int32, tiles), zeros(Int32, tiles), zeros(Int32, tiles)
        for j in a:b
            some = some .+ nt.load(x, (1, j), tiles)
        end
        for j in a:2:b
            steps = steps .+ nt.load(x, (1, j), tiles)
        end
        for j in (size(x, 2) ÷ tiles[2] - last + 1):(size(x, 2) ÷ tiles[2])
            rest = rest .+ j % Int32 .* nt.load(x, (1, j), tiles)
        end
        nt.store(out, (1, nt.bid(1)), some)
        nt.store(out, (2, nt.bid(1)), steps)
        nt.store(out, (3, nt.bid(1)), rest .+ nt.bid(1))
        return nothing
    end
    # Masks of the host, among arrays of other types.
    function host_masks!(others, out, x, mask, tiles)
        a, m = nt.load(x, (1, nt.bid(1)), tiles), nt.load(mask, (1, nt.bid(1)), tiles)
        nt.store(others, (1, nt.bid(1)), .!m)
        nt.store(out, (1, nt.bid(1)), ifelse.(m, a, zero(eltype(a))))
        return nothing
    end
    # The mask of `examples/fmha.jl` of cuTile.jl.
    function masked_scores!(out, x, len::Int, tiles, padded::Bool, causal::Bool)
        M, N = tiles
        scores, rows = nt.load(x, (1, nt.bid(1)), tiles), reshape(nt.arange(M), (M, 1))
        columns = N * (nt.bid(1) - 1) .+ reshape(nt.arange(N), (1, N))
        mask = fill(true, tiles)
        if padded
            mask = mask .& (rows .<= len)
        end
        if causal
            mask = mask .& (columns .>= rows)
        end
        masked = scores .+ ifelse.(mask, 0.0f0, -Inf32)
        nt.store(out, (1, nt.bid(1)), masked)
        return nothing
    end
    # Arrays after integers of other types than `Int`, on their own and in a tuple.
    function named!(y, few::Int32, on::Bool, pair, x)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), (16, 4)) .+ nt.load(pair[2], (1, j), (16, 4)) .+ (on ? few : Int32(pair[1])))
        return nothing
    end
    # Integers of the types that the call gives, one of them in an index.
    function typed!(y, x, first::Int32, small::Int8, flag::Bool)
        t = nt.load(x, (1, nt.bid(1) + first), (16, 4))
        nt.store(y, (1, nt.bid(1)), t .+ (flag ? first * Int32(small) : Int32(0)))
        return nothing
    end

    # What a first kernel may have: something printed, and tile sizes that
    # are written into it, so that no argument says that it is a kernel.
    const PRINTING_LINE = @__LINE__() + 3
    function printing!(y, x, tiles)
        j = nt.bid(1)
        println("grid point ", j)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles))
        return nothing
    end

    function fixed_tiles!(y, x)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), (32, 16)))
        return nothing
    end

    function loads_on_host!(y, x)
        nt.store(y, (1, 1), nt.load(x, (1, 1), (32, 16)))
        return nothing
    end

    # Tiles that reach past the end of an array, and what they hold there.
    function padded!(y, z, x, mode, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles; padding_mode = mode))
        nt.store(z, (1, j), nt.load(nt.eachtile(x, tiles; padding_mode = mode), (1, j)))
        return nothing
    end

    function padded_two_ways!(y, x, tiles)
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles; padding_mode = nt.PaddingMode.Nan)
        nt.store(y, (1, j), t .+ nt.load(x, (1, j), tiles; padding_mode = nt.PaddingMode.PosInf))
        return nothing
    end

    # `y .= x .+ 1` in halves of the columns of a tile, the last one first, and `z .= 2 .* x`.
    function pieces!(y, z, x, tiles)
        m, n = tiles
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles)
        for b in 1:2
            nt.store(y, (1, 2 * j - b + 1), nt.extract(t, (1, 3 - b), (m, n ÷ 2)) .+ 1.0f0)
        end
        nt.store(z, (1, j), 2 .* t)
        return nothing
    end

    # A kernel in place whose result is another each time it is computed.
    function in_place!(y, tiles)
        at = (1, nt.bid(1))
        nt.store(y, at, nt.load(y, at, tiles) .+ 1.0f0)
        return nothing
    end

    function added!(y, x, tiles)
        at = (1, nt.bid(1))
        nt.store(y, at, nt.load(x, at, tiles) .+ 1.0f0)
        return nothing
    end

    function sum_of_two!(y, a, b, tiles)
        at = (1, nt.bid(1))
        nt.store(y, at, nt.load(a, at, tiles) .+ nt.load(b, at, tiles))
        return nothing
    end

    # `y` is the memory of `x` with half the rows, or an array of its own.
    function in_memory!(y, x, tiles, padding = nt.PaddingMode.Zero)
        m, n = tiles
        j = nt.bid(1)
        nt.store(y, (1, j), reshape(nt.load(x, (1, j), tiles; padding_mode = padding) .+ 1.0f0, m ÷ 2, 2 * n))
        return nothing
    end

    # The tiles of `y` are those of `x` from the last to the first.
    function backwards!(y, x, tiles)
        nt.store(y, (1, nt.num_blocks(1) - nt.bid(1) + 1), nt.load(x, (1, nt.bid(1)), tiles))
        return nothing
    end

    # A product of tiles of `Int8`, whose sizes the launch gives.
    function int8_product!(y, w, x, tiles)
        rows, columns, parts = tiles
        j = nt.bid(1)
        xs = nt.load(x, (1, j), (parts, columns))
        for i in 1:nt.num_tiles(w, 1, (rows, parts))
            nt.store(y, (i, j), nt.load(w, (i, 1), (rows, parts)) * xs)
        end
        return nothing
    end

    # Products added to a new tile in the ways of `how`: with
    # `:zeros` and `:twice` the first sums start at zero, and otherwise a core reads what is there.
    function started!(y, w, x, how, T, tiles)
        tm, tn, tk = tiles
        j = nt.bid(1)
        ws, xs = nt.load(w, (1, 1), (tm, tk)), nt.load(x, (1, j), (tk, tn))
        start = how === :ones ? ones(T, tm, tn) : zeros(T, tm, tn)
        sums = muladd(ws, xs, start)
        how === :twice && (sums = muladd(ws, xs, sums))
        how === :read && (sums = sums .+ start)
        nt.store(y, (1, j), sums)
        return nothing
    end
    # The sums of a loop start at zero before it.
    function started_before!(y, w, x, T, tiles)
        tm, tn, tk = tiles
        j = nt.bid(1)
        sums = zeros(T, tm, tn)
        for p in 1:nt.num_tiles(w, 2, (tm, tk))
            sums = muladd(nt.load(w, (1, p), (tm, tk)), nt.load(x, (p, j), (tk, tn)), sums)
        end
        nt.store(y, (1, j), sums)
        return nothing
    end

    # Tiles of rows and columns of which the last end with their arrays.
    function overlapped!(y, x, tiles)
        M, tn = tiles
        j = nt.bid(1)
        for i in 1:nt.num_tiles(x, 1, tiles)
            nt.store(y, (i, j), Float32.(nt.load(x, (i, j), tiles; edge = :overlap)) .+ 1.0f0; edge = :overlap)
        end
        return nothing
    end

    function overlapped_in_place!(y, tiles)
        at = (1, nt.bid(1))
        nt.store(y, at, nt.load(y, at, tiles; edge = :overlap) .+ 1.0f0; edge = :overlap)
        return nothing
    end

    static(::Val{X}) where {X} = X

    # The tiles of `x` are padded along its rows or its columns only.
    function edged!(y, x, edge, padding_mode, tiles)
        at = (1, nt.bid(1))
        x = nt.eachtile(x, tiles; edge = static(edge), padding_mode)
        nt.store(y, at, nt.load(x, at); edge = :overlap)
        return nothing
    end

    # Numbers take the element type of a tile: the result is of `BFloat16`
    # here, and is stored as it is.
    function ruled_numbers!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), (nt.load(x, (1, j), tiles) .* 2.0f0 .+ 1.0) .* (0.5 .* 4))
        return nothing
    end

    function ruled_integers!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles) .* 2 .+ 1)
        return nothing
    end

    # Functions of numbers that are polynomials in products of limbs.
    function transcendental!(y, z, x, tiles)
        j = nt.bid(1)
        f = Float32.(nt.load(x, (1, j), tiles))
        nt.store(y, (1, j), log1p.(abs.(f)) .+ sin.(f))
        nt.store(z, (1, j), IRON.erf.(f ./ 4) .* atan.(f, f .* f .+ 1) .+ abs.(f) .^ 1.5f0)
        return nothing
    end

    # What cuTile.jl writes without a dot, and a store that converts.
    function undotted!(y, z, x, tiles)
        j = nt.bid(1)
        f = Float32.(nt.load(x, (1, j), tiles))
        nt.store(y, (1, j), map(+, -(f + f) * 2 / 4.0, 3 * (f - f * 0.5)))
        nt.store(z, (1, j), nt.rsqrt.(f .* f .+ 1))
        return nothing
    end

    # Products of matrices and of a matrix and a vector.
    function products!(y, v, u, W, x, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        w = nt.load(W, (1, 1), (tm, K))
        nt.store(y, (1, j), w * nt.load(x, (1, j), (K, tn)))
        column = reshape(nt.load(x, (1, 16 * (j - 1) + 1), (K, 1)), K)
        product = w * column
        nt.store(v, (1, j), reshape(product, tm, 1))
        sums = muladd(w, column, Float32.(product))
        nt.store(u, (1, j), reshape(mul!(sums, w, column, true, true), tm, 1))
        return nothing
    end

    # A sum that a loop carries, as a broadcast that makes a tile.
    function summed!(y, x, tiles)
        j = nt.bid(1)
        acc = zeros(Float32, tiles)
        for i in 1:nt.num_tiles(x, 1, tiles)
            acc = acc .+ Float32.(nt.load(x, (i, j), tiles))
        end
        nt.store(y, (1, j), acc)
        return nothing
    end

    # Two sums, one after the other: they are in one buffer.
    function sums_in_turn!(y, z, x, tiles)
        j = nt.bid(1)
        acc = zeros(Float32, tiles)
        for i in 1:nt.num_tiles(x, 1, tiles)
            acc = acc .+ Float32.(nt.load(x, (i, j), tiles))
        end
        nt.store(y, (1, j), acc)
        other = zeros(Float32, tiles)
        for i in 1:nt.num_tiles(x, 1, tiles)
            other = other .+ 2 .* Float32.(nt.load(x, (i, j), tiles))
        end
        nt.store(z, (1, j), other)
        return nothing
    end

    # One that reads another part of the sum too: its first column, for every column.
    function summed_with_column!(y, x, tiles)
        j = nt.bid(1)
        acc = zeros(Float32, tiles)
        for i in 1:nt.num_tiles(x, 1, tiles)
            acc = acc .+ Float32.(nt.load(x, (i, j), tiles)) .+ nt.extract(acc, (1, 1), (tiles[1], 1))
        end
        nt.store(y, (1, j), acc)
        return nothing
    end

    # A stencil down the columns: every row with the one above and the one
    # below, which are parts of the tile a row apart. The tile has a border.
    function stencil!(y, x, tiles)
        tm, tn, border = tiles
        j = nt.bid(1)
        t = nt.load(nt.eachtile(x, (tm + border, tn); step = (tm, tn)), (1, j))
        row(k) = nt.extract(t, (k, 1), (tm, tn); step = (1, tn))
        nt.store(y, (1, j), row(1) .+ row(3) .- row(2) .- row(2))
        return nothing
    end
    # The larger of each element and the one a row below, for any element type.
    function larger_below!(y, x, tiles)
        tm, tn, border = tiles
        j = nt.bid(1)
        t = nt.load(nt.eachtile(x, (tm + border, tn); step = (tm, tn)), (1, j))
        nt.store(y, (1, j), max.(nt.extract(t, (1, 1), (tm, tn); step = (1, tn)), nt.extract(t, (2, 1), (tm, tn); step = (1, tn))))
        return nothing
    end
    # The rows of a column from its first, second and fourth on, side by side: parts at a step
    # that are columns of a new tile.
    function rows_beside!(y, x, tiles)
        tm, border = tiles
        j = nt.bid(1)
        t = nt.load(nt.eachtile(x, (tm + border, 1); step = (tm, 1)), (1, j))
        out = zeros(eltype(t), tm, 3)
        out = nt.insert(out, (1, 1), nt.extract(t, (1, 1), (tm, 1); step = (1, 1)))
        out = nt.insert(out, (1, 2), nt.extract(t, (2, 1), (tm, 1); step = (1, 1)))
        out = nt.insert(out, (1, 3), nt.extract(t, (4, 1), (tm, 1); step = (1, 1)))
        nt.store(y, (1, j), out)
        return nothing
    end
    # The sum of each column and the two after it: parts a column apart.
    function three_columns!(y, x, tiles)
        tm, tn = tiles
        j = nt.bid(1)
        t = nt.load(nt.eachtile(x, (tm, tn + 2); step = (tm, tn)), (1, j))
        columns(k) = nt.extract(t, (1, k), (tm, tn); step = (tm, 1))
        nt.store(y, (1, j), columns(1) .+ columns(2) .+ columns(3))
        return nothing
    end
    # Parts at a computed column, of a tile that a broadcast made.
    function moving_columns!(y, x, tiles)
        tm, tn = tiles
        j = nt.bid(1)
        t = nt.load(x, (1, j), (tm, tn)) .* 2.0f0
        sums = zeros(Float32, tm, 1)
        for c in 1:(tn - 1)
            sums = sums .+ nt.extract(t, (1, c), (tm, 1); step = (tm, 1)) .* nt.extract(t, (1, c + 1), (tm, 1); step = (tm, 1))
        end
        nt.store(y, (1, j), sums)
        return nothing
    end
    # The sum of parts that start at rows given by the grid and by the counter of a loop.
    function moving_rows!(y, x, tiles)
        tm, tn, border = tiles
        j = nt.bid(1)
        t = nt.load(x, (1, 1), (tm + border, tn))
        sums = zeros(eltype(t), tm, tn)
        for i in 1:9
            sums = sums .+ nt.extract(t, (i + j - 1, 1), (tm, tn); step = (1, tn))
        end
        nt.store(y, (1, j), sums)
        return nothing
    end
    # A row that is an element of the tile.
    function rows_from_memory!(y, x, tiles)
        tm, tn, border = tiles
        t = nt.load(x, (1, 1), (tm + border, tn))
        nt.store(y, (1, nt.bid(1)), nt.extract(t, (unsafe_trunc(Int, t[1, 1]), 1), (tm, tn); step = (1, tn)))
        return nothing
    end
    # A tile of the part of an image that is `i` rows and `j` columns from its first, for each of them.
    # A convolution of 12 x 12 x 2 images with 5 x 5 kernels, a block of two rows of its result at
    # a time, of which each is pooled and inserted into a tile that is stored once.
    function pooled_blocks_inserted!(y, w, b, x)
        n = nt.bid(1)
        image, weights = nt.load(x, (1, 1, 1, n), (32, 12, 2, 1)), nt.load(w, (1, 1, 1, 1), (5, 5, 2, 16))
        bias = nt.load(b, (1, 1), (1, 16))
        pooled = zeros(BFloat16, 4, 4, 16, 1)
        for block in 1:4
            patches = zeros(BFloat16, 8, 2, 5, 5, 2)
            for ci in 1:2, kh in 1:5, kw in 1:5
                part = nt.extract(image, (6 - kw, 4 - kh + 2block, ci), (8, 2, 1); step = (1, 1, 1))
                patches = nt.insert(patches, (1, 1, kw, kh, ci), part)
            end
            products = muladd(reshape(patches, 16, 50), reshape(weights, 50, 16), zeros(Float32, 16, 16))
            sums = BFloat16.(products .+ bias)
            largest = maximum(reshape(sums, 2, 4, 2, 1, 16); dims = (1, 3))
            pooled = nt.insert(pooled, (1, block, 1, 1), max.(reshape(largest, 4, 1, 16), 0))
        end
        nt.store(y, (1, 1, 1, n), pooled)
        return nothing
    end
    function unrolled_blocks_inserted!(y, w, b, x)
        nt.@compiler_options unroll = true
        return pooled_blocks_inserted!(y, w, b, x)
    end
    nt.memory_tile_padding(::Union{typeof(pooled_blocks_inserted!), typeof(unrolled_blocks_inserted!)}) = true

    function patches_of_images!(y, x, tiles)
        M, N, C = tiles
        n = nt.bid(1)
        image = nt.load(x, (1, 1, 1, n), (M + 16, N + 2, C, 1))
        patches = zeros(BFloat16, M, N, 3, 2, C)
        for c in 1:C, j in 1:2, i in 1:3
            patches = nt.insert(patches, (1, 1, i, j, c), nt.extract(image, (i, j, c), (M, N, 1); step = (1, 1, 1)))
        end
        nt.store(y, (1, 1, 1, n), reshape(patches, M, N * 6, C, 1))
        return nothing
    end
    # The two halves of the columns of each matrix, of which the second is negated.
    function two_halves!(y, x)
        n = nt.bid(1)
        t = nt.load(x, (1, 1, 1, n), (16, 4, 6, 1))
        results = nt.insert(zeros(BFloat16, 16, 8, 6, 1), (1, 1, 1), t .+ BFloat16(1))
        nt.store(y, (1, 1, 1, n), nt.insert(results, (1, 2, 1), .-t))
        return nothing
    end
    # Parts of the columns of the matrices of `x`: these times 2, plus a number for each matrix.
    function joined_rows!(y, x, b, tiles)
        M, N, B = tiles
        n = nt.bid(1)
        t, numbers = nt.load(x, (1, 1, 1, n), (M, N, 6, 1)), nt.load(b, (1, 1), (1, 6))
        results = zeros(BFloat16, M, N * B, 6, 1)
        for i in 1:B
            results = nt.insert(results, (1, i, 1), BFloat16.(Float32.(t) .* 2.0f0 .+ Float32.(reshape(numbers, 1, 1, 6))))
        end
        nt.store(y, (1, 1, 1, n), results)
        return nothing
    end
    # Columns of each matrix, which the grid gives, in a tile that has them for `points` points.
    function columns_of_a_point!(y, x, points)
        n = nt.bid(1)
        t = nt.load(x, (1, 1, 1, n), (16, 4, 6, 1))
        nt.store(y, (1, 1, 1, n), nt.insert(zeros(BFloat16, 16, 4points, 6, 1), (1, n, 1), t .+ BFloat16(1)))
        return nothing
    end
    # Columns of a matrix past its last one, which are in the memory of the next matrix.
    function columns_past_the_end!(y, x, first)
        t = nt.load(x, (1, 1, 1, nt.bid(1)), (32, 4, 3, 1))
        nt.store(y, (1, 1, 1, nt.bid(1)), nt.extract(t, (1, first, 1, 1), (32, 2, 1, 1); step = (1, 1, 1, 1)))
        return nothing
    end
    function counted_columns!(y, x)
        n = nt.bid(1)
        t = nt.load(x, (1, 1, 1, 1), (32, 4, 3, 1))
        nt.store(y, (1, 1, 1, n), nt.extract(t, (1, n, 1, 1), (32, 2, 1, 1); step = (1, 1, 1, 1)))
        return nothing
    end
    # A part of `shape` from element `first` on, copied in the way that is used for it and an element at a time.
    function dense_part!(y, z, x, first, shape, size)
        j = nt.bid(1)
        part = nt.extract(nt.load(x, (1, j), size), first, shape; step = (1, 1))
        nt.store(y, (1, j), reshape(part, 1, :))
        nt.store(z, (1, j), reshape(nt.copied_by_elements(part), 1, :))
        return nothing
    end
    # A tile of `M` rows of sevens whose first rows are those of a tile of `x`.
    function first_rows!(y, x, tiles)
        M, U, N = tiles
        j = nt.bid(1)
        t = nt.load(x, (1, j), (U, N))
        nt.store(y, (1, j), nt.insert(fill(eltype(t)(7), M, N), (1, 1), t))
        return nothing
    end
    # The blocks of rows of a tile in the other order, each inserted at a computed place.
    function turned_blocks!(y, x, tiles)
        U, B, N = tiles
        j = nt.bid(1)
        t = nt.load(x, (1, j), (U * B, N))
        out = zeros(eltype(t), U * B, N)
        for block in 1:B
            out = nt.insert(out, (block, 1), nt.extract(t, (U * (B - block) + 1, 1), (U, N); step = (1, 1)))
        end
        nt.store(y, (1, j), out)
        return nothing
    end
    # The rows of a tile that all points load.
    function rows_of_a_point!(y, x)
        i = nt.bid(1)
        t = nt.load(x, (1, 1), (64, 4))
        nt.store(y, (1, i), nt.extract(t, (i, 1), (32, 4); step = (32, 4)))
        return nothing
    end
    function scattered_part!(y, x)
        t = nt.load(x, (1, 1, 1, nt.bid(1)), (16, 2, 2, 1))
        nt.store(y, (1, 1, 1, nt.bid(1)), nt.insert(zeros(BFloat16, 32, 4, 2, 1), (1, 1, 1, 1), t))
        return nothing
    end
    function scattered_columns!(y, x)
        t = nt.load(x, (1, 1, 1, nt.bid(1)), (32, 4, 2, 1))
        nt.store(y, (1, 1, 1, nt.bid(1)), nt.extract(t, (1, 1, 1, 1), (32, 2, 2, 1); step = (1, 1, 1, 1)))
        return nothing
    end
    function repeated_in_the_middle!(y, x)
        t = nt.load(x, (1, 1, 1, nt.bid(1)), (32, 4, 2, 1))
        nt.store(y, (1, 1, 1, nt.bid(1)), t .+ zeros(BFloat16, 32, 1, 2, 1))
        return nothing
    end
    # What takes a tile and not a part of one: these copy the part.
    function stored_part!(y, x, tiles)
        tm, tn, border = tiles
        j = nt.bid(1)
        t = nt.load(nt.eachtile(x, (tm + border, tn); step = (tm, tn)), (1, j))
        nt.store(y, (1, j), nt.extract(t, (2, 1), (tm, tn); step = (1, tn)))
        return nothing
    end
    function summed_part!(y, x, tiles)
        tm, tn, border = tiles
        j = nt.bid(1)
        t = nt.load(nt.eachtile(x, (tm + border, tn); step = (tm, tn)), (1, j))
        sums = sum(nt.extract(t, (2, 1), (tm, tn); step = (1, tn)); dims = 1)
        nt.store(y, (1, j), zeros(Float32, tm, tn) .+ sums)
        return nothing
    end
    function reshaped_part!(y, x, tiles)
        tm, tn, border = tiles
        j = nt.bid(1)
        t = nt.load(nt.eachtile(x, (tm + border, tn); step = (tm, tn)), (1, j))
        part = nt.extract(t, (2, 1), (tm, tn); step = (1, tn))
        nt.store(y, (1, j), reshape(reshape(part, tm * tn) .+ 1.0f0, tm, tn))
        return nothing
    end
    function rows_past_the_end!(y, x, tiles)
        tm, tn, border = tiles
        j = nt.bid(1)
        t = nt.load(nt.eachtile(x, (tm + border, tn); step = (tm, tn)), (1, j))
        nt.store(y, (1, j), nt.extract(t, (border + 2, 1), (tm, tn); step = (1, tn)))
        return nothing
    end

    # A number that is an `Int32` or an `Int`: chosen, or carried by a loop.
    function chosen_type!(y, a, n::Int)
        nt.store(y, (1, nt.bid(1)), nt.load(a; index = (1, ifelse(n > 1, nt.bid(1), 1)), shape = (16, 1)))
        return nothing
    end
    function carried_type!(y, a, n::Int)
        k = nt.bid(1)
        for _ in 1:n
            k += 1
        end
        nt.store(y, (1, nt.bid(1)), nt.load(a, (1, 1), (16, 1)) .* k)
        return nothing
    end
    # What a core divides: sums of a grid number and a literal, which are `Int`s, up to both ends of 32 bits, and `Int32`s.
    const DIVISIONS = (
        ((g -> f(g + c, 7)) for f in (div, rem, cld, fld, mod1), c in (0, -1, 2147483648, -2147483649))...,
        ((g -> f(g - Int32(5), Int32(7))) for f in (div, rem, cld, fld, mod1))..., g -> isodd(g), g -> mod1(g, nt.num_blocks(2)),
    )
    function divisions!(y, x)
        g = nt.bid(2)
        t = nt.load(x, (1, nt.bid(1)), (16, 1))
        Base.Cartesian.@nexprs 27 k -> nt.store(y; index = (k, nt.bid(1), g), tile = reshape(t .+ DIVISIONS[k](g) % Int32, (16, 1, 1)))
        return nothing
    end
    # A part at an index that is computed in the call.
    function next_columns!(y, x)
        n = nt.bid(1)
        t = nt.load(x, (1, n), (16, 4))
        nt.store(y, (1, n), nt.insert(zeros(Float32, 16, 12), (1, n + 1), t .+ 1.0f0))
        return nothing
    end

    # A broadcast over tiles of any element type, by a function of two tiles.
    function broadcast_of!(y, a, b, f, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), f(nt.load(a, (1, j), tiles), nt.load(b, (1, j), tiles)))
        return nothing
    end
    # Functions for it that widen a tile once and use it twice: as it is, by another shape, and with a number added.
    by_its_sum(a, b) = (x = Float32.(a); BFloat16.(x .* sum(x)))
    by_its_sum_flat(a, b) = (x = Float32.(a); reshape(BFloat16.(reshape(x, 256, 1) .* sum(x)), 64, 4))
    by_its_sum_shifted(a, b) = (x = Float32.(a) .+ 1.0f0; BFloat16.(x .* sum(x)))
    # The part of `x` that is used is not the first; a tile is made from `a` before `x` is used again; `a` itself
    # is changed before.
    by_its_sum_in_part(a, b) = (x = Float32.(a); nt.insert(a, (1, 2), BFloat16.(nt.extract(x, (1, 2), (64, 2)) .* sum(x))))
    by_its_sum_after(a, b) = (x = Float32.(a); c = nt.insert(a, (1, 1), nt.extract(b, (1, 1), (64, 2))); BFloat16.(x .* sum(x) .+ Float32.(c)))
    by_its_sum_changed(a, b) = (x = Float32.(a); a .= a .+ b; BFloat16.(x .* sum(x) .+ Float32.(a)))
    # Two that are given a tile as an argument, which no kernel can be.
    function widened_into!(x, t)
        for i in 1:16:64
            IRON.vstore!(IRON.Vec{16, Float32}(IRON.vload(IRON.Vec{16, BFloat16}, t, i)), x, i)
        end
        return nothing
    end
    scaled_argument!(y, t) = (nt.store(y, (1, 1), by_its_sum(t, t)); nothing)
    # The same with several vectors in an iteration of its loops.
    function unrolled_broadcast_of!(y, a, b, f, tiles)
        nt.@compiler_options unroll = true
        j = nt.bid(1)
        nt.store(y, (1, j), f(nt.load(a, (1, j), tiles), nt.load(b, (1, j), tiles)))
        return nothing
    end
    # A program whose second stage alone asks for that.
    function one_unrolled!(y, z, a, b, f, shape)
        f, tiles = nt.Constant(f), nt.Constant(shape)
        @tile grid = (4,) broadcast_of!(z, a, b, f, tiles)
        @tile grid = (4,) unrolled_broadcast_of!(y, z, b, f, tiles)
        return nothing
    end
    @generated function generated_unrolled!(y, x)
        return quote
            nt.@compiler_options unroll = true
            nt.store(y, (1, nt.bid(1)), nt.load(x, (1, nt.bid(1)), (16, 8)) .+ 1.0f0)
            return nothing
        end
    end
    function defaults_unrolled!(y, x, tiles = (16, 8), factor = Float32(length(tiles)))
        nt.@compiler_options unroll = true
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles) .* factor)
        return nothing
    end
    function defaults_plain!(y, x, tiles = (16, 8), factor = Float32(length(tiles)))
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), tiles) .* factor)
        return nothing
    end
    # A kernel that calls one with an option has none.
    function calls_unrolled!(y, a, b, f, tiles)
        unrolled_broadcast_of!(y, a, b, f, tiles)
        return nothing
    end
    relu_sum(a, b) = max.(a .+ b, zero(eltype(a)))
    # Sixty values that are all kept until the last one is computed: more than a bank of stack. With the
    # differences from the first to the last it is 31x, with those from the last to the first -29x.
    @inline numbered(x, from) = ntuple(k -> x * Float32(from + k) + 1.0f0, Val(20))
    @inline differences(first, values) = foldl((d, v) -> v - d, values; init = first)
    function sixty_kept(x)
        a, b, c = numbered(x, 0), numbered(x, 20), numbered(x, 40)
        up = differences(differences(differences(x, a), b), c)
        return up * differences(differences(differences(x, reverse(c)), reverse(b)), reverse(a))
    end
    sixty_kept_sum(a, b) = sixty_kept.(a .+ b)
    # A tile and a row, which has one element for each of its columns.
    function row_added!(y, a, row, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(a, (1, j), tiles) .+ nt.load(row, (1, j), (1, tiles[2])))
        return nothing
    end
    # Conversions of 64 x 32 elements or parts of them, written with vectors.
    function narrowed_vector!(c, a, row, column)
        IRON.vstore!(IRON.Vec{16, BFloat16}(IRON.vload(IRON.Vec{16, Float32}, a, row, column)), c, row, column)
        return nothing
    end
    @inline function each_in(f, outer, inner)
        for x in outer, y in inner
            f(x, y)
        end
        return nothing
    end
    rows_counted!(c, a) = each_in((j, row) -> narrowed_vector!(c, a, row, j), 1:32, 1:16:64)
    vectors_counted!(c, a) = each_in((j, i) -> narrowed_vector!(c, a, (i - 1) * 16 + 1, j), 1:32, 1:4)
    diagonal_counted!(c, a) = each_in((_, i) -> narrowed_vector!(c, a, (i - 1) * 16 + 1, i), 1:32, 1:4)
    from_second!(c, a) = each_in((j, i) -> narrowed_vector!(c, a, (i - 1) * 16 + 1, j), 1:32, 2:4)
    every_other!(c, a) = each_in((j, i) -> narrowed_vector!(c, a, (i - 1) * 32 + 17, j), 1:32, 1:2)
    outer_counted!(c, a) = each_in((i, j) -> narrowed_vector!(c, a, (i - 1) * 16 + 1, i + j), 1:4, 1:4)
    rows_outside!(c, a) = each_in((row, j) -> narrowed_vector!(c, a, row, j), 1:16:64, 1:32)
    but_first!(c, a) = each_in((j, row) -> narrowed_vector!(c, a, row, j), 2:32, 1:16:64)
    function first_vector_repeated!(c, a)
        first = IRON.cursor(a, 0)
        for j in 1:32, row in 1:16:64
            IRON.vstore!(IRON.Vec{16, BFloat16}(IRON.vload(IRON.Vec{16, Float32}, first)), c, row, j)
        end
        return nothing
    end
    function narrowed_by!(y, x, f!, tiles)
        j = nt.bid(1)
        c = nt.Tile{BFloat16}(undef, tiles...)
        f!(c, nt.load(x, (1, j), tiles))
        nt.store(y, (1, j), c)
        return nothing
    end
    # Parts of a tile that start at any row, by a function of what gives the part at a row.
    function rows_apart!(y, x, f, tiles)
        S, columns, km = tiles
        j = nt.bid(1)
        t = nt.load(x, (1, j), (km, columns))
        nt.store(y, (1, j), f(r -> nt.extract(t, (r, 1), (S, columns); step = (1, columns))))
        return nothing
    end
    # A loop around all loads and stores, whose transfers the sequence starts a few iterations at a
    # time: each core has a row of tiles, and with `s` all cores of a column add its tiles as well.
    function rows_moved!(y, x, tiles)
        i = nt.bid(1)
        for j in 1:nt.num_tiles(y, 2, tiles)
            nt.store(y, (i, j), nt.load(x, (i, j), tiles))
        end
        return nothing
    end
    function rows_added!(y, x, s, tiles)
        i = nt.bid(1)
        for j in 1:nt.num_tiles(y, 2, tiles)
            nt.store(y, (i, j), nt.load(x, (i, j), tiles) .+ nt.load(s, (1, j), tiles))
        end
        return nothing
    end
    # 40 loops over 42 vectors each, which fit the program memory of a core only with one vector
    # in an iteration: sums of the parts of `x` that start at the rows 1 to 40, each times a weight.
    @generated function shifted_sums(image, weights, ::Val{N}) where {N}
        body = Any[:(sums = zeros(Float32, 672, 1))]
        for k in 1:N
            push!(body, :(sums = muladd.(Float32.(nt.extract(image, ($k, 1), (672, 1); step = (1, 1))), weights[$k, 1], sums)))
        end
        return Expr(:block, Expr(:meta, :inline), body..., :sums)
    end
    function long_loops!(y, x, w)
        nt.@compiler_options unroll = true
        j = nt.bid(1)
        nt.store(y, (1, j), shifted_sums(nt.load(x, (1, j), (736, 1)), nt.load(w, (1, 1), (64, 1)), Val(40)))
        return nothing
    end
    # Products in block floating point whose sums are scaled between them: a tile that an iteration
    # makes for itself, and leaves in blocks.
    function scaled_sums!(y, a, b, blocks::Int)
        j = nt.bid(1)
        A = nt.bfp16(nt.load(a, (1, j), (32, 64)); dims = 2)
        sums = zeros(Float32, 32, 32)
        for p in 1:blocks
            B = nt.bfp16(nt.load(b, (1, p), (64, 32)); dims = 1)
            sums = muladd(A, B, sums .* 0.5f0)
        end
        nt.store(y, (1, j), BFloat16.(sums))
        return nothing
    end
    # A transposed tile of an array of four dimensions, by the load and by `permutedims`.
    function ordered!(y, x)
        j = nt.bid(1)
        t = nt.load(x; index = (j, 1, 2, 1), shape = (16, 32, 1, 1), order = (2, 1, 4, 3))
        nt.store(y; index = (1, j, 1), tile = reshape(permutedims(t, (2, 1, 3, 4)), 32, 16, 1) .+ 1.0f0)
        return nothing
    end
    # The same with the transpose by hand.
    function ordered_by_hand!(y, x)
        j = nt.bid(1)
        t = permutedims(nt.load(x; index = (1, j, 1, 2), shape = (32, 16, 1, 1)), (2, 1, 4, 3))
        nt.store(y; index = (1, j, 1), tile = reshape(permutedims(t, (2, 1, 3, 4)), 32, 16, 1) .+ 1.0f0)
        return nothing
    end
    # A load of 16 x 32 elements in the order `order`, or of `shape`.
    function in_order!(y, x, order, shape = (16, 32))
        t = nt.load(x, (nt.bid(1), 1), shape; order)
        nt.store(y, (1, nt.bid(1)), reshape(t, 512, 1))
        return nothing
    end
    in_order_known_late!(y, x, first::Int) = in_order!(y, x, (first, 3 - first))
    # `nt.arange` as a column of a tile, and an `Int` with a tile of integers.
    function counted_as!(y, x, n, dtype, start, step)
        t = nt.arange((n,); dtype, start, step)
        nt.store(y, (1, nt.bid(1)), reshape(t, n, 1))
        return nothing
    end
    function plus_position!(y, x)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), (64, 1)) .+ j)
        return nothing
    end
    # Positions, as a kernel compares them: of the rows from 1, of the columns over the whole array.
    function counted!(y, x)
        j = nt.bid(1)
        rows, columns = nt.arange(32), (j - Int32(1)) * Int32(16) .+ reshape(nt.arange(16; start = 0), 1, 16)
        halves = nt.arange(32; dtype = Float32, start = -1.0f0, step = 0.5f0)
        t = nt.load(x, (1, j), (32, 16))
        nt.store(y, (1, j), ifelse.(rows .> columns, t .+ halves, Float32.(columns)))
        return nothing
    end
    # Adds `f` of the point, which is an `Int`, and divisions that need no routine: of an index and of a short loop.
    function divided_number!(y, x, f)
        n, t = Int(nt.bid(1)), Int32(0)
        for j in 1:6
            t += (j ÷ 3) % Int32
        end
        nt.store(y, (1, n), nt.load(x, (1, n + nt.num_blocks(1) ÷ 7), (32, 16)) .+ (f(n) + t))
        return nothing
    end
    const BOUND_LINE = @__LINE__() + 3
    function divided_bound!(y, x, n::Int, d::Int)
        s = zeros(Int32, (16, 1))
        for i in 1:n, k in 1:cld(i, d)
            s = s .+ nt.load(x, (k, i), (16, 1))
        end
        nt.store(y, (1, nt.bid(1)), s)
        return nothing
    end
    # A tile filled with an element of another one.
    function filled_with!(y, x, tiles)
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles)
        nt.store(y, (1, j), fill(t[1, 1], tiles))
        return nothing
    end
    # A number whose type is not known when the kernel is compiled.
    function plus_unknown!(y, x)
        j = nt.bid(1)
        nt.store(y, (1, j), nt.load(x, (1, j), (64, 1)) .+ Base.inferencebarrier(1.0f0))
        return nothing
    end
    # 16 lanes of `BFloat16`, half a register, for sums of `Float32`.
    wide_sum(part) = Float32.(part(2)) .+ Float32.(part(10)) .+ Float32.(part(20))
    # 64 lanes of `Int16`, two registers.
    tripled_sum(part) = part(2) .* Int16(3) .+ part(41)
    squared_sum(a, b) = a .^ 2 .+ b
    product_sum(a, b) = a .* a .+ b
    # Infinities and a `NaN`, as a kernel of attention has them: constants in tiles of their own
    # and in broadcasts, the start of a maximum, and what is computed with them.
    const INFINITE = (
        (t, T) -> fill(T(-Inf), size(t)),
        (t, T) -> fill(T(NaN), size(t)),
        (t, T) -> max.(fill(T(-Inf), size(t)), t),
        (t, T) -> t .+ ifelse.(t .> T(0), T(0), T(-Inf)),
        (t, T) -> zeros(T, size(t)) .+ max.(fill(T(-Inf), 1, size(t, 2)), maximum(t .+ ifelse.(t .>= T(0.5), T(0), T(-Inf)); dims = 1)),
        (t, T) -> fill(T(Inf), size(t)) .- t,
        (t, T) -> T.(exp2.(Float32.(min.(t, T(0))) .- Inf32)),
        (t, T) -> T.(exp2.(Float32.(max.(t, T(0))) .+ Inf32)),
    )
    # What each of the functions `fs` gives for a tile, one after the other in `y`.
    function infinite!(y, x, fs)
        j = nt.bid(1)
        t = nt.load(x, (1, j), (64, 16))
        store_each!(y, t, length(fs) * (j - 1), fs...)
        return nothing
    end
    @inline store_each!(y, t, before) = nothing
    @inline function store_each!(y, t, before, f, rest...)
        nt.store(y, (1, before + 1), f(t, eltype(y)))
        return store_each!(y, t, before + 1, rest...)
    end
    # A tile that a loop keeps for its next iteration and that a branch in the loop makes.
    function made_in_branch!(y, x, n::Int, tiles)
        j = nt.bid(1)
        u = nt.load(x, (1, j), tiles)
        t = u .* 2.0f0
        for i in 1:n
            if i > 2
                t = u .+ 1.0f0
            end
        end
        nt.store(y, (1, j), t)
        return nothing
    end
    difference(a, b) = abs.(a .- b)
    scaled_sum(a, b) = a .* 0.5f0 .+ b
    narrowed_sum(a, b) = Int8.(a .+ b)
    doubled16(a, b) = twice16.(a) .+ b
    exp_quotient(a, b) = exp.(a) ./ (b .+ 1)
    twice16(v::IRON.Vec{16}) = v + v

    # Three broadcasts one after the other: the first is read by the other
    # two, and the second also takes a number for each column.
    function chained!(y, a, b, c, s::Float32, tiles)
        j = nt.bid(1)
        x, w = nt.load(a, (1, j), tiles), nt.load(b, (1, j), tiles)
        r = nt.load(c, (1, j), (1, tiles[2]))
        t = x .+ w
        u = max.(t, x) .- r .+ s
        nt.store(y, (1, j), u .* t)
        return nothing
    end

    # The point of the grid is read before the broadcasts, or between them.
    function chained_bid!(y, a, before)
        j = nt.bid(1)
        t = nt.load(a, (1, j), (32, 16)) .* 2
        nt.store(y, (1, j), t .+ (before[] ? j : nt.bid(1)))
        return nothing
    end

    # A broadcast after another that repeats a column of an operand of the
    # first, which shares its memory.
    function chained_column!(y, a, tiles)
        j = nt.bid(1)
        x = nt.load(a, (1, j), tiles)
        t = x .+ 1.0f0
        nt.store(y, (1, j), t .* nt.extract(x, (1, 1), (tiles[1], 1)))
        return nothing
    end

    # Broadcasts of the left and the right half of a tile, parts at a step
    # that nothing of the result's shape shares memory with. With `apart`
    # false, the first broadcast is of a part that a result may be kept in.
    function chained_halves!(y, a, apart, tiles)
        j = nt.bid(1)
        x = nt.load(a, (1, j), tiles)
        half = (tiles[1], tiles[2] ÷ 2)
        left, right = nt.extract(x, (1, 1), half; step = half), nt.extract(x, (1, 2), half; step = half)
        s = apart ? left .+ right : nt.extract(x, (1, 1), half) .+ 1.0f0
        d = left .- right
        nt.store(y, (1, j), nt.insert(nt.insert(zeros(Float32, tiles), (1, 1), s), (1, 2), d))
        return nothing
    end

    # Broadcasts with the inserts of their results between them, as the
    # upper and the lower rows of a tile.
    function inserted_between!(y, a, b, tiles)
        j = nt.bid(1)
        x, w = nt.load(a, (1, j), tiles), nt.load(b, (1, j), tiles)
        out = nt.insert(zeros(Float32, 2 * tiles[1], tiles[2]), (1, 1), x .+ w)
        out = nt.insert(out, (2, 1), x .- w)
        nt.store(y, (1, j), out)
        return nothing
    end

    # Broadcasts that are inserted into a tile, a column each.
    function doubled_columns!(y, a, tiles)
        j = nt.bid(1)
        x = nt.load(a, (1, j), tiles)
        out = zeros(Float32, tiles)
        for c in 1:tiles[2]
            out = nt.insert(out, (1, c), nt.extract(x, (1, c), (tiles[1], 1)) .* 2.0f0)
        end
        nt.store(y, (1, j), out)
        return nothing
    end

    # One whose sum of before is used after the new one is made.
    function summed_and_used!(y, x, tiles)
        j = nt.bid(1)
        acc = zeros(Float32, tiles)
        for i in 1:nt.num_tiles(x, 1, tiles)
            next = acc .+ Float32.(nt.load(x, (i, j), tiles))
            nt.store(y, (i, j), acc)
            acc = next
        end
        return nothing
    end

    # Two tiles that a loop exchanges.
    function exchanged!(y, z, x, tiles)
        j = nt.bid(1)
        a, b = Float32.(nt.load(x, (1, j), tiles)), zeros(Float32, tiles)
        for i in 1:nt.num_tiles(x, 1, tiles)
            a, b = b, a
        end
        nt.store(y, (1, j), a)
        nt.store(z, (1, j), b)
        return nothing
    end

    # Two that are computed from each other.
    function exchanged_sum!(y, W, x, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        a, b = zeros(Float32, tm, tn), zeros(Float32, tm, tn)
        for p in 1:nt.num_tiles(W, 2, (tm, K))
            a, b = b, muladd(nt.load(W, (1, p), (tm, K)), nt.load(x, (p, j), (K, tn)), a)
        end
        nt.store(y, (1, j), a .+ b)
        return nothing
    end

    function cbrt_of_tile!(y, x, tiles)
        nt.store(y, (1, nt.bid(1)), BFloat16.(cbrt.(Float32.(nt.load(x, (1, nt.bid(1)), tiles)))))
        return nothing
    end

    # A tile plus its first row, as a new tile or in the tile itself.
    function plus_first_row!(y, x, tiles, in_place)
        t = nt.load(x, (1, nt.bid(1)), tiles)
        row = nt.load(x, (1, nt.bid(1)), (1, tiles[2]))
        nt.store(y, (1, nt.bid(1)), in_place ? (t .= t .+ row) : t .+ row)
        return nothing
    end

    function sum_of_all!(y, x, tiles)
        t = Float32.(nt.load(x, (1, nt.bid(1)), tiles))
        nt.store(y, (1, nt.bid(1)), BFloat16.(t .+ sum(t)))
        return nothing
    end

    function sum_of_narrow!(y, x, tiles)
        t = nt.load(x, (1, nt.bid(1)), tiles)
        nt.store(y, (1, nt.bid(1)), t .+ sum(t; dims = 1))
        return nothing
    end

    function sum_over_nothing!(y, x, tiles)
        t = nt.load(x, (1, nt.bid(1)), tiles)
        nt.store(y, (1, nt.bid(1)), t .+ sum(t; dims = 0))
        return nothing
    end

    # The sum, the largest and the smallest of a tile of `n` elements as one of `shape`, over `dims`: each a column of
    # `m` elements.
    function reductions!(s, hi, lo, x, shape, dims, n, m)
        j = nt.bid(1)
        t = reshape(nt.load(x, (1, j), (n, 1)), shape)
        nt.store(s, (1, j), reshape(sum(t; dims), m, 1))
        nt.store(hi, (1, j), reshape(maximum(t; dims), m, 1))
        nt.store(lo, (1, j), reshape(minimum(t; dims), m, 1))
        return nothing
    end

    # Each element less the smallest of its tile, plus the sum of its column.
    function reduced!(y, x, tiles)
        t = nt.load(x, (1, nt.bid(1)), tiles)
        nt.store(y, (1, nt.bid(1)), (t .- minimum(t)) .+ sum(t; dims = 1))
        return nothing
    end

    # Where the largest of each column is, and what it is.
    function largest_of_columns!(index, value, x, tiles)
        j = nt.bid(1)
        v, i = findmax(nt.load(x, (1, j), tiles); dims = 1)
        nt.store(index, (1, j), i)
        nt.store(value, (1, j), v)
        return nothing
    end
    # Where the smallest of each row of a tile is, and what it is.
    function smallest_of_rows!(index, value, x, tiles)
        j = nt.bid(1)
        v, i = findmin(nt.load(x, (1, j), tiles); dims = 2)
        nt.store(index, (1, j), i)
        nt.store(value, (1, j), v)
        return nothing
    end
    function classes!(index, x, tiles)
        j = nt.bid(1)
        nt.store(index, (1, j), argmax(nt.load(x, (1, j), tiles); dims = 1))
        return nothing
    end
    # Where the largest and the smallest of each column are, of elements compared as `Float32`s.
    function converted_classes!(high, low, x, tiles)
        j = nt.bid(1)
        t = Float32.(nt.load(x, (1, j), tiles))
        nt.store(high, (1, j), argmax(t; dims = 1))
        nt.store(low, (1, j), argmin(t; dims = 1))
        return nothing
    end
    # The searches for elements without a `NaN`, over the columns and over the rows: where the one is, plus
    # 1000 times where the other is, and the first one's elements.
    function fast_of_columns!(index, value, x, tiles)
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles)
        v, i = nt.findmax_fast(t; dims = 1)
        nt.store(index, (1, j), i .+ nt.argmin_fast(t; dims = 1) .* Int32(1000))
        nt.store(value, (1, j), v)
        return nothing
    end
    function fast_of_rows!(index, value, x, tiles)
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles)
        v, i = nt.findmin_fast(t; dims = 2)
        nt.store(index, (1, j), i .+ nt.argmax_fast(t; dims = 2) .* Int32(1000))
        nt.store(value, (1, j), v)
        return nothing
    end
    function search_of_narrow!(index, x, tiles)
        j = nt.bid(1)
        nt.store(index, (1, j), argmin(nt.load(x, (1, j), tiles); dims = 2))
        return nothing
    end

    # The transpose of each tile.
    function transposed!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (j, 1), transpose(nt.load(x, (1, j), tiles)))
        return nothing
    end
    function permuted!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (j, 1), permutedims(nt.load(x, (1, j), tiles), (2, 1)) .+ permutedims(nt.load(x, (1, j), tiles)')')
        return nothing
    end

    # A tile as the upper and as the lower rows of one of twice the rows: parts
    # that are not contiguous.
    function inserted_rows!(y, x, tiles)
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles)
        both = nt.insert(nt.insert(zeros(eltype(x), 2 * tiles[1], tiles[2]), (1, 1), t), (2, 1), t)
        nt.store(y, (1, j), both)
        return nothing
    end

    # Halves of columns put one at a time into a tile, which another loop then reads.
    function upper_halves!(y, x, tiles)
        M, N = tiles
        j = nt.bid(1)
        t, halves, doubled = nt.load(x, (1, j), (M, N)), zeros(eltype(x), M, N), zeros(eltype(x), M, N)
        for c in 1:N
            halves = nt.insert(halves, (1, c), nt.extract(t, (1, c), (M ÷ 2, 1)))
        end
        for c in 1:N
            doubled = nt.insert(doubled, (1, c), nt.extract(halves, (1, c), (M, 1)) .* eltype(x)(2))
        end
        nt.store(y, (1, j), doubled)
        return nothing
    end

    # A tile that every iteration of a loop makes anew, without reading the
    # one of before, and that is used after the loop.
    function made_anew!(y, x, w, repeats::Int, tiles)
        j = nt.bid(1)
        t, b = nt.load(x, (1, j), tiles), nt.load(w, (1, 1), (tiles[1], tiles[1]))
        out = zeros(Float32, tiles)
        for _ in 1:repeats
            product = muladd(b, t, zeros(Float32, tiles))
            out = product .+ product
        end
        nt.store(y, (1, j), out)
        return nothing
    end

    # One of two loaded tiles, which `ifelse` picks by a number of the launch, times 32.
    # It is read many times, so that another tile would arrive in its place if it were given back.
    function picked!(y, x, w, n::Int, tiles)
        j = nt.bid(1)
        a, b = nt.load(x, (1, j), tiles), nt.load(w, (1, 1), tiles)
        t = ifelse(n > 2, a, b)
        sums = zeros(BFloat16, tiles)
        for _ in 1:32
            sums .+= t
        end
        nt.store(y, (1, j), sums)
        return nothing
    end

    # Products of factors that are rounded to block floating point.
    function block_product!(y, a, b, parts::Int, tiles)
        tm, tn, Kp = tiles
        j = nt.bid(1)
        acc = zeros(Float32, tm, tn)
        for p in 1:parts
            A = nt.bfp16(nt.load(a, (1, p), (tm, Kp)); dims = 2)
            B = nt.bfp16(nt.load(b, (p, j), (Kp, tn)); dims = 1)
            acc = muladd(A, B, acc)
        end
        nt.store(y, (1, j), acc)
        return nothing
    end
    # The second factor is converted once for the tiles of rows of the first, which
    # two products use.
    function kept_blocks!(y, z, a, b, bands::Int, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        B = nt.bfp16(nt.load(b, (1, j), (K, tn)); dims = 1)
        for i in 1:bands
            A = nt.bfp16(nt.load(a, (i, 1), (tm, K)); dims = 2)
            c = mul!(zeros(Float32, tm, tn), A, B)
            nt.store(y, (i, j), c .* 2.0f0)
            nt.store(z, (i, j), A * B)
        end
        return nothing
    end
    # What is converted is changed before the product, in a kernel that converts first.
    function changed_after_blocks!(y, a, b, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        t = nt.load(b, (1, j), (K, tn))
        B = nt.bfp16(t; dims = 1)
        t[1, 1] = BFloat16(0)
        acc = muladd(nt.bfp16(nt.load(a, (1, 1), (tm, K)); dims = 2), B, zeros(Float32, tm, tn))
        nt.store(y, (1, j), acc)
        return nothing
    end
    # The first rows of a tile, which are not contiguous.
    function blocks_of_part!(y, a, b, tiles)
        tm, tn, K, U = tiles
        j = nt.bid(1)
        A = nt.bfp16(nt.extract(nt.load(a, (1, 1), (tm, K)), (1, 1), (tm, U)); dims = 2)
        B = nt.bfp16(nt.extract(nt.load(b, (1, j), (K, tn)), (1, 1), (U, tn)); dims = 1)
        nt.store(y, (1, j), muladd(A, B, zeros(Float32, tm, tn)))
        return nothing
    end
    # That for two products, converted once or in each of them.
    function part_of_two!(y, a, b, once, tiles)
        tm, tn, K, U = tiles
        j = nt.bid(1)
        A = nt.bfp16(nt.extract(nt.load(a, (1, 1), (tm, K)), (1, 1), (tm, U)); dims = 2)
        t = nt.load(b, (1, j), (K, tn))
        part() = nt.bfp16(nt.extract(t, (1, 1), (U, tn)); dims = 1)
        B = part()
        acc = muladd(A, B, zeros(Float32, tm, tn))
        nt.store(y, (1, j), muladd(A, once ? B : part(), acc))
        return nothing
    end
    # The bytes of the blocks, and the numbers that they are.
    function rounded_to_blocks!(y, z, x, D, tiles)
        i = nt.bid(1)
        at = D == 1 ? (1, i) : (i, 1)
        t = nt.bfp16(nt.load(x, at, tiles); dims = D)
        nt.store(y, (1, i), t.blocks)
        nt.store(z, at, BFloat16.(t))
        return nothing
    end
    # Factors that are in blocks already, or converted.
    function loaded_blocks!(y, a, b, parts::Int, tiles)
        tm, tn, Kp = tiles
        in_blocks(t::nt.BFP16Tile, dims) = t
        in_blocks(t, dims) = nt.bfp16(t; dims)
        i, j = nt.bid(1), nt.bid(2)
        acc = zeros(Float32, tm, tn)
        for p in 1:parts
            A = in_blocks(nt.load(a, (i, p), (tm, Kp)), 2)
            acc = muladd(A, in_blocks(nt.load(b, (p, j), (Kp, tn)), 1), acc)
        end
        nt.store(y, (i, j), acc)
        return nothing
    end
    function numbers_of_blocks!(y, x, D, tiles)
        at = D == 1 ? (1, nt.bid(1)) : (nt.bid(1), 1)
        nt.store(y, at, BFloat16.(nt.load(x, at, tiles)))
        return nothing
    end
    # `f` of tiles of `M x K`, `K x N` and `M x N`, for calls that are errors.
    function with_tiles!(y, a, b, f::F, tiles) where {F}
        tm, tn, K = tiles
        f(nt.load(a, (1, 1), (tm, K)), nt.load(b, (1, nt.bid(1)), (K, tn)), zeros(Float32, tm, tn))
        nt.store(y, (1, nt.bid(1)), zeros(Float32, tm, tn))
        return nothing
    end
    # With `vsrs` in the same core, which rounds halves up.
    function blocks_and_shifted!(y, z, a, b, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        nt.store(y, (1, j), muladd(nt.bfp16(nt.load(a, (1, 1), (tm, K)); dims = 2), nt.bfp16(nt.load(b, (1, j), (K, tn)); dims = 1), zeros(Float32, tm, tn)))
        t = Tile{Int8}(undef, 32, 1)
        vstore!(vsrs(Vec{32, Int8}, Vec{32, Int32}(Int32(3)), Int32(1)), t, 1)
        nt.store(z, (1, j), t)
        return nothing
    end

    function muladd_of_floats_in_loop!(y, x, n::Int, tiles)
        t = Float32.(nt.load(x, (1, nt.bid(1)), tiles))
        for _ in 1:n
            t = muladd(t, t, t)
        end
        nt.store(y, (1, nt.bid(1)), BFloat16.(t))
        return nothing
    end
    function muladd_of_floats!(y, x, tiles)
        t = Float32.(nt.load(x, (1, nt.bid(1)), tiles))
        nt.store(y, (1, nt.bid(1)), BFloat16.(muladd(t, t, t)))
        return nothing
    end

    # `muladd` where its last argument is used afterwards, in four ways: read;
    # written and not read; written through a view that was made before, and
    # an element of it; and added to again by each iteration of a loop.
    function kept_copies!(y1, y2, y3, y4, W, x, r, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        xs = nt.load(x, (1, j), (K, tn))
        w = nt.load(W, (1, 1), (tm, K))
        base = Float32.(nt.load(r, (1, j), (tm, tn)))
        s = muladd(w, xs, base)
        nt.store(y1, (1, j), BFloat16.(s .- base))
        c = zeros(Float32, tm, tn)
        s = muladd(w, xs, c)
        fill!(c, 7.0f0)
        nt.store(y2, (1, j), BFloat16.(s))
        c = zeros(Float32, tm, tn)
        s = muladd(w, xs, c)
        c = nt.insert(c, (1, 2), fill(5.0f0, tm, 1))
        c[1, 1] = 3.0f0
        nt.store(y3, (1, j), BFloat16.(s))
        for i in 1:2
            s = muladd(w, xs, base)
            nt.store(y4, (i, j), BFloat16.(s))
        end
        return nothing
    end

    # A sum that a loop carries, started with `mul!`, and a tile that is stored twice.
    function carried!(y, z, W, x, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        acc = Tile{Float32}(undef, tm, tn)
        mul!(acc, nt.load(W, (1, 1), (tm, K)), nt.load(x, (1, j), (K, tn)))
        for p in 2:nt.num_tiles(W, 2, (tm, K))
            acc = muladd(nt.load(W, (1, p), (tm, K)), nt.load(x, (p, j), (K, tn)), acc)
        end
        t = nt.store(y, (1, j), BFloat16.(acc))
        nt.store(z, (1, j), t)
        return nothing
    end

    # Columns of `a` from a fold over a tuple, in a loop of one iteration: every place in the
    # tiles is a constant once the loop is gone.
    function shifted_columns!(y, a, sizes)
        m, k, blocks = sizes
        j = nt.bid(1)
        column = nt.load(a, (1, j), (2m, 1))
        parts = zeros(BFloat16, m, k * blocks)
        for block in 1:blocks
            parts = foldl(ntuple(identity, Val(4)); init = parts) do parts, c
                nt.insert(parts, (1, c + (block - 1) * k), nt.extract(column, (4c + 1, 1), (m, 1); step = (1, 1)))
            end
        end
        nt.store(y, (1, j), parts)
        return nothing
    end

    # A broadcast of tiles of one row, which has whole vectors along the columns only.
    function short_columns!(y, x, tiles)
        j = nt.bid(1)
        t = nt.load(x, (1, j), tiles)
        sums, largest = sum(t; dims = 1), maximum(t; dims = 1)
        nt.store(y, (1, j), t .+ (2.0f0 .* sums .- largest))
        return nothing
    end

    # Parts of `t` put into a tile that starts as `value`, in the ways of `fills_of`, below:
    # after a tile of 99s, whose memory the core may use again.
    function filled!(y, z, x, sizes, value, how)
        m, n = sizes
        j = nt.bid(1)
        t = nt.load(x, (1, j), (m, n))
        nt.store(z, (1, j), t .+ fill(99.0f0, m, n))
        nt.store(y, (1, j), put_parts(how, fill(value, m, n), t))
        return nothing
    end
    @inline column(t, c) = nt.extract(t, (1, c), (size(t, 1), 1))
    @inline function put_parts(::Val{:all}, out, t)
        for c in 1:size(t, 2)
            out = nt.insert(out, (1, c), column(t, c))
        end
        return out
    end
    @inline function put_parts(::Val{:nested}, out, t)
        for b in 1:2, c in 1:(size(t, 2) ÷ 2)
            out = nt.insert(out, (1, c + (b - 1) * (size(t, 2) ÷ 2)), column(t, c))
        end
        return out
    end
    @inline function put_parts(::Val{:overlapping}, out, t)
        n = size(t, 2)
        out = nt.insert(out, (1, 1), nt.extract(t, (1, 2), (size(t, 1), n ÷ 2)))
        for c in (n ÷ 2):n
            out = nt.insert(out, (1, c), column(t, c))
        end
        return out
    end
    @inline function put_parts(::Val{:last_column}, out, t)
        for c in 1:(size(t, 2) - 1)
            out = nt.insert(out, (1, c), column(t, c))
        end
        return out
    end
    # All but the last element of the last column.
    @inline function put_parts(::Val{:one_element}, out, t)
        out = put_parts(Val(:last_column), out, t)
        for i in 1:(size(t, 1) - 1)
            out = nt.insert(out, (i, size(t, 2)), 5.0f0)
        end
        return out
    end
    # The tile is made in each pass, and only that of the last pass has a gap.
    @inline function put_parts(::Val{:last_pass}, out, t)
        both = t
        for pass in 1:3
            made = fill(3.0f0, size(t)...)
            for c in 1:size(t, 2)
                made = nt.insert(made, (1, ifelse((pass == 3) & (c == size(t, 2)), 1, c)), column(t, c))
            end
            both = both .+ made
        end
        return both
    end
    # A column is added to the last one, which is read before it is replaced.
    @inline function put_parts(::Val{:read}, out, t)
        for c in 1:size(t, 2)
            out = nt.insert(out, (1, c), column(t, c) .+ column(out, size(t, 2)))
        end
        return out
    end
    # The same for a number of columns that is known when a launch starts.
    function filled_up_to!(y, x, count::Int, sizes)
        j = nt.bid(1)
        t = nt.load(x, (1, j), sizes)
        out = fill(7.0f0, sizes...)
        for c in 1:count
            out = nt.insert(out, (1, c), column(t, c))
        end
        nt.store(y, (1, j), out)
        return nothing
    end

    # The tile that a loop starts with is used after the loop.
    function carried_and_kept!(y, W, x, tiles)
        tm, tn, K = tiles
        j = nt.bid(1)
        start = zeros(Float32, tm, tn)
        acc = start
        for p in 1:nt.num_tiles(W, 2, (tm, K))
            acc = muladd(nt.load(W, (1, p), (tm, K)), nt.load(x, (p, j), (K, tn)), acc)
        end
        nt.store(y, (1, j), BFloat16.(acc .+ start))
        return nothing
    end

    # Kernels that the tests define again: each tile times a number.
    function redefined!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), tiles)) .* 2.0f0))
        return nothing
    end
    function rescaled!(y, x, tiles)
        j = nt.bid(1)
        nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), tiles)) .* 2.0f0))
        return nothing
    end

    function below_largest_program!(y, x)
        @tile grid = (cld(size(x, 2), 16),) below_largest!(y, x, nt.Constant((size(x, 1), 16)))
        return nothing
    end

    # A layer with its logits in `Float32`, after a normalization.
    function logits!(h, y, x, wb)
        @tile layernorm!(h, x)
        @tile dense!(y, wb, h, normalized, plus_bias_sums, dense_tiles(wb, h))
        return nothing
    end

    function many_arrays!(ys, xs)
        for (y, x) in zip(ys, xs)
            @tile layernorm!(y, x)
        end
        return nothing
    end

    # Two stages of a program: a layer after a normalization.
    function two_layers!(h, y, x, wb)
        @tile layernorm!(h, x)
        @tile dense!(y, wb, h, identity, relu_bias, dense_tiles(wb, h))
        return nothing
    end
end

A(n) = nt.TileArray{BFloat16, n}
kernel_error(f) = try
    f()
    ""
catch e
    e isa IRON.KernelError || rethrow()
    sprint(showerror, e)
end

@testset "tile kernels" begin
    @testset "derived mappings" begin
        T = Tuple{A(2), A(2), A(2), A(1), typeof(TileKernels.relu_bias), typeof(nt.Constant((32, 16, 128)))}
        kernel = IRON.tile_kernel(TileKernels.dense_columns!, T)
        @test [(a.kind, a.arg, a.shape) for a in kernel.accesses] ==
            [(:load, 3, [128, 16]), (:load, 2, [32, 128]), (:load, 4, [32]), (:store, 1, [32, 16])]
        @test all(a -> occursin("tile.jl", a.line), kernel.accesses)
        plan = IRON.plan_launch(kernel; sizes = [(512, 1024), (512, 128), (128, 1024), (512,)], grid = (64,))
        @test plan.trips == Dict(1 => 16)
        x, w, b, y = plan.mappings
        @test x.axes == [1] && isempty(x.counters) && isempty(x.shared)
        @test isempty(w.axes) && w.shared == [1] && w.counters == [1]
        @test isempty(b.axes) && b.counters == [1]
        @test y.axes == [1] && y.counters == [1]
        @test IRON.tile_stride(x, IRON.GridAxis(1)) == 128 * 16
        @test IRON.tile_stride(w, IRON.LoopCounter(1)) == 32
        @test IRON.tile_stride(y, IRON.GridAxis(1)) == 512 * 16 && IRON.tile_stride(y, IRON.LoopCounter(1)) == 32
        @test IRON.access_slot.(kernel.accesses) == [IRON.OWN_STREAM, IRON.SHARED_STREAM, IRON.SHARED_STREAM, IRON.OUT_STREAM]

        # Arrays that do not hold whole tiles are padded.
        padded = IRON.plan_launch(kernel; sizes = [(100, 200), (100, 128), (128, 200), (100,)], grid = (13,))
        @test [m.padded for m in padded.mappings] == [(128, 208), (128, 128), (128,), (128, 208)]

        # Tiles that overlap: the last ends with its array.
        C = typeof(nt.Constant((64, 16)))
        kernel = IRON.tile_kernel(TileKernels.overlapped!, Tuple{nt.TileArray{Float32, 2}, A(2), C})
        plan = IRON.plan_launch(kernel; sizes = [(200, 70), (200, 70)], grid = (5,))
        for m in plan.mappings
            origin(j, i) = IRON.tile_origin(m, Dict(IRON.GridAxis(1) => j, IRON.LoopCounter(1) => i - 1))
            @test m.padded == (200, 70) && m.last == [136, 54] && IRON.has_overlap(m)
            @test origin(4, 3) == 48 * 200 + 128 && origin(5, 3) == 54 * 200 + 128 && origin(5, 4) == 54 * 200 + 136
        end
        # A tile longer than its array, and one that would start within a
        # 32-bit word, are padded, and so are those that belong to them.
        padded(dims, grid) = [m.padded for m in IRON.plan_launch(kernel; sizes = [dims, dims], grid).mappings]
        @test padded((40, 64), (4,)) == [(64, 64), (64, 64)]
        @test padded((201, 64), (4,)) == [(256, 64), (256, 64)]
        # The report says which of the two a launch got, and why.
        told(dims, m) = sprint(IRON.describe_mapping, kernel, IRON.plan_launch(kernel; sizes = [dims, dims], grid = (cld(dims[2], 16),)).mappings[m], "x")
        @test occursin("the last tile along dimension 1 overlaps the one before it, from element 137 on", told((200, 64), 1))
        @test occursin("padded along dimension 1 in spite of `edge = :overlap`: the array is shorter", told((40, 64), 1))
        @test occursin("would start at element 138, which is not at a whole 32-bit word", told((201, 64), 1))
        @test occursin("a tile that belongs to it is", told((201, 64), 2))
        @test occursin("along dimension 2 in spite of `edge = :overlap`: the array is one round of tiles, or less", told((64, 60), 1))
        @test !occursin("overlap", told((128, 64), 1)) && !occursin("padded", told((128, 64), 1))
        whole = IRON.plan_launch(kernel; sizes = [(128, 64), (128, 64)], grid = (4,))
        @test !any(IRON.has_overlap, whole.mappings)
        # So are one round of tiles, which a tile moved back would make more
        # transfers of, and points past the last tile.
        @test padded((200, 40), (4,)) == [(200, 64), (200, 64)] && padded((200, 16), (4,)) == [(200, 64), (200, 64)]
        @test padded((200, 70), (8,)) == [(200, 128), (200, 128)] && padded((200, 70), (5,)) == [(200, 70), (200, 70)]
        @test occursin("along dimensions of 136 and 200 elements", kernel_error(() -> IRON.plan_launch(kernel; sizes = [(200, 64), (136, 64)], grid = (4,))))

        # Tiles of as many elements along a dimension are padded or moved back
        # together, whatever their indices are.
        for (f, integers, tiles) in ((TileKernels.two_tiles!, (), (64, 16)), (TileKernels.split_stores!, (2,), (64, 16, 2)))
            S, T = nt.TileArray{Int32, 2}, nt.TileArray{Int8, 2}
            kernel = IRON.tile_kernel(f, Tuple{S, T, map(_ -> Int, integers)..., typeof(nt.Constant(tiles))})
            for (M, padded) in ((102, 128), (100, 100), (128, 128))
                plan = IRON.plan_launch(kernel; sizes = [(M, 128), (M, 128)], grid = (8,), integers)
                long(arg) = maximum(m.padded[1] for m in plan.mappings if m.access.arg == arg)
                @test long(kernel.arrays[1]) == long(kernel.arrays[2]) == padded && allequal(m.last[1] for m in plan.mappings)
            end
        end
        kernel = IRON.tile_kernel(TileKernels.mixed_edges!, Tuple{A(2), A(2), C})
        @test occursin("for the same tile 2 of as many elements", kernel_error(() -> IRON.plan_launch(kernel; sizes = [(100, 64), (100, 64)], grid = (4,))))
        @test IRON.plan_launch(kernel; sizes = [(128, 64), (128, 64)], grid = (4,)) isa IRON.LaunchPlan

        # Nothing is left of a kernel after a call that throws, its stores
        # neither: the message is that of the call, and its line.
        I8, I32 = nt.TileArray{Int8, 2}, nt.TileArray{Int32, 2}
        for rows in (24, 8)
            message = kernel_error(() -> IRON.tile_kernel(TileKernels.int8_product!, Tuple{I32, I8, I8, typeof(nt.Constant((rows, 16, 64)))}))
            @test occursin("a product of tiles of `Int8` is one of", message)
            @test occursin("with `M` a multiple of 16", message) && occursin("tile.jl", message) && !occursin("stores nothing", message)
        end
        @test IRON.tile_kernel(TileKernels.int8_product!, Tuple{I32, I8, I8, typeof(nt.Constant((16, 16, 64)))}) isa IRON.TileKernel

        # An integer argument is an offset that a launch knows.
        kernel = IRON.tile_kernel(TileKernels.doubled!, Tuple{A(2), A(2), Int, typeof(nt.Constant((64, 16)))})
        plan = IRON.plan_launch(kernel; sizes = [(64, 64), (64, 128)], grid = (4,), integers = (40,))
        @test IRON.tile_origin(plan.mappings[1], Dict(IRON.GridAxis(1) => 2)) == 64 * (16 + 40)
        @test sprint(show, plan) == "LaunchPlan of `doubled!` on the grid (4,)"
        @test occursin(
            r"^tile kernel `doubled!` on the grid \(4,\):\n  load  x .*step 64x1 at \(1, 16\*nt.bid\(1\) \+ n(\d+) \+ -15\).*; with n\1 = 40\n  store y .*nt.bid\(1\)$",
            sprint(show, MIME("text/plain"), plan),
        )

        # A loop by a power of two above 2, whose start and end are known at launch.
        F = nt.TileArray{Float32, 2}
        kernel = IRON.tile_kernel(TileKernels.every_fourth!, Tuple{F, F, Int, typeof(nt.Constant((32, 16)))})
        for (n, rows) in (1 => [1, 5, 9], 3 => [3, 7], 11 => Int[])
            plan = IRON.plan_launch(kernel; sizes = [(320, 64), (320, 64)], grid = (4,), integers = (n,))
            @test length(plan.mappings) == (isempty(rows) ? 0 : 2) && all(m -> m.trips == [length(rows)], plan.mappings)
            @test all(m -> [IRON.tile_origin(m, Dict(IRON.GridAxis(1) => 1, IRON.LoopCounter(only(m.counters)) => t)) ÷ 32 + 1 for t in eachindex(rows) .- 1] == rows, plan.mappings)
        end
        @test occursin("scf.for", string(IRON.generate_mlir(IRON.canonical_program(IRON.kernels_design([kernel])))))
    end

    @testset "the code of a core" begin
        T = Tuple{A(2), A(2), A(2), A(1), typeof(TileKernels.relu_bias), typeof(nt.Constant((32, 16, 128)))}
        kernel = IRON.tile_kernel(TileKernels.dense_columns!, T)
        streams = IRON.design_streams([kernel])
        # The tiles of the weights and of the bias, 8192 and 64 bytes, take
        # turns on the shared stream: its objects are a part of the larger, so
        # that the smaller is not sent with 127 times its size of padding.
        @test streams.eltypes == (BFloat16, BFloat16, BFloat16) && streams.chunks == (128 * 16, 32 * 128 ÷ 16, 32 * 16)
        @test IRON.shared_object_bytes([8192, 64], [1, 1]) == 512
        # A small tile that is loaded once does not make the objects smaller.
        @test IRON.shared_object_bytes([8192, 1024], [1, 0]) == 8192
        @test IRON.shared_object_bytes([8256], [1]) == 8256
        # Nor are they a part of the larger tile that is not whole columns of
        # it, which no transfer moves: 25 columns of 100, not 12 and a half.
        T100 = Tuple{A(2), A(2), A(2), A(1), typeof(TileKernels.relu_bias), typeof(nt.Constant((64, 16, 100)))}
        @test IRON.design_streams([IRON.tile_kernel(TileKernels.dense_columns!, T100)]).chunks[2] == 64 * 25
        # The objects of results are smaller than the largest tile where fewer
        # tiles are padded to them, no smaller than the smallest tile, and one
        # for a tile of another element type.
        stored(T, shape, loops) = IRON.TileAccess(
            1, :store, 1, T, shape, shape, :Undetermined, fill(:pad, length(shape)), 0, false, IRON.Affine[], fill(1, loops), Pair{IRON.Condition, Bool}[], first(kernel.accesses).op, "",
        )
        object(stores...) = IRON.out_object_bytes(IRON.TileAccess[stores...], BFloat16)
        @test object(stored(BFloat16, [128, 4], 1)) == 1024
        @test object(stored(BFloat16, [128, 4], 1), stored(BFloat16, [64, 4], 1)) == 512
        @test object(stored(BFloat16, [128, 4], 1), stored(BFloat16, [64, 4], 1), stored(Float32, [64, 4], 1)) == 1024
        @test object(stored(BFloat16, [128, 4], 1), stored(BFloat16, [64, 4], 1), stored(Float32, [32, 4], 1)) == 512
        # 128 bytes would pad neither of these, and move a tile of 208 rows in parts of a column.
        @test IRON.out_object_bytes([stored(Float32, [32, 16], 0), stored(Float32, [208, 2], 0)], Float32) == 2048
        core = IRON.core_plan(kernel, streams)
        # The tile of the input and that of the bias are used where they
        # arrive, the tile of the weights is copied from its 16 objects, and
        # the result is computed in the object that is sent.
        @test sort([(l.chunks, l.hold) for l in values(core.loads)]) == [(1, 0), (1, 0), (16, 1)]
        @test count(s -> s.bound, values(core.stores)) == 1
        @test core.scratch == Type[Tile{BFloat16, Tuple{32, 128}}, Tile{Float32, Tuple{32, 16}}]
        design = IRON.TileDesign([core])
        mlir = generate_mlir(IRON.canonical_program(design))
        # The tiles that a core has are read through pointers to their memory.
        @test count("aie.core", mlir) == 32 && occursin("memref.extract_aligned_pointer_as_index", mlir)

        # Code that a kernel has at several places is in a core once, if it is
        # the same but for where the host has the tiles.
        function copies(last)
            groups = IRON.tile_kernel(TileKernels.doubled_groups!, Tuple{A(2), A(2), Int, typeof(nt.Constant((64, 4, last)))})
            plan = IRON.core_plan(groups, IRON.design_streams([groups]))
            branches = IRON.RegionIR.Op[]
            IRON.RegionIR.walk(op -> string(IRON.RegionIR.kind(groups.ir, op)) == "core.if" && push!(branches, op), groups.ir)
            found = filter(!isnothing, [IRON.repeated_code(plan, op) for op in branches if !(op in plan.skipped)])
            loops = count("scf.for", generate_mlir(IRON.canonical_program(IRON.TileDesign([plan])))) ÷ 32
            return maximum(f -> f.copies, found; init = 0), loops
        end
        (once, fewer), (apart, more) = copies(2), copies(3)
        @test once == 3 && apart < 3 && fewer < more

        packed = IRON.tile_kernel(TileExamples.dense_columns!, Tuple{A(2), A(2), A(2), typeof(identity), typeof(TileKernels.relu_bias), typeof(nt.Constant((32, 16, 128)))})
        @test only(IRON.design_streams([packed]).chunks[2:2]) == 32 * 128 + 32
    end

    @testset "the transfers of a launch" begin
        @test [(s.base, s.rounds) for s in IRON.tile_shares(64, 8)] == [(4 * (c - 1) * 2, 2) for c in 1:8]
        @test [(s.base, s.rounds) for s in IRON.tile_shares(3, 8)] == [(0, 1)]
        # The last column's range ends with the grid.
        shares = IRON.tile_shares(13, 8)
        @test length(shares) == 4 && last(shares).base == 9 && all(s -> s.rounds == 1, shares)
        @test IRON.grid_reach((3,)) == (4,) && IRON.grid_reach((9,)) == (9,)
        # A stage in place computes no point twice.
        @test IRON.grid_reach((9,), true) == (12,) && IRON.grid_reach((4, 9), true) == (4, 9)
        in_place = IRON.tile_kernel(TileKernels.in_place!, Tuple{A(2), typeof(nt.Constant((64, 16)))})
        @test IRON.in_place(in_place)
        two = IRON.tile_kernel(TileKernels.doubled!, Tuple{A(2), A(2), Int, typeof(nt.Constant((64, 16)))})
        @test !IRON.in_place(two) && IRON.in_place(two, Dict(1 => 1, 2 => 1))
        # With two axes, the cores of a column have the points of the first.
        shares = IRON.launch_shares((4, 11); most = 8)
        @test [(s.base, s.rounds) for s in shares] == [(0, 2), (2, 2), (4, 2), (6, 1), (7, 1), (8, 1), (9, 1), (10, 1)]
        @test IRON.share_point((4, 11), shares[2], 3, 1) == Dict(IRON.GridAxis(1) => 3, IRON.GridAxis(2) => 4)
        # In turn, the columns compute neighboring points at the same time.
        shares = IRON.launch_shares((4, 11); most = 8, in_turn = true)
        @test [(s.base, s.rounds) for s in shares] == [(0, 2), (1, 2), (2, 2), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1)]
        @test IRON.share_point((4, 11), shares[2], 3, 1) == Dict(IRON.GridAxis(1) => 3, IRON.GridAxis(2) => 10)
        points(shares) = sort!([IRON.share_point((4, 11), s, 1, t)[IRON.GridAxis(2)] for s in shares for t in 0:(s.rounds - 1)])
        @test points(shares) == points(IRON.launch_shares((4, 11); most = 8)) == 1:11
        @test occursin("has 4 points", kernel_error(() -> IRON.launch_shares((3, 5); most = 8)))
        @test IRON.merged_dims([(4, 64), (2, 16), (16, 1)]) == [(4, 64), (32, 1)]
        @test IRON.merged_dims([(4, 32), (2, 16), (16, 1)]) == [(128, 1)]
        # Patterns that follow each other are one where it walks the same
        # elements in the same order: more columns, another step, or neither.
        walked(p) = vec([p.offset + sum((i .- 1) .* reverse(last.(p.dims))) for i in Iterators.product(map(n -> 1:n, reverse(first.(p.dims)))...)])
        columns(offset, n) = IRON.AccessPattern(offset, [(n, 256), (64, 1)])
        for (p, q, dims) in [
                (columns(0, 7), columns(7 * 256, 1), [(8, 256), (64, 1)]), (columns(0, 8), columns(512, 8), [(2, 512), (8, 256), (64, 1)]),
                (columns(0, 4), IRON.AccessPattern(4 * 256, [(64, 1)]), [(5, 256), (64, 1)]), (columns(0, 7), columns(8 * 256, 1), nothing),
                (columns(512, 8), columns(0, 8), nothing),
            ]
            whole = IRON.joined(p, q)
            @test dims === nothing ? whole === nothing : whole.dims == dims && walked(whole) == [walked(p); walked(q)]
        end
        # Parts that recur are listed once and sent several times, in the same
        # order, unless that is more transfers than a channel queues.
        a, b, c = [i => IRON.AccessPattern(64 * i, [(64, 1)]) for i in 1:3]
        listed(parts, again) = IRON.repeated_parts(Pair{Int, Any}[parts...], again)
        for (parts, again, runs) in [
                ([a, b, a, b, a, b], 1, [([a, b], 3)]), ([a, a, b, b], 1, [([a], 2), ([b], 2)]), ([a, b, c], 1, [([a, b, c], 1)]),
                ([c, a, a], 1, [([c], 1), ([a], 2)]), ([a, b, a, b], 3, [([a, b], 6)]), ([a, a, b, b], 2, [([a, a, b, b], 2)]),
                ([a, a, b, b, c, c, a, a], 1, [([a, a, b, b, c, c, a, a], 1)]), ([], 2, []),
            ]
            @test listed(parts, again) == runs
            @test [part for (some, times) in listed(parts, again) for _ in 1:times for part in some] == repeat(parts, again)
        end
        # Rounds with the same parts, each a step further, are one transfer that is run again
        # for each of them, up to 64 times. A buffer descriptor steps forwards only, and less than
        # 2^20 words: the 4 tiles of a round in columns of 65536 `BFloat16` are more.
        with_tiles(f, n) = IRON.tile_kernel(f, Tuple{ntuple(_ -> A(2), n)..., typeof(nt.Constant((16, 12)))})
        pieces, backwards = with_tiles(TileKernels.pieces!, 3), with_tiles(TileKernels.backwards!, 2)
        for (kernel, rows, points, counts) in [
                (pieces, 16, 1, []), (pieces, 16, 64, [2]), (pieces, 16, 2048, [64]), (pieces, 16, 2112, [64, 2]),
                (pieces, 16, 4490, [64, 64, 13]), (pieces, 32768, 2112, [64, 2]), (pieces, 65536, 2112, []), (backwards, 16, 2112, []),
            ]
            design, n = IRON.kernels_design([kernel]), length(kernel.arrays)
            plan = IRON.plan_launch(kernel; sizes = fill((rows, 12 * points), n), grid = (points,), reach = IRON.grid_reach((points,)))
            stage = IRON.StageLaunch(1, plan, Dict(a => a for a in 1:n), Dict(a => 0 for a in 1:n))
            lengths = [prod(m.padded) for m in plan.mappings]
            share = first(IRON.launch_shares(plan; most = 8))
            column = (; share, context = slot -> IRON.StreamContext(design, stage, slot, share, lengths, 0))
            t, found = 0, Int[]
            while t < share.rounds
                together = IRON.rounds_together(design, column, t)
                together === nothing && (t += 1; continue)
                push!(found, together.rounds)
                for again in 0:(together.rounds - 1), (slot, parts, _, steps) in together.transfers
                    moved = [b => (p.offset + again * step, p.dims) for ((b, p), step) in zip(parts, steps)]
                    @test moved == [b => (p.offset, p.dims) for (b, p) in IRON.stream_parts(column.context(slot); round = t + again)]
                end
                t += together.rounds
            end
            @test found == counts
        end

        # No transfer moves memory past the end of a host buffer, which may be a
        # user's array with other memory after it: a padded tile goes to a stand-in.
        lengths = [64 * 30, 16]
        tile = IRON.AccessPattern(64 * 28, [(2, 64), (64, 1)])
        @test IRON.within_buffers([1 => tile], lengths) == [1 => tile]
        padded = IRON.AccessPattern(64 * 28, [(4, 64), (64, 1)])
        @test_throws "outside the buffer" IRON.within_buffers([1 => padded], lengths)
        @test_throws "outside the buffer" IRON.within_buffers([2 => IRON.AccessPattern(0, [(17, 1)])], lengths)
        @test_throws "outside the buffer" IRON.within_buffers([2 => IRON.AccessPattern(-1, [(2, 1)])], lengths)

        # The parts of a transfer move the tiles of every core in turn, and as
        # one part up to a tile that is moved back to end with its array.
        kernel = IRON.tile_kernel(TileKernels.overlapped!, Tuple{nt.TileArray{Float32, 2}, A(2), typeof(nt.Constant((64, 16)))})
        design = IRON.kernels_design([kernel])
        for dims in [(256, 128), (200, 128), (200, 70), (256, 10 * 16 + 2), (72, 40)]
            grid = (cld(dims[2], 16),)
            plan = IRON.plan_launch(kernel; sizes = [dims, dims], grid, reach = IRON.grid_reach(grid))
            held = [m.padded for m in plan.mappings]
            stage = IRON.StageLaunch(1, plan, Dict(1 => 1, 2 => 2), Dict(1 => 0, 2 => 0))
            lengths = [prod(only(unique(held))), prod(only(unique(held))), 0]
            for share in IRON.launch_shares(plan; most = 8), (slot, m) in ((IRON.OWN_STREAM, 1), (IRON.OUT_STREAM, 2))
                mapping = plan.mappings[m]
                parts = IRON.stream_parts(IRON.StreamContext(design, stage, slot, share, lengths, 0))
                IRON.within_buffers(parts, lengths)
                moved = reduce(vcat, [vec([p.offset + sum((i .- 1) .* reverse(last.(p.dims))) for i in Iterators.product(map(n -> 1:n, reverse(first.(p.dims)))...)]) for (_, p) in parts])
                X = design.streams.chunks[slot] * sizeof(design.streams.eltypes[slot]) ÷ sizeof(mapping.access.eltype)
                wanted = Int[]
                for t in 0:(share.rounds - 1), i in 0:(plan.trips[1] - 1), q in 0:(64 * 16 ÷ X - 1), r in 1:4
                    values = merge(IRON.share_point(plan.reach, share, r, t), Dict(IRON.LoopCounter(1) => i))
                    tile = vec([IRON.tile_origin(mapping, values) + a + mapping.padded[1] * b for a in 0:63, b in 0:15])
                    append!(wanted, tile[(q * X + 1):((q + 1) * X)])
                end
                @test moved == wanted
            end
        end
    end

    @testset "rounds that are queued apart" begin
        A, rounds = nt.TileArray{Int32, 2}, 20
        shims = Dict("$name$c" => c - 1 for name in ("own_in", "shared_in", "out_out") for c in 1:8)
        # The transfers of the results of a column, and how often the sequence waits for one with no shared tiles started
        # since the last of them.
        function results_of(place)
            kernel = IRON.tile_kernel(TileKernels.rounds_apart!, Tuple{A, A, A, A, typeof(place)})
            design = IRON.kernels_design([kernel])
            grid, columns = (4, 8rounds), 4 * maximum(g -> place(g, 8rounds), 1:(8rounds))
            plan = IRON.plan_launch(kernel; sizes = [(16, columns), (16, columns), (96, 1), (96, 1)], grid, reach = IRON.grid_reach(grid))
            stage = IRON.StageLaunch(1, plan, Dict(a => a for a in 1:4), Dict(a => 0 for a in 1:4))
            lengths, types = fill(IRON.header_layout(design, 1).length, IRON.TILE_BUFFERS), fill!(Vector{Type}(undef, IRON.TILE_BUFFERS), Int32)
            lengths[1:4] .= (16 * columns, 16 * columns, 96, 96)
            sequence = IRON.launch_program(design, [stage], lengths, types; stack = IRON.bank_stack(design), shims).runtime.sequence
            # No descriptor is taken again before the transfer that has it is awaited, and a channel's are awaited in order.
            @test waits_in_order(sequence)
            return map(1:8) do c
                transfers, waits, queued = 0, 0, 0
                for op in sequence
                    name = (op isa IRON.Transfer ? op : op.transfer).endpoint.fifo.name
                    name == "shared_in$c" && op isa IRON.Transfer && (queued += 1)
                    name == "out_out$c" && op isa IRON.Transfer && ((transfers, queued) = (transfers + 1, 0))
                    waits += op isa IRON.Await && name == "out_out$c" && queued == 0
                end
                (; transfers, waits)
            end
        end
        adjacent, gaps, apart = map(results_of, TileKernels.ROUND_PLACES)
        # 5 waits for a column at most, and 7 to 10 where a round waits for the results of the one before it.
        @test all(c -> c.transfers == rounds && c.waits <= 6, apart)
        # Rounds next to each other are one transfer, but where one that shares nothing comes first.
        @test all(c -> c.transfers <= 2, adjacent) && all(c -> rounds ÷ 5 <= c.transfers < rounds ÷ 2, gaps)
    end

    @testset "several axes past the first" begin
        I(n) = nt.TileArray{Int32, n}
        elements(p) = vec([p.offset + sum((i .- 1) .* reverse(last.(p.dims))) for i in Iterators.product(map(n -> 1:n, reverse(first.(p.dims)))...)])
        # What the transfers of all columns move, and their number, against the same loops in Julia.
        function moved(kernel, sizes, grid, tiles; cols = 8, in_turn = false, integers = ())
            dealt = CartesianIndices(Base.tail(grid))
            design, n = IRON.kernels_design([kernel]), length(sizes)
            plan = IRON.plan_launch(kernel; sizes, grid, integers, reach = IRON.grid_reach(grid))
            stage = IRON.StageLaunch(1, plan, Dict(a => a for a in 1:n), Dict(a => 0 for a in 1:n))
            lengths, counts = [map(prod, sizes); 0], Int[]
            for share in IRON.launch_shares(grid; most = cols, in_turn), slot in (IRON.OWN_STREAM, IRON.SHARED_STREAM, IRON.OUT_STREAM)
                parts = IRON.stream_parts(IRON.StreamContext(design, stage, slot, share, lengths, 0))
                IRON.within_buffers(parts, lengths)
                push!(counts, length(parts))
                points = [share.base + 1 + share.step * t for t in 0:(share.rounds - 1)]
                @test reduce(vcat, [elements(p) for (_, p) in parts]) == reduce(vcat, [vec(tiles(slot, Tuple(dealt[p])...)) for p in points])
            end
            return counts
        end
        rng = Xoshiro(3)
        kernels = [IRON.tile_kernel(TileKernels.grouped!, Tuple{I(3), I(3), I(2), typeof(nt.Constant(by))}) for by in (false, true)]
        for _ in 1:40
            y, z, blocks, by_head = rand(rng, 1:9), rand(rng, 1:9), rand(rng, 1:3), rand(rng, Bool)
            sizes = [(64, y, z), (64, y, z), (16 * blocks, by_head ? z : y)]
            whole, some = LinearIndices(sizes[1]) .- 1, LinearIndices(sizes[3]) .- 1
            tiles(slot, g, h) = slot == IRON.SHARED_STREAM ? some[:, by_head ? h : g] : whole[:, g, h]
            moved(kernels[1 + by_head], sizes, (4, y, z), tiles; cols = rand(rng, 1:8), in_turn = rand(rng, Bool))
        end
        # What a core computes from the number of a point.
        for extents in ((5,), (3, 4), (1, 3, 2), (4, 1, 3, 2)), (n, point) in enumerate(CartesianIndices(extents))
            before = cumprod((1, extents...))
            @test all(d -> IRON.dealt_point(Int32.((n, before[d], d == length(extents) ? 0 : extents[d]))...) == point[d], eachindex(extents))
        end
        # Three dealt axes, also with some whose points an index counts in a row.
        for _ in 1:30
            y, z, v = dims = ntuple(_ -> rand(rng, 1:5), 3)
            a, b = rand(rng, ((1, y, y * z), (1, y, 0), (0, 1, z), (0, 0, 1), (1, 0, y), (0, 1, 0), (2, 3, 1)), 2)
            kernel = IRON.tile_kernel(TileKernels.by_axes!, Tuple{I(4), I(2), I(2), typeof(nt.Constant(a)), typeof(nt.Constant(b))})
            sizes = [(64, dims...), (64, 1 + sum(a .* (dims .- 1))), (16, 1 + sum(b .* (dims .- 1)))]
            out, whole, some = (LinearIndices(s) .- 1 for s in sizes)
            tiles(slot, p...) = slot == IRON.OUT_STREAM ? out[:, p...] : slot == IRON.OWN_STREAM ? whole[:, 1 + sum(a .* (p .- 1))] : some[:, 1 + sum(b .* (p .- 1))]
            moved(kernel, sizes, (4, dims...), tiles; cols = rand(rng, 1:8), in_turn = rand(rng, Bool))
        end
        # Heads in a row are one part of the transfer of a column over all its rounds, and the keys one for each
        # round, but for the last of a group and the first of the next, which are one.
        for G in (2, 4)
            kernel = IRON.tile_kernel(TileKernels.grouped_in_a_row!, Tuple{I(2), I(2), I(2), Val{G}})
            whole, some = LinearIndices((64, 16G)) .- 1, LinearIndices((16, 16)) .- 1
            tiles(slot, g, h) = slot == IRON.SHARED_STREAM ? some[:, h] : whole[:, (h - 1) * G + g]
            counts = moved(kernel, [(64, 16G), (64, 16G), (16, 16)], (4, G, 16), tiles)
            @test counts == repeat([1, 2G - 1, 1], 8)
            # A core is sent the extent of the second axis only if it computes with the points.
            sent(kernel) = count(IRON.core_plan(kernel, IRON.design_streams([kernel])).fields) do v
                op = IRON.RegionIR.defining_op(kernel.ir, v)
                op !== nothing && IRON.RegionIR.kind(kernel.ir, op) == IRON.k"nputile.num_blocks"
            end
            @test sent(kernel) == 0 && sent(kernels[1]) == 1
        end
        stored = IRON.tile_kernel(TileKernels.group_store!, Tuple{I(2), I(2)})
        planned(grid) = IRON.plan_launch(stored; sizes = [(64, 8), (64, 8)], grid)
        @test planned((4, 8, 1)) isa IRON.LaunchPlan
        @test occursin("does not depend on `nt.bid(3)`", kernel_error(() -> planned((4, 4, 2))))
        @test occursin("uses axis 3 of the grid", kernel_error(() -> planned((4, 8))))
        # Points that store the same tile, for an index over both dealt axes.
        row_store(y, z, c) = IRON.plan_launch(
            IRON.tile_kernel(TileKernels.summed_store!, Tuple{I(2), I(2), typeof(nt.Constant(c))}); sizes = [(64, 25), (64, 25)], grid = (4, y, z),
        )
        for (c, point) in ((1, 1) => (1, 2, 1), (1, 2) => (1, 3, 1))
            @test occursin("both for grid point (1, 1, 2) and for grid point $point", kernel_error(() -> row_store(3, 5, c)))
        end
        @test all(c -> row_store(3, 5, c) isa IRON.LaunchPlan, ((1, 3), (1, 4), (5, 1))) && row_store(3, 1, (1, 2)) isa IRON.LaunchPlan
        @test occursin("has 4 points", kernel_error(() -> IRON.launch_shares((3, 5, 2); most = 8)))
        message = kernel_error(() -> IRON.tile_kernel(TileKernels.other_index!, Tuple{I(2), I(2), Int}))
        @test occursin("not a sum of constant multiples", message) && occursin("`cld`, `mod1` and the like of one `nt.bid` past the first", message)
        @test occursin("the result of `checked_sdiv_int`", kernel_error(() -> IRON.tile_kernel(TileKernels.core_index!, Tuple{I(2), I(2)})))

        # Indices that divide the points of an axis, against the same functions in Julia.
        for f in TileKernels.DIVIDED, fixed in (true, false)
            integer(n) = fixed ? typeof(nt.Constant(n)) : Int
            kernel(H, G) = IRON.tile_kernel(TileKernels.divided!, Tuple{I(2), I(2), I(2), typeof(f), integer(H), integer(G)})
            for _ in 1:4
                # With one batch, a column is sent its tile of `w` once.
                G, k, B = rand(rng, 1:4), rand(rng, 1:4), rand(rng, 2:5)
                H = G * k
                sizes = [(64, H * B), (64, maximum(n -> f(n, H, G), 1:(H * B))), (16, B)]
                out, whole, some = (LinearIndices(s) .- 1 for s in sizes)
                tiles(slot, n) = slot == IRON.OUT_STREAM ? out[:, n] : slot == IRON.OWN_STREAM ? whole[:, f(n, H, G)] : some[:, cld(n, H)]
                moved(kernel(H, G), sizes, (4, H * B), tiles; cols = rand(rng, 1:8), in_turn = rand(rng, Bool), integers = fixed ? () : (H, G))
            end
        end
        for _ in 1:20
            G, k, B = rand(rng, 1:4), rand(rng, 2:4), rand(rng, 2:5)
            b, dims = rand(rng, ((0, 1, k), (1, G, 0), (0, 0, 1), (2, 3, 1))), (G, k, B)
            kernel = IRON.tile_kernel(TileKernels.by_divisions!, Tuple{I(4), I(2), I(2), map(x -> typeof(nt.Constant(x)), (G * k, G, b))...})
            sizes = [(64, dims...), (64, k), (16, 1 + sum(b .* (dims .- 1)))]
            out, whole, some = (LinearIndices(s) .- 1 for s in sizes)
            point(n) = (mod1(mod1(n, G * k), G), cld(mod1(n, G * k), G), cld(n, G * k))
            tiles(slot, n) = slot == IRON.OUT_STREAM ? out[:, point(n)...] : slot == IRON.OWN_STREAM ? whole[:, point(n)[2]] : some[:, 1 + sum(b .* (point(n) .- 1))]
            moved(kernel, sizes, (4, prod(dims)), tiles; cols = rand(rng, 1:8), in_turn = rand(rng, Bool))
        end
        # Of the second axis, of the third and of both, and divisors of no more points than one, of all and of more.
        same(n, H, G) = n
        for (f, g) in ((TileKernels.DIVIDED[2], same), (same, TileKernels.DIVIDED[1]), (TileKernels.DIVIDED[8], TileKernels.DIVIDED[2])), (H, G) in ((4, 2), (1, 1), (12, 3), (24, 12))
            allequal(q -> g(q, H, G), 1:12) && continue     # a column is sent such a tile once
            kernel = IRON.tile_kernel(TileKernels.divided_axes!, Tuple{I(3), I(2), I(2), typeof(f), typeof(g), Int, Int})
            sizes = [(64, 12, 12), (64, 12), (16, 12)]
            out, whole, some = (LinearIndices(s) .- 1 for s in sizes)
            tiles(slot, p, q) = slot == IRON.OUT_STREAM ? out[:, p, q] : slot == IRON.OWN_STREAM ? whole[:, f(p, H, G)] : some[:, g(q, H, G)]
            moved(kernel, sizes, (4, 12, 12), tiles; cols = 5, integers = (H, G))
        end
        guarded(H, points) = IRON.plan_launch(
            IRON.tile_kernel(TileKernels.guarded_part!, Tuple{I(2), I(2), Int}); sizes = [(64, points), (64, 4)], grid = (4, points), integers = (H,),
        )
        @test guarded(0, 5).grid == (4, 5) && guarded(4, 8).grid == (4, 4, 2)
        @test occursin("of a tile of 64 in this launch, for some grid point", kernel_error(() -> guarded(8, 8)))
        # What no axes have.
        function divided(f, points, H, G)
            kernel = IRON.tile_kernel(TileKernels.divided!, Tuple{I(2), I(2), I(2), typeof(f), Int, Int})
            return kernel_error(() -> IRON.plan_launch(kernel; sizes = [(64, 99), (64, 99), (16, 99)], grid = (4, points), integers = (H, G)))
        end
        # Stores of several points into one tile name the points of the kernel's grid.
        stored(f, G = 1) = IRON.plan_launch(IRON.tile_kernel(TileKernels.stored_at!, Tuple{I(2), I(2), typeof(f), Int, Int}); sizes = [(64, 12), (64, 12)], grid = (4, 12), integers = (4, G))
        @test occursin(r"tile\S*\.jl:\d+ writes element \(1, 1\) of an array both for grid point \(1, [1-4]\) and for grid point \(1, [1-4]\)", replace(kernel_error(() -> stored(TileKernels.DIVIDED[1])), "axes_host" => "tile"))
        @test occursin("both for grid point", kernel_error(() -> stored((n, H, G) -> cld(n, H) + mod1(n, H))))
        in_a_row(n, H, G) = (cld(n, H) - 1) * G + mod1(n, H)
        @test occursin("both for grid point", kernel_error(() -> stored(in_a_row, 3))) && stored(in_a_row, 4).grid == (4, 12)     # is `n`
        message = divided(TileKernels.DIVIDED[1], 10, 4, 1)
        @test occursin("runs of 4 points", message) && occursin(r"for an index at \S+\.jl:\d+(, \S+\.jl:\d+)? has", message)
        @test occursin("runs of 4, 6 points", divided(TileKernels.DIVIDED[7 - 2], 24, 6, 4))
        @test occursin("runs of 3, 4, 6 points", divided(TileKernels.SHIFTED, 12, 4, 1))
        @test occursin(r"the division at \S+ is 1 by 0", divided(TileKernels.DIVIDED[1], 12, 0, 1))
        @test occursin("does not repeat evenly along `nt.bid(2)`", divided(TileKernels.UNEVEN, 4, 4, 1))
        @test occursin("Write `fld(n, d)` as `fld(n - 1, d)`", divided((n, H, G) -> mod(n, H) + 1, 12, 4, 1))
    end

    @testset "whole launches with a third axis" begin
        I(n) = nt.TileArray{Int32, n}
        elements(p) = vec([p.offset + sum((i .- 1) .* reverse(last.(p.dims))) for i in Iterators.product(map(n -> 1:n, reverse(first.(p.dims)))...)])
        # The elements of array `a` that the sequence moves on the FIFO `name`, in order.
        moved(sequence, name, a) = Int[
            e + again * op.steps[i] for op in sequence if op isa IRON.Transfer && op.endpoint.fifo.name == name
                for again in 0:(op.repeat - 1) for (i, (b, p)) in enumerate(op.parts) if b == a for e in elements(p)
        ]
        function program(kernel, sizes, grid; integers = (), T = Int32, options...)
            design = IRON.kernels_design([kernel]; options = IRON.TileOptions(; options...))
            plan = IRON.plan_launch(kernel; sizes, grid, integers)
            lengths = fill(IRON.header_layout(design, 1).length, IRON.TILE_BUFFERS)
            lengths[eachindex(sizes)] = prod.(sizes)
            shims = Dict(string(name, c) => c - 1 for name in ("own_in", "shared_in", "out_out") for c in 1:8)
            foreach(r -> shims["row_in$r"] = IRON.row_column(r, design.cols) - 1, 1:4)
            stage = IRON.StageLaunch(1, plan, Dict(a => a for a in eachindex(sizes)), Dict(a => 0 for a in eachindex(sizes)))
            made = IRON.launch_program(design, [stage], lengths, Type[fill(T, IRON.TILE_BUFFERS)...]; stack = 1024, shims)
            sequence = made.runtime.sequence
            # A shim DMA takes every part and how far it steps.
            for op in sequence
                op isa IRON.Transfer && foreach(i -> IRON.transfer_bd(made, op, op.parts[i], op.steps[i]), eachindex(op.parts))
            end
            return design, plan, sequence
        end
        rng, over_rows, in_turn = Xoshiro(5), 0, 0
        for _ in 1:40
            y, z, J, R = rand(rng, 1:6), rand(rng, 1:8), rand(rng, 1:3), rand(rng, (16, 1024))
            (a2, a3, a0), (b2, b3) = rand(rng, ((1, y, -y), (0, 1, 0), (0, 0, 1))), rand(rng, ((0, 1), (1, 1), (2, 3)))
            kernel = IRON.tile_kernel(TileKernels.dealt!, Tuple{I(3), I(2), I(2), typeof(nt.Constant(((a2, a3, a0), (b2, b3), J, R)))})
            sizes = [(64, y, z), (64, a2 * y + a3 * z + a0), (R * (b2 * y + b3 * z), 16J)]
            Y, X, W = (LinearIndices(s) .- 1 for s in sizes)
            design, plan, sequence = program(kernel, sizes, (4, y, z); rows = true, columns = rand(rng, (3, 8)))
            shares = IRON.launch_shares(plan; most = design.cols)
            over_rows, in_turn = over_rows + design.rows, in_turn + any(s -> s.step > 1, shares)
            for share in shares
                points = [(mod1(p, y), cld(p, y)) for p in range(share.base + 1; step = share.step, length = share.rounds)]
                @test moved(sequence, "out_out$(share.column)", 1) == [e for (g, h) in points for e in Y[:, g, h]]
                @test moved(sequence, "shared_in$(share.column)", 3) ==
                    [e for (g, h) in points for j in 1:J for e in W[(1:16) .+ R * (b2 * g + b3 * h - 1), 16j - 15]]
                design.rows || @test moved(sequence, "own_in$(share.column)", 2) == [e for (g, h) in points for e in X[:, a2 * g + a3 * h + a0]]
            end
            # Over rows, the tiles that depend on the first axis only are sent to a row in every round.
            rounds = maximum(share -> share.rounds, shares)
            design.rows && @test all(r -> moved(sequence, "row_in$r", 2) == repeat((16r - 16):(16r - 1), rounds), 1:4)
        end
        @test over_rows > 0 && in_turn > 0
        # A kernel that divides the points moves what the kernel with the axes does, in the same transfers.
        for (G, k, B) in ((2, 3, 4), (1, 4, 3), (3, 2, 5), (4, 2, 1))
            b, dims = (2, 3, 1), (G, k, B)
            sizes = [(64, dims...), (64, k), (16, 1 + sum(b .* (dims .- 1)))]
            constants(xs...) = map(x -> typeof(nt.Constant(x)), xs)
            with_axes = IRON.tile_kernel(TileKernels.by_axes!, Tuple{I(4), I(2), I(2), constants((0, 1, 0), b)...})
            divided = IRON.tile_kernel(TileKernels.by_divisions!, Tuple{I(4), I(2), I(2), constants(G * k, G, b)...})
            transfers(sequence) = [(op.endpoint.fifo.name, op.repeat, op.steps, [(a, p.offset, p.dims) for (a, p) in op.parts]) for op in sequence if op isa IRON.Transfer]
            @test transfers(last(program(divided, sizes, (4, G * k * B)))) == transfers(last(program(with_axes, sizes, (4, dims...))))
        end
        # Results that no transfer moves for all rounds at once: one moves those of up to 64 rounds, each a step further.
        for (points, transfers) in ((9, 1), (515, 2), (2100, 6))
            kernel = IRON.tile_kernel(TileKernels.in_blocks!, Tuple{I(3), I(2), I(2)})
            sizes = [(32, 4, points), (64, 1), (32, points)]
            Y, X, W = (LinearIndices(s) .- 1 for s in sizes)
            design, plan, sequence = program(kernel, sizes, (4, points); rows = true)
            @test design.rows
            shares = IRON.launch_shares(plan; most = design.cols)
            rounds = maximum(share -> share.rounds, shares)
            for share in shares
                own = range(share.base + 1; step = share.step, length = share.rounds)
                @test moved(sequence, "out_out$(share.column)", 1) == [e for p in own for j in 1:2 for r in 1:4 for e in Y[(16j - 15):16j, r, p]]
                @test moved(sequence, "shared_in$(share.column)", 3) == vec(W[[17:32; 1:16], own])
            end
            @test all(r -> moved(sequence, "row_in$r", 2) == repeat((16r - 16):(16r - 1), rounds), 1:4)
            # The last round is alone where only some columns have it.
            @test count(op -> op isa IRON.Transfer && op.endpoint.fifo.name == "out_out1", sequence) == transfers
        end
        # The tile of a bias is less than an object. The elements after it fill that where `w` has them, but not in the last
        # rounds: filler is sent in all of them then, and one transfer moves them.
        let points = 400
            kernel = IRON.tile_kernel(TileKernels.with_bias!, Tuple{I(2), I(2), I(1), typeof(nt.Constant(4points))})
            design, plan, sequence = program(kernel, [(64, points), (64, 1), (80points,)], (4, points); rows = true)
            @test design.rows
            for share in IRON.launch_shares(plan; most = design.cols)
                own = range(share.base; step = share.step, length = share.rounds)
                @test moved(sequence, "shared_in$(share.column)", 3) == [e for p in own for e in [64p .+ (0:63); 64points + 16p .+ (0:15)]]
                sent = [op for op in sequence if op isa IRON.Transfer && op.endpoint.fifo.name == "shared_in$(share.column)"]
                @test [(op.repeat, length(op.parts)) for op in sent] == [(1, 1), (share.rounds, 3)] # the headers first
            end
        end
        # Rounds are joined with nothing on the streams of the rows, and not where a tile is sent again in a round, where the
        # tiles of a row are several transfers or where a round is before the one that it follows. A shim DMA steps by up to
        # 2^20 words of 4 bytes, here from a column of `w` to the next.
        by_places(place, again, tiles; T = Int32) = IRON.tile_kernel(
            TileKernels.by_places!, Tuple{nt.TileArray{T, 3}, nt.TileArray{T, 2}, nt.TileArray{T, 2}, typeof(place), typeof(nt.Constant(again)), typeof(nt.Constant(tiles))},
        )
        apart = (1, 3, 6, 10, 15, 21, 28, 36, 45, 55)
        for (place, again, tiles, T, R, joined) in [
                (identity, 1, (1,), Int32, 16, true), (identity, 1, (), Int32, 16, true), (identity, 2, (1,), Int32, 16, false),
                (identity, 1, apart, Int32, 16, false), (p -> 516 - p, 1, (1,), Int32, 16, false),
                (identity, 1, (1,), Int32, 2^20, true), (identity, 1, (1,), Int32, 2^20 + 16, false),
                (identity, 1, (1,), Int16, 2^21, true), (identity, 1, (1,), Int64, 2^19, true), (identity, 1, (1,), Int64, 2^20, false),
            ]
            points = 515
            design, plan, sequence = program(by_places(place, again, tiles; T), [(32, 4, points), (16 * 55, 4), (R, points)], (4, points); T, rows = true)
            @test design.rows
            @test any(op -> op isa IRON.Transfer && op.endpoint.fifo.name == "shared_in1" && any(>(0), op.steps), sequence) == joined
            shares = IRON.launch_shares(plan; most = design.cols)
            for share in shares
                own = range(share.base + 1; step = share.step, length = share.rounds)
                @test moved(sequence, "shared_in$(share.column)", 3) == [R * (place(p) - 1) + e for p in own for _ in 1:again for e in 0:15]
                @test moved(sequence, "out_out$(share.column)", 1) == [128 * (p - 1) + 32 * (r - 1) + 16 * (j - 1) + e for p in own for j in 1:2 for r in 1:4 for e in 0:15]
            end
            rounds = maximum(share -> share.rounds, shares)
            @test all(r -> moved(sequence, "row_in$r", 2) == [880 * (r - 1) + 16 * (i - 1) + e for _ in 1:rounds for i in tiles for e in 0:15], 1:4)
        end
        # Loops that run a different number of times in every iteration of another.
        for bounds in TileKernels.TRIANGLES, (M, K, points) in ((5, 5, 3), (3, 6, 11), (1, 1, 1)), alone in (false, true), columns in (3, 8)
            kernel = IRON.tile_kernel(TileKernels.triangle!, Tuple{I(2), I(2), I(2), typeof(bounds), typeof(nt.Constant(alone))})
            sizes = [(16M, 4points), (16K, alone ? 4 : 4points), (16M, max(K, M) + 1)]
            if any(i -> !isempty(range(bounds(i, K)...)) && last(bounds(i, K)) > K, 1:M)
                continue
            end
            Y, X, W = (LinearIndices(s) .- 1 for s in sizes)
            design, plan, sequence = program(kernel, sizes, (4, points); rows = true, columns)
            # A design over rows takes four columns.
            @test design.rows == (alone && columns >= 4)
            pairs = [(i, k) for i in 1:M for k in range(bounds(i, K)...)]
            @test all(m -> m.padded == m.dims, plan.mappings)
            shares = IRON.launch_shares(plan; most = design.cols)
            for share in shares
                points = range(share.base + 1; step = share.step, length = share.rounds)
                rows(i) = (16i - 15):16i
                @test moved(sequence, "out_out$(share.column)", 1) == [e for p in points for i in 1:M for r in 1:4 for e in Y[rows(i), 4p - 4 + r]]
                @test moved(sequence, "shared_in$(share.column)", 3) == [e for p in points for (i, k) in pairs for e in W[rows(i), k]]
                design.rows || @test moved(sequence, "own_in$(share.column)", 2) == [e for p in points for (i, k) in pairs for r in 1:4 for e in X[rows(k), alone ? r : 4p - 4 + r]]
            end
            rounds = maximum(share -> share.rounds, shares)
            design.rows && @test all(r -> moved(sequence, "row_in$r", 2) == repeat([e for (i, k) in pairs for e in X[(16k - 15):16k, r]], rounds), 1:4)
        end
        # A channel repeats a transfer 256 times at most, and a tile that is sent in each of more rounds takes
        # a descriptor for every 256. Where these are too many, the rounds are sent one after another.
        for rounds in (1500, 1800, 4100)
            kernel = IRON.tile_kernel(TileKernels.triangle!, Tuple{I(2), I(2), I(2), typeof(first(TileKernels.TRIANGLES)), typeof(nt.Constant(true))})
            design, _, sequence = program(kernel, [(16, 32rounds), (16, 4), (16, 2)], (4, 8rounds); rows = true, columns = 8)
            @test design.rows && all(r -> moved(sequence, "row_in$r", 2) == repeat((16r - 16):(16r - 1), rounds), 1:4)
            @test all(c -> moved(sequence, "shared_in$c", 3) == repeat(0:15, rounds), 1:8)
        end
        kernel = IRON.tile_kernel(TileKernels.pyramid!, Tuple{I(2), I(2), I(2)})
        for K in 2:5
            X, W = LinearIndices((16K, 8)) .- 1, LinearIndices((16K, K)) .- 1
            _, plan, sequence = program(kernel, [(16, 8), (16K, 8), (16K, K)], (8,))
            pairs = [(i, k) for i in 1:K for k in 1:(i - 1)]
            for c in 1:2
                @test moved(sequence, "own_in$c", 2) == [e for (i, k) in pairs for r in 1:4 for e in X[(16k - 15):16k, 4c - 4 + r]]
                @test moved(sequence, "shared_in$c", 3) == [e for (i, k) in pairs for h in k:i for e in W[(16h - 15):16h, k]]
            end
        end
        Int32s = Tuple{I(2), I(2), I(2), Int}
        narrow, boxes = IRON.tile_kernel(TileKernels.narrow_triangle!, Int32s), IRON.tile_kernel(TileKernels.boxes!, Int32s)
        for n in 0:5
            sizes = [(16, 8), (16 * 5, 8), (16 * 5, 5)]
            X, W = LinearIndices(sizes[2]) .- 1, LinearIndices(sizes[3]) .- 1
            rows(i) = (16i - 15):16i
            pairs = [(i, k) for i in 1:n for k in 1:i]
            sequences = [last(program(kernel, sizes, (8,); integers = (n,))) for kernel in (narrow, boxes)]
            for c in 1:2
                @test moved(sequences[1], "own_in$c", 2) == [e for (i, k) in pairs if isodd(i + k) for r in 1:4 for e in X[rows(i), 4c - 4 + r]]
                @test moved(sequences[1], "shared_in$c", 3) == [e for (i, k) in pairs if iseven(i + k) for e in W[rows(k), i]]
                @test moved(sequences[2], "shared_in$c", 3) == [e for i in 1:n for k in 1:2 for h in 1:(i - 1) for e in W[rows(h), k]]
            end
        end
        # A column that loads nothing of its own is sent its header, also where its transfers are almost too many to be queued at once.
        for rounds in 12:15
            _, _, sequence = program(IRON.tile_kernel(TileKernels.shared_backward!, Tuple{I(2), I(2)}), [(16, 32rounds), (16, 8rounds)], (4, 8rounds); rows = false)
            @test all(c -> !isempty(moved(sequence, "own_in$c", IRON.TILE_HEADER_BUFFER)), 1:8)
        end
        # Loops that run a different number of times at every point past the first axis.
        rowed = 0
        for bounds in TileKernels.POINT_BOUNDS, (G, H) in ((3, 2), (2, 5), (1, 1)), once in (false, true), same in (false, true), divided in (false, true)
            K, constants = 6, map(x -> typeof(nt.Constant(x)), (once, same, G, divided))
            grid = divided ? (4, G * H) : (4, G, H)
            kernel = IRON.tile_kernel(TileKernels.lengths_by_point!, Tuple{I(2), I(2), I(2), typeof(bounds), constants...})
            sizes = [(16, 4 * G * H), (16K, 4), (16K, G + H + 2)]
            design, _, sequence = program(kernel, sizes, grid; rows = true)
            # The rows of a design over rows are sent the same tiles for all points, so none that a loop of a point's own loads.
            @test design.rows == once
            rowed += design.rows
            X, W = LinearIndices(sizes[2]) .- 1, LinearIndices(sizes[3]) .- 1
            tile(A, k, j) = A[(16k - 15):16k, j]
            pairs(g, h) = [(i, k) for i in 1:2 for k in UnitRange(bounds(g, h, i, K)...)]
            shares = IRON.launch_shares(IRON.plan_launch(kernel; sizes, grid); most = design.cols)
            design.rows && @test all(r -> moved(sequence, "row_in$r", 2) == repeat(tile(X, 1, r), maximum(share -> share.rounds, shares)), 1:4)
            for share in shares
                points = [(mod1(p, G), cld(p, G)) for p in range(share.base + 1; step = share.step, length = share.rounds)]
                sent(g, h) = [[e for (i, k) in pairs(g, h) for e in tile(W, k, same ? i : g + h + i)]; isodd(g + h) ? tile(W, 1, g) : Int[]]
                @test moved(sequence, "shared_in$(share.column)", 3) == [e for (g, h) in points for e in sent(g, h)]
                once || @test moved(sequence, "own_in$(share.column)", 2) == [e for (g, h) in points for (i, k) in pairs(g, h) for r in 1:4 for e in tile(X, k, r)]
            end
        end
        @test rowed > 0
        # Rounds are joined whichever of the streams, which have equally many parts, does not go on where the last round ends.
        next, back = first(TileKernels.ROUND_PLACES), last(TileKernels.ROUND_PLACES)
        for places in ((next, next, next), (back, next, next), (next, back, next), (next, next, back)), G in (37, 8 * 37)
            kernel = IRON.tile_kernel(TileKernels.placed!, Tuple{I(2), I(2), I(2), typeof(places)})
            _, _, sequence = program(kernel, [(16, 4G), (16, 4G), (16, G)], (4, G); columns = G == 37 ? 1 : 8)
            @test count(op -> op isa IRON.Transfer && endswith(op.endpoint.fifo.name, r"(own_in|shared_in|out_out)1"), sequence) <= 14
        end
        # The columns get to tiles after such a loop at different times, so a design does not send them to a row at once.
        kernel, n, m = IRON.tile_kernel(TileKernels.row_tiles_last!, Tuple{I(2), I(2), I(2), I(2), Int, Int}), 6, 48
        design, plan, sequence = program(kernel, [(16, 40), (16m, 4), (160n, 1), (160n, 1)], (4, 10); integers = (n, m), rows = true)
        @test !design.rows
        for share in IRON.launch_shares(plan; most = 8)
            points = range(share.base + 1; step = share.step, length = share.rounds)
            @test moved(sequence, "own_in$(share.column)", 2) == [e for _ in points for i in 1:m for r in 0:3 for e in (16m * r + 16i - 16):(16m * r + 16i - 1)]
            @test moved(sequence, "shared_in$(share.column)", 3) == moved(sequence, "shared_in$(share.column)", 4) == [e for g in points for e in 0:(16n * g - 1)]
        end
        by_row = IRON.tile_kernel(TileKernels.last_rows!, Int32s)
        for n in (1, 4, 6), G in (3, 10)
            sizes = [(16 * 60, 4G), (16 * 60, 4G), (16 * 60, G)]
            Y, W = LinearIndices(sizes[1]) .- 1, LinearIndices(sizes[3]) .- 1
            _, plan, sequence = program(by_row, sizes, (4, G); integers = (n,))
            for share in IRON.launch_shares(plan; most = 8)
                points = range(share.base + 1; step = share.step, length = share.rounds)
                each = [(p, 16 * (60 - k) .+ (1:16)) for p in points for k in 1:(n * (p - 1))]
                @test moved(sequence, "out_out$(share.column)", 1) == moved(sequence, "own_in$(share.column)", 2) == [e for (p, rows) in each for r in 1:4 for e in Y[rows, 4p - 4 + r]]
                @test moved(sequence, "shared_in$(share.column)", 3) == [e for (p, rows) in each for e in W[rows, p]]
            end
        end
        apart(last) = IRON.plan_launch(IRON.tile_kernel(TileKernels.stored_by_point!, Tuple{I(2), I(2), typeof(nt.Constant(last))}); sizes = [(64, 4), (16, 4)], grid = (4, 2))
        @test apart(3) isa IRON.LaunchPlan
        @test occursin(r"for grid point \(1, [12]\) in iteration [13] of its loop and for grid point \(1, [12]\) in iteration [13]", kernel_error(() -> apart(4)))
        by_axes = IRON.tile_kernel(TileKernels.lengths_by_point!, Tuple{I(2), I(2), I(2), typeof(first(TileKernels.POINT_BOUNDS)), map(x -> typeof(nt.Constant(x)), (true, true, 2, false))...})
        @test occursin("uses axis 3 of the grid", kernel_error(() -> IRON.plan_launch(by_axes; sizes = [(16, 8), (96, 4), (96, 6)], grid = (4, 2))))
        parts = IRON.tile_kernel(TileKernels.parts_of_triangle!, Tuple{I(2), I(2), Int})
        @test IRON.plan_launch(parts; sizes = [(16, 4), (64, 4)], grid = (4,), integers = (6,)) isa IRON.LaunchPlan
        stored(last) = IRON.plan_launch(IRON.tile_kernel(TileKernels.stored_triangle!, Tuple{I(2), I(2), typeof(nt.Constant(last))}); sizes = [(16, 32), (16, 4)], grid = (4,))
        @test stored(3) isa IRON.LaunchPlan
        @test occursin(r"for grid point \(2,\) in iterations \(1, 1\) of its loops and for grid point \(1,\) in iterations \((1, 3|2, 2)\)", kernel_error(() -> stored(4)))
        # The launch that a test on the NPU has for points dealt in turn.
        kernel = IRON.tile_kernel(TileKernels.dealt!, Tuple{I(3), I(2), I(2), typeof(nt.Constant(((1, 3, -3), (1, 2), 4, 1024)))})
        @test IRON.deals_in_turn(IRON.plan_launch(kernel; sizes = [(64, 3, 5), (64, 15), (1024 * 15, 64)], grid = (4, 3, 5)), 8)
        # An axis of one point is no reason to: the tiles are the same for all points.
        kernel = IRON.tile_kernel(TileKernels.dealt!, Tuple{I(3), I(2), I(2), typeof(nt.Constant(((1, 0, 0), (0, 1), 4, 1024)))})
        turned(y, z) = IRON.deals_in_turn(IRON.plan_launch(kernel; sizes = [(64, y, z), (64, y), (1024z, 64)], grid = (4, y, z)), 8)
        @test !turned(15, 1) && turned(1, 15)
    end

    @testset "tiles that a memory tile holds" begin
        product(T, tiles, which = :alone) = IRON.tile_kernel(
            TileKernels.held_product!, Tuple{
                nt.TileArray{T === Int8 ? Int32 : Float32, 2}, nt.TileArray{T, 2}, nt.TileArray{T, 2}, nt.TileArray{T === Int8 ? Int32 : Float32, 2},
                Int, Int, typeof(nt.Constant(tiles)), Val{which},
            }
        )
        plan(kernel, M, K, N, tiles) = IRON.plan_launch(
            kernel; sizes = ((M, N), (M, K), (K, N), (1, N)), grid = (4, cld(M, tiles[1])), integers = (cld(K, tiles[3]), N ÷ (4 * tiles[2])),
        )
        held(kernel) = IRON.most_held([kernel], IRON.kernels_design([kernel]).streams)
        # The design of the kernel of a launch alone, with the tiles its memory tiles hold.
        launch_design(p) = IRON.kernels_design([p.kernel]; held = IRON.launch_held([p.kernel], [p], IRON.TileOptions()))
        # The elements of its buffer that a pattern moves, in order, from 0.
        elements(p) = vec([p.offset + sum((i .- 1) .* reverse(last.(p.dims))) for i in Iterators.product((1:n for n in reverse(first.(p.dims)))...)])
        for T in (Int8, BFloat16), (M, K, N, tiles) in ((64, 256, 128, (32, 16, 32, 128)), (64, 256, 128, (32, 16, 32, 256)), (100, 192, 64, (32, 8, 64, 192)))
            tm, tn, Kp, H = tiles
            kernel = product(T, tiles)
            launched = plan(kernel, M, K, N, tiles)
            design = launch_design(launched)
            @test design.rows && design.held == H ÷ Kp == held(kernel)
            strips = IRON.in_strips(design.streams, IRON.OWN_STREAM)
            @test strips == (T === Int8)
            # A column of the matrix, and a memory tile's order of an object of it.
            fifo = first(IRON.tile_fifos(design).own)
            @test length(IRON.tiletype(fifo)) == H * tn && length(fifo.consumer) == Kp * tn
            sent(object) = vec(collect(fifo.to_stream(object)))
            # What a row is sent in a round is the tiles that its cores load, in
            # the order of the kernel, in runs of `H` rows of `x`.
            stage = IRON.StageLaunch(1, launched, Dict(a => i for (i, a) in enumerate(kernel.arrays)), Dict(a => 0 for a in kernel.arrays))
            x = reshape(0:(K * N - 1), K, N)
            for r in (1, 4)
                context = IRON.StreamContext(design, stage, IRON.OWN_STREAM, IRON.FIRST_ROUND, [M * N, M * K, K * N, N], 0, r)
                parts = IRON.stream_parts(context; round = 0)
                @test all(((b, p),) -> b == 3 && (last(p.dims)[2] == 1 && last(p.dims)[1] % H == 0), parts)
                moved = reduce(vcat, elements(p) for (_, p) in parts)
                arrived = reduce(vcat, sent(collect(object)) for object in Iterators.partition(moved, H * tn))
                tile(p, g) = x[(Kp * (p - 1) + 1):(Kp * p), (tn * (4 * (g - 1) + r - 1) + 1):(tn * (4 * (g - 1) + r))]
                own = strips ? IRON.strip_view((Kp, tn), IRON.OWN_STREAM) : identity
                @test arrived == reduce(vcat, vec(collect(own(tile(p, g)))) for g in 1:(N ÷ (4 * tn)) for p in 1:(K ÷ Kp))
            end
            # The header of a row is where its cores read it, in the first tile.
            words, _ = IRON.header_words(design, [stage])
            bytes = H * tn * sizeof(T) ÷ 4
            for r in 1:4
                start = first(IRON.header_part(design, 1, r)) * sizeof(T) ÷ 4
                object = reinterpret(T, words[(start + 1):(start + bytes)])
                got = reinterpret(Int32, sent(collect(object)))
                @test got[1] == 1 && got[3] == r && got[7:(6 + length(only(design.plans).fields))] == Int32[
                    IRON.launch_value(launched.values, v) for v in only(design.plans).fields
                ]
            end
        end
        # The sizes of a launch may have no whole objects, and a kernel may load
        # other than whole columns of tiles, or more than those of its own: the
        # tiles are then sent as without `hold`, and so where a memory tile has
        # no room for two objects.
        tiles = (32, 16, 32, 128)
        for (K, whole) in ((128, true), (384, true), (160, false), (127, false), (129, false), (132, false), (96, false))
            @test (launch_design(plan(product(Int8, tiles), 64, K, 64, tiles)).held > 1) == whole
        end
        for which in (:shared, :late, :own, :twice)
            @test held(product(BFloat16, tiles, which)) == 1
        end
        @test held(product(Int8, (128, 64, 64, 1024))) == 16 && held(product(Int8, (128, 64, 64, 2048))) == 1
        @test_throws "the `hold` of a load is the rows of whole tiles" product(Int8, (32, 16, 32, 100))
        # A memory tile holds as many tiles in every iteration of the loops around, or one.
        for (last, most) in ((i -> 4, 4), (identity, 1))
            kernel = IRON.tile_kernel(TileKernels.held_triangle!, Tuple{nt.TileArray{Int32, 2}, nt.TileArray{Int8, 2}, nt.TileArray{Int8, 2}, typeof(last)})
            told = sprint(show, MIME("text/plain"), IRON.plan_launch(kernel; sizes = [(32, 256), (32, 128), (128, 64)], grid = (4, 1)))
            @test held(kernel) == most && occursin("up to 4 tiles along loop 2", told) == (most == 1)
        end
        # Kernels of one design hold the same, or none does.
        both(a, b) = IRON.most_held([a, b], IRON.kernels_design([a, b]).streams)
        @test both(product(Int8, tiles), product(Int8, (64, 16, 32, 128))) == 4
        @test both(product(Int8, tiles), product(Int8, (64, 16, 32, 256))) == 1
        @test both(product(Int8, tiles), product(Int8, (64, 16, 32, 0))) == 1
    end

    @testset "kernels that are rejected" begin
        T2 = Tuple{A(2), A(2), typeof(nt.Constant((64, 16)))}
        message = kernel_error(() -> IRON.tile_kernel(TileKernels.squared_index!, T2))
        @test occursin("not a sum of constant multiples", message) && occursin("tile.jl:", message)
        message = kernel_error(() -> IRON.tile_kernel(TileKernels.data_index!, T2))
        @test occursin("tile.jl:", message)
        message = kernel_error(() -> IRON.tile_kernel(TileKernels.up_to_point!, T2))
        @test occursin(r"the loop at \S+tile\.jl:\d+ has loads or stores, and its bounds depend on `nt\.bid\(1\)`.*Run the iterations of the longest of their loops", message)
        @test !occursin("the condition at", message)
        message = kernel_error(() -> IRON.tile_kernel(TileKernels.half_start!, T2))
        @test occursin("a launch cannot tell its iterations", message) && occursin("such as `m:n` or `m:2:n`", message)
        every_other = IRON.plan_launch(IRON.tile_kernel(TileKernels.every_other!, T2); sizes = [(320, 64), (320, 64)], grid = (4,))
        @test all(m -> m.trips == [3], every_other.mappings)
        message = kernel_error(() -> IRON.tile_kernel(TileKernels.counts_down!, T2))
        @test occursin("A loop over a range must count up", message) && endswith(message, "($(@__FILE__):$(TileKernels.DOWN_LINE))")
        message = kernel_error(() -> IRON.tile_kernel(TileKernels.untyped_tile!, T2))
        @test occursin(r"none of its `nt\.store`s is compiled.*The first value without a type.*tile\.jl:\d+", message)
        message = kernel_error(() -> IRON.tile_kernel(TileKernels.checked_index!, T2))
        @test occursin("write `i % Int32` and not `Int32(i)`", message)
        shared = IRON.tile_kernel(TileKernels.shared_store!, T2)
        @test occursin("does not depend on `nt.bid(1)`", kernel_error(() -> IRON.plan_launch(shared; sizes = [(64, 16), (64, 64)], grid = (4,))))

        # Two grid points that store the same element, and tiles outside their arrays.
        planned(f, grid, columns = 640) = kernel_error() do
            kernel = IRON.tile_kernel(f, Tuple{A(2), A(2), typeof(nt.Constant((64, 16)))})
            IRON.plan_launch(kernel; sizes = [(64, columns), (64, 640)], grid, reach = IRON.grid_reach(grid))
        end
        @test occursin(
            "the store at $(@__FILE__):$(TileKernels.SUM_LINE) writes element (1, 33) of an array both for grid point (2, 1) and for grid point (1, 2)",
            planned(TileKernels.sum_store!, (4, 2)),
        )
        @test planned(TileKernels.sum_store!, (4, 1)) == ""
        @test occursin("for grid point (1,) and for grid point (2,)", planned(TileKernels.window_store!, (4,)))
        @test occursin("for grid point (1,) in iteration 2 of its loop and for grid point (2,) in iteration 1", planned(TileKernels.loop_store!, (4,)))
        @test planned(TileKernels.interleaved!, (1000,), 1_600_000) == ""
        @test occursin("(1, 16001) of an array both for grid point", planned(TileKernels.interleaved!, (1001,), 1_600_016))
        # A store can say that grid points store the same values.
        @test occursin("or store with `overlap = true` if both", planned(TileKernels.moved_back!, (4,), 100))
        @test planned(TileKernels.moved_back!, (4,), 128) == planned(TileKernels.moved_groups!, (4,), 100) == ""
        @test occursin("two stores at", planned(TileKernels.one_overlaps!, (4,)))
        # The last tiles of `edge = :overlap` share elements that are the same in both.
        @test planned(TileKernels.overlapping_copy!, (9,), 130) == ""
        # The cores compute four points of a grid of two. Those past its end store what is in the
        # columns of the others, unless all tiles of a point are past those of the one before.
        @test occursin("The grid has 2 points along its first axis, and the four cores", planned(TileKernels.pairs_of_columns!, (2,), 128))
        # A grid of one point with a constant index, and with one that is past the end for the others.
        message = planned(TileKernels.first_column!, (1,), 16)
        @test occursin("for grid point (1,) and for grid point (2,)", message) && occursin("such as `nt.bid(1)` itself", message)
        @test planned(TileKernels.column_copy!, (1,), 16) == ""
        @test planned(TileKernels.pairs_of_columns!, (2,), 32) == ""
        # Tiles past the end are in the padding, as those of a grid with more points than the array has tiles.
        @test planned(TileKernels.past_end!, (1,)) == ""
        # Two grid points share the last tile that `loop_store!` stores, which is an error only within the array.
        @test occursin("(1, 33) of an array", planned(TileKernels.loop_store!, (2,), 40))
        @test planned(TileKernels.loop_store!, (2,), 32) == ""
        # An index that its type does not hold for some grid point.
        @test occursin("is computed as `Int8`, which does not hold its values from 100 to 400", planned(TileKernels.narrow_index!, (4,)))
        @test occursin("the division at $(@__FILE__):$(TileKernels.DIVISION_LINE) is 64 by 0", planned(TileKernels.divides!, (4,)))

        # A view past the end of its tile, which a core does not check: a
        # result padded for another stage has more tiles than are held.
        held = IRON.tile_kernel(TileKernels.held_columns!, Tuple{A(2), typeof(nt.Constant(2))})
        @test IRON.plan_launch(held; sizes = [(32, 32)], grid = (2,)) isa IRON.LaunchPlan
        message = kernel_error(() -> IRON.plan_launch(held; sizes = [(48, 32)], grid = (2,)))
        @test occursin("reaches from element 0 to 767 of a tile of 512", message) && occursin("tile.jl:", message)

        # Tiles that a core has no memory for.
        big = IRON.tile_kernel(TileKernels.rescaled!, Tuple{A(2), A(2), typeof(nt.Constant((1024, 16)))})
        message = kernel_error(() -> IRON.TileDesign([IRON.core_plan(big, IRON.design_streams([big]))]))
        @test occursin("a core of this tile design needs", message) && occursin("Use smaller tiles", message)

        @test occursin("`@tile` calls a stage", kernel_error(() -> @tile TileExamples.layernorm!(1, 2)))
        @test occursin(
            "captures values", kernel_error(
                () -> IRON.kernel_argtype(
                    # A launch takes such a function apart before it asks.
                    let a = 2.0f0
                        x -> a * x
                    end
                )
            )
        )
        @test occursin("is an `NPUArray`", kernel_error(() -> IRON.kernel_argtype(1.5)))
    end

    @testset "what cuTile.jl has and the NPU does not" begin
        T = Tuple{A(2), A(2), typeof(nt.Constant((64, 16)))}
        message(f) = kernel_error(() -> IRON.tile_kernel(f, T))
        @test occursin("`nt.load` and `nt.store` take `index`, `shape`, `tile` and `padding_mode`", message(TileKernels.hinted_load!))
        @test occursin("`padding_mode` is a member of `nt.PaddingMode`", message(TileKernels.padded_load!))
        # The padding of `BFloat16` is given as bits, as it is without BFloat16s.
        for (mode, value) in (:Zero => 0, :Undetermined => 0, :NegZero => -0.0, :Nan => NaN, :PosInf => Inf, :NegInf => -Inf)
            @test IRON.padding_value(BFloat16, mode) === BFloat16(value) && IRON.padding_value(Float32, mode) === Float32(value)
        end
        # `edge` is one of two, takes no padding mode where nothing is
        # padded, and is the same for tiles that belong together.
        edged(edge, mode = nt.PaddingMode.Zero) = IRON.tile_kernel(
            TileKernels.edged!, Tuple{A(2), A(2), Val{edge}, typeof(nt.Constant(mode)), typeof(nt.Constant((64, 16)))},
        )
        @test [a.edge for a in edged(:overlap).accesses] == [[:overlap, :overlap], [:overlap, :overlap]]
        @test first(edged((:pad, :overlap), nt.PaddingMode.NegInf).accesses).edge == [:pad, :overlap]
        @test occursin("takes no `padding_mode`", kernel_error(() -> edged(:overlap, nt.PaddingMode.NegInf)))
        @test occursin("`edge` is `:pad` or `:overlap`", kernel_error(() -> edged(:clamp)))
        @test occursin("`edge` is `:pad` or `:overlap`", kernel_error(() -> edged((:pad,))))
        disagree = kernel_error(() -> edged((:overlap, :pad)))
        @test occursin("`edge = :pad` along dimension 2", disagree) && occursin("for the same index nt.bid(1)", disagree)
        @test occursin("`cbrt` has no method for a tile of Float32", message(TileKernels.cbrt_of_tile!))
        # Named as the rows of the broadcast, not as a load that is out of bounds.
        for rows in (8, 24), in_place in (false, true)
            sizes = Tuple{A(2), A(2), typeof(nt.Constant((rows, 16))), typeof(nt.Constant(in_place))}
            problem = kernel_error(() -> IRON.tile_kernel(TileKernels.plus_first_row!, sizes))
            @test occursin("computes 16 rows at a time: the result has $rows rows", problem) && occursin("tile.jl:", problem)
        end
        I2 = nt.TileArray{Int32, 2}
        nan = typeof(nt.Constant(nt.PaddingMode.Nan))
        problem = kernel_error(() -> IRON.tile_kernel(TileKernels.padded!, Tuple{I2, I2, I2, nan, typeof(nt.Constant((64, 16)))}))
        @test occursin("has the padding mode `Nan`, which is for arrays of floats", problem)
        @test occursin("is reduced over are positive integers, not (0,)", message(TileKernels.sum_over_nothing!))
        @test occursin("`muladd` of tiles takes matrices of `BFloat16`", message(TileKernels.muladd_of_floats!))
        looped = kernel_error(() -> IRON.tile_kernel(TileKernels.muladd_of_floats_in_loop!, Tuple{A(2), A(2), Int, typeof(nt.Constant((16, 16)))}))
        @test occursin("`muladd` of tiles takes matrices of `BFloat16`", looped) && occursin("tile.jl:", looped)
    end

    @testset "a core is not sent what is a constant" begin
        kernel = IRON.tile_kernel(TileKernels.shifted_columns!, Tuple{A(2), A(2), typeof(nt.Constant((64, 4, 1)))})
        @test isempty(IRON.core_plan(kernel, IRON.design_streams([kernel])).fields)
    end

    @testset "functions without `!` leave their arguments" begin
        plan(f, T) = (kernel = IRON.tile_kernel(f, T); IRON.core_plan(kernel, IRON.design_streams([kernel])))
        C = typeof(nt.Constant((32, 16, 64)))
        # A sum whose last argument is not used afterwards is computed in its
        # memory: in a loop that carries it too.
        carried = plan(TileKernels.carried!, Tuple{A(2), A(2), A(2), A(2), C})
        @test isempty(carried.kept) && count(T -> eltype(T) === Float32, carried.scratch) == 1
        heads = plan(TileExamples.attend_heads!, Tuple{A(2), A(2), A(2), Int, typeof(nt.Constant((128, 16, 16, 4, 4112)))})
        @test isempty(heads.kept)
        # One that is used afterwards is copied, whatever the use is.
        kept = plan(TileKernels.kept_copies!, Tuple{A(2), A(2), A(2), A(2), A(2), A(2), A(2), C})
        @test length(kept.kept) == 4
        @test count(==(Tile{Float32, Tuple{32, 16}}), kept.scratch) == 7
        # A loop leaves the tile it starts with as it is: one that is used
        # after the loop is copied for it.
        started = plan(TileKernels.carried_and_kept!, Tuple{A(2), A(2), A(2), C})
        @test length(started.kept) == 1 && count(T -> eltype(T) === Float32, started.scratch) == 2

        # A broadcast that a loop carries is computed in the tile that is
        # carried, or copied there if it reads another part of that tile.
        S = Tuple{A(2), A(2), typeof(nt.Constant((32, 16)))}
        summed = plan(TileKernels.summed!, S)
        @test length(summed.aliases) == 1 && !last(only(values(summed.moved)))
        @test count(T -> eltype(T) === Float32, summed.scratch) == 1
        turns = plan(TileKernels.sums_in_turn!, Tuple{A(2), A(2), A(2), typeof(nt.Constant((32, 16)))})
        @test count(T -> eltype(T) === Float32, turns.scratch) == 2
        @test turns.buffers == Type[Tile{Float32, Tuple{32 * 16}}] && allequal(turns.buffer)
        # The copies of the parts of a kernel one after the other share memory,
        # but not with `base`, which is used to the end, nor with the column
        # that is inserted into one of them.
        @test length(kept.buffers) == 5
        copied = plan(TileKernels.summed_with_column!, S)
        @test isempty(copied.aliases) && last(only(values(copied.moved)))
        @test count(T -> eltype(T) === Float32, copied.scratch) == 2
        # One whose sum of before is used after the new one is made is a
        # tile of its own, copied at the end of an iteration.
        used = plan(TileKernels.summed_and_used!, Tuple{nt.TileArray{Float32, 2}, A(2), typeof(nt.Constant((32, 16)))})
        @test isempty(used.aliases) && last(only(values(used.moved)))
        # Where the sum of before is used by another broadcast, the two are
        # one loop that reads an element before it replaces it: the sum is
        # computed in the tile that is carried after all.
        converted = plan(TileKernels.summed_and_used!, S)
        @test length(converted.aliases) == 1 && !last(only(values(converted.moved)))
        # A loop that exchanges tiles carries the tiles and copies nothing.
        @test isempty(plan(TileKernels.exchanged!, Tuple{A(2), A(2), A(2), typeof(nt.Constant((32, 16)))}).moved)
        both = plan(TileKernels.exchanged_sum!, Tuple{A(2), A(2), A(2), C})
        @test isempty(both.moved) && isempty(both.kept)
        # The sum of `dense_parts!` is such a broadcast.
        parts = plan(TileExamples.dense_parts!, Tuple{A(2), A(2), A(2), A(2), typeof(TileExamples.plus_residual), Int, typeof(nt.Constant((32, 16, 64, 64)))})
        @test isempty(parts.kept) && length(parts.aliases) == 1 && !any(last, values(parts.moved))
    end

    @testset "broadcasts one after the other" begin
        F2 = nt.TileArray{Float32, 2}
        C = typeof(nt.Constant((32, 16)))
        count_of(kernel, kind) = (n = Ref(0); IRON.RegionIR.walk(op -> n[] += string(IRON.RegionIR.kind(kernel.ir, op)) == kind, kernel.ir); n[])
        # Three broadcasts are one loop over the columns with one over the
        # vectors of a column in it, and only the last makes a tile.
        chained = IRON.tile_kernel(TileKernels.chained!, Tuple{F2, F2, F2, F2, Float32, C})
        @test count_of(chained, "scf.for") == 2 && count_of(chained, "nputile.tile") == 1
        # The result may be kept in the memory of an operand of any of them.
        move = only(op for op in IRON.RegionIR.ops(chained.ir, IRON.RegionIR.ROOT) if string(IRON.RegionIR.kind(chained.ir, op)) == "nputile.move")
        @test length(IRON.RegionIR.operands(chained.ir, move)) == 3
        # The point of the grid is no reason for a second loop, wherever it is read.
        spelled(before) = IRON.tile_kernel(TileKernels.chained_bid!, Tuple{F2, F2, typeof(nt.Constant(before))})
        @test count_of(spelled(false), "scf.for") == count_of(spelled(true), "scf.for") == 2
        # A column that is a part of an operand is read in every iteration:
        # the loops stay two.
        column = IRON.tile_kernel(TileKernels.chained_column!, Tuple{F2, F2, C})
        @test count_of(column, "scf.for") == 4 && count_of(column, "nputile.tile") == 2
        # Parts at a step of a tile that no operand of the result's shape is
        # a part of are read in one loop; with such an operand, in two.
        halves(apart) = IRON.tile_kernel(TileKernels.chained_halves!, Tuple{F2, F2, typeof(nt.Constant(apart)), C})
        @test count_of(halves(true), "scf.for") == 2
        @test count_of(halves(false), "scf.for") == 4
        # An insert between two broadcasts follows their loop, and the loop
        # stores into the rows that its results are inserted as: neither a
        # tile for a result nor an insert is left.
        between = IRON.tile_kernel(TileKernels.inserted_between!, Tuple{F2, F2, F2, C})
        @test count_of(between, "scf.for") == 2 && count_of(between, "nputile.insert") == 0 && count_of(between, "nputile.tile") == 1
        # Without the pass, a loop and a tile for every broadcast.
        IRON.FUSE_BROADCASTS[] = false
        try
            apart = IRON.tile_kernel(TileKernels.chained!, Tuple{F2, F2, F2, F2, Float32, C})
            @test count_of(apart, "scf.for") == 6 && count_of(apart, "nputile.tile") == 3
        finally
            IRON.FUSE_BROADCASTS[] = true
        end
        # A broadcast that is inserted is computed where it is inserted.
        columns = IRON.tile_kernel(TileKernels.doubled_columns!, Tuple{F2, F2, C})
        plan = IRON.core_plan(columns, IRON.design_streams([columns]))
        @test !any(values(plan.inserted)) && length(plan.tiles) == 1
    end

    @testset "several vectors in an iteration of a broadcast" begin
        # How often the body of the loop of the broadcast of `f` over tiles of
        # `shape` is in an iteration of a core's code, for each loop of the
        # kernel: the one over the columns, and the one over the vectors of a
        # column in it where a column is more than one.
        function copies(f, shape; T = Float32)
            A = nt.TileArray{T, 2}
            kernel = IRON.tile_kernel(TileKernels.broadcast_of!, Tuple{A, A, A, typeof(nt.Constant(f)), typeof(nt.Constant(shape))})
            loops = IRON.RegionIR.Op[]
            IRON.RegionIR.walk(op -> string(IRON.RegionIR.kind(kernel.ir, op)) == "scf.for" && push!(loops, op), kernel.ir)
            return map(op -> IRON.unrolled_copies(kernel.ir, IRON.lane_loop(kernel.ir, op)), loops)
        end
        relu = TileKernels.relu_sum
        # Four columns, or four vectors of a column where the columns are no multiple.
        @test copies(relu, (16, 32)) == [4]
        @test copies(relu, (64, 8)) == [4, 4]
        @test copies(relu, (64, 1)) == [4]
        @test copies(relu, (64, 16); T = Int8) == [4]
        # Products of `Float32` with one factor that was `BFloat16`, and with none.
        @test copies((a, b) -> BFloat16.(Float32.(a) .* (Float32.(b) .+ 1)), (64, 1); T = BFloat16) == [4]
        @test copies((a, b) -> a .* b, (64, 1)) == [1]
        # Columns that do not fill the last iteration are in a loop of their own, if there are enough.
        @test copies(relu, (16, 9)) == [4]
        @test copies(relu, (16, 6)) == [2]
        @test copies(relu, (16, 7)) == [1]
        # A body with a product of `Float32` is long and stays as it is, unless a `BFloat16` holds one of the factors.
        @test copies((a, b) -> a .* 0.1f0 .+ b, (16, 32)) == [1]
        @test copies(TileKernels.scaled_sum, (16, 32)) == [4]
        # The code of a core has the vectors of four columns in an iteration, and that of the ninth after the loop.
        function sums(shape)
            A = nt.TileArray{Float32, 2}
            kernel = IRON.tile_kernel(TileKernels.unrolled_broadcast_of!, Tuple{A, A, A, typeof(nt.Constant(relu)), typeof(nt.Constant(shape))})
            mlir = generate_mlir(IRON.canonical_program(IRON.kernels_design([kernel])))
            core = first(split(mlir, "aie.end"))
            return count("arith.addf", core)
        end
        @test sums((16, 8)) == 4 && sums((16, 9)) == 5
    end

    @testset "lanes that are widened where they are used" begin
        # Whether a core has a widened tile of `shape`, and the products of its code.
        function made(f, shape = (64, 4))
            A = nt.TileArray{BFloat16, 2}
            kernel = IRON.tile_kernel(TileKernels.broadcast_of!, Tuple{A, A, A, typeof(nt.Constant(f)), typeof(nt.Constant(shape))})
            widened = false
            IRON.RegionIR.walk(kernel.ir) do op
                string(IRON.RegionIR.kind(kernel.ir, op)) == "nputile.tile" || return
                T = IRON.RegionIR.type(kernel.ir, IRON.RegionIR.result(kernel.ir, op))
                widened |= eltype(T) === Float32 && length(T) == prod(shape)
            end
            core = first(split(generate_mlir(IRON.canonical_program(IRON.kernels_design([kernel]))), "aie.end"))
            return widened, count("vector.fma", core)
        end
        # Three multiply-accumulates for the product with the sum, not eight, for a tile of another shape too.
        @test made(TileKernels.by_its_sum) == made(TileKernels.by_its_sum_flat) == (false, 3)
        # A tile of one vector is widened outside of a loop. The sum has tiles of that size too.
        @test last(made(TileKernels.by_its_sum, (16, 1))) == 3
        # A sum is no widened lane.
        @test made(TileKernels.by_its_sum_shifted) == (true, 8)
        # The widened tile stays if the other one is changed before it is used again.
        @test first(made(TileKernels.by_its_sum_changed)) && !first(made(TileKernels.by_its_sum_after))
        # Tiles as arguments of a kernel are an error that says so.
        given = Tuple{nt.Tile{Float32, Tuple{64}}, nt.Tile{BFloat16, Tuple{64}}}
        @test occursin("argument 1 is a", kernel_error(() -> IRON.tile_kernel(TileKernels.widened_into!, given)))
        given = Tuple{nt.TileArray{BFloat16, 2}, nt.Tile{BFloat16, Tuple{64, 1}}}
        @test occursin("argument 2 is a", kernel_error(() -> IRON.tile_kernel(TileKernels.scaled_argument!, given)))
    end

    @testset "the options of a kernel" begin
        for given in (:(copies = 4), :(unroll = 4), :(unroll = flag), :unroll)
            @test_throws "`unroll = ...` with a `Bool`" macroexpand(TileKernels, :(nt.@compiler_options $given))
        end
        @test_throws "is given no option" macroexpand(TileKernels, :(nt.@compiler_options))
        A = nt.TileArray{Float32, 2}
        T = Tuple{A, A, A, typeof(nt.Constant(TileKernels.relu_sum)), typeof(nt.Constant((16, 8)))}
        plain, unrolled, calling = (IRON.tile_kernel(f, T) for f in (TileKernels.broadcast_of!, TileKernels.unrolled_broadcast_of!, TileKernels.calls_unrolled!))
        @test [k.options.unroll for k in (plain, unrolled, calling)] == [false, true, false]
        # The additions in the code of a core: one for each vector of an iteration, for each kernel of the design.
        additions(kernels...) = count("arith.addf", first(split(generate_mlir(IRON.canonical_program(IRON.kernels_design([kernels...]))), "aie.end")))
        @test (additions(plain), additions(unrolled), additions(calling)) == (1, 4, 1)
        @test additions(plain, unrolled) == 5
        # The code of a generated kernel is written by its generator.
        @test IRON.kernel_options(TileKernels.generated_unrolled!, Tuple{A, A}).unroll
        # A kernel with default values for some arguments has them however many it is given.
        S = typeof(nt.Constant((16, 8)))
        for (f, value) in ((TileKernels.defaults_unrolled!, true), (TileKernels.defaults_plain!, false)), given in ((), (S,), (S, typeof(nt.Constant(2.0f0))))
            @test IRON.tile_kernel(f, Tuple{A, A, given...}).options.unroll == value
        end
        # A kernel that is defined again with another value is another one.
        define(value) = @eval TileKernels function optional!(y, x, tiles)
            nt.@compiler_options unroll = $value
            j = nt.bid(1)
            nt.store(y, (1, j), nt.load(x, (1, j), tiles) .* 2.0f0)
            return nothing
        end
        kernels = map((true, true, false)) do value
            define(value)
            @invokelatest IRON.cached_tile_kernel(@invokelatest(getglobal(TileKernels, :optional!)), Tuple{A, A, typeof(nt.Constant((16, 8)))})
        end
        @test [k.options.unroll for k in kernels] == [true, true, false]
        @test kernels[1].id == kernels[2].id != kernels[3].id
    end

    @testset "a broadcast over whole tiles is one loop of a core" begin
        A = nt.TileArray{BFloat16, 2}
        function loops(f, shape, more...)
            kernel = IRON.tile_kernel(f, Tuple{A, A, A, map(typeof ∘ nt.Constant, more)..., typeof(nt.Constant(shape))})
            return count("scf.for", first(split(generate_mlir(IRON.canonical_program(IRON.kernels_design([kernel]))), "aie.end")))
        end
        @test loops(TileKernels.broadcast_of!, (64, 16), TileKernels.relu_sum) == loops(TileKernels.broadcast_of!, (64, 1), TileKernels.relu_sum)
        # `max` of numbers compares their bits, which is by lanes too.
        rectified(a, b) = NNlib.relu.(a .+ b)
        @test loops(TileKernels.broadcast_of!, (64, 16), rectified) == loops(TileKernels.broadcast_of!, (64, 1), rectified)
        # What a column has one element of is read for each column.
        @test loops(TileKernels.row_added!, (64, 16)) == loops(TileKernels.row_added!, (64, 1)) + 1
    end

    @testset "loops over the vectors of whole tiles" begin
        function narrowed(f!)
            types = Tuple{nt.TileArray{BFloat16, 2}, nt.TileArray{Float32, 2}, typeof(nt.Constant(f!)), typeof(nt.Constant((64, 32)))}
            return IRON.tile_kernel(TileKernels.narrowed_by!, types)
        end
        core(f!) = first(split(generate_mlir(IRON.canonical_program(IRON.kernels_design([narrowed(f!)]))), "aie.end"))
        # The number of a vector, of which only its row is used, is counted as the row.
        @test core(TileKernels.vectors_counted!) == core(TileKernels.rows_counted!)
        c, a = zeros(BFloat16, 64, 32), rand(Float32, 64, 32)
        run_kernel(TileKernels.rows_counted!, Tuple{Tile{BFloat16, Tuple{64, 32}}, Tile{Float32, Tuple{64, 32}}}, c, a; pointers = true)
        @test c == BFloat16.(a)
        # Not if it is used for more than the row, does not start at 1, the row is another, or the row is
        # computed from the counter of the loop around it.
        function steps(f!)
            ir, found = narrowed(f!).ir, Int[]
            IRON.RegionIR.walk(op -> (loop = IRON.constant_loop(ir, op)) === nothing || push!(found, loop[3]), ir)
            return found
        end
        @test steps(TileKernels.vectors_counted!) == [1, 16]
        for f! in (TileKernels.diagonal_counted!, TileKernels.from_second!, TileKernels.every_other!, TileKernels.outer_counted!)
            @test steps(f!) == [1, 1]
        end
        # Loops with the rows outside, over fewer columns, or that load through a cursor stay two.
        loops(f!) = count("scf.for", core(f!))
        for f! in (TileKernels.rows_outside!, TileKernels.but_first!, TileKernels.first_vector_repeated!)
            @test loops(f!) == loops(TileKernels.rows_counted!) + 1
        end
    end

    @testset "a number in a broadcast has the lanes of what it is converted to" begin
        # `Float32` bounds of `BFloat16` elements: 32 lanes at a time, and not the 16 of a `Float32`.
        A = nt.TileArray{BFloat16, 2}
        f(a, b) = clamp.(a, -1.005f0, 1.01171875f0) .+ b
        kernel = IRON.tile_kernel(TileKernels.broadcast_of!, Tuple{A, A, A, typeof(nt.Constant(f)), typeof(nt.Constant((64, 1)))})
        core = first(split(generate_mlir(IRON.canonical_program(IRON.kernels_design([kernel]))), "aie.end"))
        @test occursin("vector<32xbf16>", core) && !occursin("vector<16xbf16>", core)
    end

    @testset "parts of narrow tiles at any row" begin
        # A part that starts within a register is read with the lanes of its broadcast, also where
        # those are half a register (`BFloat16` for sums of `Float32`) or two (`Int16` at 64 lanes).
        wide = IRON.tile_kernel(
            TileKernels.rows_apart!, Tuple{nt.TileArray{Float32, 2}, nt.TileArray{BFloat16, 2}, typeof(nt.Constant(TileKernels.wide_sum)), typeof(nt.Constant((32, 4, 64)))},
        )
        @test wide isa IRON.TileKernel
        tripled = IRON.tile_kernel(
            TileKernels.rows_apart!, Tuple{nt.TileArray{Int16, 2}, nt.TileArray{Int16, 2}, typeof(nt.Constant(TileKernels.tripled_sum)), typeof(nt.Constant((64, 4, 128)))},
        )
        @test tripled isa IRON.TileKernel
    end

    @testset "a carried tile that is read through views" begin
        # The first loop is made anew with pointers, and the views in the second are of its result.
        y, x = host_array(BFloat16, 64, 32), host_array(BFloat16, 64, 32)
        kernel = IRON.analyzed(IRON.tile_call(TileKernels.upper_halves!, (y, x, nt.Constant((64, 8))); grid = (4,)))
        ir = generate_mlir(IRON.canonical_program(IRON.kernels_design([kernel])))
        @test occursin(r"\) -> \(?memref<", ir) && occursin("llvm.load", ir)
    end

    @testset "a tile filled with a value that is computed" begin
        # Vectors, also for half a register (16 `BFloat16`) and for one and a half.
        code(T, tiles) = IRON.generate_mlir(
            IRON.canonical_program(
                IRON.TileDesign(
                    [
                        IRON.core_plan(
                            k, IRON.design_streams([k]),
                        ) for k in [IRON.tile_kernel(TileKernels.filled_with!, Tuple{nt.TileArray{T, 2}, nt.TileArray{T, 2}, typeof(nt.Constant(tiles))})]
                    ]
                )
            )
        )
        for (T, tiles) in ((BFloat16, (16, 1)), (BFloat16, (48, 1)), (Int16, (32, 2)), (Float32, (16, 4)), (Int8, (32, 1)))
            text = first(split(code(T, tiles), "aie.end"))
            # The one store of an element is that of the header of the stage.
            @test occursin("broadcast", text) && count("memref.store", text) == 1
        end
        @test count("memref.store", first(split(code(Float32, (4, 1)), "aie.end"))) > 1
    end

    @testset "a kernel none of whose stores has a type" begin
        @test_throws r"none of its `nt.store`s is compiled.*The first value without a type.*is .* at .*tile\.jl:\d+" IRON.tile_kernel(
            TileKernels.plus_unknown!, Tuple{nt.TileArray{Float32, 2}, nt.TileArray{Float32, 2}},
        )
    end

    @testset "code that does not fit a core is built again without unrolled loops" begin
        # What is tried, in its order, for builds that fit from the `fits`-th on.
        function tried(fits, small; unroll = true)
            builds = Tuple{Bool, Bool}[]
            result = try
                IRON.fitting_build(small, unroll) do unrolled, flags
                    push!(builds, (unrolled, !isempty(flags)))
                    length(builds) < fits && throw(IRON.ProgramOverflow("main_core_0_2", 16))
                    :built
                end
            catch e
                e isa IRON.ProgramOverflow ? :overflow : rethrow()
            end
            return result, builds
        end
        @test tried(1, true) == (:built, [(true, false)])
        @test tried(2, false) == (:built, [(true, false), (false, false)])
        @test tried(3, false) == (:overflow, [(true, false), (false, false)])
        @test tried(3, true) == (:built, [(true, false), (false, false), (false, true)])
        @test tried(4, true) == (:overflow, [(true, false), (false, false), (false, true)])
        # A core that is short of stack: the build without unrolled loops, and no flags after it.
        function short(fits, small)
            builds = Bool[]
            result = try
                IRON.fitting_build(small, true) do unrolled, flags
                    push!(builds, unrolled)
                    length(builds) < fits && throw(IRON.StackShortfall(2304, 2112))
                    :built
                end
            catch e
                e isa IRON.StackShortfall ? :short : rethrow()
            end
            return result, builds
        end
        @test short(2, false) == (:built, [true, false]) && short(3, true) == (:short, [true, false])
        # Without unrolled loops to begin with there is no second build of the same code.
        @test tried(2, false; unroll = false) == (:overflow, [(false, false)])
        @test tried(2, true; unroll = false) == (:built, [(false, false), (false, true)])
        # What the options of a launch and of a kernel say reaches the build of a design.
        built(kernels, options) = IRON.fitting_design((design; flags) -> (design.cols, only(design.plans).kernel.options.unroll, flags), kernels, false; rows = false, held = 1, kept = false, options)
        argtypes = Tuple{nt.TileArray{Float32, 2}, nt.TileArray{Float32, 2}, nt.TileArray{Float32, 2}, typeof(nt.Constant(TileKernels.relu_sum)), typeof(nt.Constant((16, 64)))}
        plain, unrolled = (IRON.tile_kernel(f, argtypes) for f in (TileKernels.broadcast_of!, TileKernels.unrolled_broadcast_of!))
        for (columns, kernel) in ((8, unrolled), (4, unrolled), (8, plain))
            design, build = built([kernel], IRON.TileOptions(; columns))
            @test design.cols == columns && build == (columns, kernel === unrolled, String[])
        end
        # The second build is of the code of the kernel without its options.
        attempts = IRON.TileDesign[]
        fits_second(design; flags) = (push!(attempts, design); length(attempts) == 1 ? throw(IRON.ProgramOverflow("main_core_0_2", 16)) : flags)
        design, _ = IRON.fitting_design(fits_second, [unrolled], false; rows = false, held = 1, kept = false, options = IRON.TileOptions())
        code(design) = generate_mlir(IRON.canonical_program(design))
        @test design === last(attempts) && code(design) == code(IRON.kernels_design([plain])) != code(first(attempts))
    end

    @testset "a stack of one bank, or of more for code that needs it" begin
        arguments = (host_array(Float32, 64, 64), host_array(Float32, 64, 64), host_array(Float32, 64, 64), nt.Constant(TileKernels.sixty_kept_sum), nt.Constant((64, 16)))
        stages, arrays = IRON.launched_stages(TileKernels.broadcast_of!, arguments; grid = (4,))
        kernels = [only(stages).kernel]
        design = IRON.kernels_design(kernels)
        bank, most = IRON.bank_stack(design), design.most_stack
        @test bank == 16384 < most
        # The stacks that are tried where the code needs `needed` bytes.
        function tried(needed, error = IRON.StackShortfall)
            stacks = Int[]
            built = try
                IRON.fitting_stack(design) do stack
                    push!(stacks, stack)
                    stack < needed && throw(error(needed, stack))
                    stack
                end
            catch e
                typeof(e)
            end
            return built, stacks
        end
        @test tried(bank) == (bank, [bank]) && tried(bank + 64) == (most, [bank, most])
        @test tried(most + 64) == (IRON.StackShortfall, [bank, most])
        # More stack does not help code that is too long.
        @test tried(most, (needed, stack) -> IRON.ProgramOverflow("main_core_0_2", 16)) == (IRON.ProgramOverflow, [bank])
        # A launch on either build is for the cores as they were built, and so is what is printed of them.
        for stack in (bank, most)
            program = IRON.canonical_program(design; stack)
            shims = Dict{String, Int}(f.name => (i - 1) % 8 for (i, f) in enumerate(IRON.fifos(program)))
            compiled = IRON.CompiledTileDesign(
                design, IRON.CompiledProgram(program, UInt8[], UInt32[]), shims, Dict(IRON.kernel_identity(only(kernels)) => 1), Dict{Any, Any}(), ReentrantLock(),
            )
            @test IRON.design_difference(program, IRON.launch_parts(compiled, [1], stages, arrays).program) === nothing
            printed = sprint(io -> IRON.mlir_call(TileKernels.broadcast_of!, arguments; io, grid = (4,), design = compiled))
            @test occursin("stack_size = $stack", printed)
        end
        report = sprint(io -> nt.report(io, TileKernels.broadcast_of!, arguments...; grid = (4,)))
        @test occursin("and $bank of stack, or $most if its code needs more", report)
    end

    @testset "the transfers of a few iterations of a loop are waited for together" begin
        # The waits of a launch whose cores each move `trips` tiles in a loop: one for each stream
        # and column for three iterations, so that a change which waits for every one is seen.
        on_host(a) = IRON.NPUArray{eltype(a), ndims(a)}(nothing, a)
        tiles = nt.Constant((64, 16))
        function waits(trips, shared)
            y, x, s = on_host(zeros(Int16, 32 * 64, 16trips)), on_host(zeros(Int16, 32 * 64, 16trips)), on_host(zeros(Int16, 64, 16trips))
            sequence = shared ? sprint(io -> IRON.@device_code_sequence io = io grid = (32,) TileKernels.rows_added!(y, x, s, tiles)) :
                sprint(io -> IRON.@device_code_sequence io = io grid = (32,) TileKernels.rows_moved!(y, x, tiles))
            return count("dma_await_task", sequence)
        end
        for shared in (false, true)
            counts = Dict(trips => waits(trips, shared) for trips in (9, 10, 12, 13, 15, 24))
            # Batches of three: the same waits for 10 to 12 iterations and for 13 to 15, and for
            # each batch one wait for every stream of the 8 columns.
            @test counts[9] < counts[10] == counts[12] < counts[13] == counts[15]
            @test counts[12] - counts[9] == counts[15] - counts[12] == 8 * (shared ? 3 : 2)
            @test counts[24] - counts[12] == 4 * (counts[12] - counts[9])
        end
    end

    @testset "tiles in blocks that a loop makes for itself" begin
        A = nt.TileArray{BFloat16, 2}
        kernel = IRON.tile_kernel(TileKernels.scaled_sums!, Tuple{A, A, A, Int})
        @test occursin("aievec.matmul_aie2p_bfp16", generate_mlir(IRON.canonical_program(IRON.kernels_design([kernel]))))
    end

    @testset "infinities as constants of a core" begin
        A = nt.TileArray{Float32, 2}
        kernel = IRON.tile_kernel(TileKernels.infinite!, Tuple{A, A, typeof(nt.Constant(TileKernels.INFINITE))})
        code = generate_mlir(IRON.canonical_program(IRON.kernels_design([kernel])))
        @test occursin("0xFF800000", code) && occursin("0x7F800000", code)
    end

    @testset "positions and orders as cuTile.jl has them" begin
        F, I = nt.TileArray{Float32}, nt.TileArray{Int32, 2}
        code(kernel) = generate_mlir(IRON.canonical_program(IRON.kernels_design([kernel])))
        code(f, T...) = code(IRON.tile_kernel(f, Tuple{T...}))
        constant(x) = typeof(nt.Constant(x))
        # The shape and the index of a load are given in the order of the tile.
        kernel = IRON.tile_kernel(TileKernels.ordered!, Tuple{F{3}, F{4}})
        by_hand = IRON.tile_kernel(TileKernels.ordered_by_hand!, Tuple{F{3}, F{4}})
        @test first(kernel.accesses).shape == [32, 16, 1, 1] && code(kernel) == code(by_hand)
        for (order, shape...) in (((1, 1),), ((0, 1),), ((2, 1, 3),), ((2.0, 1.0),), ((2, 1, 3), (16, 16, 2)))
            x = isempty(shape) ? F{2} : F{3}
            message = kernel_error(() -> code(TileKernels.in_order!, F{2}, x, constant(order), map(constant, shape)...))
            @test occursin(r"`order` is a constant permutation of the dimensions of the array.* at .*\.jl:\d+", message)
        end
        @test occursin("`order` is a constant permutation", kernel_error(() -> code(TileKernels.in_order_known_late!, F{2}, F{2}, Int)))
        @test occursin(
            "has a size for every dimension of the array",
            kernel_error(() -> code(TileKernels.in_order!, F{2}, F{3}, constant((2, 1)), constant((16, 32))))
        )
        @test !isempty(code(TileKernels.counted!, F{2}, F{2}))
        for T in (Int32, UInt32, Int16, UInt16, Int8, UInt8, Float32, BFloat16), n in (32, 20)
            y = nt.TileArray{T, 2}
            @test !isempty(code(TileKernels.counted_as!, y, F{2}, constant(n), Type{T}, constant(2.0), constant(3)))
        end
        for (T, start, step) in ((Int32, 0.5f0, 1), (Int8, 1, 200.0), (Float32, 1, 0.1))
            message = kernel_error(() -> code(TileKernels.counted_as!, F{2}, F{2}, constant(32), Type{T}, constant(start), constant(step)))
            @test occursin(r"`start` and `step` of `nt.arange` are numbers of type `dtype`.* at .*\.jl:\d+", message)
        end
        message = kernel_error(() -> code(TileKernels.counted_as!, F{2}, F{2}, constant(32), Type{Int64}, constant(1), constant(1)))
        @test occursin("the `dtype` of `nt.arange` is an integer type of up to 32 bits", message)
        for T in (Int32, Int16, UInt16, Int8, UInt8)
            @test !isempty(code(TileKernels.plus_position!, nt.TileArray{T, 2}, nt.TileArray{T, 2}))
        end
    end

    @testset "what a kernel says of what a core cannot compile" begin
        A, C = nt.TileArray{Float32, 2}, typeof(nt.Constant((16, 16)))
        code_of(kernel) = first(split(generate_mlir(IRON.canonical_program(IRON.TileDesign([IRON.core_plan(kernel, IRON.design_streams([kernel]))]))), "aie.end"))
        core_code(f) = code_of(IRON.tile_kernel(TileKernels.broadcast_of!, Tuple{A, A, A, typeof(nt.Constant(f)), C}))
        # `t .^ 2`: Julia passes `^` and the exponent in references, which are operands like numbers.
        @test core_code(TileKernels.squared_sum) == core_code(TileKernels.product_sum)
        for kernel in (TileKernels.chosen_type!, TileKernels.carried_type!)
            message = kernel_error(() -> code_of(IRON.tile_kernel(kernel, Tuple{A, A, Int})))
            @test occursin("$(nameof(kernel))` is not of one type but a `Union{Int32, Int64}`", message)
        end
        # Tile counts are `Int32`s, which do not count the elements of a longer dimension.
        longer = IRON.tile_kernel(TileKernels.next_columns!, Tuple{A, A})
        @test occursin("a dimension has at most 2147483647 elements", kernel_error(() -> IRON.plan_launch(longer; sizes = [(16, 24), (16, 2^31)], grid = (1,))))
        # A loop with a step over `Int32`s is one loop over its iterations.
        stepped = IRON.tile_kernel(TileKernels.stepped!, Tuple{nt.TileArray{Int32, 2}, Int}).ir
        loops = Ref(0)
        IRON.RegionIR.walk(op -> loops[] += string(IRON.RegionIR.kind(stepped, op)) == "scf.for", stepped)
        @test loops[] == 1
        # A tile that a branch in a loop makes for the next iteration: the lines of both.
        @test_throws r"the tile made at .*tile\.jl:\d+ is kept for the next iteration of the loop at .*tile\.jl:\d+" code_of(
            IRON.tile_kernel(TileKernels.made_in_branch!, Tuple{A, A, Int, C})
        )
    end

    @testset "divisions of 64-bit integers" begin
        A = nt.TileArray{Int32, 2}
        built(f) = IRON.compiled_tile_design([IRON.tile_kernel(TileKernels.divided_number!, Tuple{A, A, typeof(f)})]; options = IRON.TileOptions(; columns = 1))
        # The core compiler needs a routine that there is not for some, and knows itself for which.
        message = kernel_error(() -> built(n -> (n * n) ÷ 3 % Int32))
        @test occursin(r"a core has no division of 64-bit integers, and one of those at \S+\.jl:\d+, \S+\.jl:\d+ needs it", message)
        # `isodd`, `%` and `rem` need one even for a power of two, which `mod` and `mod1` do not.
        @test occursin("a core has no division of 64-bit integers", kernel_error(() -> built(n -> isodd(n * (n - 5)) % Int32)))
        # That of the end of a loop, which divides by a number of the launch.
        message = kernel_error(() -> IRON.compiled_tile_design([IRON.tile_kernel(TileKernels.divided_bound!, Tuple{A, A, Int, Int})]; options = IRON.TileOptions(; columns = 1)))
        @test occursin("a core has no division of 64-bit integers", message) && occursin("$(@__FILE__):$(TileKernels.BOUND_LINE)", message)
        # Those of grid numbers, which fit 32 bits, are computed in 32 bits.
        @test built(n -> (n - 1) % 7 % Int32 + isodd(n)) isa IRON.CompiledTileDesign
        @test built(n -> cld(n, 4) % Int32) isa IRON.CompiledTileDesign && built(n -> cld(n % Int32, Int32(3))) isa IRON.CompiledTileDesign
    end

    @testset "lanes of a broadcast" begin
        # The lanes of the vectors of the broadcast of `f` over tiles of `T`, all the same but
        # where a function computes 32 lanes in halves, which gives `pick` two numbers.
        function lanes(f, T, shape; O = T, pick = only)
            A = nt.TileArray{T, 2}
            kernel = IRON.tile_kernel(
                TileKernels.broadcast_of!, Tuple{nt.TileArray{O, 2}, A, A, typeof(nt.Constant(f)), typeof(nt.Constant(shape))}
            )
            found = Int[]
            IRON.RegionIR.walk(kernel.ir) do op
                for result in IRON.RegionIR.results(kernel.ir, op)
                    V = IRON.RegionIR.type(kernel.ir, result)
                    V isa DataType && V <: IRON.Vec && push!(found, IRON.lanes(V))
                end
            end
            return pick(unique(found))
        end
        # As many as fill a vector register with the widest element type.
        @test lanes(TileKernels.relu_sum, Int8, (64, 16)) == 64
        @test lanes(TileKernels.relu_sum, Int16, (64, 16)) == 32
        @test lanes(TileKernels.relu_sum, BFloat16, (64, 16)) == 32
        @test lanes(TileKernels.exp_quotient, BFloat16, (64, 16); pick = maximum) == 32
        @test lanes(TileKernels.relu_sum, Float32, (64, 16)) == 16
        @test lanes(TileKernels.relu_sum, Int32, (64, 16)) == 16
        @test lanes(TileKernels.difference, Int16, (32, 16)) == 32
        # Not more than the rows of the tile are a multiple of.
        @test lanes(TileKernels.relu_sum, Int8, (32, 16)) == 32
        @test lanes(TileKernels.relu_sum, Int8, (48, 16)) == 16
        @test lanes(TileKernels.relu_sum, BFloat16, (16, 16)) == 16
        # The result counts too.
        @test lanes(TileKernels.narrowed_sum, Int32, (64, 16); O = Int8) == 16
        # A function with a method for 16 lanes only is applied to 16.
        @test lanes(TileKernels.doubled16, Int8, (64, 16)) == 16
    end

    @testset "reductions, searches and transposes" begin
        compiled(f, types...; tiles = (32, 16)) = IRON.tile_kernel(f, Tuple{map(T -> nt.TileArray{T, 2}, types)..., typeof(nt.Constant(tiles))})
        for T in (Float32, Int32)
            # The sum of a whole tile is a number, which a broadcast takes.
            @test compiled(TileKernels.reduced!, T, T) isa IRON.TileKernel
            @test compiled(TileKernels.largest_of_columns!, Int32, T, T) isa IRON.TileKernel
            @test compiled(TileKernels.smallest_of_rows!, Int32, T, T) isa IRON.TileKernel
            @test compiled(TileKernels.classes!, Int32, T) isa IRON.TileKernel
            @test compiled(TileKernels.fast_of_columns!, Int32, T, T) isa IRON.TileKernel
            @test compiled(TileKernels.fast_of_rows!, Int32, T, T) isa IRON.TileKernel
            @test compiled(TileKernels.transposed!, T, T) isa IRON.TileKernel
        end
        @test compiled(TileKernels.sum_of_all!, BFloat16, BFloat16) isa IRON.TileKernel
        @test compiled(TileKernels.sum_of_narrow!, BFloat16, BFloat16) isa IRON.TileKernel
        # How a tile is reduced. Every other row of the pooling of a convolution is whole vectors away, and
        # every other position is a shuffle.
        steps(T, shape, dims) = nt.reduction_steps(T, shape, dims)
        @test steps(Float32, (2, 16, 2, 4, 3), (1, 3)) == ([(:slabs, 32, 2, 12, 16), (:pairs, 1, 2, 192, 16)], (1, 16, 1, 4, 3))
        # A column of whole registers is folded to one first, and that in halves.
        @test steps(Int32, (48, 4), 1) == ([(:slabs, 16, 3, 4, 16); [(:pairs, 1, K, 4, 16) for K in (16, 8, 4, 2)]], (1, 4))
        # Pieces of four elements, and vectors of half a register of `BFloat16`.
        @test steps(Int16, (4, 8, 2), 2) == ([(:pairs, 4, K, 2, 32) for K in (8, 4, 2)], (4, 1, 2))
        @test steps(BFloat16, (16, 6), 2) == ([(:slabs, 16, 6, 1, 16)], (16, 1))
        # An odd number of neighbors, and a tile that is no whole registers, go an element at a time.
        @test steps(Float32, (6, 16), 1) == ([(:pairs, 1, 6, 16, 16), (:elements, 1, 3, 16, 16)], (1, 16))
        @test steps(Int8, (12, 4), 2) == ([(:elements, 12, 4, 1, 64)], (12, 1))
        # Pieces of which a few are whole registers: three registers have the largest of four pairs, and half a register what is left.
        @test steps(BFloat16, (2, 12, 2, 8), (1, 3)) == ([(:gathered, 24, 2, 8, 32), (:pairs, 1, 2, 96, 32)], (1, 12, 1, 8))
        @test steps(BFloat16, (24, 2, 6), 2) == ([(:gathered, 24, 2, 6, 32)], (24, 1, 6))
        # A dimension that is named twice, has one element or is none of the tile's.
        @test steps(Float32, (32, 16, 1), (4, 3, 2, 2)) == ([(:slabs, 32, 16, 1, 16)], (32, 1, 1))
        reduced(T, shape, dims) = IRON.tile_kernel(
            TileKernels.reductions!, Tuple{
                ntuple(_ -> nt.TileArray{T, 2}, 4)..., typeof(nt.Constant(shape)), typeof(nt.Constant(dims)),
                typeof(nt.Constant(prod(shape))), typeof(nt.Constant(prod(steps(T, shape, dims)[2]))),
            },
        )
        for T in (Float32, BFloat16, Int32, Int16, UInt16, Int8, UInt8)
            @test reduced(T, (2, 32, 2, 4), (1, 3)) isa IRON.TileKernel
            @test reduced(T, (6, 16), 1) isa IRON.TileKernel
            # Three quarters of a register of 32 bits a lane: what is stored last is a quarter.
            @test reduced(T, (12, 16), 2) isa IRON.TileKernel
            # A dimension of one element, or that the tile does not have: nothing is reduced.
            @test reduced(T, (16, 1), 2) isa IRON.TileKernel && reduced(T, (1, 7), 1) isa IRON.TileKernel
            @test reduced(T, (16, 4), 3) isa IRON.TileKernel
        end
        # Elements of 32 bits in multiples of 16 are transposed in blocks, other sizes that are powers of two,
        # and two rows or columns, in rounds of two shuffles over the tile, the rest an element at a time.
        shuffles(T, tiles) = (kernel = compiled(TileKernels.transposed!, T, T; tiles); n = Ref(0); IRON.RegionIR.walk(op -> n[] += IRON.called(kernel.ir, op) === IRON.vshuffled, kernel.ir); n[])
        @test shuffles(Float32, (16, 16)) == 64 && shuffles(Float32, (48, 16)) == 64 && shuffles(Float32, (64, 4)) == 4 && shuffles(Float32, (24, 16)) == 0
        @test shuffles(Int8, (64, 64)) == 12 && shuffles(Int8, (64, 8)) == 6 && shuffles(BFloat16, (16, 16)) == 8
        @test shuffles(BFloat16, (2, 96)) == 2 && shuffles(BFloat16, (96, 2)) == 2 && shuffles(BFloat16, (24, 16)) == 0
        @test shuffles(Int8, (32, 16)) == 8 && shuffles(Int8, (24, 16)) == 0
        @test compiled(TileKernels.permuted!, Float32, Float32) isa IRON.TileKernel
        # The index of an element is an `Int32` for each column or row.
        classes = compiled(TileKernels.classes!, Int32, Float32)
        @test [(a.kind, a.arg, a.shape) for a in classes.accesses] == [(:load, 2, [32, 16]), (:store, 1, [1, 16])]
        rows = compiled(TileKernels.smallest_of_rows!, Int32, Float32, Float32)
        @test [(a.kind, a.arg, a.shape) for a in rows.accesses] == [(:load, 3, [32, 16]), (:store, 1, [32, 1]), (:store, 2, [32, 1])]
        @test occursin("convert a tile of another type first", kernel_error(() -> compiled(TileKernels.search_of_narrow!, Int32, BFloat16)))
        @test occursin("whose rows are a multiple of 16", kernel_error(() -> compiled(TileKernels.search_of_narrow!, Int32, Float32; tiles = (24, 16))))
    end

    @testset "a tile that a loop makes anew" begin
        # The loop has no tile of before to start with, and is given one of its own.
        ir = IRON.tile_kernel_ir(TileKernels.made_anew!, Tuple{nt.TileArray{Float32, 2}, A(2), A(2), Int, typeof(nt.Constant((32, 16)))})
        starts = Any[]
        IRON.RegionIR.walk(op -> string(IRON.RegionIR.kind(ir, op)) == "scf.for" && append!(starts, IRON.RegionIR.operands(ir, op, :init)), ir)
        @test !isempty(starts) && !any(o -> o isa IRON.RegionIR.Absent, starts)
    end

    @testset "a tile that `ifelse` picks" begin
        # It may be either, so neither object is given back before the last use of what is picked.
        picked = IRON.tile_kernel(TileKernels.picked!, Tuple{A(2), A(2), A(2), Int, typeof(nt.Constant((32, 16)))})
        core = IRON.core_plan(picked, IRON.design_streams([picked]))
        @test length(core.loads) == 2 && all(l -> l.hold > 0, values(core.loads)) && allunique(core.buffer)
    end

    @testset "shapes of tiles that do not fit" begin
        # An error, as tiles of other sizes would be read or written past their end.
        for (problem, f) in (
                ("tiles of (16, 4), (32, 2) do not broadcast to one shape", t -> t .+ reshape(t, 32, 2)),
                ("a broadcast that gives a tile of (32, 2) is stored in one of (16, 4)", t -> (zeros(Float32, 16, 4) .= reshape(t, 32, 2) .+ 1)),
                ("`copyto!` of a tile of 64 elements to one of 32", t -> copyto!(zeros(Float32, 16, 2), t)),
                ("a tile of (16, 4) has 64 elements, and one of (5, 5) has 25", t -> reshape(t, 5, 5)),
            )
            A = nt.TileArray{Float32, 2}
            message = kernel_error(() -> IRON.tile_kernel(TileKernels.applied!, Tuple{A, A, typeof(nt.Constant(f)), typeof(nt.Constant((16, 4)))}))
            @test occursin(problem, message) && occursin(r" at .*tile\.jl:\d+$", message)
        end
    end

    @testset "rows of a tile that are inserted" begin
        # Rows are copied in the longest vectors that both tiles are multiples of, from 16 bytes on, others an element at a time.
        lanes(T, rows, blocks) = IRON.part_lanes(nt.Tile{T, Tuple{rows * blocks, 16}}, nt.Tile{T, Tuple{rows, 16}})
        @test lanes(Float32, 32, 2) == 16 && lanes(Int8, 64, 2) == 64 && lanes(BFloat16, 48, 3) == 16
        @test lanes(Float32, 24, 2) == 8 && lanes(BFloat16, 24, 6) == 8 && lanes(Int8, 48, 2) == 16 && lanes(Float32, 4, 8) == 4
        @test lanes(BFloat16, 12, 8) == 1 && lanes(Int8, 8, 8) == 1
        # The first rows are put into the registers of the tile, however many there are.
        into(T, rows, of) = IRON.part_lanes(nt.Tile{T, Tuple{of, 16}}, nt.Tile{T, Tuple{rows, 16}}; at_top = true)
        @test into(BFloat16, 28, 32) == 0 && into(BFloat16, 24, 32) == 8 && into(BFloat16, 12, 16) == 1
        @test IRON.tile_kernel(TileKernels.inserted_rows!, Tuple{nt.TileArray{Float32, 2}, nt.TileArray{Float32, 2}, typeof(nt.Constant((24, 16)))}) isa IRON.TileKernel
    end

    @testset "parts of a tile at a step" begin
        calls(kernel, f) = (n = Ref(0); IRON.RegionIR.walk(op -> n[] += IRON.called(kernel.ir, op) === f, kernel.ir); n[])
        count_of(kernel, kind) = (n = Ref(0); IRON.RegionIR.walk(op -> n[] += string(IRON.RegionIR.kind(kernel.ir, op)) == kind, kernel.ir); n[])
        compiled(f, T, tiles; O = T) = IRON.tile_kernel(f, Tuple{nt.TileArray{O, 2}, nt.TileArray{T, 2}, typeof(nt.Constant(tiles))})
        # Rows a row apart start between the vectors of the tile: two of its
        # vectors are loaded for each use, and their lanes shifted. The first
        # part starts with a vector.
        stencil = compiled(TileKernels.stencil!, Float32, (64, 16, 16))
        @test calls(stencil, IRON.vwindow) == 3 && count_of(stencil, "nputile.extract") == 0
        @test count_of(stencil, "scf.for") == 2
        # The first row may be computed, from the counter of a loop and from the grid. A launch
        # checks that the parts lie within their tile.
        moving = compiled(TileKernels.moving_rows!, Float32, (32, 16, 16))
        sized = (; sizes = [(32, 128), (48, 16)], grid = (8,))
        @test IRON.plan_launch(moving; sized...) isa IRON.LaunchPlan
        @test occursin("of a tile of 48 in this launch", kernel_error(() -> IRON.plan_launch(moving; sizes = [(32, 256), (48, 16)], grid = (16,))))
        @test occursin("the start in dimension 1 of the part of a tile", kernel_error(() -> compiled(TileKernels.rows_from_memory!, Float32, (32, 16, 16))))
        # As many rows at a time as fill a register, of the tile and of the result.
        function lanes_of(kernel)
            found = Int[]
            IRON.RegionIR.walk(kernel.ir) do op
                for result in IRON.RegionIR.results(kernel.ir, op)
                    V = IRON.RegionIR.type(kernel.ir, result)
                    V isa DataType && V <: IRON.Vec && push!(found, IRON.lanes(V))
                end
            end
            return only(unique(found))
        end
        @test lanes_of(compiled(TileKernels.larger_below!, Int8, (64, 16, 64))) == 64
        @test lanes_of(compiled(TileKernels.larger_below!, BFloat16, (64, 16, 32))) == 32
        @test lanes_of(compiled(TileKernels.larger_below!, Float32, (64, 16, 16))) == 16
        # Parts a column apart start with a vector: nothing is shifted.
        columns = compiled(TileKernels.three_columns!, Float32, (32, 16))
        @test calls(columns, IRON.vwindow) == 0 && count_of(columns, "scf.for") == 2
        @test IRON.tile_kernel(TileKernels.moving_columns!, Tuple{nt.TileArray{Float32, 2}, nt.TileArray{Float32, 2}, typeof(nt.Constant((32, 16)))}) isa IRON.TileKernel
        # The rows of the tile are a multiple of what is read at a time.
        @test occursin("the rows of the tile are a multiple of that", kernel_error(() -> compiled(TileKernels.larger_below!, Float32, (64, 16, 8))))
        # A part of narrow elements between vectors, read half a register at a time, and a quarter.
        half = compiled(TileKernels.larger_below!, Int8, (32, 16, 32))
        @test calls(half, IRON.vjoined) == 1 && calls(half, IRON.vwindow) == 1 && calls(half, IRON.vhalf) == 1
        quarter = compiled(TileKernels.larger_below!, Int8, (16, 16, 32))
        @test calls(quarter, IRON.vjoined) == 2 && calls(quarter, IRON.vwindow) == 1 && calls(quarter, IRON.vhalf) == 2
        @test occursin("has the elements 18 to 81 of dimension 1, which has 80", kernel_error(() -> compiled(TileKernels.rows_past_the_end!, Float32, (64, 16, 16))))
        # Broadcasts of parts that are inserted into a tile are computed there: the core keeps
        # no tile for a part, and here none at all, as the new tile is what is stored.
        kept() = (
            beside = IRON.tile_kernel(TileKernels.rows_beside!, Tuple{nt.TileArray{BFloat16, 2}, nt.TileArray{BFloat16, 2}, typeof(nt.Constant((64, 32)))});
            length(IRON.core_pool([IRON.core_plan(beside, IRON.design_streams([beside]))]))
        )
        @test kept() == 0
        # What is no broadcast takes a copy of the part, as `identity.(part)` is one.
        for kernel in (TileKernels.stored_part!, TileKernels.summed_part!, TileKernels.reshaped_part!)
            @test compiled(kernel, Float32, (64, 16, 16)) !== nothing
        end
    end

    @testset "parts whose rows are no whole vectors" begin
        B2 = nt.TileArray{BFloat16, 2}
        sizes(shape, size) = (nt.Constant((6, 3)), nt.Constant(shape), nt.Constant(size))
        # An element at a time or a register at a time, by the number of rows, of columns and of rows of the tile.
        for (shape, size, quick) in (((24, 8), (32, 12), true), ((12, 8), (32, 12), true), ((24, 6), (32, 12), true), ((24, 1), (32, 12), true), ((20, 4), (32, 12), true), ((20, 3), (32, 12), false), ((7, 6), (32, 12), false), ((7, 8), (32, 12), true), ((13, 8), (32, 12), true), ((8, 4), (16, 12), true), ((7, 6), (16, 12), false))
            kernel = IRON.tile_kernel(TileKernels.dense_part!, Tuple{B2, B2, B2, map(typeof, sizes(shape, size))...})
            shifts = Ref(0)
            IRON.RegionIR.walk(op -> (IRON.called(kernel.ir, op) === IRON.vwindow && (shifts[] += 1); nothing), kernel.ir)
            @test (shifts[] > 0) == quick
        end
    end

    @testset "tiles of more than two dimensions" begin
        T4, T2 = nt.TileArray{BFloat16, 4}, nt.TileArray{BFloat16, 2}
        compiled(f, types...) = IRON.tile_kernel(f, Tuple{types...})
        # Parts of an image and of a tile of five dimensions are stored where they belong, and so
        # are rows of results: a core keeps no tile for them, or only that of the results.
        kept(kernel) = length(IRON.core_pool([IRON.core_plan(kernel, IRON.design_streams([kernel]))]))
        @test kept(compiled(TileKernels.patches_of_images!, T4, T4, typeof(nt.Constant((32, 4, 2))))) == 0
        @test kept(compiled(TileKernels.two_halves!, T4, T4)) == 0
        @test kept(compiled(TileKernels.joined_rows!, T4, T4, T2, typeof(nt.Constant((16, 4, 3))))) == 0
        point = compiled(TileKernels.columns_of_a_point!, T4, T4, typeof(nt.Constant(4)))
        @test kept(point) == 0 && kept(compiled(TileKernels.next_columns!, nt.TileArray{Float32, 2}, nt.TileArray{Float32, 2})) == 0
        plan(n) = IRON.plan_launch(point; sizes = [(16, 16, 6, n), (16, 4, 6, n)], grid = (n,))
        @test plan(4) isa IRON.LaunchPlan && occursin("in this launch", kernel_error(() -> plan(5)))
        # The cores compute four points for a grid of two. What they store at those past the end has
        # to be in the tile, and the rows that they only read do not.
        four(kernel, sizes) = IRON.plan_launch(kernel; sizes, grid = (2,), reach = IRON.grid_reach((2,)))
        rows_of_a_point = compiled(TileKernels.rows_of_a_point!, T2, T2)
        @test four(rows_of_a_point, [(32, 8), (64, 4)]) isa IRON.LaunchPlan
        columns_of_two = compiled(TileKernels.columns_of_a_point!, T4, T4, typeof(nt.Constant(2)))
        @test occursin("in this launch", kernel_error(() -> four(columns_of_two, [(16, 8, 6, 2), (16, 4, 6, 2)])))
        # The cache of designs goes by the code, whose addresses have several terms here.
        images = [compiled(TileKernels.patches_of_images!, T4, T4, typeof(nt.Constant((32, 4, 2)))) for _ in 1:3]
        @test allequal(generate_mlir(IRON.canonical_program(IRON.TileDesign([IRON.core_plan(k, IRON.design_streams([k]))]))) for k in images)
        size_of(T, S, rows...) = IRON.part_matrix(nt.Tile{Int32, Tuple{T...}}, nt.Tile{Int32, Tuple{S...}}, rows...)
        @test size_of((8, 2, 3), (8, 4, 3)) == (; size = (16, 3), stride = 32)
        @test size_of((8, 2, 3), (8, 4, 3), 8) === nothing
        @test size_of((8, 2), (16, 2, 5), 8) == (; size = (8, 2), stride = 16)
        @test size_of((8, 2, 3), (16, 4, 3)) === nothing
        # A part lies within each dimension of its tile, not only within its memory.
        for (first, elements) in ((4, "4 to 5"), (0, "0 to 1"))
            problem = kernel_error(() -> compiled(TileKernels.columns_past_the_end!, T4, T4, typeof(nt.Constant(first))))
            @test occursin("has the elements $elements of dimension 2, which has 4", problem)
        end
        counted = compiled(TileKernels.counted_columns!, T4, T4)
        planned(n) = IRON.plan_launch(counted; sizes = [(32, 2, 1, n), (32, 4, 3, 1)], grid = (n,))
        @test planned(3) isa IRON.LaunchPlan && occursin("of a tile of 4 in this launch", kernel_error(() -> planned(4)))
        @test occursin("columns at one distance", kernel_error(() -> compiled(TileKernels.scattered_part!, T4, T4)))
        @test occursin("columns that follow each other", kernel_error(() -> compiled(TileKernels.scattered_columns!, T4, T4)))
        @test occursin("`reshape` them", kernel_error(() -> compiled(TileKernels.repeated_in_the_middle!, T4, T4)))
    end

    @testset "fills that nothing reads" begin
        T2 = nt.TileArray{Float32, 2}
        function fills(f, types...)
            ir, found = IRON.tile_kernel(f, Tuple{types...}).ir, 0
            IRON.RegionIR.walk(ir) do op
                filled = string(IRON.RegionIR.kind(ir, op)) == "nputile.tile" && !isempty(IRON.RegionIR.operands(ir, op, :fill))
                filled && (found += 1)
            end
            return found
        end
        # The tile of 99s is a fill that stays.
        fills_of(how) = fills(TileKernels.filled!, T2, T2, T2, typeof(nt.Constant((16, 8))), typeof(nt.Constant(7.0f0)), typeof(nt.Constant(Val(how)))) - 1
        @test all(how -> fills_of(how) == 0, (:all, :nested, :overlapping))
        @test all(how -> fills_of(how) == 1, (:last_column, :last_pass, :read))
        @test fills_of(:one_element) == 2       # a number is put there as a tile of one element
        @test fills(TileKernels.filled_up_to!, T2, T2, Int, typeof(nt.Constant((16, 8)))) == 1
        # A tile of more dimensions than the parts that are inserted.
        T4 = nt.TileArray{BFloat16, 4}
        @test fills(TileKernels.patches_of_images!, T4, T4, typeof(nt.Constant((32, 4, 2)))) == 0
    end

    @testset "loops that start at an argument" begin
        I2 = nt.TileArray{Int32, 2}
        kernel = IRON.tile_kernel(TileKernels.sum_from!, Tuple{I2, I2, Int, Int, Int, typeof(nt.Constant((32, 4)))})
        planned(integers...) = IRON.plan_launch(kernel; sizes = [(96, 16), (32, 32)], grid = (4,), integers)
        trips(plan) = [plan.trips[l] for l in sort!(collect(keys(plan.trips)))]
        @test trips(planned(2, 5, 3)) == [4, 2, 3]
        @test trips(planned(3, 7, 8)) == [5, 3, 8]
        @test isempty(trips(planned(4, 3, 0)))        # none of the loops runs
        @test trips(planned(4, 1, 1)) == [1]
        @test occursin("counts to `typemax(Int)`", kernel_error(() -> planned(4, typemax(Int), 1)))
    end

    @testset "masks that are not kept" begin
        F2, tiles = nt.TileArray{Float32, 2}, typeof(nt.Constant((32, 16)))
        function kept(f, types...)
            kernel = IRON.tile_kernel(f, Tuple{types...})
            return count(T -> eltype(T) === Bool, IRON.core_plan(kernel, IRON.design_streams([kernel])).scratch)
        end
        @test kept(TileKernels.combined_masks!, F2, F2, F2, tiles) == 0
        for padded in (true, false), causal in (true, false)
            @test kept(TileKernels.masked_scores!, F2, F2, Int, tiles, typeof(nt.Constant(padded)), typeof(nt.Constant(causal))) == 0
        end
        @test kept(TileKernels.kept_masks!, F2, F2, F2, tiles) == 3
    end

    @testset "masks in memory" begin
        # Bytes, of the host too: tiles of any size, among tiles of every type.
        function in_memory(f, types...)
            kernel = IRON.tile_kernel(f, Tuple{types...})
            return Set(m[1] for m in eachmatch(r"memref<[0-9x]*x(\w+)>", string(IRON.generate_mlir(IRON.canonical_program(IRON.kernels_design([kernel]))))))
        end
        M2 = nt.TileArray{Bool, 2}
        for (T, name) in ((Float32, "f32"), (BFloat16, "bf16"), (Int16, "i16"), (Int8, "i8"), (UInt8, "i8")), tiles in ((64, 2), (48, 4))
            A2 = nt.TileArray{T, 2}
            @test in_memory(TileKernels.host_masks!, M2, A2, A2, M2, typeof(nt.Constant(tiles))) ⊆ Set((name, "i8", "i32"))
        end
        B2, I2 = A(2), nt.TileArray{Int8, 2}
        @test in_memory(TileKernels.host_masks!, M2, I2, I2, M2, typeof(nt.Constant((16, 1)))) ⊆ Set(("i8", "i32"))
        @test !("i1" in in_memory(TileKernels.changed_mask!, B2, B2, Int, Int, typeof(nt.Constant((32, 2)))))
    end

    @testset "products of parts of tiles" begin
        plan(f, T) = (kernel = IRON.tile_kernel(f, T); IRON.core_plan(kernel, IRON.design_streams([kernel])))
        B2 = nt.TileArray{BFloat16, 2}
        C = typeof(nt.Constant((32, 16, 64)))
        ir(p) = p.kernel.ir
        kind(p, op) = IRON.RegionIR.kind(ir(p), op)
        # Parts: the first `U` columns of the weights and rows of `x` are read
        # where they are, and the product is added to a part of the sums
        # where it is, which is inserted with nothing copied.
        part = plan(TileKernels.part_products!, Tuple{B2, B2, B2, typeof(nt.Constant(48)), C})
        @test count(T -> eltype(T) === Float32, part.scratch) == 1
        @test isempty(part.kept) && length(part.inserted) == 1 && !any(values(part.inserted))
        found = String[]
        IRON.RegionIR.walk(ir(part)) do op
            kind(part, op) == IRON.k"nputile.extract" && push!(found, IRON.contiguous_part(ir(part), op) ? "part" : "rows")
            kind(part, op) == IRON.k"nputile.mac" && push!(found, "mac")
            kind(part, op) == IRON.k"nputile.insert" && push!(found, "insert")
        end
        @test found == ["part", "rows", "part", "mac", "insert", "part"]
        # A view that is not contiguous is an operand of a product only.
        message = kernel_error(() -> plan(TileKernels.part_stored!, Tuple{B2, B2, C}))
        @test occursin("the second factor of `muladd` only", message)
        # Inserts into a tile that nothing uses afterwards are in its memory,
        # with their parts copied there; one into a tile that is used
        # afterwards is a copy of it.
        quadrants = plan(TileKernels.quadrants!, Tuple{B2, B2})
        @test isempty(quadrants.kept) && length(quadrants.inserted) == 6 && all(values(quadrants.inserted))
        kept = plan(TileKernels.kept_insert!, Tuple{B2, B2, B2})
        @test length(kept.kept) == 1 && kind(kept, only(keys(kept.kept))) == IRON.k"nputile.insert"
        # Beyond cuTile.jl, a part may be at a computed index, which a launch
        # checks to lie within its tile. A part is a tile of its own.
        computed = IRON.tile_kernel(TileKernels.computed_extract!, Tuple{B2, B2})
        @test length(computed.views) == 1
        @test IRON.plan_launch(computed; sizes = [(16, 32), (16, 32)], grid = (2,)) isa Any
        @test occursin("reaches from element", kernel_error(() -> IRON.plan_launch(computed; sizes = [(16, 48), (16, 32)], grid = (3,))))
        inserted = IRON.tile_kernel(TileKernels.computed_insert!, Tuple{B2, B2})
        @test length(inserted.views) == 1
        @test IRON.plan_launch(inserted; sizes = [(16, 64), (16, 16)], grid = (2,)) isa Any
        @test occursin("reaches from element", kernel_error(() -> IRON.plan_launch(inserted; sizes = [(16, 96), (16, 16)], grid = (3,))))
        I1 = nt.TileArray{Int32, 1}
        chosen = IRON.tile_kernel(TileKernels.chosen_extract!, Tuple{B2, B2, I1})
        @test length(chosen.views) == 2
        @test IRON.plan_launch(chosen; sizes = [(16, 16), (16, 32), (16,)], grid = (1,)) isa Any
        @test occursin("reaches from element", kernel_error(() -> IRON.plan_launch(chosen; sizes = [(16, 16), (16, 32), (16,)], grid = (2,))))
        # One that depends on data is refused: a core has no bounds checks.
        for f in (TileKernels.data_extract!, TileKernels.data_insert!)
            message = kernel_error(() -> IRON.tile_kernel(f, Tuple{B2, B2, I1}))
            @test occursin("the index of the part of a tile at", message) && occursin("tile.jl:", message)
        end
        @test occursin("is changed in place", kernel_error(() -> plan(TileKernels.part_changed!, Tuple{B2, B2})))
        @test occursin("while the part is still read", kernel_error(() -> plan(TileKernels.tile_changed!, Tuple{B2, B2})))
    end

    @testset "tiles in block floating point" begin
        B2, F2 = A(2), nt.TileArray{Float32, 2}
        plan(f, T) = (kernel = IRON.tile_kernel(f, T); IRON.core_plan(kernel, IRON.design_streams([kernel])))
        sizes(core) = sort!([(eltype(T), length(T)) for T in core.buffers]; by = string)
        # The sums are in blocks from the product on, and in columns for the store.
        product(tiles...) = plan(TileKernels.block_product!, Tuple{F2, B2, B2, Int, typeof(nt.Constant(tiles))})
        core = product(32, 16, 24)
        @test [to for (_, list) in core.conversions for (_, to) in list] == [:columns]
        # The product converts both factors, the first in parts of 64 columns.
        @test sizes(product(32, 32, 128)) == [(Float32, 32 * 8), (Int8, 64 * 32 * 9 ÷ 8), (Int8, 128 * 32 * 9 ÷ 8)]
        # A tile that several products use is converted once, and so is one before a loop.
        kept = plan(TileKernels.kept_blocks!, Tuple{F2, B2, B2, B2, Int, typeof(nt.Constant((32, 16, 128)))})
        found = sizes(kept)
        @test (BFP16{1}, 16 * 128 * 9 ÷ 8) in found && (BFP16{2}, 32 * 128 * 9 ÷ 8) in found && all(n -> first(n) !== Int8, found)
        conversions(core) = (n = Ref(0); IRON.RegionIR.walk(op -> n[] += IRON.called(core.kernel.ir, op) === IRON.convert_bfp16!, core.kernel.ir); n[])
        @test conversions(kept) == 2 && conversions(core) == 0
        @test conversions(plan(TileKernels.changed_after_blocks!, Tuple{F2, B2, B2, typeof(nt.Constant((16, 16, 32)))})) == 1
        @test conversions(plan(TileKernels.blocks_of_part!, Tuple{F2, B2, B2, typeof(nt.Constant((16, 16, 64, 40)))})) == 0
        two(once) = plan(TileKernels.part_of_two!, Tuple{F2, B2, B2, typeof(nt.Constant(once)), typeof(nt.Constant((16, 16, 64, 40)))})
        @test conversions(two(false)) == 1
        @test occursin("write `nt.bfp16(nt.extract(...); dims = 1)` in each of them", kernel_error(() -> two(true)))
        shifted = IRON.tile_kernel(
            TileKernels.blocks_and_shifted!, Tuple{F2, nt.TileArray{Int8, 2}, B2, B2, typeof(nt.Constant((16, 16, 32)))},
        )
        @test_throws "round halves in two ways" IRON.generate_mlir(IRON.canonical_program(IRON.kernels_design([shifted])))
        # Blocks of the host are used where the stream has them.
        host(A) = NPUArray{eltype(A), ndims(A)}(nothing, collect(A))
        blocks(D, dims...) = BFP16Array(host(parent(BFP16Array(ones(Float32, dims...); dims = D))))
        call(a, b, tiles) = IRON.tile_call(TileKernels.loaded_blocks!, (host(zeros(Float32, 32, 32)), a, b, 1, nt.Constant(tiles)); grid = (1, 2))
        loaded = IRON.analyzed(call(blocks(2, 32, 96), blocks(1, 96, 32), (32, 16, 96)))
        core = IRON.core_plan(loaded, IRON.design_streams([loaded]))
        @test all(T -> eltype(T) === Float32, core.buffers) && conversions(core) == 0
        @test sort!([a.shape for a in loaded.accesses if a.kind === :load]) == [[96 ÷ 8 * 144, 1], [96 ÷ 8 * 144, 2]]
        # Either factor may be converted instead.
        for (a, b) in ((blocks(2, 32, 96), host(zeros(BFloat16, 96, 32))), (host(zeros(BFloat16, 32, 96)), blocks(1, 96, 32)))
            mixed = IRON.analyzed(call(a, b, (32, 16, 96)))
            @test occursin("aievec.matmul_aie2p_bfp16", IRON.generate_mlir(IRON.canonical_program(IRON.kernels_design([mixed]))))
        end
        # A tile of 36 numbers along the exponents, and one of 24 columns.
        problem(a, b, tiles) = kernel_error(() -> IRON.analyzed(call(a, b, tiles)))
        @test occursin("a multiple of 8 columns and a multiple of 16 rows", problem(blocks(2, 32, 96), blocks(1, 96, 32), (32, 16, 36)))
        @test occursin("a multiple of 8 rows and a multiple of 16 columns", problem(blocks(2, 32, 96), blocks(1, 96, 32), (32, 24, 96)))
        # Any multiple of 8 numbers along the exponents.
        @test IRON.analyzed(call(blocks(2, 32, 96), blocks(1, 96, 32), (32, 16, 24))) isa IRON.TileKernel
        # Arrays whose exponents are along the wrong dimension.
        wrong = problem(blocks(1, 64, 48), blocks(1, 48, 32), (16, 16, 24))
        @test occursin("shared along dimension 1", wrong) && occursin("The first factor of a product is from a `BFP16Array{2}`", wrong)
        @test occursin("the first factor of a product", problem(blocks(1, 64, 32), blocks(1, 32, 32), (32, 16, 32)))
        @test occursin("shared along dimension 2", problem(blocks(2, 32, 32), blocks(2, 48, 32), (32, 16, 24)))

        function message(f, tiles = (16, 16, 32))
            return kernel_error(() -> IRON.tile_kernel(TileKernels.with_tiles!, Tuple{F2, B2, B2, typeof(f), typeof(nt.Constant(tiles))}))
        end
        first_of(a) = nt.bfp16(a; dims = 2)
        second_of(b) = nt.bfp16(b; dims = 1)
        @test occursin("`dims = 1` or `dims = 2`", message((a, b, c) -> nt.bfp16(a; dims = 3)))
        @test occursin("known when the kernel is compiled", message((a, b, c) -> nt.bfp16(a; dims = nt.bid(1))))
        @test occursin("matrix of `BFloat16`", message((a, b, c) -> nt.bfp16(c; dims = 1)))
        @test occursin("matrix of `BFloat16`", message((a, b, c) -> nt.bfp16(second_of(b); dims = 1)))
        for tiles in ((24, 16, 32), (16, 16, 36))
            @test occursin("a multiple of 8 numbers along `dims`", message((a, b, c) -> first_of(a), tiles))
        end
        # Exponents along the wrong dimension, of either factor.
        @test occursin("the first factor", message((a, b, c) -> muladd(nt.bfp16(a; dims = 1), second_of(b), c), (16, 16, 32)))
        @test occursin("the second factor", message((a, b, c) -> muladd(first_of(a), nt.bfp16(b; dims = 2), c)))
        # No factor is converted unasked.
        @test occursin("rounds none by itself", message((a, b, c) -> muladd(first_of(a), b, c)))
        @test occursin("rounds none by itself", message((a, b, c) -> a * second_of(b)))
        @test occursin("rounds none by itself", message((a, b, c) -> mul!(c, first_of(a), b)))
        # An array of the bytes of a `BFP16Array`, as the factor of a product or converted.
        bare(D, dims...) = host(parent(BFP16Array(ones(Float32, dims...); dims = D)))
        for (a, b) in ((bare(2, 32, 96), blocks(1, 96, 32)), (blocks(2, 32, 96), bare(1, 96, 32)))
            @test occursin("on `BFP16Array(NPUArray(b))`", problem(a, b, (32, 16, 96)))
        end
        # Sizes that do not fit, and sums that are not of `Float32`.
        @test occursin("`M x K` and `K x N`", message((a, b, c) -> muladd(first_of(a), second_of(a), c), (16, 16, 32)))
        @test occursin("`M x K` and `K x N`", message((a, b, c) -> muladd(first_of(a), second_of(b), BFloat16.(c))))
        # A mistake after a conversion is what the error names, not the conversion.
        later = message((a, b, c) -> (B = second_of(b); b .= BFloat16(1); muladd(first_of(a), B, c)))
        @test occursin("a broadcast into a tile has a tile among its arguments", later)
        # Nothing else is done with the numbers in it.
        @test occursin("has no parts and no elements", message((a, b, c) -> first_of(a)[1, 1]))
        for f in ((a, t) -> t .* 2.0f0, (a, t) -> a .+ t, (a, t) -> Float32.(t), (a, t) -> (a .= t))
            @test occursin("in no broadcast but `BFloat16.(t)`", message((a, b, c) -> f(a, first_of(a))))
        end
        backs(f) = IRON.tile_kernel(TileKernels.with_tiles!, Tuple{F2, B2, B2, typeof(f), typeof(nt.Constant((16, 16, 32)))})
        @test backs((a, b, c) -> BFloat16.(first_of(a)) .* 2.0f0 .+ a) isa IRON.TileKernel
        @test occursin("has no parts and no elements", message((a, b, c) -> nt.extract(first_of(a), (1, 1), (16, 16))))
    end

    @testset "the layouts of tiles" begin
        plan(f, T) = (kernel = IRON.tile_kernel(f, T); IRON.core_plan(kernel, IRON.design_streams([kernel])))
        I8, I32 = nt.TileArray{Int8, 2}, nt.TileArray{Int32, 2}
        C = typeof(nt.Constant((32, 16, 64)))
        uses(how) = plan(TileKernels.int8_uses!, Tuple{I32, I32, I8, I8, nt.TileArray{Int32, 1}, typeof(nt.Constant(how)), C})
        ir(p) = p.kernel.ir
        kind(p, op) = IRON.RegionIR.kind(ir(p), op)
        converted(p) = [(op, to) for (op, list) in p.conversions for (_, to) in list]
        # The sums are in blocks from the product on, which starts with
        # zeros, and put in columns once, for the store.
        for how in (:plain, :loop, :broadcast, :indexed, :copied, :reshaped, :stored_and_biased)
            p = uses(how)
            @test converted(p) == [(only(op for (op, _) in converted(p)), :columns)]
            @test !any(((op, _),) -> kind(p, op) == IRON.k"nputile.mac", converted(p))
        end
        # In a loop that carries them, the sums stay in blocks: they are put
        # in columns after it.
        loop = uses(:loop)
        @test !any(((op, _),) -> IRON.is_loop(ir(loop), op), converted(loop))
        # A loop that reads them in columns in every iteration puts them in
        # blocks for its product, and in columns for the broadcast after it.
        read = uses(:read_in_loop)
        @test sort(last.(converted(read))) == [:blocks, :columns]
        # The arm with the product puts its sums in columns at its end, as
        # the other leaves them.
        branch = uses(:branch)
        @test [(IRON.RegionIR.isterminator(kind(branch, op)), to) for (op, to) in converted(branch)] == [(true, :columns)]
        # The code of conversions works in a tile of 8 columns.
        @test Tile{Int32, Tuple{32 * 8}} in uses(:plain).scratch
        # A product into a part of the sums that is whole blocks.
        part = uses(:part)
        @test !isempty(converted(part))
        # Of `BFloat16`, nothing is in blocks.
        B2 = nt.TileArray{BFloat16, 2}
        @test isempty(plan(TileKernels.dense_columns!, Tuple{B2, B2, B2, nt.TileArray{BFloat16, 1}, typeof(TileKernels.relu_bias), C}).conversions)
        # The verifier finds a use that does not see the layout it needs.
        p = uses(:plain)
        classes = IRON.TileClasses(ir(p))
        class(v) = IRON.class_of!(classes, v)
        @test_throws IRON.KernelError IRON.check_layouts(ir(p), class, p.skipped, p.aliases, Dict{IRON.RegionIR.Op, Vector{Pair{IRON.RegionIR.Value, Symbol}}}())
        @test IRON.check_layouts(ir(p), class, p.skipped, p.aliases, p.conversions) === nothing

        # The design of a kernel whose every use allows it has its tiles in
        # strips of 8 rows instead, and nothing is converted on a core.
        kernel(how) = IRON.tile_kernel(TileKernels.int8_uses!, Tuple{I32, I32, I8, I8, nt.TileArray{Int32, 1}, typeof(nt.Constant(how)), C})
        whole = ((64, 16), (32, 64), (32, 16))
        for how in (:plain, :loop, :broadcast, :branch, :read_in_loop)
            design = IRON.kernels_design([kernel(how)])
            p = only(design.plans)
            @test design.streams.strips == whole && !isempty(p.strips) && isempty(p.conversions) && isempty(p.work)
            @test all(op -> op in p.strips, (op for op in keys(p.loads) if length(IRON.RegionIR.type(ir(p), IRON.RegionIR.result(ir(p), op))) > 32))
        end
        # One that uses the sums otherwise, or stores them and a new tile
        # computed from them, is as it is without strips, and so are the
        # kernels of one design where one of them does.
        none = (IRON.NO_STRIPS, IRON.NO_STRIPS, IRON.NO_STRIPS)
        for how in (:indexed, :copied, :reshaped, :part, :stored_and_biased)
            design = IRON.kernels_design([kernel(how)])
            @test design.streams.strips == none && !isempty(only(design.plans).conversions)
        end
        @test IRON.kernels_design([kernel(:plain), kernel(:loop)]).streams.strips == whole
        @test IRON.kernels_design([kernel(:plain), kernel(:indexed)]).streams.strips == none
        # The DMA of a core counts to 255, so it takes no strips of 256 columns.
        wide(tn) = IRON.tile_kernel(TileKernels.int8_uses!, Tuple{I32, I32, I8, I8, nt.TileArray{Int32, 1}, typeof(nt.Constant(:plain)), typeof(nt.Constant((32, tn, 16)))})
        @test last(IRON.kernels_design([wide(128)]).streams.strips) == (32, 128)
        @test last(IRON.kernels_design([wide(256)]).streams.strips) == IRON.NO_STRIPS
        # A stream of results that a function makes of the sums is in columns.
        narrowed = IRON.tile_kernel(TileKernels.int8_narrowed!, Tuple{I8, I8, I8, C})
        design = IRON.kernels_design([narrowed])
        @test design.streams.strips == ((64, 16), (32, 64), IRON.NO_STRIPS)
        # The vectors of a column are apart in the strips, so the loop over the 16 columns stays.
        @test occursin("to %c17 step %c1 ", first(split(generate_mlir(IRON.canonical_program(design)), "aie.end")))
        # A first factor that is given as its transpose, in strips or not.
        turned(how, tiles = (32, 16, 64)) = IRON.tile_kernel(TileKernels.int8_transposed!, Tuple{I32, I8, I8, typeof(nt.Constant(how)), typeof(nt.Constant(tiles))})
        for (how, strips) in ((:adjoint, ((64, 16), (64, 32), (32, 16))), (:transpose, ((64, 16), (64, 32), (32, 16))), (:indexed, none))
            design = IRON.kernels_design([turned(how)])
            @test design.streams.strips == strips && isempty(only(design.plans).work) == (how !== :indexed)
        end
        @test_throws "a multiple of 16" turned(:adjoint, (24, 16, 64))
        # Sums that start at zero do so in registers, and the zeros are not written. Zeros that
        # something else reads are, and those before a loop.
        F32, B16 = nt.TileArray{Float32, 2}, nt.TileArray{BFloat16, 2}
        for (S, T, Out) in ((Int32, I8, I32), (Float32, B16, F32)), (how, count) in ((:zeros, 1), (:twice, 1), (:ones, 0), (:read, 0))
            started = IRON.tile_kernel(TileKernels.started!, Tuple{Out, T, T, typeof(nt.Constant(how)), Type{S}, C})
            @test length(only(IRON.kernels_design([started]).plans).fresh) == count
        end
        before = IRON.tile_kernel(TileKernels.started_before!, Tuple{I32, I8, I8, Type{Int32}, C})
        @test isempty(only(IRON.kernels_design([before]).plans).fresh)
        # Sums that every product rounds are in strips, with what is rounded to `Int8` at the end.
        rounded(S, how = :plain; shift = 5) = IRON.kernels_design(
            [IRON.tile_kernel(TileKernels.int8_rounded!, Tuple{I8, I8, I8, Int, Type{S}, typeof(nt.Constant(how)), typeof(nt.Constant(shift))})]
        )
        for S in (Int8, Int16), how in (:plain, :bias)
            design = rounded(S, how)
            @test design.streams.strips == ((64, 16), (32, 64), (32, 16)) && isempty(only(design.plans).work)
        end
        # A broadcast over whole tiles in strips takes their elements as they are in memory.
        for S in (Int8, Int16), (how, straight) in ((:plain, 0), (:relu, 2), (:twice, 2), (:column, 0))
            plan = only(rounded(S, how).plans)
            @test length(plan.straight) == straight && plan.straight ⊆ plan.strips
        end
        # Products that start at zero are not made one loop with others.
        started = IRON.tile_kernel(TileKernels.started!, Tuple{I32, I8, I8, typeof(nt.Constant(:twice)), Type{Int32}, C})
        plan = only(IRON.kernels_design([started]).plans)
        products = IRON.RegionIR.Op[]
        IRON.RegionIR.walk(op -> string(IRON.RegionIR.kind(ir(plan), op)) == "nputile.mac" && push!(products, op), ir(plan))
        first_one, second = products
        @test haskey(plan.fresh, first_one) && !haskey(plan.fresh, second)
        @test !IRON.same_plan(plan, first_one, second, Dict())
        @test_throws "Exact sums, of `Int32`, take `muladd(a, b, c)`" rounded(Int32)
        @test_throws "sums of `Int8` or `Int16`" rounded(Float32)
        @test_throws "is not a constant, but it is part of the code of a core: write a number" rounded(Int8, :computed)
        @test_throws "is 24: it is an integer from 0 to 23" rounded(Int8; shift = 24)
        @test_throws "is 16: it is an integer from 0 to 15" rounded(Int16; shift = 16)
        @test_throws "is -1: it is an integer" rounded(Int8; shift = -1)
        @test_throws "is 2.0: it is an integer" rounded(Int8; shift = 2.0)
        @test_throws "with its tiles in strips of 8 rows only" rounded(Int8, :indexed)
        # The shift of a rounding of tiles is a constant, as the vector unit takes it.
        for T in (Int16, Int32), how in (:tile, :lanes)
            function narrowed(how, shift)
                kernel = IRON.tile_kernel(TileKernels.rounded!, Tuple{I8, nt.TileArray{T, 2}, Int, typeof(nt.Constant(how)), typeof(nt.Constant(shift))})
                return IRON.generate_mlir(IRON.canonical_program(IRON.kernels_design([kernel])))
            end
            foreach(shift -> @test(occursin("aievec.srs", narrowed(how, shift))), (0, 31))
            @test_throws "is 32: it is an integer from 0 to 31" narrowed(how, 32)
            @test_throws "is -1: it is an integer from 0 to 31" narrowed(how, -1)
            @test_throws "is not a constant, but it is part of the code of a core: write a number" narrowed(:computed, 0)
        end
        # The words of an object in columns, and where they are in strips.
        for (rows, columns) in ((64, 16), (112, 64), (8, 8), (128, 64))
            n = rows * columns ÷ 4
            strips = map(w -> IRON.strip_word(rows, columns, w), 1:n)
            @test isperm(strips) && map(w -> IRON.column_word(rows, columns, w), strips) == 1:n
            order = vec(collect(IRON.strip_view((rows, columns), IRON.OWN_STREAM)(collect(1:(rows * columns)))))
            @test [cld(order[4 * w], 4) for w in 1:n] == map(w -> IRON.column_word(rows, columns, w), 1:n)
            @test vec(collect(IRON.strip_view((rows, columns), IRON.OUT_STREAM)(order))) == 1:(rows * columns)
        end
        # Rows that a strip starts at, as constants, sums and products of them
        # and the counter of a loop.
        starts = Bool[]
        code = IRON.tile_kernel(TileKernels.rows_loaded!, Tuple{I32, I32})
        IRON.RegionIR.walk(code.ir) do op
            IRON.called(code.ir, op) === IRON.vload && push!(starts, IRON.starts_strip(code.ir, collect(Any, IRON.RegionIR.operands(code.ir, op, :args))[3]))
        end
        @test starts == [true, true, true, false]
    end

    @testset "numbers of a broadcast, and what has no dot" begin
        plan(f, T) = (kernel = IRON.tile_kernel(f, T); IRON.core_plan(kernel, IRON.design_streams([kernel])))
        C = typeof(nt.Constant((64, 16)))
        # A number takes the element type of the tile it is with, so no
        # tile of a wider type is made.
        made(p) = Type[IRON.RegionIR.type(p.kernel.ir, IRON.RegionIR.result(p.kernel.ir, op)) for op in keys(p.tiles)]
        @test made(plan(TileKernels.ruled_numbers!, Tuple{A(2), A(2), C})) == [Tile{BFloat16, Tuple{64, 16}}]
        I2 = nt.TileArray{Int32, 2}
        @test made(plan(TileKernels.ruled_integers!, Tuple{I2, I2, C})) == [Tile{Int32, Tuple{64, 16}}]
        modes = [a.padding for a in IRON.tile_kernel(TileKernels.padded!, Tuple{A(2), A(2), A(2), typeof(nt.Constant(nt.PaddingMode.NegInf)), C}).accesses]
        @test modes == [:NegInf, :Undetermined, :NegInf, :Undetermined]
        @test IRON.tile_kernel(TileExamples.layernorm!, Tuple{A(2), A(2), C}).accesses[1].padding === :Zero
    end

    @testset "tiles that move as their bits, and numbers" begin
        D(Y, f) = Tuple{Y, A(2), A(2), typeof(TileExamples.normalized), typeof(f), typeof(nt.Constant((16, 16, 128)))}
        rounded = IRON.tile_kernel(TileExamples.dense!, D(A(2), TileExamples.plus_bias))
        sums = IRON.tile_kernel(TileExamples.dense!, D(nt.TileArray{Float32, 2}, TileExamples.plus_bias_sums))
        @test last(sums.accesses).eltype === Float32
        @test IRON.design_streams([sums]).eltypes[IRON.OUT_STREAM] === Float32
        # The stream of results has the narrowest type that is stored, in
        # objects that hold the largest tile.
        streams = IRON.design_streams([rounded, sums])
        @test streams.eltypes[IRON.OUT_STREAM] === BFloat16 && streams.chunks[IRON.OUT_STREAM] == 16 * 16 * 2
        core = IRON.core_plan(sums, streams)
        @test all(s -> !s.bound && s.chunks == 1, values(core.stores))
        # Tiles of two element types are loaded on one stream, which has the
        # narrower: the others arrive as their bits, in whole vectors.
        mixed = IRON.tile_kernel(TileKernels.mixed_types!, Tuple{A(2), A(2), nt.TileArray{Float32, 2}, typeof(nt.Constant((64, 16)))})
        streams = IRON.design_streams([mixed])
        @test streams.eltypes[IRON.OWN_STREAM] === BFloat16 && streams.chunks[IRON.OWN_STREAM] == 64 * 16 * 2
        @test all(load -> load.hold > 0 && load.chunks == 1, values(IRON.core_plan(mixed, streams).loads))
        # A number of a launch is a field of the header of its stage.
        scaled = IRON.tile_kernel(TileKernels.scaled!, Tuple{A(2), A(2), Float32, typeof(nt.Constant((64, 16)))})
        @test scaled.floats == [3] && length(IRON.core_plan(scaled, IRON.design_streams([scaled])).fields) == 1
    end

    @testset "a kernel that is redefined" begin
        T = Tuple{A(2), A(2), typeof(nt.Constant((64, 16)))}
        streams = IRON.CoreStreams((BFloat16, Int32, BFloat16), (1024, 16, 1024))
        first_kernel = IRON.cached_tile_kernel(TileKernels.redefined!, T)
        @test IRON.cached_tile_kernel(TileKernels.redefined!, T) === first_kernel
        # A method of another function leaves the kernel what it is, and with
        # it its designs and launches.
        @eval TileKernels unrelated() = 1
        @test IRON.cached_tile_kernel(TileKernels.redefined!, T) === first_kernel
        # Its own code changed: a new kernel, which has designs of its own.
        @eval TileKernels function redefined!(y, x, tiles)
            j = nt.bid(1)
            nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), tiles)) .* 3.0f0))
            return nothing
        end
        second_kernel = IRON.cached_tile_kernel(TileKernels.redefined!, T)
        @test second_kernel.id != first_kernel.id
        @test IRON.kernel_identity(second_kernel) != IRON.kernel_identity(first_kernel)
        @test IRON.core_plan_key(second_kernel, streams) != IRON.core_plan_key(first_kernel, streams)
    end

    @testset "the errors of a first kernel" begin
        # Arrays without a device buffer: nothing here is launched.
        y, x = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64)
        # A kernel with its tile sizes written into it and no grid is run as
        # a program is, on the host.
        for launch in (() -> @npu(TileKernels.fixed_tiles!(y, x)), () -> nt.report(devnull, TileKernels.fixed_tiles!, y, x))
            message = kernel_error(launch)
            @test occursin("`fixed_tiles!` calls `nt.bid` on the host, which a tile kernel does on a core", message)
            @test occursin("it has no grid by default: launch it with `grid = (...)`", message)
        end
        @test occursin("`loads_on_host!` calls `nt.load` on the host", kernel_error(() -> @npu TileKernels.loads_on_host!(y, x)))
        @test sprint(io -> nt.report(io, TileKernels.fixed_tiles!, y, x; grid = (4,))) != ""
        # The language on the host, outside of a launch.
        for (name, call) in (
                "nt.bid" => () -> nt.bid(1), "nt.num_blocks" => () -> nt.num_blocks(1),
                "nt.load" => () -> nt.load(x, (1, 1), (32, 16)), "nt.load" => () -> nt.load(x; index = (1, 1), shape = (32, 16)),
                "nt.store" => () -> nt.store(y, (1, 1), x), "nt.eachtile" => () -> nt.eachtile(x, (32, 16)),
            )
            @test_throws "IRON: `$name` is called in a tile kernel, which runs on the cores of the NPU; it was called on the host" call()
        end

        # What a core cannot run is named by the line of the kernel.
        T = Tuple{A(2), A(2), typeof(nt.Constant((64, 16)))}
        message(f) = kernel_error(() -> IRON.tile_kernel(f, T))
        here = @__FILE__
        @test occursin(
            "`printing!` cannot run on a core: `println`, which it calls, handles errors with `try` ($here:$(TileKernels.PRINTING_LINE))",
            message(TileKernels.printing!),
        )
        hinted = message(TileKernels.hinted_load!)
        @test occursin("IRON has no hints for a transfer, such as `latency`", hinted) && endswith(hinted, " at $here:$(TileKernels.HINTED_LOAD_LINE)")
        hinted = message(TileKernels.hinted_tiles!)
        @test occursin("`nt.eachtile` takes `step` and `padding_mode` of cuTile.jl's keywords, `edge` and `hold`, and no other", hinted)
        @test endswith(hinted, " at $here:$(TileKernels.HINTED_TILES_LINE)")
    end

    @testset "the arguments of a launch" begin
        # The language is `IRON.NPUTile`'s, and none of it is exported from IRON.
        @test nt.Tile === Tile
        @test isempty(intersect(names(IRON), (:Constant, :TileArray, :bid, :num_blocks, :num_tiles, :load, :store, :eachtile, :extract, :insert, :part)))
        y, x = zeros(BFloat16, 128, 64), zeros(BFloat16, 128, 64)
        # A kernel with `nt.default_tiles` gets its tile sizes if the call has none.
        @test IRON.tile_call(TileExamples.layernorm!, (y, x)).args == (y, x, nt.Constant((128, 2)))
        given = IRON.tile_call(TileExamples.layernorm!, (y, x, nt.Constant((128, 4))))
        @test given.args == (y, x, nt.Constant((128, 4))) && given.grid == (16,)
        # A kernel of the user's is called with all of its arguments, and on a grid.
        call = IRON.tile_call(TileKernels.below_largest!, (y, x, nt.Constant((128, 16))); grid = (4,))
        @test call.args == (y, x, nt.Constant((128, 16)))
        @test IRON.is_kernel_call(TileKernels.below_largest!, (y, x, nt.Constant((128, 16))))
        @test !IRON.is_kernel_call(TileKernels.below_largest_program!, (y, x))
        @test occursin("has no grid by default", kernel_error(() -> IRON.tile_call(TileKernels.below_largest!, (y, x, nt.Constant((128, 16))))))
        # `zeros`, `ones` and `fill` make tiles in a kernel, and arrays on the host.
        made = IRON.tile_kernel(TileKernels.plus_one!, Tuple{A(2), A(2), typeof(nt.Constant((64, 16)))})
        @test [(a.kind, a.shape) for a in made.accesses] == [(:load, [64, 16]), (:store, [64, 16])]
        @test zeros(Float32, 2, 2) isa Matrix{Float32} && fill(2.0f0, 2) isa Vector{Float32}
        # Tile sizes are an argument of the kernel, not an option of the launch.
        @test_throws "takes the options `grid = ...`, `design = ...`" @macroexpand @npu tiles = (128, 16) TileKernels.below_largest!(y, x)
    end
end

@testset "structs as arguments of a tile kernel" begin
    y, W, b, x = host_array(BFloat16, 64, 64), host_array(BFloat16, 64, 64), host_array(BFloat16, 64), host_array(BFloat16, 64, 64)
    tiles = nt.Constant((64, 4, 64))
    relu = TileKernels.relu
    called(f, args...) = IRON.tile_call(f, args; grid = (16,))
    mlir(call) = IRON.generate_mlir(IRON.canonical_program(IRON.kernels_design([IRON.analyzed(call)])))
    apart = called(TileKernels.scaled_layer!, y, W, b, 2.0f0, relu, 3, x, tiles)
    @test apart.f === TileKernels.scaled_layer!
    # The leaves are the arguments, and the cores run the same code.
    together = called(TileKernels.struct_layer!, y, TileKernels.Layer(W, b, 2.0f0, relu, 3), x, tiles)
    @test together.args === (y, W, b, 2.0f0, 3, x, tiles) && mlir(together) == mlir(apart)
    tuples = called(TileKernels.tuple_layer!, y, (; W, rest = (b, (2.0f0, Int8(3)))), x, tiles)
    @test tuples.args === (y, W, b, 2.0f0, 3, x, tiles) && mlir(tuples) == mlir(apart)
    kernel = IRON.analyzed(together)
    @test [(a.kind, a.arg, a.shape) for a in kernel.accesses] ==
        [(:load, 6, [64, 4]), (:load, 2, [64, 64]), (:load, 3, [64]), (:store, 1, [64, 4])]
    # An integer of another type than `Int` is of that type in the kernel.
    z = host_array(Int32, 16, 64)
    typed = called(TileKernels.typed!, z, z, Int32(2), Int8(-3), true)
    @test typed.args === (z, z, 2, -3, 1) && count(a -> a.kind === :load, IRON.analyzed(typed).accesses) == 1
    named = called(TileKernels.named!, z, Int32(2), true, (Int16(1), z), z)
    @test IRON.argument_names(IRON.analyzed(named)) == Dict(1 => "y", 5 => "pair[2]", 6 => "x")
    # An integer in a struct is known when a launch starts. The loop that it
    # counts has no load: that of the weights does not depend on it, and is
    # moved before it.
    function trips(n)
        plan = IRON.plan_launch(kernel; sizes = map(size, IRON.array_arguments(together)), grid = (16,), integers = [n])
        return isempty(plan.trips) ? IRON.loop_trips(plan.values, 1, Dict{IRON.IndexVariable, Int}()) : nothing
    end
    @test trips(3) == 3 && trips(5) == 5 && only(values(kernel.moved)) == [1]
    @test string(together.f) == string(TileKernels.struct_layer!)
    @test IRON.argument_names(kernel) == Dict(1 => "y", 2 => "l.W", 3 => "l.b", 6 => "x")
    # A function that captures values, and the kernels of a kind: one for every value.
    scaled = [called(TileKernels.applied!, y, x, TileKernels.scaled_by(s), nt.Constant((64, 4))) for s in (2.0f0, 3.0f0)]
    @test scaled[1].f === scaled[2].f && scaled[2].args[3] === 3.0f0
    @test IRON.analyzed(scaled[1]) === IRON.analyzed(scaled[2])
    # What a kernel cannot take is named by its field.
    error(l) = kernel_error(() -> called(TileKernels.struct_layer!, y, l, x, tiles))
    @test occursin("the field `W` is an `NPUArray` that `Adapt.adapt` leaves as it is", error(TileKernels.Unadapted(W)))
    @test occursin("the field `scale` is a `Float64`", error(TileKernels.Layer(W, b, 2.0, relu, 3)))
    @test occursin("the field `a[2].f` is a `Symbol`", error((; a = (1, TileKernels.Layer(W, b, 2.0f0, :relu, 3)))))
    @test occursin("does not hold it", error((typemax(UInt64), W)))
end

@testset "matrices in low precision in a tile kernel" begin
    quantized(T, W) = QuantizedMatrix{T}(host_array(parent(IRON.chunk_storage(T, W))), size(W))
    F4, F6 = Microfloats.Float4_E2M1FN, Microfloats.Float6_E2M3FN
    call(W, dims, tiles) = IRON.tile_call(
        TileKernels.any_product!, (host_array(zeros(Float32, dims[1], 40)), W, host_array(zeros(BFloat16, dims[2], 40)), Float32, nt.Constant(tiles)); grid = (10,),
    )
    # One tile is whole chunks, and one transfer.
    for (T, bytes) in ((Packed{F4}, 32), (Packed{F6}, 48), (MX{F6}, 50)), rows in (128, 160, 97)
        W = quantized(T, ones(Float32, rows, 96))
        launch = call(W, size(W), (64, 4, 32))
        kernel = IRON.analyzed(launch)
        w = only(a for a in kernel.accesses if a.kind === :load && a.eltype === T)
        @test prod(w.shape) == 32 * bytes
        mappings = IRON.plan_launch(kernel; sizes = map(size, IRON.array_arguments(launch)), grid = (10,), integers = [size(W)...]).mappings
        stored = only(m for m in mappings if m.access.kind === :store)
        loaded = only(m for m in mappings if m.access.number == w.number)
        # The result overlaps or is padded as the weights are stored.
        @test IRON.has_overlap(stored) == (rows == 160) && first(stored.padded) == (rows == 160 ? 160 : 128)
        @test loaded.padded == size(W.data)
        # The storage is whole tiles: it is never copied.
        @test !IRON.has_overlap(loaded)
    end
    # So it is where the result is stored in another loop than the weights are loaded in.
    for rows in (300, 320 - 32)
        W = quantized(MX{F6}, ones(Float32, rows, 32))
        launch = IRON.tile_call(TileKernels.held_product!, (host_array(zeros(Float32, rows, 40)), W, host_array(zeros(BFloat16, 32, 40)), nt.Constant(5)); grid = (10,))
        stored = only(
            m for m in IRON.plan_launch(
                    IRON.analyzed(launch); sizes = map(size, IRON.array_arguments(launch)), grid = (10,), integers = [size(W)...],
                ).mappings if m.access.kind === :store
        )
        @test IRON.has_overlap(stored) == (rows == 288) && first(stored.padded) == (rows == 288 ? 288 : 320)
    end
    # What cannot be loaded.
    message(f) = kernel_error(() -> IRON.analyzed(f()))
    six, blocks = quantized(Packed{F6}, ones(Float32, 128, 96)), quantized(MX{F6}, ones(Float32, 128, 96))
    @test occursin("a tile of one has 64 rows and a multiple of 2 columns", message(() -> call(six, (128, 96), (64, 4, 31))))
    @test occursin("a tile of 64 x 24 is not whole chunks", message(() -> call(blocks, (128, 96), (64, 4, 24))))
    @test occursin("a tile of 32 x 32 is not whole chunks", message(() -> call(blocks, (128, 96), (32, 4, 32))))
    tiles(W, edge) = IRON.tile_call(TileKernels.decoded_tiles!, (host_array(zeros(BFloat16, size(W)...)), W, nt.Constant(edge), nt.Constant((64, 16))); grid = (6,))
    @test occursin("load it with `edge = :overlap`", message(() -> tiles(quantized(Packed{F4}, ones(Float32, 160, 96)), :pad)))
    @test IRON.analyzed(tiles(six, :pad)) isa IRON.TileKernel
    # Groups down the columns.
    for (A, bytes) in ((PackedArray(host_array(parent(pack(ones(F6, 256, 96))))), 192), (MXArray(host_array(parent(MXArray{F6}(ones(Float32, 1024, 96))))), 800))
        W = IRON.adapt(IRON.TileAdaptor(NPUArray[]), A)
        @test W isa nt.QuantizedTileArray && size(W) == size(A) && nt.num_tiles(W, 2, (size(A, 1), 16)) == 6
        launch = IRON.tile_call(TileKernels.decoded_tiles!, (host_array(zeros(BFloat16, size(A)...)), A, nt.Constant(:pad), nt.Constant((size(A, 1), 4))); grid = (24,))
        bytes == 192 && @test first(only(a for a in IRON.analyzed(launch).accesses if a.kind === :load).shape) == bytes
    end
end

# The report with `program = true` compiles the kernel for a core every time,
# which needs the tools and no device. So it is a test of the runs without
# the NPU (`IRON_TEST_NPU=0`, or a machine without one), and left out of the
# runs with it, which hold the device and are not to build while they do.
npu_present() || @testset "rows that memory tiles pad and cut" begin
    function design(kernel!, T, rows; columns = 256, tiles = (64, 8), same = false, memory = nothing)
        array(n) = memory === nothing ? host_array(zeros(T, rows, n)) :
            IRON.first_elements(host_array(zeros(T, memory, n)), (rows, n), nt.PaddingMode.Zero)
        x = array(columns)
        y, s = same ? x : array(columns), array(tiles[2])
        arguments = (y, x, s, nt.Constant(nt.PaddingMode.Zero), nt.Constant(tiles))
        grid = (cld(columns, tiles[2]),)
        return sprint(io -> nt.report(io, kernel!, arguments...; grid)), sprint(io -> IRON.@device_code_design io = io @npu grid = grid kernel!(arguments...))
    end
    padded(text) = count("const_pad_after = ", text)
    by_memory_tiles((report, _)) = count("and a memory tile", report)
    report, text = found = design(TileKernels.small_images!, BFloat16, 28)
    @test by_memory_tiles(found) == 3
    @test count("the host has 28 of its 64 rows, and a memory tile adds the others", report) == 2
    @test count("the host has 28 of its 64 rows, and a memory tile leaves out the others", report) == 1
    # The array is not padded, but for columns that it does not have.
    @test !occursin("array padded", report)
    @test occursin("array padded (28, 253) -> (28, 256)", first(design(TileKernels.small_images!, BFloat16, 28; columns = 253)))
    # 36 elements of 16 bits behind each column.
    @test occursin("const_pad_after = 36", text)
    # Without the method for the kernel the host pads.
    found = design(TileKernels.small_images_by_host!, BFloat16, 28)
    @test by_memory_tiles(found) == 0 && padded(last(found)) == 0
    @test !occursin("the host pads its rows", first(found))
    # So it does what a memory tile cannot, and the report says why: rows that are no whole words, and more
    # than 63 words of zeros. Of those a store has its rows left out all the same.
    halves = design(TileKernels.small_images!, BFloat16, 27)
    @test by_memory_tiles(halves) == 0 && count("the host pads its rows, not a memory tile: 27 rows are not whole words", first(halves)) == 3
    few = design(TileKernels.small_images!, Float32, 60; tiles = (128, 4))
    @test by_memory_tiles(few) == 1 && count("a memory tile adds up to 63 words", first(few)) == 2
    @test by_memory_tiles(design(TileKernels.small_images!, Float32, 65; tiles = (128, 4))) == 3
    @test by_memory_tiles(design(TileKernels.small_images!, BFloat16, 64)) == 0
    @test by_memory_tiles(design(TileKernels.small_images!, BFloat16, 28; same = true)) == 3
    # Arrays with memory for more rows have their padding there.
    for memory in (64, 128)
        report, text = design(TileKernels.small_images!, BFloat16, 28; memory)
        @test !occursin("memory tile", report) && !occursin("array padded", report) && !occursin("copied for every launch", report)
        @test padded(text) == 0
    end
end

npu_present() || @testset "what a kernel compiles to" begin
    # Arrays without a device buffer: nothing here is launched.
    y, x = host_array(zeros(BFloat16, 128, 64)), host_array(zeros(BFloat16, 128, 64))
    report = sprint(io -> nt.report(io, TileExamples.layernorm!, y, x; program = true))
    # The arrays have the names of the kernel's arguments.
    @test occursin("load  x ", report) && occursin("store y ", report) && occursin("depends on nt.bid(1)", report)
    @test occursin(r"program memory: \d+ of 16384 bytes", report)
    # The build is that of a launch, with more stack than a bank for code that needs it.
    a = host_array(Float32, 64, 64)
    long = sprint(io -> nt.report(io, TileKernels.broadcast_of!, a, a, a, nt.Constant(TileKernels.sixty_kept_sum), nt.Constant((64, 16)); grid = (4,), program = true))
    @test occursin(r"program memory: \d+ of 16384 bytes", long)
    # The macros take the call as `@npu` does, with or without it, and print.
    @test sprint(io -> IRON.@device_code_tiles io = io program = true @npu TileExamples.layernorm!(y, x)) == report
    plain = sprint(io -> IRON.@device_code_tiles io = io TileExamples.layernorm!(y, x))
    @test plain == sprint(io -> nt.report(io, TileExamples.layernorm!, y, x)) && !occursin("program memory", plain)
    given = sprint(io -> IRON.@device_code_tiles io = io @npu grid = (16,) TileExamples.layernorm!(y, x, nt.Constant((128, 4))))
    @test occursin("on the grid (16,)", given) && occursin("tile 128x4", given)
    # A program: every stage of it.
    h, wb = host_array(zeros(BFloat16, 128, 64)), host_array(TileExamples.pack_dense(zeros(BFloat16, 64, 128), zeros(BFloat16, 64)))
    y2 = host_array(zeros(BFloat16, 64, 64))
    stages = sprint(io -> IRON.@device_code_tiles io = io @npu TileKernels.two_layers!(h, y2, x, wb))
    @test occursin("tile kernel `layernorm!`", stages) && occursin(r"tile kernel `dense(_columns)?!`", stages)
    @test stages == sprint(io -> nt.report(io, TileKernels.two_layers!, h, y2, x, wb))
    structured = sprint(io -> IRON.@device_code_structured io = io @npu TileExamples.layernorm!(y, x))
    @test occursin("tile kernel `layernorm!`:", structured) && occursin("nputile.load", structured) && occursin("nputile.store", structured)
    @test structured == sprint(io -> IRON.@device_code_structured io = io TileExamples.layernorm!(y, x))
    both = sprint(io -> IRON.@device_code_structured io = io TileKernels.two_layers!(h, y2, x, wb))
    @test occursin("tile kernel `layernorm!`:", both) && occursin(r"tile kernel `dense(_columns)?!`:", both)
    design = sprint(io -> IRON.@device_code_design io = io @npu TileExamples.layernorm!(y, x))
    @test occursin("aie.device", design) && design == sprint(io -> IRON.@device_code_design io = io TileExamples.layernorm!(y, x))
    @test occursin("aie.device", sprint(io -> IRON.@device_code_design io = io TileKernels.two_layers!(h, y2, x, wb)))
    sequence = sprint(io -> IRON.@device_code_sequence io = io @npu TileExamples.layernorm!(y, x))
    @test occursin("aie.runtime_sequence", sequence) && !occursin("aie.device", sequence)
    @test occursin("aie.runtime_sequence", sprint(io -> IRON.@device_code_sequence io = io TileKernels.two_layers!(h, y2, x, wb)))
    # The grid of a candidate is the kernel's for its tiles.
    candidates = nt.candidates(TileExamples.layernorm!, y, x; candidates = [(128, 2), (128, 16)])
    @test [(c.tiles, c.grid, c.fits) for c in candidates] == [((128, 2), (32,), true), ((128, 16), (4,), true)]
    tall = host_array(zeros(BFloat16, 1024, 64))
    wide = only(nt.candidates(TileExamples.layernorm!, tall, tall; candidates = [(1024, 16)]))
    @test !wide.fits && occursin("a core needs", wide.problem)
end

if npu_present()
    @testset "the copies in the report of a kernel" begin
        y = NPUArray{BFloat16}(undef, 32, 64)
        y4, w, x = NPUArray{BFloat16}(undef, 64, 64), NPUArray{BFloat16}(undef, 32, 64), NPUArray{BFloat16}(undef, 64, 64)
        report = sprint(io -> nt.report(io, TileKernels.kept_copies!, y, y, y, y4, w, x, y, nt.Constant((32, 16, 64)); grid = (4,)))
        @test count("is a copy, of 2048 bytes", report) == 4 && occursin("is used afterwards at", report)
        x = NPUArray{BFloat16}(undef, 64, 64)
        report = sprint(io -> nt.report(io, TileKernels.summed_with_column!, y, x, nt.Constant((32, 16)); grid = (4,)))
        @test occursin("is copied, 2048 bytes, to the tile that is kept of it", report)
        # A result of `Float32`: stored as `BFloat16` it is converted in the loop of the sum, and nothing is copied.
        y3 = NPUArray{Float32}(undef, 96, 64)
        report = sprint(io -> nt.report(io, TileKernels.summed_and_used!, y3, NPUArray{BFloat16}(undef, 96, 64), nt.Constant((32, 16)); grid = (4,)))
        @test occursin("carries, at the end of every iteration: what it is computed from is used after it is made", report)
        # The report names the line of the broadcast and the line that reads its operand after it.
        made = findfirst(contains("next = acc .+ Float32.(nt.load"), readlines(@__FILE__))
        @test occursin("made at $(@__FILE__):$made is copied", report) && !occursin("unknown line", report)
        @test occursin("is used after it is made, at $(@__FILE__):$(made + 1)", report)
        # Elements that are copied one at a time: 12 rows of 16 bits are no multiple of 16 bytes, and 24 are.
        turned(U) = (t = NPUArray{BFloat16}(undef, 4U, 32); sprint(io -> nt.report(io, TileKernels.turned_blocks!, t, t, nt.Constant((U, 4, 8)); grid = (4,))))
        @test occursin("192 bytes, an element at a time", turned(12)) && !occursin("at a time", turned(24))
        y, z, x = NPUArray{BFloat16}(undef, 1, 640), NPUArray{BFloat16}(undef, 1, 640), NPUArray{BFloat16}(undef, 32, 48)
        report = sprint(io -> nt.report(io, TileKernels.dense_part!, y, z, x, nt.Constant((6, 3)), nt.Constant((20, 8)), nt.Constant((32, 12)); grid = (4,)))
        # Only the second part is.
        @test occursin("the kernel stores 160 elements one at a time", report) && count("one at a time", report) == 1
    end

    @testset verbose = true "tile kernels on the NPU" begin
        rng = Xoshiro(7)
        # Small integers. The `Float32` adder of a core aligns the operand with
        # the smaller exponent to the last place of the other without guard
        # bits, so a sum is exact only where that drops no bits. Sums of
        # products of these are integers below 2^24, of which it drops none:
        # the results of such kernels are compared with the host's by `==`.
        ints(dims...) = BFloat16.(rand(rng, -4:4, dims...))
        # Whether `got`, results that a core rounded to `BFloat16` from sums of
        # numbers that are not small integers, are the host's `want`: the adder
        # and the host round such sums in different places, so each is the
        # host's or a `BFloat16` next to it, or within `atol` of it where a sum
        # cancels.
        close_to(got, want; atol) = all(isapprox.(Float32.(got), Float32.(want); rtol = 2.0f0^-7, atol))
        relu = TileKernels.relu

        @testset "a kernel of the user's" begin
            for (M, K, N) in [(64, 128, 256), (100, 128, 40), (32, 128, 16)]
                W, X, B = ints(M, K), ints(K, N), ints(M)
                y, w, x, b = NPUArray{BFloat16}(undef, M, N), NPUArray(W), NPUArray(X), NPUArray(B)
                quiet(() -> @npu grid = (cld(N, 16),) TileKernels.dense_columns!(y, w, x, b, TileKernels.relu_bias, nt.Constant((32, 16, K))))
                @test Array(y) == BFloat16.(relu.(Float32.(W) * Float32.(X) .+ Float32.(B)))
            end
            # An integer argument moves the tiles that are loaded.
            X = ints(64, 128)
            y, x = NPUArray{BFloat16}(undef, 64, 64), NPUArray(X)
            for shift in (0, 40, 64)
                quiet(() -> @npu grid = (4,) TileKernels.doubled!(y, x, shift, nt.Constant((64, 16))))
                @test Array(y) == BFloat16.(2 .* Float32.(X[:, (1:64) .+ shift]))
            end
            # Rounds that one transfer moves, up to 64 of them, and a last one that only some columns have.
            for points in (9, 515, 2100)
                X, W = Int32.(rand(rng, -4:4, 64, 1)), Int32.(rand(rng, -4:4, 32, points))
                y, x, w = NPUArray(fill(Int32(99), 32, 4, points)), NPUArray(X), NPUArray(W)
                quiet(() -> @npu grid = (4, points) TileKernels.in_blocks!(y, x, w))
                @test Array(y) == [X[16r - 16 + mod1(e, 16), 1] * W[16 + mod1(e, 16), p] + W[mod1(e, 16), p] + cld(e, 16) for e in 1:32, r in 1:4, p in 1:points]
            end
            # Filler after the tile of a bias in every round, as the last ones have no more of `w` after it.
            let points = 400, X = Int32.(rand(rng, -4:4, 64, 1)), W = Int32.(rand(rng, -4:4, 80points))
                y, x, w = NPUArray(fill(Int32(99), 64, points)), NPUArray(X), NPUArray(W)
                quiet(() -> @npu grid = (4, points) TileKernels.with_bias!(y, x, w, nt.Constant(4points)))
                @test Array(y) == [X[e, 1] + W[64p - 64 + mod1(e, 16)] + W[64points + 16p - 16 + mod1(e, 16)] for e in 1:64, p in 1:points]
            end
            # Nothing on the streams of the rows, a tile of weights that is sent again, tiles of a row in several transfers,
            # and rounds that are the most words apart that a shim DMA steps by.
            for (place, again, tiles, T, R, columns, points) in [
                    (identity, 1, (), Int32, 16, 515, 515), (identity, 2, (1,), Int32, 16, 515, 515),
                    (identity, 1, (1, 3, 6, 10, 15, 21, 28, 36, 45, 55), Int32, 16, 515, 515), (p -> mod1(p, 16), 1, (1,), Int16, 2^21, 16, 128),
                ]
                X, W = T.(rand(rng, -4:4, 16 * 55, 4)), rand(rng, T.(-4:4), R, columns)
                y, x, w = NPUArray(fill(T(99), 32, 4, points)), NPUArray(X), NPUArray(W)
                quiet(() -> @npu grid = (4, points) TileKernels.by_places!(y, x, w, place, nt.Constant(again), nt.Constant(tiles)))
                sums = [again * W[e, place(p)] + sum(i -> X[16i - 16 + e, r], tiles; init = 0) for e in 1:16, r in 1:4, p in 1:points]
                @test Array(y) == [sums; 2 .* sums]
            end
            # Code at several places in the kernel, which a core has once if it is the same.
            for last in (2, 3), groups in 1:5
                X = ints(64, 16 * groups)
                y, x = NPUArray{BFloat16}(undef, size(X)...), NPUArray(X)
                quiet(() -> @npu grid = (4,) TileKernels.doubled_groups!(y, x, groups, nt.Constant((64, 4, last))))
                by = [Float32(groups >= 3 && c > 16 * (groups - 1) ? last : 2) for _ in 1:1, c in axes(X, 2)]
                @test Array(y) == BFloat16.(by .* Float32.(X))
            end
            # Tiles of more rows than the arrays have, padded by memory tiles and by the host, also
            # where the last tile has columns that the arrays do not.
            for (T, rows, tiles) in [(BFloat16, 28, (64, 8)), (Float32, 5, (16, 16)), (Int32, 24, (32, 8)), (BFloat16, 27, (32, 8))],
                    columns in (32 * tiles[2], 32 * tiles[2] - 3), launched! in (TileKernels.small_images!, TileKernels.small_images_by_host!)

                X, S = T.(rand(rng, -4:4, rows, columns)), T.(rand(rng, -4:4, rows, tiles[2]))
                y, x, s = NPUArray(fill(T(9), rows, columns)), NPUArray(X), NPUArray(S)
                quiet(() -> @npu grid = (32,) launched!(y, x, s, nt.Constant(nt.PaddingMode.Zero), nt.Constant(tiles)))
                @test Array(y) == X .+ repeat(S, 1, 32)[:, 1:columns] .+ sum(X; dims = 1)
            end
            # Arrays with memory for more rows, all of them or one: their elements are not one after another.
            for memory in (64, 128), padded in ((true, true, true), (true, false, false), (false, true, false), (false, false, true))
                X, S = BFloat16.(rand(rng, -4:4, 28, 253)), BFloat16.(rand(rng, -4:4, 28, 8))
                array(A, more) = more ? NPUArray(A; memory = (memory, cld(size(A, 2), 8) * 8), padding = nt.PaddingMode.Zero) : NPUArray(A)
                y, x, s = map(array, (fill(BFloat16(9), 28, 253), X, S), padded)
                quiet(() -> @npu grid = (32,) TileKernels.small_images!(y, x, s, nt.Constant(nt.PaddingMode.Zero), nt.Constant((64, 8))))
                @test Array(y) == X .+ repeat(S, 1, 32)[:, 1:253] .+ sum(X; dims = 1)
            end
            # A struct of arrays and numbers, whose values are the launch's.
            W, X, B = ints(64, 64), ints(64, 64), ints(64)
            y, x, w, b = NPUArray{BFloat16}(undef, 64, 64), NPUArray(X), NPUArray(W), NPUArray(B)
            for (scale, parts) in ((2.0f0, 1), (2.0f0, 3), (0.5f0, 3))
                layer = TileKernels.Layer(w, b, scale, TileKernels.relu, parts)
                quiet(() -> @npu grid = (16,) TileKernels.struct_layer!(y, layer, x, nt.Constant((64, 4, 64))))
                @test Array(y) == BFloat16.(relu.(parts .* (Float32.(W) * Float32.(X)) .+ Float32.(B)) .* scale)
            end
            # The first columns of the weights and rows of `x`, as views.
            let (M, K, N) = (64, 64, 32)
                W, X = BFloat16.(rand(-2:2, M, K)), BFloat16.(rand(-2:2, K, N))
                y = NPUArray{Float32}(undef, M, N)
                quiet(() -> @npu grid = (2,) TileKernels.part_products!(y, NPUArray(W), NPUArray(X), nt.Constant(48), nt.Constant((32, 16, 64))))
                @test Array(y) == Float32.(W[:, 1:48]) * Float32.(X[1:48, :])
            end
            # Parts and inserts as in cuTile.jl.
            let x = BFloat16.(rand(-8:8, 16, 64))
                y = NPUArray{BFloat16}(undef, 16, 64)
                quiet(() -> @npu grid = (1,) TileKernels.quadrants!(y, NPUArray(x)))
                expected = hcat(x[:, 49:64], x[:, 33:48], x[:, 1:16], x[:, 17:32])
                expected[3:4, 7] = x[9:10, 3]
                expected[3, 5] = 7
                @test Array(y) == expected
                y1, y2 = NPUArray{BFloat16}(undef, 16, 32), NPUArray{BFloat16}(undef, 16, 32)
                quiet(() -> @npu grid = (1,) TileKernels.kept_insert!(y1, y2, NPUArray(x[:, 1:32])))
                @test Array(y1) == 2 .* x[:, 1:32] && Array(y2) == hcat(2 .* x[:, 1:16], zeros(BFloat16, 16, 16))
            end
            # Sums of `Int8` in blocks, and every use of them.
            let (M, K, N) = (64, 64, 32)
                W, X, b = rand(Int8(-3):Int8(3), M, K), rand(Int8(-3):Int8(3), K, N), rand(Int32(-9):Int32(9), M)
                S = Int32.(W) * Int32.(X)
                y, s = NPUArray{Int32}(undef, M, N), NPUArray{Int32}(undef, M, N)
                odd(j) = isodd(cld(j, 16))
                indexed = copy(S)
                for i in 1:32:M, j in 1:16:N
                    indexed[i + 1, j + 2] = S[i, j]
                end
                part = zeros(Int32, M, N)
                for j in 1:16:N
                    part[:, (j + 8):(j + 15)] = 2 .* (Int32.(W) * Int32.(X[:, j:(j + 7)]))
                end
                wanted = Dict(
                    :plain => S, :loop => 3 .* S, :broadcast => 2 .* S, :indexed => indexed, :copied => S, :reshaped => S .+ 1,
                    :branch => [odd(j) ? S[i, j] : Int32(1) for i in 1:M, j in 1:N], :read_in_loop => 2 .* S .+ 2, :part => part,
                    :stored_and_biased => S .+ b,
                )
                for (how, values) in wanted
                    quiet(() -> @npu grid = (2,) TileKernels.int8_uses!(y, s, NPUArray(W), NPUArray(X), NPUArray(b), nt.Constant(how), nt.Constant((32, 16, 64))))
                    @test Array(y) == values
                    how === :stored_and_biased && @test Array(s) == S
                end
            end
            message = kernel_error(() -> @npu grid = (16,) TileKernels.first_of!(y, ntuple(_ -> NPUArray(X), 15), nt.Constant((64, 4))))
            @test occursin("this launch has 16 arrays", message)
            y, x = NPUArray{BFloat16}(undef, 64, 64), NPUArray(ints(64, 128))
            X = Array(x)
            # Tiles of ones and of a number.
            quiet(() -> @npu grid = (4,) TileKernels.plus_one!(y, x, nt.Constant((64, 16))))
            @test Array(y) == BFloat16.(2 .* (Float32.(X[:, 1:64]) .+ 1))
        end

        @testset "matrices in low precision, of any size" begin
            # Packed, in blocks and in microfloats, and products of `Int8`.
            for (M, K, N) in [(128, 64, 32), (160, 128, 40), (97, 80, 40), (40, 100, 64)]
                small(dims...) = Float32.(rand(-2:2, dims...))
                X, y = small(K, N), NPUArray{Float32}(undef, M, N)
                for make in (
                        W -> NPUArray(Microfloats.Float8_E4M3FN.(W)), QuantizedMatrix{Packed{Microfloats.Float4_E2M1FN}},
                        QuantizedMatrix{Packed{Microfloats.Float6_E2M3FN}}, QuantizedMatrix{MX{Microfloats.Float6_E2M3FN}}, QuantizedMatrix{MX{Int8}},
                    )
                    W = make(small(M, K))
                    quiet(() -> @npu grid = (cld(N, 4),) TileKernels.any_product!(y, W, NPUArray(BFloat16.(X)), Float32, nt.Constant((64, 4, 32))))
                    @test Array(y) == Float32.(Array(W)) * X
                end
                W, X, y = rand(Int8, M, K), rand(Int8, K, N), NPUArray{Int32}(undef, M, N)
                for tiles in ((64, 8, 40), (32, 16, 72))
                    quiet(() -> @npu grid = (cld(N, tiles[2]),) TileKernels.any_product!(y, NPUArray(W), NPUArray(X), Int32, nt.Constant(tiles)))
                    @test Array(y) == Int32.(W) * Int32.(X)
                end
            end
        end

        @testset "functions without `!` leave their arguments" begin
            W, X, R = ints(32, 64), ints(64, 64), ints(32, 64)
            ys = [NPUArray{BFloat16}(undef, 32, 64) for _ in 1:3]
            y4, w, x, r = NPUArray{BFloat16}(undef, 64, 64), NPUArray(W), NPUArray(X), NPUArray(R)
            quiet(() -> @npu grid = (4,) TileKernels.kept_copies!(ys..., y4, w, x, r, nt.Constant((32, 16, 64))))
            product = Float32.(W) * Float32.(X)
            @test all(y -> Array(y) == BFloat16.(product), ys)
            @test Array(y4) == BFloat16.(repeat(product .+ Float32.(R), 2, 1))
            # A sum of three products that a loop carries, stored twice.
            W, X = ints(32, 192), ints(192, 64)
            y, z, w, x = ys[1], ys[2], NPUArray(W), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.carried!(y, z, w, x, nt.Constant((32, 16, 64))))
            @test Array(y) == Array(z) == BFloat16.(Float32.(W) * Float32.(X))
            # Sums of the tiles of rows that a loop carries as broadcasts.
            X = ints(96, 64)
            x, F = NPUArray(X), Float32.(X)
            quiet(() -> @npu grid = (4,) TileKernels.summed!(y, x, nt.Constant((32, 16))))
            @test Array(y) == BFloat16.(F[1:32, :] .+ F[33:64, :] .+ F[65:96, :])
            quiet(() -> @npu grid = (4,) TileKernels.summed_with_column!(y, x, nt.Constant((32, 16))))
            want = zeros(Float32, 32, 64)
            for i in 1:3, j in 1:4
                columns = (16j - 15):(16j)
                want[:, columns] .= want[:, columns] .+ F[(32i - 31):(32i), columns] .+ want[:, first(columns)]
            end
            @test Array(y) == BFloat16.(want)
            # The sum of before, stored after the new one is made.
            y3 = NPUArray{BFloat16}(undef, 96, 64)
            quiet(() -> @npu grid = (4,) TileKernels.summed_and_used!(y3, x, nt.Constant((32, 16))))
            @test Array(y3) == BFloat16.(vcat(zeros(Float32, 32, 64), F[1:32, :], F[1:32, :] .+ F[33:64, :]))
            z = NPUArray{BFloat16}(undef, 32, 64)
            # Two tiles that the three iterations of a loop exchange.
            quiet(() -> @npu grid = (4,) TileKernels.exchanged!(y, z, x, nt.Constant((32, 16))))
            @test all(iszero, Array(y)) && Array(z) == X[1:32, :]
            # A tile that a loop starts with, used after the loop.
            W, X = ints(32, 192), ints(192, 64)
            w, x = NPUArray(W), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.exchanged_sum!(y, w, x, nt.Constant((32, 16, 64))))
            a, b = zeros(Float32, 32, 64), zeros(Float32, 32, 64)
            for p in 1:3
                a, b = b, a .+ Float32.(W[:, (64p - 63):(64p)]) * Float32.(X[(64p - 63):(64p), :])
            end
            @test Array(y) == BFloat16.(a .+ b)
            quiet(() -> @npu grid = (4,) TileKernels.carried_and_kept!(y, w, x, nt.Constant((32, 16, 64))))
            @test Array(y) == BFloat16.(Float32.(W) * Float32.(X))
        end

        @testset "broadcasts one after the other" begin
            A, B, R = Float32.(ints(32, 64)), Float32.(ints(32, 64)), Float32.(ints(1, 64))
            y, a, b, r = NPUArray{Float32}(undef, 32, 64), NPUArray(A), NPUArray(B), NPUArray(R)
            quiet(() -> @npu grid = (4,) TileKernels.chained!(y, a, b, r, 3.0f0, nt.Constant((32, 16))))
            T = A .+ B
            @test isapprox(Array(y), (max.(T, A) .- R .+ 3.0f0) .* T; rtol = 1.0f-6)
            quiet(() -> @npu grid = (4,) TileKernels.chained_column!(y, a, nt.Constant((32, 16))))
            @test isapprox(Array(y), (A .+ 1.0f0) .* repeat(A[:, 1:16:end]; inner = (1, 16)); rtol = 1.0f-6)
            for apart in (true, false)
                quiet(() -> @npu grid = (4,) TileKernels.chained_halves!(y, a, nt.Constant(apart), nt.Constant((32, 16))))
                left, right = A[:, [c for c in 1:64 if (c - 1) % 16 < 8]], A[:, [c for c in 1:64 if (c - 1) % 16 >= 8]]
                expected = similar(A)
                expected[:, [c for c in 1:64 if (c - 1) % 16 < 8]] = apart ? left .+ right : left .+ 1.0f0
                expected[:, [c for c in 1:64 if (c - 1) % 16 >= 8]] = left .- right
                @test Array(y) == expected
            end
            quiet(() -> @npu grid = (4,) TileKernels.doubled_columns!(y, a, nt.Constant((32, 16))))
            @test isapprox(Array(y), 2 .* A; rtol = 1.0f-6)
            both = NPUArray{Float32}(undef, 64, 64)
            quiet(() -> @npu grid = (4,) TileKernels.inserted_between!(both, a, b, nt.Constant((32, 16))))
            @test Array(both) == vcat(A .+ B, A .- B)
        end

        @testset "parts of narrow tiles at any row" begin
            X = rand(rng, -9:9, 64, 16)
            y, x = NPUArray{Float32}(undef, 32, 16), NPUArray(BFloat16.(X))
            quiet(() -> @npu grid = (4,) TileKernels.rows_apart!(y, x, nt.Constant(TileKernels.wide_sum), nt.Constant((32, 4, 64))))
            @test Array(y) == X[2:33, :] .+ X[10:41, :] .+ X[20:51, :]
            X = rand(rng, -9:9, 128, 16)
            y, x = NPUArray{Int16}(undef, 64, 16), NPUArray(Int16.(X))
            quiet(() -> @npu grid = (4,) TileKernels.rows_apart!(y, x, nt.Constant(TileKernels.tripled_sum), nt.Constant((64, 4, 128))))
            @test Array(y) == 3 .* X[2:65, :] .+ X[41:104, :]
        end

        @testset "code that needs more than a bank of stack" begin
            A, B = Float32.(rand(rng, -9:9, 64, 64)), Float32.(rand(rng, -9:9, 64, 64))
            y, a, b = NPUArray{Float32}(undef, 64, 64), NPUArray(A), NPUArray(B)
            call = IRON.tile_call(TileKernels.broadcast_of!, (y, a, b, nt.Constant(TileKernels.sixty_kept_sum), nt.Constant((64, 16))); grid = (4,))
            quiet(() -> IRON.launch_tiles([call]; options = IRON.TileOptions()))
            @test Array(y) == -899 .* (A .+ B) .^ 2
            design = IRON.compiled_tile_design(IRON.TileKernel[IRON.analyzed(call)]; options = IRON.TileOptions())
            @test all(w -> w.stack_size == design.design.most_stack > 16384, design.compiled.program.runtime.workers)
        end

        @testset "code that does not fit a core is built again without unrolled loops" begin
            X, W = rand(rng, -4:4, 736, 32), rand(rng, -4:4, 64, 1)
            y, x, w = NPUArray{Float32}(undef, 672, 32), NPUArray(BFloat16.(X)), NPUArray(BFloat16.(W))
            quiet(() -> @npu grid = (32,) TileKernels.long_loops!(y, x, w))
            @test Array(y) == sum(X[k:(k + 671), :] .* W[k] for k in 1:40)
            # The design with unrolled loops does not fit, which is kept, and it is not built again to find that.
            kernel = IRON.analyzed(only(IRON.launched_calls(TileKernels.long_loops!, (y, x, w); grid = (32,))))
            @test_throws IRON.ProgramOverflow IRON.compiled_design(IRON.TileDesign(IRON.core_plans([kernel]); rows = false, held = 1, kept = false))
        end

        @testset "the transfers of a few iterations of a loop are waited for together" begin
            # Every number of iterations around the batches of three, and many, with a last batch
            # of one, of two and of three; on two streams and on three, on one core of a column and on four.
            for cores in (8, 32), trips in (1:10..., 95, 96, 97)
                X, S = rand(rng, Int16, cores * 64, 16trips), rand(rng, Int16, 64, 16trips)
                y, x, s = NPUArray{Int16}(undef, size(X)), NPUArray(X), NPUArray(S)
                quiet(() -> @npu grid = (cores,) TileKernels.rows_moved!(y, x, nt.Constant((64, 16))))
                @test Array(y) == X
                quiet(() -> @npu grid = (cores,) TileKernels.rows_added!(y, x, s, nt.Constant((64, 16))))
                @test Array(y) == X .+ repeat(S, cores)
            end
        end

        @testset "a power with a literal exponent in a broadcast" begin
            A, B = Float32.(rand(rng, -9:9, 16, 64)), Float32.(rand(rng, -9:9, 16, 64))
            y, a, b = NPUArray{Float32}(undef, 16, 64), NPUArray(A), NPUArray(B)
            quiet(() -> @npu grid = (4,) TileKernels.broadcast_of!(y, a, b, nt.Constant(TileKernels.squared_sum), nt.Constant((16, 16))))
            @test Array(y) == A .^ 2 .+ B
        end

        @testset "numbers that no `BFloat16` is equal to as bounds" begin
            # Each number is rounded to a `BFloat16` first. The middle of two goes to the even one.
            X = [BFloat16[NaN, Inf, -Inf, 0, -0.0, 1, -1, 1.0078125, 1.015625, 0.9921875, -1.0078125, -1.015625]; BFloat16.(range(-3.0f0, 3.0f0; length = 244))]
            x, y = NPUArray(repeat(X, 1, 4)), NPUArray{BFloat16}(undef, 256, 4)
            for (lo, hi) in ((-1.005f0, 1.0117f0), (1.00390625f0, 1.01171875f0), (-Inf32, 1.0f-45))
                f(a, b) = clamp.(a, lo, hi)
                quiet(() -> @npu grid = (4,) TileKernels.broadcast_of!(y, x, x, nt.Constant(f), nt.Constant((256, 1))))
                right = clamp.(X, BFloat16(lo), BFloat16(hi))
                @test all(g -> all(i -> isnan(X[i]) || Array(y)[i, g] == right[i], eachindex(X)), 1:4)
            end
        end

        @testset "several vectors in an iteration of a broadcast" begin
            # The same bits as the loop of one vector an iteration, for every way the vectors divide.
            for (T, shape) in ((Float32, (16, 32)), (Float32, (64, 8)), (Float32, (64, 1)), (Float32, (16, 9)), (Float32, (16, 6)), (Float32, (16, 7)), (Int8, (64, 16)))
                A, B = T.(rand(rng, -9:9, shape[1], 4 * shape[2])), T.(rand(rng, -9:9, shape[1], 4 * shape[2]))
                y, a, b = NPUArray{T}(undef, size(A)...), NPUArray(A), NPUArray(B)
                f, tiles = nt.Constant(TileKernels.relu_sum), nt.Constant(shape)
                quiet(() -> @npu grid = (4,) TileKernels.unrolled_broadcast_of!(y, a, b, f, tiles))
                several = Array(y)
                quiet(() -> @npu grid = (4,) TileKernels.broadcast_of!(y, a, b, f, tiles))
                @test several == max.(A .+ B, zero(T)) && reinterpret(UInt8, several) == reinterpret(UInt8, Array(y))
                # Two stages, of which one asks for it.
                z = NPUArray{T}(undef, size(A)...)
                quiet(() -> @npu TileKernels.one_unrolled!(y, z, a, b, TileKernels.relu_sum, shape))
                @test Array(y) == max.(several .+ B, zero(T))
            end
        end

        @testset "lanes of a broadcast" begin
            # 64 lanes of `Int8`, 32 of `Int16` and of `BFloat16`.
            for (T, f) in ((Int8, TileKernels.relu_sum), (Int16, TileKernels.difference), (BFloat16, TileKernels.relu_sum), (BFloat16, TileKernels.scaled_sum))
                A, B = T.(rand(rng, -9:9, 64, 64)), T.(rand(rng, -9:9, 64, 64))
                y, a, b = NPUArray{T}(undef, 64, 64), NPUArray(A), NPUArray(B)
                quiet(() -> @npu grid = (4,) TileKernels.broadcast_of!(y, a, b, nt.Constant(f), nt.Constant((64, 16))))
                @test Array(y) == (f === TileKernels.scaled_sum ? BFloat16.(Float32.(A) .* 0.5f0 .+ Float32.(B)) : f(A, B))
            end
        end

        @testset "lanes that are widened where they are used" begin
            # The products are exact, and rounded once.
            A, B = BFloat16.(rand(rng, -9:9, 64, 4)), BFloat16.(rand(rng, -9:9, 64, 4))
            y, a, b = NPUArray{BFloat16}(undef, 64, 16), NPUArray(repeat(A, 1, 4)), NPUArray(repeat(B, 1, 4))
            X = Float32.(A)
            product = BFloat16.(X .* sum(X))
            for (f, right) in (
                    TileKernels.by_its_sum => product, TileKernels.by_its_sum_flat => product,
                    TileKernels.by_its_sum_in_part => [A[:, 1:2] product[:, 3:4]],
                    TileKernels.by_its_sum_after => BFloat16.(X .* sum(X) .+ Float32.([B[:, 1:2] A[:, 3:4]])),
                    TileKernels.by_its_sum_changed => BFloat16.(X .* sum(X) .+ (X .+ Float32.(B))),
                )
                quiet(() -> @npu grid = (4,) TileKernels.broadcast_of!(y, a, b, nt.Constant(f), nt.Constant((64, 4))))
                @test Array(y) == repeat(right, 1, 4)
            end
        end

        @testset "parts whose rows are no whole vectors" begin
            # Rows of a multiple of 8 elements, and of 12 and 20, an even number of them, are copied
            # a register at a time, and others an element at a time. The rows of a tile may be one register or more.
            # Its columns may start at no register in memory, which loads are then taken apart for.
            for (T, size, shape, starts) in (
                        (BFloat16, (32, 12), (24, 8), ((1, 1), (6, 3), (9, 5))), (BFloat16, (32, 12), (8, 4), ((6, 3), (25, 9))),
                        (BFloat16, (32, 12), (24, 6), ((6, 3),)), (BFloat16, (32, 12), (24, 1), ((9, 12),)),
                        (BFloat16, (32, 12), (12, 8), ((6, 3), (21, 5))), (BFloat16, (32, 12), (20, 4), ((13, 9),)),
                        (BFloat16, (64, 9), (40, 8), ((6, 2), (25, 1))), (BFloat16, (32, 12), (7, 6), ((6, 3),)),
                        (BFloat16, (16, 12), (8, 4), ((6, 3),)), (BFloat16, (16, 12), (12, 8), ((1, 1), (4, 3), (1, 2))),
                        (BFloat16, (8, 12), (4, 8), ((1, 1), (5, 5), (2, 2))), (Int16, (16, 12), (12, 8), ((1, 2),)),
                        (Int8, (32, 12), (24, 8), ((2, 2),)), (UInt8, (16, 12), (8, 8), ((1, 4),)),
                        (Float32, (8, 12), (6, 8), ((1, 2),)), (Int32, (4, 12), (2, 8), ((2, 2),)),
                        # An odd number of rows.
                        (BFloat16, (32, 24), (13, 16), ((1, 1), (6, 5))), (BFloat16, (32, 40), (7, 40), ((6, 1),)),
                        (BFloat16, (64, 24), (41, 24), ((1, 1), (6, 1))), (BFloat16, (32, 24), (1, 24), ((9, 1),)),
                        (BFloat16, (32, 12), (31, 8), ((1, 2),)), (BFloat16, (16, 24), (13, 8), ((2, 3),)),
                    ), first in starts
                G = 4
                X = T.(reshape(1:(prod(size) * G), size[1], :) .% 121)
                x, y, z = NPUArray(X), (NPUArray{T}(undef, 1, prod(shape) * G) for _ in 1:2)...
                quiet(() -> @npu grid = (G,) TileKernels.dense_part!(y, z, x, nt.Constant(first), nt.Constant(shape), nt.Constant(size)))
                right = [vec(X[(first[1] - 1) .+ (1:shape[1]), (g * size[2] + first[2] - 1) .+ (1:shape[2])]) for g in 0:(G - 1)]
                @test vec(Array(y)) == vec(Array(z)) == reduce(vcat, right)
            end
        end

        @testset "first rows of a tile of whole registers" begin
            # Rows that start and end anywhere in the registers of the part: the rows behind them stay.
            for (T, M, U, N) in (
                    (BFloat16, 32, 28, 28), (BFloat16, 32, 12, 12), (BFloat16, 32, 7, 6), (BFloat16, 64, 40, 5), (BFloat16, 64, 34, 3),
                    (Float32, 16, 13, 4), (Int8, 64, 60, 3), (Int8, 128, 100, 5),
                    # In whole registers, with what `U * N` leaves of the last one: 1, 2 or 3 quarters or nothing.
                    (Int8, 64, 60, 4), (Int8, 128, 100, 4), (BFloat16, 64, 36, 2), (BFloat16, 32, 28, 8), (BFloat16, 32, 12, 2), (Float32, 32, 21, 4),
                )
                X = T.(rand(rng, -9:9, U, 4N))
                y, x = NPUArray{T}(undef, M, 4N), NPUArray(X)
                quiet(() -> @npu grid = (4,) TileKernels.first_rows!(y, x, nt.Constant((M, U, N))))
                @test Array(y) == [X; fill(T(7), M - U, 4N)]
            end
        end

        @testset "reductions over any dimensions" begin
            # Every way a dimension is reduced (see the test of `reduction_steps`), and every element type: whole
            # vectors apart, neighbors by shuffles, pieces of no whole vectors, an element at a time, and two of these.
            for (T, shape, dims) in (
                    (Float32, (2, 16, 2, 4, 3), (1, 3)), (Float32, (6, 16), 1), (Float32, (32, 16), (1, 2)), (Float32, (24, 4), 2),
                    (BFloat16, (16, 6), 2), (BFloat16, (2, 12, 2, 8), (1, 3)), (BFloat16, (24, 2, 6), 2), (Int32, (5, 4), 1),
                    (Int16, (12, 3, 8), 2), (Int16, (4, 8, 2), 2), (UInt16, (6, 6), 1), (Int8, (8, 8, 4), (1, 3)),
                    (UInt8, (24, 3, 8), 2), (UInt8, (128, 4), 1), (UInt8, (12, 4), 2), (Float32, (12, 16), 2),
                )
                n, m = prod(shape), prod(nt.reduction_steps(T, shape, dims)[2])
                # Small whole numbers: sums are exact in every type, and many values are equal. The results of a
                # core are whole words of 32 bits.
                X = T.(rand(rng, (T <: Unsigned ? (0:5) : (-3:3)), n, 4))
                x, s, hi, lo = NPUArray(X), (NPUArray{T}(undef, m, 4) for _ in 1:3)...
                quiet(() -> @npu grid = (4,) TileKernels.reductions!(s, hi, lo, x, nt.Constant(shape), nt.Constant(dims), nt.Constant(n), nt.Constant(m)))
                # The sum of integers wraps, as the type of the tile does.
                typed(v) = T <: Integer ? v .% T : T.(v)
                expected(op) = reduce(hcat, [vec(typed(op(reshape(Int.(X[:, g]), shape); dims))) for g in 1:4])
                @test Array(s) == expected(sum) && Array(hi) == expected(maximum) && Array(lo) == expected(minimum)
            end
            # A sum of `BFloat16` is rounded once, however it is reduced: positive numbers show each rounding.
            for (shape, dims) in (
                    ((64, 8, 2), (1, 2)), ((64, 16), 1), ((16, 60), 2), ((2, 64, 4), 1), ((2, 64, 4), (1, 3)),
                    ((4, 96), 1), ((6, 32), 1), ((12, 16), 2), ((64, 4), 3), ((24, 8, 6), 2),
                )
                n, m = prod(shape), prod(nt.reduction_steps(Float32, shape, dims)[2])
                X = BFloat16.(1 .+ rand(rng, Float32, n, 4))
                x, s, hi, lo = NPUArray(X), (NPUArray{BFloat16}(undef, m, 4) for _ in 1:3)...
                quiet(() -> @npu grid = (4,) TileKernels.reductions!(s, hi, lo, x, nt.Constant(shape), nt.Constant(dims), nt.Constant(n), nt.Constant(m)))
                exact = reduce(hcat, [vec(sum(reshape(Float64.(X[:, g]), shape); dims)) for g in 1:4])
                @test all(abs.(Array(s) .- exact) .<= 0.51 .* eps.(BFloat16.(exact)))
            end
        end

        @testset "reductions, searches and transposes" begin
            # The first `NaN` is found before any other element, whatever its sign and bits.
            nans = reinterpret.(Float32, [0x7fc00000, 0xffc00000, 0x7f810000, 0xffff0000])
            for M in (16, 48)
                X = rand(rng, BFloat16.(-2:2), M, 4)
                X[rand(rng, 1:M, 3), 2] .= BFloat16.(rand(rng, nans, 3))
                X[M, 3] = -BFloat16(NaN)
                high, low = NPUArray{Int32}(undef, 1, 4), NPUArray{Int32}(undef, 1, 4)
                quiet(() -> @npu grid = (4,) TileKernels.converted_classes!(high, low, NPUArray(X), nt.Constant((M, 1))))
                @test Array(high) == Int32.(first.(Tuple.(argmax(X; dims = 1))))
                @test Array(low) == Int32.(first.(Tuple.(argmin(X; dims = 1))))
            end
            X = Float32.(rand(rng, -3:3, 32, 64))
            X[rand(rng, eachindex(X), 30)] = rand(rng, nans, 30)
            x = NPUArray(X)
            index, value = NPUArray{Int32}(undef, 1, 64), NPUArray{Float32}(undef, 1, 64)
            quiet(() -> @npu grid = (4,) TileKernels.largest_of_columns!(index, value, x, nt.Constant((32, 16))))
            @test isequal(Array(value), maximum(X; dims = 1)) && Array(index) == Int32.(first.(Tuple.(argmax(X; dims = 1))))
            index, value = NPUArray{Int32}(undef, 32, 4), NPUArray{Float32}(undef, 32, 4)
            quiet(() -> @npu grid = (4,) TileKernels.smallest_of_rows!(index, value, x, nt.Constant((32, 16))))
            parts = [X[:, (16j - 15):(16j)] for j in 1:4]
            @test isequal(Array(value), hcat((minimum(p; dims = 2) for p in parts)...))
            @test Array(index) == hcat((Int32.(last.(Tuple.(argmin(p; dims = 2)))) for p in parts)...)
            for T in (Float32, Int32)
                # Few values, so that many are equal: the first is found.
                X = T.(rand(rng, -3:3, 32, 64))
                x = NPUArray(X)
                index, value = NPUArray{Int32}(undef, 1, 64), NPUArray{T}(undef, 1, 64)
                index4 = NPUArray{Int32}(undef, 1, 4)
                quiet(() -> @npu grid = (4,) TileKernels.largest_of_columns!(index, value, x, nt.Constant((32, 16))))
                @test Array(value) == maximum(X; dims = 1) && Array(index) == Int32.(first.(Tuple.(argmax(X; dims = 1))))
                quiet(() -> @npu grid = (4,) TileKernels.classes!(index, x, nt.Constant((32, 16))))
                @test Array(index) == Int32.(first.(Tuple.(argmax(X; dims = 1))))
                # The searches without a `NaN` find the same.
                place(search, A, d) = Int32.(getindex.(Tuple.(search(A; dims = d)), d))
                quiet(() -> @npu grid = (4,) TileKernels.fast_of_columns!(index, value, x, nt.Constant((32, 16))))
                @test Array(value) == maximum(X; dims = 1) && Array(index) == place(argmax, X, 1) .+ 1000 .* place(argmin, X, 1)
                index, value = NPUArray{Int32}(undef, 32, 4), NPUArray{T}(undef, 32, 4)
                quiet(() -> @npu grid = (4,) TileKernels.fast_of_rows!(index, value, x, nt.Constant((32, 16))))
                parts = [X[:, (16j - 15):(16j)] for j in 1:4]
                @test Array(value) == hcat((minimum(p; dims = 2) for p in parts)...)
                @test Array(index) == hcat((place(argmin, p, 2) .+ 1000 .* place(argmax, p, 2) for p in parts)...)
                # Columns of one vector, of an odd number of them and of many, with the extremes of the type.
                extremes = T === Int32 ? T[typemin(T), typemax(T), -1, 0] : T[-Inf, Inf, -0.0, 0.0]
                for M in (16, 48, 1024), values in (T.(-3:3), T.(-9:-5), T[7], extremes)
                    X2 = rand(rng, values, M, 4)
                    quiet(() -> @npu grid = (4,) TileKernels.classes!(index4, NPUArray(X2), nt.Constant((M, 1))))
                    @test Array(index4) == Int32.(first.(Tuple.(argmax(X2 .+ zero(T); dims = 1))))
                end
                index, value = NPUArray{Int32}(undef, 32, 4), NPUArray{T}(undef, 32, 4)
                quiet(() -> @npu grid = (4,) TileKernels.smallest_of_rows!(index, value, x, nt.Constant((32, 16))))
                parts = [X[:, (16j - 15):(16j)] for j in 1:4]
                @test Array(value) == hcat((minimum(p; dims = 2) for p in parts)...)
                @test Array(index) == hcat((Int32.(last.(Tuple.(argmin(p; dims = 2)))) for p in parts)...)
                y = NPUArray{T}(undef, 32, 64)
                quiet(() -> @npu grid = (4,) TileKernels.reduced!(y, x, nt.Constant((32, 16))))
                @test Array(y) == hcat(((p .- minimum(p)) .+ sum(p; dims = 1) for p in parts)...)
                y = NPUArray{T}(undef, 64, 32)
                quiet(() -> @npu grid = (4,) TileKernels.transposed!(y, x, nt.Constant((32, 16))))
                @test Array(y) == permutedims(X)
            end
        end

        @testset "transposes by shuffles" begin
            # Every bit pattern, those of a NaN too: the lanes are moved and not computed with.
            for (T, tiles) in ((Int8, (64, 64)), (Int8, (64, 8)), (BFloat16, (32, 32)), (BFloat16, (2, 96)), (BFloat16, (96, 2)), (Int16, (16, 16)), (Float32, (64, 4)), (Int32, (48, 16)))
                (M, N), bits = tiles, T === BFloat16 ? UInt16 : T === Float32 ? UInt32 : T
                X = rand(Xoshiro(5), bits, M, 4N)
                x, y = NPUArray(collect(reinterpret(T, X))), NPUArray{T}(undef, 4N, M)
                quiet(() -> @npu grid = (4,) TileKernels.transposed!(y, x, nt.Constant(tiles)))
                @test reinterpret(bits, Array(y)) == reduce(vcat, [permutedims(X[:, ((g - 1) * N + 1):(g * N)]) for g in 1:4])
            end
        end

        @testset "a tile that a loop makes anew" begin
            X, W = ints(32, 64), ints(32, 32)
            y, x, w = NPUArray{Float32}(undef, 32, 64), NPUArray(X), NPUArray(W)
            for repeats in (0, 1, 3)
                quiet(() -> @npu grid = (4,) TileKernels.made_anew!(y, x, w, repeats, nt.Constant((32, 16))))
                @test Array(y) == (repeats == 0 ? zeros(Float32, 32, 64) : 2 .* (Float32.(W) * Float32.(X)))
            end
        end

        @testset "a tile that `ifelse` picks" begin
            # Each core computes 8 tiles, and gets the next ones while it does.
            X, W = ints(32, 4096), ints(32, 16)
            y, x, w = NPUArray{BFloat16}(undef, 32, 4096), NPUArray(X), NPUArray(W)
            for n in (2, 3)
                quiet(() -> @npu grid = (256,) TileKernels.picked!(y, x, w, n, nt.Constant((32, 16))))
                @test Array(y) == (n > 2 ? X : repeat(W, 1, 256)) .* 32
            end
        end

        @testset "rows of a tile that are inserted" begin
            for (T, rows) in ((Float32, 32), (Float32, 24), (Int8, 64), (BFloat16, 8))
                X = T.(rand(rng, -9:9, rows, 64))
                y, x = NPUArray{T}(undef, 2rows, 64), NPUArray(X)
                quiet(() -> @npu grid = (4,) TileKernels.inserted_rows!(y, x, nt.Constant((rows, 16))))
                @test Array(y) == vcat(X, X)
            end
        end

        @testset "parts of a tile at a step" begin
            for (T, border) in ((Float32, 16), (BFloat16, 32), (Int16, 32), (Int8, 64))
                X = T.(rand(rng, -9:9, 64 + border, 64))
                y, x = NPUArray{T}(undef, 64, 64), NPUArray(X)
                quiet(() -> @npu grid = (4,) TileKernels.larger_below!(y, x, nt.Constant((64, 16, border))))
                @test Array(y) == max.(X[1:64, :], X[2:65, :])
                quiet(() -> @npu grid = (4,) TileKernels.stencil!(y, x, nt.Constant((64, 16, border))))
                @test Array(y) == X[1:64, :] .+ X[3:66, :] .- X[2:65, :] .- X[2:65, :]
            end
            for (T, border) in ((BFloat16, 32), (Float32, 16), (Int8, 64))
                X = T.(rand(rng, -9:9, 64 + border, 8))
                y, x = NPUArray{T}(undef, 64, 24), NPUArray(X)
                quiet(() -> @npu grid = (8,) TileKernels.rows_beside!(y, x, nt.Constant((64, border))))
                @test Array(y) == reduce(hcat, [X[k:(k + 63), j] for j in 1:8 for k in (1, 2, 4)])
            end
            X = Float32.(rand(rng, -9:9, 32, 66))
            y, x = NPUArray{Float32}(undef, 32, 64), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.three_columns!(y, x, nt.Constant((32, 16))))
            @test Array(y) == X[:, 1:64] .+ X[:, 2:65] .+ X[:, 3:66]
            X = Float32.(rand(rng, -4:4, 32, 64))
            y, x = NPUArray{Float32}(undef, 32, 4), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.moving_columns!(y, x, nt.Constant((32, 16))))
            @test Array(y) == hcat((sum(4 .* X[:, c] .* X[:, c + 1] for c in (16j - 15):(16j - 1)) for j in 1:4)...)
        end

        @testset "parts of a tile from computed rows" begin
            for (T, tm) in ((Float32, 32), (Float32, 16), (BFloat16, 32), (BFloat16, 16), (Int32, 32), (Int16, 32), (Int16, 16), (Int8, 64), (Int8, 32), (Int8, 16))
                border = max(16, 64 ÷ sizeof(T))
                X = T.(rand(rng, -3:3, tm + border, 16))
                y, x = NPUArray{T}(undef, tm, 128), NPUArray(X)
                quiet(() -> @npu grid = (8,) TileKernels.moving_rows!(y, x, nt.Constant((tm, 16, border))))
                @test Array(y) == reduce(hcat, (sum(i -> X[(i + j - 1):(i + j + tm - 2), :], 1:9) for j in 1:8))
            end
        end

        @testset "tiles of more than two dimensions" begin
            X = BFloat16.(rand(rng, -9:9, 48, 6, 2, 4))
            y, x = NPUArray{BFloat16}(undef, 32, 24, 2, 4), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.patches_of_images!(y, x, nt.Constant((32, 4, 2))))
            @test vec(Array(y)) == vec([X[m + i - 1, k + j - 1, c, n] for m in 1:32, k in 1:4, i in 1:3, j in 1:2, c in 1:2, n in 1:4])
            X, b = BFloat16.(rand(rng, -9:9, 16, 4, 6, 4)), BFloat16.(rand(rng, -9:9, 1, 6))
            y, x, numbers = NPUArray{BFloat16}(undef, 16, 12, 6, 4), NPUArray(X), NPUArray(b)
            quiet(() -> @npu grid = (4,) TileKernels.joined_rows!(y, x, numbers, nt.Constant((16, 4, 3))))
            @test Array(y) == repeat(2 .* X .+ reshape(b, 1, 1, 6, 1), 1, 3, 1, 1)
            y = NPUArray{BFloat16}(undef, 16, 16, 6, 4)
            quiet(() -> @npu grid = (4,) TileKernels.columns_of_a_point!(y, x, nt.Constant(4)))
            @test all(n -> Array(y)[:, (4n - 3):(4n), :, n] == X[:, :, :, n] .+ 1, 1:4)
            y = NPUArray{BFloat16}(undef, 16, 8, 6, 4)
            quiet(() -> @npu grid = (4,) TileKernels.two_halves!(y, x))
            @test Array(y) == hcat(X .+ 1, .-X)
        end

        @testset "broadcasts of tiles of one row" begin
            # Whole vectors of columns, and others, of which each element is computed by itself.
            for n in (16, 32, 1, 12)
                X = Float32.(rand(rng, -9:9, 32, 8n))
                y, x = NPUArray{Float32}(undef, 32, 8n), NPUArray(X)
                quiet(() -> @npu grid = (8,) TileKernels.short_columns!(y, x, nt.Constant((32, n))))
                @test Array(y) == X .+ 2 .* sum(X; dims = 1) .- maximum(X; dims = 1)
            end
        end

        @testset "loops that start at an argument" begin
            X = rand(rng, Int32.(-100:100), 32, 32)
            x = NPUArray(X)
            tile(j) = X[:, (4j - 3):4j]
            for (a, b, last) in ((2, 5, 3), (3, 7, 8), (4, 3, 1), (8, 8, 2))
                out = NPUArray{Int32}(undef, 96, 16)
                quiet(() -> @npu grid = (4,) TileKernels.sum_from!(out, x, a, b, last, nt.Constant((32, 4))))
                none = zeros(Int32, 32, 4)
                some, steps, rest = sum(tile, a:b; init = none), sum(tile, a:2:b; init = none), sum(j -> j .* tile(j), (9 - last):8)
                @test Array(out) == reduce(hcat, [[some; steps; rest .+ j] for j in 1:4])
            end
        end

        @testset "columns that load nothing of their own" begin
            for rounds in 12:15
                W, out = rand(rng, Int32.(-9:9), 16, 8rounds), NPUArray{Int32}(undef, 16, 32rounds)
                quiet(() -> @npu grid = (4, 8rounds) TileKernels.shared_backward!(out, NPUArray(W)))
                @test Array(out) == repeat(reverse(W; dims = 2) .+ Int32(1); inner = (1, 4))
            end
        end

        @testset "rounds that are queued apart" begin
            part(A, i, j) = A[(16i - 15):16i, j]
            # Fewer rounds than a column queues, many more, and over 2000 in one column.
            for (rounds, columns) in ((2, 1), (20, 8), (105, 8), (2050, 1)), place in TileKernels.ROUND_PLACES[(rounds == 2 ? [1, 3] : 1:3)]
                G = maximum(g -> place(g, rounds), 1:rounds)
                X, W, V = rand(rng, Int32.(-9:9), 16, 4G), rand(rng, Int32.(-9:9), 16 * 6, 1), rand(rng, Int32.(-9:9), 16 * 6, 1)
                function once(x)
                    y = zero(x)
                    for g in 1:rounds, j in (4 * place(g, G) - 3):(4 * place(g, G))
                        y[:, j] = x[:, j] .+ reduce(+, (part(W, k, 1) .- 2 .* part(V, k, 1) for k in 1:(mod1(g, 7) - 1)); init = zeros(Int32, 16))
                    end
                    return y
                end
                y, z = NPUArray(zeros(Int32, 16, 4G)), NPUArray(zeros(Int32, 16, 4G))
                stages = first(IRON.program_stages(TileKernels.rounds_apart_twice!, z, y, map(NPUArray, (X, W, V))..., place, rounds))
                quiet(() -> IRON.launch_tiles(rounds > 1000 ? stages[1:1] : stages; options = IRON.TileOptions(; columns)))
                @test Array(y) == once(X)
                rounds > 1000 || @test Array(z) == once(once(X))
            end
        end

        @testset "loops whose lengths differ" begin
            for (f, bounds) in enumerate(TileKernels.TRIANGLES[1:TileKernels.CORE_TRIANGLES]), (M, K, points) in ((5, 5, 3), (3, 6, 11), (1, 1, 1))
                alone = f == 1     # a design over rows
                all(i -> last(range(bounds(i, K)...)) <= K || isempty(range(bounds(i, K)...)), 1:M) || continue
                X, W = rand(rng, Int32.(-9:9), 16K, alone ? 4 : 4points), rand(rng, Int32.(-9:9), 16M, max(K, M) + 1)
                out = NPUArray{Int32}(undef, 16M, 4points)
                quiet(() -> @npu grid = (4, points) TileKernels.triangle!(out, NPUArray(X), NPUArray(W), bounds, nt.Constant(alone)))
                x(k, j) = X[(16k - 15):16k, alone ? mod1(j, 4) : j]
                none = zeros(Int32, 16)
                @test Array(out) == reduce(
                    vcat, [reduce(hcat, [sum(k -> x(k, j) .* W[(16i - 15):16i, k], range(bounds(i, K)...); init = none) for j in 1:4points]) for i in 1:M]
                )
            end
            X, W = rand(rng, Int32.(-9:9), 80, 8), rand(rng, Int32.(-9:9), 80, 5)
            out = NPUArray{Int32}(undef, 16, 8)
            quiet(() -> @npu grid = (8,) TileKernels.pyramid!(out, NPUArray(X), NPUArray(W)))
            part(A, i, j) = A[(16i - 15):16i, j]
            pyramid = Array(out)
            for n in (0, 1, 4)
                quiet(() -> @npu grid = (8,) TileKernels.narrow_triangle!(out, NPUArray(X), NPUArray(W), n))
                each(i, k, j) = iseven(i + k) ? part(W, k, i) : -part(X, i, j)
                @test Array(out) == reduce(hcat, [reduce(+, (each(i, k, j) for i in 1:n for k in 1:i); init = zeros(Int32, 16)) for j in 1:8])
            end
            # Lengths that depend on the point, on the axes or divided, and points without an iteration.
            A, B = rand(rng, Int32.(-9:9), 96, 4), rand(rng, Int32.(-9:9), 96, 9)
            for bounds in TileKernels.POINT_BOUNDS, once in (false, true), same in (false, true), (G, H) in ((3, 2), (2, 5)), divided in (false, once == same)
                once && same && H == 5 && continue
                out = NPUArray{Int32}(undef, 16, 4 * G * H)
                grid = divided ? (4, G * H) : (4, G, H)
                quiet(() -> @npu grid = grid TileKernels.lengths_by_point!(out, NPUArray(A), NPUArray(B), bounds, map(nt.Constant, (once, same, G, divided))...))
                term(g, h, i, k, r) = part(B, k, same ? i : g + h + i) .* (once ? 1 : part(A, k, r))
                sums(g, h, r) = reduce(+, (term(g, h, i, k, r) for i in 1:2 for k in UnitRange(bounds(g, h, i, 6)...)); init = once ? part(A, 1, r) : zeros(Int32, 16))
                @test Array(out) == reduce(hcat, [sums(g, h, r) .- isodd(g + h) .* part(B, 1, g) for r in 1:4, g in 1:G, h in 1:H])
            end
            for n in (1, 4), G in (3, 10)
                A, B = rand(rng, Int32.(-9:9), 16 * 60, 4G), rand(rng, Int32.(-9:9), 16 * 60, G)
                out = NPUArray(zeros(Int32, 16 * 60, 4G))
                quiet(() -> @npu grid = (4, G) TileKernels.last_rows!(out, NPUArray(A), NPUArray(B), n))
                @test Array(out) == [i > 16 * (60 - n * (cld(j, 4) - 1)) ? A[i, j] + B[i, cld(j, 4)] : Int32(0) for i in 1:(16 * 60), j in 1:4G]
            end
            let n = 6, m = 48, G = 10
                A, B, C = rand(rng, Int32.(-9:9), 16m, 4), rand(rng, Int32.(-9:9), 16 * n * G, 1), rand(rng, Int32.(-9:9), 16 * n * G, 1)
                out = NPUArray{Int32}(undef, 16, 4G)
                quiet(() -> @npu grid = (4, G) TileKernels.row_tiles_last!(out, NPUArray(A), NPUArray(B), NPUArray(C), n, m))
                @test Array(out) == reduce(hcat, [sum(k -> part(B, k, 1) .- part(C, k, 1), 1:(n * g)) .+ sum(i -> part(A, i, r), 1:m) for r in 1:4, g in 1:G])
            end
            # A core counts as the host does.
            counts = NPUArray{Int32}(undef, 16, length(TileKernels.RANGES), 4)
            for n in (-7, 0, 5, 16), a in (-3, 0, 2)
                quiet(() -> @npu grid = (4,) TileKernels.counts!(counts, n, a))
                @test all(==([length(range(i, n, a)) for i in 1:16, range in TileKernels.RANGES]), eachslice(Array(counts); dims = 3))
            end
            @test pyramid == reduce(hcat, [sum(part(X, k, j) .- 2 .* sum(h -> part(W, h, k), k:i) for i in 1:5 for k in 1:(i - 1)) for j in 1:8])
        end

        @testset "divisions of grid numbers" begin
            X = rand(rng, Int32.(-9:9), 16, 4)
            for G in (1, 11)
                out = NPUArray{Int32}(undef, 16 * length(TileKernels.DIVISIONS), 4, G)
                quiet(() -> @npu grid = (4, G) TileKernels.divisions!(out, NPUArray(X)))
                value(f, g) = f === last(TileKernels.DIVISIONS) ? mod1(g, G) : f(Int32(g))
                @test Array(out) == [X[mod1(i, 16), j] + value(TileKernels.DIVISIONS[cld(i, 16)], g) for i in axes(out, 1), j in 1:4, g in 1:G]
            end
        end

        @testset "products of triangular matrices" begin
            for (T, S) in ((Int8, Int32), (BFloat16, Float32)), (M, N) in ((32, 16), (128, 64), (150, 200), (256, 640)), (side, Triangular) in ((:lower, LowerTriangular), (:upper, UpperTriangular))
                L, B = rand(rng, -4:4, M, M), rand(rng, -4:4, M, N)
                # The tiles on the other side of the diagonal are not looked at.
                stored = [cld(i, 32) == cld(k, 32) ? Triangular(L)[i, k] : L[i, k] for i in 1:M, k in 1:M]
                c = NPUArray{S}(undef, M, N)
                quiet(() -> @npu grid = (4, cld(N, 64)) TileKernels.triangular!(c, NPUArray(T.(stored)), NPUArray(T.(B)), nt.Constant((32, 16)), nt.Constant(side)))
                @test Array(c) == Triangular(L) * B
            end
        end

        @testset "masks" begin
            for T in (Int32, Float32, Int16, BFloat16)
                A, B = T.(rand(rng, -2:2, 64, 16)), T.(rand(rng, -2:2, 64, 16))
                x, y, out = NPUArray(A), NPUArray(B), NPUArray{T}(undef, 64, 56)
                quiet(() -> @npu grid = (8,) TileKernels.combined_masks!(out, x, y, nt.Constant((64, 1))))
                masks = ((a, b) -> (a < b) & (a > 0), (a, b) -> (a < b) | (a > 0), (a, b) -> xor(a < b, a > 0), (a, b) -> !(a < b), <=, (a, b) -> a > 0 ? a < b : a == b, (a, b) -> (a < b) == (a > 0))
                @test Array(out) == reduce(hcat, [ifelse.(f.(A[:, j], B[:, j]), A[:, j], B[:, j]) for j in 1:8 for f in masks])
                T in (Float32, BFloat16) || continue
                out = NPUArray{T}(undef, 64, 16)
                quiet(() -> @npu grid = (8,) TileKernels.kept_masks!(out, x, y, nt.Constant((64, 2))))
                less, positive = A .< B, A .> 0
                low, high = sum(ifelse.(less, Float32.(A), 0); dims = 1), sum(ifelse.(positive, Float32.(A), 0); dims = 1)
                @test Array(out) == ifelse.(less .& .!positive, A .+ low, high)
                quiet(() -> @npu grid = (8,) TileKernels.changed_mask!(out, x, 3, 3, nt.Constant((64, 2))))
                @test Array(out) == [iseven(j) || (j > 6 ? i > 8 : i > 3) ? A[i, j] : zero(T) for i in 1:64, j in 1:16]
            end
            for (T, m, n) in ((Float32, 64, 2), (BFloat16, 32, 1), (Int16, 48, 2), (Int8, 16, 1), (UInt8, 64, 1))
                X, mask = T <: Integer ? rand(rng, T, m, 8n) : T.(rand(rng, -99:99, m, 8n)), rand(rng, Bool, m, 8n)
                others, out = NPUArray{Bool}(undef, m, 8n), NPUArray{T}(undef, m, 8n)
                quiet(() -> @npu grid = (8,) TileKernels.host_masks!(others, out, NPUArray(X), NPUArray(mask), nt.Constant((m, n))))
                @test Array(others) == .!mask && Array(out) == ifelse.(mask, X, zero(T))
            end
            X = Float32.(rand(rng, -9:9, 32, 32))
            for padded in (true, false), causal in (true, false)
                out = NPUArray{Float32}(undef, 32, 32)
                quiet(() -> @npu grid = (4,) TileKernels.masked_scores!(out, NPUArray(X), 20, nt.Constant((32, 8)), nt.Constant(padded), nt.Constant(causal)))
                @test Array(out) == [(!padded || i <= 20) && (!causal || j >= i) ? X[i, j] : -Inf32 for i in 1:32, j in 1:32]
            end
        end

        @testset "fills that nothing reads" begin
            (m, n), N = (16, 8), 32
            X = Float32.(rand(rng, -9:9, m, n * N))
            y, z, x = NPUArray{Float32}(undef, m, n * N), NPUArray{Float32}(undef, m, n * N), NPUArray(X)
            put(how, value, t) = how === :all ? t : how === :nested ? [t[:, 1:(n ÷ 2)] t[:, 1:(n ÷ 2)]] :
                how === :overlapping ? [t[:, (n ÷ 2 + 1):(n - 1)] t[:, (n ÷ 2):n]] : how === :last_column ? [t[:, 1:(n - 1)] fill(value, m)] :
                how === :one_element ? [t[:, 1:(n - 1)] [fill(5.0f0, m - 1); value]] : how === :last_pass ? [(3 .* t[:, 1] .+ t[:, n]) (4 .* t[:, 2:(n - 1)]) (3 .* t[:, n] .+ 3)] :
                [t .+ value;]
            for how in (:all, :nested, :overlapping, :last_column, :one_element, :last_pass, :read), value in (0.0f0, 7.0f0)
                quiet(() -> @npu grid = (N,) TileKernels.filled!(y, z, x, nt.Constant((m, n)), nt.Constant(value), nt.Constant(Val(how))))
                @test Array(y) == reduce(hcat, (put(how, value, X[:, (n * j - n + 1):(n * j)]) for j in 1:N))
                @test Array(z) == X .+ 99
            end
            for count in (0, 3, n)
                quiet(() -> @npu grid = (N,) TileKernels.filled_up_to!(y, x, count, nt.Constant((m, n))))
                @test Array(y) == reduce(hcat, ([X[:, (n * j - n + 1):(n * j - n + count)] fill(7.0f0, m, n - count)] for j in 1:N))
            end
        end

        @testset "tiles of two element types, and numbers" begin
            X, Z = ints(64, 64), Float32.(rand(rng, -4:4, 64, 64))
            y, x, z = NPUArray{BFloat16}(undef, 64, 64), NPUArray(X), NPUArray(Z)
            quiet(() -> @npu grid = (4,) TileKernels.mixed_types!(y, x, z, nt.Constant((64, 16))))
            @test Array(y) == BFloat16.(Float32.(X) .+ Z)
            # A `Float32` argument is sent with every launch.
            for s in (0.5f0, -3.0f0)
                quiet(() -> @npu grid = (4,) TileKernels.scaled!(y, x, s, nt.Constant((64, 16))))
                @test Array(y) == BFloat16.(Float32.(X) .* s)
            end
        end

        @testset "a program of two stages" begin
            M, K, N = 64, 128, 48
            W, X, B = ints(M, K), BFloat16.(randn(rng, Float32, K, N)), ints(M)
            h, y = NPUArray{BFloat16}(undef, K, N), NPUArray{BFloat16}(undef, M, N)
            x, wb = NPUArray(X), NPUArray(TileExamples.pack_dense(W, B))
            IRON.reset_run_counts!()
            quiet(() -> @npu TileKernels.two_layers!(h, y, x, wb))
            @test IRON.run_counts().runs == 1
            H = Array(h)
            @test isapprox(Float32.(H), layernorm(Float32.(X)); rtol = 1.0e-2, atol = 2.0e-2)
            # A sum of 128 products below 256, each addition within 1.5 units
            # in its last place of 1.5e-5.
            @test close_to(Array(y), BFloat16.(relu.(Float32.(W) * Float32.(H) .+ Float32.(B))); atol = 3.0f-3)
        end

        @testset "results in Float32, programs on one design" begin
            M, K, N = 40, 128, 16
            # Multiples of 1/64 below 8: aligning one to another drops no bits,
            # so the differences of `below_largest!` are exact.
            W, X, B = ints(M, K), BFloat16.(round.(randn(rng, Float32, K, N) .* 64) ./ 64), ints(M)
            h, y = NPUArray{BFloat16}(undef, K, N), NPUArray{Float32}(undef, 48, N)
            x, wb = NPUArray(X), NPUArray(TileExamples.pack_dense(W, B; rows = 16))
            z = NPUArray{BFloat16}(undef, K, N)
            design = quiet(() -> nt.design(() -> TileKernels.logits!(h, y, x, wb), () -> TileKernels.below_largest_program!(z, x)))
            IRON.reset_run_counts!()
            @npu design = design TileKernels.logits!(h, y, x, wb)
            @npu design = design TileKernels.below_largest_program!(z, x)
            @test IRON.run_counts().runs == 2 && IRON.run_counts().switches <= 1
            normalized(a) = Float32.(BFloat16.(layernorm(a)))
            expected = Float32.(W) * normalized(normalized(Float32.(X))) .+ Float32.(B)
            @test isapprox(Array(y)[1:M, :], expected; rtol = 1.0e-2, atol = 5.0e-2)
            @test Array(z) == BFloat16.(Float32.(X) .- maximum(Float32.(X); dims = 1))
            # A design has the kernels it was made for.
            small = NPUArray(zeros(BFloat16, 64, N))
            message = kernel_error(() -> @npu design = design TileExamples.layernorm!(small, small))
            @test occursin("was not made for the tile kernel `layernorm!`", message)
        end

        @testset "numbers of a broadcast, and what has no dot" begin
            X = ints(64, 64)
            y, z, x = NPUArray{BFloat16}(undef, 64, 64), NPUArray{BFloat16}(undef, 64, 64), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.ruled_numbers!(y, x, nt.Constant((64, 16))))
            F = Float32.(X)
            @test Array(y) == BFloat16.((F .* 2 .+ 1) .* 2)
            quiet(() -> @npu grid = (4,) TileKernels.undotted!(y, z, x, nt.Constant((64, 16))))
            @test Array(y) == BFloat16.(F .* 0.5f0)
            @test close_to(Array(z), 1 ./ sqrt.(F .* F .+ 1); atol = 0)
            quiet(() -> @npu grid = (4,) TileKernels.transcendental!(y, z, x, nt.Constant((64, 16))))
            @test close_to(Array(y), log1p.(abs.(F)) .+ sin.(F); atol = 1.0f-5)
            @test close_to(Array(z), IRON.erf.(F ./ 4) .* atan.(F, F .* F .+ 1) .+ abs.(F) .^ 1.5f0; atol = 1.0f-5)
        end

        @testset "integers known at launch, and what is computed of them" begin
            x, X = NPUArray(ints(64, 64)), rand(rng, Int32(-99):Int32(99), 64, 64)
            F = Float32.(Array(x))
            y, z, i = NPUArray{BFloat16}(undef, 64, 64), NPUArray{Int32}(undef, 64, 64), NPUArray(X)
            for n in (3, -7, Int8(-5), Int16(-300), 0xfe, true, UInt32(70000))
                quiet(() -> @npu grid = (4,) TileKernels.launch_numbers!(y, z, x, i, n))
                @test Array(y) == BFloat16.(F .* Float32(n) .+ Float32(64 + n))
                @test Array(z) == X .+ n % Int32
            end
        end

        @testset "the counter of a loop as a number" begin
            X = ints(64, 64)
            y = NPUArray{BFloat16}(undef, 64, 64)
            quiet(() -> @npu grid = (4,) TileKernels.loop_number!(y, NPUArray(X)))
            @test Array(y) == BFloat16.(10 .* Float32.(X))
        end

        @testset "positions in tiles" begin
            X = Float32.(rand(rng, -100:100, 32, 64))
            y, x = NPUArray{Float32}(undef, 32, 64), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.counted!(y, x))
            @test Array(y) == [i > j - 1 ? X[i, j] + (-1 + (i - 1) / 2) : j - 1 for i in 1:32, j in 1:64]
        end

        @testset "positions of every type" begin
            for T in (Int32, UInt32, Int16, UInt16, Int8, UInt8, Float32, BFloat16), n in (32, 20)
                y, x = NPUArray{T}(undef, n, 4), NPUArray(zeros(Float32, 32, 4))
                quiet(() -> @npu grid = (4,) TileKernels.counted_as!(y, x, nt.Constant(n), T, nt.Constant(2.0), nt.Constant(3)))
                @test Array(y) == repeat(T.(2:3:(3n - 1)), 1, 4)
            end
            for T in (Int32, Int16, UInt16, Int8, UInt8)
                X = rand(rng, T(0):T(100), 64, 4)
                y, x = NPUArray{T}(undef, 64, 4), NPUArray(X)
                quiet(() -> @npu grid = (4,) TileKernels.plus_position!(y, x))
                @test Array(y) == X .+ T.((1:4)')
            end
        end

        @testset "scaled sums of products in block floating point" begin
            A, B = BFloat16.(rand(rng, -8:8, 32, 512)), BFloat16.(rand(rng, -8:8, 64, 96))
            y, a, b = NPUArray{BFloat16}(undef, 32, 256), NPUArray(A), NPUArray(B)
            quiet(() -> @npu grid = (8,) TileKernels.scaled_sums!(y, a, b, 3))
            product(j, p) = Float32.(A[:, (64j - 63):64j]) * Float32.(B[:, (32p - 31):32p])
            @test Array(y) == BFloat16.(reduce(hcat, [product(j, 1) ./ 4 .+ product(j, 2) ./ 2 .+ product(j, 3) for j in 1:8]))
        end

        @testset "integers of other types as arguments" begin
            X = rand(rng, Int32.(-100:100), 16, 40)
            y, x = NPUArray{Int32}(undef, 16, 32), NPUArray(X)
            quiet(() -> @npu grid = (8,) TileKernels.typed!(y, x, Int32(2), Int8(-3), true))
            @test Array(y) == X[:, 9:40] .- 6
        end

        @testset "several axes past the first" begin
            for (y, z, by_head) in [(3, 5, true), (3, 5, false), (9, 4, true), (1, 6, false), (4, 16, true)]
                X, W = rand(rng, Int32.(-100:100), 64, y, z), rand(rng, Int32.(-100:100), 32, by_head ? z : y)
                out, x, w = NPUArray{Int32}(undef, 64, y, z), NPUArray(X), NPUArray(W)
                quiet(() -> @npu grid = (4, y, z) TileKernels.grouped!(out, x, w, nt.Constant(by_head)))
                sums = W[1:16, :] .+ W[17:32, :]
                @test Array(out) == [X[i, g, h] + sums[mod1(i, 16), by_head ? h : g] + 100h + g for i in 1:64, g in 1:y, h in 1:z]
            end
            for (dims, a, b) in [((2, 3, 4), (1, 2, 6), (0, 1, 0)), ((3, 1, 5), (0, 0, 1), (2, 3, 1)), ((4, 2, 1), (0, 1, 2), (0, 0, 1))]
                X, W = rand(rng, Int32.(-100:100), 64, 1 + sum(a .* (dims .- 1))), rand(rng, Int32.(-100:100), 16, 1 + sum(b .* (dims .- 1)))
                out, x, w = NPUArray{Int32}(undef, 64, dims...), NPUArray(X), NPUArray(W)
                quiet(() -> @npu grid = (4, dims...) TileKernels.by_axes!(out, x, w, nt.Constant(a), nt.Constant(b)))
                @test Array(out) == [
                    X[i, 1 + sum(a .* (p .- 1))] + W[mod1(i, 16), 1 + sum(b .* (p .- 1))] + sum((10000, 100, 1) .* p)
                        for i in 1:64, p in map(Tuple, CartesianIndices(dims))
                ]
            end
            X = rand(rng, Int32.(-100:100), 64, 12)
            for grid in ((4, 12), (4, 36)), H in (3, 12)
                out, x = NPUArray{Int32}(undef, 64, grid[2]), NPUArray(X)
                quiet(() -> @npu grid = grid TileKernels.counted_heads!(out, x, H))
                @test Array(out) == [X[i, mod1(n, H)] + 100 * cld(n, H) + mod1(n, H) for i in 1:64, n in 1:grid[2]]
            end
            # Long columns: the columns of the array take the points in turn.
            X, W = rand(rng, Int32.(-100:100), 64, 15), rand(rng, Int32.(-100:100), 1024 * 15, 64)
            out, x, w = NPUArray{Int32}(undef, 64, 3, 5), NPUArray(X), NPUArray(W)
            quiet(() -> @npu grid = (4, 3, 5) TileKernels.dealt!(out, x, w, nt.Constant(((1, 3, -3), (1, 2), 4, 1024))))
            rows(i, g, h) = 1024 * (g + 2h - 1) + mod1(i, 16)
            @test Array(out) == [X[i, 3h - 3 + g] + sum(W[rows(i, g, h), 1:16:64]) + 100h + g for i in 1:64, g in 1:3, h in 1:5]
        end

        @testset "loads in another order" begin
            X = Float32.(rand(rng, -100:100, 32, 64, 1, 2))
            y, x = NPUArray{Float32}(undef, 32, 64, 1), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.ordered!(y, x))
            @test Array(y) == X[:, :, :, 2] .+ 1
        end

        @testset "infinities in tiles" begin
            for T in (Float32, BFloat16)
                X = rand(rng, T[-Inf, Inf, 0, 1, -1, 0.5, 100, floatmax(T), -floatmax(T)], 64, 64)
                X[:, 33:64] = T.(rand(rng, -64:63, 64, 32) ./ 64)
                fs = TileKernels.INFINITE
                y, x = NPUArray{T}(undef, 64, 16, length(fs), 4), NPUArray(X)
                quiet(() -> @npu grid = (4,) TileKernels.infinite!(reshape(y, 64, :), x, nt.Constant(fs)))
                expected = [f(X[:, (16j - 15):16j], T) for f in fs, j in 1:4]
                @test isequal(Array(y), stack(expected))
            end
        end

        @testset "products whose sums start at zero" begin
            G = 8
            # Products that are written out and with a loop, of one to four columns of blocks.
            for (tm, tn, tk) in ((32, 8, 16), (16, 8, 64), (32, 16, 8), (64, 16, 48), (32, 24, 32), (48, 32, 24), (32, 32, 64), (32, 24, 72), (32, 16, 128))
                W, X = rand(rng, Int8, tm, tk), rand(rng, Int8, tk, tn * G)
                y, w, x = NPUArray{Int32}(undef, tm, tn * G), NPUArray(W), NPUArray(X)
                quiet(() -> @npu grid = (G,) TileKernels.started!(y, w, x, nt.Constant(:zeros), Int32, nt.Constant((tm, tn, tk))))
                @test Array(y) == Int32.(W) * Int32.(X)
            end
            for (T, S) in ((Int8, Int32), (BFloat16, Float32)), how in (:zeros, :twice, :ones, :read)
                numbers(dims...) = T === Int8 ? rand(rng, Int8, dims...) : ints(dims...)
                W, X = numbers(32, 32), numbers(32, 16G)
                y, w, x = NPUArray{S}(undef, 32, 16G), NPUArray(W), NPUArray(X)
                quiet(() -> @npu grid = (G,) TileKernels.started!(y, w, x, nt.Constant(how), S, nt.Constant((32, 16, 32))))
                @test Array(y) == (how === :twice ? 2 : 1) .* (S.(W) * S.(X)) .+ (how === :ones)
            end
            W, X = rand(rng, Int8, 32, 96), rand(rng, Int8, 96, 16G)
            y, w, x = NPUArray{Int32}(undef, 32, 16G), NPUArray(W), NPUArray(X)
            quiet(() -> @npu grid = (G,) TileKernels.started_before!(y, w, x, Int32, nt.Constant((32, 16, 32))))
            @test Array(y) == Int32.(W) * Int32.(X)
        end

        @testset "blocks of rows that are inserted" begin
            for (T, U, B, N) in ((BFloat16, 24, 4, 8), (BFloat16, 24, 4, 3), (BFloat16, 8, 4, 8), (BFloat16, 12, 8, 4), (BFloat16, 48, 2, 4), (Float32, 8, 4, 4), (Float32, 4, 8, 4), (Int16, 24, 4, 4), (Int8, 48, 4, 4), (Int8, 16, 4, 4))
                X = T.(rand(rng, -100:100, U * B, 4N))
                y, x = NPUArray{T}(undef, size(X)), NPUArray(X)
                quiet(() -> @npu grid = (4,) TileKernels.turned_blocks!(y, x, nt.Constant((U, B, N))))
                @test Array(y) == reshape(reverse(reshape(X, U, B, :); dims = 2), U * B, :)
            end
        end

        @testset "blocks of maxima that are inserted" begin
            X, W, B = BFloat16.(rand(rng, -2:2, 12, 12, 2, 32)), BFloat16.(rand(rng, -2:2, 5, 5, 2, 16)), BFloat16.(rand(rng, -3:3, 1, 16))
            sums = [sum(Float32.(X[i .+ (4:-1:0), j .+ (4:-1:0), :, n]) .* W[:, :, :, c]) + B[c] for i in 1:8, j in 1:8, c in 1:16, n in 1:32]
            largest = [max(maximum(sums[(2i - 1):2i, (2j - 1):2j, c, n]), 0) for i in 1:4, j in 1:4, c in 1:16, n in 1:32]
            # The second is wrong with toolchain 22.0.0+3, whose core compiler moves some loads above stores to the
            # same address. 22.0.0+4 has the fix (llvm-aie #1675).
            for f! in (TileKernels.pooled_blocks_inserted!, TileKernels.unrolled_blocks_inserted!)
                y, w, b, x = NPUArray(fill(BFloat16(99), 4, 4, 16, 32)), NPUArray(W), NPUArray(B), NPUArray(X)
                quiet(() -> @npu grid = (32,) f!(y, w, b, x))
                @test Array(y) == BFloat16.(largest)
            end
        end

        @testset "functions of rounded products" begin
            W, X = rand(rng, Int8, 64, 64), rand(rng, Int8, 64, 64)
            w, x = NPUArray(W), NPUArray(X)
            for S in (Int8, Int16), how in (:plain, :relu, :twice, :column)
                y = NPUArray{Int8}(undef, 64, 64)
                quiet(() -> @npu grid = (4, 2) TileKernels.int8_rounded!(y, w, x, 0, S, nt.Constant(how), nt.Constant(9)))
                c = clamp.((Int32.(W) * Int32.(X) .+ Int32(1 << 8)) .>> 9, typemin(S), typemax(S))
                how in (:relu, :twice) && (c = max.(c, 0))
                how === :twice && (c = min.(c .- 3, 40))
                how === :column && (c = (c .+ 1) .% S)
                @test Array(y) == (S === Int16 ? clamp.((c .+ 8) .>> 4, -128, 127) : c)
            end
        end

        @testset "products of tiles" begin
            W, X = ints(32, 64), ints(64, 64)
            y, v, u = NPUArray{BFloat16}(undef, 32, 64), NPUArray{BFloat16}(undef, 32, 4), NPUArray{BFloat16}(undef, 32, 4)
            w, x = NPUArray(W), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.products!(y, v, u, w, x, nt.Constant((32, 16, 64))))
            product = Float32.(W) * Float32.(X)
            @test Array(y) == BFloat16.(product)
            columns = product[:, 1:16:64]
            @test Array(v) == BFloat16.(columns)
            @test Array(u) == BFloat16.(2 .* columns .+ Float32.(BFloat16.(columns)))
        end

        @testset "tiles that a memory tile holds" begin
            small(T, dims...) = T === Int8 ? rand(rng, Int8(-9):Int8(9), dims...) : ints(dims...)
            # Whole objects of 128 rows, and sizes that have none. A stage with
            # more bands than the array has columns, and rows that are not whole.
            for T in (Int8, BFloat16), (M, K, N) in ((64, 256, 128), (300, 128, 64), (100, 160, 64), (32, 132, 64))
                S = T === Int8 ? Int32 : Float32
                W, X = small(T, M, K), small(T, K, N)
                y = NPUArray{S}(undef, M, N)
                tiles, b = nt.Constant((32, 16, 32, 128)), NPUArray(zeros(S, 1, N))
                K % 32 == 0 || (W[:, 129:end] .= 0)
                quiet(() -> @npu grid = (4, cld(M, 32)) TileKernels.held_product!(y, NPUArray(W), NPUArray(X), b, K ÷ 32, N ÷ 64, tiles))
                @test Array(y) == S.(W) * S.(X)
            end
        end

        @testset "tiles in block floating point" begin
            # The core rounds as the host does, bit for bit, and back exactly, but for
            # what is below `2^-126`: numbers of any magnitude, halves, outliers and
            # what is special.
            flushed(v) = abs(v) < floatmin(Float32) ? 0.0f0 : v
            any_bits(n) = reinterpret.(Core.BFloat16, rand(rng, UInt16, n))
            special = Core.BFloat16[0, -0.0f0, Inf32, NaN32, 1, prevfloat(BFloat16(2)), floatmax(BFloat16), -floatmax(BFloat16), floatmin(BFloat16), nextfloat(BFloat16(0))]
            groups = Any[
                vec(BFloat16.(randn(rng, Float32, 64, 32) .* 2.0f0 .^ rand(rng, -9:9, 64, 32))),
                BFloat16.(vec([i == 1 ? 1.0f0 + g / 128 : rand(rng, (-1, 1)) * (2 * rand(rng, 0:63) + 1) / 2.0f0^rand(rng, 7:9) for i in 1:8, g in 0:127])),
                any_bits(2048), rand(rng, special[1:6], 512), rand(rng, special[[1, 2, 5, 7, 8, 9, 10]], 512),
            ]
            # NaNs whose mantissas round up, as their bits: a conversion would change them.
            nans = zeros(UInt16, 8, 128)
            nans[3, :] = rand(rng, UInt16[0x7fff, 0xffff, 0x7f81, 0xffc0], 128)
            nans[5, 65:128] = rand(rng, UInt16[0x7fff, 0xffff, 0x3f80], 64)
            push!(groups, collect(reinterpret(Core.BFloat16, vec(nans))))
            values = reshape(reduce(vcat, groups), 64, :)
            count = size(values, 2) ÷ 16
            for D in (1, 2)
                x = D == 1 ? values : permutedims(values)
                want, tiles = BFP16Array{D}(x), D == 1 ? (64, 16) : (16, 64)
                y, z = NPUArray{BFP16{D}}(undef, size(parent(want))...), NPUArray{BFloat16}(undef, size(x)...)
                quiet(() -> @npu grid = (count,) TileKernels.rounded_to_blocks!(y, z, NPUArray(x), nt.Constant(D), nt.Constant(tiles)))
                @test reinterpret(UInt8, Array(y)) == reinterpret(UInt8, parent(want))
                @test isequal(flushed.(Float32.(Array(z))), flushed.(Float32.(BFloat16.(want))))
            end
            # Columns of 8 rows more than a multiple of 16, whose last 8 are stored a number
            # at a time. Numbers of 16 bits stored just ahead of blocks are lost without the
            # `freeze` in `store_bfp16!`.
            for rows in (24, 72)
                cores = length(values) ÷ (16 * rows)
                x = reshape(values[1:(16 * rows * cores)], rows, :)
                want = BFP16Array{1}(x)
                y, z = NPUArray{BFP16{1}}(undef, size(parent(want))...), NPUArray{BFloat16}(undef, size(x)...)
                quiet(() -> @npu grid = (cores,) TileKernels.rounded_to_blocks!(y, z, NPUArray(x), nt.Constant(1), nt.Constant((rows, 16))))
                @test reinterpret(UInt8, Array(y)) == reinterpret(UInt8, parent(want))
                @test isequal(flushed.(Float32.(Array(z))), flushed.(Float32.(BFloat16.(want))))
            end

            ints16(dims...) = BFloat16.(rand(rng, -9:9, dims...))
            # The product of the rounded factors, up to how the sums are rounded.
            close(got, X, Y) = all(isapprox.(got, Float64.(X) * Float64.(Y); rtol = 1.0e-5, atol = 1.0e-4))
            function blocked(X, Y, tiles)
                y = NPUArray{Float32}(undef, size(X, 1), size(Y, 2))
                parts, grid = size(X, 2) ÷ tiles[3], (size(Y, 2) ÷ tiles[2],)
                quiet(() -> @npu grid = grid TileKernels.block_product!(y, NPUArray(X), NPUArray(Y), parts, nt.Constant(tiles)))
                return Array(y)
            end
            for (tiles, parts) in (((32, 32, 72), 1), ((48, 16, 40), 2))
                M, tn, Kp = tiles
                K, N = parts * Kp, 4 * tn
                # Small integers are the same numbers in blocks.
                X, Y = ints16(M, K), ints16(K, N)
                @test blocked(X, Y, tiles) == Float32.(X) * Float32.(Y)
                # Others are rounded, some of them to 0 for an outlier.
                X, Y = BFloat16.(randn(rng, Float32, M, K)), BFloat16.(randn(rng, Float32, K, N))
                X[3, 5], Y[K, 2] = 1000, -300
                @test close(blocked(X, Y, tiles), BFP16Array(X; dims = 2), BFP16Array(Y; dims = 1))
                @test !isapprox(Float64.(BFP16Array(X; dims = 2)) * Float64.(BFP16Array(Y; dims = 1)), Float64.(X) * Float64.(Y); rtol = 1.0e-3)
                X[M, 9] = Inf
                got = blocked(X, Y, tiles)
                @test all(isnan, got[M, :]) && all(isfinite, got[1:(M - 1), :])
            end

            # A conversion that is kept, one of a tile that changes afterwards, and of a part.
            X, Y = ints16(64, 128), ints16(128, 64)
            product = Float32.(X) * Float32.(Y)
            y, z = NPUArray{Float32}(undef, 64, 64), NPUArray{BFloat16}(undef, 64, 64)
            quiet(() -> @npu grid = (4,) TileKernels.kept_blocks!(y, z, NPUArray(X), NPUArray(Y), 2, nt.Constant((32, 16, 128))))
            @test Array(y) == 2 .* product && Array(z) == BFloat16.(product)
            X, Y = ints16(16, 32), ints16(32, 64)
            y = NPUArray{Float32}(undef, 16, 64)
            quiet(() -> @npu grid = (4,) TileKernels.changed_after_blocks!(y, NPUArray(X), NPUArray(Y), nt.Constant((16, 16, 32))))
            @test Array(y) == Float32.(X) * Float32.(Y)
            X, Y = ints16(16, 64), ints16(64, 64)
            quiet(() -> @npu grid = (4,) TileKernels.blocks_of_part!(y, NPUArray(X), NPUArray(Y), nt.Constant((16, 16, 64, 40))))
            @test Array(y) == Float32.(X[:, 1:40]) * Float32.(Y[1:40, :])
        end

        @testset "arrays in block floating point" begin
            M, K, N = 128, 192, 64
            X, Y = randn(rng, Float32, M, K), randn(rng, Float32, K, N)
            A, B = BFP16Array{2}(X), BFP16Array{1}(Y)
            a, b = BFP16Array(NPUArray(A)), BFP16Array(NPUArray(B))
            want = Float64.(A) * Float64.(B)
            # Tiles of several sizes of one array, and past its end.
            for tiles in ((32, 16, 96), (16, 32, 64), (32, 64, 32), (32, 32, 128))
                rows = 1:(4 * tiles[1])
                y = NPUArray{Float32}(undef, length(rows), N)
                parts, grid = cld(K, tiles[3]), (4, N ÷ tiles[2])
                quiet(() -> @npu grid = grid TileKernels.loaded_blocks!(y, a, b, parts, nt.Constant(tiles)))
                @test all(isapprox.(Array(y), want[rows, :]; rtol = 1.0e-5, atol = 1.0e-5))
            end
            # Runs of blocks that start anywhere but at a multiple of 64 bytes: 112, 72,
            # 40 and 8 numbers along the exponents, as both factors and as one.
            X8, Y8 = BFloat16.(randn(rng, Float32, M, 360)), BFloat16.(randn(rng, Float32, 360, N))
            for Kp in (112, 72, 40, 8)
                n = Kp == 112 ? 224 : 5 * Kp
                x16, y16 = X8[:, 1:n], Y8[1:n, :]
                A8, B8 = BFP16Array{2}(x16), BFP16Array{1}(y16)
                a8, b8, x8, y8 = BFP16Array(NPUArray(A8)), BFP16Array(NPUArray(B8)), NPUArray(x16), NPUArray(y16)
                y, tiles = NPUArray{Float32}(undef, M, N), nt.Constant((32, 32, Kp))
                for (p, q) in ((a8, b8), (a8, y8), (x8, b8))
                    quiet(() -> @npu grid = (4, 2) TileKernels.loaded_blocks!(y, p, q, n ÷ Kp, tiles))
                    @test all(isapprox.(Array(y), Float64.(A8) * Float64.(B8); rtol = 1.0e-5, atol = 1.0e-5))
                end
            end
            # Back to numbers.
            for (D, x, all_of, tiles, grid) in ((1, b, B, (192, 16), (4,)), (2, a, A, (16, 192), (8,)))
                z = NPUArray{BFloat16}(undef, size(x)...)
                quiet(() -> @npu grid = grid TileKernels.numbers_of_blocks!(z, x, nt.Constant(D), nt.Constant(tiles)))
                @test Array(z) == BFloat16.(all_of)
            end
        end

        @testset "what a tile holds past the end of its array" begin
            X = ints(60, 40)
            y, z, x = NPUArray{BFloat16}(undef, 64, 48), NPUArray{BFloat16}(undef, 64, 48), NPUArray(X)
            inside = CartesianIndices((60, 40))
            for (mode, held) in [
                    nt.PaddingMode.PosInf => ==(Inf), nt.PaddingMode.NegInf => ==(-Inf), nt.PaddingMode.Nan => isnan,
                    nt.PaddingMode.NegZero => (v -> iszero(v) && signbit(v)), nt.PaddingMode.Zero => (v -> iszero(v) && !signbit(v)),
                    nt.PaddingMode.Undetermined => iszero,
                ]
                quiet(() -> @npu grid = (3,) TileKernels.padded!(y, z, x, nt.Constant(mode), nt.Constant((64, 16))))
                for got in (Array(y), Array(z))
                    @test got[inside] == X
                    @test all(held, got[i] for i in CartesianIndices(got) if !(i in inside))
                end
            end
            message = kernel_error(() -> quiet(() -> @npu grid = (3,) TileKernels.padded_two_ways!(y, x, nt.Constant((64, 16)))))
            @test occursin("have the padding modes `Nan` and `PosInf`", message)
        end

        @testset "tiles that end with their array" begin
            C = nt.Constant((64, 16))
            for dims in [(64, 40), (200, 70), (72, 162), (201, 30), (40, 100)]
                X = ints(dims...)
                y, x = NPUArray{Float32}(undef, dims...), NPUArray(X)
                quiet(() -> @npu grid = (cld(dims[2], 16),) TileKernels.overlapped!(y, x, C))
                @test Array(y) == Float32.(X) .+ 1
            end
            # Tiles written out one by one, and a last one stored after a loop:
            # of 102 rows, those of `Int8` are padded, and so are those of the result.
            for T in (Int8, BFloat16), M in (100, 101, 102, 128)
                X = rand(1:99, M, 128)
                y, x = NPUArray(fill(T === Int8 ? Int32(-1) : -1.0f0, M, 128)), NPUArray(T.(X))
                quiet(() -> @npu grid = (8,) TileKernels.two_tiles!(y, x, C))
                @test Array(y) == X
                fill!(y, -1)
                quiet(() -> @npu grid = (8,) TileKernels.split_stores!(y, x, 2, nt.Constant((64, 16, 2))))
                @test Array(y) == X
            end
            # A store must not change what a neighbor is still to load. A grid that
            # is not whole rounds has points past the tiles, which are padded then.
            y = NPUArray(ones(Float32, 64, 72))
            quiet(() -> @npu grid = (5,) TileKernels.overlapped_in_place!(y, C))
            @test all(==(2), Array(y))
            y = NPUArray(ones(Float32, 64, 120))
            message = kernel_error(() -> quiet(() -> @npu grid = (8,) TileKernels.overlapped_in_place!(y, C)))
            @test occursin("is of the same array", message)
        end

        @testset "rounds in one transfer" begin
            # Rounds that are no multiple of 64, a last round of fewer points, a last tile that is cut, and
            # the tiles of the results in the memory that they are computed from.
            for (points, cut) in ((1, 0), (61, 0), (2048, 0), (2080, 4), (2117, 0), (4490, 8))
                X = Float32.(rand(rng, -99:99, 16, 12 * points - cut))
                y, z, x = NPUArray{Float32}(undef, size(X)), NPUArray{Float32}(undef, size(X)), NPUArray(X)
                quiet(() -> @npu grid = (points,) TileKernels.pieces!(y, z, x, nt.Constant((16, 12))))
                @test Array(y) == X .+ 1 && Array(z) == 2 .* X
                cut == 0 || continue
                quiet(() -> @npu grid = (points,) TileKernels.pieces!(x, z, x, nt.Constant((16, 12))))
                @test Array(x) == X .+ 1 && Array(z) == 2 .* X
            end
        end

        @testset "kernels in place" begin
            # On a grid that is not whole rounds of four, the last column of the
            # array would load points that the one before it has stored.
            for points in (4, 5, 9, 61, 253)
                y = NPUArray(ones(Float32, 64, 4 * points))
                quiet(() -> @npu grid = (points,) TileKernels.in_place!(y, nt.Constant((64, 4))))
                @test all(==(2), Array(y))
            end
            # So is a kernel whose arrays are the same memory: as a `reshape` to the size it has,
            # wrapped twice, or with other rows and columns. An array of its own is not.
            for points in (4, 61, 253)
                X = Float32.(rand(rng, -99:99, 64, 4 * points))
                for how in (:same, :wrapped, :rows, :own)
                    memory = IRON.aligned_array(Float32, 64, 4 * points)
                    copyto!(memory, X)
                    x = unsafe_wrap(NPUArray, memory)
                    y = how === :same ? reshape(reshape(x, :), size(x)) : how === :wrapped ? unsafe_wrap(NPUArray, memory) :
                        how === :rows ? reshape(x, 32, :) : NPUArray{Float32}(undef, 32, 8 * points)
                    if how in (:same, :wrapped)
                        quiet(() -> @npu grid = (points,) TileKernels.added!(y, x, nt.Constant((64, 4))))
                    else
                        quiet(() -> @npu grid = (points,) TileKernels.in_memory!(y, x, nt.Constant((64, 4))))
                    end
                    @test reshape(Array(y), size(X)) == X .+ 1
                    @test Array(x) == (how === :own ? X : X .+ 1)
                end
            end
            # The host may pad a copy of one of them if the kernel only loads the other. A later stage
            # that loads what an earlier one stored, and zeros past the ends, is a launch of its own.
            # Without a mode for its padding it isn't, and a copy would not have what was stored.
            x = NPUArray(ones(Float32, 64, 22))
            y = reshape(x, 32, :)
            quiet(() -> @npu grid = (6,) TileKernels.in_memory!(y, x, nt.Constant((64, 4))))
            @test all(==(2), Array(x))
            twice(padding) = () -> for _ in 1:2
                @tile grid = (6,) TileKernels.in_memory!(y, x, nt.Constant((64, 4)), padding)
            end
            stages = twice(nt.Constant(nt.PaddingMode.Zero))
            quiet(() -> @npu stages())
            @test all(==(4), Array(x))
            stages = twice(nt.Constant(nt.PaddingMode.Undetermined))
            @test occursin("the host would pad a copy", kernel_error(() -> quiet(() -> @npu stages())))
            # Of two arrays that wrap one memory, the host reads the other only once the copy with
            # the results is back.
            memory = IRON.aligned_array(Float32, 64, 22)
            other = unsafe_wrap(Array, pointer(memory), (32, 44); own = false)
            GC.@preserve memory for turned in (false, true)
                fill!(memory, 1)
                x, y = unsafe_wrap(NPUArray, memory), unsafe_wrap(NPUArray, other)
                quiet(() -> @npu grid = (6,) TileKernels.in_memory!(y, x, nt.Constant((64, 4))))
                @test all(==(2), Array(turned ? y : x)) && all(==(2), Array(turned ? x : y))
            end
            # A launch stores into no array that has a part of its memory in common with another. It
            # may load two such arrays. Memory that is wrapped starts at a multiple of 4096 bytes.
            memory = IRON.aligned_array(Float32, 64, 48)
            copyto!(memory, rand(rng, Float32.(-99:99), 64, 48))
            part(first) = unsafe_wrap(NPUArray, unsafe_wrap(Array, pointer(memory, first), (64, 32); own = false))
            GC.@preserve memory begin
                y = NPUArray{Float32}(undef, 64, 32)
                quiet(() -> @npu grid = (8,) TileKernels.sum_of_two!(y, part(1), part(1025), nt.Constant((64, 4))))
                @test Array(y) == memory[:, 1:32] .+ memory[:, 17:48]
                @test_throws "overlaps in part" quiet(() -> @npu grid = (8,) TileKernels.sum_of_two!(part(1), y, part(1025), nt.Constant((64, 4))))
                @test_throws "overlaps in part" quiet(() -> @npu grid = (8,) TileKernels.added!(part(1), part(1025), nt.Constant((64, 4))))
            end
        end

        @testset "reductions, and loads and stores with keywords" begin
            X = ints(64, 64)
            rows, columns, x = NPUArray{BFloat16}(undef, 64, 4), NPUArray{BFloat16}(undef, 64, 64), NPUArray(X)
            quiet(() -> @npu grid = (4,) TileKernels.reduced!(rows, columns, x, nt.Constant((64, 16))))
            F = Float32.(X)
            combined(dims, part) = sum(part; dims) .+ 2 .* maximum(part; dims) .+ 4 .* minimum(part; dims)
            @test Array(rows) == BFloat16.(reduce(hcat, [combined(2, F[:, (16j - 15):(16j)]) for j in 1:4]))
            @test Array(columns) == BFloat16.(repeat(combined(1, F), 64, 1))
        end

        @testset "stored tiles of no whole vectors" begin
            for (T, n) in ((Float32, 1), (Float32, 24), (BFloat16, 6), (Int16, 40), (Int8, 100))
                X = T.(rand(rng, 1:50, 64 + 64 * (n > 64), 4))
                x, copied, part, twice = NPUArray(X[1:n, :]), (NPUArray{T}(undef, n, k) for k in (4, 4, 8))...
                quiet(() -> @npu grid = (4,) TileKernels.copied_small!(copied, x, nt.Constant(n)))
                @test Array(copied) == X[1:n, :]
                n > 64 && continue
                x = NPUArray(X)
                quiet(() -> @npu grid = (4,) TileKernels.first_rows_stored!(part, x, nt.Constant(n)))
                @test Array(part) == X[1:n, :]
                quiet(() -> @npu grid = (4,) TileKernels.stored_twice!(twice, x, nt.Constant(n)))
                @test Array(twice) == repeat(X[1:n, :] .+ X[1:n, :]; inner = (1, 2))
            end
        end

        @testset "a kernel that is redefined" begin
            X = ints(64, 64)
            y, x = NPUArray{BFloat16}(undef, 64, 64), NPUArray(X)
            launch() = quiet(() -> @npu grid = (4,) TileKernels.rescaled!(y, x, nt.Constant((64, 16))))
            launch()
            @test Array(y) == BFloat16.(2 .* Float32.(X))
            @eval TileKernels function rescaled!(y, x, tiles)
                j = nt.bid(1)
                nt.store(y, (1, j), BFloat16.(Float32.(nt.load(x, (1, j), tiles)) .* 3.0f0))
                return nothing
            end
            launch()
            @test Array(y) == BFloat16.(3 .* Float32.(X))
        end

        @testset "designs while another is built" begin
            # A build of a design, which takes long, is waited for by the tasks
            # that ask for that design only.
            y, x = NPUArray{BFloat16}(undef, 128, 64), NPUArray(zeros(BFloat16, 128, 64))
            kernels = IRON.TileKernel[IRON.analyzed(IRON.tile_call(TileExamples.layernorm!, (y, x)))]
            design = IRON.compiled_tile_design(kernels; options = IRON.TileOptions())
            started, finish = Channel{Nothing}(1), Channel{Nothing}(1)
            building = Threads.@spawn IRON.once!(IRON.TILE_DESIGNS, :a_design_being_built; keep = Returns(false)) do
                put!(started, nothing)
                take!(finish)
            end
            take!(started)
            found = Threads.@spawn IRON.compiled_tile_design(kernels; options = IRON.TileOptions())
            @test timedwait(() -> istaskdone(found), 30) === :ok
            put!(finish, nothing)
            wait(building)
            @test fetch(found) === design
            @test !haskey(IRON.TILE_DESIGNS, :a_design_being_built)
            # `empty_plans!` lets go of the designs and of the launches made on them.
            @npu TileExamples.layernorm!(y, x)
            IRON.empty_plans!()
            @test isempty(IRON.TILE_DESIGNS) && isempty(IRON.MADE_LAUNCHES)
            @npu TileExamples.layernorm!(y, x)
            @test IRON.compiled_tile_design(kernels; options = IRON.TileOptions()) !== design
        end

        @testset "a launch of too many arrays" begin
            ys = [NPUArray{BFloat16}(undef, 128, 16) for _ in 1:8]
            xs = [NPUArray(zeros(BFloat16, 128, 16)) for _ in 1:8]
            message = kernel_error(() -> @npu TileKernels.many_arrays!(ys, xs))
            @test occursin("this launch has 16 arrays", message) && occursin("15 host buffers", message)
        end

        @testset "launches are kept by their options" begin
            X = ints(128, 256)
            y, x = NPUArray{BFloat16}(undef, 128, 256), NPUArray(X)
            launch() = @npu grid = (16,) TileKernels.scaled!(y, x, 0.5f0, nt.Constant((128, 16)))
            on_four() = IRON.launch_tiles([IRON.tile_call(TileKernels.scaled!, (y, x, 0.5f0, nt.Constant((128, 16))); grid = (16,))]; options = IRON.TileOptions(; columns = 4))
            made() = sum(length, values(IRON.MADE_LAUNCHES); init = 0)
            launch()
            before = made()
            # On 4 columns of the array the launch is another one, on another
            # design, and it is made once.
            for _ in 1:2
                fill!(y, zero(BFloat16))
                on_four()
                @test made() == before + 1
                @test Array(y) == BFloat16.(Float32.(X) .* 0.5f0)
            end
            launch()
            @test made() == before + 1
        end
    end
end
