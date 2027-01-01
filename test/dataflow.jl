# Tests for multi-tile designs: access patterns, links, broadcasts, placement,
# core programs and the runtime sequence. None of them needs the toolchain or an
# NPU; they check the generated MLIR and the pattern arithmetic behind it.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

using IRON: access_pattern, hardware_dims, positions, is_linear, AccessPattern,
    SHIM_DMA, MEMTILE_DMA, CORE_DMA

# 8x8 Int8 blocks multiplied into an 8x8 Int32 block per step, over strips of 8 rows.
function block_matmul!(
        a::Tile{Int8, Tuple{8, K, MB}}, b::Tile{Int8, Tuple{8, N, KB}},
        c::Tile{Int32, Tuple{8, N, MB}},
    ) where {K, N, MB, KB}
    for bi in 1:MB, bj in 1:(N ÷ 8)
        acc = vload(Mat{8, 8, Int32}, c, 1, 8 * (bj - 1) + 1, bi)
        for kk in 1:KB
            acc = vmatmul(
                vload(Mat{8, 8, Int8}, a, 1, 8 * (kk - 1) + 1, bi),
                vload(Mat{8, 8, Int8}, b, 1, 8 * (bj - 1) + 1, kk), acc,
            )
        end
        vstore!(acc, c, 1, 8 * (bj - 1) + 1, bi)
    end
    return nothing
end

function misaligned_load(a::Tile{Int8, Tuple{8, 16, 2}}, c::Tile{Int32, Tuple{8, 16, 2}})
    v = vload(Mat{8, 8, Int32}, c, 2, 1, 1)
    vstore!(v, c, 1, 1, 1)
    return nothing
end

# Copies one of two parts of `a`, through a cursor or not: a branch gives the view, so where it
# is in `a` is lost.
function chosen_view!(a, b, Cursor)
    part = Tile{Int32, Tuple{16}}
    v = b[1] > 3 ? IRON.tile_view(part, a, 16) : IRON.tile_view(part, a, 32)
    x = Cursor ? vload(Vec{16, Int32}, IRON.cursor(v, 0)) : vload(Vec{16, Int32}, IRON.tile_view(part, v, 0), 1)
    vstore!(x, b, 1)
    return nothing
end

# The lanes of `a` plus those of `b`, 32 at a time, through cursors.
function adds_through_cursors!(a, b, c)
    vstore!(vload(Vec{32, BFloat16}, IRON.cursor(a, 0)) + vload(Vec{32, BFloat16}, IRON.cursor(b, 0)), IRON.cursor(c, 0))
    return nothing
end

# Loops whose subscripts are and are not those of a pointer that is stepped.
function adds_columns!(a::Tile{Int32, Tuple{M, N}}, b, c) where {M, N}
    for j in 1:N, i in 1:16:M
        vstore!(vload(Vec{16, Int32}, a, i, j) + vload(Vec{16, Int32}, b, i, j), c, i, j)
    end
    return nothing
end
function copies_planes!(a::Tile{Int32, Tuple{M, N, K}}, b, c) where {M, N, K}
    for k in 1:K, j in 1:N, i in 1:16:M
        vstore!(vload(Vec{16, Int32}, a, i, j, k), c, i, j, k)
    end
    return nothing
end
function copies_unaligned!(a::Tile{Int32, Tuple{M, N}}, b, c) where {M, N}
    for i in 1:8:(M - 15)
        vstore!(vload(Vec{16, Int32}, a, i, 1), c, 1, 1)
    end
    return nothing
end
function copies_squares!(a::Tile{Int32, Tuple{M, N}}, b, c) where {M, N}
    for i in 0:1
        vstore!(vload(Vec{16, Int32}, a, 16 * i * i + 1, 1), c, 1, 1)
    end
    return nothing
end
function copies_two!(a::Tile{Int32, Tuple{M, N}}, b, c) where {M, N}
    for i in 1:32:M
        vstore!(vload(Vec{16, Int32}, a, i, 1), c, i, 1)
        vstore!(vload(Vec{16, Int32}, a, i + 16, 1), c, i + 16, 1)
    end
    return nothing
end
# Sixteen addresses in an iteration, eight vectors of each tile, and eight, four columns of each.
function copies_eight!(a::Tile{Int32, Tuple{M, N}}, b, c) where {M, N}
    for i in 1:128:M
        vectors = ntuple(k -> vload(Vec{16, Int32}, a, i + 16 * (k - 1), 1), Val(8))
        ntuple(k -> vstore!(vectors[k], c, i + 16 * (k - 1), 1), Val(8))
    end
    return nothing
end
function copies_four_columns!(a::Tile{Int32, Tuple{M, 4}}, b, c) where {M}
    for i in 1:16:M
        columns = ntuple(j -> vload(Vec{16, Int32}, a, i, j), Val(4))
        ntuple(j -> vstore!(columns[j], c, i, j), Val(4))
    end
    return nothing
end

# Vectors of two registers from 64 bytes past a multiple of their size on.
function copies_wide!(a::Tile{Int32, Tuple{M, N}}, b, c) where {M, N}
    for i in 17:32:(M - 31)
        vstore!(vload(Vec{32, Int32}, a, i, 1), c, i, 1)
    end
    return nothing
end
function copies_wide_cursor!(a, b, c)
    vstore!(vload(Vec{32, Int32}, IRON.cursor(a, 16)), IRON.cursor(c, 16))
    return nothing
end
function copies_half!(a::Tile{Int32, Tuple{M, N}}, b, c) where {M, N}
    for i in 1:8:M
        vstore!(vload(Vec{8, Int32}, a, i, 1), c, i, 1)
    end
    return nothing
end

# A loop that carries a sum next to its pointers, from a column that the core reads, and that
# loads from a view and stores where it loads.
function sums_column!(a::Tile{Int32, Tuple{M, N}}, b, c) where {M, N}
    j = Int(@inbounds b[1, 1])
    part = IRON.tile_view(Tile{Int32, Tuple{32}}, a, 32)
    sum = zero(Vec{16, Int32})
    for i in 1:16:32
        sum += vload(Vec{16, Int32}, a, i, j)
        vstore!(vload(Vec{16, Int32}, c, i, 1) + vload(Vec{16, Int32}, part, i), c, i, 1)
    end
    vstore!(sum, c, 1, 2)
    return nothing
end

# A core program: hold one output tile across `KT` input pairs.
function accumulate_core(a, b, c, ::Val{KT}) where {KT}
    ct = acquire!(c)
    for _ in 1:KT
        block_matmul!(acquire!(a), acquire!(b), ct)
        release!(a)
        release!(b)
    end
    release!(c)
    return nothing
end

uses_result(a, c) = acquire!(a)

# Blocks of a matrix stored row by row, transposed back before the multiply.
function transposed_block_matmul!(
        a::Tile{Int8, Tuple{8, M, KB}}, b::Tile{Int8, Tuple{8, N, KB}},
        c::Tile{Int32, Tuple{8, N, MB}},
    ) where {M, N, MB, KB}
    for bi in 1:MB, bj in 1:(N ÷ 8)
        acc = vload(Mat{8, 8, Int32}, c, 1, 8 * (bj - 1) + 1, bi)
        for kk in 1:KB
            acc = vmatmul(
                transpose(vload(Mat{8, 8, Int8}, a, 1, 8 * (bi - 1) + 1, kk)),
                vload(Mat{8, 8, Int8}, b, 1, 8 * (bj - 1) + 1, kk), acc,
            )
        end
        vstore!(acc, c, 1, 8 * (bj - 1) + 1, bi)
    end
    return nothing
end

function transposed_core(a, b, c, ::Val{KT}) where {KT}
    ct = acquire!(c)
    for _ in 1:KT
        transposed_block_matmul!(acquire!(a), acquire!(b), ct)
        release!(a)
        release!(b)
    end
    release!(c)
    return nothing
end

wide_transpose(a::Tile{Int16, Tuple{8, 8}}, c::Tile{Int16, Tuple{8, 8}}) =
    vstore!(transpose(vload(Mat{8, 8, Int16}, a, 1, 1)), c, 1, 1)

float_product(a::Tile{T, Tuple{R, K}}, b::Tile{T, Tuple{K, C}}, c::Tile{Float32, Tuple{R, C}}) where {T, R, K, C} =
    vstore!(muladd(vload(Mat{R, K, T}, a, 1, 1), vload(Mat{K, C, T}, b, 1, 1), vload(Mat{R, C, Float32}, c, 1, 1)), c, 1, 1)

# Narrows integers by a shift and multiplies floats, in one core.
struct NarrowAndMultiply{Shift} <: Function end
function (::NarrowAndMultiply{Shift})(x, i, o, c) where {Shift}
    vstore!(vsrs(Vec{32, Int16}, vload(Vec{32, Int32}, i, 1), Int32(Shift)), o, 1)
    vstore!(vmatmul(vload(Mat{4, 8, BFloat16}, x, 1), vload(Mat{8, 4, BFloat16}, x, 33), zero(Mat{4, 4, Float32})), c, 1)
    return nothing
end
function narrow_and_multiply_program(shift)
    tiles = (Tile{BFloat16, Tuple{64}}, Tile{Int32, Tuple{32}}, Tile{Int16, Tuple{32}}, Tile{Float32, Tuple{16}})
    x, i, o, c = (ObjectFifo{T}(name; depth = 1) for (T, name) in zip(tiles, ("x", "i", "o", "c")))
    rt = Runtime()
    start!(rt, Worker(NarrowAndMultiply{shift}(), [consumer(x), consumer(i), producer(o), producer(c)]))
    fill!(rt, producer(x), 1)
    fill!(rt, producer(i), 2)
    drain!(rt, consumer(o), 3)
    drain!(rt, consumer(c), 4)
    return Program(npu2, rt, [tiles...])
end

# A 2x2 version of the whole-array multiply from A': the memory tiles take A' `run`
# rows at a time and hold a whole band of B, replayed for each of the `bands` of A.
function retiled_matmul_program(; m = 16, k = 16, n = 16, run = 32, K = 64, bands = 3)
    strips(x, p, q) = PermutedDimsArray(reshape(x, 8, p ÷ 8, q), (1, 3, 2))
    a_in = [ObjectFifo{Tile{Int8, Tuple{run, m}}}("a_in$r") for r in 1:2]
    a = [
        ObjectFifo{Tile{Int8, Tuple{run, m}}}(
            "a$r"; to_stream = x -> strips(x, run, m),
            consumer = Tile{Int8, Tuple{8, m, k ÷ 8}},
        ) for r in 1:2
    ]
    b_in = [ObjectFifo{Tile{Int8, Tuple{K, n}}}("b_in$c"; depth = 1) for c in 1:2]
    b = [
        ObjectFifo{Tile{Int8, Tuple{K, n}}}(
            "b$c"; depth = 1, consumer_depth = 2, repeat = bands,
            to_stream = x -> strips(x, K, n), consumer = Tile{Int8, Tuple{8, n, k ÷ 8}},
        ) for c in 1:2
    ]
    cc = [
        ObjectFifo{Tile{Int32, Tuple{8, n, m ÷ 8}}}(
            "c$(r)_$c"; depth = 1, to_stream = x -> PermutedDimsArray(x, (1, 3, 2)),
        ) for r in 1:2, c in 1:2
    ]
    c_out = [ObjectFifo{Tile{Int32, Tuple{m, n, 2}}}("c_out$c"; depth = 1) for c in 1:2]

    rt = Runtime()
    for c in 1:2, r in 1:2
        start!(
            rt, Worker(
                transposed_core, [consumer(a[r]), consumer(b[c]), producer(cc[r, c])],
                Val(K ÷ k); manual = true, tile = (c - 1, r + 1),
            )
        )
    end
    for c in 1:2
        link!(rt, a_in[c] => a[c]; col = c - 1)
        link!(rt, b_in[c] => b[c]; col = c - 1)
        link!(rt, cc[:, c] => c_out[c]; col = c - 1)
    end
    M, N = 2m * bands, 2n
    for c in 1:2
        j = (c - 1) * n .+ (1:n)
        fill!(B -> view(B, :, j), rt, producer(b_in[c]), 2)
        drain!(rt, consumer(c_out[c]), 3) do C
            PermutedDimsArray(reshape(view(C, :, j), m, M ÷ m, n), (1, 3, 2))
        end
    end
    for band in 1:bands, r in 1:2
        i = ((band - 1) * 2 + r - 1) * m .+ (1:m)
        t = fill!(rt, producer(a_in[r]), 1; wait = true) do At
            PermutedDimsArray(reshape(view(At, :, i), run, K ÷ run, m), (1, 3, 2))
        end
        await!(rt, t)
    end
    return Program(
        npu2, rt, [Tile{Int8, Tuple{K, M}}, Tile{Int8, Tuple{K, N}}, Tile{Int32, Tuple{M, N}}]
    )
end

# A 2x2 version of the whole-array matrix multiply: A broadcast down each column,
# B along each row, C joined per column.
function array_matmul_program(; m = 16, k = 16, n = 16, KT = 2, G = 3)
    strips(x, p, q) = PermutedDimsArray(reshape(x, 8, p ÷ 8, q), (1, 3, 2))
    TA, TB = Tile{Int8, Tuple{8, k, m ÷ 8}}, Tile{Int8, Tuple{8, n, k ÷ 8}}
    TC = Tile{Int32, Tuple{8, n, m ÷ 8}}
    a_in = [ObjectFifo{Tile{Int8, Tuple{m, k}}}("a_in$c") for c in 1:2]
    b_in = [ObjectFifo{Tile{Int8, Tuple{k, n}}}("b_in$r") for r in 1:2]
    a = [ObjectFifo{TA}("a$c"; to_stream = x -> strips(x, m, k)) for c in 1:2]
    b = [ObjectFifo{TB}("b$r"; to_stream = x -> strips(x, k, n)) for r in 1:2]
    cc = [
        ObjectFifo{TC}("c$(r)_$c"; depth = 1, to_stream = x -> PermutedDimsArray(x, (1, 3, 2)))
            for r in 1:2, c in 1:2
    ]
    c_out = [ObjectFifo{Tile{Int32, Tuple{m, n, 2}}}("c_out$c"; depth = 1) for c in 1:2]

    rt = Runtime()
    for c in 1:2, r in 1:2
        start!(
            rt, Worker(
                accumulate_core, [consumer(a[c]), consumer(b[r]), producer(cc[r, c])], Val(KT);
                manual = true, tile = (c - 1, r + 1),
            )
        )
    end
    for c in 1:2
        link!(rt, a_in[c] => a[c])
        link!(rt, cc[:, c] => c_out[c])
        link!(rt, b_in[c] => b[c])
    end
    M, K, N = 2m, KT * k, 2n * G
    for c in 1:2
        i = (c - 1) * m .+ (1:m)
        drain!(C -> view(C, i, :), rt, consumer(c_out[c]), 3)
        fill!(A -> view(A, i, :), rt, producer(a_in[c]), 1; repeat = G)
    end
    for g in 1:G, r in 1:2
        j = ((g - 1) * 2 + r - 1) * n .+ (1:n)
        t = fill!(rt, producer(b_in[r]), 2; wait = true) do B
            PermutedDimsArray(reshape(view(B, :, j), k, KT, n), (1, 3, 2))
        end
        g < G && await!(rt, t)
    end
    return Program(
        npu2, rt, [Tile{Int8, Tuple{M, K}}, Tile{Int8, Tuple{K, N}}, Tile{Int32, Tuple{M, N}}]
    )
end

@testset "access patterns" begin
    # A pattern visits exactly the elements of the view it was written as, in the
    # view's own order.
    cases = [
        ((8, 6), A -> view(A, 3:6, :)),
        ((8, 6), A -> PermutedDimsArray(A, (2, 1))),
        ((16, 12), A -> PermutedDimsArray(reshape(A, 8, 2, 12), (1, 3, 2))),
        ((16, 12), A -> PermutedDimsArray(reshape(view(A, :, 5:8), 4, 4, 4), (1, 3, 2))),
        ((4, 6, 5), A -> view(A, :, 2:2:6, 5)),
        ((8, 6), A -> view(A, :, 3:4)),
        ((8, 6), identity),
    ]
    for (dims, f) in cases
        p = access_pattern(f, dims)
        @test positions(p) == vec(collect(f(LinearIndices(dims)))) .- 1
        @test length(p) == length(f(LinearIndices(dims)))
    end

    # Contiguous runs collapse to one dimension, so they need no address generator.
    @test is_linear(access_pattern(identity, (8, 6)))
    @test is_linear(access_pattern(nothing, (8, 6)))
    @test access_pattern(A -> view(A, :, 3:4), (8, 6)) == AccessPattern(16, [(16, 1)])
    @test access_pattern(A -> view(A, 3:6, :), (8, 6)) == AccessPattern(2, [(6, 8), (4, 1)])

    # Only strided views are patterns.
    @test_throws "strided view" access_pattern(A -> A[[1, 2, 4], :], (8, 6))
    @test_throws "forwards" access_pattern(A -> view(A, 8:-1:1, :), (8, 6))
    @test_throws "must return" access_pattern(A -> 1, (8, 6))

    # A view that is strided by how it is built has its strides without an
    # element looked at; the strides are those between its elements.
    strides_of(f, dims) = IRON.structural_strides(f(LinearIndices(dims)))
    @test strides_of(identity, (8, 6, 2)) == [1, 8, 48]
    @test strides_of(A -> view(A, 3:2:7, 2, :), (8, 6, 2)) == [2, 48]
    @test strides_of(A -> PermutedDimsArray(view(A, 3:6, :), (2, 1)), (8, 6)) == [8, 1]
    # Reshapes: a dimension split in two, two contiguous ones merged, rows that
    # are not contiguous split, and a dimension that would run over a gap.
    @test strides_of(A -> reshape(A, 4, 2, 6), (8, 6)) == [1, 4, 8]
    @test strides_of(A -> reshape(view(A, :, 3:4), 16), (8, 6)) == [1]
    @test strides_of(A -> reshape(view(A, 3:6, :), 2, 2, 3, 2), (8, 6)) == [1, 2, 8, 24]
    @test strides_of(A -> reshape(view(A, 3:6, :), 8, 3), (8, 6)) === nothing
    @test strides_of(A -> reshape(view(A, 3:6, :), 2, 4, 3), (8, 6)) === nothing
    @test strides_of(A -> reshape(view(A, 1:1, :), 3, 2), (8, 6)) == [8, 24]
    @test strides_of(A -> view(A, [1, 2, 3], :), (8, 6)) === nothing
    @test strides_of(A -> A[1:3, :], (8, 6)) === nothing
    # Arrays that are not known to be strided are compared element by element.
    @test access_pattern(A -> A[1:3, :], (8, 6)) == access_pattern(A -> view(A, 1:3, :), (8, 6))
    @test access_pattern(A -> reshape(view(A, 3:6, :), 2, 2, 3, 2), (8, 6)) == AccessPattern(2, [(6, 8), (4, 1)])
    @test_throws "strided view" access_pattern(A -> reshape(view(A, 3:6, :), 8, 3), (8, 6))
    # So the pattern of a buffer of any size takes no time to find: this view
    # has 2^39 elements.
    big = access_pattern(A -> PermutedDimsArray(reshape(view(A, 1:(2^19), :), 2^9, 2^10, 2^20), (1, 3, 2)), (2^20, 2^20))
    @test big == AccessPattern(0, [(2^10, 2^9), (2^20, 2^20), (2^9, 1)])

    # A pattern that no view describes is given as it is: this one is three tiles of 4
    # columns of 2 rows, written 3 columns apart into rows 3:4 of a 4-row buffer, and
    # visits an element once per tile over it.
    p = AccessPattern(2, [(3, 12), (4, 4), (2, 1)])
    @test access_pattern(p, (4, 10)) === p
    @test positions(p)[1:8] == [2, 3, 6, 7, 10, 11, 14, 15]
    @test positions(p)[9:10] == [14, 15]
    @test_throws "reaches element 39" access_pattern(p, (4, 9))
    @test_throws "walks every dimension forwards" access_pattern(AccessPattern(0, [(2, 0)]), (4, 4))

    # What a DMA can execute: outermost first, in elements, empty when contiguous.
    @test isempty(hardware_dims(access_pattern(identity, (8, 6)), Int8, SHIM_DMA; what = "x"))
    rows = access_pattern(A -> view(A, 5:8, :), (8, 6))
    @test hardware_dims(rows, Int8, SHIM_DMA; what = "x") == [(6, 8), (4, 1)]
    @test hardware_dims(rows, Int32, SHIM_DMA; what = "x") == [(6, 8), (4, 1)]

    # The address generator counts 32-bit words: sub-word runs, strides and offsets
    # that are not word multiples cannot be executed.
    @test_throws "not a whole number of 32-bit words" hardware_dims(
        access_pattern(A -> view(A, 1:3, :), (8, 6)), Int8, SHIM_DMA; what = "x",
    )
    @test_throws "word boundary" hardware_dims(
        access_pattern(A -> view(A, 2:5, :), (8, 6)), Int8, SHIM_DMA; what = "x",
    )
    @test_throws "needs 32-bit elements" hardware_dims(
        access_pattern(A -> PermutedDimsArray(A, (2, 1)), (8, 6)), Int8, SHIM_DMA; what = "x",
    )

    # A dimension longer than its wrap counter is split when a dimension is spare,
    # visiting the same elements, and keeping every stride within the step field.
    long = access_pattern(A -> view(A, 1:64, :), (4096, 4096))
    split = hardware_dims(long, Int8, SHIM_DMA; what = "x")
    @test length(split) == 3
    @test all(s -> s[1] <= 1023, split[2:end])
    @test all(s -> s[2] <= 4 * SHIM_DMA.max_stride, split)
    @test positions(AccessPattern(0, split)) == positions(long)
    @test_throws "cannot be split" hardware_dims(
        access_pattern(A -> PermutedDimsArray(reshape(A, 4, 2048, 2048), (1, 3, 2)), (8192, 2048)),
        Int8, SHIM_DMA; what = "x",
    )
    # The outermost dimension of a compute tile is limited as well.
    strips(n) = access_pattern(A -> PermutedDimsArray(reshape(A, 8, n, 4), (1, 3, 2)), (32 * n,))
    @test hardware_dims(strips(128), Int32, CORE_DMA; what = "x") == [(128, 8), (4, 1024), (8, 1)]
    @test_throws "outermost dimension" hardware_dims(strips(256), Int32, CORE_DMA; what = "x")
    @test_throws "nested dimensions" hardware_dims(
        access_pattern(A -> PermutedDimsArray(A, (1, 3, 2, 4)), (4, 4, 4, 4)), Int32,
        CORE_DMA; what = "x",
    )
end

@testset "matrix vectors" begin
    @test size(Mat{4, 8, Int8}) == (4, 8)
    @test eltype(Mat{4, 8, Int8}) === Int8

    TA = Tile{Int8, Tuple{8, 16, 2}}
    TC = Tile{Int32, Tuple{8, 16, 2}}
    ir = lower(block_matmul!, Tuple{TA, TA, TC})
    # A Mat is loaded and stored as one flat vector and takes its matrix shape only
    # around the multiply, which is the single op convert-vector-to-aievec turns
    # into the matrix multiply-accumulate.
    @test occursin(r"vector\.load .*vector<64xi8>", ir)
    @test occursin(r"vector\.load .*vector<64xi32>", ir)
    @test occursin(r"vector\.shape_cast .*vector<64xi8> to vector<8x8xi8>", ir)
    @test count("vector.contract", ir) == 1
    @test occursin(r"vector\.store .*vector<64xi32>", ir)
    # The accumulator is carried around the loop as a flat vector.
    @test occursin(r"scf\.for.*iter_args.*-> \(vector<64xi32>", ir)

    # A vector load's address is rounded down to the vector's alignment by the
    # hardware, so a misaligned one is refused.
    @test_throws "not a multiple of 16" lower(misaligned_load, Tuple{TA, TC})

    # The transpose of an 8x8 Int8 block is one shuffle, emitted as the aievec op.
    ir = lower(transposed_block_matmul!, Tuple{TA, TA, TC})
    @test occursin(
        r"\"aievec\.shuffle\"\(%\d+\) \{mode = #aievec<mode\[t8_8x8\]>\} : \(vector<64xi8>\) -> vector<64xi8>",
        ir,
    )
    @test count("vector.contract", ir) == 1
    T16 = Tile{Int16, Tuple{8, 8}}
    @test_throws "no transpose for" lower(wide_transpose, Tuple{T16, T16})
    # The multiplier rounds the factors of floats where the first is 8x8.
    float_tiles(T, R, K, C) = Tuple{Tile{T, Tuple{R, K}}, Tile{T, Tuple{K, C}}, Tile{Float32, Tuple{R, C}}}
    @test count("vector.contract", lower(float_product, float_tiles(BFloat16, 4, 8, 4))) == 1
    for (T, C) in ((BFloat16, 8), (BFloat16, 4), (Float32, 8))
        @test_throws "share an exponent" lower(float_product, float_tiles(T, 8, 8, C))
    end
end

@testset "one rounding in a core" begin
    # A core sets its rounding once, and these two need it different.
    @test_throws "round halves in two ways" generate_mlir(narrow_and_multiply_program(1))
    @test occursin("aievec.srs", generate_mlir(narrow_and_multiply_program(0)))
end

# The code of a core that calls `kernel` with two tiles `T` of input and one of output.
function core_code(kernel, T)
    fa, fb, fc = ObjectFifo{T}("a"), ObjectFifo{T}("b"), ObjectFifo{T}("c")
    rt = Runtime()
    start!(rt, Worker(kernel, [consumer(fa), consumer(fb), producer(fc)]))
    fill!(rt, producer(fa), 1)
    fill!(rt, producer(fb), 2)
    drain!(rt, consumer(fc), 3)
    return generate_mlir(Program(npu2, rt, [T, T, T]))
end

@testset "stores through cursors" begin
    # `aiecc` would take a store that says nothing of its alignment apart.
    ir = core_code(adds_through_cursors!, Tile{BFloat16, Tuple{32}})
    @test count("llvm.load", ir) == 2 && count(r"\"llvm.store\".*alignment = 64", ir) == 1
end

@testset "the code of an address is the same each time" begin
    # The cache of designs goes by it, and values have another hash each time. The address of
    # a plane and that of a column in it are two terms.
    codes = [core_code(copies_planes!, Tile{Int32, Tuple{32, 4, 4}}) for _ in 1:20]
    @test allequal(codes) && count("llvm.load", codes[1]) == 1
end

@testset "the alignment of accesses through pointers" begin
    # Of a vector of two registers only one is known to be aligned, in loops and through
    # cursors, and of a smaller vector its size.
    for (kernel, bytes) in ((copies_wide!, 64), (copies_wide_cursor!, 64), (copies_half!, 32))
        ir = core_code(kernel, Tile{Int32, Tuple{128, 2}})
        @test count(Regex("\"llvm\\.(load|store)\".*alignment = $bytes "), ir) == count(r"llvm\.(load|store)", ir) == 2
    end
end

@testset "pointers that loops carry" begin
    T = Tile{Int32, Tuple{32, 4}}
    ir = core_code(adds_columns!, T)
    @test count("llvm.load", ir) == 2 && count("llvm.store", ir) == 1
    @test !occursin("vector.load", ir) && !occursin("vector.store", ir)
    # Two addresses that are a constant apart have a pointer each.
    ir = core_code(copies_two!, Tile{Int32, Tuple{128, 4}})
    @test count("llvm.load", ir) == count("llvm.store", ir) == 2 && count(r"iter_args\(.*\) -> \(!llvm.ptr(, !llvm.ptr){3}\)", ir) == 1
    # More addresses than pointers share one for each tile, if a load or a store reaches all of them: up to
    # seven vectors from the first, and not the eight from one of these columns to the next.
    ir = core_code(copies_eight!, Tile{Int32, Tuple{256, 1}})
    @test count("llvm.load", ir) == count("llvm.store", ir) == 8 && count(r"iter_args\(.*\) -> \(!llvm.ptr, !llvm.ptr\)", ir) == 1
    ir = core_code(copies_four_columns!, Tile{Int32, Tuple{128, 4}})
    @test count("vector.load", ir) == count("vector.store", ir) == 4 && !occursin("llvm.load", ir)
    # An address that is not known to be aligned, and one that is not linear.
    for kernel in (copies_unaligned!, copies_squares!)
        ir = core_code(kernel, T)
        @test occursin("vector.load", ir) && !occursin("llvm.load", ir)
    end
    # Pointers for `a`, for the view of it, and one for the load from `c` and the store there.
    ir = core_code(sums_column!, T)
    @test occursin(r"iter_args\(.*\) -> \(vector<16xi32>, !llvm.ptr, !llvm.ptr, !llvm.ptr\)", ir)
    @test count("llvm.load", ir) == 3 && count("llvm.store", ir) == 1
    # On the host, the loops compute the same with pointers and with subscripts.
    for (kernel, size) in ((adds_columns!, (32, 4)), (copies_two!, (128, 4)), (copies_eight!, (256, 1)), (sums_column!, (32, 4)))
        a, b, c = rand(Int32, size), fill(Int32(2), size), rand(Int32, size)
        results = map((false, true)) do pointers
            result = copy(c)
            run_kernel(kernel, NTuple{3, Tile{Int32, Tuple{size...}}}, a, b, result; core = true, pointers)
            return result
        end
        @test results[1] == results[2] != c
    end
end

@testset "multi-tile designs" begin
    # A view whose place in its buffer is lost is refused.
    for cursors in (true, false)
        fa, fb = ObjectFifo{Tile{Int32, Tuple{64}}}("a"), ObjectFifo{Tile{Int32, Tuple{16}}}("b")
        rt = Runtime()
        start!(rt, Worker(cursors ? (a, b) -> chosen_view!(a, b, true) : (a, b) -> chosen_view!(a, b, false), [consumer(fa), producer(fb)]))
        fill!(rt, producer(fa), 1)
        drain!(rt, consumer(fb), 2)
        @test_throws "place of a view" generate_mlir(Program(npu2, rt, [Tile{Int32, Tuple{64}}, Tile{Int32, Tuple{16}}]))
    end

    mlir = generate_mlir(array_matmul_program())

    # Four pinned cores; one memory tile per link; one shim per host-facing FIFO.
    @test count("aie.core", mlir) == 4
    for (col, row) in ((0, 2), (0, 3), (1, 2), (1, 3))
        @test occursin("col = $col : i32, row = $row : i32, tile_type = 0 : i32", mlir)
    end
    @test count("tile_type = 1 : i32", mlir) == 6
    @test count("tile_type = 2 : i32", mlir) == 6

    # Links: A and B forwarded, the two C tiles of a column joined at byte offsets.
    @test count("aie.objectfifo.link", mlir) == 6
    @test occursin("fifoIns = [@a_in1], fifoOuts = [@a1]", mlir)
    @test occursin("fifoIns = [@c1_1, @c2_1], fifoOuts = [@c_out1], src_offsets = [0, 256]", mlir)

    # A broadcast is one FIFO with two consumer tiles.
    a1 = only(l for l in split(mlir, '\n') if occursin("sym_name = \"a1\"", l))
    @test occursin(r"\"aie\.objectfifo\"\(%\d+, %\d+, %\d+\)", a1)
    # The memory tile sends a (16, 16) Int8 matrix as two strips of 8 rows: 8-byte
    # runs, 16 columns 16 apart, 2 strips 8 apart.
    @test occursin(
        "dimensionsToStream = #aie<bd_dim_layout_array[<size = 2, stride = 8>, " *
            "<size = 16, stride = 16>, <size = 8, stride = 1>]>", a1,
    )

    # A core program acquires the output once and the inputs inside its loop, with
    # the kernel it calls compiled in place.
    @test count("aie.objectfifo.acquire", mlir) == 12
    # The four cores run one program, each on FIFOs of its own. A handle says
    # which endpoint of its worker it is, so the cores have the same handle
    # types, and the program is structured once while the design is compiled.
    workers = array_matmul_program().runtime.workers
    handles(w) = [IRON.handle_type(ep, i) for (i, ep) in enumerate(w.endpoints)]
    @test allequal(handles.(workers))
    @test first(handles(first(workers))) <: IRON.FifoHandle{1, IRON.Consume}
    for w in workers, ep in w.endpoints
        @test occursin("objFifo_name = @$(ep.fifo.name)", mlir)
    end
    core = IRON.CoreContext(IRON.DesignContext())
    w = first(workers)
    argtypes = Tuple{handles(w)..., w.scratch..., map(typeof, w.args)...}
    another = IRON.CoreContext(core.design)
    @test IRON.structured_kernel(core, w.kernel, argtypes) === IRON.structured_kernel(another, w.kernel, argtypes)
    @test length(core.design.structured) == 1
    @test IRON.structured_kernel(nothing, w.kernel, argtypes) !== only(values(core.design.structured))
    # Kernels are kept by the type of their function, not by its value.
    kernel(n) = a -> (a[1] = n; nothing)
    two, three = (IRON.structured_kernel(core, kernel(n), Tuple{Tile{Int32, Tuple{4}}}) for n in Int32.((2, 3)))
    @test two === three && length(core.design.structured) == 2
    @test count("vector.contract", mlir) == 4
    # The cores call no functions.
    @test !occursin("func.call", mlir)

    # The sequence: A is one repeated transfer per column, B transfers carry tokens
    # and are awaited, host patterns become buffer descriptor dimensions.
    @test count("repeat_count = 2 : i32", mlir) == 2
    @test count("aiex.dma_configure_task_for", mlir) == 2 + 2 + 6
    @test count("aiex.dma_await_task", mlir) == 6 + 2
    # Rows 17:32 of the (32, 32) Int8 matrix A: 32 runs of 16 bytes, 32 apart.
    @test occursin(
        "static_len = 512 : i32, static_offset = 16 : i32, " *
            "static_sizes = array<i64: 1, 1, 32, 16>, static_strides = array<i64: 0, 0, 32, 1>",
        mlir,
    )

    # The module is valid MLIR.
    ctx = context()
    mod = parse(IR.Module, verifiable(mlir); context = ctx)
    @test IR.verify(IR.Operation(mod))
end

@testset "memory tiles that re-tile and replay" begin
    mlir = generate_mlir(retiled_matmul_program())

    # The consumers of `a1` receive each (32, 16) object as two (8, 16, 2) tiles.
    a1 = only(l for l in split(mlir, '\n') if occursin("sym_name = \"a1\"", l))
    @test occursin("elemType = !aie.objectfifo<memref<16x32xi8>>", a1)
    @test occursin("consumerElemType = !aie.objectfifo<memref<2x16x8xi8>>", a1)
    @test occursin("elemNumber = 2 : i32", a1)
    @test !occursin("repeat_count", a1)
    # `b1` holds one whole band in the memory tile, sends it three times, and its
    # two consumers each buffer two tiles.
    b1 = only(l for l in split(mlir, '\n') if occursin("sym_name = \"b1\"", l))
    @test occursin("consumerElemType = !aie.objectfifo<memref<2x16x8xi8>>", b1)
    @test occursin("elemNumber = [1 : i32, 2 : i32, 2 : i32]", b1)
    @test occursin("repeat_count = 3 : i32", b1)
    # The cores' programs take the consumer type.
    @test occursin("objFifo_name = @a1, port = 1 : i32}> : () -> memref<2x16x8xi8>", mlir)
    @test count("aievec.shuffle", mlir) == 4

    # Links are pinned to the memory tile of their column.
    @test count("col = 0 : i32, tile_type = 1 : i32", mlir) == 3
    @test count("col = 1 : i32, tile_type = 1 : i32", mlir) == 3

    ctx = context()
    mod = parse(IR.Module, verifiable(mlir); context = ctx)
    @test IR.verify(IR.Operation(mod))

    # The consumer type must be a tile of the same elements that divides the object.
    T = Tile{Int8, Tuple{32, 16}}
    @test IRON.tiletype(consumer(ObjectFifo{T}("f"; consumer = Tile{Int8, Tuple{8, 16, 2}}))) ===
        Tile{Int8, Tuple{8, 16, 2}}
    @test IRON.tiletype(producer(ObjectFifo{T}("f"; consumer = Tile{Int8, Tuple{8, 16, 2}}))) === T
    @test_throws "must be a tile type" ObjectFifo{T}("f"; consumer = Int8)
    @test_throws "not a whole number" ObjectFifo{T}("f"; consumer = Tile{Int8, Tuple{24, 16}})
    @test_throws "not a whole number" ObjectFifo{T}("f"; consumer = Tile{Int16, Tuple{16, 16}})
    @test_throws "repeat >= 1" ObjectFifo{T}("f"; repeat = 0)
    @test_throws "depths of at least 1" ObjectFifo{T}("f"; consumer_depth = 0)

    # Only workers consume a FIFO with a consumer type, and only a memory tile
    # repeats objects.
    T16 = Tile{Int32, Tuple{16}}
    rt = Runtime()
    f = ObjectFifo{Tile{Int32, Tuple{32}}}("in"; consumer = T16)
    h = ObjectFifo{T16}("out")
    link!(rt, f => ObjectFifo{Tile{Int32, Tuple{32}}}("x"))
    fill!(rt, producer(f), 1)
    @test_throws "only workers can consume it" generate_mlir(Program(npu2, rt, [Tile{Int32, Tuple{32}}]))
    rt = Runtime()
    f = ObjectFifo{T16}("in"; repeat = 2)
    start!(rt, Worker((a::T16, b::T16) -> (b[1] = a[1]; nothing), [consumer(f), producer(h)]))
    fill!(rt, producer(f), 1); drain!(rt, consumer(h), 2)
    @test_throws "must be the output of a link" generate_mlir(Program(npu2, rt, [T16, T16]))
end

@testset "transfers of pieces of objects" begin
    Words = Tile{Int32, Tuple{256}}
    function add_one_words(a, b)
        for i in 1:256
            b[i] = a[i] + Int32(1)
        end
        return nothing
    end
    # The pieces are of the first host buffers, and the last takes the results.
    function program(argtypes...)
        of_in, of_out = ObjectFifo{Words}("in"), ObjectFifo{Words}("out")
        rt = Runtime()
        start!(rt, Worker(add_one_words, [consumer(of_in), producer(of_out)]))
        n = length(argtypes)
        fill!(rt, producer(of_in), [arg => nothing for arg in 1:(n - 1)])
        drain!(rt, consumer(of_out), n)
        return Program(npu2, rt, collect(Any, argtypes))
    end
    # Two buffers that make up each object between them, 128 words each: a
    # buffer descriptor for each and one for the results.
    Half = Tile{Int32, Tuple{128}}
    @test count("aie.dma_bd\"", generate_mlir(program(Half, Half, Words))) == 3
    # Together they must still be whole objects, and each whole words.
    @test_throws "not a whole number of the FIFO's 1024-byte objects" generate_mlir(program(Half, Words))
    @test_throws "not a whole number of 32-bit words" generate_mlir(
        program(Tile{Int8, Tuple{510}}, Tile{Int8, Tuple{514}}, Words)
    )
end

@testset "transfers whose parts step" begin
    Words, Bytes = Tile{Int32, Tuple{256}}, Tile{Int8, Tuple{1024}}
    pass_on!(a, b) = (copyto!(b, a); nothing)
    # `times` objects of the first host buffer of `n` elements, each two parts of half an object `steps` further
    # than those of the one before.
    function program(n, steps; times = 4, T = Words)
        of_in, of_out = ObjectFifo{T}("in"), ObjectFifo{T}("out")
        rt, half = Runtime(), length(T) ÷ 2
        start!(rt, Worker(pass_on!, [consumer(of_in), producer(of_out)]))
        parts = [1 => IRON.AccessPattern(0, [(half, 1)]), 1 => IRON.AccessPattern(half, [(half, 1)])]
        fill!(rt, producer(of_in), parts; repeat = times, steps)
        drain!(rt, consumer(of_out), 2)
        return Program(npu2, rt, [Tile{eltype(T), Tuple{n}}, Tile{eltype(T), Tuple{times * length(T)}}])
    end
    # The outermost dimension of a buffer descriptor is the runs, and each has its step.
    text = generate_mlir(program(2048, [512, 256]))
    for step in (512, 256)
        @test occursin("static_sizes = array<i64: 4, 1, 1, 128>, static_strides = array<i64: $step, 0, 0, 1>", text)
    end
    @test occursin("repeat_count = 3", text)
    # The last run ends with the buffer, or beyond it: for the second part here.
    @test generate_mlir(program(3 * 512 + 256, [512, 512])) isa String
    @test_throws "steps by 512 elements 4 times, up to element 1792 of the buffer, which has 1791" generate_mlir(program(1791, [512, 512]))
    @test_throws "up to element 65776 of the buffer, which has 4096" generate_mlir(program(4096, [0, 1040]; times = 64))
    @test_throws "a step for each of its 2 parts, got 1" program(2048, [512])
    @test_throws "at most 64 times, got repeat = 65" program(1 << 17, [512, 512]; times = 65)
    @test program(2048, [0, 0]; times = 65) isa Program
    @test_throws "not a positive whole number of 32-bit words" generate_mlir(program(2048, [-256, 256]))
    @test_throws "not a positive whole number of 32-bit words" generate_mlir(program(8192, [1026, 1024]; T = Bytes))
    @test_throws "not a positive whole number of 32-bit words" generate_mlir(program(1 << 23, [1 << 20 + 1, 256]))
end

@testset "memory tiles that pad and cut runs" begin
    Host, Core = Tile{Int16, Tuple{8 * 28}}, Tile{Int16, Tuple{8 * 64}}
    pass_on!(a, b) = (copyto!(b, a); nothing)
    # Two workers on one link: 8 runs of 28 elements from the host for each, which have 64 at a core.
    function program(; resize = 28 => 64, options...)
        rt = Runtime()
        of_in = ObjectFifo{Tile{Int16, Tuple{2 * 8 * 28}}}("in")
        of_out = ObjectFifo{Tile{Int16, Tuple{2 * 8 * 64}}}("out"; resize = 64 => 28)
        ins = [ObjectFifo{Core}("in$i"; resize, options...) for i in 1:2]
        outs = [ObjectFifo{Core}("out$i") for i in 1:2]
        foreach((a, b) -> start!(rt, Worker(pass_on!, [consumer(a), producer(b)])), ins, outs)
        link!(rt, of_in => ins)
        link!(rt, outs => of_out)
        fill!(rt, producer(of_in), 1)
        drain!(rt, consumer(of_out), 2)
        return Program(npu2, rt, [Tile{Int16, Tuple{2 * 8 * 28}}, Tile{Int16, Tuple{2 * 8 * 28}}])
    end
    # What the memory tile sends, by the lowering of `aiecc`: for each buffer descriptor of the FIFO
    # `name`, the elements of its object in their order, with 0 for one of padding.
    function sent(text, name)
        lowered = read(
            pipeline(`$(IRON.mlir_aie_jll.artifact_dir)/bin/aie-opt --aie-place-tiles --aie-objectFifo-stateful-transform`; stdin = IOBuffer(text)), String,
        )
        numbers(s) = parse.(Int, (m.match for m in eachmatch(r"\d+", s)))
        found = Vector{Int}[]
        for m in eachmatch(Regex("aie\\.dma_bd\\(%$(name)_*buf\\d+ : memref<\\w+> offset = (\\d+) len = (\\d+) sizes = \\[(.*?)\\] strides = \\[(.*?)\\](.*)\\)"), lowered)
            offset, len = parse(Int, m[1]), parse(Int, m[2])
            (runs, from), (apart, _) = numbers(m[3]), numbers(m[4])
            after = last([0; numbers(m[5])])
            elements = Int[]
            for r in 1:runs
                append!(elements, offset + (r - 1) * apart .+ (1:from))
                append!(elements, zeros(Int, after))
            end
            # The hardware goes on until it has sent `len`: with more than the walk has, it starts again.
            push!(found, [elements[mod1(k, length(elements))] for k in 1:len])
        end
        return found
    end
    text = generate_mlir(program())
    # The part of each core, 28 of 64 elements in a run, and zeros behind them.
    padded(first) = reduce(vcat, ([first + 28 * (r - 1) .+ (1:28); zeros(Int, 36)] for r in 1:8))
    @test sort(unique(sent(text, "in__cons"))) == [padded(0), padded(8 * 28)]
    # The results of each core, without the last 36 elements of a run.
    cut(first) = reduce(vcat, (first + 64 * (r - 1) .+ (1:28) for r in 1:8))
    @test sort(unique(sent(text, "out"))) == [cut(0), cut(8 * 64)]
    @test_throws "are not whole 32-bit words" program(; resize = 27 => 64)
    @test_throws "not a whole number of runs of 60 elements" program(; resize = 28 => 60)
    @test_throws "takes no `to_stream`, `consumer` or `repeat`" program(; repeat = 2)
    # At most 63 words of zeros.
    @test_throws "cannot send 1 runs of 224 elements" begin
        rt = Runtime()
        of_in, of_core = ObjectFifo{Host}("in"), ObjectFifo{Core}("core"; resize = 224 => 512)
        of_out = ObjectFifo{Core}("out")
        start!(rt, Worker(pass_on!, [consumer(of_core), producer(of_out)]))
        link!(rt, of_in => of_core)
        fill!(rt, producer(of_in), 1)
        drain!(rt, consumer(of_out), 2)
        generate_mlir(Program(npu2, rt, [Host, Core]))
    end
    @test_throws "so it must be the output of a link" begin
        rt = Runtime()
        of_in, of_out = ObjectFifo{Core}("in"; resize = 28 => 64), ObjectFifo{Core}("out")
        start!(rt, Worker(pass_on!, [consumer(of_in), producer(of_out)]))
        fill!(rt, producer(of_in), 1)
        drain!(rt, consumer(of_out), 2)
        generate_mlir(Program(npu2, rt, [Core, Core]))
    end
end

@testset "unsupported multi-tile designs are rejected" begin
    T = Tile{Int32, Tuple{16}}
    T2 = Tile{Int32, Tuple{32}}
    fifo(name, ::Type{X} = T; kwargs...) where {X} = ObjectFifo{X}(name; kwargs...)
    copy16(a::T, b::T) = (b[1] = a[1]; nothing)
    program(rt, n = 2) = Program(npu2, rt, fill(T, n))

    # Two producers of one FIFO.
    rt = Runtime(); f = fifo("in"); g = fifo("out")
    start!(rt, Worker(copy16, [consumer(f), producer(g)]))
    start!(rt, Worker(copy16, [consumer(f), producer(g)]))
    fill!(rt, producer(f), 1); drain!(rt, consumer(g), 2)
    @test_throws "has 2 producers" generate_mlir(program(rt))

    # A FIFO nobody reads.
    rt = Runtime(); f = fifo("in"); g = fifo("out")
    start!(rt, Worker(copy16, [consumer(f), producer(g)]))
    fill!(rt, producer(f), 1)
    @test_throws "has no consumer" generate_mlir(program(rt, 1))

    # Only workers can share a FIFO.
    rt = Runtime(); f = fifo("in"); g = fifo("out")
    start!(rt, Worker(copy16, [consumer(f), producer(g)]))
    fill!(rt, producer(f), 1); drain!(rt, consumer(g), 2); drain!(rt, consumer(f), 2)
    @test_throws "not all workers" generate_mlir(program(rt))

    # A FIFO the design never touches.
    rt = Runtime(); f = fifo("in"); g = fifo("out")
    start!(rt, Worker(copy16, [consumer(f), producer(g)]))
    fill!(rt, producer(f), 1); drain!(rt, consumer(g), 2)
    h = fifo("loop"); fill!(rt, producer(h), 1); drain!(rt, consumer(h), 2)
    @test_throws "both filled and drained by the host" generate_mlir(program(rt))

    # Host ends are laid out by the transfer's pattern.
    rt = Runtime(); f = fifo("in"; to_stream = identity); g = fifo("out")
    start!(rt, Worker(copy16, [consumer(f), producer(g)]))
    fill!(rt, producer(f), 1); drain!(rt, consumer(g), 2)
    @test_throws "not `to_stream`" generate_mlir(program(rt))

    # Two FIFOs with one name.
    rt = Runtime(); f = fifo("in"); g = fifo("x"); h = fifo("x"; depth = 3); k = fifo("out")
    start!(rt, Worker(copy16, [consumer(f), producer(g)]))
    start!(rt, Worker(copy16, [consumer(h), producer(k)]))
    fill!(rt, producer(f), 1); drain!(rt, consumer(k), 2)
    @test_throws "both named" generate_mlir(program(rt))

    # Sequence steps must refer to buffers and transfers that exist.
    rt = Runtime(); f = fifo("in"); g = fifo("out")
    start!(rt, Worker(copy16, [consumer(f), producer(g)]))
    fill!(rt, producer(f), 3); drain!(rt, consumer(g), 2)
    @test_throws "uses host buffer 3" generate_mlir(program(rt))

    rt = Runtime(); f = fifo("in"); g = fifo("out")
    t = fill!(rt, producer(f), 1)
    @test_throws "wait = true" await!(rt, t)
    @test_throws "between 1 and 256" fill!(rt, producer(f), 1; repeat = 300)
    # A drain the sequence does not await could still be writing when the launch
    # completes.
    @test_throws "must be awaited" drain!(rt, consumer(g), 2; wait = false)
    @test_throws "is awaited, not freed" free!(rt, drain!(rt, consumer(g), 2))
    other = Runtime()
    start!(other, Worker(copy16, [consumer(f), producer(g)]))
    fill!(other, producer(f), 1); drain!(other, consumer(g), 2)
    free!(other, t)
    @test_throws "before it is started" generate_mlir(program(other))

    # A transfer must fill whole words and the pattern must be executable.
    rt = Runtime(); f = fifo("in"); g = fifo("out")
    start!(rt, Worker(copy16, [consumer(f), producer(g)]))
    fill!(A -> view(A, 16:-1:1), rt, producer(f), 1); drain!(rt, consumer(g), 2)
    @test_throws "forwards" generate_mlir(program(rt))

    # Links: sizes have to add up.
    rt = Runtime()
    @test_throws "cannot link" link!(rt, fifo("a") => fifo("b", T2))
    @test_throws "needs as many offsets" link!(rt, [fifo("a"), fifo("b")] => fifo("c", T2); offsets = [0])
    @test_throws "does not fit" link!(rt, [fifo("a"), fifo("b")] => fifo("c", T2); offsets = [0, 32])
    @test_throws "joins several inputs into one output or splits" link!(
        rt, [fifo("a"), fifo("b")] => [fifo("c"), fifo("d")],
    )

    # Core programs: arguments are compile-time constants and results are unused.
    @test_throws "compile-time constant" Worker(copy16, [consumer(fifo("a"))], 3; manual = true)
    @test_throws "manual = true" Worker(copy16, [consumer(fifo("a"))], Val(3))
    rt = Runtime(); f = fifo("in"); g = fifo("out")
    start!(rt, Worker(uses_result, [consumer(f), producer(g)]; manual = true))
    fill!(rt, producer(f), 1); drain!(rt, consumer(g), 2)
    @test_throws "must return nothing" generate_mlir(program(rt))
end

@testset "memory tiles that send what they keep" begin
    object, strips = Tile{Int8, Tuple{16, 32}}, x -> PermutedDimsArray(reshape(x, 8, 2, 32), (1, 3, 2))
    pass_on!(y, x) = (copyto!(y, x); nothing)
    # What a memory tile keeps is sent by the host once, if it fits, and to the cores as often as it says.
    function kept(K, times; bytes = 65536, sent = nothing, steps = [0], in = "a_in", out = "c")
        rt = Runtime()
        a_in, a, c = ObjectFifo{object}(in), ObjectFifo{object}("a"; to_stream = strips), ObjectFifo{object}(out)
        start!(rt, Worker(pass_on!, [producer(c), consumer(a)]))
        link!(rt, a_in => a; kept = bytes, col = 0)
        fill!(rt, producer(a_in), [1 => sent]; repeat = times, wait = true, steps)
        drain!(rt, consumer(c), 2; repeat = times)
        return Program(npu2, rt, [Tile{Int8, Tuple{16, K}}, Tile{Int8, Tuple{16, K}}])
    end
    design = IRON.generate_mlir(kept(1024, 5))
    @test occursin(r"\"aie.buffer\"\(%\d+\) <\{sym_name = \"a_in_kept\"\}> : \(index\) -> memref<65536xi8>", design)
    @test occursin("\"aie.route\"() <{destinations = [@a_core1_dma], sources = [@a_in_send]}>", design) && !occursin("iron.", design)
    @test !occursin("aie.objectfifo.link", design)
    repeats(p) = (s = IRON.generate_sequence(p); [parse(Int, m[1]) + 1 for m in eachmatch(r"repeat_count = (\d+) : i32", s)])
    # Half of the buffer: four times, and a last time that frees it.
    @test repeats(kept(1024, 5)) == [4, 5]
    # At what a lock counts to for two pieces, and one more, which the host sends again.
    @test repeats(kept(1024, 32)) == [31, 32] && repeats(kept(1024, 33)) == [31, 2, 33]
    # At what the queue of the channel takes, and one more, which the host sends every time.
    @test repeats(kept(1024, 64)) == [31, 31, 2, 64] && repeats(kept(1024, 65)) == [20, 20, 65, 65]
    # Two links on one memory tile, each on the channels that the placed design has for its buffer.
    parts(name) = join(
        "%$(name)_$part = \"aie.$op\"(%tile) <{sym_name = \"$(name)_$part\"}> : (index) -> $type\n"
            for (op, part, type) in (("buffer", "kept", "memref<65536xi8>"), ("lock", "space", "index"), ("lock", "full", "index"), ("lock", "zero", "index"))
    )
    task(name, direction, channel) = """
    %t$direction$channel = "aiex.dma_configure_task"(%tile) <{channel = $channel : i32, direction = $direction : i32}> ({
      "aie.dma_bd"(%$(name)_kept) : (memref<65536xi8>) -> ()
      "aie.end"() : () -> ()
    }) : (index) -> index
    """
    placed(parts, tasks, hosts) = """
    "aie.device"() ({
      %tile = "aie.tile"() : () -> index
      $(join(parts))
      "aie.runtime_sequence"() <{sym_name = "sequence"}> ({
        $(join(tasks))
      }) : () -> ()
      $(join("\"aie.shim_dma_allocation\"(%tile) <{sym_name = \"$(host)__shim_alloc\"}> : (index) -> ()\n" for host in hosts))
    }) : () -> ()
    """
    design = placed(parts.(("a_in", "b_in")), [task("a_in", 0, 0), task("a_in", 1, 2), task("b_in", 0, 1), task("b_in", 1, 3)], ("a_in", "b_in", "c"))
    other = IRON.with_sequence(design, two_kept_program(1024, 5))
    # In the text the values have numbers, in the order of the design: `%1` is the buffer of `a_in` and `%5` that of `b_in`.
    used(text) = Set((m[2], m[1], m[3]) for m in eachmatch(r"task\"\(%0\) <\{channel = (\d) : i32, direction = (\d).*?dma_bd\"\((%\d+)\)"s, text))
    @test used(other) == Set([("0", "0", "%1"), ("1", "2", "%1"), ("0", "1", "%5"), ("1", "3", "%5")])
    @test count("use_lock\"(%2, ", other) == count("use_lock\"(%6, ", other) == 2
    @test occursin("alloc = @b_in__shim_alloc", other) && count("aie.runtime_sequence", other) == 1
    one = kept(1024, 5)
    @test_throws "uses \"a_in_kept\" of a memory tile, which the checkpointed design does not have" IRON.with_sequence(placed([], [], ["a_in", "c"]), one)
    @test_throws "no channel for the memory tile of \"a_in\"" IRON.with_sequence(placed([parts("a_in")], [task("a_in", 0, 0)], ["a_in", "c"]), one)

    # A FIFO of the host's can have a name that ends as those of the memory tile's parts, and names
    # can be ones that MLIR's text quotes.
    for (in, out) in (("a_in", "x_recv"), ("a_in", "a_in_send.x"), ("a-in", "1out"), ("a_in_recv", "c"))
        program = kept(1024, 5; in, out)
        @test occursin("\"$(in)_kept\"", generate_mlir(program))
        other = IRON.with_sequence(placed([parts(in)], [task(in, 0, 0), task(in, 1, 0)], [in, out]), program)
        @test count("dma_configure_task\"(%0)", other) == 3 && count("dma_configure_task_for", other) == 2
    end
    for out in ("a_in_send", "a_in_full", "a_core1", "a_core1_dma"), generate in (generate_mlir, IRON.generate_sequence)
        @test_throws "has a part named \"$out\": rename the FIFO" generate(kept(1024, 5; out))
    end

    # The buffer is part of the design, and what goes through it is not.
    @test IRON.design_difference(kept(1024, 5), kept(2048, 7)) === nothing
    @test all(bytes -> IRON.design_difference(kept(1024, 5), kept(1024, 5; bytes)) == "link 1 is another", (0, 131072))
    # What a program of a memory tile does not follow.
    for option in ((; repeat = 2), (; from_stream = transpose))
        @test_throws "a memory tile with `kept` does not follow" link!(
            Runtime(), ObjectFifo{object}("in") => ObjectFifo{object}("out"; option...); kept = 65536
        )
    end
    let link = only(kept(1024, 5).runtime.links)
        for repeat in 1:200, elements in (512, 1024 * 16, 1024 * 48, 1024 * 128)
            program = IRON.KeptProgram(link)
            started = count(i -> last(program.tasks[i]).way === :send, IRON.kept_transfer!(program, elements, repeat))
            started == IRON.kept_sends(link, elements, repeat) <= IRON.NPU2_MEMORY_TILE.queued_tasks || error("$elements elements $repeat times: $started tasks")
        end
        @test IRON.kept_sends(link, 1024 * 16, 64) == IRON.NPU2_MEMORY_TILE.queued_tasks
    end
    # What does not fit goes through the halves in chunks that leave nothing over: here of 48 of
    # the 55 objects that a half has room for.
    let link = only(kept(1024, 5; bytes = 2 * 56 * 512 - 1024).runtime.links), object = 512
        @test IRON.kept_room(link, 1) == 55 * object && IRON.ring_chunk(link, 384 * object) == 48 * object
        @test IRON.kept_sends(link, 192 * object, 2) == 1 && IRON.kept_descriptors_used(link, [(192 * object, 2)]) == (received = 4, sent = 2)
        # As much as there is room for where nothing else is as few tasks.
        @test IRON.ring_chunk(link, 2 * 55 * object) == IRON.ring_chunk(link, 383 * object) == 55 * object
    end
    # Tiles that are parts of the same columns, one after the other, are sent in those columns, here all
    # of the buffer, and the memory tile puts them in the order that the cores take.
    tiles = IRON.AccessPattern(0, [(32, 16), (32, 512), (16, 1)])
    let sequence = IRON.generate_sequence(kept(1024, 5; sent = tiles))
        @test count("static_sizes = array<i64: 32, 64, 8>, static_strides = array<i64: 8, 256, 1>", sequence) == 1 && count(r"static_sizes = array<i64: \d+, \d+, \d+>", sequence) == 1
        @test count("static_sizes = array<i64: 1, 1, 1, 16384>", sequence) == 2
        # What is sent once is sent as it is.
        @test !occursin("strides = array<i64: 8, 256, 1>", IRON.generate_sequence(kept(1024, 1; sent = tiles)))
    end
    # It would send the first run again in place of the next.
    @test_throws "its memory tile keeps what it is sent" IRON.generate_sequence(kept(1024, 2; sent = IRON.AccessPattern(0, [(8192, 1)]), steps = [8192]))
    # More than the channel takes at once: one transfer, or several without a result between them.
    full_queue = "starts more than 5 transfers of the memory tile of \"a_in\""
    @test_throws full_queue IRON.generate_sequence(kept(24576, 256))
    # `n` transfers sent from 5 times on, each waited for with `wait`.
    function several(n; wait)
        p = kept(1024, 5)
        fill, drain = IRON.transfers(p.runtime)
        empty!(p.runtime.sequence)
        for times in 5:(4 + n)
            result = IRON.Transfer(drain.endpoint, drain.parts, times, true)
            push!(p.runtime.sequence, IRON.Transfer(fill.endpoint, fill.parts, times, fill.wait), result)
            wait && push!(p.runtime.sequence, IRON.Await(result))
        end
        return p
    end
    @test IRON.generate_sequence(several(2; wait = false)) isa String
    @test_throws full_queue IRON.generate_sequence(several(3; wait = false))
    @test IRON.generate_sequence(several(4; wait = true)) isa String
    # A result does not end a task that also sends the next pieces.
    let program = IRON.KeptProgram(only(kept(1024, 5).runtime.links))
        program.queued, program.chained = 5, 2
        IRON.note_result!(program)
        @test program.queued == 1
    end
    let program = IRON.KeptProgram(only(kept(1024, 5).runtime.links))
        foreach(_ -> IRON.count_full!(program, IRON.KEPT_REPEATS), 1:3)
        @test_throws "would send two pieces 32 and 33 times, and its lock counts to 63" IRON.count_full!(program, IRON.KEPT_REPEATS + 1)
    end
    # What is sent once is in the task that sends the piece before for the last time, so rounds of
    # one such piece and one that is sent again start two tasks each.
    let link = only(kept(1024, 5).runtime.links), program = IRON.KeptProgram(link), round = [(512, 1), (1024 * 16, 4)]
        transfers = [(512, 1); repeat(round, 3)]
        tasks = map(eachindex(transfers)) do i
            IRON.note_result!(program)
            before = length(program.tasks)
            length(IRON.kept_transfer!(program, transfers[i]..., transfers[(i + 1):end])), map(last, program.tasks[(before + 1):end])
        end
        # The header with the first piece, whose own transfer is only received.
        @test map(first, tasks) == [2, 1, 3, 1, 3, 1, 3]
        @test [(task.way, length(task.descriptors)) for task in last(tasks[1])] == [(:recv, 1), (:send, 2)]
        @test program.chained == 0 && IRON.kept_sends(link, round) == 2 && IRON.kept_sends(link, [(512, 1)]) == 1
        @test IRON.kept_sends(link, [(512, 1), (1024 * 128, 4)]) == 1 + IRON.kept_sends(link, 1024 * 128, 4)
    end
    # The descriptors of a memory tile's channel, and more of them.
    let link = only(kept(1024, 5).runtime.links), used(n) = maximum(IRON.kept_descriptors_used(link, [(1024 * 16, i) for i in 5:(4 + n)]))
        fits = last(filter(n -> used(n) <= IRON.NPU2_MEMORY_TILE.channel_descriptors, 1:20))
        @test occursin("a_in_send", IRON.generate_sequence(several(fits; wait = true)))
        @test_throws "buffer descriptors, and a channel has 24" IRON.generate_sequence(several(fits + 1; wait = true))
    end
    # More than the buffer goes through it, and is sent again by the host.
    @test repeats(kept(8192, 3)) == [6, 6, 3, 3]
    @test !IRON.kept_walks(4096) && IRON.kept_walks(8 * 256)
    @test_throws "less than two objects" kept(1024, 5; bytes = 1000)
end
