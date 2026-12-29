# Tests for multi-tile designs: access patterns, links, broadcasts, placement,
# core programs and the runtime sequence. None of them needs the toolchain or an
# NPU; they check the generated MLIR and the pattern arithmetic behind it.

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

# Loops that carry views: of two places, and of one that is not the start of the tile.
const CARRIED_VIEW_LINE = @__LINE__() + 6
function carries_views!(a, b, c)
    v = IRON.tile_view(Tile{Int32, Tuple{32}}, a, 0)
    for i in 1:4
        c[i, 1] = v[i]
        v = IRON.tile_view(Tile{Int32, Tuple{32}}, a, 32)
    end
    return nothing
end
function carries_view!(a, b, c)
    v = w = IRON.tile_view(Tile{Int32, Tuple{32}}, a, 32)
    for i in 1:4
        c[i, 1] = v[i]
        v = b[i, 1] > 3 ? v : w
    end
    return nothing
end

# A load `N` elements after the start of a view that starts `Offset` elements into `a`.
loads_in_view(::Val{Offset}, ::Val{N}) where {Offset, N} = function (a, b, c)
    start = IRON.cursor(IRON.tile_view(Tile{Int32, Tuple{32}}, a, Offset), 0)
    vstore!(vload(Vec{16, Int32}, IRON.stepped(start, N)), IRON.cursor(c, 0))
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

@testset "cursors and views of tiles" begin
    # `aiecc` would take a store that says nothing of its alignment apart.
    ir = core_code(adds_through_cursors!, Tile{BFloat16, Tuple{32}})
    @test count("llvm.load", ir) == 2 && count(r"\"llvm.store\".*alignment = 64", ir) == 1
    # A view whose place in its buffer is lost is refused.
    for cursors in (true, false)
        fa, fb = ObjectFifo{Tile{Int32, Tuple{64}}}("a"), ObjectFifo{Tile{Int32, Tuple{16}}}("b")
        rt = Runtime()
        start!(rt, Worker(cursors ? (a, b) -> chosen_view!(a, b, true) : (a, b) -> chosen_view!(a, b, false), [consumer(fa), producer(fb)]))
        fill!(rt, producer(fa), 1)
        drain!(rt, consumer(fb), 2)
        @test_throws ["from different places meet", "place of a view", "at $(@__FILE__):"] generate_mlir(Program(npu2, rt, [Tile{Int32, Tuple{64}}, Tile{Int32, Tuple{16}}]))
    end
    # So are views of different places that a loop carries, also if only their elements are read.
    @test_throws ["a loop carries a view", "at $(@__FILE__):$CARRIED_VIEW_LINE"] core_code(carries_views!, Tile{Int32, Tuple{32, 4}})
    @test_throws ["a loop carries a view", "at $(@__FILE__):"] core_code(carries_view!, Tile{Int32, Tuple{32, 4}})
    # An access says no more of its alignment than the place of the view and of the cursor in it allow.
    for (offset, n, bytes) in ((0, 0, 64), (8, 0, 32), (8, 8, 64), (16, 4, 16), (3, 0, 4))
        ir = core_code(loads_in_view(Val(offset), Val(n)), Tile{Int32, Tuple{64}})
        @test occursin(Regex("\"llvm\\.load\".*alignment = $bytes "), ir) && occursin(r"\"llvm\.store\".*alignment = 64 ", ir)
    end
    # An access by subscripts of such a view says nothing, and is not given a pointer.
    ir = core_code(Tile{Int32, Tuple{64}}) do a, b, c
        part = IRON.tile_view(Tile{Int32, Tuple{32}}, a, 8)
        for i in 1:16:32
            vstore!(vload(Vec{16, Int32}, part, i), c, i)
        end
        return nothing
    end
    @test count("vector.load", ir) == 1 && !occursin("llvm.load", ir) && count("llvm.store", ir) == 1
    # A view that is not within its tile is refused too, or one of other elements.
    T = Tile{Int32, Tuple{32}}
    @test_throws "does not lie within a tile of 32" core_code(T) do a, b, c
        IRON.tile_view(Tile{Int32, Tuple{16}}, c, 24)[1] = a[1]
        return nothing
    end
    @test_throws "has elements of that type" core_code(T) do a, b, c
        IRON.tile_view(Tile{Float32, Tuple{16}}, c, 0)[1] = 1.0f0
        return nothing
    end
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
    # An address that is not known to be aligned, and one that is not linear.
    for kernel in (copies_unaligned!, copies_squares!)
        ir = core_code(kernel, T)
        @test occursin("vector.load", ir) && !occursin("llvm.load", ir)
    end
    # Pointers for `a`, for the view of it, and one for the load from `c` and the store there.
    ir = core_code(sums_column!, T)
    @test occursin(r"iter_args\(.*\) -> \(vector<16xi32>, !llvm.ptr, !llvm.ptr, !llvm.ptr\)", ir)
    @test count("llvm.load", ir) == 3 && count("llvm.store", ir) == 1
end

@testset "multi-tile designs" begin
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
    # The cores call nothing but the setting of their rounding.
    @test count("func.call", mlir) == count("callee = @$(IRON.rounding_setter(IRON.npu2))}", mlir) == 4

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

# Copies of `K` columns of 16 rows for each of `times`, that many times over, through a memory
# tile that keeps up to `bytes` bytes and sends the columns in strips of 8 rows. With `wait`
# the sequence waits for the copies of each before it goes on.
const KEPT_OBJECT = Tile{Int8, Tuple{16, 32}}
in_strips(x) = PermutedDimsArray(reshape(x, 8, 2, 32), (1, 3, 2))
function pass_on!(y, x)
    for j in 1:size(x, 2), i in 1:size(x, 1)
        y[i, j] = x[i, j]
    end
    return nothing
end
function kept_program(K, times...; bytes = 65536, wait = false, in = "a_in", out = "c")
    rt = Runtime()
    a_in, a, c = ObjectFifo{KEPT_OBJECT}(in), ObjectFifo{KEPT_OBJECT}("a"; to_stream = in_strips), ObjectFifo{KEPT_OBJECT}(out)
    start!(rt, Worker(pass_on!, [producer(c), consumer(a)]))
    link!(rt, a_in => a; kept = bytes, col = 0)
    for (i, n) in enumerate(times)
        fill!(x -> view(x, :, (i - 1) * K .+ (1:K)), rt, producer(a_in), 1; repeat = n)
        if wait
            before = sum(times[1:(i - 1)]; init = 0)
            await!(rt, drain!(y -> view(y, :, (before * K + 1):((before + n) * K)), rt, consumer(c), 2))
        end
    end
    wait || drain!(rt, consumer(c), 2)
    return Program(npu2, rt, [Tile{Int8, Tuple{16, K * length(times)}}, Tile{Int8, Tuple{16, K * sum(times)}}])
end

# The sum of two such streams, whose links are on one memory tile.
function sum_of_two!(c, a, b)
    for j in 1:size(a, 2), i in 1:size(a, 1)
        c[i, j] = a[i, j] + b[i, j]
    end
    return nothing
end
function two_kept_program(K, times)
    rt = Runtime()
    in, out, c = ObjectFifo{KEPT_OBJECT}.(("a_in", "b_in")), ObjectFifo{KEPT_OBJECT}.(("a", "b")), ObjectFifo{KEPT_OBJECT}("c")
    start!(rt, Worker(sum_of_two!, [producer(c), consumer.(out)...]))
    for i in 1:2
        link!(rt, in[i] => out[i]; kept = 65536, col = 0)
        fill!(rt, producer(in[i]), i; repeat = times)
    end
    drain!(rt, consumer(c), 3)
    matrix(columns) = Tile{Int8, Tuple{16, columns}}
    return Program(npu2, rt, [matrix(K), matrix(K), matrix(K * times)])
end

@testset "memory tiles that send what they keep" begin
    mlir = generate_mlir(kept_program(1024, 5))
    @test occursin(r"\"aie.buffer\"\(%\d+\) <\{sym_name = \"a_in_kept\"\}> : \(index\) -> memref<65536xi8>", mlir)
    @test occursin("\"aie.route\"() <{destinations = [@a_core1_dma], sources = [@a_in_send]}>", mlir) && !occursin("iron.", mlir)
    @test !occursin("aie.objectfifo.link", mlir)

    # How often each task of the sequence runs, those that run once left out, the host's last.
    repeats(p) = [parse(Int, m[1]) + 1 for m in eachmatch(r"repeat_count = (\d+) : i32", IRON.generate_sequence(p))]
    # Half of the buffer: four times, and a last time that frees it. The host sends it once.
    @test repeats(kept_program(1024, 5)) == [4]
    # As often as the lock counts for two pieces, and once more, which the host sends again.
    @test repeats(kept_program(1024, 32)) == [31] && repeats(kept_program(1024, 33)) == [31, 2]
    # As often as the queue of the channel allows, and once more, which the host sends every time.
    @test repeats(kept_program(1024, 64)) == [31, 31, 2] && repeats(kept_program(1024, 65)) == [20, 20, 65]
    # More than the buffer goes through it, and is sent again by the host.
    @test repeats(kept_program(8192, 3)) == [6, 6, 3]

    # Two links on one memory tile, each on the channels that the placed design has for its buffer.
    parts(name) = join(
        "%$(name)_$part = \"aie.$op\"(%tile) <{sym_name = \"$(name)_$part\"}> : (index) -> $type\n"
            for (op, part, type) in (("buffer", "kept", "memref<65536xi8>"), ("lock", "space", "index"), ("lock", "full", "index"))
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
    # In the text the values have numbers, in the order of the design: `%1` is the buffer of `a_in` and `%4` that of `b_in`.
    used(text) = Set((m[2], m[1], m[3]) for m in eachmatch(r"task\"\(%0\) <\{channel = (\d) : i32, direction = (\d).*?dma_bd\"\((%\d+)\)"s, text))
    @test used(other) == Set([("0", "0", "%1"), ("1", "2", "%1"), ("0", "1", "%4"), ("1", "3", "%4")])
    @test count("use_lock\"(%2, ", other) == count("use_lock\"(%5, ", other) == 2
    @test occursin("alloc = @b_in__shim_alloc", other) && count("aie.runtime_sequence", other) == 1
    one = kept_program(1024, 5)
    @test_throws "uses \"a_in_kept\" of a memory tile, which the checkpointed design does not have" IRON.with_sequence(placed([], [], ["a_in", "c"]), one)
    @test_throws "no channel for the memory tile of \"a_in\"" IRON.with_sequence(placed([parts("a_in")], [task("a_in", 0, 0)], ["a_in", "c"]), one)

    # A FIFO of the host's can have a name that ends as those of the memory tile's parts, and names
    # can be ones that MLIR's text quotes.
    for (in, out) in (("a_in", "x_recv"), ("a_in", "a_in_send.x"), ("a-in", "1out"), ("a_in_recv", "c"))
        program = kept_program(1024, 5; in, out)
        @test occursin("\"$(in)_kept\"", generate_mlir(program))
        other = IRON.with_sequence(placed([parts(in)], [task(in, 0, 0), task(in, 1, 0)], [in, out]), program)
        @test count("dma_configure_task\"(%0)", other) == 3 && count("dma_configure_task_for", other) == 2
    end
    for out in ("a_in_send", "a_in_full", "a_core1", "a_core1_dma"), generate in (generate_mlir, IRON.generate_sequence)
        @test_throws "has a part named \"$out\": rename the FIFO" generate(kept_program(1024, 5; out))
    end

    # The buffer is part of the design, and what goes through it is not.
    @test IRON.design_difference(kept_program(1024, 5), kept_program(2048, 7)) === nothing
    @test all(bytes -> IRON.design_difference(kept_program(1024, 5), kept_program(1024, 5; bytes)) == "link 1 is another", (0, 131072))

    link = only(kept_program(1024, 5).runtime.links)
    ctx = IRON.context()
    function kept_sequence(link)
        body = IRON.IR.Block(IRON.IR.Type[], IRON.IR.Location[])
        tile = IRON.IR.result(push!(body, IRON.logical_tile_op(ctx, IRON.MemTile)), 1)
        return IRON.KeptProgram(ctx, body, link, IRON.kept_design!(body, ctx, link, tile, tile, Pair{Int, IRON.IR.Value}[]))
    end
    # Never more tasks than the queue of the channel takes.
    for repeat in 1:200, elements in (512, 1024 * 16, 1024 * 48, 1024 * 128)
        program = kept_sequence(link)
        IRON.kept_transfer!(program, elements, repeat)
        program.queued == IRON.kept_sends(link, elements, repeat) <= IRON.NPU2_MEMORY_TILE.queued_tasks || error("$elements elements $repeat times: $(program.queued) tasks")
    end
    @test IRON.kept_sends(link, 1024 * 16, 64) == IRON.NPU2_MEMORY_TILE.queued_tasks
    # What is sent once is in the task that sends the piece before for the last time, so rounds
    # of one such piece and one that is sent again start two tasks each.
    program = kept_sequence(link)
    transfers = [(512, 1); repeat([(512, 1), (1024 * 16, 4)], 3)]
    starts() = count(op -> IRON.IR.name(op) == "aiex.dma_start_task", program.body)
    started = map(eachindex(transfers)) do i
        IRON.note_result!(program)
        before = starts()
        IRON.kept_transfer!(program, transfers[i]..., transfers[(i + 1):end])
        starts() - before
    end
    @test started == [2, 1, 3, 1, 3, 1, 3] && program.chained == 0

    # What does not fit goes through the halves in chunks that leave nothing over: here of 48
    # of the 55 objects that a half has room for. Else in chunks of all of them.
    link, object = only(kept_program(1024, 5; bytes = 2 * 56 * 512 - 1024).runtime.links), 512
    @test IRON.kept_room(link, 1) == 55 * object
    @test IRON.ring_chunk(link, 384 * object) == 48 * object && IRON.kept_sends(link, 192 * object, 2) == 1
    @test IRON.ring_chunk(link, 2 * 55 * object) == IRON.ring_chunk(link, 383 * object) == 55 * object

    # What the hardware does not take is an error.
    full_queue = "starts more than 5 transfers of the memory tile of \"a_in\""
    @test_throws full_queue IRON.generate_sequence(kept_program(24576, 256))
    # Two tasks each: three are too many at once, and not with a result between them.
    @test IRON.generate_sequence(kept_program(1024, 5, 5)) isa String
    @test_throws full_queue IRON.generate_sequence(kept_program(1024, 5, 5, 5))
    @test IRON.generate_sequence(kept_program(1024, 5, 5, 5, 5; wait = true)) isa String
    # A result does not end a task that also sends the next pieces.
    program.queued, program.chained = 5, 2
    IRON.note_result!(program)
    @test program.queued == 1
    program = kept_sequence(link)
    IRON.count_full!(program, IRON.KEPT_REPEATS)
    @test_throws "would send two pieces 32 and 33 times, and its lock counts to 63" IRON.count_full!(program, IRON.KEPT_REPEATS + 1)
    # Every number of repeats has buffer descriptors of its own, for both ways together.
    several(n) = IRON.generate_sequence(kept_program(1024, (5:(4 + n))...; wait = true))
    @test several(7) isa String
    @test_throws "buffer descriptors, and the memory tile has 24 for both ways" several(12)
    @test_throws "less than two objects" kept_program(1024, 5; bytes = 1000)
    wide = ObjectFifo{Tile{Int8, Tuple{8, 8192}}}("wide"; to_stream = x -> PermutedDimsArray(reshape(x, 4, 2, 8192), (1, 3, 2)))
    @test_throws "cannot send strips of 8192 columns" link!(Runtime(), ObjectFifo{Tile{Int8, Tuple{8, 8192}}}("in") => wide; kept = 2^18)
    @test_throws "as they are or in strips of rows" link!(
        Runtime(), ObjectFifo{KEPT_OBJECT}("in") => ObjectFifo{KEPT_OBJECT}("out"; to_stream = transpose); kept = 65536
    )
    @test_throws "strips of 2 rows, which are not whole 32-bit words" link!(
        Runtime(), ObjectFifo{KEPT_OBJECT}("in") => ObjectFifo{KEPT_OBJECT}("out"; to_stream = x -> PermutedDimsArray(reshape(x, 2, 8, 32), (1, 3, 2)));
        kept = 65536
    )
    @test_throws "cannot keep -1 bytes" kept_program(1024, 5; bytes = -1)
    drained, a_in, a = Runtime(), ObjectFifo{KEPT_OBJECT}("a_in"), ObjectFifo{KEPT_OBJECT}("a")
    link!(drained, a_in => a; kept = 65536)
    fill!(drained, producer(a_in), 1)
    drain!(drained, consumer(a), 2)
    @test_throws "no worker takes \"a\"" generate_mlir(Program(npu2, drained, [KEPT_OBJECT, KEPT_OBJECT]))
    for option in ((; repeat = 2), (; from_stream = transpose))
        @test_throws "a memory tile with `kept` does not follow" link!(
            Runtime(), ObjectFifo{KEPT_OBJECT}("in") => ObjectFifo{KEPT_OBJECT}("out"; option...); kept = 65536
        )
    end
    halves = [ObjectFifo{Tile{Int8, Tuple{16, 16}}}("half$i") for i in 1:2]
    @test_throws "keeps what one FIFO sends to one other" link!(Runtime(), ObjectFifo{KEPT_OBJECT}("in") => halves; kept = 65536)
end
