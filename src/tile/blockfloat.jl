# `nt.muladd_fast`: products of tiles of `BFloat16` that the core rounds to block
# floating point first. The file is part of the module `NPUTile`.
#
# The vector unit multiplies blocks of 8x8 numbers that share exponents by 8
# (`bfp16ebs8`) and adds the product to a block of `Float32` in one instruction.
# The tiles of a kernel are plain matrices, so a core gathers their blocks of
# 8x8, converts them, and keeps them for the product. The sums are in blocks of
# 8x8 as those of products of `Int8` are (see `integers.jl` and `layouts.jl`).

using ..IRON: BLOCK_BYTES, load_floats, store_floats!, to_shared_exponents, multiply_floats, vzip_wide

# What a product is marked with (`coded` of `nputile.mac`) if its factors are
# rounded to block floating point.
struct BlockFloat end

const FAST_PROBLEM = "`nt.muladd_fast` takes tiles that are matrices of `BFloat16`, `M x K` and `K x N`, and adds their \
    product to one of `Float32`, `M x N`, with `M` and `N` multiples of 16 and `K` a multiple of 8. For other sizes and \
    types use `muladd`"

"""
    nt.muladd_fast(a, b, c) -> Tile{Float32}

`a * b + c` as [`muladd`](@ref nt.Tile) of tiles gives it, but with `a` and `b`
rounded, which lets the vector unit multiply many times faster. It is for
products that tolerate an error of about 1%, as the layers of many neural
networks do. `muladd` is exact in its products and stays the default.

`a` is an `M x K` and `b` a `K x N` tile of `BFloat16`, and `c` an `M x N` tile
of `Float32`. `M` and `N` are multiples of 16, and `K` is a multiple of 8.
Anything else is an error when the kernel is compiled.

Every 8 numbers that follow each other along `K` (in a row of `a`, in a column
of `b`) get one exponent, that of the largest of them, and keep 7 bits and a sign
each:

  - For factors of similar magnitude, such as normally distributed ones, the
    result is off by about 1%, as the norm of the error over the norm of the
    result. The sums themselves are in `Float32`.
  - An outlier costs the 7 numbers that share its exponent their precision. Each
    is off by up to 1/128 of the outlier's magnitude, so those smaller than that
    become zero.
  - If one of the 8 is infinite or NaN, all 8 count as NaN, and so does every
    sum that one of them is a part of.

A core that calls it rounds halves to even, so it cannot have a
[`vsrs`](@ref) with a shift as well, which is an error.

    acc = nt.muladd_fast(a, b, zeros(Float32, M, N))
"""
@inline function muladd_fast(a::MatrixTile{BFloat16, M, K}, b::MatrixTile{BFloat16, K, N}, c::MatrixTile{Float32, M, N}) where {M, K, N}
    (M % 16 == 0 && K % 8 == 0 && N % 16 == 0) || kernel_problem(FAST_PROBLEM)
    return tile_mac(a, b, tile_copy(c), Val(BlockFloat))
end
@inline muladd_fast(a, b, c) = kernel_problem(FAST_PROBLEM)

# The columns of the first factor that are converted at a time.
const CONVERTED_COLUMNS = 64

# Blocks are kept in the order that the product reads them: two rows of blocks of
# the first factor in turn along `K`, and then the next two; for the second
# factor the same with two columns of blocks. Two such rows or columns, of
# `columns` numbers each, are a run of this many bytes. It starts at a multiple of
# 64 bytes: the code that `aiecc` (mlir-aie 1.5.0) makes of a loop over a run
# loads 9 vectors for 8 blocks, which are the blocks only from such a place on.
run_bytes(columns::Int) = cld(2 * BLOCK_BYTES * (columns ÷ 8), 64) * 64

# The code of `nputile.mac` for `muladd_fast`: the sums `c` are in blocks. The
# second factor is converted whole, into `bs`, and the first a part at a time,
# into `as`.
@generated function mac_code!(
        c::MatrixTile{Float32, M, N}, a::MatrixTile{BFloat16, M, U}, b::MatrixTile{BFloat16, K, N}, bs::Tile{Int8}, as::Tile{Int8},
        ::Val{BlockFloat}, ::Val{U}, ::Val,
    ) where {M, N, K, U}
    width = min(U, CONVERTED_COLUMNS)
    count, rest = divrem(U, width)
    blocks(columns) = (M ÷ 8, N ÷ 8, columns ÷ 8, U ÷ 8)
    last_part = quote
        convert_first!(as, a, $(U - rest), Val($rest))
        mac_blocks!(cs, as, bs, $((U - rest) ÷ 8), Val($(blocks(rest))))
    end
    rest == 0 && (last_part = nothing)
    return quote
        Base.@_inline_meta
        convert_second!(bs, b, Val(U))
        cs = tile_view(Tile{Float32, Tuple{$(M * N)}}, c, 0)
        for p in 0:$(count - 1)
            convert_first!(as, a, $width * p, Val($width))
            mac_blocks!(cs, as, bs, $(width ÷ 8) * p, Val($(blocks(width))))
        end
        $last_part
        return c
    end
end
mac_work(
    ::Type{<:Tile{Float32, Tuple{M, N}}}, ::Type{<:Tile{BFloat16, Tuple{M, U}}}, ::Type{<:Tile{BFloat16}}, ::Val{BlockFloat}, ::Val{U},
) where {M, N, U} =
    (Tile{Int8, Tuple{run_bytes(U) * (N ÷ 16)}}, Tile{Int8, Tuple{run_bytes(min(U, CONVERTED_COLUMNS)) * (M ÷ 16)}})

# The four blocks of 8x8 of 8 columns of 32 rows, each as the vectors of its
# first and its last 4 columns: twice the transpose of a 4x4 matrix whose
# elements are 8 numbers.
@inline function gathered(v::NTuple{8, Vec{32, BFloat16}})
    return map(tuple, transposed_wide(v[1], v[2], v[3], v[4]), transposed_wide(v[5], v[6], v[7], v[8]))
end
@inline transposed_wide(a, b, c, d) = zipped_pairs(zipped_wide(a, b, c, d))
@inline zipped_wide(a, b, c, d) = (
    vzip_wide(a, c, Val(1), Val(16)), vzip_wide(b, d, Val(1), Val(16)),
    vzip_wide(a, c, Val(2), Val(16)), vzip_wide(b, d, Val(2), Val(16)),
)
@inline zipped_pairs(v::NTuple{4, Vec{32, BFloat16}}) = (
    vzip_wide(v[1], v[2], Val(1), Val(16)), vzip_wide(v[1], v[2], Val(2), Val(16)),
    vzip_wide(v[3], v[4], Val(1), Val(16)), vzip_wide(v[3], v[4], Val(2), Val(16)),
)

# The code that converts 8 columns of the `rows` rows of a matrix with columns of
# `stride` numbers: those of the tile `columns`, from its start on. `place(r)` is
# the byte of the tile `out` that the block of rows `8r + 1` to `8r + 8` goes to.
# The tiles are views that start where they are needed, which leaves constant
# offsets, and the unit adds those itself.
function converted_columns(columns, stride, rows, out, place, by_rows)
    # The last rows are the last 32, some of them twice. A tile of 16 rows is half
    # of the vectors, and the other half is not used.
    held = min(rows, 32)
    return map(unique([0:32:(rows - 32); rows - held])) do row
        vectors = map(0:7) do c
            q, r = divrem(c * stride + row, 32)
            v = :(vload(Vec{32, BFloat16}, $columns, $(32 * q + 1)))
            r == 0 && return v
            w = r + held > 32 ? :(vload(Vec{32, BFloat16}, $columns, $(32 * q + 33))) : v
            return :(vwindow($v, $w, $r))
        end
        quote
            blocks = gathered(($(vectors...),))
            $((:(store_floats!(to_shared_exponents(blocks[$(b + 1)]..., Val($by_rows)), $out, $(place(row ÷ 8 + b)))) for b in 0:(held ÷ 8 - 1))...)
        end
    end
end

# Columns `first + 1` to `first + C` of the first factor, and the first `U` rows of
# the second, converted.
@generated function convert_first!(out::Tile{Int8}, a::MatrixTile{BFloat16, M, K}, first::Int, ::Val{C}) where {M, K, C}
    run = run_bytes(C)
    place(r) = run * (r ÷ 2) + BLOCK_BYTES * (r % 2)
    return quote
        Base.@_inline_meta
        for g in 0:$(C ÷ 8 - 1)
            columns = tile_view(Tile{BFloat16, Tuple{$(8 * M)}}, a, $M * first + $(8 * M) * g)
            to = tile_view(Tile{Int8, Tuple{$(run * (M ÷ 16 - 1) + 2 * BLOCK_BYTES)}}, out, $(2 * BLOCK_BYTES) * g)
            $(converted_columns(:columns, M, M, :to, place, true)...)
        end
        return nothing
    end
end
@generated function convert_second!(out::Tile{Int8}, b::MatrixTile{BFloat16, K, N}, ::Val{U}) where {K, N, U}
    run = run_bytes(U)
    code(second) = quote
        columns = tile_view(Tile{BFloat16, Tuple{$(8 * K)}}, b, $(16 * K) * g + $(8 * K * second))
        $(converted_columns(:columns, K, U, :to, r -> BLOCK_BYTES * (2 * r + second), false)...)
    end
    return quote
        Base.@_inline_meta
        for g in 0:$(N ÷ 16 - 1)
            to = tile_view(Tile{Int8, Tuple{$run}}, out, $run * g)
            $(code(0))
            $(code(1))
        end
        return nothing
    end
end

# The product of the converted `a`, `KB` columns of `MB` blocks, and as many
# blocks of each of the `NB` columns of `b`, which has `strips` in a column, from
# `first` on, a multiple of 4. It is added to the blocks `c`, 2x2 blocks of the
# sums at once, which gives the unit a product to start in every cycle.
@generated function mac_blocks!(c::Tile{Float32}, a::Tile{Int8}, b::Tile{Int8}, first::Int, ::Val{Blocks}) where {Blocks}
    MB, NB, KB, strips = Blocks
    accs = [Symbol(:acc, i, j) for i in 0:1, j in 0:1]
    places = [64 * (i + MB * j) + 1 for i in 0:1, j in 0:1]
    function step(k, u)
        at(start) = :($start + $(2 * BLOCK_BYTES) * $k + $(2 * BLOCK_BYTES * u))
        return quote
            a0, a1 = load_floats(a, $(at(:left))), load_floats(a, $(at(:(left + $BLOCK_BYTES))))
            b0, b1 = load_floats(b, $(at(:right))), load_floats(b, $(at(:(right + $BLOCK_BYTES))))
            $((:($(accs[i + 1, j + 1]) = multiply_floats($(Symbol(:a, i)), $(Symbol(:b, j)), $(accs[i + 1, j + 1]))) for i in 0:1, j in 0:1)...)
        end
    end
    # Four steps an iteration read 8 blocks of each factor, which are 9 vectors.
    whole = KB ÷ 4
    steps = quote
        for k in 0:$(whole - 1)
            $((step(:(4 * k), u) for u in 0:3)...)
        end
    end
    whole == 0 && (steps = nothing)
    return quote
        Base.@_inline_meta
        for n in 0:$(NB ÷ 2 - 1), m in 0:$(MB ÷ 2 - 1)
            left = $(run_bytes(8 * KB)) * m
            right = $(run_bytes(8 * strips)) * n + $(2 * BLOCK_BYTES) * first
            sums = tile_view(Tile{Float32, Tuple{$(64 * (MB + 2))}}, c, $(128 * MB) * n + 128 * m)
            $((:($acc = vload(Mat{8, 8, Float32}, sums, $place)) for (acc, place) in zip(accs, places))...)
            $steps
            $((step(0, u) for u in (4 * whole):(KB - 1))...)
            $((:(vstore!($acc, sums, $place)) for (acc, place) in zip(accs, places))...)
        end
        return nothing
    end
end

# Sums of `Float32` in blocks and back (see `in_blocks!`), 8 columns at a time:
# two columns of 16 rows are a quarter of two blocks each.
@inline in_blocks!(c::MatrixTile{Float32}, held::Tile{Float32}) = reordered!(c, held, Val(true))
@inline in_columns!(c::MatrixTile{Float32}, held::Tile{Float32}) = reordered!(c, held, Val(false))
layout_work(::Type{<:MatrixTile{Float32, M, N}}) where {M, N} = (Tile{Float32, Tuple{M * 8}},)
@generated function reordered!(c::MatrixTile{Float32, M, N}, held::Tile{Float32}, ::Val{Blocks}) where {M, N, Blocks}
    moves = map(0:3) do j
        # From 0: a pair of columns, and the same quarter of two blocks.
        columns, blocks = (2 * M * j, 2 * M * j + M), (16 * j, 16 * j + 64)
        from, to = Blocks ? (columns, blocks) : (blocks, columns)
        x, y = Symbol(:x, j), Symbol(:y, j)
        load = quote
            $x = vload(Vec{16, Float32}, from, $(from[1] + 1))
            $y = vload(Vec{16, Float32}, from, $(from[2] + 1))
        end
        store = quote
            vstore!(vzip_wide($x, $y, Val(1), Val(32)), to, $(to[1] + 1))
            vstore!(vzip_wide($x, $y, Val(2), Val(32)), to, $(to[2] + 1))
        end
        (load, store)
    end
    # What 16 rows of the columns take, and what two blocks do. A view that starts
    # where an iteration does leaves constant offsets, which the unit adds itself.
    reads, writes = Blocks ? (16, 128) : (128, 16)
    rows, pair = Tile{Float32, Tuple{7 * M + 16}}, Tile{Float32, Tuple{128}}
    From, To = Blocks ? (rows, pair) : (pair, rows)
    return quote
        Base.@_inline_meta
        for g in 0:$(N ÷ 8 - 1)
            for u in 0:$(M ÷ 16 - 1)
                from = tile_view($From, c, $(8 * M) * g + $reads * u)
                to = tile_view($To, held, $writes * u)
                $(first.(moves)...)
                $(last.(moves)...)
            end
            for v in 0:$(M ÷ 16 - 1)
                from, to = tile_view($pair, held, 128 * v), tile_view($pair, c, $(8 * M) * g + 128 * v)
                $((:(vstore!(vload(Vec{16, Float32}, from, $(16 * i + 1)), to, $(16 * i + 1))) for i in 0:7)...)
            end
        end
        return c
    end
end
