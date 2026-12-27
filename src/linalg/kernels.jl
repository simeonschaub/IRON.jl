# What the cores run of a matrix product: the products of one tile of each
# operand for `Int8` and `BFloat16`, the decoding of operand tiles in lower
# precision to `BFloat16`, and the core program of the design written by hand
# (see `design.jl`).

const BFloat16 = Core.BFloat16

"""
    acctype(T) -> Type

The element type a product of two matrices stored as `T` is accumulated in on the
NPU: `Int32` for `Int8`, and `Float32` for `BFloat16` and for what the cores
decode to it (see [`operand_family`](@ref)). It is the element type of `A * B`.
"""
acctype(::Type{Int8}) = Int32
acctype(::Type{T}) where {T} = (operand_family(T); Float32)

# --- Int8 -----------------------------------------------------------------------

# The number of 8x8 blocks of C worked on at once. Their accumulators are
# independent, and interleaving their multiplies keeps the vector unit busy while
# each one's result is still in the pipeline.
const BLOCKS = 4

# `c += a * b` for one tile of each, with the 8x8 by 8x8 block product. `a` is `MB`
# strips of 8 rows, `b` is `KB` strips of 8 rows, and `c` is laid out like `a`.
function matmul_tile!(
        a::Tile{Int8, Tuple{8, K, MB}}, b::Tile{Int8, Tuple{8, N, KB}},
        c::Tile{Int32, Tuple{8, N, MB}},
    ) where {K, N, MB, KB}
    for bi in 1:MB, j in 1:(8 * BLOCKS):N
        mac_blocks!(a, b, c, bi, j)
    end
    return nothing
end

# `BLOCKS` neighboring blocks of strip `bi` of C, starting at column `j`: load
# them, add the products of the `KB` block pairs that contribute, store them. The
# loop over `KB` is written out because a multiply is a single instruction and a
# loop branch costs several. With `transposed`, `a` holds blocks of A' (block `kk`
# of strip `bi` at column `8 * (bi - 1) + 1` of page `kk`) and each is transposed
# after loading.
function mac_blocks_body(KB, transposed)
    acc = [Symbol(:acc, u) for u in 1:BLOCKS]
    col = [:(j + $(8 * (u - 1))) for u in 1:BLOCKS]
    body = Expr(:block, Expr(:meta, :inline))
    for u in 1:BLOCKS
        push!(body.args, :($(acc[u]) = vload(Mat{8, 8, Int32}, c, 1, $(col[u]), bi)))
    end
    for kk in 1:KB
        if transposed
            push!(body.args, :(av = transpose(vload(Mat{8, 8, Int8}, a, 1, 8 * (bi - 1) + 1, $kk))))
        else
            push!(body.args, :(av = vload(Mat{8, 8, Int8}, a, 1, $(8 * (kk - 1) + 1), bi)))
        end
        for u in 1:BLOCKS
            bv = :(vload(Mat{8, 8, Int8}, b, 1, $(col[u]), $kk))
            push!(body.args, :($(acc[u]) = vmatmul(av, $bv, $(acc[u]))))
        end
    end
    for u in 1:BLOCKS
        push!(body.args, :(vstore!($(acc[u]), c, 1, $(col[u]), bi)))
    end
    push!(body.args, :(return nothing))
    return body
end

@generated mac_blocks!(
    a::Tile{Int8, Tuple{8, K, MB}}, b::Tile{Int8, Tuple{8, N, KB}},
    c::Tile{Int32, Tuple{8, N, MB}}, bi, j,
) where {K, N, MB, KB} = mac_blocks_body(KB, false)

@generated mac_blocks_transposed!(
    a::Tile{Int8, Tuple{8, M, KB}}, b::Tile{Int8, Tuple{8, N, KB}},
    c::Tile{Int32, Tuple{8, N, MB}}, bi, j,
) where {M, N, MB, KB} = mac_blocks_body(KB, true)

# With A transposed: `c += a' * b`, where `a` is the `k x m` tile of A' as `KB`
# strips of 8 rows, like `b`.
function matmul_transposed_tile!(
        a::Tile{Int8, Tuple{8, M, KB}}, b::Tile{Int8, Tuple{8, N, KB}},
        c::Tile{Int32, Tuple{8, N, MB}},
    ) where {M, N, MB, KB}
    for bi in 1:MB, j in 1:(8 * BLOCKS):N
        mac_blocks_transposed!(a, b, c, bi, j)
    end
    return nothing
end

# --- BFloat16 -------------------------------------------------------------------

# `c += a * b` for one tile of each, all plain matrices. The vector unit multiplies
# 16 `BFloat16` lanes into a `Float32` accumulator, so a column of C is `M / 16`
# accumulators, each taking a column of `a` times one element of `b` per step.
# (The unit also has a 4x8 by 8x4 `BFloat16` block product, reachable with
# `vmatmul`, but it is expanded into eight such multiplies plus shuffles and is
# several times slower than this.)
matmul_tile!(
    a::Tile{BFloat16, Tuple{M, K, 1}}, b::Tile{BFloat16, Tuple{K, N, 1}},
    c::Tile{Float32, Tuple{M, N, 1}},
) where {M, K, N} = mac_columns!(a, b, c, Val(M), Val(1))

# The product of the first `R` rows of `a` and of its columns from `K0` on with the
# matching rows of `b`, added into the first `R` rows of `c`. A design whose
# matrices are not whole tiles uses a part of a tile this way.
#
# The loop along K is one step per iteration: it compiles to a hardware loop,
# which has no branch to amortize, and written out several steps at a time it
# needs more vector registers than there are.
#
# `k0` is `Val(K0)`, or an `Int32` for a column that is known at run time only.
# The steps from such a column on are made in runs of 32, 16, 8, 4, 2 and 1, each
# only if the number of steps has that bit set: a loop of a known number of steps
# is one whose steps the compiler overlaps, which makes a step several times
# faster than in a loop that may have none.
#
# Likewise `columns` is `nothing` for all `N` columns of the tiles of B and of the
# result, or an `Int32` for the first that many. Counts known at run time only
# are `Int32`, in which the cores count their loops without the carries of a
# 64-bit counter.
@generated function mac_columns!(
        a::Tile{BFloat16, Tuple{M, K, 1}}, b::Tile{BFloat16, Tuple{K, N, 1}},
        c::Tile{Float32, Tuple{M, N, 1}}, ::Val{R}, k0, columns = nothing,
    ) where {M, K, N, R}
    all_j = columns === Nothing ? :(1:N) : :(Int32(1):columns)
    # The columns of C, for the accumulators `us`, each of 16 rows.
    function part(us)
        acc = Dict(u => Symbol(:acc, u) for u in us)
        row = Dict(u => 16 * (u - 1) + 1 for u in us)
        load = [:($(acc[u]) = vload(Vec{16, Float32}, c, $(row[u]), Int(j), 1)) for u in us]
        # One step: column `kk` of `a` times element `kk` of the column of `b`.
        function step(kk)
            mac = map(us) do u
                av = :(Vec{16, Float32}(vload(Vec{16, BFloat16}, a, $(row[u]), $kk, 1)))
                :($(acc[u]) = muladd($av, bv, $(acc[u])))
            end
            return quote
                bv = Vec{16, Float32}(Vec{16, BFloat16}(b[$kk, Int(j), 1]))
                $(mac...)
            end
        end
        steps = if k0 <: Val
            :(
                for kk in $(k0.parameters[1]):K
                    $(step(:kk))
                end
            )
        else
            runs = map(filter(<(K), [32, 16, 8, 4, 2, 1])) do run
                quote
                    if (rest & $(Int32(run))) != 0
                        for kk in next:(next + $(Int32(run - 1)))
                            $(step(:(Int(kk))))
                        end
                        next += $(Int32(run))
                    end
                end
            end
            quote
                next = k0
                rest = Int32(K + 1) - k0
                $(runs...)
            end
        end
        store = [:(vstore!($(acc[u]), c, $(row[u]), Int(j), 1)) for u in us]
        return quote
            for j in $all_j
                $(load...)
                $steps
                $(store...)
            end
        end
    end
    # A column of more than 64 rows is accumulated 64 rows at a time: the vector
    # unit does not hold more accumulators than that takes.
    parts = [part(collect(us)) for us in Iterators.partition(1:(R ÷ 16), 4)]
    body = Expr(:block, reduce(vcat, [p.args for p in parts])..., :(return nothing))
    return Expr(:block, Expr(:meta, :inline), body.args...)
end

# --- decoding -------------------------------------------------------------------

# How a tile of operand elements `T` is decoded, 32 codes at a time: `R` runs make
# up a group, which is 32 codes stored one per byte (`:bytes`), a group of packed
# codes, or a group of the blocks of an MX superblock.
struct Runs{Kind, R} end
runs(::Type{T}) where {T} = Runs{:bytes, 1}()
runs(::Type{Packed{F}}) where {F} = Runs{:packed, codes_per_unit(code_bits(microfloat_format(F)))}()
runs(::Type{MX{F}}) where {F} = Runs{:mx, mx_group_blocks(code_bits(mx_format(F)))}()

"""
    decode_tile!(src::Tile{T}, dst::Tile{BFloat16})

Decode a tile of an operand in lower precision into the `BFloat16` tile `dst`,
`D x E`. `src` is the `Q` chunks of the tile, each the elements of `E / Q` columns
of `dst` end to end (see `chunk_columns`): `Q = E` columns of `D` codes for a
microfloat stored one per byte, and chunks of whole groups of packed codes or of
whole MX superblocks otherwise.
"""
@inline decode_tile!(src::Tile{T}, dst::Tile{BFloat16}) where {T} = decode_runs!(src, dst, runs(T))

# The loop body is written out for a span of whole groups and whole columns, in
# which every run of 32 codes has a fixed place.
@generated function decode_runs!(
        src::Tile{T, Tuple{P, Q, 1}}, dst::Tile{BFloat16, Tuple{D, E, 1}}, ::Runs{Kind, R},
    ) where {T, P, Q, D, E, Kind, R}
    c = E ÷ Q                              # columns of `dst` in a chunk
    codes = Kind === :mx ? MX_SUPERBLOCK * MX_BLOCK : D * c  # in a superblock, or in the chunk
    span = lcm(D, UNIT_LANES * R)
    (D % UNIT_LANES == 0 && E % Q == 0 && codes % span == 0) || error(
        "IRON: a $D x $E tile is not whole runs of $UNIT_LANES codes in $Q chunks of $T"
    )
    spans, columns, groups = codes ÷ span, span ÷ D, span ÷ (UNIT_LANES * R)
    superblocks = D * c ÷ codes
    bytes = P ÷ superblocks                # of a superblock, or of the chunk
    extent = bytes ÷ (codes ÷ (UNIT_LANES * R))  # of a group of packed codes
    V = Vec{UNIT_LANES, BFloat16}
    body = map(0:(span ÷ UNIT_LANES - 1)) do u
        group = :($groups * v + $(u ÷ R))
        column = :($c * (q - 1) + $(codes ÷ D) * s + $columns * v + $(UNIT_LANES * u ÷ D + 1))
        run = if Kind === :mx
            :(vunpack($V, src, $(u % R + 1), $group + 1, $bytes * s + 1, q, 1))
        elseif Kind === :packed
            :(vunpack($V, src, $(u % R + 1), $extent * $group + 1, q, 1))
        else
            :($V(vload(Vec{$UNIT_LANES, $T}, src, $UNIT_LANES * $group + 1, q, 1)))
        end
        :(vstore!($run, dst, $(UNIT_LANES * u % D + 1), $column, 1))
    end
    loop = quote
        for q in 1:$Q, s in 0:$(superblocks - 1), v in 0:$(spans - 1)
            $(body...)
        end
        return nothing
    end
    return Expr(:block, Expr(:meta, :inline), loop.args...)
end

@inline finish!(fifo, ::Nothing) = release!(fifo)
@inline finish!(fifo, ::Tile) = nothing

# --- core programs --------------------------------------------------------------

function zero_tile!(c::Tile{S, Tuple{R, N, MB}}) where {S, R, N, MB}
    z = zero(Vec{16, S})
    if R >= 16
        for bi in 1:MB, j in 1:N, i in 1:16:R
            vstore!(z, c, i, j, bi)
        end
    else
        for bi in 1:MB, j in 1:(16 ÷ R):N
            vstore!(z, c, 1, j, bi)
        end
    end
    return nothing
end

mac_columns!(
    a::Tile{Int8, Tuple{8, K, MB}}, b::Tile{Int8, Tuple{8, N, KB}},
    c::Tile{Int32, Tuple{8, N, MB}}, ::Val, ::Val{1}, ::Nothing = nothing,
) where {K, N, MB, KB} = matmul_tile!(a, b, c)

function matmul_transposed_core(a, b, c, ::Val{KT}) where {KT}
    ct = acquire!(c)
    zero_tile!(ct)
    for _ in 1:KT
        matmul_transposed_tile!(acquire!(a), acquire!(b), ct)
        release!(a)
        release!(b)
    end
    release!(c)
    return nothing
end
