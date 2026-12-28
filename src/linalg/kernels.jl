# What the cores run of the design written by hand (see `design.jl`): the
# product of one tile of each operand, and the program around it.

# The number of 8x8 blocks of C worked on at once. Their accumulators are
# independent, and interleaving their multiplies keeps the vector unit busy while
# each one's result is still in the pipeline.
const BLOCKS = 4

# `BLOCKS` neighboring blocks of strip `bi` of C, starting at column `j`: load
# them, add the products of the `KB` block pairs that contribute, store them. The
# loop over `KB` is written out because a multiply is a single instruction and a
# loop branch costs several. `a` holds blocks of A' (block `kk` of strip `bi` at
# column `8 * (bi - 1) + 1` of page `kk`), and each is transposed after loading.
@generated function mac_blocks_transposed!(
        a::Tile{Int8, Tuple{8, M, KB}}, b::Tile{Int8, Tuple{8, N, KB}},
        c::Tile{Int32, Tuple{8, N, MB}}, bi, j,
    ) where {M, N, MB, KB}
    acc = [Symbol(:acc, u) for u in 1:BLOCKS]
    col = [:(j + $(8 * (u - 1))) for u in 1:BLOCKS]
    body = Expr(:block)
    for u in 1:BLOCKS
        push!(body.args, :($(acc[u]) = vload(Mat{8, 8, Int32}, c, 1, $(col[u]), bi)))
    end
    for kk in 1:KB
        push!(body.args, :(av = transpose(vload(Mat{8, 8, Int8}, a, 1, 8 * (bi - 1) + 1, $kk))))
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

# `c += a' * b` for one tile of each, with the 8x8 by 8x8 block product, where `a` is the `k x m` tile of A' as `KB`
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
