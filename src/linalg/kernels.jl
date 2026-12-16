# The programs the cores run in a whole-array matrix multiply (see `design.jl`): the
# tile kernels for `Int8` and `BFloat16` operands, the decoding of operand tiles in
# lower precision to `BFloat16`, and the core programs that hold a tile of the
# result while the operand tiles that contribute to it go by.

const BFloat16 = Core.BFloat16

"""
    acctype(T) -> Type

The element type a product of two matrices stored as `T` is accumulated in on the
NPU: `Int32` for `Int8`, and `Float32` for `BFloat16` and for what the cores
decode to it (see [`operand_family`](@ref)). It is the element type of `A * B`.
"""
acctype(::Type{Int8}) = Int32
acctype(::Type{T}) where {T} = (operand_family(T); Float32)

# How a core wants its tiles: an `m x k` tile of A as strips of `R` rows and a
# `k x n` tile of B as strips of `Q` rows, so that a block of the vector unit's
# product is contiguous in memory. The `BFloat16` kernel works on whole columns,
# which a plain matrix already has contiguous.
striprows(::Type{Int8}, m, k) = (8, 8)
striprows(::Type{BFloat16}, m, k) = (m, k)

# The default number of rows in a core's tile of A and C. A compute tile has
# 64 KiB for two tiles of A, two of B, one of C and the stack; with 64-square
# tiles of B that leaves room for 128 rows of `Int8` but only 64 of `BFloat16`.
# Taller tiles halve how often B is resent and double the length of the
# contiguous runs the host's DMA reads from A.
tilerows(::Type{Int8}) = 128
tilerows(::Type{BFloat16}) = 64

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

# The tile of an operand to multiply with: the next object of its FIFO, or for an
# operand in lower precision the core's buffer `decoded`, into which the object is
# decoded. The FIFO's object is released then, so the next one arrives during the
# multiply, and `finish!` releases it otherwise.
@inline operand!(fifo, ::Nothing) = acquire!(fifo)
@inline function operand!(fifo, decoded::Tile)
    decode_tile!(acquire!(fifo), decoded)
    release!(fifo)
    return decoded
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

# In the staged design a tile of `Int8` operands is strips of blocks, and all of
# it is computed with, whatever part of it a product uses.
zero_rows!(c::Tile{Int32, Tuple{8, N, MB}}, ::Val) where {N, MB} = zero_tile!(c)
mac_columns!(
    a::Tile{Int8, Tuple{8, K, MB}}, b::Tile{Int8, Tuple{8, N, KB}},
    c::Tile{Int32, Tuple{8, N, MB}}, ::Val, ::Val{1}, ::Nothing = nothing,
) where {K, N, MB, KB} = matmul_tile!(a, b, c)

# The first `R` rows of a plain matrix tile, in all of its columns or the first
# `columns`.
function zero_rows!(c::Tile{S, Tuple{M, N, 1}}, ::Val{R}, columns::Integer = N) where {S, M, N, R}
    z = zero(Vec{16, S})
    for j in one(columns):columns, i in 1:16:R
        vstore!(z, c, i, Int(j), 1)
    end
    return nothing
end

# What one core runs: hold a C tile across the `KT` tile pairs that add into it.
function matmul_core(a, b, c, ::Val{KT}) where {KT}
    ct = acquire!(c)
    zero_tile!(ct)
    for _ in 1:KT
        matmul_tile!(acquire!(a), acquire!(b), ct)
        release!(a)
        release!(b)
    end
    release!(c)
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

"""
    CoreStage{Active,Tiles,Full,K0,R,F,O}()

What a core does for one product of a staged design (see [`matmul_program`](@ref)):
it computes `Tiles` tiles of the result, each from `Full` whole pairs of operand
tiles and, if `K0 > 1`, a last pair of which the columns of A (and rows of B) from
`K0` on count. It uses the first `R` rows of its tiles, applies the function `F()`
(a [`Hole`](@ref), or `nothing`) and stores the result with element type `O`.

A core that is not `Active` in the product has no tile of it to compute. It still
receives the tiles of B that go to its row of the array, and takes them off the
FIFO: `Tiles` of them.
"""
struct CoreStage{Active, Tiles, Full, K0, R, F, O} end

# Add one pair of operand tiles into `tile`. `da` and `db` are the buffers that
# operands in lower precision are decoded into, or `nothing`.
@inline function accumulate!(a, b, da, db, tile, r::Val, k0, columns = nothing)
    at = operand!(a, da)
    bt = operand!(b, db)
    mac_columns!(at, bt, tile, r, k0, columns)
    finish!(a, da)
    finish!(b, db)
    return nothing
end

# The statements of one stage. With `inplace` a tile of the result is accumulated
# where it is sent from; otherwise in `acc`, a buffer of the core's own, from which
# the stage's function writes the tile to send.
function stage_code(::Type{CoreStage{Active, Tiles, Full, K0, R, F, O}}, inplace::Bool, strips::Bool = false) where {Active, Tiles, Full, K0, R, F, O}
    Active || return quote
        for _ in 1:$Tiles
            acquire!(b)
            release!(b)
        end
    end
    f = F === Nothing ? nothing : F()
    last = K0 > 1 ? :(accumulate!(a, b, da, db, tile, Val($R), Val($K0))) : nothing
    return quote
        for _ in 1:$Tiles
            load_arguments!($f, a, ev, Val($R))
            tile = $(inplace ? :(acquire!(c)) : :acc)
            zero_rows!(tile, Val($R))
            for _ in 1:$Full
                accumulate!(a, b, da, db, tile, Val($R), Val(1))
            end
            $last
            store_tile!($f, tile, $(inplace ? :tile : :(acquire!(c))), ev, Val($R), $O, nothing)
            release!(c)
        end
    end
end

"""
    GenericStage{R,F,O}()

What a core of a shape-generic design does for one product: what a
[`CoreStage`](@ref) does, with the sizes read at run time. The first object of
the stage on A's FIFO is a header (see [`write_header!`](@ref)) with the values
`HEADER_FIELDS` names, in that order:

- `bands` and `groups`: the core computes `bands * groups` tiles of the result,
  `groups` for each block of rows of A it is sent;
- `columns` and `last`: of each tile it computes the first `columns` columns, and
  of the last tile of every block of rows the first `last`. The other columns of
  a tile it sends hold no result;
- `full`: the number of whole pairs of operand tiles a tile of the result takes;
- `k0`: the column of A (and row of B) from which the last pair counts, 1 if
  there is no last pair;
- `active`: 1 for a core that computes these tiles, and 0 for one that has no
  tile of the product to compute. Such a core takes the tiles of B that go to its
  row of the array off its FIFO without using them, as many as the counts above
  say an active core is sent.

Each value is at most 65535.

The core uses the first `R` rows of its tiles, applies `F()` to the columns it
computes and stores the result with element type `O`, as with a `CoreStage`. So every core of the design runs the
same program, whatever the sizes of the product.

A core of a design for `Int8` operands, whose tiles are strips of blocks,
computes every tile whole: it does not use `columns` and `last`, and its header
has `k0 = 1`, as the host fills the last tile of A along `K` with zeros instead
(see [`GenericLayout`](@ref)).
"""
struct GenericStage{R, F, O} end

# The values of a header, in the order they are stored in (see `GenericStage`).
const HEADER_FIELDS = (:bands, :groups, :columns, :last, :full, :k0, :active)

"""
    header_value(header, i) -> Int32

Value `i` of a header object of a shape-generic design (see [`GenericStage`](@ref)).
In an object of 16-bit elements it is element `i` of the first column, read as a
`UInt16`. In an object of bytes it is two bytes, the low one first, of those
that run down the first 8 rows and then along the columns: bytes `2i - 1` and
`2i`. A tile of `Int8` reaches a core as strips of 8 rows, of which the first
has these bytes where the host put them.
"""
@inline function header_value(h::Tile{T}, i::Int) where {T}
    sizeof(T) == 2 && return Int32(reinterpret(UInt16, h[i, 1, 1]))
    byte(p) = Int32(reinterpret(UInt8, h[p % 8 + 1, p ÷ 8 + 1, 1]))
    return byte(2 * i - 2) + Int32(256) * byte(2 * i - 1)
end

"""
    write_header!(object, values)

Write `values`, integers from 0 to 65535, into `object`, a header object of
16-bit elements or of bytes as the host holds it (a matrix, or for 16-bit
elements its first column), as [`header_value`](@ref) reads them.
"""
function write_header!(object::AbstractVecOrMat{T}, values) where {T}
    bytes = sizeof(T)
    (bytes == 2 || (bytes == 1 && object isa AbstractMatrix)) ||
        error("IRON: a header is made of 16-bit elements or of a matrix of bytes, not $T")
    all(v -> 0 <= v <= typemax(UInt16), values) ||
        error("IRON: the values of a header are integers from 0 to $(typemax(UInt16)); got $(collect(values))")
    room = bytes == 2 ? size(object, 1) : min(size(object, 1), 8) * size(object, 2) ÷ 2
    (length(values) <= room && (bytes == 2 || size(object, 1) >= 8)) || error(
        "IRON: a header of $(length(values)) values does not fit an object of $(join(size(object), " x ")) of $T"
    )
    for (i, v) in enumerate(values)
        if bytes == 2
            object[i] = reinterpret(T, UInt16(v))
        else
            for (p, byte) in ((2 * i - 2, v % UInt8), (2 * i - 1, (v >> 8) % UInt8))
                object[p % 8 + 1, p ÷ 8 + 1] = reinterpret(T, byte)
            end
        end
    end
    return object
end

# What a core does with the tiles of a product whose header it has read into
# the variables that `HEADER_FIELDS` names, but for `active`: for each tile of
# the result `load`, the sums of `rows` rows of the pairs of operand tiles in
# `target`, and `store`, which leaves the tile acquired from `c` to be released.
# Without `remainder`, the code has no last pair that starts before the end of
# `K`, for products whose `K` is whole tiles.
function tiles_code(; rows, load, target, store, remainder::Bool = true)
    one = Int32(1)
    last_pair = remainder ? :(
            if k0 > 1
                accumulate!(a, b, da, db, tile, Val($rows), k0, width)
        end
        ) : nothing
    return quote
        for _ in $one:bands, group in $one:groups
            width = ifelse(group == groups, last, columns)
            $load
            tile = $target
            zero_rows!(tile, Val($rows), width)
            for _ in $one:full
                accumulate!(a, b, da, db, tile, Val($rows), Val(1), width)
            end
            $last_pair
            $store
            release!(c)
        end
    end
end

# What a core that computes no tile of such a product does: it takes the tiles
# of B that go to its row of the array off its FIFO.
function idle_code(; remainder::Bool = true)
    one = Int32(1)
    last_pair = remainder ? :(
            if k0 > 1
                acquire!(b)
                release!(b)
        end
        ) : nothing
    return quote
        for _ in $one:bands, _ in $one:groups
            for _ in $one:full
                acquire!(b)
                release!(b)
            end
            $last_pair
        end
    end
end

function stage_code(::Type{GenericStage{R, F, O}}, inplace::Bool, strips::Bool = false) where {R, F, O}
    f = F === Nothing ? nothing : F()
    read = [:($name = header_value(h, $i)) for (i, name) in enumerate(HEADER_FIELDS)]
    one = Int32(1)
    strips && return quote
        h = acquire!(a)
        $(read...)
        release!(a)
        if active == 0
            for _ in $one:bands, _ in $one:groups, _ in $one:full
                acquire!(b)
                release!(b)
            end
        else
            for _ in $one:bands, _ in $one:groups
                load_arguments!($f, a, ev, Val($R))
                tile = $(inplace ? :(acquire!(c)) : :acc)
                zero_rows!(tile, Val($R))
                for _ in $one:full
                    accumulate!(a, b, da, db, tile, Val($R), Val(1))
                end
                store_tile!($f, tile, $(inplace ? :tile : :(acquire!(c))), ev, Val($R), $O, nothing)
                release!(c)
            end
        end
    end
    compute = tiles_code(;
        rows = R, load = :(load_arguments!($f, a, ev, Val($R))), target = inplace ? :(acquire!(c)) : :acc,
        store = :(store_tile!($f, tile, $(inplace ? :tile : :(acquire!(c))), ev, Val($R), $O, width)),
    )
    return quote
        h = acquire!(a)
        $(read...)
        release!(a)
        if active == 0
            $(idle_code())
        else
            $compute
        end
    end
end

"""
    SharedStage{M,Kinds,C,Remainder}()

What a core in column `C` of a shared design (see [`SharedDesign`](@ref)) does
for one product, which is all of its program: what a [`GenericStage`](@ref)
does, for a product of any of the kinds in `Kinds`, a tuple type of
`Tuple{F,O,R}` for the function `F()` of a kind, the element type `O` it is
stored as and the rows `R` of a tile it uses.

The header of a product is the first object on B's FIFO, which is much smaller
than one of A's and reaches all cores of a row of the array, so that a product
has one header and not one for every column. Its values are those of
`SHARED_FIELDS`: what a [`GenericStage`](@ref) reads but for `active`; `cols`,
the columns of the array that compute the product, the first ones, so that a
core of a later column only takes its tiles of B off the FIFO; and `kind`,
which of `Kinds` the product is, counted from 1.

The core adds up all `M` rows of its tiles whatever the kind, with the same
code, and applies the function of the kind to the rows it uses. With
`Remainder` that code takes a size along `K` that is not whole tiles, as a
last pair of tiles that starts before the end; without, it is smaller by the
code of that pair, and the products have to be whole tiles along `K`.
"""
struct SharedStage{M, Kinds, C, Remainder} end

# The values of a header of a shared design, in the order they are stored in.
const SHARED_FIELDS = (filter(!=(:active), HEADER_FIELDS)..., :cols, :kind)

# `code(i, F, O, R)` for the kind of a product of a shared design, by the value
# `kind` of its header: nothing for a kind that `code` gives `nothing` for.
# Where every kind has code, the last one is not asked for: it is what is left.
function by_kind(code, ::Type{Kinds}) where {Kinds <: Tuple}
    found = [code(i, kind.parameters...) for (i, kind) in enumerate(Kinds.parameters)]
    chain = all(!isnothing, found) ? pop!(found) : nothing
    for i in length(found):-1:1
        found[i] === nothing && continue
        test = :(kind == $(Int32(i)))
        chain = chain === nothing ? Expr(:if, test, found[i]) : Expr(:if, test, found[i], chain)
    end
    return chain
end

function stage_code(::Type{SharedStage{M, Kinds, C, Remainder}}, inplace::Bool, strips::Bool = false) where {M, Kinds, C, Remainder}
    (inplace || strips) && error(
        "IRON: a shared design accumulates products of BFloat16 matrices in a buffer of the core's own"
    )
    read = [:($name = header_value(h, $i)) for (i, name) in enumerate(SHARED_FIELDS)]
    hole_of(F) = F === Nothing ? nothing : F()
    load = by_kind(Kinds) do i, F, O, R
        nargs(F) == 0 ? nothing : :(load_arguments!($(hole_of(F)), a, ev, Val($R)))
    end
    store = by_kind(Kinds) do i, F, O, R
        :(store_tile!($(hole_of(F)), tile, out, ev, Val($R), $O, width))
    end
    compute = tiles_code(;
        rows = M, load, target = :acc, store = :(out = acquire!(c); $store), remainder = Remainder,
    )
    return quote
        h = acquire!(b)
        $(read...)
        release!(b)
        if cols < $(Int32(C))
            $(idle_code(; remainder = Remainder))
        else
            $compute
        end
    end
end

"""
    ColumnStage{Take,Cores,Rounds,Blocks,MB,Q,M,F}()

What a core does in a [`ColumnPass`](@ref), which computes the function `F()` (a
[`Hole`](@ref)) of columns of `M` rows: `Rounds` times, the function of `Q`
columns, which reach it as `Blocks` blocks of `MB` rows each. The blocks arrive
on B's FIFO, which all cores of a row of the array share: the block for this
core is number `Take` of every `Cores` objects, and with `Take = 0` none is.

With one block the core has its columns whole: it makes each reduction and then
the result from the block it holds, in which it keeps what the last reduction is
taken over if the result is a function of that (the exponentials of a softmax).
With more, the blocks of its columns go by once for every reduction, which the
core carries from block to block, and once more for the result.
"""
struct ColumnStage{Take, Cores, Rounds, Blocks, MB, Q, M, F} end

# Take objects off B's FIFO up to this core's block, which is copied so that the
# object is free for the cores behind this one, and on to the last for this step.
@inline function take_block!(b, work, ::Val{Take}, ::Val{Cores}) where {Take, Cores}
    for _ in 1:(Take - 1)
        acquire!(b)
        release!(b)
    end
    load_block!(work, acquire!(b))
    release!(b)
    for _ in 1:(Cores - Take)
        acquire!(b)
        release!(b)
    end
    return nothing
end

function stage_code(::Type{ColumnStage{Take, Cores, Rounds, Blocks, MB, Q, M, F}}, inplace::Bool, strips::Bool = false) where {Take, Cores, Rounds, Blocks, MB, Q, M, F}
    inplace && error("IRON: a pass over columns needs the cores' buffer for a tile of the product")
    f = F()
    fused = epilogue(F)
    reductions = length(IRON.reductions(fused))
    streamed = Blocks > 1
    Take == 0 && return quote
        for _ in 1:$(Rounds * Blocks * Cores * (streamed ? reductions + 1 : 1))
            acquire!(b)
            release!(b)
        end
    end
    take = :(take_block!(b, acc, Val($Take), Val($Cores)))
    # The blocks of a column: whole ones, one that the column ends in, and
    # padding.
    whole, rest = M ÷ MB, M % MB
    padding = Blocks - whole - (rest > 0)
    code = Any[]
    streamed || push!(code, take)
    # A core that holds its columns whole computes what the last reduction is
    # taken over once, and the result from that.
    keep = !streamed && keeps_operand(fused)
    for p in 1:reductions
        reduce(rows) = :(reduce_block!($f, acc, Val($p), Val($MB), Val($Q), Val($rows), Val($(keep && p == reductions))))
        push!(code, :(start_reduction!($f, acc, Val($p), Val($Q))))
        if streamed
            push!(
                code, quote
                    for _ in 1:$whole
                        $take
                        $(reduce(MB))
                    end
                end
            )
            rest > 0 && push!(code, take, reduce(rest))
            push!(
                code, quote
                    for _ in 1:$(padding * Cores)
                        acquire!(b)
                        release!(b)
                    end
                end
            )
        else
            push!(code, reduce(M))
        end
    end
    push!(
        code, quote
            for _ in 1:$Blocks
                $(streamed ? take : nothing)
                store_block!($f, acc, acquire!(c), Val($MB), Val($Q), Val($keep))
                release!(c)
            end
        end
    )
    return quote
        for _ in 1:$Rounds
            $(code...)
        end
    end
end

"""
    CoreBuffers{Acc,DA,DB}()

Which buffers of its own a core of a staged design has besides the one for a fused
function's arguments, in this order: one to accumulate a tile of the result in
(`Acc`), and one each to decode the tiles of A (`DA`) and of B (`DB`) into.
"""
struct CoreBuffers{Acc, DA, DB} end

# The buffers a core's worker is given: the tiles `accumulator` and `arguments`,
# and those to decode tiles of `m x k` and `k x n` into.
function core_scratch(::CoreBuffers{Acc, DA, DB}, accumulator, arguments, m, k, n) where {Acc, DA, DB}
    buffers = Type[]
    Acc && push!(buffers, accumulator)
    push!(buffers, arguments)
    DA && push!(buffers, Tile{BFloat16, Tuple{m, k, 1}})
    DB && push!(buffers, Tile{BFloat16, Tuple{k, n, 1}})
    return Tuple(buffers)
end

# The program of a core in a staged design: its stages one after the other. Every
# launch runs all of them, so the program starts each launch at the first. There
# is a method for every set of buffers, which come in the order of `core_scratch`.
for Acc in (false, true), DA in (false, true), DB in (false, true)
    buffers = [Acc ? :acc : nothing, :ev, DA ? :da : nothing, DB ? :db : nothing]
    given = filter(!isnothing, buffers)
    @eval staged_core(a, b, c, $(given...), ::CoreBuffers{$Acc, $DA, $DB}, stages::Tuple) =
        run_stages!(a, b, c, $(buffers...), stages)
end

@generated function run_stages!(a, b, c, acc, ev, da, db, ::Stages) where {Stages <: Tuple}
    # The arguments of a design for `Int8` operands are bytes in strips.
    code = Any[stage_code(S, acc === Nothing, ev <: Tile{Int8}) for S in Stages.parameters]
    return Expr(:block, Expr(:meta, :inline), code..., :(return nothing))
end
