# The `nputile` dialect of RegionIR: what a tile kernel says about a grid point
# and about the data that moves between the host and its core. A kernel is
# inferred and structured as any core program is, and the calls of the
# intrinsics of `language.jl` in it become these operations (`convert_calls!`).
# The rest of the kernel stays in the `julia` dialect: code for a core.
#
#     %5 = nputile.bid 1 :: Int
#     %9 = nputile.load %3, 1, %5 {shape = (128, 4), step = (128, 4), padding = Zero} :: Tile{BFloat16, Tuple{128, 4}}
#     %12 = nputile.size %2, 1 :: Int
#     ...
#     #4: scf.for 1, %15, 1 {
#       ^4(%16::Int):
#         %17 = nputile.load %2, %16, 1 {shape = (16, 128), step = (16, 128), padding = Zero} :: Tile{BFloat16, Tuple{16, 128}}
#         %18 = nputile.tile :: Tile{Float32, Tuple{16, 4}}
#         ...
#         nputile.store %1, %30, %16, %5 {step = (16, 4)}
#     }

"""
    register_nputile_dialect!()

Register the kinds of the `nputile` dialect with RegionIR. The module does so
when it is loaded.

| Kind | Operands | Attributes | Result |
|---|---|---|---|
| `nputile.bid` | `axis`, `points...` | | the grid point's index along `axis`, from 1; in a kernel with more than two axes, those past the first have what it is computed from as `points` (see `split_dealt_axes!`) |
| `nputile.num_blocks` | `axis` | | the extent of the grid along `axis` |
| `nputile.size` | `array`, `axis` | | the size of a host array along `axis` |
| `nputile.overlap` | `array`, `axis`, `length` | | the elements that the last tile of `length` along `axis` of a host array shares with the one before, 0 where a launch pads it |
| `nputile.load` | `array`, `index...` | `shape`, `step`, `padding`, `edge`, `hold` | the tile of `shape` whose origin is `(index - 1) * step`; `padding` is what it holds past the end of the array, a member of `nt.PaddingMode`; `edge` says for every dimension whether it reaches past it (`:pad`) or ends with it (`:overlap`); of a matrix in low precision, whose storage is whole tiles, `:padded` and `:ended` are an `:overlap` whose last tile is stored padded, or ends with the matrix |
| `nputile.store` | `array`, `tile`, `index...` | `step`, `edge`, `overlap` | `overlap` says that grid points may store the same elements |
| `nputile.tile` | `fill...` | | a tile of the core's own, with every element `fill` if it is given |
| `nputile.mac` | `a`, `b`, `c` | `coded` | `c` with the product `a * b` added to it, in the memory of `c`; `a` is the codes of a tile in low precision of the type `coded`, or the transpose of the first factor if `coded` is `TransposedTile`, or the factors are in block floating point if it is a `BFP16Factors`, and either may be a tile of `BFloat16` that is converted as it is multiplied (see `join_conversions!`), and else `coded` is `nothing`; `b` may be an `nputile.extract` that is not contiguous, whose rows are those of the product |
| `nputile.extract` | `tile`, `index...` | | the part of `tile` of the shape of the result at `index`, which counts parts of that shape from 1, in the memory of `tile`; one that is not contiguous, as the first rows of a matrix, is the second factor of an `nputile.mac` only |
| `nputile.insert` | `tile`, `value`, `index...` | | `tile` with its part of the shape of `value` at `index` replaced by `value`, in the memory of `tile` or of a copy of it |
| `nputile.copy` | `tile` | | a tile of the core's own with the elements of `tile` |
| `nputile.move` | `tile`, `into...` | | `tile`, a new tile computed from `into`, or the memory of one of `into` with its elements |
| `nputile.carry` | `tile`, `into` | | what a loop keeps of `tile` for its next iteration: the memory of `into`, the tile the iteration started with, with the elements of `tile` |

`array` is an argument of the kernel, a [`nt.TileArray`](@ref). The code of a
core is compiled from these operations and a plan of where each tile is, and
of the layout each is in (see `lower.jl` and `layouts.jl`); the IR itself is
not changed for it.
"""
function register_nputile_dialect!()
    pure = (; removable = true, speculatable = true, repeatable = true, memory = :none)
    RegionIR.register_kind!(:nputile, :bid; operands = [:axis, Symbol("points...")], results = 1, summary = pure)
    RegionIR.register_kind!(:nputile, :num_blocks; operands = [:axis], results = 1, summary = pure)
    RegionIR.register_kind!(:nputile, :size; operands = [:array, :axis], results = 1, summary = pure)
    RegionIR.register_kind!(:nputile, :overlap; operands = [:array, :axis, :length], results = 1, summary = pure)
    # A store sends a tile, and keeps its place, which is the default of a kind.
    # A load of an array that the kernel does not store into may be anywhere
    # (see `load_summary`): the transfers of a launch are read from the code
    # after the passes that move it.
    RegionIR.register_kind!(
        :nputile, :load; operands = [:array, Symbol("index...")], results = 1,
        attributes = [:shape => Tuple, :step => Tuple, :padding => Any, :edge => Tuple, :hold => Int],
        summary = load_summary,
    )
    RegionIR.register_kind!(
        :nputile, :store; operands = [:array, :tile, Symbol("index...")],
        attributes = [:step => Tuple, :edge => Tuple, :overlap => Bool],
    )
    RegionIR.register_kind!(
        :nputile, :tile; operands = [Symbol("fill...")], results = 1,
        summary = (; removable = true, speculatable = true, repeatable = false, memory = :none),
    )
    # A product added to a tile, in the memory of that tile.
    RegionIR.register_kind!(
        :nputile, :mac; operands = [:a, :b, :c], results = 1, attributes = [:coded => Any],
        summary = (; removable = false, speculatable = false, repeatable = false, memory = :write),
    )
    # A part of a tile, where it is.
    RegionIR.register_kind!(
        :nputile, :extract; operands = [:tile, Symbol("index...")], results = 1,
        summary = (; removable = true, speculatable = true, repeatable = true, memory = :none),
    )
    # A tile with a part replaced: it may write the memory of its operand, as
    # the result of a broadcast does.
    RegionIR.register_kind!(
        :nputile, :insert; operands = [:tile, :value, Symbol("index...")], results = 1,
        summary = (; removable = true, speculatable = false, repeatable = false, memory = :write),
    )
    # A copy reads the elements its operand has where it is made, and is a
    # tile of its own to the code that follows.
    RegionIR.register_kind!(
        :nputile, :copy; operands = [:tile], results = 1,
        summary = (; removable = true, speculatable = true, repeatable = false, memory = :read),
    )
    # The result of a broadcast: its new tile, or one of its operands that the
    # elements are written into.
    RegionIR.register_kind!(
        :nputile, :move; operands = [:tile, Symbol("into...")], results = 1,
        summary = (; removable = true, speculatable = false, repeatable = false, memory = :write),
    )
    # What a loop keeps for its next iteration, in the tile it carries.
    RegionIR.register_kind!(
        :nputile, :carry; operands = [:tile, :into], results = 1,
        summary = (; removable = true, speculatable = false, repeatable = false, memory = :write),
    )
    return nothing
end

"""
    TileKernelLayer(distinct = false)

The layer of an IR that has operations of the `nputile` dialect among Julia's.
With `distinct`, the arrays that are arguments of the kernel are taken to be
different ones, which a launch checks (see `analyzed`): a load of an array that
the kernel does not store into is then free to move.
"""
struct TileKernelLayer
    distinct::Bool
end
TileKernelLayer() = TileKernelLayer(false)

is_call(ir::RegionIR.IR, op::RegionIR.Op) = RegionIR.kind(ir, op) in (k"julia.call", k"julia.invoke")

# The function `op` calls, if it is a call of one that is known.
function called(ir::RegionIR.IR, op::RegionIR.Op)
    is_call(ir, op) || return nothing
    f = RegionIR.callee(ir, op)
    return f === nothing ? nothing : something(f)
end

# The value of an operand that is a constant of the kernel, or `nothing`.
function constant_operand(ir::RegionIR.IR, o)
    o isa RegionIR.Absent && return nothing
    c = RegionIR.known_constant(ir, o)
    return c === nothing ? nothing : something(c)
end

# The constant that the `Val` operand `o` of the tile intrinsic `op` holds.
function val_parameter(ir::RegionIR.IR, op::RegionIR.Op, o, what::String)
    v = constant_operand(ir, o)
    v isa Val || throw(
        KernelError(
            "the $what at $(kernel_line(ir, op)) is not a constant: tile shapes are part of the code of a \
            core. Compute it from `nt.Constant` arguments with arithmetic written in the kernel"
        )
    )
    return unval(v)
end

# Fail unless `shift`, `what` in a message, is a constant from 0 to `most`; `nothing` stands for
# one that is computed.
function check_shift(shift, what::String, most::Int)
    shift === nothing && throw(
        KernelError("$what is not a constant, but it is part of the code of a core: write a number, or pass it in an `nt.Constant`")
    )
    (shift isa Integer && 0 <= shift <= most) || throw(KernelError("$what is $(repr(shift)): it is an integer from 0 to $most"))
    return nothing
end

# What the product `op` is of (see `tile_mac`): a constant but for a `shift` that is none.
function product_kind(ir::RegionIR.IR, op::RegionIR.Op, o)
    v, at = constant_operand(ir, o), "the `shift` of `nt.muladd_rounded` at $(kernel_line(ir, op))"
    v isa Val || check_shift(nothing, at, 0)
    coded = unval(v)
    is_rounded(coded) || return coded
    check_shift(first(coded.parameters), at, NPUTile.most_shift(eltype(RegionIR.type(ir, RegionIR.result(ir, op)))))
    return coded
end

"""
    carry_tiles!(ir) -> ir

Make the tiles that the loops of a kernel carry operations of their own: a
loop starts with a copy of the tile it is given (`nputile.copy`), and an
iteration ends with what it keeps for the next one (`nputile.carry`). A loop
then has one tile for all its iterations, whatever its body computes the next
value in, and the tile it was given is left as it is. `core_plan` decides
which of these operations copy anything.
"""
function carry_tiles!(ir::RegionIR.IR)
    loops = RegionIR.Op[]
    RegionIR.walk(op -> RegionIR.kind(ir, op) == k"scf.for" && push!(loops, op), ir)
    tile(o) = o isa RegionIR.Value && (T = RegionIR.type(ir, o); T isa DataType && T <: Tile)
    for loop in loops
        body = only(RegionIR.regions(ir, loop))
        arguments = RegionIR.arguments(ir, body)[2:end]
        last = RegionIR.terminator(ir, body)
        loc = RegionIR.location(ir, loop)
        # A loop that may run no iteration is in the branch of a condition
        # whose other branch gives the tile the loop would have started with:
        # the copy is that of both.
        home = parent(ir, loop)
        guard = RegionIR.owner(ir, home)
        guarded = guard !== nothing && RegionIR.kind(ir, guard) == k"core.if"
        for (i, a) in enumerate(arguments)
            given = collect(Any, RegionIR.operands(ir, loop))[3 + i]
            if tile(a) && given isa RegionIR.Absent
                # A tile that every iteration makes anew without reading the
                # one of before has no value to start with: the loop is in
                # the branch of at least one iteration. It starts with a
                # tile of its own, which the first iteration replaces.
                own = RegionIR.add!(RegionIR.Builder(ir, RegionIR.before(loop); loc), k"nputile.tile"; types = (RegionIR.type(ir, a),))
                RegionIR.setoperand!(ir, RegionIR.Use(loop, 3 + i), RegionIR.result(ir, own))
                continue
            end
            (tile(a) && tile(given)) || continue
            maker = RegionIR.def(ir, given)
            outside = guarded && !(maker isa RegionIR.ResultOf && parent(ir, maker.op) == home) &&
                !(given in RegionIR.arguments(ir, home))
            at = RegionIR.before(outside ? guard : loop)
            copy = RegionIR.result(ir, RegionIR.add!(RegionIR.Builder(ir, at; loc), k"nputile.copy", given; types = (RegionIR.type(ir, a),)))
            RegionIR.setoperand!(ir, RegionIR.Use(loop, 3 + i), copy)
            outside || continue
            for region in RegionIR.regions(ir, guard)
                region == home && continue
                other = RegionIR.terminator(ir, region)
                for (k, o) in enumerate(RegionIR.operands(ir, other))
                    o == given && RegionIR.setoperand!(ir, RegionIR.Use(other, k), copy)
                end
            end
        end
        # What is kept of a tile that the iteration started with is read
        # before any such tile is written: `prev, acc = acc, f(acc)`.
        left = collect(Any, RegionIR.operands(ir, last))
        order = sort!(collect(eachindex(arguments)); by = i -> !(get(left, i, nothing) in arguments), alg = MergeSort)
        for i in order
            a = arguments[i]
            (tile(a) && tile(get(left, i, nothing))) || continue
            carry = RegionIR.add!(RegionIR.Builder(ir, RegionIR.before(last); loc), k"nputile.carry", left[i], a; types = (RegionIR.type(ir, a),))
            RegionIR.setoperand!(ir, RegionIR.Use(last, i), RegionIR.result(ir, carry))
        end
    end
    return ir
end

# The parameter of a `Val`, which an operand is the value or the type of.
val_of(::Val{x}) where {x} = x
val_of(::Type{Val{x}}) where {x} = x

"""
    convert_calls!(ir) -> ir

Replace the calls of the tile intrinsics in the structured code of a kernel by
the operations of the `nputile` dialect.
"""
function convert_calls!(ir::RegionIR.IR)
    RegionIR.walk(ir) do op
        f = called(ir, op)
        f === nothing && return
        args = collect(Any, RegionIR.operands(ir, op, :args))
        if f === block_id
            RegionIR.replace!(ir, op, k"nputile.bid", args[1])
        elseif f === block_count
            RegionIR.replace!(ir, op, k"nputile.num_blocks", args[1])
        elseif f === array_size
            RegionIR.replace!(ir, op, k"nputile.size", args[1], args[2])
        elseif f === tile_overlap
            RegionIR.replace!(ir, op, k"nputile.overlap", args[1], args[2], args[3])
        elseif f === load_tile
            shape = val_parameter(ir, op, args[2], "shape of the tile that is loaded")
            step = val_parameter(ir, op, args[3], "step of the tiles that are loaded")
            padding = val_parameter(ir, op, args[4], "padding mode of the tiles that are loaded")
            edge = val_parameter(ir, op, args[5], "`edge` of the tiles that are loaded")
            hold = val_parameter(ir, op, args[6], "`hold` of the tiles that are loaded")
            RegionIR.replace!(ir, op, k"nputile.load", args[1], args[7:end]...; attributes = (; shape, step, padding, edge, hold))
        elseif f === store_tile
            T = RegionIR.type(ir, args[2])
            (T isa DataType && T <: Tile) ||
                throw(KernelError("the type of the tile that is stored at $(kernel_line(ir, op)) is not known. $(untyped_call(ir))"))
            step = val_parameter(ir, op, args[3], "step of the tiles that are stored")
            edge = val_parameter(ir, op, args[4], "`edge` of the tiles that are stored")
            overlap = val_parameter(ir, op, args[5], "`overlap` of the tiles that are stored")
            RegionIR.replace!(
                ir, op, k"nputile.store", args[1], args[2], args[6:end]...;
                types = (), attributes = (; step, edge, overlap),
            )
        elseif f === new_tile
            RegionIR.replace!(ir, op, k"nputile.tile")
        elseif f === filled_tile
            RegionIR.replace!(ir, op, k"nputile.tile", args[2])
        elseif f === tile_mac
            coded = product_kind(ir, op, args[4])
            RegionIR.replace!(ir, op, k"nputile.mac", args[1], args[2], args[3]; attributes = (; coded))
        elseif f === tile_extract
            RegionIR.replace!(ir, op, k"nputile.extract", args[2:end]...)
        elseif f === tile_insert
            RegionIR.replace!(ir, op, k"nputile.insert", args...)
        elseif f === tile_copy
            RegionIR.replace!(ir, op, k"nputile.copy", args[1])
        elseif f === part_start
            start = constant_operand(ir, args[1])
            start isa Int || return     # checked by a launch (see `check_views`)
            n, of, d = (val_of(constant_operand(ir, a)) for a in args[2:4])
            0 <= start && start + n <= of || throw(
                KernelError(
                    "the part of a tile at $(kernel_line(ir, op)) is not within the tile: it has the elements \
                    $(start + 1) to $(start + n) of dimension $d, which has $of"
                )
            )
            RegionIR.replace_uses!(ir, RegionIR.result(ir, op) => RegionIR.Literal(start))
        elseif f === tile_moved
            RegionIR.replace!(ir, op, k"nputile.move", args...)
        end
    end
    return ir
end

# A column has the points of the axes past the first one after another, the earlier axes counting fastest.
# In a kernel with more than two axes, give each `nt.bid` of those what a core computes it from and the
# number of the point (see `dealt_point`): the points `before` it, those of the axes between the first and
# its own, and the `points` of its own, or 0 for the last. A core is sent them only if it does. The code of
# other kernels stays as it is.
function split_dealt_axes!(ir::RegionIR.IR)
    bids, axes = RegionIR.Op[], 0
    RegionIR.walk(ir) do op
        k = RegionIR.kind(ir, op)
        k == k"nputile.bid" || k == k"nputile.num_blocks" || return
        axis = something(constant_operand(ir, RegionIR.operand(ir, op, :axis)), 0)
        axes = max(axes, axis)
        k == k"nputile.bid" && axis >= 2 && push!(bids, op)
    end
    axes > 2 || return ir
    start = first(RegionIR.ops(ir, RegionIR.ROOT))
    at, loc = RegionIR.before(start), RegionIR.location(ir, start)
    points = Any[RegionIR.result(ir, RegionIR.insert!(ir, at, k"nputile.num_blocks", RegionIR.Literal(axis); types = (Int,), loc)) for axis in 2:(axes - 1)]
    before = Any[RegionIR.Literal(1)]
    b = RegionIR.Builder(ir, at; loc)
    for n in points
        push!(before, length(before) == 1 ? n : call!(b, Core.Intrinsics.mul_int, Int, before[end], n))
    end
    push!(points, RegionIR.Literal(0))
    for op in bids
        axis = RegionIR.operand(ir, op, :axis)
        n = constant_operand(ir, axis) - 1
        RegionIR.replace!(ir, op, k"nputile.bid", axis, before[n], points[n])
    end
    return ir
end

# The kernel argument that operand `o` is, or `nothing`: its position among the
# arguments of the root, which start with the function itself.
function root_argument(ir::RegionIR.IR, o)
    o isa RegionIR.Value || return nothing
    d = RegionIR.def(ir, o)
    return (d isa RegionIR.ArgumentOf && d.region == RegionIR.ROOT) ? Int(d.k) : nothing
end

function tile_problem(ir::RegionIR.IR, op::RegionIR.Op)
    k = RegionIR.kind(ir, op)
    type(o) = o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(constant_operand(ir, o))
    if k == k"nputile.bid" || k == k"nputile.num_blocks"
        axis = constant_operand(ir, RegionIR.operand(ir, op, :axis))
        (axis isa Int && axis >= 1) || return "the axis of a grid is a constant from 1, not $(something(axis, "a value computed at run time"))"
    elseif k == k"nputile.size" || k == k"nputile.overlap"
        A = type(RegionIR.operand(ir, op, :array))
        A <: TileArray || return "`size` is of an array of the kernel, not of a $A"
        root_argument(ir, RegionIR.operand(ir, op, :array)) === nothing && return "the array of a `size` is an argument of the kernel"
        axis = constant_operand(ir, RegionIR.operand(ir, op, :axis))
        (axis isa Int && 1 <= axis <= ndims(A)) || return "the dimension of a `size` of an array of $(ndims(A)) dimensions is a constant from 1 to $(ndims(A))"
        k == k"nputile.overlap" && !(constant_operand(ir, RegionIR.operand(ir, op, :length)) isa Int) && return "the length of tiles is a constant"
    elseif k == k"nputile.load" || k == k"nputile.store"
        what = k == k"nputile.load" ? "load" : "store"
        A = type(RegionIR.operand(ir, op, :array))
        A <: TileArray || return "a $what is of an array of the kernel, not of a $A"
        root_argument(ir, RegionIR.operand(ir, op, :array)) === nothing && return "the array of a $what is an argument of the kernel"
        T = k == k"nputile.load" ? RegionIR.type(ir, RegionIR.result(ir, op)) : type(RegionIR.operand(ir, op, :tile))
        (T isa DataType && T <: Tile) || return "a $what moves a tile, not a $T"
        eltype(T) === eltype(A) || return "a $what of an array of $(eltype(A)) moves a tile of $(eltype(A)), not of $(eltype(T))"
        index = RegionIR.operands(ir, op, :index)
        (ndims(T) == ndims(A) == length(index)) || return "a $what of an array of $(ndims(A)) dimensions has a tile of as many and as many indices; got a tile of $(size(T)) and $(length(index)) indices"
        step = RegionIR.attributes(ir, op).step
        (length(step) == ndims(A) && all(>=(1), step)) || return "the step of a $what has a positive number for every dimension of its array"
        edge = RegionIR.attributes(ir, op).edge
        (length(edge) == ndims(A) && all(in((:pad, :overlap, :padded, :ended)), edge)) ||
            return "the edge of a $what is `:pad` or `:overlap`, or `:padded` or `:ended` of a matrix in low precision, for every dimension of its array"
        all(o -> type(o) === Int, index) || return "the indices of a $what are `Int`s"
        hold = k == k"nputile.load" ? RegionIR.attributes(ir, op).hold : 0
        (hold == 0 || (hold > 0 && ndims(A) == 2 && step[1] == first(size(T)) && hold % first(size(T)) == 0)) ||
            return "the `hold` of a load is the rows of whole tiles of a matrix that do not overlap; got $hold for a tile of $(size(T)), $(step) apart"
    elseif k == k"nputile.tile"
        T = RegionIR.type(ir, RegionIR.result(ir, op))
        (T isa DataType && T <: Tile) || return "a tile of a core has constant sizes; got a $T"
        fill = RegionIR.operands(ir, op, :fill)
        (length(fill) <= 1 && all(o -> type(o) === eltype(T), fill)) || return "a tile is filled with an element of its type, $(eltype(T))"
    elseif k == k"nputile.mac"
        T = RegionIR.type(ir, RegionIR.result(ir, op))
        (T isa DataType && T <: Tile) || return "a tile of a core has constant sizes; got a $T"
        type(RegionIR.operand(ir, op, :c)) === T || return "the sum of a product has the type of its result, $T"
        all(o -> (S = type(o); S isa DataType && S <: Tile), (RegionIR.operand(ir, op, :a), RegionIR.operand(ir, op, :b))) ||
            return "the factors of a product are tiles"
    elseif k == k"nputile.extract" || k == k"nputile.insert"
        what = k == k"nputile.extract" ? "an extract" : "an insert"
        S = type(RegionIR.operand(ir, op, :tile))
        T = k == k"nputile.extract" ? RegionIR.type(ir, RegionIR.result(ir, op)) : type(RegionIR.operand(ir, op, :value))
        (T isa DataType && T <: Tile && S isa DataType && S <: Tile) || return "$what is of a part of a tile of constant sizes, and a tile; got a $T and a $S"
        (eltype(S) === eltype(T) && ndims(T) <= ndims(S) && all(part_size(T, S) .<= size(S))) ||
            return "$what is of a part of a tile of its element type and dimensions, of no more than its sizes; got a $T and a $S"
        k == k"nputile.insert" && RegionIR.type(ir, RegionIR.result(ir, op)) !== S && return "an insert has the type of its tile, $S"
        index = RegionIR.operands(ir, op, :index)
        (length(index) == ndims(S) && all(o -> type(o) === Int, index)) || return "the index of a part of a tile is an `Int` for every dimension"
        for (d, o) in enumerate(index)
            i = constant_operand(ir, o)
            (i === nothing || 1 <= i && i * part_size(T, S)[d] <= size(S)[d]) ||
                return "the part at $i in dimension $d is past the end of a tile of $(size(S)[d]), in parts of $(part_size(T, S)[d])"
        end
        k == k"nputile.insert" && !contiguous(size(T), size(S)) && part_matrix(T, S) === nothing &&
            return "a part of $(size(T)) of a tile of $(size(S)) that is inserted has columns at one distance: insert it in several parts"
        if k == k"nputile.extract" && !contiguous(size(T), size(S))
            users = RegionIR.uses(ir, RegionIR.result(ir, op))
            # A conversion with a single product is a part of that by now.
            any(u -> called(ir, u.op) === convert_bfp16!, users) && return "`nt.bfp16` takes a part of a tile that is not contiguous, \
                as the first rows of a matrix, only for the second factor of one product. For several products, write \
                `nt.bfp16(nt.extract(...); dims = 1)` in each of them, or `nt.load` the part as a tile of its own"
            all(u -> RegionIR.kind(ir, u.op) == k"nputile.mac" && u.index == 2, users) ||
                return "a part of a tile that is not contiguous, as the first rows of a matrix, is the second factor of `muladd` only"
        end
    elseif k == k"nputile.copy"
        T = RegionIR.type(ir, RegionIR.result(ir, op))
        (T isa DataType && T <: Tile) || return "a tile of a core has constant sizes; got a $T"
        type(RegionIR.operand(ir, op, :tile)) === T || return "a copy of a tile has its type, $T"
    elseif k == k"nputile.move" || k == k"nputile.carry"
        T = RegionIR.type(ir, RegionIR.result(ir, op))
        (T isa DataType && T <: Tile) || return "a tile of a core has constant sizes; got a $T"
        all(o -> type(o) === T, RegionIR.operands(ir, op)) || return "the result of a broadcast and what it may be kept in have one type, $T"
    elseif is_call(ir, op)
        f = called(ir, op)
        f in (block_id, block_count, array_size, tile_overlap, load_tile, store_tile, new_tile, filled_tile, tile_copy, tile_moved, tile_mac, tile_extract, tile_insert) &&
            return "a call of `$f` that is not an operation of the `nputile` dialect"
    end
    return nothing
end

function RegionIR.layer_problems(::TileKernelLayer, ir::RegionIR.IR)
    problems = Pair{RegionIR.Op, String}[]
    RegionIR.walk(ir) do op
        problem = tile_problem(ir, op)
        problem === nothing || push!(problems, op => problem)
    end
    return problems
end

RegionIR.check_clone(::TileKernelLayer, ::TileKernelLayer, dst, src, ops, map) = nothing

"Whether `k` is a kind of the `nputile` dialect."
is_tile_kind(k::RegionIR.Kind) =
    k == k"nputile.bid" || k == k"nputile.num_blocks" || k == k"nputile.size" || k == k"nputile.overlap" || k == k"nputile.load" ||
    k == k"nputile.store" || k == k"nputile.tile" || k == k"nputile.copy" || k == k"nputile.move" ||
    k == k"nputile.carry" || k == k"nputile.mac" || k == k"nputile.extract" || k == k"nputile.insert"
