# The `nputile` dialect of RegionIR: what a tile kernel says about a grid point
# and about the data that moves between the host and its core. A kernel is
# inferred and structured as any core program is, and the calls of the
# intrinsics of `language.jl` in it become these operations (`convert_calls!`).
# The rest of the kernel stays in the `julia` dialect: code for a core.
#
#     %5 = nputile.bid 1 :: Int32
#     %9 = nputile.load %3, 1, %5 {step = (128, 4)} :: Tile{BFloat16, Tuple{128, 4}}
#     %12 = nputile.size %2, 1 :: Int
#     ...
#     #4: scf.for 1, %15, 1 {
#       ^4(%16::Int):
#         %17 = nputile.load %2, %16, 1 {step = (16, 128)} :: Tile{BFloat16, Tuple{16, 128}}
#         %18 = nputile.tile :: Tile{BFloat16, Tuple{16, 4}}
#         ...
#         nputile.store %1, %18, %16, %5 {step = (16, 4)}
#     }

"""
    register_nputile_dialect!()

Register the kinds of the `nputile` dialect with RegionIR. The module does so
when it is loaded.

| Kind | Operands | Attributes | Result |
|---|---|---|---|
| `nputile.bid` | `axis` | | the grid point's index along `axis`, from 1 |
| `nputile.num_blocks` | `axis` | | the extent of the grid along `axis` |
| `nputile.size` | `array`, `axis` | | the size of a host array along `axis` |
| `nputile.load` | `array`, `index...` | `step` | the tile whose origin is `(index - 1) * step` |
| `nputile.store` | `array`, `tile`, `index...` | `step`, `overlap` | `overlap` says that grid points may store the same elements |
| `nputile.tile` | `fill...` | | a tile of the core's own, with every element `fill` if that is given |

`array` is an argument of the kernel, a [`nt.TileArray`](@ref).
"""
function register_nputile_dialect!()
    pure = (; removable = true, speculatable = true, repeatable = true, memory = :none)
    RegionIR.register_kind!(:nputile, :bid; operands = [:axis], results = 1, summary = pure)
    RegionIR.register_kind!(:nputile, :num_blocks; operands = [:axis], results = 1, summary = pure)
    RegionIR.register_kind!(:nputile, :size; operands = [:array, :axis], results = 1, summary = pure)
    # A load and a store keep their places, which is the default of a kind: the
    # transfers of a launch are read from the code.
    index = Symbol("index...")
    RegionIR.register_kind!(:nputile, :load; operands = [:array, index], results = 1, attributes = [:step => Tuple])
    RegionIR.register_kind!(:nputile, :store; operands = [:array, :tile, index], attributes = [:step => Tuple, :overlap => Bool])
    RegionIR.register_kind!(:nputile, :tile; operands = [Symbol("fill...")], results = 1, summary = (; pure..., repeatable = false))
    return nothing
end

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
    return typeof(v).parameters[1]
end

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
            RegionIR.replace!(ir, op, k"nputile.bid", args...)
        elseif f === block_count
            RegionIR.replace!(ir, op, k"nputile.num_blocks", args...)
        elseif f === array_size
            RegionIR.replace!(ir, op, k"nputile.size", args...)
        elseif f === load_tile
            val_parameter(ir, op, args[2], "shape of the tile that is loaded")
            step = val_parameter(ir, op, args[3], "step of the tiles that are loaded")
            RegionIR.replace!(ir, op, k"nputile.load", args[1], args[4:end]...; attributes = (; step))
        elseif f === store_tile
            is_tile_type(RegionIR.type(ir, args[2])) ||
                throw(KernelError("the type of the tile that is stored at $(kernel_line(ir, op)) is not known. $(untyped_call(ir))"))
            step = val_parameter(ir, op, args[3], "step of the tiles that are stored")
            overlap = val_parameter(ir, op, args[4], "`overlap` of the tiles that are stored")
            RegionIR.replace!(ir, op, k"nputile.store", args[1], args[2], args[5:end]...; types = (), attributes = (; step, overlap))
        elseif f === new_tile
            RegionIR.replace!(ir, op, k"nputile.tile")
        elseif f === filled_tile
            RegionIR.replace!(ir, op, k"nputile.tile", args[2])
        end
    end
    return ir
end

# The kernel argument that operand `o` is, or `nothing`: its position among the
# arguments of the root, the first of which is the kernel itself.
function root_argument(ir::RegionIR.IR, o)
    o isa RegionIR.Value || return nothing
    d = RegionIR.def(ir, o)
    return (d isa RegionIR.ArgumentOf && d.region == RegionIR.ROOT) ? Int(d.k) - 1 : nothing
end

is_tile_type(@nospecialize(T)) = T isa DataType && T <: Tile

# What is wrong with the operation `op` of the dialect, or `nothing`. The passes
# after it rely on an array that is an argument of the kernel, and on axes and
# shapes that are constants.
function tile_problem(ir::RegionIR.IR, op::RegionIR.Op)
    k = RegionIR.kind(ir, op)
    type(o) = o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(constant_operand(ir, o))
    if k == k"nputile.bid" || k == k"nputile.num_blocks"
        axis = constant_operand(ir, RegionIR.operand(ir, op, :axis))
        (axis isa Int && axis >= 1) || return "the axis of a grid is a constant from 1, not $(something(axis, "a value computed at run time"))"
    elseif k == k"nputile.size"
        array = RegionIR.operand(ir, op, :array)
        root_argument(ir, array) === nothing && return "the array of a `size` is an argument of the kernel"
        N, axis = ndims(type(array)), constant_operand(ir, RegionIR.operand(ir, op, :axis))
        (axis isa Int && 1 <= axis <= N) || return "the dimension of a `size` of an array of $N dimensions is a constant from 1 to $N"
    elseif k == k"nputile.load" || k == k"nputile.store"
        load = k == k"nputile.load"
        what = load ? "load" : "store"
        array = RegionIR.operand(ir, op, :array)
        root_argument(ir, array) === nothing && return "the array of a $what is an argument of the kernel"
        A, T = type(array), load ? RegionIR.type(ir, RegionIR.result(ir, op)) : type(RegionIR.operand(ir, op, :tile))
        is_tile_type(T) || return "a $what moves a tile of constant sizes, not a $T"
        eltype(T) === Bool && return "a $what moves no `Bool`s: a core has no tiles of them"
        eltype(T) === eltype(A) || return "a $what of an array of $(eltype(A)) moves a tile of $(eltype(A)), not of $(eltype(T))"
        N, indices = ndims(A), length(RegionIR.operands(ir, op, :index))
        ndims(T) == N == indices ||
            return "a $what of an array of $N dimensions has a tile of $N dimensions and $N indices; got a tile of $(size(T)) and $indices ind$(indices == 1 ? "ex" : "ices")"
        all(>=(1), size(T)) || return "a tile has at least one element along every dimension; got $(size(T))"
        all(>=(1), RegionIR.attributes(ir, op).step) || return "the step of a $what is a positive number for every dimension of its array"
    elseif k == k"nputile.tile"
        T = RegionIR.type(ir, RegionIR.result(ir, op))
        is_tile_type(T) || return "a tile of a core has constant sizes; got a $T"
        eltype(T) === Bool && return "a core has no tiles of `Bool`: write a comparison inside of the \
            expression that uses it, as in `ifelse.(a .> b, a, b)`"
        fill = RegionIR.operands(ir, op, :fill)
        all(o -> type(o) === eltype(T), fill) || return "a tile is filled with an element of its type, $(eltype(T))"
    end
    return nothing
end

"Whether `k` is a kind of the `nputile` dialect."
is_tile_kind(k::RegionIR.Kind) =
    k == k"nputile.bid" || k == k"nputile.num_blocks" || k == k"nputile.size" || k == k"nputile.load" ||
    k == k"nputile.store" || k == k"nputile.tile"
