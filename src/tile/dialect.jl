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
| `nputile.bid` | `axis` | | the grid point's index along `axis`, from 1 |
| `nputile.num_blocks` | `axis` | | the extent of the grid along `axis` |
| `nputile.size` | `array`, `axis` | | the size of a host array along `axis` |
| `nputile.load` | `array`, `index...` | `shape`, `step`, `padding`, `edge` | the tile of `shape` whose origin is `(index - 1) * step`; `padding` is what it holds past the end of the array, a member of `nt.PaddingMode`; `edge` says for every dimension whether it reaches past it (`:pad`) or ends with it (`:overlap`) |
| `nputile.store` | `array`, `tile`, `index...` | `step`, `edge` | |
| `nputile.tile` | | | a tile of the core's own |
| `nputile.copy` | `tile` | | a tile of the core's own with the elements of `tile` |
| `nputile.move` | `tile`, `into...` | | `tile`, a new tile computed from `into`, or the memory of one of `into` with its elements |
| `nputile.carry` | `tile`, `into` | | what a loop keeps of `tile` for its next iteration: the memory of `into`, the tile the iteration started with, with the elements of `tile` |

`array` is an argument of the kernel, a [`nt.TileArray`](@ref). The code of a
core is compiled from these operations and a plan of where each tile is (see
`lower.jl`); the IR itself is not changed for it.

One kind is of a program rather than of a kernel: a stage of a launch, which
is a call of a tile kernel.

| Kind | Operands | Attributes | Result |
|---|---|---|---|
| `nputile.stage` | `operands...` | `kernel`, `template`, `arguments`, `axes`, `stores` | the arrays it stores |

Its operands are the `arguments` arguments of the kernel that are arrays or
numbers of the launch, in the kernel's order, and then the extents of the grid,
`axes` of them. `kernel` is the `id` of the analyzed kernel (a `TileKernel`,
see `kernel_of`), which is interned: two stages run the same code if and only
if they have the same one.
`stores` are the positions among the operands of the arrays that the kernel
stores, and the results are those arrays afterwards.

A stage may be unresolved: `kernel` is `nothing`, `template` is the function
the kernel is made from, and after the grid come the tile sizes as operands, to
be resolved when the sizes of the arrays are known. Nothing produces or
resolves that form yet; the verifier accepts it.
"""
function register_nputile_dialect!()
    pure = (; removable = true, speculatable = true, repeatable = true, memory = :none)
    RegionIR.register_kind!(:nputile, :bid; operands = [:axis], results = 1, summary = pure)
    RegionIR.register_kind!(:nputile, :num_blocks; operands = [:axis], results = 1, summary = pure)
    RegionIR.register_kind!(:nputile, :size; operands = [:array, :axis], results = 1, summary = pure)
    # A load takes the next tile of a stream, and a store sends one: they keep
    # their order, which is the default of a kind.
    RegionIR.register_kind!(
        :nputile, :load; operands = [:array, Symbol("index...")], results = 1,
        attributes = [:shape => Tuple, :step => Tuple, :padding => Any, :edge => Tuple],
    )
    RegionIR.register_kind!(
        :nputile, :store; operands = [:array, :tile, Symbol("index...")],
        attributes = [:step => Tuple, :edge => Tuple],
    )
    RegionIR.register_kind!(
        :nputile, :tile; results = 1,
        summary = (; removable = true, speculatable = true, repeatable = false, memory = :none),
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
    RegionIR.register_kind!(
        :nputile, :stage; operands = [Symbol("operands...")], results = -1,
        attributes = [:kernel => Any, :template => Any, :arguments => Int, :axes => Int, :stores => Tuple],
        check = check_tile_stage,
    )
    return nothing
end

function check_tile_stage(ir::RegionIR.IR, op::RegionIR.Op)
    attributes = RegionIR.attributes(ir, op)
    given = length(RegionIR.operands(ir, op))
    problems = String[]
    resolved = attributes.kernel !== nothing
    (resolved ? attributes.kernel isa UInt : attributes.template !== nothing) ||
        push!(problems, "a stage has an analyzed kernel, or the function to make one from")
    wanted = attributes.arguments + attributes.axes
    (resolved ? given == wanted : given >= wanted) || push!(
        problems, "a stage of $(attributes.arguments) arguments on a grid of $(attributes.axes) axes has $given operands",
    )
    all(i -> i isa Int && 1 <= i <= attributes.arguments, attributes.stores) ||
        push!(problems, "a stage stores arrays that are among its arguments")
    length(RegionIR.results(ir, op)) == length(attributes.stores) ||
        push!(problems, "a stage has a result for every array it stores")
    return problems
end

"The layer of an IR that has operations of the `nputile` dialect among Julia's."
struct TileKernelLayer end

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

# What one operation of a region and the code in it do, for `order_tiles!`:
# the values it defines for the operations after it and those it uses of the
# ones before it, and the tiles it reads and writes, each named by its class
# (see `TileClasses`). `fixed` is an operation that stays where it is.
struct TileEffects
    fixed::Bool
    defined::Set{RegionIR.Value}
    used::Set{RegionIR.Value}
    read::Set{RegionIR.Value}
    written::Set{RegionIR.Value}
end

function TileEffects(ir::RegionIR.IR, classes, top::RegionIR.Op)
    defined, used = Set{RegionIR.Value}(RegionIR.results(ir, top)), Set{RegionIR.Value}()
    read, written = Set{RegionIR.Value}(), Set{RegionIR.Value}()
    inner = Set{RegionIR.Value}()
    fixed = false
    tile(o) = o isa RegionIR.Value && is_tile_type(RegionIR.type(ir, o))
    # A value that holds no memory: a number, a vector of lanes, a type.
    plain(o) = !(o isa RegionIR.Value) || (T = RegionIR.type(ir, o); T isa DataType && (isbitstype(T) || T <: Type) && !is_tile_type(T))
    function visit(op)
        k = RegionIR.kind(ir, op)
        operands = collect(Any, RegionIR.operands(ir, op))
        union!(inner, RegionIR.results(ir, op))
        for o in operands
            o isa RegionIR.Value && push!(used, o)
        end
        tiles = RegionIR.Value[class_of!(classes, o) for o in operands if tile(o)]
        if k == k"scf.for" || k == k"core.if" || k == k"core.yield" || k == k"julia.pi" || k == k"nputile.tile" || k == k"nputile.move"
            # These pass tiles on, which the classes say, and touch none.
        elseif k == k"nputile.copy"
            union!(read, tiles)
        elseif k == k"julia.invoke" || k == k"julia.call"
            f = called(ir, op)
            if f === tile_view
            elseif f === vload
                union!(read, tiles)
            else
                # Anything else that is given a tile may write it.
                union!(written, tiles)
            end
            callee = k == k"julia.invoke" ? 2 : 1
            # The writes of lanes give back the tile, which nothing uses.
            pure = all(i -> i <= callee || tile(operands[i]) || plain(operands[i]), eachindex(operands)) &&
                (f === vstore! || f === vmove! || all(r -> tile(r) || plain(r), RegionIR.results(ir, op)))
            pure || RegionIR.removable(ir, op) || (fixed = true)
        else
            # Loads, stores and what a loop carries keep their places, and so
            # does whatever this pass does not know.
            (isempty(tiles) && isempty(RegionIR.regions(ir, op)) && RegionIR.removable(ir, op)) || (fixed = true)
        end
        for region in RegionIR.regions(ir, op)
            union!(inner, RegionIR.arguments(ir, region))
            foreach(visit, RegionIR.ops(ir, region))
        end
        return
    end
    visit(top)
    return TileEffects(fixed, defined, setdiff!(used, inner), read, written)
end

# Whether `b`, which follows `a`, has to: it uses a value of `a`, or one of
# them writes a tile that the other reads or writes.
follows(a::TileEffects, b::TileEffects) =
    !isdisjoint(a.defined, b.used) || !isdisjoint(a.written, b.read) || !isdisjoint(a.written, b.written) ||
    !isdisjoint(a.read, b.written)

"""
    order_tiles!(ir) -> ir

Put a computation that may take the memory of a tile after the other reads of
that tile, where the code allows it, so that `core_plan` has nothing to copy:

```julia
next = acc .+ bias      # is computed in the tile of `acc` ...
total = total .+ acc    # ... once this has read it
acc = next
```

Two kinds of operations take the memory of a tile `x`: the copy of `x` that a
`muladd` adds to (`nputile.copy`), and the new tile (`nputile.tile`) of a
value that a loop keeps in `x` (`nputile.carry`). Such an operation waits
until every operation that reads or writes `x` and does not depend on it has
run; everything else keeps its order. If two wait for each other, as in
`a, b = f.(a, b), g.(a, b)`, the first of them goes first, which is the order
of the code, and its copy stays.

Only what computes on tiles and numbers moves, and only as far as the next
load or store, the next operation with another effect, and the end of its
region: loads and stores keep their order among themselves and with the
computations around them, since that is the order of the streams. An
operation never passes one that it depends on: one whose value it uses, or
one that writes a tile it reads or writes, through a view too, so what `.=`,
`mul!` and `vstore!` change is read as before.
"""
function order_tiles!(ir::RegionIR.IR)
    classes = TileClasses(ir)
    regions = RegionIR.Region[RegionIR.ROOT]
    RegionIR.walk(ir) do op
        # The result of a broadcast is the tile it was computed in.
        RegionIR.kind(ir, op) == k"nputile.move" &&
            merge_classes!(classes, RegionIR.result(ir, op), RegionIR.operand(ir, op, :tile))
        append!(regions, RegionIR.regions(ir, op))
    end
    foreach(region -> order_region!(ir, classes, region), regions)
    return ir
end

function order_region!(ir::RegionIR.IR, classes, region::RegionIR.Region)
    ops = collect(RegionIR.Op, RegionIR.ops(ir, region))
    index = Dict{RegionIR.Op, Int}(op => i for (i, op) in enumerate(ops))
    # The tile whose memory an operation may take.
    wanted = Dict{Int, RegionIR.Value}()
    for (i, op) in enumerate(ops)
        k = RegionIR.kind(ir, op)
        if k == k"nputile.copy"
            wanted[i] = class_of!(classes, RegionIR.operand(ir, op, :tile))
        elseif k == k"nputile.carry"
            kept = RegionIR.def(ir, RegionIR.operand(ir, op, :tile))
            while kept isa RegionIR.ResultOf && RegionIR.kind(ir, kept.op) == k"nputile.move"
                kept = RegionIR.def(ir, RegionIR.operand(ir, kept.op, :tile))
            end
            if kept isa RegionIR.ResultOf && RegionIR.kind(ir, kept.op) == k"nputile.tile" && haskey(index, kept.op)
                wanted[index[kept.op]] = class_of!(classes, RegionIR.operand(ir, op, :into))
            end
        end
    end
    isempty(wanted) && return
    effects = TileEffects[TileEffects(ir, classes, op) for op in ops]
    stop = length(ops)                # the terminator
    start = stop
    while start > 1
        # The operations `start:(stop - 1)` have no fixed one among them.
        while start > 1 && !effects[start - 1].fixed
            start -= 1
        end
        any(i -> haskey(wanted, i), start:(stop - 1)) && order_run!(ir, ops, effects, wanted, start:(stop - 1), ops[stop])
        stop = start - 1
        start = stop
    end
    return
end

function order_run!(ir::RegionIR.IR, ops, effects, wanted, run::UnitRange{Int}, stop::RegionIR.Op)
    before = Dict{Int, Vector{Int}}(j => Int[i for i in first(run):(j - 1) if follows(effects[i], effects[j])] for j in run)
    # What depends on an operation that waits, and so cannot be waited for.
    function dependents(i)
        found = Set{Int}(i)
        for j in (i + 1):last(run)
            any(in(found), before[j]) && push!(found, j)
        end
        return found
    end
    waits = Dict{Int, Vector{Int}}()
    for i in run
        haskey(wanted, i) || continue
        behind = dependents(i)
        others = Int[j for j in run if !(j in behind) && (wanted[i] in effects[j].read || wanted[i] in effects[j].written)]
        isempty(others) || (waits[i] = others)
    end
    isempty(waits) && return
    done = Set{Int}()
    order = Int[]
    while length(order) < length(run)
        ready = Int[j for j in run if !(j in done) && all(in(done), before[j])]
        free = filter(j -> all(in(done), get(waits, j, ())), ready)
        next = first(isempty(free) ? ready : free)
        push!(done, next)
        push!(order, next)
    end
    order == collect(run) && return
    foreach(i -> RegionIR.move!(ir, ops[i], RegionIR.before(stop)), order)
    return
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
            RegionIR.replace!(ir, op, k"nputile.bid", args[1])
        elseif f === block_count
            RegionIR.replace!(ir, op, k"nputile.num_blocks", args[1])
        elseif f === array_size
            RegionIR.replace!(ir, op, k"nputile.size", args[1], args[2])
        elseif f === load_tile
            shape = val_parameter(ir, op, args[2], "shape of the tile that is loaded")
            step = val_parameter(ir, op, args[3], "step of the tiles that are loaded")
            padding = val_parameter(ir, op, args[4], "padding mode of the tiles that are loaded")
            edge = val_parameter(ir, op, args[5], "`edge` of the tiles that are loaded")
            RegionIR.replace!(ir, op, k"nputile.load", args[1], args[6:end]...; attributes = (; shape, step, padding, edge))
        elseif f === store_tile
            step = val_parameter(ir, op, args[3], "step of the tiles that are stored")
            edge = val_parameter(ir, op, args[4], "`edge` of the tiles that are stored")
            RegionIR.replace!(
                ir, op, k"nputile.store", args[1], args[2], args[5:end]...;
                types = (), attributes = (; step, edge),
            )
        elseif f === new_tile
            RegionIR.replace!(ir, op, k"nputile.tile")
        elseif f === tile_copy
            RegionIR.replace!(ir, op, k"nputile.copy", args[1])
        elseif f === tile_moved
            RegionIR.replace!(ir, op, k"nputile.move", args...)
        end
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
    elseif k == k"nputile.size"
        A = type(RegionIR.operand(ir, op, :array))
        A <: TileArray || return "`size` is of an array of the kernel, not of a $A"
        root_argument(ir, RegionIR.operand(ir, op, :array)) === nothing && return "the array of a `size` is an argument of the kernel"
        axis = constant_operand(ir, RegionIR.operand(ir, op, :axis))
        (axis isa Int && 1 <= axis <= ndims(A)) || return "the dimension of a `size` of an array of $(ndims(A)) dimensions is a constant from 1 to $(ndims(A))"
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
        (length(edge) == ndims(A) && all(in((:pad, :overlap)), edge)) || return "the edge of a $what is `:pad` or `:overlap` for every dimension of its array"
        all(o -> type(o) === Int, index) || return "the indices of a $what are `Int`s"
    elseif k == k"nputile.tile"
        T = RegionIR.type(ir, RegionIR.result(ir, op))
        (T isa DataType && T <: Tile) || return "a tile of a core has constant sizes; got a $T"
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
        f in (block_id, block_count, array_size, load_tile, store_tile, new_tile, tile_copy, tile_moved) &&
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
    k == k"nputile.bid" || k == k"nputile.num_blocks" || k == k"nputile.size" || k == k"nputile.load" ||
    k == k"nputile.store" || k == k"nputile.tile" || k == k"nputile.copy" || k == k"nputile.move" ||
    k == k"nputile.carry"
