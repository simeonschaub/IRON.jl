# The index analysis of tile kernels: from the structured code of a kernel to
# what a design needs to know about its data movement.
#
#     tile_kernel(f, argtypes)                      -> TileKernel    once per kernel type
#     plan_launch(kernel; sizes, grid, integers)    -> LaunchPlan    per launch: integer arithmetic
#
# `tile_kernel` infers and structures the kernel as a core program is, converts
# the tile intrinsics to the `nputile` dialect, and reads off every load and
# store: the array, the constant shape and step of the tile, and the tile index
# as an affine expression in the grid point's coordinates, the counters of the
# loops around it, and values that are known when a launch starts. A core cannot
# ask for data: the transfers of a launch are fixed before it starts, so
# anything else is an error, reported with the line of the kernel it is on.

# --- affine expressions ----------------------------------------------------------------

"What the index of a load or store may depend on."
abstract type IndexVariable end

"`nt.bid(axis)`: the coordinate of the grid point."
struct GridAxis <: IndexVariable
    axis::Int
end

"The counter of loop number `loop` of the kernel, counting its iterations from 0."
struct LoopCounter <: IndexVariable
    loop::Int
end

"A value of the kernel that is known when a launch starts: computed from sizes, the grid and integer arguments."
struct LaunchValue <: IndexVariable
    value::RegionIR.Value
end

"A value computed from `nt.bid(axis)` and launch values otherwise than as a sum of multiples: `cld(nt.bid(2), n)` (see [`split_points`](@ref))."
struct PointValue <: IndexVariable
    value::RegionIR.Value
    axis::Int
end

Base.show(io::IO, v::PointValue) = print(io, "f(nt.bid(", v.axis, "))")
Base.show(io::IO, v::GridAxis) = print(io, "nt.bid(", v.axis, ")")
Base.show(io::IO, v::LoopCounter) = print(io, "t", v.loop)
Base.show(io::IO, v::LaunchValue) = print(io, "n", v.value.id)

"""
`constant + sum(coefficient * variable)`. The kernel computes the parts of it in `computed` as
integers of a type other than `Int`: it has this value only if the type holds them.
"""
struct Affine
    constant::Int
    terms::Dict{IndexVariable, Int}
    computed::Vector{Pair{Type, Affine}}
end
Affine(constant::Int, terms::Dict{IndexVariable, Int}) = Affine(constant, terms, [])
Affine(c::Integer) = Affine(Int(c), Dict{IndexVariable, Int}())
Affine(v::IndexVariable) = Affine(0, Dict{IndexVariable, Int}(v => 1))

Base.:+(a::Affine, b::Affine) = Affine(a.constant + b.constant, filter!(!iszero ∘ last, mergewith(+, a.terms, b.terms)), [a.computed; b.computed])
Base.:*(a::Affine, k::Integer) = Affine(a.constant * k, filter!(!iszero ∘ last, Dict{IndexVariable, Int}(v => c * k for (v, c) in a.terms)), a.computed)
Base.:-(a::Affine, b::Affine) = a + b * -1
Base.:(==)(a::Affine, b::Affine) = a.constant == b.constant && a.terms == b.terms
is_constant(a::Affine) = isempty(a.terms)
coefficient(a::Affine, v::IndexVariable) = get(a.terms, v, 0)

variable_order(v::GridAxis) = (1, v.axis)
variable_order(v::PointValue) = (1, v.axis)
variable_order(v::LoopCounter) = (2, v.loop)
variable_order(v::LaunchValue) = (3, Int(v.value.id))

function Base.show(io::IO, a::Affine)
    parts = String[]
    for v in sort!(collect(keys(a.terms)); by = variable_order)
        c = a.terms[v]
        push!(parts, c == 1 ? string(v) : string(c, "*", v))
    end
    (a.constant != 0 || isempty(parts)) && push!(parts, string(a.constant))
    return print(io, join(parts, " + "))
end

evaluate_affine(a::Affine, values) = a.constant + sum(c * values[v] for (v, c) in a.terms; init = 0)

# The least and the greatest value of `a`, where `range` gives those of a variable: it has them where
# every variable has one of its own.
function extremes(a::Affine, range)
    ends = [minmax((c .* range(v))...) for (v, c) in a.terms]
    return Tuple(a.constant + sum(side, ends; init = 0) for side in (first, last))
end

# --- what the analysis finds -----------------------------------------------------------

"A counted loop of a kernel."
struct KernelLoop
    number::Int
    op::RegionIR.Op
    along::Vector{IndexVariable}    # what its iterations depend on: grid axes past the first, and the counters of loops around it
    line::String
end

# A condition of a kernel that is computed from values known when a launch starts, and from the `nt.bid`s and counters of `along`.
struct Condition
    operand::Any
    along::Vector{IndexVariable}
end

# The iterations of loops that run together, from 0: a single one for each loop on which the length of another
# or a condition depends, and a single coordinate for each grid axis that they depend on.
const LoopRun = Dict{IndexVariable, UnitRange{Int}}

"""
    TileAccess

One `nt.load` or `nt.store` of a kernel: `arg` is the position of the array among the
kernel's arguments, `index` the tile index along every dimension, and `loops`
the numbers of the loops around it, the outermost first. `padding` is the
member of `nt.PaddingMode` that a load names, as a `Symbol`, and `edge` is
`:pad` or `:overlap` for every dimension (see [`nt.load`](@ref)), or for a
matrix in low precision, which is stored as whole tiles, what an `:overlap` is
in its storage: `:ended` if its last tile ends with the matrix, and `:padded`
if that is padded. `hold` is how many rows a memory tile holds of a matrix that
is loaded, or 0.
"""
struct TileAccess
    number::Int
    kind::Symbol                # :load or :store
    arg::Int
    eltype::Type
    shape::Vector{Int}
    step::Vector{Int}
    padding::Symbol
    edge::Vector{Symbol}
    hold::Int
    overlap::Bool               # whether grid points may store the same elements
    index::Vector{Affine}
    loops::Vector{Int}
    under::Vector{Pair{Condition, Bool}}    # see `conditions`
    op::RegionIR.Op
    line::String
end

tile_bytes(a::TileAccess) = prod(a.shape) * sizeof(a.eltype)

# A view of a tile whose first element is computed: `length` elements from
# element `offset` (from 0) on, of a tile of `within`. Where the offset is
# affine, a launch checks that every view lies within its tile (see
# `check_views`): a core has no bounds checks, and a view past the end of a tile
# is other memory of the core. A part of a tile (`nputile.extract`,
# `nputile.insert`) has a view for each value its index can take (see
# `index_values`), and one at an index that is not such a value is refused.
struct TileView
    offset::Affine
    length::Int
    within::Int
    line::String
    # Whether it is only read. The cores compute points past the end of a small grid
    # (see `grid_reach`), whose results nothing takes: these may read anything.
    read::Bool
    under::Vector{Pair{Condition, Bool}}    # see `conditions`
end
TileView(offset::Affine, length::Int, within::Int, line::String, under; read::Bool = false) = TileView(offset, length, within, line, read, under)

# The loads and stores of a kernel in the order it makes them, as a tree: the
# accesses of a loop are in a `LoopNode`, and those under a condition in a `BranchNode`.
struct AccessNode
    access::Int
end
struct LoopNode
    loop::Int
    body::Vector{Any}
end
struct BranchNode
    condition::Condition
    yes::Vector{Any}
    no::Vector{Any}
end

"""
    TileKernel

A tile kernel analyzed for the types of its arguments: its structured code with
the operations of the `nputile` dialect, its loads and stores, and its loops.
`arrays`, `integers` and `floats` are the positions of the arguments that are
arrays, and integers and `Float32` numbers known at run time. See
[`tile_kernel`](@ref).

`id` is what identifies the kernel in this session: the designs, the plans of
the cores and the launches that are made of a kernel are kept by it. Two
analyses have the same `id` only if they are the same code with the same `options`
(see [`cached_tile_kernel`](@ref)).
"""
struct TileKernel
    id::UInt
    options::NPUTile.KernelOptions
    f::Any
    argtypes::Any
    ir::RegionIR.IR
    accesses::Vector{TileAccess}
    loops::Vector{KernelLoop}
    order::Vector{Any}
    arrays::Vector{Int}
    integers::Vector{Int}
    floats::Vector{Int}
    axes::Int                   # the grid axes the kernel names
    views::Vector{TileView}
    moved::Dict{RegionIR.Op, Vector{Int}}   # a load that was moved -> the loops it left, the innermost first
    stays::Dict{RegionIR.Op, String}        # a load whose tile its loop does not change -> why it is still in it
    apart::Vector{Tuple{Int, Int}}          # the arguments that a moved load and a store take to be different arrays
end

# Whether `a` is made more or less often at some points of a grid than at others.
function differs_by_point(kernel::TileKernel, a::TileAccess)
    by_point(along) = any(v -> v isa GridAxis, along)
    return any(l -> by_point(kernel.loops[l].along), a.loops) || any(((c, _),) -> by_point(c.along), a.under)
end

# --- reading the code ------------------------------------------------------------------

const LANGUAGE_FILE = joinpath(@__DIR__, "language.jl")
const ANALYSIS_FILE = @__FILE__
const ARGUMENTS_FILE = joinpath(@__DIR__, "arguments.jl")

# The line of the kernel that `op` is on: the outermost frame that is not the
# code of the tile language itself. The result of a broadcast (`nputile.move`)
# has no line of its own: it is on the line of the tile that it wraps.
# Which of the frames of an operation, the outermost first, is the kernel's.
function kernel_frame(frames)
    own(frame) = string(frame.file) in (LANGUAGE_FILE, ANALYSIS_FILE, ARGUMENTS_FILE)
    return findfirst(frame -> !own(frame) && frame.line > 0, frames)
end

function kernel_line(ir::RegionIR.IR, op::RegionIR.Op)
    ir.ext isa RegionIR.JuliaInfo || return "an unknown line"
    frames = RegionIR.source_location(ir, op)
    at = kernel_frame(frames)
    at === nothing || return string(frames[at].file, ":", frames[at].line)
    if RegionIR.kind(ir, op) == k"nputile.move"
        d = RegionIR.def(ir, RegionIR.operand(ir, op, :tile))
        d isa RegionIR.ResultOf && return kernel_line(ir, d.op)
    end
    return "an unknown line"
end

mutable struct KernelReader
    const ir::RegionIR.IR
    const loops::Vector{KernelLoop}
    const counter::Dict{RegionIR.Value, Int}                # the counter of a loop -> its number
    const lower::Dict{Int, Tuple{Affine, Int}}              # loop -> (lower bound, step)
    const affine::Dict{RegionIR.Value, Any}
    const known::Dict{RegionIR.Value, Union{Nothing, Vector{IndexVariable}}}     # see `known_along`
    const accesses::Vector{TileAccess}
    const problems::Vector{String}
    axes::Int
end
KernelReader(ir::RegionIR.IR) = KernelReader(
    ir, KernelLoop[], Dict{RegionIR.Value, Int}(), Dict{Int, Tuple{Affine, Int}}(), Dict{RegionIR.Value, Any}(),
    Dict{RegionIR.Value, Union{Nothing, Vector{IndexVariable}}}(), TileAccess[], String[], 0,
)

const ADDITIONS = (Base.add_int, Base.checked_sadd_int, Base.checked_uadd_int)
const SUBTRACTIONS = (Base.sub_int, Base.checked_ssub_int, Base.checked_usub_int)
const MULTIPLICATIONS = (Base.mul_int, Base.checked_smul_int, Base.checked_umul_int)
const CONVERSIONS = (Core.sext_int, Core.zext_int, Core.trunc_int, Core.bitcast)

# The functions of numbers that a launch evaluates on the host, besides
# Julia's intrinsics: the value of a call of one with known arguments is known.
const HOST_FUNCTIONS = (Core.ifelse, Core.:(===), Base.not_int, Core.getfield, Core.tuple)

"""
    launch_known(reader, operand) -> Bool

Whether `operand` is known when a launch starts: a constant, an argument of
the kernel that is a number, a size, an extent of the grid, or integer
arithmetic on those. A `Float32` argument is sent to the cores as it is, and
what is computed from one is computed by them.
"""
function launch_known(r::KernelReader, o)
    along = known_along(r, o)
    return along !== nothing && isempty(along)
end

# The grid axes and the loops whose `nt.bid`s and counters `operands` are computed from, with what the iterations of
# those loops depend on: `nothing` if they are computed from anything else that is not known when a launch starts, or
# from `nt.bid(1)`, as the four cores of a column take their tiles together.
function varies_along(r::KernelReader, operands...)
    along = IndexVariable[]
    for o in operands
        from = known_along(r, o)
        (from !== nothing && all(v -> v isa GridAxis ? v.axis >= 2 : haskey(r.lower, v.loop), from)) || return nothing
        for v in from
            if v isa GridAxis
                r.axes = max(r.axes, v.axis)
            else
                union!(along, r.loops[v.loop].along)
            end
        end
        union!(along, from)
    end
    return sort!(along; by = variable_order)
end

# The conditions around `op` that a launch knows (see `varies_along`), the outermost first, and what each is where `op` runs.
function conditions(r::KernelReader, op::RegionIR.Op)
    ir, found = r.ir, Pair{Condition, Bool}[]
    region = parent(ir, op)
    while (around = RegionIR.owner(ir, region)) !== nothing
        cond = RegionIR.kind(ir, around) == k"core.if" ? RegionIR.operand(ir, around, :cond) : nothing
        along = cond === nothing ? nothing : varies_along(r, cond)
        along === nothing || pushfirst!(found, Condition(cond, along) => region == first(RegionIR.regions(ir, around)))
        region = parent(ir, around)
    end
    return found
end

# The grid axes and loops whose `nt.bid`s and counters `o` is computed from, if it is from nothing else that is
# not known when a launch starts, or `nothing`.
function known_along(r::KernelReader, o)
    o isa RegionIR.Value || return IndexVariable[]
    haskey(r.known, o) && return r.known[o]
    # A value that depends on itself around a loop is not known.
    r.known[o] = nothing
    return r.known[o] = known_along_value(r, o)
end

function known_along_value(r::KernelReader, v::RegionIR.Value)
    ir = r.ir
    constant_operand(ir, v) === nothing || return IndexVariable[]
    haskey(r.counter, v) && return IndexVariable[LoopCounter(r.counter[v])]
    function all_along(operands)
        along = [known_along(r, o) for o in operands]
        return any(isnothing, along) ? nothing : reduce(union, along; init = IndexVariable[])
    end
    T = RegionIR.type(ir, v)
    d = RegionIR.def(ir, v)
    if d isa RegionIR.ArgumentOf
        return d.region == RegionIR.ROOT && T isa Type && (T <: Integer || T === Float32) ? IndexVariable[] : nothing
    end
    op = d.op
    k = RegionIR.kind(ir, op)
    (k == k"nputile.num_blocks" || k == k"nputile.size" || k == k"nputile.overlap") && return IndexVariable[]
    k == k"nputile.bid" && return IndexVariable[GridAxis(constant_operand(ir, RegionIR.operand(ir, op, :axis)))]
    (k == k"julia.pi" || k == k"julia.value") && return known_along(r, RegionIR.operand(ir, op, :value))
    k == k"core.if" &&
        return all_along(Any[RegionIR.operand(ir, op, :cond), (yielded(ir, region)[d.k] for region in RegionIR.regions(ir, op))...])
    f = called(ir, op)
    f === nothing && return nothing
    (f isa Core.IntrinsicFunction || f in HOST_FUNCTIONS) || return nothing
    args = collect(Any, RegionIR.operands(ir, op, :args))
    return any(o -> is_float(ir, o), args) ? nothing : all_along(args)
end

# Whether the operand `o` is a floating-point value that is not a constant.
is_float(ir::RegionIR.IR, o) =
    o isa RegionIR.Value && constant_operand(ir, o) === nothing && (T = RegionIR.type(ir, o); T isa Type && T <: AbstractFloat)

yielded(ir::RegionIR.IR, region::RegionIR.Region) = collect(Any, RegionIR.operands(ir, RegionIR.terminator(ir, region)))

const UNCOUNTED = "the counter of a loop whose iterations a launch cannot tell"

# `a`, an affine form or why there is none, as it is where the kernel computes it as a `T`: the value
# wraps around where `T` does not hold it, which a launch checks (see `check_computed`).
computed_as(@nospecialize(T), a) = a isa String || T === Int ? a : Affine(a.constant, a.terms, [a.computed; T => a])

# The affine form of an integer operand, or a `String` that says why it has none.
function affine(r::KernelReader, o)
    if !(o isa RegionIR.Value)
        c = constant_operand(r.ir, o)
        return c isa Integer ? Affine(c) : "a $(latest_string(typeof(c)))"
    end
    return get!(r.affine, o) do
        a, T, along = affine_value(r, o), RegionIR.type(r.ir, o), known_along(r, o)
        # What is computed in another way from one `nt.bid` past the first, a launch reads as a sum. That is of the
        # whole number: `cld(n, d)` is `n ÷ d` and one more in some places, neither of which is the sum that it is.
        (T isa Type && T <: Integer && along !== nothing && length(along) == 1) || return a
        (only(along) isa GridAxis && only(along).axis >= 2) || return a
        a isa String || any(v -> v isa PointValue, keys(a.terms)) || return a
        r.axes = max(r.axes, only(along).axis)
        return Affine(PointValue(o, only(along).axis))
    end
end

function affine_value(r::KernelReader, v::RegionIR.Value)
    ir = r.ir
    c = constant_operand(ir, v)
    c isa Integer && return Affine(c)
    if haskey(r.counter, v)
        number = r.counter[v]
        haskey(r.lower, number) || return UNCOUNTED
        lower, step = r.lower[number]
        return lower + Affine(LoopCounter(number)) * step
    end
    T = RegionIR.type(ir, v)
    (T isa Type && T <: Integer) || return "a $(latest_string(T))"
    launch_known(r, v) && return Affine(LaunchValue(v))
    d = RegionIR.def(ir, v)
    d isa RegionIR.ArgumentOf && return "a value carried around a loop"
    op = d.op
    k = RegionIR.kind(ir, op)
    if k == k"nputile.bid"
        axis = constant_operand(ir, RegionIR.operand(ir, op, :axis))
        axis isa Int || return "`nt.bid` of an axis that is not a constant"
        r.axes = max(r.axes, axis)
        return Affine(GridAxis(axis))
    elseif k == k"julia.pi" || k == k"julia.value"
        return affine(r, RegionIR.operand(ir, op, :value))
    end
    f = called(ir, op)
    f === nothing && return "the result of a `$k` (a value that depends on a branch or on data)"
    args = collect(Any, RegionIR.operands(ir, op, :args))
    f === part_start && return affine(r, args[1])
    f === Base.neg_int && (args = Any[RegionIR.Literal(0), only(args)]; f = Base.sub_int)
    f in ADDITIONS || f in SUBTRACTIONS || f in MULTIPLICATIONS || f in CONVERSIONS || return "the result of `$(latest_string(f))`"
    return computed_as(T, combined(r, f, args))
end

function combined(r::KernelReader, @nospecialize(f), args::Vector{Any})
    f in CONVERSIONS && return affine(r, args[end])
    a, b = affine(r, args[1]), affine(r, args[2])
    a isa String && return a
    b isa String && return b
    f in ADDITIONS && return a + b
    f in SUBTRACTIONS && return a - b
    is_constant(a) && return b * a.constant
    is_constant(b) && return a * b.constant
    return "a product of two values that both vary, ($a) * ($b)"
end

# The values that the index `o` of a part of a tile can take, each affine (see
# `affine`): those of both sides of an `ifelse`, whatever its condition, and
# their sums; a `String` that says why where they are not. At most `MOST_INDEX_VALUES`.
const MOST_INDEX_VALUES = 16
function index_values(r::KernelReader, o)
    a = affine(r, o)
    a isa Affine && return Affine[a]
    o isa RegionIR.Value || return a
    d = RegionIR.def(r.ir, o)
    d isa RegionIR.ArgumentOf && return a
    op = d.op
    k = RegionIR.kind(r.ir, op)
    (k == k"julia.pi" || k == k"julia.value") && return index_values(r, RegionIR.operand(r.ir, op, :value))
    f = called(r.ir, op)
    f === nothing && return a
    args = collect(Any, RegionIR.operands(r.ir, op, :args))
    values = if f === Core.ifelse
        x, y = index_values(r, args[2]), index_values(r, args[3])
        x isa String ? x : y isa String ? y : unique!(Affine[x::Vector{Affine}; y::Vector{Affine}])
    elseif f in ADDITIONS || f in SUBTRACTIONS
        x, y = index_values(r, args[1]), index_values(r, args[2])
        x isa String ? x : y isa String ? y : unique!(Affine[f in ADDITIONS ? u + v : u - v for u in x::Vector{Affine} for v in y::Vector{Affine}])
    elseif f in CONVERSIONS
        index_values(r, args[end])
    else
        a
    end
    values isa String && return values
    values = map(x -> computed_as(RegionIR.type(r.ir, o), x), values)
    return length(values) <= MOST_INDEX_VALUES ? values : "one of more than $MOST_INDEX_VALUES values"
end

# What an array of `T` is padded with for the padding mode `mode`, or `nothing`
# for a mode that elements of `T` do not have.
padding_value(T::Type, mode::PaddingMode.T) = padding_value(T, Symbol(mode))
function padding_value(::Type{T}, mode::Symbol) where {T}
    mode in (:Zero, :Undetermined) && return zero(T)
    T <: AbstractFloat || return nothing
    return mode === :NegZero ? -zero(T) : mode === :Nan ? T(NaN) : mode === :PosInf ? T(Inf) : T(-Inf)
end

# `BFloat16` has no arithmetic or conversions without the package BFloat16s, so
# these are its bits.
function padding_value(::Type{BFloat16}, mode::Symbol)
    mode in (:Zero, :Undetermined) && return reinterpret(BFloat16, 0x0000)
    return reinterpret(BFloat16, mode === :NegZero ? 0x8000 : mode === :Nan ? 0x7fc0 : mode === :PosInf ? 0x7f80 : 0xff80)
end

function read_access!(r::KernelReader, op::RegionIR.Op, kind::Symbol, nest::Vector{Int})
    ir = r.ir
    line = kernel_line(ir, op)
    array = RegionIR.operand(ir, op, :array)
    A = RegionIR.type(ir, array)
    root = root_argument(ir, array)
    attributes = RegionIR.attributes(ir, op)
    T = kind === :load ? RegionIR.type(ir, RegionIR.result(ir, op)) : RegionIR.type(ir, RegionIR.operand(ir, op, :tile))
    shape, step = collect(Int, size(T)), collect(Int, attributes.step)
    index = Affine[]
    for (d, o) in enumerate(RegionIR.operands(ir, op, :index))
        a = affine(r, o)
        if a isa String
            # The loop is a problem of its own.
            a === UNCOUNTED || push!(
                r.problems,
                "the $kind at $line has an index along dimension $d that is not a sum of constant \
                multiples of `nt.bid`s, of `cld`, `mod1` and the like of one `nt.bid` past the first, of loop counters \
                and of values known when the launch starts: it is $a. \
                A core cannot ask for data, so the transfers of a launch are fixed before it starts",
            )
            a = Affine(1)
        end
        push!(index, a)
    end
    padding = kind === :load ? Symbol(attributes.padding) : :Undetermined
    padding_value(eltype(A), padding) === nothing && push!(
        r.problems,
        "the load at $line has the padding mode `$padding`, which is for arrays of floats: the array is of $(eltype(A))",
    )
    number, hold = length(r.accesses) + 1, kind === :load ? Int(attributes.hold) : 0
    push!(
        r.accesses, TileAccess(
            number, kind, root - 2, eltype(A), shape, step, padding, collect(Symbol, attributes.edge), hold, kind === :store && attributes.overlap,
            index, copy(nest), conditions(r, op), op, line,
        )
    )
    return AccessNode(number)
end

# Tiles that have the same index along a dimension of their arrays belong
# together, so the last of them are at the same elements: they have one `edge`,
# of which `:padded` and `:ended` are what `:overlap` is of a matrix in low precision.
function check_edges!(r::KernelReader)
    for (n, a) in enumerate(r.accesses), b in r.accesses[(n + 1):end], d in eachindex(a.index), e in eachindex(b.index)
        (is_constant(a.index[d]) || a.index[d] != b.index[e] || (a.edge[d] === :pad) == (b.edge[e] === :pad)) && continue
        push!(
            r.problems,
            "the $(a.kind) at $(a.line) has `edge = :$(a.edge[d])` along dimension $d, and the $(b.kind) at $(b.line) has \
            `edge = :$(b.edge[e])` along dimension $e, for the same index $(a.index[d]): their last tiles would be of different elements",
        )
    end
    return nothing
end

# Where the `for` loop `op` is in the kernel. Its operation has the line of its `end`. The check that
# its range is not empty, a branch around it, has that of the `for`, and there is one unless the
# range is constant. The front end makes two loops, one in the other, of some ranges.
function loop_place(ir::RegionIR.IR, op::RegionIR.Op, constant::Bool = true)
    constant &= all(role -> constant_operand(ir, RegionIR.operand(ir, op, role)) !== nothing, (:lower, :upper))
    line, around = kernel_line(ir, op), RegionIR.owner(ir, parent(ir, op))
    if around !== nothing && !constant
        RegionIR.kind(ir, around) == k"core.if" && return "at $(kernel_line(ir, around))"
        RegionIR.kind(ir, around) == k"scf.for" && kernel_line(ir, around) == line && return loop_place(ir, around, constant)
    end
    return "that ends at $line"
end

# Whether the bounds of the loop `op` are computed from `nt.bid(1)`, which is another for each core of a column.
bounds_from_row(r::KernelReader, op::RegionIR.Op) =
    any(bound -> GridAxis(1) in something(known_along(r, RegionIR.operand(r.ir, op, bound)), ()), (:lower, :upper))

# Read the operations of `region`, inside the loops `nest`, and return the
# loads and stores among them as nodes.
function read_region!(r::KernelReader, region::RegionIR.Region, nest::Vector{Int})
    ir = r.ir
    nodes = Any[]
    for op in RegionIR.ops(ir, region)
        k = RegionIR.kind(ir, op)
        if k == k"scf.for"
            number = length(r.loops) + 1
            line = kernel_line(ir, op)
            body = RegionIR.region(ir, op, :body)
            lower = RegionIR.operand(ir, op, :lower)
            step = constant_operand(ir, RegionIR.operand(ir, op, :step))
            along = varies_along(r, lower, RegionIR.operand(ir, op, :upper))
            counted = step isa Integer && along !== nothing && affine(r, lower) isa Affine
            push!(r.loops, KernelLoop(number, op, something(along, IndexVariable[]), line))
            r.counter[RegionIR.arguments(ir, body)[1]] = number
            counted && (r.lower[number] = (affine(r, lower)::Affine, Int(step)))
            inner = read_region!(r, body, push!(copy(nest), number))
            isempty(inner) && continue
            counted || push!(
                r.problems, bounds_from_row(r, op) ?
                    "the loop at $line has loads or stores, and its bounds depend on `nt.bid(1)`. The four cores of a column, which have \
                    the points along that axis, take their tiles together, so they load and store in the same iterations. Run the \
                    iterations of the longest of their loops at every point, and leave out after the load what a point does not need, \
                    with an `ifelse` or an `if`; or go over those points along another axis of the grid, which bounds may depend on" :
                    "the loop $(loop_place(ir, op)) has loads or stores, and a launch cannot tell its iterations. It can for a \
                range that counts up in constant steps, such as `m:n` or `m:2:n`, where `m` and `n` are `Int`s that are computed from \
                sizes, the grid, integer arguments, `nt.bid(2)` and those of later axes, and the counters of such loops around it, and \
                `m` is a sum of multiples of those",
            )
            push!(nodes, LoopNode(number, inner))
        elseif k == k"core.loop" || k == k"scf.while"
            inner = Any[]
            for sub in RegionIR.regions(ir, op)
                append!(inner, read_region!(r, sub, nest))
            end
            isempty(inner) || push!(
                r.problems,
                "the loop at $(kernel_line(ir, op)) has loads or stores, and is not a `for` loop over \
                a range: the number of its iterations is not known when the launch starts",
            )
        elseif k == k"core.if"
            regions, before = collect(RegionIR.regions(ir, op)), length(r.loops)
            yes = read_region!(r, regions[1], nest)
            no = length(regions) > 1 ? read_region!(r, regions[2], nest) : Any[]
            (isempty(yes) && isempty(no)) && continue
            cond = RegionIR.operand(ir, op, :cond)
            along = varies_along(r, cond)
            # Around a loop that depends on `nt.bid(1)`, which has its own message, is a check that it has any iterations.
            checks_loop = any(l -> bounds_from_row(r, l.op), @view r.loops[(before + 1):end])
            along === nothing && !checks_loop && push!(
                r.problems,
                "the condition at $(kernel_line(ir, op)) has loads or stores under it, and is not known when the launch starts: the tiles are on \
                their way before a core computes. A launch knows what is computed with integers from sizes, the grid, integer \
                arguments, `nt.bid(2)` and those of later axes, and the counters of loops around it. The check of a conversion is a condition too: write \
                `i % Int32` and not `Int32(i)`",
            )
            push!(nodes, BranchNode(Condition(cond, something(along, IndexVariable[])), yes, no))
        elseif k == k"nputile.load"
            push!(nodes, read_access!(r, op, :load, nest))
        elseif k == k"nputile.store"
            push!(nodes, read_access!(r, op, :store, nest))
        else
            for sub in RegionIR.regions(ir, op)
                append!(nodes, read_region!(r, sub, nest))
            end
        end
    end
    return nodes
end

# --- the front end ----------------------------------------------------------------------

@inline constant_value(x) = x
@inline constant_value(::Constant{T, V}) where {T, V} = V

# A kernel as it is inferred: called with the values of its `nt.Constant` arguments,
# which inference then knows. A method for every number of arguments, so that
# the arguments of the kernel are those of the code.
const MAX_ARGUMENTS = 32
for n in 0:MAX_ARGUMENTS
    arguments = [Symbol(:a, i) for i in 1:n]
    @eval @inline kernel_entry(f::F, $(arguments...)) where {F} = f($((:(constant_value($a)) for a in arguments)...))
end

# A sentence that names the first call in `ir` whose result has no concrete type, or "" if there is
# none: what is computed from it is not compiled.
function untyped_call(ir::RegionIR.IR)
    found = ""
    RegionIR.walk(ir) do op
        (isempty(found) && is_call(ir, op)) || return
        T = RegionIR.type(ir, RegionIR.result(ir, op))
        (T === Union{} || T isa Core.Const || (T isa Type && (isconcretetype(T) || T <: Type))) && return
        f = called(ir, op)
        found = "The first value without a type that is known from the types of the arguments is \
            $(f === nothing ? "that of a call" : "the result of `$(latest_string(f))`") at $(kernel_line(ir, op)): most often an \
            index or a size that has to be a constant and is computed there"
    end
    return found
end

# A number that is an `Int32` or an `Int`, also one that a loop carries: no core has a place for it.
function check_types(@nospecialize(f), ir::RegionIR.IR)
    RegionIR.walk(ir) do op
        carried = (v for r in RegionIR.regions(ir, op) for v in RegionIR.arguments(ir, r))
        for v in Iterators.flatten((RegionIR.results(ir, op), carried))
            T = RegionIR.type(ir, v)
            T isa Union && T <: Number && throw(
                KernelError(
                    "a value of the tile kernel `$(latest_string(f))` is not of one type but a `$T` ($(kernel_line(ir, op))): give a variable the \
                    same type in every iteration of a loop and on both sides of a condition, as in `c ? nt.bid(2) : Int32(1)`"
                )
            )
        end
    end
    return nothing
end

# A `try` in the code of a kernel, which a core cannot run, by the line of the
# kernel and the function that it calls there: a function of the host, such as
# `println`, is known by its `try`.
function check_try(@nospecialize(f), ir::RegionIR.IR)
    RegionIR.walk(ir) do op
        RegionIR.kind(ir, op) == k"core.try" || return
        frames = ir.ext isa RegionIR.JuliaInfo ? RegionIR.source_location(ir, op) : []
        at = kernel_frame(frames)
        called = (at === nothing || at == length(frames)) ? "it" : "`$(called_name(frames[at + 1].method))`, which it calls,"
        throw(
            KernelError(
                "the tile kernel `$(latest_string(f))` cannot run on a core: $called handles errors with `try` \
                ($(kernel_line(ir, op))). A kernel computes with tiles and numbers, and neither prints nor handles errors"
            )
        )
    end
    return nothing
end

# The name of the function of a frame, which is a method, a specialization of
# one or a name.
called_name(method::Method) = method.name
called_name(instance::Core.MethodInstance) = called_name(instance.def)
called_name(name) = name

# Compute the integer arithmetic of `ir` on constants. Inference leaves some, as where the
# counter of a loop of one iteration is a constant only once the loop is gone. What is left
# in a kernel is a value that is known when a launch starts: a core would be sent it, and its
# compiler could not see which subscripts are multiples of a vector.
function fold_integers!(ir::RegionIR.IR)
    ops = RegionIR.Op[]
    RegionIR.walk(op -> is_call(ir, op) && push!(ops, op), ir)
    for op in ops
        f = called(ir, op)
        if (f === vwindow || f === vhalf) && (whole = unshifted(ir, op)) !== nothing
            RegionIR.replace_uses!(ir, RegionIR.result(ir, op) => whole)
            continue
        end
        (f isa Core.IntrinsicFunction || f in HOST_FUNCTIONS) || continue
        results = RegionIR.results(ir, op)
        (length(results) == 1 && (T = RegionIR.type(ir, only(results)); T isa DataType && T <: Integer)) || continue
        args = map(o -> constant_operand(ir, o), RegionIR.operands(ir, op, :args))
        all(a -> a isa Union{Integer, DataType}, args) || continue
        value = try
            f(args...)
        catch
            continue    # a division by zero, which stays where it is
        end
        value isa T && RegionIR.replace_uses!(ir, only(results) => RegionIR.Literal(value))
    end
    # The lanes that nothing reads now. Inference does not know that an intrinsic has no effect.
    for op in reverse(ops)
        called(ir, op) in (vwindow, vjoined, vhalf, vload) && isempty(RegionIR.uses(ir, RegionIR.result(ir, op))) && RegionIR.erase!(ir, op)
    end
    RegionIR.dce!(ir)
    return ir
end

# The lanes that `op`, a `vwindow` or a `vhalf`, gives as they are: of a part of a tile that starts
# with a vector, or the first half of two vectors that were joined. `nothing` for others.
function unshifted(ir::RegionIR.IR, op::RegionIR.Op)
    args = RegionIR.operands(ir, op, :args)
    if called(ir, op) === vwindow
        return constant_operand(ir, last(args)) == 0 ? first(args) : nothing
    end
    constant_operand(ir, last(args)) === Val(1) && first(args) isa RegionIR.Value || return nothing
    joined = RegionIR.defining_op(ir, first(args))
    (joined === nothing || !is_call(ir, joined) || called(ir, joined) !== vjoined) && return nothing
    return first(RegionIR.operands(ir, joined, :args))
end

# Whether the loop `op` has a load or a store in it.
function has_access(ir::RegionIR.IR, op::RegionIR.Op)
    found = false
    RegionIR.walk(o -> found |= called(ir, o) in (load_tile, store_tile), ir, RegionIR.region(ir, op, :body))
    return found
end

"""
    exclude_ends!(ir)

Have the loops over `a:b` with loads or stores end before `b + 1`, where `b` is no constant, and
`a` is none either or the step is not 1. `RegionIR.exclusive_loops!` makes two loops of such a one, as `b` may be
`typemax(Int)`, and the plan of a launch has no bounds for them. A launch refuses that `b`
(see `loop_trips`).
"""
function exclude_ends!(ir::RegionIR.IR)
    loops = RegionIR.Op[]
    RegionIR.walk(op -> RegionIR.kind(ir, op) == k"scf.for" && push!(loops, op), ir)
    for op in loops
        counter = first(RegionIR.arguments(ir, RegionIR.region(ir, op, :body)))
        lower, upper, step = (constant_operand(ir, RegionIR.operand(ir, op, name)) for name in (:lower, :upper, :step))
        (RegionIR.attributes(ir, op).inclusive && RegionIR.type(ir, counter) === Int && has_access(ir, op)) || continue
        (upper !== nothing || (lower !== nothing && step === 1)) && continue
        b = RegionIR.Builder(ir, RegionIR.before(op); loc = RegionIR.location(ir, op))
        past = call!(b, Core.Intrinsics.add_int, Int, RegionIR.operand(ir, op, :upper), literal(1))
        RegionIR.setoperand!(ir, RegionIR.Use(ir, op, :upper), past)
        RegionIR.setattributes!(ir, op; inclusive = false)
        # Internal to RegionIR, whose own rewrites of such loops end with it: the loop now returns its
        # carries, for which their types and facts have to hold after the last iteration too.
        RegionIR.complete_with_carries!(ir, op)
    end
    return ir
end

"""
    tile_kernel_ir(f, argtypes) -> RegionIR.IR

The structured code of the tile kernel `f` for arguments of `argtypes` (a
`Tuple` type: a [`nt.TileArray`](@ref) for an array, `Int` for an integer known at
run time, a [`nt.Constant`](@ref) or a singleton for what is part of the type),
with the tile intrinsics as operations of the `nputile` dialect.

`splice(ir)` changes the code before it is checked: a front end that builds a
kernel from a template puts its own code where the template calls for it.
`distinct` says that no two arguments are arrays of one buffer (see
[`TileKernelLayer`](@ref)).
"""
function tile_kernel_ir(@nospecialize(f), @nospecialize(argtypes); splice = nothing, distinct::Bool = false)
    n = length(argtypes.parameters)
    n <= MAX_ARGUMENTS || throw(
        KernelError("a tile kernel takes at most $MAX_ARGUMENTS arguments, with those in structs counted one by one; `$(latest_string(f))` is given $n")
    )
    signature = Tuple{Core.Typeof(f), argtypes.parameters...}
    results = RegionIR.code_structured(kernel_entry, signature; profile = :single_exit, interp = IRONInterpreter())
    length(results) == 1 || throw(KernelError("expected one method of `$(latest_string(f))` for $(latest_string(argtypes)), found $(length(results))"))
    ir, rettype = only(results)
    rettype === Union{} && throw(
        KernelError("the tile kernel `$(latest_string(f))` always throws$(throwing_call(ir, (ir, op) -> " at $(kernel_line(ir, op))"))")
    )
    rettype === Nothing || throw(KernelError("the tile kernel `$(latest_string(f))` must return nothing, got $rettype"))
    count_iterations!(ir)
    exclude_ends!(ir)
    RegionIR.exclusive_loops!(ir)
    RegionIR.dce!(ir)
    if splice !== nothing
        # What is put into the code was inferred in this world age, and the
        # kernel is one of this world age (see `fused_kernel`).
        world = Base.get_world_counter()
        RegionIR.julia_info(ir).valid_worlds = CC.WorldRange(world, world)
        splice(ir)
    end
    check_types(f, ir)
    check_try(f, ir)
    check_region_owners(ir, (ir, op) -> " ($(kernel_line(ir, op)))")
    RegionIR.batch!(ir) do
        convert_calls!(ir)
        count_in_steps!(ir)
        split_dealt_axes!(ir)
        drop_fills!(ir)
        read_fills!(ir)
        insert_in_place!(ir; computed = true)
        fuse_broadcasts!(ir)
        widen_at_use!(ir)
        insert_in_place!(ir)
        carry_tiles!(ir)
        fold_integers!(ir)
        join_conversions!(ir)
        RegionIR.setlayer!(ir, TileKernelLayer(distinct))
    end
    problems = String[string(problem, " (", kernel_line(ir, op), ")") for (op, problem) in RegionIR.layer_problems(ir.ext, ir)]
    # Calls of `kernel_problem` that a loop or a condition may skip: without one
    # around them the kernel always throws.
    RegionIR.walk(ir) do op
        called(ir, op) === kernel_problem || return
        message = RegionIR.known_constant(ir, only(RegionIR.operands(ir, op, :args)))
        push!(problems, string(something(message, "a function is called with arguments it does not take"), " (", kernel_line(ir, op), ")"))
    end
    isempty(problems) || throw(KernelError(kernel_problems(f, problems)))
    return ir
end

kernel_problems(@nospecialize(f), problems) =
    "the tile kernel `$(latest_string(f))` cannot be compiled:\n" * join(("  - " * p for p in unique(problems)), "\n")

# Read the loads, stores and loops of the kernel `ir` where they are.
function read_kernel(ir::RegionIR.IR)
    reader = KernelReader(ir)
    return reader, read_region!(reader, RegionIR.ROOT, Int[])
end

"""
    tile_kernel(f, argtypes; splice = nothing, distinct = true) -> TileKernel

Infer and structure the tile kernel `f` for arguments of `argtypes` and read
off its loads, stores and loops. It depends on the types only: tile shapes are
constants of the kernel, and the sizes of the arrays and the grid are not known
here. Everything that keeps the kernel from being compiled is collected and
thrown as one [`KernelError`](@ref), with the lines of the kernel.

With `distinct`, a load whose tile is the same in every iteration of a loop is
moved before it where a core needs no more memory for it (see `move_loads!`),
which takes the arrays of the kernel to be different ones: `apart` lists the
pairs of arguments that a call must not give one buffer for.
"""
function tile_kernel(@nospecialize(f), @nospecialize(argtypes); splice = nothing, distinct::Bool = true)
    ir = tile_kernel_ir(f, argtypes; splice, distinct)
    reader, order = read_kernel(ir)
    moved, stays = Dict{RegionIR.Op, Vector{Int}}(), Dict{RegionIR.Op, String}()
    isempty(reader.problems) && ((reader, order, moved, stays) = move_loads!(f, argtypes, ir, reader, order))
    views = TileView[]
    RegionIR.walk(ir) do op
        k = RegionIR.kind(ir, op)
        if called(ir, op) === tile_view
            args = collect(Any, RegionIR.operands(ir, op, :args))
            T, S = RegionIR.type(ir, RegionIR.result(ir, op)), RegionIR.type(ir, args[2])
            offset = affine(reader, args[3])
            # A constant offset is checked as the core is compiled.
            (offset isa Affine && !is_constant(offset) && T isa DataType && T <: Tile && S isa DataType && S <: Tile) &&
                push!(views, TileView(offset, length(T), length(S), kernel_line(ir, op), conditions(reader, op)))
        elseif called(ir, op) === part_start
            args = collect(Any, RegionIR.operands(ir, op, :args))
            n, of, d = (val_of(constant_operand(ir, a)) for a in args[2:4])
            offset = affine(reader, args[1])
            if offset isa Affine
                push!(views, TileView(offset, n, of, kernel_line(ir, op), conditions(reader, op); read = true))
            else
                push!(
                    reader.problems,
                    "the start in dimension $d of the part of a tile at $(kernel_line(ir, op)) is $offset: it is a sum of constant multiples of \
                    `nt.bid`s, loop counters and values known when the launch starts, so that a launch checks that the part lies \
                    within its tile",
                )
            end
        elseif k == k"nputile.extract" || k == k"nputile.insert"
            # A part at a computed index: the elements from its first to its last.
            S = RegionIR.type(ir, RegionIR.operand(ir, op, :tile))
            T = RegionIR.type(ir, k == k"nputile.insert" ? RegionIR.operand(ir, op, :value) : RegionIR.result(ir, op))
            index = [index_values(reader, o) for o in RegionIR.operands(ir, op, :index)]
            # A core has no bounds checks: an index that a launch cannot check
            # is refused.
            for i in index
                i isa String || continue
                push!(
                    reader.problems,
                    "the index of the part of a tile at $(kernel_line(ir, op)) is $i: an index of a part that is \
                    computed is a sum of constant multiples of `nt.bid`s, loop counters and values known when the \
                    launch starts, or an `ifelse` of such sums, so that a launch checks that the part lies within \
                    its tile",
                )
                break
            end
            if !any(i -> i isa String, index) && !all(i -> all(is_constant, i), index)
                shape = part_size(T, S)
                strides = cumprod([1; collect(Int, size(S))[1:(end - 1)]])
                spanned = sum((shape[d] - 1) * strides[d] for d in eachindex(index)) + 1
                for choice in Iterators.product(index...)
                    offset = sum((i - Affine(1)) * (shape[d] * strides[d]) for (d, i) in enumerate(choice))
                    push!(views, TileView(offset, spanned, length(S), kernel_line(ir, op), conditions(reader, op)))
                end
            end
        end
        if k == k"nputile.bid" || k == k"nputile.num_blocks"
            axis = constant_operand(ir, RegionIR.operand(ir, op, :axis))
            axis isa Int && (reader.axes = max(reader.axes, axis))
        end
    end
    parameters = argtypes.parameters
    arrays = Int[i for (i, T) in enumerate(parameters) if T <: TileArray]
    integers = Int[i for (i, T) in enumerate(parameters) if T <: Integer]
    floats = Int[i for (i, T) in enumerate(parameters) if T === Float32]
    for (i, T) in enumerate(parameters)
        (T <: TileArray || T <: Integer || T === Float32 || T <: Constant || isghost(T)) || push!(
            reader.problems,
            "argument $i is a $T: a tile kernel takes arrays, integers, `Float32` numbers, and constants, \
            which are functions, types and what is wrapped in `nt.Constant`",
        )
    end
    check_edges!(reader)
    if !any(a -> a.kind === :store, reader.accesses)
        # Nothing after a call that throws is left of a kernel, its stores
        # neither: the call is the problem then.
        thrown = throwing_call(ir, (ir, op) -> " ($(kernel_line(ir, op)))")
        # A `nt.store` of something whose type is not known is a call like any other.
        unknown = isempty(thrown) ? untyped_call(ir) : ""
        push!(
            reader.problems,
            !isempty(thrown) ? "it throws before it stores anything$thrown" :
                isempty(unknown) ? "it stores nothing: a kernel has a `nt.store` for what it computes" :
                "none of its `nt.store`s is compiled, since the types of what they are called with are not known. $unknown",
        )
    end
    isempty(reader.problems) || throw(KernelError(kernel_problems(f, reader.problems)))
    id = @atomic TILE_KERNEL_IDS.count += 1
    stored = unique!(Int[a.arg for a in reader.accesses if a.kind === :store])
    apart = unique!(Tuple{Int, Int}[(a.arg, s) for a in reader.accesses if haskey(moved, a.op) for s in stored])
    kernel = TileKernel(
        id, kernel_options(f, argtypes), f, argtypes, ir, reader.accesses, reader.loops, order, arrays, integers, floats, reader.axes, views, moved, stays, apart,
    )
    return kernel
end

# The function that a kernel for `argtypes` was written as, and the types that it is called with.
written_call(f, argtypes) = f, Tuple{(T <: Constant ? Core.Typeof(T.parameters[2]) : T for T in argtypes.parameters)...}

# What `nt.@compiler_options` says in the body of the kernel `f`.
function kernel_options(@nospecialize(f), @nospecialize(argtypes))
    f, types = written_call(f, argtypes)
    code = only(code_lowered(f, types)).code
    # Where arguments have default values, Julia makes methods that call their own function (their first slot) with more of them.
    is_own(s) = Meta.isexpr(s, :call) && first(s.args) === Core.SlotNumber(1)
    while any(is_own, code)
        source, _ = only(code_typed(f, types; optimize = false))
        call = source.code[findfirst(is_own, source.code)]
        types = Tuple{(CC.widenconst(CC.argextype(a, source, CC.VarState[])) for a in call.args[2:end])...}
        code = only(code_lowered(f, types)).code
    end
    return NPUTile.KernelOptions(; (s.args[2] => s.args[3] for s in code if Meta.isexpr(s, :meta) && first(s.args) === :IRON)...)
end

# `kernel` as it is compiled without `nt.@compiler_options`.
without_options(kernel::TileKernel) =
    TileKernel(kernel.id, NPUTile.KernelOptions(), (getfield(kernel, n) for n in fieldnames(TileKernel)[3:end])...)

# The lock of the tables of tile kernels.
const TILE_KERNELS_LOCK = ReentrantLock()

# The kernels that a front end built from templates, by the hash of their code.
const INTERNED_KERNELS = session_cache(UInt, Vector{TileKernel}; lock = TILE_KERNELS_LOCK, identities = true)

"""
    interned_kernel(kernel) -> TileKernel

The kernel that stands for all kernels with the code of `kernel`: the first
one that was interned of those that are `RegionIR.isequivalent` to it. A
kernel that is built as IR, rather than written as a function, has its
identity from this, and with it its place in the designs. Called with
`TILE_KERNELS_LOCK` held.
"""
function interned_kernel(kernel::TileKernel)
    same = get!(() -> TileKernel[], INTERNED_KERNELS, RegionIR.structural_hash(kernel.ir))
    for known in same
        (known.argtypes === kernel.argtypes && known.options === kernel.options && RegionIR.isequivalent(known.ir, kernel.ir)) && return known
    end
    push!(same, kernel)
    return kernel
end

# The `id`s given to analyzed kernels so far.
mutable struct KernelCount
    @atomic count::UInt
end
const TILE_KERNEL_IDS = KernelCount(0)

# The analyzed kernels, by function and argument types, each with the world
# age it was last analyzed in.
const TILE_KERNELS = session_cache(Any, Tuple{UInt, TileKernel}; lock = TILE_KERNELS_LOCK, identities = true)

"""
    cached_tile_kernel(f, argtypes) -> TileKernel

[`tile_kernel`](@ref)`(f, argtypes)`, kept while no method is defined. After
one is, the kernel is analyzed again: if its code is what it was
(`RegionIR.isequivalent`), the kernel that was kept stays, and with it what
was made of it; a kernel whose code changed, as one that was redefined, is a
new kernel with an `id` of its own.
"""
function cached_tile_kernel(@nospecialize(f), @nospecialize(argtypes); distinct::Bool = true)
    return @lock TILE_KERNELS_LOCK begin
        world = Base.get_world_counter()
        kept = get(TILE_KERNELS, (f, argtypes, distinct), nothing)
        (kept !== nothing && kept[1] == world) && return kept[2]
        kernel = tile_kernel(f, argtypes; distinct)
        (kept !== nothing && kernel.options === kept[2].options && RegionIR.isequivalent(kernel.ir, kept[2].ir)) && (kernel = kept[2])
        TILE_KERNELS[(f, argtypes, distinct)] = (world, kernel)
        kernel
    end
end

# --- the integers of a launch ------------------------------------------------------------
#
# Loop bounds are integer code on sizes (`cld(size(W, 1), 64)`), known only when
# a launch starts. They are evaluated by running the kernel's integer operations
# on numbers: a few calls of Julia's intrinsics.

struct LaunchValues
    kernel::TileKernel
    sizes::Dict{Int, Dims}      # kernel argument -> the size of its array
    grid::Dims
    # The grid of the launch as it is dealt out, and what each axis of `grid` is as a sum over its axes: the
    # same, and nothing, until an axis is split (see `split_points`).
    dealt::Dims
    sums::Dict{IndexVariable, Affine}
    integers::Dict{Int, Int}    # kernel argument -> its value
    memo::Dict{RegionIR.Value, Any}
    # How many elements the last tile along a dimension shares with the one
    # before (see `tile_overlap`), by the kernel argument that is the array, the
    # dimension and the length of the tiles: `nothing` until the launch has
    # placed its tiles.
    overlaps::Base.RefValue{Union{Nothing, Dict{NTuple{3, Int}, Int}}}
    point::Dict{IndexVariable, Int}     # the coordinates in `dealt` and the counters of loops that values are computed for
end
# The values of the same launch at `point`, and of the same with its grid split.
LaunchValues(env::LaunchValues, point::Dict{IndexVariable, Int}) =
    LaunchValues(env.kernel, env.sizes, env.grid, env.dealt, env.sums, env.integers, Dict{RegionIR.Value, Any}(), env.overlaps, point)
LaunchValues(env::LaunchValues, dealt::Dims, sums::Dict{IndexVariable, Affine}) = with_fields(env; dealt, sums)

# `v`, a grid axis of the launch, as a sum over those that are dealt out.
dealt_sum(env::LaunchValues, v::GridAxis) = get(() -> Affine(v), env.sums, v)

function launch_value(env::LaunchValues, o)
    ir = env.kernel.ir
    o isa RegionIR.Value || return constant_operand(ir, o)
    return get!(() -> launch_value_of(env, o), env.memo, o)
end

function launch_value_of(env::LaunchValues, v::RegionIR.Value)
    ir = env.kernel.ir
    c = RegionIR.known_constant(ir, v)
    c === nothing || return something(c)
    d = RegionIR.def(ir, v)
    if d isa RegionIR.ArgumentOf
        # An integer argument, given as an `Int`, in its own type.
        d.region == RegionIR.ROOT && return env.integers[d.k - 2] % RegionIR.type(ir, v)
        around = RegionIR.owner(ir, d.region)
        loop = only(filter(l -> l.op == around, env.kernel.loops))
        lower, step = (launch_value(env, RegionIR.operand(ir, around, o)) for o in (:lower, :step))
        return (lower + env.point[LoopCounter(loop.number)] * step) % RegionIR.type(ir, v)
    end
    op = d.op
    k = RegionIR.kind(ir, op)
    if k == k"nputile.size"
        arg = root_argument(ir, RegionIR.operand(ir, op, :array)) - 2
        return env.sizes[arg][constant_operand(ir, RegionIR.operand(ir, op, :axis))]
    elseif k == k"nputile.overlap"
        overlaps = env.overlaps[]
        overlaps === nothing && throw(
            KernelError(
                "an index, a loop or a branch of the tile kernel `$(env.kernel.f)` depends on how many elements its last tiles \
                share, which is known only when the tiles are placed"
            )
        )
        arg = root_argument(ir, RegionIR.operand(ir, op, :array)) - 2
        axis, len = (constant_operand(ir, RegionIR.operand(ir, op, o)) for o in (:axis, :length))
        return get(overlaps, (arg, axis, len), 0)
    elseif k == k"nputile.bid"
        return Int32(evaluate_affine(dealt_sum(env, GridAxis(constant_operand(ir, RegionIR.operand(ir, op, :axis)))), env.point))
    elseif k == k"nputile.num_blocks"
        axis = constant_operand(ir, RegionIR.operand(ir, op, :axis))
        return Int32(axis <= length(env.grid) ? env.grid[axis] : 1)
    elseif k == k"julia.pi" || k == k"julia.value"
        return launch_value(env, RegionIR.operand(ir, op, :value))
    elseif k == k"core.if"
        cond = launch_value(env, RegionIR.operand(ir, op, :cond))::Bool
        regions = collect(RegionIR.regions(ir, op))
        return launch_value(env, yielded(ir, regions[cond ? 1 : 2])[d.k])
    end
    f, args = called(ir, op), Any[launch_value(env, a) for a in RegionIR.operands(ir, op, :args)]
    return try
        f(args...)
    catch e
        e isa DivideError || rethrow()
        throw(
            KernelError(
                "a number that a launch of the tile kernel `$(env.kernel.f)` needs cannot be computed: the division at \
                $(kernel_line(ir, op)) is $(first(args)) by $(last(args))"
            )
        )
    end
end

# --- indices that divide the points of an axis ----------------------------------------------
#
# In a grid `(4, H * B)`, `mod1(nt.bid(2), H)` and `cld(nt.bid(2), H)` are what `nt.bid(2)` and `nt.bid(3)`
# are in the grid `(4, H, B)`, which deals out the same points in the same order. So a launch splits an
# axis where an index stops growing evenly along it, and its transfers are those of the kernel written with
# the axes. A core that computes with such a value does so as the kernel is written.

# After how many points the values `counts` along an axis stop growing evenly, after how many of such runs
# the first values of those do, and so on: 3 and 6 for 1 1 1 2 2 2 1 1 1 2 2 2, which is `cld(mod1(n, 6), 3)`.
function run_lengths(counts::Vector{Int})
    lengths, s = Int[], 1
    while true
        firsts = counts[1:s:end]
        n = findfirst(k -> firsts[k + 1] - firsts[k] != firsts[2] - firsts[1], 1:(length(firsts) - 1))
        n === nothing && return lengths
        push!(lengths, s *= n)
    end
    return
end

"""
    split_points(env, grid, points) -> (grid, sums)

The grid whose axes are the parts of those of `grid` along which all values of `points` grow evenly, and
what each of `points` and each axis of `grid` is as a sum over the new axes.
"""
function split_points(env::LaunchValues, grid::Dims, points::Vector{PointValue})
    extents, sums = Int[], Dict{IndexVariable, Affine}()
    for (axis, n) in enumerate(grid)
        divided = filter(v -> v.axis == axis, points)
        values = Vector{Int}[[point_value(env, v, p) for p in 1:n] for v in divided]
        # A part of the axis for each length of runs: the points `strides` apart are its own.
        lengths = sort!(unique!(reduce(vcat, map(run_lengths, values); init = Int[])))
        strides = [1; lengths]
        all(iszero, [lengths; n] .% strides) || throw(
            KernelError(
                division_problem(
                    env, axis, divided, "has runs of $(join(lengths, ", ")) points along `nt.bid($axis)`, of which each has to divide \
                    the next, and the last the $n points of the axis"
                )
            )
        )
        parts = [lengths; n] .÷ strides
        # Points from 0 along each part.
        along = [Affine(GridAxis(length(extents) + k)) + Affine(-1) for k in eachindex(parts)]
        total(first, steps) = sum(a * s for (a, s) in zip(along, steps); init = Affine(first))
        sums[GridAxis(axis)] = total(1, strides)
        for (v, found) in zip(divided, values)
            steps = Int[get(found, s + 1, found[1]) - found[1] for s in strides]
            all(p -> found[p + 1] == found[1] + sum(steps .* (p .÷ strides .% parts)), 0:(n - 1)) ||
                throw(KernelError(division_problem(env, axis, [v], "does not repeat evenly along `nt.bid($axis)`")))
            sums[v] = total(found[1], steps)
        end
        append!(extents, parts)
    end
    return Dims(extents), sums
end

point_value(env::LaunchValues, v::PointValue, n::Int) =
    Int(launch_value(LaunchValues(env, Dict{IndexVariable, Int}(GridAxis(v.axis) => n)), v.value))

function division_problem(env::LaunchValues, axis::Int, points::Vector{PointValue}, why::String)
    ir = env.kernel.ir
    lines = join(unique!(String[kernel_line(ir, RegionIR.def(ir, v.value).op) for v in points]), ", ")
    return "what the tile kernel `$(env.kernel.f)` computes from `nt.bid($axis)` for an index at $lines $why. An index may have \
        `cld(n, d)` and `mod1(n, d)` of the point `n`, for divisors `d` of the $(env.grid[axis]) points of which one divides the next. \
        Write `fld(n, d)` as `fld(n - 1, d)`, and `mod(n, d)` as `mod(n - 1, d)`: the points count from 1"
end

# `a` with the variables that `sums` has as those sums.
function substitute(a::Affine, sums::Dict{IndexVariable, Affine})
    b = sum(get(sums, v, Affine(v)) * c for (v, c) in a.terms; init = Affine(a.constant))
    return Affine(b.constant, b.terms, Pair{Type, Affine}[T => substitute(part, sums) for (T, part) in a.computed])
end
substitute(a::TileAccess, sums::Dict{IndexVariable, Affine}) = TileAccess(
    a.number, a.kind, a.arg, a.eltype, a.shape, a.step, a.padding, a.edge, a.hold, a.overlap,
    Affine[substitute(i, sums) for i in a.index], a.loops, a.under, a.op, a.line,
)

# --- a launch ------------------------------------------------------------------------------

"""
    TileMapping

One load or store of a launch: `values` are the numbers of the values its index
has that are known when the launch starts, `trips` the most iterations of the loops
around it, and `padded` the size its array would need to hold every tile whole.
`farthest` is where the farthest tile would start along every dimension, from
0, and `last` where one starts at most: with `edge = :overlap` where the tile
does that ends with the array.
"""
struct TileMapping
    access::TileAccess
    dims::Dims
    padded::Dims
    axes::Vector{Int}           # the grid axes the index depends on
    shared::Vector{Int}         # the grid axes it does not: one transfer serves the points along them
    counters::Vector{Int}       # the loops it steps along
    trips::Vector{Int}          # the most iterations of the loops around it, the outermost first
    runs::Vector{LoopRun}       # the iterations that there are
    values::Dict{IndexVariable, Int}
    farthest::Vector{Int}
    last::Vector{Int}
end

"""
    LaunchPlan

What a launch of a [`TileKernel`](@ref) on arrays of given sizes and a grid
moves: a [`TileMapping`](@ref) for every load and store, and the most iterations of
every loop with a load or a store in it (see `loop_trips`). `reach` is the grid of the points that the cores
compute, which may be more than those of `grid`. Where an index divides an
`nt.bid`, `grid` has the parts of that axis as axes (see [`split_points`](@ref)),
and `values.grid` is the grid of the launch. See [`plan_launch`](@ref).
"""
struct LaunchPlan
    kernel::TileKernel
    grid::Dims
    reach::Dims
    mappings::Vector{TileMapping}
    trips::Dict{Int, Int}
    values::LaunchValues
end

# How often loop number `l` runs, for `values` of the coordinates and counters that this depends on.
function loop_trips(env::LaunchValues, l::Int, values::Dict{IndexVariable, Int})
    ir, loop = env.kernel.ir, env.kernel.loops[l]
    isempty(loop.along) || (env = LaunchValues(env, values))
    lower = launch_value(env, RegionIR.operand(ir, loop.op, :lower))
    upper = launch_value(env, RegionIR.operand(ir, loop.op, :upper))
    step = launch_value(env, RegionIR.operand(ir, loop.op, :step))
    # `b + 1` of `exclude_ends!`, where `b` is `typemax(Int)`.
    upper == typemin(Int) && throw(KernelError("the loop at $(loop.line) counts to `typemax(Int)`, for which a core has no next number"))
    return max(0, cld(upper - lower, step))
end

holds(env::LaunchValues, c::Condition, values::Dict{IndexVariable, Int} = Dict{IndexVariable, Int}()) =
    launch_value(isempty(c.along) ? env : LaunchValues(env, values), c.operand)::Bool

# The runs of `loops` together under the conditions `under`: one of loops and conditions that depend on no point or counter.
function loop_runs(env::LaunchValues, loops::Vector{Int}, under::Vector{Pair{Condition, Bool}})
    all(((c, yes),) -> !isempty(c.along) || holds(env, c) == yes, under) || return LoopRun[]
    along = IndexVariable[]
    dealt_axes(v) = v isa GridAxis ? keys(dealt_sum(env, v).terms) : (v,)
    foreach(l -> foreach(v -> union!(along, dealt_axes(v)), env.kernel.loops[l].along), loops)
    foreach(((c, _),) -> foreach(v -> union!(along, dealt_axes(v)), c.along), under)
    found = [Dict{IndexVariable, Int}()]
    for v in sort!(along; by = variable_order)
        values_at(at) = v isa GridAxis ? (1:env.dealt[v.axis]) : 0:(loop_trips(env, v.loop, at) - 1)
        found = [merge(at, Dict{IndexVariable, Int}(v => n)) for at in found for n in values_at(at)]
    end
    runs = LoopRun[]
    for at in found
        run = LoopRun(LoopCounter(l) => 0:(loop_trips(env, l, at) - 1) for l in loops)
        merge!(run, LoopRun(v => n:n for (v, n) in at))
        all(!isempty, values(run)) && all(((c, yes),) -> holds(env, c, at) == yes, under) && push!(runs, run)
    end
    return runs
end

# The least and the greatest value of the index `a` in all of `runs`, at the points of `reach`.
function extremes(env::LaunchValues, a::Affine, runs::Vector{LoopRun}, reach::Dims)
    ends = [extremes(a, v -> variable_range(env, run, reach, v)) for run in runs]
    return minimum(first, ends), maximum(last, ends)
end

# The least and the greatest value of a variable of an index in `run`, at the points of `reach`.
function variable_range(env::LaunchValues, run::LoopRun, reach::Dims, v::IndexVariable)
    v isa GridAxis && return extrema(get(run, v, 1:reach[v.axis]))
    v isa LoopCounter && return extrema(run[v])
    n = Int(launch_value(env, v.value))
    return n, n
end

# Why the tiles of `a` along dimension `d` of an array of the size `dims` are
# padded although their `edge` is `:overlap`, or `nothing` if they need not be,
# where the farthest of them starts after `farthest` elements.
#
# The four cores of a column load and store their tiles as one transfer where
# those are a step apart, and as one each where a tile is moved back, for every
# tile of a loop. So a tile past the end of the array, which only the cores
# without a grid point have, is in the padding, and an array of one round of
# tiles is padded, which is a small copy.
#
# With `needed`, the tiles belong to some that overlap as they are stored, and
# are only padded where they have to be.
function padded_edge(a::TileAccess, d::Int, dims::Dims, farthest::Int, needed::Bool = false)
    size = dims[d]
    a.edge[d] === :padded && return "its last tile is stored with padding"
    rest = size - a.shape[d]
    rest < 0 && return "the array is shorter than a tile"
    farthest > rest || return nothing
    prod(dims[1:(d - 1)]; init = rest) * sizeof(a.eltype) % 4 == 0 ||
        return "the last tile would start at element $(rest + 1), which is not at a whole 32-bit word"
    needed && return nothing
    farthest >= size && return "there are more cores in a round than tiles"
    (coefficient(a.index[d], GridAxis(1)) != 0 && cld(rest, a.step[d]) < CORE_ROWS) &&
        return "the array is one round of tiles, or less"
    return nothing
end

# The largest origin, from 0, of a tile of each of `accesses` along every
# dimension, for arrays that end at `ends`, which are those of the arrays by
# argument: that of the tile that ends with the array, where tiles overlap, and
# no bound where they are padded. `farthest` gives where the farthest tile of an
# access would start along every dimension.
#
# Where tiles are padded in spite of their `edge` (see `padded_edge`), so are
# those that may belong to them: tiles that overlap along a dimension of as many
# elements, of the same length and as far apart, whatever their indices are. A
# kernel may load tiles in one loop and store what became of them in another,
# or one by one, and which belong together does not follow from the indices.
# Tiles that do not belong together are only copied, as when a matrix has as
# many rows as columns, and a kernel that adds up tiles that overlap is told
# whether they do (see `tile_overlap`).
function last_origins(accesses::Vector{TileAccess}, ends::Dict{Int, Dims}, farthest::Dict{Int, Vector{Int}})
    overlapping = [(a, d) for a in accesses for d in eachindex(a.shape) if a.edge[d] !== :pad]
    split((a, d)) = (ends[a.arg][d], a.shape[d], a.step[d])
    # A matrix in low precision has tiles of another length in its storage, and
    # whole ones, which `split` does not compare: only the same index says that
    # tiles belong to its.
    together((a, d), (b, e)) = (a.edge[d] === b.edge[e] === :overlap && split((a, d)) == split((b, e))) ||
        (!is_constant(a.index[d]) && a.index[d] == b.index[e])
    # `found` with all that belong to those in it.
    function with_others(found)
        for x in found, y in overlapping
            # Those that are found are looked at in turn.
            !(y in found) && together(x, y) && push!(found, y)
        end
        return found
    end
    # Its last tile is stored with padding or as the last rows. So tiles that
    # are as many as its are padded as well, or not unless they have to be: that
    # is right for those that do not belong to it too.
    tiles((a, d)) = maximum(farthest[b.number][d] ÷ b.step[d] for b in accesses if b.arg == a.arg && b.step[d] == a.step[d]) + 1
    many(edge) = Set(tiles(x) for x in overlapping if x[1].edge[x[2]] === edge)
    ended, stored = many(:ended), many(:padded)
    needed = with_others(filter(x -> x[1].edge[x[2]] === :ended || (x[1].edge[x[2]] === :overlap && tiles(x) in ended), overlapping))
    why((a, d)) = padded_edge(a, d, ends[a.arg], farthest[a.number][d], (a, d) in needed)
    alike(x) = x[1].edge[x[2]] === :overlap && !(x in needed) && tiles(x) in stored
    padded = with_others(filter(x -> why(x) !== nothing || alike(x), overlapping))
    for (a, d) in padded
        a.edge[d] === :ended || continue
        (b, e) = first(x for x in padded if why(x) !== nothing || alike(x))
        throw(
            KernelError(
                "the load at $(a.line) is of a matrix in low precision that is stored with its last rows as its last tile, \
                and the tiles of the $(b.kind) at $(b.line), which belong to those, are padded along dimension $e: $(something(why((b, e)), "a matrix that is stored with padding has as many"))"
            )
        )
    end
    last = Dict{Int, Vector{Int}}(a.number => fill(typemax(Int), length(a.shape)) for a in accesses)
    for x in overlapping
        x in padded && continue
        a, d = x
        last[a.number][d] = ends[a.arg][d] - a.shape[d]
    end
    return last
end

"""
    plan_launch(kernel; sizes, grid, integers = (), reach = grid, buffers = sizes) -> LaunchPlan

What a launch of the analyzed `kernel` moves, on arrays of `sizes` (one for
every array argument, in order), with the grid `grid` and the values `integers`
of its integer arguments: for each load and store the grid axes it depends on,
those it is shared along, and the iterations of the loops around it. A tile
that starts before its array is an error; one that ends past it makes the
array's `padded` size larger than it is. `reach` gives the points along the
first grid axis that tiles are moved for, where those are more than the grid has.

`buffers` are the sizes of the host buffers of the arrays, where a launch pads
them for all its stages: the tiles are laid out in those. The kernel sees the
arrays' own `sizes` alone, in `size`, `nt.num_tiles` and `nt.eachtile`, and
tiles with `edge = :overlap` end with them: a kernel does the same on an
array of a user's and on one that a launch pads for another stage.
"""
function plan_launch(kernel::TileKernel; sizes, grid, integers = (), reach = grid, buffers = sizes)
    grid, reach = Dims(grid), Dims(reach)
    name = kernel.f
    length(sizes) == length(kernel.arrays) ||
        throw(KernelError("the tile kernel `$name` has $(length(kernel.arrays)) arrays, and $(length(sizes)) sizes are given"))
    length(integers) == length(kernel.integers) ||
        throw(KernelError("the tile kernel `$name` has $(length(kernel.integers)) integer arguments, and $(length(integers)) are given"))
    (!isempty(grid) && all(>=(1), grid)) || throw(KernelError("a grid has at least one point along every axis; got $grid"))
    large = findfirst(s -> any(>(typemax(Int32)), s), sizes)
    large === nothing || throw(
        KernelError(
            "the tile kernel `$name` is given an array of size $(sizes[large]): a dimension has at most $(typemax(Int32)) elements, \
            as grid numbers and tile counts are `Int32`s"
        )
    )
    kernel.axes <= length(grid) || throw(
        KernelError("the tile kernel `$name` uses axis $(kernel.axes) of the grid, and the grid $grid has $(length(grid))")
    )
    by_arg, buffer_of = Dict{Int, Dims}(), Dict{Int, Dims}()
    for (arg, dims, buffer) in zip(kernel.arrays, sizes, buffers)
        N = ndims(kernel.argtypes.parameters[arg])
        length(dims) == N || throw(KernelError("argument $arg of `$name` is an array of $N dimensions, and its size is given as $dims"))
        by_arg[arg], buffer_of[arg] = Dims(dims), Dims(buffer)
    end
    env = LaunchValues(
        kernel, by_arg, grid, grid, Dict{IndexVariable, Affine}(), Dict{Int, Int}(arg => Int(v) for (arg, v) in zip(kernel.integers, integers)),
        Dict{RegionIR.Value, Any}(), Ref{Union{Nothing, Dict{NTuple{3, Int}, Int}}}(nothing), Dict{IndexVariable, Int}(),
    )
    runs = Dict{Int, Vector{LoopRun}}(a.number => loop_runs(env, a.loops, a.under) for a in kernel.accesses)
    made = TileAccess[a for a in kernel.accesses if !isempty(runs[a.number])]
    trips = Dict{Int, Int}()
    for a in made, run in runs[a.number], l in a.loops
        trips[l] = max(get(trips, l, 0), last(run[LoopCounter(l)]) + 1)
    end
    mappings = TileMapping[]
    # What a launch does not run may divide by zero. Of the others, a loop may depend on `nt.tile_overlap`, which is not known yet.
    views = filter(view -> !any(v -> v isa PointValue, keys(view.offset.terms)) || !isempty(view_runs(env, view)), kernel.views)
    indices = Affine[(i for a in made for i in a.index)..., (view.offset for view in views)...]
    grid, sums = split_points(env, grid, unique!(PointValue[v for i in indices for v in keys(i.terms) if v isa PointValue]))
    reach = (first(reach), Base.tail(grid)...)
    env = LaunchValues(env, grid, sums)
    # The points of the runs are then those of the axes that are dealt out.
    grid == env.grid || foreach(a -> runs[a.number] = loop_runs(env, a.loops, a.under), made)
    stores = filter(a -> a.kind === :store, made)
    made = TileAccess[substitute(a, sums) for a in made]
    # The values of what the index of an access has that is known when the
    # launch starts, and where its farthest tile would start.
    known, farthest = Dict{Int, Dict{IndexVariable, Int}}(), Dict{Int, Vector{Int}}()
    for a in made
        known[a.number] = Dict{IndexVariable, Int}(
            v => Int(launch_value(env, v.value)) for i in a.index for v in keys(i.terms) if v isa LaunchValue
        )
        farthest[a.number] = [(last(extremes(env, i, runs[a.number], reach)) - 1) * a.step[d] for (d, i) in enumerate(a.index)]
    end
    lasts = last_origins(made, by_arg, farthest)
    overlaps = Dict{NTuple{3, Int}, Int}()
    for a in made, d in eachindex(a.shape)
        shared = max(farthest[a.number][d] - lasts[a.number][d], 0)
        overlaps[(a.arg, d, a.shape[d])] = max(get(overlaps, (a.arg, d, a.shape[d]), 0), shared)
    end
    env.overlaps[] = overlaps
    for a in made
        variables = unique!(collect(IndexVariable, Iterators.flatten(keys(i.terms) for i in a.index)))
        axes = sort!(Int[v.axis for v in variables if v isa GridAxis])
        counters = sort!(Int[v.loop for v in variables if v isa LoopCounter])
        values = known[a.number]
        dims = by_arg[a.arg]
        padded = collect(max.(dims, buffer_of[a.arg]))
        for d in eachindex(a.shape)
            check_computed(env, a.index[d], runs[a.number], reach, "the index along dimension $d of the $(a.kind) at $(a.line)")
            start = (first(extremes(env, a.index[d], runs[a.number], reach)) - 1) * a.step[d] + 1
            start >= 1 || throw(
                KernelError("the $(a.kind) at $(a.line) starts at element $start along dimension $d of its array")
            )
            padded[d] = max(padded[d], min(farthest[a.number][d], lasts[a.number][d]) + a.shape[d])
        end
        shared = Int[axis for axis in eachindex(grid) if !(axis in axes)]
        push!(
            mappings,
            TileMapping(
                a, dims, Dims(padded), axes, shared, counters, Int[trips[l] for l in a.loops], runs[a.number], values, farthest[a.number], lasts[a.number],
            )
        )
    end
    check_ends(mappings)
    check_views(env, TileView[TileView(substitute(v.offset, sums), v.length, v.within, v.line, v.read, v.under) for v in views], grid, reach)
    # Every grid point stores its own tiles, or two cores would write the same elements.
    for a in stores
        depends(axis) = any(v -> v isa Union{GridAxis, PointValue} && v.axis == axis, Iterators.flatten(keys(i.terms) for i in a.index))
        missing_axis = findfirst(axis -> env.grid[axis] > 1 && !depends(axis), eachindex(env.grid))
        missing_axis === nothing || throw(
            KernelError(
                "the store at $(a.line) does not depend on `nt.bid($missing_axis)`, along which the \
                grid $(env.grid) has $(env.grid[missing_axis]) points: they would all write the same tile"
            )
        )
    end
    check_overlaps(mappings, grid, reach, trips; own = env.grid)
    return LaunchPlan(kernel, grid, reach, mappings, trips, env)
end

# Fail if a type that the kernel computes a part of `a` in does not hold all its values in `runs`, at the
# points of `reach`. `what` says what `a` is.
function check_computed(env::LaunchValues, a::Affine, runs::Vector{LoopRun}, reach::Dims, what::String)
    for (T, part) in a.computed
        low, high = extremes(env, part, runs, reach)
        typemin(T) <= low && high <= typemax(T) ||
            throw(KernelError("$what is computed as `$T`, which does not hold its values from $low to $high. Compute it as an `Int`"))
    end
    return nothing
end

# The runs of the loops whose counters the offset of `view` has.
view_runs(env::LaunchValues, view::TileView) = loop_runs(
    env, unique!(Int[v.loop for a in [view.offset; map(last, view.offset.computed)] for v in keys(a.terms) if v isa LoopCounter]), view.under
)

# Check that the views of the kernel of `env` with computed offsets lie within
# their tiles for every grid point of `reach`, those that are only read for every
# one of `grid`, and every iteration of the loops.
# A loop that takes no tile has its iterations from the launch's values too.
function check_views(env::LaunchValues, views::Vector{TileView}, grid::Dims, reach::Dims)
    for view in views
        runs, points = view_runs(env, view), view.read ? grid : reach
        # A view that a launch does not run is not made.
        isempty(runs) && continue
        check_computed(env, view.offset, runs, points, "the index of the view at $(view.line)")
        low, high = extremes(env, view.offset, runs, points)
        (low >= 0 && high + view.length <= view.within) || throw(
            KernelError(
                "the view at $(view.line) of $(view.length) elements reaches from element $low to $(high + view.length - 1) \
                of a tile of $(view.within) in this launch, for some grid point or iteration of a loop. \
                Count the iterations from what the tile holds, not from the size of an array, which a launch may pad for \
                another stage"
            )
        )
    end
    return nothing
end

# Tiles that overlap and have the same index, shape and step belong together
# if their arrays have the same size. The index of a tile that is written out as
# a number says that only for arrays of the same size, where it is an error if
# one of the two is padded and the other moved back, as `check_edges!` finds for
# other indices.
function check_ends(mappings::Vector{TileMapping})
    for (n, m) in enumerate(mappings), o in mappings[(n + 1):end]
        a, b = m.access, o.access
        for d in eachindex(a.shape), e in eachindex(b.shape)
            (a.index[d] == b.index[e] && (a.shape[d], a.step[d]) == (b.shape[e], b.step[e])) || continue
            if is_constant(a.index[d])
                start = (a.index[d].constant - 1) * a.step[d]
                m.dims[d] == o.dims[e] && min(start, m.last[d]) != min(start, o.last[e]) && throw(
                    KernelError(
                        "the $(a.kind) at $(a.line) has `edge = :$(a.edge[d])` along dimension $d, and the $(b.kind) at $(b.line) has \
                        `edge = :$(b.edge[e])` along dimension $e, for the same tile $(a.index[d]) of as many elements: \
                        they would be different ones"
                    )
                )
                continue
            end
            m.last[d] != o.last[e] && throw(
                KernelError(
                    "the $(a.kind) at $(a.line) and the $(b.kind) at $(b.line) have tiles with `edge = :overlap` and the same \
                    index, along dimensions of $(m.last[d] + a.shape[d]) and $(o.last[e] + b.shape[e]) elements: their last tiles \
                    would be of different elements"
                )
            )
        end
    end
    return nothing
end

"""
    tile_start(mapping, d, values) -> Int

The element along dimension `d` of its array, from 0, at which the tile of
`mapping` starts for `values` of all variables of its index, if it is not past
the last tile, as tiles with `edge = :overlap` never are.
"""
tile_start(m::TileMapping, d::Int, values) = (evaluate_affine(m.access.index[d], values) - 1) * m.access.step[d]

# Whether a launch has a tile of `m` that is moved back to end with its array.
has_overlap(m::TileMapping) = any(m.farthest .> m.last)

"""
    tile_origin(mapping, values) -> Int

The element of its array, 0-based in storage order of the padded array, at which
the tile of `mapping` starts for `values` of its grid axes and loop counters.
"""
function tile_origin(m::TileMapping, values)
    a = m.access
    all_values = merge(m.values, values)
    origin, stride = 0, 1
    for d in eachindex(a.shape)
        origin += min(tile_start(m, d, all_values), m.last[d]) * stride
        stride *= m.padded[d]
    end
    return origin
end

"""
    tile_stride(mapping, variable) -> Int

How many elements, in storage order of the padded array, the origin of the tile
of `mapping` moves by when `variable` (a [`GridAxis`](@ref) or a
[`LoopCounter`](@ref)) grows by one, for tiles that are not past the last one.
In closed form from the coefficients.
"""
function tile_stride(m::TileMapping, v::IndexVariable)
    a = m.access
    moved, stride = 0, 1
    for d in eachindex(a.shape)
        moved += coefficient(a.index[d], v) * a.step[d] * stride
        stride *= m.padded[d]
    end
    return moved
end

# What became of `edge = :overlap` along dimension `d` of the array of `m`, or
# `nothing` where its tiles neither overlap nor are padded.
function describe_edge(m::TileMapping, d::Int)
    a = m.access
    a.edge[d] === :pad && return nothing
    a.edge[d] === :ended && return "the last tile along dimension $d is stored so that it overlaps the one before it"
    m.farthest[d] > m.last[d] && return "the last tile along dimension $d overlaps the one before it, from element $(m.last[d] + 1) on"
    a.edge[d] === :padded && return "the last tile along dimension $d is stored with padding"
    m.padded[d] > m.dims[d] || return nothing
    why = something(padded_edge(a, d, m.dims, m.farthest[d]), "a tile that belongs to it is")
    return "padded along dimension $d in spite of `edge = :overlap`: $why"
end

# `padded` is the size that the host pads the array of `m` to.
function describe_mapping(io::IO, kernel::TileKernel, m::TileMapping, name, padded::Dims = m.padded)
    a = m.access
    print(io, rpad(string(a.kind), 6), rpad(name, 10), "tile ", join(a.shape, "x"))
    a.step == a.shape || print(io, " step ", join(a.step, "x"))
    print(io, " at (", join((string(i) for i in a.index), ", "), ")")
    print(io, "; depends on ", isempty(m.axes) ? "no grid axis" : join(("nt.bid($x)" for x in m.axes), ", "))
    isempty(m.shared) || print(io, "; shared along ", join(("axis $x" for x in m.shared), ", "))
    counts = [(l, isempty(kernel.loops[l].along) ? "$n" : "up to $n") for (l, n) in zip(a.loops, m.trips)]
    for (l, n) in counts
        l in m.counters && print(io, "; ", n, " tiles along loop ", l)
    end
    for (l, n) in counts
        l in m.counters || print(io, "; the same tile ", n, " times in loop ", l)
    end
    isempty(m.values) || print(io, "; with ", join(("$v = $x" for (v, x) in sort!(collect(m.values); by = p -> variable_order(p.first))), ", "))
    padded == m.dims || print(io, "; array padded ", m.dims, " -> ", padded)
    for d in eachindex(a.shape)
        edge = describe_edge(m, d)
        edge === nothing || print(io, "; ", edge)
    end
    return nothing
end
