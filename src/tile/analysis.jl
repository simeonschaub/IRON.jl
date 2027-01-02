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
variable_order(v::LoopCounter) = (2, v.loop)
variable_order(v::LaunchValue) = (3, Int(v.value.id))

function Base.show(io::IO, a::Affine)
    parts = map(sort!(collect(keys(a.terms)); by = variable_order)) do v
        c = a.terms[v]
        c == 1 ? string(v) : string(c, "*", v)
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
    op::RegionIR.Op
    place::String               # "at" the line of its `for`, or "that ends at" that of its `end`
end

"""
    TileAccess

One `nt.load` or `nt.store` of a kernel: `arg` is the position of the array
among the kernel's arguments, `index` the tile index along every dimension,
`loops` the numbers of the loops around it, the outermost first, and `op` its
operation in the code.
"""
struct TileAccess
    kind::Symbol                # :load or :store
    arg::Int
    eltype::Type
    shape::Vector{Int}
    step::Vector{Int}
    overlap::Bool               # whether grid points may store the same elements
    index::Vector{Affine}
    loops::Vector{Int}
    op::RegionIR.Op
    line::String
end

tile_bytes(a::TileAccess) = prod(a.shape) * sizeof(a.eltype)

# The loads and stores of a kernel in the order it makes them, as a tree of
# `TileAccess`es: those of a loop are in a `LoopNode`, and those under a condition
# that is known when a launch starts in a `BranchNode`.
struct LoopNode
    loop::Int
    body::Vector{Any}
end
struct BranchNode
    condition::Any              # an operand of the kernel's code
    yes::Vector{Any}
    no::Vector{Any}
end

"""
    TileKernel

A tile kernel analyzed for the types of its arguments: its structured code with
the operations of the `nputile` dialect, its loads and stores, and its loops.
`arrays` and `integers` are the positions of the arguments that are arrays, and
integers known at run time. `id` tells the kernels of a session apart. See
[`tile_kernel`](@ref).
"""
struct TileKernel
    id::UInt
    f::Any
    argtypes::Any
    ir::RegionIR.IR
    accesses::Vector{TileAccess}
    loops::Vector{KernelLoop}
    order::Vector{Any}
    arrays::Vector{Int}
    integers::Vector{Int}
    axes::Int                   # the grid axes the kernel names
end

# The last `id` that was given to an analyzed kernel.
const LAST_KERNEL_ID = Threads.Atomic{UInt}(0)

# --- reading the code ------------------------------------------------------------------

const UNKNOWN_LINE = "an unknown line"

# The line of the kernel that `op` is on.
function kernel_line(ir::RegionIR.IR, op::RegionIR.Op)
    frames = RegionIR.source_location(ir, op)
    at = kernel_frame(frames)
    return at === nothing ? UNKNOWN_LINE : string(frames[at].file, ":", frames[at].line)
end

struct KernelReader
    ir::RegionIR.IR
    loops::Vector{KernelLoop}
    # The counter of a loop, as an affine expression or a `String` (see `affine`).
    counters::Dict{RegionIR.Value, Union{Affine, String}}
    known::Dict{RegionIR.Value, Bool}
    affine::Dict{RegionIR.Value, Union{Affine, String}}
    accesses::Vector{TileAccess}
    problems::Vector{String}
end
KernelReader(ir::RegionIR.IR) = KernelReader(
    ir, KernelLoop[], Dict{RegionIR.Value, Union{Affine, String}}(), Dict{RegionIR.Value, Bool}(),
    Dict{RegionIR.Value, Union{Affine, String}}(), TileAccess[], String[],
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
what is computed or chosen from one is computed by them.
"""
launch_known(r::KernelReader, o) = !(o isa RegionIR.Value) || get!(() -> launch_known_value(r, o), r.known, o)

function launch_known_value(r::KernelReader, v::RegionIR.Value)
    ir = r.ir
    constant_operand(ir, v) === nothing || return true
    T = RegionIR.type(ir, v)
    root_argument(ir, v) === nothing || return T isa Type && (T <: Integer || T === Float32)
    d = RegionIR.def(ir, v)
    d isa RegionIR.ArgumentOf && return false
    op = d.op
    k = RegionIR.kind(ir, op)
    (k == k"nputile.num_blocks" || k == k"nputile.size") && return true
    (k == k"julia.pi" || k == k"julia.value") && return launch_known(r, RegionIR.operand(ir, op, :value))
    if k == k"core.if"
        !is_float(ir, v) && launch_known(r, RegionIR.operand(ir, op, :cond)) || return false
        # A branch that throws yields nothing.
        return all(region -> (y = yielded(ir, region); isempty(y) || launch_known(r, y[d.k])), RegionIR.regions(ir, op))
    end
    f = called(ir, op)
    (f isa Core.IntrinsicFunction || f in HOST_FUNCTIONS) || return false
    args = RegionIR.operands(ir, op, :args)
    return !any(o -> is_float(ir, o), args) && all(o -> launch_known(r, o), args)
end

# Whether the operand `o` is a floating-point value that is not a constant.
is_float(ir::RegionIR.IR, o) =
    o isa RegionIR.Value && constant_operand(ir, o) === nothing && (T = RegionIR.type(ir, o); T isa Type && T <: AbstractFloat)

yielded(ir::RegionIR.IR, region::RegionIR.Region) = collect(Any, RegionIR.operands(ir, RegionIR.terminator(ir, region)))

const UNCOUNTED = "the counter of a loop whose iterations a launch cannot tell"

# The affine form of an integer operand, or a `String` that says why it has none.
function affine(r::KernelReader, o)
    c = constant_operand(r.ir, o)
    c isa Integer && return Affine(c)
    o isa RegionIR.Value || return "a $(latest_string(typeof(c)))"
    haskey(r.counters, o) && return r.counters[o]
    return get!(() -> affine_value(r, o), r.affine, o)
end

function affine_value(r::KernelReader, o::RegionIR.Value)
    ir = r.ir
    T = RegionIR.type(ir, o)
    (T isa Type && T <: Integer) || return "a $(latest_string(T))"
    launch_known(r, o) && return Affine(LaunchValue(o))
    d = RegionIR.def(ir, o)
    d isa RegionIR.ArgumentOf && return "a value carried around a loop"
    op = d.op
    k = RegionIR.kind(ir, op)
    k == k"nputile.bid" && return Affine(GridAxis(constant_operand(ir, RegionIR.operand(ir, op, :axis))))
    (k == k"julia.pi" || k == k"julia.value") && return affine(r, RegionIR.operand(ir, op, :value))
    f = called(ir, op)
    f === nothing && return "the result of a `$k` (a value that depends on a branch or on data)"
    args = collect(Any, RegionIR.operands(ir, op, :args))
    f === Base.neg_int && (args = Any[RegionIR.Literal(0), only(args)]; f = Base.sub_int)
    f in ADDITIONS || f in SUBTRACTIONS || f in MULTIPLICATIONS || f in CONVERSIONS || return "the result of `$(latest_string(f))`"
    return computed_as(T, combined(r, f, args))
end

# `a`, an affine form or why there is none, as it is where the kernel computes it as a `T`: the value
# wraps around where `T` does not hold it, which a launch checks (see `tile_mapping`).
computed_as(@nospecialize(T), a) = a isa String || T === Int ? a : Affine(a.constant, a.terms, [a.computed; T => a])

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

function read_access!(r::KernelReader, op::RegionIR.Op, kind::Symbol, nest::Vector{Int})
    ir = r.ir
    line = kernel_line(ir, op)
    array = RegionIR.operand(ir, op, :array)
    T = RegionIR.type(ir, kind === :load ? RegionIR.result(ir, op) : RegionIR.operand(ir, op, :tile))
    index = map(enumerate(RegionIR.operands(ir, op, :index))) do (d, o)
        a = affine(r, o)
        a isa Affine && return a
        # The loop is a problem of its own.
        a === UNCOUNTED || push!(
            r.problems,
            "the $kind at $line has an index along dimension $d that is not a sum of constant \
            multiples of `nt.bid`s, loop counters and values known when the launch starts: it is $a. \
            A core cannot ask for data, so the transfers of a launch are fixed before it starts",
        )
        return Affine(1)
    end
    attributes = RegionIR.attributes(ir, op)
    step, overlap = collect(Int, attributes.step), kind === :store && attributes.overlap
    access = TileAccess(kind, root_argument(ir, array), eltype(T), collect(Int, size(T)), step, overlap, index, nest, op, line)
    push!(r.accesses, access)
    return access
end

loop_counter(ir::RegionIR.IR, op::RegionIR.Op) = first(RegionIR.arguments(ir, RegionIR.region(ir, op, :body)))

# Read the operations of `region`, inside the loops `nest`, and return the
# loads and stores among them as nodes.
function read_region!(r::KernelReader, region::RegionIR.Region, nest::Vector{Int})
    ir = r.ir
    nodes = Any[]
    problem(place, what, why) = push!(r.problems, "the $what $place has loads or stores$why")
    for op in RegionIR.ops(ir, region)
        k = RegionIR.kind(ir, op)
        if k == k"scf.for"
            number = length(r.loops) + 1
            place = loop_place(ir, op)
            push!(r.loops, KernelLoop(op, place))
            body = RegionIR.region(ir, op, :body)
            lower = RegionIR.operand(ir, op, :lower)
            step = constant_operand(ir, RegionIR.operand(ir, op, :step))
            counted = launch_known(r, lower) && launch_known(r, RegionIR.operand(ir, op, :upper)) && step isa Integer
            r.counters[loop_counter(ir, op)] = counted ? affine(r, lower) + Affine(LoopCounter(number)) * step : UNCOUNTED
            inner = read_region!(r, body, [nest; number])
            isempty(inner) && continue
            counted || problem(
                place, "loop", ", and a launch cannot tell its iterations. It can for a range such as `1:n`, from a constant on, or \
                `m:4:n`, with a step that is a power of two above 2, where `m` and `n` are computed from sizes, the grid and \
                integer arguments. Instead of `i in m:n`, count `k in 1:(n - m + 1)` and compute `i = m + k - 1`, and instead of \
                `i in 1:2:n`, count `k in 1:cld(n, 2)` and compute `i = 2k - 1`",
            )
            push!(nodes, LoopNode(number, inner))
        elseif k == k"core.loop" || k == k"scf.while"
            inner = mapreduce(sub -> read_region!(r, sub, nest), append!, RegionIR.regions(ir, op); init = Any[])
            isempty(inner) || problem(
                "at $(kernel_line(ir, op))", "loop", ", and is not a `for` loop over a range: the number of its iterations is not known when the \
                launch starts",
            )
        elseif k == k"core.if"
            yes, no = (read_region!(r, sub, nest) for sub in RegionIR.regions(ir, op))
            (isempty(yes) && isempty(no)) && continue
            cond = RegionIR.operand(ir, op, :cond)
            launch_known(r, cond) || problem(
                "at $(kernel_line(ir, op))", "condition", " under it, and is not known when the launch starts, which computes with integers: the \
                tiles are on their way before a core computes. The check of a conversion is a condition too: write `i % Int32` \
                and not `Int32(i)`",
            )
            push!(nodes, BranchNode(cond, yes, no))
        elseif k == k"nputile.load" || k == k"nputile.store"
            push!(nodes, read_access!(r, op, k == k"nputile.load" ? :load : :store, nest))
        else
            for sub in RegionIR.regions(ir, op)
                append!(nodes, read_region!(r, sub, nest))
            end
        end
    end
    return nodes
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

# --- the front end ----------------------------------------------------------------------

# The code of the tile kernel `f`, inferred with the values of its `nt.Constant` arguments, and the
# type of what it returns. The arguments of the code are `f` and those in `argtypes`, one by one.
function infer_kernel(@nospecialize(f), @nospecialize(argtypes))
    interp = IRONInterpreter()
    known = Any[T <: Constant ? Core.Const(T.parameters[2]) : T for T in argtypes.parameters]
    signature = Tuple{Core.Typeof(f), map(CC.widenconst, known)...}
    method, _ = CC.findsup(signature, CC.method_table(interp))
    if method === nothing
        arguments = join(map(latest_string, argtypes.parameters), ", ")
        throw(KernelError("the tile kernel `$(latest_string(f))` has no method for ($arguments)"))
    end
    instance = CC.specialize_method(method)
    inferred = typeinf!(interp, instance, Any[Core.Const(f); known])
    code = CC.inflate_ir(get_source(inferred), instance)
    instance.def.isva && (code = split_trailing(code, known[(instance.def.nargs - 1):end]))
    return code, CC.widenconst(inferred.rettype)
end

# `code` with an argument for each of the `types` in its last one, the tuple of a method with trailing
# `args...`. The code makes that tuple itself then, and Julia's passes remove it where it is indexed
# by constants. This is done before the code is structured, as RegionIR cannot change the arguments of
# the root.
function split_trailing(code::CC.IRCode, types::Vector{Any})
    trailing = Core.Argument(length(code.argtypes))
    arguments = (Core.Argument(trailing.n + i - 1) for i in eachindex(types))
    T = pop!(code.argtypes)
    append!(code.argtypes, types)
    made = CC.insert_node!(code, 1, CC.NewInstruction(Expr(:call, tuple, arguments...), T))
    for (i, statement) in enumerate(code.stmts.stmt)
        uses = CC.userefs(statement)
        for use in uses
            use[] === trailing && (use[] = made)
        end
        code.stmts.stmt[i] = uses[]
    end
    return CC.compact!(CC.sroa_pass!(CC.compact!(code)))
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
        frames = RegionIR.source_location(ir, op)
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

# Throw an error with all the `problems` of the kernel `f`, if there are any.
function check_problems(@nospecialize(f), problems::Vector{String})
    isempty(problems) && return nothing
    throw(KernelError("the tile kernel `$(latest_string(f))` cannot be compiled:\n" * join(("  - " * p for p in unique(problems)), "\n")))
end

# Compute the integer arithmetic of `ir` on constants. Inference leaves some, as where the
# counter of a loop of one iteration is a constant only once the loop is gone. What is left
# in a kernel is a value that is known when a launch starts: a core would be sent it, and its
# compiler could not see which subscripts are multiples of a vector.
function fold_integers!(ir::RegionIR.IR)
    ops = RegionIR.Op[]
    RegionIR.walk(op -> is_call(ir, op) && push!(ops, op), ir)
    for op in ops
        f = called(ir, op)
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
    RegionIR.dce!(ir)
    return ir
end

"""
    tile_kernel_ir(f, argtypes) -> RegionIR.IR

The structured code of the tile kernel `f` for arguments of `argtypes` (a
`Tuple` type: a [`nt.TileArray`](@ref) for an array, `Int` for an integer known at
run time, a [`nt.Constant`](@ref) or a singleton for what is part of the type),
with the tile intrinsics as operations of the `nputile` dialect.
"""
function tile_kernel_ir(@nospecialize(f), @nospecialize(argtypes))
    name = "the tile kernel `$(latest_string(f))`"
    Base.issingletontype(Core.Typeof(f)) ||
        throw(KernelError("$name captures values. Give them to it as arguments: a function that captures values can be one"))
    for (i, T) in enumerate(argtypes.parameters)
        (T <: Number && !is_leaf(T)) &&
            throw(KernelError("argument $i of $name is a $T: a core is sent integers and `Float32` numbers"))
    end
    at(ir, op) = (line = kernel_line(ir, op); line == UNKNOWN_LINE ? "" : " ($line)")
    code, rettype = infer_kernel(f, argtypes)
    ir = RegionIR.structurize(code; profile = :single_exit)
    structure_kernel!(ir, rettype; name, at, check = ir -> (check_types(f, ir); check_try(f, ir)))
    RegionIR.batch!(() -> fold_integers!(convert_calls!(ir)), ir)
    problems = String[]
    RegionIR.walk(ir) do op
        problem = tile_problem(ir, op)
        problem === nothing || push!(problems, problem * at(ir, op))
        # A call that a loop or a condition may skip: without one around it the
        # kernel always throws.
        called(ir, op) === kernel_problem && push!(problems, last(thrown_by(ir, op, kernel_problem))[3:end] * at(ir, op))
    end
    check_problems(f, problems)
    return ir
end

"""
    tile_kernel(f, argtypes) -> TileKernel

Infer and structure the tile kernel `f` for arguments of `argtypes` and read
off its loads, stores and loops. It depends on the types only: tile shapes are
constants of the kernel, and the sizes of the arrays and the grid are not known
here. Everything that keeps the kernel from being compiled is collected and
thrown as one [`KernelError`](@ref), with the lines of the kernel.
"""
function tile_kernel(@nospecialize(f), @nospecialize(argtypes))
    ir = tile_kernel_ir(f, argtypes)
    reader = KernelReader(ir)
    order = read_region!(reader, RegionIR.ROOT, Int[])
    any(a -> a.kind === :store, reader.accesses) || push!(reader.problems, missing_store(ir))
    check_problems(f, reader.problems)
    axes = 0
    RegionIR.walk(ir) do op
        RegionIR.kind(ir, op) in (k"nputile.bid", k"nputile.num_blocks") || return
        axes = max(axes, constant_operand(ir, RegionIR.operand(ir, op, :axis)))
    end
    of_type(S) = Int[i for (i, T) in enumerate(argtypes.parameters) if T <: S]
    id = Threads.atomic_add!(LAST_KERNEL_ID, UInt(1)) + 1
    return TileKernel(id, f, argtypes, ir, reader.accesses, reader.loops, order, of_type(TileArray), of_type(Integer), axes)
end

# Why the kernel `ir` has no store. Nothing after a call that throws is left of a
# kernel, its stores neither, and a `nt.store` of something whose type is not
# known is a call like any other.
function missing_store(ir::RegionIR.IR)
    thrown = throwing_call(ir, (ir, op) -> " ($(kernel_line(ir, op)))")
    isempty(thrown) || return "it throws before it stores anything$thrown"
    unknown = untyped_call(ir)
    isempty(unknown) && return "it stores nothing: a kernel has a `nt.store` for what it computes"
    return "none of its `nt.store`s is compiled, since the types of what they are called with are not known. $unknown"
end

# The analyzed kernels, by function and argument types, each with the world age it was last analyzed in.
const TILE_KERNELS = SessionCache{Any, Tuple{UInt, TileKernel}}()

"""
    cached_tile_kernel(f, argtypes) -> TileKernel

[`tile_kernel`](@ref)`(f, argtypes)`, kept while no method is defined. After one is, the kernel is analyzed
again, and the one that was kept stays if its code is what it was, with the designs made of it. A
kernel whose code changed has an `id` of its own.
"""
function cached_tile_kernel(@nospecialize(f), @nospecialize(argtypes))
    world = Base.get_world_counter()
    kept, _ = look_up(TILE_KERNELS, (f, argtypes))
    kept !== missing && first(kept) == world && return last(kept)
    # Without the lock, which every launch takes. Another task may have analyzed the kernel in the meantime.
    kernel = tile_kernel(f, argtypes)
    return @lock TILE_KERNELS begin
        kept, _ = look_up(TILE_KERNELS, (f, argtypes))
        kept !== missing && first(kept) >= world && return last(kept)
        kept !== missing && RegionIR.isequivalent(kernel.ir, last(kept).ir) && (kernel = last(kept))
        TILE_KERNELS[(f, argtypes)] = (world, kernel)
        return kernel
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
    # Kernel argument -> its value, of its own type. Only integers: loops and transfers depend on
    # them, and never on a `Float32` argument.
    integers::Dict{Int, Integer}
    memo::Dict{RegionIR.Value, Any}
end

# The value of the operand `o`, of which `launch_known` says that a launch knows it.
function launch_value(env::LaunchValues, o)
    c = RegionIR.known_constant(env.kernel.ir, o)
    return c === nothing ? get!(() -> launch_value_of(env, o), env.memo, o) : something(c)
end

function launch_value_of(env::LaunchValues, v::RegionIR.Value)
    ir = env.kernel.ir
    arg = root_argument(ir, v)
    arg === nothing || return env.integers[arg]
    d = RegionIR.def(ir, v)
    op = d.op
    k = RegionIR.kind(ir, op)
    axis() = constant_operand(ir, RegionIR.operand(ir, op, :axis))
    k == k"nputile.size" && return env.sizes[root_argument(ir, RegionIR.operand(ir, op, :array))][axis()]
    k == k"nputile.num_blocks" && return Int32(env.grid[axis()])
    (k == k"julia.pi" || k == k"julia.value") && return launch_value(env, RegionIR.operand(ir, op, :value))
    if k == k"core.if"
        yes, no = RegionIR.regions(ir, op)
        values = yielded(ir, launch_value(env, RegionIR.operand(ir, op, :cond)) ? yes : no)
        isempty(values) && throw(
            KernelError(
                "a number that a launch of the tile kernel `$(env.kernel.f)` needs cannot be computed: the kernel throws at \
                $(kernel_line(ir, op)), as `Int32(n)` does for an `n` that an `Int32` does not hold"
            )
        )
        return launch_value(env, values[d.k])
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

# --- a launch ------------------------------------------------------------------------------

"""
    TileMapping

One load or store of a launch: `values` are the numbers of the values its index
has that are known when the launch starts, `trips` the iterations of the loops
around it, and `padded` the size its array would need to hold every tile of the
launch whole.
"""
struct TileMapping
    access::TileAccess
    dims::Dims
    padded::Dims
    axes::Vector{Int}           # the grid axes the index depends on
    shared::Vector{Int}         # the grid axes it does not: one transfer serves the points along them
    counters::Vector{Int}       # the loops it steps along
    trips::Vector{Int}          # the iterations of the loops around it, the outermost first
    values::Dict{IndexVariable, Int}
end

"""
    LaunchPlan

What a launch of a [`TileKernel`](@ref) on arrays of given sizes and a grid
moves: a [`TileMapping`](@ref) for every load and store, and the iterations of
every loop that has any. `values` computes what the kernel knows when the launch
starts. See [`plan_launch`](@ref).
"""
struct LaunchPlan
    kernel::TileKernel
    grid::Dims
    mappings::Vector{TileMapping}
    trips::Dict{Int, Int}
    values::LaunchValues
end

function loop_trips(env::LaunchValues, loop::KernelLoop)
    lower, upper, step = (launch_value(env, RegionIR.operand(env.kernel.ir, loop.op, role)) for role in (:lower, :upper, :step))
    return max(0, cld(upper - lower, step))
end

# The accesses of `nodes` that a launch makes, with the branches that it takes,
# and in `trips` the iterations of the loops around them.
function taken!(trips::Dict{Int, Int}, accesses::Vector{TileAccess}, env::LaunchValues, nodes)
    for node in nodes
        if node isa TileAccess
            push!(accesses, node)
        elseif node isa LoopNode
            trips[node.loop] = loop_trips(env, env.kernel.loops[node.loop])
            trips[node.loop] > 0 && taken!(trips, accesses, env, node.body)
        else
            taken!(trips, accesses, env, launch_value(env, node.condition) ? node.yes : node.no)
        end
    end
    return accesses
end

"""
    plan_launch(kernel; sizes, grid, integers = (), memory = eachindex(sizes)) -> LaunchPlan

What a launch of the analyzed `kernel` moves, on arrays of `sizes` (one for
every array argument, in order), with the grid `grid` and the values `integers`
of its integer arguments: for each load and store the grid axes it depends on,
those it is shared along, and the iterations of the loops around it. A tile
that ends past its array makes the array's `padded` size larger than it is. One
that starts before the array is an error, and so is an element that
two points of the grid store (see [`check_overlaps`](@ref)). `memory` has any numbers, the same one for
arrays that share their memory.
"""
function plan_launch(kernel::TileKernel; sizes, grid, integers = (), memory = eachindex(sizes))
    grid, name = Dims(grid), kernel.f
    length(sizes) == length(kernel.arrays) ||
        throw(KernelError("the tile kernel `$name` has $(length(kernel.arrays)) arrays, and $(length(sizes)) sizes are given"))
    length(integers) == length(kernel.integers) ||
        throw(KernelError("the tile kernel `$name` has $(length(kernel.integers)) integer arguments, and $(length(integers)) are given"))
    (!isempty(grid) && all(>=(1), grid)) || throw(KernelError("a grid has at least one point along every axis; got $grid"))
    all(s -> all(<=(typemax(Int32)), s), sizes) ||
        throw(KernelError("the tile kernel `$name` is given an array with a dimension that an `Int32` does not hold, as `nt.num_tiles` is one"))
    kernel.axes <= length(grid) ||
        throw(KernelError("the tile kernel `$name` uses axis $(kernel.axes) of the grid, and the grid $grid has $(length(grid))"))
    by_arg = Dict{Int, Dims}(arg => Dims(dims) for (arg, dims) in zip(kernel.arrays, sizes))
    for (arg, dims) in by_arg
        N = ndims(kernel.argtypes.parameters[arg])
        length(dims) == N || throw(KernelError("argument $arg of `$name` is an array of $N dimensions, and its size is given as $dims"))
    end
    env = LaunchValues(kernel, by_arg, grid, Dict{Int, Integer}(zip(kernel.integers, integers)), Dict{RegionIR.Value, Any}())
    trips = Dict{Int, Int}()
    accesses = taken!(trips, TileAccess[], env, kernel.order)
    mappings = TileMapping[tile_mapping(env, a, trips) for a in accesses]
    check_overlaps(mappings, grid, trips, Dict{Int, Int}(zip(kernel.arrays, memory)))
    whole(m) = max.((o.padded for o in mappings if o.access.arg == m.access.arg)...)
    return LaunchPlan(kernel, grid, TileMapping[with_padded(m, whole(m)) for m in mappings], trips, env)
end

function tile_mapping(env::LaunchValues, a::TileAccess, trips::Dict{Int, Int})
    grid, dims = env.grid, env.sizes[a.arg]
    variables = union(IndexVariable[], (keys(i.terms) for i in a.index)...)
    axes = sort!(Int[v.axis for v in variables if v isa GridAxis])
    # Every grid point stores its own tiles, or two cores would write the same elements.
    shared = setdiff(eachindex(grid), axes)
    axis = findfirst(axis -> grid[axis] > 1, shared)
    (a.kind === :store && axis !== nothing) && throw(
        KernelError(
            "the store at $(a.line) does not depend on `nt.bid($(shared[axis]))`, along which the \
            grid $grid has $(grid[shared[axis]]) points: they would all write the same tile"
        )
    )
    values = Dict{IndexVariable, Int}(v => launch_value(env, v.value) for v in variables if v isa LaunchValue)
    range(v::GridAxis) = (1, grid[v.axis])
    range(v::LoopCounter) = (0, trips[v.loop] - 1)
    # Also of one that is only in a part of the index.
    range(v::LaunchValue) = (n = Int(launch_value(env, v.value)); (n, n))
    padded = map(eachindex(dims)) do d
        for (T, part) in a.index[d].computed
            low, high = extremes(part, range)
            typemin(T) <= low && high <= typemax(T) || throw(
                KernelError(
                    "the index along dimension $d of the $(a.kind) at $(a.line) is computed as `$T`, which does not hold its \
                    values from $low to $high. Compute it as an `Int`"
                )
            )
        end
        low, high = (extremes(a.index[d], range) .- 1) .* a.step[d]
        low >= 0 || throw(KernelError("the $(a.kind) at $(a.line) starts at element $(low + 1) along dimension $d of its array"))
        max(dims[d], high + a.shape[d])
    end
    counters = sort!(Int[v.loop for v in variables if v isa LoopCounter])
    return TileMapping(a, dims, Dims(padded), axes, shared, counters, Int[trips[l] for l in a.loops], values)
end

with_padded(m::TileMapping, padded::Dims) =
    TileMapping(m.access, m.dims, padded, m.axes, m.shared, m.counters, m.trips, m.values)

"""
    tile_origin(mapping, values) -> Int

The element of its padded array, from 0 in storage order, that the tile of `mapping` starts at for
`values` of the grid axes and loop counters.
"""
function tile_origin(m::TileMapping, values)
    strides = cumprod([1; m.padded[1:(end - 1)]...])
    return sum(tile_corner(m, merge(m.values, values)) .* strides)
end

"""
    tile_stride(mapping, variable) -> Int

How many elements [`tile_origin`](@ref) grows by when `variable` does by one.
"""
function tile_stride(m::TileMapping, v::IndexVariable)
    strides = cumprod([1; m.padded[1:(end - 1)]...])
    return sum(((i, step, stride),) -> coefficient(i, v) * step * stride, zip(m.access.index, m.access.step, strides))
end

Base.show(io::IO, p::LaunchPlan) = print(io, "LaunchPlan of `", p.kernel.f, "` on the grid ", p.grid)
function Base.show(io::IO, ::MIME"text/plain", p::LaunchPlan)
    names = argument_names(p.kernel.f, p.kernel.argtypes)
    print(io, "tile kernel `", p.kernel.f, "` on the grid ", p.grid, ":")
    for m in p.mappings
        print(io, "\n  ")
        describe_mapping(io, p.kernel, m, names)
    end
    return nothing
end

function describe_mapping(io::IO, kernel::TileKernel, m::TileMapping, names::Vector{String})
    a = m.access
    print(io, rpad(a.kind, 6), rpad(names[a.arg], 10), "tile ", join(a.shape, "x"))
    a.step == a.shape || print(io, " step ", join(a.step, "x"))
    print(io, " at (", join(a.index, ", "), ")")
    print(io, "; depends on ", isempty(m.axes) ? "no grid axis" : join(("nt.bid($x)" for x in m.axes), ", "))
    isempty(m.shared) || print(io, "; shared along ", join(("axis $x" for x in m.shared), ", "))
    for (l, n) in zip(a.loops, m.trips)
        loop = "loop $l $(replace(kernel.loops[l].place, r"\S*/" => ""))"
        print(io, "; ", l in m.counters ? "$n tile$(n == 1 ? "" : "s") along $loop" : "the same tile $n times in $loop")
    end
    for v in sort!(collect(keys(m.values)); by = variable_order)
        print(io, "; ", v, " = ", m.values[v], " (", describe_value(kernel.ir, v.value, names), ")")
    end
    m.padded == m.dims || print(io, "; array padded ", m.dims, " -> ", m.padded)
    return nothing
end

# Where a value that a launch computes is from: the argument that it is, or the line it is computed on.
function describe_value(ir::RegionIR.IR, value::RegionIR.Value, names::Vector{String})
    arg = root_argument(ir, value)
    return arg === nothing ? basename(kernel_line(ir, RegionIR.def(ir, value).op)) : "`$(names[arg])`"
end
