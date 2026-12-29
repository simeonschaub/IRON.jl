# The checks of the pass, and their messages: what keeps the code of a function
# from being a fused function.

const PURE_BUILTINS = (
    Core.getfield, Core.tuple, Core.ifelse, Core.:(===), Core.isa, Core.typeof, Core.sizeof, Core.nfields,
    Core.memoryrefnew, Core.memoryrefget, Core.typeassert, Core.throw, Core.isdefined, Core.apply_type,
)

# The builtins that read a global variable. Julia 1.14 names the binding and its
# partition where 1.13 names the module and the variable.
const GLOBAL_READS = isdefined(Core, :getglobal_partition) ? (Core.getglobal, Core.getglobal_partition) : (Core.getglobal,)

# Whether `region` only throws: every way through it ends at a call that
# never returns, so its code is that of an error message. A region that
# returns, or that goes on after it, is ordinary code: also one that returns in
# a branch and throws after it.
function throws(ir::RegionIR.IR, region::RegionIR.Region)
    for op in RegionIR.ops(ir, region)
        if is_call(ir, op)
            results = RegionIR.results(ir, op)
            length(results) == 1 && RegionIR.type(ir, results[1]) === Union{} && return true
        elseif RegionIR.kind(ir, op) in (k"core.if", k"core.block")
            inner = RegionIR.regions(ir, op)
            !isempty(inner) && all(r -> throws(ir, r), inner) && return true
        end
        leaves(ir, op) && return false
    end
    return false
end

# Whether code in the regions of `op` returns, or jumps to an operation around `op`.
function leaves(ir::RegionIR.IR, op::RegionIR.Op)
    inside = Set{RegionIR.Op}((op,))
    foreach(r -> RegionIR.walk(o -> (push!(inside, o); nothing), ir, r), RegionIR.regions(ir, op))
    return any(inside) do o
        o != op && RegionIR.isterminator(RegionIR.kind(ir, o)) || return false
        return any(RegionIR.edges(ir, o)) do edge
            owner = RegionIR.owner(ir, RegionIR.target(ir, edge))
            return owner === nothing || !(owner in inside)
        end
    end
end

# The types of the operand `o`, and of the arguments of the call `op`.
operand_type(ir::RegionIR.IR, o) = o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(constant_operand(ir, o))
argument_types(ir::RegionIR.IR, op::RegionIR.Op) = Any[operand_type(ir, o) for o in RegionIR.operands(ir, op, :args)]

# Whether `op` is a call of host code that stays in a fused function: of a
# method that was not inlined and that neither takes nor returns arrays of
# the NPU.
function is_host_call(ir::RegionIR.IR, op::RegionIR.Op)
    RegionIR.kind(ir, op) == k"julia.invoke" || return false
    f = called(ir, op)
    (f === nothing || f isa Core.Builtin || f isa Core.IntrinsicFunction || any(g -> g === f, PASS_FUNCTIONS)) && return false
    given = Any[argument_types(ir, op)..., (RegionIR.type(ir, r) for r in RegionIR.results(ir, op))...]
    return !any(concerns_arrays, given)
end

# Whether the host call `op` has effects, as Julia's own inference of the
# method says: it may write an array or a global, print, start a task or call
# a function that is known only when it runs, or it reads memory that such a
# call may write (a `Ref`, a global array). Only a call that computes its
# result from its arguments alone has none, and only such a call may be in a
# fused function.
function has_effects(followed::Vector{Any}, ir::RegionIR.IR, op::RegionIR.Op)
    f, types = called(ir, op), Tuple{argument_types(ir, op)...}
    follows!(followed, f, types)
    effects = Base.infer_effects(f, types)
    return !(CC.is_effect_free(effects) && (CC.is_consistent(effects) || CC.is_inaccessiblememonly(effects)))
end

# The functions that the pass puts into the code or leaves there as they are.
const PASS_FUNCTIONS = (
    fuse_value, fuse_store!, program_reads, program_runs, program_plans, program_tiles, other_dims, mixed_arrays, several_factors, reshaped, uploaded, new_array, site_value!, site_store!,
    split_value!, whole_value!, joined_store!,
)

# A call of host code that stays in a fused function, one that was not
# inlined and takes no arrays, computes its result from its arguments alone:
# a call with effects is a problem that names the line. So is one whose code
# reads an array of the NPU: the pass infers a fused function with its own
# methods for those, and the call runs the methods of the host, which return
# another type.
function host_call_problem!(problems::Vector{String}, followed::Vector{Any}, ir::RegionIR.IR, op::RegionIR.Op, line::OpLine)
    is_host_call(ir, op) || return problems
    f, types = called(ir, op), argument_types(ir, op)
    results = RegionIR.results(ir, op)
    length(results) == 1 || return problems
    T = RegionIR.type(ir, results[1])
    # A call that never returns is on the way to an error.
    T === Union{} && return problems
    native = Base.infer_return_type(f, Tuple{types...})
    if !(native <: T)
        push!(
            problems, "the call of `$(latest_string(f))` at $line returns a $(latest_string(native)) when it runs, and under `@fuse`, where reading an \
            array of the NPU is not allowed, its code has the type $(latest_string(T)): it reads or indexes an array of the NPU, or \
            calls a function that means something else for one. Do that outside of the fused function"
        )
    elseif has_effects(followed, ir, op)
        push!(
            problems, "the call of `$(latest_string(f))` at $line has effects: it may print, change memory of the host, read \
            memory that changes, start a task, or call a function that is known only when it runs. A function \
            under `@fuse` holds stages and code that computes with sizes, integers and numbers and changes \
            nothing. Call `$(latest_string(f))` before or after the fused function, in the function that calls it"
        )
    end
    return problems
end

# What to do about a call that the types do not give, next to stages.
const UNTYPED = "a fused function needs concrete types"
const TYPED_PART = "Take `@fuse` off this function, and put it on functions that hold the stages and are called with \
    the values: where they are called, their types are known"

# A call whose method the types `types` of its arguments do not give, of the
# function `f` if that is known, for a message. A fused function that is
# called has its name, not that of the function that stands for the call.
function untyped_call(@nospecialize(f), types::Vector{Any}, line)
    if f === inlined_call && !isempty(types)
        return "the call of $(fused_title(types[1])) at $line has arguments of the types ($(join(map(latest_string, types[2:end]), ", "))), which do not give its stages"
    elseif f === nothing
        return "the call at $line is of a function that the types of the arguments do not give"
    end
    name = f isa Function && startswith(string(nameof(f)), "#") ? "a function without a name" : "`$(latest_string(f))`"
    return "the call of $name at $line has arguments of the types ($(join(map(latest_string, types), ", "))), which do not give the method"
end

# What keeps the code of `region` from being a fused function, as messages.
# Code that ends by throwing (`thrown`) makes the message of an error from
# values of any type, with calls that are known only when it runs: it may do
# that, and like all other code it may not read an array of the NPU.
function program_problems!(problems::Vector{String}, followed::Vector{Any}, ir::RegionIR.IR, region::RegionIR.Region, thrown::Bool = false)
    thrown |= throws(ir, region)
    for op in RegionIR.ops(ir, region)
        line = OpLine(ir, op)
        if is_call(ir, op)
            f = called(ir, op)
            args = collect(Any, RegionIR.operands(ir, op, :args))
            type(o) = o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(constant_operand(ir, o))
            if f === reshaped || f === uploaded || f === new_array || f isa Core.IntrinsicFunction
            elseif f === other_dims || f === mixed_arrays || f === several_factors
                # Said by `dims_problems!`, before what follows from it.
            elseif f === program_reads || (f === Core.getfield && type(args[1]) <: NPUArray && !is_size_read(ir, op))
                push!(
                    problems, "the code at $line reads the contents of an array: a fused function computes with sizes, \
                    integers and numbers only, and its launches are fixed before the NPU has computed. Read the array \
                    after the fused function has returned, in the function that calls it"
                )
            elseif f === program_runs
                push!(
                    problems, "the code at $line reads or writes an array on the host, or waits for the NPU: a fused \
                    function computes with sizes, integers and numbers only, and its launches are fixed before the NPU \
                    has computed. End the fused function before it, and call another after it"
                )
            elseif f === program_plans
                push!(
                    problems, "the code at $line prints the launches of an expression (`@device_code_npu`), or makes or \
                    enters a shared design (`IRON.SharedDesign`, `IRON.shared`): a fused function is one list of \
                    stages, and those are for the code around it. Do that in the function that calls the fused one, \
                    with the call inside"
                )
            elseif f === program_tiles
                push!(
                    problems, "the code at $line launches a tile kernel (`@npu`), makes a design of tile kernels \
                    (`nt.design`) or prints one (`@device_code_tiles` and the like): a fused function is one list of \
                    stages, and a launch of tile kernels is one of its own. Do that in the function that calls the \
                    fused one, before or after the call"
                )
            elseif f in PURE_BUILTINS || thrown
            elseif f === nothing || (RegionIR.kind(ir, op) == k"julia.call" && !(f isa Core.Builtin))
                push!(problems, "$(untyped_call(f, Any[type(a) for a in args], line)): $UNTYPED. $TYPED_PART")
            else
                # A call that was not inlined and has nothing to do with arrays
                # is code of the host, which runs at every call of the fused
                # function.
                results = RegionIR.results(ir, op)
                given = Any[map(type, args)..., (RegionIR.type(ir, r) for r in results)...]
                if f in GLOBAL_READS
                    named = f === Core.getglobal ? args[1:min(2, end)] : args[1:1]
                    name = join((string(constant_operand(ir, a)) for a in named if !(a isa RegionIR.Value)), ".")
                    push!(
                        problems, "the code at $line reads the global variable `$name` when the function runs: a global \
                        variable that is no constant may change at any time, and so may what a `const` global holds \
                        that can be changed, as a `Ref`. Pass the value to the fused function as an argument, or \
                        declare a number `const`"
                    )
                elseif isdefined(Core, :memorynew) && f === Core.memorynew
                    push!(
                        problems, "the code at $line makes an array of the host (as `zeros`, `Array{T}(undef, n)`, `similar`, \
                        `collect` or a comprehension do), which a fused function cannot do: it holds stages, and arithmetic \
                        on sizes, integers and numbers. Make the array before the call and pass it as an argument"
                    )
                elseif f isa Core.Builtin
                    (length(results) == 1 && RegionIR.type(ir, results[1]) === Union{}) || push!(
                        problems, "the call of `$(latest_string(f))` at $line is neither a stage nor arithmetic on sizes, integers and numbers"
                    )
                elseif any(concerns_arrays, given)
                    push!(
                        problems, "the call of `$(latest_string(f))` at $line takes or returns arrays of the NPU and is not a stage: the \
                        pass cannot see what it does with them (a function declared `@noinline`, or one that recurs)"
                    )
                else
                    host_call_problem!(problems, followed, ir, op, line)
                end
            end
        elseif is_stage(ir, op)
        elseif RegionIR.kind(ir, op) == k"julia.foreigncall" && !thrown
            push!(
                problems, "the code at $line calls C, as starting a task, taking the time and printing do: a fused \
                function computes with sizes, integers and numbers only. Do that before or after the fused \
                function, in the function that calls it"
            )
        end
        foreach(sub -> program_problems!(problems, followed, ir, sub, thrown), RegionIR.regions(ir, op))
    end
    return problems
end

# The first of `problems` for every line of the fused function.
function first_of_lines(problems::Vector{String})
    seen = Set{String}()
    return filter(problems) do p
        m = match(r" at (/\S+:\d+)", p)
        key = m === nothing ? p : String(m[1])
        key in seen ? false : (push!(seen, key); true)
    end
end

# The name of the function that `@fuse` made the function `f` for.
# For a message. A function without a name is said by its place, since the
# name that Julia gives it (`#63`) says nothing. `f` is the function or its type.
function fused_name(@nospecialize(f))
    F = f isa Type ? f : Core.Typeof(f)
    name = string(nameof(F))
    m = match(r"^#(.+?)##\d+", name)
    m === nothing || return "`$(m[1])`"
    startswith(name, "#") || return "`$name`"
    found = Base._methods_by_ftype(Tuple{F, Vararg{Any}}, -1, Base.get_world_counter())
    (found isa Vector && !isempty(found)) || return "an anonymous function"
    method = found[1].method
    return "the anonymous function at $(method.file):$(method.line)"
end
# The same with what it is: "the fused function `f`".
function fused_title(@nospecialize(f))
    name = fused_name(f)
    return startswith(name, "`") ? "the fused function $name" : "$name under `@fuse`"
end

# A function of whole columns whose `dims` are not the constant 1 (see
# `column_value`): with a variable, the code has both ways, and the other
# problems of the line follow from that.
function dims_problems!(problems::Vector{String}, ir::RegionIR.IR)
    RegionIR.walk(ir) do op
        (is_call(ir, op) && called(ir, op) === other_dims) || return
        f = constant_operand(ir, first(RegionIR.operands(ir, op, :args)))
        push!(
            problems, "`$(f === nothing ? "a function of whole columns" : nameof(f))` at $(program_line(ir, op)) has `dims` \
            that are not the constant 1: under `@fuse` the cores compute such a function along the columns, which the \
            code has to say as `dims = 1`, not by a variable"
        )
    end
    return problems
end

const WRAP_ARRAY = "a stage computes with arrays of the NPU and numbers. Make the array one of the NPU before \
    the fused function is called, with `NPUArray(a)`"
function mixed_problems!(problems::Vector{String}, ir::RegionIR.IR)
    RegionIR.walk(ir) do op
        (is_call(ir, op) && called(ir, op) === several_factors) && push!(
            problems, "the product at $(program_line(ir, op)) has three factors or more: under `@fuse` a product has \
            two, and the code says what the product in between is stored as. Write `A * BFloat16.(B * C)` for \
            `A * B * C`"
        )
        (is_call(ir, op) && called(ir, op) === mixed_arrays) || return
        a = first(RegionIR.operands(ir, op, :args))
        type(o) = o isa RegionIR.Value ? RegionIR.type(ir, o) : Core.Typeof(constant_operand(ir, o))
        T, other = map(type, collect(Any, RegionIR.operands(ir, op, :args))[1:2])
        push!(
            problems, host_array(T) ?
                "the product at $(program_line(ir, op)) is of an array of the host, a $(latest_string(T)), and an array of the NPU: $WRAP_ARRAY" :
                "the product at $(program_line(ir, op)) is of a $(latest_string(T)) and a $(latest_string(other)), which is no stage: a product of arrays \
                of the NPU is one if both are matrices"
        )
    end
    return problems
end

# A variable that is assigned more than once and used by a function defined
# in the fused function is kept in a `Core.Box`, whose contents have no type.
# The typed code may show nothing of the box, only calls without types, so
# the variables are those of the code as it was lowered.
function boxed_variables(@nospecialize(f), @nospecialize(argtypes), world::UInt)
    names = Symbol[]
    m = Base._which(Tuple{Core.Typeof(f), argtypes.parameters...}; world, raise = false)
    m === nothing && return names
    src = Base.uncompressed_ir(m.method)
    is_box(x) = x === Core.Box || (x isa GlobalRef && x.mod === Core && x.name === :Box)
    for stmt in src.code
        (Meta.isexpr(stmt, :(=), 2) && stmt.args[1] isa Core.SlotNumber) || continue
        made = stmt.args[2]
        (made isa Expr && made.head in (:call, :new) && !isempty(made.args) && is_box(made.args[1])) || continue
        push!(names, src.slotnames[stmt.args[1].id])
    end
    return unique!(names)
end
function boxed_problem(names::Vector{Symbol})
    which = length(names) == 1 ? "the variable `$(only(names))` is" : "the variables " * join(("`$n`" for n in names), ", ", " and ") * " are"
    return "$which assigned more than once and used by a function that is defined in the fused function (a \
        closure, a `do` block or a generator): Julia keeps such a variable in a box of unknown type, and \
        $UNTYPED. Assign it once, under a new name where it changes, or pass its value to that function as \
        an argument. The function of a `foldl` returns the new value instead of assigning it: \
        `x = foldl((x, l) -> l(x), layers; init = x)`"
end

# A fused function is one list of stages for the types of its arguments:
# every stage runs once in a call that does not throw. A stage in a loop, or
# in a branch whose other side does more than throw, is a problem.
function fixed_problems!(problems::Vector{String}, ir::RegionIR.IR)
    # The regions around each stage, from the innermost out, with the
    # operations that own them.
    around = map(stage_ops(ir)) do op
        found = Tuple{RegionIR.Op, RegionIR.Region}[]
        region = RegionIR.def_region(ir, RegionIR.result(ir, op))
        while region != RegionIR.ROOT
            push!(found, (RegionIR.owner(ir, region), region))
            region = RegionIR.parent_region(ir, region)
        end
        op => found
    end
    is_loop(owner) = RegionIR.kind(ir, owner) in (k"core.loop", k"scf.for", k"scf.while")
    for (op, found) in around
        # A `try` around a stage: an error that is caught would leave the
        # stages before it in the list and skip those after it.
        any(o -> RegionIR.kind(ir, o[1]) == k"core.try", found) && push!(
            problems, "the stage at $(program_line(ir, op)) is in a `try`: a fused function is one list of stages \
            that all run, or none of them if it throws. Catch errors in the function that calls the fused one"
        )
    end
    loop_lines = Set{String}()
    RegionIR.walk(ir) do op
        is_loop(op) && push!(loop_lines, program_line(ir, op))
        return nothing
    end
    for (op, found) in around
        line = program_line(ir, op)
        at = findfirst(found) do (owner, region)
            is_loop(owner) || (RegionIR.kind(ir, owner) == k"core.if" && any(other -> other != region && !throws(ir, other), RegionIR.regions(ir, owner)))
        end
        at === nothing && continue
        # A loop is a branch on whether it runs at all, with the code of its
        # first time round, and the loop in it.
        looped = any(o -> is_loop(o[1]), found) || any(around) do (_, others)
            i = findfirst(==(found[at]), others)
            i !== nothing && any(o -> is_loop(o[1]), others[1:(i - 1)])
        end
        # As `map` and a comprehension over a `Vector` are: the stage is that
        # of the first element, and the loop over the others is a call.
        looped |= line in loop_lines
        if looped
            push!(
                problems, "the stage at $line is in a loop: a fused function is one list of stages, which the \
                types of its arguments give, and a `for` or `while` loop is none. Keep the layers in a tuple and \
                fold over it, which is a stage for each element: `x = foldl((x, l) -> l(x), layers; init = x)`, \
                with a tuple as the state for several values, `zip` for several tuples, and `foreach` for stores \
                in place. Or loop in the function that calls the fused one"
            )
        else
            push!(
                problems, "the stage at $line is in a branch on a value that is known only when the function \
                runs: a fused function is one list of stages, which the types of its arguments give. Decide by \
                a type (a method for each, or a function passed as an argument), or branch in the function \
                that calls the fused one. A check that only throws may stay"
            )
        end
    end
    return unique!(problems)
end

# A function of an operation (see `fuses`) that has no operation to run with,
# or one whose cores do not compute it (see `computes`).
function stage_problems!(problems::Vector{String}, followed::Vector{Any}, ir::RegionIR.IR)
    for op in stage_ops(ir)
        tree = first(stage_parts(ir, op))
        found = operations!(Any[], tree)
        O = isempty(found) ? nothing : tree_operation(followed, found[1], o -> operand_type(ir, o))
        whole_functions!(problems, followed, tree, O, program_line(ir, op))
    end
    return problems
end
function whole_functions!(problems::Vector{String}, followed::Vector{Any}, tree, @nospecialize(O), line::String)
    kind = tree[1]
    kind === :ref && return whole_functions!(problems, followed, tree[2], O, line)
    (kind === :bc || kind === :fz) || return problems
    if kind === :fz
        f = lazy_function(tree[2])
        if operations(tree) == 0
            push!(
                problems, "`$(nameof(f))` at $line is applied to an array: under `@fuse` the cores of an operation \
                compute it with the operation, so its argument has to be an expression over an operation that this \
                function computes and uses nowhere else"
            )
            return problems
        end
        O === nothing || follows!(followed, computes, Tuple{Type{O}, Core.Typeof(f)})
        if O !== nothing && !computes(O, f)
            push!(
                problems, "`$(nameof(f))` at $line is applied to an expression over a `$(nameof(O))`, whose cores do not \
                compute it: it is no function of single elements, and only the cores of an operation can compute it \
                with the operation (see `IRON.computes`)"
            )
            return problems
        end
    end
    foreach(c -> whole_functions!(problems, followed, c, O, line), tree[3])
    return problems
end
