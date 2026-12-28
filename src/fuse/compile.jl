# The compilation of a fused function: how it is inferred, whether it is code of
# the host only, and how long the compiled code is right.

# The entry that is compiled: the fused function `f` with the recorder of the
# task before its arguments. A compiled call of an opaque closure reads its
# arguments wrongly on Julia 1.13 if three or more of them are boxed and none
# is not (JuliaLang/julia#65933, fixed in 1.14). The arguments of `f` are one
# tuple here, which leaves `f` and the recorder as boxed arguments of their
# own, and `pad` is an argument that is never boxed. The call of `f` is
# inlined whatever its size and the types of its arguments: a function that
# takes arrays of the host only and makes them arrays of the NPU has stages
# too.
@inline fused_entry(f::F, r::Recorder, pad::Int, args::Tuple) where {F} = @inline f(map(given_type, args)...)

# A type that is an argument of a fused function, as the compiled code takes
# it: a tuple that holds `BFloat16` has the type `Tuple{DataType}`, which does
# not say which type, and no value has the type `Tuple{Type{BFloat16}}`.
struct TypeArgument{T} end
@inline entry_argument(x) = x
@inline entry_argument(::Type{T}) where {T} = TypeArgument{T}()
@inline given_type(x) = x
@inline given_type(::TypeArgument{T}) where {T} = T

"""
    FusedCode

A fused function compiled for the types of its arguments: `call`, the opaque
closure of the code that the pass made (`nothing` for code of the host only,
which runs as it is written, see `host_code`), the `slots` of arrays it keeps between
calls, its stages as text, and its IR as text: `before` the pass, with every
computed array `marked` as a stage, `after` the stages were joined and the
arrays that are kept were found, and `lowered` to the stores that a call runs.
"""
mutable struct FusedCode
    const call::Any
    # Whether the function has no stage, and calls that the types of its
    # code do not give: it runs as it is written (see `run_untyped`).
    const untyped::Bool
    # The lists of the function: those of the code before, where a method that
    # it calls was defined again (see `compiled_code`).
    program::FusedProgram
    const slots::Int
    # The world age that the code was last found to be right in, and what it
    # was made from: Julia's records of the inferred code of the function and
    # of the calls that the pass went by or put in (see `inferred_code`), and
    # the calls among them that had no method.
    @atomic world::UInt
    const inferred::Vector{Core.CodeInstance}
    const absent::Vector{Any}
    # Whether a record was missing: the code is then made again after any new method.
    const unknown::Bool
    stages::Vector{String}
    before::String
    marked::String
    after::String
    lowered::String
end

# `code` as an opaque closure of its arguments: the one place that makes
# something callable of the IR. A generated function that returns typed IR
# (JuliaLang/julia#65392) could replace it, and would be precompiled.
function program_closure(code::CC.IRCode)
    for i in 1:length(code.stmts)
        stmt = code.stmts[i][:stmt]
        # The host's own code of a method, not that of the kernels' interpreter.
        if Meta.isexpr(stmt, :invoke) && stmt.args[1] isa Core.CodeInstance
            stmt.args[1] = CC.get_ci_mi(stmt.args[1])
            code.stmts[i][:stmt] = stmt
        end
    end
    code.argtypes[1] = Tuple{}
    CC.verify_ir(code)
    return Core.OpaqueClosure(code; do_compile = true)
end

"""
    FusedInterpreter(; world)

The interpreter that infers a fused function: an [`IRONInterpreter`](@ref) with
the methods of [`FusedMethodTable`](@ref) and `fused` set. A kernel is one
function on a core, so its interpreter inlines every call. A fused function is host code around
operations on arrays: the pass has to see every one of those, so a call that
has to do with arrays of the NPU is inlined beyond the size that Julia
inlines, up to `FUSED_INLINE_LIMIT` statements, and every other call as Julia
inlines it. A call has to do with them if the types of its arguments do, if
what it returns does, or if a value in its code does (`makes_arrays`): a
function that takes arrays of the host and makes them arrays of the NPU
itself. Inlining all calls makes the code of a function that prints or
iterates over untyped containers too large to compile, and so does inlining
code of any size that is given arrays, such as that which plans launches.
"""
function FusedInterpreter(; world::UInt = Base.get_world_counter())
    table = CC.CachedMethodTable(CC.OverlayMethodTable(world, FusedMethodTable))
    cache = isdefined(CC, :InferenceCache) ? CC.InferenceCache() : CC.InferenceResult[]
    return IRONInterpreter(true, world, table, cache, CC.InferenceParams(), CC.OptimizationParams())
end

function CC.src_inlining_policy(
        interp::IRONInterpreter, mi::Core.MethodInstance, @nospecialize(src), @nospecialize(info::CC.CallInfo),
        stmt_flag::UInt32,
    )
    mi.def isa Method && CC.hasgenerator(mi) && !CC.may_invoke_generator(mi) && return false
    interp.fused || return CC.src_inlining_policy(interp, src, info, stmt_flag)
    src isa CC.OptimizationState && (src = src.src)
    src isa CC.MaybeCompressed || return src isa CC.IRCode
    CC.is_stmt_inline(stmt_flag) && return true
    CC.is_declared_noinline(src) && return false
    CC.is_inlineable(src) && return true
    code = inferred_source(interp, mi, src)
    (concerns_arrays(mi.specTypes) || makes_arrays(interp, mi, code)) || return false
    return !(code isa Core.CodeInfo) || length(code.code) <= FUSED_INLINE_LIMIT
end

# The most statements of a call that the pass inlines for the arrays it has
# to do with. The functions of the examples have at most 150 with all that
# they call; the code that plans a launch has thousands for each of its
# functions, and inlined into one function it takes more than 10 GB of memory
# to compile.
const FUSED_INLINE_LIMIT = 4000

# The code of `mi` as inferred for fused functions, from `src` as the
# inlining is given it, or `nothing` if it is not to be had.
function inferred_source(interp::IRONInterpreter, mi::Core.MethodInstance, @nospecialize(src))
    src isa String || return src isa Core.CodeInfo ? src : nothing
    ci = CC.get(CC.code_cache(interp), mi, nothing)
    return ci === nothing ? nothing : CC._uncompressed_ir(ci, src)
end

# Whether `mi`, as inferred for fused functions with the code `code` (see
# `inferred_source`), returns a value that has to do with arrays of the NPU,
# or holds one.
function makes_arrays(interp::IRONInterpreter, mi::Core.MethodInstance, @nospecialize(code))
    ci = CC.get(CC.code_cache(interp), mi, nothing)
    ci === nothing || !concerns_arrays(CC.widenconst(ci.rettype)) || return true
    code isa Core.CodeInfo || return false
    types = code.ssavaluetypes
    types isa Vector{Any} || return false
    return any(T -> concerns_arrays(CC.widenconst(T)), types)
end

# Whether the type `T`, or one that it is made of, is of the types that `counts` says yes to.
function made_of(counts::F, @nospecialize(T), depth::Int = 0) where {F}
    T isa Union && return made_of(counts, T.a, depth) || made_of(counts, T.b, depth)
    T isa UnionAll && return made_of(counts, Base.unwrap_unionall(T), depth)
    T isa DataType || return false
    counts(T) && return true
    depth >= 6 && return false
    any(P -> made_of(counts, P, depth + 1), T.parameters) && return true
    (isconcretetype(T) && isstructtype(T)) || return false
    return any(i -> made_of(counts, fieldtype(T, i), depth + 1), 1:fieldcount(T))
end

# Whether the type `T` has to do with arrays of the NPU: it is one of this
# package's or of an operation, or is made of such types.
concerns_arrays(@nospecialize(T)) = made_of(P -> P.name.module === IRON || P.name.wrapper <: Operation, T)

# Whether a value of the type `T` is, or is made of, an array of the NPU or an
# expression over one that is not computed yet. Unlike `may_hold_arrays`, a
# type that does not say what it holds shows none.
shows_arrays(@nospecialize(T)) = made_of(P -> P <: Union{NPUArray, Operation, Unevaluated, ColumnReduction, QuantizedMatrix}, T)

"""
    compile_fused(f, argtypes) -> FusedCode

Compile the fused function `f` for arguments of the types `argtypes`, a tuple
type. What it may not do is an error that names the lines.
"""
function compile_fused(@nospecialize(f), @nospecialize(argtypes::Type{<:Tuple}))
    world = Base.get_world_counter()
    F = Core.Typeof(f)
    for i in 1:fieldcount(F)
        fieldtype(F, i) === Core.Box && throw(
            ProgramError(
                "`@fuse` in $(fused_name(f)) assigns the variable `$(fieldname(F, i))`, which the code around it has \
                too (in a loop, a branch or a function defined there): Julia keeps such a variable in a box of unknown \
                type, so the code cannot be compiled on its own. Apply `@fuse` to a function definition that holds all \
                uses of the variable, or assign it in a statement of a `begin` block that `@fuse` is applied to"
            )
        )
    end
    host = host_code(f, argtypes, world)
    host === nothing || return host
    signature = Tuple{F, Recorder, Int, argtypes}
    # First, so that the typed code below is made from what this has inferred.
    entry = inferred_code(fused_entry, signature, world, FusedInterpreter())
    return compile_fused(f, signature, world, entry)
end

# Whether the statement of host code is a call, of a function that is not
# Base's, that Julia infers never to return.
function never_returns(stmt::CC.Instruction)
    stmt[:type] === Union{} || return false
    call = stmt[:stmt]
    Meta.isexpr(call, :invoke) || return false
    target = call.args[1]
    target isa Core.CodeInstance && (target = target.def)
    target isa Core.MethodInstance || return true
    def = target.def
    def isa Method || return true
    return !(Base.moduleroot(def.module) in (Base, Core))
end

"""
    host_code(f, argtypes, world) -> Union{Nothing, FusedCode}

The code of a fused function that is code of the host only, without the pass.
Host code is a call for which both hold:

- the types of its arguments, and of what the function captured, say that
  they hold no array of the NPU (`may_hold_arrays`: a type that does not say
  what it holds, such as `Any` or `Vector{Any}`, may hold one);
- in the function's code as Julia infers it for the host, no value and no
  constant has the type of an array of the NPU or of an expression over one
  (`shows_arrays`), and no call of a function outside of Base is one that
  never returns. Such a call may be of a function that makes arrays of the
  NPU and computes with them: outside of a fused function a broadcast over
  them is an error, so Julia infers nothing of what follows it. What else a
  function that is called and not inlined does inside is not looked at
  here, and a value of unknown type shows nothing; if such code does reach
  a stage when it runs, that is an error (see `stage_in_host_code`).

Such a function, a network called with arrays of the host, is not inferred a
second time for the pass, which would do that for all the host code it
calls. It runs as it is written. `nothing`
if the call is not known to be host code: then the pass decides.
"""
function host_code(@nospecialize(f), @nospecialize(argtypes::Type{<:Tuple}), world::UInt)
    given = Tuple{Any[P <: TypeArgument ? Type{P.parameters[1]} : P for P in argtypes.parameters]...}
    may_hold_arrays(Tuple{Core.Typeof(f), given.parameters...}, 0) && return nothing
    codes = Base.code_ircode(f, given; world)
    length(codes) == 1 || return nothing
    ir = first(only(codes))
    function shown(@nospecialize(x))
        x isa Union{Core.SSAValue, Core.Argument} && return false
        x isa GlobalRef && return isdefined(x.mod, x.name) && isconst(x.mod, x.name) && shows_arrays(Core.Typeof(getglobal(x.mod, x.name)))
        return shows_arrays(Core.Typeof(x isa QuoteNode ? x.value : x))
    end
    for i in 1:length(ir.stmts)
        shows_arrays(CC.widenconst(ir.stmts[i][:type])) && return nothing
        never_returns(ir.stmts[i]) && return nothing
        for use in CC.userefs(ir.stmts[i][:stmt])
            shown(use[]) && return nothing
        end
    end
    code = inferred_code(f, given, world, CC.NativeInterpreter(world))
    text = sprint(show, MIME"text/plain"(), ir)
    return FusedCode(
        nothing, false, FusedProgram(), 0, world, code === nothing ? Core.CodeInstance[] : Core.CodeInstance[code], Any[], code === nothing,
        String[], text, text, text, text,
    )
end

function compile_fused(@nospecialize(f), @nospecialize(signature), world::UInt, entry)
    results = RegionIR.code_structured(fused_entry, signature; profile = :single_exit, interp = FusedInterpreter())
    length(results) == 1 || throw(ProgramError("expected one method of `$(latest_string(f))` for $(latest_string(signature.parameters[4])), found $(length(results))"))
    ir, rettype = only(results)
    RegionIR.dce!(ir)
    before = sprint(show, MIME"text/plain"(), ir)
    recorder = RegionIR.arguments(ir, RegionIR.ROOT)[3]
    problems, followed = String[], Any[]
    dims_problems!(problems, ir)
    mixed_problems!(problems, ir)
    mark_stages!(followed, ir, problems)
    fixed_problems!(problems, ir)
    marked = fused_text(ir)
    join_stages!(followed, ir)
    keep_arrays!(ir)
    stage_problems!(problems, followed, ir)
    if isempty(stage_ops(ir)) && isempty(problems)
        # No stage in the code as the types give it. If the types show no
        # array of the NPU, the function runs as it is written: it is code
        # of the host, or its types say nothing of the values, as those of a
        # network in a `Vector{Any}`, which may be arrays of the host (see
        # `run_untyped`). With arrays of the NPU among its types it runs as
        # it is written if nothing in it is a problem.
        given = Tuple{signature.parameters[1], signature.parameters[4].parameters...}
        shown = shows_arrays(given)
        (!shown || isempty(program_problems!(String[], followed, ir, RegionIR.ROOT))) && return FusedCode(
            nothing, !shown && may_hold_arrays(given, 0), FusedProgram(), 0, world, followed_code(followed, entry, world)..., String[],
            before, marked, marked, before,
        )
    end
    program_problems!(problems, followed, ir, RegionIR.ROOT)
    if any(p -> occursin(": $UNTYPED", p), problems)
        boxed = boxed_variables(f, signature.parameters[4], world)
        isempty(boxed) || push!(problems, boxed_problem(boxed))
    end
    isempty(problems) || throw(
        ProgramError("$(fused_title(f)) cannot be compiled:\n" * join(("  - " * p for p in first_of_lines(problems)), "\n"))
    )
    after = fused_text(ir)
    slots, stages = lower_stages!(followed, ir, recorder)
    lowered = sprint(show, MIME"text/plain"(), ir)
    RegionIR.expand_loops!(ir)
    call = program_closure(CC.IRCode(ir))
    return FusedCode(call, false, FusedProgram(), slots, world, followed_code(followed, entry, world)..., stages, before, marked, after, lowered)
end

# What the code of a fused function was made from, for `still_right`: the
# records of the inferred code of its `entry` and of the calls `followed`, the
# calls that had no method, and whether a record was missing.
function followed_code(followed::Vector{Any}, entry, world::UInt)
    inferred, absent = Core.CodeInstance[], Any[]
    unknown = entry === nothing
    entry === nothing || push!(inferred, entry)
    for (g, types) in unique!(followed)
        if Base.method_instance(g, types; world) === nothing
            push!(absent, (g, types))
        else
            code = inferred_code(g, types, world, CC.NativeInterpreter(world))
            code === nothing ? (unknown = true) : push!(inferred, code)
        end
    end
    return inferred, absent, unknown
end

# What inference with `interp` keeps for the call of `f` with `types` in the
# world age `world`: Julia ends its validity when a method that the code was
# inferred from is defined again, overlays included, or when a new method
# changes what one of its calls means.
function inferred_code(@nospecialize(f), @nospecialize(types::Type{<:Tuple}), world::UInt, interp::CC.AbstractInterpreter)
    Base.return_types(f, types; interp)
    instance = Base.method_instance(f, types; world)
    (instance === nothing || !isdefined(instance, :cache)) && return nothing
    owner = CC.cache_owner(interp)
    code = instance.cache
    while !(code.owner === owner && code.min_world <= world <= code.max_world)
        isdefined(code, :next) || return nothing
        code = code.next
    end
    return code
end

# Whether `code` is still the code of its function in the world age `world`:
# nothing that it was made from has changed since, which includes the methods
# that say how operations are planned (`fuses`, `takes_expression`,
# `runtime_numbers` and the like). Methods defined since that it does not use
# leave it as it is.
function still_right(code::FusedCode, world::UInt)
    (@atomic code.world) == world && return true
    code.unknown && return false
    all(c -> c.max_world >= world, code.inferred) || return false
    all(((g, types),) -> Base.method_instance(g, types; world) === nothing, code.absent) || return false
    @atomic code.world = world
    return true
end

# Whether values of the type `T` are known to hold no array of the NPU:
# numbers, arrays of the host, and what is made of them. A type that does not
# say what it holds (`Any`, an abstract type, a boxed variable) may hold one.
function may_hold_arrays(@nospecialize(T), depth::Int)
    T <: Type && return false
    T isa Union && return may_hold_arrays(T.a, depth) || may_hold_arrays(T.b, depth)
    T isa UnionAll && return may_hold_arrays(Base.unwrap_unionall(T), depth)
    T isa DataType || return !(T isa Core.TypeofBottom)
    T <: Union{Number, AbstractString, AbstractChar, Symbol, Nothing, Missing} && return false
    Base.issingletontype(T) && return false
    (T.name.module === IRON || T.name.wrapper <: Operation || T === Core.Box) && return true
    any(P -> P isa Type && may_hold_arrays(P, depth + 1), T.parameters) && return true
    (T <: Tuple || T <: NamedTuple || T <: Array) && return false
    (isabstracttype(T) || depth >= 6) && return true
    return any(i -> may_hold_arrays(fieldtype(T, i), depth + 1), 1:fieldcount(T))
end
