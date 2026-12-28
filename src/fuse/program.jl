# `@fuse` as a pass over typed code.
#
# A fused function is inferred with an interpreter of its own
# (`FusedInterpreter`), under whose overlays an operation on `NPUArray`s and a
# broadcast over them are calls of `fuse_value`: they mean what they mean on
# the host, a new array with the result, and `fuse_store!` is `.=`. The pass
#
#   - makes every such call a stage with the expression it computes
#     (`mark_stages!`);
#   - puts a stage whose array nothing else uses into the stage that uses it,
#     where that changes no value (`join_stages!`);
#   - gives a result that never leaves the function an array that is kept
#     between calls (`keep_arrays!`);
#   - checks that all other code computes sizes, integers and numbers only
#     and has no effects (`program_problems!`);
#   - replaces every stage by a call that writes it to the list of the task
#     (`lower_stages!`, `record_stage!`), and makes an opaque closure of the
#     result (`program_closure`).
#
# What a list of stages runs as is not decided here: see `src/fuse/stages.jl`.
#
#     compile_fused(f, argtypes)        once per argument types
#     ready_launches(stages)            once per list
#     run_code(code, scope, f, args)    every call
#
# The parts of it, in the order they are loaded:
#
#     overlays.jl    what calls mean in the typed code
#     sites.jl       the expression of a stage as a type
#     stores.jl      what the compiled code calls
#     pass.jl        the passes over the code
#     checks.jl      what a fused function may not do, and the messages
#     compile.jl     inference, and the compiled code
#     program.jl     the codes of the session, and a call

# The types of the arguments `args` as the compiled code takes them, where a
# type that is an argument is itself known (see `TypeArgument`).
@inline types_of(args::Tuple) = Tuple{map(a -> Core.Typeof(entry_argument(a)), args)...}

# The compiled code of every signature, in a place of its own each. The code
# is a closure and holds launches, which are of the session: the table starts
# empty in each, and nothing of it is part of compiled code, which a package
# that calls a fused function while it is precompiled would keep in its image.
# The table is replaced and never changed, so that a call reads it without a lock.
mutable struct CodeTable
    @atomic slots::IdDict{Any, Base.RefValue{Any}}
end
const CODE_TABLE = CodeTable(IdDict{Any, Base.RefValue{Any}}())
const COMPILE_LOCK = ReentrantLock()
@inline function code_slot(@nospecialize(S::Type))
    slot = get((@atomic CODE_TABLE.slots), S, nothing)
    return slot === nothing ? new_code_slot(S) : slot
end
@noinline function new_code_slot(@nospecialize(S::Type))
    return @lock COMPILE_LOCK begin
        slots = @atomic CODE_TABLE.slots
        get(slots, S, nothing) === nothing || return slots[S]
        slots = copy(slots)
        slot = slots[S] = Ref{Any}(nothing)
        @atomic CODE_TABLE.slots = slots
        slot
    end
end
# Forget all compiled code and the lists of launches: when a session begins.
function forget_compiled!()
    @lock COMPILE_LOCK (@atomic CODE_TABLE.slots = IdDict{Any, Base.RefValue{Any}}())
    forget!(LONE_STAGES)
    return nothing
end
# Forget the lists of launches of all compiled code, with their designs (see
# `empty_plans!`, which has made them old before).
function forget_lists!()
    for slot in values(@atomic CODE_TABLE.slots)
        code = slot[]
        code isa FusedCode && forget!(code.program)
    end
    forget!(LONE_STAGES)
    forget_kept!()
    return nothing
end

@noinline function compiled_code(slot::Base.RefValue{Any}, f::F, args::Tuple) where {F}
    return @lock COMPILE_LOCK begin
        code = slot[]
        world = Base.get_world_counter()
        if code === nothing || !still_right(code::FusedCode, world)
            made = Base.invokelatest(compile_fused, f, types_of(args))
            # Tasks keep arrays by the lists of a function, so it keeps those.
            code === nothing || (made.program = code.program)
            code = slot[] = made
        end
        code::FusedCode
    end
end

"""
    fused_code(f, args...) -> FusedCode

The code of the function `f` defined with [`@fuse`](@ref) for arguments like
`args`, as the pass compiles it: its fields `before`, `after` and `stages`
are the IR before and after the pass and the stages, as text.
"""
function fused_code(f, args...)
    query = CodeQuery(f)
    Base.ScopedValues.with(() -> f(args...), SCOPE => LaunchScope(SCOPE[]; instead = query))
    query.asked[] === nothing && no_fused_function(query)
    g, given = query.asked[]
    return compiled_code(code_slot(Tuple{Core.Typeof(g), types_of(given)}), g, given)
end

no_fused_function(query::CodeQuery) = error("IRON: `$(query.f)` is no function defined with `@fuse` whose arguments have names")
# A stage that is stored outside of a fused function, as by `mul!`.
take_list!(query::CodeQuery, ::Recorder) = no_fused_function(query)

# The call of the compiled code, with its type known.
@inline call_compiled(call::C, f::F, r::Recorder, args::Tuple) where {C, F} = call(f, r, 0, args)

# The code of `f` for `args` in the current world.
@inline function current_code(f::F, args::Tuple) where {F}
    slot = code_slot(Tuple{F, types_of(args)})
    code = slot[]
    (code === nothing || (@atomic (code::FusedCode).world) != Base.get_world_counter()) && (code = compiled_code(slot, f, args))
    return code::FusedCode
end
function run_code(code::FusedCode, scope::LaunchScope, f::F, args::Tuple) where {F}
    storage = task_local_storage()
    r = get!(Recorder, storage, RECORDER_KEY)::Recorder
    (r.depth == 0 && r.untyped === nothing) || called_inside(r, f)
    kept = get(r.keeps, code.program, nothing)
    # The first call of the task, or other code than that of the call before.
    (kept === nothing || length(kept.arrays) != code.slots) && (kept = r.keeps[code.program] = Kept(code.slots))
    r.kept = kept::Kept
    r.program, r.scope, r.depth = code.program, scope, 1
    Threads.atomic_add!(RECORDING, 1)
    try
        result = call_compiled(code.call, f, r, map(entry_argument, args))
        flush_recorded!(r)
        return result
    catch
        abandon_recorded!(r)
        rethrow()
    finally
        r.depth = 0
        reset!(r)
        Threads.atomic_sub!(RECORDING, 1)
    end
end

# A fused function with stages is called while another runs: by a function
# under `@fuse` whose code does not give the types of what it calls, or by
# host code that a fused function calls.
@noinline function called_inside(r::Recorder, f)
    outer = r.untyped === nothing ? "by a fused function, in code of it that the pass did not see" :
        "while $(fused_name(r.untyped)), a function under `@fuse`, ran as it is written: the pass found no stage in it, \
        and did not see this call"
    throw(
        ProgramError(
            "$(fused_title(f)) was called$(place_outside(1)) $outer. A fused function calls fused \
            functions in code that the pass looks into, with arguments of known types, and their stages are then \
            its own. The pass does not look into a function that is given to another one to call (as to \
            `IRON.SharedDesign`, `lock`, `sum` or a task), into one that is declared `@noinline`, or into a call \
            with values whose types the code does not give. Take `@fuse` off the function that calls it, so \
            that $(fused_name(f)) runs its launches when it returns, or call it there directly"
        )
    )
end

# A stage outside of a fused function is reached while a function under
# `@fuse` runs as it is written: in a function that it calls, which the pass
# did not look into. It would be a launch of its own.
@noinline function stage_in_host_code(r::Recorder)
    name = fused_name(r.untyped)
    throw(
        ProgramError(
            "$name, a function under `@fuse`, computes on the NPU$(place_outside()) in code whose stages the pass \
            did not see: it found no stage in $name and ran it as it is written, in which this would be a \
            launch of its own and no stage. The types of what a fused function computes with must be known from \
            the types of its arguments: pass the arrays themselves, or a tuple, a named tuple or a typed \
            structure of them, and not a `Dict` or a `Vector` of `Any`, a field without a type or a global \
            variable that is no constant. A function that it calls is looked into if it is called with values \
            of known types and is not declared `@noinline`, and a stage whose result nothing uses is none. Or \
            take `@fuse` off $name and put it on the functions that it calls with the arrays"
        )
    )
end

# Where the code that is running was called from outside of this package and
# of Julia, as " at FILE:LINE", or "" if no such place is found. With `skip`
# the place is the one that called the first `skip` of those: the first is
# the definition of a fused function while it runs.
function place_outside(skip::Int = 0)
    own = dirname(@__DIR__)
    last = nothing
    for frame in stacktrace()
        file = string(frame.file)
        (startswith(file, own) || startswith(file, "./") || !isabspath(file) || occursin("/share/julia/", file)) && continue
        place = (file, frame.line)
        place == last && continue
        last = place
        (skip -= 1) < 0 && return " at $file:$(frame.line)"
    end
    return ""
end

"""
    run_untyped(code, f, args)

Run `f(args...)`, a function under `@fuse` without a stage in its typed code,
as it is written: code of the host, or a function whose types say nothing of
the values (`code.untyped`), which may be one for arrays of the host that
keeps them in containers without types. If it does reach a stage, in a
function that it calls and that the pass did not look into, that is an error
which names the place (`stage_in_host_code`), and so is a fused function with
stages (`called_inside`): each would be a launch of its own.
"""
function run_untyped(code::FusedCode, f::F, args::Tuple) where {F}
    r = get!(Recorder, task_local_storage(), RECORDER_KEY)::Recorder
    (r.depth == 0 && r.untyped === nothing) || return f(args...)
    r.untyped = f
    Threads.atomic_add!(RECORDING, 1)
    try
        return f(args...)
    finally
        r.untyped = nothing
        Threads.atomic_sub!(RECORDING, 1)
    end
end

"""
    fused(raw, args...)

What [`@fuse`](@ref) makes of its expression: `raw(args...)`, the expression
or the body of the definition as it is written, as the code that the pass
over its typed code makes of it. The dry run of a shared design and
`@device_code_npu` take the list of the function where it would be launched
(see `flush_recorded!`).
"""
@inline function fused(raw::F, args::Vararg{Any, N}) where {F, N}
    scope = SCOPE[]
    scope.instead isa CodeQuery && return (scope.instead.asked[] = (raw, args); nothing)
    code = current_code(raw, args)
    code.call === nothing || return run_code(code, scope, raw, args)
    # Code of the host only.
    return run_untyped(code, raw, args)
end

# A fused function called by another is part of the caller's, where the code
# of the caller gives the types of the arguments: a generated function has a
# body for those only. Where it does not, the call stays one, which is a
# problem of the caller that names the line (see `program_problems!`).
Base.Experimental.@overlay FusedMethodTable @generated function inlined_call(raw::F, args::Vararg{Any, N}) where {F, N}
    return :(raw(args...))
end
Base.Experimental.@overlay FusedMethodTable @inline fused(raw::F, args::Vararg{Any, N}) where {F, N} =
    inlined_call(raw, args...)

# What a process compiles before its first fused function runs, for the
# precompile workload: the pass over a layer that stores and over two layers
# with an array between them. Only types are needed.
workload_layer!(y, W, x, b) = (y .= BFloat16.(workload_activation.(W * x .+ b)); y)
function workload_layers(x, W1, b1, W2, b2)
    h = BFloat16.(workload_activation.(W1 * x .+ b1))
    return W2 * h .+ b2
end
function fused_workload()
    M, B = NPUArray{BFloat16, 2}, NPUArray{Float32, 1}
    compile_fused(workload_layer!, Tuple{M, M, M, B})
    compile_fused(workload_layers, Tuple{M, M, B, M, B})
    return nothing
end
