# The macros of the introspection tools, named and used as those of the GPU
# packages (GPUCompiler's `@device_code_llvm` and the others): they evaluate an
# expression and show something of every design it launched or compiled.

"""
    IRON.device_code(f; launch = true) -> IRON.DeviceCode

Call `f()` and return what it launched and compiled, as an
[`IRON.DeviceCode`](@ref): the runs of statements of its [`@fuse`](@ref)
expressions and the launches they ran as, whether their plans and designs were
made for them or were there already, and the designs that [`compile`](@ref),
[`instructions`](@ref) and [`run!`](@ref) were called with outside of those.
[`@device_code`](@ref) is the same for an expression.

What the task of `f` does is collected, and what the tasks it spawns do, not
what other tasks launch meanwhile.

With `launch = false`, `f` is called and nothing is launched: every run of
statements is scheduled and not run, and `run!` returns without running. The
device is not used, so this takes no NPU: an `NPUArray` that `f` allocates
has no buffer on the device. What the statements were to store has no defined
contents until `f` returns, so that reading a result on the host in `f` is an
error and not a read of what the array held before; afterwards the arrays are
as they were. The designs are then those the launches would run on (see
[`IRON.DesignCode`](@ref)), and are compiled when a tool needs them to be.
"""
function device_code(f; launch::Bool = true)
    code = DeviceCode(launch)
    try
        Base.ScopedValues.@with CAPTURE => code begin
            f()
            flush!()
        end
    finally
        restore!(code)
    end
    return code
end

# What a macro does when its expression has been evaluated: show `tool` of
# what `code` collected.
function show_captured(tool, io::IO, code::DeviceCode; kwargs...)
    isempty(code) && error("IRON: nothing was launched or compiled while evaluating the given expression")
    tool(io, code; kwargs...)
    return nothing
end

# What a macro does when its expression has thrown: show `tool` of what `code`
# collected until then, which is what there is to find the error with. The
# error of the expression is the one to report, so one of the tool is only
# mentioned.
function show_failed(tool, io::IO, code::DeviceCode; kwargs...)
    isempty(code) && return nothing
    try
        tool(io, code; kwargs...)
    catch err
        println(io, "# `", tool, "` of what the expression did before it failed: ", first(split(sprint(showerror, err), '\n')))
    end
    return nothing
end

# The expression that the macro of `tool` expands to for its arguments
# `[io] [key = value...] ex`.
function device_code_expression(tool, arguments)
    isempty(arguments) && error("IRON: `@device_$tool [io] [key = value...] expression` takes an expression")
    ex = arguments[end]
    io = :stdout
    launch = true
    kwargs = Expr[]
    given = false
    for a in arguments[1:(end - 1)]
        if Meta.isexpr(a, :(=), 2) && a.args[1] isa Symbol
            a.args[1] === :launch ? (launch = esc(a.args[2])) : push!(kwargs, Expr(:kw, a.args[1], esc(a.args[2])))
        else
            given && error("IRON: `@device_$tool [io] [key = value...] expression` takes one `io`; got also `$a`")
            io, given = esc(a), true
        end
    end
    return quote
        local code = DeviceCode($launch)
        local io = $io
        try
            Base.ScopedValues.@with CAPTURE => code begin
                $(esc(ex))
                flush!()
            end
        catch
            restore!(code)
            show_failed($tool, io, code; $(kwargs...))
            rethrow()
        finally
            restore!(code)
        end
        show_captured($tool, io, code; $(kwargs...))
    end
end

const MACRO_ARGUMENTS = """
`io` is where it is printed, `stdout` if it is not given. With `launch = false`
the expression is evaluated and nothing is launched (see
[`IRON.device_code`](@ref)), which takes no NPU. Other keywords are those of the
function. If the expression throws, what it launched and compiled until then is
shown before the error is rethrown.
"""

for (name, shows) in (
        (:npu, "the IR of the `npu` dialect of every run of statements"),
        (:plan, "the schedule and the plan of every run of statements"),
        (:lowered, "the lowered Julia code of the kernels of every design"),
        (:typed, "the typed Julia code of the kernels of every design"),
        (:warntype, "the typed Julia code of the kernels of every design, with the types that are not concrete marked,"),
        (:structured, "the structured code of the kernels of every design, with the fused functions spliced in,"),
        (:mlir, "the MLIR of every design"),
        (:sequence, "the runtime sequence of every design"),
        (:insts, "the NPU instructions of every design"),
        (:llvm, "the LLVM IR of the cores of every design"),
        (:native, "the assembly of the cores of every design"),
    )
    tool = Symbol(:code_, name)
    macroname = Symbol(:device_code_, name)
    doc = """
        @$macroname [io] [launch = false] [key = value...] expression

    Evaluate `expression` and print $shows that it launched or compiled, as
    [`IRON.$tool`](@ref) does, whether the designs were compiled for it or were
    there already.

    $MACRO_ARGUMENTS
    """
    @eval begin
        @doc $doc macro $macroname(arguments...)
            return device_code_expression($(QuoteNode(tool)), arguments)
        end
    end
end

"""
    @device_code [launch = false] [dir = path] expression -> IRON.DeviceCode

Evaluate `expression` and return what it launched and compiled, as
[`IRON.device_code`](@ref) does: an [`IRON.DeviceCode`](@ref), which prints as
the plan of what ran and which every `IRON.code_...` function takes.

With `dir`, everything the tools show is also written to that directory, with
what `aiecc` made of every design (see [`write_code`](@ref)). That builds every
design again, with the on-disk cache off.

With `launch = false` the expression is evaluated and nothing is launched,
which takes no NPU.
"""
macro device_code(arguments...)
    isempty(arguments) && error("IRON: `@device_code [launch = false] [dir = path] expression` takes an expression")
    ex = arguments[end]
    launch, dir = true, nothing
    for a in arguments[1:(end - 1)]
        (Meta.isexpr(a, :(=), 2) && a.args[1] in (:launch, :dir)) || error(
            "IRON: `@device_code` takes `launch = ...` and `dir = ...` before its expression; got `$a`"
        )
        a.args[1] === :launch ? (launch = esc(a.args[2])) : (dir = esc(a.args[2]))
    end
    return quote
        local code = DeviceCode($launch)
        try
            Base.ScopedValues.@with CAPTURE => code begin
                $(esc(ex))
                flush!()
            end
        finally
            restore!(code)
        end
        local dir = $dir
        dir === nothing || write_code(dir, code)
        code
    end
end
