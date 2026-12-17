# What the introspection tools (`@device_code_mlir` and the others, see
# `reflection/tools.jl`) hook into the pipeline with: the object that collects
# what an expression launches and compiles, and the scoped values that say
# whether one is collecting. Everything else of the tools comes after the
# pipeline they show.

"""
    IRON.DeviceCode

What an expression launched and compiled, as [`IRON.device_code`](@ref) and
[`@device_code`](@ref) collect it: the runs of statements of its
[`@fuse`](@ref) expressions with the launches they were scheduled as, and the
designs that [`compile`](@ref), [`instructions`](@ref) and [`run!`](@ref) were
called with outside of those.

It prints as [`IRON.code_plan`](@ref) shows it. `code[i]` is the `i`th of its
designs, an [`IRON.DesignCode`](@ref): those of the launches in order, then the
others; `length(code)` is how many there are. The functions `IRON.code_npu`,
`IRON.code_mlir` and the others take it, or one design of it, and print one
representation of each.

With `launch = false` nothing was launched: see [`IRON.device_code`](@ref).
"""
mutable struct DeviceCode
    const launch::Bool
    # A `CapturedRun` for every run of statements, in the order they ran.
    const runs::Vector{Any}
    # A `DesignCode` for every design used outside of a run of statements.
    const designs::Vector{Any}
    # With `launch = false`, the arrays that the statements that were not run
    # were to store into, as the references to their states and what those held.
    const marked::Vector{Tuple{Base.RefValue{Union{Nothing, String}}, Union{Nothing, String}}}
    const lock::ReentrantLock
end

DeviceCode(launch::Bool) = DeviceCode(
    launch, Any[], Any[], Tuple{Base.RefValue{Union{Nothing, String}}, Union{Nothing, String}}[], ReentrantLock(),
)

# The `DeviceCode` that collects what this task launches and compiles, or
# `nothing`: what `run_statements!`, `compile`, `instructions` and `run!` read,
# once each. It is `nothing` unless one of the introspection tools is
# evaluating an expression, in its task and the tasks that one spawns.
const CAPTURE = Base.ScopedValues.ScopedValue{Union{Nothing, DeviceCode}}(nothing)

# Where `compile` and `instructions` note what they did while a launch of a
# captured run is planned, or a design is built for a tool: `(:design, how)`
# and `(:instructions, how)`, with `how` one of `:built` (by `aiecc`, now) and
# `:disk` (from the on-disk cache). `nothing` outside of that.
const BUILD_LOG = Base.ScopedValues.ScopedValue{Union{Nothing, Vector{Any}}}(nothing)

# Whether this task is evaluating an expression that is only compiled
# (`launch = false`): nothing of it is launched, and the device is not used.
function compile_only()
    capture = CAPTURE[]
    return capture !== nothing && !capture.launch
end

# What the kernel compiler notes of the code it splices into a kernel for a
# placeholder intrinsic (see `emit_code!`) while a tool asks for it: `open` is
# the intrinsic being lowered with its operands, and `code` has the IR of every
# distinct one, by the intrinsic and the types of its operands.
mutable struct SplicedCode
    open::Any
    const code::Vector{Pair{Any, Any}}
    const seen::Set{Any}
end

SplicedCode() = SplicedCode(nothing, Pair{Any, Any}[], Set{Any}())

const SPLICED = Base.ScopedValues.ScopedValue{Union{Nothing, SplicedCode}}(nothing)
