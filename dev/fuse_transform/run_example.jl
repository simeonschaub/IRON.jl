# An example of `examples/`:
#   run_example.jl build on FILE   NPU hidden: builds the designs it needs, launches nothing,
#                                  and goes on where the example finds wrong values
#   run_example.jl npu on FILE     runs it on the NPU as `IRON_RUN=1` does
# and prints how many launches it made. The second argument named switches of
# IRON while it had some, and is only printed.
using IRON
const MODE, SWITCHES, FILE = ARGS[1], ARGS[2], ARGS[3]
ENV["IRON_RUN"] = "1"
module Example end
const LAUNCHES = Ref(0)
if MODE == "build"
    isdir("/dev/accel") && !isempty(readdir("/dev/accel")) && error("hide the device from this process: it would be opened")
    @eval IRON begin
        _npu_empty(::Type{T}, dims::Dims{N}) where {T, N} = NPUArray{T, N}(nothing, zeros(T, dims))
        function launch_design!(
                c::CompiledProgram, arrays::Vector{Any}, writes::AbstractVector{Bool}, reads::AbstractVector{Bool};
                sync::Bool = false, async::Bool = true, reason::AbstractString = LAUNCH_FAILED,
            )
            check_host_access()
            Main.LAUNCHES[] += 1
            return nothing
        end
        function run_sequence!(
                s::Sequence, arrays::AbstractVector, writes::AbstractVector{Bool}, reads::AbstractVector{Bool};
                sync::Bool = false, async::Bool = true, reason::AbstractString = LAUNCH_FAILED,
            )
            check_host_access()
            Main.LAUNCHES[] += 1
            return nothing
        end
    end
    # A check of values says nothing without a device.
    @eval Example error(args...) = (println("build only, not checked: ", first(split(string(args...), '\n'))); nothing)
end
# All launches of the session, also where the example starts its counts again.
const TOTAL = Ref(0)
if MODE == "npu"
    @eval IRON function reset_run_counts!()
        @lock STATE_LOCK begin
            Main.TOTAL[] += RUN_COUNTS.runs
            RUN_COUNTS.runs = RUN_COUNTS.switches = RUN_COUNTS.fallbacks = 0
            RUN_COUNTS.seconds = 0.0
        end
        return nothing
    end
end
# The examples run their program when they are the file that Julia was started with.
@eval Base PROGRAM_FILE = $(abspath(FILE))
# IRON has no switches left to turn on: the second argument is only printed.
const switches = ()
start = time()
# The file statement by statement, and the statements of an `if` at top level
# (the part that runs the example) one by one, so that an error in one part
# does not end the others.
function evaluate(ex)
    if Meta.isexpr(ex, :if) && Core.eval(Example, ex.args[1])::Bool && Meta.isexpr(ex.args[2], :block)
        for statement in ex.args[2].args
            try
                Core.eval(Example, statement)
            catch err
                err isa InterruptException && rethrow()
                FAILED[] += 1
                println("FAILED: ", first(split(sprint(Base.print, statement), '\n')), "\n  ", join(first(split(sprint(showerror, err), '\n'), 3), "\n  "))
            end
            flush(stdout)
        end
    elseif Meta.isexpr(ex, :if)
        length(ex.args) >= 3 && Core.eval(Example, ex.args[3])
    else
        Core.eval(Example, ex)
    end
    return nothing
end
const FAILED = Ref(0)
Base.ScopedValues.with(switches...) do
    task_local_storage(:SOURCE_PATH, abspath(FILE)) do
        foreach(evaluate, Meta.parseall(read(FILE, String); filename = abspath(FILE)).args)
    end
end
MODE == "npu" && (IRON.synchronize(); LAUNCHES[] = TOTAL[] + IRON.run_counts().runs)
println("=== ", basename(FILE), " ", MODE, " switches ", SWITCHES, ": ", round(time() - start; digits = 1), " s, ", LAUNCHES[], " launches, ", FAILED[], " parts failed")
