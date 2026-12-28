# The tests of `npu.jl` without a device, so that every design they need is
# built and kept by the on-disk cache, and nothing is launched: a later run on
# the NPU then builds nothing. Arrays are on the host only, a launch does
# nothing, and the tests that compare values fail, which says nothing.
#
#     julia --project=test test/npu_build.jl [files of tests...]
#
# Without arguments the file is `npu.jl`; `tile.jl`, `tile_examples.jl`,
# `tile_motion.jl`, `stream.jl` and `wrap.jl` have tests on the NPU as well.

using IRON
using Test

ENV["IRON_TEST_NPU"] = "build"
isdir("/dev/accel") && !isempty(readdir("/dev/accel")) && error("hide the device from this process: it would be opened")

# The functions of IRON that open the device or launch on it get methods
# here that do neither. Each of them takes the place of a method of IRON only
# while it has the signature and the keywords of that method.
const REPLACED = (:_npu_empty, :_npu_wrap, :launch_design!, :run_sequence!)
signatures(name::Symbol) = Set((m.sig, sort!(Base.kwarg_decl(m))) for m in methods(getfield(IRON, name)))
const SIGNATURES = Dict(name => signatures(name) for name in REPLACED)

@eval IRON begin
    _npu_empty(::Type{T}, dims::Dims{N}) where {T, N} = NPUArray{T, N}(nothing, zeros(T, dims))
    _npu_wrap(A::Array{T, N}) where {T, N} =
        NPUArray{T, N}(SharedBuffer(nothing; wrapped = true, memory = memory_range(A)), reshape(A, size(A)), A)
    function launch_design!(
            c::CompiledProgram, arrays::Vector{Any}, writes::AbstractVector{Bool}, reads::AbstractVector{Bool};
            sync::Bool = false, async::Bool = true, reason::AbstractString = LAUNCH_FAILED,
        )
        check_host_access()
        return nothing
    end
    function run_sequence!(
            s::Sequence, arrays::AbstractVector, writes::AbstractVector{Bool}, reads::AbstractVector{Bool};
            sync::Bool = false, async::Bool = true, reason::AbstractString = LAUNCH_FAILED,
        )
        check_host_access()
        return nothing
    end
end

for name in REPLACED
    signatures(name) == SIGNATURES[name] || error(
        "`IRON.$name` has another signature or other keywords than the method that `test/npu_build.jl` \
        replaces it with, so the tests would open the device or launch on it: change the method here as in IRON"
    )
end

# A test set that fails is expected: only what was built counts.
struct BuildOnly <: Test.AbstractTestSet
    description::String
    BuildOnly(description::AbstractString; kwargs...) = new(description)
end
Test.record(::BuildOnly, result) = result
function Test.record(ts::BuildOnly, result::Test.Error)
    # Where in the tests, for an error that ended a test set early: what
    # comes after it in the set was not built.
    places = [m.match for m in eachmatch(r"test/[a-z_]+\.jl:\d+", string(result.backtrace))]
    println("build only: an error in \"", ts.description, "\" at ", result.source.file, ":", result.source.line, ": ", first(split(string(result.value), '\n')))
    isempty(places) || println("    ", join(unique(places)[1:min(end, 4)], ", "))
    return result
end
Test.finish(ts::BuildOnly) = (println("build only: done with \"", ts.description, "\""); flush(stdout); ts)

@testset BuildOnly "designs of npu.jl" begin
    for file in (isempty(ARGS) ? ["npu.jl"] : ARGS)
        include(joinpath(@__DIR__, file))
    end
end
