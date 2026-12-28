# Tests for what keeps a first compilation short in a session with other
# packages: compiled code of the compilers that a method of another package
# does not end (`latest_string`). None of them needs the toolchain or an NPU.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

using IRON
using Test

# In a new session with a `show` method for a type, defined before or after
# IRON is loaded as `order` says: the functions among `names` that have
# compiled code which is not valid any more, and those that have none at all.
function ended_code(order::Symbol, names::Vector{Symbol})
    method = "struct Shown end; Base.show(io::IO, ::Type{Shown}) = print(io, \"Shown\")"
    script = """
    $(order === :before ? method : "")
    using IRON
    $(order === :after ? method : "")
    function code_of(f)
        valid = ended = 0
        world = Base.get_world_counter()
        for m in methods(f), instance in Base.specializations(m)
            isdefined(instance, :cache) || continue
            code = instance.cache
            while true
                code.owner === nothing && (code.max_world >= world ? (valid += 1) : (ended += 1))
                isdefined(code, :next) || break
                code = code.next
            end
        end
        return valid, ended
    end
    for name in $(repr(names))
        valid, ended = code_of(getfield(IRON, name))
        ended > 0 ? println("ended ", name) : valid == 0 && println("none ", name)
    end
    """
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
    errors = IOBuffer()
    printed = read(pipeline(command; stderr = errors), String)
    said = String(take!(errors))
    isempty(printed) || println(stderr, said)
    return sort!(String.(split(printed, '\n'; keepempty = false)))
end

@testset "a `show` method for a type ends no compiled code" begin
    # Functions of the pass, of the reading of a tile kernel and of the
    # transfers of a design. Each had code that printed a type in a message.
    ours = [
        :mark_stages!, :join_stages!, :keep_arrays!, :lower_stages!, :program_problems!, :record_stage!, :kernel_problems,
        :read_region!, :affine, :access_pattern, :access_parts, :transfer!,
    ]
    # The entries of the compilers. They call RegionIR and MLIR.jl, whose
    # released versions print types in their messages, so their code is ended
    # until those are changed; with them changed, it is not.
    entries = [:compile_fused, :apply!, :emit_intrinsic!]
    for order in (:before, :after)
        @test ended_code(order, ours) == String[]
        left = ended_code(order, entries)
        if isempty(left)
            @test left == String[]
        else
            @test all(startswith("ended "), left)
            @test_broken left == String[]
        end
    end
end

# The tables that are written in the source: flags of the tools, the
# operations and options that the compilers know, and the list of the tables of a session.
const WRITTEN_TABLES = [
    "IRON.ACCUMULATORS", "IRON.ARITH_OPS", "IRON.BIT_COUNTS", "IRON.COMPARISON_ROUTINES", "IRON.CONVERT_OPS", "IRON.CORE_FLAGS",
    "IRON.LAUNCH_OPTIONS", "IRON.LLC_FLAGS", "IRON.LOCK_FLAGS", "IRON.MODE_FLAGS", "IRON.SESSION_CACHES", "IRON.SHIFTS", "IRON.SMALL_CODE_FLAGS",
]

@testset "no table of a session is filled when the package is loaded, and no code has very many edges" begin
    # The workloads of `src/precompile.jl` fill the tables of the session that
    # precompiles: what they leave is in the package image, and no later
    # session finds it. Every constant of the package that is a table has to
    # be empty in a new session, but those that are written in the source.
    script = """
    using IRON
    for M in (IRON, IRON.NPUTile), name in names(M; all = true)
        (isdefined(M, name) && isconst(M, name)) || continue
        x = getfield(M, name)
        x isa Union{AbstractDict, AbstractSet, Vector, IRON.SessionCache} || continue
        (isempty(x) || startswith(string(name), "#")) || println(nameof(M), ".", name)
    end
    # Code that the workloads left with very many edges: the planner inferred as
    # part of a workload had 140,000, and the most that other code has is 20,000.
    Base.visit(Core.methodtable) do m
        Base.moduleroot(m.module) === IRON || return
        for mi in Base.specializations(m)
            isdefined(mi, :cache) || continue
            code = mi.cache
            while true
                (code.owner === nothing && isdefined(code, :edges) && length(code.edges) > 50_000) && println("EDGES ", m.name)
                isdefined(code, :next) || break
                code = code.next
            end
        end
    end
    """
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
    filled = sort!(String.(split(read(pipeline(command; stderr = devnull), String), '\n'; keepempty = false)))
    @test filled == WRITTEN_TABLES
end
