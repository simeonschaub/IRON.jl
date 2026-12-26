# Tests for what keeps a first compilation short in a session with other
# packages: compiled code of the compilers that a method of another package
# does not end (`latest_string`), and the world age the compilers run in
# (`src/compiler/world.jl`). None of them needs the toolchain or an NPU.

using IRON
import IRON.NPUTile as nt
using BFloat16s: BFloat16
using MLIR: IR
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
        :read_region!, :affine, :access_pattern, :access_parts, :link!, :transfer!,
    ]
    # The entries of the compilers. They call RegionIR and MLIR.jl, whose
    # released versions print types in their messages, so their code is ended
    # until those are changed; with them changed, it is not.
    entries = [:compile_fused, :structure_call, :apply!, :module_text, :emit_intrinsic!]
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

# Defined after IRON was loaded, as everything in the tests is: the compilers
# run in an earlier world age and have to find them all the same.
late_double(x) = x + x
late_scaled(x) = late_double(x)
Base.Experimental.@overlay IRON.IRONMethodTable late_double(x::Vec{16, Float32}) = x * x
late_product(W, x) = error("a product on the host")
Base.Experimental.@overlay IRON.FusedMethodTable @inline late_product(W::NPUArray, x::NPUArray) = W * x
late_layer!(y, W, x) = (y .= BFloat16.(late_scaled.(late_product(W, x))); y)
late_tile(t) = t .* 2.0f0
function late_kernel!(y, x, tiles)
    M, tn = tiles
    j = nt.bid(1)
    nt.store(y, (1, j), BFloat16.(late_tile(Float32.(nt.load(x, (1, j), (M, tn))))))
    return nothing
end
primitive type LateByte <: AbstractFloat 8 end
IRON.mlir_eltype(ctx::IR.Context, ::Type{LateByte}) = IRON.mlir_eltype(ctx, Int8)

@testset "the world age of the compilers" begin
    frozen = @atomic IRON.COMPILER_WORLD.world
    @test 0 < frozen < Base.get_world_counter()
    @test IRON.invoke_compiler(Base.tls_world_age) == frozen
    # From there, a function that others add methods to is called in the latest world.
    @test IRON.invoke_compiler(IRON.extended, Base.tls_world_age) == Base.get_world_counter()
    @test_throws MethodError IRON.invoke_compiler(late_double, 1)
    @test IRON.invoke_compiler(IRON.extended, late_double, 1) == 2
    try
        # For work on IRON with Revise: the compilers run in the world of their caller.
        IRON.unfreeze_compiler!()
        @test IRON.invoke_compiler(Base.tls_world_age) == Base.tls_world_age()
        @test IRON.invoke_compiler(late_double, 1) == 2
        IRON.freeze_compiler!()
        @test IRON.invoke_compiler(Base.tls_world_age) == Base.get_world_counter()
        @test IRON.invoke_compiler(late_double, 1) == 2
    finally
        @atomic IRON.COMPILER_WORLD.world = frozen
        IRON.COMPILER_FROZEN[] = true
    end
    @test IRON.invoke_compiler(Base.tls_world_age) == frozen

    # The interpreter of kernels finds a function that was defined after, an
    # overlay of it, and the overlay that is defined again.
    V = Vec{16, Float32}
    text() = sprint(show, MIME"text/plain"(), first(IRON.structured_call(Tuple{typeof(late_scaled), V})))
    # A product of vectors is made of `vfma`.
    @test occursin("vfma", text()) && !occursin("vadd", text())
    @eval Base.Experimental.@overlay IRON.IRONMethodTable late_double(x::Vec{16, Float32}) = x - x
    @test occursin("vsub", Base.invokelatest(text)) && !occursin("vfma", Base.invokelatest(text))
    # So does the analysis of a tile kernel.
    T = nt.TileArray{BFloat16, 2}
    kernel_text() = sprint(show, MIME"text/plain"(), IRON.tile_kernel(late_kernel!, Tuple{T, T, typeof(nt.Constant((64, 16)))}).ir)
    @test occursin("2.0", kernel_text()) && !occursin("3.0", kernel_text())
    @eval late_tile(t) = t .* 3.0f0
    @test occursin("3.0", Base.invokelatest(kernel_text)) && !occursin("2.0", Base.invokelatest(kernel_text))

    # The interpreter of fused functions finds a fused function and an overlay
    # of its method table that were defined after.
    array(dims...) = NPUArray{BFloat16, length(dims)}(nothing, zeros(BFloat16, dims...))
    arguments = (array(8, 4), array(8, 16), array(16, 4))
    code = IRON.invoke_compiler(IRON.compile_fused, late_layer!, typeof(arguments))
    @test length(code.stages) == 1 && occursin("late_scaled", only(code.stages))

    # An element type of a package that is loaded after IRON, in the MLIR of a design.
    @test string(IRON.invoke_compiler(IRON.mlir_type, IRON.context(), Vec{16, LateByte})) == "vector<16xi8>"
end
