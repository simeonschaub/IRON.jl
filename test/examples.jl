# The examples that have a mode without an NPU, each run in that mode: what an
# example prints then is the MLIR of its designs, so one that no longer lowers
# fails here. `IRON_TEST_EXAMPLES=0` leaves them out.
#
#     julia --project=test test/examples.jl

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

using IRON
using Test

# What the example `name` prints without `IRON_RUN`, run in a module of its own.
function example_output(name)
    path = joinpath(dirname(@__DIR__), "examples", name)
    return withenv("IRON_RUN" => "0") do
        mktemp() do _, io
            redirect_stdout(() -> Base.include(Module(), path), io)
            flush(io)
            seekstart(io)
            read(io, String)
        end
    end
end

if get(ENV, "IRON_TEST_EXAMPLES", "1") != "0"
    @testset "examples" begin
        add_one = example_output("add_one.jl")
        @test occursin("aie.device", add_one) && occursin("arith.addi", add_one)
        matmul = example_output("matmul.jl")
        # A line for every element type of the scalar kernel, and a design for
        # every case of the vector kernel.
        @test all(T -> occursin(Regex("^  (Core\\.)?$T *(arith|\"func)", "m"), matmul), ("Int16", "Int32", "Float16", "BFloat16", "Float32"))
        @test count("aie.device", matmul) == 3 && occursin("vector.fma", matmul)
    end
end
