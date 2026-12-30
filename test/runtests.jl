# All of the tests, a file after the other. Each file also runs alone:
#
#     julia --project=test test/kernels.jl

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

@testset "IRON.jl" begin
    include("design.jl")
    include("tools.jl")
    include("array.jl")
    include("padded.jl")
    include("kernels.jl")
    include("microfloats.jl")
    include("vectors.jl")
    include("elementwise.jl")
    include("loops.jl")
    include("dataflow.jl")
    include("sequences.jl")
    include("fuse.jl")
    include("fuse_pass.jl")
    include("outside.jl")
    include("latency.jl")
    include("linalg.jl")
    include("conv.jl")
    include("shapes.jl")
    include("examples.jl")
    include("tile.jl")
    include("tile_examples.jl")
    include("tile_motion.jl")
    include("npu.jl")
    include("stream.jl")
    include("wrap.jl")
end
