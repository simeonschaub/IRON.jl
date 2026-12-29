# The tile kernels of the examples, `examples/tile_dense.jl`,
# `examples/tile_attention.jl` and `examples/tile_fmha.jl`, as the module `TileExamples`: once, for the
# test files that launch them.

if !isdefined(@__MODULE__, :TileExamples)
    @eval module TileExamples
    include(joinpath(dirname(@__DIR__), "examples", "tile_dense.jl"))
    include(joinpath(dirname(@__DIR__), "examples", "tile_attention.jl"))
    include(joinpath(dirname(@__DIR__), "examples", "tile_fmha.jl"))
    end
end
