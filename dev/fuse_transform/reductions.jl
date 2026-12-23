# A function with reductions over columns as an ordinary argument of a tile
# kernel: the softmax of the columns of a sum. `reductions.jl host` builds the
# design with the NPU hidden, `reductions.jl check` compares values on the NPU.
include(joinpath(@__DIR__, "bench.jl"))
function column_softmax(t)
    e = exp.(t .- maximum(t; dims = 1))
    return e ./ sum(e; dims = 1)
end
shifted_softmax(t, s::Float32) = column_softmax(t .* s)
y = npu(zeros(Float32, 128, N))
@npu added!(y, n1.A, n1.B, column_softmax)
IRON.synchronize()
want = softmax(f32(A) .+ f32(B); dims = 1)
MODE == "check" && println("softmax as a function argument: largest relative error ", maximum(abs.(Array(y) .- want) ./ want))
@npu added_scaled!(y, n1.A, n1.B, shifted_softmax, 0.5f0)
IRON.synchronize()
want = softmax((f32(A) .+ f32(B)) .* 0.5f0; dims = 1)
MODE == "check" && println("with a run-time number: largest relative error ", maximum(abs.(Array(y) .- want) ./ want))
println("done")
