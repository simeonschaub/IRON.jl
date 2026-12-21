# `IRON.aligned_array`, the arrays that `unsafe_wrap(NPUArray, A)` takes.
#
#     julia --project=test test/wrap.jl

using IRON
using Test

@testset "arrays of the host's memory" begin
    @testset "aligned arrays" begin
        A = IRON.aligned_array(Float32, 3, 5)
        @test A isa Matrix{Float32} && size(A) == (3, 5)
        @test UInt(pointer(A)) % 4096 == 0
        @test sum(fill!(A, 2)) == 30
        @test IRON.aligned_array(Int16, (2, 3, 4)) isa Array{Int16, 3}
        @test size(IRON.aligned_array(Int8, 0, 4)) == (0, 4)
        @test_throws ArgumentError IRON.aligned_array(Any, 4)
        @test_throws ArgumentError IRON.aligned_array(Int, -1)
        # The collector frees them, as it does any array.
        for _ in 1:200
            fill!(IRON.aligned_array(UInt8, 2^20), 0x01)
        end
        GC.gc()
        @test sum(A) == 30
    end
end
