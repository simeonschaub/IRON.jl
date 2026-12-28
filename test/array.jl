# Tests for an `NPUArray` as an array of the host. None of them needs an NPU.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

@testset "NPUArray host array" begin
    # Built over a plain host array with no device buffer behind it: this exercises
    # the Julia-side array interface and the Adapt mapping without an NPU, and
    # without ever calling into XRT (a `nothing` buffer makes the syncs no-ops).
    a = IRON.NPUArray{Int32, 2}(nothing, zeros(Int32, 2, 3))
    @test a isa IRON.AbstractGPUArray{Int32, 2}
    @test eltype(a) === Int32
    @test size(a) == (2, 3)
    @test ndims(a) == 2
    @test length(a) == 6

    # `fill!` sets every element, with the value converted to the element type.
    @test fill!(a, 7.0) === a
    @test a.data == fill(Int32(7), 2, 3)
    @test_throws InexactError fill!(a, 0.5)
    fill!(a, 0)

    # A host buffer adapts to the kernel-side Tile view it will be compiled
    # against -- the IRON analogue of CuArray -> CuDeviceArray.
    @test IRON.kernelconvert(a) === Tile{Int32, Tuple{2, 3}}

    # Scalar access is guarded off by default (assertscalar fires before the
    # buffer is touched); under @allowscalar it reaches the host mapping, the
    # syncs around it being no-ops without a device buffer.
    @test_throws Exception a[1, 1]
    @test hasmethod(getindex, Tuple{typeof(a), Int, Int})
    @test hasmethod(setindex!, Tuple{typeof(a), Int32, Int, Int})
    @allowscalar begin
        @test a[1, 1] == 0
        a[2, 3] = 7
        @test a[2, 3] == 7
        a[2, 3] = 0
    end

    # Show renders through a single host copy (the GPUArrays convention), never
    # scalar-indexing the buffer: the compact form matches the host array's, and
    # the multi-line form prefixes it with a "2×3 NPUArray{...}" summary.
    @test sprint(show, a) == sprint(show, Array(a))
    @test occursin("NPUArray", sprint(show, MIME("text/plain"), a))
    @test occursin("2×3", sprint(show, MIME("text/plain"), a))
end
