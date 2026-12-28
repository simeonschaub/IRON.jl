# Arrays with memory for more than their elements: what the constructors take and
# refuse and, on a machine with an NPU, what the host's functions do with them.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

@testset "arrays with memory for whole tiles" begin
    @testset "what the constructors refuse" begin
        @test_throws "one for each of the array's 2" NPUArray{Float32}(undef, 3, 5; memory = (4, 8, 1))
        @test_throws "one for each of the array's 2" NPUArray{Float32}(undef, 3, 5; memory = 8)
        @test_throws "at least its size" NPUArray{Float32}(undef, 3, 5; memory = (4, 4))
        @test_throws "whole number of 32-bit words" NPUArray{Int8}(undef, 3, 5; memory = (6, 8))
        @test_throws "whole number of 32-bit words" NPUArray(zeros(BFloat16, 3, 5); memory = (5, 8))
        @test_throws "member of `nt.PaddingMode`" NPUArray{Float32}(undef, 3, 5; memory = (4, 8), padding = :Ones)
        @test_throws "member of `nt.PaddingMode`" NPUArray{Float32}(undef, 3, 5; memory = (4, 8), padding = 0)
        @test_throws "which is for floats" NPUArray{Int32}(undef, 3, 5; memory = (4, 8), padding = nt.PaddingMode.NegInf)
    end

    npu_present() && get(ENV, "IRON_TEST_NPU", "1") != "build" && @testset "on the host" begin
        A = Float32.(reshape(1:15, 3, 5))
        a = NPUArray(A; memory = (4, 8))
        @test a isa NPUArray{Float32, 2} && size(a) == (3, 5) && length(a) == 15
        @test IRON.memory_size(a) == (4, 8) && IRON.padding(a) == nt.PaddingMode.Zero
        @test Array(a) == A && collect(a) == A
        whole = unsafe_wrap(Array, a)
        @test size(whole) == (4, 8) && whole[1:3, 1:5] == A
        padding(a) = (m = copy(unsafe_wrap(Array, a)); [m[i] for i in CartesianIndices(m) if !(i in CartesianIndices(size(a)))])
        @test all(iszero, padding(a)) && length(padding(a)) == 17
        @test occursin("3×5 NPUArray{Float32, 2} in memory of 4×8 (Zero)", summary(a))
        @test occursin("15.0", sprint(show, MIME"text/plain"(), a))

        # The host's functions write the elements and leave the padding.
        b = NPUArray{Float32}(undef, 3, 5; memory = (4, 8), padding = nt.PaddingMode.NegInf)
        @test all(==(-Inf32), padding(b))
        fill!(b, 2)
        @test all(==(2), Array(b)) && all(==(-Inf32), padding(b))
        copyto!(b, A)
        @test Array(b) == A && all(==(-Inf32), padding(b))
        @test copyto!(zeros(Float32, 3, 5), b) == A
        IRON.on_host(b) do data
            @test size(data) == (3, 5) && data == A
            data[3, :] .= 0
        end
        @test Array(b)[3, :] == zeros(Float32, 5) && Array(b)[1:2, :] == A[1:2, :] && all(==(-Inf32), padding(b))
        @test (@allowscalar b[2, 2]) == A[2, 2]
        @allowscalar b[3, 5] = 9
        @test Array(b)[3, 5] == 9 && all(==(-Inf32), padding(b))

        # `Undetermined` fills nothing, and an array of its own size is as before.
        u = NPUArray(A; memory = (4, 8), padding = nt.PaddingMode.Undetermined)
        @test Array(u) == A && IRON.padding(u) == nt.PaddingMode.Undetermined
        plain = NPUArray(A; memory = (3, 5))
        @test IRON.memory_size(plain) == (3, 5) && !occursin("memory", summary(plain))
        @test IRON.memory_size(NPUArray(A)) == (3, 5)

        # `similar` keeps the memory and the padding for the same elements.
        s = similar(b)
        @test size(s) == (3, 5) && IRON.memory_size(s) == (4, 8) && all(==(-Inf32), padding(s))
        @test IRON.memory_size(similar(b, Float32)) == (4, 8)
        @test IRON.memory_size(similar(b, Int32)) == (3, 5) && IRON.memory_size(similar(b, Float32, (2, 2))) == (2, 2)

        # A `reshape` keeps the dimensions up to the last one with more memory.
        r = reshape(a, 3, 5, 1)
        @test size(r) == (3, 5, 1) && IRON.memory_size(r) == (4, 8, 1) && IRON.same_buffer(r, a)
        @test Array(reshape(r, 3, 5)) == A
        fill!(r, 4)
        @test all(==(4), Array(a)) && all(iszero, padding(a))
        @test_throws "cannot be reshaped to (5, 3)" reshape(a, 5, 3)
        @test_throws "cannot be reshaped to (15,)" reshape(a, 15)
        @test_throws DimensionMismatch reshape(a, 4, 4)
        # With more memory in the first dimension only, the others are free.
        I = Float32.(reshape(1:120, 3, 4, 5, 2))
        images = NPUArray(I; memory = (4, 4, 5, 2), padding = nt.PaddingMode.Undetermined)
        flat = reshape(images, 3, 20, 2)
        @test IRON.memory_size(flat) == (4, 20, 2) && Array(flat) == reshape(I, 3, 20, 2)
        @test Array(reshape(flat, 3, 4, 10)) == reshape(I, 3, 4, 10) && Array(reshape(flat, 3, 40)) == reshape(I, 3, 40)
        @test_throws "cannot be reshaped" reshape(images, 12, 5, 2)
        v = NPUArray(Float32.(1:6); memory = (8,))
        @test Array(reshape(v, 6, 1)) == reshape(Float32.(1:6), 6, 1) && IRON.memory_size(reshape(v, 6, 1)) == (8, 1)
        @test_throws "cannot be reshaped" reshape(v, 3, 2)
    end
end
