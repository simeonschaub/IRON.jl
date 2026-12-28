# `NPUArray`s of the memory of an `Array`: what `unsafe_wrap` takes and refuses
# and, on a machine with an NPU, launches on wrapped arrays, with a design of
# `sequences.jl` that adds one to every word of its first buffer.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

function add_one_250_words(a, b)
    for i in 1:250
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

# A launch whose wait fails, and one that the driver gave up on.
struct LostRun end
IRON.XRT.start(::LostRun) = nothing
IRON.XRT.wait(::LostRun) = error("device lost")
struct AbortedRun end
IRON.XRT.start(::AbortedRun) = nothing
IRON.XRT.wait(::AbortedRun) = IRON.XRT.XRTWrap.ErtCmdState.ABORT

@testset "arrays of the host's memory" begin
    @testset "aligned arrays" begin
        A = IRON.aligned_array(Float32, 3, 5)
        @test A isa Matrix{Float32} && size(A) == (3, 5)
        @test UInt(pointer(A)) % 4096 == 0
        @test sum(fill!(A, 2)) == 30
        @test IRON.aligned_array(Int16, (2, 3, 4)) isa Array{Int16, 3}
        @test size(IRON.aligned_array(Int8, 0, 4)) == (0, 4)
        # They own whole pages, whatever their size.
        for A in (IRON.aligned_array(Int32, 250), IRON.aligned_array(Int32, 25, 10), IRON.aligned_array(NTuple{3, Int32}, 341), IRON.aligned_array(Int8, 0))
            @test sizeof(A.ref.mem) >= 4096
        end
        @test_throws ArgumentError IRON.aligned_array(Any, 4)
        @test_throws ArgumentError IRON.aligned_array(Int, -1)
        # The collector frees them, as it does any array.
        for _ in 1:200
            fill!(IRON.aligned_array(UInt8, 2^20), 0x01)
        end
        GC.gc()
        @test sum(A) == 30
    end

    @testset "what cannot be wrapped" begin
        A = IRON.aligned_array(Float32, 2048)
        GC.@preserve A begin
            for offset in (4, 64, 2048)
                unaligned = unsafe_wrap(Array, pointer(A) + offset, 1024; own = false)
                @test_throws ArgumentError unsafe_wrap(NPUArray, unaligned)
                @test_throws "starts $offset bytes after a multiple of 4096" unsafe_wrap(NPUArray, unaligned)
                @test_throws "IRON.aligned_array" unsafe_wrap(NPUArray, unaligned)
            end
        end
        @test_throws "no bytes" unsafe_wrap(NPUArray, Float32[])
        @test_throws "no bytes" unsafe_wrap(NPUArray, IRON.aligned_array(Float32, 0, 4))
        @test_throws ArgumentError unsafe_wrap(NPUArray, Any[1, 2])
        # Something else may be in the last cache line of 250 words.
        GC.@preserve A begin
            part = unsafe_wrap(Array, Ptr{Int32}(pointer(A)), 250; own = false)
            @test_throws ArgumentError unsafe_wrap(NPUArray, part)
            @test_throws "1000 bytes, not a multiple of 64" unsafe_wrap(NPUArray, part)
            @test_throws "IRON.aligned_array" unsafe_wrap(NPUArray, part)
        end
        @test !hasmethod(unsafe_wrap, Tuple{Type{NPUArray}, SubArray})
    end

    @testset "the host's array of an `NPUArray`" begin
        a = NPUArray{Int32, 2}(nothing, zeros(Int32, 2, 3))
        @test pointer(unsafe_wrap(Array, a)) == pointer(a.data)
        @test !a.shared.wrapped && !reshape(a, 6).shared.wrapped
        # Resizing the host's array leaves the `NPUArray` as it is.
        v = NPUArray{Int32, 1}(nothing, zeros(Int32, 6))
        push!(unsafe_wrap(Array, v), 1)
        IRON.on_host(data -> (push!(data, 1); nothing), v)
        @test length(v) == 6
    end

    # Without a device: the buffer is `nothing`.
    wrap(A) = NPUArray{Int32, 1}(IRON.SharedBuffer(nothing; wrapped = true), reshape(A, size(A)), A)

    @testset "arrays with memory in common" begin
        A = IRON.aligned_array(Int32, 2048)
        part(first, n) = unsafe_wrap(Array, pointer(A, first), n; own = false)
        GC.@preserve A begin
            a = wrap(A)
            @test IRON.same_buffer(a, a) && IRON.same_buffer(a, reshape(a, 2, :)) && IRON.same_buffer(a, wrap(A))
            @test IRON.same_buffer(a, wrap(part(1025, 1024))) && IRON.same_buffer(wrap(part(1025, 1024)), a)
            @test !IRON.same_buffer(wrap(part(1, 1024)), wrap(part(1025, 1024)))
            @test !IRON.same_buffer(a, wrap(IRON.aligned_array(Int32, 2048)))
        end
    end

    @testset "the buffers of the arrays of an `@fuse` call" begin
        A = IRON.aligned_array(Int32, 3072)
        part(first, n, T = Int32) = unsafe_wrap(Array, Ptr{T}(pointer(A, first)), n; own = false)
        of(B::Array{T, N}) where {T, N} = NPUArray{T, N}(IRON.SharedBuffer(nothing; wrapped = true), B, B)
        # The buffers that a recorded call and a compiled one give `arrays`: for
        # each the first array of its memory.
        function recorded(arrays)
            r = IRON.Recorder()
            append!(r.arrays, arrays)
            IRON.record_arrays!(r)
            return r.ints[2:2:r.n]
        end
        function compiled(arrays)
            distinct, keys = Any[], NTuple{2, UInt}[]
            foreach(a -> IRON.position!(distinct, keys, a), arrays)
            return Int[findfirst(==(key), keys) for key in keys]
        end
        GC.@preserve A begin
            a, floats, low, high, middle = of(part(1, 1024)), of(part(1, 1024, Float32)), of(part(1, 1024)), of(part(2049, 1024)), of(part(513, 2048))
            for buffers in (recorded, compiled)
                # The same memory is one buffer, as another element type or
                # wrapped twice as well, and other memory is another.
                @test buffers(Any[a, floats, high, reshape(a, 2, :)]) == [1, 1, 3, 1]
                @test buffers(Any[a, high, low]) == (buffers === recorded ? [1, 2, 1] : [1, 2])
                # Memory that overlaps in part is refused, wherever it is in the list.
                @test_throws "overlaps in part" buffers(Any[a, middle])
                @test_throws ArgumentError buffers(Any[a, high, middle])
                @test_throws ArgumentError buffers(Any[middle, a])
                # Arrays without elements are one buffer with their `reshape`s only.
                e, f = NPUArray{Int32, 1}(nothing, Int32[]), NPUArray{Int32, 1}(nothing, Int32[])
                @test buffers(Any[e, f, reshape(e, 0, 1), a]) == [1, 2, 1, 4]
                @test IRON.same_buffer(e, reshape(e, 0, 1)) && !IRON.same_buffer(e, f)
            end
        end
    end

    @testset "a wrapped array that is resized" begin
        for resize in (A -> push!(A, 1), A -> resize!(A, 100), A -> resize!(resize!(A, 4096), 256), popfirst!)
            A = fill!(IRON.aligned_array(Int32, 256), 3)
            a = wrap(A)
            b = reshape(a, 16, 16)
            @test Array(a) == A
            memory = pointer(A)
            resize(A)
            @test length(a) == 256 && size(b) == (16, 16) && pointer(a.data) == memory
            for x in (a, b)
                @test_throws "was resized" Array(x)
                @test_throws "was resized" fill!(x, 1)
                @test_throws "was resized" IRON.on_host(identity, x)
                @test_throws "was resized" IRON.buffer(x)
            end
        end
        # Its size and memory again, it is the array that was wrapped.
        A = fill!(IRON.aligned_array(Int32, 256), 3)
        a = wrap(A)
        push!(A, 1)
        pop!(A)
        @test Array(a) == A
    end

    npu_present() && @testset "wrapped arrays on the NPU" begin
        rng = Xoshiro(11)
        words(dims...) = rand(rng, Int32(-100):Int32(100), dims...)
        ints(dims...) = Float32.(rand(rng, -4:4, dims...))
        compiled = IRON.compile(add_one_words_program(256); checkpoint = true)
        add_one!(b, a; kwargs...) =
            IRON.run!(IRON.instructions(compiled, add_one_words_program(length(a))), a, b; kwargs...)

        @testset "a launch stores into the array" begin
            A, B = IRON.aligned_array(Int32, 64, 512), IRON.aligned_array(Int32, 64, 512)
            A .= words(64, 512)
            fill!(B, 0)
            a, b = unsafe_wrap(NPUArray, A), unsafe_wrap(NPUArray, B)
            @test a isa NPUArray{Int32, 2} && size(a) == (64, 512) && a.shared.wrapped
            @test pointer(a.data) == pointer(A) && unsafe_wrap(Array, a) == A
            # The memory wrapped again, also as another type, is known to be the same.
            again, words_as_floats = unsafe_wrap(NPUArray{Int32}, A), GC.@preserve A unsafe_wrap(NPUArray, unsafe_wrap(Array, Ptr{Float32}(pointer(A)), size(A); own = false))
            @test IRON.same_buffer(again, a) && IRON.same_buffer(words_as_floats, a) && !IRON.same_buffer(again, b)
            @test pointer(unsafe_wrap(NPUArray{Int32, 2}, A).data) == pointer(A)
            add_one!(b, again)
            @test B == A .+ 1
            fill!(B, 0)
            add_one!(b, a)
            @test B == A .+ 1
            @test Array(b) == B
            # What the host writes is what the next launch loads, and nothing
            # is synced by hand, whatever `sync` is.
            for sync in (true, false), k in 1:3
                A .= words(64, 512)
                fill!(B, -1)
                add_one!(b, a; sync)
                @test B == A .+ 1
            end
            # With `async` the launch returns at once: the host synchronizes,
            # rewrites the array and launches, again and again.
            for k in 1:20
                A .= words(64, 512)
                add_one!(b, a; async = true)
                IRON.synchronize()
                @test B == A .+ 1
            end
            # Several launches into the same array before one synchronization.
            c1 = NPUArray(words(64, 512))
            for k in 1:5
                add_one!(b, k == 1 ? a : c1; async = true)
                add_one!(c1, b; async = true)
            end
            IRON.synchronize(b)
            @test B == A .+ 9
            IRON.synchronize()
            # A wrapped array and one of a buffer of IRON's in one launch.
            c = NPUArray{Int32}(undef, 64, 512)
            add_one!(c, a)
            @test Array(c) == A .+ 1
            add_one!(b, c)
            @test B == A .+ 2
            # The other methods of an `NPUArray`.
            fill!(a, 3)
            @test all(==(3), A)
            copyto!(a, B)
            @test A == B
            IRON.on_host(data -> (data[1, 1] = 7), a)
            @test A[1, 1] == 7 && (@allowscalar a[1, 1]) == 7
        end

        @testset "sizes that are not whole pages" begin
            # A quarter of a page, and a page and a quarter.
            for n in (256, 1280), k in 1:3
                A, B = IRON.aligned_array(Int32, n), IRON.aligned_array(Int32, n)
                A .= words(n)
                fill!(B, -1)
                add_one!(unsafe_wrap(NPUArray, B), unsafe_wrap(NPUArray, A))
                @test B == A .+ 1
            end
            # Whole cache lines of memory that has more, and part of one that the
            # array owns the rest of.
            A, B = IRON.aligned_array(Int32, 1024), IRON.aligned_array(Int32, 1024)
            GC.@preserve A B begin
                X, Y = (unsafe_wrap(Array, pointer(x), 256; own = false) for x in (A, B))
                X .= words(256)
                add_one!(unsafe_wrap(NPUArray, Y), unsafe_wrap(NPUArray, X))
                @test Y == X .+ 1
            end
            of_in, of_out = ObjectFifo{Tile{Int32, Tuple{250}}}("in"), ObjectFifo{Tile{Int32, Tuple{250}}}("out")
            rt = Runtime()
            start!(rt, Worker(add_one_250_words, [consumer(of_in), producer(of_out)]))
            fill!(rt, producer(of_in), 1)
            drain!(rt, consumer(of_out), 2)
            parts = IRON.compile(Program(npu2, rt, [Tile{Int32, Tuple{250}}, Tile{Int32, Tuple{250}}]))
            A, B = IRON.aligned_array(Int32, 250), IRON.aligned_array(Int32, 250)
            a, b = unsafe_wrap(NPUArray, A), unsafe_wrap(NPUArray, B)
            for k in 1:3
                A .= words(250)
                fill!(B, -1)
                IRON.run!(parts, a, b)
                @test B == A .+ 1
            end
            IRON.close_design!(parts)
        end

        @testset "`reshape`" begin
            A, B = IRON.aligned_array(Int32, 64 * 64), IRON.aligned_array(Int32, 64 * 64)
            a, b = unsafe_wrap(NPUArray, A), unsafe_wrap(NPUArray, B)
            a2, b2 = reshape(a, 64, 64), reshape(b, 64, 64)
            @test a2.shared.wrapped && pointer(a2.data) == pointer(A)
            for k in 1:3
                A .= words(64 * 64)
                fill!(B, -1)
                add_one!(b2, a2)
                @test B == A .+ 1
            end
            # The `reshape` alone keeps the memory.
            a = b = nothing
            GC.gc()
            A .= words(64 * 64)
            add_one!(b2, a2)
            @test B == A .+ 1
        end

        @testset "a resized array" begin
            A = IRON.aligned_array(Int32, 256)
            A .= words(256)
            a, b = unsafe_wrap(NPUArray, A), NPUArray(zeros(Int32, 256))
            add_one!(b, a)
            @test Array(b) == A .+ 1
            resize!(resize!(A, 4096), 256)
            GC.gc()
            for sync in (true, false)
                @test_throws "was resized" add_one!(b, a; sync)
                @test_throws "was resized" add_one!(a, b; sync)
            end
        end

        @testset "products and `@fuse`" begin
            relu(x) = max(x, zero(x))
            for (M, K, N) in [(64, 128, 64), (100, 130, 77)]
                W, X = IRON.aligned_array(BFloat16, M, K), IRON.aligned_array(BFloat16, K, N)
                V, Y = IRON.aligned_array(BFloat16, M), IRON.aligned_array(Float32, M, N)
                w, x, v, y = unsafe_wrap(NPUArray, W), unsafe_wrap(NPUArray, X), unsafe_wrap(NPUArray, V), unsafe_wrap(NPUArray, Y)
                for k in 1:3
                    W .= ints(M, K)
                    X .= ints(K, N)
                    V .= ints(M)
                    fill!(Y, -1)
                    expected = Float32.(W) * Float32.(X)
                    # The host synchronizes before it uses the memory, in each
                    # of the ways there are.
                    mul!(y, w, x)
                    IRON.synchronize()
                    @test Y == expected
                    fill!(Y, -1)
                    IRON.@sync @fuse y .= relu.(w * x .+ v)
                    @test Y == max.(expected .+ Float32.(V), 0)
                    fill!(Y, -1)
                    @fuse y .= relu.(w * x .+ v)
                    IRON.synchronize(y)
                    @test Y == max.(expected .+ Float32.(V), 0)
                    # A result that IRON allocates, of wrapped operands.
                    c = @fuse relu.(w * x .+ v)
                    @test !c.shared.wrapped && Array(c) == Y
                    IRON.synchronize()
                end
                # Two statements of one expression: the second loads what the
                # first stores into a wrapped array.
                H, Z = IRON.aligned_array(BFloat16, M, N), IRON.aligned_array(Float32, M, N)
                h, z = unsafe_wrap(NPUArray, H), unsafe_wrap(NPUArray, Z)
                S = IRON.aligned_array(BFloat16, M, M)
                s = unsafe_wrap(NPUArray, S)
                S .= ints(M, M)
                @fuse begin
                    h .= BFloat16.(relu.(w * x .+ v))
                    z .= s * h
                end
                IRON.synchronize()
                hidden = BFloat16.(max.(Float32.(W) * Float32.(X) .+ Float32.(V), 0))
                @test H == hidden
                @test Z == Float32.(S) * Float32.(hidden)
                # The same, with the second reading what the first stores through
                # a `reshape` of it, and through the memory wrapped again.
                for read in (reshape(reshape(h, M * N), M, N), unsafe_wrap(NPUArray, H))
                    fill!(H, 1)
                    fill!(Z, -1)
                    IRON.@sync @fuse begin
                        h .= BFloat16.(relu.(w * x .+ v))
                        z .= s * read
                    end
                    @test H == hidden && Z == Float32.(S) * Float32.(hidden)
                end
            end
        end

        @testset "the collector and the two arrays" begin
            # The `NPUArray` goes and the array stays.
            A, B = IRON.aligned_array(Int32, 64, 64), IRON.aligned_array(Int32, 64, 64)
            A .= words(64, 64)
            expected = A .+ 1
            (() -> add_one!(unsafe_wrap(NPUArray, B), unsafe_wrap(NPUArray, A)))()
            GC.gc()
            GC.gc()
            @test B == expected
            B .= 5
            @test all(==(5), B)
            # The array can be wrapped again.
            add_one!(unsafe_wrap(NPUArray, B), unsafe_wrap(NPUArray, A))
            @test B == expected
            # The user's array goes and the `NPUArray` stays.
            wrapped(values) = unsafe_wrap(NPUArray, copyto!(IRON.aligned_array(Int32, size(values)), values))
            values = words(64, 64)
            a, b = wrapped(values), wrapped(zeros(Int32, 64, 64))
            GC.gc()
            # Allocations that would take the memory if it had been freed.
            scratch = [fill!(IRON.aligned_array(Int32, 64, 64), typemin(Int32)) for _ in 1:64]
            GC.gc()
            add_one!(b, a)
            @test Array(b) == values .+ 1
            @test Array(a) == values
            @test all(x -> all(==(typemin(Int32)), x), scratch)
            # The buffer and the array go together.
            for _ in 1:50
                wrapped(values)
            end
            GC.gc()
            GC.gc()
            add_one!(b, a)
            @test Array(b) == values .+ 1
        end
        IRON.close_design!(compiled)
    end
end
